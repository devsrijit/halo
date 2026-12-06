#!/usr/bin/env python
"""``ModuleWalks`` answers a step's ``train()``, ``zero_grad()`` and ``parameters()`` as the model's own methods do,
from kept lists while the tree is unchanged and from a walk after any change."""

import copy
import types

import pytest
import torch
import torch.nn as nn
from transformers import PreTrainedModel, Qwen3Config, Qwen3ForCausalLM

from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.loop.module_walks import ModuleWalks
from halo.trainers.parallelism.grad_clipping import trainable_clip_params
from tests.common.models import TINY_QWEN3_CONFIG


class _Adapted(nn.Module):
    """The shape PEFT gives an adapted linear: containers around the base layer and the two factors."""

    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(4, 4)
        self.lora_dropout = nn.ModuleDict({"default": nn.Dropout(0.05)})
        self.lora_A = nn.ModuleDict({"default": nn.Linear(4, 2, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(2, 4, bias=False)})
        self.lora_embedding_A = nn.ParameterDict()


def _tree() -> nn.Module:
    torch.manual_seed(0)
    root = nn.Module()
    root.layers = nn.ModuleList([_Adapted() for _ in range(3)])
    root.norm = nn.LayerNorm(4)
    root.head = nn.Linear(4, 4)
    root.head.weight = root.layers[0].base_layer.weight  # a tied parameter is listed once
    for layer in root.layers:
        layer.base_layer.requires_grad_(False)
    return root


def _fill_grads(root: nn.Module) -> None:
    for parameter in type(root).parameters(root):
        parameter.grad = torch.ones_like(parameter)


def _stock_parameters(root: nn.Module) -> list[nn.Parameter]:
    return list(type(root).parameters(root))


def _same(left: list, right: list) -> bool:
    return len(left) == len(right) and all(a is b for a, b in zip(left, right, strict=True))


@pytest.fixture
def walk_counts(monkeypatch):
    """Calls of the stock walks: ``children`` under ``train()``, ``named_modules`` under the parameter walks."""
    counts = {"children": 0, "named_modules": 0}
    stock_children, stock_named_modules = nn.Module.children, nn.Module.named_modules

    def children(self):
        counts["children"] += 1
        return stock_children(self)

    def named_modules(self, *args, **kwargs):
        counts["named_modules"] += 1
        return stock_named_modules(self, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "children", children)
    monkeypatch.setattr(nn.Module, "named_modules", named_modules)
    return counts


def test_an_unchanged_tree_is_answered_without_a_walk(walk_counts):
    root = _tree()
    expected = _stock_parameters(root)
    with ModuleWalks(root).installed():
        walk_counts.update(children=0, named_modules=0)
        for _ in range(3):
            assert root.train() is root
            assert _same(list(root.parameters()), expected)
            _fill_grads_without_walk(expected)
            root.zero_grad()
            assert all(parameter.grad is None for parameter in expected)
        assert walk_counts == {"children": 0, "named_modules": 0}
    assert all(module.training for module in root.modules())


def _fill_grads_without_walk(parameters: list[nn.Parameter]) -> None:
    for parameter in parameters:
        parameter.grad = torch.ones_like(parameter)


def test_the_installed_methods_leave_with_the_scope_and_on_an_error():
    root = _tree()
    with pytest.raises(RuntimeError, match="stop"), ModuleWalks(root).installed():
        assert {"train", "zero_grad", "parameters"} <= set(vars(root))
        raise RuntimeError("stop")
    assert not {"train", "zero_grad", "parameters"} & set(vars(root))


def test_eval_then_train_sets_every_flag(walk_counts):
    root = _tree()
    with ModuleWalks(root).installed():
        root.eval()
        assert not any(module.training for module in root.modules())
        root.train()
        assert all(module.training for module in root.modules())


def test_a_flag_cleared_below_the_root_is_set_again(subtests):
    def child_eval(root):
        root.layers[1].lora_dropout.eval()

    def direct_flag(root):
        root.layers[2].lora_dropout["default"].training = False

    def truthy_flag(root):
        root.norm.training = 1

    cases = {
        "eval() on a child": child_eval,
        "a direct flag write": direct_flag,
        "a flag that is not True": truthy_flag,
    }
    for name, clear in cases.items():
        with subtests.test(name):
            root = _tree()
            with ModuleWalks(root).installed():
                root.train()
                clear(root)
                root.train()
            assert all(module.training is True for module in root.modules())


def test_a_changed_tree_is_walked_again(subtests):
    def add(root):
        root.extra = nn.Sequential(nn.Linear(4, 4), nn.Dropout()).eval()

    def replace(root):
        root.layers[1].lora_A["default"] = nn.Linear(4, 2, bias=False).eval()

    def remove(root):
        del root.layers[2]

    def move(root):
        root.layers[1].moved = root.layers[0].lora_B.pop("default")

    def swap_parameter(root):
        root.norm.weight = nn.Parameter(torch.zeros(4))

    def add_parameter(root):
        root.layers[0].lora_embedding_A["default"] = nn.Parameter(torch.zeros(2))

    def rebind_children(root):
        root.layers._modules = dict(reversed(root.layers._modules.items()))

    cases = {
        "a module is added in eval mode": add,
        "a module is replaced": replace,
        "a module is removed": remove,
        "a module moves to another parent": move,
        "a parameter is replaced": swap_parameter,
        "a parameter is added": add_parameter,
        "a container gets a new child map": rebind_children,
    }
    for name, change in cases.items():
        with subtests.test(name):
            root = _tree()
            with ModuleWalks(root).installed():
                root.train()
                list(root.parameters())
                change(root)
                root.train()
                assert all(module.training for module in root.modules())
                expected = _stock_parameters(root)
                assert _same(list(root.parameters()), expected)
                _fill_grads(root)
                root.zero_grad()
                assert all(parameter.grad is None for parameter in expected)


def test_a_removed_parameter_keeps_its_gradient():
    root = _tree()
    with ModuleWalks(root).installed():
        list(root.parameters())
        removed = root.norm.weight
        root.norm.weight = nn.Parameter(torch.zeros(4))
        removed.grad = torch.ones(4)
        root.zero_grad()
    assert removed.grad is not None


def test_requires_grad_is_read_at_each_call():
    root = _tree()
    with ModuleWalks(root).installed():
        before = trainable_clip_params(root.parameters())
        root.layers[0].base_layer.bias.requires_grad_(True)
        root.layers[1].lora_A["default"].weight.requires_grad_(False)
        after = trainable_clip_params(root.parameters())
    stock = [parameter for parameter in _stock_parameters(root) if parameter.requires_grad]
    assert _same(after, stock)
    assert not _same(before, after)


def test_other_arguments_take_the_method_of_the_class():
    root, twin = _tree(), _tree()
    for tree in (root, twin):
        _fill_grads(tree)
    with ModuleWalks(root).installed():
        root.zero_grad(set_to_none=False)
        own = list(root.parameters(recurse=False))
    twin.zero_grad(set_to_none=False)
    for got, want in zip(_stock_parameters(root), _stock_parameters(twin), strict=True):
        assert got.grad is not None
        assert torch.equal(got.grad, want.grad)
    assert own == []


def test_a_module_with_its_own_train_is_called_at_each_step():
    calls = []

    class _Counts(nn.Module):
        def train(self, mode: bool = True):
            calls.append(mode)
            return super().train(mode)

    root = _tree()
    root.counted = _Counts()
    with ModuleWalks(root).installed():
        for _ in range(3):
            root.train()
    assert calls == [True, True, True]


def test_a_module_with_its_own_walk_is_walked_at_each_call(walk_counts):
    class _OwnWalk(nn.Module):
        def named_modules(self, *args, **kwargs):
            return super().named_modules(*args, **kwargs)

    root = _tree()
    root.own = _OwnWalk()
    with ModuleWalks(root).installed():
        walk_counts.update(children=0, named_modules=0)
        root.train()
        list(root.parameters())
    assert walk_counts["children"] > 0
    assert walk_counts["named_modules"] > 0


def test_a_tree_that_keeps_changing_is_left_to_its_own_walks(walk_counts):
    root = _tree()
    with ModuleWalks(root).installed():
        for step in range(6):
            root.norm.weight = nn.Parameter(torch.zeros(4))
            walk_counts.update(children=0, named_modules=0)
            assert _same(list(root.parameters()), _stock_parameters(root))
            if step >= 3:
                # The list of this test's own stock walk and the installed call: no check walk beside them.
                assert walk_counts["named_modules"] == 2 * len(list(root.modules()))


def test_a_deep_copy_made_inside_the_scope_walks_itself():
    root = _tree()
    with ModuleWalks(root).installed():
        twin = copy.deepcopy(root)
        twin.eval()
        assert all(module.training for module in root.modules())
        twin.train()
        assert all(module.training for module in twin.modules())
        assert _same(list(twin.parameters()), _stock_parameters(twin))
        assert not any(a is b for a, b in zip(twin.parameters(), root.parameters(), strict=True))


def test_a_transformers_model_in_training_mode_does_nothing_more_in_train(monkeypatch):
    """``PreTrainedModel.train`` is in the list of methods that only set flags: it recasts kernels on a mode change."""
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    recasts = []
    monkeypatch.setattr(PreTrainedModel, "set_use_kernels", lambda self, *args, **kwargs: recasts.append(args))
    model.use_kernels = True
    model.train()
    recasts.clear()
    state = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    model.train()
    assert recasts == []
    assert all(torch.equal(tensor, state[name]) for name, tensor in model.state_dict().items())


def test_a_transformers_model_is_answered_without_a_walk(walk_counts):
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG))
    expected = _stock_parameters(model)
    with ModuleWalks(model).installed():
        walk_counts.update(children=0, named_modules=0)
        model.train()
        assert _same(list(model.parameters()), expected)
        model.zero_grad()
        assert walk_counts == {"children": 0, "named_modules": 0}


class _BaseTrainer:
    """The parts of the base loop that the walks need: the flag of a run, the callbacks and their last event."""

    is_in_train = False

    def __init__(self):
        self.callbacks = []
        self.seen = []

    def add_callback(self, callback):
        self.callbacks.append(callback)

    def train(self, *models, fail: bool = False):
        self.is_in_train = True
        for model in models:
            self.training_step(model, {})
            self.training_step(model, {})
        if fail:
            raise RuntimeError("stop")
        for callback in self.callbacks:
            callback.on_train_end(None, None, None)
        self.is_in_train = False
        return "base"

    def training_step(self, model, inputs, num_items_in_batch=None):
        self.seen.append(_installed(model))
        return torch.zeros(())


class _Trainer(DistributedTrainerMixin, _BaseTrainer):
    _pp_runner = None
    _memory_margin_checked = True
    accelerator = types.SimpleNamespace(sync_gradients=False)

    def __init__(self):
        _BaseTrainer.__init__(self)

    def _extract_output_token_count(self, inputs):
        return None

    def _accumulate_unmasked_output_tokens(self, count):
        pass

    def _accumulate_attention_flops(self, inputs):
        pass

    def _set_window_end(self, is_last):
        pass

    def _finish_fsdp2_backward(self, model):
        pass


_ALL = ["parameters", "train", "zero_grad"]


def _installed(model: nn.Module) -> list[str]:
    return sorted(name for name in _ALL if name in vars(model))


def test_the_trainer_installs_the_walks_for_the_run_only():
    root = _tree()
    trainer = _Trainer()
    assert trainer.train(root) == "base"
    assert trainer.seen == [_ALL] * 2
    assert _installed(root) == []

    trainer.seen = []
    trainer.training_step(root, {})
    assert trainer.seen == [[]], "a step outside a run installed the walks"
    assert _installed(root) == []


def test_a_second_run_installs_the_walks_again_through_the_same_callback():
    root = _tree()
    trainer = _Trainer()
    trainer.train(root)
    trainer.seen = []
    trainer.train(root)
    assert trainer.seen == [_ALL] * 2
    assert _installed(root) == []
    assert len(trainer.callbacks) == 1


def test_another_model_in_the_same_run_takes_the_walks_from_the_first():
    first, second = _tree(), _tree()
    trainer = _Trainer()
    trainer.train(first, second)
    assert trainer.seen == [_ALL] * 4
    assert _installed(first) == [] and _installed(second) == []


def test_a_run_that_raises_leaves_walks_that_still_check_the_tree_and_the_next_run_removes_them():
    root = _tree()
    trainer = _Trainer()
    with pytest.raises(RuntimeError, match="stop"):
        trainer.train(root, fail=True)
    assert _installed(root) == _ALL

    root.extra = nn.Linear(4, 4).eval()
    root.train()
    assert root.extra.training
    assert _same(list(root.parameters()), _stock_parameters(root))

    trainer.train(root)
    assert _installed(root) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
