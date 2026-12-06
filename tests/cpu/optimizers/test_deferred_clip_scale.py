"""The EP clip hands its coefficient to the optimizer only when the optimizer steps exactly the clipped
parameters that hold gradients; anything else keeps the in-place gradient scaling."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin


def _params(n: int) -> list[nn.Parameter]:
    params = [nn.Parameter(torch.zeros(4, dtype=torch.bfloat16)) for _ in range(n)]
    for p in params:
        p.grad = torch.ones_like(p)
    return params


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _target(trainer, params):
    return GradientClippingMixin._grad_scale_deferring_optimizer(trainer, params)


def test_adamw_bf16_owning_every_param_takes_the_scale():
    params = _params(3)
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params) is optimizer
    assert _target(SimpleNamespace(optimizer=SimpleNamespace(optimizer=optimizer)), params) is optimizer


def test_a_clipped_param_outside_the_optimizer_keeps_in_place_scaling():
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is None


def test_an_optimizer_stepping_unclipped_grads_keeps_in_place_scaling():
    # The step would scale params[2] although the clip did not select it.
    params = _params(3)
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params))), params[:2]) is None


def test_unclipped_optimizer_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    optimizer = AdamWBF16(_named(params))
    assert _target(SimpleNamespace(optimizer=optimizer), params[:2]) is optimizer


def test_an_optimizer_without_deferral_keeps_in_place_scaling():
    params = _params(2)
    assert _target(SimpleNamespace(optimizer=torch.optim.AdamW(params)), params) is None
    assert _target(SimpleNamespace(optimizer=None), params) is None


def test_a_group_added_after_the_first_clip_is_weighed_too():
    """The fused step would scale a gradient the clip never measured."""
    params = _params(2)
    optimizer = AdamWBF16(_named(params[:1]))
    trainer = SimpleNamespace(optimizer=optimizer)
    assert _target(trainer, params[:1]) is optimizer
    optimizer.add_param_group({"params": _named(params)[1:]})
    assert _target(trainer, params[:1]) is None
    assert _target(trainer, params) is optimizer


def _target_from_sets(optimizer, params):
    """The rule itself: the clipped parameters with gradients are exactly the stepped ones with gradients."""
    clipped = {id(p) for p in params if p.grad is not None}
    stepped = {id(p) for group in optimizer.param_groups for p in group["params"] if p.grad is not None}
    return optimizer if clipped == stepped else None


def test_one_trainer_answers_as_the_rule_does_while_lists_and_gradients_change(subtests):
    """The lists of the last call are kept, so each answer must hold after any other call."""
    params = _params(4)
    optimizers = {
        "all": AdamWBF16(_named(params)),
        "first three": AdamWBF16(_named(params[:3])),
        "last three": AdamWBF16(_named(params[1:])),
    }
    clip_lists = {"all": params, "first three": params[:3], "last three": params[1:], "none": []}
    checked = 0
    for owner, optimizer in optimizers.items():
        trainer = SimpleNamespace(optimizer=optimizer)
        for presence in range(2 ** len(params)):
            for p, bit in zip(params, f"{presence:04b}", strict=True):
                p.grad = torch.ones_like(p) if bit == "1" else None
            for clipped, clip_list in clip_lists.items():
                with subtests.test(f"optimizer {owner}, clip {clipped}, gradients {presence:04b}"):
                    assert _target(trainer, clip_list) is _target_from_sets(optimizer, clip_list)
                checked += 1
    assert checked == 3 * 16 * 4


def test_unchanged_lists_are_not_compared_again_as_sets():
    params = _params(3)
    optimizer = AdamWBF16(_named(params))
    trainer = SimpleNamespace(optimizer=optimizer)
    assert _target(trainer, params[:2]) is None
    kept = trainer._clip_hand_off
    assert [id(p) for p in kept[2]] == [id(params[2])]

    params[2].grad = None
    assert _target(trainer, list(params[:2])) is optimizer
    params[0].grad = None
    assert _target(trainer, list(params[:2])) is optimizer
    params[2].grad = torch.ones_like(params[2])
    assert _target(trainer, list(params[:2])) is None
    assert trainer._clip_hand_off is kept


def test_a_param_that_leaves_the_clip_list_is_weighed_again():
    """``trainable_clip_params`` drops a parameter whose ``requires_grad`` was cleared; its old gradient stays."""
    params = _params(3)
    optimizer = AdamWBF16(_named(params))
    trainer = SimpleNamespace(optimizer=optimizer)
    assert _target(trainer, params) is optimizer
    params[2].requires_grad_(False)
    assert _target(trainer, [p for p in params if p.requires_grad]) is None
    params[2].grad = None
    assert _target(trainer, [p for p in params if p.requires_grad]) is optimizer


def test_params_without_grads_do_not_block_deferral():
    params = _params(3)
    params[2].grad = None
    assert _target(SimpleNamespace(optimizer=AdamWBF16(_named(params[:2]))), params) is not None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
