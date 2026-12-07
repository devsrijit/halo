"""``single_adapter_forward`` gives PEFT's LoRA ``Linear`` the bits of PEFT's own forward: the output, the gradient
of the input and of each LoRA parameter, and the dropout draws. Every case outside one plain active adapter runs
PEFT's forward, and the linears take an activation's leading dimensions folded."""

import copy
import itertools
import types

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from peft.helpers import disable_input_dtype_casting
from peft.tuners.lora.layer import Embedding as LoraEmbedding
from peft.tuners.lora.layer import Linear as LoraLinear

import halo.models.lora_forward as lora_forward
import halo.models.peft_adapters  # noqa: F401  the import that installs the forward in a run

_STOCK = lora_forward.peft_linear_forward

# The LoRA settings of the reference rows qwen3-4b-sft-lora-1gpu and muse-glimmer-30b-sft-lora-1gpu. Neither config
# sets lora_dropout, so both train with TRL's default.
KIT_LORA = {"r": 64, "lora_alpha": 128, "lora_dropout": 0.05}
IN_FEATURES, OUT_FEATURES = 40, 24


class _Block(nn.Module):
    def __init__(self, bias: bool):
        super().__init__()
        self.q_proj = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=bias)


def _adapted(dtype=torch.bfloat16, *, bias=False, **overrides) -> nn.Module:
    """The adapted ``q_proj`` of a block in training mode, with both LoRA factors random: PEFT starts ``lora_B`` at
    zero, which makes the update and the gradient of ``lora_A`` zero on any path."""
    torch.manual_seed(0)
    block = _Block(bias).to(dtype)
    model = get_peft_model(block, LoraConfig(target_modules=["q_proj"], **{**KIT_LORA, **overrides}))
    model.train()
    layer = model.base_model.model.q_proj
    for name, parameter in layer.named_parameters():
        if "lora_" in name:
            nn.init.normal_(parameter, std=0.3)
    return layer


def _lora_parameters(layer) -> dict[str, torch.Tensor]:
    return {name: parameter for name, parameter in layer.named_parameters() if "lora_" in name}


def _run(layer, forward, x, *, autocast: bool, leaf: bool = True, **kwargs):
    """Output, gradients and the generator state after one forward and backward from a fixed seed. With ``leaf`` off
    the layer takes the output of an op, as a layer inside a model does."""
    layer.zero_grad()
    source = x.clone().requires_grad_()
    x = source if leaf else source.clone()
    torch.manual_seed(7)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        out = forward(layer, x, **kwargs)
    weights = torch.linspace(-1.0, 1.0, out.numel(), dtype=torch.float32).reshape(out.shape)
    (out.float() * weights).sum().backward()
    grads = {name: parameter.grad.clone() for name, parameter in _lora_parameters(layer).items()}
    return out.detach(), source.grad, grads, torch.get_rng_state()


def _assert_same_bits(got, want):
    out, x_grad, grads, rng = got
    want_out, want_x_grad, want_grads, want_rng = want
    assert out.dtype == want_out.dtype and torch.equal(out, want_out)
    assert x_grad.dtype == want_x_grad.dtype and torch.equal(x_grad, want_x_grad)
    assert grads.keys() == want_grads.keys() and len(grads) >= 2
    for name, grad in grads.items():
        assert grad.dtype == want_grads[name].dtype and torch.equal(grad, want_grads[name]), name
        assert grad.abs().sum() > 0, f"{name} has a zero gradient, so the comparison shows nothing"
    assert torch.equal(rng, want_rng)


@pytest.fixture
def peft_calls(monkeypatch):
    """The calls that reach PEFT's own forward through the installed one."""
    calls = []
    stock = lora_forward.peft_linear_forward

    def counted(layer, x, *args, **kwargs):
        calls.append(layer)
        return stock(layer, x, *args, **kwargs)

    monkeypatch.setattr(lora_forward, "peft_linear_forward", counted)
    return calls


def _input(dtype, batch=2):
    return torch.randn(batch, 5, IN_FEATURES, generator=torch.Generator().manual_seed(3)).to(dtype)


def _compare(layer, x, *, autocast, peft_calls, expect_peft_calls, leaf=True, **kwargs):
    want = _run(layer, _STOCK, x, autocast=autocast, leaf=leaf, **kwargs)
    del peft_calls[:]
    got = _run(layer, lambda module, value, **kw: module(value, **kw), x, autocast=autocast, leaf=leaf, **kwargs)
    assert len(peft_calls) == expect_peft_calls
    _assert_same_bits(got, want)


def _linear_input_dims(layer, x) -> list[int]:
    """The dimensions of the input the base layer, ``lora_A`` and ``lora_B`` take in one call of ``layer``."""
    dims = []
    linears = (layer.base_layer, layer.lora_A["default"], layer.lora_B["default"])
    handles = [linear.register_forward_pre_hook(lambda module, args: dims.append(args[0].dim())) for linear in linears]
    layer(x)
    for handle in handles:
        handle.remove()
    return dims


def test_the_forward_is_installed_on_the_plain_linear_only():
    assert LoraLinear.forward is lora_forward.single_adapter_forward
    assert _STOCK is not lora_forward.single_adapter_forward
    assert LoraEmbedding.forward is not lora_forward.single_adapter_forward


@pytest.mark.parametrize(
    ("dtype", "batch", "autocast", "dropout"),
    list(itertools.product((torch.float32, torch.bfloat16), (1, 3), (False, True), (0.05, 0.0))),
)
def test_kit_configuration_matches_peft_bit_for_bit(dtype, batch, autocast, dropout, peft_calls):
    layer = _adapted(dtype, lora_dropout=dropout)
    assert layer.lora_A["default"].weight.dtype == torch.float32
    _compare(layer, _input(dtype, batch), autocast=autocast, peft_calls=peft_calls, expect_peft_calls=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_rslora": True},
        {"lora_bias": True, "bias": True},
        {"bias": True},
        {"r": 16, "lora_alpha": 16},
        {"training": False},
    ],
    ids=str,
)
@pytest.mark.parametrize("autocast", [False, True])
def test_other_plain_configurations_match_peft_bit_for_bit(overrides, autocast, peft_calls):
    overrides = dict(overrides)
    training = overrides.pop("training", True)
    layer = _adapted(bias=overrides.pop("bias", False), **overrides)
    layer.train(training)
    _compare(layer, _input(torch.bfloat16), autocast=autocast, peft_calls=peft_calls, expect_peft_calls=0)


@pytest.mark.parametrize("leading", [(2, 5), (1, 5), (2, 3, 5)], ids=str)
@pytest.mark.parametrize(
    ("dtype", "autocast", "dropout"),
    list(itertools.product((torch.float32, torch.bfloat16), (False, True), (0.05, 0.0))),
)
def test_an_activation_reaches_the_linears_folded_and_matches_peft(leading, dtype, autocast, dropout, peft_calls):
    layer = _adapted(dtype, lora_dropout=dropout)
    x = torch.randn(*leading, IN_FEATURES, generator=torch.Generator().manual_seed(3)).to(dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        assert _linear_input_dims(layer, x.clone()) == [2, 2, 2]
    _compare(layer, x, autocast=autocast, peft_calls=peft_calls, expect_peft_calls=0, leaf=False)


@pytest.mark.parametrize(
    "overrides", [{"bias": True}, {"lora_bias": True, "bias": True}, {"use_rslora": True}], ids=str
)
@pytest.mark.parametrize("leading", [(2, 5), (2, 3, 5)], ids=str)
@pytest.mark.parametrize("autocast", [False, True])
def test_a_folded_activation_matches_peft_under_a_bias(overrides, leading, autocast, peft_calls):
    overrides = dict(overrides)
    layer = _adapted(bias=overrides.pop("bias", False), **overrides)
    x = torch.randn(*leading, IN_FEATURES, generator=torch.Generator().manual_seed(3)).bfloat16()
    assert _linear_input_dims(layer, x.clone()) == [2, 2, 2]
    _compare(layer, x, autocast=autocast, peft_calls=peft_calls, expect_peft_calls=0, leaf=False)


def _transposed(layer, x):
    return x.transpose(0, 1), False


def _grad_leaf(layer, x):
    return x, True


def _matrix(layer, x):
    return x[0], False


def _base_subclass(layer, x):
    layer.base_layer.__class__ = type("LocalLinear", (nn.Linear,), {})
    return x, False


def _base_instance_forward(layer, x):
    layer.base_layer.forward = types.MethodType(nn.Linear.forward, layer.base_layer)
    return x, False


@pytest.mark.parametrize("change", [_transposed, _grad_leaf, _matrix, _base_subclass, _base_instance_forward])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("autocast", [False, True])
def test_other_inputs_and_base_layers_keep_their_shape_and_match_peft(change, bias, autocast, peft_calls):
    """An input whose fold would copy it, a leaf autocast casts once, a matrix, and a base layer that is not a plain
    ``nn.Linear``."""
    layer = _adapted(torch.float32, bias=bias)
    x, leaf = change(layer, _input(torch.float32))
    probe = x.clone().requires_grad_() if leaf else x.clone()
    assert probe.is_contiguous() == (change is not _transposed)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        assert _linear_input_dims(layer, probe) == [x.dim()] * 3
    _compare(layer, x, autocast=autocast, peft_calls=peft_calls, expect_peft_calls=0, leaf=leaf)


def test_bf16_adapters_and_disabled_input_cast_match_peft(peft_calls):
    layer = _adapted()
    x = _input(torch.bfloat16)
    with disable_input_dtype_casting(layer):
        _compare(layer, x, autocast=True, peft_calls=peft_calls, expect_peft_calls=0)
    layer.to(torch.bfloat16)
    _compare(layer, x, autocast=False, peft_calls=peft_calls, expect_peft_calls=0)


def test_dropout_draws_the_mask_peft_draws(peft_calls):
    layer = _adapted(torch.float32)
    x = _input(torch.float32)
    torch.manual_seed(7)
    first = layer(x)
    torch.manual_seed(8)
    assert not torch.equal(layer(x), first), "dropout is not live, so the generator comparison shows nothing"
    assert not peft_calls


def _two_adapters(layer):
    layer.update_layer("second", 8, 16, config=LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05))
    nn.init.normal_(layer.lora_B["second"].weight, std=0.3)
    layer.set_adapter(["default", "second"])
    return {}


def _merged(layer):
    layer.float().merge()
    return {}


def _disabled(layer):
    layer.enable_adapters(False)
    return {}


def _mixed_batch(layer):
    layer.eval()
    return {"adapter_names": ["default", "__base__"]}


def _absent_adapter(layer):
    layer._active_adapter = ["absent"]
    return {}


def _no_adapter(layer):
    layer._active_adapter = []
    return {}


def _subclass(layer):
    layer.__class__ = type("QuantizedLinear", (LoraLinear,), {})
    return {}


@pytest.mark.parametrize(
    "change", [_two_adapters, _merged, _disabled, _mixed_batch, _absent_adapter, _no_adapter, _subclass]
)
def test_each_other_adapter_state_runs_pefts_forward(change, peft_calls):
    layer = _adapted(torch.float32)
    kwargs = change(layer)
    x = _input(torch.float32)
    want = _STOCK(layer, x, **kwargs)
    del peft_calls[:]
    torch.manual_seed(7)
    got = layer(x, **kwargs)
    assert peft_calls == [layer]
    torch.manual_seed(7)
    assert torch.equal(got, _STOCK(layer, x, **kwargs))
    assert want.shape == got.shape


def test_dora_runs_pefts_forward(peft_calls):
    layer = _adapted(torch.float32, use_dora=True, lora_dropout=0.0)
    x = _input(torch.float32)
    got = layer(x)
    assert peft_calls == [layer]
    assert torch.equal(got, _STOCK(layer, x))


def test_a_changed_adapter_state_is_read_at_the_next_call(peft_calls):
    layer = _adapted(torch.float32, lora_dropout=0.0)
    x = _input(torch.float32)

    def paths_agree(expect_peft_calls):
        del peft_calls[:]
        got = layer(x)
        assert len(peft_calls) == expect_peft_calls
        assert torch.equal(got, _STOCK(layer, x))
        return got

    paths_agree(0)
    layer.merge()
    paths_agree(1)
    layer.unmerge()
    plain = paths_agree(0)  # read after the unmerge, which does not give back the bits of the base weight
    layer.enable_adapters(False)
    assert torch.equal(paths_agree(1), layer.base_layer(x))
    layer.enable_adapters(True)
    layer.scale_layer(2.0)
    assert not torch.equal(paths_agree(0), plain)
    layer.unscale_layer()
    assert torch.equal(paths_agree(0), plain)

    layer.update_layer("second", 8, 16, config=LoraConfig(r=8, lora_alpha=16))
    nn.init.normal_(layer.lora_B["second"].weight, std=0.3)
    layer.set_adapter("second")
    assert not torch.equal(paths_agree(0), plain)
    layer.set_adapter(["default", "second"])
    paths_agree(1)
    layer.delete_adapter("second")
    assert torch.equal(paths_agree(0), plain)


def test_a_copy_runs_its_own_adapter_and_hooks_still_fire(peft_calls):
    layer = _adapted(torch.float32, lora_dropout=0.0)
    x = _input(torch.float32)
    twin = copy.deepcopy(layer)
    nn.init.normal_(twin.lora_B["default"].weight, std=0.3)
    assert not torch.equal(twin(x), layer(x))
    assert torch.equal(twin(x), _STOCK(twin, x))

    seen = []
    for module in (layer.base_layer, layer.lora_A["default"], layer.lora_B["default"], layer.lora_dropout["default"]):
        module.register_forward_hook(lambda module, args, output: seen.append(module))
    layer(x)
    assert len(seen) == 4
    assert not peft_calls


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
