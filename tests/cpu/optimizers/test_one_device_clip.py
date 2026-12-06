#!/usr/bin/env python
"""With no parallel mode, the clip hands torch's own coefficient to AdamWBF16, and the step equals torch's
clip-then-step bit for bit. Every case the hand-off cannot prove equal runs the clip accelerate installed."""

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, torch_clip_coefficient

_BF16, _FP32 = torch.bfloat16, torch.float32
_STEPS = 4


class _OneDeviceTrainer(GradientClippingMixin):
    def __init__(self, optimizer, scaler=None):
        self.optimizer = optimizer
        self.base_calls = 0
        self.accelerator = SimpleNamespace(clip_grad_norm_=self._accelerate_clip, scaler=scaler)
        self._install_one_device_clip()

    def _accelerate_clip(self, parameters, max_norm, norm_type=2):
        self.base_calls += 1
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)


def _params(dtypes: tuple[torch.dtype, ...], seed: int = 0) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(seed)
    return [nn.Parameter(torch.randn(8, 4, generator=generator).to(dtype)) for dtype in dtypes]


def _fill_grads(params: list[nn.Parameter], step: int, scale: float = 3.0) -> None:
    generator = torch.Generator().manual_seed(100 + step)
    for p in params:
        if p.requires_grad:
            p.grad = (torch.randn(p.shape, generator=generator) * scale).to(p.dtype)


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and torch.equal(left.isnan(), right.isnan())
        and torch.equal(left.nan_to_num(), right.nan_to_num())
    )


def _assert_same_training_state(optimizer: AdamWBF16, reference: AdamWBF16) -> None:
    got, want = optimizer.param_groups[0]["params"], reference.param_groups[0]["params"]
    for p, ref in zip(got, want, strict=True):
        assert _same_bits(p.detach(), ref.detach())
        for key in ("exp_avg", "exp_avg_sq"):
            assert _same_bits(optimizer.state[p][key], reference.state[ref][key]), key
        assert optimizer.state[p]["step"] == reference.state[ref]["step"]


@pytest.mark.parametrize(
    "dtypes",
    [(_BF16, _BF16, _BF16), (_FP32, _FP32, _FP32), (_BF16, _FP32, _BF16)],
    ids=["bf16", "fp32", "bf16 with fp32"],
)
@pytest.mark.parametrize("max_norm", [0.5, 1, 1e6], ids=["clips", "an int limit", "does not clip"])
@pytest.mark.parametrize("norm_type", [2, 1, math.inf], ids=["l2", "l1", "inf"])
def test_the_step_after_the_deferred_scale_equals_torch_clip_then_step(dtypes, max_norm, norm_type):
    params, twins = _params(dtypes), _params(dtypes)
    optimizer, reference = AdamWBF16(_named(params), lr=1e-2), AdamWBF16(_named(twins), lr=1e-2)
    trainer = _OneDeviceTrainer(optimizer)

    for step in range(_STEPS):
        _fill_grads(params, step)
        _fill_grads(twins, step)
        unscaled = [p.grad.clone() for p in params]

        want_coefficient = torch_clip_coefficient(
            max_norm, torch.nn.utils.get_total_norm([p.grad for p in twins], norm_type)
        )
        want_norm = torch.nn.utils.clip_grad_norm_(twins, max_norm, norm_type=norm_type)
        norm = trainer.accelerator.clip_grad_norm_(iter(params), max_norm, norm_type)

        assert _same_bits(norm, want_norm)
        assert all(torch.equal(p.grad, before) for p, before in zip(params, unscaled, strict=True))
        assert torch.equal(optimizer._grad_scale, want_coefficient.float().reshape(()))
        if isinstance(max_norm, float) and max_norm < 1:
            assert optimizer._grad_scale < 1, "premise: the clip is active"
            assert any(not torch.equal(p.grad, twin.grad) for p, twin in zip(params, twins, strict=True))

        optimizer.step()
        reference.step()
        _assert_same_training_state(optimizer, reference)
    assert trainer.base_calls == 0


def test_the_coefficient_is_the_one_torch_multiplies_by():
    """``torch_clip_coefficient`` repeats two lines of ``clip_grads_with_norm_``; a torch bump that edits them fails
    here."""
    for dtype in (_BF16, _FP32):
        for max_norm in (0.5, 3, 1e6):
            params = _params((dtype, dtype))
            _fill_grads(params, 0)
            unscaled = [p.grad.clone() for p in params]
            norm = torch.nn.utils.get_total_norm(unscaled)
            torch.nn.utils.clip_grads_with_norm_(params, max_norm, norm)
            coefficient = torch_clip_coefficient(max_norm, norm)
            assert coefficient.dtype == norm.dtype == dtype
            for p, before in zip(params, unscaled, strict=True):
                assert torch.equal(p.grad, before.mul_(coefficient))


def test_frozen_parameters_and_parameters_without_gradients_do_not_block_the_hand_off():
    params, twins = _params((_BF16,) * 4), _params((_BF16,) * 4)
    for group in (params, twins):
        group[0].requires_grad_(False)
    optimizer, reference = AdamWBF16(_named(params[1:]), lr=1e-2), AdamWBF16(_named(twins[1:]), lr=1e-2)
    trainer = _OneDeviceTrainer(optimizer)

    for step in range(_STEPS):
        for group in (params, twins):
            _fill_grads(group, step)
            group[2].grad = None if step % 2 else group[2].grad
        want_norm = torch.nn.utils.clip_grad_norm_(twins, 0.5)
        assert _same_bits(trainer.accelerator.clip_grad_norm_(params, 0.5), want_norm)
        assert optimizer._grad_scale is not None
        optimizer.step()
        reference.step()
        _assert_same_training_state(optimizer, reference)
    assert trainer.base_calls == 0


def test_a_nan_gradient_gives_the_nan_coefficient_of_torch():
    """Torch's clip then writes NaN into every gradient. The deferred scale does the same inside the step."""
    params, twins = _params((_BF16, _BF16)), _params((_BF16, _BF16))
    optimizer, reference = AdamWBF16(_named(params), lr=1e-2), AdamWBF16(_named(twins), lr=1e-2)
    trainer = _OneDeviceTrainer(optimizer)
    for group in (params, twins):
        _fill_grads(group, 0)
        group[0].grad[0, 0] = math.nan

    want_norm = torch.nn.utils.clip_grad_norm_(twins, 0.5)
    norm = trainer.accelerator.clip_grad_norm_(params, 0.5)

    assert norm.isnan() and want_norm.isnan() and optimizer._grad_scale.isnan()
    optimizer.step()
    reference.step()
    _assert_same_training_state(optimizer, reference)
    assert all(p.isnan().all() for p in params), "premise: the NaN reached every weight on both sides"


def test_zero_grad_drops_a_scale_that_no_step_used():
    params = _params((_BF16, _BF16))
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _OneDeviceTrainer(optimizer)
    _fill_grads(params, 0)
    trainer.accelerator.clip_grad_norm_(params, 0.5)
    assert optimizer._grad_scale is not None
    optimizer.zero_grad()
    assert optimizer._grad_scale is None


def _float64(params):
    for p in params:
        p.data = p.data.double()
    return AdamWBF16(_named(params), lr=1e-2), None


class _TensorSubclass(torch.Tensor):
    pass


def _subclass(params):
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    return optimizer, lambda: setattr(params[0], "grad", params[0].grad.as_subclass(_TensorSubclass))


_KEPT_CASES = {
    "another optimizer": lambda params: (torch.optim.AdamW(params, lr=1e-2), None),
    "no optimizer": lambda params: (None, None),
    "float64 gradients": _float64,
    "a gradient of a tensor subclass": _subclass,
    "an optimizer that steps fewer parameters": lambda params: (AdamWBF16(_named(params[:1]), lr=1e-2), None),
}


@pytest.mark.parametrize("case", list(_KEPT_CASES))
def test_any_other_case_runs_the_clip_accelerate_installed(case):
    params, twins = _params((_FP32, _FP32)), _params((_FP32, _FP32))
    optimizer, change_grads = _KEPT_CASES[case](params)
    _, change_twin_grads = _KEPT_CASES[case](twins)
    trainer = _OneDeviceTrainer(optimizer)
    _fill_grads(params, 0)
    _fill_grads(twins, 0)
    for change in (change_grads, change_twin_grads):
        if change is not None:
            change()

    want_norm = torch.nn.utils.clip_grad_norm_(twins, 0.5)
    norm = trainer.accelerator.clip_grad_norm_(iter(params), 0.5)

    assert trainer.base_calls == 1
    assert _same_bits(norm, want_norm)
    assert getattr(optimizer, "_grad_scale", None) is None
    for p, twin in zip(params, twins, strict=True):
        assert _same_bits(p.grad, twin.grad), "the gradients were not scaled in place"


def test_a_grad_scaler_keeps_the_clip_accelerate_installed():
    """Accelerate unscales the gradients inside its clip, so the norm of the unscaled ones is its to take."""
    params = _params((_BF16, _BF16))
    optimizer = AdamWBF16(_named(params), lr=1e-2)
    trainer = _OneDeviceTrainer(optimizer, scaler=object())
    _fill_grads(params, 0)
    trainer.accelerator.clip_grad_norm_(params, 0.5)
    assert trainer.base_calls == 1 and optimizer._grad_scale is None


def test_no_gradient_at_all_returns_what_torch_returns():
    params = _params((_BF16, _BF16))
    trainer = _OneDeviceTrainer(AdamWBF16(_named(params), lr=1e-2))
    norm = trainer.accelerator.clip_grad_norm_(params, 0.5)
    assert trainer.base_calls == 1
    assert _same_bits(norm, torch.nn.utils.clip_grad_norm_(params, 0.5))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
