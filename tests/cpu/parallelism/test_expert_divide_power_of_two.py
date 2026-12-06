#!/usr/bin/env python
"""The expert divide of a single EP group takes one ``_foreach_div_`` when the divisor is a power of two. For those
divisors a true divide and a multiply by the reciprocal give the same bits for every bf16 value, so the choice of
kernel cannot move a gradient."""

import pytest
import torch

from halo.trainers.parallelism import grad_sync
from halo.trainers.parallelism.grad_sync import divide_expert_grads_

_POWERS_OF_TWO = (1, 2, 4, 8, 16, 64, 256, 1024)
_OTHERS = (3, 5, 6, 7, 12)


def _every_bf16_value() -> torch.Tensor:
    return torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)


def _same_values(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Equal bits wherever the value is a number, and NaN in the same places."""
    numbers = ~left.isnan()
    return torch.equal(left.isnan(), right.isnan()) and torch.equal(
        left.view(torch.int16)[numbers], right.view(torch.int16)[numbers]
    )


def _forms(values: torch.Tensor, divisor: int) -> dict[str, torch.Tensor]:
    wide = values.float()
    return {
        "true divide in fp32, then round": (wide / divisor).bfloat16(),
        "reciprocal multiply in fp32, then round": (wide * (1.0 / divisor)).bfloat16(),
        "true divide in bf16": values / divisor,
        "reciprocal multiply in bf16": values * torch.tensor(1.0 / divisor, dtype=torch.bfloat16),
        "div_ on the tensor": values.clone().div_(divisor),
    }


@pytest.mark.parametrize("divisor", _POWERS_OF_TWO)
def test_every_bf16_value_divides_to_the_same_bits_in_each_form(divisor):
    values = _every_bf16_value()
    assert values.numel() == 65_536 and values.view(torch.int16).unique().numel() == 65_536
    forms = _forms(values, divisor)
    in_place = [values.clone()]
    torch._foreach_div_(in_place, divisor)
    forms["_foreach_div_"] = in_place[0]
    want = forms["true divide in fp32, then round"]
    for name, got in forms.items():
        assert _same_values(got, want), name


@pytest.mark.parametrize("divisor", _POWERS_OF_TWO)
def test_fp32_values_divide_to_the_same_bits_in_both_forms(divisor):
    generator = torch.Generator().manual_seed(divisor)
    bits = torch.randint(-(2**31), 2**31, (1 << 20,), generator=generator, dtype=torch.int64).to(torch.int32)
    values = bits.view(torch.float32)
    assert _same_fp32(values / divisor, values * (1.0 / divisor))


def _same_fp32(left: torch.Tensor, right: torch.Tensor) -> bool:
    numbers = ~left.isnan()
    return torch.equal(left.isnan(), right.isnan()) and torch.equal(
        left.view(torch.int32)[numbers], right.view(torch.int32)[numbers]
    )


@pytest.mark.parametrize("divisor", _OTHERS)
def test_another_divisor_rounds_some_fp32_value_apart(divisor):
    """Premise of the rule: the two forms differ here, so these divisors keep the per-tensor ``div_``."""
    values = torch.randn(1 << 16, generator=torch.Generator().manual_seed(divisor))
    assert not _same_fp32(values / divisor, values * (1.0 / divisor))


class _Shard(torch.Tensor):
    """Stands for a tensor type that ``_foreach`` ops refuse, such as a DTensor."""


def _grads(seed: int = 0) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    dtypes = (torch.bfloat16, torch.bfloat16, torch.float32)
    return [torch.randn(16, 4, generator=generator).to(dtype) for dtype in dtypes]


@pytest.fixture
def foreach_calls(monkeypatch):
    calls = []
    stock = torch._foreach_div_

    def foreach_div_(tensors, divisor):
        calls.append(len(tensors))
        return stock(tensors, divisor)

    monkeypatch.setattr(grad_sync.torch, "_foreach_div_", foreach_div_)
    return calls


@pytest.mark.parametrize("divisor", (*_POWERS_OF_TWO, *_OTHERS))
def test_the_divide_gives_what_div_on_each_tensor_gives(divisor, foreach_calls):
    grads, want = _grads(), _grads()
    for grad in want:
        grad.div_(divisor)
    divide_expert_grads_(grads, divisor)
    assert all(got.dtype == ref.dtype and torch.equal(got, ref) for got, ref in zip(grads, want, strict=True))
    assert foreach_calls == ([3] if divisor in _POWERS_OF_TWO else [])


def test_a_tensor_type_that_foreach_refuses_keeps_div_on_each_tensor(foreach_calls):
    grads, want = _grads(), _grads()
    grads[1] = grads[1].as_subclass(_Shard)
    for grad in want:
        grad.div_(8)
    divide_expert_grads_(grads, 8)
    assert all(torch.equal(got, ref) for got, ref in zip(grads, want, strict=True))
    assert foreach_calls == []


def test_no_gradient_makes_no_call(foreach_calls):
    divide_expert_grads_([], 8)
    assert foreach_calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
