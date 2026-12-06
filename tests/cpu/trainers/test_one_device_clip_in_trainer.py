#!/usr/bin/env python
"""A run on one device with AdamWBF16 defers the clip scale to the optimizer step, and ends on the weights that
torch's clip-then-step gives."""

import pytest
import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl import SFTConfig

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import OFFLINE_VOCAB, make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config

_STEPS = 6


def _trainer(output_dir, *, bf16_optimizer: bool) -> DistributedSFTTrainer:
    torch.manual_seed(0)
    vocab = len(OFFLINE_VOCAB)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=vocab,
            pad_token_id=0,
            eos_token_id=1,
        )
    )
    rows = [[3 + (i + j) % (vocab - 3) for j in range(16)] for i in range(32)]
    args = SFTConfig(
        output_dir=str(output_dir),
        use_cpu=True,
        bf16=False,
        max_length=16,
        per_device_train_batch_size=2,
        max_steps=_STEPS,
        max_grad_norm=0.05,
        learning_rate=1e-2,
        lr_scheduler_type="constant",
        logging_steps=1,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        seed=7,
    )
    return DistributedSFTTrainer(
        model=model,
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        bf16_optimizer=bf16_optimizer,
    )


def _train(trainer, monkeypatch) -> tuple[list[torch.Tensor], list[float], list[torch.Tensor]]:
    scales = []
    stock = AdamWBF16.defer_grad_scale

    def defer_grad_scale(self, scale):
        scales.append(scale.detach().clone())
        return stock(self, scale)

    monkeypatch.setattr(AdamWBF16, "defer_grad_scale", defer_grad_scale)
    trainer.train()
    weights = [param.detach().clone() for param in trainer.model.parameters()]
    norms = [log["grad_norm"] for log in trainer.state.log_history if "grad_norm" in log]
    return weights, norms, scales


def test_a_one_device_run_defers_the_scale_and_ends_on_the_weights_of_the_torch_clip(tmp_path, monkeypatch):
    deferring = _trainer(tmp_path / "deferred", bf16_optimizer=True)
    assert "clip_grad_norm_" in vars(deferring.accelerator), "premise: the one-device clip is installed"
    weights, norms, scales = _train(deferring, monkeypatch)
    assert len(scales) == _STEPS
    assert all(scale < 1 for scale in scales), "premise: every step clips"

    reference = _trainer(tmp_path / "torch", bf16_optimizer=True)
    del reference.accelerator.clip_grad_norm_  # Back to the clip of accelerate, which calls torch's.
    want_weights, want_norms, reference_scales = _train(reference, monkeypatch)
    assert reference_scales == []

    assert norms == want_norms and len(norms) == _STEPS
    assert all(torch.equal(got, want) for got, want in zip(weights, want_weights, strict=True))


def test_another_optimizer_keeps_the_gradients_scaled_in_place(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, bf16_optimizer=False)
    _, norms, scales = _train(trainer, monkeypatch)
    assert scales == [] and len(norms) == _STEPS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
