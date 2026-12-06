#!/usr/bin/env python
"""Token rows reach TRL's SFT collator as int64 arrays of the columns it reads, and the batch stays the one that list
rows give."""

import types

import numpy as np
import pytest
import torch
from datasets import Dataset, Features, List, Value
from torch.utils.data import DataLoader
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling as TRLDataCollatorForLanguageModeling

from halo.data.collators.packing import DataCollatorWithFlattening
from halo.data.collators.padded import DataCollatorForLanguageModelingWithVarlen
from halo.trainers.loop.dataloaders import DataParallelLoaderMixin

_ROW_LENGTHS = (7, 3, 7, 1, 12, 5)


class _Base:
    def __init__(self, collator, strategy="random"):
        self.data_collator = collator
        self.args = types.SimpleNamespace(train_sampling_strategy=strategy)

    def _remove_unused_columns(self, dataset, description=None):
        return dataset


class _Trainer(DataParallelLoaderMixin, _Base):
    pass


def _token_rows(labels: bool = True, ids_dtype: str = "int32") -> Dataset:
    generator = torch.Generator().manual_seed(0)
    rows = {"input_ids": [], "attention_mask": []}
    for length in _ROW_LENGTHS:
        rows["input_ids"].append(torch.randint(0, 50_000, (length,), generator=generator).tolist())
        rows["attention_mask"].append([1] * length)
    features = {"input_ids": List(Value(ids_dtype)), "attention_mask": List(Value("int8"))}
    if labels:
        rows["labels"] = [[-100, *ids[1:]] for ids in rows["input_ids"]]
        features["labels"] = List(Value("int32"))
    return Dataset.from_dict(rows, features=Features(features))


def _batches(dataset, collator, batch_size: int, num_workers: int) -> list[dict]:
    return list(DataLoader(dataset, batch_size=batch_size, collate_fn=collator, num_workers=num_workers))


@pytest.mark.parametrize(
    "collator_cls", [TRLDataCollatorForLanguageModeling, DataCollatorForLanguageModelingWithVarlen]
)
@pytest.mark.parametrize("labels", [True, False])
@pytest.mark.parametrize("num_workers", [0, 2])
def test_array_rows_collate_to_the_batch_of_list_rows(collator_cls, labels, num_workers):
    collator = collator_cls(pad_token_id=0)
    dataset = _token_rows(labels=labels)
    view = _Trainer(collator)._remove_unused_columns(dataset, description="training")

    assert view.format["type"] == "numpy"
    assert view.format["columns"] == (["input_ids", "labels"] if labels else ["input_ids"])
    assert isinstance(view[0]["input_ids"], np.ndarray)
    assert "attention_mask" not in view[0]
    assert dataset.format["type"] is None

    for batch_size in (1, 3):
        expected = _batches(dataset, collator, batch_size, num_workers)
        actual = _batches(view, collator, batch_size, num_workers)
        assert len(actual) == len(expected) > 0
        for got, want in zip(actual, expected, strict=True):
            assert list(got) == list(want)
            for key, value in want.items():
                if isinstance(value, torch.Tensor):
                    assert got[key].dtype == value.dtype, key
                    assert torch.equal(got[key], value), key
                else:
                    assert got[key] == value, key


def test_array_rows_copy_no_warning_into_the_batch(recwarn):
    collator = TRLDataCollatorForLanguageModeling(pad_token_id=0)
    view = _Trainer(collator)._remove_unused_columns(_token_rows())
    collator([view[0], view[1]])
    assert not recwarn.list


def test_other_collators_and_row_readers_keep_list_rows(subtests):
    trl = TRLDataCollatorForLanguageModeling(pad_token_id=0)
    cases = {
        "no collator": (_Trainer(None), _token_rows()),
        "a collator that reads other columns": (
            _Trainer(DataCollatorWithFlattening(tokenizer=None)),
            _token_rows(),
        ),
        "padding-free rows": (
            _Trainer(TRLDataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)),
            _token_rows(),
        ),
        "position ids from seq_lengths": (
            _Trainer(TRLDataCollatorForLanguageModeling(pad_token_id=0, return_position_ids=True)),
            _token_rows(),
        ),
        "the length-grouped sampler": (_Trainer(trl, strategy="group_by_length"), _token_rows()),
        "a format the caller set": (_Trainer(trl), _token_rows().with_format("torch")),
        "rows that are not integer lists": (
            _Trainer(trl),
            Dataset.from_dict({"input_ids": ["a b", "c"]}),
        ),
        "rows without input_ids": (_Trainer(trl), Dataset.from_dict({"labels": [[1, 2], [3]]})),
    }
    assert cases
    for name, (trainer, dataset) in cases.items():
        with subtests.test(name):
            assert trainer._remove_unused_columns(dataset) is dataset


def test_a_subclass_with_its_own_torch_call_keeps_list_rows():
    class _ReadsMore(TRLDataCollatorForLanguageModeling):
        def torch_call(self, examples):
            return super().torch_call(examples) | {"mask_rows": [example["attention_mask"] for example in examples]}

    dataset = _token_rows()
    assert _Trainer(_ReadsMore(pad_token_id=0))._remove_unused_columns(dataset) is dataset


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
