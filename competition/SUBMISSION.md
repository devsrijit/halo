# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: modal, lovable
- Team lead: @devsrijit
- Branch of the public fork that holds the final code: opt-nemotron
- Writeup, on Lovable: https://the-record.lovable.app/opt-nemotron (site code: https://github.com/devsrijit/the-record)
- Agent session logs (trajectories): https://huggingface.co/datasets/DevSrijit/halo-trajectories
- Result files behind the numbers: `competition/artifacts/` (its README maps each number to a file)

## What changed and why

This entry is the same change set as our `opt-hf` entry, measured on the row of this track. The change set is not specific to one model.
It holds two optimizations of CPU data preparation, in `halo/data/preprocessed/`, `halo/data/pipeline/` and `halo/model_loading/tokenizer_backend.py`.
A: the packed raw-text bake of `prepare_dataset` makes the same rows with less work. It finds the rows that it keeps before it tokenizes, asks the tokenizer for token ids only, and tokenizes and packs in one pool in one pass, so no filter pass runs and no tokenized copy goes to disk.
It also reads a local Parquet input into memory with pyarrow while the tokenizer loads, and the parent process builds the fast encoder once before the pool forks.
Under the default `tokenizer_backend` `hf`, a document goes to gigatoken's encoder when each of its code points is assigned in Unicode 3.2, and to the HuggingFace tokenizer in every other case. Startup probes, a both-ways check of each document whose length is a multiple of 251, a log line for each fallback and the switch `HALO_GIGATOKEN_TEXT_ENCODE=0` guard that path.
B: the tokenize map of `--mode text` uses the same guarded encoder, and each forked worker takes the map callable from the memory it inherits (new `coordinated_map` option `inherit_callable`). The packed rows and the tokenized rows are identical to the rows of the base commit.

## Result

Rows per second over the whole pinned text sample, on 16 pinned CPUs: 2,713.3 rows/s without the change, 21,819.8 rows/s with it, a gain of 8.0417 (+704.17%).

Reference row `nemotron-3.5-lightning-data-processing-cpu16`, CPU only, 16 map workers on CPUs 0-15, the first 100,000 rows of `HuggingFaceFW/fineweb-edu` `sample/10BT` (the kit's pinned sample), a cold run of the whole sample per launch, one discarded warm-up launch per side, 5 interleaved repeats per side, no seed, base `db5cca3f`, head `362afec9`.
The checks `inputs`, `batch_digests`, `cold_launches` and `whole_launch` passed on every repeat.
The median launch took 54.2 s on the base and 21.1 s on the head, and CPU seconds per pinned CPU and second fell from 0.74 to 0.32.

- Point `whole sample`: 2,713.3 to 21,819.8 rows/s.
- Three independent jobs measured this row: ratios 8.04, 8.61 and 7.85. This result is the job with the median ratio.
- Other data-processing rows in the same job: qwen3-4b 9.34 (2,401 to 22,416 rows/s); mistral-small-4 7.86 (2,673 to 21,004 rows/s); inkling2-small 7.52 (2,560 to 19,257 rows/s); gpt-oss-20b 7.58 (2,770 to 20,986 rows/s); muse-glimmer-30b 7.25 (2,870 to 20,799 rows/s); gemma4-26b-a4b 5.87 (2,645 to 15,533 rows/s); muse-spark-open 7.68 (2,353 to 18,083 rows/s).
- Second optimization (B), the tokenization row of this model at the same head: 6.93 times the text tokens per second (not the category row; all eight tokenization rows: 4.09 to 7.54 times).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

GPUs: 1 (`run.gpus`, the smallest value the manifest takes). The row runs on CPU only, so no GPU type applies.
We measured on HuggingFace Jobs `cpu-xl` (AMD EPYC 7R13, Linux 6.12, 16 CPUs), with the configuration `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`. The command takes about 2 minutes.

## What it builds on

- gigatoken 0.9.0 (https://pypi.org/project/gigatoken/): the Rust BPE encoder that the Halo image ships as an optional tokenizer backend. This work calls it under the default `hf` backend, behind a guard.

## Limits

- The token ids of the fast path match the HuggingFace tokenizer in tests, not by a proof: every Unicode code point in 19 contexts, the whole 100,000-document sample for eight tokenizers, and 20,000 to 34,000 adversarial texts for each tokenizer show no difference behind the guard.
  The two encoders differ on 4,822 code points that Unicode 3.2 does not assign; the guard sends each document with one of them to the HuggingFace tokenizer (0.47 percent of the sample).
- The ratio depends on the host. Three jobs on hosts of one CPU model gave different ratios for this row, because the speed of the base and of the head do not move by the same factor. A rule written down before the second and third job picked the median job.
- Part of the gain comes from the shipped gigatoken library, not from new code. On one host, the base with only the gigatoken backend gave 2.39 times (qwen3-4b row) and 2.40 times (nemotron row); this change set against that gave 4.44 and 3.65 times, and with the fast encoder off 2.33 and 1.86 times. That diagnostic ran at the earlier head 06e63bd3 and is not a kit result.
- The one-pass path runs only for a packed text bake that appends an EOS token to a string column. Chat, VLM and no-EOS bakes take the two-stage path of the base, with the early row filter and the ids-only request where they apply, and log why.
- The in-memory read runs only for an existing local `.parquet` file. A glob, a URL, a folder, another format, an unreadable or empty file and a file above the RAM budget load through datasets as on the base. Under the spawn start method each worker gets a pickled copy of the table, which is slower than the memory-mapped copy of datasets.
- The bake no longer writes the intermediate tokenized copy with `attention_mask`. The rows, the schema, `dataset_info.json` and the metadata stamp equal the base, but `_fingerprint` in `state.json` differs.
- The gain is in CPU data preparation only. All numbers come from HuggingFace Jobs. Modal (gVisor) measured only the first changes of A, not the in-memory read, the single encoder build or B. Nothing ran on the CPUs of a B200 node.
- After the in-memory read, the serial load before the first operation is about 45 percent of the clocked time of one bake (1.7 to 1.9 s of 4.0 to 4.4 s on the qwen3-4b row). A profile found no single change there worth its risk.
- The submitted branch head (94bbab20 plus the manifest commit) also holds changes to the training step. We measured those on the Qwen3-4B rows only (track `opt-hf`), not on this model. This row ran at head 362afec9, an ancestor of that head with identical data-preparation files.

## Acknowledgment

- Rules read and accepted by: @devsrijit, 2026-12-02
