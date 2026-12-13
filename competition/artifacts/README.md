# Artifacts for `opt-hf`

These files back the numbers in `competition/submission.yaml` on this branch. The reference row of this entry is `qwen3-4b-data-processing-cpu16`.

Each file is a copy of a file that a measurement job wrote. I changed no number. The section "Changes to the copies" lists what differs from the stored files.

## Facts of the runs

- Kit: `scripts/benchmarks/reference/compare.py` of the repository. The kit wrote each `*.result.json` and each `*.report.txt`.
- Base commit: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Head commit of the data-processing and tokenization jobs: `362afec9d929448dc6e0ecbaf88d89afd1a56dda`.
- Each `result.json` holds `kit_modified: false`, `head.modified: false` and `verdict.pass: true`.
- Host: HuggingFace Jobs, CPU only. Each job log starts with the line `KERNEL 6.12.115-140.210.amzn2023.x86_64 NPROC 16 CPU AMD EPYC 7R13 Processor`.
- One job ran the eight data-processing rows on one machine. I ran three such jobs. Each job log ends with the id of its HuggingFace job.
  - `data-processing/job-1-manifest/`: stored run `speedup-v7-hf-5x`, job `6b12f29fdccc34da944e5876`. The manifest takes its result block.
  - `data-processing/job-2/`: stored run `speedup-v7-hf-5x-b`, job `6b1314a5dccc34da944ee028`.
  - `data-processing/job-3/`: stored run `speedup-v7-hf-5x-c`, job `6b1314a55f905d980056cc4a`.
- `tokenization/`: stored run `tok-v7-hf-5x` (seven rows, job `6b12bec35f905d9800558fea`) and `tok-v7-hf-5x-spark` (the row muse-spark-open, job `6b12ef32dccc34da944e483a`).
- `history/`: stored run `speedup-v6-hf-5x` (head `06e63bd3` against the base, job `6b12668d9a452457e186f045`) and `dp-v7-iso` (head `362afec9` against `06e63bd3` in one job, job `6b12fe625f905d9800566a6d`).
- `training-step/`: one session on a rented machine with one NVIDIA H200 (143,771 MiB), inside the image `halo:hopper-1.3.0`. Head `94bbab2034858dde11de3632c8bcf095407470cf`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, tree with 0 changed files, kit not modified (`session.log.txt`, `qwen3-4b-sft-1gpu.result.json`).

## Where each number of the manifest is

| Number in the manifest | File in this folder | How to read it |
|---|---|---|
| `result.baseline` 2401.1, `result.value` 22416.5, `result.points` (whole sample) | `data-processing/job-1-manifest/qwen3-4b-data-processing-cpu16.report.txt` | Block `result:`, lines `baseline:` and `value:`. The table line `whole sample` shows the same two numbers. The five repeats of each side are in `qwen3-4b-data-processing-cpu16.result.json`, `points[0].base_repeats` and `points[0].head_repeats`. |
| `result.repeats` 5, `result.metric`, `result.unit` | the same report | Block `result:`, lines `repeats:`, `metric:`, `unit:`. |
| `result.conditions` (gain, seconds from launch to exit, seconds saved, warm-up ratio, CPU seconds) | the same report | Block `result:`, field `conditions:`. The manifest holds this text word for word. |
| Title and `notes`: three jobs, ratios 9.34, 9.60, 8.82 | `data-processing/job-1-manifest/`, `job-2/`, `job-3/`, file `qwen3-4b-data-processing-cpu16.report.txt` in each | Column `speedup` of the line `whole sample`: 9.336, 9.602, 8.821. The ratio before rounding is `verdict.gain` in each `qwen3-4b-data-processing-cpu16.result.json`: 9.336023313158485, 9.601742238105876, 8.821161825726142. Base and head rows/s of the three jobs: 2,401.1 to 22,416.5; 2,326.3 to 22,336.4; 2,351.9 to 20,746.9. |
| Title and `notes`: tokenization row of the same model, 7.54 times | `tokenization/qwen3-4b-tokenization-cpu16.report.txt` | Column `speedup` of the line `whole sample`: 7.542 (1,148,161.6 to 8,659,235.0 text-tokens/s). |
| `notes`: all eight tokenization rows, 4.09 to 7.54 times | `tokenization/*.report.txt` (eight files) | Column `speedup` of the line `whole sample` in each file. The lowest is gemma4-26b-a4b (4.088), the highest is qwen3-4b (7.542). |
| `notes`: the seven other data-processing rows in the job of the manifest (ratio and rows/s of each) | `data-processing/job-1-manifest/*.report.txt` (eight files) | Line `whole sample` of each file: base rows/s, head rows/s, speedup. |
| `notes`: the earlier head `06e63bd3` measured 10.85 times on the qwen3-4b row in another job | `history/earlier-head-06e63bd3.job.log.txt` | Report of the row `qwen3-4b-data-processing-cpu16`: line `whole sample`, speedup 10.849 (1,668.6 to 18,102.8 rows/s). |
| `notes`: a direct comparison of the two heads in one job shows no difference outside noise | `history/head-362afec9-against-06e63bd3.job.log.txt` and `history/head-362afec9-against-06e63bd3/*.report.txt` | First line of each report: `base 06e63bd3a448, head 362afec9d929`. Each line `whole sample` ends with `(within noise)` and has speedup 1.000. |
| `base_commit`, head `362afec9`, "same kit", "all checks passed on every repeat" | `data-processing/job-1-manifest/qwen3-4b-data-processing-cpu16.result.json` | Fields `base_commit`, `head_commit`, `kit_modified`, `verdict`. The checks are in the column `checks` of each report. |
| `notes`: training step on `qwen3-4b-sft-1gpu`, gain 1.0374 (+3.74%), baseline 15298.8, value 15871.7 tokens/s/GPU, 100 steps, 3 repeats | `training-step/report-qwen3-4b-sft-1gpu.log.txt` | The kit report starts at the line `qwen3-4b-sft-1gpu: base db5cca3f2f52, head 94bbab203485`. Block `result:` holds `baseline:`, `value:`, `repeats:` and the gain in `conditions:`. |
| `notes`: speedup by point (1.169, 1.012, 1.116, 1.000, 1.036, 1.000, 1.018, 1.000, 1.000), four points within noise, seq 32k does not fit | the same file | Table of ten lines under the header `point  base tokens/s/GPU  head tokens/s/GPU  speedup`. A line that ends with `(within noise)` counts as 1.000. |
| `notes`: peak memory is equal on every point | the same file | Columns `base GiB` and `head GiB` of the same table. |
| The repeats of each point of the training-step row | `training-step/qwen3-4b-sft-1gpu.result.json` | `points[i].base_repeats` and `points[i].head_repeats`; `verdict.gain` is 1.0374480564668067. |

## What is not in this folder

- The row `qwen3-4b-sft-lora-1gpu` is not complete. Its run reached the time limit of 16,200 s (`training-step/session.log.txt`: `END run-qwen3-4b-sft-lora-1gpu exit 124`), so the kit wrote no `result.json`. `training-step/report-qwen3-4b-sft-lora-1gpu.incomplete.log.txt` is the log of the report step, which ends with "result.json does not exist". The manifest states no number for this row.
- `limitations` (i) of the manifest quotes a diagnostic at the earlier head `06e63bd3` (2.39, 2.40, 4.44, 3.65, 2.33, 1.86 times). The manifest says it is not a kit result. No file for it is here.
- `limitations` (a) and (j) quote test counts and a profile. No file for them is here.
- The launch logs and the output folders of each launch are not here (about 150 KB for each launch).

## Changes to the copies

- A stored log `<name>.log` has the name `<name>.log.txt` here. The job logs have the name `job.log.txt` in the folder of their job.
- In the four files of `training-step/` I replaced the home folder of the rented machine with `[REDACTED]` (159 places, in paths only). Nothing else differs.
- All other files are byte-identical to the stored files.
