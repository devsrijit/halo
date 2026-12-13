# Artifacts for `opt-nemotron`

These files back the numbers in `competition/submission.yaml` on this branch. The reference row of this entry is `nemotron-3.5-lightning-data-processing-cpu16`.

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

## Where each number of the manifest is

| Number in the manifest | File in this folder | How to read it |
|---|---|---|
| `result.baseline` 2713.3, `result.value` 21819.8, `result.points` (whole sample) | `data-processing/job-1-manifest/nemotron-3.5-lightning-data-processing-cpu16.report.txt` | Block `result:`, lines `baseline:` and `value:`. The table line `whole sample` shows the same two numbers. The five repeats of each side are in `nemotron-3.5-lightning-data-processing-cpu16.result.json`, `points[0].base_repeats` and `points[0].head_repeats`. |
| `result.repeats` 5, `result.metric`, `result.unit` | the same report | Block `result:`, lines `repeats:`, `metric:`, `unit:`. |
| `result.conditions` (gain, seconds from launch to exit, seconds saved, warm-up ratio, CPU seconds) | the same report | Block `result:`, field `conditions:`. The manifest holds this text word for word. |
| Title and `notes`: three jobs, ratios 8.04, 8.61, 7.85 | `data-processing/job-1-manifest/`, `job-2/`, `job-3/`, file `nemotron-3.5-lightning-data-processing-cpu16.report.txt` in each | Column `speedup` of the line `whole sample`: 8.042, 8.608, 7.850. The ratio before rounding is `verdict.gain` in each `nemotron-3.5-lightning-data-processing-cpu16.result.json`: 8.041675758236961, 8.608488424875173, 7.849822904368359. Base and head rows/s of the three jobs: 2,713.3 to 21,819.8; 2,636.5 to 22,696.3; 3,008.1 to 23,612.8. |
| Title and `notes`: tokenization row of the same model, 6.93 times | `tokenization/nemotron-3.5-lightning-tokenization-cpu16.report.txt` | Column `speedup` of the line `whole sample`: 6.934 (1,278,551.3 to 8,865,912.4 text-tokens/s). |
| `notes`: all eight tokenization rows, 4.09 to 7.54 times | `tokenization/job.log.txt` (seven rows) and `tokenization/job-muse-spark-open.log.txt` (the eighth row) | The log prints the report of each row after the line `ROW <row> returncode 0`. Read the column `speedup` of each line `whole sample`. The lowest is gemma4-26b-a4b (4.088), the highest is qwen3-4b (7.542). |
| `notes`: the seven other data-processing rows in the job of the manifest (ratio and rows/s of each) | `data-processing/job-1-manifest/job.log.txt` | The log prints the report of each of the eight rows. Read the line `whole sample` under the name of each row. The `result.json` and `report.txt` files of the other rows are in the folder of the `opt-hf` entry of this team. |
| `notes`: the earlier head `06e63bd3` measured 10.85 times on the qwen3-4b row in another job | `history/earlier-head-06e63bd3.job.log.txt` | Report of the row `qwen3-4b-data-processing-cpu16`: line `whole sample`, speedup 10.849 (1,668.6 to 18,102.8 rows/s). |
| `notes`: a direct comparison of the two heads in one job shows no difference outside noise | `history/head-362afec9-against-06e63bd3.job.log.txt` and `history/head-362afec9-against-06e63bd3/*.report.txt` | First line of each report: `base 06e63bd3a448, head 362afec9d929`. Each line `whole sample` ends with `(within noise)` and has speedup 1.000. |
| `base_commit`, head `362afec9`, "same kit", "all checks passed on every repeat" | `data-processing/job-1-manifest/nemotron-3.5-lightning-data-processing-cpu16.result.json` | Fields `base_commit`, `head_commit`, `kit_modified`, `verdict`. The checks are in the column `checks` of each report. |

## What is not in this folder

- The `result.json` and `report.txt` files of the other rows. This folder holds the files of the row of this entry. The job logs here show the reports of the other rows.
- `limitations` (i) of the manifest quotes a diagnostic at the earlier head `06e63bd3` (2.39, 2.40, 4.44, 3.65, 2.33, 1.86 times). The manifest says it is not a kit result. No file for it is here.
- `limitations` (a) and (j) quote test counts and a profile. No file for them is here.

## Changes to the copies

- A stored log `<name>.log` has the name `<name>.log.txt` here. The job logs have the name `job.log.txt` in the folder of their job.
- All files are byte-identical to the stored files.
