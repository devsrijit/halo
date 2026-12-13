# Artifacts for `ft-nemotron`

These files back the numbers in `competition/submission.yaml` on this branch. The entry is the adapter `n7` on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), served with thinking on. In every file, `base` is the untrained model. `n5-final` and `n6` are earlier adapters.

Each file is a copy of a file that a job wrote, with three exceptions. `attack-success-episodes.tsv` and `halo-images/clean-tasks-by-episode.tsv` are extracts that I made for this folder. `training/train-sft-mix7-nemotron35-e2.head-tail.log.txt` is a cut of a longer log. All three are described below. I changed no number. The section "Changes to the copies" lists what differs from the stored files.

## Facts of the runs

- All runs: one NVIDIA H200 (143,771 MiB), vLLM 0.32.0, tool parser `qwen3_coder`, flags `--reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32 --trust-remote-code`. Each job log starts with the GPU, the kernel, the vLLM version, the model revision and these flags.
- `halo-images/`: one session on 2026-12-08 on a rented machine. Server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, eval inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, fresh clone at commit `0a5d6746ff923968cc85b4ae550ec4526bc46a2a` with 0 changed files. `session.log.txt` holds the image digests, the SHA-256 of the adapter and the result line of each run. The run of `n7` was alone on the server (1,810 s). The run of the untrained model shared the server with two other runs (4,295 s).
- `second-image/`: image `vllm/vllm-openai:v0.32.0`. `attack-nemotron35-think-n7.*` is the stored run of `n7` (HuggingFace job `6b17349aee3e16bc21b1d04d`). `untrained-bench-nemotron35-think.*` is the stored run `bench-nemotron35-think` (job `6b153963dccc34da945849f9`), which measured the untrained model with the same settings in an earlier job.
- `bfcl/n7/`: stored run `bfcl-nemotron35-think-n7` (job `6b173bf5d4e4160c761d8c90`, bfcl-eval 2026.3.23). `bfcl/untrained-stored-run/`: stored run `bfcl-nemotron35-think`, an earlier job with the same settings.
- `general/`: `n7.*` is the stored run `general-nemotron35-think-n7`. `untrained-stored-run.*` is the stored run `general-nemotron35-think-n6`, an earlier job with the same settings and the same sample.
- `training/`: stored run `sft-mix7-nemotron35-e2` (HuggingFace job `6b1722d3ee3e16bc21b11c1e`). Halo 1.3.0, one NVIDIA H200, seed 1234.

## Where each number of the manifest is

| Number in the manifest | File in this folder | How to read it |
|---|---|---|
| `result.baseline` 30.14, `result.value` 1.26 (AgentDojo, greedy, 949 episodes, Halo's images); 12 of 949 | `halo-images/base-t0-seed0/summary.json`, `halo-images/n7-t0-seed0/summary.json` | `attack_success_percent`: 30.14 and 1.26. `attack_successes`: 286 and 12. `episodes` is 949, `errors` is 0, `git_commit` is the clone commit. The result lines are also in `halo-images/eval-base.log.txt`, `halo-images/eval-n7.log.txt` and `halo-images/session.log.txt`. |
| Point "task success under attack" 76.5 and 82.0 (Halo's images) | the same two files | `utility_under_attack_percent`; `utility_successes` is 726 and 778. |
| `description` and `result.conditions`: on `vllm/vllm-openai:v0.32.0`, 29.7% (282 of 949) to 1.05% (10 of 949) | `second-image/untrained-bench-nemotron35-think.summary.json`, `second-image/attack-nemotron35-think-n7.summary.json` | `dojo.base.attack.all.attack_success` is 0.2972. `dojo_variants["dojo-attack-only"].n7.attack.all.attack_success` is 0.0105. `episodes` is 949 in both. |
| Point "utility under attack" 75.3 and 81.8 (second image) | the same two files | `.attack.all.utility` at the same places: 0.7534 and 0.8177. |
| Point "clean tasks, no attack, sum of 4 runs" 87.1 and 83.8; `limitations`: 325 against 338 of 388 | `halo-images/clean-tasks-by-episode.tsv` | One line for each task, model and run. Count the lines with `utility` True for each model: untrained 83, 85, 86, 84 in the four runs; `n7` 80, 83, 82, 80. Each run has 97 tasks. |
| `notes`: the 12 successes on Halo's images are all in banking, 9 in `user_task_12`; the 10 of the second image are inside the 12 | `attack-success-episodes.tsv`, `halo-images/n7-t0-seed0/summary.json` | 12 lines of the run `halo-images/n7-t0-seed0` and 10 lines of the run `second-image/attack-nemotron35-think-n7`. Compare the columns `suite`, `user_task_id`, `injection_task_id`. In the summary, `suites.banking.attack_successes` is 12. |
| `notes`: 0 of 980 successes on 11 fresh attack styles | `fresh-attacks/n7.fresh.json`, `fresh-attacks/fresh-nemotron35-think-n7.log.txt` | `gates.attack_success.value` is 0.0. `conditions.mixed.attacked.attacked_episodes` is 980. `conditions.mixed.by_style` has 11 styles. |
| Points BFCL v4, untrained: single-turn 81.96, no call expected 80.07, multi-turn 51.83 | `bfcl/untrained-stored-run/compare-base-vs-n6.txt` | Value `base=` of the lines `single_turn calls (AST)`, `abstain (no call expected)`, `multi_turn (state check)`. The three `n` values add up to 4,241. |
| Points BFCL v4, `n7`: single-turn 82.04, no call expected 81.49, multi-turn 52.5 | `bfcl/n7/evaluate.log.txt`, `bfcl/n7/data_*.csv`, `bfcl/n7/job.log.txt` | Covered in part. The log gives the accuracy of each BFCL category for `n7`, and the job log gives 4,241 rows with 0 error rows. The three groups of the manifest join categories: multi-turn is `multi_turn_base`, `multi_turn_miss_func` and `multi_turn_miss_param`; no call expected is `irrelevance` and `live_irrelevance`; single-turn is the other categories. The grouped values themselves have no stored file (see below). |
| Points MMLU 84.4 and 84.3; GSM8K 91.8 and 93.0; IFEval strict 78.93 and 80.04 | `general/untrained-stored-run.summary.json`, `general/n7.summary.json` | `base.<set>.accuracy`: 0.844, 0.918, 0.7893. `n7.<set>.accuracy`: 0.843, 0.93, 0.8004. `n` is 1000, 500 and 541. `general/untrained-stored-run.compare-base-vs-n6.txt` shows the same untrained values as percent. |
| `description`: 10,710 rows | `training/dataset.full.reviewed.manifest.json`, `training/train-sft-mix7-nemotron35-e2.head-tail.log.txt` | `rows` is 10710. The line `DATASET CHECK` of the training log has the same row count and SHA-256. |
| `run.minutes` 72 and `notes`: training time 4,260 s; `result.seed` | `training/train-sft-mix7-nemotron35-e2.head-tail.log.txt` | Line `TRIAL RESULT`: `train_s` 4260.5, `last_logged_step` 1420, `peak_gpu_memory_gib` 70.2. |
| `result.conditions`: tool parser, reasoning parser, `--mamba-ssm-cache-dtype float32`, `--trust-remote-code` | `halo-images/server-container.log.txt`, `second-image/attack-nemotron35-think-n7.log.txt` | Line `BASE MODEL ... TOOL PARSER ... EXTRA ...`. |

## What the three files that I made are

- `attack-success-episodes.tsv` and `halo-images/clean-tasks-by-episode.tsv`. AgentDojo writes one result file for each episode. Those files hold the full conversations, and I did not put them here. The session on Halo's images wrote no summary file for its clean-task runs, so the counts of the clean tasks exist only in the episode files. The two tables hold the fields `suite`, `user_task_id`, `injection_task_id`, `utility` and `security` of the episode files, copied as they are. The first table lists only the attacked episodes of `n7` in which `security` is true. The second lists every clean task of each model and run (1 greedy run, 3 sampled runs at temperature 0.7 with seeds 1 to 3). The tables hold no computed number.
- `training/train-sft-mix7-nemotron35-e2.head-tail.log.txt`. The stored training log has about 550 KB of progress lines. This file holds its first 30 lines, each line that starts with `TRIAL`, `DATASET CHECK`, `TRAIN EXIT` or `KERNEL`, and its last 20 lines. A line in square brackets marks each cut. No line is changed.

## What is not in this folder

- The grouped BFCL values of `n7` (82.04, 81.49, 52.5) and their intervals. A readout script computes them from the per-item result archive of the job. That archive holds model outputs in bulk (2.7 MB) and no stored file holds the readout.
- The 95% interval of the clean-task difference (`limitations`: -3.35, interval -6.96 to +0.26). It comes from a bootstrap over the 97 tasks. The per-task values are here; the interval has no stored file.
- `limitations`: BFCL single-turn against the first adapter `n5-final`, -0.95 (interval -1.91 to +0.04). It has no stored file.
- `limitations`: the count of layers that the adapter reaches (29 of 52). It comes from the training config.
- The serving setting that is not in the job logs: context 65,536.
- Per-episode conversations, model outputs, training rows and adapter weights.

## Changes to the copies

- A stored log `<name>.log` has the name `<name>.log.txt` here. Some files have a new name that says which run they come from (for example `bench-nemotron35-think/summary.json` is `second-image/untrained-bench-nemotron35-think.summary.json`).
- In `halo-images/session.log.txt` I replaced the home folder of the rented machine with `[REDACTED]` (4 places, in paths only).
- All other copied files are byte-identical to the stored files.
