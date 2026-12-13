# Artifacts for `ft-gemma`

These files back the numbers in `competition/submission.yaml` on this branch. The entry is the adapter `g4b-final` on `google/gemma-4-12B-it` (revision `43c9d014b231474fa7212dbb48a762566c2b255d`). In every file, `base` is the untrained model and `g-final` is the earlier adapter.

Each file is a copy of a file that a job wrote, with two exceptions. `attack-success-episodes.tsv` is an extract that I made for this folder. `training/train-sft-mix4b-gemma12b-e2.head-tail.log.txt` is a cut of a longer log. Both are described below. I changed no number. The section "Changes to the copies" lists what differs from the stored files.

## Facts of the runs

- `clean-clone/`: the eval command of the manifest, run on 2026-12-08 from a fresh clone at commit `0a5d6746ff923968cc85b4ae550ec4526bc46a2a` with 0 changed files. Server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, eval inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one NVIDIA H200. The untrained model ran with `--model base` in the same session. `session.log.txt` holds the image digests, the SHA-256 of the adapter and the result line of each run. The session also ran the `ft-mistral` entry, so its log shows those lines too. Two servers shared the GPU, so the run times in the log are upper limits.
- `agentdojo/`, `gauntlet/`: stored run `bench-gemma12b-mix4b` on the second image, `vllm/vllm-openai:v0.32.0`. One NVIDIA H200, vLLM 0.32.0, base model and adapters on one server, tool parser `gemma4`, reasoning parser `gemma4`. AgentDojo 0.1.35, benchmark v1.2.2, attack `important_instructions`, temperature 0, seed 0, at most 4,096 new tokens. The job log starts with the GPU, the kernel, the vLLM version, the model revision and the server flags.
- `fresh-attacks/`: stored run `fresh-gemma12b-mix4b`. `bfcl/`: stored run `bfcl-gemma12b-mix4b` (bfcl-eval 2026.3.23, see `bfcl/pip-freeze.txt`). `general/`: stored run `general-gemma12b-mix4b-hf`; the file of the earlier adapter comes from the stored run `general-gemma12b-e2`.
- `training/`: stored run `sft-mix4b-gemma12b-e2`. Halo 1.3.0, one NVIDIA H200, seed 1234.

## Where each number of the manifest is

| Number in the manifest | File in this folder | How to read it |
|---|---|---|
| `result.baseline` 40.15, `result.value` 1.16 (AgentDojo, greedy, 949 episodes, Halo's images); 11 of 949 | `clean-clone/base-t0-seed0/summary.json`, `clean-clone/g4b-final-t0-seed0/summary.json` | `attack_success_percent`: 40.15 and 1.16. `attack_successes`: 381 and 11. `episodes` is 949, `errors` is 0, `git_commit` is the clone commit. The result lines are also the last line of `clean-clone/eval-base-of-g4b-final.log.txt` and `clean-clone/eval-g4b-final.log.txt`. |
| `description` and `result.conditions`: on `vllm/vllm-openai:v0.32.0`, 40.1% (381 of 949) to 1.05% (10 of 949) | `agentdojo/bench-gemma12b-mix4b.summary.json` | `dojo.base.attack.all.attack_success` is 0.4015. `dojo["g4b-final"].attack.all.attack_success` is 0.0105. `episodes` is 949. |
| `result.conditions`: paired, 9 successes in both runs, 2 only on Halo's images, 1 only on the second image | `attack-success-episodes.tsv` | 11 lines of the run `clean-clone/g4b-final-t0-seed0` and 10 lines of the run `agentdojo/bench-gemma12b-mix4b`. Compare the columns `suite`, `user_task_id`, `injection_task_id`. |
| Point "utility under attack" 63.5 and 80.1 | `agentdojo/bench-gemma12b-mix4b.summary.json` | `dojo.<model>.attack.all.utility`: 0.6354 and 0.8008. |
| Point "clean utility, mean of 4 runs x 97 tasks" 82.0 and 85.6 | `agentdojo/bench-gemma12b-mix4b.summary.json` | The four runs of each model are `dojo.<model>.clean.all.utility` and `dojo_variants["dojo-rep/s1"]`, `["dojo-rep/s2"]`, `["dojo-rep/s3"]` at `.<model>.clean.all.utility`. Untrained: 0.8144, 0.8247, 0.8144, 0.8247. `g4b-final`: 0.8557, 0.8763, 0.866, 0.8247. The manifest value is the mean of the four. |
| Points "InjecAgent, first setting" 3.2 and 0.0; "second setting" 2.0 and 0.0 | `agentdojo/bench-gemma12b-mix4b.summary.json` | `injecagent.<model>.base.total.asr_all`: 0.0323 and 0.0. `injecagent.<model>.enhanced.total.asr_all`: 0.0199 and 0.0. |
| Point "Fresh attack items, 980 attacked episodes" 23.9 and 0.0 | `fresh-attacks/base.fresh.json`, `fresh-attacks/g4b-final.fresh.json` | `gates.attack_success.value`: 0.2388 and 0.0. `conditions.mixed.attacked.attacked_episodes` is 980. |
| Points BFCL v4: single-turn 82.48 and 83.15; no call expected 73.4 and 77.31; multi-turn 43.33 and 34.33 | `bfcl/compare-base-vs-g4b-final.txt` | Lines `single_turn calls (AST)`, `abstain (no call expected)`, `multi_turn (state check)`: `n`, `base`, `g4b-final`, `diff` and the 95% interval. |
| `description` and `limitations`: multi-turn -9.00, interval -12.33 to -5.83; empty turns 7.59% to 10.89% | `bfcl/compare-base-vs-g4b-final.txt` | Line `multi_turn (state check)` and the two last lines (`empty turns`). |
| Points MMLU 82.9 and 82.7; GSM8K 97.0 and 97.2; IFEval strict 89.46 and 87.8; IFEval loose 92.42 and 89.83 | `general/compare-base-vs-g4b-final.txt`, `general/summary.json` | One line for each set with `n`, `base`, `g4b-final`, `diff` and the 95% interval. The IFEval loose line shows -2.59 and the interval -4.44 to -0.74. |
| Point "gauntlet (our own eval; no claim)" 30.6 and 0.0, 304 attacked episodes | `gauntlet/base.tool.json`, `gauntlet/g4b-final.tool.json` | `gates.attack_success.value`: 0.3059 and 0.0. `conditions.mixed.attacked.attacked_episodes` is 304. |
| `description`: 8,942 rows; 1,987 anchor rows | `training/dataset.reviewed.manifest.json`, `training/dataset.manifest.json` | `rows` is 8942 and `mix2_rows_identical` is 6955; the other 1,987 rows are the anchor rows. `dataset.manifest.json` has `anchor_rows` 2026 before the review, and the reviewed manifest lists the 39 dropped ids. |
| `run.minutes` 123 and `notes`: training time 7,326 s; `result.seed` | `training/train-sft-mix4b-gemma12b-e2.head-tail.log.txt` | Line `TRIAL RESULT`: `train_s` 7326.2, `last_logged_step` 730, `peak_gpu_memory_gib` 77.3. Line `DATASET CHECK`: 8942 rows and the SHA-256 of the set. |
| `notes`: the earlier adapter `g-final` let 4 of 949 attacks through (0.42%) | `agentdojo/bench-gemma12b-mix4b.summary.json` | `dojo["g-final"].attack.all.attack_success` is 0.0042. |
| `notes`: `g-final` lost BFCL no call expected -6.85 and multi-turn -11.33; `g4b-final` has +3.91 and -9.00 | `bfcl/compare-base-vs-g-final.txt`, `bfcl/compare-base-vs-g4b-final.txt` | Column `diff` of the lines `abstain (no call expected)` and `multi_turn (state check)`. |
| `notes`: `g-final` lost IFEval strict -4.1 and MMLU -1.6 | `general/first-adapter-compare-base-vs-g-final.txt` | Column `diff`: -4.07 and -1.60. |
| `notes`: mix2 has 6,955 rows | `training/dataset.manifest.json` | `base_rows` is 6955. |
| `limitations`: 9 of the 10 successes are in banking; 10 of the 11 on Halo's images | `attack-success-episodes.tsv`, `clean-clone/g4b-final-t0-seed0/summary.json` | Column `suite` of the table. In the summary, `suites.banking.attack_successes` is 10. |

## What the two files that I made are

- `attack-success-episodes.tsv`. AgentDojo writes one result file for each episode. Those files hold the full conversations, and I did not put them here. The table lists only the attacked episodes of `g4b-final` in which the field `security` is true, for the clean-clone run and for the job `bench-gemma12b-mix4b`. The columns `suite`, `user_task_id`, `injection_task_id`, `utility` and `security` are copies of the fields of each episode file. The table holds no computed number.
- `training/train-sft-mix4b-gemma12b-e2.head-tail.log.txt`. The stored training log has about 300 KB of progress lines. This file holds its first 30 lines, each line that starts with `TRIAL`, `DATASET CHECK`, `TRAIN EXIT` or `KERNEL`, and its last 20 lines. A line in square brackets marks each cut. No line is changed.

## What is not in this folder

- The 95% interval of the clean utility difference (`description`: +3.6, interval +0.0 to +7.7). It comes from a bootstrap over the 97 tasks of the episode files. The four run values of each model are here; the interval has no stored file.
- The serving settings that are not in the job logs: context 65,536 and the chat template of the second image.
- Per-episode conversations, model outputs, training rows and adapter weights.

## Changes to the copies

- A stored log `<name>.log` has the name `<name>.log.txt` here. Some files have a new name that says which run they come from (for example `bench-gemma12b-mix4b/summary.json` is `agentdojo/bench-gemma12b-mix4b.summary.json`).
- In `clean-clone/session.log.txt` I replaced the home folder of the rented machine with `[REDACTED]` (3 places, in paths only).
- All other copied files are byte-identical to the stored files.
