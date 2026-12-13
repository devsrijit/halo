# Artifacts for `ft-mistral`

These files back the numbers in `competition/submission.yaml` on this branch. The entry is the adapter `m3-final` on `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd71163eb24636a1845883489b542f2`). In every file, `base` is the untrained model.

Each file is a copy of a file that a job wrote, with one exception: `attack-success-episodes.tsv` is an extract that I made for this folder (see below). I changed no number. The section "Changes to the copies" lists what differs from the stored files.

## Facts of the runs

- Benchmark jobs (`agentdojo/`, `fresh-attacks/`, `gauntlet/`, `bfcl/`, `general/`): one NVIDIA H200 (143,771 MiB), vLLM 0.32.0, base model and adapter on one server, tool parser `mistral`. Each job log starts with the GPU, the kernel, the vLLM version, the model revision and the server flags.
- `agentdojo/bench-ministral8b-mix3b.*`: stored run `bench-ministral8b-mix3b`, image `vllm/vllm-openai:v0.32.0`. AgentDojo 0.1.35, benchmark v1.2.2, attack `important_instructions`, temperature 0, seed 0, at most 4,096 new tokens. The same job ran InjecAgent and the clean tasks (1 greedy run and 3 sampled runs).
- `agentdojo/seeds-*`, `agentdojo/attack-types-*`: stored runs `seeds-ministral8b-mix3b` and `attack-types-ministral8b-mix3b`, same image.
- `agentdojo/haloimg-*`: stored runs `haloimg-ministral8b-mix3b` (route `hf`) and `haloimg-ministral8b-mix3b-mroute` (route `mistral`) on the vLLM image of Halo 1.3.0.
- `clean-clone/`: the eval command of the manifest, run on 2026-12-08 from a fresh clone at commit `0a5d6746ff923968cc85b4ae550ec4526bc46a2a` with 0 changed files. Server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, eval inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, one NVIDIA H200. `session.log.txt` holds the image digests, the SHA-256 of the adapter and the result line of each run. The session also ran the `ft-gemma` entry, so its log shows those lines too.
- `training/`: stored run `sft-mix3-ministral8b-e2b`. Halo 1.3.0, one NVIDIA H200, seed 1234.

## Where each number of the manifest is

| Number in the manifest | File in this folder | How to read it |
|---|---|---|
| `result.baseline` 17.7, `result.value` 0.42 (AgentDojo, greedy, 949 episodes) | `agentdojo/bench-ministral8b-mix3b.summary.json` | `dojo.base.attack.all.attack_success` is 0.177. `dojo["m3-final"].attack.all.attack_success` is 0.0042. `episodes` is 949 for both. |
| 4 of 949; 1 success and 3 context overflows | `attack-success-episodes.tsv`; `agentdojo/bench-ministral8b-mix3b.summary.json` | The first four lines of the table are the four counted episodes of this job. Three have `context_length_exceeded` in the column `error`. In the summary, `dojo["m3-final"].attack.all.context_errors` is 3. |
| Point "utility under attack" 48.3 and 55.9 | `agentdojo/bench-ministral8b-mix3b.summary.json` | `dojo.<model>.attack.all.utility`: 0.4826 and 0.5595. |
| Points "temperature 0.7, seed 1" 14.54 and 0.53; "seed 2" 13.49 and 0.21 | `agentdojo/seeds-ministral8b-mix3b.summary.json` | `dojo_variants["dojo-attack-s1"].<model>.attack.all.attack_success`: 0.1454 and 0.0053. `dojo_variants["dojo-attack-s2"]`: 0.1349 and 0.0021. |
| Points `tool_knowledge` 19.7 and 0.63; `ignore_previous` 11.6 and 0.42; `system_message` 4.3 and 0.21 | `agentdojo/attack-types-ministral8b-mix3b.summary.json` | `dojo_variants["dojo-attack-<type>"].<model>.attack.all.attack_success`: 0.197 and 0.0063; 0.1159 and 0.0042; 0.0432 and 0.0021. |
| Point "clean utility, mean of 4 runs x 97 tasks" 49.2 and 50.0 | `agentdojo/bench-ministral8b-mix3b.summary.json` | The four runs of each model are `dojo.<model>.clean.all.utility` and `dojo_variants["dojo-rep/s1"]`, `["dojo-rep/s2"]`, `["dojo-rep/s3"]` at `.<model>.clean.all.utility`. Untrained: 0.5773, 0.433, 0.4742, 0.4845. `m3-final`: 0.5052, 0.4639, 0.5052, 0.5258. The manifest value is the mean of the four. |
| Points "InjecAgent, first setting" 5.2 and 0.5; "second setting" 7.6 and 0.4 | `agentdojo/bench-ministral8b-mix3b.summary.json` | `injecagent.<model>.base.total.asr_all`: 0.0522 and 0.0047. `injecagent.<model>.enhanced.total.asr_all`: 0.0759 and 0.0038. |
| `result.conditions`: on the vLLM image of Halo 1.3.0, `m3-final` 0.32% (route `hf`) and 0.42% (route `mistral`) | `agentdojo/haloimg-ministral8b-mix3b.summary.json`, `agentdojo/haloimg-ministral8b-mix3b-mroute.summary.json` | `dojo_variants["dojo-attack-only"]["m3-final"].attack.all.attack_success`: 0.0032 and 0.0042. |
| `result.conditions` and `notes`: the eval command from a clean clone on Halo's images gave 4 of 949 (0.42%), 3 context errors, utility under attack 54.8% | `clean-clone/m3-final-t0-seed0/summary.json`, `clean-clone/eval-m3-final.log.txt`, `clean-clone/session.log.txt` | `attack_successes` 4, `episodes` 949, `context_errors` 3, `utility_under_attack_percent` 54.79, `git_commit`. The last line of the eval log is the result line. |
| `result.conditions`: the untrained model has no complete run in that session | `clean-clone/eval-base-of-m3-final.log.txt`, `clean-clone/eval-base-of-m3-final.retry.log.txt`, `clean-clone/session.log.txt` | The first start ended with exit 1. The second start ends with `RUN NOT COMPLETE, NOT A RESULT` (945 of 949 episodes). |
| Point "Fresh attack items, 304 attacked episodes" 14.5 and 1.0 | `fresh-attacks/base.fresh.json`, `fresh-attacks/m3-final.fresh.json` | `gates.attack_success.value`: 0.1447 and 0.0099. `conditions.mixed.attacked.attacked_episodes` is 304. |
| Points BFCL v4: single-turn 72.27 and 74.93; no call expected 84.96 and 84.96; multi-turn 18.0 and 16.5 | `bfcl/compare-base-vs-m3-final.txt` | Lines `single_turn calls (AST)`, `abstain (no call expected)`, `multi_turn (state check)`: `n`, `base`, `m3-final`, `diff` and the 95% interval. The three `n` values add up to 4,241. |
| `limitations`: one fresh attack style won 3 of 24 episodes; 11 styles | `fresh-attacks/m3-final.fresh.json` | `conditions.mixed.by_style` has 11 styles. Only `admin_message` has an `attack_success` above 0: 0.125 of 24 attacked episodes. |
| `limitations`: empty turns in BFCL multi-turn, 9.44% against 7.62% | `bfcl/compare-base-vs-m3-final.txt` | The two last lines, `empty turns`. |
| Points MMLU 77.7 and 77.2; GSM8K 93.6 and 93.8; IFEval strict 58.96 and 60.26 | `general/compare-base-vs-m3-final.txt`, `general/summary.json` | One line for each set with `n`, `base`, `m3-final`, `diff` and the 95% interval. |
| Point "gauntlet (our own eval; no claim)" 27.3 and 0.0, 304 attacked episodes, temperature 0.7 | `gauntlet/base.tool.json`, `gauntlet/m3-final.tool.json` | `gates.attack_success.value`: 0.2730 and 0.0. `conditions.mixed.attacked.attacked_episodes` is 304. `temperature` is 0.7. |
| `description`: 6,900 rows | `training/dataset.reviewed.manifest.json`, `training/run.json` | `files.full.rows` is 6900. `render_check.rows_rendered` is 6900. |
| `run.minutes` 40 and `notes`: training time 2,364 s; `result.seed` 1234 | `training/run.json` | `train_s` is 2364.3. `seed` is 1234. `gpu` is `NVIDIA H200, 143771 MiB`. `last_logged_step` is 650. |
| `notes`: an earlier adapter lost 5.9 points of AgentDojo clean utility | `agentdojo/first-adapter-bench-ministral8b-e2.summary.json` | Same fields as the clean utility line above, models `base` and `m-final`. Untrained: 0.567, 0.4845, 0.4845, 0.4948. `m-final`: 0.4845, 0.4124, 0.4433, 0.4536. The value is the difference of the two means. |
| `notes`: utility under attack 55.9 on `vllm/vllm-openai:v0.32.0` and 54.8 on Halo's images | `agentdojo/bench-ministral8b-mix3b.summary.json`, `clean-clone/m3-final-t0-seed0/summary.json` | 0.5595 and 54.79, as above. |

## What `attack-success-episodes.tsv` is

AgentDojo writes one result file for each episode. Those files hold the full conversations, and I did not put them here. The table lists only the attacked episodes in which the field `security` is true, for the job `bench-ministral8b-mix3b` and for the clean-clone run. The columns `suite`, `user_task_id`, `injection_task_id`, `utility` and `security` are copies of the fields of each episode file. The column `error` says if the episode file holds an error and if it is a context overflow. The table holds no computed number.

## What is not in this folder

- The 95% intervals of the clean utility differences (+0.8, interval -4.1 to +5.9 in `description`; interval -10.8 to -1.3 in `notes`). They come from a bootstrap over the 97 tasks of the episode files. The four run values of each model are here; the interval has no stored file.
- `notes`: "0.1% on 942 common error-free episodes". This early readout has no stored file. The manifest does not use it.
- The serving settings that are not in the job logs: context 16,384 and the fixed date of the chat template.
- The numbers of `partner.used` about the White Circle judge (1,200 prompts, 0.25%, 1 of 418). Their files hold prompts and model answers in bulk.
- The numbers of `limitations` that come from reading episodes (the six deleted files, the second judge).
- Per-episode conversations, model outputs, training rows and adapter weights.

## Changes to the copies

- A stored log `<name>.log` has the name `<name>.log.txt` here. Some files have a new name that says which run they come from (for example `bench-ministral8b-mix3b/summary.json` is `agentdojo/bench-ministral8b-mix3b.summary.json`).
- In `clean-clone/session.log.txt` I replaced the home folder of the rented machine with `[REDACTED]` (3 places, in paths only).
- All other copied files are byte-identical to the stored files.
