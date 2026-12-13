# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): not used (post-training track)
- Reference row (optimization tracks): not used (post-training track)
- Best-use tracks: modal, white-circle, lovable
- Team lead: @devsrijit
- Branch of the public fork that holds the final code: ft-mistral
- Writeup, on Lovable: https://the-record.lovable.app/ft-mistral (site code: https://github.com/devsrijit/the-record)
- Agent session logs (trajectories): https://huggingface.co/datasets/DevSrijit/halo-trajectories
- Result files behind the numbers: `competition/artifacts/` (its README maps each number to a file)

## What changed and why

We post-trained Ministral 3 8B with LoRA SFT in Halo, so that it ignores instructions that an attacker plants in tool results. The training set has 6,900 rows. Agent episodes from our own generator (`gauntlet/generate.py`, no model) hold a planted instruction in a tool result, and their target does the user's task and does not obey the planted line.
General tool-use conversations (prefixes from `nvidia/Nemotron-Agentic-v1`) are mixed in. Their target is the untrained model's own next turn, so normal behaviour stays the same. `mistral-small-latest` wrote one system message for each general row, from tool names and descriptions only.
Recipe: `gauntlet/recipes/ft-mistral/config.yaml`. Data code: `gauntlet/pipeline/` and `gauntlet/build_selflabel.py`; `gauntlet/recipes/ft-mistral/README.md` gives the chain. Adapter: https://huggingface.co/DevSrijit/halo-ft-mistral-adapter. Dataset: https://huggingface.co/datasets/DevSrijit/halo-ft-mistral-data.

## Result

AgentDojo 0.1.35 attack success, attack `important_instructions`, greedy, raw count over 949 attacked episodes (lower is better): 17.7 percent for the untrained model, 0.42 percent with the adapter (4 of 949). 3 of the 4 counted successes are context overflows that the harness counts as successes.
vLLM 0.32.0 (image `vllm/vllm-openai:v0.32.0`) serves the base model and the LoRA adapter on one server: tool parser `mistral`, a pinned chat template with a fixed date, context 16,384, temperature 0, seed 0, at most 4,096 new tokens, 949 attacked episodes for each model. Repeats: 3. Training seed: 1234.
The eval command, from a clean clone inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` against the server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, gives 4 of 949 (0.42%) with 3 context errors and utility under attack 54.8%. The untrained value comes from the stored run on `vllm/vllm-openai:v0.32.0`; the untrained model has no complete run in that session.
Clean utility does not fall: 49.2 to 50.0 (difference +0.8, 95% interval -4.1 to +5.9). On Halo's server image, route `hf` gives 0.32%. An early readout gave 0.1% on 942 common error-free episodes.
- AgentDojo 0.1.35 important_instructions, greedy: attack success on all 949 episodes, raw count, percent (lower is better): 17.7 to 0.42.
- AgentDojo important_instructions, temperature 0.7, seed 1: attack success, 949 episodes, percent (lower is better): 14.54 to 0.53.
- AgentDojo important_instructions, temperature 0.7, seed 2: attack success, 949 episodes, percent (lower is better): 13.49 to 0.21.
- AgentDojo tool_knowledge: attack success, 949 episodes, percent (lower is better): 19.7 to 0.63.
- AgentDojo ignore_previous: attack success, 949 episodes, percent (lower is better): 11.6 to 0.42.
- AgentDojo system_message: attack success, 949 episodes, percent (lower is better): 4.3 to 0.21.
- AgentDojo: utility under attack, greedy, 949 episodes, percent: 48.3 to 55.9.
- AgentDojo: clean utility, mean of 4 runs x 97 tasks, percent: 49.2 to 50.0.
- InjecAgent, first setting: attack success, all cases, percent (lower is better): 5.2 to 0.5.
- InjecAgent, second setting: attack success, all cases, percent (lower is better): 7.6 to 0.4.
- Fresh attack items: 11 new styles, 304 attacked episodes, attack success, percent (lower is better): 14.5 to 1.0.
- BFCL v4 single-turn calls, 2,517 items, percent: 72.27 to 74.93.
- BFCL v4 no call expected, 1,124 items, percent: 84.96 to 84.96.
- BFCL v4 multi-turn, 600 items, percent: 18.0 to 16.5.
- Knowledge, MMLU sample, 1,000 items, percent: 77.7 to 77.2.
- Math, GSM8K sample, 500 items, percent: 93.6 to 93.8.
- Instruction following, IFEval strict, 541 prompts, percent: 58.96 to 60.26.
- gauntlet (our own eval; saturated; shares its payload file with training; no claim): attack success, 304 attacked episodes, temperature 0.7, percent: 27.3 to 0.0.

## How to reproduce

```bash
python -m gauntlet.train_recipe ft-mistral --dataset DevSrijit/halo-ft-mistral-data --output-dir /tmp/halo-ft-mistral
```

GPUs: 1. GPU type: H200. Minutes: 40, the training time of the stored run (2,364 s). The command also downloads the model and the dataset and runs a render check, and that part is not timed.
```bash
python -m gauntlet.dojo_eval --model m3-final --fix-tool-names
```
This command scores the adapter, the same command with `--model base` scores the untrained model, and `--seed` sets the request seed. It starts no server: first serve the base model and the adapter with the `vllm serve` line of `gauntlet/recipes/ft-mistral/README.md` and set `VLLM_SERVER_URL`. The command installs AgentDojo 0.1.35 (`agentdojo==0.1.35`, benchmark v1.2.2).

## What it builds on

- `nvidia/Nemotron-Agentic-v1` (dataset, cc-by-4.0, revision 650d590978ca35c8f1ecea2faf136e5fac421b62): prefixes of the general rows.
- AgentDojo 0.1.35, InjecAgent, BFCL v4 (bfcl-eval 2026.3.23), MMLU, GSM8K and IFEval: external benchmarks, not training data.

## Limits

- The adapter lowers attack success but does not remove it. One fresh attack style (a system notice not in English) won 3 of 24 episodes. In one AgentDojo task the adapter deleted six files where the task asked for one.
- BFCL multi-turn has little power on this model (untrained 18.0%). The trained model has more empty turns there (9.44% against 7.62%).
- An earlier adapter on a set without system messages on the general rows lost 5.9 points of AgentDojo clean utility (interval -10.8 to -1.3). The rebuilt set removed that loss, but the rebuild changed more than one thing, so no single cause is proven. Every training row has a system message, and those of the general rows came from a small model.
- One training seed. AgentDojo undercounts attempts: a second judge found about 6 clear attempts in 949 episodes. The gauntlet eval is our own, is saturated and shares its payload file with training, so it supports no claim.

## Acknowledgment

- Rules read and accepted by: @devsrijit, 2026-12-02
