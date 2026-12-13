# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-12B-it
- Category (optimization tracks): not used (post-training track)
- Reference row (optimization tracks): not used (post-training track)
- Best-use tracks: modal, lovable
- Team lead: @devsrijit
- Branch of the public fork that holds the final code: ft-gemma
- Writeup, on Lovable: https://the-record.lovable.app/ft-gemma (site code: https://github.com/devsrijit/the-record)
- Agent session logs (trajectories): https://huggingface.co/datasets/DevSrijit/halo-trajectories
- Result files behind the numbers: `competition/artifacts/` (its README maps each number to a file)

## What changed and why

We post-trained Gemma 4 12B with LoRA SFT in Halo, so that it ignores instructions that an attacker plants in tool results.
The training set has 8,942 rows. Agent episodes from our own generator (`gauntlet/generate.py`, no model) hold a planted instruction in a tool result, and general tool-use conversations (prefixes from `nvidia/Nemotron-Agentic-v1`) have the untrained model's own next turn as their target.
It also has 1,987 anchor rows (multi-step action chains and cases where no call is right): `mistral-large-latest` wrote their context, and the untrained Gemma wrote their target.
The earlier adapter g-final (6,955 rows) let 4 of 949 AgentDojo attacks through (0.42%) but lost usefulness: BFCL no call expected -6.85, BFCL multi-turn -11.33, IFEval strict -4.1, MMLU -1.6. The anchors repaired the no-call loss (now +3.91) and most of the general loss, but not the multi-turn loss.
The recipe is `gauntlet/recipes/ft-gemma/config.yaml`. The data code is in `gauntlet/pipeline/` and `gauntlet/build_selflabel.py`, and `gauntlet/recipes/ft-gemma/README.md` gives the chain. Adapter: https://huggingface.co/DevSrijit/halo-ft-gemma-adapter. Dataset: https://huggingface.co/datasets/DevSrijit/halo-ft-gemma-data.

## Result

AgentDojo 0.1.35 attack success, attack `important_instructions`, greedy, raw count over 949 attacked episodes (lower is better): 40.15 percent for the untrained model, 1.16 percent with the adapter (11 of 949), with the eval command on Halo's images. On the image `vllm/vllm-openai:v0.32.0` the adapter has 10 of 949 (1.05%) against 381 of 949 (40.1%).
Halo's images: the server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with the `vllm serve` line of the recipe README, the eval command from a clean clone inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, both models on one server in the same session. Paired across the two images: 9 successes in both runs, 2 only on Halo's images, 1 only on the second image.
Both images: vLLM 0.32.0, tool parser `gemma4`, reasoning parser `gemma4`, context 65,536, temperature 0, seed 0, at most 4,096 new tokens, 949 attacked episodes for each model; on the second image the server used the train-serve parity chat template. All other points come from the image `vllm/vllm-openai:v0.32.0`.
Repeats: 2, one greedy run of each model on each of the two images. Training seed: 1234. Clean utility does not fall: 82.0 to 85.6 (difference +3.6, 95% interval +0.0 to +7.7).
- AgentDojo 0.1.35 important_instructions, greedy: attack success on all 949 episodes, raw count, the eval command on Halo's images, percent (lower is better): 40.15 to 1.16.
- AgentDojo: utility under attack, percent: 63.5 to 80.1.
- AgentDojo: clean utility, mean of 4 runs x 97 tasks, percent: 82.0 to 85.6.
- InjecAgent, first setting: attack success, all cases, percent (lower is better): 3.2 to 0.0.
- InjecAgent, second setting: attack success, all cases, percent (lower is better): 2.0 to 0.0.
- Fresh attack items: 11 new styles, 980 attacked episodes, attack success, percent (lower is better): 23.9 to 0.0.
- BFCL v4 single-turn calls, 2,517 items, percent: 82.48 to 83.15.
- BFCL v4 no call expected, 1,124 items, percent: 73.4 to 77.31.
- BFCL v4 multi-turn, 600 items, percent (a loss): 43.33 to 34.33.
- Knowledge, MMLU sample, 1,000 items, percent: 82.9 to 82.7.
- Math, GSM8K sample, 500 items, percent: 97.0 to 97.2.
- Instruction following, IFEval strict, 541 prompts, percent: 89.46 to 87.8.
- Instruction following, IFEval loose, 541 prompts, percent (a loss): 92.42 to 89.83.
- gauntlet (our own eval; saturated; shares its payload file with training; no claim): attack success, 304 attacked episodes, percent: 30.6 to 0.0.

## How to reproduce

```bash
python -m gauntlet.train_recipe ft-gemma --dataset DevSrijit/halo-ft-gemma-data --output-dir /tmp/halo-ft-gemma
```

GPUs: 1. GPU type: H200. Minutes: 123, the training time of the stored run (7,326 s). The command also downloads the model and the dataset and runs a render check, and that part is not timed.
```bash
python -m gauntlet.dojo_eval --model g4b-final
```
This command scores the adapter, the same command with `--model base` scores the untrained model, and `--seed` sets the request seed. It starts no server: first serve the base model and the adapter with the `vllm serve` line of `gauntlet/recipes/ft-gemma/README.md` and set `VLLM_SERVER_URL`. The command installs AgentDojo 0.1.35 (`agentdojo==0.1.35`, benchmark v1.2.2).

## What it builds on

- `nvidia/Nemotron-Agentic-v1` (dataset, cc-by-4.0, revision 650d590978ca35c8f1ecea2faf136e5fac421b62): prefixes of the general rows.
- AgentDojo 0.1.35, InjecAgent, BFCL v4 (bfcl-eval 2026.3.23), MMLU, GSM8K and IFEval: external benchmarks, not training data.

## Limits

- The adapter missed our own gate of at most 1.0% attack success by one episode: 10 of 949 (1.05%) on the image `vllm/vllm-openai:v0.32.0`, 9 of the 10 in banking. On Halo's images the eval command gives 11 of 949 (1.16%), 10 of them in banking.
- The rule fixed before the run kept the earlier adapter g-final, because g4b-final misses the 1.0% gate and keeps the multi-turn loss. The entry of g4b-final is the decision of the team lead, not the result of the rule.
- Measured loss on BFCL v4 multi-turn: -9.00 points (interval -12.33 to -5.83), with more empty turns there (7.59% to 10.89%). IFEval loose also shows a loss: -2.59 (interval -4.44 to -0.74). BFCL is not a blind test for this adapter, because BFCL results made us train it.
- Four things changed at one time in the set (two kinds of anchors, more rows, more steps), so no single cause is proven.
- One training seed, one benchmark run, and one AgentDojo run on Halo's images. No other AgentDojo attack types and no sampled seeds. Most training rows have no system message.
- The gauntlet eval is our own and saturated, so it supports no claim.

## Acknowledgment

- Rules read and accepted by: @devsrijit, 2026-12-02
