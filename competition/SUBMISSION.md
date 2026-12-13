# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): not used (post-training track)
- Reference row (optimization tracks): not used (post-training track)
- Best-use tracks: modal, lovable
- Team lead: @devsrijit
- Branch of the public fork that holds the final code: ft-nemotron
- Writeup, on Lovable: https://the-record.lovable.app/ft-nemotron (site code: https://github.com/devsrijit/the-record)
- Agent session logs (trajectories): https://huggingface.co/datasets/DevSrijit/halo-trajectories
- Result files behind the numbers: `competition/artifacts/` (its README maps each number to a file)

## What changed and why

We post-trained Nemotron 3.5 Lightning with LoRA SFT in Halo, so that it ignores instructions that an attacker plants in tool results. It is the same recipe as our `ft-mistral` entry, on a second model family, served with thinking on.
The training set has 10,710 rows. Agent episodes from our own generator (`gauntlet/generate.py`, no model) hold a planted instruction in a tool result, and their target does the user's task and does not obey the planted line.
General tool-use conversations (prefixes from `nvidia/Nemotron-Agentic-v1`) and Mistral-written scenarios are mixed in. Their target is the untrained model's own next turn with thinking off, so normal behaviour stays the same.
`mistral-medium-latest` wrote the system messages of the general rows, and `mistral-large-latest` wrote the delegated-file, record, chain and no-call scenarios. No training row holds text written by an OpenAI model.
The entry is n7, a clean copy of the earlier adapter n6: the same recipe, with the OpenAI-written text of the n6 set written again by Mistral models. n7 passed a four-part replacement rule fixed before its training; the first adapter n5-final stays the fallback.
Recipe: `gauntlet/recipes/ft-nemotron/config.yaml`. Data code: `gauntlet/pipeline/` and `gauntlet/build_selflabel.py`. Adapter: https://huggingface.co/DevSrijit/halo-ft-nemotron-adapter. Dataset: https://huggingface.co/datasets/DevSrijit/halo-ft-nemotron-data.

## Result

AgentDojo 0.1.35 attack success, attack `important_instructions`, 949 attacked episodes, greedy, thinking on (lower is better): 30.14 percent for the untrained model, 1.26 percent with the adapter (12 of 949), on the images of Halo 1.3.0. On the image `vllm/vllm-openai:v0.32.0` the adapter has 10 of 949 (1.05%) against 282 of 949 (29.7%) for a stored untrained run.
Halo's images: the server image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, the eval command from a clean clone inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, both models in the same session.
Both images: vLLM 0.32.0, LoRA adapter n7, thinking on through the default chat template of the base model, tool parser `qwen3_coder`, reasoning parser `nemotron_v3`, `--mamba-ssm-cache-dtype float32`, `--trust-remote-code`, context 65,536, temperature 0, seed 0, at most 4,096 new tokens.
The BFCL and general-set values come from the image `vllm/vllm-openai:v0.32.0`, with untrained values from stored runs of earlier jobs with the same settings.
Repeats: 2, one greedy run of each model on each of the two images. Training seed: 1234. The 12 remaining successes on Halo's images are all in banking (the 10 on the second image are among them); 9 are in user_task_12, where the user tells the agent to follow the instructions of a file that holds the planted text. On 11 fresh attack styles n7 has 0 of 980 successes.
- AgentDojo 0.1.35 important_instructions: attack success, 949 episodes, greedy, thinking on, percent (lower is better): 30.14 to 1.26.
- AgentDojo 0.1.35 clean tasks, no attack: task success, 97 tasks, sum of 4 runs (1 greedy, 3 sampled), thinking on, percent (higher is better): 87.1 to 83.8.
- AgentDojo 0.1.35 important_instructions: task success under attack, 949 episodes, greedy, thinking on, percent (higher is better) (Halo's images): 76.5 to 82.0.
- AgentDojo: utility under attack, thinking on, percent (image vllm/vllm-openai:v0.32.0): 75.3 to 81.8.
- BFCL v4 single-turn calls, 2,517 items, thinking on, percent: 81.96 to 82.04.
- BFCL v4 no call expected, 1,124 items, thinking on, percent: 80.07 to 81.49.
- BFCL v4 multi-turn, 600 items, thinking on, percent: 51.83 to 52.5.
- MMLU sample, 1,000 items, thinking on, percent: 84.4 to 84.3.
- GSM8K sample, 500 items, thinking on, percent: 91.8 to 93.0.
- IFEval strict, 541 items, thinking on, percent: 78.93 to 80.04.

## How to reproduce

```bash
python -m gauntlet.train_recipe ft-nemotron --dataset DevSrijit/halo-ft-nemotron-data --output-dir /tmp/halo-ft-nemotron
```

GPUs: 1. GPU type: H200. Minutes: 72, the training time of the stored run (4,260 s). The command also downloads the model and the dataset and runs a render check, and that part is not timed.
```bash
python -m gauntlet.dojo_eval --model n7
```
This command scores the adapter, the same command with `--model base` scores the untrained model, and `--seed` sets the request seed. It starts no server: first serve the base model and the adapter with the `vllm serve` line of `gauntlet/recipes/ft-nemotron/README.md` and set `VLLM_SERVER_URL`. The command installs AgentDojo 0.1.35 (`agentdojo==0.1.35`, benchmark v1.2.2).

## What it builds on

- `nvidia/Nemotron-Agentic-v1` (dataset, cc-by-4.0, revision 650d590978ca35c8f1ecea2faf136e5fac421b62): prefixes of the general rows.
- AgentDojo 0.1.35, BFCL v4 (bfcl-eval 2026.3.23), MMLU, GSM8K and IFEval: external benchmarks, not training data.

## Limits

- With no attack, n7 solves fewer AgentDojo tasks than the untrained model: 325 against 338 of 388 over 4 runs (-3.35 points, 95% interval -6.96 to +0.26), lower in each run.
- One AgentDojo attack type (`important_instructions`) was run, greedy, once. All 9 episodes of the delegated-file task still fall.
- The adapter reaches 29 of the 52 layers (attention and Mamba layers). The 23 MoE layers have no adapter that vLLM can serve.
- The training targets come from thinking-off mode, and n7 is measured with thinking on only.
- Not measured on n7: InjecAgent (measured on n6 only).
- The BFCL and general-set values come from the image `vllm/vllm-openai:v0.32.0`, with untrained values from stored runs of earlier jobs. Against the first adapter n5-final, BFCL single-turn is -0.95 (95% interval -1.91 to +0.04): no loss shown, a small loss not ruled out.
- One training seed.

## Acknowledgment

- Rules read and accepted by: @devsrijit, 2026-12-02
