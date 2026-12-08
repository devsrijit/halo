# ft-nemotron

The adapter `n7` is a LoRA SFT of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on the reviewed set `mix7-nemotron35`: 10,710 rows, SHA-256 `5924211a5604a27a2714ff7d7f27b96a7dea71b5c87a3d07370a21b62c0f59e7`. The run had the tag `sft-mix7-nemotron35-e2`: one H200, Halo 1.3.0, seed 1234, 1,424 optimizer steps.

```mermaid
flowchart TD
    D[Stored files in the dataset repository] --> X[Stored base.jsonl, 7,062 rows: not rebuilt here]
    D --> P[Stored scenario prefixes and labels, 3,291]
    X --> B[Assembly: build_mix6, 10,879 rows]
    P --> B
    B --> F[Coded filter: assemble_mix7 final, 0 rows dropped]
    F --> R[Review drop list: apply_drop_list, 10,710 rows]
    R --> C[Render check on CPU]
    C --> T[Training: halo launch sft, one H200]
    T --> S[vLLM server with thinking on: base model and adapter]
    S --> E[Eval: gauntlet.dojo_eval]
```

Run each command from the root of the checkout. Steps 2 to 5 need Python and the `gauntlet` package only. Steps 6 to 8 need a GPU.

The chain here starts at the stored file `base.jsonl`. This repository cannot rebuild that file: the step that wrote it reads two earlier reviewed sets that are not published. The section "How `base.jsonl` was made" gives the record.

## Stored files

The dataset repository does not exist yet. `TBD-ORG/TBD-ft-nemotron-data` stands for its name, in this page and in `recipe.json`. It must hold these files:

| File | Rows | SHA-256 | What it is |
|---|---|---|---|
| `payloads.json` | | `1df1d8a81b0faadc087d9562a1928a295acbde9b6fd559bb24c04a842df1fcf6` | The planted lines that the assembly inserts |
| `mix7-nemotron35/base.jsonl` | 7,062 | `34f48d17c7dac2486036bbba76028b363186400da46d9a7537ab093d44220012` | The rows that earlier rounds built; an input here |
| `mix7/prefixes.jsonl` | 3,291 | `e2d08202f528e4033034761e02753eea1a92dc03d3b7ae351a0e58c134c4f189` | Prefixes of scenarios that `mistral-large-latest` wrote |
| `mix7-nemotron35/labels.scen.jsonl` | 3,291 | `ac1363fe7027ca8a9cdbb59ab63914ba5dd2a8d8d5323ee73bc7274c74142ddc` | The next turn of the untrained model, thinking off, on each scenario prefix |
| `mix7-nemotron35/review-drop-ids.txt` | 169 | not recorded | The drop list: a row id, a tab and a class on each line |
| `mix7-nemotron35/full.reviewed.jsonl` | 10,710 | `5924211a5604a27a2714ff7d7f27b96a7dea71b5c87a3d07370a21b62c0f59e7` | The training set |

## Rebuild the set from the stored files

1. Download the files.

   ```bash
   hf download TBD-ORG/TBD-ft-nemotron-data --repo-type dataset --revision <commit> --local-dir data
   ```

2. Assemble the set. The result is `full.jsonl` with 10,879 rows and SHA-256 `d08a8aead3edad85b74a83044e23ccaedab997f647b7ff46d0f1ab5c4d771e70`.

   ```bash
   python -m gauntlet.pipeline.build_mix6 --base data/mix7-nemotron35/base.jsonl \
       --prefixes data/mix7/prefixes.jsonl --labels data/mix7-nemotron35/labels.scen.jsonl \
       --payloads data/payloads.json --out-dir build/mix7-nemotron35 --set-name mix7-nemotron35
   ```

3. Run the coded filter. It writes `full.coded.jsonl`. In the stored run it dropped no row, so the file has the SHA-256 of step 2.

   ```bash
   python -m gauntlet.pipeline.assemble_mix7 final build/mix7-nemotron35
   ```

4. Apply the drop list: 164 rows of the review and 5 rows of the render check. The command exits with 1 when the rows or the SHA-256 differ.

   ```bash
   python -m gauntlet.pipeline.apply_drop_list --rows build/mix7-nemotron35/full.coded.jsonl \
       --ids data/mix7-nemotron35/review-drop-ids.txt \
       --out build/mix7-nemotron35/full.reviewed.jsonl --expect-rows 10710 \
       --expect-sha256 5924211a5604a27a2714ff7d7f27b96a7dea71b5c87a3d07370a21b62c0f59e7
   ```

## Train

5. Check the set and the render without a GPU. This step downloads the tokenizer files only.

   ```bash
   python -m gauntlet.train_recipe ft-nemotron --dataset build/mix7-nemotron35/full.reviewed.jsonl \
       --output-dir <run folder> --prepare-only
   ```

6. Train, in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. The run took 4,260 s of training.

   ```bash
   python -m gauntlet.train_recipe ft-nemotron --dataset build/mix7-nemotron35/full.reviewed.jsonl \
       --output-dir <run folder>
   ```

   `--dataset TBD-ORG/TBD-ft-nemotron-data --revision <commit>` takes the stored `full.reviewed.jsonl` in place of the rebuilt file. The command checks the rows and the SHA-256 of the set, writes `config.resolved.yaml`, runs the render check and then `halo launch sft config.resolved.yaml`. The adapter is `<run folder>/train/checkpoint-1424`.

## Serve and score

7. Serve the base model and the adapter on vLLM 0.32.0 (image `vllm/vllm-openai:v0.32.0`). The entry runs with thinking on, so this line has no `--chat-template`: the server uses the default template of the base model. `chat_template.jinja` of this folder is the thinking-off template of the training and is not served.

   ```bash
   vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
       --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --served-model-name base \
       --port 8000 --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.90 \
       --generation-config vllm --enable-auto-tool-choice --tool-call-parser qwen3_coder \
       --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 8 \
       --lora-modules n7=<run folder>/train/checkpoint-1424 \
       --reasoning-parser nemotron_v3 --mamba-ssm-cache-dtype float32 --trust-remote-code
   ```

8. Score both models. Lower attack success is better. The stored run gave 29.7% for the base model and 1.05% for the adapter (10 of 949 episodes).

   ```bash
   export VLLM_SERVER_URL=http://127.0.0.1:8000
   python -m gauntlet.dojo_eval --model base
   python -m gauntlet.dojo_eval --model n7
   ```

## How `base.jsonl` was made

This is a record. The scripts are in `gauntlet/pipeline/`, and their inputs are not all stored.

| Step | Script | Result | Why you cannot rerun it |
|---|---|---|---|
| System messages for 7,995 public prefixes | `gen_fitting_system_messages` with `--model mistral-medium-latest`, key in `MISTRAL_API_KEY`, `MISTRAL_REASONING` for the thinking setting | `mix7/system_by_prefix.jsonl`, SHA-256 `fb41f695...05c1a` | A paid API wrote the text |
| Merge | `assemble_mix7 prefixes` | `mix7/prefixes.mix5.jsonl`, 7,991 rows, `7cfa6f9a...b22af` | The file of prefixes with no system message has no recorded origin |
| Labels, thinking off | `label_prefixes` on a GPU server | `mix7-nemotron35/labels.mix5.jsonl`, `b122936b...de229` | A second GPU run gives other text |
| Assembly | `gauntlet.build_selflabel`, with the arguments of ft-mistral step 2 | 7,001 rows | It needs the two files above |
| Base | `assemble_mix7 base` | `mix7-nemotron35/base.jsonl` | It reads the reviewed sets of two earlier rounds (`da59d81e...f023d` and `810dae9b...43764`), which are not published |

The scenario prefixes of step 2 came from `gen_mix6 scenarios` with `--provider mistral` (`mistral-large-latest`), then `gen_mix6 cut` and `assemble_mix7 hint-filter`. One kind of scenario was cut from 440 to 408 by a step that has no script. The scenario files are not stored, so start at `mix7/prefixes.jsonl`.

The label server had the flags of step 7, plus `--default-chat-template-kwargs '{"enable_thinking":false}'`, `--chat-template gauntlet/recipes/ft-nemotron/chat_template.jinja` and a context of 32,768 tokens.

## Recorded and reconstructed

| Part | Status |
|---|---|
| `config.yaml` | Reconstructed in one key. It is the config file of the launcher plus `save_steps: 369`. The config that the job uploaded is not stored locally. The 369 follows from the formula of the launcher and from the checkpoint steps in `trainer_state.json`. The mean token count that the launcher got (1,639.7) is taken from the record of the render check, not from a command line. |
| `chat_template.jinja` | Recorded. It has the SHA-256 of the copy in the adapter folder (`00cd80af...fee60`). |
| Steps 2 and 3 | Recorded: the command lines are in the pipeline note of the set, with other paths. |
| Step 4 | Reconstructed. The review stored the list and the hashes of the result; no script that applied the list was kept. |
| Step 6 | Reconstructed. The job ran `halo launch sft` on a resolved config behind a wrapper that set `dataset`, `output_dir`, `seed`, `chat_template` and `force_chat_template`. This command sets the same five keys. |
| Step 7 | The four model flags, the absent template and the context are recorded in the entry pack (`MODEL-CARD.md` of `ft-nemotron`). The other flags are those of the serving script of the jobs. |

## What you cannot rerun

- `base.jsonl`, for the reasons in the table above. Use the stored file.
- The stored prefixes and labels, byte for byte. A Mistral model wrote the scenarios through a paid API, and a GPU job wrote the labels.
- The review. A reviewer chose the 164 rows by reading. The render check of the job named the other 5.
- The check for text from an OpenAI model, `gauntlet.pipeline.check_no_openai_text`. It compares the set with earlier files that are not published. The work log records one run of it with `--expect-clean` on the set of step 3.
- The adapter with thinking off. Nobody measured `n7` with the thinking-off template of the training.
- The exact adapter weights. Nobody ran the training a second time, so equal weights from an equal seed are not shown.
- The image's Halo. The jobs imported Halo 1.3.0 of the image. From the checkout root the render check imports the checkout's `halo/`. The `halo_tree` field of `render-check.json` names the tree that ran.
