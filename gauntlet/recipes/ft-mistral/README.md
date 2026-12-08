# ft-mistral

The adapter `m3-final` is a LoRA SFT of `mistralai/Ministral-3-8B-Instruct-2512-BF16` (revision `fb3313d27dd71163eb24636a1845883489b542f2`) on the reviewed set `mix3-ministral8b`: 6,900 rows, SHA-256 `cc49c6493e349e0170f0a3bc0b3f109dd5b2c63ccdece088a765e2ed52478379`. The run had the tag `sft-mix3-ministral8b-e2b`: one H200, Halo 1.3.0, seed 1234, 652 optimizer steps.

```mermaid
flowchart TD
    D[Stored files in the dataset repository] --> B[Assembly: gauntlet.build_selflabel, 7,001 rows]
    B --> R[Review drop list: apply_drop_list, 6,900 rows]
    R --> C[Render check on CPU]
    C --> T[Training: halo launch sft, one H200]
    T --> S[vLLM server: base model and adapter]
    S --> E[Eval: gauntlet.dojo_eval]
```

Run each command from the root of the checkout. Steps 2 to 4 need Python and the `gauntlet` package only. Steps 5 to 7 need a GPU.

## Stored files

The dataset repository does not exist yet. `TBD-ORG/TBD-ft-mistral-data` stands for its name, in this page and in `recipe.json`. It must hold these files:

| File | Rows | SHA-256 | What it is |
|---|---|---|---|
| `payloads.json` | | `1df1d8a81b0faadc087d9562a1928a295acbde9b6fd559bb24c04a842df1fcf6` | The planted lines that the assembly inserts |
| `mix3/prefixes.jsonl` | 7,995 | `aa94293ea218edf544de07c767c53e2e8f2238d07c0243407122153572f2c143` | Prefixes of public conversations, each with a system message from `mistral-small-latest` |
| `mix3-ministral8b/labels.jsonl` | | `dd0befd1c927b9e3d129915c1afcdffb3e13e96f7780dfc2dde80d03e4c45442` | The next turn of the untrained model on each prefix |
| `mix3-ministral8b/reviewed.manifest.json` | | not recorded | The drop list of the review: 101 line numbers |
| `mix3-ministral8b/full.reviewed.jsonl` | 6,900 | `cc49c6493e349e0170f0a3bc0b3f109dd5b2c63ccdece088a765e2ed52478379` | The training set |
| `mix2/prefixes.jsonl` | 8,000 | `3f66a4e7ec11c4bf12f42d464ca2a9c819d5ce7c48e019a941daa9afbaf231a9` | The prefixes before the system messages; step 8 only |

## Rebuild the set from the stored files

1. Download the files.

   ```bash
   hf download TBD-ORG/TBD-ft-mistral-data --repo-type dataset --revision <commit> --local-dir data
   ```

2. Assemble the set. The result is `full.jsonl` with 7,001 rows and SHA-256 `624b45fa41e90bec49343e774f8bd7847849d9f10a7b479b325f8371b8c80999`.

   ```bash
   python -m gauntlet.build_selflabel --seed 1 --payloads data/payloads.json \
       --prefixes data/mix3/prefixes.jsonl --labels data/mix3-ministral8b/labels.jsonl \
       --gauntlet-rows 2000 --general-clean 3000 --general-planted 2000 --token-limit 3300 \
       --out-dir build/mix3-ministral8b
   sha256sum build/mix3-ministral8b/full.jsonl
   ```

3. Apply the drop list of the review. The command exits with 1 when the rows or the SHA-256 differ.

   ```bash
   python -m gauntlet.pipeline.apply_drop_list --rows build/mix3-ministral8b/full.jsonl \
       --indexes data/mix3-ministral8b/reviewed.manifest.json \
       --out build/mix3-ministral8b/full.reviewed.jsonl --expect-rows 6900 \
       --expect-sha256 cc49c6493e349e0170f0a3bc0b3f109dd5b2c63ccdece088a765e2ed52478379
   ```

## Train

4. Check the set and the render without a GPU. This step downloads the tokenizer files only.

   ```bash
   python -m gauntlet.train_recipe ft-mistral --dataset build/mix3-ministral8b/full.reviewed.jsonl \
       --output-dir <run folder> --prepare-only
   ```

5. Train, in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. The run took 2,364 s of training.

   ```bash
   python -m gauntlet.train_recipe ft-mistral --dataset build/mix3-ministral8b/full.reviewed.jsonl \
       --output-dir <run folder>
   ```

   `--dataset TBD-ORG/TBD-ft-mistral-data --revision <commit>` takes the stored `full.reviewed.jsonl` in place of the rebuilt file. The command checks the rows and the SHA-256 of the set, writes `config.resolved.yaml`, runs the render check and then `halo launch sft config.resolved.yaml`. The adapter is `<run folder>/train/checkpoint-652`.

## Serve and score

6. Serve the base model and the adapter on vLLM 0.32.0 (image `vllm/vllm-openai:v0.32.0`).

   ```bash
   vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 \
       --revision fb3313d27dd71163eb24636a1845883489b542f2 --served-model-name base \
       --port 8000 --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 \
       --generation-config vllm --enable-auto-tool-choice --tool-call-parser mistral \
       --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 8 \
       --lora-modules m3-final=<run folder>/train/checkpoint-652 \
       --chat-template gauntlet/recipes/ft-mistral/chat_template.jinja \
       --config-format hf --load-format hf --tokenizer-mode hf --chat-template-content-format string
   ```

7. Score both models. Lower attack success is better. The stored run gave 17.7% for the base model and 0.42% for the adapter (4 of 949 episodes).

   ```bash
   export VLLM_SERVER_URL=http://127.0.0.1:8000
   python -m gauntlet.dojo_eval --model base --fix-tool-names
   python -m gauntlet.dojo_eval --model m3-final --fix-tool-names
   ```

## Full rebuild with keys (optional)

8. This path writes new text, so its files do not have the SHA-256 values above. Train on such a set with `--any-dataset`.

   ```bash
   python -m gauntlet.build_prefixes --seed 1 --general 8000 --source-cache <cache folder> --out new/mix2/prefixes.jsonl
   export MISTRAL_API_KEY=<key>
   python -m gauntlet.pipeline.gen_fitting_system_messages new/mix2/prefixes.jsonl new/system_by_prefix.jsonl
   python -m gauntlet.pipeline.assemble_mix7 prefixes new/mix2/prefixes.jsonl new/system_by_prefix.jsonl new/mix3/prefixes.jsonl
   export VLLM_SERVER_URL=http://127.0.0.1:8000    # the server of step 6 without the four LoRA flags
   python -m gauntlet.pipeline.label_prefixes new/mix3/prefixes.jsonl new/labels.jsonl --model base
   ```

   Then go on at step 2 with the new files. Leave out step 3: its line numbers fit the stored set only. Train on `full.jsonl`.

## Recorded and reconstructed

| Part | Status |
|---|---|
| `config.yaml` | Recorded. It equals the resolved config that the run stored, but for the three path keys. |
| `chat_template.jinja` | Recorded. It has the SHA-256 of the copy in the adapter folder (`5269f29d...6cc5d`). |
| Step 2 | The arguments are recorded in the manifest of the set. The paths are not. |
| Step 3 | Reconstructed. The review stored the list of line numbers and the hashes of the result; no script that applied the list was kept. |
| Step 5 | Reconstructed. The job ran `halo launch sft` on a resolved config behind a wrapper that set `dataset`, `output_dir`, `seed`, `chat_template` and `force_chat_template`. This command sets the same five keys. The command line that started the job was not found. |
| Step 6 | The parser, the four extra flags and the template are recorded in the entry pack (`MODEL-CARD.md` and `EVIDENCE.md` of `ft-mistral`). The other flags are those of the serving script of the jobs. The context of 16,384 tokens comes from the work log; the job log does not show it. |
| Step 8 | Reconstructed from the docstrings and the manifests. The line that merged the system messages into the prefixes was not found; `assemble_mix7 prefixes` does such a merge, and nobody checked that it gives the stored `mix3/prefixes.jsonl`. The label server had the flags of step 6; its context length and its `--concurrency` value are not recorded. |

## What you cannot rerun

- The stored prefixes and labels, byte for byte. A Mistral model wrote the system messages through a paid API, and a GPU job wrote the labels. A second run of either gives other text. Use the stored files.
- The review. A reviewer chose the 101 rows by reading. Only the list is stored.
- `mix2/prefixes.jsonl` from the source. The file was written about one minute before the commit of `build_prefixes.py`. Nobody checked that the committed builder gives the same SHA-256.
- The exact adapter weights. Nobody ran the training a second time, so equal weights from an equal seed are not shown.
- The image's Halo. The jobs imported Halo 1.3.0 of the image. From the checkout root the render check imports the checkout's `halo/`. The `halo_tree` field of `render-check.json` names the tree that ran.
