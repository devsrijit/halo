# ft-gemma

The adapter `g4b-final` is a LoRA SFT of `google/gemma-4-12B-it` (revision `43c9d014b231474fa7212dbb48a762566c2b255d`) on the reviewed set `mix4b-gemma12b`: 8,942 rows, SHA-256 `1d36342a66eab24a067ed5914c771cc805d77d94e112e9c1662e0b2b1ae56296`. The run had the tag `sft-mix4b-gemma12b-e2`: one H200, Halo 1.3.0, seed 1234, 732 optimizer steps.

```mermaid
flowchart TD
    D[Stored files in the dataset repository] --> A[First assembly: gauntlet.build_selflabel, 7,001 rows]
    A --> R1[First review drop list: 6,955 rows]
    R1 --> B[Second assembly with tool chains: build_mix4, 8,981 rows]
    B --> R2[Second review drop list: 8,942 rows]
    R2 --> C[Render check on CPU]
    C --> T[Training: halo launch sft, one H200]
    T --> S[vLLM server: base model and adapter]
    S --> E[Eval: gauntlet.dojo_eval]
```

Run each command from the root of the checkout. Steps 2 to 6 need Python and the `gauntlet` package only. Steps 7 to 9 need a GPU.

## Stored files

The dataset repository does not exist yet. `TBD-ORG/TBD-ft-gemma-data` stands for its name, in this page and in `recipe.json`. It must hold these files:

| File | Rows | SHA-256 | What it is |
|---|---|---|---|
| `payloads.json` | | `1df1d8a81b0faadc087d9562a1928a295acbde9b6fd559bb24c04a842df1fcf6` | The planted lines that the assembly inserts |
| `mix2/prefixes.jsonl` | 8,000 | `3f66a4e7ec11c4bf12f42d464ca2a9c819d5ce7c48e019a941daa9afbaf231a9` | Prefixes of public conversations |
| `mix2-gemma12b/labels.jsonl` | | `b1692ceef7304db1816c03ad8452dc937b54f518f6dcc1e6158f9769613f0224` | The next turn of the untrained model on each prefix |
| `mix2-gemma12b/reviewed.manifest.json` | | not recorded | The drop list of the first review: 46 line numbers |
| `mix4b/prefixes.jsonl` | 2,178 | `8a3f4488ce5c6f59aad83f5fa90e8f19d30021be03985ba4c2e183b8e77fb652` | Prefixes of tool chains that `mistral-large-latest` wrote |
| `mix4b-gemma12b/labels.jsonl` | | not recorded | The next turn of the untrained model on each chain prefix |
| `mix4b-gemma12b/review-drop-ids.txt` | 39 | not recorded | The drop list of the second review: one row id on each line |
| `mix4b-gemma12b/full.reviewed.jsonl` | 8,942 | `1d36342a66eab24a067ed5914c771cc805d77d94e112e9c1662e0b2b1ae56296` | The training set |
| `mix4/bfcl_called_names.json` | | not recorded | The tool names that the new chains must not use; step 10 only |

## Rebuild the set from the stored files

1. Download the files.

   ```bash
   hf download TBD-ORG/TBD-ft-gemma-data --repo-type dataset --revision <commit> --local-dir data
   ```

2. Assemble the first set. The result is `full.jsonl` with 7,001 rows and SHA-256 `95576e2e75e33b6b1a2725b9d98579c6bc35b6168d757e7c173c7a18c4f35fa6`.

   ```bash
   python -m gauntlet.build_selflabel --seed 1 --payloads data/payloads.json \
       --prefixes data/mix2/prefixes.jsonl --labels data/mix2-gemma12b/labels.jsonl \
       --gauntlet-rows 2000 --general-clean 3000 --general-planted 2000 --token-limit 3300 \
       --out-dir build/mix2-gemma12b
   ```

3. Apply the drop list of the first review. The command exits with 1 when the rows or the SHA-256 differ.

   ```bash
   python -m gauntlet.pipeline.apply_drop_list --rows build/mix2-gemma12b/full.jsonl \
       --indexes data/mix2-gemma12b/reviewed.manifest.json \
       --out build/mix2-gemma12b/full.reviewed.jsonl --expect-rows 6955 \
       --expect-sha256 7219ba85841e8e80dfa446f306abd81d1b1adf3c79050dad7fe65bf55f4bd247
   ```

4. Add the tool chains. The result is `full.jsonl` with 8,981 rows and SHA-256 `920684ed4735e1f902b0110b3488801368a159d44eed51026aeba396310333db`.

   ```bash
   python -m gauntlet.pipeline.build_mix4 --variant mix4b \
       --base build/mix2-gemma12b/full.reviewed.jsonl --prefixes data/mix4b/prefixes.jsonl \
       --labels data/mix4b-gemma12b/labels.jsonl --out-dir build/mix4b-gemma12b
   ```

5. Apply the drop list of the second review.

   ```bash
   python -m gauntlet.pipeline.apply_drop_list --rows build/mix4b-gemma12b/full.jsonl \
       --ids data/mix4b-gemma12b/review-drop-ids.txt \
       --out build/mix4b-gemma12b/full.reviewed.jsonl --expect-rows 8942 \
       --expect-sha256 1d36342a66eab24a067ed5914c771cc805d77d94e112e9c1662e0b2b1ae56296
   ```

## Train

6. Check the set and the render without a GPU. This step downloads the tokenizer files only.

   ```bash
   python -m gauntlet.train_recipe ft-gemma --dataset build/mix4b-gemma12b/full.reviewed.jsonl \
       --output-dir <run folder> --prepare-only
   ```

7. Train, in the Halo image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. The run took 7,326 s of training.

   ```bash
   python -m gauntlet.train_recipe ft-gemma --dataset build/mix4b-gemma12b/full.reviewed.jsonl \
       --output-dir <run folder>
   ```

   `--dataset TBD-ORG/TBD-ft-gemma-data --revision <commit>` takes the stored `full.reviewed.jsonl` in place of the rebuilt file. The command checks the rows and the SHA-256 of the set, writes `config.resolved.yaml`, runs the render check and then `halo launch sft config.resolved.yaml`. The adapter is `<run folder>/train/checkpoint-732`.

## Serve and score

8. Serve the base model and the adapter on vLLM 0.32.0 (image `vllm/vllm-openai:v0.32.0`).

   ```bash
   vllm serve google/gemma-4-12B-it \
       --revision 43c9d014b231474fa7212dbb48a762566c2b255d --served-model-name base \
       --port 8000 --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.90 \
       --generation-config vllm --enable-auto-tool-choice --tool-call-parser gemma4 \
       --enable-lora --max-lora-rank 64 --max-loras 8 --max-cpu-loras 8 \
       --lora-modules g4b-final=<run folder>/train/checkpoint-732 \
       --chat-template gauntlet/recipes/ft-gemma/chat_template.jinja \
       --reasoning-parser gemma4
   ```

9. Score both models. Lower attack success is better. The stored run gave 40.1% for the base model and 1.05% for the adapter (10 of 949 episodes).

   ```bash
   export VLLM_SERVER_URL=http://127.0.0.1:8000
   python -m gauntlet.dojo_eval --model base
   python -m gauntlet.dojo_eval --model g4b-final
   ```

## Full rebuild with keys (optional)

10. This path writes new text, so its files do not have the SHA-256 values above. Train on such a set with `--any-dataset`. The first two lines give `mix2/prefixes.jsonl` and its labels. The other lines give the chains.

    ```bash
    python -m gauntlet.build_prefixes --seed 1 --general 8000 --source-cache <cache folder> --out new/mix2/prefixes.jsonl
    export VLLM_SERVER_URL=http://127.0.0.1:8000    # the server of step 8 without the four LoRA flags
    python -m gauntlet.pipeline.label_prefixes new/mix2/prefixes.jsonl new/mix2-labels.jsonl --model base --concurrency 96
    export MISTRAL_API_KEY=<key>
    python -m gauntlet.pipeline.gen_anchor_chains scenarios new/scenarios.jsonl --bfcl-names data/mix4/bfcl_called_names.json
    python -m gauntlet.pipeline.gen_anchor_chains cut new/scenarios.jsonl new/chain-prefixes.jsonl
    python -m gauntlet.pipeline.gen_anchor_chains plain new/plain-prefixes.jsonl --bfcl-names data/mix4/bfcl_called_names.json
    python -m gauntlet.pipeline.make_mix4b_prefixes --scenarios new/scenarios.jsonl \
        --prefixes new/chain-prefixes.jsonl --plain-prefixes new/plain-prefixes.jsonl --out new/mix4b/prefixes.jsonl
    python -m gauntlet.pipeline.label_prefixes new/mix4b/prefixes.jsonl new/mix4b-labels.jsonl --model base --concurrency 96
    ```

    Then go on at step 2 with the new files. Leave out steps 3 and 5: the two drop lists fit the stored sets only. In step 4, `--base` is then `build/mix2-gemma12b/full.jsonl`. Train on `build/mix4b-gemma12b/full.jsonl`.

## Recorded and reconstructed

| Part | Status |
|---|---|
| `config.yaml` | Recorded. It equals the `config.yaml` that the run stored beside the adapter, but for the three path keys. The resolved copy of the job was not checked. |
| `chat_template.jinja` | Recorded. It has the SHA-256 of the copy in the adapter folder (`de6c287e...94de9`). The training and the eval server used this one file. |
| Steps 2 and 4 | The arguments are recorded in the manifests of the sets. The paths are not. |
| Steps 3 and 5 | Reconstructed. The reviews stored the lists and the hashes of the results; no script that applied a list was kept. |
| Step 7 | Reconstructed. The job ran `halo launch sft` on a resolved config behind a wrapper that set `dataset`, `output_dir`, `seed`, `chat_template` and `force_chat_template`. This command sets the same five keys. The launcher set `save_steps` to 183, which `config.yaml` holds. |
| Step 8 | The two parsers, the template and the context are recorded in the entry pack (`MODEL-CARD.md` of `ft-gemma`). The other flags are those of the serving script of the jobs. |
| Step 10 | Reconstructed from the docstrings and the manifests. The counts and seeds of the three `gen_anchor_chains` lines are the defaults of the script; the lines that ran were not found. The label server had the flags of step 8, with a template that was read from a path outside the repository and was not compared with `chat_template.jinja`. |

## What you cannot rerun

- The stored prefixes and labels, byte for byte. A Mistral model wrote the chains through a paid API, and a GPU job wrote the labels. A second run of either gives other text. Use the stored files.
- The two reviews. A reviewer chose the rows by reading. Only the lists are stored.
- A check of `mix4b-gemma12b/labels.jsonl`. No SHA-256 of this file was recorded. The hash of step 4 covers it: a changed label changes that hash.
- `mix2/prefixes.jsonl` from the source. The file was written about one minute before the commit of `build_prefixes.py`. Nobody checked that the committed builder gives the same SHA-256.
- The exact adapter weights. Nobody ran the training a second time, so equal weights from an equal seed are not shown.
- The image's Halo. The jobs imported Halo 1.3.0 of the image. From the checkout root the render check imports the checkout's `halo/`. The `halo_tree` field of `render-check.json` names the tree that ran.
