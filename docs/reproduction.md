# Calibration and expert selection

## Qwen3 on CPU

[The example statistics](../examples/qwen3.npz) contain per-expert sums and routing counts for the original Qwen3-30B-A3B-Instruct-2507 calibration. Keep the [metadata file](../examples/qwen3.npz.json) next to the archive. Neither file contains prompts, token IDs, trajectories or checkpoint weights.

```bash
shed probe --family qwen3 --stats examples/qwen3.npz --output preferences.json
shed select --family qwen3 --stats examples/qwen3.npz --variant prune_qa --output qa.json
shed select --family qwen3 --stats examples/qwen3.npz --variant prune_proc --output proc.json
shed select --family qwen3 --stats examples/qwen3.npz --variant prune_rand --seed 42 --output rand.json
shed jaccard qa.json proc.json
```

The probe reports the QA routing share minus the procedural share per layer and expert (Eq. 1). It also reports the relative QA activation ratios and preference fractions from Table 6. Reference replays do not count toward routing frequency.

The interventions remove the highest, lowest or a random quarter of each layer respectively. Output masks list the **retained** indices. Use the same variants with `shed prune` to export checkpoints. With no config or ratio, SHED removes 50% and interventions remove 25%. Compare `mask_sha256` with [the recorded digests](../results/mask_hashes.csv). Use `shed select --help` for the five component ablations.

## Collect your own statistics

Use the same frozen BF16 parent to generate and replay trajectories. Install `pip install -e ".[pruning]"`. Native Qwen3 generation additionally requires vLLM. Release the generation GPU before collection when sharing one device.

```bash
shed generate --family qwen3 --model "$PARENT" --native --calibration calibration.jsonl --output trajectories.jsonl
shed collect --family qwen3 --model "$PARENT" --calibration calibration.jsonl --trajectories trajectories.jsonl --output stats.npz
shed select --family qwen3 --stats stats.npz --config configs/shed.toml --output plan.json
```

Each JSONL record needs a unique `uid`, a `domain`, chat `messages` and optional `tools`. For QA, supply `answers` as a nonempty list of nonblank strings, e.g. `["Paris"]`. Provide `context` and `question` explicitly or use the study's [NQ-Open and SQuAD message formats](../src/shed/calibration/data.py). The original split uses 320 fc, 256 code, 256 math, 256 nq_open and 192 squad prompts. Pass `--custom` to both generation and collection for different counts.

`shed collect` writes `stats.npz` and `stats.npz.json` together. The loader checks format version 1, model family and ID, domain order, all 12 prompt/action segments and the archive SHA-256. Use `stats.save(path, family="qwen3")` for programmatically constructed statistics. Regenerate incomplete statistics from the corresponding parent and calibration data.

| Family | Checkpoint | Routed per layer | Active per token |
| --- | --- | ---: | ---: |
| qwen3 | Qwen3-30B-A3B-Instruct-2507 | 128 | 8 |
| qwen36 | Qwen3.6-35B-A3B | 256 | 8 |
| qwen4 | Qwen4-35B-A3B | 256 | 8 |
| llada22 | LLaDA2.2-mini | 256 | 8 |
| nemotron | NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | 128 | 6 |
| cascade3 | Nemotron-Labs-Cascade-3-30B-A3B | 128 | 6 |

For Qwen3.6, Qwen4 and Nemotron, replace `--native` with `--endpoint "$BASE_URL" --served-model "$MODEL_ID"`. Use a trusted local or HTTPS vLLM endpoint ending in `/v1`. Collect separate statistics for each checkpoint even when architectures match. Only enable remote code after reviewing the local model files.

For the Qwen3.6/Qwen4 seed study the serving environment recorded Python 3.12.3, Torch 2.14.0, Transformers 5.27.1, Accelerate 1.16.0 and vLLM 0.35.0rc1.dev887+g5d8fb5b03. Collection requires a Transformers build exposing the selected model class. In particular, check for `Qwen4MoeForConditionalGeneration` or `NemotronHForCausalLM` before launching. Qwen4 keeps its PLE table on the host.

## LLaDA2.2-mini

Use `--family llada22 --trust-remote-code` for generation and collection. For generation replace `--native` with `--endpoint "$SGLANG_ROOT" --served-model inclusionAI/LLaDA2.2-mini`. Use a single-model SGLang server running `JointThresholdInDel` with TP 1 and context length 65,536. SHED calls `/generate` from the server root.

Context-PMI masks the full answer in both passes. Displacements come from unmasked replays. The paper used `shed.models.llada.apply_router_mask(model, plan["mask"])` on a fresh parent before inference. This retains all weights in memory. Physical export uses `shed prune` followed by `shed verify`.

## Calibration draws

The [pinned resources](../configs/calibration.toml) and [checksums](../results/calibration.json) identify the study inputs. To sample a prepared pool, install `.[sampling]` and run `shed sample --pool POOL --seed 3407 --output draw.jsonl`. Supply one Parquet file per domain using the [sampler schema](../src/shed/calibration/sampling.py). Use the same seed for generation and collection. The 42, 256 and 3407 resamples are distinct from the original calibration.

SHED uses α = 0.85 and β = 0.20 across models after selection on Qwen3 at 62.5% pruning. The matched-reference control replaces baseline QA responses with the same 448 reference sequences, weighted uniformly. SHED keeps its original scoring procedure. The other model statistics, full calibration pool and benchmark inputs are not bundled.
