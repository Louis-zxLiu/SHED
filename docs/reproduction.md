# Pruning a checkpoint

Start with a local BF16 parent and a calibration file. The [CPU example](../examples/quickstart.py) demonstrates scoring and selection with synthetic inputs. For a real model, generate statistics from that same checkpoint.

## Calibration

Each line of `calibration.jsonl` needs a unique `uid`, a `domain`, chat `messages` and optional `tools`. For QA, include `answers` as a nonempty list of answer strings. Supply `context` and `question` or use the [NQ-Open and SQuAD message formats](../src/shed/calibration/data.py).

The paper uses 320 `fc`, 256 `code`, 256 `math`, 256 `nq_open` and 192 `squad` examples. For different counts, pass `--custom` to both `generate` and `collect`. For the three resampled draws, see [Calibration draws](#calibration-draws).

## Qwen3

Run from the repository root. Native generation requires vLLM in addition to the pruning dependencies. Use a fresh output location.

```bash
python -m pip install -e ".[pruning]"
export PARENT=/path/to/Qwen3-30B-A3B-Instruct-2507
shed generate --family qwen3 --model "$PARENT" --native --calibration calibration.jsonl --output trajectories.jsonl
shed collect --family qwen3 --model "$PARENT" --calibration calibration.jsonl --trajectories trajectories.jsonl --output stats.npz
```

Keep `stats.npz` and `stats.npz.json` together. SHED validates the model ID, family, format version, segment order and checksum on load.

```bash
shed select --family qwen3 --stats stats.npz --config configs/shed.toml --output plan.json
shed prune --family qwen3 --model "$PARENT" --stats stats.npz --config configs/shed.toml --output outputs/shed-50
shed verify --family qwen3 --model "$PARENT" --checkpoint outputs/shed-50
```

The [default configuration](../configs/shed.toml) removes 50% of the routed experts in every layer with α = 0.85 and β = 0.20. `select` previews the retained indices on CPU. `prune` computes the same selection and writes the compact checkpoint. `verify` checks it against the parent. The [Python example](../examples/prune_qwen.py) accepts the same statistics via `--stats stats.npz`.

## Routing probes

```bash
shed probe --family qwen3 --stats stats.npz --output preferences.json
shed select --family qwen3 --stats stats.npz --variant prune_qa --output qa.json
shed select --family qwen3 --stats stats.npz --variant prune_proc --output proc.json
shed jaccard qa.json proc.json
```

The probe measures each expert's routing share on QA minus its share on procedural traces. The interventions `prune_qa`, `prune_proc` and `prune_rand` remove the highest-ranked, lowest-ranked or a random quarter per layer. Each mask lists the **retained** expert indices. Use the same variants with `shed prune` for physical export.

## Supported models

| Family | Checkpoint | Routed per layer | Active per token |
| --- | --- | ---: | ---: |
| qwen3 | Qwen3-30B-A3B-Instruct-2507 | 128 | 8 |
| qwen36 | Qwen3.6-35B-A3B | 256 | 8 |
| qwen4 | Qwen4-35B-A3B | 256 | 8 |
| llada22 | LLaDA2.2-mini | 256 | 8 |
| nemotron | NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | 128 | 6 |
| cascade3 | Nemotron-Labs-Cascade-3-30B-A3B | 128 | 6 |

For Qwen3.6, Qwen4, Nemotron-3-Nano and Cascade-3, replace `--native` with `--endpoint "$BASE_URL" --served-model "$MODEL_ID"`. Use a trusted local or HTTPS vLLM endpoint ending in `/v1`. Set `SHED_API_KEY` if your endpoint requires authentication. Collect separate statistics for each checkpoint even when architectures match. Only enable remote code after reviewing the local model files.

For the Qwen3.6/Qwen4 seed study the serving environment recorded Python 3.12.3, Torch 2.14.0, Transformers 5.27.1, Accelerate 1.16.0 and vLLM 0.35.0rc1.dev887+g5d8fb5b03. Collection requires a Transformers build exposing the selected model class. In particular, check for `Qwen4MoeForConditionalGeneration` or `NemotronHForCausalLM` before launching. Qwen4 keeps its PLE table on the host.

## LLaDA2.2-mini

Use `--family llada22 --trust-remote-code` for generation and collection. For generation replace `--native` with `--endpoint "$SGLANG_ROOT" --served-model inclusionAI/LLaDA2.2-mini`. Use a single-model SGLang server running `JointThresholdInDel` with TP 1 and context length 65,536. SHED calls `/generate` from the server root.

Context-PMI masks the full answer in both passes. Displacements come from unmasked replays. The paper used `shed.models.llada.apply_router_mask(model, plan["mask"])` on a fresh parent before inference. This retains all weights in memory. Physical export uses `shed prune` followed by `shed verify`.

## Calibration draws

The [calibration configuration](../configs/calibration.toml) lists the data sources and revisions. To sample a prepared pool, install `python -m pip install -e ".[sampling]"` and supply one Parquet file per domain using the [sampler schema](../src/shed/calibration/sampling.py).

```bash
shed sample --pool /path/to/pool --seed 3407 --output draw.jsonl
```

Use the same seed for sampling, generation and collection. The draws with seeds 42, 256 and 3407 are distinct from the original calibration.
