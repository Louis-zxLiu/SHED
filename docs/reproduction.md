# Reproduction

Use the same local BF16 parent for generation and collection. Set `PARENT` to its local path. Use vLLM for native Qwen3 generation. For Qwen3.6, Qwen4 and Nemotron replace `--native` with `--endpoint "$BASE_URL" --served-model "$MODEL_ID"` on a trusted vLLM server. Include `/v1` in the base URL.

```bash
shed generate --family qwen3 --model "$PARENT" --calibration calibration.jsonl \
  --native --output trajectories.jsonl
shed collect --family qwen3 --model "$PARENT" --calibration calibration.jsonl \
  --trajectories trajectories.jsonl --output stats.npz
shed select --family qwen3 --stats stats.npz --pruning-ratio 0.625 --output mask.json
```

Release the generation GPU before collection if both stages use the same device. Only enable `--trust-remote-code` after reviewing the local model and tokenizer code.

**Inputs.** Supply one JSON object per line with `uid`, `domain`, `messages` and optional `tools`. QA rows include `answers`, `context` and `question`. The paper uses 320 fc, 256 code, 256 math, 256 nq_open and 192 squad examples. Use `--custom` for other counts.

**Seed study.** Install `.[sampling]`. Run `shed sample --pool POOL --seed 3407 --output draw.jsonl` on the prepared [candidate pool](../src/shed/calibration/sampling.py). Match the generation and collection seeds for each draw (42, 3407, 256). The original draw and the new draw at seed 42 differ. [Checksums](../results/calibration.json) identify the inputs. Supply source data and model weights separately.

**Matched reference sequences.** This control covers the same two models, both pruning rates (50% and 62.5%) and all three draws. REAP, RCN and HOPE each recompute rankings from 832 procedural trajectories and 448 standardized open-book reference sequences with unit token weights. SHED uses the existing mask from the corresponding draw, with Context-PMI and its original 1,280-trajectory normalization. Each model is evaluated again. The 48 rows in [reference_sequences.csv](../results/reference_sequences.csv) are summarized separately from [seeds.csv](../results/seeds.csv). Only the latter includes the QA scores for the paired budget analysis.

**Selection.** The paper fixes α = 0.85 and β = 0.20 across models and budgets after selection on Qwen3 evaluation data. The response multipliers and grounding scale are derived from each calibration. Use `shed select --help` for the five ablations. Export every budget from the full parent. Compare masks with `shed jaccard left.json right.json`.

## LLaDA2.2-mini

Use `--family llada22` and add `--trust-remote-code` to generation and collection. For generation replace `--native` with `--endpoint "$SGLANG_ROOT" --served-model inclusionAI/LLaDA2.2-mini`. Point to the root of a single-model SGLang server running `JointThresholdInDel` (TP 1, context 65,536). SHED calls `/generate` directly.

For Context-PMI, both passes mask the full answer and score tokens at their own positions. Expert displacements come from unmasked trajectories and open-book references. The first dense layer and shared experts are preserved.

The paper used online masking. In the worker, after loading a fresh parent and before inference, call `shed.models.llada.apply_router_mask(model, plan["mask"])` with the JSON plan from `shed select`. This keeps the full weights in memory. Use `shed prune` and `shed verify` for a compact checkpoint.
