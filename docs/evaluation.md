# Evaluation

Use the [benchmark registry](../src/shed/evaluation/registry.py) and [paper settings](../configs/evaluation.toml) with upstream evaluators. SHED reads local outputs. The offline reproduction command uses anonymous counts and aggregate scores.

```bash
shed evaluate --benchmark appworld --format official --input official_eval_report.json
shed evaluate --benchmark tau3 --format official --input simulations
shed evaluate --benchmark memory --format official --input scores
shed evaluate --benchmark popqa --format answers --input predictions.jsonl
```

The answers format uses `id`, `prediction` and `answers`. The default format accepts JSONL records with a unique string `id` and a `score` in [0, 1]. Use zero-based `trial` for repeated runs. Add `group` for domains, scenarios, memory backends, AgentDojo splits or BFCL v3 (`multi_turn` and `other`). Terminal results require explicitly verified outcomes.

The interactive average weights τ-bench Pass¹, AppWorld SGC, weighted ACEBench, AgentDojo micro benign utility and BFCL v3 multi-turn accuracy equally. Report TGC separately. The extension uses four-domain and three-backend means. DeepSeek Flash serves as both user simulator and natural-language assertion judge for τ³.

`shed reproduce --paired` reports percentages and task-paired differences in percentage points. It keeps repeated trials together and reports sample standard deviations for the three calibration draws.
