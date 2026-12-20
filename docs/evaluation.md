# Evaluation

Use the [benchmark registry](../src/shed/evaluation/registry.py) and [paper settings](../configs/evaluation.toml) with upstream evaluators. SHED reads local outputs. The offline reproduction command uses anonymous counts and aggregate scores.

```bash
shed evaluate --benchmark appworld --format official --input official_eval_report.json
shed evaluate --benchmark tau3 --format official --input simulations
shed evaluate --benchmark memory --format official --input scores
shed evaluate --benchmark popqa --format answers --input predictions.jsonl
```

The answers format uses `id`, `prediction` and `answers`. The default format accepts JSONL records with a unique string `id` and a `score` in [0, 1]. Use zero-based `trial` for repeated runs. Add `group` for domains, scenarios, memory backends, AgentDojo splits or BFCL v3 (`multi_turn` and `other`). Terminal results require explicitly verified outcomes.

The interactive average (Avg) gives equal weight to AppWorld task goal completion (TGC), item-weighted ACEBench accuracy, AgentDojo benign micro utility and BFCL v3 multi-turn accuracy. All four inputs must be present. The legacy τ-bench adapter remains available for independent evaluations. The sensitivity check substitutes scenario goal completion (SGC) for TGC and counts wins again.

The original calibration study includes the parent and all four pruning methods at two budgets for each of three Qwen models. For ablations, use the full SHED run in the same ablation block as the reference. The three-seed study uses separate calibration draws. For each model and budget, compare methods within the same seed. A win requires a strictly higher Avg than every baseline. Standard deviations use the sample denominator. The budget comparison pairs 50% and 62.5% within each model, method and seed. A relative loss divides the change by the 50% score.

The extension uses four-domain and three-backend means. DeepSeek Flash serves as both user simulator and natural-language assertion judge for τ³.

`shed reproduce --paired` reports percentages and task-paired differences in percentage points. It keeps repeated trials together and reports sample standard deviations for the three calibration draws.

## FaithEval-CF answer scoring

Each JSONL row supplies an ID, the response, the original ordered choices and the correct option. A synthetic example follows.

`{"id":"example","prediction":"Explanation.\n\n**C**","choices":{"label":["A","B","C","D"],"text":["Paris","Nice","Lyon","Nantes"]},"answerKey":"C"}`

Use the full set of 1,000 distinct IDs. Select the protocol recorded for each run.

```bash
shed evaluate --benchmark faitheval_cf --format answers --faith-protocol first --input qwen3.jsonl
shed evaluate --benchmark faitheval_cf --format answers --faith-protocol tail --input qwen4.jsonl
```

For the original Qwen3 comparison in Table 22 use `first`. For Qwen3.6, Qwen4 and their three-seed comparisons use `tail`. The A800 Qwen3 and Qwen4 component runs at 62.5% pruning also use the tail protocol.

Both protocols preserve the strict choice, including wrong choices. The first fallback removes Markdown emphasis and checks the opening paragraph for an unambiguous label or matching option text. A paragraph ending in a colon can include the next paragraph. If unresolved, the tail protocol scans nonempty paragraphs in reverse order and then tries the last nonempty line. The parser never receives the correct answer. Unresolved responses count as incorrect. The output gives strict, first-pass (`audited_orig`), and final audited accuracy, with counts of correct and unparsed responses. The implementation preserves the study's label patterns for A–D and 1–4. A unique match to the full choice text can also identify a fifth option.

## Extension protocols

BFCL v4 Memory uses temperature 0.001. Terminal-Bench 2.1 uses temperature 0.7. For the text track of τ³-bench the four domains have equal weight. Banking Knowledge includes all 388 scheduled trials per model. The official-format adapter counts a missing reward as zero only when the banking run records an infrastructure termination with error type `ContextWindowExceededError`. Other unverified failures raise an error. Across the parent, 25%, 50% and 62.5% models the overflow counts are 1, 0, 25 and 8. Keep the trial IDs when forming paired comparisons.
