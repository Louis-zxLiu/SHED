# Evaluation

Run `shed reproduce --paired` to recompute the main averages, core ablations, seed comparisons and Qwen4 extensions from the numeric files in [results](../results/). Use `--results DIR` to supply a different copy. This command runs offline. To collect new predictions, use the [upstream benchmark harnesses](../src/shed/evaluation/registry.py) and [evaluation settings](../configs/evaluation.toml).

## Score a run

```bash
shed evaluate --benchmark appworld --format official --input official_eval_report.json
shed evaluate --benchmark bfcl --format official --input bfcl_scores
shed evaluate --benchmark tau3 --format official --input simulations
shed evaluate --benchmark memory --format official --input scores
shed evaluate --benchmark popqa --format answers --input predictions.jsonl
```

- **BFCL v3.** Point to one model's directory containing 17 `BFCL_v3_*_score.json` files. The reader checks each header. The [v3 protocol](https://gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html) weights Non-Live, Live and Multi-Turn equally. Within Non-Live the three Simple languages share one category. Live uses item counts and Multi-Turn averages four subsets.
- **Normalized JSONL.** Each record has a unique task `id` within its group, a `score` from 0 to 1, and a zero-based `trial` for repeated runs. Set `group` for scenarios, domains, memory backends and AgentDojo splits. BFCL v3 requires all [17 category names and item counts](../src/shed/evaluation/bfcl.py) across 4,441 binary outcomes.
- **Execution.** Terminal-Bench and SWE-bench-Common require binary scores and `verified: true`. Use the 93-task intersection of the Lite and Verified test splits for SWE-bench-Common. The CLI checks counts. The caller must supply the correct task IDs.
- **QA.** For PopQA, TriviaQA and HotpotQA, supply `id`, `prediction` and a nonempty list of answer strings, e.g. `"answers": ["Paris"]`.

## Paper metrics

Avg weights AppWorld TGC, item-weighted ACEBench accuracy, AgentDojo benign micro utility and BFCL v3 multi-turn accuracy equally. We also report wins with AppWorld SGC. A win requires beating all baselines within the same model, budget and seed. SD uses the sample denominator.

Each row must identify its calibration protocol. Use `parent_generated` in [seeds.csv](../results/seeds.csv) and `matched_reference` in [reference_sequences.csv](../results/reference_sequences.csv). Each file covers four methods, two models, two budgets and three seeds.

Table 31 pairs each pruned model with its parent by task. [Count histograms](../results/paired_counts.json) keep the four checkpoints aligned without storing task text. We resample within each τ³ domain, keep memory backends together per question, and keep all attempts on one task together. Holm correction covers 12 suite comparisons and separately 9 memory-backend contrasts. Reported confidence intervals are unadjusted.

The τ³ text track uses four equally weighted domains. DeepSeek Flash simulates users and judges natural-language assertions. The adapter assigns zero to banking trials with no reward and an infrastructure termination marked `ContextWindowExceededError`. Other incomplete simulations raise an error.

## FaithEval-CF

Supply 1,000 JSONL records with the original choice order, for example

```json
{"id":"example","prediction":"Explanation.\n\n**C**","choices":{"label":["A","B","C","D"],"text":["Paris","Nice","Lyon","Nantes"]},"answerKey":"C"}
```

```bash
shed evaluate --benchmark faitheval_cf --format answers --faith-protocol first --input qwen3.jsonl
shed evaluate --benchmark faitheval_cf --format answers --faith-protocol tail --input qwen4.jsonl
```

Use `first` for the original Qwen3 results in Table 29. Use `tail` for Qwen3.6, Qwen4, the seed study and the Qwen3/Qwen4 62.5% component comparisons on A800. Both protocols keep strict choices, including wrong ones. For unresolved predictions, `first` checks the opening paragraph after stripping emphasis. The `tail` protocol also checks paragraphs in reverse order and the last nonempty line. Explicit label patterns cover A–D and 1–4. A fifth option can match by its full text. Unresolved answers count as incorrect.
