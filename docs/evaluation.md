# Evaluation

Collect predictions with the [benchmark harnesses](../src/shed/evaluation/registry.py) using the [evaluation settings](../configs/evaluation.toml). Use `shed evaluate` to score your own outputs locally.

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
- **Long-horizon three-seed suites.** OfficeBench (`officebench`) uses the ACON test split of 95 binary subtasks across 46 workflow groups with a 50-step budget. 8-Objective QA (`eight_obj_qa`) evaluates 100 eight-question Natural Questions bundles (800 items) across retrieval (ACON `smolagents` `WikipediaRetrieverTool` over local Lucene BM25 `wiki-18.jsonl`, top-$k \le 10$), closed-book and oracle conditions, and accepts either normalized JSONL or `--format answers`.
- **QA.** For PopQA, TriviaQA, HotpotQA and 8-Objective QA, supply `id`, `prediction` and a nonempty list of answer strings, e.g. `"answers": ["Paris"]`.

## Metrics

The paper averages AppWorld TGC, item-weighted ACEBench accuracy, AgentDojo benign micro utility and BFCL v3 multi-turn accuracy with equal weights. The AppWorld adapter also reports SGC, which requires success on all three tasks in a scenario.

For a paired analysis, align both runs by task ID before calling [`estimate`](../src/shed/evaluation/paired.py). Pass one integer array of differences in success counts per domain, with one entry per task. Set `trials` to the number of attempts per task. Domains receive equal weight. The return values are the mean difference in percentage points, the lower and upper 95% bootstrap limits and a two-sided randomization p-value. Use `adjust` to append Holm-adjusted p-values to a dictionary of related estimates.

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
