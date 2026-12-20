# SHED

**Decoupling Parametric Knowledge from Agentic Capabilities**

SHED prunes routed experts without training. It scores how much each expert changes the normalized residual during procedural tasks and evidence-grounded reading, then keeps the highest-scoring experts in each layer.

![SHED calibration, scoring and physical expert selection](assets/method.png)

## Quick start

Python 3.11+ · no GPU or model download required for the example and paper tables.

```bash
pip install -e .
python examples/quickstart.py
shed reproduce --results results --paired
```

## Prune a model

```bash
pip install -e ".[pruning]"
shed prune --family qwen3 --model "$PARENT" --stats stats.npz \
  --config configs/shed.toml --output outputs/shed-50
shed verify --family qwen3 --model "$PARENT" --checkpoint outputs/shed-50
```

Use a local parent checkpoint and its matching statistics. [Prepare calibration statistics](docs/reproduction.md) or [evaluate predictions](docs/evaluation.md).

| Family | Routed experts per layer | Keep at 50% | Keep at 62.5% |
| --- | ---: | ---: | ---: |
| Qwen3-30B-A3B | 128 | 64 | 48 |
| Qwen3.6-35B-A3B | 256 | 128 | 96 |
| Qwen4-35B-A3B | 256 | 128 | 96 |
| [LLaDA2.2-mini](docs/reproduction.md#llada22-mini) | 256 | 128 | 96 |

## Results

Mean score (%) across AppWorld SGC, weighted ACEBench, AgentDojo benign micro utility and BFCL v3 multi-turn accuracy, using the original calibration set.

| Model | Parent | SHED 50% | SHED 62.5% |
| --- | ---: | ---: | ---: |
| Qwen3 | 43.2 | 42.0 | 33.5 |
| Qwen3.6 | 62.7 | 62.7 | 58.1 |
| Qwen4 | 68.4 | 57.4 | 54.9 |

In a separate three-seed study on Qwen3.6 and Qwen4, SHED ranked first on the four-benchmark mean in all 12 model, budget and seed combinations. At 50% pruning, it also ranked first in all six comparisons when the baselines used the same open-book reference sequences.

[Main results](results/main.csv) · [Ablations](results/ablations.csv) · [Seed study](results/seeds.csv) · [Matched references](results/reference_sequences.csv) · [Qwen4 extension](results/extension.csv)

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Third-party resources](THIRD_PARTY_NOTICES.md)
