# SHED

**Decoupling Parametric Knowledge from Agency in MoE Agents**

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

Five-suite interactive average (%), using AppWorld SGC.

| Model | Parent | SHED 50% | SHED 62.5% |
| --- | ---: | ---: | ---: |
| Qwen3 | 44.4 | 43.2 | 33.9 |
| Qwen3.6 | 63.1 | 61.8 | 57.8 |
| Qwen4 | 69.5 | 59.4 | 56.4 |

[Main results](results/main.csv) · [Ablations](results/ablations.csv) · [Seed study](results/seeds.csv) · [Qwen4 extension](results/extension.csv)

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Third-party resources](THIRD_PARTY_NOTICES.md)
