# SHED

**Decoupling Parametric Knowledge from Agentic Capabilities**

SHED prunes routed experts without training. It ranks experts by their contributions to procedural execution and evidence use, then keeps a fixed number per layer.

![SHED calibration and expert selection](assets/method.png)

## Quick start

From the repository root with Python 3.11+, reproduce the Qwen3 mask on CPU. The [example](examples/prune_qwen.py) uses aggregate statistics and requires no model download.

```bash
pip install -e .
python examples/prune_qwen.py
shed select --family qwen3 --stats examples/qwen3.npz --pruning-ratio 0.625 --output mask.json
```

## Prune a checkpoint

Set `PARENT` to a local copy of [Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507). Use a fresh output directory.

```bash
pip install -e ".[export]"
shed prune --family qwen3 --model "$PARENT" --stats examples/qwen3.npz --output outputs/shed-50
shed verify --family qwen3 --model "$PARENT" --checkpoint outputs/shed-50
```

[Calibration, probes and model support](docs/reproduction.md) · [Benchmark scoring](docs/evaluation.md)

## Results

Mean of AppWorld TGC, ACEBench weighted accuracy, AgentDojo benign micro utility and BFCL v3 multi-turn accuracy (%).

| Model | Parent | SHED 50% | SHED 62.5% |
| --- | ---: | ---: | ---: |
| Qwen3 | 46.9 | 45.7 | 36.5 |
| Qwen3.6 | 68.1 | 66.2 | 62.6 |
| Qwen4 | 70.8 | 62.9 | 58.9 |

Run `shed reproduce --paired` to recompute scores and paired comparisons from the [bundled results](results/).

[MIT license](LICENSE) · [Citation](CITATION.cff) · [Third-party resources](THIRD_PARTY_NOTICES.md)
