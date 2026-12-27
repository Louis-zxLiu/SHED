<h1 align="center">SHED: Decoupling Parametric Knowledge<br>from Agentic Capabilities</h1>

<p align="center">
  Zhixuan Liu<sup>1</sup> · Wenxuan Zhu<sup>2</sup> · Yihong Dong<sup>1,✉</sup><br>
  <sup>1</sup> Shanghai Jiao Tong University &nbsp; <sup>2</sup> Soochow University
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-2563EB?style=flat-square&amp;labelColor=0F172A" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5556EC?style=flat-square&amp;labelColor=0F172A" alt="MIT license"></a><br>
  <sub><b>English</b> · <a href="README.zh-CN.md">简体中文</a></sub>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="docs/reproduction.md">Pruning</a> · <a href="docs/evaluation.md">Evaluation</a> · <a href="#citation">Citation</a>
</p>

## Abstract

Coding agents can acquire facts on demand via retrieval and tools, yet still rely on model capacity to plan, interpret evidence, and act. We therefore ask: *Can parametric knowledge be decoupled from agentic capabilities?* Probing and intervening on four sparse mixture-of-experts models, we find that factual recall and interactive execution partially dissociate across routed experts, whereas open-book reading shares QA-preferring experts and long prompts obscure short actions. We propose SHED, a training-free method scoring experts by post-normalization shifts in execution and evidence use, upweighting short actions and passage-aided answer tokens via specificity. Across three Qwen generations, 50% pruning cuts closed-book recall below 40% of the parent while keeping over 89% of open-book accuracy and 88% of interactive score, doubling concurrent 8K KV capacity. SHED leads all three baselines at 50% and 62.5%, widening its margin to 4.0–6.5 points at 62.5%, and transfers without retuning to diffusion and hybrid Mamba-2 MoEs. Analysis further traces counterfactual gains to weakened priors and maps boundaries across multi-step control, synthesis, and post-trained checkpoints.

[![SHED scores experts for execution and evidence use, balances short actions, and retains the top experts in each layer.](assets/method.png)](assets/method.png)

## Quick start

With Python 3.11 or later, run the CPU example from the repository root. It uses synthetic statistics to select four of eight experts per layer. No checkpoint or GPU is needed.

```bash
python -m pip install -e .
python examples/quickstart.py
```

To prune your own checkpoint, follow the [calibration and export guide](docs/reproduction.md). SHED supports Qwen3, Qwen3.6, Qwen4, LLaDA2.2-mini, Nemotron-3-Nano and Cascade-3. See [evaluation](docs/evaluation.md) for scoring benchmark predictions.

## Citation

```bibtex
@misc{liu2026shed,
  title  = {{SHED}: Decoupling Parametric Knowledge from Agentic Capabilities},
  author = {Liu, Zhixuan and Zhu, Wenxuan and Dong, Yihong},
  year   = {2026},
  url    = {https://github.com/Louis-zxLiu/SHED}
}
```

[Citation metadata](CITATION.cff) · [Third-party resources](THIRD_PARTY_NOTICES.md)
