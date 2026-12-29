<h1 align="center"><img src="assets/logo.svg" alt="" height="36">&nbsp;SHED: Decoupling Parametric Knowledge<br>from Agentic Capabilities in Large Language Models</h1>

<p align="center">
  Zhixuan Liu<sup>1,2,*</sup> · Wenxuan Zhu<sup>2</sup> · Yu Wu<sup>1</sup> · Wenjun Wang<sup>3</sup><br>
  Xuning He<sup>1</sup> · Xue Jiang<sup>4,5</sup> · Yihong Dong<sup>1,✉</sup><br>
  <sup>1</sup> Shanghai Jiao Tong University &nbsp; <sup>2</sup> Soochow University &nbsp; <sup>3</sup> Hong Kong Polytechnic University<br>
  <sup>4</sup> Shanghai Qi Zhi Institute &nbsp; <sup>5</sup> Peking University<br>
  <sub>* Work done during research internships at RISE-X Lab, School of Computer Science, Shanghai Jiao Tong University. &nbsp; ✉ <a href="mailto:dongyh@sjtu.edu.cn">dongyh@sjtu.edu.cn</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.43735"><img src="https://img.shields.io/badge/arXiv-2612.43735-B31B1B?style=flat-square&amp;labelColor=0F172A" alt="arXiv:2612.43735"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-2563EB?style=flat-square&amp;labelColor=0F172A" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5556EC?style=flat-square&amp;labelColor=0F172A" alt="MIT license"></a><br>
  <sub><b>English</b> · <a href="README.zh-CN.md">简体中文</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.43735">Paper</a> · <a href="#quick-start">Quick start</a> · <a href="docs/reproduction.md">Pruning</a> · <a href="docs/evaluation.md">Evaluation</a> · <a href="#citation">Citation</a>
</p>

[![In this API migration example, documentation supplies the updated parameter name. SHED prioritizes preserving the ability to translate this information into a correct tool call.](assets/teaser.png)](assets/teaser.png)

## Abstract

Coding agents can acquire facts on demand via retrieval and tools, yet still rely on model capacity to plan, interpret evidence, and act. We therefore ask: *Can parametric knowledge be decoupled from agentic capabilities in LLMs?* Probing and intervening on four sparse mixture-of-experts models, we find that factual recall and interactive execution partially dissociate across routed experts, whereas open-book reading shares QA-preferring experts and long prompts obscure short actions. We propose SHED, a training-free method scoring experts by post-normalization shifts in execution and evidence use, upweighting short actions and passage-aided answer tokens via specificity. Across three Qwen generations, 50% pruning cuts closed-book recall below 40% of the parent while keeping over 89% of open-book accuracy and 88% of interactive score, doubling concurrent 8K KV capacity. SHED leads all three baselines at 50% and 62.5%, widening its margin to 4.0–6.5 points at 62.5%, and transfers without retuning to diffusion and hybrid Mamba-2 MoEs. Analysis further traces counterfactual gains to weakened priors and maps boundaries across multi-step control, synthesis, and post-trained checkpoints.

[![SHED scores experts for execution and evidence use, balances short actions, and retains the top experts in each layer.](assets/method.png)](assets/method.png)

## Quick start

Clone the repository and run the CPU example with Python 3.11 or later. It uses synthetic statistics to select four of eight experts per layer. No checkpoint or GPU is needed.

```bash
git clone https://github.com/RISE-X-Lab/SHED.git
cd SHED
python -m pip install -e .
python examples/quickstart.py
```

To prune your own checkpoint, follow the [calibration and export guide](docs/reproduction.md). SHED supports Qwen3, Qwen3.6, Qwen4, LLaDA2.2-mini, Nemotron-3-Nano and Cascade-3. See [evaluation](docs/evaluation.md) for scoring benchmark predictions.

## Citation

```bibtex
@misc{liu2026shed,
  title         = {{SHED}: Decoupling Parametric Knowledge from Agentic Capabilities in Large Language Models},
  author        = {Liu, Zhixuan and Zhu, Wenxuan and Wu, Yu and Wang, Wenjun and He, Xuning and Jiang, Xue and Dong, Yihong},
  year          = {2026},
  eprint        = {2612.43735},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.43735}
}
```

[Citation metadata](CITATION.cff) · [Third-party resources](THIRD_PARTY_NOTICES.md)
