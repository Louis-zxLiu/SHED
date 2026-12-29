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
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-5556EC?style=flat-square&amp;labelColor=0F172A" alt="MIT 许可证"></a><br>
  <sub><a href="README.md">English</a> · <b>简体中文</b></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.43735">论文</a> · <a href="#快速开始">快速开始</a> · <a href="docs/reproduction.md">模型剪枝</a> · <a href="docs/evaluation.md">评测</a> · <a href="#引用">引用</a>
</p>

[![在该 API 迁移示例中，文档提供了更新后的参数名称，SHED 优先保留将文档信息转化为正确工具调用的能力。](assets/teaser.png)](assets/teaser.png)

## 摘要

代码智能体可通过检索与工具按需获取外部事实，但仍依赖模型自身容量完成规划、证据理解与交互执行。由此我们提出核心问题：<em>大语言模型中的参数知识能否与智能体能力解耦？</em>通过对四个稀疏混合专家模型进行探测与等预算干预，我们发现事实回忆与交互执行在路由专家层面呈部分分离，但开卷阅读与问答偏好专家耦合，且长提示容易掩盖短动作贡献。为此，我们提出免训练专家选择方法 SHED，基于归一化局部表示位移衡量执行与证据利用贡献，提升短动作与文档增益答案词元权重并按层内特异性排序。在三代 Qwen 模型上，50% 剪枝使闭卷回忆降至父模型 40% 以下，同时保留逾 89% 的开卷准确率与逾 88% 的交互均分，并使单卡 8K 并发 KV 容量翻倍。SHED 在 50% 与 62.5% 下均优于三种基线，62.5% 时领先幅度扩大至 4.0–6.5 分，且无需调参即可迁移至扩散与混合 Mamba-2 架构。进一步分析表明，剪枝通过削弱参数先验提升反事实忠实度，并在多步控制、读后综合与不同后训练检查点上揭示出清晰的可压缩边界。

[![SHED 衡量专家对过程执行和证据利用的贡献，调整短动作的权重，再按层选择保留的专家。](assets/method.png)](assets/method.png)

## 快速开始

克隆仓库后，用 Python 3.11 或更高版本运行 CPU 示例。示例使用合成统计量，从每层 8 个专家中选出 4 个，无需下载模型或使用 GPU。

```bash
git clone https://github.com/RISE-X-Lab/SHED.git
cd SHED
python -m pip install -e .
python examples/quickstart.py
```

要剪枝自己的模型，请参阅[校准与导出指南](docs/reproduction.md)。SHED 支持 Qwen3、Qwen3.6、Qwen4、LLaDA2.2-mini、Nemotron-3-Nano 和 Cascade-3。[评测说明](docs/evaluation.md)介绍了如何对模型输出评分。

## 引用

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

[引用信息](CITATION.cff) · [第三方资源](THIRD_PARTY_NOTICES.md)
