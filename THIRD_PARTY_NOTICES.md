# Third-party resources

SHED uses NumPy, PyTorch, Transformers, Accelerate, Safetensors and optionally PyArrow. Dependencies, model checkpoints, tokenizers and benchmark datasets retain their respective terms. Install them separately.

Model interfaces follow the [Qwen](https://huggingface.co/Qwen), [LLaDA2.2-mini](https://huggingface.co/inclusionAI/LLaDA2.2-mini) and [Nemotron](https://huggingface.co/nvidia) implementations. LLaDA generation uses [SGLang](https://github.com/sgl-project/sglang). Context-PMI follows prior work on [conditional mutual information](https://aclanthology.org/2021.acl-long.505/) and [context-aware decoding](https://aclanthology.org/2024.naacl-short.69/).

Benchmark implementations are maintained upstream. See the [evaluation registry](src/shed/evaluation/registry.py) for links. BFCL v3 aggregation follows the [frozen scoring protocol](https://github.com/ShishirPatil/gorilla/blob/61f8a4f88431703b6568742c51927ca3604c6584/berkeley-function-call-leaderboard/bfcl/eval_checker/eval_runner_helper.py). SWE-bench-Common uses the intersection of [Lite](https://www.swebench.com/lite.html) and [Verified](https://openai.com/index/introducing-swe-bench-verified/).

The comparison data cover [REAP](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed93b2b5722acc2341d421b8916404a1-Abstract-Conference.html), [RCN](https://aclanthology.org/2026.findings-emnlp.941/) and [HOPE](https://arxiv.org/abs/2609.18916). Obtain implementations from their authors. No upstream evaluation or baseline scripts are bundled.

The Qwen3 example provides aggregate statistics. The calibration sources are listed in [calibration.toml](configs/calibration.toml). Locally exported checkpoints may include tokenizer or model files from the selected parent. Review the source terms before distributing any checkpoint.
