# Third-party resources

SHED uses NumPy, PyTorch, Transformers, Accelerate, Safetensors and optionally PyArrow. Dependencies, model checkpoints, tokenizers and benchmark datasets retain their respective terms. Install them separately.

Model interfaces follow the [Qwen](https://huggingface.co/Qwen), [LLaDA2.2-mini](https://huggingface.co/inclusionAI/LLaDA2.2-mini) and [Nemotron](https://huggingface.co/nvidia) implementations. LLaDA generation uses [SGLang](https://github.com/sgl-project/sglang). Context-PMI follows prior work on [conditional mutual information](https://aclanthology.org/2021.acl-long.505/) and [context-aware decoding](https://aclanthology.org/2024.naacl-short.69/).

Benchmark implementations are maintained upstream. See the [evaluation registry](src/shed/evaluation/registry.py) for links. BFCL v3 aggregation follows the [frozen scoring protocol](https://github.com/ShishirPatil/gorilla/blob/61f8a4f88431703b6568742c51927ca3604c6584/berkeley-function-call-leaderboard/bfcl/eval_checker/eval_runner_helper.py). SWE-bench-Common uses the intersection of [Lite](https://www.swebench.com/lite.html) and [Verified](https://openai.com/index/introducing-swe-bench-verified/). Three-seed long-horizon studies follow the [ACON](https://proceedings.mlr.press/v306/kang26b.html) test splits for [OfficeBench](https://arxiv.org/abs/2407.19056) and 8-Objective QA built on [Natural Questions](https://aclanthology.org/Q19-1026/).

The calibration sources are listed in [calibration.toml](configs/calibration.toml). Locally exported checkpoints may include tokenizer or model files from the selected parent. Review the source terms before distributing any checkpoint.
