# Third-party resources

SHED uses NumPy, PyTorch, Transformers, Accelerate, Safetensors and optionally PyArrow. Dependencies, model checkpoints, tokenizers and benchmark datasets retain their respective terms. Install them separately.

Model interfaces follow the [Qwen](https://huggingface.co/Qwen) and [Nemotron](https://huggingface.co/nvidia) implementations. Context-PMI follows prior work on [conditional mutual information](https://aclanthology.org/2021.acl-long.505/) and [context-aware decoding](https://aclanthology.org/2024.naacl-short.69/).

Benchmark implementations are maintained upstream. See the [evaluation registry](src/shed/evaluation/registry.py) for links. The paper's baseline comparisons use the same parent, trajectory draw and per-layer budget. This distribution contains SHED only.
