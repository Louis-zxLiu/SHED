"""Model contracts are explicit. A budget always counts routed experts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Architecture:
    model_id: str
    layers: tuple[int, ...]
    experts: int
    top_k: int
    max_length: int = 8192


MODELS = {
    "qwen3": Architecture("Qwen/Qwen3-30B-A3B-Instruct-2507", tuple(range(48)), 128, 8),
    "qwen36": Architecture("Qwen/Qwen3.6-35B-A3B", tuple(range(40)), 256, 8),
    "qwen4": Architecture("Qwen/Qwen4-35B-A3B", tuple(range(40)), 256, 8),
    "nemotron": Architecture(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51),
        128,
        6,
    ),
}


def budget(family, ratio):
    spec = MODELS[family]
    k = spec.experts * (1 - ratio)
    if not spec.top_k <= k < spec.experts or not float(k).is_integer():
        raise ValueError("The pruning ratio must give an integral routed budget >= top-k")
    return int(k)
