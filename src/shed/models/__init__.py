"""Model contracts are explicit. A budget always counts routed experts."""

from dataclasses import dataclass, replace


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
    "llada22": Architecture("inclusionAI/LLaDA2.2-mini", tuple(range(1, 20)), 256, 8, 65536),
    "nemotron": Architecture(
        "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
        (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51),
        128,
        6,
    ),
}

# Identical routed shapes, distinct checkpoints and calibration statistics.
MODELS["cascade3"] = replace(MODELS["nemotron"], model_id="nvidia/Nemotron-Labs-Cascade-3-30B-A3B")
NEMOTRON_FAMILIES = ("nemotron", "cascade3")

# The two 40-layer Qwen models have indistinguishable expert dimensions.
QWEN_MOE_TYPES = {"qwen36": "qwen3_5_moe", "qwen4": "qwen4_moe"}

LLADA_BLOCK_SIZE = 32
LLADA_CAPACITY = 48
LLADA_MASK = 156895
LLADA_EOS = 156892
LLADA_ROLE_END = 156900


def check_parent_type(family, config):
    if family in QWEN_MOE_TYPES:
        expected = QWEN_MOE_TYPES[family]
        if config.get("model_type") != expected:
            raise ValueError(f"{family} requires parent model_type={expected}")


def validate_llada_config(cfg, spec):
    """Only the first layer is dense. Block routing precedes token top-k."""
    expected = dict(
        model_type="llada2_moe",
        num_hidden_layers=len(spec.layers) + 1,
        first_k_dense_replace=1,
        num_experts=spec.experts,
        num_experts_per_tok=spec.top_k,
        num_shared_experts=1,
        moe_router_enable_expert_bias=True,
        block_size=LLADA_BLOCK_SIZE,
    )
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError("Unexpected LLaDA2.2-mini configuration")
    capacity = cfg.get("expert_capacity")
    if not isinstance(capacity, int) or not spec.top_k <= capacity <= spec.experts:
        raise ValueError("Invalid LLaDA expert_capacity")
    if spec == MODELS["llada22"] and capacity != LLADA_CAPACITY:
        raise ValueError("LLaDA2.2-mini expects expert_capacity=48")


def budget(family, ratio):
    spec = MODELS[family]
    k = spec.experts * (1 - ratio)
    if family == "llada22" and k < LLADA_CAPACITY:
        raise ValueError("LLaDA block routing requires at least 48 retained experts")
    if not spec.top_k <= k < spec.experts or not float(k).is_integer():
        raise ValueError("The pruning ratio must give an integral routed budget >= top-k")
    return int(k)
