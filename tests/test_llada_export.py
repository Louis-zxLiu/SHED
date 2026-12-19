"""Small offline LLaDA checkpoints with individually indexed expert weights."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from shed.models import Architecture
from shed.pruning.export import INDEX, export_checkpoint, verify_checkpoint

SPEC = Architecture("tiny", (1, 2), 4, 2)
MASK = [[1, 2, 3], [0, 2, 3]]
PARTS = ("gate_proj", "up_proj", "down_proj")
MODULES = (
    "configuration_llada2_moe.py",
    "modeling_llada2_moe.py",
    "tokenization_llada2.py",
    "tool_declaration_ts.py",
)


@pytest.fixture
def parent(tmp_path):
    src = tmp_path / "parent"
    src.mkdir()
    cfg = dict(
        model_type="llada2_moe",
        num_hidden_layers=3,
        first_k_dense_replace=1,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=1,
        expert_capacity=3,
        block_size=32,
        moe_router_enable_expert_bias=True,
    )
    (src / "config.json").write_text(json.dumps(cfg))
    for name in (*MODULES, "unused.py"):
        (src / name).write_text(f"# {name}")
    shards = [{"model.layers.0.mlp.up_proj.weight": torch.ones(6, 4)}, {}]
    for layer in SPEC.layers:
        prefix = f"model.layers.{layer}.mlp."
        shards[0][prefix + "gate.weight"] = torch.arange(16).reshape(4, 4).bfloat16()
        shards[1][prefix + "gate.expert_bias"] = torch.arange(4).float() + 0.25
        for i, part in enumerate(PARTS):
            shards[1][prefix + f"shared_experts.{part}.weight"] = torch.ones(4, 4)
            for old in range(4):
                key = prefix + f"experts.{old}.{part}.weight"
                shards[old % 2][key] = torch.full((4, 4), 100 * layer + 10 * i + old).bfloat16()
    weights = {}
    for i, shard in enumerate(shards):
        name = f"{i}.safetensors"
        save_file(shard, src / name)
        weights.update({k: name for k in shard})
    (src / INDEX).write_text(json.dumps({"weight_map": weights}))
    return src


def test_compact_llada(parent, tmp_path):
    dst = tmp_path / "child"
    receipt = export_checkpoint(parent, dst, "llada22", MASK, architecture=SPEC)
    assert receipt == verify_checkpoint(parent, dst, "llada22", MASK, architecture=SPEC)
    config = json.loads((parent / "config.json").read_bytes())
    assert json.loads((dst / "config.json").read_bytes()) == {**config, "num_experts": 3}
    assert {f.name for f in dst.glob("*.py")} == set(MODULES)

    def tensors(path):
        return {k: v for f in path.glob("*.safetensors") for k, v in load_file(f).items()}

    src, out = tensors(parent), tensors(dst)
    assert len(src) - len(out) == 2 * len(PARTS)
    for key, value in src.items():
        if "layers.0." in key or ".shared_experts." in key:
            assert torch.equal(value, out[key])
    for layer, kept in zip(SPEC.layers, MASK, strict=True):
        prefix = f"model.layers.{layer}.mlp."
        for suffix in ("gate.weight", "gate.expert_bias"):
            assert torch.equal(out[prefix + suffix], src[prefix + suffix][kept])
        for new, old in enumerate(kept):
            for part in PARTS:
                key = prefix + "experts.{}." + part + ".weight"
                assert torch.equal(out[key.format(new)], src[key.format(old)])

    (dst / MODULES[0]).write_text("# changed")
    with pytest.raises(ValueError, match="model code mismatch"):
        verify_checkpoint(parent, dst, "llada22", MASK, architecture=SPEC)


def test_require_block_capacity_and_bias(parent, tmp_path):
    dst = tmp_path / "child"
    with pytest.raises(ValueError, match="expert_capacity"):
        export_checkpoint(parent, dst, "llada22", [[0, 1], [2, 3]], architecture=SPEC)
    index = json.loads((parent / INDEX).read_bytes())
    del index["weight_map"]["model.layers.1.mlp.gate.expert_bias"]
    (parent / INDEX).write_text(json.dumps(index))
    with pytest.raises(ValueError, match="gate.expert_bias"):
        export_checkpoint(parent, dst, "llada22", MASK, architecture=SPEC)
    assert not dst.exists()
