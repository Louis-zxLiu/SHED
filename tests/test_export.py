import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from shed.models import Architecture
from shed.pruning.export import export_checkpoint, verify_checkpoint


@pytest.mark.parametrize("family", ["qwen3", "qwen36", "qwen4", "nemotron", "cascade3"])
def test_physical_export(family, tmp_path):
    src = tmp_path / "parent"
    src.mkdir()
    dst = tmp_path / "pruned"
    spec = Architecture("", (0, 1), 4, 2)
    mask = [[1, 2], [0, 3]]
    config = dict(num_experts_per_tok=2)
    nemo = family in ("nemotron", "cascade3")
    config["n_routed_experts" if nemo else "num_experts"] = 4
    nested = family in ["qwen36", "qwen4"]
    if nested:
        kind = "qwen4_moe" if family == "qwen4" else "qwen3_5_moe"
        config = {"model_type": kind, "text_config": config}
    (src / "config.json").write_text(json.dumps(config))
    shards = [{}, {}]
    for i in spec.layers:
        prefix = (
            f"model.language_model.layers.{i}.mlp."
            if nested
            else f"model.layers.{i}.mlp."
            if family == "qwen3"
            else f"backbone.layers.{i}.mixer."
        )
        shards[0][prefix + "gate.weight"] = torch.randn(4, 8)
        shards[1][prefix + "shared_expert.weight"] = torch.randn(4, 8)
        if nemo:
            shards[0][prefix + "gate.e_score_correction_bias"] = torch.arange(4)
        if nested:
            for key in ("gate_up_proj", "down_proj"):
                shards[1][prefix + "experts." + key] = torch.randn(4, 3, 8).bfloat16()
        else:
            for idx in range(4):
                for key in (
                    ["up_proj", "down_proj"] if nemo else ["gate_proj", "up_proj", "down_proj"]
                ):
                    shards[idx % 2][prefix + f"experts.{idx}.{key}.weight"] = torch.full(
                        (2, 3), idx
                    )
    weight_map = {}
    for i, v in enumerate(shards):
        save_file(v, src / f"{i}.safetensors")
        weight_map.update({k: f"{i}.safetensors" for k in v})
    (src / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=weight_map)))
    if nested:
        other = "qwen4" if family == "qwen36" else "qwen36"
        with pytest.raises(ValueError, match="model_type"):
            export_checkpoint(src, dst, other, mask, architecture=spec)
        assert not dst.exists()
    receipt = export_checkpoint(src, dst, family, mask, architecture=spec)
    assert receipt == verify_checkpoint(src, dst, family, mask, architecture=spec)
    output = {k: v for file in dst.glob("*.safetensors") for k, v in load_file(file).items()}
    for i, v in enumerate(shards):
        for k, t in v.items():
            if "shared_expert" in k:
                assert torch.equal(t, output[k])
            if ".gate." in k:
                assert torch.equal(t[mask[int(k.split("layers.")[1][0])]], output[k])
    if not nested:
        assert all(
            int(t[0, 0]) == mask[int(k.split("layers.")[1][0])][int(k.split("experts.")[1][0])]
            for k, t in output.items()
            if "experts." in k
        )
    with pytest.raises(FileExistsError):
        export_checkpoint(src, dst, family, mask, architecture=spec)
    bad = load_file(dst / "0.safetensors")
    bad[next(iter(bad))].fill_(77)
    save_file(bad, dst / "0.safetensors")
    with pytest.raises(ValueError, match="Tensor mismatch"):
        verify_checkpoint(src, dst, family, mask, architecture=spec)
