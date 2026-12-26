"""Convert the released per-expert Nemotron weights into native stacked layers."""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open

from . import MODELS


def load(path, device):
    try:
        from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
        from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHForCausalLM
    except ModuleNotFoundError as err:
        if not err.name.startswith("transformers.models.nemotron_h"):
            raise
        raise ImportError("Install a Transformers build with native NemotronH support") from err

    path = Path(path)
    cfg = NemotronHConfig(**json.loads((path / "config.json").read_bytes()))
    with torch.device("meta"):
        model = NemotronHForCausalLM(cfg)
    files = json.loads((path / "model.safetensors.index.json").read_bytes())["weight_map"]
    blocks = {}
    for file in sorted(set(files.values())):
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("Unsafe shard name")
        with safe_open(path / file, framework="pt", device="cpu") as f:
            for key in f.keys():
                val = f.get_tensor(key)
                match = re.fullmatch(
                    r"backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight",
                    key,
                )
                if match:
                    layer, expert, part = match.groups()
                    name = (int(layer), part)
                    if name not in blocks:
                        blocks[name] = (
                            torch.empty(
                                (cfg.num_local_experts, *val.shape), device=device, dtype=val.dtype
                            ),
                            set(),
                        )
                    buf, seen = blocks[name]
                    buf[int(expert)].copy_(val)
                    seen.add(int(expert))
                else:
                    prefix, field = key.replace("backbone.", "model.", 1).rsplit(".", 1)
                    mod = model.get_submodule(prefix)
                    if field in mod._parameters:
                        setattr(mod, field, torch.nn.Parameter(val.to(device), requires_grad=False))
                    elif field in mod._buffers:
                        setattr(mod, field, val.to(device))
                    else:
                        raise KeyError(key)
    for layer in MODELS["nemotron"].layers:
        for part in ("up_proj", "down_proj"):
            buf, seen = blocks[layer, part]
            if len(seen) != cfg.num_local_experts:
                raise ValueError("Incomplete expert pack")
            setattr(
                model.model.layers[layer].mixer.experts,
                part,
                torch.nn.Parameter(buf, requires_grad=False),
            )
    if any(t.is_meta for t in [*model.parameters(), *model.buffers()]):
        raise ValueError("Incomplete Nemotron checkpoint")
    model.config.use_cache = False
    return model.eval().requires_grad_(False)
