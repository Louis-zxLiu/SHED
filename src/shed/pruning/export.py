"""Physically compact experts. Never link into or overwrite the parent."""

import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..core import mask_hash
from ..core.selection import validate_mask
from ..models import MODELS, NEMOTRON_FAMILIES, check_parent_type, validate_llada_config

INDEX = "model.safetensors.index.json"
NATIVE_MODULES = {
    "qwen4": (
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
        "processing_qwen4.py",
        "qwen4_detector.py",
    ),
    "llada22": (
        "configuration_llada2_moe.py",
        "modeling_llada2_moe.py",
        "tokenization_llada2.py",
        "tool_declaration_ts.py",
    ),
}


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf8")


def shards(path):
    if (path / INDEX).is_file():
        table = load(path / INDEX)["weight_map"]
        if not table:
            raise ValueError("Empty weight map")
        files = defaultdict(set)
        for key, name in table.items():
            if (
                Path(name).name != name
                or not name.endswith(".safetensors")
                or any(x in name for x in ("/", "\\", ":"))
            ):
                raise ValueError("Invalid shard path")
            files[name].add(key)
        return files
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        return {"model.safetensors": set(f.keys())}


def layout(parent, family, mask, spec):
    """Map parent tensor names to compact names and optional row selections."""
    config = load(parent / "config.json")
    check_parent_type(family, config)
    cfg = config.get("text_config", config)
    nemo = family in NEMOTRON_FAMILIES
    if family == "llada22":
        validate_llada_config(cfg, spec)
    nkey = "n_routed_experts" if nemo else "num_experts"
    if cfg[nkey] != spec.experts or cfg.get("num_experts_per_tok", spec.top_k) != spec.top_k:
        raise ValueError("Parent expert or router configuration differs")
    capacity = cfg["expert_capacity"] if family == "llada22" else None
    keep = validate_mask(mask, spec, capacity=capacity)
    cfg[nkey] = keep
    if nemo and "num_local_experts" in cfg:
        cfg["num_local_experts"] = keep
    files = shards(parent)
    names = set().union(*files.values())
    changes = {}
    for index, row in zip(spec.layers, mask, strict=True):
        if nemo:
            prefix = f"backbone.layers.{index}.mixer."
        elif family in ("qwen3", "llada22"):
            prefix = f"model.layers.{index}.mlp."
        else:
            prefix = f"model.language_model.layers.{index}.mlp."
        routed = {n for n in names if n.startswith((prefix + "gate.", prefix + "experts."))}
        gate = prefix + "gate.weight"
        if gate not in routed:
            raise ValueError(f"Missing {gate}")
        changes[gate] = (gate, row)
        for suffix in ["gate.bias", "gate.e_score_correction_bias"]:
            if prefix + suffix in routed:
                changes[prefix + suffix] = (prefix + suffix, row)
        if nemo and prefix + "gate.e_score_correction_bias" not in routed:
            raise ValueError("Missing routing bias")
        if family == "llada22":
            bias = prefix + "gate.expert_bias"
            if bias not in routed:
                raise ValueError(f"Missing {bias}")
            changes[bias] = (bias, row)
        experts = prefix + "experts."
        if experts + "down_proj" in routed:
            if family == "llada22":
                raise ValueError("Expected individually indexed LLaDA experts")
            projections = ["down_proj", "up_proj"] if nemo else ["down_proj", "gate_up_proj"]
            for part in projections:
                key = experts + part
                if key not in routed:
                    raise ValueError(f"Missing {key}")
                changes[key] = (key, row)
        else:
            if not nemo and family not in ("qwen3", "llada22"):
                raise ValueError("Expected fused experts")
            mapping = {old: new for new, old in enumerate(row)}
            parts = ["up_proj", "down_proj"] if nemo else ["up_proj", "gate_proj", "down_proj"]
            for old in range(spec.experts):
                for part in parts:
                    key = f"{experts}{old}.{part}.weight"
                    if key not in routed:
                        raise ValueError(f"Missing {key}")
                    changes[key] = (
                        (f"{experts}{mapping[old]}.{part}.weight", None)
                        if old in mapping
                        else (None, None)
                    )
        if routed - changes.keys():
            raise ValueError("Unrecognized routed tensor layout")
    return config, files, changes


def converted(src, rows, spec):
    if rows is None:
        return src
    if src.shape[0] != spec.experts:
        raise ValueError("Wrong number of rows")
    return src.index_select(0, torch.tensor(rows, dtype=torch.long))


def verify_checkpoint(parent, child, family, mask, *, architecture=None):
    parent, child = Path(parent), Path(child)
    spec = architecture or MODELS[family]
    config, files, changes = layout(parent, family, mask, spec)
    if config != load(child / "config.json"):
        raise ValueError("Exported configuration mismatch")
    if family == "llada22":
        for name in NATIVE_MODULES[family]:
            source, exported = parent / name, child / name
            if source.is_file() and (
                not exported.is_file() or source.read_bytes() != exported.read_bytes()
            ):
                raise ValueError(f"Exported model code mismatch: {name}")
    dest = shards(child)
    total = 0
    count = 0
    for name, keys in files.items():
        expected = {changes.get(key, (key, None))[0] for key in keys} - {None}
        if not expected:
            continue
        if dest.get(name) != expected:
            raise ValueError("Export index mismatch")
        with (
            safe_open(parent / name, framework="pt", device="cpu") as src,
            safe_open(child / name, framework="pt", device="cpu") as dst,
        ):
            if set(src.keys()) != keys or set(dst.keys()) != expected:
                raise ValueError("Shard key mismatch")
            for key in keys:
                new, rows = changes.get(key, (key, None))
                if new is None:
                    continue
                a = converted(src.get_tensor(key), rows, spec)
                b = dst.get_tensor(new)
                if (
                    a.shape != b.shape
                    or a.dtype != b.dtype
                    or not torch.equal(
                        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)
                    )
                ):
                    raise ValueError(f"Tensor mismatch: {new}")
                total += b.numel() * b.element_size()
                count += 1
                del a, b
    if (
        count != sum(map(len, dest.values()))
        or total != load(child / INDEX)["metadata"]["total_size"]
    ):
        raise ValueError("Unexpected tensor count or byte size")
    return dict(
        tensors=count, bytes=total, keep=len(mask[0]), family=family, mask_sha256=mask_hash(mask)
    )


def export_checkpoint(parent, output, family, mask, *, architecture=None):
    spec = architecture or MODELS[family]
    parent, output = Path(parent).resolve(strict=True), Path(output)
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(parent):
        raise FileExistsError("Select a fresh destination outside the parent")
    config, files, changes = layout(parent, family, mask, spec)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "checkpoint"
        target.mkdir()
        dump(target / "config.json", config)
        for f in parent.iterdir():
            native = f.name in NATIVE_MODULES.get(family, ())
            if f.is_file() and (
                native
                or f.suffix in {".jinja", ".model", ".tiktoken"}
                or re.fullmatch(
                    r"(configuration|tokenizer(_config)?|generation_config|special_tokens_map|added_tokens|chat_template|preprocessor_config|processor_config|video_preprocessor_config|vocab)\.json|merges\.txt",
                    f.name,
                )
            ):
                shutil.copyfile(f, target / f.name)
            elif f.is_dir() and f.name in ("chat_templates", "tokenizer-compat"):
                for item in f.iterdir():
                    if (
                        item.is_file()
                        and item.suffix in {".jinja", ".json", ".model", ".tiktoken", ".txt"}
                        and not item.name.startswith(".")
                    ):
                        (target / f.name).mkdir(exist_ok=True)
                        shutil.copyfile(item, target / f.name / item.name)
        index = {}
        size = 0
        for name, keys in sorted(files.items()):
            buffer = {}
            with safe_open(parent / name, framework="pt", device="cpu") as src:
                if set(src.keys()) != keys:
                    raise ValueError("Parent shard index mismatch")
                for key in sorted(keys):
                    new, rows = changes.get(key, (key, None))
                    if new is None:
                        continue
                    if new in index:
                        raise ValueError("Duplicate exported weight")
                    tensor = converted(src.get_tensor(key), rows, spec)
                    buffer[new] = tensor
                    index[new] = name
                    size += tensor.numel() * tensor.element_size()
                if buffer:
                    save_file(buffer, target / name, metadata=src.metadata() or {"format": "pt"})
                buffer.clear()
                tensor = None
        dump(target / INDEX, dict(metadata=dict(total_size=size), weight_map=index))
        receipt = verify_checkpoint(parent, target, family, mask, architecture=spec)
        dump(target / "shed_mask.json", mask)
        dump(target / "shed_export.json", receipt)
        target.rename(output)
    return receipt
