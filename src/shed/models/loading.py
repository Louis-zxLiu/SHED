"""Load a local parent without writing into its directory."""

import json
from pathlib import Path

import torch

from . import MODELS, NEMOTRON_FAMILIES, check_parent_type, validate_llada_config


def qwen4_map(config, device):
    # Keep the PLE table outside the device map. A catch-all placement hook
    # would transfer the entire n-gram table to the accelerator.
    root = "model.language_model"
    placement = {"model.visual": "cpu", "lm_head": device}
    for name in ("embed_tokens", "rotary_emb", "hyper_connection_mixer"):
        placement[f"{root}.{name}"] = device
    special = {int(i) - 1 for i in config.ple_layer_ids}
    for i, kind in enumerate(config.layer_types):
        key = f"{root}.layers.{i}"
        if i not in special:
            placement[key] = device
            continue
        attention = "linear_attn" if kind == "linear_attention" else "self_attn"
        for part in (
            attention,
            "mlp",
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "ple.key_proj",
            "ple.value_proj",
            "ple.norm_key",
            "ple.norm_query",
            "ple.norm_conv",
            "ple.conv1d",
            "ple.ple_embedding.layer_multipliers",
            "ple.ple_embedding.ngram_heads_vocab_sizes",
            "ple.ple_embedding.ngram_heads_offsets",
        ):
            placement[f"{key}.{part}"] = device
    return placement


def load_parent(path, family, device="cuda:0", *, trust_remote_code=False):
    import transformers as hf

    config = json.loads((Path(path) / "config.json").read_bytes())
    check_parent_type(family, config)
    if family == "llada22":
        if not trust_remote_code:
            raise ValueError("Review the local LLaDA model code and enable --trust-remote-code")
        validate_llada_config(config, MODELS[family])
        model, info = hf.AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            local_files_only=True,
            device_map={"": device},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError("LLaDA weights do not match the checkpoint configuration")
        model.config.use_cache = False
        return model.eval().requires_grad_(False)

    if family in NEMOTRON_FAMILIES:
        from .nemotron import load

        return load(path, device)
    classes = {
        "qwen3": "AutoModelForCausalLM",
        "qwen36": "Qwen3_5MoeForConditionalGeneration",
        "qwen4": "Qwen4MoeForConditionalGeneration",
    }
    cls = getattr(hf, classes[family], None)
    if cls is None:
        raise ImportError(
            f"{family} requires {classes[family]}. Installed Transformers: {hf.__version__}. "
            "See docs/reproduction.md for the calibration environment."
        )
    placement = {"": device}
    kwargs = {}
    if family == "qwen4":
        cfg = hf.AutoConfig.from_pretrained(path, local_files_only=True).text_config
        placement = qwen4_map(cfg, device)
    elif family == "qwen36":
        placement["model.visual"] = "cpu"
    else:
        kwargs["attn_implementation"] = "sdpa"
    if family != "qwen3":
        kwargs["use_kernels"] = False
    model = cls.from_pretrained(
        path, dtype=torch.bfloat16, device_map=placement, local_files_only=True, **kwargs
    )
    if family == "qwen4":
        for index in cfg.ple_layer_ids:
            ple = model.model.language_model.layers[int(index) - 1].ple.ple_embedding
            if ple.ngram_embedding.weight.device.type != "cpu" or hasattr(
                ple.ngram_embedding, "_hf_hook"
            ):
                raise RuntimeError("Expected a host-resident PLE table without an offload hook")
            for name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                if name in ple._buffers and ple._buffers[name] is not None:
                    ple._buffers[name] = ple._buffers[name].to(device)
    return model.eval().requires_grad_(False)
