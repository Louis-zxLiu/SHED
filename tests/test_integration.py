"""Synthetic end-to-end trace collection and public CLI without a network."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from test_collection import Text
from torch import nn

from shed.calibration.collector import collect
from shed.calibration.data import read_rows
from shed.calibration.trajectories import generate
from shed.cli import main
from shed.models import MODELS, Architecture
from shed.models.loading import qwen4_map
from shed.models.routing import RoutedBlock


def test_native_pipeline(monkeypatch, tmp_path):
    class Model:
        def __init__(self, **kwargs):
            assert kwargs["seed"] == 256

        def generate(self, batch, settings, **kwargs):
            return [
                SimpleNamespace(outputs=[SimpleNamespace(token_ids=[5], finish_reason="stop")])
                for _ in batch
            ]

    class Tokenizer:
        eos_token_id = 7

        def convert_tokens_to_ids(self, token):
            return 7

        def encode(self, *args, **kwargs):
            return [4]

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3] if "Reference:" in messages[0]["content"] else [4, 3]

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(LLM=Model, SamplingParams=lambda **x: x)
    )
    rows = [
        dict(
            domain=d,
            uid=d,
            messages=[dict(role="user", content="Sample")],
            context="Synthetic passage",
            question="Sample?",
            answers=["passage"],
        )
        for d in ["code", "fc", "math", "squad"]
    ]
    tok = Tokenizer()
    path = tmp_path / "draw.jsonl"
    generate(rows, tok, "qwen3", 256, None, None, path, native_model="fake")
    traces = read_rows(path)
    assert len(traces) == 4 and all(t["y_ids"] == [5, 7] for t in traces)
    parent = nn.Module()
    parent.model = Text()
    parent.lm_head = nn.Linear(4, 20, bias=False)
    arch = Architecture("tiny", (0, 1, 2), 4, 2)
    stats = collect(parent, tok, rows, traces, "qwen3", 256, architecture=arch)
    assert np.all(stats.mass[[0, 1, 2, 3, 4, 5, 8, 9]] == 2)
    assert stats.mass[10] == 3 and stats.mass[11] == 2
    assert (stats.routes.sum(axis=-1) == np.array([[8], [24]])).all()
    statfile = tmp_path / "stats.npz"
    stats.save(statfile)
    monkeypatch.setitem(MODELS, "qwen3", arch)
    ckpt = tmp_path / "parent"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"num_experts": 4, "num_experts_per_tok": 2}))
    weights = {}
    for layer in range(3):
        for name in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"):
            weights[f"model.layers.{layer}.mlp.{name}"] = torch.randn(4, 8, 8)
    save_file(weights, ckpt / "model.safetensors")
    dst = tmp_path / "out"
    opts = ["--family", "qwen3", "--model", str(ckpt)]
    main(["prune", *opts, "--stats", str(statfile), "--output", str(dst)])
    main(["verify", *opts, "--checkpoint", str(dst)])


class Router(nn.Linear):
    def forward(self, x):
        logits = super().forward(x.reshape(-1, 4))
        w, ids = logits.softmax(-1).topk(2, -1)
        return logits, w, ids


def test_nemotron_weighted_experts():
    mod = nn.Module()
    mod.gate = Router(4, 4, bias=False)
    mod.fc1_latent_proj = mod.fc2_latent_proj = mod.shared_experts = nn.Identity()
    mod.experts = nn.Module()
    mod.experts.up_proj = nn.Parameter(torch.randn(4, 8, 4))
    mod.experts.down_proj = nn.Parameter(torch.randn(4, 4, 8))
    wrapper = RoutedBlock(mod, "nemotron")
    x = torch.randn(1, 7, 4)
    _, w, ids = mod.gate(x)
    expected = x.clone()
    for token, indices in enumerate(ids):
        for slot, expert in enumerate(indices):
            h = torch.relu(mod.experts.up_proj[expert] @ x[0, token]).square()
            expected[0, token] += w[token, slot] * (mod.experts.down_proj[expert] @ h)
    torch.testing.assert_close(wrapper(x), expected)


def test_qwen4_placement():
    cfg = SimpleNamespace(ple_layer_ids=[1], layer_types=["linear_attention", "full_attention"])
    m = qwen4_map(cfg, "cuda:0")
    assert "" not in m and "model.language_model.layers.0" not in m
    assert not any("ngram_embedding" in n for n in m)
    assert m["model.language_model.layers.0.linear_attn"] == "cuda:0"
