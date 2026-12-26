from types import SimpleNamespace

import pytest
import torch
from torch import nn

from shed.calibration.collector import Collector
from shed.core.displacement import displacement_squared
from shed.models import Architecture


def test_hyper_connection():
    norm = nn.RMSNorm(6, eps=1e-5)
    norm.weight.data.zero_()
    norm.group_size = 3
    out = torch.randn(4, 6)
    parts = torch.randn(4, 2, 3)
    inj = torch.randn(4, 2)
    d2, eff = displacement_squared(out, parts, norm, offset=True, injection=inj)

    def phi(x):
        return torch.nn.functional.rms_norm(x.unflatten(-1, (2, 3)), (3,), eps=norm.eps).flatten(-2)

    torch.testing.assert_close(eff[:, :, :3], parts * inj[:, 0, None, None])
    torch.testing.assert_close(d2, (phi(out)[:, None] - phi(out[:, None] - eff)).square().sum(-1))


class Sparse(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(4, 4, bias=False)
        self.top_k = 2
        self.experts = nn.ModuleList(nn.Linear(4, 4, bias=False) for _ in range(4))

    def forward(self, x):
        flat = x.flatten(0, 1)
        logits = self.gate(flat)
        w, idx = logits.softmax(-1).topk(2, dim=-1)
        prob = torch.zeros_like(logits).scatter_(1, idx, w / w.sum(-1, keepdim=True))
        return sum(e(flat) * prob[:, i, None] for i, e in enumerate(self.experts)).reshape_as(
            x
        ), logits


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Sparse()
        self.input_layernorm = nn.RMSNorm(4, eps=1e-6)

    def forward(self, x):
        return x + self.mlp(x)[0]


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 4)
        self.layers = nn.ModuleList(Block() for _ in range(3))
        self.norm = nn.RMSNorm(4, eps=1e-6)

    def forward(self, input_ids, use_cache):
        x = self.embed(input_ids)
        for b in self.layers:
            x = b(x)
        return SimpleNamespace(last_hidden_state=self.norm(x))


def test_restores_layers_and_records_reference():
    model = nn.Module()
    model.model = Text()
    model.lm_head = nn.Linear(4, 20, bias=False)
    before = [block.mlp for block in model.model.layers]
    spec = Architecture("toy", (0, 1, 2), 4, 2)
    with Collector(model, "qwen3", architecture=spec) as c:
        c.record([3, 4], [5], 0)
        c.record([2, 6], [9], 6, [0.0, 0.0, 0.0])
        assert len(c.logps([1, 2], [3, 4])) == 2
        stats = c.export()
        # The four reference tokens must not be counted in either routing probe.
        assert (stats.routes[1].sum(axis=1) == 3 * 2).all()
        assert not stats.routes[0].any()
        c.record([3, 4], [6, 7], 8)
        assert (c.export().routes[0].sum(axis=1) == 4 * 2).all()
        assert (stats.energy[0].sum(1) > 0).all()
        assert stats.energy[6:8].sum() == 0 and stats.energy[10:].sum() > 0
        assert list(stats.mass[[0, 1, 10, 11]]) == [2, 1, 2, 1]
    assert [block.mlp for block in model.model.layers] == before
    with pytest.raises(RuntimeError):
        with Collector(model, "qwen3", architecture=spec):
            raise RuntimeError("interrupted")
    assert [block.mlp for block in model.model.layers] == before
