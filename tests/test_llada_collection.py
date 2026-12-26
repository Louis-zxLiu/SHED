"""Offline diffusion calibration tests, including an answer crossing a block boundary."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from shed.calibration.collector import Collector, collect
from shed.calibration.data import reference, render
from shed.models import Architecture, LLADA_EOS, LLADA_MASK, LLADA_ROLE_END, budget
from shed.models.llada import apply_router_mask, block_inputs, masked_logps, reference_weights

SPEC = Architecture("toy", (1,), 4, 2)


@pytest.mark.parametrize("sglang", [False, True])
def test_online_mask_before_block_selection(sglang):
    initial = torch.arange(256, dtype=torch.float32)
    biases = []
    layers = [None]  # Dense first layer has no router.
    for _ in range(19):
        bias = initial.clone()
        biases.append(bias)
        if sglang:
            topk = SimpleNamespace(e_score_correction_bias=initial.clone())
            mlp = SimpleNamespace(correction_bias=bias, topk=topk)
            biases.append(topk.e_score_correction_bias)
        else:
            mlp = SimpleNamespace(gate=SimpleNamespace(expert_bias=bias))
        layers.append(SimpleNamespace(mlp=mlp))
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    mask = [list(range(0, 256, 2)) for _ in range(19)]
    with pytest.raises(ValueError, match="unique"):
        apply_router_mask(model, mask[:-1] + [[1] * 128])
    biases[-1][0] = -torch.inf
    with pytest.raises(ValueError, match="unmasked"):
        apply_router_mask(model, mask)
    biases[-1][0] = 0
    assert all(torch.equal(b, initial) for b in biases)
    apply_router_mask(model, mask)
    for b in biases:
        assert torch.equal(b[::2], initial[::2])
        assert b[1::2].isneginf().all()
        assert b.topk(48).indices.remainder(2).eq(0).all()


def test_attention_and_padding():
    inputs = block_inputs(list(range(33)), "cpu")
    mask = inputs["attention_mask"][0, 0]
    assert mask.shape == (64, 64) and not inputs["use_cache"]
    assert mask[0, 31] == mask[32, 0] == 0
    assert mask[0, 32].isneginf() and mask[:33, 33:].isneginf().all()
    assert mask.diagonal().eq(0).all()
    assert inputs["input_ids"][0, 33:].eq(LLADA_EOS).all()
    assert block_inputs([1] * 32, "cpu")["input_ids"].shape == (1, 32)
    assert budget("llada22", 0.625) == 96
    with pytest.raises(ValueError, match="48"):
        budget("llada22", 0.875)


def test_answer_logits_are_unshifted_and_all_targets_hidden():
    def body(input_ids, attention_mask, use_cache):
        assert input_ids[0, :31].eq(8).all()
        assert input_ids[0, 31:].eq(LLADA_MASK).all()
        assert attention_mask[0, 0, 32, 33].isneginf()
        return SimpleNamespace(last_hidden_state=torch.arange(64).reshape(1, 64, 1))

    def head(x):
        return torch.cat([x - 30, x * 0], dim=1)

    lp = masked_logps(body, head, [8] * 31, [0, 1], "cpu")
    expected = torch.tensor([[1.0, 0.0], [2.0, 0.0]]).log_softmax(-1).diagonal()
    torch.testing.assert_close(lp, expected)
    with pytest.raises(ValueError, match="4096"):
        masked_logps(body, head, [1] * 4096, [2], "cpu")


def test_reference_gain_and_spaces():
    gain = reference_weights(torch.tensor([-2.0, -3.0, -1.0]), torch.tensor([-4.0, -2.0, -5.0]), 2)
    torch.testing.assert_close(gain, torch.tensor([1.0, 1.0, 2.0, 0.0, 4.0]))
    x = dict(
        domain="nq_open", messages=[dict(content="Reference:\nFact. \n\nWhat?")], answers=["Fact"]
    )
    assert "Fact. \n\nQuestion:" in reference(x, family="llada22")[0]


class Gate(nn.Linear):
    def __init__(self):
        super().__init__(4, 4, bias=False)
        self.register_buffer("expert_bias", torch.arange(4, dtype=torch.float32))

    def forward(self, x):
        logits = super().forward(x.flatten(0, 1))
        scores = logits.sigmoid()
        ids = (scores + self.expert_bias).topk(2).indices
        w = scores.gather(-1, ids)
        return ids, 1.5 * w / w.sum(-1, keepdim=True), logits


class Sparse(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Gate()
        self.experts = nn.ModuleList(nn.Linear(4, 4, bias=False) for _ in range(4))
        self.shared_experts = nn.Linear(4, 4, bias=False)

    def moe_infer(self, x, ids, weights):
        all_parts = torch.stack([layer(x) for layer in self.experts], 1)
        parts = all_parts.gather(1, ids[..., None].expand(-1, -1, 4))
        return (parts * weights[..., None]).sum(1)

    def forward(self, x):
        ids, weights, logits = self.gate(x)
        routed = self.moe_infer(x.flatten(0, 1), ids, weights).view_as(x)
        return routed + self.shared_experts(x), (logits, ids)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = Sparse()

    def forward(self, x):
        return (x + self.mlp(x)[0],)


class Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity(), Layer()])
        self.norm = nn.RMSNorm(4, eps=1e-6)
        self.seen = []

    def forward(self, input_ids, attention_mask, use_cache):
        self.seen.append(input_ids.tolist()[0])
        x = torch.nn.functional.one_hot(input_ids % 4, 4).float()
        return SimpleNamespace(last_hidden_state=self.norm(self.layers[1](x)[0]))


def test_end_to_end_clean_statistics():
    class Tok:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"] + "<role>assistant</role>"

        def encode(self, text, add_special_tokens):
            if text == "answer":
                return [5]
            return [3, 1] if "Reference:" in text else [2]

    torch.manual_seed(1)
    model = nn.Module()
    model.model = Text()
    model.lm_head = nn.Linear(4, LLADA_ROLE_END + 1, bias=False)
    row = dict(
        uid=0,
        domain="squad",
        messages=[dict(content="query")],
        context="answer",
        question="?",
        answers=["answer"],
    )
    trace = dict(
        uid=0,
        domain="squad",
        family="llada22",
        seed=42,
        model="toy",
        prompt_ids=[2],
        y_ids=[6],
        finish="stop",
    )
    original = model.model.layers[1].mlp
    assert render(Tok(), [dict(content=None)], family="llada22") == [2]
    stats = collect(model, Tok(), [row], [trace], "llada22", 42, architecture=SPEC)
    seen = model.model.seen
    assert len(seen) == 4
    assert seen[0] == [2, 6] + [LLADA_EOS] * 30
    assert seen[1] == [3, 1] + [LLADA_MASK] * 30
    assert seen[2] == [2] + [LLADA_MASK] * 31
    assert seen[3] == [3, 1, 5, LLADA_ROLE_END] + [LLADA_EOS] * 28
    assert stats.mass[8:].tolist() == [1, 1, 2, 2]
    assert stats.routes.sum(axis=(1, 2)).tolist() == [2 * SPEC.top_k, 0]
    assert stats.energy[8:10].sum() > 0 and stats.energy[10:].sum() > 0
    assert model.model.layers[1].mlp is original
    with Collector(model, "llada22", architecture=SPEC) as c:
        assert c.export().mass.sum() == 0
        c.logps([7], [3])
        assert c.export().energy.sum() == 0
