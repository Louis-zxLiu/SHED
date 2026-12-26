"""Expose per-slot contributions without duplicating the parent expert bank."""

import torch
from torch import nn
from torch.nn import functional as F

from . import NEMOTRON_FAMILIES


def routed_parts(x, ids, bank, nemotron, grouped, *, stable=True):
    """Evaluate only selected experts, then restore token and routing-slot order."""
    n, k = ids.shape
    flat = ids.flatten()
    order = flat.argsort(stable=stable)
    experts = flat[order]
    batch = x.index_select(0, order // k)
    separate = isinstance(bank, nn.ModuleList)
    count = len(bank) if separate else bank.down_proj.size(0)
    counts = torch.bincount(experts, minlength=count)
    if grouped and not separate:
        # One padding token per expert prevents empty grouped matrix products.
        offsets = (counts + 1).cumsum(0, dtype=torch.int32)
        at = torch.arange(n * k, device=x.device) + experts
        buf = x.new_zeros((n * k + count, x.size(1)))
        buf.index_copy_(0, at, batch)

        def mm(a, w):
            return F.grouped_mm(a, w.transpose(1, 2), offs=offsets)

        if nemotron:
            inner = F.relu(mm(buf, bank.up_proj)).square()
        else:
            g, u = mm(buf, bank.gate_up_proj).chunk(2, -1)
            inner = bank.act_fn(g) * u
        parts = mm(inner, bank.down_proj)[at]
    else:
        pieces = []
        for e, b in enumerate(batch.split(counts.tolist())):
            if not b.size(0):
                continue
            if separate:
                pieces.append(bank[e](b))
                continue
            if nemotron:
                inner = F.relu(F.linear(b, bank.up_proj[e])).square()
            else:
                g, u = F.linear(b, bank.gate_up_proj[e]).chunk(2, -1)
                inner = bank.act_fn(g) * u
            pieces.append(F.linear(inner, bank.down_proj[e]))
        parts = torch.cat(pieces)
    return torch.empty_like(parts).index_copy_(0, order, parts).reshape(n, k, -1)


class RoutedBlock(nn.Module):
    def __init__(self, original, family):
        super().__init__()
        self.original = original
        self.family = family
        self.capture = False
        self.grouped = hasattr(F, "grouped_mm") and original.gate.weight.is_cuda
        self.return_logits = False
        self.pending = None

    def forward(self, hidden_states):
        block = self.original
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        nemo = self.family in NEMOTRON_FAMILIES
        if self.family == "qwen3" and isinstance(block.gate, nn.Linear):
            logits = block.gate(x)
            w, ids = logits.float().softmax(dim=-1).topk(block.top_k, dim=-1)
            w = w / w.sum(-1, keepdim=True)
        else:
            logits, w, ids = block.gate(hidden_states if nemo else x)
        ids = ids.reshape(len(x), -1).long()
        w = w.reshape_as(ids)
        values = block.fc1_latent_proj(x).to(block.experts.up_proj.dtype) if nemo else x
        parts = routed_parts(values, ids, block.experts, nemo, self.grouped)
        if nemo:
            parts = block.fc2_latent_proj(parts.flatten(0, 1)).reshape(
                *ids.shape, -1
            ).float() * w.float().unsqueeze(-1)
        else:
            parts = parts * w.to(parts.dtype).unsqueeze(-1)
        if self.capture:
            self.pending = (ids, parts)
        if self.family == "qwen3" or nemo:
            # Preserve the native accumulation order for indexed experts.
            parts = parts.gather(1, ids.argsort(-1).unsqueeze(-1).expand_as(parts))
        y = parts.sum(1)
        if nemo:
            y = (y.reshape_as(hidden_states) + block.shared_experts(hidden_states).float()).to(
                x.dtype
            )
        elif self.family != "qwen3":
            y = y + torch.sigmoid(block.shared_expert_gate(x)) * block.shared_expert(x)
        out = y.reshape_as(hidden_states)
        return (out, logits) if self.return_logits else out

    @torch.inference_mode()
    def check(self):
        gate = self.original.gate.weight
        x = torch.randn((1, 8, gate.shape[1]), dtype=gate.dtype, device=gate.device)
        expected = self.original(x)
        self.return_logits = isinstance(expected, tuple)
        if self.return_logits:
            expected = expected[0]
        for grouped in [True, False] if self.grouped else [False]:
            self.grouped = grouped
            try:
                got = self(x)
            except (RuntimeError, NotImplementedError):
                if grouped:
                    continue
                raise
            if self.return_logits:
                got = got[0]
            if (expected.float() - got.float()).norm() / expected.float().norm().clamp_min(
                1e-6
            ) < 0.01:
                return
        raise ValueError("Routed expert reconstruction differs from the parent")
