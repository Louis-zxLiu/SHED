"""Block diffusion calibration for inclusionAI/LLaDA2.2-mini."""

import torch
from torch import nn

from ..core.selection import validate_mask
from . import LLADA_BLOCK_SIZE, LLADA_CAPACITY, LLADA_EOS, LLADA_MASK, MODELS
from .routing import routed_parts


@torch.inference_mode()
def apply_router_mask(model, mask):
    """Restrict a fresh, unsharded LLaDA2.2-mini parent in memory before serving."""
    spec = MODELS["llada22"]
    validate_mask(mask, spec, capacity=LLADA_CAPACITY)
    layers = model.model.layers
    if len(layers) != len(spec.layers) + 1:
        raise ValueError("Expected the full LLaDA2.2-mini parent")
    updates = []
    for index, keep in zip(spec.layers, mask, strict=True):
        mlp = layers[index].mlp
        if hasattr(mlp, "correction_bias"):  # SGLang may cache a separate top-k bias.
            biases = [mlp.correction_bias]
            cached = getattr(getattr(mlp, "topk", None), "e_score_correction_bias", None)
            if cached is not None:
                biases.append(cached)
        else:
            biases = [mlp.gate.expert_bias]
        removed = sorted(set(range(spec.experts)).difference(keep))
        for bias in biases:
            if (
                not isinstance(bias, torch.Tensor)
                or not bias.is_floating_point()
                or bias.shape != (spec.experts,)
                or not torch.isfinite(bias).all()
            ):
                raise ValueError(f"Expected an unmasked parent routing bias in layer {index}")
            updates.append((bias, torch.tensor(removed, device=bias.device)))
    for bias, indices in updates:
        bias.index_fill_(0, indices, -torch.inf)


def block_inputs(tokens, device, *, masked=False):
    """Pad for block routing, excluding pad keys from every real query."""
    n = len(tokens)
    if not n:
        raise ValueError("Empty diffusion input")
    pad = -n % LLADA_BLOCK_SIZE
    filler = LLADA_MASK if masked else LLADA_EOS
    ids = torch.tensor([tokens + [filler] * pad], dtype=torch.long, device=device)
    block = torch.arange(n + pad, device=device) // LLADA_BLOCK_SIZE
    forbidden = block[:, None] < block[None, :]
    forbidden[:n, n:] = True
    mask = torch.zeros_like(forbidden, dtype=torch.bfloat16).masked_fill_(forbidden, -torch.inf)
    return dict(input_ids=ids, attention_mask=mask[None, None], use_cache=False)


def masked_logps(text, head, prompt, answer, device):
    """Score the entire reference span at once, including the role terminator."""
    if not prompt or not answer or len(prompt) + len(answer) > 4096:
        raise ValueError("LLaDA reference requires a nonempty pair within 4096 tokens")
    inputs = block_inputs(prompt + [LLADA_MASK] * len(answer), device, masked=True)
    states = text(**inputs).last_hidden_state[0, len(prompt) : len(prompt) + len(answer)]
    logits = head(states).float()
    targets = torch.tensor(answer, device=device, dtype=torch.long)
    return logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


def reference_weights(opened, closed, prompt_length):
    """Positive same-position gains, computed on the parent in FP32."""
    gain = (opened - closed).clamp_min(0)
    content = gain[:-1] if gain.numel() > 1 else gain
    return torch.cat((content.mean().expand(prompt_length), gain))


class DiffusionBlock(nn.Module):
    """Keep the native two-stage gate, including its expert bias and scaling."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.capture = self.checked = False
        self.pending = None

    def forward(self, hidden_states):
        block = self.original
        if not self.capture:
            return block(hidden_states)
        ids, weights, logits = block.gate(hidden_states)
        x = hidden_states.flatten(0, 1)
        values = routed_parts(x, ids, block.experts, False, False, stable=False)
        parts = values.to(weights.dtype) * weights.unsqueeze(-1)
        routed = parts.sum(1).to(values.dtype)
        if not self.checked:
            torch.testing.assert_close(routed, block.moe_infer(x, ids, weights), rtol=0, atol=0)
            self.checked = True
        self.pending = (ids.long(), parts)
        output = routed.reshape_as(hidden_states) + block.shared_experts(hidden_states)
        shape = hidden_states.shape[:2]
        return output, (logits.view(*shape, -1), ids.view(*shape, -1))
