"""Local influence of a gated contribution at the next normalization."""

import torch


def normalize(x, norm, *, offset):
    x = x.float()
    eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon", 1e-6)
    group = getattr(norm, "group_size", None) or x.size(-1)
    z = x.unflatten(-1, (-1, group))
    gain = norm.weight.float()
    return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)).flatten(-2) * (
        1 + gain if offset else gain
    )


def displacement_squared(residual, parts, norm, *, offset=False, injection=None):
    """Compute [T,K] squared differences and the effective contribution for the norm ablation."""
    r, c = residual.float(), parts.float()
    if injection is not None:
        c = (c[:, :, None, :] * injection.float()[:, None, :, None]).flatten(-2)
    if r.shape != (c.shape[0], c.shape[-1]):
        raise ValueError("Residual and contribution dimensions disagree")
    base = normalize(r, norm, offset=offset)
    ablated = normalize(r[:, None, :] - c, norm, offset=offset)
    return (base[:, None, :] - ablated).square().sum(-1), c
