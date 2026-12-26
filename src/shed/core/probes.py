"""Routing preferences and the equal-budget interventions in Section 2."""

import numpy as np

from .scoring import Statistics

INTERVENTIONS = ("prune_qa", "prune_proc", "prune_rand")


def _shares(stats: Statistics):
    if stats.routes is None:
        raise ValueError("Routing counts unavailable. Run shed collect again to enable probes.")
    totals = stats.routes.sum(axis=-1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("Each layer needs both QA and procedural routes")
    return stats.routes / totals


def preferences(stats: Statistics):
    """Report Eq. 1 gaps and the separate activation-ratio diagnostics of Table 6."""
    qa, proc = _shares(stats)
    counts = stats.routes.sum(axis=0)
    overall = counts / counts.sum(axis=1, keepdims=True)
    # An unused expert carries no preference evidence. Count it as neutral.
    ratio = np.divide(qa, overall, out=np.ones_like(qa), where=overall > 0)

    def fractions(values, lower, upper):
        return {
            "qa": float(np.mean(values >= upper)),
            "proc": float(np.mean(values <= lower)),
        }

    tail_size = max(1, counts.shape[1] // 4)
    tail = np.argsort(counts, axis=1, kind="stable")[:, :tail_size]
    return {
        "all": fractions(ratio, 0.67, 1.5),
        "least_active_quarter": fractions(np.take_along_axis(ratio, tail, axis=1), 0.8, 1.2),
        "gap": (qa - proc).tolist(),
        "relative_qa_activation": ratio.tolist(),
    }


def intervention(stats: Statistics, keep: int, variant: str, *, seed: int = 42):
    """Return retained original indices per layer after dropping a ranked tail."""
    layers, experts = stats.energy.shape[1:]
    if type(keep) is not int or not 0 < keep < experts:
        raise ValueError("An intervention must remove at least one expert and keep at least one")
    if variant == "prune_rand":
        rng = np.random.default_rng(seed)
        return [np.sort(rng.permutation(experts)[-keep:]).tolist() for _ in range(layers)]
    if variant not in ("prune_qa", "prune_proc"):
        raise ValueError(f"Unknown intervention: {variant}")
    qa, proc = _shares(stats)
    ranked = np.argsort(-(qa - proc), axis=1, kind="stable")
    retained = ranked[:, -keep:] if variant == "prune_qa" else ranked[:, :keep]
    return np.sort(retained, axis=1).tolist()
