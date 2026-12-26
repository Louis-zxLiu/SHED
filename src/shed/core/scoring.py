"""SHED (Method, Eqs. on Action Guard, energy and specificity).

Each pair of rows is observation then action. Raw QA contributes only
to the denominator. Paired QA reference sequences enter the numerator.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models import MODELS

DOMAINS = ("fc", "code", "math", "reference", "raw_qa", "uniform_reference")
RAW = [0, 1, 2, 3, 4, 5, 8, 9]
VARIANTS = (
    "shed",
    "no_post_rmsnorm",
    "no_grounding",
    "uniform_reference",
    "no_action_guard",
    "no_specificity",
)


@dataclass
class Statistics:
    """FP64 sums with axes [segment, MoE layer, original expert]."""

    displacement: np.ndarray
    energy: np.ndarray
    mass: np.ndarray
    pre_norm: np.ndarray | None = None
    pre_energy: np.ndarray | None = None
    # Raw routing counts in [QA, procedural] order. Never count reference replays.
    routes: np.ndarray | None = None

    def __post_init__(self):
        for key, value in vars(self).items():
            if value is None:
                continue
            value = np.asarray(value, dtype=np.float64)
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError(f"Invalid statistics in {key}")
            setattr(self, key, value)
        shape = self.energy.shape
        if len(shape) != 3 or shape[0] not in (10, 12) or min(shape) < 1:
            raise ValueError("Expected 10 or 12 segments with nonempty layers and experts")
        if self.mass.shape != (shape[0],) or self.displacement.shape != shape:
            raise ValueError("Inconsistent statistics dimensions")
        if self.routes is not None and (
            self.routes.shape != (2, *shape[1:]) or (self.routes % 1).any()
        ):
            raise ValueError("Expected integer route counts for QA and procedural tokens")
        if (self.pre_energy is None) != (self.pre_norm is None) or any(
            v is not None and v.shape != shape for v in (self.pre_energy, self.pre_norm)
        ):
            raise ValueError("Supply both pre-normalization moments with the same shape")

    def save(self, path):
        with Path(path).open("xb") as f:
            np.savez_compressed(f, **{k: v for k, v in vars(self).items() if v is not None})

    @property
    def domains(self):
        return DOMAINS[: len(self.mass) // 2]

    def check_family(self, family):
        spec = MODELS[family]
        if self.energy.shape[1:] != (len(spec.layers), spec.experts):
            raise ValueError("Statistics do not match the selected architecture")

    @classmethod
    def load(cls, path, *, family=None):
        path = Path(path)
        sidecar = path.with_suffix(path.suffix + ".json")
        metadata = json.loads(sidecar.read_bytes()) if sidecar.exists() else None
        if metadata is not None and (
            (family is not None and metadata["family"] != family)
            or metadata["stats_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError("Statistics provenance mismatch")
        with np.load(path, allow_pickle=False) as f:
            stats = cls(**dict(f))
        if metadata is not None and tuple(metadata.get("domains", stats.domains)) != stats.domains:
            raise ValueError("Unexpected calibration domains or segment order")
        if family is not None:
            stats.check_family(family)
        return stats


def action_guard(observation, action):
    """Return the response multiplier for a single domain."""
    return max(1.0, math.sqrt(float(observation) / max(1.0, float(action))))


def score(stats: Statistics, *, alpha=0.85, beta=0.20, variant="shed"):
    """Return the score matrix and data-dependent scaling coefficients."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if not (math.isfinite(alpha) and math.isfinite(beta) and 0 <= alpha <= 1 and beta >= 0):
        raise ValueError("Expected finite 0 <= alpha <= 1 and beta >= 0")
    d, e = stats.displacement, stats.energy
    ref = 6
    if variant == "no_post_rmsnorm":
        if stats.pre_norm is None:
            raise ValueError("Collect pre-normalization moments first")
        d, e = stats.pre_norm, stats.pre_energy
    elif variant == "uniform_reference":
        if len(stats.mass) != 12 or stats.mass[10:].sum() <= 0:
            raise ValueError("Uniform reference statistics required")
        ref = 10
    elif variant == "no_grounding":
        beta = 0.0
    elif variant == "no_specificity":
        alpha = 0.0
    gamma = {}

    def pair(i):
        scale = 1.0 if variant == "no_action_guard" else action_guard(*stats.mass[i : i + 2])
        gamma[DOMAINS[i // 2]] = scale
        return e[i] + scale * e[i + 1]

    proc = pair(0) + pair(2) + pair(4)
    grounding = pair(ref)
    lam = beta * float(proc.sum()) / max(float(grounding.sum()), 1e-18)
    support = d[RAW].sum(axis=0)
    values = (proc + lam * grounding) / np.power(np.maximum(support, 1e-12), alpha)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite SHED scores")
    return values, dict(
        method="SHED", variant=variant, alpha=alpha, beta=beta, gamma=gamma, lambda_g=lam
    )
