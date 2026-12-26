"""SHED (Method, Eqs. on Action Guard, energy and specificity).

Each pair of rows is observation then action. Raw QA contributes only
to the denominator. Paired QA reference sequences enter the numerator.
"""

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..models import MODELS

FORMAT_VERSION = 1
DOMAINS = ("fc", "code", "math", "reference", "raw_qa", "uniform_reference")
SEGMENTS = tuple(f"{domain}_{part}" for domain in DOMAINS for part in ("prompt", "action"))
ARRAYS = ("displacement", "energy", "mass", "pre_norm", "pre_energy", "routes")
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
    family: str | None = None

    def __post_init__(self):
        for key in ARRAYS:
            value = getattr(self, key)
            if value is None:
                continue
            value = np.asarray(value, dtype=np.float64)
            if not np.isfinite(value).all() or np.any(value < 0):
                raise ValueError(f"Invalid statistics in {key}")
            setattr(self, key, value)
        shape = self.energy.shape
        if len(shape) != 3 or shape[0] != len(SEGMENTS) or min(shape) < 1:
            raise ValueError("Expected 12 segments with nonempty layers and experts")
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

    def save(
        self, path, *, family=None, seed=None, calibration_sha256=None, trajectories_sha256=None
    ):
        """Write a numeric archive and its required, versioned metadata together."""
        if family is None:
            family = self.family
        self.check_family(family)
        path = Path(path)
        sidecar = path.with_suffix(path.suffix + ".json")
        if sidecar.exists():
            raise FileExistsError(sidecar)
        buffer = io.BytesIO()
        arrays = {k: getattr(self, k) for k in ARRAYS if getattr(self, k) is not None}
        np.savez_compressed(buffer, **arrays)
        data = buffer.getvalue()
        meta = dict(
            format_version=FORMAT_VERSION,
            family=family,
            model=MODELS[family].model_id,
            domains=DOMAINS,
            segments=SEGMENTS,
            stats_sha256=hashlib.sha256(data).hexdigest(),
            seed=seed,
            calibration_sha256=calibration_sha256,
            trajectories_sha256=trajectories_sha256,
        )
        text = json.dumps({k: v for k, v in meta.items() if v is not None}, indent=2)
        with path.open("xb") as f:
            f.write(data)
        try:
            with sidecar.open("x", encoding="utf8", newline="\n") as f:
                f.write(text + "\n")
        except OSError:
            path.unlink()
            raise

    @property
    def domains(self):
        return DOMAINS

    def check_family(self, family):
        if family not in MODELS:
            raise ValueError("Specify a supported model family for these statistics")
        if self.family is not None and self.family != family:
            raise ValueError("Statistics provenance mismatch: wrong model family")
        spec = MODELS[family]
        if self.energy.shape[1:] != (len(spec.layers), spec.experts):
            raise ValueError("Statistics do not match the selected architecture")

    @classmethod
    def load(cls, path, *, family=None):
        path = Path(path)
        sidecar = path.with_suffix(path.suffix + ".json")
        if not sidecar.is_file():
            raise ValueError(f"Missing statistics metadata: {sidecar.name}. Run shed collect.")
        meta = json.loads(sidecar.read_bytes())
        if (
            not isinstance(meta, dict)
            or type(meta.get("format_version")) is not int
            or meta["format_version"] != FORMAT_VERSION
        ):
            raise ValueError("Unsupported statistics format version. Run shed collect.")
        source = meta.get("family")
        if (
            not isinstance(source, str)
            or source not in MODELS
            or (family is not None and family != source)
            or meta.get("model") != MODELS[source].model_id
        ):
            raise ValueError("Statistics provenance mismatch: wrong model or family")
        data = path.read_bytes()
        if meta.get("stats_sha256") != hashlib.sha256(data).hexdigest():
            raise ValueError("Statistics provenance mismatch: invalid file digest")
        if meta.get("domains") != list(DOMAINS) or meta.get("segments") != list(SEGMENTS):
            raise ValueError("Unexpected calibration domains or segment order")
        with np.load(io.BytesIO(data), allow_pickle=False) as f:
            if not {"displacement", "energy", "mass"} <= set(f.files) <= set(ARRAYS):
                raise ValueError("Unexpected statistics arrays")
            stats = cls(**dict(f), family=source)
        stats.check_family(source)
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
        if stats.mass[10:].sum() <= 0:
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
