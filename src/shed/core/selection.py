"""Masks use original expert indices in ascending order, independently per layer."""

import hashlib
import json

import numpy as np


def select(scores, keep, *, top_k=8):
    x = np.asarray(scores)
    if x.ndim != 2 or not x.shape[0] or not np.isfinite(x).all():
        raise ValueError("Expected a finite [layers, experts] matrix")
    if type(keep) is not int or type(top_k) is not int or not 1 <= top_k <= keep <= x.shape[1]:
        raise ValueError("Require top_k <= keep <= expert count")
    return np.sort(
        np.argsort(-x.astype(np.float64), axis=1, kind="stable")[:, :keep], axis=1
    ).tolist()


def mask_hash(mask):
    return hashlib.sha256(json.dumps(mask, separators=(",", ":")).encode()).hexdigest()


def overlap(left, right):
    """Layerwise Jaccard and ratio of total intersection to total union."""
    if not left:
        raise ValueError("Empty mask")
    sizes = []
    for x, y in zip(left, right, strict=True):
        a, b = set(x), set(y)
        if not a or not b or len(x) != len(a) or len(y) != len(b):
            raise ValueError("Each layer must contain unique indices")
        sizes.append((len(a & b), len(a | b)))
    layers = [i / u for i, u in sizes]
    return dict(
        layers=layers,
        mean=sum(layers) / len(layers),
        pooled=sum(t[0] for t in sizes) / sum(t[1] for t in sizes),
    )
