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


def validate_mask(mask, spec, *, capacity=None):
    """Check the entire plan before slicing tensors or mutating router biases."""
    if not mask or len(mask) != len(spec.layers):
        raise ValueError("Layer count mismatch")
    keep = len(mask[0])
    if not spec.top_k <= keep < spec.experts:
        raise ValueError("Invalid budget")
    if capacity is not None and keep < capacity:
        raise ValueError("LLaDA budget must cover the block expert_capacity")
    for row in mask:
        if (
            len(row) != keep
            or any(type(x) is not int for x in row)
            or row != sorted(set(row))
            or row[0] < 0
            or row[-1] >= spec.experts
        ):
            raise ValueError("Mask rows must contain unique, ascending, in-range expert indices")
    return keep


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
