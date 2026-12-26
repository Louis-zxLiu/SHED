"""BFCL v3 scoring from per-category counts or the official score directory."""

import json
import math
from pathlib import Path
from statistics import mean

# Set sizes for the 4,441-item release used in the paper.
SIZES = {
    "simple": 400,
    "java": 100,
    "javascript": 50,
    "multiple": 200,
    "parallel": 200,
    "parallel_multiple": 200,
    "irrelevance": 240,
    "live_simple": 258,
    "live_multiple": 1053,
    "live_parallel": 16,
    "live_parallel_multiple": 24,
    "live_irrelevance": 882,
    "live_relevance": 18,
    "multi_turn_base": 200,
    "multi_turn_miss_func": 200,
    "multi_turn_miss_param": 200,
    "multi_turn_long_context": 200,
}


def aggregate(rates):
    """Combine the three sections equally, using BFCL's within-section weights."""
    if rates.keys() != SIZES.keys():
        raise ValueError("BFCL v3 requires all 17 categories")
    simple = mean(rates[k] for k in ("simple", "java", "javascript"))
    non_live = mean(
        (
            simple,
            rates["multiple"],
            rates["parallel"],
            rates["parallel_multiple"],
            rates["irrelevance"],
        )
    )
    live_sizes = {k: n for k, n in SIZES.items() if k.startswith("live_")}
    live = sum(rates[k] * n for k, n in live_sizes.items()) / sum(live_sizes.values())
    multi = mean(rates[k] for k in SIZES if k.startswith("multi_turn_"))
    return dict(non_live=non_live, live=live, multi_turn=multi, all=mean((non_live, live, multi)))


def official(directory):
    """Only read the first JSON record of each upstream score file."""
    rates = {}
    for name, size in SIZES.items():
        path = Path(directory) / f"BFCL_v3_{name}_score.json"
        with path.open(encoding="utf-8-sig") as stream:
            header = json.loads(stream.readline())
        count = header["correct_count"]
        if (
            header["total_count"] != size
            or type(count) is not int
            or not 0 <= count <= size
            or not math.isclose(count / size, header["accuracy"], abs_tol=1e-9)
        ):
            raise ValueError(f"Inconsistent BFCL v3 header: {name}")
        rates[name] = count / size
    return aggregate(rates)
