"""Offline reproduction using only the release's numeric files."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .metrics import INTERACTIVE, interactive_avg, terminal
from .registry import MEMORY, TAU3


def records(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def expand(hist):
    h = np.array(hist, dtype=np.int64)
    return np.repeat(h[:, :-1], h[:, -1], axis=0).T


METHODS = ("REAP", "RCN", "HOPE", "SHED")
DRAW_SEEDS = (42, 256, 3407)
FAMILIES = ("qwen36", "qwen4")


def _average(row, *, use_sgc=False):
    scores = {k: float(row[k]) / 100 for k in INTERACTIVE}
    if use_sgc:
        scores["appworld_tgc"] = float(row["appworld_sgc"]) / 100
    return 100 * interactive_avg(scores)


def _matched(rows, keeps):
    """Pair the four methods within each calibration draw, without pooling studies."""
    data = {}
    for row in rows:
        key = row["model"], int(row["keep"]), row["method"], int(row["seed"])
        if key in data:
            raise ValueError(f"Duplicate seed result: {key}")
        data[key] = row
    expected = {
        (m, k, a, seed) for m in FAMILIES for k in keeps for a in METHODS for seed in DRAW_SEEDS
    }
    if data.keys() != expected:
        raise ValueError(f"Unexpected seed coverage: {data.keys() ^ expected}")

    summaries = []
    for m in FAMILIES:
        for k in keeps:

            def scores(use_sgc):
                return {
                    a: {s: _average(data[m, k, a, s], use_sgc=use_sgc) for s in DRAW_SEEDS}
                    for a in METHODS
                }

            def wins(v):
                return sum(
                    v["SHED"][s] > max(v[a][s] for a in METHODS if a != "SHED") for s in DRAW_SEEDS
                )

            values = scores(False)
            methods = {}
            for a, vals in values.items():
                diff = [values["SHED"][s] - vals[s] for s in DRAW_SEEDS]
                methods[a] = dict(
                    avg=vals,
                    mean=mean(vals.values()),
                    sample_sd=stdev(vals.values()),
                    paired_delta=mean(diff),
                    paired_sd=stdev(diff),
                )
            summaries.append(
                dict(
                    model=m,
                    keep=k,
                    methods=methods,
                    wins=wins(values),
                    wins_with_sgc=wins(scores(True)),
                )
            )
    return data, summaries


def _budget_pairs(data):
    """Measure losses between budgets, including all methods and all matched seeds."""
    pairs = []
    for m in FAMILIES:
        for method in METHODS:
            for s in DRAW_SEEDS:
                lo, hi = (data[m, k, method, s] for k in (128, 96))
                cb = 1 - float(hi["closed_em"]) / float(lo["closed_em"])
                ob = 1 - float(hi["open_em"]) / float(lo["open_em"])
                drop = _average(lo) - _average(hi)
                pairs.append(
                    dict(
                        model=m,
                        method=method,
                        seed=s,
                        avg_drop_pp=drop,
                        closed_loss=cb,
                        open_loss=ob,
                        avg_loss=drop / _average(lo),
                    )
                )
    return pairs


def reproduce(directory, *, paired=False):
    root = Path(directory)

    main = []
    for row in records(root, "main.csv"):
        value = _average(row)
        if not math.isclose(value, float(row["avg"]), abs_tol=1e-7):
            raise ValueError("Inconsistent main Avg")
        main.append(
            dict(model=row["model"], keep=int(row["keep"]), method=row["method"], avg=value)
        )
    ablations = []
    for r in records(root, "ablations.csv"):
        value = _average(
            dict(zip(INTERACTIVE, [r["tgc"], r["ace"], r["dojo"], r["bfcl"]], strict=True))
        )
        if not math.isclose(value, float(r["avg"]), abs_tol=1e-7):
            raise ValueError("Inconsistent ablation Avg")
        ablations.append(
            dict(model=r["model"], keep=int(r["keep"]), variant=r["variant"], avg=value)
        )
    draws, matched = _matched(records(root, "seeds.csv"), (128, 96))
    _, references = _matched(records(root, "reference_sequences.csv"), (128, 96))
    jac = {}
    for r in records(root, "jaccard.csv"):
        values = [float(r[f"layer_{i:02d}"]) for i in range(40)]
        if abs(mean(values) - float(r["mean_layer_jaccard"])) > 1e-7:
            raise ValueError("Check Jaccard values")
        jac.setdefault((r["family"], int(r["keep"])), []).append(mean(values))
    seeds = []
    for comparison in matched:
        family, k = comparison["model"], comparison["keep"]
        vals = comparison["methods"]["SHED"]["avg"]
        if set(vals) != {42, 3407, 256} or len(jac[family, k]) != 3:
            raise ValueError("Missing seed")
        seeds.append(
            dict(
                model=family,
                keep=k,
                avg=vals,
                mean=mean(vals.values()),
                sample_sd=stdev(vals.values()),
                jaccard=mean(jac[family, k]),
            )
        )
    data = json.loads((root / "paired_counts.json").read_bytes())
    domains = [expand(data["tau3"][k]) for k in TAU3]
    backends = expand(data["memory"]).reshape(3, 4, 155)
    tasks = expand(data["terminal"])
    if [d.shape for d in domains] != [(4, n) for n in TAU3.values()] or tasks.shape != (4, 89):
        raise ValueError("Unexpected benchmark coverage")
    reference = {r["component"].removesuffix("_bm25"): r for r in records(root, "extension.csv")}
    extension = []
    for i, (label, col) in enumerate(
        zip(
            data["order"],
            ["parent_256_pct", "shed_192_pct", "shed_128_pct", "shed_96_pct"],
            strict=True,
        )
    ):
        tau = {k: float(t[i].mean() * 25) for k, t in zip(TAU3, domains, strict=True)}
        mem = {k: float(t[i].mean() * 100) for k, t in zip(MEMORY, backends, strict=True)}
        tb = {k: v * 100 for k, v in terminal(tasks[i]).items()}
        for key, value in {**tau, **mem, "accuracy": tb["accuracy"]}.items():
            if abs(value - float(reference[key][col])) > 1e-7:
                raise ValueError(f"Check {key} scores")
        extension.append(
            dict(checkpoint=label, tau3=mean(tau.values()), memory=mean(mem.values()), terminal=tb)
        )
    result = dict(
        main=main,
        ablations=ablations,
        seeds=seeds,
        extension=extension,
        matched_seeds=matched,
        matched_references=references,
        budget_pairs=_budget_pairs(draws),
    )
    if paired:
        from .paired import comparisons

        result["paired"] = comparisons(domains, backends, tasks)
    return result
