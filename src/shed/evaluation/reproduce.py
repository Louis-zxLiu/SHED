"""Offline reproduction using only the release's numeric files."""

import csv
import json
import math
from itertools import combinations
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ..core.scoring import VARIANTS
from .metrics import INTERACTIVE, interactive_avg, terminal
from .registry import MEMORY, TAU3


def records(root, name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def expand(hist, *, tasks, trials, columns=4):
    h = np.asarray(hist)
    if (
        h.ndim != 2
        or h.shape[1] != columns + 1
        or h.dtype.kind not in "iu"
        or np.any(h < 0)
        or np.any(h[:, :-1] > trials)
        or np.any(h[:, -1] == 0)
        or sum(map(int, h[:, -1])) != tasks
    ):
        raise ValueError("Invalid task histogram or incomplete coverage")
    return np.repeat(h[:, :-1], h[:, -1], axis=0).T


METHODS = ("REAP", "RCN", "HOPE", "SHED")
DRAW_SEEDS = (42, 256, 3407)
FAMILIES = ("qwen36", "qwen4")
PARENTS = {"Qwen3": 128, "Qwen3.6": 256, "Qwen4": 256}


def _check_runs(rows, *, ablation=False):
    expected = set()
    field = "variant" if ablation else "method"
    for model, total in PARENTS.items():
        if ablation and model == "Qwen3.6":
            continue
        if not ablation:
            expected.add((model, total, "parent"))
        for keep in (total // 2, 3 * total // 8):
            for name in VARIANTS if ablation else METHODS:
                expected.add((model, keep, name))
    actual = {(row["model"], int(row["keep"]), row[field]) for row in rows}
    if len(actual) != len(rows) or actual != expected:
        raise ValueError(f"Duplicate or incomplete {field} coverage: {expected ^ actual}")


def _average(row, *, use_sgc=False):
    scores = {k: float(row[k]) / 100 for k in INTERACTIVE}
    if use_sgc:
        scores["appworld_tgc"] = float(row["appworld_sgc"]) / 100
    return 100 * interactive_avg(scores)


def _matched(rows, keeps, *, protocol):
    """Pair the four methods within each calibration draw, without pooling studies."""
    data = {}
    for row in rows:
        if row.get("protocol") != protocol:
            raise ValueError(f"Seed study protocol mismatch: expected {protocol}")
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


def reproduce(directory=None, *, paired=False):
    # Editable installations keep data at the repo root. Wheels bundle it next to the code.
    package = Path(__file__).resolve().parent.parent
    root = package / "results"
    if directory is not None:
        root = Path(directory)
    elif package.parent.name == "src" and not root.is_dir():
        root = package.parent.parent / "results"

    main = []
    main_rows = records(root, "main.csv")
    _check_runs(main_rows)
    for row in main_rows:
        if float(row["pruned_pct"]) != 100 * (1 - int(row["keep"]) / PARENTS[row["model"]]):
            raise ValueError("Inconsistent pruning rate")
        value = _average(row)
        if not math.isclose(value, float(row["avg"]), abs_tol=1e-7):
            raise ValueError("Inconsistent main Avg")
        main.append(
            dict(model=row["model"], keep=int(row["keep"]), method=row["method"], avg=value)
        )
    ablations = []
    ablation_rows = records(root, "ablations.csv")
    _check_runs(ablation_rows, ablation=True)
    for r in ablation_rows:
        value = _average(
            dict(zip(INTERACTIVE, [r["tgc"], r["ace"], r["dojo"], r["bfcl"]], strict=True))
        )
        if not math.isclose(value, float(r["avg"]), abs_tol=1e-7):
            raise ValueError("Inconsistent ablation Avg")
        ablations.append(
            dict(model=r["model"], keep=int(r["keep"]), variant=r["variant"], avg=value)
        )
    draws, matched = _matched(records(root, "seeds.csv"), (128, 96), protocol="parent_generated")
    _, references = _matched(
        records(root, "reference_sequences.csv"), (128, 96), protocol="matched_reference"
    )
    jac = {}
    pairs = set(combinations(DRAW_SEEDS, 2))
    for r in records(root, "jaccard.csv"):
        values = [float(r[f"layer_{i:02d}"]) for i in range(40)]
        if not all(0 <= x <= 1 for x in values) or not math.isclose(
            mean(values), float(r["mean_layer_jaccard"]), abs_tol=1e-7
        ):
            raise ValueError("Check Jaccard values")
        group = jac.setdefault((r["family"], int(r["keep"])), {})
        pair = tuple(sorted((int(r["seed_a"]), int(r["seed_b"]))))
        if pair in group or pair not in pairs:
            raise ValueError("Duplicate or unexpected Jaccard pair")
        group[pair] = mean(values)
    if set(jac) != {(m, k) for m in FAMILIES for k in (128, 96)}:
        raise ValueError("Unexpected Jaccard coverage")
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
                jaccard=mean(jac[family, k].values()),
            )
        )
    data = json.loads((root / "paired_counts.json").read_bytes())
    if data["order"] != ["parent", "192e", "128e", "96e"] or set(data["tau3"]) != set(TAU3):
        raise ValueError("Unexpected checkpoint order or domain coverage")
    domains = [expand(data["tau3"][k], tasks=n, trials=4) for k, n in TAU3.items()]
    backends = expand(data["memory"], tasks=155, trials=1, columns=12).reshape(3, 4, 155)
    tasks = expand(data["terminal"], tasks=89, trials=5)
    swe = expand(data["swe_common"], tasks=93, trials=1)
    rows = records(root, "extension.csv")
    reference = {r["component"].removesuffix("_bm25"): r for r in rows}
    if len(rows) != len(reference) or set(reference) != {*TAU3, *MEMORY, "accuracy", "resolved"}:
        raise ValueError("Unexpected extension coverage")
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
        resolved = float(swe[i].mean() * 100)
        for key, value in {**tau, **mem, "accuracy": tb["accuracy"], "resolved": resolved}.items():
            if not math.isclose(value, float(reference[key][col]), abs_tol=1e-7):
                raise ValueError(f"Check {key} scores")
        extension.append(
            dict(
                checkpoint=label,
                tau3=mean(tau.values()),
                memory=mean(mem.values()),
                terminal=tb,
                swe_common=resolved,
            )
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

        result["paired"] = comparisons(domains, backends, tasks, swe)
    return result
