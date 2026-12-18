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


def reproduce(directory, *, paired=False):
    root = Path(directory)

    def avg(r):
        return 100 * interactive_avg({k: float(r[k]) / 100 for k in INTERACTIVE})

    main = []
    for row in records(root, "main.csv"):
        value = avg(row)
        if not math.isclose(value, float(row["avg"]), abs_tol=1e-7):
            raise ValueError("Inconsistent main Avg")
        main.append(dict(model=row["model"], keep=int(row["keep"]), avg=value))
    ablations = []
    for r in records(root, "ablations.csv"):
        value = mean(float(r[k]) for k in ("tau", "sgc", "ace", "dojo", "bfcl"))
        if abs(value - float(r["avg_sgc"])) > 0.001:
            raise ValueError("Inconsistent ablation Avg")
        ablations.append(
            dict(model=r["model"], keep=int(r["keep"]), variant=r["variant"], avg=value)
        )
    draws = {}
    for row in records(root, "seeds.csv"):
        draws.setdefault((row["model"], int(row["keep"])), {})[int(row["seed"])] = avg(row)
    jac = {}
    for r in records(root, "jaccard.csv"):
        values = [float(r[f"layer_{i:02d}"]) for i in range(40)]
        if abs(mean(values) - float(r["mean_layer_jaccard"])) > 1e-7:
            raise ValueError("Check Jaccard values")
        jac.setdefault((r["family"], int(r["keep"])), []).append(mean(values))
    seeds = []
    for (family, k), vals in draws.items():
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
    result = dict(main=main, ablations=ablations, seeds=seeds, extension=extension)
    if paired:
        from .paired import comparisons

        result["paired"] = comparisons(domains, backends, tasks)
    return result
