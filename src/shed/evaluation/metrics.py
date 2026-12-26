"""Aggregate model-independent benchmark results. Internal rates are in [0,1]."""

import math
from collections import Counter, defaultdict
from statistics import mean

from ..calibration.data import normalize
from . import bfcl
from .registry import MEMORY, SUITES, TAU3

INTERACTIVE = ("appworld_tgc", "ace_weighted", "dojo_benign_micro", "bfcl_mt")


def rate(value):
    if not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("A finite rate in [0,1] is required")
    return float(value)


def interactive_avg(results):
    return mean(rate(results[k]) for k in INTERACTIVE)


def qa_scores(prediction, answers):
    """Best normalized exact match, token F1 and alias containment."""
    pred = normalize(prediction)
    ps = pred.split()
    scores = []
    for answer in answers:
        gold = normalize(answer)
        if not gold:
            continue
        gs = gold.split()
        shared = sum((Counter(ps) & Counter(gs)).values())
        scores.append(
            (
                float(pred == gold),
                2 * shared / (len(ps) + len(gs)),
                float(" " + gold + " " in " " + pred + " "),
            )
        )
    if not scores:
        raise ValueError("No nonempty reference answer")
    return dict(zip(("em", "f1", "alias_contains"), map(max, zip(*scores)), strict=True))


def terminal(counts, trials=5):
    """Fixed-task standard error and unbiased pass@k from per-task success counts."""
    if trials < 2 or not len(counts) or any(int(c) != c or not 0 <= c <= trials for c in counts):
        raise ValueError("Invalid trial counts")
    ps = [int(c) / trials for c in counts]
    result = dict(
        accuracy=mean(ps), stderr=math.sqrt(sum(p * (1 - p) / (trials - 1) for p in ps)) / len(ps)
    )
    for k in range(2, trials + 1):
        result[f"pass@{k}"] = mean(
            1 - math.comb(trials - int(c), k) / math.comb(trials, k) for c in counts
        )
    return result


def evaluate(benchmark, rows):
    """Validate an entire run before computing the paper's metric."""
    spec = SUITES[benchmark]
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.get("infrastructure_error") or r.get("verified", True) is not True:
            raise ValueError("Unverified record")
        if benchmark in ("terminal", "swe_common") and r.get("verified") is not True:
            raise ValueError("Execution results require explicit verifier evidence")
        uid = r["id"]
        if not isinstance(uid, str) or not uid.strip():
            raise ValueError("Expected string task ID")
        trial = r.get("trial", 0)
        if type(trial) is not int or not 0 <= trial < spec.trials:
            raise ValueError("Invalid trial index")
        group = (
            r["group"]
            if benchmark in ("tau3", "memory", "appworld", "bfcl", "agentdojo")
            else "all"
        )
        target = groups[group][uid]
        if trial in target:
            raise ValueError("Duplicate task/trial")
        val = rate(r["score"])
        if benchmark in ("terminal", "tau3", "appworld", "bfcl", "swe_common") and val not in (
            0,
            1,
        ):
            raise ValueError("Expected a binary outcome")
        target[trial] = val
    if any(len(trials) != spec.trials for g in groups.values() for trials in g.values()):
        raise ValueError("Incomplete trial set")
    sizes = {k: len(g) for k, g in groups.items()}
    if benchmark == "appworld":
        if (
            len(groups) != 56
            or set(sizes.values()) != {3}
            or len(set().union(*groups.values())) != 168
        ):
            raise ValueError("Expected 56 distinct scenarios of three tasks")
        return dict(
            sgc=mean(float(all(t[0] for t in g.values())) for g in groups.values()),
            tgc=mean(t[0] for g in groups.values() for t in g.values()),
        )
    if benchmark in ("tau3", "memory", "bfcl", "agentdojo"):
        if benchmark == "memory":
            expected = {k: 155 for k in MEMORY}
            if len(set().union(*groups.values())) != 155:
                raise ValueError("Unpaired memory questions")
        elif benchmark == "tau3":
            expected = TAU3
        elif benchmark == "agentdojo":
            expected = {"benign": 97, "attack": 949}
        elif "other" in sizes or "multi_turn" in sizes:
            expected = {"multi_turn": 800, "other": 3641}
        else:
            expected = bfcl.SIZES
        if sizes != expected:
            raise ValueError(f"Coverage mismatch, expected {expected}")
        scores = {k: mean(mean(t.values()) for t in g.values()) for k, g in groups.items()}
        if benchmark == "bfcl":
            if "other" in scores:
                # Coarse exports lack the categories needed for official Overall.
                scores["all_micro"] = sum(scores[k] * n for k, n in sizes.items()) / spec.n
            else:
                return bfcl.aggregate(scores)
        elif benchmark == "agentdojo":
            scores["benign_micro"] = scores.pop("benign")
        else:
            scores[spec.metric] = mean(scores.values())
        return scores
    if sizes != {"all": spec.n}:
        raise ValueError(f"Expected {spec.n} tasks")
    if benchmark == "terminal":
        return terminal([int(sum(t.values())) for t in groups["all"].values()])
    return {spec.metric: mean(t[0] for t in groups["all"].values())}
