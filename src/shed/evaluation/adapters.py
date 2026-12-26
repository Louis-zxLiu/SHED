"""Read upstream JSON reports locally. Only per-item outcomes enter aggregation."""

import json
from pathlib import Path

from .metrics import qa_scores


def appworld(report):
    """Adapt the official test_normal report and keep its scenario boundaries."""
    for uid, item in report["individual"].items():
        if item["num_tests"] <= 0 or item["num_tests"] != len(item["passes"]) + len(
            item["failures"]
        ):
            raise ValueError("Inconsistent AppWorld test counts")
        if item["success"] != (len(item["failures"]) == 0):
            raise ValueError("Inconsistent verdict")
        yield dict(id=uid, group=uid.rsplit("_", 1)[0], score=int(item["success"]))


def tau3(directory):
    from .registry import TAU3

    for domain in TAU3:
        source = Path(directory) / domain / "results.json"
        for item in json.loads(source.read_bytes())["simulations"]:
            reward = item.get("reward_info")
            # Retain every scheduled banking trial, including model context overflows.
            overflow = (
                domain == "banking_knowledge"
                and reward is None
                and item["termination_reason"] == "infrastructure_error"
                and (item.get("info") or {}).get("error_type") == "ContextWindowExceededError"
            )
            if overflow:
                score = 0
            elif reward is None or item["termination_reason"] == "infrastructure_error":
                raise ValueError("Incomplete simulation")
            else:
                score = int(abs(reward["reward"] - 1) <= 1e-6)
            yield dict(id=str(item["task_id"]), group=domain, trial=item["trial"], score=score)


def qa(predictions, metric):
    if metric not in ("em", "f1", "alias_contains"):
        raise ValueError("Unknown QA metric")
    for row in predictions:
        yield dict(id=row["id"], score=qa_scores(row["prediction"], row.get("answers"))[metric])


def memory(headers):
    from statistics import mean

    from .registry import MEMORY

    if set(headers) != set(MEMORY):
        raise ValueError("Supply all three official score files")
    rates = {}
    for group, path in headers.items():
        with Path(path).open(encoding="utf8") as f:
            r = json.loads(next(f))
        if (
            r["total_count"] != 155
            or not 0 <= r["correct_count"] <= 155
            or abs(r["correct_count"] / 155 - r["accuracy"]) > 1e-9
        ):
            raise ValueError("BFCL header does not match counts")
        rates[group] = r["correct_count"] / 155
    return {**rates, "backend_macro": mean(rates.values())}
