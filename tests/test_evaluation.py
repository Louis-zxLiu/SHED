import json
from pathlib import Path

import pytest

from shed.evaluation import SUITES, evaluate, interactive_avg, qa_scores, terminal
from shed.evaluation.adapters import appworld
from shed.evaluation.reproduce import reproduce

ROOT = Path(__file__).resolve().parents[1]


def test_suite_coverage():
    assert len(SUITES) == 16
    assert interactive_avg(
        dict(
            tau=0.8,
            appworld_sgc=0.2,
            appworld_tgc=0.9,
            ace_weighted=0.6,
            dojo_benign_micro=0.3,
            bfcl_mt=0.1,
        )
    ) == pytest.approx(0.4)
    assert qa_scores("The Pacific!", ["Pacific"])["em"] == 1
    with pytest.raises(ValueError):
        evaluate("memory", [])
    with pytest.raises(ValueError):
        evaluate("tau", [dict(id="1", score=1)] * 165)
    with pytest.raises(ValueError):
        evaluate("terminal", [dict(id="1", score=0)])
    assert terminal([0, 1, 5])["pass@5"] == pytest.approx(2 / 3)
    rows = [
        dict(id=str(i), group=g, score=1 if g == "vector" else 0)
        for g in ["key_value", "vector", "recursive_summary"]
        for i in range(155)
    ]
    assert evaluate("memory", rows)["backend_macro"] == pytest.approx(1 / 3)


def test_scenario():
    ind = {}
    for i in range(56):
        for j in range(3):
            fail = i == 0 and j == 0
            ind[f"{i}_{j}"] = dict(
                num_tests=1,
                success=not fail,
                passes=[] if fail else [1],
                failures=[1] if fail else [],
            )
    data = evaluate("appworld", appworld({"individual": ind}))
    assert data["sgc"] == 55 / 56 and data["tgc"] == 167 / 168


def test_paper_tables():
    r = reproduce(ROOT / "results", paired=True)
    json.dumps(r, allow_nan=False)
    assert len(r["main"]) == 9 and len(r["ablations"]) == 24
    assert [round(x["mean"], 2) for x in r["seeds"]] == [61.50, 57.77, 61.92, 58.04]
    assert [round(x["sample_sd"], 2) for x in r["seeds"]] == [1.12, 0.85, 0.81, 1.83]
    assert [round(x["terminal"]["accuracy"], 2) for x in r["extension"]] == [
        41.80,
        41.80,
        28.54,
        9.89,
    ]
    assert [round(x["tau3"], 2) for x in r["extension"]] == [62.79, 62.95, 56.85, 50.75]
    assert [round(x["memory"], 2) for x in r["extension"]] == [64.30, 58.92, 52.90, 43.23]
    assert [round(x, 2) for x in r["paired"]["suites"]["terminal_192"][:3]] == [0, -4.49, 4.27]
