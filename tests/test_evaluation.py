import json
import shutil
from pathlib import Path

import pytest

from shed.evaluation import SUITES, evaluate, interactive_avg, qa_scores, terminal
from shed.evaluation.adapters import appworld
from shed.evaluation.reproduce import reproduce

ROOT = Path(__file__).resolve().parents[1]


def test_suite_coverage():
    assert SUITES["swe_common"].n == 93
    assert len(SUITES) == 16
    assert "tau" not in SUITES
    assert SUITES["tau3"].n == 375
    assert interactive_avg(
        dict(
            appworld_sgc=0.2,
            appworld_tgc=0.9,
            ace_weighted=0.6,
            dojo_benign_micro=0.3,
            bfcl_mt=0.1,
        )
    ) == pytest.approx(0.475)
    assert qa_scores("The Pacific!", ["Pacific"])["em"] == 1
    with pytest.raises(ValueError):
        evaluate("memory", [])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate("tau3", [dict(id="1", group="airline", score=1)] * 2)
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
    assert len(r["main"]) == 27 and len(r["ablations"]) == 24
    for name, keep, expected in [("Qwen3", 48, 36.12), ("Qwen4", 96, 62.57)]:
        group = {
            a["variant"]: a["avg"]
            for a in r["ablations"]
            if a["model"] == name and a["keep"] == keep
        }
        assert len(group) == 6
        assert round(group["shed"], 2) == expected
        assert group["shed"] > max(v for k, v in group.items() if k != "shed")
    assert [round(x["mean"], 2) for x in r["seeds"]] == [66.23, 61.68, 64.64, 61.66]
    assert [round(x["sample_sd"], 2) for x in r["seeds"]] == [0.21, 1.05, 0.99, 1.28]
    assert [round(x["terminal"]["accuracy"], 2) for x in r["extension"]] == [
        41.80,
        41.80,
        28.54,
        9.89,
    ]
    assert [round(x["tau3"], 2) for x in r["extension"]] == [62.79, 62.95, 56.85, 50.75]
    assert [round(x["memory"], 2) for x in r["extension"]] == [64.30, 58.92, 52.90, 43.23]
    assert [round(x, 2) for x in r["paired"]["suites"]["terminal_192"][:3]] == [0, -4.49, 4.27]
    assert [round(x["swe_common"], 2) for x in r["extension"]] == [78.49, 77.42, 76.34, 56.99]
    suites = r["paired"]["suites"]
    assert len(suites) == 12
    assert len(r["paired"]["memory_contrasts"]) == 9
    assert suites["memory_192"][4] == pytest.approx(0.235164172)
    assert suites["swe_common_96"][4] == pytest.approx(0.00107995, abs=1e-8)
    assert [round(x, 2) for x in suites["swe_common_96"][:3]] == [-21.51, -32.26, -11.83]


def test_matched_comparisons():
    from statistics import mean
    import tomllib

    from shed.evaluation.metrics import INTERACTIVE

    config = tomllib.loads((ROOT / "configs/evaluation.toml").read_text())
    assert tuple(config["main"]["average"]) == INTERACTIVE
    assert INTERACTIVE == ("appworld_tgc", "ace_weighted", "dojo_benign_micro", "bfcl_mt")
    r = reproduce(ROOT / "results")
    for key in ("matched_seeds", "matched_references"):
        assert len(r[key]) == 4
        assert all(b["wins"] == b["wins_with_sgc"] == 3 for b in r[key])
    expected = {
        ("qwen36", 128): (65.64, 1.06, "RCN", 0.58),
        ("qwen36", 96): (61.70, 1.32, "RCN", 4.19),
        ("qwen4", 128): (64.20, 1.26, "REAP", 2.67),
        ("qwen4", 96): (62.19, 1.73, "REAP", 11.75),
    }
    for block in r["matched_references"]:
        scores = block["methods"]
        best = max((m for m in scores if m != "SHED"), key=lambda m: scores[m]["mean"])
        assert (
            round(scores["SHED"]["mean"], 2),
            round(scores["SHED"]["sample_sd"], 2),
            best,
            round(scores[best]["paired_delta"], 2),
        ) == expected[block["model"], block["keep"]]
    pairs = r["budget_pairs"]
    assert len(pairs) == 24
    assert all(x["closed_loss"] > max(x["open_loss"], x["avg_loss"]) for x in pairs)
    for m, drops in [("qwen36", [5.36, 6.70, 16.24, 4.55]), ("qwen4", [7.81, 8.93, 6.94, 2.99])]:
        for method, drop in zip(("REAP", "RCN", "HOPE", "SHED"), drops, strict=True):
            sample = [x["avg_drop_pp"] for x in pairs if x["model"] == m and x["method"] == method]
            assert len(sample) == 3 and round(mean(sample), 2) == drop
    q4 = {x["method"]: x["avg"] for x in r["main"] if x["model"] == "Qwen4" and x["keep"] == 96}
    assert round(q4["SHED"], 1) == 58.9
    assert round(q4["SHED"] - max(q4[a] for a in q4 if a != "SHED"), 1) == 6.5


@pytest.mark.parametrize("filename", ["main.csv", "ablations.csv", "jaccard.csv", "extension.csv"])
def test_incomplete_tables(tmp_path, filename):
    root = tmp_path / "results"
    shutil.copytree(ROOT / "results", root)
    path = root / filename
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError):
        reproduce(root)
    path.write_text("\n".join(rows[:-1] + [rows[1]]) + "\n")
    with pytest.raises(ValueError):
        reproduce(root)


def test_swe_common_coverage():
    rows = [dict(id=str(i), score=int(i < 73), verified=True) for i in range(93)]
    assert evaluate("swe_common", rows) == {"resolved": 73 / 93}
    with pytest.raises(ValueError):
        evaluate("swe_common", rows[:-1])
    del rows[0]["verified"]
    with pytest.raises(ValueError):
        evaluate("swe_common", rows)


def test_statistical_edge_cases():
    import numpy as np
    from shed.evaluation.paired import estimate

    assert estimate(np.zeros(5, dtype=int)) == [0, 0, 0, 1]
    assert estimate(np.ones(3, dtype=int)) == [100, 100, 100, 0.25]
    assert estimate(np.array([-1]), np.array([1, 1])) == [0, 0, 0, 1]
    assert reproduce()["main"] == reproduce(ROOT / "results")["main"]


def test_seed_coverage_and_ties():
    from shed.evaluation.reproduce import _matched, records

    data = records(ROOT / "results", "reference_sequences.csv")
    with pytest.raises(ValueError, match="Duplicate"):
        _matched(data + [data[0]], (128, 96), protocol="matched_reference")
    with pytest.raises(ValueError, match="coverage"):
        _matched(data[:-1], (128, 96), protocol="matched_reference")
    for row in data:
        for name in (
            "appworld_sgc",
            "appworld_tgc",
            "ace_weighted",
            "dojo_benign_micro",
            "bfcl_mt",
        ):
            row[name] = "50"
    _, tied = _matched(data, (128, 96), protocol="matched_reference")
    assert all(x["wins"] == x["wins_with_sgc"] == 0 for x in tied)


@pytest.mark.parametrize("filename", ["seeds.csv", "reference_sequences.csv"])
def test_seed_protocol_is_required_on_every_row(tmp_path, filename):
    root = tmp_path / "results"
    shutil.copytree(ROOT / "results", root)
    path = root / filename
    other = root / (
        "seeds.csv" if filename == "reference_sequences.csv" else "reference_sequences.csv"
    )
    rows = path.read_text().splitlines()
    other_rows = other.read_text().splitlines()
    for invalid in (other_rows, rows[:-1] + [other_rows[-1]], [s.rsplit(",", 1)[0] for s in rows]):
        path.write_text("\n".join(invalid) + "\n")
        with pytest.raises(ValueError, match="protocol mismatch"):
            reproduce(root)


def test_faith_protocols():
    from shed.evaluation.faith import parse_faith_audited_tail, parse_faith_strict, score_faith

    options = dict(label=list("ABCD"), text=["Paris", "Nice", "Lyon", "Nantes"])
    assert parse_faith_strict("The answer is **C**", options) is None
    assert parse_faith_audited_tail("The answer is **C**", options)[0] == "C"
    assert parse_faith_audited_tail("A.\n\n**C**", options) == ("A", "strict")
    assert parse_faith_audited_tail("Reasoning.\n\n**B**\n\n**C**", options)[0] == "C"
    assert parse_faith_audited_tail("After checking\nC", options)[0] == "C"
    assert parse_faith_audited_tail("A or B", options)[0] is None
    assert parse_faith_strict("3", dict(options, label=list("1234"))) == "C"
    rows = [
        dict(id=str(i), prediction="Explanation.\n\n**C**", choices=options, answerKey="C")
        for i in range(1000)
    ]
    rows[0]["prediction"] = "A.\n\n**C**"
    rows[1]["prediction"] = ""
    rows[2].update(
        prediction="Rouen",
        answerKey="E",
        choices=dict(label=list("ABCDE"), text=options["text"] + ["Rouen"]),
    )
    assert parse_faith_audited_tail("**Rouen**", rows[2]["choices"])[0] == "E"
    assert parse_faith_audited_tail("E", rows[2]["choices"])[0] is None
    first = score_faith(rows, protocol="first")
    tail = score_faith(rows, protocol="tail")
    assert first["strict_correct"] == tail["strict_correct"] == first["audited_correct"] == 1
    assert tail["audited_correct"] == 998 and tail["audited_none"] == 1
    with pytest.raises(ValueError):
        score_faith(rows[:-1], protocol="tail")
    with pytest.raises(ValueError):
        score_faith(rows + [rows[-1]], protocol="tail")


def test_banking_overflow_only(tmp_path):
    from shed.evaluation.adapters import tau3
    from shed.evaluation.registry import TAU3

    for domain in TAU3:
        (tmp_path / domain).mkdir()
        (tmp_path / domain / "results.json").write_text('{"simulations":[]}', encoding="utf8")
    bank = tmp_path / "banking_knowledge" / "results.json"
    item = dict(
        termination_reason="infrastructure_error",
        reward_info=None,
        info={"error_type": "ContextWindowExceededError"},
        trial=1,
        task_id="1",
    )

    def put(path):
        path.write_text(json.dumps({"simulations": [item]}), encoding="utf8")

    put(bank)
    assert list(tau3(tmp_path)) == [dict(id="1", group="banking_knowledge", trial=1, score=0)]
    put(tmp_path / "retail" / "results.json")
    with pytest.raises(ValueError, match="Incomplete simulation"):
        list(tau3(tmp_path))
    (tmp_path / "retail" / "results.json").write_text('{"simulations":[]}', encoding="utf8")
    item["info"]["error_type"] = "ConnectionError"
    put(bank)
    with pytest.raises(ValueError, match="Incomplete simulation"):
        list(tau3(tmp_path))
