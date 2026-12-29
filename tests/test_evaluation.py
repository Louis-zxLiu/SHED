import json
import tomllib
from pathlib import Path

import pytest

from shed.evaluation import SUITES, evaluate, interactive_avg, qa_scores, terminal
from shed.evaluation.adapters import appworld
from shed.evaluation.metrics import INTERACTIVE
from shed.evaluation.paired import adjust, estimate

ROOT = Path(__file__).resolve().parents[1]


def test_suite_coverage():
    assert SUITES["swe_common"].n == 93
    assert SUITES["officebench"].n == 95
    assert SUITES["eight_obj_qa"].n == 800
    assert len(SUITES) == 18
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


def test_metric_config():
    config = tomllib.loads((ROOT / "configs/evaluation.toml").read_text(encoding="utf8"))
    assert tuple(config["main"]["average"]) == INTERACTIVE
    assert INTERACTIVE == ("appworld_tgc", "ace_weighted", "dojo_benign_micro", "bfcl_mt")


def test_terminal_trials():
    rows = [
        dict(id=str(i), trial=t, score=int(i > 0), verified=True)
        for i in range(89)
        for t in range(5)
    ]
    summary = evaluate("terminal", rows)
    assert summary["accuracy"] == pytest.approx(88 / 89)
    assert summary["pass@5"] == pytest.approx(88 / 89)
    with pytest.raises(ValueError, match="Incomplete trial set"):
        evaluate("terminal", rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate("terminal", rows + [rows[0]])


def test_memory_requires_matched_questions():
    rows = [
        dict(group=group, id=str(i), score=1)
        for group in ("key_value", "vector", "recursive_summary")
        for i in range(155)
    ]
    rows[-1]["id"] = "unpaired"
    with pytest.raises(ValueError, match="Unpaired"):
        evaluate("memory", rows)


def test_swe_common_coverage():
    rows = [dict(id=str(i), score=int(i < 73), verified=True) for i in range(93)]
    assert evaluate("swe_common", rows) == {"resolved": 73 / 93}
    with pytest.raises(ValueError):
        evaluate("swe_common", rows[:-1])
    del rows[0]["verified"]
    with pytest.raises(ValueError):
        evaluate("swe_common", rows)


def test_long_horizon_suites():
    office = [dict(id=f"task_{i}", score=int(i < 66)) for i in range(95)]
    assert evaluate("officebench", office) == {"accuracy": pytest.approx(66 / 95)}
    with pytest.raises(ValueError, match="binary"):
        evaluate("officebench", [dict(id="task_0", score=0.5)] + office[1:])
    with pytest.raises(ValueError):
        evaluate("officebench", office[:-1])
    qa = [dict(id=f"q_{i}", score=int(i < 232)) for i in range(800)]
    assert evaluate("eight_obj_qa", qa) == {"em": pytest.approx(232 / 800)}
    with pytest.raises(ValueError):
        evaluate("eight_obj_qa", qa[:-1])


def test_paired_statistics():
    assert estimate([0] * 5) == [0, 0, 0, 1]
    assert estimate([1, 1, 1]) == [100, 100, 100, 0.25]
    assert estimate([-1], [1, 1]) == [0, 0, 0, 1]
    # One task out of two improves by one of two attempts.
    assert estimate([0, 1], trials=2) == [25, 0, 50, 1]
    assert estimate([1, -1], [2, 2, 2], trials=2) == pytest.approx([50, 25, 75, 0.1875])


@pytest.mark.parametrize(
    "groups,trials", [((), 1), (([],), 1), (([0.2],), 1), (([[1]],), 1), (([-2],), 1), (([0],), 0)]
)
def test_invalid_paired_inputs(groups, trials):
    with pytest.raises(ValueError):
        estimate(*groups, trials=trials)


def test_holm_correction():
    group = {k: [0, 0, 0, p] for k, p in enumerate([0.03, 0.01, 0.02, 0.99])}
    adjust(group)
    # Enforce monotonicity in sorted p-value order, preserve input order.
    assert [r[-1] for r in group.values()] == pytest.approx([0.06, 0.04, 0.06, 0.99])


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
