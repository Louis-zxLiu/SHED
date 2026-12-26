import json

import pytest

from shed.cli import main
from shed.evaluation import evaluate
from shed.evaluation.bfcl import SIZES, official


def test_bfcl_categories_and_official_headers(tmp_path, capsys):
    # Synthetic run: perfect Python Simple and MT Base, one failure on Live.
    correct = {"simple": 400, "multi_turn_base": 200}
    correct.update({k: n for k, n in SIZES.items() if k.startswith("live_")})
    correct["live_parallel"] -= 1
    rows = []
    for name, count in SIZES.items():
        hits = correct.get(name, 0)
        header = dict(total_count=count, correct_count=hits, accuracy=hits / count)
        (tmp_path / f"BFCL_v3_{name}_score.json").write_text(json.dumps(header) + "\n")
        rows.extend(dict(id=f"{name}_{i}", group=name, score=int(i < hits)) for i in range(count))
    scores = evaluate("bfcl", rows)
    assert scores["non_live"] == pytest.approx(1 / 15)
    assert scores["live"] == pytest.approx(2250 / 2251)
    assert scores["multi_turn"] == 0.25
    assert scores["all"] == pytest.approx((1 / 15 + 2250 / 2251 + 0.25) / 3)
    main(["evaluate", "--benchmark", "bfcl", "--format", "official", "--input", str(tmp_path)])
    assert json.loads(capsys.readouterr().out) == pytest.approx(scores)
    with pytest.raises(ValueError, match="Coverage"):
        evaluate("bfcl", rows[:-1])
    path = tmp_path / "BFCL_v3_simple_score.json"
    path.write_text(json.dumps(dict(total_count=400, correct_count=400, accuracy=0.9)))
    with pytest.raises(ValueError, match="simple"):
        official(tmp_path)


def test_coarse_bfcl_reports_micro_only():
    rows = [
        dict(id=str(i), group="multi_turn" if i < 800 else "other", score=int(i < 800))
        for i in range(4441)
    ]
    scores = evaluate("bfcl", rows)
    assert scores["multi_turn"] == 1
    assert scores["all_micro"] == pytest.approx(800 / 4441)
    assert "all" not in scores
