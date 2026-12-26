import csv
import json
from pathlib import Path

import numpy as np
import pytest

from shed import Statistics
from shed.cli import main, plan
from shed.core import intervention, preferences

ROOT = Path(__file__).resolve().parents[1]
QWEN3 = ROOT / "examples/qwen3.npz"


def test_qwen3_paper_masks():
    stats = Statistics.load(QWEN3, family="qwen3")
    meta = json.loads(QWEN3.with_suffix(".npz.json").read_bytes())
    calibration = json.loads((ROOT / "results/calibration.json").read_bytes())
    assert calibration["original"]["sha256"] == meta["calibration_sha256"]
    assert tuple(meta["domains"]) == stats.domains
    with (ROOT / "results/mask_hashes.csv").open(encoding="utf8") as f:
        expected = [r for r in csv.DictReader(f) if r["family"] == "qwen3"]
    assert len(expected) == 13
    for row in expected:
        ratio = 1 - int(row["keep"]) / 128
        result = plan(stats, "qwen3", ratio, 0.85, 0.2, row["variant"])
        assert result["mask_sha256"] == row["hash"], row


def test_probe_cli(tmp_path):
    common = ["--family", "qwen3", "--stats", str(QWEN3)]
    report = tmp_path / "preferences.json"
    main(["probe", *common, "--output", str(report)])
    data = json.loads(report.read_bytes())
    assert np.asarray(data["gap"]).shape == (48, 128)
    assert [round(x * 100, 1) for x in data["all"].values()] == [27.0, 46.3]
    assert [round(x * 100, 1) for x in data["least_active_quarter"].values()] == [40.1, 50.5]
    for variant in ["prune_qa", "prune_proc", "prune_rand"]:
        dst = tmp_path / (variant + ".json")
        main(["select", *common, "--variant", variant, "--output", str(dst)])
        assert all(len(m) == 96 for m in json.loads(dst.read_bytes())["mask"])
    with pytest.raises(ValueError, match="provenance"):
        Statistics.load(QWEN3, family="qwen4")


def test_share_gap_and_tie_breaks():
    moment = np.ones((12, 1, 4))
    stats = Statistics(moment, moment, np.ones(12), routes=[[[6, 3, 3, 0]], [[0, 1, 1, 2]]])
    data = preferences(stats)
    np.testing.assert_allclose(data["gap"], [[0.5, 0, 0, -0.5]])
    np.testing.assert_allclose(data["relative_qa_activation"], [[4 / 3, 1, 1, 0]])
    assert intervention(stats, 2, "prune_qa") == [[2, 3]]
    assert intervention(stats, 2, "prune_proc") == [[0, 1]]
    assert intervention(stats, 2, "prune_rand") == intervention(stats, 2, "prune_rand", seed=42)


def test_reject_ten_segments():
    x = np.ones((10, 1, 4))
    with pytest.raises(ValueError, match="12 segments"):
        Statistics(x, x, np.ones(10))


def test_probe_requires_routing_counts():
    x = np.ones((12, 1, 4))
    with pytest.raises(ValueError, match="Routing counts"):
        preferences(Statistics(x, x, np.ones(12)))
    with pytest.raises(ValueError, match="both QA"):
        intervention(Statistics(x, x, np.ones(12), routes=np.zeros((2, 1, 4))), 3, "prune_qa")
    with pytest.raises(ValueError, match="route counts"):
        Statistics(x, x, np.ones(12), routes=np.ones((1, 1, 4)))


@pytest.mark.parametrize(
    "family,other,shape", [("qwen36", "qwen4", (40, 256)), ("nemotron", "cascade3", (23, 128))]
)
def test_same_shape_is_not_same_model(tmp_path, family, other, shape):
    x = np.ones((12, *shape))
    path = tmp_path / "stats.npz"
    stats = Statistics(x, x, np.ones(12))
    stats.save(path, family=family)
    loaded = Statistics.load(path)
    loaded.check_family(family)
    with pytest.raises(ValueError, match="provenance"):
        Statistics.load(path, family=other)
    with pytest.raises(ValueError, match="provenance"):
        loaded.save(tmp_path / "mislabeled.npz", family=other)
    with pytest.raises(ValueError, match="provenance"):
        plan(loaded, other, 0.5, 0.85, 0.20, "shed")
    with pytest.raises(FileExistsError):
        loaded.save(path)


@pytest.mark.parametrize(
    "field", ["format_version", "family", "model", "domains", "segments", "stats_sha256"]
)
def test_stats_require_complete_metadata(tmp_path, field):
    path = tmp_path / "stats.npz"
    path.write_bytes(QWEN3.read_bytes())
    with pytest.raises(ValueError, match="Missing statistics metadata"):
        Statistics.load(path, family="qwen3")
    meta = json.loads(QWEN3.with_suffix(".npz.json").read_bytes())
    del meta[field]
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Statistics.load(path)


@pytest.mark.parametrize("field", ["format_version", "model", "segments"])
def test_stats_reject_relabeling(tmp_path, field):
    path = tmp_path / "stats.npz"
    path.write_bytes(QWEN3.read_bytes())
    meta = json.loads(QWEN3.with_suffix(".npz.json").read_bytes())
    if field == "segments":
        meta[field][-2:] = ["cb_know_prompt", "cb_know_action"]
    elif field == "model":
        meta[field] = "unrelated-checkpoint"
    else:
        meta[field] = 0
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Statistics.load(path, family="qwen3")


def test_stats_reject_wrong_segment_semantics(tmp_path):
    path = tmp_path / "stats.npz"
    path.write_bytes(QWEN3.read_bytes())
    meta = json.loads(QWEN3.with_suffix(".npz.json").read_bytes())
    meta["domains"][-1] = "closed_book"
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="segment order"):
        Statistics.load(path)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="provenance"):
        Statistics.load(path)
