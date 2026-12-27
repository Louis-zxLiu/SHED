import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from shed import Statistics
from shed.cli import main, plan
from shed.core import intervention, preferences


@pytest.fixture(scope="module")
def qwen3_stats(tmp_path_factory):
    """Make disjoint QA and procedural tails with a neutral middle half."""
    path = tmp_path_factory.mktemp("stats") / "stats.npz"
    d = np.broadcast_to(np.arange(1, 129, dtype=float), (12, 48, 128))
    routes = np.ones((2, 48, 128), dtype=int)
    routes[0, :, :32] = 4
    routes[1, :, -32:] = 4
    Statistics(d, d**2, np.ones(12), d, d**2, routes).save(path, family="qwen3")
    return path


@pytest.mark.parametrize("ratio,keep", [(0.5, 64), (0.625, 48)])
def test_qwen3_selection(qwen3_stats, ratio, keep):
    from shed.core import mask_hash
    from shed.core.scoring import VARIANTS

    stats = Statistics.load(qwen3_stats, family="qwen3")
    expected = [list(range(128 - keep, 128)) for _ in range(48)]
    for variant in VARIANTS:
        result = plan(stats, "qwen3", ratio, 0.85, 0.20, variant)
        assert result["mask"] == expected
        assert result["mask_sha256"] == mask_hash(expected)


def test_qwen3_example(qwen3_stats, monkeypatch, capsys):
    example = Path(__file__).resolve().parents[1] / "examples" / "prune_qwen.py"
    monkeypatch.setattr(
        sys, "argv", [str(example), "--stats", str(qwen3_stats), "--ratio", "0.625"]
    )
    runpy.run_path(str(example), run_name="__main__")
    output = capsys.readouterr().out
    assert "Keeping 48 experts in each of 48 layers" in output
    assert "QA preference 25.0%, procedural preference 25.0%" in output


def test_probe_cli(tmp_path, qwen3_stats):
    common = ["--family", "qwen3", "--stats", str(qwen3_stats)]
    report = tmp_path / "preferences.json"
    main(["probe", *common, "--output", str(report)])
    data = json.loads(report.read_bytes())
    assert np.asarray(data["gap"]).shape == (48, 128)
    assert data["all"] == {"qa": 0.25, "proc": 0.25}
    assert data["least_active_quarter"] == {"qa": 0, "proc": 0}
    for variant in ["prune_qa", "prune_proc", "prune_rand"]:
        dst = tmp_path / f"{variant}.json"
        main(["select", *common, "--variant", variant, "--output", str(dst)])
        mask = json.loads(dst.read_bytes())["mask"]
        assert len(mask) == 48 and all(len(set(row)) == 96 for row in mask)
        if variant == "prune_qa":
            assert mask[0] == list(range(32, 128))
        elif variant == "prune_proc":
            assert mask[0] == list(range(96))
    with pytest.raises(ValueError, match="provenance"):
        Statistics.load(qwen3_stats, family="qwen4")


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
def test_stats_require_complete_metadata(tmp_path, field, qwen3_stats):
    path = tmp_path / "stats.npz"
    path.write_bytes(qwen3_stats.read_bytes())
    with pytest.raises(ValueError, match="Missing statistics metadata"):
        Statistics.load(path, family="qwen3")
    meta = json.loads(qwen3_stats.with_suffix(".npz.json").read_bytes())
    del meta[field]
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Statistics.load(path)


@pytest.mark.parametrize("field", ["format_version", "model", "segments"])
def test_stats_reject_relabeling(tmp_path, field, qwen3_stats):
    path = tmp_path / "stats.npz"
    path.write_bytes(qwen3_stats.read_bytes())
    meta = json.loads(qwen3_stats.with_suffix(".npz.json").read_bytes())
    if field == "segments":
        meta[field][-2:] = ["cb_know_prompt", "cb_know_action"]
    elif field == "model":
        meta[field] = "unrelated-checkpoint"
    else:
        meta[field] = 0
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        Statistics.load(path, family="qwen3")


def test_stats_reject_wrong_segment_semantics(tmp_path, qwen3_stats):
    path = tmp_path / "stats.npz"
    path.write_bytes(qwen3_stats.read_bytes())
    meta = json.loads(qwen3_stats.with_suffix(".npz.json").read_bytes())
    meta["domains"][-1] = "closed_book"
    path.with_suffix(".npz.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="segment order"):
        Statistics.load(path)
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="provenance"):
        Statistics.load(path)
