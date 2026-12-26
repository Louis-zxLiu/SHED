import numpy as np
import pytest

from shed import Statistics, score, select
from shed.cli import main, read_mask
from shed.core import overlap
from shed.core.grounding import context_pmi
from shed.core.scoring import VARIANTS, action_guard
from shed.models import budget


def test_action_guard_and_grounding():
    assert action_guard(100, 4) == 5 and action_guard(0, 0) == 1
    assert action_guard(25, 0.3) == 5
    np.testing.assert_equal(context_pmi([-3, -1, -2], [-1, -3, -6], 2), [1.0, 1.0, 0.0, 2.0, 4.0])
    with pytest.raises(ValueError):
        context_pmi([0], [0, 1], 1)


def test_score_matches_paper():
    rng = np.random.default_rng(6)
    d = rng.uniform(0.1, 5.0, (12, 3, 9))
    energy = rng.uniform(0, 3, d.shape)
    mass = np.array([4, 1] * 6)
    st = Statistics(d, energy, mass, d * 2, energy * 4)
    e = sum(energy[j] + 2 * energy[j + 1] for j in (0, 2, 4))
    g = energy[6] + 2 * energy[7]
    support = d[:6].sum(0) + d[8:10].sum(0)
    scale = 0.2 * e.sum() / g.sum()
    observed, meta = score(st)
    assert meta["lambda_g"] == pytest.approx(scale)
    np.testing.assert_allclose(observed, (e + scale * g) / support**0.85)
    np.testing.assert_allclose(score(st, variant="no_post_rmsnorm")[0], observed * 2**1.15)
    np.testing.assert_allclose(score(st, variant="no_grounding")[0], e / support**0.85)
    np.testing.assert_allclose(score(st, variant="no_specificity")[0], e + scale * g)
    assert set(score(st, variant="no_action_guard")[1]["gamma"].values()) == {1}
    assert all(np.isfinite(score(st, variant=v)[0]).all() for v in VARIANTS)
    d[6:8] *= 1000
    np.testing.assert_allclose(score(st)[0], observed)
    energy[6:8] = 0
    np.testing.assert_allclose(score(st)[0], score(st, variant="no_grounding")[0])


def test_ties_and_overlap():
    x = np.array([[1.0, 1.0, 1.0, 2.0], [3.0, 2.0, 1.0, 0.0]])
    assert select(x, 2, top_k=2) == [[0, 3], [0, 1]]
    assert overlap([[0, 1], [0, 2]], [[0, 1], [1, 2]])["pooled"] == pytest.approx(0.6)
    assert budget("qwen3", 0.625) == 48 and budget("qwen4", 0.25) == 192
    with pytest.raises(ValueError):
        select(x, 1, top_k=2)
    with pytest.raises(ValueError):
        budget("qwen36", 0.33)
    with pytest.raises(ValueError):
        select([[np.nan]], 1, top_k=1)


def test_cli(tmp_path):
    x = np.random.default_rng(42).random((12, 40, 256))
    stats = tmp_path / "stats.npz"
    Statistics(x, x**2, np.ones(12)).save(stats, family="qwen4")
    masks = []
    for ratio in [0.25, 0.5, 0.625]:
        path = tmp_path / f"{ratio}.json"
        main(
            [
                "select",
                "--family",
                "qwen4",
                "--stats",
                str(stats),
                "--pruning-ratio",
                str(ratio),
                "--output",
                str(path),
            ]
        )
        masks.append(read_mask(path))
    assert all(set(c) < set(b) < set(a) for a, b, c in zip(*masks, strict=True))
