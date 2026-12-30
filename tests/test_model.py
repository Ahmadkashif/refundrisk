import numpy as np
import pytest

from refundrisk import metrics, trees


@pytest.fixture(scope="module")
def fitted():
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(1)
    x = rng.normal(size=(6000, 4)).astype("f4")
    x[rng.random(x.shape) < 0.05] = np.nan
    y = np.nan_to_num(x[:, 0] * x[:, 1]) + rng.normal(size=6000) > 1
    return HistGradientBoostingClassifier(max_iter=30).fit(x, y), x


def test_numpy_scorer_matches_scikit_learn(fitted, tmp_path):
    model, x = fitted
    np.savez_compressed(tmp_path / "m.npz", **trees.pack(model, list("abcd"), {"n": 1}))
    loaded = trees.load(tmp_path / "m.npz")
    assert loaded["info"] == {"n": 1}
    np.testing.assert_allclose(
        trees.predict(loaded, x, chunk=1000), model.predict_proba(x)[:, 1], atol=1e-6
    )


def test_wrong_number_of_features_is_refused(fitted):
    model, x = fitted
    packed = trees.pack(model, list("abcd"), {}) | {"features": list("abcd")}
    with pytest.raises(ValueError, match="expected 4"):
        trees.predict(packed, x[:, :3])


def test_metrics_on_known_answers():
    y = np.array([1, 0, 0, 0])
    assert metrics.brier([1, 0, 0, 0], y) == 0
    assert metrics.skill([0.25] * 4, y, [0.25] * 4) == 0
    assert metrics.recall_at([0.9, 0.1, 0.2, 0.3], y, 0.25) == 1
    assert metrics.recall_at([0.1, 0.9, 0.2, 0.3], y, 0.25) == 0
    band = metrics.calibration([0.05, 0.05, 0.5, 0.5], np.array([0, 0, 1, 0]))
    assert [(b["flights"], b["observed"]) for b in band] == [(2, 0), (2, 0.5)]


def test_interval_is_wide_when_one_week_drives_the_gain():
    days = np.arange("2026-01-01", "2026-03-12", dtype="datetime64[D]").repeat(100)
    worse = np.ones(len(days))
    better = np.where(days < np.datetime64("2026-01-08"), 0.0, 1.0)
    lo, hi, weeks = metrics.week_bootstrap(better, worse, days)
    assert lo == 0 and hi > 0.2 and weeks >= 10
