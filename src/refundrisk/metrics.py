"""Scores for probability forecasts."""

import numpy as np


def brier(p, y):
    return float(np.mean((np.asarray(p) - np.asarray(y, dtype=float)) ** 2))


def skill(p, y, reference):
    """Share of the reference forecast's Brier score removed. Zero means no better."""
    return 1 - brier(p, y) / brier(reference, y)


def recall_at(p, y, budget):
    """Share of all events caught when only the top `budget` share of flights is flagged."""
    p, y = np.asarray(p), np.asarray(y, dtype=float)
    k = max(1, int(len(p) * budget))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def calibration(p, y, edges=(0, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 1.0001)):
    """Mean forecast against observed rate in each probability band."""
    p, y = np.asarray(p), np.asarray(y, dtype=float)
    band = np.digitize(p, edges) - 1
    return [
        {"from": edges[b], "to": min(edges[b + 1], 1), "flights": int((band == b).sum()),
         "forecast": float(p[band == b].mean()), "observed": float(y[band == b].mean())}
        for b in range(len(edges) - 1) if (band == b).any()
    ]  # fmt: skip


def week_bootstrap(loss_a, loss_b, days, rounds=1000, seed=7):
    """95% interval for the relative loss reduction of a over b, resampling whole weeks.

    Flights on one day share the same storm, and storms last days, so single
    flights are not independent evidence.
    """
    weeks = np.asarray(days).astype("datetime64[D]").astype(int) // 7
    _, idx = np.unique(weeks, return_inverse=True)
    a = np.bincount(idx, loss_a)
    b = np.bincount(idx, loss_b)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(a), (rounds, len(a)))
    gain = 1 - a[pick].sum(1) / b[pick].sum(1)
    lo, hi = np.percentile(gain, [2.5, 97.5])
    return float(lo), float(hi), len(a)
