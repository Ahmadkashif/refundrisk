"""Training and backtest steps (need the `train` extra and the full BTS download)."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from . import features as ft
from .ingest import ingest_month
from .months import history_months, month_range, season_months, shift

FIRST_DATA = "2023-01"
FIRST_TRAIN = "2024-03"  # the first month with a full 12-month published history
TUNE = ("2025-07", "2025-12")
TEST = ("2026-01", "2026-10")
SAMPLE = 2_000_000
SEED = 7
SMALL_TREES = {"max_leaf_nodes": 4, "max_iter": 150}  # the best of nine settings on the TUNE months, for both forecasts
CHOSEN = {"month-ahead": SMALL_TREES, "day-ahead": SMALL_TREES}


class Store:
    """Files under one git-ignored data folder."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, kind, month):
        p = self.root / kind / f"{month}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def flights(self, month):
        return pl.read_parquet(self.path("flights", month))

    def counts(self, month):
        p = self.path("counts", month)
        if not p.exists():
            ft.count_rates(self.flights(month)).write_parquet(p)
        return pl.read_parquet(p)

    def history(self, month):
        return ft.add_rates([self.counts(m) for m in history_months(month)])

    def season(self, month):
        rows = [self.counts(m).filter(pl.col("kind") == "all") for m in season_months(month, FIRST_DATA)]
        t = pl.concat(rows)
        return {int(month[5:]): t["events"].sum() / t["n"].sum()}


def ingest(store, month):
    y, m = month.split("-")
    out = store.path("flights", month)
    if out.exists():
        return None
    return ingest_month(store.root / "raw" / f"ontime_{y}_{int(m)}.zip", out)


def make_features(store, month):
    out = store.path("features", month)
    if out.exists():
        return
    flights = store.flights(month)
    before = store.flights(shift(month, -1))
    last = before.filter(pl.col("date") == before["date"].max())
    settled = ft.settled_counts(pl.concat([last, flights]))
    x = ft.build(flights, store.history(month), store.season(month), settled)
    x.with_columns(trigger=flights["trigger"]).write_parquet(out)


def training_sample(store, last_month, columns, size=SAMPLE):
    """An even random sample of flights from FIRST_TRAIN through `last_month`."""
    months = month_range(FIRST_TRAIN, last_month)
    rng = np.random.default_rng(SEED)
    counts = [pl.scan_parquet(store.path("features", m)).select(pl.len()).collect().item() for m in months]
    keep = min(1.0, size / sum(counts))
    xs, ys = [], []
    for m, n in zip(months, counts, strict=True):
        t = pl.read_parquet(store.path("features", m), columns=[*columns, "trigger"])
        t = t.filter(pl.Series(rng.random(n) < keep))
        xs.append(t.select(columns).to_numpy())
        ys.append(t["trigger"].to_numpy())
    return np.concatenate(xs), np.concatenate(ys)


def fit(x, y, **params):
    from sklearn.ensemble import HistGradientBoostingClassifier

    settings = dict(
        learning_rate=0.06, max_iter=200, max_leaf_nodes=31, min_samples_leaf=500,
        l2_regularization=10.0, early_stopping=False, random_state=SEED,
    )  # fmt: skip
    return HistGradientBoostingClassifier(**(settings | params)).fit(x, y)


def baselines(x):
    """Simple forecasts from the same inputs, each a rate relative to the history."""
    return {
        "season": x["season"].to_numpy(),
        "route": x["past_route"].to_numpy(),
        "yesterday": x["day_all"].to_numpy(),
        "yesterday_airline_airport": x["day_carrier_origin"].to_numpy(),
    }


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str) + "\n")


def today():
    return dt.date.today().isoformat()
