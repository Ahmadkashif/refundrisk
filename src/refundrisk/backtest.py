"""Rolling backtest: refit for each test month on data published by then."""

import json
import time

import numpy as np
import polars as pl

from . import exposure, metrics, trees
from . import features as ft
from .months import PUBLICATION_LAG, month_range, shift
from .pipeline import TEST, Store, baselines, fit, save_json, today, training_sample

SETS = {"month-ahead": ft.MONTH_AHEAD, "day-ahead": ft.DAY_AHEAD}


def month_model(store, month, name, **params):
    cols = SETS[name]
    x, y = training_sample(store, shift(month, -PUBLICATION_LAG), cols)
    info = {"forecast": name, "for_month": month, "trained_through": shift(month, -PUBLICATION_LAG),
            "rows": len(y)}  # fmt: skip
    return trees.pack(fit(x, y, **params), cols, info)


def predict_month(store, month, params):
    """Fit both models for `month`, score it, and store the predictions."""
    out = store.path("scored", month)
    if out.exists():
        return
    x = pl.read_parquet(store.path("features", month))
    history = store.history(month).filter(pl.col("kind") == "all")
    base = history["events"].item() / history["n"].item()
    cols = {"trigger": x["trigger"]}
    for name in SETS:
        start = time.time()
        packed = month_model(store, month, name, **params[name])
        if month == TEST[1]:
            np.savez_compressed(store.root / f"{name.replace('-', '_')}.npz", **packed)
        model = packed | {"features": SETS[name]}
        cols[name] = pl.Series(trees.predict(model, x.select(SETS[name]).to_numpy()), dtype=pl.Float32)
        print(month, name, f"{time.time() - start:.0f}s", flush=True)
    for name, ratio in baselines(x).items():
        cols[f"base_{name}"] = pl.Series(np.minimum(base * np.exp(ratio), 1), dtype=pl.Float32)
    pl.DataFrame(cols).write_parquet(out)


def load_scored(store, months):
    keep = ["date", "carrier", "origin", "dest", "distance", "cancelled"]
    return pl.concat(
        pl.concat([store.flights(m).select(keep), pl.read_parquet(store.path("scored", m))], how="horizontal")
        for m in months
    )


def score_table(t):
    y = t["trigger"].to_numpy().astype(float)
    days = t["date"].to_numpy()
    names = [c for c in t.columns if c in SETS or c.startswith("base_")]
    loss = {n: (t[n].to_numpy() - y) ** 2 for n in names}
    ref = min((n for n in names if n.startswith("base_")), key=lambda n: loss[n].mean())
    rows = {}
    for n in names:
        p = t[n].to_numpy()
        lo, hi, _ = metrics.week_bootstrap(loss[n], loss["base_season"], days)
        rows[n] = {
            "brier": metrics.brier(p, y), "gain_vs_season": 1 - loss[n].mean() / loss["base_season"].mean(),
            "gain_95": [lo, hi], "recall_top5pct": metrics.recall_at(p, y, 0.05),
            "mean_forecast": float(p.mean()),
        }  # fmt: skip
    lo, hi, weeks = metrics.week_bootstrap(loss["day-ahead"], loss[ref], days)
    return {
        "flights": len(y), "events": int(y.sum()), "rate": y.mean(), "weeks": weeks, "models": rows,
        "best_baseline": ref,
        "day_ahead_vs_best_baseline": [1 - loss["day-ahead"].mean() / loss[ref].mean(), lo, hi],
        "calibration": {n: metrics.calibration(t[n].to_numpy(), y) for n in SETS},
    }  # fmt: skip


def exposure_table(store, scored, months, quarter="2025Q2"):
    """Forecast against realised dollars per route-week, both at the same published fares."""
    raw = store.root / "raw"
    t100 = pl.concat([exposure.read_t100(raw / f"t100_{y}.zip") for y in (2025, 2026)])
    fare = exposure.fares(raw / "fares_table1a.csv", raw / "fares_table6.csv", quarter)
    parts = []
    for m in months:
        t = scored.filter(pl.col("date").dt.strftime("%Y-%m") == m)
        pairs = exposure.pair_table(store.flights(m), fare)
        expected = exposure.attach_value(t, exposure.loads(t100, [shift(m, -12)]), pairs)
        actual = exposure.attach_value(t, exposure.loads(t100, [m]), pairs)
        parts.append(expected.with_columns(real_passengers=actual["passengers"]))
    t = pl.concat(parts)
    value = pl.col("passengers") * pl.col("fare")
    real = pl.col("trigger").cast(pl.Float64) * pl.col("real_passengers") * pl.col("fare")
    names = [*SETS, "base_season", "base_route", "base_yesterday_airline_airport"]
    week = t.group_by("origin", "dest", pl.col("date").dt.truncate("1w")).agg(
        real=real.sum(), **{n: (pl.col(n) * value).sum() for n in names}
    )
    days = t.group_by("date").agg(
        real=real.sum(), events=pl.col("trigger").sum(), flights=pl.len(),
        **{n: (pl.col(n) * value).sum() for n in names},
        **{f"events_{n}": pl.col(n).sum() for n in names},
    ).sort("date")  # fmt: skip
    summary = {
        "months": [months[0], months[-1]], "fare_quarter": quarter, "route_weeks": len(week),
        "real_dollars": week["real"].sum(),
        "fare_source_share": {
            r[0]: r[1] / len(t) for r in t["fare_source"].value_counts().iter_rows()
        },
        "models": {
            n: {
                "total_dollars": week[n].sum(),
                "route_week_mae": (week[n] - week["real"]).abs().mean(),
                "network_day_mae": (days[n] - days["real"]).abs().mean(),
            }
            for n in names
        },
    }  # fmt: skip
    return summary, days


def report(root="data", out="results/backtest.json"):
    store = Store(root)
    months = month_range(*TEST)
    scored = load_scored(store, months)
    valued = [m for m in months if m <= "2026-09"]  # T-100 passengers end in September
    money, days = exposure_table(store, scored, valued)
    monthly = []
    for m in months:
        t = scored.filter(pl.col("date").dt.strftime("%Y-%m") == m)
        y = t["trigger"].to_numpy().astype(float)
        monthly.append({"month": m, "flights": len(y), "rate": y.mean()} | {
            n: metrics.brier(t[n].to_numpy(), y) for n in [*SETS, "base_season", "base_yesterday_airline_airport"]
        })  # fmt: skip
    result = {"run_date": today(), "test_months": months, "all": score_table(scored),
              "monthly": monthly, "exposure": money, "days": len(days)}  # fmt: skip
    save_json(out, json.loads(json.dumps(result, default=float)))
    days.write_parquet(store.root / "days.parquet")
    return result


