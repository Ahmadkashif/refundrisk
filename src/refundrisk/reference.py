"""Build the averages and models that ship inside the package. No single flight is in them."""

import json
import shutil
from pathlib import Path

import polars as pl

from . import exposure
from .months import PUBLICATION_LAG, history_months, shift
from .pipeline import TEST, Store, today

MIN_FLIGHTS = 100  # a year's rate from fewer flights is dropped and the national rate is used
MIN_DEPARTURES = 30  # the same for average passengers, which then fall back to the route or to 100


def steady(history, least=MIN_FLIGHTS):
    """Only the groups with enough flights to give a steady rate."""
    return history.filter((pl.col("n") >= least) | (pl.col("kind") == "all"))


def day_totals(days):
    """[date, flights, bad flights, expected the evening before, expected from the usual rate]."""
    return [
        [r["date"].isoformat(), r["flights"], r["events"], round(r["events_day-ahead"], 1), round(r["events_base_season"], 1)]
        for r in days.sort("date").iter_rows(named=True)
    ]


def build(root="data", out="src/refundrisk/data", month=TEST[1], quarter="2025Q2", results="results/backtest.json"):
    store, out = Store(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    history = steady(store.history(month)).sort("kind", "key")
    history.with_columns(pl.col("n", "events").cast(pl.Int32)).write_parquet(
        out / "history.parquet", compression="zstd", compression_level=19
    )
    raw = store.root / "raw"
    t100 = pl.concat([exposure.read_t100(raw / f"t100_{y}.zip") for y in (2025, 2026)])
    a, b = exposure.loads(t100, [shift(month, -12)], MIN_DEPARTURES)
    a.sort("carrier", "origin", "dest").write_parquet(out / "loads_carrier.parquet")
    b.sort("origin", "dest").write_parquet(out / "loads_route.parquet")
    fare = exposure.fares(raw / "fares_table1a.csv", raw / "fares_table6.csv", quarter)
    seen = pl.concat([store.flights(m) for m in history_months(month)[-3:]])
    exposure.pair_table(seen, fare).write_parquet(out / "pairs.parquet")
    for name in ("month_ahead", "day_ahead"):
        shutil.copy(store.root / f"{name}.npz", out / f"{name}.npz")
    shutil.copy(results, out / "backtest.json")
    days = day_totals(pl.read_parquet(store.root / "days.parquet"))
    (out / "days.json").write_text(json.dumps(days, separators=(",", ":")) + "\n")
    meta = {"built": today(), "for_month": month, "history": history_months(month),
            "trained_through": shift(month, -PUBLICATION_LAG), "season": store.season(month),
            "passengers_month": shift(month, -12), "fare_quarter": quarter,
            "min_flights": MIN_FLIGHTS, "min_departures": MIN_DEPARTURES}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
