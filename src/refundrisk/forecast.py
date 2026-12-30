"""Forecast a schedule with the models and reference tables shipped in the package."""

import csv
import datetime as dt
import json
from importlib.resources import files
from pathlib import Path

import polars as pl

from . import exposure, features, trees

DATA = Path(str(files("refundrisk") / "data"))
SCHEDULE = ["date", "carrier", "origin", "dest", "dep", "arr", "block"]
OUTCOME = ["cancelled", "arrival_delay"]


class InputError(ValueError):
    """The user's file cannot be used; the message says why."""


class Forecaster:
    def __init__(self, folder=DATA):
        folder = Path(folder)
        self.history = pl.read_parquet(folder / "history.parquet")
        self.loads = (
            pl.read_parquet(folder / "loads_carrier.parquet"),
            pl.read_parquet(folder / "loads_route.parquet"),
        )
        self.pairs = pl.read_parquet(folder / "pairs.parquet")
        self.meta = json.loads((folder / "meta.json").read_text())
        self.season = {int(k): v for k, v in self.meta["season"].items()}
        self.models = {
            "month-ahead": trees.load(folder / "month_ahead.npz"),
            "day-ahead": trees.load(folder / "day_ahead.npz"),
        }

    def score(self, flights, yesterday=None):
        """Add p, passengers and fare to each flight. `yesterday` switches on day-ahead."""
        flights = flights.drop("distance", strict=False).join(
            self.pairs.select("origin", "dest", "distance"),
            on=["origin", "dest"], how="left", maintain_order="left",
        )  # fmt: skip
        settled = None if yesterday is None else features.settled_counts(yesterday)
        x = features.build(flights, self.history, self.season, settled)
        model = self.models["month-ahead" if settled is None else "day-ahead"]
        p = trees.predict(model, x.select(model["features"]).to_numpy())
        return exposure.attach_value(flights.with_columns(p=pl.Series(p)), self.loads, self.pairs)


def _clock(text, line, name):
    try:
        h, m = text.strip().split(":")
        value = int(h) * 60 + int(m)
        if 0 <= int(m) < 60 and 0 <= value <= 1440:
            return value % 1440
    except ValueError:
        pass
    raise InputError(f"line {line}: {name} must look like 07:45, got {text!r}")


def read_flights(path, outcomes=False):
    """Read a schedule CSV, or the day before's results when `outcomes` is true."""
    from .rule import is_trigger

    want = SCHEDULE + (OUTCOME if outcomes else [])
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            head = next(csv.reader(f), [])
        missing = [c for c in want if c not in head]
        if missing:
            raise InputError(f"{path} is missing columns: {', '.join(missing)}")
        raw = pl.read_csv(path, infer_schema=False)
    except (OSError, UnicodeDecodeError, pl.exceptions.PolarsError) as e:
        raise InputError(f"cannot read {path}: {str(e).splitlines()[0]}") from None
    if not len(raw):
        raise InputError(f"{path} has no flights")
    rows = []
    for line, r in enumerate(raw.iter_rows(named=True), 2):
        r = {k: (v or "").strip() for k, v in r.items()}
        try:
            row = {"date": dt.date.fromisoformat(r["date"])}
        except ValueError:
            raise InputError(f"line {line}: date must look like 2026-12-31, got {r['date']!r}") from None
        for c in ("carrier", "origin", "dest"):
            if not r[c]:
                raise InputError(f"line {line}: {c} is empty")
            row[c] = r[c].upper()
        row["dep"], row["arr"] = _clock(r["dep"], line, "dep"), _clock(r["arr"], line, "arr")
        try:
            row["block"] = float(r["block"])
            if outcomes:
                if r["cancelled"] not in ("0", "1"):
                    raise InputError(f"line {line}: cancelled must be 0 or 1")
                delay = float(r["arrival_delay"]) if r["arrival_delay"] else None
                row["trigger"] = is_trigger(r["cancelled"] == "1", delay)
        except InputError:
            raise
        except ValueError as e:
            raise InputError(f"line {line}: {e}") from None
        rows.append(row)
    schema = {"date": pl.Date, "carrier": pl.String, "origin": pl.String, "dest": pl.String,
              "dep": pl.Int16, "arr": pl.Int16, "block": pl.Float32}  # fmt: skip
    return pl.DataFrame(rows, schema=schema | ({"trigger": pl.Boolean} if outcomes else {}))
