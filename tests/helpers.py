"""Small hand-made flights. All of this is synthetic and used only in tests."""

import datetime as dt

import polars as pl

DAY = dt.date(2026, 3, 10)


def flight(date=DAY, carrier="AA", origin="AAA", dest="BBB", dep=600, arr=720, trigger=False):
    return {
        "date": date, "carrier": carrier, "origin": origin, "dest": dest,
        "dep": dep, "arr": arr, "block": 120.0, "distance": 500.0, "trigger": trigger,
    }  # fmt: skip


def frame(rows):
    return pl.DataFrame(
        rows, schema_overrides={"dep": pl.Int16, "arr": pl.Int16, "trigger": pl.Boolean}
    )


def history_flights():
    """AAA is a bad airport (20% triggers), CCC a good one (1%)."""
    rows = [flight(origin="AAA", trigger=i % 5 == 0) for i in range(1000)]
    rows += [flight(origin="CCC", carrier="DL", trigger=i % 100 == 0) for i in range(1000)]
    return frame(rows)
