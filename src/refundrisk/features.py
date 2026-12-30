"""One feature builder, used for training, for the backtest and for live forecasts.

Every rate is written as a log ratio to a long-run national rate, so the model
learns "this airport is twice as bad as usual" rather than one year's level.
"""

import datetime as dt

import polars as pl

LONG_K = 300  # flights of national-average evidence added to each long-run rate
DAY_K = 20  # the same for one-day rates, which rest on far fewer flights
CUTOFF_MINUTES = 18 * 60  # yesterday's flights due before 18:00 are settled by 21:00

# Rate columns carry a prefix so they never overwrite the key columns.
KEYS = {
    "past_route": ["origin", "dest"],
    "past_carrier": ["carrier"],
    "past_carrier_origin": ["carrier", "origin"],
    "past_origin_hour": ["origin", "hour"],
    "past_dest_hour": ["dest", "arr_hour"],
    "past_hour": ["hour"],
}
DAY_KEYS = {
    "day_carrier": ["carrier"],
    "day_origin": ["origin"],
    "day_dest": ["dest"],
    "day_carrier_origin": ["carrier", "origin"],
}
MONTH_AHEAD = [
    "month", "weekday", "dep", "arr", "block", "distance", "holiday_gap",
    "season", *KEYS, "route_flights",
]  # fmt: skip
DAY_AHEAD = [*MONTH_AHEAD, "day_all", *DAY_KEYS]


def _nth_weekday(year, month, weekday, n):
    first = dt.date(year, month, 1)
    return first + dt.timedelta((weekday - first.weekday()) % 7 + 7 * (n - 1))


def holidays(year):
    """The travel peaks that move demand: fixed and floating US holidays."""
    last_may = max(
        d for n in (4, 5) if (d := _nth_weekday(year, 5, 0, n)).month == 5
    )
    return [
        dt.date(year, 1, 1), last_may, dt.date(year, 7, 4),
        _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 11, 3, 4), dt.date(year, 12, 25),
    ]  # fmt: skip


def holiday_gap(day):
    """Signed days from the nearest holiday, clipped to a week either side."""
    gaps = [(day - h).days for y in (day.year - 1, day.year, day.year + 1) for h in holidays(y)]
    return max(-7, min(7, min(gaps, key=abs)))


def with_hours(flights):
    return flights.with_columns(hour=pl.col("dep") // 60, arr_hour=pl.col("arr") // 60)


def _key(columns):
    return pl.concat_str([pl.col(c).cast(pl.String) for c in columns], separator="|")


def count_rates(flights, keys=KEYS):
    """Flights and trigger events for each key: a long table (kind, key, n, events)."""
    f = with_hours(flights)
    total = f.select(
        kind=pl.lit("all"), key=pl.lit("all"),
        n=pl.len().cast(pl.Int64), events=pl.col("trigger").sum().cast(pl.Int64),
    )  # fmt: skip
    parts = [
        f.group_by(_key(cols).alias("key"))
        .agg(n=pl.len().cast(pl.Int64), events=pl.col("trigger").sum().cast(pl.Int64))
        .select(pl.lit(kind).alias("kind"), "key", "n", "events")
        for kind, cols in keys.items()
    ]
    return pl.concat([total, *parts])


def add_rates(tables):
    return pl.concat(tables).group_by("kind", "key").agg(pl.col("n", "events").sum())


def _base(rates):
    row = rates.filter(pl.col("kind") == "all")
    n, events = (row["n"].sum(), row["events"].sum()) if len(row) else (0, 0)
    return n, events


def _attach(f, rates, kind, cols, prior, k, base):
    table = rates.filter(pl.col("kind") == kind).select(
        pl.col("key").alias("_k"), pl.col("n").alias("_n"), pl.col("events").alias("_e")
    )
    n, e = pl.col("_n").fill_null(0), pl.col("_e").fill_null(0)
    return (
        f.with_columns(_k=_key(cols))
        .join(table, on="_k", how="left", maintain_order="left")
        .with_columns((((e + k * prior) / (n + k)) / base).log().cast(pl.Float32).alias(kind))
        .with_columns(n.log1p().cast(pl.Float32).alias("route_flights") if kind == "past_route" else [])
        .drop("_k", "_n", "_e")
    )


def build(flights, history, season, settled=None):
    """Feature table for `flights`, in the same row order.

    history  long-run counts from `count_rates`, ending before the forecast is made
    season   {month: national trigger rate in that calendar month of earlier years}
    settled  {date: counts for that date's flights due before 18:00}, for day-ahead
    """
    n, events = _base(history)
    if not events:
        raise ValueError("the history has no trigger events, so no rate can be formed")
    base = events / n
    days = flights["date"].unique().to_list()
    f = with_hours(flights).with_columns(
        month=pl.col("date").dt.month(),
        weekday=pl.col("date").dt.weekday(),
        holiday_gap=pl.col("date").replace_strict(
            {d: holiday_gap(d) for d in days}, return_dtype=pl.Int8
        ),
        season=(
            pl.col("date").dt.month().replace_strict(season, default=base, return_dtype=pl.Float64)
            / base
        ).log(),
    )
    for kind, cols in KEYS.items():
        f = _attach(f, history, kind, cols, base, LONG_K, base)
    if settled is None:
        return f.select(pl.col(MONTH_AHEAD).cast(pl.Float32))
    out = []
    f = f.with_row_index("_row")
    for day in days:
        part = f.filter(pl.col("date") == day)
        rates = settled.get(day - dt.timedelta(days=1))
        if rates is None:
            raise ValueError(f"no settled flights for the day before {day}")
        dn, de = _base(rates)
        level = (de + LONG_K * base) / (dn + LONG_K)
        part = part.with_columns(day_all=pl.lit(level / base).log())
        for kind, cols in DAY_KEYS.items():
            part = _attach(part, rates, kind, cols, level, DAY_K, base)
        out.append(part)
    return pl.concat(out).sort("_row").select(pl.col(DAY_AHEAD).cast(pl.Float32))


def settled_counts(flights):
    """Per-date counts of the flights whose outcome is known by 21:00 that day."""
    done = flights.filter((pl.col("arr") < CUTOFF_MINUTES) & (pl.col("arr") > pl.col("dep")))
    return {
        day: count_rates(part, DAY_KEYS)
        for (day,), part in done.partition_by("date", as_dict=True).items()
    }
