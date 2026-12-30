"""Turn a probability per flight into passengers and fare dollars at stake."""

import csv
import io
import zipfile

import polars as pl

DEFAULT_LOAD = 100.0  # passengers, used only when T-100 has no row for the route


def read_t100(path):
    """Passengers per departure by month, carrier and route (scheduled passenger service)."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(next(n for n in z.namelist() if n.endswith(".csv")))
    return (
        pl.read_csv(io.BytesIO(raw))
        .filter((pl.col("CLASS") == "F") & (pl.col("DEPARTURES_PERFORMED") > 0))
        .select(
            month=pl.format(
                "{}-{}", "YEAR", pl.col("MONTH").cast(pl.String).str.zfill(2)
            ),
            carrier="UNIQUE_CARRIER", origin="ORIGIN", dest="DEST",
            departures="DEPARTURES_PERFORMED", passengers="PASSENGERS",
        )
        .group_by("month", "carrier", "origin", "dest")
        .agg(pl.col("departures", "passengers").sum())
        .filter(pl.col("passengers") > 0)
    )  # fmt: skip


def loads(t100, months, least=0):
    """Average passengers per departure over `months`: by carrier-route and by route.
    Groups with fewer than `least` departures are dropped."""
    part = t100.filter(pl.col("month").is_in(months))

    def mean(keys, name):
        t = part.group_by(keys).agg(pl.col("passengers", "departures").sum())
        t = t.filter(pl.col("departures") >= least)
        return t.select(*keys, (pl.col("passengers") / pl.col("departures")).alias(name))

    return mean(["carrier", "origin", "dest"], "load_cr"), mean(["origin", "dest"], "load_r")


def fares(table1a, table6, quarter):
    """Average one-way fare for a quarter ("2025Q3"), by airport pair and by city pair.

    DOT lists each pair once with both directions pooled, so each row is mirrored.
    """
    year, q = int(quarter[:4]), int(quarter[-1])

    def pick(path, a, b, name, kind):
        t = pl.read_csv(path).filter((pl.col("year") == year) & (pl.col("quarter") == q))
        one = t.select(pl.col(a).cast(kind).alias("a"), pl.col(b).cast(kind).alias("b"),
                       pl.col("fare").cast(pl.Float64).alias(name))  # fmt: skip
        both = pl.concat([one, one.select(pl.col("b").alias("a"), pl.col("a").alias("b"), name)])
        return both.unique(["a", "b"], keep="first", maintain_order=True)

    airport = pick(table1a, "airport_1", "airport_2", "fare_airport", pl.String)
    city = pick(table6, "citymarketid_1", "citymarketid_2", "fare_city", pl.Int32)
    if not len(city):
        raise ValueError(f"no fares for {quarter}")
    return (
        airport.rename({"a": "origin", "b": "dest"}),
        city.rename({"a": "origin_market", "b": "dest_market"}),
    )


def pair_table(flights, fare_tables):
    """Distance, fare and fare source for every route flown.

    Pairs that DOT does not list get the median fare of their 250-mile distance band.
    DOT lists only the contiguous states, so the longest routes, such as Hawaii from
    the East Coast, have no band and get the national median, which is too low.
    """
    airport, city = fare_tables
    pairs = (
        flights.group_by("origin", "dest")
        .agg(pl.col("distance", "origin_market", "dest_market").first())
        .join(airport, on=["origin", "dest"], how="left")
        .join(city, on=["origin_market", "dest_market"], how="left")
        .with_columns(band=(pl.col("distance") // 250).cast(pl.Int32))
    )
    pairs = pairs.with_columns(
        fare_band=pl.col("fare_city").median().over("band"),
        fare_all=pl.col("fare_city").median(),
    )
    return pairs.select(
        "origin", "dest", "distance",
        fare=pl.coalesce("fare_airport", "fare_city", "fare_band", "fare_all"),
        fare_source=pl.when(pl.col("fare_airport").is_not_null()).then(pl.lit("airport pair"))
        .when(pl.col("fare_city").is_not_null()).then(pl.lit("city pair"))
        .when(pl.col("fare_band").is_not_null()).then(pl.lit("distance band"))
        .otherwise(pl.lit("national median")),
    ).sort("origin", "dest")  # fmt: skip


def attach_value(flights, load_tables, pairs):
    """Add `passengers`, `fare` and `fare_source` columns, keeping row order."""
    by_carrier, by_route = load_tables
    fallback = pairs["fare"].median()
    return (
        flights.join(by_carrier, on=["carrier", "origin", "dest"], how="left", maintain_order="left")
        .join(by_route, on=["origin", "dest"], how="left", maintain_order="left")
        .join(
            pairs.select("origin", "dest", "fare", "fare_source"),
            on=["origin", "dest"], how="left", maintain_order="left",
        )
        .with_columns(
            passengers=pl.coalesce("load_cr", "load_r", pl.lit(DEFAULT_LOAD)),
            fare=pl.col("fare").fill_null(fallback),
            fare_source=pl.col("fare_source").fill_null("national median"),
        )
        .drop("load_cr", "load_r")
    )  # fmt: skip


def route_day(scored):
    """Expected triggers, passengers and fare dollars per route and day, largest first."""
    value = pl.col("p") * pl.col("passengers")
    return (
        scored.group_by("date", "origin", "dest")
        .agg(
            flights=pl.len(),
            worst_flight=pl.col("p").max(),
            triggers=pl.col("p").sum(),
            passengers=value.sum(),
            dollars=(value * pl.col("fare")).sum(),
        )
        .sort("dollars", "origin", "dest", descending=[True, False, False])
    )


def write_csv(frame, handle):
    writer = csv.writer(handle)
    writer.writerow(frame.columns)
    writer.writerows(frame.iter_rows())
