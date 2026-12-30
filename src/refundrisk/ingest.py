"""Turn the raw monthly BTS zips into small parquet files (needs the `train` extra)."""

import io
import zipfile
from pathlib import Path

import polars as pl

from .rule import DOMESTIC_DELAY_MINUTES

COLUMNS = {
    "FlightDate": pl.String,
    "Reporting_Airline": pl.String,
    "Flight_Number_Reporting_Airline": pl.String,
    "Origin": pl.String,
    "Dest": pl.String,
    "OriginCityMarketID": pl.Int32,
    "DestCityMarketID": pl.Int32,
    "CRSDepTime": pl.String,
    "CRSArrTime": pl.String,
    "CRSElapsedTime": pl.Float32,
    "Distance": pl.Float32,
    "ArrDelay": pl.Float32,
    "Cancelled": pl.Float32,
    "Diverted": pl.Float32,
    "DivReachedDest": pl.Float32,
    "DivArrDelay": pl.Float32,
}


def minutes(col):
    """hhmm text to minutes after midnight; 2400 becomes 0."""
    n = pl.col(col).cast(pl.Int32)
    return ((n // 100 * 60 + n % 100) % 1440).cast(pl.Int16)


def trigger_expr():
    """The same rule as `rule.is_trigger`, as a column expression."""
    cancelled = pl.col("Cancelled") == 1
    lost = (pl.col("Diverted") == 1) & (pl.col("DivReachedDest").fill_null(0) != 1)
    delay = pl.coalesce("ArrDelay", "DivArrDelay")
    return (
        pl.when(cancelled | lost).then(True).otherwise(delay >= DOMESTIC_DELAY_MINUTES)
    )


def tidy(raw):
    return raw.select(
        date=pl.col("FlightDate").str.to_date(),
        carrier="Reporting_Airline",
        flight="Flight_Number_Reporting_Airline",
        origin="Origin",
        dest="Dest",
        origin_market="OriginCityMarketID",
        dest_market="DestCityMarketID",
        dep=minutes("CRSDepTime"),
        arr=minutes("CRSArrTime"),
        block="CRSElapsedTime",
        distance="Distance",
        cancelled=pl.col("Cancelled") == 1,
        trigger=trigger_expr(),
    )


def ingest_month(zip_path: Path, out_path: Path):
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        with z.open(name) as f:
            raw = pl.read_csv(
                io.BufferedReader(f), columns=list(COLUMNS), schema_overrides=COLUMNS
            )
    flights = tidy(raw)
    unknown = flights["trigger"].null_count()
    flights = flights.filter(pl.col("trigger").is_not_null() & pl.col("block").is_not_null())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flights.write_parquet(out_path)
    return len(raw), int(flights["trigger"].sum()), unknown
