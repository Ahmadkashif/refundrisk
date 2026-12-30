import io
import zipfile

import polars as pl
import pytest
from helpers import flight, frame

from refundrisk import exposure


@pytest.fixture
def pairs():
    return pl.DataFrame({
        "origin": ["AAA"], "dest": ["BBB"], "distance": [500.0],
        "fare": [200.0], "fare_source": ["city pair"],
    })  # fmt: skip


@pytest.fixture
def load_tables():
    t100 = pl.DataFrame({
        "month": ["2025-03"] * 2 + ["2026-03"], "carrier": ["AA", "DL", "AA"],
        "origin": ["AAA"] * 3, "dest": ["BBB"] * 3,
        "departures": [10.0, 30.0, 1.0], "passengers": [1000.0, 1800.0, 999.0],
    })  # fmt: skip
    return exposure.loads(t100, ["2025-03"])


def test_passengers_use_the_airline_then_the_route_then_a_default(load_tables, pairs):
    f = frame([flight(), flight(carrier="ZZ"), flight(origin="QQQ")])
    out = exposure.attach_value(f, load_tables, pairs)
    assert out["passengers"].to_list() == [100, 70, exposure.DEFAULT_LOAD]
    assert out["fare_source"].to_list() == ["city pair", "city pair", "national median"]


def test_route_day_total_equals_the_sum_over_flights(load_tables, pairs):
    f = frame([flight(dep=d) for d in (400, 600, 800)] + [flight(origin="QQQ")])
    scored = exposure.attach_value(f.with_columns(p=pl.Series([0.1, 0.2, 0.3, 0.5])), load_tables, pairs)
    table = exposure.route_day(scored)
    row = table.filter(pl.col("origin") == "AAA").row(0, named=True)
    assert row["dollars"] == pytest.approx((0.1 + 0.2 + 0.3) * 100 * 200)
    assert row["worst_flight"] == 0.3
    by_flight = (scored["p"] * scored["passengers"] * scored["fare"]).sum()
    assert table["dollars"].sum() == pytest.approx(by_flight)


def test_cargo_and_empty_rows_do_not_dilute_passengers(tmp_path):
    text = (
        "DEPARTURES_SCHEDULED,DEPARTURES_PERFORMED,SEATS,PASSENGERS,UNIQUE_CARRIER,ORIGIN,DEST,YEAR,MONTH,CLASS\n"
        "10,10,1500,1000,AA,AAA,BBB,2025,3,F\n"
        "0,50,0,0,AA,AAA,BBB,2025,3,G\n"
        "0,0,0,0,AA,AAA,CCC,2025,3,F\n"
    )
    path = tmp_path / "t.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("t.csv", text)
    t = exposure.read_t100(path)
    assert t.select("month", "departures", "passengers").rows() == [("2025-03", 10, 1000)]


def test_fare_lookup_works_in_both_directions(tmp_path):
    (tmp_path / "a.csv").write_text(
        "year,quarter,airport_1,airport_2,nsmiles,passengers,fare\n2025,2,AAA,BBB,500,9,150\n2025,1,AAA,BBB,500,9,999\n"
    )
    (tmp_path / "c.csv").write_text(
        "year,quarter,citymarketid_1,citymarketid_2,nsmiles,passengers,fare\n2025,2,1,2,500,9,180\n2025,2,3,4,510,9,300\n"
    )
    tables = exposure.fares(tmp_path / "a.csv", tmp_path / "c.csv", "2025Q2")
    f = frame([flight(origin="BBB", dest="AAA"), flight(origin="CCC", dest="DDD"),
               flight(origin="EEE", dest="FFF"), flight(origin="GGG", dest="HHH")])  # fmt: skip
    f = f.with_columns(
        origin_market=pl.Series([2, 4, 8, 9], dtype=pl.Int32),
        dest_market=pl.Series([1, 3, 9, 8], dtype=pl.Int32),
        distance=pl.Series([500.0, 510.0, 520.0, 4500.0]),
    )
    got = {r["origin"]: (r["fare"], r["fare_source"]) for r in exposure.pair_table(f, tables).to_dicts()}
    assert got["BBB"] == (150, "airport pair")
    assert got["CCC"] == (300, "city pair")
    assert got["EEE"] == (240, "distance band")
    assert got["GGG"] == (240, "national median")
    with pytest.raises(ValueError, match="no fares"):
        exposure.fares(tmp_path / "a.csv", tmp_path / "c.csv", "2031Q1")


def test_csv_output_is_plain_csv():
    handle = io.StringIO()
    exposure.write_csv(pl.DataFrame({"a": [1], "b": ["x,y"]}), handle)
    assert handle.getvalue().splitlines() == ["a,b", '1,"x,y"']
