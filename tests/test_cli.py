import csv
import io
import json
import re

import polars as pl
import pytest

from refundrisk import demo
from refundrisk.cli import main
from refundrisk.forecast import DATA, Forecaster, read_flights
from refundrisk.reference import MIN_FLIGHTS, steady

HEAD = "date,carrier,origin,dest,dep,arr,block"
ROW = "2026-10-12,AA,DFW,ORD,07:00,09:25,145"
CALM = [f"2026-10-11,AA,DFW,ORD,{h:02d}:00,{h + 2:02d}:25,145,0,-5" for h in range(6, 15)]
STORM = [line.replace(",0,-5", ",1,") for line in CALM]


def write(path, head, rows):
    path.write_text("\n".join([head, *rows]) + "\n")
    return str(path)


def rows(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_forecast_writes_route_day_rows(tmp_path, capsys):
    plan = write(tmp_path / "s.csv", HEAD, [ROW, ROW.replace("07:00", "18:00").replace("09:25", "20:25")])
    assert main(["forecast", plan]) == 0
    (row,) = rows(capsys.readouterr().out)
    assert (row["origin"], row["dest"], row["flights"]) == ("DFW", "ORD", "2")
    assert 0 < float(row["triggers"]) < 1
    assert main(["forecast", plan, "--flights"]) == 0
    flights = rows(capsys.readouterr().out)
    total = sum(float(f["p"]) * float(f["passengers"]) * float(f["fare"]) for f in flights)
    assert total == pytest.approx(float(row["dollars"]))


def test_a_bad_yesterday_raises_the_forecast(tmp_path, capsys):
    plan = write(tmp_path / "s.csv", HEAD, [ROW])
    head = HEAD + ",cancelled,arrival_delay"
    got = []
    for name, day in (("calm", CALM), ("storm", STORM)):
        main(["forecast", plan, "--yesterday", write(tmp_path / name, head, day)])
        got.append(float(rows(capsys.readouterr().out)[0]["triggers"]))
    assert got[1] > 2 * got[0]


@pytest.mark.parametrize(
    "head, row, message",
    [
        (HEAD.replace(",block", ""), ROW, "missing columns: block"),
        (HEAD, ROW.replace("07:00", "7am"), "line 2: dep must look like"),
        (HEAD, ROW.replace("09:25", "24:30"), "line 2: arr must look like"),
        (HEAD, ROW.replace("2026-10-12", "10/12/2026"), "line 2: date must look like"),
        (HEAD, ROW.replace("DFW", ""), "line 2: origin is empty"),
        (HEAD, None, "no flights"),
    ],
)
def test_bad_input_is_explained(tmp_path, capsys, head, row, message):
    path = write(tmp_path / "s.csv", head, [row] if row else [])
    assert main(["forecast", path]) == 2
    assert message in capsys.readouterr().err


def test_a_gap_in_yesterdays_results_is_refused(tmp_path, capsys):
    plan = write(tmp_path / "s.csv", HEAD, [ROW])
    head = HEAD + ",cancelled,arrival_delay"
    old = write(tmp_path / "old", head, [r.replace("10-11", "10-09") for r in CALM])
    assert main(["forecast", plan, "--yesterday", old]) == 2
    assert "day before 2026-10-12" in capsys.readouterr().err
    unknown = write(tmp_path / "u", head, [CALM[0].replace(",0,-5", ",0,")])
    assert main(["forecast", plan, "--yesterday", unknown]) == 2
    assert "needs an arrival delay" in capsys.readouterr().err


def test_missing_file_is_explained(capsys):
    assert main(["forecast", "nowhere.csv"]) == 2
    assert "nowhere.csv" in capsys.readouterr().err


def test_shipped_models_never_saw_the_month_they_forecast():
    f = Forecaster()
    for model in f.models.values():
        assert model["info"]["trained_through"] < f.meta["for_month"]
    assert f.meta["history"][-1] < f.meta["for_month"]


def test_shipped_tables_hold_averages_over_enough_flights():
    names = {p.name for p in DATA.iterdir()}
    assert names == {"history.parquet", "loads_carrier.parquet", "loads_route.parquet", "pairs.parquet", "meta.json",
                     "month_ahead.npz", "day_ahead.npz", "backtest.json", "days.json", "page.html"}  # fmt: skip
    for p in DATA.glob("*.parquet"):
        assert not {"date", "dep", "trigger", "tail", "flight"} & set(pl.read_parquet(p).columns)
    history = pl.read_parquet(DATA / "history.parquet")
    assert history["n"].min() >= MIN_FLIGHTS
    assert sum(p.stat().st_size for p in DATA.iterdir()) < 4_000_000


def test_small_groups_are_dropped():
    t = pl.DataFrame({"kind": ["all", "past_route", "past_route"], "key": ["all", "A|B", "A|C"], "n": [50, 99, 100], "events": [1, 1, 1]})
    assert steady(t)["key"].to_list() == ["all", "A|C"]


def test_demo_page_is_self_contained_and_labelled(tmp_path):
    out = tmp_path / "index.html"
    text = demo.run(out)
    page = out.read_text()
    assert not re.search(r"""(src|href)=|https?://|@import|url\(""", page)
    assert "Recorded results" in text and "made-up" in text and "This schedule is made up" in page
    blob = json.loads(re.search(r"const D=(\{.*?\});\n", page, re.S)[1].replace("<\\/", "</"))
    assert sum(r[2] for r in blob["routes"]) == len(demo.schedule()) == 120
    assert len(blob["days"]) == blob["results"]["days"]


def test_the_made_up_storm_raises_risk_where_it_hit():
    t = demo.made_up()
    risk = {k: {(r["origin"], r["dest"]): r["triggers"] for r in v.iter_rows(named=True)} for k, v in t.items()}
    assert risk["storm"]["ORD", "LGA"] > 2 * risk["calm"]["ORD", "LGA"]


def test_reader_accepts_midnight_as_2400(tmp_path):
    path = write(tmp_path / "s.csv", HEAD, [ROW.replace("09:25", "24:00")])
    assert read_flights(path)["arr"].to_list() == [0]
