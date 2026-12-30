"""Score a made-up schedule and write a page with the recorded test results, offline."""

import datetime as dt
import json
from pathlib import Path

import polars as pl

from . import exposure
from .forecast import DATA, Forecaster

DAY = dt.date(2026, 10, 15)
# None of these flights exist. Real airport codes are used so the learned rates apply.
ROUTES = [("ORD", "LGA"), ("ORD", "DFW"), ("ATL", "ORD"), ("ATL", "MCO"), ("DFW", "LAX"), ("LGA", "ATL"),
          ("DEN", "ORD"), ("LAX", "SFO"), ("MCO", "LGA"), ("SFO", "DEN")]  # fmt: skip
AIRLINES = ["AA", "UA", "DL"]
STORM = "ORD"


def schedule(day=DAY):
    """Six flights a day each way on ten routes, shared between three airlines."""
    rows = []
    for i, pair in enumerate(ROUTES):
        for origin, dest in (pair, pair[::-1]):
            for k in range(6):
                dep = 390 + 150 * k + 7 * i
                rows.append({"date": day, "carrier": AIRLINES[(i + k) % 3], "origin": origin, "dest": dest,
                             "dep": dep, "arr": (dep + 150) % 1440, "block": 150.0})  # fmt: skip
    kinds = {"date": pl.Date, "dep": pl.Int16, "arr": pl.Int16, "block": pl.Float32}
    return pl.DataFrame(rows, schema_overrides=kinds)


def day_before(storm):
    """Made-up results for the day before. In the storm version half the flights at one airport go wrong."""
    rows = []
    for n in range(8):  # enough flights per airport for a one-day rate
        for i, r in enumerate(schedule(DAY - dt.timedelta(1)).iter_rows(named=True)):
            hit = STORM in (r["origin"], r["dest"])
            rows.append(r | {"trigger": (i + n) % 2 == 0 if storm and hit else (i + 7 * n) % 100 == 0})
    kinds = {"date": pl.Date, "dep": pl.Int16, "arr": pl.Int16, "block": pl.Float32}
    return pl.DataFrame(rows, schema_overrides=kinds)


def made_up(forecaster=None):
    """{"calm": route table, "storm": route table} for the same schedule."""
    forecaster = forecaster or Forecaster()
    return {name: exposure.route_day(forecaster.score(schedule(), day_before(name == "storm"))) for name in ("calm", "storm")}


def page_data(tables):
    storm = {(r["origin"], r["dest"]): r for r in tables["storm"].iter_rows(named=True)}
    routes = []
    for r in tables["calm"].iter_rows(named=True):
        s = storm[r["origin"], r["dest"]]
        routes.append([r["origin"], r["dest"], r["flights"], round(r["triggers"], 3), round(r["dollars"]),
                       round(s["triggers"], 3), round(s["dollars"])])  # fmt: skip
    return sorted(routes, key=lambda r: -r[6])


def run(out="demo/index.html"):
    tables = made_up()
    results = json.loads((DATA / "backtest.json").read_text())
    data = {"routes": page_data(tables), "storm": STORM, "results": results, "days": json.loads((DATA / "days.json").read_text())}
    page = (DATA / "page.html").read_text()
    page = page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return summary(tables, results)


def summary(tables, results):
    a = results["all"]
    best = a["models"][a["best_baseline"]]
    lines = [
        "Recorded results of the held-out test (not recomputed here).",
        f"{a['flights']:,} real flights, {results['test_months'][0]} to {results['test_months'][-1]}, {a['events']:,} bad ones.",
        "", f"{'forecast':<34}{'Brier':>9}{'caught in top 5%':>18}",
    ]  # fmt: skip
    for name, m in (("refundrisk, evening before", a["models"]["day-ahead"]), ("refundrisk, month ahead", a["models"]["month-ahead"]),
                    ("best simple rate", best)):  # fmt: skip
        lines.append(f"{name:<34}{m['brier']:>9.5f}{m['recall_top5pct']:>17.1%} ")
    lines += ["", f"Scored now: a made-up schedule of {tables['calm']['flights'].sum()} flights."]
    for name, t in tables.items():
        said = "a calm day" if name == "calm" else f"a storm at {STORM}"
        lines.append(f"  after {said:<16} {t['triggers'].sum():>5.1f} bad flights expected, ${t['dollars'].sum():>9,.0f} in fares at stake")
    return "\n".join(lines)
