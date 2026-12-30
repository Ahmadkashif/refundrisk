import datetime as dt

import polars as pl
import pytest
from helpers import DAY, flight, frame, history_flights

from refundrisk import features as ft
from refundrisk.months import history_months, season_months

SEASON = {3: 0.02}
BEFORE = DAY - dt.timedelta(days=1)


def test_bad_airport_scores_above_good_airport():
    x = ft.build(
        frame([flight(origin="AAA"), flight(origin="CCC", carrier="DL")]),
        ft.count_rates(history_flights()), SEASON,
    )  # fmt: skip
    assert x["past_route"][0] > 0 > x["past_route"][1]


def test_unknown_route_gets_the_national_rate():
    x = ft.build(
        frame([flight(origin="ZZZ", dest="YYY")]), ft.count_rates(history_flights()), SEASON
    )
    assert x["past_route"][0] == pytest.approx(0, abs=1e-6)
    assert x["route_flights"][0] == 0


def test_airline_and_airline_airport_rates_differ():
    """These two were once identical: the airline rate overwrote the airline code."""
    yesterday = [flight(BEFORE, "AA", "AAA", trigger=True) for _ in range(30)]
    yesterday += [flight(BEFORE, "AA", "CCC") for _ in range(30)]
    x = ft.build(
        frame([flight(origin="AAA"), flight(origin="CCC")]),
        ft.count_rates(history_flights()), SEASON, ft.settled_counts(frame(yesterday)),
    )  # fmt: skip
    assert x["day_carrier"][0] == x["day_carrier"][1]
    assert x["day_carrier_origin"][0] > x["day_carrier"][0] > x["day_carrier_origin"][1]


def test_late_flights_yesterday_and_todays_outcomes_cannot_leak():
    history = ft.count_rates(history_flights())
    early = [flight(BEFORE, arr=17 * 60 + 59) for _ in range(20)]
    today = frame([flight()])

    def run(late_trigger, today_trigger):
        late = [
            flight(BEFORE, dep=900, arr=18 * 60, trigger=late_trigger),
            flight(BEFORE, dep=1380, arr=60, trigger=late_trigger),  # lands after midnight
            flight(DAY, trigger=today_trigger),
        ]
        return ft.build(today, history, SEASON, ft.settled_counts(frame(early + late)))

    assert run(True, True).equals(run(False, False))
    # The same check with a flight that is settled must move the forecast.
    early[0]["trigger"] = True
    assert not run(False, False).equals(ft.build(today, history, SEASON, ft.settled_counts(
        frame([flight(BEFORE, arr=1079) for _ in range(20)]))))  # fmt: skip


def test_row_order_is_kept_across_days():
    nxt = DAY + dt.timedelta(days=1)
    rows = [flight(nxt, dep=10), flight(DAY, dep=20), flight(nxt, dep=30), flight(DAY, dep=40)]
    settled = ft.settled_counts(frame([flight(BEFORE), flight(DAY)]))
    x = ft.build(frame(rows), ft.count_rates(history_flights()), SEASON, settled)
    assert x["dep"].to_list() == [10, 20, 30, 40]


def test_missing_yesterday_is_refused():
    with pytest.raises(ValueError, match="day before"):
        ft.build(frame([flight()]), ft.count_rates(history_flights()), SEASON, {})


def test_history_stops_three_months_before_the_forecast_month():
    months = history_months("2026-01")
    assert (months[0], months[-1], len(months)) == ("2024-11", "2025-10", 12)
    assert season_months("2026-01", "2022-01") == ["2025-01", "2024-01", "2023-01", "2022-01"]


@pytest.mark.parametrize(
    "day, gap",
    [((2026, 11, 26), 0), ((2026, 11, 25), -1), ((2026, 12, 31), -1), ((2027, 1, 3), 2),
     ((2026, 5, 25), 0), ((2026, 9, 7), 0), ((2026, 3, 10), 7)],
)  # fmt: skip
def test_holiday_gap(day, gap):
    assert ft.holiday_gap(dt.date(*day)) == gap


def test_counts_add_up():
    a, b = history_flights()[:700], history_flights()[700:]
    joined = ft.add_rates([ft.count_rates(a), ft.count_rates(b)]).sort("kind", "key")
    whole = ft.count_rates(history_flights()).sort("kind", "key")
    assert joined.equals(whole)
    assert whole.filter(pl.col("kind") == "all")["events"].item() == 210
