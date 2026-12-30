import polars as pl
import pytest

from refundrisk.ingest import COLUMNS, tidy
from refundrisk.rule import is_trigger


@pytest.mark.parametrize(
    "args, expected",
    [
        ((False, 179), False),
        ((False, 180), True),
        ((False, -20), False),
        ((True, None), True),
        ((False, None, True, False), True),  # diverted, never got there
        ((False, 95, True, True), False),  # diverted, got there soon enough
        ((False, 400, True, True), True),
    ],
)
def test_rule(args, expected):
    assert is_trigger(*args) is expected


def test_missing_arrival_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match="arrival delay"):
        is_trigger(False, None)


def test_bulk_rule_agrees_with_the_scalar_rule():
    cases = [  # cancelled, arr delay, diverted, reached, diverted arrival delay
        (1, None, 0, None, None), (0, 179.0, 0, None, None), (0, 180.0, 0, None, None),
        (0, None, 1, 0.0, None), (0, None, 1, 1.0, 179.0), (0, None, 1, 1.0, 200.0),
        (0, None, 0, None, None),
    ]  # fmt: skip
    rows = []
    for c, a, d, r, da in cases:
        row = dict.fromkeys(COLUMNS, None) | {
            "FlightDate": "2026-01-02", "CRSDepTime": "2400", "CRSArrTime": "0135",
            "Cancelled": c, "ArrDelay": a, "Diverted": d, "DivReachedDest": r, "DivArrDelay": da,
        }  # fmt: skip
        rows.append(row)
    out = tidy(pl.DataFrame(rows, schema=COLUMNS))
    want = [
        is_trigger(bool(c), a if a is not None else da, bool(d), r == 1)
        for c, a, d, r, da in cases[:-1]
    ]
    assert out["trigger"].to_list() == [*want, None]
    assert out["dep"][0] == 0 and out["arr"][0] == 95
