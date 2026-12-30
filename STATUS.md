# Status: done

- **Tests:** `uv run pytest` in a clean copy: `49 passed in 5.56s`.
- **Demo:** `uv run refundrisk demo` (offline, under a second, writes `demo/index.html`). Looked at in desktop and phone widths.

| Criterion | Evidence |
|---|---|
| 1. Rule | `tests/test_rule.py` |
| 2. No look-ahead | `tests/test_features.py`, `test_shipped_models_never_saw_the_month_they_forecast` |
| 3. Held-out test | `results/backtest.json`, made by `refundrisk build backtest` and `refundrisk build report` on 2026-12-31, `test_interval_is_wide_when_one_week_drives_the_gain` |
| 4. Exposure | `tests/test_exposure.py`, `test_forecast_writes_route_day_rows` |
| 5. Forecast command | `test_bad_input_is_explained`, `test_a_gap_in_yesterdays_results_is_refused`, `test_a_bad_yesterday_raises_the_forecast` |
| 6. Demo | `test_demo_page_is_self_contained_and_labelled`, `test_the_made_up_storm_raises_risk_where_it_hit` |

The shipped averages leave out small groups. On 602,080 flights in October 2026 they gave the same Brier score as the backtest to five decimals (0.01452).

## Known gaps

- No weather forecast, so the first day of a storm is missed.
- In dollars by route and week the simple guess from yesterday is as good.
- Forecasts ran low in 2026, by about a fifth.
- The full backtest needs about 1.3 GB of downloads and is not repeated by the tests.
