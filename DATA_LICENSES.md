# Data sources and terms

The MIT licence covers the code only.

| Data | Source | Used for |
|---|---|---|
| Reporting Carrier On-Time Performance, monthly files, January 2023 to October 2026 | [Bureau of Transportation Statistics](https://transtats.bts.gov/), `PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_<year>_<month>.zip` | which flights went bad, and past rates |
| T-100 Domestic Segment, 2025 and January to September 2026 | [Bureau of Transportation Statistics](https://transtats.bts.gov/), the site's own download form | average passengers |
| Consumer Airfare Report, tables 1a and 6, second quarter of 2025 | [US Department of Transportation](https://data.transportation.gov/) | average fares |

- **How fetched:** 2026-12-30 and 2026-12-31, one file at a time with pauses, each file kept after one download, with a generic client name. `refundrisk build fetch` repeats it.
- **Terms, on-time and T-100:** the download pages show no licence. They are works of the US government. 17 U.S.C. 105(a) says: "Copyright protection under this title is not available for any work of the United States Government" (read 2026-12-30 at https://www.copyright.gov/title17/92chap1.html).
- **Terms, fares:** the dataset pages mark them as public domain US government work, with the terms at https://www.usa.gov/government-works (read 2026-12-30).
- **In this repo:** no downloaded files and no individual flights. `src/refundrisk/data` holds our own averages from the data above:
  - `history.parquet`: flights and bad flights from August 2025 to July 2026, by airline, airport, route and hour. Groups with fewer than 100 flights are dropped.
  - `loads_carrier.parquet`, `loads_route.parquet`: average passengers per departure in October 2025. Groups with fewer than 30 departures are dropped.
  - `pairs.parquet`: distance and average fare by route.
  - `days.json`, `backtest.json`: daily totals and scores from the test.
  - `month_ahead.npz`, `day_ahead.npz`: the fitted models.
- The schedule in the demo is made up.

The US Department of Transportation does not endorse this project.
