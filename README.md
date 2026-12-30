# refundrisk

In the US, a passenger whose domestic flight is cancelled or arrives three or more hours late, and who turns down the alternative, is owed the fare back. refundrisk forecasts which flights will go that wrong, and adds up the fares at stake by route and day, so an airline's refund desk can staff for it.

![The demo page](demo/screenshot.png)

## Quick start

```sh
uv run refundrisk demo      # offline, writes demo/index.html
uv run pytest
```

To score your own schedule:

```sh
uv run refundrisk forecast schedule.csv --yesterday results.csv --top 20
```

`schedule.csv` needs `date,carrier,origin,dest,dep,arr,block`. `results.csv` is the day before, with `cancelled,arrival_delay` added. Without it you get the weaker month-ahead forecast.

## How it works

1. A bad flight is one that is cancelled, reaches its airport 180 minutes or more late, or never reaches it. The three-hour line is in [14 CFR part 260](https://www.ecfr.gov/current/title-14/chapter-II/subchapter-A/part-260), read 2026-12-30.
2. **Month ahead:** how often the route, airline, airports and hours went wrong over a year, plus season, weekday and holidays. Only flight records at least three months old are used, because that is how late they are published.
3. **Evening before:** the same, plus how yesterday went by airline and airport, using only flights settled by 21:00. This needs your own operations feed.
4. Small boosted trees turn these into a chance per flight. Scoring uses numpy and polars.
5. Chance times average passengers times average published fare gives the fares at stake.

No weather forecast and no language model are used.

## Measured results

Tested on all 5,922,033 domestic flights in the federal on-time records for January to October 2026. The models were refitted for each month on records published by then. Settings were chosen on July to December 2025. 3.7% of the test flights went bad.

| Forecast | Brier score | Error removed, against the usual rate for the month | Bad flights caught in the riskiest 5% |
|---|---|---|---|
| refundrisk, evening before | 0.03441 | 4.2% | 23.1% |
| refundrisk, month ahead | 0.03548 | 1.2% | 15.4% |
| Yesterday's rate, same airline and airport | 0.03538 | 1.5% | 20.4% |
| Route's past rate | 0.03571 | 0.6% | 10.5% |
| Usual rate for the month | 0.03592 | 0 | |

The evening forecast removes 2.7% of the error of the best simple guess (95% interval 1.5% to 3.7%, resampling whole weeks).

- **The gains are small.** Most bad flights come from storms, and the forecast does not see the weather. It misses the first day of a storm: on 25 January 2026 it expected 1,647 bad flights and 9,293 happened.
- **In dollars it is not a clear win.** By route and week, January to September, the evening forecast was off by $19,402 on average and the simple guess from yesterday by $19,250. For the whole network by day it was better, off by $10.7 million against $12.0 million.
- **It runs low.** It expected 3.1% bad flights and 3.7% happened. Its total fares at stake were 18% too low.

## Limits

- "Fares at stake" assumes every passenger takes a refund. Many accept another flight, so it is not a refund bill.
- Published fares cover the contiguous states. Hawaii and Alaska routes get the usual fare for their distance, or a national middle value, which is too low for long flights.
- When passenger counts are missing, 100 passengers are assumed.
- Changes made to a schedule well before the day can't be seen in the federal records.
- Domestic flights only, by the airlines that report to the government.
- Not legal, tax or medical advice.

## What ships in the package

Averages worked out for this project from federal data: rates by airline, airport, route and hour, average passengers by route, and average fares by route. Groups with fewer than 100 flights a year, or fewer than 30 departures a month for passengers, are left out and fall back to a wider average. There are no individual flights. See [DATA_LICENSES.md](DATA_LICENSES.md). The code is under the [MIT licence](LICENSE).
