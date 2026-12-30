# Spec: refundrisk

## User
The person who staffs an airline's refund and customer-recovery desk. They want to know which routes and days are likely to create refunds, and how much fare money is at stake.

## Acceptance criteria
1. **Rule.** A domestic flight counts as a refund trigger when it is cancelled, reaches its airport 180 minutes or more late, or is diverted and never gets there. 179 minutes does not count. A flown flight with no arrival record is an error, not a guess.
2. **No look-ahead.** A forecast uses only data that existed when it would have been made: flight records three months old or older, plus, for the day-ahead forecast, yesterday's flights that were settled by 21:00. Changing later outcomes does not change the forecast.
3. **Held-out test.** Both forecasts are scored on January to October 2026, months never used for fitting or tuning, against simple baselines, with an interval that allows for storms hitting many flights at once.
4. **Exposure.** Flight probabilities become route-day totals: expected triggers, passengers and fare dollars. The totals equal the sum over flights, and every fare says where it came from. The totals are compared with what happened.
5. **Forecast command.** `refundrisk forecast` takes a CSV of scheduled flights and a CSV of the day before, and writes route-day exposure. Bad input gives a clear message and a non-zero exit code.
6. **Demo.** `refundrisk demo` runs offline in under 60 seconds and writes one self-contained page that works at phone width.

## Out of scope
- Paying refunds, or deciding whether one passenger is owed one.
- International trips, which have a six-hour limit, and missed connections.
- Weather forecasts, bookings and live operations feeds.
- Predicting how many passengers will turn down a rebooking.
