"""Command line entry point."""

import argparse
import sys
import time

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(prog="refundrisk", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("forecast", help="route-day refund exposure for a schedule CSV")
    p.add_argument("schedule", help="CSV: date,carrier,origin,dest,dep,arr,block")
    p.add_argument("--yesterday", help="results for the day before: adds cancelled,arrival_delay")
    p.add_argument("--flights", action="store_true", help="one row per flight, not per route")
    p.add_argument("--top", type=int, help="only the N largest rows")

    p = sub.add_parser("demo", help="score a made-up schedule offline and write a page with the test results")
    p.add_argument("--out", default="demo/index.html")

    p = sub.add_parser("build", help="download, train and backtest (needs the train extra)")
    p.add_argument("step", choices=["fetch", "ingest", "features", "backtest", "report", "reference"])
    p.add_argument("--data", default="data")
    p.add_argument("--month", help="only this month, like 2026-03")

    args = parser.parse_args(argv)
    try:
        return {"forecast": _forecast, "demo": _demo, "build": _build}[args.command](args)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        print(f"refundrisk: {e}", file=sys.stderr)
        return 2


def _forecast(args):
    from . import exposure
    from .forecast import Forecaster, read_flights

    flights = read_flights(args.schedule)
    yesterday = read_flights(args.yesterday, outcomes=True) if args.yesterday else None
    scored = Forecaster().score(flights, yesterday)
    if args.flights:
        out = scored.select(
            "date", "carrier", "origin", "dest", "dep", "p", "passengers", "fare", "fare_source"
        ).sort("p", descending=True)
    else:
        out = exposure.route_day(scored)
    exposure.write_csv(out.head(args.top) if args.top else out, sys.stdout)
    return 0


def _demo(args):
    from . import demo

    start = time.time()
    print(demo.run(args.out))
    print(f"wrote {args.out} in {time.time() - start:.1f}s")
    return 0


def _build(args):
    from . import fetch, pipeline
    from .months import month_range, shift

    store = pipeline.Store(args.data)
    last = pipeline.TEST[1]
    if args.step in ("fetch", "ingest"):
        months = month_range(pipeline.FIRST_DATA, last)
    elif args.step == "features":
        months = month_range(pipeline.FIRST_TRAIN, last)
    else:
        months = month_range(*pipeline.TEST)
    months = [args.month] if args.month else months
    if args.step == "fetch":
        raw = store.root / "raw"
        raw.mkdir(parents=True, exist_ok=True)
        fetch.fares(raw)
        for year in (2025, 2026):
            fetch.t100(raw, year)
        for m in months:
            fetch.ontime(raw, int(m[:4]), int(m[5:]))
            print("have", m, flush=True)
    elif args.step == "ingest":
        for m in months:
            if (r := pipeline.ingest(store, m)) is not None:
                print(f"{m}: {r[0]} flights, {r[1]} triggers, {r[2]} without an outcome", flush=True)
    elif args.step == "features":
        for m in months:
            store.counts(shift(m, -1))
            pipeline.make_features(store, m)
            print("features", m, flush=True)
    elif args.step == "backtest":
        from .backtest import predict_month

        for m in months:
            predict_month(store, m, pipeline.CHOSEN)
    elif args.step == "report":
        from .backtest import report

        report(args.data)
    else:
        from .reference import build

        build(args.data)
    return 0
