"""
fetch_data.py — restore backtest candles from Binance's public REST API.

No API key required; /api/v3/klines is a public endpoint. Writes CSVs into data/
in the schema data/loader.py expects: timestamp,open,high,low,close,volume

Usage
-----
    python3 fetch_data.py                          # BTC, all three timeframes, 2021->now
    python3 fetch_data.py --symbols BTCUSDT ETHUSDT SOLUSDT
    python3 fetch_data.py --start 2022-01-01 --end 2026-01-31

NOTE: this module has not been executed against the live API in this environment
(no outbound access to binance.com here). Verify the first fetch manually —
check row count, that timestamps are contiguous, and that OHLC ordering is sane —
before trusting any backtest built on the output.
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

SPOT_BASE = "https://api.binance.com/api/v3/klines"
# USD-M perpetual klines. A futures bot trades THESE, not spot: the mean
# basis is only ~0.02%, but individual wick differences reach 1-3%, and this
# strategy triggers on wick touches (sweeps, stop hits, limit fills).
FUT_BASE = "https://fapi.binance.com/fapi/v1/klines"
BASE = SPOT_BASE
LIMIT = 1000  # max rows per request

INTERVALS = {
    "15m": ("15m", "15m"),
    "1h":  ("1h",  "1hr"),   # loader expects the '1hr' filename spelling
    "4h":  ("4h",  "4hr"),
}


def to_ms(date_str):
    return int(datetime.strptime(date_str, "%Y-%m-%d")
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch_klines(symbol, interval, start_ms, end_ms, session, pause=0.25,
                 base=None):
    """Page through klines. Binance returns at most LIMIT rows per call."""
    rows, cursor, empty_pages = [], start_ms, 0

    while cursor < end_ms:
        params = {"symbol": symbol, "interval": interval,
                  "startTime": cursor, "endTime": end_ms, "limit": LIMIT}
        for attempt in range(5):
            try:
                r = session.get(base or BASE, params=params, timeout=20)
                if r.status_code == 429:            # rate limited
                    wait = int(r.headers.get("Retry-After", 60))
                    print(f"    rate limited, sleeping {wait}s")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                batch = r.json()
                break
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("exhausted retries")

        if not batch:
            empty_pages += 1
            if empty_pages >= 2:
                break
            cursor += LIMIT * 60_000
            continue

        empty_pages = 0
        rows.extend(batch)
        last_open = batch[-1][0]
        if last_open <= cursor:                     # no forward progress
            break
        cursor = last_open + 1
        print(f"    {len(rows):>8,} rows  ->  "
              f"{datetime.fromtimestamp(last_open/1000, timezone.utc):%Y-%m-%d}", end="\r")
        time.sleep(pause)

    print()
    return rows


def to_frame(rows):
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"])
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(float)
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


def validate(df, symbol, interval):
    """Fail loudly rather than silently backtesting on broken data."""
    problems = []
    if len(df) == 0:
        return ["empty dataframe"]
    bad_ohlc = ((df["high"] < df["low"]) |
                (df["high"] < df["open"]) | (df["high"] < df["close"]) |
                (df["low"] > df["open"]) | (df["low"] > df["close"])).sum()
    if bad_ohlc:
        problems.append(f"{bad_ohlc} rows with impossible OHLC ordering")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        problems.append("non-positive prices present")

    step = df["timestamp"].diff().dropna()
    if len(step):
        expected = step.mode()[0]
        gaps = (step > expected * 1.5).sum()
        if gaps:
            problems.append(f"{gaps} gaps larger than one {expected} bar")
    return problems


def main():
    ap = argparse.ArgumentParser(description="Fetch Binance klines for backtesting")
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT"])
    ap.add_argument("--intervals", nargs="+", default=["15m", "1h", "4h"],
                    choices=list(INTERVALS))
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--outdir", default="data")
    ap.add_argument("--market", default="spot", choices=["spot", "futures"],
                    help="futures = USD-M perpetual klines")
    ap.add_argument("--suffix", default="",
                    help="filename suffix, e.g. _perp")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    start_ms, end_ms = to_ms(args.start), to_ms(args.end)
    base = FUT_BASE if args.market == "futures" else SPOT_BASE
    session = requests.Session()
    session.headers.update({"User-Agent": "ts-bot-backtest/1.0"})

    failures = []
    for symbol in args.symbols:
        for iv in args.intervals:
            api_iv, file_iv = INTERVALS[iv]
            out = os.path.join(args.outdir,
                               f"{symbol.lower()}_{file_iv}_"
                               f"{args.start[:4]}_{args.end[:4]}{args.suffix}.csv")
            print(f"\n{symbol} {api_iv}  ->  {out}")
            try:
                rows = fetch_klines(symbol, api_iv, start_ms, end_ms, session,
                                    base=base)
                df = to_frame(rows)
                issues = validate(df, symbol, api_iv)
                if issues:
                    print("    DATA QUALITY WARNINGS:")
                    for i in issues:
                        print(f"      - {i}")
                df.to_csv(out, index=False)
                print(f"    wrote {len(df):,} rows  "
                      f"{df['timestamp'].min()} -> {df['timestamp'].max()}")
            except Exception as e:
                print(f"    FAILED: {e}")
                failures.append(f"{symbol} {api_iv}: {e}")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    print("\nDone.")


if __name__ == "__main__":
    main()
