"""
fetch_funding.py — historical perpetual funding rates from Binance USD-M futures.

Public endpoint, no key: /fapi/v1/fundingRate

Perpetuals settle funding every 8 hours (00:00, 08:00, 16:00 UTC). When the rate
is positive longs pay shorts; when negative shorts pay longs. A position held
across a settlement pays notional * rate. No backtest in this repo has ever
included it, and the strategy is net long in a market where funding is
persistently positive during rallies — so the drag lands hardest exactly in the
period that looked profitable.

Usage:
    python3 fetch_funding.py
    python3 fetch_funding.py --symbols BTCUSDT ETHUSDT --start 2021-01-01
"""
import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import requests

BASE = "https://fapi.binance.com/fapi/v1/fundingRate"
LIMIT = 1000

DEFAULT = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT",
           "XRPUSDT", "ADAUSDT", "DOGEUSDT"]


def to_ms(d):
    return int(datetime.strptime(d, "%Y-%m-%d")
               .replace(tzinfo=timezone.utc).timestamp() * 1000)


def fetch(symbol, start_ms, end_ms, session, pause=0.25):
    rows, cursor = [], start_ms
    while cursor < end_ms:
        params = {"symbol": symbol, "startTime": cursor,
                  "endTime": end_ms, "limit": LIMIT}
        for attempt in range(5):
            try:
                r = session.get(BASE, params=params, timeout=20)
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", 60))
                    print(f"    rate limited, sleeping {wait}s")
                    time.sleep(wait)
                    continue
                r.raise_for_status()
                batch = r.json()
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError("exhausted retries")

        if not batch:
            break
        rows.extend(batch)
        last = batch[-1]["fundingTime"]
        if last <= cursor:
            break
        cursor = last + 1
        print(f"    {len(rows):>7,} rows -> "
              f"{datetime.fromtimestamp(last/1000, timezone.utc):%Y-%m-%d}", end="\r")
        time.sleep(pause)
    print()
    return rows


def to_frame(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    df = df[["fundingTime", "fundingRate"]].rename(
        columns={"fundingTime": "timestamp", "fundingRate": "rate"})
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def validate(df):
    problems = []
    if df.empty:
        return ["empty"]
    if df["rate"].abs().max() > 0.05:
        problems.append(f"implausible rate magnitude {df['rate'].abs().max():.4f}")
    step = df["timestamp"].diff().dropna()
    if len(step):
        gaps = (step > pd.Timedelta(hours=8) * 1.5).sum()
        if gaps:
            problems.append(f"{gaps} gaps larger than one 8h interval")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=DEFAULT)
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--outdir", default="data")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    s0, s1 = to_ms(args.start), to_ms(args.end)
    session = requests.Session()
    session.headers.update({"User-Agent": "ts-bot-backtest/1.0"})

    fails = []
    for sym in args.symbols:
        out = os.path.join(args.outdir, f"{sym.lower()}_funding.csv")
        print(f"\n{sym} funding -> {out}")
        try:
            df = to_frame(fetch(sym, s0, s1, session))
            issues = validate(df)
            if issues:
                print("    WARNINGS:", "; ".join(issues))
            df.to_csv(out, index=False)
            ann = df["rate"].mean() * 3 * 365 * 100
            print(f"    {len(df):,} settlements  {df.timestamp.min()} -> {df.timestamp.max()}")
            print(f"    mean rate {df['rate'].mean():+.6f} per 8h "
                  f"({ann:+.1f}%/yr)  positive {100*(df['rate']>0).mean():.1f}% of the time")
        except Exception as e:
            print(f"    FAILED: {e}")
            fails.append(f"{sym}: {e}")

    if fails:
        print("\nFAILURES:")
        for f in fails:
            print(" ", f)
        sys.exit(1)
    print("\nDone.")


if __name__ == "__main__":
    main()
