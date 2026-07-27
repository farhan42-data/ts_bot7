"""
Cache engine output so Phase 0 analyses reuse one engine pass.

Engine runs dominate everything (~70s per symbol per config). Leave-one-out,
bootstrap and PBO all consume the same candidate sets, so generate once and
persist.

Usage:
    python3 build_candidates.py                       # shipped config, 7 symbols
    python3 build_candidates.py --tag limit --limit-fills
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.disable(logging.INFO)

import pandas as pd

from config import StrategyConfig
import portfolio_backtest as pb

CACHE = 'cache'


def build(symbols, cfg, tag, start, end):
    os.makedirs(CACHE, exist_ok=True)
    frames = []
    for s in symbols:
        c = pb.load_candidates(s, cfg, start, end)
        df = pd.DataFrame(c)
        frames.append(df)
        print(f"  {s:<10} {len(df):>5} candidates")
    out = pd.concat(frames, ignore_index=True).sort_values('entry_ts')
    path = os.path.join(CACHE, f'candidates_{tag}.parquet')
    out.to_parquet(path, index=False)
    print(f"  -> {path}  ({len(out)} rows)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', nargs='+', default=pb.DEFAULT_SYMBOLS)
    ap.add_argument('--start', default='2021-01-01')
    ap.add_argument('--end', default='2026-01-31')
    ap.add_argument('--tag', default='shipped')
    ap.add_argument('--limit-fills', action='store_true')
    ap.add_argument('--partial-r', type=float, default=None)
    ap.add_argument('--no-partial', action='store_true')
    ap.add_argument('--breakeven', action='store_true')
    ap.add_argument('--htf', default='4hr')
    args = ap.parse_args()

    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    if args.limit_fills:
        cfg.backtest_limit_fills = True
    if args.no_partial:
        cfg.partial_exit_r = 0.0
    if args.partial_r is not None:
        cfg.partial_exit_r = args.partial_r
    if args.breakeven:
        cfg.breakeven_after_partial = True

    print(f"tag={args.tag} partial={cfg.partial_exit_r}R be={cfg.breakeven_after_partial} "
          f"limit_fills={cfg.backtest_limit_fills}")
    build(args.symbols, cfg, args.tag, args.start, args.end)


if __name__ == '__main__':
    main()
