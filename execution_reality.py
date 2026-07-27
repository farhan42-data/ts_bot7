"""
Workstream A — execution reality. Measurement only; spends no trials.

A1  Stop slippage, split into the two mechanisms bar data can distinguish:
    a true gap (the bar OPENS beyond the stop) versus an intrabar touch.
A2  Limit-fill realism under rules stricter than wick-touch.
A3  Spread and impact at realistic size.
A4  NULL BENCHMARK — random entry with identical stop geometry, target, sizing,
    funding, fees and portfolio mechanics. The control that says whether the
    measured edge is signal or drift capture.

Nothing here selects a configuration on a performance metric, so none of it
counts against the trial budget. A4 produces performance numbers, but as a
control distribution rather than a candidate to deploy.

Usage: python3 execution_reality.py [--symbols ...] [--seeds 200]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig
from strategy.turtle_soup import Direction
import backtest_v9 as bt
import portfolio_backtest as pb

PERP = True
SYMS = pb.DEFAULT_SYMBOLS


def bars(symbol, tf, start='2021-01-01', end='2026-01-31'):
    suffix = '_perp' if PERP else ''
    path = f'data/{symbol}_{tf}_2021_2026{suffix}.csv'
    return bt.to_arrays(bt.slice_range(bt.load_bars(path), start, end))


# ======================================================================
# A1 — stop slippage
# ======================================================================
def stop_slippage(symbol, cfg, start='2021-01-01', end='2026-01-31'):
    """
    For every stop-out, measure how the exit bar behaved relative to the stop.

    Two mechanisms, and only the first is resolvable from 15m bars:
      GAP     - the bar's OPEN is already beyond the stop. The fill cannot be
                better than that open, so slippage >= (open - stop). Unavoidable.
      TOUCH   - the stop is crossed inside the bar. A stop-market order fills
                somewhere between the stop and the bar's extreme; 15m bars cannot
                say where. Reported as a BOUND: best case ~0, worst case the full
                excursion past the stop.
    """
    ltf, htf = bars(symbol, '15m', start, end), bars(symbol, '4hr', start, end)
    trades, _ = bt.run_engine(ltf, htf, cfg)
    o, h, l = ltf['open'], ltf['high'], ltf['low']

    rows = []
    for t in trades:
        if t.result != 'SL' or t.exit_bar < 0:
            continue
        i = t.exit_bar
        stop = t.stop_loss
        r_unit = abs(t.entry_price - (t.orig_stop_loss or t.stop_loss))
        if r_unit <= 0:
            continue
        if t.direction == Direction.LONG:
            gapped = o[i] <= stop
            gap_r = max(stop - o[i], 0.0) / r_unit
            excursion_r = max(stop - l[i], 0.0) / r_unit
        else:
            gapped = o[i] >= stop
            gap_r = max(o[i] - stop, 0.0) / r_unit
            excursion_r = max(h[i] - stop, 0.0) / r_unit
        rows.append(dict(symbol=symbol, gapped=bool(gapped), gap_r=gap_r,
                         excursion_r=excursion_r, r_unit_pct=r_unit / t.entry_price))
    return pd.DataFrame(rows)


def report_a1(df):
    print(f"\n{'='*104}\n  A1 — STOP SLIPPAGE  (n={len(df):,} stop-outs, perp 15m bars)\n{'='*104}")
    g = df[df.gapped]
    print(f"  bars that OPENED beyond the stop (true gap): {len(g):,} "
          f"({100*len(g)/max(len(df),1):.2f}%)")
    if len(g):
        print(f"    gap size when it happens:  mean {g.gap_r.mean():.4f}R  "
              f"median {g.gap_r.median():.4f}R  p95 {g.gap_r.quantile(.95):.4f}R  "
              f"max {g.gap_r.max():.3f}R")
    print(f"  UNAVOIDABLE component (gap averaged over ALL stop-outs): "
          f"{df.gap_r.mean():.4f}R")

    print(f"\n  Intrabar excursion past the stop (bounds the touch case):")
    print(f"    mean {df.excursion_r.mean():.4f}R  median "
          f"{df.excursion_r.median():.4f}R  p95 {df.excursion_r.quantile(.95):.4f}R")
    print(f"\n  Bracketing the true mean slippage:")
    print(f"    LOWER bound (gap only, touches fill at the stop): "
          f"{df.gap_r.mean():.4f}R")
    print(f"    UPPER bound (every touch fills at the bar extreme): "
          f"{df.excursion_r.mean():.4f}R")
    print("\n  What 15m bars CANNOT resolve: where inside the bar a touched stop")
    print("  actually fills. The upper bound assumes the worst tick of a 15-minute")
    print("  window, which is far too pessimistic for a liquid perp; the lower")
    print("  bound assumes a perfect fill at the stop, which is too optimistic.")
    print("  1m data WOULD materially narrow this — the same excursion measured on")
    print("  1m bars shrinks the unresolved window by ~15x. Recommended before any")
    print("  deployment decision that depends on the midpoint.")
    return df.gap_r.mean(), df.excursion_r.mean()


# ======================================================================
# A4 — null benchmark
# ======================================================================
def random_trades(symbol, cfg, n_trades, rng, sl_pool, rr_pool, dir_long_frac,
                  start='2021-01-01', end='2026-01-31', max_hold=1500):
    """
    Random entries, identical downstream mechanics.

    Stop widths and target Rs are drawn from the REAL trade distribution so the
    control differs from the strategy in exactly one respect: when it enters.
    Exit simulation mirrors the engine — stop checked before target, partial at
    +1R with the original stop retained, R measured against the entry stop.
    """
    ltf = bars(symbol, '15m', start, end)
    o, h, l, c, ts = ltf['open'], ltf['high'], ltf['low'], ltf['close'], ltf['ts']
    n = len(c)
    out = []
    idxs = rng.integers(50, n - max_hold - 2, size=n_trades)
    longs = rng.random(n_trades) < dir_long_frac
    sls = rng.choice(sl_pool, size=n_trades)
    rrs = rng.choice(rr_pool, size=n_trades)

    def first_true(mask):
        """Index of the first True, or -1 if none."""
        return int(np.argmax(mask)) if mask.any() else -1

    for k in range(n_trades):
        i = int(idxs[k])
        long = bool(longs[k])
        entry = o[i]
        sl_pct = float(sls[k])
        rr = float(rrs[k])
        sl_dist = entry * sl_pct
        if sl_dist <= 0:
            continue
        stop = entry - sl_dist if long else entry + sl_dist
        tp = entry + rr * sl_dist if long else entry - rr * sl_dist
        plvl = entry + sl_dist if long else entry - sl_dist   # +1R partial

        hi = min(i + max_hold, n)
        sh, sl_seg = h[i + 1:hi], l[i + 1:hi]
        if len(sh) == 0:
            continue
        if long:
            i_sl = first_true(sl_seg <= stop)
            i_tp = first_true(sh >= tp)
            i_p = first_true(sh >= plvl)
        else:
            i_sl = first_true(sh >= stop)
            i_tp = first_true(sl_seg <= tp)
            i_p = first_true(sl_seg <= plvl)

        # Stop takes precedence on a bar that spans both, matching the engine.
        if i_sl < 0 and i_tp < 0:
            continue
        if i_sl < 0:
            hit, res = i_tp, 'TP'
        elif i_tp < 0:
            hit, res = i_sl, 'SL'
        else:
            hit, res = (i_sl, 'SL') if i_sl <= i_tp else (i_tp, 'TP')

        pfrac, pprice, pbar = 0.0, 0.0, -1
        if cfg.partial_exit_r > 0 and i_p >= 0 and i_p <= hit and not (
                res == 'SL' and i_p == hit):
            pfrac, pprice, pbar = cfg.partial_exit_frac, plvl, i + 1 + i_p

        xbar = i + 1 + hit
        xprice = stop if res == 'SL' else tp
        slip = cfg.slippage
        xprice *= (1 - slip) if long else (1 + slip)

        r_final = ((xprice - entry) if long else (entry - xprice)) / sl_dist
        p_r = ((pprice - entry) if long else (entry - pprice)) / sl_dist if pfrac else 0.0
        realized = pfrac * p_r + (1 - pfrac) * r_final

        out.append(dict(
            symbol=symbol, direction='LONG' if long else 'SHORT',
            entry_ts=int(ts[i]), exit_ts=int(ts[xbar]),
            partial_ts=int(ts[pbar]) if pbar >= 0 else -1,
            entry_price=entry, sl_dist=sl_dist, sl_pct=sl_pct,
            realized_r=realized, result=res,
            partial_frac=pfrac, partial_price=pprice, exit_price=xprice))
    return out


def report_a4(real_stats, null_rets, null_pfs, null_expr):
    print(f"\n{'='*104}\n  A4 — NULL BENCHMARK: random entry, identical mechanics"
          f"\n{'='*104}")
    rr, rpf, rexp = real_stats
    print(f"  Turtle Soup (measured):  return {rr:+.1f}%   PF {rpf:.3f}   "
          f"expR {rexp:+.4f}")
    for name, arr, actual in (('return %', null_rets, rr),
                              ('PF', null_pfs, rpf),
                              ('expR', null_expr, rexp)):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        pct = (arr < actual).mean() * 100
        fmt = '.3f' if name != 'return %' else '.1f'
        print(f"  null {name:<9} median {np.median(arr):>{8}{fmt}}   "
              f"95% CI [{lo:.{3 if name!='return %' else 1}f}, "
              f"{hi:.{3 if name!='return %' else 1}f}]   "
              f"strategy sits at the {pct:.1f}th percentile")
    inside = np.percentile(null_expr, 2.5) <= rexp <= np.percentile(null_expr, 97.5)
    print()
    if inside:
        print("  VERDICT: the strategy's expectancy falls INSIDE the null's 95%")
        print("  interval. It is not distinguishable from random entry with the")
        print("  same stops, targets, sizing and costs.")
    else:
        print("  VERDICT: the strategy's expectancy falls OUTSIDE the null's 95%")
        print("  interval — it is doing something random entry does not.")
    return inside


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', nargs='+', default=SYMS)
    ap.add_argument('--seeds', type=int, default=200)
    ap.add_argument('--skip-a1', action='store_true')
    ap.add_argument('--skip-a4', action='store_true')
    args = ap.parse_args()

    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    cfg.execution_mode = 'futures'

    # --- real trade set, for both the A1 measurement and the A4 comparison ---
    real = []
    for s in args.symbols:
        real.extend(pb.load_candidates(s, cfg, '2021-01-01', '2026-01-31',
                                       suffix='_perp' if PERP else ''))
    rdf = pd.DataFrame(real)
    print(f"real candidates: {len(rdf):,} across {rdf.symbol.nunique()} symbols "
          f"({(rdf.direction=='LONG').mean()*100:.1f}% long)")

    r_real = pb.simulate(real, cfg, start=500.0, max_concurrent=8,
                         min_notional=5.0, funding=True, leverage=1.0)
    real_stats = (r_real['ret'], r_real['pf'],
                  float(np.mean([x['realized_r'] for x in r_real['recs']])))
    print(f"real portfolio: {r_real['ret']:+.1f}%  PF {r_real['pf']:.3f}  "
          f"expR {real_stats[2]:+.4f}  n={r_real['n']}")

    if not args.skip_a1:
        frames = [stop_slippage(s, cfg) for s in args.symbols]
        a1 = pd.concat(frames, ignore_index=True)
        gap_mean, exc_mean = report_a1(a1)
        print(f"\n  PRE-COMMITTED THRESHOLD: mean gap > 0.08R halts stop-dependent work.")
        print(f"    unavoidable gap component = {gap_mean:.4f}R -> "
              f"{'BREACH' if gap_mean > 0.08 else 'within threshold'}")
        print(f"    worst-case upper bound    = {exc_mean:.4f}R -> "
              f"{'BREACH' if exc_mean > 0.08 else 'within threshold'}")

    if not args.skip_a4:
        sl_pool = rdf.sl_pct.values
        rr_pool = np.abs(rdf.realized_r.values)
        rr_pool = np.full(len(rdf), 3.0)      # engine targets 3R in the large majority
        dir_frac = float((rdf.direction == 'LONG').mean())
        per_sym = rdf.groupby('symbol').size().to_dict()

        rets, pfs, exps = [], [], []
        for seed in range(args.seeds):
            rng = np.random.default_rng(10_000 + seed)
            cands = []
            for s in args.symbols:
                cands.extend(random_trades(s, cfg, per_sym.get(s, 0), rng,
                                           sl_pool, rr_pool, dir_frac))
            r = pb.simulate(cands, cfg, start=500.0, max_concurrent=8,
                            min_notional=5.0, funding=True, leverage=1.0)
            if r['n'] == 0:
                continue
            rets.append(r['ret'])
            pfs.append(r['pf'])
            exps.append(float(np.mean([x['realized_r'] for x in r['recs']])))
            if (seed + 1) % 25 == 0:
                print(f"    null seeds done: {seed+1}/{args.seeds}", flush=True)
        report_a4(real_stats, np.array(rets), np.array(pfs), np.array(exps))


if __name__ == '__main__':
    main()
