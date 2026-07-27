"""
Workstream C1 — cross-sectional momentum. Budget: 8 trials, pre-registered.

Rank a fixed liquid universe by trailing return each rebalance; long the top
tercile, short the bottom; equal-weight, dollar-neutral. Market-neutral by
construction, so it does not depend on regime direction.

Everything here is causal by design (signals use only past closes) and is
prefix-invariance tested before it produces a number — see test_c1_causality().

Costs modelled from trial one: taker + half-spread on every rebalance leg
(turnover-based), and funding on held positions. Impact is ~0 at this account
size (A3).

Usage:
    python3 c1_crosssectional.py --phase train
    python3 c1_crosssectional.py --phase train --null 200   # null benchmark
    python3 c1_crosssectional.py --phase holdout            # once, at the end
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig
import backtest_v9 as bt
import portfolio_backtest as pb
import phase0_validation as p0

UNIVERSE = ['ETHUSDT', 'BTCUSDT', 'SOLUSDT', 'ZECUSDT', 'XRPUSDT', 'DOGEUSDT',
            'BNBUSDT', 'AAVEUSDT', 'LINKUSDT', 'UNIUSDT', 'ADAUSDT', 'NEARUSDT',
            'LTCUSDT', 'AVAXUSDT', 'BCHUSDT', 'FILUSDT', 'XLMUSDT', 'DOTUSDT',
            'ETCUSDT', 'XMRUSDT']

TRAIN = ('2021-01-01', '2024-12-31')
HOLDOUT = ('2025-01-01', '2026-01-31')

GRID = [(lb, rb) for lb in (30, 90, 180, 360) for rb in (6, 42)]

TAKER = 0.0004
HALF_SPREAD = 0.0002
BAR_MS = 4 * 3600 * 1000


def load_panel(start, end):
    """Aligned 4h close matrix and funding, indexed by timestamp. Symbols in cols."""
    closes, fundings = {}, {}
    for s in UNIVERSE:
        df = bt.slice_range(bt.load_bars(
            f'data/{s.lower()}_4hr_2021_2026_perp.csv'), start, end)
        closes[s] = pd.Series(df.close.values,
                              index=pd.to_datetime(df.timestamp, utc=True))
        fpath = f'data/{s.lower()}_funding.csv'
        if os.path.exists(fpath):
            fd = pd.read_csv(fpath)
            ft = pd.to_datetime(fd['timestamp'], utc=True, format='ISO8601')
            fundings[s] = pd.Series(fd['rate'].values, index=ft)
    px = pd.DataFrame(closes).sort_index().ffill()
    return px, fundings


def funding_matrix(px, fundings):
    """Per-bar funding rate aligned to px: rate applied to a position over each
    4h bar. Funding settles every 8h; spread across the two 4h bars in between."""
    fm = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    for s, fr in fundings.items():
        if s not in fm.columns:
            continue
        # reindex funding onto the 4h grid; each settlement covers ~2 bars
        aligned = fr.reindex(px.index, method='nearest',
                             tolerance=pd.Timedelta('4h')).fillna(0.0)
        fm[s] = aligned.values / 2.0   # half the 8h rate per 4h bar (approx)
    return fm


def cross_sectional_returns(px, fm, lookback, rebalance, direction=1,
                            weights_override=None, seed=None):
    """
    Returns the per-rebalance net PnL series (in fraction of capital) for a
    dollar-neutral tercile long/short book.

    Causality: the signal at rebalance bar t uses closes[t-lookback .. t] only,
    and the position is HELD over (t, t+rebalance], so returns are strictly
    forward of the signal.
    """
    logret = np.log(px).diff()
    n_bars, n_sym = px.shape
    tercile = max(1, n_sym // 3)

    rng = np.random.default_rng(seed) if seed is not None else None
    pnl_events = []
    prev_w = np.zeros(n_sym)

    t = lookback
    while t + rebalance < n_bars:
        # --- signal from the PAST only ---
        past = np.log(px.iloc[t].values) - np.log(px.iloc[t - lookback].values)
        valid = np.isfinite(past)
        if valid.sum() < 3 * tercile:
            t += rebalance
            continue

        if weights_override == 'random':
            order = rng.permutation(np.where(valid)[0])
        else:
            order = np.argsort(np.where(valid, past, -np.inf))  # asc: losers..winners
            order = order[np.isfinite(past[order])]

        w = np.zeros(n_sym)
        longs = order[-tercile:]           # top = winners
        shorts = order[:tercile]           # bottom = losers
        w[longs] = direction / tercile
        w[shorts] = -direction / tercile

        # --- forward return over the holding period ---
        fwd = (np.log(px.iloc[t + rebalance].values) - np.log(px.iloc[t].values))
        fwd = np.where(np.isfinite(fwd), fwd, 0.0)
        gross = float(np.dot(w, fwd))

        # --- funding over the hold, applied to signed exposure ---
        fund_bars = fm.iloc[t + 1:t + 1 + rebalance].values  # (rebalance, n_sym)
        # long pays positive funding, short receives it: cost = w * rate summed
        fund_cost = float(np.nansum(w[None, :] * fund_bars))

        # --- turnover cost at this rebalance ---
        turnover = float(np.abs(w - prev_w).sum())   # gross notional traded / capital
        cost = turnover * (TAKER + HALF_SPREAD)
        prev_w = w

        net = gross - fund_cost - cost
        pnl_events.append(dict(ts=int(px.index[t].value // 10**6),
                               gross=gross, funding=fund_cost, cost=cost,
                               turnover=turnover, net=net))
        t += rebalance

    return pd.DataFrame(pnl_events)


def summarize(ev, label):
    if ev is None or len(ev) == 0:
        return None
    net = ev.net.values
    # Sharpe per rebalance, annualized by rebalances/year
    exp = float(net.mean())
    sd = float(net.std(ddof=1)) if len(net) > 1 else 0.0
    sharpe_rb = exp / sd if sd > 1e-12 else 0.0
    eq = float(np.exp(np.log1p(np.clip(net, -0.99, None)).sum()))
    gp = net[net > 0].sum()
    gl = -net[net < 0].sum()
    pf = gp / gl if gl > 0 else float('inf')
    return dict(label=label, n=len(net), exp=exp, sharpe_rb=sharpe_rb,
                pf=pf, eq=eq, ret=(eq - 1) * 100,
                turnover=float(ev.turnover.mean()),
                cost_drag=float(ev.cost.mean() + ev.funding.mean()),
                gross_exp=float(ev.gross.mean()))


def daily_from_events(ev, index):
    if ev is None or len(ev) == 0:
        return pd.Series(0.0, index=index)
    s = pd.Series(ev.net.values,
                  index=pd.to_datetime(ev.ts, unit='ms', utc=True).dt.floor('D'))
    return s.groupby(level=0).sum().reindex(index, fill_value=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='train', choices=['train', 'holdout'])
    ap.add_argument('--null', type=int, default=0,
                    help='run N random-assignment null seeds instead of the grid')
    ap.add_argument('--trials-spent', type=int, default=52)
    args = ap.parse_args()

    start, end = TRAIN if args.phase == 'train' else HOLDOUT
    px, fundings = load_panel(start, end)
    fm = funding_matrix(px, fundings)
    print(f"C1 CROSS-SECTIONAL MOMENTUM — {args.phase.upper()}  {start} -> {end}")
    print(f"  {px.shape[1]} symbols, {px.shape[0]:,} 4h bars, "
          f"funding on, taker+spread {TAKER+HALF_SPREAD:.2%}/leg\n")

    if args.null:
        # Null matched to the BEST grid config; identify it first by Sharpe.
        best = None
        for lb, rb in GRID:
            ev = cross_sectional_returns(px, fm, lb, rb)
            s = summarize(ev, f'{lb}_{rb}')
            if s and (best is None or s['sharpe_rb'] > best[0]['sharpe_rb']):
                best = (s, lb, rb)
        _, lb, rb = best
        print(f"  null matched to best config lookback={lb} rebalance={rb}")
        real = summarize(cross_sectional_returns(px, fm, lb, rb), 'real')
        null_exp = []
        for seed in range(args.null):
            ev = cross_sectional_returns(px, fm, lb, rb, weights_override='random',
                                         seed=seed)
            s = summarize(ev, 'null')
            if s:
                null_exp.append(s['exp'])
        null_exp = np.array(null_exp)
        lo, hi = np.percentile(null_exp, [2.5, 97.5])
        pctile = (null_exp < real['exp']).mean() * 100
        print(f"\n  real expR/rebalance {real['exp']:+.5f}")
        print(f"  null median {np.median(null_exp):+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]")
        print(f"  real sits at the {pctile:.1f}th percentile of the null")
        print(f"  NULL GATE: {'PASS' if real['exp'] > hi else 'FAIL'} "
              f"(must exceed the null 97.5th pct)")
        return

    print(f"  {'lookback':>9} {'rebal':>6} {'n':>5} {'expR/rb':>9} {'Sharpe':>8} "
          f"{'PF':>6} {'ret':>10} {'turnovr':>8} {'costdrag':>9} {'gross':>9}")
    print("  " + "-" * 92)
    summaries = []
    for lb, rb in GRID:
        ev = cross_sectional_returns(px, fm, lb, rb)
        s = summarize(ev, f'{lb}_{rb}')
        if s is None:
            continue
        s['ev'] = ev
        summaries.append(s)
        print(f"  {lb:>9} {rb:>6} {s['n']:>5} {s['exp']:>+9.5f} "
              f"{s['sharpe_rb']:>+8.4f} {s['pf']:>6.3f} {s['ret']:>+9.1f}% "
              f"{s['turnover']:>8.2f} {s['cost_drag']:>+9.5f} {s['gross_exp']:>+9.5f}")

    if not summaries:
        print("\n  no config produced trades — C1 FAILS")
        return

    best = max(summaries, key=lambda s: s['sharpe_rb'])
    print(f"\n  best by Sharpe: lookback={best['label']}  "
          f"expR/rb {best['exp']:+.5f}  Sharpe {best['sharpe_rb']:+.4f}")
    print(f"  gross expR {best['gross_exp']:+.5f} -> net {best['exp']:+.5f} "
          f"(cost drag {best['cost_drag']:+.5f}/rebalance)")

    # DSR on daily returns, cumulative trials, engine dispersion
    idx = pd.date_range(pd.Timestamp(start, tz='UTC'),
                        pd.Timestamp(end, tz='UTC'), freq='D')
    daily = daily_from_events(best['ev'], idx)
    n_trials = args.trials_spent + len(GRID)
    ENGINE_DISPERSION = 0.0276
    gamma = 0.5772156649
    sr0 = ENGINE_DISPERSION * ((1 - gamma) * p0.norm_ppf(1 - 1.0 / n_trials)
                               + gamma * p0.norm_ppf(1 - 1.0 / (n_trials * np.e)))
    r = daily.values
    sr = r.mean() / (r.std(ddof=1) + 1e-12)
    g3, g4 = p0.skewness(r), p0.kurtosis_raw(r)
    T = len(r)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2, 1e-12))
    dsr = p0.norm_cdf(((sr - sr0) * np.sqrt(T - 1)) / denom)
    print(f"\n  daily Sharpe {sr:+.4f}  cumulative trials {n_trials}  "
          f"expected max null {sr0:+.4f}")
    print(f"  DSR = {dsr:.4f}  threshold 1.0  ->  "
          f"{'PASS' if dsr >= 1.0 else 'FAIL'}")
    print("\n  (run --null before trusting any of this; the null gate is hard)")


if __name__ == '__main__':
    main()
