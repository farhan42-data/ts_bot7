"""
Phase 0 re-run under futures mechanics with funding: isolated funding cost,
then PBO/CSCV and Deflated Sharpe over the trial grid.

Trial design
------------
Engine-level variants (partial config, entry model, HTF) each need their own
engine pass and were measured in pbo_analysis.py. Sim-level variants (risk,
leverage, directional cap) reuse one cached candidate set, so a wide grid is
cheap. The DSR trial count below spans BOTH grids, because selection pressure
was applied across both.

Usage: python3 futures_pbo.py [--tag p1]
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig
import portfolio_backtest as pb
import phase0_validation as p0
from pbo_analysis import cscv, sharpe
from phase0_validation import norm_ppf, norm_cdf, skewness, kurtosis_raw

RISKS = [0.005, 0.01, 0.02, 0.03, 0.05]
LEVS = [1.0, 2.0, 3.0]
DIRCAPS = [0.0, 0.05]


def daily_series(recs, index):
    if not recs:
        return pd.Series(0.0, index=index)
    d = pd.DataFrame(recs)
    d['bal_before'] = d['bal'] - d['pnl']
    d['r'] = d['pnl'] / d['bal_before'].clip(lower=1e-9)
    d['day'] = pd.to_datetime(d['ts'], unit='ms', utc=True).dt.floor('D')
    return d.groupby('day')['r'].sum().reindex(index, fill_value=0.0)


def isolated_funding(cands, cfg, leverage):
    """
    Funding cost measured on a FIXED trade set.

    Running the simulator with funding on changes the equity path, which changes
    which candidates are affordable, so a naive before/after comparison mixes the
    cost with a different trade population. Here the positions are taken from the
    funding-off run and charged afterwards.
    """
    r = pb.simulate(cands, cfg, start=500.0, max_concurrent=8, min_notional=5.0,
                    funding=False, leverage=leverage)
    total = 0.0
    per_r = []
    for rec in r['recs']:
        f = pb.funding_cost(rec['symbol'], rec['dir'], rec['notional'],
                            rec['ts'], rec['exit_ts'])
        total += f
        per_r.append(f / max(rec['risk'], 1e-9))
    return r, total, np.array(per_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='p1')
    ap.add_argument('--slices', type=int, default=16)
    ap.add_argument('--engine-trials', type=int, default=16,
                    help='engine-level configs counted from pbo_analysis')
    args = ap.parse_args()

    df = p0.load_cache(args.tag)
    cands = df.to_dict('records')
    print(f"loaded {len(cands):,} candidates")

    # ---------------------------------------------------------------
    print(f"\n{'='*104}\n  [1] FUNDING COST, ISOLATED ON A FIXED TRADE SET "
          f"(futures 1x)\n{'='*104}")
    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    cfg.execution_mode = 'futures'
    r_off, total_f, per_r = isolated_funding(cands, cfg, 1.0)
    expR = np.mean([x['realized_r'] for x in r_off['recs']])
    print(f"  trades {r_off['n']}   return {r_off['ret']:+.1f}%   PF {r_off['pf']:.3f}"
          f"   expR {expR:+.4f}")
    print(f"  funding on those exact positions: ${total_f:,.2f} total, "
          f"${total_f/max(r_off['n'],1):.4f}/trade")
    print(f"  as a fraction of risk: mean {per_r.mean():+.4f}R  "
          f"median {np.median(per_r):+.4f}R  p95 {np.percentile(per_r,95):+.4f}R")
    print(f"  expR after funding: {expR - per_r.mean():+.4f}  "
          f"({100*per_r.mean()/max(expR,1e-9):.1f}% of the edge consumed)")

    # By direction
    rec = pd.DataFrame(r_off['recs'])
    rec['fund_r'] = per_r
    for d in ('LONG', 'SHORT'):
        g = rec[rec['dir'] == d]
        if len(g):
            print(f"    {d:<6} n={len(g):>5}  funding {g.fund_r.mean():+.4f}R/trade  "
                  f"total ${(g.fund_r*g.risk).sum():>+9.2f}")

    # ---------------------------------------------------------------
    print(f"\n{'='*104}\n  [2] TRIAL GRID (sim-level, funding ON)\n{'='*104}")
    idx = pd.date_range(
        pd.to_datetime(df.entry_ts.min(), unit='ms', utc=True).floor('D'),
        pd.to_datetime(df.exit_ts.max(), unit='ms', utc=True).floor('D'),
        freq='D', tz='UTC')

    cols = {}
    summary = []
    for risk, lev, dc in itertools.product(RISKS, LEVS, DIRCAPS):
        c = StrategyConfig()
        c.initial_balance = 500.0
        c.execution_mode = 'futures'
        c.risk_per_trade = risk
        c.max_leverage = lev
        c.max_directional_risk_frac = dc
        r = pb.simulate(cands, c, start=500.0, max_concurrent=8,
                        min_notional=5.0, funding=True, leverage=lev)
        name = f'r{risk*1000:.0f}_l{lev:.0f}_d{dc*100:.0f}'
        cols[name] = daily_series(r['recs'], idx)
        summary.append((name, r['ret'], r['mdd'], r['pf'], r['n']))
    M = pd.DataFrame(cols, index=idx)
    print(f"  {len(cols)} sim-level trials x {len(idx)} days")
    best_ret = max(summary, key=lambda x: x[1])
    print(f"  best by return: {best_ret[0]}  {best_ret[1]:+.1f}%  "
          f"DD {best_ret[2]:.1f}%  PF {best_ret[3]:.2f}")
    pfs = [s[3] for s in summary]
    print(f"  PF across trials: min {min(pfs):.3f}  median {np.median(pfs):.3f}  "
          f"max {max(pfs):.3f}")

    # ---------------------------------------------------------------
    print(f"\n{'='*104}\n  [3] PBO via CSCV\n{'='*104}")
    pbo, logits, n_splits = cscv(M, S=args.slices)
    print(f"  {M.shape[1]} trials, S={args.slices}, {n_splits:,} splits")
    print(f"  PBO = {pbo:.3f}   median logit {np.median(logits):+.3f}")
    print("  -> " + ("selection is worse than random" if pbo > 0.5 else
                     "substantial overfitting risk" if pbo > 0.25 else
                     "selection carries real information"))

    # ---------------------------------------------------------------
    print(f"\n{'='*104}\n  [4] DEFLATED SHARPE\n{'='*104}")
    trial_sr = np.array([sharpe(M[c].values) for c in M.columns])
    best = M.columns[int(np.argmax(trial_sr))]
    r = M[best].values
    T = len(r)
    sr = sharpe(r)
    v = trial_sr.std(ddof=1)
    gamma = 0.5772156649
    # Trials span BOTH grids: the engine-level configs measured previously and
    # the sim-level grid here. Counting only one understates selection pressure.
    N = M.shape[1] + args.engine_trials
    sr0 = v * ((1 - gamma) * norm_ppf(1 - 1.0 / N)
               + gamma * norm_ppf(1 - 1.0 / (N * np.e)))
    g3, g4 = skewness(r), kurtosis_raw(r)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2, 1e-12))
    dsr = norm_cdf(((sr - sr0) * np.sqrt(T - 1)) / denom)

    print(f"  best trial: {best}   daily Sharpe {sr:+.4f}  "
          f"(skew {g3:+.2f} kurt {g4:.1f} T={T})")
    print(f"  Sharpe dispersion across {M.shape[1]} sim trials: {v:.4f}")
    print(f"  trials counted: {M.shape[1]} sim + {args.engine_trials} engine = {N}")
    print(f"  expected max Sharpe under null: {sr0:+.4f}")
    print(f"  DSR = {dsr:.4f}")
    print("  -> " + ("SURVIVES" if dsr > 0.95 else "DOES NOT SURVIVE")
          + " the multiple-testing correction at 95%")
    print(f"\n  STOPPING RULE: DSR {'>=' if dsr >= 1.0 else '<'} 1.0 -> "
          + ("continue" if dsr >= 1.0 else "STOP"))
    return dsr


if __name__ == '__main__':
    main()
