"""
Workstream B — structural targets. Budget: 6 trials, pre-registered.

Hypothesis: Turtle Soup's thesis, that price sweeps liquidity and then runs to the
NEAREST opposing pool, has never executed. The swept-flag bug hid ~97% of levels;
with that fixed, target selection still prefers whichever level sits closest to
the fixed 3R, so R stays ~3. Selecting the nearest pool makes R structurally
determined by measured distance (median 0.90R).

Grid, exactly 6, no follow-up:
    min_risk_reward in {0.5, 1.0, 1.5}  x  partial_exit in {on, off}
Everything else frozen. liq_target_mode='nearest' throughout — that is the
hypothesis mechanism, not a swept parameter.

Data: perp klines, futures 1x, funding on, full A3 cost model, risk 0.5%,
7 symbols. Train/inspect 2021-01-01 -> 2024-12-31. HELD OUT 2025-01-01 ->
2026-01-31, evaluated exactly once at the end.

Break-even WR at 0.9R is 52.6% against 26.6% realised at 3R, so this is expected
to be a structurally different system. Win rate, expectancy and per-year results
are reported regardless of whether the threshold is met.

Usage:
    python3 b_structural.py --phase train
    python3 b_structural.py --phase holdout      # run ONCE, at the end
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig
import portfolio_backtest as pb
import phase0_validation as p0

TRAIN = ('2021-01-01', '2024-12-31')
HOLDOUT = ('2025-01-01', '2026-01-31')

GRID = [(mr, pe) for mr in (0.5, 1.0, 1.5) for pe in (True, False)]


def make_cfg(min_rr, partial_on):
    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    cfg.execution_mode = 'futures'
    cfg.risk_per_trade = 0.005              # pre-registered
    cfg.liq_target_mode = 'nearest'         # the hypothesis mechanism
    cfg.min_risk_reward = min_rr
    cfg.partial_exit_r = 1.0 if partial_on else 0.0
    cfg.breakeven_after_partial = False
    return cfg


def run_one(min_rr, partial_on, start, end, symbols):
    cfg = make_cfg(min_rr, partial_on)
    cands = []
    for s in symbols:
        cands.extend(pb.load_candidates(s, cfg, start, end, suffix='_perp'))
    if not cands:
        return None, None, cfg
    r = pb.simulate(cands, cfg, start=500.0, max_concurrent=8, min_notional=5.0,
                    funding=True, leverage=1.0)
    return r, pd.DataFrame(cands), cfg


def daily_series(recs, index):
    if not recs:
        return pd.Series(0.0, index=index)
    d = pd.DataFrame(recs)
    d['bal_before'] = d['bal'] - d['pnl']
    d['r'] = d['pnl'] / d['bal_before'].clip(lower=1e-9)
    d['day'] = pd.to_datetime(d['ts'], unit='ms', utc=True).dt.floor('D')
    return d.groupby('day')['r'].sum().reindex(index, fill_value=0.0)


def sharpe(x):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return float(x.mean() / s) if s > 1e-12 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', default='train', choices=['train', 'holdout'])
    ap.add_argument('--symbols', nargs='+', default=pb.DEFAULT_SYMBOLS)
    ap.add_argument('--trials-spent', type=int, default=46,
                    help='cumulative selective trials BEFORE this workstream')
    args = ap.parse_args()

    start, end = TRAIN if args.phase == 'train' else HOLDOUT
    print(f"WORKSTREAM B — {args.phase.upper()}  {start} -> {end}")
    print(f"  liq_target_mode=nearest, risk 0.5%, futures 1x, funding on, "
          f"A3 costs on, {len(args.symbols)} symbols")
    print(f"  grid: min_risk_reward x partial_exit = {len(GRID)} configs\n")

    print(f"  {'min_rr':>7} {'partial':>8} {'n':>6} {'medR':>7} {'WR%':>6} "
          f"{'expR':>8} {'PF':>6} {'ret':>10} {'DD':>8}")
    print("  " + "-" * 76)

    rows = []
    for min_rr, pe in GRID:
        r, cdf, cfg = run_one(min_rr, pe, start, end, args.symbols)
        if r is None or r['n'] == 0:
            print(f"  {min_rr:>7.1f} {str(pe):>8} {'0':>6}  (no trades)")
            continue
        d = pd.DataFrame(r['recs'])
        expR = float(d.realized_r.mean())
        wr = float((d.realized_r > 0).mean() * 100)
        med_r = float(cdf.realized_r.abs().median())
        # Target R actually used, from the candidate set
        rows.append(dict(min_rr=min_rr, partial=pe, n=r['n'], expR=expR, wr=wr,
                         pf=r['pf'], ret=r['ret'], mdd=r['mdd'], recs=r['recs'],
                         med_r=med_r))
        print(f"  {min_rr:>7.1f} {str(pe):>8} {r['n']:>6} {med_r:>7.2f} "
              f"{wr:>5.1f}% {expR:>+8.4f} {r['pf']:>6.3f} {r['ret']:>+9.1f}% "
              f"{r['mdd']:>7.1f}%")

    if not rows:
        print("\n  no configuration produced trades — B FAILS on its own terms")
        return

    # --- DSR at the cumulative trial count ---
    n_trials = args.trials_spent + len(GRID)
    idx = pd.date_range(pd.Timestamp(start, tz='UTC'),
                        pd.Timestamp(end, tz='UTC'), freq='D')
    M = pd.DataFrame({f"{r['min_rr']}_{r['partial']}": daily_series(r['recs'], idx)
                      for r in rows})
    trial_sr = np.array([sharpe(M[c].values) for c in M.columns])
    best_col = max(M.columns, key=lambda c: sharpe(M[c].values))
    best = [r for r in rows
            if f"{r['min_rr']}_{r['partial']}" == best_col][0]

    # Engine-level dispersion, per the ledger rule — never the sim-level one.
    ENGINE_DISPERSION = 0.0276
    d = p0.deflated_sharpe(M[best_col].values, n_trials,
                           trial_sharpes=np.full(2, 0.0))
    # recompute sr0 with the mandated dispersion
    gamma = 0.5772156649
    sr0 = ENGINE_DISPERSION * ((1 - gamma) * p0.norm_ppf(1 - 1.0 / n_trials)
                               + gamma * p0.norm_ppf(1 - 1.0 / (n_trials * np.e)))
    r_best = M[best_col].values
    sr = sharpe(r_best)
    g3, g4 = p0.skewness(r_best), p0.kurtosis_raw(r_best)
    T = len(r_best)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2, 1e-12))
    dsr = p0.norm_cdf(((sr - sr0) * np.sqrt(T - 1)) / denom)

    print(f"\n  best config: {best_col}  (min_rr={best['min_rr']}, "
          f"partial={best['partial']})")
    print(f"  daily Sharpe {sr:+.4f}   trial dispersion across B "
          f"{trial_sr.std(ddof=1):.4f} (engine estimate {ENGINE_DISPERSION} used)")
    print(f"  cumulative trials {n_trials}  ->  expected max Sharpe under null "
          f"{sr0:+.4f}")
    print(f"  DSR = {dsr:.4f}   threshold 1.0  ->  "
          f"{'PASS' if dsr >= 1.0 else 'FAIL'}")

    out = f'cache/b_{args.phase}.json'
    os.makedirs('cache', exist_ok=True)
    with open(out, 'w') as f:
        json.dump({k: (v if k != 'recs' else None)
                   for r in rows for k, v in [('cfg', f"{r['min_rr']}_{r['partial']}")]}
                  | {'summary': [{k: v for k, v in r.items() if k != 'recs'}
                                 for r in rows],
                     'best': best_col, 'sr': sr, 'sr0': sr0, 'dsr': dsr,
                     'n_trials': n_trials}, f, indent=2)
    print(f"\n  wrote {out}")


if __name__ == '__main__':
    main()
