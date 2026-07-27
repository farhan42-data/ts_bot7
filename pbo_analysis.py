"""
Probability of Backtest Overfitting via Combinatorially Symmetric
Cross-Validation (Bailey, Borwein, Lopez de Prado, Zhu).

Method
------
Build a matrix of daily returns, one column per configuration tried. Split the
calendar into S equal slices. For every way of choosing S/2 slices as in-sample
(C(S, S/2) of them), pick the configuration that looks best in-sample and record
where it ranks out-of-sample. PBO is the share of splits where the in-sample
winner lands in the bottom half out-of-sample.

A high PBO means the selection procedure itself manufactures the result: the
configuration that wins in-sample carries no information about which wins next.

Scope
-----
The grid runs on BTCUSDT, which is where the in-sample/out-of-sample selection
actually happened during development. Symbol-set choice is an ADDITIONAL trial
dimension not captured here, so the PBO reported is a LOWER BOUND on the true
selection pressure.

Usage: python3 pbo_analysis.py [--slices 16]
"""
import argparse
import itertools
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.disable(logging.INFO)

import numpy as np
import pandas as pd

from config import StrategyConfig
import backtest_v9 as bt
from phase0_validation import norm_ppf, norm_cdf, skewness, kurtosis_raw

CACHE = 'cache'

# The configurations actually evaluated during development, as a grid.
# Bug fixes (causal pivots, sizing, realized-R accounting) are NOT trials —
# they were corrections, not selections, and counting them would dilute PBO.
PARTIALS = [
    ('nopart', dict(partial_exit_r=0.0)),
    ('p1keep', dict(partial_exit_r=1.0, partial_exit_frac=0.5,
                    breakeven_after_partial=False)),
    ('p1be',   dict(partial_exit_r=1.0, partial_exit_frac=0.5,
                    breakeven_after_partial=True)),
    ('p15be',  dict(partial_exit_r=1.5, partial_exit_frac=0.5,
                    breakeven_after_partial=True)),
]
ENTRIES = [('mkt', False), ('lim', True)]
HTFS = [('4h', 'data/btcusdt_4hr_2021_2026.csv'),
        ('1h', 'data/btcusdt_1hr_2021_2026.csv')]

START, END = '2021-01-01', '2026-01-31'


def daily_returns(recs, index):
    """Per-trade return on the balance it was sized against, summed by day."""
    if not recs:
        return pd.Series(0.0, index=index)
    df = pd.DataFrame(recs)
    df['bal_before'] = df['bal'] - df['pnl']
    df['r'] = df['pnl'] / df['bal_before'].clip(lower=1e-9)
    df['day'] = pd.to_datetime(df['ts'], unit='ms', utc=True).dt.floor('D')
    s = df.groupby('day')['r'].sum()
    return s.reindex(index, fill_value=0.0)


def build_matrix(slices_out='cache/pbo_matrix.parquet'):
    ltf_all = bt.slice_range(bt.load_bars('data/btcusdt_15m_2021_2026.csv'), START, END)
    index = pd.date_range(ltf_all.timestamp.min().floor('D'),
                          ltf_all.timestamp.max().floor('D'), freq='D', tz='UTC')
    ltf = bt.to_arrays(ltf_all)

    cols = {}
    for (hname, hpath) in HTFS:
        htf = bt.to_arrays(bt.slice_range(bt.load_bars(hpath), START, END))
        for (pname, pov) in PARTIALS:
            for (ename, lim) in ENTRIES:
                cfg = StrategyConfig()
                cfg.initial_balance = 500.0
                cfg.backtest_limit_fills = lim
                for k, v in pov.items():
                    setattr(cfg, k, v)
                trades, _ = bt.run_engine(ltf, htf, cfg)
                r = bt.execute(trades, ltf['ts'], cfg, start=500.0)
                name = f'{hname}_{pname}_{ename}'
                cols[name] = daily_returns(r['recs'], index)
                print(f"  {name:<20} n={r['n']:>5} ret {r['ret']:>+9.1f}% "
                      f"PF {r['pf']:.2f}")
    M = pd.DataFrame(cols, index=index)
    os.makedirs(CACHE, exist_ok=True)
    M.to_parquet(slices_out)
    print(f"  -> {slices_out}  {M.shape[0]} days x {M.shape[1]} trials")
    return M


def sharpe(x):
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return float(x.mean() / s) if s > 1e-12 else 0.0


def cscv(M, S=16):
    """Return (pbo, logits, per-split detail)."""
    n_days, N = M.shape
    per = n_days // S
    blocks = [M.iloc[i * per:(i + 1) * per].values for i in range(S)]

    logits = []
    below = 0
    total = 0
    for combo in itertools.combinations(range(S), S // 2):
        is_idx = list(combo)
        oos_idx = [i for i in range(S) if i not in combo]
        IS = np.vstack([blocks[i] for i in is_idx])
        OOS = np.vstack([blocks[i] for i in oos_idx])

        is_perf = np.array([sharpe(IS[:, j]) for j in range(N)])
        oos_perf = np.array([sharpe(OOS[:, j]) for j in range(N)])
        best = int(np.argmax(is_perf))

        # rank of the IS winner among OOS performances (1 = worst)
        rank = float((oos_perf <= oos_perf[best]).sum())
        w = rank / (N + 1.0)
        w = min(max(w, 1e-6), 1 - 1e-6)
        lg = np.log(w / (1 - w))
        logits.append(lg)
        if lg <= 0:
            below += 1
        total += 1
    return below / total, np.array(logits), total


def deflated_sharpe_from_matrix(M, best_col):
    """DSR using the observed dispersion of Sharpe ACROSS the trials tried."""
    trial_sr = np.array([sharpe(M[c].values) for c in M.columns])
    r = M[best_col].values
    T = len(r)
    sr = sharpe(r)
    v = trial_sr.std(ddof=1)
    gamma = 0.5772156649
    N = len(trial_sr)
    sr0 = v * ((1 - gamma) * norm_ppf(1 - 1.0 / N)
               + gamma * norm_ppf(1 - 1.0 / (N * np.e)))
    g3, g4 = skewness(r), kurtosis_raw(r)
    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2, 1e-12))
    dsr = norm_cdf(((sr - sr0) * np.sqrt(T - 1)) / denom)
    return dict(sr=sr, sr0=sr0, dsr=dsr, n_trials=N, trial_sr=trial_sr,
                skew=g3, kurt=g4, T=T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--slices', type=int, default=16)
    ap.add_argument('--rebuild', action='store_true')
    args = ap.parse_args()

    path = 'cache/pbo_matrix.parquet'
    if args.rebuild or not os.path.exists(path):
        print("building trial matrix (BTCUSDT)…")
        M = build_matrix(path)
    else:
        M = pd.read_parquet(path)
        print(f"loaded {path}: {M.shape[0]} days x {M.shape[1]} trials")

    print(f"\n{'='*90}\n  PBO via CSCV — {M.shape[1]} trials, S={args.slices} slices"
          f"\n{'='*90}")
    pbo, logits, n_splits = cscv(M, S=args.slices)
    print(f"  splits evaluated: {n_splits:,}")
    print(f"  PBO = {pbo:.3f}   (share of splits where the in-sample winner "
          f"ranks in the bottom half out-of-sample)")
    print(f"  median logit {np.median(logits):+.3f}   "
          f"(<=0 means no better than a coin flip)")
    if pbo > 0.5:
        print("  -> selection is WORSE than random: in-sample ranking is "
              "actively misleading")
    elif pbo > 0.25:
        print("  -> substantial overfitting risk")
    else:
        print("  -> selection carries real information")

    best = max(M.columns, key=lambda c: sharpe(M[c].values))
    print(f"\n  best in-sample trial overall: {best}")
    d = deflated_sharpe_from_matrix(M, best)
    print(f"\n{'='*90}\n  DEFLATED SHARPE\n{'='*90}")
    print(f"  daily Sharpe of best trial   {d['sr']:+.4f}  "
          f"(skew {d['skew']:+.2f}, kurtosis {d['kurt']:.1f}, T={d['T']})")
    print(f"  Sharpe dispersion across {d['n_trials']} trials  "
          f"{d['trial_sr'].std(ddof=1):.4f}")
    print(f"  expected max Sharpe under null  {d['sr0']:+.4f}")
    print(f"  DSR (P[true Sharpe > 0] after selection)  {d['dsr']:.4f}")
    print("  -> " + ("survives" if d['dsr'] > 0.95 else "DOES NOT survive")
          + " multiple-testing correction at 95%")

    print(f"\n  trial Sharpes (daily): "
          + ", ".join(f"{c}={sharpe(M[c].values):+.3f}" for c in M.columns))


if __name__ == '__main__':
    main()
