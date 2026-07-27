"""
Phase 0 — does the edge exist?

Three tests, run before any optimisation is built on top of the system:

  1. Leave-one-out across symbols. Separates CONCENTRATION (one asset carries
     the result) from FRAGILITY (any removal collapses it).
  2. Block bootstrap of portfolio expectancy. Trades overlap and cluster, so an
     iid bootstrap would understate the interval; blocks preserve local
     dependence. Reports 95% intervals on per-trade R and terminal equity.
  3. Deflated Sharpe Ratio, adjusting the observed Sharpe for the number of
     configurations actually tried. (PBO/CSCV lives in pbo_analysis.py, which
     needs a trial grid rather than a single run.)

Venue: ~46% of generated trades are SHORT, which spot cannot execute. Only two
configurations are coherent, and both are reported:
    spot-long   — spot, longs only
    futures-all — futures 3x, both directions

Usage: python3 phase0_validation.py [--tag shipped]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math

import numpy as np
import pandas as pd

from config import StrategyConfig
import portfolio_backtest as pb

CACHE = 'cache'
SYMBOLS = pb.DEFAULT_SYMBOLS


# --- normal CDF/quantile and moments, so this module needs no scipy ---
def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p):
    """Acklam's inverse-normal approximation; |error| < 1.15e-9."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > ph:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def skewness(x):
    x = np.asarray(x, float)
    m = x.mean()
    s = x.std(ddof=0)
    return float(((x - m) ** 3).mean() / (s ** 3 + 1e-300))


def kurtosis_raw(x):
    """Non-excess (Pearson) kurtosis, matching scipy's fisher=False."""
    x = np.asarray(x, float)
    m = x.mean()
    s = x.std(ddof=0)
    return float(((x - m) ** 4).mean() / (s ** 4 + 1e-300))


def load_cache(tag):
    path = os.path.join(CACHE, f'candidates_{tag}.parquet')
    if not os.path.exists(path):
        sys.exit(f"missing {path} — run build_candidates.py --tag {tag} first")
    return pd.read_parquet(path)


def venue_cfg(venue):
    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    if venue == 'futures-all':
        cfg.execution_mode = 'futures'
    else:
        cfg.execution_mode = 'spot'
    return cfg


def select(df, venue, exclude=None):
    d = df
    if venue == 'spot-long':
        d = d[d.direction == 'LONG']
    if exclude:
        d = d[d.symbol != exclude]
    return d.to_dict('records')


def run(df, venue, exclude=None, max_concurrent=8):
    cfg = venue_cfg(venue)
    cands = select(df, venue, exclude)
    return pb.simulate(cands, cfg, start=500.0, max_concurrent=max_concurrent,
                       min_notional=5.0), cfg


# ============================================================
def leave_one_out(df, venue):
    print(f"\n{'='*100}")
    print(f"  [1] LEAVE-ONE-OUT — {venue}")
    print(f"{'='*100}")
    full, _ = run(df, venue)
    print(f"  {'excluded':<12} {'ret':>10} {'DD':>8} {'n':>6} {'PF':>6} "
          f"{'expR':>8} {'neg yrs':>8}")

    def yr_neg(r):
        rows = pb.per_year(r)
        return sum(1 for x in rows if x['pnl'] < 0), len(rows)

    neg, tot = yr_neg(full)
    print(f"  {'none (all 7)':<12} {full['ret']:>+9.1f}% {full['mdd']:>7.1f}% "
          f"{full['n']:>6d} {full['pf']:>6.2f} "
          f"{np.mean([x['realized_r'] for x in full['recs']]):>+8.3f} {neg}/{tot:>6}")
    print("  " + "-" * 82)

    out = []
    for s in SYMBOLS:
        r, _ = run(df, venue, exclude=s)
        if r['n'] == 0:
            continue
        neg, tot = yr_neg(r)
        expR = np.mean([x['realized_r'] for x in r['recs']])
        out.append((s, r, expR, neg, tot))
        print(f"  -{s:<11} {r['ret']:>+9.1f}% {r['mdd']:>7.1f}% {r['n']:>6d} "
              f"{r['pf']:>6.2f} {expR:>+8.3f} {neg}/{tot:>6}")

    pfs = [x[1]['pf'] for x in out]
    print(f"\n  PF across exclusions: min {min(pfs):.2f}  median "
          f"{np.median(pfs):.2f}  max {max(pfs):.2f}  (full {full['pf']:.2f})")
    worst = min(out, key=lambda x: x[1]['pf'])
    print(f"  Largest single-symbol dependence: removing {worst[0]} -> "
          f"PF {worst[1]['pf']:.2f} ({worst[1]['ret']:+.1f}%)")
    below_1 = sum(1 for p in pfs if p < 1.0)
    rets = [x[1]['ret'] for x in out]
    spread = max(rets) / max(min(rets), 1e-9) if min(rets) > 0 else float('inf')
    print(f"  Exclusions leaving PF < 1.00: {below_1}/{len(pfs)}")
    print(f"  Return spread across exclusions: {min(rets):+.1f}% .. {max(rets):+.1f}%"
          f"  (ratio {spread:.1f}x)")

    # PF stability and return stability answer different questions. PF near 1
    # everywhere means the per-trade edge is diffuse and small; a wide return
    # spread on top of stable PF means the headline number is a COMPOUNDING
    # artifact of whichever symbol trended hardest, not a concentrated edge.
    if below_1 >= 3:
        print("  READ: FRAGILE — the result does not survive routine removals")
    elif max(pfs) - min(pfs) < 0.10 and min(pfs) > 1.0:
        print("  READ: DIFFUSE — the per-trade edge is present in every subset "
              "but uniformly small.")
        if spread > 5:
            print("        Returns nonetheless vary "
                  f"{spread:.0f}x across exclusions, so the headline figure is a "
                  "compounding artifact, not a concentrated edge.")
    else:
        print("  READ: CONCENTRATED — profit factor depends on specific assets")
    return full, out


# ============================================================
def block_bootstrap(full, n_boot=10000, block=25, seed=1):
    """
    Circular block bootstrap over the realised trade sequence.

    Resamples contiguous blocks so clustering and overlap survive resampling.
    Terminal equity is recompounded from each trade's return on the balance it
    was actually sized against, which holds the realised sizing behaviour fixed
    rather than assuming a constant fraction.
    """
    recs = full['recs']
    n = len(recs)
    R = np.array([x['realized_r'] for x in recs], float)
    pnl = np.array([x['pnl'] for x in recs], float)
    bal_after = np.array([x['bal'] for x in recs], float)
    bal_before = bal_after - pnl
    ret_frac = pnl / np.maximum(bal_before, 1e-9)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]

    boot_R = R[idx].mean(axis=1)
    boot_eq = np.exp(np.log1p(np.clip(ret_frac[idx], -0.99, None)).sum(axis=1)) * 500.0
    return boot_R, boot_eq, R, ret_frac


def report_bootstrap(full, venue, n_boot=10000):
    print(f"\n{'='*100}")
    print(f"  [2] BLOCK BOOTSTRAP — {venue}  ({n_boot:,} resamples)")
    print(f"{'='*100}")
    for block in (25, 100):
        bR, bE, R, rf = block_bootstrap(full, n_boot=n_boot, block=block)
        lo, hi = np.percentile(bR, [2.5, 97.5])
        elo, ehi = np.percentile(bE, [2.5, 97.5])
        p_neg = (bR <= 0).mean() * 100
        p_loss = (bE < 500.0).mean() * 100
        print(f"  block={block:<4} n={len(R):<6} per-trade R {R.mean():+.4f}  "
              f"95% CI [{lo:+.4f}, {hi:+.4f}]   P(expR<=0) {p_neg:5.1f}%")
        print(f"{'':14}terminal equity ${np.median(bE):>8.0f}  "
              f"95% CI [${elo:.0f}, ${ehi:.0f}]   P(loss) {p_loss:5.1f}%")
        if lo > 0:
            print(f"{'':14}-> expectancy CI excludes zero at block={block}")
        else:
            print(f"{'':14}-> expectancy NOT distinguishable from zero at block={block}")
    return bR, bE


# ============================================================
def deflated_sharpe(returns, n_trials, trial_sharpes=None):
    """
    Bailey & Lopez de Prado Deflated Sharpe Ratio.

    Corrects the observed Sharpe for (a) the number of configurations tried,
    (b) non-normal returns. Returns the probability the true Sharpe exceeds
    zero given the selection process.
    """
    r = np.asarray(returns, float)
    T = len(r)
    sr = r.mean() / (r.std(ddof=1) + 1e-12)
    g3 = skewness(r)
    g4 = kurtosis_raw(r)

    # Expected maximum Sharpe under the null, across n_trials independent trials.
    #
    # sr0 requires the dispersion of Sharpe ACROSS TRIALS. Without a trial grid
    # there is no such quantity, and the fallback below (the standard error of a
    # single Sharpe estimate) is NOT a substitute — it is far smaller, which
    # deflates sr0 and inflates DSR. Results computed via the fallback are not
    # trustworthy; use pbo_analysis.deflated_sharpe_from_matrix, which measures
    # the real across-trial dispersion.
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        v = np.std(trial_sharpes, ddof=1)
    else:
        v = r.std(ddof=1) / np.sqrt(T)      # PLACEHOLDER — see note above
    e = np.e
    gamma = 0.5772156649
    N = max(int(n_trials), 2)
    sr0 = v * ((1 - gamma) * norm_ppf(1 - 1.0 / N)
               + gamma * norm_ppf(1 - 1.0 / (N * e)))

    denom = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4.0 * sr ** 2, 1e-12))
    dsr = norm_cdf(((sr - sr0) * np.sqrt(T - 1)) / denom)
    return dict(sr=sr, sr0=sr0, dsr=dsr, skew=g3, kurt=g4, T=T, n_trials=N)


def report_dsr(full, venue, n_trials, trial_sharpes=None):
    print(f"\n{'='*100}")
    print(f"  [3] DEFLATED SHARPE — {venue}  (n_trials={n_trials})")
    print(f"{'='*100}")
    R = np.array([x['realized_r'] for x in full['recs']], float)
    d = deflated_sharpe(R, n_trials, trial_sharpes)
    print(f"  per-trade Sharpe (R units)  {d['sr']:+.4f}   skew {d['skew']:+.2f}  "
          f"kurtosis {d['kurt']:.2f}  T={d['T']}")
    print(f"  expected max Sharpe under null across {d['n_trials']} trials  "
          f"{d['sr0']:+.4f}")
    print(f"  DEFLATED SHARPE (P[true SR > 0] after selection): {d['dsr']:.4f}")
    if trial_sharpes is None:
        print("  !! computed with the PLACEHOLDER dispersion and with T = trade")
        print("  !! count, which treats overlapping concurrent trades as")
        print("  !! independent. Both errors push DSR UP. Treat pbo_analysis.py")
        print("  !! (daily returns, measured across-trial dispersion) as the")
        print("  !! authoritative figure.")
    elif d['dsr'] > 0.95:
        print("  -> survives the multiple-testing correction at 95%")
    else:
        print("  -> DOES NOT survive the multiple-testing correction at 95%")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='shipped')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--trials', type=int, default=30,
                    help='selective configurations tried (excludes bug fixes)')
    args = ap.parse_args()

    df = load_cache(args.tag)
    print(f"loaded {len(df):,} candidates, {df.symbol.nunique()} symbols, "
          f"{pd.to_datetime(df.entry_ts, unit='ms', utc=True).min().date()} -> "
          f"{pd.to_datetime(df.entry_ts, unit='ms', utc=True).max().date()}")
    longs = (df.direction == 'LONG').mean() * 100
    print(f"direction mix: {longs:.1f}% LONG / {100-longs:.1f}% SHORT "
          f"(shorts are not executable on spot)")

    results = {}
    for venue in ('spot-long', 'futures-all'):
        full, loo = leave_one_out(df, venue)
        report_bootstrap(full, venue, n_boot=args.boot)
        report_dsr(full, venue, args.trials)
        results[venue] = full
    return results


if __name__ == '__main__':
    main()
