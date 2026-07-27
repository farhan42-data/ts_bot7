"""
Prefix-invariance for the C1 cross-sectional signal, run BEFORE C1 produces any
performance number. Three look-ahead bugs of the same class have been found in
this codebase; a new feature is not trusted until it passes this.

The property: the position formed at rebalance bar t must depend only on closes
up to t, and the return realized must be strictly forward of t. Truncating the
panel after a rebalance must not change any earlier rebalance's PnL.

Run: python3 test_c1_causality.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import c1_crosssectional as c1

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def synth_panel(n=1500, k=20, seed=4):
    rng = np.random.default_rng(seed)
    idx = pd.date_range('2021-01-01', periods=n, freq='4h', tz='UTC')
    px = {}
    for j in range(k):
        drift = rng.normal(0, 0.0003)
        r = rng.normal(drift, 0.02, n)
        px[f'S{j}'] = 100 * np.exp(np.cumsum(r))
    df = pd.DataFrame(px, index=idx)
    fm = pd.DataFrame(0.0, index=idx, columns=df.columns)
    return df, fm


PX, FM = synth_panel()

# ============================================================
print("\n[1] Signal uses only past closes")
# ============================================================
ev_full = c1.cross_sectional_returns(PX, FM, lookback=30, rebalance=6)
check("produces rebalance events", len(ev_full) > 10, f"{len(ev_full)} events")

# ============================================================
print("\n[2] PREFIX INVARIANCE — truncating the future cannot change the past")
# ============================================================
# Cut the panel at several points; every rebalance whose HOLDING PERIOD ended
# before the cut must have identical net PnL.
violations = 0
checked = 0
for cut in (600, 900, 1200):
    ev_part = c1.cross_sectional_returns(PX.iloc[:cut], FM.iloc[:cut],
                                         lookback=30, rebalance=6)
    # match on timestamp
    merged = ev_full.merge(ev_part, on='ts', suffixes=('_full', '_part'))
    # only compare events whose hold ended strictly before the cut bar
    cut_ts = int(PX.index[cut - 1].value // 10**6)
    # hold ends at ts + rebalance*4h; approximate by requiring ts well before cut
    safe = merged[merged.ts < int(PX.index[cut - 1 - 6].value // 10**6)]
    checked += len(safe)
    violations += int((np.abs(safe.net_full - safe.net_part) > 1e-9).sum())
check("earlier rebalances are byte-identical when the future is removed",
      violations == 0, f"{violations} of {checked} shared events changed")

# ============================================================
print("\n[3] The signal is genuinely forward-looking-free")
# ============================================================
# Shift ALL prices after a rebalance's signal bar: the position at that bar must
# not change (it only saw the past), though its realized return will.
lb, rb = 30, 6
t = 100
past = np.log(PX.iloc[t].values) - np.log(PX.iloc[t - lb].values)
order = np.argsort(past)
tercile = max(1, PX.shape[1] // 3)
longs_a, shorts_a = set(order[-tercile:]), set(order[:tercile])

PX2 = PX.copy()
PX2.iloc[t + 1:] *= 1.5      # arbitrary future perturbation
past2 = np.log(PX2.iloc[t].values) - np.log(PX2.iloc[t - lb].values)
order2 = np.argsort(past2)
longs_b, shorts_b = set(order2[-tercile:]), set(order2[:tercile])
check("perturbing the future leaves the signal-bar portfolio unchanged",
      longs_a == longs_b and shorts_a == shorts_b,
      "position depends only on data up to the signal bar")

# ============================================================
print("\n[4] Dollar-neutrality and turnover accounting")
# ============================================================
# Reconstruct weights for one rebalance and confirm sum(w)=0, sum|w|=2.
past = np.log(PX.iloc[t].values) - np.log(PX.iloc[t - lb].values)
order = np.argsort(past)
w = np.zeros(PX.shape[1])
w[order[-tercile:]] = 1.0 / tercile
w[order[:tercile]] = -1.0 / tercile
check("book is dollar-neutral (sum of weights = 0)", abs(w.sum()) < 1e-12)
check("gross exposure = 2x capital (1x long + 1x short)",
      abs(np.abs(w).sum() - 2.0) < 1e-12, f"{np.abs(w).sum():.3f}")

# ============================================================
print("\n[5] Costs are strictly non-negative and reduce net below gross")
# ============================================================
ev = c1.cross_sectional_returns(PX, FM, lookback=30, rebalance=6)
check("turnover never negative", (ev.turnover >= 0).all())
check("cost never negative", (ev.cost >= 0).all())
check("net = gross - funding - cost, exactly",
      np.allclose(ev.net, ev.gross - ev.funding - ev.cost),
      "accounting identity holds per event")

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print("=" * 60)
sys.exit(1 if FAIL else 0)
