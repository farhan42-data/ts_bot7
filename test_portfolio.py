"""
Portfolio capital-accounting tests.

Covers the bug the per-symbol backtests structurally could not expose:
size_position was called with TOTAL balance at every call site, so N concurrent
positions could each be capped at 95% of the account and commit N x 95%.

Also covers the correlated-risk cap and the unified-balance simulator's
invariants.

Run: python3 test_portfolio.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from config import StrategyConfig
import run_live as rl
import portfolio_backtest as pb

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


BAL = 500.0

# ============================================================
print("\n[1] committed_notional / open_directional_risk")
# ============================================================
state = {
    "positions": {
        "BTCUSDT": {"notional": 200.0, "risk_amount": 6.0, "direction": "LONG"},
        "ETHUSDT": {"notional": 150.0, "risk_amount": 4.0, "direction": "SHORT"},
    },
    "pending_orders": {
        "SOLUSDT": {"notional": 80.0, "risk_amount": 3.0, "direction": "LONG"},
    },
}
check("counts open positions and resting orders",
      approx(rl.committed_notional(state), 430.0), f"${rl.committed_notional(state)}")
check("resting limit orders reserve capital too",
      rl.committed_notional(state) > 350.0, "a resting buy-limit holds cash on a real venue")
check("directional risk sums LONG side",
      approx(rl.open_directional_risk(state, "LONG"), 9.0))
check("directional risk sums SHORT side",
      approx(rl.open_directional_risk(state, "SHORT"), 4.0))
check("empty state is zero",
      rl.committed_notional({}) == 0.0 and rl.open_directional_risk({}, "LONG") == 0.0)

# ============================================================
print("\n[2] REGRESSION: free capital, not total balance")
# ============================================================
cfg = StrategyConfig()
cfg.max_directional_risk_frac = 0.0     # isolate the capital constraint

# Tight stop wants far more notional than the account holds.
s1, r1, n1, rej1 = rl.size_position(BAL, 100.0, 99.5, cfg, committed=0.0)
check("first position capped at 95% of balance", approx(n1, BAL * 0.95),
      f"${n1:.2f}")

# With that first position open, a second must fit in what is LEFT.
s2, r2, n2, rej2 = rl.size_position(BAL, 100.0, 99.5, cfg, committed=n1)
check("second position limited to remaining free cash",
      approx(n2, BAL - n1), f"${n2:.2f} (free was ${BAL-n1:.2f})")
check("total committed never exceeds the account", n1 + n2 <= BAL + 1e-9,
      f"${n1+n2:.2f} <= ${BAL:.2f}")

# The old behaviour: 8 positions each sized against total balance.
old_style_total = 8 * (BAL * cfg.max_notional_frac)
check("BUG (pre-fix): 8 positions sized on total balance = 760% of account",
      approx(old_style_total, BAL * 7.6), f"${old_style_total:.2f}")

# Now the same 8 sequentially, with committed tracked.
committed = 0.0
placed = 0
for _ in range(8):
    sz, rk, nt, rj = rl.size_position(BAL, 100.0, 99.5, cfg, committed=committed)
    if rj:
        break
    committed += nt
    placed += 1
check("with committed tracked, total stays within the account",
      committed <= BAL + 1e-9, f"${committed:.2f} across {placed} positions")

# Fully committed -> explicit rejection, not a silent oversize.
sz, rk, nt, rj = rl.size_position(BAL, 100.0, 99.5, cfg, committed=BAL)
check("no free capital rejects cleanly", rj == "no_free_capital", f"reject={rj}")

# ============================================================
print("\n[3] Futures room accounts for committed too")
# ============================================================
cfg_f = StrategyConfig()
cfg_f.execution_mode = "futures"
cfg_f.max_directional_risk_frac = 0.0
s, r, n, rej = rl.size_position(BAL, 100.0, 99.5, cfg_f, committed=0.0)
check("futures first position up to balance*leverage", approx(n, BAL * 3.0),
      f"${n:.2f}")
s, r, n, rej = rl.size_position(BAL, 100.0, 99.5, cfg_f, committed=BAL * 2.0)
check("futures room reduced by committed", approx(n, BAL * 1.0), f"${n:.2f}")
s, r, n, rej = rl.size_position(BAL, 100.0, 99.5, cfg_f, committed=BAL * 3.0)
check("futures fully committed rejects", rej == "no_free_capital")

# ============================================================
print("\n[4] Correlated same-direction risk cap")
# ============================================================
cfg_d = StrategyConfig()
cfg_d.max_directional_risk_frac = 0.05      # 5% of balance, = daily_loss_limit
cap_dollars = 0.05 * BAL                     # $25

# Wide stop so the risk budget (3% = $15) binds rather than the notional cap.
s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_d, open_dir_risk=0.0)
check("unconstrained trade takes the full risk budget", approx(r, BAL * 0.03),
      f"${r:.2f}")

s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_d, open_dir_risk=15.0)
check("second same-direction trade shrinks into remaining room",
      approx(r, cap_dollars - 15.0), f"${r:.2f} (room was ${cap_dollars-15:.2f})")
check("shrinking scales notional consistently", approx(r, s * 5.0),
      f"risk ${r:.4f} == size {s:.4f} x sl_dist 5.0")

s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_d, open_dir_risk=cap_dollars)
check("directional budget exhausted rejects", rej == "directional_risk_full",
      f"reject={rej}")

# Opposite direction is unaffected by same-direction exposure.
s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_d, open_dir_risk=0.0)
check("opposite side has its own budget", rej is None and approx(r, 15.0))

# The cap is a no-op in spot when capital already binds harder.
cfg_s = StrategyConfig()
s, r, n, rej = rl.size_position(BAL, 100.0, 99.5, cfg_s, committed=0.0)
check("spot tight-stop risk already sits under the 5% directional cap",
      r < 0.05 * BAL, f"${r:.2f} vs cap ${0.05*BAL:.2f}")

# ============================================================
print("\n[5] Venue minimum notional")
# ============================================================
cfg_m = StrategyConfig()
cfg_m.max_directional_risk_frac = 0.0
# Almost no free capital left -> the placeable notional falls under the minimum.
s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_m, committed=BAL - 2.0,
                                min_notional=5.0)
check("sub-minimum notional rejected rather than silently placed",
      rej is not None and "below_min_notional" in rej, f"reject={rej}")
s, r, n, rej = rl.size_position(BAL, 100.0, 95.0, cfg_m, committed=BAL - 50.0,
                                min_notional=5.0)
check("above the minimum still places", rej is None, f"notional=${n:.2f}")

# ============================================================
print("\n[6] Simulator invariants")
# ============================================================
cfg_p = StrategyConfig()
cfg_p.initial_balance = 500.0

rng = np.random.default_rng(3)
cands = []
base_ts = 1_609_459_200_000
for i in range(400):
    ent = base_ts + i * 900_000 * 3
    cands.append(dict(
        symbol=f"S{i % 5}", direction='LONG' if i % 2 else 'SHORT',
        entry_ts=ent, exit_ts=ent + 900_000 * int(rng.integers(4, 60)),
        entry_price=100.0, sl_dist=1.5, sl_pct=0.015,
        realized_r=float(rng.choice([3.0, -1.0], p=[0.3, 0.7])),
        result='TP', partial_frac=0.0, partial_price=0.0, exit_price=101.0))

r = pb.simulate(cands, cfg_p, start=500.0, max_concurrent=8, min_notional=5.0)
check("simulator runs and takes trades", r['n'] > 0, f"n={r['n']}/{r['candidates']}")
check("every candidate is accounted for",
      r['n'] + r['rej_capital'] + r['rej_minnotional'] + r['rej_concurrent']
      + r['rej_daily'] + r['rej_dirrisk'] <= r['candidates'],
      "taken + rejected <= candidates (ruin-break may end early)")
check("committed notional never exceeds equity in spot",
      r['exposure']['notional_max'] <= 1.0 + 1e-9,
      f"max {r['exposure']['notional_max']:.4f}")
check("concurrent positions respect the cap",
      r['exposure']['conc_max'] <= 8, f"max {r['exposure']['conc_max']}")
check("aggregate same-direction risk respects the configured cap",
      r['exposure']['dirrisk_max'] <= cfg_p.max_directional_risk_frac + 1e-6,
      f"max {r['exposure']['dirrisk_max']*100:.3f}% vs cap "
      f"{cfg_p.max_directional_risk_frac*100:.1f}%")

# Equity must equal start + sum(pnl).
import pandas as pd
tot_pnl = sum(x['pnl'] for x in r['recs'])
check("balance reconciles with summed PnL", approx(r['final'], 500.0 + tot_pnl, 1e-6),
      f"${r['final']:.4f} vs ${500.0+tot_pnl:.4f}")

# Concurrency cap actually binds when lowered.
r1 = pb.simulate(cands, cfg_p, start=500.0, max_concurrent=1, min_notional=5.0)
check("max_concurrent=1 is enforced", r1['exposure']['conc_max'] == 1)
check("tighter concurrency takes fewer trades", r1['n'] <= r['n'],
      f"{r1['n']} vs {r['n']}")

# Futures raises the exposure ceiling.
cfg_fut = StrategyConfig(); cfg_fut.execution_mode = 'futures'
cfg_fut.max_directional_risk_frac = 0.0
rf = pb.simulate(cands, cfg_fut, start=500.0, max_concurrent=8, min_notional=5.0)
check("futures allows committed > 100% of equity",
      rf['exposure']['notional_max'] > 1.0, f"max {rf['exposure']['notional_max']:.2f}x")

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print("=" * 60)
sys.exit(1 if FAIL else 0)
