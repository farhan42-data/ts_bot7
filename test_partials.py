"""
Partial-exit / realized-R accounting tests.

Covers the arithmetic that the sweep results depend on, plus the two bugs found
while building it:
  - execute() must size from the stop that existed at ENTRY, because a breakeven
    move mutates trade.stop_loss to equal entry_price (zero-width stop).
  - realized_r must combine the partial slice and the remainder leg.

Run: python3 test_partials.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from config import StrategyConfig
from strategy.turtle_soup import Trade, Direction, StrategyType
import backtest_v9 as bt

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def mk(direction=Direction.LONG, entry=100.0, sl=99.0, rr=3.0, result='TP',
       partial_frac=0.0, partial_price=0.0, moved_be=False, exit_price=None,
       realized=None, bar=10):
    tp = entry + (entry - sl) * rr if direction == Direction.LONG else entry - (sl - entry) * rr
    if exit_price is None:
        exit_price = tp if result == 'TP' else sl
    t = Trade(direction=direction, entry_bar=bar, entry_price=entry, stop_loss=sl,
              take_profit=tp, strategy_type=StrategyType.TURTLE_SOUP)
    t.orig_stop_loss = sl
    t.result = result
    t.exit_price = exit_price
    t.risk_reward = rr
    t.partial_frac = partial_frac
    t.partial_exit_price = partial_price
    t.moved_to_be = moved_be
    r_unit = abs(entry - sl)
    if realized is None:
        r_final = ((exit_price - entry) if direction == Direction.LONG
                   else (entry - exit_price)) / r_unit
        p_r = 0.0
        if partial_frac:
            p_r = ((partial_price - entry) if direction == Direction.LONG
                   else (entry - partial_price)) / r_unit
        realized = partial_frac * p_r + (1 - partial_frac) * r_final
    t.realized_r = realized
    return t


TS = np.arange(200, dtype=np.int64) * 900_000 + 1_600_000_000_000

# ============================================================
print("\n[1] realized_r arithmetic")
# ============================================================
cfg = StrategyConfig()

t = mk(result='TP')
check("no partial, TP -> realized_r == rr", approx(t.realized_r, 3.0), f"{t.realized_r}")

t = mk(result='SL')
check("no partial, SL -> realized_r == -1", approx(t.realized_r, -1.0), f"{t.realized_r}")

t = mk(result='TP', partial_frac=0.5, partial_price=101.0)
check("50% out at +1R then TP -> 0.5*1 + 0.5*3 = 2.0", approx(t.realized_r, 2.0),
      f"{t.realized_r}")

t = mk(result='SL', partial_frac=0.5, partial_price=101.0, moved_be=True,
       exit_price=100.0)
check("50% out at +1R then BE stop -> 0.5*1 + 0.5*0 = 0.5", approx(t.realized_r, 0.5),
      f"{t.realized_r}")

t = mk(result='SL', partial_frac=0.5, partial_price=101.0, exit_price=99.0)
check("50% out at +1R then full stop -> 0.5*1 + 0.5*(-1) = 0.0",
      approx(t.realized_r, 0.0), f"{t.realized_r}")

t = mk(direction=Direction.SHORT, entry=100.0, sl=101.0, result='TP',
       partial_frac=0.5, partial_price=99.0)
check("SHORT 50% out at +1R then TP -> 2.0", approx(t.realized_r, 2.0), f"{t.realized_r}")

t = mk(result='TP', partial_frac=0.33, partial_price=101.0)
check("33% out at +1R then TP -> 0.33*1 + 0.67*3 = 2.34",
      approx(t.realized_r, 0.33 * 1 + 0.67 * 3), f"{t.realized_r}")

# ============================================================
print("\n[2] REGRESSION: breakeven move must not zero out position size")
# ============================================================
# stop_loss mutated to entry (as the engine does on a BE move); orig_stop_loss intact.
t = mk(result='SL', partial_frac=0.5, partial_price=101.0, moved_be=True,
       exit_price=100.0)
t.stop_loss = t.entry_price          # what the engine leaves behind
r = bt.execute([t], TS, cfg, start=500.0)
check("BE-moved trade is NOT skipped by the sl_dist<=0 guard", r['n'] == 1,
      f"taken={r['n']} (was 0 before the fix)")
check("BE-moved trade sized from the ENTRY stop", r['n'] == 1 and r['final'] > 500.0,
      f"final=${r['final']:.2f}")

# A genuinely zero-width stop must still be rejected.
t0 = mk(result='SL')
t0.orig_stop_loss = t0.entry_price
t0.stop_loss = t0.entry_price
r = bt.execute([t0], TS, cfg, start=500.0)
check("a true zero-width entry stop is still rejected", r['n'] == 0)

# ============================================================
print("\n[3] Fees split across the partial and remainder legs")
# ============================================================
cfg_f = StrategyConfig()
# A3: a market entry pays taker, and each leg crosses a half-spread.
ENTRY_RATE = cfg_f.taker_fee if (cfg_f.entry_is_taker
                                 and not cfg_f.backtest_limit_fills) else cfg_f.maker_fee
HALF_SP = cfg_f.spread_half_pct
t = mk(result='TP', partial_frac=0.5, partial_price=101.0)
t.stop_loss = t.orig_stop_loss
r = bt.execute([t], TS, cfg_f, start=500.0)
rec = r['recs'][0]
size = rec['notional'] / t.entry_price
expected = (size * t.entry_price) * (ENTRY_RATE + HALF_SP) + (
    0.5 * size * 101.0 + 0.5 * size * t.exit_price) * (cfg_f.taker_fee + HALF_SP)
check("exit fee charged on both fill prices, not just the final one",
      approx(r['fees'], expected, 1e-9),
      f"${r['fees']:.6f} vs ${expected:.6f}")

t_np = mk(result='TP')
r_np = bt.execute([t_np], TS, cfg_f, start=500.0)
size_np = r_np['recs'][0]['notional'] / t_np.entry_price
exp_np = (size_np * t_np.entry_price) * (ENTRY_RATE + HALF_SP) + \
         (size_np * t_np.exit_price) * (cfg_f.taker_fee + HALF_SP)
check("no-partial fee path uses the same rates", approx(r_np['fees'], exp_np, 1e-9))
# A market entry must cost strictly more than the old maker-charged model.
old_model = (size_np * t_np.entry_price) * cfg_f.maker_fee + \
            (size_np * t_np.exit_price) * cfg_f.taker_fee
check("A3: market entry + spread costs more than the old maker model",
      r_np['fees'] > old_model,
      f"${r_np['fees']:.6f} vs old ${old_model:.6f}")

# ============================================================
print("\n[4] wr vs wr_pnl reporting")
# ============================================================
# A BE-stopped partial closes as result='SL' but nets positive.
t = mk(result='SL', partial_frac=0.5, partial_price=101.0, moved_be=True,
       exit_price=100.0)
t.stop_loss = t.entry_price
r = bt.execute([t], TS, cfg, start=500.0)
check("TP-rate reports 0% for a profitable BE exit", approx(r['wr'], 0.0))
check("wr_pnl reports 100% for the same trade", approx(r['wr_pnl'], 100.0),
      "wr_pnl is the meaningful rate once partials are on")

# ============================================================
print("\n[5] Engine integration — partial actually fires, and only once")
# ============================================================
def synth(n=3000, seed=5):
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 0.5, n))
    c = np.abs(c) + 40
    h = c + np.abs(rng.normal(0, 0.35, n))
    l = c - np.abs(rng.normal(0, 0.35, n))
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.maximum.reduce([h, o, c]); l = np.minimum.reduce([l, o, c])
    ts = np.arange(n, dtype=np.int64) * 900_000
    return o, h, l, c, ts, np.abs(rng.normal(1000, 80, n))


from strategy.turtle_soup import TurtleSoupEngine
o, h, l, c, ts, v = synth()
step = 16
ho, hh, hl, hc, hts = o[::step], h[::step].copy(), l[::step].copy(), c[::step], ts[::step]
for i in range(len(hh)):
    s = slice(i * step, (i + 1) * step)
    if len(h[s]):
        hh[i] = h[s].max(); hl[i] = l[s].min()

base = StrategyConfig(); base.initial_balance = 500.0
base.partial_exit_r = 0.0        # explicit: do not inherit the shipped default
part = StrategyConfig(); part.initial_balance = 500.0
part.partial_exit_r = 1.0; part.partial_exit_frac = 0.5
part.breakeven_after_partial = True

tb, _ = TurtleSoupEngine(base).run(o, h, l, c, ts, ho, hh, hl, hc, hts, v)
tp_, _ = TurtleSoupEngine(part).run(o, h, l, c, ts, ho, hh, hl, hc, hts, v)
cb = [t for t in tb if t.result in ('TP', 'SL')]
cp = [t for t in tp_ if t.result in ('TP', 'SL')]

check("baseline engine takes no partials", all(t.partial_frac == 0 for t in cb))
check("partial engine fires some partials", any(t.partial_frac > 0 for t in cp),
      f"{sum(1 for t in cp if t.partial_frac > 0)}/{len(cp)} trades partialled")
check("partial_frac never exceeds the configured fraction",
      all(t.partial_frac in (0.0, 0.5) for t in cp), "fires at most once per trade")
check("every partialled trade recorded a fill price",
      all(t.partial_exit_price > 0 for t in cp if t.partial_frac > 0))
check("orig_stop_loss always populated", all(t.orig_stop_loss != 0 for t in cp))
check("BE move only ever follows a partial",
      all(t.partial_frac > 0 for t in cp if t.moved_to_be))
check("moved_to_be implies stop sits at entry",
      all(approx(t.stop_loss, t.entry_price) for t in cp if t.moved_to_be))

# MFE must be measured against the ORIGINAL stop, not the moved one.
for t in cp:
    if t.moved_to_be:
        r_unit = abs(t.entry_price - t.orig_stop_loss)
        check("MFE of a BE trade >= the partial trigger level",
              t.mfe_r >= part.partial_exit_r - 1e-6,
              f"mfe_r={t.mfe_r:.3f} vs trigger {part.partial_exit_r}")
        break

# The engine applies exit slippage, so a plain stop realizes slightly worse than
# -1R. Bound by that rather than by -1 exactly.
worst = min(t.realized_r for t in cp)
check("no trade realizes worse than -1R plus exit slippage",
      worst >= -1.0 - 10 * cfg.slippage / 0.005,
      f"worst={worst:.4f} (slippage {cfg.slippage} on a >=0.5% stop)")
check("realized_r never exceeds the target rr",
      all(t.realized_r <= t.risk_reward + 1e-6 for t in cp))

# realized_r must be a weighted blend, so it always lies between the two legs.
blend_ok = True
for t in cp:
    if not t.partial_frac:
        continue
    r_unit = abs(t.entry_price - t.orig_stop_loss)
    if t.direction == Direction.LONG:
        p_r = (t.partial_exit_price - t.entry_price) / r_unit
        r_final = (t.exit_price - t.entry_price) / r_unit
    else:
        p_r = (t.entry_price - t.partial_exit_price) / r_unit
        r_final = (t.entry_price - t.exit_price) / r_unit
    if not (min(p_r, r_final) - 1e-6 <= t.realized_r <= max(p_r, r_final) + 1e-6):
        blend_ok = False
        break
check("realized_r lies between the partial leg and the remainder leg", blend_ok)

# The partial strictly helps losers and strictly costs winners — the trade-off.
losers = [t for t in cp if t.partial_frac and t.result == 'SL']
winners = [t for t in cp if t.partial_frac and t.result == 'TP']
check("partial improves stopped-out trades vs a full -1R",
      all(t.realized_r > -1.0 for t in losers), f"n={len(losers)}")
check("partial reduces winners below the full target (the cost)",
      all(t.realized_r < t.risk_reward for t in winners), f"n={len(winners)}")

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print("=" * 60)
sys.exit(1 if FAIL else 0)
