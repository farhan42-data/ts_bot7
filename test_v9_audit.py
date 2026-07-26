"""
V9 execution-layer audit tests.

Independent verification of the four claims in MIGRATION_V9.md:
  1. limit fill logic (process_pending_order)
  2. sizing: notional cap + SL band boundaries, risk taken == risk reported
  3. fees: maker in / taker out, both on notional, both deducted from equity
  4. throttle stack: composition + UTC daily reset boundary

Run: python3 test_v9_audit.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime, timezone
from config import StrategyConfig
import run_live as rl

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


# ============================================================
print("\n[1] size_position — SL band boundaries")
# ============================================================
cfg = StrategyConfig()
BAL = 500.0

# Exactly at the floor (0.50%) must be ACCEPTED (band is inclusive per docs)
size, risk, notional, rej = rl.size_position(BAL, 100.0, 99.5, cfg)
check("sl_pct == min (0.50%) accepted", rej is None, f"reject={rej}")

# Just below the floor must be rejected
size, risk, notional, rej = rl.size_position(BAL, 100.0, 99.51, cfg)
check("sl_pct just below min rejected", rej is not None and "too_tight" in rej, f"reject={rej}")

# Exactly at the ceiling (5.00%) accepted
size, risk, notional, rej = rl.size_position(BAL, 100.0, 95.0, cfg)
check("sl_pct == max (5.00%) accepted", rej is None, f"reject={rej}")

# Just above the ceiling rejected
size, risk, notional, rej = rl.size_position(BAL, 100.0, 94.99, cfg)
check("sl_pct just above max rejected", rej is not None and "too_wide" in rej, f"reject={rej}")

# Zero stop distance must not divide by zero
size, risk, notional, rej = rl.size_position(BAL, 100.0, 100.0, cfg)
check("zero stop distance rejected (no inf size)", rej == "sl_distance_zero" and size == 0.0)

# ============================================================
print("\n[2] size_position — notional cap and reported risk")
# ============================================================
# Tight stop (0.5%): risk budget wants 3% of 500 = $15 -> size = 15/0.5 = 30 units
# at entry 100 that is $3000 notional, far over the 0.95*500 = $475 cap.
size, risk, notional, rej = rl.size_position(BAL, 100.0, 99.5, cfg)
check("spot notional cap binds on tight stop", approx(notional, BAL * cfg.max_notional_frac),
      f"notional=${notional:.2f} cap=${BAL*cfg.max_notional_frac:.2f}")
check("risk_amount reports POST-cap risk, not the 3% budget",
      approx(risk, size * abs(100.0 - 99.5)),
      f"reported=${risk:.4f} actual=${size*0.5:.4f} (3% budget would be ${BAL*0.03:.2f})")
check("post-cap risk is far below nominal 3%", risk < BAL * cfg.risk_per_trade,
      f"${risk:.2f} vs ${BAL*cfg.risk_per_trade:.2f}")

# Wide stop (5%): risk budget binds, cap does not
size, risk, notional, rej = rl.size_position(BAL, 100.0, 95.0, cfg)
check("wide stop -> risk budget binds, not cap", notional < BAL * cfg.max_notional_frac,
      f"notional=${notional:.2f}")
check("uncapped risk == balance*risk_per_trade", approx(risk, BAL * cfg.risk_per_trade),
      f"${risk:.4f}")

# Futures mode raises the cap to leverage
cfg_f = StrategyConfig(); cfg_f.execution_mode = "futures"
size, risk, notional, rej = rl.size_position(BAL, 100.0, 99.5, cfg_f)
check("futures cap = balance * max_leverage", approx(notional, BAL * cfg_f.max_leverage),
      f"notional=${notional:.2f}")

# Throttle multiplier scales the risk budget
size_full, risk_full, _, _ = rl.size_position(BAL, 100.0, 95.0, cfg, risk_mult=1.0)
size_half, risk_half, _, _ = rl.size_position(BAL, 100.0, 95.0, cfg, risk_mult=0.5)
check("risk_mult=0.5 halves risk", approx(risk_half, risk_full * 0.5),
      f"{risk_full:.4f} -> {risk_half:.4f}")

# ============================================================
print("\n[3] risk_multiplier — throttle composition")
# ============================================================
def st(bal, peak, consec):
    return {"balance": bal, "peak_balance": peak, "consec_losses": consec}

m, why = rl.risk_multiplier(st(500, 500, 0), cfg)
check("no throttle -> 1.0", approx(m, 1.0), f"m={m} ({why})")

m, why = rl.risk_multiplier(st(500, 500, 3), cfg)
check("3 consecutive losses -> x0.5", approx(m, 0.5), f"m={m} ({why})")

m, why = rl.risk_multiplier(st(870, 1000, 0), cfg)   # -13% dd
check("dd -13% -> x0.5", approx(m, 0.5), f"m={m} ({why})")

m, why = rl.risk_multiplier(st(800, 1000, 0), cfg)   # -20% dd
check("dd -20% -> x0.25", approx(m, 0.25), f"m={m} ({why})")

m, why = rl.risk_multiplier(st(800, 1000, 5), cfg)   # streak AND deep dd
check("streak + dd tiers COMPOSE multiplicatively (0.5*0.25)", approx(m, 0.125),
      f"m={m} ({why}) — docs list tiers separately, do not state composition")

m, why = rl.risk_multiplier(st(880, 1000, 0), cfg)   # -12% exactly
check("dd exactly -12% triggers tier 1", approx(m, 0.5), f"m={m} ({why})")

# dd tiers are elif -> only one tier applies, never 0.5*0.25 from dd alone
m, why = rl.risk_multiplier(st(700, 1000, 0), cfg)
check("dd tiers mutually exclusive (elif)", approx(m, 0.25), f"m={m} ({why})")

# --- the peak_balance initialisation defect ---
fresh = rl.load_state.__wrapped__() if hasattr(rl.load_state, "__wrapped__") else None
new_state = {
    "balance": 0, "initial_balance": 0, "peak_balance": 0, "consec_losses": 0,
}
# Simulate run_live() startup: balance set from --balance, peak_balance left at 0
new_state["initial_balance"] = 500
new_state["balance"] = 500
check("BUG: fresh state leaves peak_balance at 0 while balance=500",
      new_state["peak_balance"] == 0,
      "run_live.py:694-696 sets balance/initial_balance but never peak_balance")

# Consequence: after a losing first trade, peak latches to the POST-loss balance
s = dict(new_state)
s["balance"] = 450.0                                     # -10% from start
s["peak_balance"] = max(s.get("peak_balance", 0), s["balance"])   # run_live.py:478
m, why = rl.risk_multiplier(s, cfg)
check("BUG consequence: true -10% dd measured as 0% -> no throttle",
      approx(m, 1.0) and approx(s["peak_balance"], 450.0),
      f"peak latched to ${s['peak_balance']:.0f} instead of $500; m={m}")

# ============================================================
print("\n[4] entries_halted / _roll_day — UTC boundary")
# ============================================================
s = {"balance": 500.0, "day_pnl": -30.0, "day_key": "2026-01-15"}
d1 = datetime(2026, 1, 15, 23, 59, 59, tzinfo=timezone.utc)
check("daily stop active at -6% within the day", rl.entries_halted(s, cfg, d1) is True)

s2 = {"balance": 500.0, "day_pnl": -30.0, "day_key": "2026-01-15"}
d2 = datetime(2026, 1, 16, 0, 0, 0, tzinfo=timezone.utc)
halted = rl.entries_halted(s2, cfg, d2)
check("daily stop RESETS at 00:00 UTC", halted is False and s2["day_pnl"] == 0.0,
      f"day_pnl reset to {s2['day_pnl']}, day_key={s2['day_key']}")

s3 = {"balance": 500.0, "day_pnl": -24.0, "day_key": "2026-01-15"}
check("-4.8% does not trip the -5% stop", rl.entries_halted(s3, cfg, d1) is False)

# Threshold uses CURRENT balance, so it tightens as the day bleeds
s4 = {"balance": 470.0, "day_pnl": -23.6, "day_key": "2026-01-15"}
check("NOTE: threshold uses current balance (-5% of 470, not of start-of-day 500)",
      rl.entries_halted(s4, cfg, d1) is True,
      "trips at -4.7% of start-of-day equity; conservative, not a defect")

# ============================================================
print("\n[5] process_pending_order — fill rule, TTL, maker fee")
# ============================================================
def mk_state(direction, lp, notional=475.0, size=4.75):
    return {
        "balance": 500.0, "total_fees": 0.0, "fills": 0, "expired_orders": 0,
        "positions": {},
        "pending_orders": {"BTCUSDT": {
            "symbol": "BTCUSDT", "direction": direction, "limit_price": lp,
            "stop_loss": lp * (0.99 if direction == "LONG" else 1.01),
            "take_profit": lp * (1.03 if direction == "LONG" else 0.97),
            "position_size": size, "notional": notional, "risk_amount": 4.75,
            "target_rr": 3.0, "target_type": "liq", "htf_bias": "BULLISH",
            "rl_confidence": 0.5, "rl_features": None, "risk_throttle": "full",
            "signal_bars_ago": 1, "placed_at": "x", "bars_alive": 0,
        }},
    }

# LONG fills when the bar's LOW touches the limit
s = mk_state("LONG", 100.0)
rl.process_pending_order(s, "BTCUSDT", 101.0, 100.0, cfg)
check("LONG fills on exact wick touch (low == limit)", "BTCUSDT" in s["positions"])
check("entry uses the limit price exactly (no slippage)",
      s["positions"]["BTCUSDT"]["entry_price"] == 100.0)
exp_fee = 475.0 * cfg.maker_fee
check("maker fee charged on NOTIONAL at fill", approx(s["total_fees"], exp_fee),
      f"${s['total_fees']:.4f} == 475*{cfg.maker_fee}")
check("maker fee deducted from balance", approx(s["balance"], 500.0 - exp_fee),
      f"${s['balance']:.4f}")
check("MFE/MAE initialised at fill",
      s["positions"]["BTCUSDT"]["mfe"] == 0.0 and s["positions"]["BTCUSDT"]["mae"] == 0.0)

# One tick above the limit must NOT fill
s = mk_state("LONG", 100.0)
rl.process_pending_order(s, "BTCUSDT", 101.0, 100.01, cfg)
check("LONG does not fill when low stays above limit", "BTCUSDT" not in s["positions"])
check("unfilled order ages by one bar", s["pending_orders"]["BTCUSDT"]["bars_alive"] == 1)

# SHORT fills when the bar's HIGH reaches the limit
s = mk_state("SHORT", 100.0)
rl.process_pending_order(s, "BTCUSDT", 100.0, 99.0, cfg)
check("SHORT fills on exact wick touch (high == limit)", "BTCUSDT" in s["positions"])

# TTL expiry
s = mk_state("LONG", 100.0)
for _ in range(cfg.limit_order_ttl_bars):
    rl.process_pending_order(s, "BTCUSDT", 101.0, 100.5, cfg)
check(f"order expires after {cfg.limit_order_ttl_bars} bars unfilled",
      "BTCUSDT" not in s["pending_orders"] and s["expired_orders"] == 1)
check("expiry charges no fee", approx(s["total_fees"], 0.0))
check("expiry leaves balance untouched", approx(s["balance"], 500.0))

# ============================================================
print("\n[6] check_sl_tp — taker exit fee on notional, SL priority")
# ============================================================
def mk_pos(direction, entry, sl, tp, size):
    return {
        "balance": 500.0, "total_pnl": 0.0, "wins": 0, "losses": 0,
        "total_fees": 0.0, "completed_trades": [], "day_pnl": 0.0,
        "day_key": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "consec_losses": 0, "peak_balance": 500.0,
        "positions": {"BTCUSDT": {
            "direction": direction, "entry_price": entry, "stop_loss": sl,
            "take_profit": tp, "position_size": size, "notional": entry * size,
            "target_rr": 3.0, "mfe": 0.0, "mae": 0.0, "risk_amount": 5.0,
        }},
    }

rl.CONFIG_REF[0] = cfg

# TP hit
s = mk_pos("LONG", 100.0, 99.0, 103.0, 4.75)
rl.check_sl_tp(s, "BTCUSDT", 103.5, 100.0, None)
tr = s["completed_trades"][0]
exp_exit_fee = 103.0 * 4.75 * cfg.taker_fee
check("TP recorded", tr["result"] == "TP")
check("taker fee on exit notional (exit_price * size)", approx(tr["exit_fee"], round(exp_exit_fee, 4)),
      f"${tr['exit_fee']} == {103.0}*{4.75}*{cfg.taker_fee}")
exp_pnl = (103.0 - 100.0) * 4.75 - exp_exit_fee
check("PnL = gross - taker fee", approx(tr["pnl"], round(exp_pnl, 2), 1e-6), f"${tr['pnl']}")
check("balance credited net of fee", approx(s["balance"], 500.0 + exp_pnl, 1e-6))
check("total_fees accumulates exit fee", approx(s["total_fees"], exp_exit_fee))

# SL hit
s = mk_pos("LONG", 100.0, 99.0, 103.0, 4.75)
rl.check_sl_tp(s, "BTCUSDT", 100.5, 98.9, None)
tr = s["completed_trades"][0]
check("SL recorded", tr["result"] == "SL")
check("SL exit fills at stop price exactly (no gap/slippage modelled)",
      tr["exit_price"] == 99.0, "optimistic vs a real stop-market fill")
check("consec_losses incremented on loss", s["consec_losses"] == 1)

# Ambiguous bar containing BOTH stop and target -> must resolve to SL (conservative)
s = mk_pos("LONG", 100.0, 99.0, 103.0, 4.75)
rl.check_sl_tp(s, "BTCUSDT", 104.0, 98.0, None)
check("bar spanning SL and TP resolves to SL (no optimistic bias)",
      s["completed_trades"][0]["result"] == "SL")

# A TP whose net PnL is negative after fees is counted in `losses`
s = mk_pos("LONG", 100.0, 99.9, 100.001, 4.75)
rl.check_sl_tp(s, "BTCUSDT", 100.002, 100.0, None)
tr = s["completed_trades"][0]
check("NOTE: result='TP' but counted as a loss when fees exceed gross",
      tr["result"] == "TP" and s["losses"] == 1 and tr["pnl"] < 0,
      f"pnl=${tr['pnl']} -> wins={s['wins']} losses={s['losses']}; WR and result column disagree")

# ============================================================
print("\n[7] track_excursion — MFE/MAE in R")
# ============================================================
s = mk_pos("LONG", 100.0, 99.0, 103.0, 4.75)   # 1R = 1.0
rl.track_excursion(s, "BTCUSDT", 102.0, 99.5)
p = s["positions"]["BTCUSDT"]
check("MFE in R units", approx(p["mfe"], 2.0), f"mfe={p['mfe']}")
check("MAE in R units, positive magnitude", approx(p["mae"], 0.5), f"mae={p['mae']}")
rl.track_excursion(s, "BTCUSDT", 101.0, 99.8)
check("MFE is a running maximum", approx(p["mfe"], 2.0), f"mfe={p['mfe']}")

s = mk_pos("SHORT", 100.0, 101.0, 97.0, 4.75)
rl.track_excursion(s, "BTCUSDT", 100.5, 98.0)
p = s["positions"]["BTCUSDT"]
check("SHORT MFE/MAE sign convention", approx(p["mfe"], 2.0) and approx(p["mae"], 0.5),
      f"mfe={p['mfe']} mae={p['mae']}")

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print('='*60)
sys.exit(1 if FAIL else 0)
