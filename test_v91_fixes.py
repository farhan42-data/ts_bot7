"""
Tests for the two confirmed correctness bugs plus the peak_balance defect.

  1. RL replay contamination — engine must not record trades unless asked
  2. State persistence — DATA_DIR redirection + legacy state still loads
  3. peak_balance seeding — drawdown throttles must measure from the true peak

Run: python3 test_v91_fixes.py
"""
import sys, os, json, importlib, subprocess, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


REPO = os.path.dirname(os.path.abspath(__file__))

# ============================================================
print("\n[1] RL replay contamination — engine learning is opt-in")
# ============================================================
from config import StrategyConfig
from strategy.turtle_soup import TurtleSoupEngine


class SpyScorer:
    """Counts record_trade calls; scores everything so no setup is filtered out."""
    def __init__(self):
        self.calls = 0

    def record_trade(self, features, outcome, metadata=None):
        self.calls += 1

    def score(self, features):
        return 1.0

    def predict(self, features):
        return 1.0


def synthetic_bars(n=4000, seed=7):
    """Trending-then-reverting series; enough structure to trigger real setups."""
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.45, n))
    close = np.abs(close) + 20
    high = close + np.abs(rng.normal(0, 0.30, n))
    low = close - np.abs(rng.normal(0, 0.30, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    vol = np.abs(rng.normal(1000, 100, n))
    ts = np.arange(n, dtype=np.int64) * 900_000
    return open_, high, low, close, ts, vol


o, h, l, c, ts, v = synthetic_bars()
# 4h HTF derived by taking every 16th 15m bar
step = 16
ho, hh, hl, hc, hts = o[::step], h[::step], l[::step], c[::step], ts[::step]
for i in range(len(hh)):
    seg = slice(i * step, (i + 1) * step)
    if len(h[seg]):
        hh[i] = h[seg].max()
        hl[i] = l[seg].min()

cfg = StrategyConfig()
cfg.rl_enabled = False          # keep scoring from filtering entries

spy_default = SpyScorer()
eng = TurtleSoupEngine(cfg, rl_scorer=spy_default)
trades_default, _ = eng.run(o, h, l, c, ts, ho, hh, hl, hc, hts, v)
closed_default = [t for t in trades_default if t.result in ("TP", "SL")]

check("engine defaults to train_on_replay=False", eng.train_on_replay is False)
check("default engine records ZERO trades during run()", spy_default.calls == 0,
      f"record_trade called {spy_default.calls}x over {len(closed_default)} closed trades")

spy_train = SpyScorer()
eng_train = TurtleSoupEngine(cfg, rl_scorer=spy_train, train_on_replay=True)
trades_train, _ = eng_train.run(o, h, l, c, ts, ho, hh, hl, hc, hts, v)
closed_train = [t for t in trades_train if t.result in ("TP", "SL")]
check("train_on_replay=True still records for offline training", spy_train.calls > 0,
      f"record_trade called {spy_train.calls}x")
check("gating does not change signal generation",
      len(trades_default) == len(trades_train),
      f"{len(trades_default)} vs {len(trades_train)} trades")

# The contamination multiplier: N scans over the same history.
SCANS = 12
spy_repeat = SpyScorer()
for _ in range(SCANS):
    TurtleSoupEngine(cfg, rl_scorer=spy_repeat).run(o, h, l, c, ts, ho, hh, hl, hc, hts, v)
check(f"{SCANS} repeated live-style scans record 0 (was {len(closed_train)}x{SCANS}"
      f"={len(closed_train)*SCANS})", spy_repeat.calls == 0,
      f"calls={spy_repeat.calls}")

# ============================================================
print("\n[2] run_live wiring — live scans must not train")
# ============================================================
import run_live as rl_mod
src = open(os.path.join(REPO, "run_live.py")).read()
check("run_live constructs the engine without train_on_replay",
      "TurtleSoupEngine(config, rl_scorer=rl_scorer)" in src
      and "train_on_replay" not in src,
      "live path relies on the default False")
bt_src = open(os.path.join(REPO, "run_backtest.py")).read()
check("run_backtest opts in explicitly", "train_on_replay=True" in bt_src)
check("live still records one outcome per real close in check_sl_tp",
      "rl_scorer.record_trade(features, reward" in src)

# ============================================================
print("\n[3] DATA_DIR persistence")
# ============================================================
def run_in(env_extra, script):
    env = dict(os.environ)
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", script], cwd=REPO, env=env,
                       capture_output=True, text=True)
    return r


# Default DATA_DIR reproduces the historical layout
r = run_in({}, "import run_live as m; print(m.STATE_FILE); print(m.RL_MODEL_FILE)")
lines = [x for x in r.stdout.strip().splitlines() if x]
check("default DATA_DIR keeps logs/ts_live_state.json",
      lines and os.path.normpath(lines[0]) == os.path.join("logs", "ts_live_state.json"),
      f"got {lines[0] if lines else r.stderr[-200:]}")
check("default DATA_DIR keeps models/rl_scorer.json",
      len(lines) > 1 and os.path.normpath(lines[1]) == os.path.join("models", "rl_scorer.json"),
      f"got {lines[1] if len(lines) > 1 else ''}")

with tempfile.TemporaryDirectory() as vol:
    r = run_in({"DATA_DIR": vol},
               "import run_live as m; print(m.STATE_FILE); print(m.RL_MODEL_FILE)")
    lines = [x for x in r.stdout.strip().splitlines() if x]
    check("DATA_DIR redirects the state file",
          lines and lines[0] == os.path.join(vol, "logs", "ts_live_state.json"),
          f"got {lines[0] if lines else r.stderr[-200:]}")
    check("DATA_DIR redirects the RL model file",
          len(lines) > 1 and lines[1] == os.path.join(vol, "models", "rl_scorer.json"))

    # Round-trip a save through the volume
    script = (
        "import run_live as m;"
        "s = m.load_state();"
        "s['balance'] = 617.25; s['wins'] = 4;"
        "m.save_state(s);"
        "import os; print(os.path.exists(m.STATE_FILE))"
    )
    r = run_in({"DATA_DIR": vol}, script)
    saved = os.path.join(vol, "logs", "ts_live_state.json")
    check("save_state writes into DATA_DIR", os.path.exists(saved), r.stderr[-200:])
    if os.path.exists(saved):
        with open(saved) as f:
            d = json.load(f)
        check("round-trips balance through the volume", d["balance"] == 617.25)
        check("no .tmp file left behind",
              not os.path.exists(saved + ".tmp"))

# ============================================================
print("\n[4] Backward compatibility — a pre-V9 state file must still load")
# ============================================================
# Minimal V7-era state: none of the V8/V9 keys present.
legacy = {
    "balance": 812.40, "initial_balance": 500, "positions": {},
    "completed_trades": [{"symbol": "BTCUSDT", "pnl": 12.5, "result": "TP"}],
    "total_pnl": 312.40, "wins": 7, "losses": 15,
    "last_scan_ts": 1700000000, "last_status_hour": 3,
}
with tempfile.TemporaryDirectory() as vol:
    os.makedirs(os.path.join(vol, "logs"))
    with open(os.path.join(vol, "logs", "ts_live_state.json"), "w") as f:
        json.dump(legacy, f)
    script = (
        "import json, run_live as m;"
        "s = m.load_state();"
        "print(json.dumps({k: s.get(k) for k in "
        "['balance','wins','losses','peak_balance','consec_losses','day_pnl',"
        "'pending_orders','fills','expired_orders','total_fees','seen_signals',"
        "'rl_trades_logged','day_key']}))"
    )
    r = run_in({"DATA_DIR": vol}, script)
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        got = None
        check("legacy state loads without error", False, r.stderr[-300:])
    if got:
        check("legacy state loads without error", True)
        check("legacy balance preserved", got["balance"] == 812.40)
        check("legacy win/loss record preserved", got["wins"] == 7 and got["losses"] == 15)
        check("V9 keys defaulted in", got["pending_orders"] == {} and got["fills"] == 0
              and got["expired_orders"] == 0 and got["total_fees"] == 0.0)
        check("BUGFIX: peak_balance raised to balance, not left at 0",
              got["peak_balance"] == 812.40,
              f"peak_balance={got['peak_balance']}")

# ============================================================
print("\n[5] peak_balance seeding — throttle measures from the true peak")
# ============================================================
cfg = StrategyConfig()

# Reproduce the old defect explicitly, then confirm the guard fixes it.
old_style = {"balance": 500.0, "peak_balance": 0, "consec_losses": 0}
m_old, _ = rl_mod.risk_multiplier(old_style, cfg)
after_loss = dict(old_style)
after_loss["balance"] = 440.0                                     # -12% from $500
after_loss["peak_balance"] = max(after_loss["peak_balance"], after_loss["balance"])
m_bad, why_bad = rl_mod.risk_multiplier(after_loss, cfg)
check("unguarded peak_balance=0 -> -12% drawdown throttles NOT applied",
      abs(m_bad - 1.0) < 1e-12, f"m={m_bad} ({why_bad}) with peak latched to $440")

guarded = {"balance": 440.0, "peak_balance": max(0, 500.0), "consec_losses": 0}
m_good, why_good = rl_mod.risk_multiplier(guarded, cfg)
check("with peak seeded to $500 the -12% tier fires",
      abs(m_good - cfg.dd_mult_1) < 1e-12, f"m={m_good} ({why_good})")

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print("=" * 60)
sys.exit(1 if FAIL else 0)
