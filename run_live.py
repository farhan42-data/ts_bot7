"""
Turtle Soup — Multi-Coin Live Paper Trading (MTF + RL)
========================================================
Scans 50 liquid coins. For each coin:
  1. Fetch HTF (1H) candles → compute directional bias
  2. Fetch LTF (15m) candles → run Turtle Soup engine
  3. RL Confidence Scorer filters low-quality setups
  4. Manage positions with SL/TP

Strategy: Liquidity Sweep → MSS → Breaker Block entry → 1:3 RR

Usage:
    python3 run_live.py
    python3 run_live.py --htf 4h --ltf 15m
    python3 run_live.py --balance 500
"""
import argparse
import logging
import sys
import os
import time
import json
import io
import csv
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import requests

from config import StrategyConfig
from strategy.turtle_soup import TurtleSoupEngine, Direction, PipelineMetrics, StrategyType
from rl.scorer import RLConfidenceScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ============================================================
# Discord Webhook
# ============================================================
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "ENTER_NEW_WEBHOOK")

def discord_send(message: str):
    if DISCORD_WEBHOOK_URL == "ENTER_NEW_WEBHOOK":
        return
    try:
        requests.post(DISCORD_WEBHOOK_URL, json={"content": message}, timeout=10)
    except Exception as e:
        logger.debug(f"Discord send failed: {e}")

def discord_send_csv(state):
    if DISCORD_WEBHOOK_URL == "ENTER_NEW_WEBHOOK":
        return
    completed = state.get("completed_trades", [])
    positions = state.get("positions", {})
    wins = state.get("wins", 0)
    losses = state.get("losses", 0)
    total = wins + losses
    wr = wins / max(total, 1) * 100
    balance = state.get("balance", 0)
    total_pnl = state.get("total_pnl", 0)

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["=== TURTLE SOUP TRADE REPORT ==="])
    writer.writerow(["Balance", f"${balance:.2f}"])
    writer.writerow(["Total PnL", f"${total_pnl:+.2f}"])
    writer.writerow(["Win Rate", f"{wr:.1f}%"])
    writer.writerow(["Wins", wins])
    writer.writerow(["Losses", losses])
    writer.writerow(["Open Positions", len(positions)])
    writer.writerow([])
    writer.writerow([
        "Status", "Symbol", "Direction", "Strategy", "Signal Entry", "Actual Entry",
        "SL", "TP", "Exit Price", "PnL ($)", "Exit Reason", "Outcome",
        "MFE (R)", "MAE (R)", "Risk ($)", "RR",
        "HTF Bias", "RL Confidence", "Entry Time", "Exit Time"
    ])
    for t in completed:
        writer.writerow([
            "CLOSED", t.get("symbol", ""), t.get("direction", ""),
            t.get("strategy", ""), t.get("signal_entry", ""),
            t.get("entry_price", ""), t.get("stop_loss", ""),
            t.get("take_profit", ""), t.get("exit_price", ""),
            t.get("pnl", ""), t.get("result", ""), t.get("outcome", ""),
            t.get("mfe_R", ""), t.get("mae_R", ""),
            t.get("risk_amount", ""), t.get("target_rr", ""),
            t.get("htf_bias", ""), t.get("rl_confidence", ""),
            t.get("entry_time", ""), t.get("exit_time", ""),
        ])
    for sym, pos in positions.items():
        writer.writerow([
            "OPEN", pos.get("symbol", sym), pos.get("direction", ""),
            pos.get("strategy", ""), pos.get("signal_entry", ""),
            pos.get("entry_price", ""), pos.get("stop_loss", ""),
            pos.get("take_profit", ""), "", "", "OPEN", "",
            pos.get("mfe", ""), pos.get("mae", ""),
            pos.get("risk_amount", ""), pos.get("target_rr", ""),
            pos.get("htf_bias", ""), pos.get("rl_confidence", ""),
            pos.get("entry_time", ""), "",
        ])

    csv_content = output.getvalue()
    output.close()
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    filename = f"ts_report_{ts}.csv"
    try:
        requests.post(
            DISCORD_WEBHOOK_URL,
            data={"content": f"📋 **TS Trade Report** — {wins}W/{losses}L ({wr:.1f}%) | PnL: ${total_pnl:+.2f}"},
            files={"file": (filename, csv_content.encode("utf-8"), "text/csv")},
            timeout=15,
        )
    except Exception as e:
        logger.warning(f"Failed to send CSV: {e}")


# ============================================================
# Top 50 most liquid USDT pairs
# ============================================================
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT",
    "MATICUSDT", "SHIBUSDT", "LTCUSDT", "ATOMUSDT", "UNIUSDT",
    "NEARUSDT", "APTUSDT",
    "PEPEUSDT", "FILUSDT", "INJUSDT", "FETUSDT", "WIFUSDT",
    "TRXUSDT", "AAVEUSDT", "MKRUSDT", "GRTUSDT", "IMXUSDT",
    "RNDRUSDT", "TIAUSDT", "SEIUSDT", "STXUSDT", "ORDIUSDT",
    "ICPUSDT", "VETUSDT", "FTMUSDT", "SANDUSDT",
    "ALGOUSDT", "XTZUSDT", "EOSUSDT", "AXSUSDT",
    "GALAUSDT", "CHZUSDT", "APEUSDT", "DYDXUSDT",
]

# ============================================================
# Binance API
# ============================================================
BINANCE_ENDPOINTS = [
    "https://api.binance.com/api/v3/klines",
    "https://api1.binance.com/api/v3/klines",
    "https://api2.binance.com/api/v3/klines",
    "https://api3.binance.com/api/v3/klines",
    "https://data-api.binance.vision/api/v3/klines",
]
_active_endpoint = None

TF_MAP = {
    "5m":  {"interval": "5m",  "seconds": 300,   "fetch": 1500},
    "15m": {"interval": "15m", "seconds": 900,   "fetch": 1500},
    "1h":  {"interval": "1h",  "seconds": 3600,  "fetch": 1000},
    "4h":  {"interval": "4h",  "seconds": 14400, "fetch": 500},
}


def fetch_candles(symbol, interval="15m", limit=1500):
    global _active_endpoint
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    endpoints = ([_active_endpoint] + BINANCE_ENDPOINTS) if _active_endpoint else BINANCE_ENDPOINTS

    for url in endpoints:
        try:
            resp = requests.get(url, params=params, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            if _active_endpoint != url:
                _active_endpoint = url
            break
        except Exception:
            continue
    else:
        return None

    n = len(data)
    if n < 100:
        return None

    timestamps = np.zeros(n, dtype=np.int64)
    open_ = np.zeros(n)
    high = np.zeros(n)
    low = np.zeros(n)
    close = np.zeros(n)
    volume = np.zeros(n)

    for idx, k in enumerate(data):
        timestamps[idx] = int(k[0]) // 1000
        open_[idx] = float(k[1])
        high[idx] = float(k[2])
        low[idx] = float(k[3])
        close[idx] = float(k[4])
        volume[idx] = float(k[5])

    return {
        "timestamps": timestamps, "open": open_, "high": high,
        "low": low, "close": close, "volume": volume, "n": n,
    }


# ============================================================
# State management
# ============================================================
# Railway's container filesystem is ephemeral: every deploy wipes anything not
# on a mounted volume, and logs/ + models/ are gitignored. Set DATA_DIR to the
# volume mount point (e.g. DATA_DIR=/data) so balance, trade history and RL
# weights survive a redeploy. Default "." reproduces the pre-V9.1 layout, so
# existing local state files keep working untouched.
DATA_DIR = os.environ.get("DATA_DIR", ".")
STATE_DIR = os.path.join(DATA_DIR, "logs")
MODEL_DIR = os.path.join(DATA_DIR, "models")
STATE_FILE = os.path.join(STATE_DIR, "ts_live_state.json")
RL_MODEL_FILE = os.path.join(MODEL_DIR, "rl_scorer.json")

# Pre-DATA_DIR locations, used once to migrate an existing deployment.
LEGACY_STATE_FILE = "logs/ts_live_state.json"
LEGACY_RL_MODEL_FILE = "models/rl_scorer.json"


def ensure_dirs():
    os.makedirs(STATE_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def _resolve_existing(primary, legacy):
    """Prefer the DATA_DIR path; fall back to the legacy path if only that exists."""
    if os.path.exists(primary):
        return primary
    if os.path.exists(legacy) and os.path.abspath(legacy) != os.path.abspath(primary):
        logger.info(f"  migrating state from legacy path {legacy} -> {primary}")
        return legacy
    return None


def load_state():
    src = _resolve_existing(STATE_FILE, LEGACY_STATE_FILE)
    if src:
        with open(src, "r") as f:
            state = json.load(f)
        state.setdefault("seen_signals", {})
        state.setdefault("rl_trades_logged", 0)
        # V8 risk-layer fields (backward compatible with old state files)
        state.setdefault("peak_balance", state.get("balance", 0))
        state.setdefault("consec_losses", 0)
        state.setdefault("day_key", "")
        state.setdefault("day_pnl", 0.0)
        # V9: resting limit orders awaiting fill
        state.setdefault("pending_orders", {})
        state.setdefault("fills", 0)
        state.setdefault("expired_orders", 0)
        state.setdefault("total_fees", 0.0)
        # peak_balance must never sit below the live balance, or the drawdown
        # throttles measure from a depressed reference and fire late. Old state
        # files written before this guard can carry peak_balance == 0.
        state["peak_balance"] = max(state.get("peak_balance", 0) or 0,
                                    state.get("balance", 0) or 0)
        return state
    return {
        "balance": 0, "initial_balance": 0,
        "positions": {}, "completed_trades": [],
        "total_pnl": 0, "wins": 0, "losses": 0,
        "last_scan_ts": 0, "last_status_hour": -1,
        "seen_signals": {}, "rl_trades_logged": 0,
        "peak_balance": 0, "consec_losses": 0,
        "day_key": "", "day_pnl": 0.0,
        "pending_orders": {}, "fills": 0, "expired_orders": 0,
        "total_fees": 0.0,
    }


def save_state(state):
    ensure_dirs()
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, STATE_FILE)      # atomic: a mid-write restart cannot truncate state


# ============================================================
# V8 risk layer — equity throttles (validated by replay on 238 live-paper trades:
# maxDD -36.6% -> -22.7% on identical signals; position-count caps were tested
# and rejected: -60% PnL for ~12pts DD)
# ============================================================

CONFIG_REF = [StrategyConfig()]   # V9: set once in run_live(); fee model lookup


def _roll_day(state, now_utc):
    """Reset the daily realized-PnL bucket when the UTC date changes."""
    dk = now_utc.strftime("%Y-%m-%d")
    if state.get("day_key") != dk:
        state["day_key"] = dk
        state["day_pnl"] = 0.0
    return state


def entries_halted(state, config, now_utc):
    """True if new entries are blocked for the rest of the UTC day (daily loss stop)."""
    _roll_day(state, now_utc)
    bal = max(state.get("balance", 0), 1e-9)
    if state.get("day_pnl", 0.0) <= -config.daily_loss_limit * bal:
        return True
    return False


def risk_multiplier(state, config):
    """Scale risk down after loss streaks and in drawdown. Returns (mult, reason)."""
    m, why = 1.0, []
    if state.get("consec_losses", 0) >= config.loss_streak_n:
        m *= config.loss_streak_mult
        why.append(f"streak{state['consec_losses']}")
    peak = max(state.get("peak_balance", 0), 1e-9)
    dd = (state.get("balance", 0) - peak) / peak
    if dd <= -config.dd_throttle_2:
        m *= config.dd_mult_2
        why.append(f"dd{dd*100:.0f}%")
    elif dd <= -config.dd_throttle_1:
        m *= config.dd_mult_1
        why.append(f"dd{dd*100:.0f}%")
    return m, ("+".join(why) if why else "full")


def committed_notional(state):
    """Capital already spoken for: open positions plus resting limit orders.

    A resting buy-limit reserves cash on a real venue exactly as a filled
    position does, so both count against free capital.
    """
    tot = sum(float(p.get("notional", 0.0) or 0.0)
              for p in state.get("positions", {}).values())
    tot += sum(float(o.get("notional", 0.0) or 0.0)
               for o in state.get("pending_orders", {}).values())
    return tot


def open_directional_risk(state, direction):
    """Sum of $ at risk across same-direction open positions and resting orders."""
    r = sum(float(p.get("risk_amount", 0.0) or 0.0)
            for p in state.get("positions", {}).values()
            if p.get("direction") == direction)
    r += sum(float(o.get("risk_amount", 0.0) or 0.0)
             for o in state.get("pending_orders", {}).values()
             if o.get("direction") == direction)
    return r


def size_position(balance, entry, sl, config, risk_mult=1.0,
                  committed=0.0, open_dir_risk=0.0, min_notional=5.0):
    """
    V9.2 sizing. Returns (position_size, risk_amount, notional, reason_or_None).

    Constraints, whichever binds first:
      1. risk budget    -> size = (balance * risk% * throttle) / sl_distance
      2. FREE capital   -> notional <= balance - committed  (spot), and
                           notional <= balance * max_notional_frac per position
                           (futures: notional <= balance*max_leverage - committed)
      3. correlated risk-> aggregate SAME-DIRECTION $ at risk stays within
                           max_directional_risk_frac of balance

    `committed` is the notional already tied up in open positions and resting
    orders. Before V9.2 this argument did not exist and the cap was applied
    against TOTAL balance per position, so with max_trades=8 the bot could
    commit 8 x 95% = 760% of a spot account — orders a venue would reject.
    """
    sl_distance = abs(entry - sl)
    if sl_distance <= 0:
        return 0.0, 0.0, 0.0, "sl_distance_zero"

    sl_pct = sl_distance / entry
    if sl_pct < config.min_sl_distance_pct:
        return 0.0, 0.0, 0.0, f"sl_too_tight_{sl_pct*100:.2f}%"
    if sl_pct > config.max_sl_distance_pct:
        return 0.0, 0.0, 0.0, f"sl_too_wide_{sl_pct*100:.2f}%"

    risk_amount = balance * config.risk_per_trade * risk_mult
    size = risk_amount / sl_distance
    notional = size * entry

    if config.execution_mode == "futures":
        room = balance * config.max_leverage - committed
    else:
        room = min(balance - committed, balance * config.max_notional_frac)

    if room <= 0:
        return 0.0, 0.0, 0.0, "no_free_capital"

    if notional > room:
        size = room / entry
        notional = room
        risk_amount = size * sl_distance      # true $ at risk after the cap

    # Correlated positions stop together, so N same-direction trades are one
    # event of size sum(risk). Bound that, not the number of symbols.
    dir_cap = getattr(config, "max_directional_risk_frac", 0.0)
    if dir_cap and dir_cap > 0:
        room_risk = dir_cap * balance - open_dir_risk
        if room_risk <= 0:
            return 0.0, 0.0, 0.0, "directional_risk_full"
        if risk_amount > room_risk:
            scale = room_risk / risk_amount
            size *= scale
            notional *= scale
            risk_amount = room_risk

    if notional < min_notional:
        return 0.0, 0.0, 0.0, f"below_min_notional_${notional:.2f}"

    return size, risk_amount, notional, None


def place_limit_order(state, symbol, trade, config, direction, bars_ago, risk_mult, throttle_reason):
    """V9: rest a maker order at the breaker zone instead of chasing with a market order."""
    entry = trade.entry_price
    # Nudge slightly inside the zone so we are not last in the queue at the exact tick.
    off = config.limit_offset_ticks
    limit_price = entry * (1 - off) if direction == "LONG" else entry * (1 + off)

    size, risk_amount, notional, reject = size_position(
        state["balance"], limit_price, trade.stop_loss, config, risk_mult,
        committed=committed_notional(state),
        open_dir_risk=open_directional_risk(state, direction))
    if reject:
        return state, reject

    rr = trade.risk_reward if trade.risk_reward > 0 else 3.0
    sl_distance = abs(limit_price - trade.stop_loss)
    tp = (limit_price + sl_distance * rr) if direction == "LONG" else (limit_price - sl_distance * rr)

    state["pending_orders"][symbol] = {
        "symbol": symbol, "direction": direction, "strategy": "turtle_soup",
        "limit_price": round(limit_price, 8),
        "signal_entry": round(entry, 8),
        "stop_loss": round(trade.stop_loss, 8),
        "take_profit": round(tp, 8),
        "position_size": round(size, 8),
        "notional": round(notional, 2),
        "risk_amount": round(risk_amount, 2),
        "target_rr": round(rr, 2),
        "target_type": trade.target_type,
        "htf_bias": trade.htf_bias,
        "rl_confidence": round(trade.rl_confidence, 3),
        "rl_features": trade.rl_features.tolist() if trade.rl_features is not None else None,
        "risk_throttle": throttle_reason,
        "signal_bars_ago": bars_ago,
        "placed_at": datetime.now(timezone.utc).isoformat(),
        "bars_alive": 0,
    }
    logger.info(f"  📋 LIMIT {symbol} {direction} @ ${limit_price:.6f} | "
                f"SL ${trade.stop_loss:.6f} | TP ${tp:.6f} | "
                f"size {size:.6f} (${notional:.0f}) | risk ${risk_amount:.2f} [{throttle_reason}]")
    return state, None


def process_pending_order(state, symbol, bar_high, bar_low, config):
    """
    V9: resolve resting limit orders against the latest bar.

    Fill rule (conservative, no look-ahead):
      LONG  buy-limit fills if the bar traded down through the price  -> low  <= limit
      SHORT sell-limit fills if the bar traded up through the price   -> high >= limit
    Unfilled orders expire after limit_order_ttl_bars. An expired order is a
    setup that never came back to its level — historically the losing cohort.
    """
    order = state["pending_orders"].get(symbol)
    if not order:
        return state

    lp = order["limit_price"]
    filled = (bar_low <= lp) if order["direction"] == "LONG" else (bar_high >= lp)

    if filled:
        entry_fee = order["notional"] * config.maker_fee
        state["balance"] -= entry_fee
        state["total_fees"] = state.get("total_fees", 0.0) + entry_fee
        state["fills"] = state.get("fills", 0) + 1

        pos = {k: v for k, v in order.items() if k not in ("bars_alive", "placed_at")}
        pos["entry_price"] = lp
        pos["entry_time"] = datetime.now(timezone.utc).isoformat()
        pos["entry_fee"] = round(entry_fee, 4)
        pos["mfe"] = 0.0          # V9 instrumentation: max favourable excursion (R)
        pos["mae"] = 0.0          # max adverse excursion (R)
        state["positions"][symbol] = pos
        del state["pending_orders"][symbol]

        logger.info(f"  ✅ FILLED {symbol} {order['direction']} @ ${lp:.6f} "
                    f"(maker fee ${entry_fee:.3f})")
        discord_send(
            f"🚨 **FILLED — {symbol}**\n```\n{order['direction']} | HTF: {order['htf_bias']}\n"
            f"Entry: ${lp:.6f}  (limit, no slippage)\n"
            f"SL:    ${order['stop_loss']:.6f}\n"
            f"TP:    ${order['take_profit']:.6f} (RR 1:{order['target_rr']:.1f})\n"
            f"Risk:  ${order['risk_amount']:.2f} | Notional: ${order['notional']:.0f}\n"
            f"RL: {order['rl_confidence']:.3f} | Throttle: {order['risk_throttle']}\n```"
        )
        return state

    order["bars_alive"] += 1
    if order["bars_alive"] >= config.limit_order_ttl_bars:
        del state["pending_orders"][symbol]
        state["expired_orders"] = state.get("expired_orders", 0) + 1
        logger.info(f"  ⌛ EXPIRED {symbol} — price never returned to ${lp:.6f}")
    return state


def track_excursion(state, symbol, bar_high, bar_low):
    """V9 instrumentation: record MFE/MAE in R so partial-TP levels can be tuned on data."""
    pos = state["positions"].get(symbol)
    if not pos:
        return state
    entry, sl = pos["entry_price"], pos["stop_loss"]
    r_unit = abs(entry - sl)
    if r_unit <= 0:
        return state
    if pos["direction"] == "LONG":
        fav, adv = (bar_high - entry) / r_unit, (entry - bar_low) / r_unit
    else:
        fav, adv = (entry - bar_low) / r_unit, (bar_high - entry) / r_unit
    pos["mfe"] = round(max(pos.get("mfe", 0.0), fav), 3)
    pos["mae"] = round(max(pos.get("mae", 0.0), adv), 3)
    return state


# ============================================================
# Position management
# ============================================================

def check_sl_tp(state, symbol, current_high, current_low, rl_scorer):
    if symbol not in state["positions"]:
        return state
    pos = state["positions"][symbol]
    direction = pos["direction"]
    sl, tp = pos["stop_loss"], pos["take_profit"]
    entry = pos["entry_price"]
    size = pos["position_size"]

    sl_hit = tp_hit = False
    if direction == "LONG":
        sl_hit = current_low <= sl
        tp_hit = not sl_hit and current_high >= tp
    else:
        sl_hit = current_high >= sl
        tp_hit = not sl_hit and current_low <= tp

    if not (sl_hit or tp_hit):
        return state

    exit_price = sl if sl_hit else tp
    result = "SL" if sl_hit else "TP"
    gross = (exit_price - entry) * size if direction == "LONG" else (entry - exit_price) * size

    # V9: fee is charged on NOTIONAL, not on PnL. The old `abs(pnl)*0.0004`
    # understated cost by roughly an order of magnitude on losing trades.
    cfg = CONFIG_REF[0]
    exit_fee = (exit_price * size) * (cfg.taker_fee if cfg.exit_order_type == "MARKET"
                                      else cfg.maker_fee)
    pnl = gross - exit_fee
    state["total_fees"] = state.get("total_fees", 0.0) + exit_fee

    state["balance"] += pnl
    state["total_pnl"] += pnl
    if pnl > 0:
        state["wins"] += 1
    else:
        state["losses"] += 1

    # V8 risk-layer bookkeeping
    _roll_day(state, datetime.now(timezone.utc))
    state["day_pnl"] = state.get("day_pnl", 0.0) + pnl
    state["consec_losses"] = 0 if pnl > 0 else state.get("consec_losses", 0) + 1
    state["peak_balance"] = max(state.get("peak_balance", 0), state["balance"])

    if rl_scorer and "rl_features" in pos and pos["rl_features"]:
        features = np.array(pos["rl_features"])
        reward = pos.get("target_rr", 3.0) if result == "TP" else -1.0
        rl_scorer.record_trade(features, reward, {"symbol": symbol, "result": result})
        state["rl_trades_logged"] = state.get("rl_trades_logged", 0) + 1
        if state["rl_trades_logged"] % 10 == 0:
            rl_scorer.save(RL_MODEL_FILE)

    # `result` is the EXIT REASON (which level was touched). `outcome` is whether
    # the trade made money. They can disagree: a TP whose gross is smaller than
    # the round-trip fee closes at the target and still nets a loss. The win-rate
    # counters above are driven by `outcome`, so reports must read that column,
    # not `result`, or WR and the result column will contradict each other.
    trade_record = {
        **{k: v for k, v in pos.items() if k != "rl_features"},
        "exit_price": round(exit_price, 6),
        "exit_fee": round(exit_fee, 4),
        "mfe_R": pos.get("mfe", 0.0),
        "mae_R": pos.get("mae", 0.0),
        "pnl": round(pnl, 2), "result": result,
        "outcome": "WIN" if pnl > 0 else "LOSS",
        "exit_time": datetime.now(timezone.utc).isoformat(),
    }
    state["completed_trades"].append(trade_record)
    del state["positions"][symbol]

    total_trades = state["wins"] + state["losses"]
    wr = state["wins"] / max(total_trades, 1) * 100

    logger.info(f"  {'✅' if result == 'TP' else '🔴'} {symbol} {result} | "
                f"{direction} | PnL: ${pnl:+.2f} | Balance: ${state['balance']:.2f} | "
                f"{state['wins']}W/{state['losses']}L ({wr:.1f}%)")

    emoji = "✅" if result == "TP" else "🔴"
    discord_send(
        f"{emoji} **CLOSED — {symbol} (turtle_soup)**\n"
        f"```\n{direction} | {result}\nEntry: ${entry:.4f} → Exit: ${exit_price:.4f}\n"
        f"PnL: ${pnl:+.2f} | Balance: ${state['balance']:.2f}\n"
        f"Record: {state['wins']}W / {state['losses']}L ({wr:.1f}%)\n```"
    )
    return state


def scan_for_entry(state, symbol, ltf_candles, htf_candles, config, max_trades, rl_scorer):
    if symbol in state["positions"] or symbol in state.get("pending_orders", {}):
        return state, None
    if len(state["positions"]) + len(state.get("pending_orders", {})) >= max_trades:
        return state, None

    # V8: daily loss stop — no new entries for the rest of the UTC day
    if entries_halted(state, config, datetime.now(timezone.utc)):
        return state, None

    engine = TurtleSoupEngine(config, rl_scorer=rl_scorer)
    strat_logger = logging.getLogger("strategy.turtle_soup")
    old_level = strat_logger.level
    strat_logger.setLevel(logging.WARNING)

    trades, scan_metrics = engine.run(
        ltf_candles["open"], ltf_candles["high"],
        ltf_candles["low"], ltf_candles["close"],
        ltf_candles["timestamps"],
        htf_candles["open"], htf_candles["high"],
        htf_candles["low"], htf_candles["close"],
        htf_candles["timestamps"],
        ltf_candles["volume"],
    )
    strat_logger.setLevel(old_level)

    if not trades:
        return state, scan_metrics

    n = ltf_candles["n"]
    timestamps = ltf_candles["timestamps"]
    current_price = ltf_candles["close"][-1]

    candidates = [t for t in trades if t.result == "OPEN"] + \
                 [t for t in trades if t.result in ("TP", "SL") and (n - t.entry_bar) < 96]
    candidates.sort(key=lambda t: t.entry_bar, reverse=True)

    for trade in candidates:
        entry_ts = int(timestamps[min(trade.entry_bar, n - 1)])
        last_seen_ts = state.get("seen_signals", {}).get(symbol, 0)
        if entry_ts <= last_seen_ts:
            continue

        bars_ago = n - trade.entry_bar
        if bars_ago > 672:
            state.setdefault("seen_signals", {})[symbol] = entry_ts
            continue

        # ============================================================
        # V9 ENTRY: rest a maker LIMIT order at the breaker zone.
        # A limit order at a known level cannot slip. It also self-selects:
        # on the 238-signal replay, setups that came back to their level won
        # 37.2% (+$1039) while setups that ran away won 25.7% (-$22).
        # ============================================================
        direction = "LONG" if trade.direction == Direction.LONG else "SHORT"

        if trade.direction == Direction.LONG:
            if trade.entry_price <= trade.stop_loss or trade.entry_price >= trade.take_profit:
                state.setdefault("seen_signals", {})[symbol] = entry_ts
                continue
        else:
            if trade.entry_price >= trade.stop_loss or trade.entry_price <= trade.take_profit:
                state.setdefault("seen_signals", {})[symbol] = entry_ts
                continue

        risk_mult, throttle_reason = risk_multiplier(state, config)

        if config.entry_order_type == "LIMIT":
            state, reject = place_limit_order(
                state, symbol, trade, config, direction, bars_ago, risk_mult, throttle_reason)
            state.setdefault("seen_signals", {})[symbol] = entry_ts
            if reject:
                logger.debug(f"  [{symbol}] rejected: {reject}")
                continue
            break

        # --- legacy MARKET path (kept for A/B comparison, not recommended) ---
        deviation = abs(current_price - trade.entry_price) / (trade.entry_price + 1e-12)
        if deviation > config.max_entry_deviation:
            state.setdefault("seen_signals", {})[symbol] = entry_ts
            continue
        size, risk_amount, notional, reject = size_position(
            state["balance"], current_price, trade.stop_loss, config, risk_mult,
            committed=committed_notional(state),
            open_dir_risk=open_directional_risk(state, direction))
        state.setdefault("seen_signals", {})[symbol] = entry_ts
        if reject:
            continue
        rr = trade.risk_reward if trade.risk_reward > 0 else 3.0
        sl_dist = abs(current_price - trade.stop_loss)
        tp = (current_price + sl_dist * rr) if direction == "LONG" else (current_price - sl_dist * rr)
        entry_fee = notional * config.taker_fee
        state["balance"] -= entry_fee
        state["total_fees"] = state.get("total_fees", 0.0) + entry_fee
        state["positions"][symbol] = {
            "symbol": symbol, "direction": direction, "strategy": "turtle_soup",
            "signal_entry": round(trade.entry_price, 8),
            "entry_price": round(current_price, 8),
            "stop_loss": round(trade.stop_loss, 8),
            "take_profit": round(tp, 8),
            "position_size": round(size, 8),
            "notional": round(notional, 2),
            "risk_amount": round(risk_amount, 2),
            "entry_fee": round(entry_fee, 4),
            "entry_time": datetime.now(timezone.utc).isoformat(),
            "target_rr": round(rr, 2), "target_type": trade.target_type,
            "htf_bias": trade.htf_bias,
            "rl_confidence": round(trade.rl_confidence, 3),
            "rl_features": trade.rl_features.tolist() if trade.rl_features is not None else None,
            "risk_throttle": throttle_reason, "signal_bars_ago": bars_ago,
            "mfe": 0.0, "mae": 0.0,
        }
        logger.info(f"  🚨 MARKET {symbol} {direction} @ ${current_price:.6f}")
        break

    return state, scan_metrics


def send_status(state, hourly_metrics=None, rl_scorer=None):
    total_trades = state["wins"] + state["losses"]
    wr = state["wins"] / max(total_trades, 1) * 100
    pnl_pct = (state["total_pnl"] / max(state["initial_balance"], 1)) * 100

    open_lines = "None"
    if state["positions"]:
        lines = [f"  {s}: {p['direction']} @ ${p['entry_price']:.4f}"
                 for s, p in state["positions"].items()]
        open_lines = "\n".join(lines)

    rl_info = ""
    if rl_scorer:
        stats = rl_scorer.get_stats()
        rl_info = f"\n🧠 RL: {stats['trades_seen']} trades learned, avg_reward={stats['avg_reward']:.4f}"

    msg = (
        f"📊 **TS Hourly Report**\n"
        f"```\n💰 Balance: ${state['balance']:.2f}\n"
        f"📈 PnL: ${state['total_pnl']:+.2f} ({pnl_pct:+.1f}%)\n"
        f"📊 {state['wins']}W / {state['losses']}L ({wr:.1f}%)\n"
        f"📂 Open: {len(state['positions'])}\n{open_lines}\n```"
        f"{rl_info}"
    )
    discord_send(msg)

    if hourly_metrics:
        m = hourly_metrics
        pipeline_msg = (
            f"⚙️ **Pipeline** (this hour)\n```\n"
            f"Sweeps: {m.total_sweeps:,} | MSS: {m.mss_promoted:,}\n"
            f"Entries: {m.entries_turtle_soup}\n"
            f"Top rejection: {m.top_bottleneck()}\n```"
        )
        discord_send(pipeline_msg)


# ============================================================
# Main loop
# ============================================================
def run_live(htf="1h", ltf="15m", balance=500.0, symbols=None, max_trades=8):
    htf_config = TF_MAP.get(htf)
    ltf_config = TF_MAP.get(ltf)
    if not htf_config or not ltf_config:
        logger.error(f"Unknown TF: htf={htf}, ltf={ltf}")
        return

    ensure_dirs()
    logger.info(f"  DATA_DIR={os.path.abspath(DATA_DIR)} (state: {STATE_FILE})")

    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    config = StrategyConfig()
    config.initial_balance = balance
    CONFIG_REF[0] = config          # V9: fee model handle for check_sl_tp

    rl_scorer = RLConfidenceScorer(feature_dim=24, hidden_dim=64, model_path=RL_MODEL_FILE)
    rl_scorer.load(_resolve_existing(RL_MODEL_FILE, LEGACY_RL_MODEL_FILE) or RL_MODEL_FILE)

    state = load_state()
    if state["initial_balance"] == 0:
        state["initial_balance"] = balance
        state["balance"] = balance
        # Seed the drawdown reference. Without this peak_balance stays 0 and the
        # first losing trade latches it to the post-loss balance, so the -12%/-18%
        # throttles measure drawdown from a depressed peak and fire late.
        state["peak_balance"] = balance
        save_state(state)

    logger.info("=" * 60)
    logger.info(f"  TURTLE SOUP V9 — {config.entry_order_type} entry | "
                f"{config.execution_mode.upper()} | risk {config.risk_per_trade*100:.1f}%")
    logger.info(f"  HTF: {htf} | LTF: {ltf} | Coins: {len(symbols)}")
    logger.info(f"  Balance: ${state['balance']:.2f} | RL: {rl_scorer.get_stats()}")
    logger.info("=" * 60)

    discord_send(
        f"🐢 **TURTLE SOUP BOT STARTED**\n```\nHTF: {htf} | LTF: {ltf}\n"
        f"Coins: {len(symbols)} | Balance: ${state['balance']:.2f}\n"
        f"Strategy: Sweep → MSS → Breaker → 1:3 RR\n"
        f"RL Scorer: {rl_scorer.get_stats()['trades_seen']} trades learned\n```"
    )

    hourly_metrics = PipelineMetrics()

    while True:
        try:
            scan_start = time.time()
            ts_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")

            logger.info(f"[{ts_str}] Scanning {len(symbols)} coins... "
                        f"(Open: {len(state['positions'])} | Balance: ${state['balance']:.2f})")

            signals_found = 0
            coins_scanned = 0

            for symbol in symbols:
                time.sleep(0.5)

                ltf_candles = fetch_candles(symbol, ltf_config["interval"], ltf_config["fetch"])
                if ltf_candles is None:
                    continue
                htf_candles = fetch_candles(symbol, htf_config["interval"], htf_config["fetch"])
                if htf_candles is None:
                    continue
                coins_scanned += 1

                bar_hi, bar_lo = ltf_candles["high"][-1], ltf_candles["low"][-1]

                # V9: resolve resting limit orders first (fill or expire)
                if symbol in state.get("pending_orders", {}):
                    state = process_pending_order(state, symbol, bar_hi, bar_lo, config)

                if symbol in state["positions"]:
                    if config.track_excursions:
                        state = track_excursion(state, symbol, bar_hi, bar_lo)
                    state = check_sl_tp(state, symbol, bar_hi, bar_lo, rl_scorer)

                positions_before = len(state["positions"])
                state, scan_metrics = scan_for_entry(
                    state, symbol, ltf_candles, htf_candles,
                    config, max_trades, rl_scorer,
                )
                if len(state["positions"]) > positions_before:
                    signals_found += 1

                if scan_metrics:
                    for attr in [
                        "total_sweeps", "total_bos",
                        "sweeps_accepted", "mss_promoted",
                        "entries_turtle_soup", "entries_total",
                        "entry_rl_rejected",
                    ]:
                        setattr(hourly_metrics, attr,
                                getattr(hourly_metrics, attr) + getattr(scan_metrics, attr))

            elapsed = time.time() - scan_start
            logger.info(f"  Scan: {coins_scanned}/{len(symbols)} coins, "
                        f"{signals_found} signals, {elapsed:.1f}s")

            save_state(state)

            current_hour = datetime.now(timezone.utc).hour
            if current_hour != state.get("last_status_hour", -1):
                state["last_status_hour"] = current_hour
                send_status(state, hourly_metrics, rl_scorer)
                discord_send_csv(state)
                save_state(state)
                hourly_metrics = PipelineMetrics()

            now_ts = int(time.time())
            next_close = ((now_ts // ltf_config["seconds"]) + 1) * ltf_config["seconds"]
            wait_seconds = max(next_close - now_ts + 15, 30)
            logger.info(f"  Next scan in {wait_seconds:.0f}s\n")
            time.sleep(wait_seconds)

        except KeyboardInterrupt:
            logger.info("\nStopping...")
            save_state(state)
            rl_scorer.save(RL_MODEL_FILE)
            discord_send(f"⚠️ **TS BOT STOPPED** | Balance: ${state['balance']:.2f}")
            break
        except Exception as e:
            logger.error(f"Error: {e}", exc_info=True)
            save_state(state)
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description="Turtle Soup — MTF Paper Trading + RL")
    parser.add_argument("--htf", default="1h", choices=["1h", "4h"])
    parser.add_argument("--ltf", default="15m", choices=["5m", "15m"])
    parser.add_argument("--balance", type=float, default=500.0)
    parser.add_argument("--max-trades", type=int, default=8)
    args = parser.parse_args()
    run_live(htf=args.htf, ltf=args.ltf, balance=args.balance, max_trades=args.max_trades)


if __name__ == "__main__":
    main()
