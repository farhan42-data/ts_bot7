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
        "SL", "TP", "Exit Price", "PnL ($)", "Result", "Risk ($)", "RR",
        "HTF Bias", "RL Confidence", "Entry Time", "Exit Time"
    ])
    for t in completed:
        writer.writerow([
            "CLOSED", t.get("symbol", ""), t.get("direction", ""),
            t.get("strategy", ""), t.get("signal_entry", ""),
            t.get("entry_price", ""), t.get("stop_loss", ""),
            t.get("take_profit", ""), t.get("exit_price", ""),
            t.get("pnl", ""), t.get("result", ""),
            t.get("risk_amount", ""), t.get("target_rr", ""),
            t.get("htf_bias", ""), t.get("rl_confidence", ""),
            t.get("entry_time", ""), t.get("exit_time", ""),
        ])
    for sym, pos in positions.items():
        writer.writerow([
            "OPEN", pos.get("symbol", sym), pos.get("direction", ""),
            pos.get("strategy", ""), pos.get("signal_entry", ""),
            pos.get("entry_price", ""), pos.get("stop_loss", ""),
            pos.get("take_profit", ""), "", "", "OPEN",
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
    "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "MATICUSDT", "SHIBUSDT", "LTCUSDT", "ATOMUSDT", "UNIUSDT",
    "NEARUSDT", "APTUSDT", "OPUSDT", "ARBUSDT", "SUIUSDT",
    "PEPEUSDT", "FILUSDT", "INJUSDT", "FETUSDT", "WIFUSDT",
    "TRXUSDT", "AAVEUSDT", "MKRUSDT", "GRTUSDT", "IMXUSDT",
    "RNDRUSDT", "TIAUSDT", "SEIUSDT", "STXUSDT", "ORDIUSDT",
    "RUNEUSDT", "ICPUSDT", "VETUSDT", "FTMUSDT", "SANDUSDT",
    "MANAUSDT", "ALGOUSDT", "XTZUSDT", "EOSUSDT", "AXSUSDT",
    "GALAUSDT", "CHZUSDT", "APEUSDT", "LDOUSDT", "DYDXUSDT",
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
STATE_FILE = "logs/ts_live_state.json"
RL_MODEL_FILE = "models/rl_scorer.json"


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            state = json.load(f)
        state.setdefault("seen_signals", {})
        state.setdefault("rl_trades_logged", 0)
        return state
    return {
        "balance": 0, "initial_balance": 0,
        "positions": {}, "completed_trades": [],
        "total_pnl": 0, "wins": 0, "losses": 0,
        "last_scan_ts": 0, "last_status_hour": -1,
        "seen_signals": {}, "rl_trades_logged": 0,
    }


def save_state(state):
    os.makedirs("logs", exist_ok=True)
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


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
    pnl = (exit_price - entry) * size if direction == "LONG" else (entry - exit_price) * size
    pnl -= abs(pnl) * 0.0004

    state["balance"] += pnl
    state["total_pnl"] += pnl
    if pnl > 0:
        state["wins"] += 1
    else:
        state["losses"] += 1

    if rl_scorer and "rl_features" in pos and pos["rl_features"]:
        features = np.array(pos["rl_features"])
        reward = pos.get("target_rr", 3.0) if result == "TP" else -1.0
        rl_scorer.record_trade(features, reward, {"symbol": symbol, "result": result})
        state["rl_trades_logged"] = state.get("rl_trades_logged", 0) + 1
        if state["rl_trades_logged"] % 10 == 0:
            rl_scorer.save(RL_MODEL_FILE)

    trade_record = {
        **{k: v for k, v in pos.items() if k != "rl_features"},
        "exit_price": round(exit_price, 6),
        "pnl": round(pnl, 2), "result": result,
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
    if symbol in state["positions"]:
        return state, None
    if len(state["positions"]) >= max_trades:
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

        if trade.direction == Direction.LONG:
            if current_price <= trade.stop_loss or current_price >= trade.take_profit:
                state.setdefault("seen_signals", {})[symbol] = entry_ts
                continue
        else:
            if current_price >= trade.stop_loss or current_price <= trade.take_profit:
                state.setdefault("seen_signals", {})[symbol] = entry_ts
                continue

        direction = "LONG" if trade.direction == Direction.LONG else "SHORT"
        balance = state["balance"]
        risk_amount = balance * config.risk_per_trade
        sl_distance = abs(current_price - trade.stop_loss)
        if sl_distance <= 0:
            state.setdefault("seen_signals", {})[symbol] = entry_ts
            continue

        position_size = risk_amount / sl_distance
        rr = trade.risk_reward if trade.risk_reward > 0 else 3.0
        if trade.direction == Direction.LONG:
            recalc_tp = current_price + (sl_distance * rr)
        else:
            recalc_tp = current_price - (sl_distance * rr)

        pos = {
            "symbol": symbol,
            "direction": direction,
            "strategy": "turtle_soup",
            "signal_entry": round(trade.entry_price, 6),
            "entry_price": round(current_price, 6),
            "stop_loss": round(trade.stop_loss, 6),
            "take_profit": round(recalc_tp, 6),
            "position_size": round(position_size, 6),
            "entry_time": datetime.now(timezone.utc).isoformat(),
            "risk_amount": round(risk_amount, 2),
            "target_rr": round(rr, 2),
            "target_type": trade.target_type,
            "htf_bias": trade.htf_bias,
            "rl_confidence": round(trade.rl_confidence, 3),
            "rl_features": trade.rl_features.tolist() if trade.rl_features is not None else None,
            "signal_bars_ago": bars_ago,
        }

        state["positions"][symbol] = pos
        state.setdefault("seen_signals", {})[symbol] = entry_ts

        logger.info(f"  🚨 NEW {symbol} {direction} (turtle_soup) | "
                    f"Entry: ${current_price:.4f} | SL: ${trade.stop_loss:.4f} | "
                    f"TP: ${recalc_tp:.4f} | RR: 1:{rr:.1f} | "
                    f"RL: {trade.rl_confidence:.3f}")

        discord_send(
            f"🚨 **NEW — {symbol} (turtle_soup)**\n"
            f"```\n{direction} | HTF: {trade.htf_bias}\n"
            f"Entry: ${current_price:.4f}\nSL:    ${trade.stop_loss:.4f}\n"
            f"TP:    ${recalc_tp:.4f} (RR 1:{rr:.1f})\n"
            f"Risk:  ${risk_amount:.2f} | RL: {trade.rl_confidence:.3f}\n"
            f"Open:  {len(state['positions'])} positions\n```"
        )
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
def run_live(htf="1h", ltf="15m", balance=500.0, symbols=None, max_trades=10):
    htf_config = TF_MAP.get(htf)
    ltf_config = TF_MAP.get(ltf)
    if not htf_config or not ltf_config:
        logger.error(f"Unknown TF: htf={htf}, ltf={ltf}")
        return

    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if symbols is None:
        symbols = DEFAULT_SYMBOLS

    config = StrategyConfig()
    config.initial_balance = balance

    rl_scorer = RLConfidenceScorer(feature_dim=24, hidden_dim=64, model_path=RL_MODEL_FILE)
    rl_scorer.load(RL_MODEL_FILE)

    state = load_state()
    if state["initial_balance"] == 0:
        state["initial_balance"] = balance
        state["balance"] = balance
        save_state(state)

    logger.info("=" * 60)
    logger.info(f"  TURTLE SOUP — MTF PAPER TRADING + RL")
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

                if symbol in state["positions"]:
                    state = check_sl_tp(
                        state, symbol,
                        ltf_candles["high"][-1], ltf_candles["low"][-1],
                        rl_scorer,
                    )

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
    parser.add_argument("--max-trades", type=int, default=10)
    args = parser.parse_args()
    run_live(htf=args.htf, ltf=args.ltf, balance=args.balance, max_trades=args.max_trades)


if __name__ == "__main__":
    main()
