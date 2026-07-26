"""
Turtle Soup Strategy Backtest Runner
========================================
Runs backtests on BTC 5-year data with the Turtle Soup reversal model.
"""
import sys
import os
import time
import logging
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig, DataConfig
from data.loader import load_csv
from strategy.turtle_soup import TurtleSoupEngine
from backtest.engine import run_backtest, print_report
from rl.scorer import RLConfidenceScorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_data():
    """Load all timeframe data."""
    data = {}
    files = {
        "15m": "data/btcusdt_15m_2021_2026.csv",
        "1h": "data/btcusdt_1hr_2021_2026.csv",
        "4h": "data/btcusdt_4hr_2021_2026.csv",
    }
    for tf, path in files.items():
        if not os.path.exists(path):
            logger.error(f"Not found: {path}")
            sys.exit(1)
        data[tf] = load_csv(path)
        logger.info(f"  {tf}: {len(data[tf]):,} bars")
    return data


def align_data(htf_df, ltf_df):
    start = max(htf_df.index[0], ltf_df.index[0])
    end = min(htf_df.index[-1], ltf_df.index[-1])
    return htf_df.loc[start:end], ltf_df.loc[start:end]


def run_single_backtest(config, htf_df, ltf_df, rl_scorer=None, title=""):
    """Run a single backtest configuration."""
    htf_df, ltf_df = align_data(htf_df, ltf_df)

    # Offline training run: replay learning is intentional here.
    strategy = TurtleSoupEngine(config, rl_scorer=rl_scorer, train_on_replay=True)

    ltf_ts = ltf_df.index.values.astype(np.int64) // 10**9
    htf_ts = htf_df.index.values.astype(np.int64) // 10**9

    t0 = time.time()
    trades, metrics = strategy.run(
        ltf_df["open"].values, ltf_df["high"].values,
        ltf_df["low"].values, ltf_df["close"].values, ltf_ts,
        htf_df["open"].values, htf_df["high"].values,
        htf_df["low"].values, htf_df["close"].values, htf_ts,
        ltf_df["volume"].values,
    )
    elapsed = time.time() - t0
    logger.info(f"  Strategy ran in {elapsed:.1f}s")

    n_ltf = len(ltf_df)
    result = run_backtest(trades, config.initial_balance, total_bars=n_ltf, bars_per_day=96)
    print_report(result, title or "TURTLE SOUP BACKTEST")

    return trades, metrics, result


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    data = load_data()
    htf_df = data["1h"]
    ltf_df = data["15m"]

    # ============================================
    # BACKTEST: Full period with RL scorer
    # ============================================
    config = StrategyConfig()
    rl_scorer = RLConfidenceScorer(feature_dim=24, hidden_dim=64)

    logger.info("\n" + "=" * 70)
    logger.info("  TURTLE SOUP STRATEGY BACKTEST — FULL PERIOD (5 YEARS)")
    logger.info("=" * 70)

    trades, metrics, result = run_single_backtest(
        config, htf_df, ltf_df, rl_scorer=rl_scorer,
        title="TURTLE SOUP (HTF=1H, LTF=15m) — WITH RL SCORER"
    )

    # Save RL model
    rl_scorer.save("models/rl_scorer.json")
    logger.info(f"RL Scorer stats: {rl_scorer.get_stats()}")

    # ============================================
    # Train/Test Split
    # ============================================
    n_ltf = len(ltf_df)
    split_idx = int(n_ltf * 0.8)

    train_trades = [t for t in trades if t.result in ("TP", "SL") and t.entry_bar < split_idx]
    test_trades = [t for t in trades if t.result in ("TP", "SL") and t.entry_bar >= split_idx]

    if train_trades:
        train_result = run_backtest(train_trades, config.initial_balance,
                                     total_bars=split_idx, bars_per_day=96)
        print_report(train_result, f"TRAIN PERIOD — bars 0 to {split_idx:,}")

    if test_trades:
        test_result = run_backtest(test_trades, config.initial_balance,
                                    total_bars=n_ltf - split_idx, bars_per_day=96)
        print_report(test_result, f"TEST PERIOD — bars {split_idx:,} to {n_ltf:,}")

    # ============================================
    # Monthly breakdown
    # ============================================
    print("\n" + "=" * 70)
    print("  MONTHLY BREAKDOWN")
    print("=" * 70)

    closed_trades = [t for t in trades if t.result in ("TP", "SL")]
    if closed_trades and hasattr(ltf_df.index, 'to_series'):
        ltf_ts_pd = ltf_df.index
        monthly_pnl = {}
        monthly_trades_count = {}
        for t in closed_trades:
            if t.entry_bar < len(ltf_ts_pd):
                ts = ltf_ts_pd[t.entry_bar]
                month_key = f"{ts.year}-{ts.month:02d}"
                monthly_pnl[month_key] = monthly_pnl.get(month_key, 0.0) + t.pnl
                monthly_trades_count[month_key] = monthly_trades_count.get(month_key, 0) + 1

        if monthly_pnl:
            sorted_months = sorted(monthly_pnl.keys())
            best_month = max(monthly_pnl, key=monthly_pnl.get)
            worst_month = min(monthly_pnl, key=monthly_pnl.get)

            print(f"\n  {'Month':<10} {'Trades':>8} {'PnL ($)':>12}")
            print("  " + "-" * 32)
            for m in sorted_months:
                pnl = monthly_pnl[m]
                cnt = monthly_trades_count[m]
                marker = " <<<" if m == best_month else (" !!!" if m == worst_month else "")
                print(f"  {m:<10} {cnt:>8} {pnl:>12.2f}{marker}")

            print(f"\n  Best month:  {best_month} (${monthly_pnl[best_month]:+.2f})")
            print(f"  Worst month: {worst_month} (${monthly_pnl[worst_month]:+.2f})")
            print(f"  Avg trades/month: {len(closed_trades) / max(len(sorted_months), 1):.1f}")

    # ============================================
    # Save trade log
    # ============================================
    log_path = f"logs/ts_trades_{int(time.time())}.json"
    with open(log_path, "w") as f:
        json.dump(result.trade_log, f, indent=2)
    logger.info(f"Trade log saved: {log_path}")

    return result


if __name__ == "__main__":
    main()
