"""
V6 Backtesting Engine
======================
Takes Trade objects from MultiStrategyEngine and computes metrics.
"""
import numpy as np
from typing import List, Dict, Any
from dataclasses import dataclass, field


@dataclass
class BacktestResult:
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    total_pnl: float
    total_return: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    largest_win: float
    largest_loss: float
    avg_rr_achieved: float
    avg_bars_held: float
    expectancy: float
    max_drawdown: float
    sharpe_ratio: float
    tp_hits: int
    sl_hits: int
    equity_curve: np.ndarray
    trade_log: List[Dict[str, Any]]
    avg_target_rr: float = 0.0
    target_type_breakdown: Dict[str, int] = None
    strategy_breakdown: Dict[str, Dict] = None
    long_trades: int = 0
    short_trades: int = 0
    long_win_rate: float = 0.0
    short_win_rate: float = 0.0
    avg_trades_per_day: float = 0.0


def run_backtest(trades, initial_balance=10000.0, total_bars=0, bars_per_day=96):
    if not trades:
        return BacktestResult(
            total_trades=0, winning_trades=0, losing_trades=0, win_rate=0,
            total_pnl=0, total_return=0, profit_factor=0,
            avg_win=0, avg_loss=0, largest_win=0, largest_loss=0,
            avg_rr_achieved=0, avg_bars_held=0, expectancy=0,
            max_drawdown=0, sharpe_ratio=0, tp_hits=0, sl_hits=0,
            equity_curve=np.array([initial_balance]), trade_log=[],
            target_type_breakdown={}, strategy_breakdown={},
        )

    closed = [t for t in trades if t.result in ("TP", "SL")]
    pnls = [t.pnl for t in closed]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    n_trades = len(closed)
    n_wins = len(wins)
    n_losses = len(losses)
    win_rate = n_wins / max(n_trades, 1)
    total_pnl = sum(pnls)

    avg_win = float(np.mean(wins)) if wins else 0
    avg_loss = float(np.mean(losses)) if losses else 0
    largest_win = max(pnls) if pnls else 0
    largest_loss = min(pnls) if pnls else 0

    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 1e-8
    profit_factor = gross_profit / gross_loss

    avg_bars = float(np.mean([t.bars_held for t in closed])) if closed else 0
    expectancy = float(np.mean(pnls)) if pnls else 0
    tp_hits = sum(1 for t in closed if t.result == "TP")
    sl_hits = sum(1 for t in closed if t.result == "SL")

    rr_list = []
    for t in closed:
        risk = abs(t.entry_price - t.stop_loss)
        reward = (t.exit_price - t.entry_price) if t.direction == 1 else (t.entry_price - t.exit_price)
        if risk > 0:
            rr_list.append(reward / risk)
    avg_rr = float(np.mean(rr_list)) if rr_list else 0

    target_rrs = [t.risk_reward for t in closed if t.risk_reward > 0]
    avg_target_rr = float(np.mean(target_rrs)) if target_rrs else 0

    target_types = {}
    for t in closed:
        tt = t.target_type or "unknown"
        target_types[tt] = target_types.get(tt, 0) + 1

    # Strategy breakdown
    strat_map = {0: "turtle_soup", 1: "fvg_retrace", 2: "ob_bounce"}
    strategy_breakdown = {}
    for stype in [0, 1, 2]:
        sname = strat_map[stype]
        st = [t for t in closed if t.strategy_type == stype]
        sw = [t for t in st if t.pnl > 0]
        strategy_breakdown[sname] = {
            "trades": len(st),
            "wins": len(sw),
            "losses": len(st) - len(sw),
            "win_rate": len(sw) / max(len(st), 1),
            "total_pnl": sum(t.pnl for t in st),
        }

    # Long/Short
    long_closed = [t for t in closed if t.direction == 1]
    short_closed = [t for t in closed if t.direction == -1]
    long_wins = sum(1 for t in long_closed if t.pnl > 0)
    short_wins = sum(1 for t in short_closed if t.pnl > 0)

    # Equity curve
    equity = initial_balance
    equity_curve = [initial_balance]
    sorted_trades = sorted(closed, key=lambda t: t.entry_bar)
    for t in sorted_trades:
        equity += t.pnl
        equity_curve.append(equity)
    equity_curve = np.array(equity_curve)

    peak = np.maximum.accumulate(equity_curve)
    dd = (peak - equity_curve) / np.where(peak > 0, peak, 1)
    max_dd = float(np.max(dd)) if len(dd) > 0 else 0

    if len(pnls) > 1:
        sharpe = float(np.mean(pnls) / (np.std(pnls) + 1e-8) * np.sqrt(len(pnls)))
    else:
        sharpe = 0

    # Trades per day
    if total_bars > 0 and bars_per_day > 0:
        total_days = total_bars / bars_per_day
        avg_trades_per_day = n_trades / max(total_days, 1)
    else:
        avg_trades_per_day = 0

    trade_log = []
    for t in trades:
        entry = {
            "direction": "LONG" if t.direction == 1 else "SHORT",
            "strategy": strat_map.get(t.strategy_type, "unknown"),
            "entry_bar": t.entry_bar,
            "entry_price": round(t.entry_price, 2),
            "stop_loss": round(t.stop_loss, 2),
            "take_profit": round(t.take_profit, 2),
            "exit_bar": t.exit_bar,
            "exit_price": round(t.exit_price, 2),
            "pnl": round(t.pnl, 2),
            "result": t.result,
            "bars_held": t.bars_held,
            "target_rr": round(t.risk_reward, 2),
            "target_type": t.target_type,
            "htf_bias": t.htf_bias,
            "rl_confidence": round(t.rl_confidence, 3),
        }
        trade_log.append(entry)

    return BacktestResult(
        total_trades=n_trades,
        winning_trades=n_wins,
        losing_trades=n_losses,
        win_rate=win_rate,
        total_pnl=total_pnl,
        total_return=total_pnl / initial_balance,
        profit_factor=profit_factor,
        avg_win=avg_win,
        avg_loss=avg_loss,
        largest_win=largest_win,
        largest_loss=largest_loss,
        avg_rr_achieved=avg_rr,
        avg_bars_held=avg_bars,
        expectancy=expectancy,
        max_drawdown=max_dd,
        sharpe_ratio=sharpe,
        tp_hits=tp_hits,
        sl_hits=sl_hits,
        equity_curve=equity_curve,
        trade_log=trade_log,
        avg_target_rr=avg_target_rr,
        target_type_breakdown=target_types,
        strategy_breakdown=strategy_breakdown,
        long_trades=len(long_closed),
        short_trades=len(short_closed),
        long_win_rate=long_wins / max(len(long_closed), 1),
        short_win_rate=short_wins / max(len(short_closed), 1),
        avg_trades_per_day=avg_trades_per_day,
    )


def print_report(result, title="BACKTEST REPORT"):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

    print(f"\n{'PERFORMANCE':=^50}")
    print(f"  Total Trades:        {result.total_trades:>10d}")
    print(f"  Win Rate:            {result.win_rate:>10.2%}")
    print(f"  Total PnL:           ${result.total_pnl:>10.2f}")
    print(f"  Total Return:        {result.total_return:>10.2%}")
    print(f"  Profit Factor:       {result.profit_factor:>10.3f}")
    print(f"  Expectancy:          ${result.expectancy:>10.2f}")
    print(f"  Sharpe Ratio:        {result.sharpe_ratio:>10.3f}")
    if result.avg_trades_per_day > 0:
        print(f"  Avg Trades/Day:      {result.avg_trades_per_day:>10.2f}")

    print(f"\n{'TRADE STATS':=^50}")
    print(f"  TP Hits:             {result.tp_hits:>10d}")
    print(f"  SL Hits:             {result.sl_hits:>10d}")
    print(f"  Avg Win:             ${result.avg_win:>10.2f}")
    print(f"  Avg Loss:            ${result.avg_loss:>10.2f}")
    print(f"  Largest Win:         ${result.largest_win:>10.2f}")
    print(f"  Largest Loss:        ${result.largest_loss:>10.2f}")
    print(f"  Avg RR Achieved:     {result.avg_rr_achieved:>10.2f}")
    print(f"  Avg Target RR:       {result.avg_target_rr:>10.2f}")
    print(f"  Avg Bars Held:       {result.avg_bars_held:>10.1f}")

    print(f"\n{'DIRECTION':=^50}")
    print(f"  Long:  {result.long_trades:>5d}  (WR: {result.long_win_rate:.2%})")
    print(f"  Short: {result.short_trades:>5d}  (WR: {result.short_win_rate:.2%})")

    if result.strategy_breakdown:
        print(f"\n{'STRATEGY BREAKDOWN':=^50}")
        for sname, sdata in result.strategy_breakdown.items():
            if sdata["trades"] > 0:
                print(f"  {sname:<20} {sdata['trades']:>5d} trades  "
                      f"WR: {sdata['win_rate']:.2%}  "
                      f"PnL: ${sdata['total_pnl']:>8.2f}")

    if result.target_type_breakdown:
        print(f"\n{'TARGET TYPES':=^50}")
        for tt, count in sorted(result.target_type_breakdown.items(), key=lambda x: -x[1]):
            print(f"  {tt:<20} {count:>10d}")

    print(f"\n{'RISK':=^50}")
    print(f"  Max Drawdown:        {result.max_drawdown:>10.2%}")
    print(f"  Final Equity:        ${result.equity_curve[-1]:>10.2f}")

    if result.trade_log:
        print(f"\n{'SAMPLE TRADES (first 15)':=^70}")
        print(f"  {'#':>3} {'Dir':>5} {'Strat':>14} {'Entry$':>10} {'SL$':>10} "
              f"{'TP$':>10} {'Exit$':>10} {'PnL$':>10} {'Res':>4} {'RR':>5}")
        print("  " + "-" * 92)
        for idx, t in enumerate(result.trade_log[:15]):
            print(f"  {idx+1:>3} {t['direction']:>5} {t['strategy']:>14} "
                  f"{t['entry_price']:>10.2f} {t['stop_loss']:>10.2f} "
                  f"{t['take_profit']:>10.2f} {t['exit_price']:>10.2f} "
                  f"{t['pnl']:>10.2f} {t['result']:>4} {t['target_rr']:>5.1f}")
        if len(result.trade_log) > 15:
            print(f"  ... and {len(result.trade_log) - 15} more trades")

    print("\n" + "=" * 70)
