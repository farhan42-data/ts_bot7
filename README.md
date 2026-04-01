# Turtle Soup (TS) Trading Bot

## Strategy
**ICT Turtle Soup Reversal Model** — False breakout / liquidity sweep reversal

1. **Spot Turtle Soup** — Price sweeps past a swing high/low, triggering stop-losses
2. **Confirm MSS** — Market Structure Shift (BOS/CHoCH) confirms reversal
3. **Define Breaker Block** — Failed structure zone becomes entry area
4. **Execute** — Enter on breaker retest, SL beyond sweep extreme, TP at 1:3 RR

## Architecture
- **HTF (1H)** — Directional bias from internal structure trend
- **LTF (15m)** — Sweep detection, MSS confirmation, breaker entry
- **RL Scorer** — Neural network confidence filter, learns from every trade
- **Railway-ready** — Procfile + env vars for instant deployment

## Feature Modules Used
- `swing_points.py` — Pivot detection (LuxAlgo PineScript translation)
- `market_structure.py` — BOS/CHoCH detection for MSS
- `liquidity.py` — Liquidity level building + sweep detection
- `equal_high_low.py` — Equal highs/lows as additional liquidity
- `regime.py` — ATR, ADX, volatility computation
- `zones.py` — Premium/discount zone classification

## Usage
```bash
# Backtest on 5 years BTC data
python run_backtest.py

# Live paper trading (50 coins)
python run_live.py --balance 500

# Custom timeframes
python run_live.py --htf 4h --ltf 15m --max-trades 10
```

## Backtest Results (5yr BTC, 15m entry / 1H bias)
- **Total Trades:** 1,423
- **Win Rate:** 32.33%
- **Total Return:** 541%
- **Profit Factor:** 1.247
- **Sharpe Ratio:** 2.713
- **Max Drawdown:** 51.02%
- **Avg Trades/Day:** 0.77 (BTC only)
- **Best Month:** Jul 2024 (+$4,669)
- **Worst Month:** Sep 2023 (-$13,053)

## Out-of-Sample Test (20%)
- **Win Rate:** 31.67%
- **Total Return:** 102%
- **Profit Factor:** 1.296
- **Max Drawdown:** 25.42%
