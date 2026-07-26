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

## Backtest Results

All figures below are **measured** by `backtest_v9.py` over real Binance klines,
2021-01-01 → 2026-01-31 (178,203 15m bars per symbol), $500 start, spot,
maker-in/taker-out fees on notional, sequential compounding, causal pivots.

Earlier README figures (1,423 trades / +541% / PF 1.247) were produced before
the V9 fee model and before the look-ahead fix, and are withdrawn.

### Per symbol (V9.1 baseline, no partial exits)

| Symbol | n | PF | Max DD | expR (95% CI) |
|---|---|---|---|---|
| BTCUSDT | 1534 | 1.15 | -43.9% | +0.078 ± 0.089 (not significant) |
| ETHUSDT | 1642 | 1.05 | -35.7% | +0.069 ± 0.086 (not significant) |
| BNBUSDT | 1536 | 1.40 | -35.9% | +0.161 ± 0.091 |
| SOLUSDT | 1540 | 1.39 | -31.3% | +0.239 ± 0.093 |
| XRPUSDT | 1694 | 1.19 | -38.9% | +0.127 ± 0.086 |
| ADAUSDT | 1622 | 1.17 | -30.8% | +0.112 ± 0.087 |
| DOGEUSDT | 1673 | 1.13 | -34.5% | +0.163 ± 0.088 |

Per-symbol runs each start at $500 independently; they do **not** model the
shared balance the live bot uses across ~50 pairs, so they overstate portfolio
capacity. Percentage returns are omitted deliberately — sequential compounding
on a coin that appreciated 100x produces figures that are not comparable
between symbols. PF and max drawdown are the scale-free metrics.

On BTC and ETH the per-trade edge is **not** statistically distinguishable from
zero at 95% on ~1,600 trades. The edge is thin and regime-dependent.

### BTCUSDT year by year (parameters fixed, no refitting)

| Year | n | WR | PF | PnL | Equity |
|---|---|---|---|---|---|
| 2021 | 368 | 23.6% | 0.95 | -$58 | $442 |
| 2022 | 324 | 22.2% | 0.89 | -$67 | $376 |
| 2023 | 260 | 32.3% | 1.23 | +$156 | $532 |
| 2024 | 329 | 30.7% | 1.34 | +$537 | $1069 |
| 2025 | 230 | 27.8% | 1.01 | +$10 | $1080 |
| 2026 | 23 | 52.2% | 3.10 | +$309 | $1389 |

Breakeven WR for the fixed 3R target is 1/(1+3) = 25.0%. The two losing years
are exactly the two years WR fell below it.

**Ablation.** Removing the equity throttles takes the same BTC run from +177.8%
to -34% with the account reaching $50 in 2022. The throttles are load-bearing.

## Known limitations
- Backtests run without the RL confidence filter; live runs with it enabled.
  The filter has never been shown to add value — see `MIGRATION_V9.md`.
- The backtest enters at the breaker price on the signal bar. Limit-order fill
  and TTL expiry exist only in `run_live.py`, so the fill rate is not simulated.
- Paper fills assume a wick touch fills a resting limit order.
- Nothing coordinates correlated positions across symbols.
