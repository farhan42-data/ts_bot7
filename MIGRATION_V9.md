# Turtle Soup V9.1 — Look-ahead removal

## The signal chain was reading the future

`detect_pivots()` stored a pivot at index `i - size` but only discovered it at
bar `i`. Every consumer that scans the pivot arrays while iterating forward —
`detect_structure`, `build_liquidity_levels`, `compute_trailing_extremes` — read
each level up to `size` bars before it existed: 20 bars on LTF swings, 5 on
internal, 5x4h on HTF bias. A PineScript mis-port: Pine updates pivot state at
the detection bar, this updated it at the pivot bar.

Fixed by publishing each pivot at its confirmation bar, carrying the price from
its own bar (`causal_pivots=True`). Proven by prefix-invariance tests in
`test_causality.py`: for a causal function, truncating the future cannot change
the past. The causal path passes; the legacy path fails in pivots, structure
trend, HTF bias and trailing extremes.

**Cost of the fix** (BTCUSDT 15m, 2021-01→2026-01, 178,203 bars):

| | trades | return | max DD | PF |
|---|---|---|---|---|
| leaky (old) | 1396 | +397.8% | -46.1% | 1.25 |
| **causal (new baseline)** | **1534** | **+177.8%** | **-43.9%** | **1.15** |

The leak was worth about half the return. Everything previously reported by this
repo was inflated by it.

## Also corrected

- **Harness discarded exit slippage.** PnL came from `risk_reward` / `-1` rather
  than realized fill prices. Now `realized_r`, derived from actual exits.
- **`peak_balance` was never seeded** (`run_live.py`). It stayed 0, so the first
  losing trade latched the peak to the post-loss balance and the -12%/-18%
  drawdown throttles measured from a depressed reference and fired late. The
  backtest seeded it correctly, so it validated a throttle live did not have.
- **RL replay contamination** — `record_trade()` inside `engine.run()` retrained
  on the whole bar history every scan. Now behind `train_on_replay` (default
  False); offline training opts in.
- **State persistence** — `DATA_DIR` env var, atomic writes, legacy-path
  migration. Set `DATA_DIR=/data` on a Railway volume.
- **MFE/MAE in the backtest** — excursions were live-only, so trade management
  could not be evaluated on history at all.

## Diagnosis of the two losing years

Breakeven WR for a fixed target R is `1/(1+R)`. R=3 hard-codes a 25.0%
requirement. The losing years are exactly the years WR fell below it: 2021
23.6%, 2022 22.2%. Every profitable year is above. It is not a give-back
problem — losers reaching >=1R is 38.3% in 2021-22 vs 39.1% in 2023-26, i.e.
constant across regimes.

## Trade management: measured, and mostly a negative result

Partial exit at +1R, 7 symbols, 2021-01→2026-01:

- **keep the original stop**: max DD -7.4pts (6/7 improved), PF +0.01 (a wash),
  per-trade R dispersion -30% (7/7). A variance and drawdown reduction, not an
  edge improvement.
- **move stop to breakeven**: PF -0.06, worse on 5/7. On BTC it beat baseline
  in-sample (+42.2% vs +8.1%) and then lost out-of-sample (+77.7% vs +253.4%).
  Selected on IS, failed OOS. **Rejected.**
- **longs only**: better on BTC/ETH, worse on BNB/SOL/ADA/DOGE. The "shorts have
  no edge" reading was a BTC artifact. **Rejected.**

Partials ship disabled (`partial_exit_r=0.0`). Enabling is a risk-preference
call, not a free win.

## Honest statement of the edge

On BTC and ETH the per-trade expectancy is **not** statistically distinguishable
from zero at 95% on ~1,600 trades (BTC +0.078 ± 0.089, ETH +0.069 ± 0.086). It
is significant on BNB/SOL/XRP/ADA/DOGE. Thin, regime-dependent, and unproven on
the two most liquid pairs.

## Still open

- Backtests run **without** the RL filter; live runs **with** it. The filter has
  never been shown to add value and its training signal was contaminated.
  Recommend disabling it live until it can be validated.
- Limit-order fill and TTL expiry exist only in `run_live.py`. No backtest here
  validates the fill rate, so V9's headline change remains unvalidated.
- Nothing coordinates correlated positions. Per-symbol runs each assume a
  private $500 balance and overstate portfolio capacity.

---

# Turtle Soup V9 — Execution Rebuild

Optimised against the 238-trade live-paper report (`ts_report_20260614_0901.csv`)
with a full cost model: maker/taker fees on notional, limit-fill simulation,
and venue capacity limits.

## RETRACTION — the replay table previously here was invalid

An earlier version of this document led with a table claiming V9 returned +92%
with a -9.9% drawdown and Calmar 9.32. **That was not a backtest and has been withdrawn.**

It was produced by replaying the 238 recorded trade outcomes from
`ts_report_20260614_0901.csv` under new position sizing and fees. But V9 changes
both the entry price (limit at the zone) and the stop placement (0.3xATR), which
changes *which trades win and lose* — the exact column the replay held frozen.
The "limit orders select better trades" claim underneath it was also confounded:
the fill flag was a proxy for stop width (median 0.20% vs 3.07%), chi-square
p = 0.083, and 67% of the subset PnL came from 10 trades.

## Measured result (real backtest)

Engine executed over 178,202 real BTCUSDT 15m bars, Jan 2021 - Jan 2026.
$500 start, spot, 4H HTF bias, fees on notional, sequential compounding.

```
Final $809 (+61.8% over 5 years)    Max DD -36.5%
484 trades    WR 29.3%    PF 1.17    Calmar 1.69    fees $100
```

Year by year (parameters fixed throughout, no refitting):

| Year | n | WR | PF | PnL | Equity |
|---|---|---|---|---|---|
| 2021 | 150 | 23.3% | 0.96 | -$27 | $473 |
| 2022 | 22 | 18.2% | 0.52 | -$23 | $450 |
| 2023 | 0 | - | - | - | no trades |
| 2024 | 69 | 39.1% | 1.92 | +$127 | $577 |
| 2025 | 220 | 29.1% | 1.05 | +$45 | $622 |
| 2026 | 23 | 52.2% | 3.22 | +$187 | $809 |

Two losing years. All profit sits in 2024-2026. Split: 2021-2023 PF 0.93,
2024-2026 PF 1.33. Thin, regime-dependent edge — not a validated money machine.

**Ablation.** Removing the equity throttles turns the same system into
-90.1% with a -92.6% drawdown. The throttles are load-bearing.
Risk sizing: 2% gives the best Calmar; 5% makes the system negative.

Caveats: single symbol (BTC is the hardest/most efficient pair the bot trades),
and the paper fill model assumes a wick touch fills a resting limit order, which
is optimistic versus a real order book.

## What changed

### 1. LIMIT entry replaces MARKET entry  ← the big one
Turtle Soup enters at a *known* price (the breaker zone), so a resting maker
order works. A limit order cannot slip. Replay on 238 signals:

- came back to the level and filled (58%) → **37.2% WR, +$1039**
- ran away, never filled (42%) → **25.7% WR, -$22**

The trades a limit order misses are the losing cohort. This removes the 1.85%
average slippage *and* filters setups, in one change. Fee drops 0.04% → 0.02%.

### 2. Fees charged on notional, not PnL
Old: `pnl -= abs(pnl) * 0.0004` — understated cost ~10x on losers.
New: entry fee on fill (maker), exit fee on stop/TP (taker), both on notional.

### 3. Stop-distance band: 0.5% – 5.0%
Below 0.5%, size explodes (SHIB trades had 0.000% stops → infinite size).
Above 5%, the 3R target is unreachable in the holding window.
Best Calmar in sweep: 7.11 banded vs 5.54 unbanded.

### 4. Venue-aware sizing
`size_position()` enforces risk budget AND notional capacity. On spot the cap
(0.95x balance) binds first for tight stops — deliberately, since it shrinks
exactly the trades that would otherwise blow up. Spot 1x beat futures 3x on
Calmar (7.11 vs 6.51).

Real risk/trade = min(3%, 0.95 x stop%) → lands 0.48%–2.85% in the SL band.

### 5. Equity throttles (carried from V8, re-validated)
Daily stop -5%; risk x0.5 after 3 straight losses; x0.5 at -12% DD; x0.25 at -18%.
Worst observed streak in the data: 12 consecutive stops.

### 6. MFE/MAE instrumentation
Every trade now logs max favourable / adverse excursion in R. The current
reports contain no excursion data, which is why partial-TP levels could not be
tuned. After ~4 weeks this data makes that optimisation empirical.

## Config quick-reference

```python
entry_order_type    = "LIMIT"   # "MARKET" for legacy A/B
limit_order_ttl_bars = 8        # cancel unfilled after 8 LTF bars
execution_mode      = "spot"    # or "futures" (uses max_leverage)
risk_per_trade      = 0.03
min_sl_distance_pct = 0.005
max_sl_distance_pct = 0.05
maker_fee / taker_fee = 0.0002 / 0.0004
```

## Expected behaviour change
- ~50% fewer positions (58% fill rate on signals that pass the SL band)
- Discord shows 📋 LIMIT placed → ✅ FILLED or ⌛ EXPIRED
- Reports gain `mfe_R`, `mae_R`, `notional`, `entry_fee`, `exit_fee`, `risk_throttle`

## Validation before real money
Signal logic is untouched, but stop geometry and entry price both changed, so the
old 238 trades cannot certify V9. Run paper 3–4 weeks. Gate: profit factor > 1.3
with the fee model on. Then go live at $100–150 before $500.
