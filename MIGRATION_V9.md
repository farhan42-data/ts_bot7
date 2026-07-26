# Turtle Soup V9 — Execution Rebuild

Optimised against the 238-trade live-paper report (`ts_report_20260614_0901.csv`)
with a full cost model: maker/taker fees on notional, limit-fill simulation,
and venue capacity limits.

## Replay result (same signals, realistic execution)

| Config | Return | Max DD | Calmar |
|---|---|---|---|
| V8 (market entry, no cost model) | +39% | -21.9% | 1.77 |
| **V9 (limit entry, spot cap, SL band, throttles)** | **+92%** | **-9.9%** | **9.32** |

The headline number people quote (+203%) was never collectible: 71% of those
trades required more notional than the account held, and fees were charged on
PnL instead of notional. V9 numbers are what a real $500 account can actually take.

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
