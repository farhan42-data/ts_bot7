# Task

Your audit was correct on all three counts, and two were my errors rather than
drift in the repo. Corrections are now in the tree:

- `backtest_v9.py` was written but never committed. It is now present.
- `MIGRATION_V9.md` led with a replay table (+92% / Calmar 9.32) that had already
  been retracted elsewhere. That section now carries an explicit retraction and the
  real measured result. You were right that it violated rule 2.
- `config.py` now defaults to `htf: str = "4h"`, matching the tested configuration.
- `fetch_data.py` is new — pulls candles from Binance's public `/api/v3/klines`
  endpoint. It has **not** been executed against the live API; treat its first run
  as unverified and check the output before building on it.

Treat the 484-trade result as the only baseline. The README figures are pre-V9 and
stale — correct them when you have a fresh multi-symbol number to replace them with.

---

## Work, in order

### 1. Restore the backtest data

Run `fetch_data.py` to pull candles from Binance. Start with BTCUSDT across all
three timeframes, 2021-01-01 to present, and confirm you can reproduce the baseline:

```
484 trades   WR 29.3%   PF 1.17   final $809   max DD -36.5%
```

Exact reproduction is not required — my run used a 178,202-bar 15m series ending
2026-01-31 with 1h/4h resampled from it, whereas `fetch_data.py` pulls native 1h and
4h series. Native HTF bars are the more correct input. If the numbers diverge
materially, work out which difference explains it before moving on, and say so.

If the fetcher fails or returns suspect data, fix it. Data integrity is the
foundation for everything below — a subtly wrong candle series makes every
subsequent result worthless.

### 2. Audit V9 independently

Do not assume the V9 changes are correct because they are documented. Verify:

- Limit-order fill logic in `process_pending_order()` — is the wick-touch fill
  assumption defensible, and what does a more conservative rule do to results?
- `size_position()` — confirm the notional cap and stop band behave correctly at
  boundaries, and that the risk actually taken matches the risk reported
- Fee accounting — maker on entry, taker on exit, both on notional, both actually
  deducted from equity
- The throttle stack — verify multipliers compose as intended and that the daily
  loss stop resets on the correct UTC boundary

Report anything that does not do what the documentation claims.

### 3. Propose improvements — structural first

The current edge is thin: PF 1.17, 29.3% win rate, −36.5% drawdown, two losing
years, and it collapses to −90% without the equity throttles. That fragility is the
problem worth attacking.

Look for changes that remove a class of failure rather than tune around one. The V9
limit-order change is the reference: instead of modelling slippage more accurately,
it adopted an order type that cannot slip. Ask what constraint can be eliminated
outright.

Areas worth genuine thought, not treated as a checklist:

- **The 2021–2022 failure.** Two losing years is the sharpest signal in the data.
  Diagnose *why* before proposing a filter — if the answer is a regime the strategy
  cannot trade, detecting and standing aside is worth more than another parameter.
- **Trade management.** Every trade currently runs binary to a fixed ~3R target.
  The MFE/MAE fields V9 logs exist precisely so partial exits, breakeven stops, or
  trailing logic can be evaluated on data. Use them.
- **The RL scorer.** It is contaminated (issue 2 below). Decide from evidence
  whether to repair it or delete it. A component that adds nothing should not ship.
- **Portfolio construction.** The bot trades ~50 pairs but nothing coordinates them.
  Correlated simultaneous positions are effectively one larger position.

Anything you propose must be justified as a structural fix, not a parameter that
happens to improve the backtest. State the mechanism first, then test it.

### 4. Validate properly

For every proposed change:

- Backtest on **multiple symbols**, not BTC alone. BTC is the most efficient pair
  the bot trades; results there likely understate the portfolio.
- Report per-year results, not just aggregate. A change that improves the total
  while deepening the 2021–2022 losses is not an improvement.
- Hold out data you did not tune on, and report in-sample and out-of-sample
  separately.
- Report sample size and, for any claimed edge, whether it survives significance
  testing. Flag when a result depends on a handful of trades.
- Label every figure measured, estimated, or assumed, per rule 2.

Changes that improve aggregate return while worsening drawdown, profit factor, or
regime consistency should be reported as trade-offs, not wins.

### 5. Then the two known correctness bugs

Both are confirmed and independent of the above:

1. **RL replay contamination** — `strategy/turtle_soup.py:503` calls
   `record_trade()` inside the engine's bar loop, so every scan retrains on
   historical bars. ~464,000 recorded "trades" against ~238 real ones.
2. **State persistence** — `run_live.py:198-199` hardcodes `logs/` and `models/`
   paths. Both are gitignored and Railway's filesystem is ephemeral, so every deploy
   wipes balance, trade history, and RL weights. Needs a `DATA_DIR` env var and a
   mounted volume.

---

## Constraints

Nothing is pushed until it is tested, per the operating rules. If the backtest
cannot run, say so and fix that first rather than pushing untested changes.

If you conclude a proposed improvement does not work, report that. A negative
result that is correctly measured is more useful than a positive one that is not.
Push back on anything in this task you think is wrong.
