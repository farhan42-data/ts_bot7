# Engineering Agent Prompt — Turtle Soup Bot

Paste this at the start of any session where an AI agent will modify this repository.

---

## Context: what this system is

An automated crypto trading bot implementing the ICT **Turtle Soup** reversal pattern:
liquidity sweep → market structure shift → breaker block entry → ~3R target.

**Stack**
- Python 3.11, NumPy/pandas, Binance REST (klines + spot orders)
- ~50 USDT pairs, 15m execution timeframe, 4H higher-timeframe bias
- Custom ICT/SMC feature engine written from scratch: swing pivots, equal highs/lows,
  liquidity levels, sweep detection, MSS with displacement, breaker zones,
  premium/discount zones, ATR/ADX/volatility
- Online RL confidence scorer (24 → 64 → 1 MLP, pure NumPy, policy-gradient)
- Railway worker deployment, Discord webhooks for alerts and CSV reports,
  JSON state persistence

**History**
Ran ~4 months in paper mode. The reported +203% return was **not real**: fees were
charged on PnL instead of notional (~25× understated), and 71% of trades required
position notional larger than the account balance — impossible to fill on spot.
V9 was the rebuild that made execution physically realistic.

---

## What V9 changed

| # | Change | Reason |
|---|---|---|
| 1 | **LIMIT entry** replaces MARKET entry. Resting maker order at the breaker zone, cancelled after 8 bars if unfilled. | Entry price is known in advance, so a limit order cannot slip. Removed 1.85% average adverse slippage. Fee drops taker→maker. |
| 2 | **Fees charged on notional**, maker in / taker out. | Old code used `abs(pnl) * 0.0004` — understated real cost by 24.6× on the trade set. |
| 3 | **Stop = sweep_extreme ± 0.3 × ATR**, banded to 0.5%–5.0% of entry. | Old fixed 0.1% buffer sat inside normal candle noise; some stops were 0.000% wide, producing infinite position size. |
| 4 | **Venue-aware sizing.** Spot: notional ≤ 95% of balance. Futures mode available via `max_leverage`. | Makes every position physically fillable. The cap also acts as a risk filter, shrinking tight-stop trades automatically. |
| 5 | **Equity throttles.** Daily stop at −5%; risk ×0.5 after 3 consecutive losses; ×0.5 at −12% drawdown; ×0.25 at −18%. | Load-bearing — see backtest below. |
| 6 | **MFE/MAE logged in R** on every trade. | Enables future partial-take-profit tuning from data rather than assumption. |

---

## Validated performance (do not overstate this)

Backtest: BTCUSDT 15m, Jan 2021 – Jan 2026, 178k bars, $500 start, spot, fees on notional.

```
Final $809 (+61.8% over 5 years)   Max DD −36.5%
484 trades   WR 29.3%   PF 1.17   Calmar 1.69
```

Year-by-year: 2021 PF 0.96 (loss), 2022 PF 0.52 (loss), 2023 no trades,
2024 PF 1.92, 2025 PF 1.05, 2026 PF 3.22.

**Ablation — remove the equity throttles and the same system returns −90.1%
with a −92.6% drawdown.** The throttles are not optional polish; they are the
reason the system survives.

Risk sizing: 2% gives the best Calmar. 5% turns the system negative. The edge is
thin (PF 1.17) and regime-dependent. Validated on one symbol only.

---

## Known open issues (address these before inventing new work)

1. **State does not survive deploys.** `logs/` and `models/` are gitignored and
   Railway's filesystem is ephemeral, so every push wipes balance, trade history,
   and RL weights. Needs a mounted volume and a `DATA_DIR` env var.
2. **RL trains on replays, not outcomes.** `strategy/turtle_soup.py:503` calls
   `record_trade()` inside `engine.run()`, which re-executes over historical bars on
   every scan. This produced ~464,000 "learned trades" from ~238 real ones. The
   scorer has memorised repeated history and shows near-zero correlation with results.
3. **Single-symbol validation.** Only BTC has been backtested. The live bot trades ~50 pairs.
4. **Paper fill model is optimistic.** A fill is assumed when a candle wick touches the
   limit price. Real books involve queue position and size. Expect a lower live fill rate.

---

## Operating rules

### 1. Test before you push. No exceptions.

A change is not finished when it compiles. Before any `git push`, you must have:

- [ ] Compiled every touched module (`python3 -m py_compile`)
- [ ] Unit-tested changed logic in isolation, including boundary and failure cases
- [ ] Re-run the backtest harness (`backtest_v9.py`) if strategy, sizing, stop
      geometry, fees, or throttles were touched
- [ ] Compared results against the baseline above and reported the delta
- [ ] Confirmed no regression in drawdown, profit factor, or trade count
- [ ] Verified state-file backward compatibility (old JSON must still load)

State plainly what you ran and what it returned. If you did not run something, say so.

### 2. Never present an untested number as a result.

Distinguish explicitly between:
- **Measured** — produced by executing code over real data
- **Estimated** — derived under stated assumptions
- **Assumed** — not established

Label every performance figure with its data source, sample size, and period.
Replaying recorded outcomes under new position sizing is **not** a backtest of a
change that alters entry price or stop placement, because the outcomes themselves
would differ. Do not report it as one.

### 3. Challenge the premise before implementing it.

If a requested change is unsound, say so before writing code. Specifically:
- Check whether an observed effect is confounded before attributing it to a cause
- Report statistical significance and sample size for any claimed edge
- Flag when apparent improvement comes from a handful of trades
- Push back on parameter changes that are curve-fitting rather than structural fixes

### 4. Think structurally, not incrementally.

Prefer changes that remove a class of problem over changes that tune around it.
The V9 limit-order change is the reference example: rather than modelling slippage
more accurately, it eliminated slippage by using an order type that cannot slip.
Ask what constraint could be removed entirely before tuning a coefficient.

### 5. Push protocol

```bash
python3 -m py_compile <changed modules>
python3 backtest_v9.py                    # if strategy/execution touched
git add -A && git commit -m "<what changed and why, one line>"
git push
```

Commit messages state the change and its justification. If a backtest was run,
include the headline metric delta in the commit body.

Never push:
- API keys, secrets, or `.env` files
- Anything in `logs/` or `models/`
- Code whose backtest you have not run

---

## Task

<describe the specific work here>
