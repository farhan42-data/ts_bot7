# TRIALS.md — shared trial ledger

**One budget across the entire program.** Every configuration evaluated against a
performance metric gets a line here, including discarded runs, runs that errored
partway, and runs made out of curiosity. The number that governs the Deflated
Sharpe calculation is the **cumulative selective-trial count**, not a per-workstream
count.

## Rules

1. **Selections are trials. Corrections are not.** Choosing between alternatives on
   a performance metric is a trial. Fixing a bug, or measuring something without
   choosing, is not. Both are logged; the `Type` column marks which.
2. **Pre-registration is mandatory.** Hypothesis, exact config list, data split,
   metric and pass threshold are written here *before* the first backtest of a
   workstream, and are not edited afterward. Revising a hypothesis means a new
   registration with a new budget, and the old one is reported failed.
3. **A workstream that exhausts its budget stops and reports.** It does not request
   more.
4. **Every DSR uses the cumulative selective-trial count and the engine-level
   dispersion estimate (0.0276), never the sim-level one (0.0098).** The sim-level
   trials are near-duplicates of one another and understate the real variety of
   things tried.
5. **Family selection is itself a trial dimension.** Testing 4 families and picking
   the best costs 4 trials of selection pressure, not 1.

## Cumulative count

| | Selective trials |
|---|---|
| Carried in from pre-program work (see below) | 46 |
| Workstream A (measurement, no budget) | 0 |
| Workstream B (budget 6) | 0 of 6 |
| Workstream C (budget 8 per family) | 0 |
| Workstream D (infrastructure, no budget) | 0 |
| **CUMULATIVE** | **46** |

### Carried-in trials (46)

Spent before this ledger existed, reconstructed from the session record.

- **16 engine-level** (`pbo_analysis.py` grid): partial ∈ {none, 1R-keep, 1R-BE,
  1.5R-BE} × entry ∈ {market, limit} × HTF ∈ {4h, 1h}.
- **30 sim-level** (`futures_pbo.py` grid): risk ∈ {0.5, 1, 2, 3, 5}% × leverage ∈
  {1, 2, 3}× × directional cap ∈ {off, 5%}.

Not counted as trials (corrections, not selections): causal-pivot fix, swept-flag
`level_available` fix, realized-R accounting, `size_position` free-capital fix,
`peak_balance` seeding, RL replay gating, engine notional-fee fix. Also not
counted: the spot-vs-perp data comparison and the offset/TTL decomposition, which
were diagnostics of a mechanism rather than selections — though see the note under
Workstream A, since the perp/spot difference (PF 1.19 → 1.22) is the same
magnitude as the differences being selected among, and arguably should be treated
as an uncounted trial dimension. Counted conservatively: it is **not** in the 46,
which makes 46 a floor.

### DSR at the current count

At 46 trials, engine-level dispersion 0.0276, the expected maximum Sharpe under
the null is **+0.0619 daily**. Any candidate must beat that materially, not
marginally.

---

# PRE-REGISTRATIONS

## Workstream A — Execution reality
**Registered:** 2026-07-27 · **Budget:** 0 trials (measurement only)
**Status:** A1, A3, A4 COMPLETE — all gates CLEAR. A2 DEFERRED (registered, not skipped).

### A2 — DEFERRED, not skipped

Limit-fill realism is low priority while the entry model is a market order: the
limit model measured PF 1.20 → 0.97 across 4 symbols and is not in use. A2 becomes
live again only if an arm-on-breaker limit entry is implemented. Registered as
outstanding so it is not mistaken for complete.

### A3 — spread and market impact (measured 2026-07-27)

| cost | per trade |
|---|---|
| entry fee tier (market entry pays taker, model charged maker) | **+0.0141R** |
| round-trip spread (2 × 0.02% blended half-spread) | **+0.0282R** |
| market impact at $500–2000 notional | **~0.0000R** |
| **total previously unmodelled** | **+0.0423R** |

Gross expR +0.1273R → **+0.0850R** survives on an unweighted per-trade basis
(67%). Both costs are now modelled: `entry_is_taker` and `spread_half_pct`.

**Impact is not a binding cost at this account size.** Walking the live book at
$100/$500/$2000/$10000 gives identical cost to the half-spread on every symbol —
the account is far too small to move these books. Spread is the binding term.

**Two method errors of mine, both corrected:**

1. *Bar-based spread estimators are unusable here and were discarded.*
   Abdi-Ranaldo and Corwin-Schultz assume a bar's high and low are set by trades
   at the ask and bid. On 15m bars of a liquid perp carrying thousands of trades
   the range is almost all genuine volatility, so both measure volatility and
   report it as spread — BTC ~0.10% against a live half-spread of 0.0001%, a
   factor of ~1000. Live order-book depth is what the numbers rest on.
2. *Cost in R must be `mean(cost/sl)`, not `cost/mean(sl)`.* Since E[1/sl] >
   1/E[sl] (70.5× vs 50.3× notional/risk multiple), the first version understated
   both costs by ~40%. The published total barely moved (+0.0431R → +0.0423R)
   only because an ADA-heavy per-symbol spread estimate happened to offset the
   division error.

**Weighted vs unweighted, stated because they differ materially.** Unweighted
per-trade, +0.0850R survives. Risk-weighted over the actual portfolio path,
net R/risk is **+0.0262R** — tight-stop trades carry a much larger spread cost in
R and are numerous. The risk-weighted figure is closer to what the account earns
and is the one to plan against. The edge survives realistic costs but is thin.

*Headline returns are not comparable across these runs:* changing fees changes the
balance path, which changes which candidates get funded (n went 3448 → 3620 →
4455). Judge on expR and PF, per the standing rule.

### RESULTS

**A1 — stop slippage** (measured, n=8,263 stop-outs, perp 15m, 7 symbols)

| | value |
|---|---|
| bars opening beyond the stop (true gap) | **0.91%** (75) |
| gap size when it occurs | mean 0.5519R, median 0.2397R, p95 2.1184R, max 6.426R |
| **unavoidable component, averaged over all stop-outs** | **0.0050R** |
| upper bound (every touch fills at the bar extreme) | 0.3147R |

Against the 0.08R halt: **0.0050R — CLEAR, by 16x.**

The 0.3147R upper bound is *not* the realistic case and should not be read as
one. It assumes a touched stop fills at the worst tick of a 15-minute window. A
stop-market order on a liquid perp fills on the way *through* the level, not at
the extreme, so the realistic cost is the gap component plus half the spread —
order 0.005–0.01R. The genuine uncertainty is confined to the rare gap tail,
which is severe (max 6.4R) but occurs on 0.91% of stops.

1m data would narrow the unresolved window ~15x and is worth fetching before any
decision that turns on the midpoint. It is not needed to clear this gate.

**A4 — null benchmark** (measured, 200 seeds, 7 symbols, perp, futures 1×,
funding on, identical stops/targets/sizing/fees)

| | Turtle Soup | Null median | Null 95% CI |
|---|---|---|---|
| return | **+493.9%** | −79.4% | [−90.0, −36.5] |
| PF | **1.156** | 0.911 | [0.853, 0.976] |
| expR | **+0.1273** | −0.013 | [−0.040, +0.019] |

Strategy sits at the **100th percentile on all three**. Expectancy is far outside
the null interval.

**The drift-capture hypothesis is REFUTED.** Random entry with identical
mechanics loses money — PF 0.911, median −79.4% — because fees and funding cost
about 0.013R per trade and random entry earns nothing to offset them. The signal
carries real predictive content.

### Reconciling A4 with DSR 0.161

Not a contradiction; they answer different questions.

- **Null benchmark:** *is this signal better than no signal?* → **Yes, decisively.**
- **DSR:** *given 46 configurations tried, is the best one's Sharpe beyond what
  that search would produce by chance?* → **No.**

Both hold. The signal has content; the *particular configuration selected* is not
distinguishable from the best of 46 tries, and its measured performance is
inflated by selection. The right response is not to abandon the signal but to
stop selecting on it — which is what the pre-registered budgets enforce.

### Consequences for the rest of the program

- Stop-dependent work is **not** halted. B may run.
- The A4 null becomes a **standard gate for every C family**: a family that does
  not beat its own random-entry control does not proceed, regardless of PF.
- Another data-source sensitivity data point: the same config on spot bars gave
  +164.1%, on perp bars +493.9%. Headline returns remain unstable to incidental
  choices; PF and expR are the metrics to judge on.

Measurement, not selection: nothing here chooses between alternatives on a
performance metric, so it spends no trials.

**A1 — Stop slippage.** Estimate the distribution of fill slippage on stop-outs
from bar data. Separate the two mechanisms: (a) the bar *opens* beyond the stop
(a true gap, unavoidable), (b) the stop is touched intrabar (fill near the stop
unless the move is fast). Report a distribution, state explicitly what 15m bars
cannot resolve, and assess whether 1m data would materially improve it.

**A2 — Limit fill realism.** Bound how much of the measured fill rate survives
rules stricter than wick-touch: trade-through by a margin, and close-beyond.

**A3 — Spread and impact** at realistic size per symbol.

**A4 — NULL BENCHMARK (added).** Random entry with identical stop geometry,
target, sizing, funding, fees and portfolio mechanics, on the same data. Many
random seeds, reported as a distribution. This is a control, not a selection.
*Rationale:* leave-one-out gave PF 1.02–1.10 uniformly across every symbol and
every exclusion — diffuse, near-identical, small positive expectancy on assets
that appreciated heavily is the signature of drift capture rather than signal.

**Pre-committed stops:**
- Mean stop gap **> 0.08R** → halt all **stop-dependent** work (Turtle Soup,
  Workstream B, and any C family using tight stops). Scoped deliberately: 0.08R
  is derived from Turtle Soup's +0.11R edge and does not automatically condemn
  families with different edge magnitudes or execution mechanics. Any surviving
  family must clear the measured gap against *its own* edge.
- Turtle Soup expectancy **within the null benchmark's 95% interval** → the
  signal is not distinguishable from random entry with the same mechanics.
  Workstream B does not run.

## Workstream B — Structural targets
**Registered:** 2026-07-27 · **Budget:** 6 trials · **Status:** BLOCKED pending A

**Hypothesis.** Turtle Soup's thesis — price runs to the nearest opposing
liquidity pool — has never executed. The swept-flag bug hid ~97% of levels, and
with that fixed `min_risk_reward = 2.5` now rejects the real target, whose median
distance is 0.90R. Letting R be structurally determined should produce a
different and better-founded system.

**Configs (exactly 6, no follow-up grid):**
`min_risk_reward` ∈ {0.5, 1.0, 1.5} × `partial_exit` ∈ {on, off}. All else frozen.

**Data:** perp klines, futures 1×, funding on, risk 0.5%, 7 symbols.
**Split:** train/inspect on 2021-01-01 → 2024-12-31. **2025-01-01 → 2026-01-31 held
out entirely, evaluated exactly once, at the end.**
**Metric:** DSR on held-out data at the cumulative trial count (46 + 6 + whatever
C has spent by then), engine-level dispersion.
**Threshold:** DSR ≥ 1.0. Report win rate, expectancy and per-year results
regardless. Break-even WR at 0.9R is 52.6% against 26.6% realised at 3R, so the
stop band, throttles and partial logic are all re-examined rather than inherited.
**On failure:** report and stop. No tuning to clear the bar.

## Workstream C — New signal families
**Registered:** 2026-07-27 · **Budget:** 8 trials per family · **Status:** BLOCKED pending A

Order changed from the brief: **funding carry runs first.** Shorts receive funding
77–84% of the time and carried the entire measured edge (PF 1.15 vs longs 1.00),
so the existing "Turtle Soup edge" may be partly a funding harvest. Disentangling
that is cheap — the data is fetched and validated — and it reframes B's premise.

**ORDER REVISED 2026-07-27 after the funding check.** Measured on the perp trade
set, shorts EARN 0.0061R against a gross short edge of +0.1625R — funding is
**3.8%** of the short edge, not its source. Funding also nearly cancels at the
portfolio level (+0.0026R net) because the book is ~50/50 long/short. So the
disentanglement question is answered and C1 is no longer the result that
reframes everything. Cross-sectional runs first.

- **C1 Cross-sectional / relative value** — 8 trials. Market-neutral by
  construction, so it does not fail the way Turtle Soup failed in 2021–22.
- **C2 Funding carry** — 8 trials. Still worth testing as a standalone
  strategy, no longer first.
- **C3 Volatility regime / breakout** — 8 trials.
- **C4 Microstructure** — only if data cost is acceptable.

Selecting the best family across C costs the count of families tested.

## Workstream D — Infrastructure
**Registered:** 2026-07-27 · **Budget:** 0 trials · **Status:** IN PROGRESS

1. Write up the causality audit method (prefix-invariance, as-of state, both bug
   mechanisms). Two look-ahead bugs of the same class means assume a third.
2. Sweep the codebase for that bug class: end-of-run state read as point-in-time.
3. Portfolio correctness: volatility-scaled sizing; finish the futures
   correlation-cap measurement and ship disabled if it stays a no-op.
4. Live-readiness: real futures order placement, state/exchange reconciliation,
   restart safety, kill switch. Build, do not deploy.

---

# TRIAL LOG

| # | Date | Stream | Type | Hypothesis / config | Result |
|---|------|--------|------|---------------------|--------|
| 1–16 | pre-ledger | carried | selection | engine grid: partial × entry × HTF | best daily Sharpe +0.0513, DSR 0.529 |
| 17–46 | pre-ledger | carried | selection | sim grid: risk × leverage × dircap | best +2124.9% (3×), DSR 0.161 at 1× default |
