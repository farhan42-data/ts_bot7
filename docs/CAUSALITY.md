# Causality audit: finding look-ahead bias in a backtest

Three look-ahead bugs of the same class have been found in this codebase. Two
were live and materially inflated results; the third was latent. They shared one
mechanism, and that mechanism is general enough to be worth writing down
separately from any strategy.

**Assume a fourth exists.** This document is how it gets found.

---

## The mechanism: end-of-run state read as point-in-time

Feature code in a vectorised backtest is usually written in two phases:

```
PHASE 2 (precompute)   run over the WHOLE series, build state
PHASE 3 (simulate)     walk bar by bar, consume that state
```

The bug appears whenever a *mutable flag* written in Phase 2 is read in Phase 3
without asking **when** it became true. The flag reflects the end of the run. The
consumer treats it as the state at bar `i`.

It is invisible in review because the code reads naturally:

```python
for level in liq_levels:
    if level.swept:          # looks obviously right
        continue
```

`level.swept` is `True` if the level was ever swept — including in 2025, while
the loop is at a bar in 2021.

### Instance 1 — pivot publishing (live, large effect)

`detect_pivots()` stored a pivot at index `i - size` at the moment it was
detected at bar `i`. A pivot is only *knowable* `size` bars after the index it
was stored at. Every downstream consumer — structure, liquidity, MSS, HTF bias —
read levels up to `size` bars before they existed (20 bars on LTF swings, 5 on
internal, 5×4h on HTF bias).

Root cause: a PineScript port. Pine updates pivot state at the *detection* bar;
the port updated it at the *pivot* bar.

**Fix:** publish at the confirmation bar, carrying the price from the pivot bar.
**Impact:** BTC 2021-2026 went from +397.8%/PF 1.25 to +177.8%/PF 1.15. The leak
was worth roughly half the reported return.

### Instance 2 — swept liquidity levels (live, changed what the strategy was)

`detect_liquidity_sweeps()` runs one full-series pass setting `level.swept = True`
and `level.sweep_index = i`. `find_liquidity_target()` then tested `level.swept`
and ignored `sweep_index`.

Over five years ~97% of levels are eventually swept, so ~97% were permanently
invisible. Measured over 15.7M level examinations: **96.96% rejected as "swept"**,
and 96.5% of calls saw zero usable levels. The fixed-3R fallback therefore fired
on **98.7%** of trades.

This one is instructive because the leak did not inflate returns — it *suppressed
a feature entirely*. The strategy's stated thesis (price runs to the nearest
opposing pool) had never executed. Look-ahead bugs do not only flatter results;
they can silently disable logic.

**Fix:** `features.liquidity.level_available(level, bar_index, lookback)`.
**Impact:** fallback rate 98.7% → 74.3%; R became variable. Performance roughly
neutral (PF 1.20 → 1.19).

### Instance 3 — order-block mitigation (latent)

`features/order_blocks.py` tested `if ob.mitigated` while ignoring
`ob.mitigation_index`. Not reached by the Turtle Soup path, so it never affected a
result — but it was waiting for the next strategy to import it.

**Found by:** the codebase sweep in this document, not by a failing test.

---

## The test that catches it: prefix invariance

For any causal function `f` over a bar series `x`:

```
f(x[:k])[j] == f(x)[j]      for all j < k
```

Truncating the future must not change the past. A function that fails this is
reading data that does not exist yet. This is the strongest available check
because it needs no knowledge of what the function is supposed to do.

```python
def prefix_violations(fn, cuts):
    full = fn(len(X))
    bad = 0
    for k in cuts:
        part = fn(k)
        for a_full, a_part in zip(full, part):
            f = np.asarray(a_full, float)[:k]
            p = np.asarray(a_part, float)[:k]
            bad += int(np.count_nonzero(
                ~((np.isnan(f) & np.isnan(p)) | (f == p))))
    return bad
```

Implemented in `test_causality.py`. The causal path scores 0; the legacy path
scores 81 (pivots), 78 (structure trend), 14 (HTF bias), 399 (trailing extremes).

### Choosing cut points — this matters more than it looks

A first attempt used four evenly spaced cuts and reported **zero violations for
known-buggy code**. The test was underpowered, not the code clean.

Back-dated state only alters output for the `size` bars preceding a cut, so a
sparse cut set misses the leak by luck. Two fixes, in order of preference:

1. **Targeted cuts** — place a cut between each event's occurrence bar and its
   confirmation bar. Deterministic: it exposes the leak if it exists.
2. **Dense cuts** — sweep every ~12 bars. Probabilistic but needs no knowledge of
   the internals.

If a causality test passes on code you have not proven causal, suspect the test
before trusting the code.

---

## The as-of state pattern

Any flag that can change during a run needs a companion index, and every consumer
must go through one shared predicate. Scattering the comparison across call sites
is how instances 2 and 3 diverged.

```python
@dataclass
class Level:
    bar_index: int          # when it came into existence
    swept: bool = False     # end-of-run flag — never read directly
    sweep_index: int = -1   # WHEN it became true

def level_available(level, bar_index, lookback=None):
    if level.bar_index >= bar_index:
        return False                     # did not exist yet
    if level.swept and level.sweep_index != -1 \
            and level.sweep_index < bar_index:
        return False                     # already gone by now
    if lookback is not None and level.bar_index < bar_index - lookback:
        return False
    return True
```

Notes that cost real debugging time:

- **`sweep_index == -1` must not hide the level.** A flag set without an index is
  ambiguous; treat it as available and fix the writer.
- **Boundary convention must be uniform.** `liquidity` uses `sweep_index <
  bar_index`, `fair_value_gaps` uses `mitigation_index <= bar_index`. Both are
  defensible; having both is not.
- **Progressive passes are fine.** `detect_liquidity_sweeps` reads `level.swept`
  while building it, one bar at a time. That is correct — the flag only ever
  reflects bars already processed. The bug is reading a *completed* pass.

---

## Audit checklist

Run this against any new feature module before trusting a backtest built on it.

1. **Grep for mutable state read outside the pass that writes it.**
   `\.swept`, `\.mitigated`, `\.crossed`, `\.filled`, `\.active`, `\.valid`.
   For each read: is it in the same progressive loop that writes it? If not, does
   it compare against an index?
2. **Grep for arrays written at an index other than the loop counter.**
   `arr[i - k] = ...` is the instance-1 signature.
3. **Prefix-invariance test every feature function**, with targeted or dense cuts.
4. **Check the consumers, not just the producer.** Instance 2's producer was
   correct; four consumers were not.
5. **Ask what each flag would mean to a live bot at that bar.** Live code cannot
   see a future sweep. If the backtest can, they are different programs.
6. **Suspect suppression as well as inflation.** Instance 2 cost nothing in
   return and silently disabled the strategy's core feature. A leak that makes
   results *worse* is still a leak, and is harder to notice because nobody
   investigates a disappointing number.

---

## Why this generalises

Backtest look-ahead is not usually exotic. All three instances here were ordinary
code written by someone who understood the domain. The common factor was a
two-phase structure where precomputed state outlives the bar it describes.

Any pipeline shaped like *precompute over the full history, then replay* has this
exposure. The defence is not care; it is the prefix-invariance test, applied to
every function, with cut points chosen to be adversarial rather than convenient.
