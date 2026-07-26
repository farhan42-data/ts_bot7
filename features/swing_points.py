"""
Swing Points Detection Module
==============================
Exact translation of the LuxAlgo Smart Money Concepts PineScript pivot logic.

PineScript reference:
    leg(int size) =>
        var leg = 0
        newLegHigh = high[size] > ta.highest(size)
        newLegLow  = low[size]  < ta.lowest(size)
        if newLegHigh
            leg := BEARISH_LEG   (0)
        else if newLegLow
            leg := BULLISH_LEG   (1)
        leg

Key behaviors to preserve:
- high[size] is compared to ta.highest(size) which is the highest of the LAST `size` bars
  (bars 0..size-1), NOT including bar[size] itself.
- Same logic for low[size] vs ta.lowest(size).
- The leg variable is stateful (var) and persists across bars.
- A pivot high occurs at bar[size] when a new bearish leg starts (change == -1).
- A pivot low occurs at bar[size] when a new bullish leg starts (change == +1).
"""
import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass, field


BULLISH_LEG = 1
BEARISH_LEG = 0


@dataclass
class PivotPoint:
    """Represents a detected swing pivot point."""
    index: int              # bar index where pivot occurred
    price: float            # price level
    is_high: bool           # True = swing high, False = swing low
    prev_price: float = 0.0 # previous pivot of same type (for HH/HL/LH/LL labeling)


@dataclass
class PivotState:
    """
    Stateful pivot tracking - mirrors PineScript's `var pivot` UDT.

    PineScript:
        type pivot
            float currentLevel
            float lastLevel
            bool crossed
            int barTime
            int barIndex
    """
    current_level: float = np.nan
    last_level: float = np.nan
    crossed: bool = False
    bar_index: int = -1


def compute_legs(high: np.ndarray, low: np.ndarray, size: int) -> np.ndarray:
    """
    Compute the leg value at each bar, exactly matching PineScript's leg() function.

    PineScript logic:
        newLegHigh = high[size] > ta.highest(size)
        newLegLow  = low[size]  < ta.lowest(size)

    ta.highest(size) returns the highest value of high over the last `size` bars
    (bars 0 to size-1). high[size] is the bar `size` positions back.

    In PineScript, `high[size]` refers to the high `size` bars ago from current bar.
    `ta.highest(size)` returns the highest high over the last `size` bars (bars [0] to [size-1]).

    So at current bar index i in forward iteration:
        high_at_lookback = high[i - size]       # high[size] in PineScript
        highest_window = max(high[i-size+1 : i+1])  # ta.highest(size) = max of last size bars
        low_at_lookback = low[i - size]
        lowest_window = min(low[i-size+1 : i+1])

    Parameters
    ----------
    high : np.ndarray  High prices
    low : np.ndarray   Low prices
    size : int         Lookback size

    Returns
    -------
    np.ndarray  Leg values (0=bearish, 1=bullish) at each bar
    """
    n = len(high)
    legs = np.zeros(n, dtype=np.int32)

    current_leg = 0  # PineScript: var leg = 0

    for i in range(size, n):
        # PineScript: high[size] > ta.highest(size)
        # high[size] = the bar `size` bars ago
        high_at_pivot = high[i - size]
        # ta.highest(size) = highest of last `size` bars (indices i-size+1 to i)
        highest_recent = np.max(high[i - size + 1: i + 1])

        # PineScript: low[size] < ta.lowest(size)
        low_at_pivot = low[i - size]
        lowest_recent = np.min(low[i - size + 1: i + 1])

        new_leg_high = high_at_pivot > highest_recent
        new_leg_low = low_at_pivot < lowest_recent

        # PineScript priority: if newLegHigh first, then else if newLegLow
        if new_leg_high:
            current_leg = BEARISH_LEG
        elif new_leg_low:
            current_leg = BULLISH_LEG

        legs[i] = current_leg

    return legs


def detect_pivots(
    high: np.ndarray,
    low: np.ndarray,
    size: int,
    causal: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect swing pivot highs and lows.

    PineScript logic:
        startOfNewLeg(leg)     => ta.change(leg) != 0
        startOfBearishLeg(leg) => ta.change(leg) == -1  → pivot HIGH at bar[size]
        startOfBullishLeg(leg) => ta.change(leg) == +1  → pivot LOW at bar[size]

    Causality
    ---------
    A leg change is only observable at bar `i`, and it reveals that a pivot
    occurred `size` bars earlier at index `i - size`. Those are two different
    bars, and which one the pivot is *published* at decides whether every
    downstream consumer sees the future.

    causal=True (default)
        Publish at bar `i` — the earliest bar at which the pivot is knowable —
        carrying the price from `i - size`. Consumers that scan the array while
        iterating forward (detect_structure, build_liquidity_levels,
        compute_trailing_extremes) then see each level exactly when a live bot
        would.

    causal=False
        Legacy behaviour: publish at `i - size`, the pivot's own bar. This is a
        mis-port of the PineScript, which updates its pivot state at the
        detection bar rather than the pivot bar. It back-dates every level by
        `size` bars, so structure, liquidity and MSS all read levels up to
        `size` bars before they exist. Retained only for A/B measurement of the
        leak; do not use it to produce results.

    Returns
    -------
    pivot_highs : np.ndarray  Pivot high price, NaN elsewhere
    pivot_lows : np.ndarray   Pivot low price, NaN elsewhere
    legs : np.ndarray         Leg values at each bar
    """
    n = len(high)
    legs = compute_legs(high, low, size)

    pivot_highs = np.full(n, np.nan)
    pivot_lows = np.full(n, np.nan)

    for i in range(1, n):
        leg_change = legs[i] - legs[i - 1]

        if leg_change != 0:
            pivot_bar = i - size
            if pivot_bar < 0:
                continue

            # Price always comes from the pivot's own bar; only the bar at which
            # it becomes visible differs.
            publish_at = i if causal else pivot_bar

            if leg_change == -1:
                # Start of bearish leg → pivot HIGH
                pivot_highs[publish_at] = high[pivot_bar]
            elif leg_change == 1:
                # Start of bullish leg → pivot LOW
                pivot_lows[publish_at] = low[pivot_bar]

    return pivot_highs, pivot_lows, legs


def detect_all_pivots(
    high: np.ndarray,
    low: np.ndarray,
    swing_length: int = 50,
    internal_length: int = 5,
    causal: bool = True,
) -> dict:
    """
    Detect both swing and internal pivot points.

    PineScript calls:
        getCurrentStructure(swingsLengthInput, false)       → swing pivots
        getCurrentStructure(5, false, true)                  → internal pivots

    Returns
    -------
    dict with keys:
        'swing_highs', 'swing_lows', 'swing_legs',
        'internal_highs', 'internal_lows', 'internal_legs'
    """
    sh, sl, s_legs = detect_pivots(high, low, swing_length, causal=causal)
    ih, il, i_legs = detect_pivots(high, low, internal_length, causal=causal)

    return {
        "swing_highs": sh,
        "swing_lows": sl,
        "swing_legs": s_legs,
        "internal_highs": ih,
        "internal_lows": il,
        "internal_legs": i_legs,
    }


def get_pivot_list(
    pivot_prices: np.ndarray,
    is_high: bool,
) -> list:
    """Convert pivot array to list of PivotPoint objects."""
    pivots = []
    prev_price = 0.0
    for i in range(len(pivot_prices)):
        if not np.isnan(pivot_prices[i]):
            p = PivotPoint(
                index=i,
                price=pivot_prices[i],
                is_high=is_high,
                prev_price=prev_price,
            )
            pivots.append(p)
            prev_price = pivot_prices[i]
    return pivots


def classify_swing(current: float, previous: float, is_high: bool) -> str:
    """
    Classify swing point as HH/HL/LH/LL.

    PineScript:
        high pivot: currentLevel > lastLevel ? 'HH' : 'LH'
        low pivot:  currentLevel < lastLevel ? 'LL' : 'HL'
    """
    if is_high:
        return "HH" if current > previous else "LH"
    else:
        return "LL" if current < previous else "HL"
