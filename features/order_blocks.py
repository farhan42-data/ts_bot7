"""
Order Blocks Detection Module
==============================
Exact translation of PineScript order block logic.

PineScript key concepts:

1. HIGH VOLATILITY BAR PARSING:
    volatilityMeasure = orderBlockFilterInput == ATR ? ta.atr(200) : ta.cum(ta.tr)/bar_index
    highVolatilityBar = (high - low) >= (2 * volatilityMeasure)
    parsedHigh = highVolatilityBar ? low : high   ← FLIPPED for volatile bars
    parsedLow  = highVolatilityBar ? high : low   ← FLIPPED for volatile bars

2. ORDER BLOCK STORAGE (storeOrdeBlock):
    When a structure break occurs:
    - For BEARISH OB: find the bar with max(parsedHigh) between pivot and current bar
    - For BULLISH OB: find the bar with min(parsedLow) between pivot and current bar
    - Store that bar's parsedHigh and parsedLow as the OB zone

3. ORDER BLOCK MITIGATION (deleteOrderBlocks):
    - Bearish OB mitigated when: close > OB.barHigh (close mode) or high > OB.barHigh (highlow mode)
    - Bullish OB mitigated when: close < OB.barLow (close mode) or low < OB.barLow (highlow mode)
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Optional, Tuple
from enum import IntEnum

from features.regime import compute_atr


class OBBias(IntEnum):
    BULLISH = 1
    BEARISH = -1


@dataclass
class OrderBlock:
    """Represents a detected order block zone."""
    bar_high: float         # parsed high of the OB bar
    bar_low: float          # parsed low of the OB bar
    bar_index: int          # index of the OB bar
    bias: OBBias            # BULLISH or BEARISH
    creation_index: int     # index when the OB was created (structure break bar)
    mitigated: bool = False
    mitigation_index: int = -1


def compute_volatility_measure(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    method: str = "atr",
) -> np.ndarray:
    """
    Compute volatility measure matching PineScript.

    PineScript:
        atrMeasure = ta.atr(200)
        volatilityMeasure = orderBlockFilterInput == ATR ? atrMeasure : ta.cum(ta.tr)/bar_index
    """
    n = len(high)

    if method == "atr":
        # Use centralized ATR(200) from regime module
        return compute_atr(high, low, close, period=200)
    else:
        # Cumulative Mean Range: ta.cum(ta.tr) / bar_index
        tr = np.zeros(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            tr[i] = max(
                high[i] - low[i],
                abs(high[i] - close[i - 1]),
                abs(low[i] - close[i - 1]),
            )
        cum_tr = np.cumsum(tr)
        bar_indices = np.arange(1, n + 1, dtype=np.float64)
        return cum_tr / bar_indices


def compute_parsed_highlow(
    high: np.ndarray,
    low: np.ndarray,
    volatility_measure: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute parsed highs and lows with high-volatility bar flipping.

    PineScript:
        highVolatilityBar = (high - low) >= (2 * volatilityMeasure)
        parsedHigh = highVolatilityBar ? low : high
        parsedLow  = highVolatilityBar ? high : low
    """
    bar_range = high - low
    is_volatile = bar_range >= (2.0 * volatility_measure)

    parsed_high = np.where(is_volatile, low, high)
    parsed_low = np.where(is_volatile, high, low)

    return parsed_high, parsed_low


def detect_order_blocks(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    open_: np.ndarray,
    structure_breaks: list,
    filter_method: str = "atr",
    mitigation_method: str = "highlow",
    max_stored: int = 100,
) -> Tuple[List[OrderBlock], np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect and track order blocks.

    This processes structure breaks to find OB zones, then tracks mitigation.

    PineScript flow:
        1. On structure break → storeOrdeBlock() finds the OB bar
        2. Every bar → deleteOrderBlocks() checks for mitigation

    Parameters
    ----------
    high, low, close, open_ : OHLC arrays
    structure_breaks : list of StructureBreak objects from market_structure module
    filter_method : 'atr' or 'cumulative_mean_range'
    mitigation_method : 'close' or 'highlow'
    max_stored : maximum OBs to track

    Returns
    -------
    order_blocks : List[OrderBlock]  All detected OBs (including mitigated)
    ob_bull_zones : np.ndarray       Active bullish OB count at each bar
    ob_bear_zones : np.ndarray       Active bearish OB count at each bar
    ob_mitigated : np.ndarray        +1 bull mitigated, -1 bear mitigated, 0 none
    """
    n = len(high)

    # Step 1: Compute volatility and parsed prices
    vol_measure = compute_volatility_measure(high, low, close, filter_method)
    parsed_high, parsed_low = compute_parsed_highlow(high, low, vol_measure)

    # Step 2: Sort structure breaks by index
    sorted_breaks = sorted(structure_breaks, key=lambda b: b.index)

    # Step 3: Process bar-by-bar
    all_obs: List[OrderBlock] = []
    active_obs: List[OrderBlock] = []
    ob_bull_zones = np.zeros(n)
    ob_bear_zones = np.zeros(n)
    ob_mitigated = np.zeros(n)

    break_idx = 0

    for i in range(n):
        # --- Create new OBs from structure breaks at this bar ---
        while break_idx < len(sorted_breaks) and sorted_breaks[break_idx].index == i:
            brk = sorted_breaks[break_idx]
            break_idx += 1

            pivot_idx = brk.pivot_index
            if pivot_idx < 0 or pivot_idx >= i:
                continue

            # PineScript storeOrdeBlock logic:
            # For BEARISH direction break → BULLISH OB (support zone)
            # For BULLISH direction break → ... wait, let me re-read:
            #
            # In displayStructure():
            #   Bullish crossover → storeOrdeBlock(p_ivot, internal, BULLISH)
            #   Bearish crossunder → storeOrdeBlock(p_ivot, internal, BEARISH)
            #
            # In storeOrdeBlock():
            #   if bias == BEARISH:
            #       find max(parsedHighs) between pivot and current bar
            #   else (BULLISH):
            #       find min(parsedLows) between pivot and current bar

            slice_start = pivot_idx
            slice_end = i  # exclusive in numpy, inclusive in PineScript slice

            if slice_end <= slice_start:
                continue

            if brk.direction.value == -1:  # BEARISH structure break → BEARISH OB
                # Find bar with max parsed high in the range
                segment = parsed_high[slice_start:slice_end]
                if len(segment) == 0:
                    continue
                local_idx = np.argmax(segment)
                ob_bar = slice_start + local_idx
                ob = OrderBlock(
                    bar_high=parsed_high[ob_bar],
                    bar_low=parsed_low[ob_bar],
                    bar_index=ob_bar,
                    bias=OBBias.BEARISH,
                    creation_index=i,
                )
            else:  # BULLISH structure break → BULLISH OB
                # Find bar with min parsed low in the range
                segment = parsed_low[slice_start:slice_end]
                if len(segment) == 0:
                    continue
                local_idx = np.argmin(segment)
                ob_bar = slice_start + local_idx
                ob = OrderBlock(
                    bar_high=parsed_high[ob_bar],
                    bar_low=parsed_low[ob_bar],
                    bar_index=ob_bar,
                    bias=OBBias.BULLISH,
                    creation_index=i,
                )

            all_obs.append(ob)

            if len(active_obs) >= max_stored:
                active_obs.pop()  # remove oldest
            active_obs.insert(0, ob)

        # --- Check for mitigation of active OBs ---
        # PineScript deleteOrderBlocks():
        #   bearishOrderBlockMitigationSource = close (if 'close') or high (if 'highlow')
        #   if source > OB.barHigh and OB.bias == BEARISH → mitigated
        #   if source < OB.barLow and OB.bias == BULLISH → mitigated
        if mitigation_method == "close":
            bull_mit_source = close[i]
            bear_mit_source = close[i]
        else:  # highlow
            bear_mit_source = high[i]   # bearish OB mitigated by high
            bull_mit_source = low[i]    # bullish OB mitigated by low

        remaining = []
        for ob in active_obs:
            mitigated = False
            if ob.bias == OBBias.BEARISH and bear_mit_source > ob.bar_high:
                mitigated = True
                ob.mitigated = True
                ob.mitigation_index = i
                ob_mitigated[i] = -1  # bearish OB mitigated (potential resistance break)
            elif ob.bias == OBBias.BULLISH and bull_mit_source < ob.bar_low:
                mitigated = True
                ob.mitigated = True
                ob.mitigation_index = i
                ob_mitigated[i] = 1  # bullish OB mitigated (potential support break)

            if not mitigated:
                remaining.append(ob)

        active_obs = remaining

        # Count active OBs at this bar
        ob_bull_zones[i] = sum(1 for ob in active_obs if ob.bias == OBBias.BULLISH)
        ob_bear_zones[i] = sum(1 for ob in active_obs if ob.bias == OBBias.BEARISH)

    return all_obs, ob_bull_zones, ob_bear_zones, ob_mitigated


def compute_ob_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    active_obs: List[OrderBlock],
    bar_index: int,
) -> dict:
    """
    Compute relative OB features for a specific bar (for RL state).

    Returns distances to nearest OBs normalized by price.
    """
    price = close[bar_index]
    if price == 0:
        price = 1e-8

    nearest_bull_dist = np.inf
    nearest_bear_dist = np.inf
    bull_ob_count = 0
    bear_ob_count = 0

    for ob in active_obs:
        # Mitigation must be evaluated AS OF bar_index. detect_order_blocks()
        # marks `mitigated` in a single full-series pass, so testing the flag
        # alone reads the end of the run and hides blocks that were still live
        # here. Third instance of the bug class documented in
        # docs/CAUSALITY.md; see features.liquidity.level_available.
        if ob.mitigated and ob.mitigation_index != -1 \
                and ob.mitigation_index <= bar_index:
            continue
        if ob.creation_index > bar_index:
            continue

        mid = (ob.bar_high + ob.bar_low) / 2.0
        dist = abs(price - mid) / price

        if ob.bias == OBBias.BULLISH:
            bull_ob_count += 1
            if dist < nearest_bull_dist:
                nearest_bull_dist = dist
        else:
            bear_ob_count += 1
            if dist < nearest_bear_dist:
                nearest_bear_dist = dist

    return {
        "nearest_bull_ob_dist": nearest_bull_dist if nearest_bull_dist != np.inf else 0.0,
        "nearest_bear_ob_dist": nearest_bear_dist if nearest_bear_dist != np.inf else 0.0,
        "bull_ob_count": bull_ob_count,
        "bear_ob_count": bear_ob_count,
    }
