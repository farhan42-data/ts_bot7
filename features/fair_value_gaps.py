"""
Fair Value Gaps (FVG) Detection Module
=======================================
Exact translation of PineScript FVG logic.

PineScript logic (drawFairValueGaps):

    barDeltaPercent = (close[1] - open[1]) / (open[1] * 100)
    threshold = fairValueGapsThresholdInput ? ta.cum(|barDeltaPercent|) / bar_index * 2 : 0

    bullishFairValueGap = low[0] > high[2] AND close[1] > high[2] AND barDeltaPercent > threshold
    bearishFairValueGap = high[0] < low[2] AND close[1] < low[2] AND -barDeltaPercent > threshold

    The FVG zone:
        Bullish: top = low[0], bottom = high[2]
        Bearish: top = high[0], bottom = low[2]  (inverted: low[2] is top)

Mitigation (deleteFairValueGaps):
    Bullish FVG mitigated when: low < fvg.bottom
    Bearish FVG mitigated when: high > fvg.top

Note: PineScript uses request.security for MTF FVGs but the core logic is the same.
For our implementation we compute FVGs on the timeframe's own data.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple
from enum import IntEnum


class FVGBias(IntEnum):
    BULLISH = 1
    BEARISH = -1


@dataclass
class FairValueGap:
    """Represents a detected Fair Value Gap."""
    top: float              # top of the gap zone
    bottom: float           # bottom of the gap zone
    bias: FVGBias           # BULLISH or BEARISH
    bar_index: int          # middle candle index (the imbalance candle)
    mitigated: bool = False
    mitigation_index: int = -1


def detect_fair_value_gaps(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    auto_threshold: bool = True,
) -> Tuple[List[FairValueGap], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Detect Fair Value Gaps and track their mitigation.

    Parameters
    ----------
    open_, high, low, close : OHLC arrays
    auto_threshold : bool   If True, filter FVGs by cumulative delta threshold

    Returns
    -------
    fvgs : List[FairValueGap]      All detected FVGs
    fvg_bull_signal : np.ndarray   1 at bars where bullish FVG forms
    fvg_bear_signal : np.ndarray   1 at bars where bearish FVG forms
    fvg_bull_active : np.ndarray   Count of active bullish FVGs at each bar
    fvg_bear_active : np.ndarray   Count of active bearish FVGs at each bar
    """
    n = len(high)
    fvgs: List[FairValueGap] = []
    fvg_bull_signal = np.zeros(n)
    fvg_bear_signal = np.zeros(n)
    fvg_bull_active = np.zeros(n)
    fvg_bear_active = np.zeros(n)

    # Active FVG tracking
    active_fvgs: List[FairValueGap] = []

    # Cumulative threshold calculation
    # PineScript: barDeltaPercent = (close[1] - open[1]) / (open[1] * 100)
    # threshold = ta.cum(|barDeltaPercent|) / bar_index * 2
    cum_abs_delta = 0.0

    for i in range(2, n):
        # --- Compute threshold ---
        # barDeltaPercent uses the MIDDLE candle (index i-1)
        if open_[i - 1] != 0:
            bar_delta_pct = (close[i - 1] - open_[i - 1]) / (open_[i - 1] * 100)
        else:
            bar_delta_pct = 0.0

        cum_abs_delta += abs(bar_delta_pct)
        threshold = (cum_abs_delta / i) * 2 if auto_threshold else 0.0

        # --- Detect bullish FVG ---
        # PineScript: low[0] > high[2] AND close[1] > high[2] AND barDeltaPercent > threshold
        # In forward iteration: low[i] > high[i-2] AND close[i-1] > high[i-2]
        if (low[i] > high[i - 2]
                and close[i - 1] > high[i - 2]
                and bar_delta_pct > threshold):

            fvg = FairValueGap(
                top=low[i],
                bottom=high[i - 2],
                bias=FVGBias.BULLISH,
                bar_index=i - 1,
            )
            fvgs.append(fvg)
            active_fvgs.append(fvg)
            fvg_bull_signal[i] = 1

        # --- Detect bearish FVG ---
        # PineScript: high[0] < low[2] AND close[1] < low[2] AND -barDeltaPercent > threshold
        if (high[i] < low[i - 2]
                and close[i - 1] < low[i - 2]
                and -bar_delta_pct > threshold):

            fvg = FairValueGap(
                top=low[i - 2],      # PineScript: top = low[2] (higher price)
                bottom=high[i],       # PineScript: bottom = high[0] (lower price)
                bias=FVGBias.BEARISH,
                bar_index=i - 1,
            )
            fvgs.append(fvg)
            active_fvgs.append(fvg)
            fvg_bear_signal[i] = 1

        # --- Check mitigation ---
        # PineScript deleteFairValueGaps():
        #   if low < fvg.bottom and fvg.bias == BULLISH → remove
        #   if high > fvg.top and fvg.bias == BEARISH → remove
        remaining = []
        for fvg in active_fvgs:
            mitigated = False
            if fvg.bias == FVGBias.BULLISH and low[i] < fvg.bottom:
                fvg.mitigated = True
                fvg.mitigation_index = i
                mitigated = True
            elif fvg.bias == FVGBias.BEARISH and high[i] > fvg.top:
                fvg.mitigated = True
                fvg.mitigation_index = i
                mitigated = True

            if not mitigated:
                remaining.append(fvg)
        active_fvgs = remaining

        # Count active FVGs
        fvg_bull_active[i] = sum(1 for f in active_fvgs if f.bias == FVGBias.BULLISH)
        fvg_bear_active[i] = sum(1 for f in active_fvgs if f.bias == FVGBias.BEARISH)

    return fvgs, fvg_bull_signal, fvg_bear_signal, fvg_bull_active, fvg_bear_active


def compute_fvg_features(
    close: np.ndarray,
    active_fvgs: List[FairValueGap],
    bar_index: int,
) -> dict:
    """
    Compute FVG-relative features for RL state at a specific bar.

    Returns normalized distances to nearest FVGs and gap sizes.
    """
    price = close[bar_index]
    if price == 0:
        price = 1e-8

    nearest_bull_dist = np.inf
    nearest_bear_dist = np.inf
    nearest_bull_size = 0.0
    nearest_bear_size = 0.0
    in_bull_fvg = 0
    in_bear_fvg = 0

    for fvg in active_fvgs:
        if fvg.mitigated and fvg.mitigation_index <= bar_index:
            continue
        if fvg.bar_index > bar_index:
            continue

        mid = (fvg.top + fvg.bottom) / 2.0
        dist = abs(price - mid) / price
        size = abs(fvg.top - fvg.bottom) / price

        # Check if price is inside FVG
        if fvg.bottom <= price <= fvg.top:
            if fvg.bias == FVGBias.BULLISH:
                in_bull_fvg = 1
            else:
                in_bear_fvg = 1

        if fvg.bias == FVGBias.BULLISH and dist < nearest_bull_dist:
            nearest_bull_dist = dist
            nearest_bull_size = size
        elif fvg.bias == FVGBias.BEARISH and dist < nearest_bear_dist:
            nearest_bear_dist = dist
            nearest_bear_size = size

    return {
        "nearest_bull_fvg_dist": nearest_bull_dist if nearest_bull_dist != np.inf else 0.0,
        "nearest_bear_fvg_dist": nearest_bear_dist if nearest_bear_dist != np.inf else 0.0,
        "nearest_bull_fvg_size": nearest_bull_size,
        "nearest_bear_fvg_size": nearest_bear_size,
        "in_bull_fvg": in_bull_fvg,
        "in_bear_fvg": in_bear_fvg,
    }
