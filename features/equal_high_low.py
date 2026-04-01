"""
Equal Highs and Equal Lows Detection Module
=============================================
Exact translation of PineScript EQH/EQL logic.

PineScript logic (inside getCurrentStructure with equalHighLow=true):

    The function detects pivots using leg(equalHighsLowsLengthInput).
    
    When a new pivot low is detected at bar[size]:
        if |equalLow.currentLevel - low[size]| < equalHighsLowsThresholdInput * atrMeasure:
            → Equal Low detected (EQL)
    
    When a new pivot high is detected at bar[size]:
        if |equalHigh.currentLevel - high[size]| < equalHighsLowsThresholdInput * atrMeasure:
            → Equal High detected (EQH)

Key: It compares the NEW pivot with the PREVIOUS pivot of the same type.
     The threshold is scaled by ATR(200) for adaptive sensitivity.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

from features.swing_points import compute_legs, BULLISH_LEG, BEARISH_LEG
from features.regime import compute_atr


@dataclass
class EqualLevel:
    """Represents a detected Equal High or Equal Low."""
    index: int              # bar index of the newer pivot
    price: float            # price of the newer pivot
    prev_index: int         # bar index of the older pivot
    prev_price: float       # price of the older pivot
    is_high: bool           # True = EQH, False = EQL


def _compute_atr_200(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Compute ATR(200) using centralized implementation from regime module."""
    return compute_atr(high, low, close, period=200)


def detect_equal_highs_lows(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    length: int = 3,
    threshold: float = 0.1,
) -> Tuple[List[EqualLevel], np.ndarray, np.ndarray]:
    """
    Detect Equal Highs and Equal Lows.

    Parameters
    ----------
    high, low, close : price arrays
    length : int       Number of bars for pivot confirmation (equalHighsLowsLengthInput)
    threshold : float  Sensitivity threshold 0-0.5 (equalHighsLowsThresholdInput)

    Returns
    -------
    equal_levels : List[EqualLevel]  All detected EQH/EQL
    eqh_signal : np.ndarray          1 at bars where EQH detected
    eql_signal : np.ndarray          1 at bars where EQL detected
    """
    n = len(high)
    atr = _compute_atr_200(high, low, close)

    # Compute legs with the EQL length
    legs = compute_legs(high, low, length)

    equal_levels: List[EqualLevel] = []
    eqh_signal = np.zeros(n)
    eql_signal = np.zeros(n)

    # Track previous pivot of each type (mirrors PineScript's equalHigh/equalLow pivots)
    prev_high_level = np.nan
    prev_high_index = -1
    prev_low_level = np.nan
    prev_low_index = -1

    for i in range(1, n):
        leg_change = legs[i] - legs[i - 1]

        if leg_change == 0:
            continue

        pivot_bar = i - length
        if pivot_bar < 0:
            continue

        if leg_change == -1:
            # Pivot HIGH detected
            new_level = high[pivot_bar]

            if not np.isnan(prev_high_level):
                # PineScript: |p_ivot.currentLevel - high[size]| < threshold * atrMeasure
                if abs(prev_high_level - new_level) < threshold * atr[i]:
                    equal_levels.append(EqualLevel(
                        index=pivot_bar,
                        price=new_level,
                        prev_index=prev_high_index,
                        prev_price=prev_high_level,
                        is_high=True,
                    ))
                    eqh_signal[i] = 1  # Signal at detection bar, not pivot bar

            prev_high_level = new_level
            prev_high_index = pivot_bar

        elif leg_change == 1:
            # Pivot LOW detected
            new_level = low[pivot_bar]

            if not np.isnan(prev_low_level):
                if abs(prev_low_level - new_level) < threshold * atr[i]:
                    equal_levels.append(EqualLevel(
                        index=pivot_bar,
                        price=new_level,
                        prev_index=prev_low_index,
                        prev_price=prev_low_level,
                        is_high=False,
                    ))
                    eql_signal[i] = 1

            prev_low_level = new_level
            prev_low_index = pivot_bar

    return equal_levels, eqh_signal, eql_signal


def compute_eqhl_features(
    close: np.ndarray,
    equal_levels: List[EqualLevel],
    bar_index: int,
    lookback: int = 50,
) -> dict:
    """
    Compute EQH/EQL features for RL state.

    Returns count of recent EQH/EQL and distance to nearest levels.
    """
    price = close[bar_index]
    if price == 0:
        price = 1e-8

    recent_eqh = 0
    recent_eql = 0
    nearest_eqh_dist = np.inf
    nearest_eql_dist = np.inf

    for eq in equal_levels:
        if eq.index > bar_index:
            continue
        if eq.index < bar_index - lookback:
            continue

        dist = abs(price - eq.price) / price

        if eq.is_high:
            recent_eqh += 1
            if dist < nearest_eqh_dist:
                nearest_eqh_dist = dist
        else:
            recent_eql += 1
            if dist < nearest_eql_dist:
                nearest_eql_dist = dist

    return {
        "recent_eqh_count": recent_eqh,
        "recent_eql_count": recent_eql,
        "nearest_eqh_dist": nearest_eqh_dist if nearest_eqh_dist != np.inf else 0.0,
        "nearest_eql_dist": nearest_eql_dist if nearest_eql_dist != np.inf else 0.0,
    }
