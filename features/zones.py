"""
Premium & Discount Zones Module
=================================
Exact translation of PineScript's drawPremiumDiscountZones() logic.

PineScript logic:

    trailing.top = running maximum of highs since last swing
    trailing.bottom = running minimum of lows since last swing

    Premium zone:  [0.95*top + 0.05*bottom, top]
    Discount zone: [bottom, 0.95*bottom + 0.05*top]
    Equilibrium:   [0.525*bottom + 0.475*top, 0.525*top + 0.475*bottom]
                   Center = (top + bottom) / 2

    updateTrailingExtremes():
        trailing.top = max(high, trailing.top)
        trailing.bottom = min(low, trailing.bottom)

    These reset when a new swing point is detected (in getCurrentStructure).
"""
import numpy as np
from typing import Tuple


def compute_trailing_extremes(
    high: np.ndarray,
    low: np.ndarray,
    swing_highs: np.ndarray,
    swing_lows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute trailing high and low extremes.

    PineScript logic:
        When a new swing low is detected:
            trailing.bottom = swingLow.currentLevel
            trailing.top starts tracking from there
        When a new swing high is detected:
            trailing.top = swingHigh.currentLevel
            trailing.bottom starts tracking from there

        Every bar:
            trailing.top = max(high, trailing.top)
            trailing.bottom = min(low, trailing.bottom)

    Returns
    -------
    trailing_high : np.ndarray  Running max from last swing reference
    trailing_low : np.ndarray   Running min from last swing reference
    """
    n = len(high)
    trailing_high = np.full(n, np.nan)
    trailing_low = np.full(n, np.nan)

    current_top = high[0]
    current_bottom = low[0]

    for i in range(n):
        # Reset on new swing points (mirrors PineScript's getCurrentStructure logic)
        if not np.isnan(swing_highs[i]):
            current_top = swing_highs[i]
        if not np.isnan(swing_lows[i]):
            current_bottom = swing_lows[i]

        # Update trailing extremes (PineScript: updateTrailingExtremes)
        current_top = max(high[i], current_top)
        current_bottom = min(low[i], current_bottom)

        trailing_high[i] = current_top
        trailing_low[i] = current_bottom

    return trailing_high, trailing_low


def compute_premium_discount_zones(
    trailing_high: np.ndarray,
    trailing_low: np.ndarray,
) -> dict:
    """
    Compute premium, discount, and equilibrium zone boundaries.

    PineScript zone definitions:
        Premium:     [top, 0.95*top + 0.05*bottom]
        Equilibrium: [0.525*top + 0.475*bottom, 0.525*bottom + 0.475*top]
        Discount:    [0.95*bottom + 0.05*top, bottom]

    Returns dict of zone boundary arrays.
    """
    top = trailing_high
    bottom = trailing_low

    return {
        "premium_top": top,
        "premium_bottom": 0.95 * top + 0.05 * bottom,
        "equilibrium_top": 0.525 * top + 0.475 * bottom,
        "equilibrium_bottom": 0.525 * bottom + 0.475 * top,
        "discount_top": 0.95 * bottom + 0.05 * top,
        "discount_bottom": bottom,
        "equilibrium_center": (top + bottom) / 2.0,
        "range_size": top - bottom,
    }


def compute_zone_features(
    close: np.ndarray,
    zones: dict,
    bar_index: int,
) -> dict:
    """
    Compute zone features for RL state at a specific bar.

    Returns:
    - Which zone price is in (encoded as -1/0/+1 for discount/equilibrium/premium)
    - Normalized position within the range (0 = bottom, 1 = top)
    - Distance to equilibrium
    """
    price = close[bar_index]
    top = zones["premium_top"][bar_index]
    bottom = zones["discount_bottom"][bar_index]
    eq = zones["equilibrium_center"][bar_index]
    range_size = zones["range_size"][bar_index]

    # Normalized position in range [0, 1]
    if range_size > 0:
        position = (price - bottom) / range_size
    else:
        position = 0.5

    # Zone classification
    if price >= zones["premium_bottom"][bar_index]:
        zone = 1  # Premium
    elif price <= zones["discount_top"][bar_index]:
        zone = -1  # Discount
    else:
        zone = 0  # Equilibrium

    # Distance to equilibrium (normalized)
    if range_size > 0:
        eq_distance = (price - eq) / range_size
    else:
        eq_distance = 0.0

    return {
        "zone_position": position,          # 0=bottom, 1=top
        "zone_class": zone,                 # -1=discount, 0=eq, 1=premium
        "eq_distance": eq_distance,         # negative = below eq, positive = above
        "range_size_norm": range_size / price if price > 0 else 0.0,
    }
