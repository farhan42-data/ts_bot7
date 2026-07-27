"""
Liquidity Detection Module
============================
Derived from PineScript's EQH/EQL, swing points, and MTF high/low levels.

Liquidity concepts:
- Equal highs/lows represent resting liquidity (stop-losses clustered at similar levels)
- Previous daily/weekly/monthly highs and lows are major liquidity pools
- Swing highs/lows act as liquidity targets
- Liquidity sweeps occur when price briefly breaks a level then reverses

PineScript MTF levels logic (drawLevels):
    [topLevel, bottomLevel] = request.security(syminfo.tickerid, timeframe, [high[1], low[1]])
    These are the PREVIOUS period's high and low.
"""
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class LiquidityLevel:
    """Represents a price level with resting liquidity."""
    price: float
    level_type: str     # 'eqh', 'eql', 'swing_high', 'swing_low', 'pdh', 'pdl', 'pwh', 'pwl', 'pmh', 'pml'
    bar_index: int      # when this level was established
    swept: bool = False
    sweep_index: int = -1


def level_available(level, bar_index: int, lookback: int = None) -> bool:
    """
    Is this liquidity level usable as of bar_index?

    detect_liquidity_sweeps() runs a single pass over the WHOLE series and leaves
    `swept=True` on every level that is ever taken out. Consumers that later scan
    the level list bar-by-bar must therefore not test `level.swept` directly —
    that flag reflects the end of the run, so a level swept in 2025 would be
    treated as unavailable in 2021. Over five years ~97% of levels end up swept,
    which is why liquidity targeting fired on 1.3% of trades and the fixed-3R
    fallback took the other 98.7%.

    A level is available when it already existed, has not yet been swept AS OF
    this bar, and is inside the lookback window.
    """
    if level.bar_index >= bar_index:
        return False
    if level.swept and level.sweep_index != -1 and level.sweep_index < bar_index:
        return False
    if lookback is not None and level.bar_index < bar_index - lookback:
        return False
    return True


@dataclass
class LiquiditySweep:
    """Represents a liquidity sweep event."""
    index: int          # bar where sweep occurred
    price: float        # liquidity level that was swept
    level_type: str
    direction: int      # +1 = swept above (bears trapped), -1 = swept below (bulls trapped)


def compute_previous_period_levels(
    high: np.ndarray,
    low: np.ndarray,
    timestamps: np.ndarray,
    period: str = "D",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute previous period high/low levels.

    PineScript: request.security(syminfo.tickerid, timeframe, [high[1], low[1]])
    This returns the PREVIOUS completed period's high and low.

    Parameters
    ----------
    high, low : price arrays
    timestamps : datetime64 array or pandas DatetimeIndex
    period : 'D' (daily), 'W' (weekly), 'M' (monthly)

    Returns
    -------
    prev_high : np.ndarray  Previous period high at each bar
    prev_low : np.ndarray   Previous period low at each bar
    """
    import pandas as pd

    n = len(high)
    prev_high = np.full(n, np.nan)
    prev_low = np.full(n, np.nan)

    if not isinstance(timestamps, pd.DatetimeIndex):
        timestamps = pd.DatetimeIndex(timestamps)

    # Group bars by period
    if period == "D":
        groups = timestamps.date
    elif period == "W":
        groups = timestamps.isocalendar().week.values + timestamps.year * 100
    elif period == "M":
        groups = timestamps.month + timestamps.year * 100
    else:
        raise ValueError(f"Unknown period: {period}")

    current_period = None
    current_high = -np.inf
    current_low = np.inf
    last_completed_high = np.nan
    last_completed_low = np.nan

    for i in range(n):
        g = groups[i] if not isinstance(groups, np.ndarray) else groups[i]

        if current_period is None:
            current_period = g

        if g != current_period:
            # Period changed - previous period is now complete
            last_completed_high = current_high
            last_completed_low = current_low
            current_high = high[i]
            current_low = low[i]
            current_period = g
        else:
            current_high = max(current_high, high[i])
            current_low = min(current_low, low[i])

        prev_high[i] = last_completed_high
        prev_low[i] = last_completed_low

    return prev_high, prev_low


def detect_liquidity_sweeps(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    levels: List[LiquidityLevel],
    sweep_threshold: float = 0.001,
) -> Tuple[List[LiquiditySweep], np.ndarray]:
    """
    Detect liquidity sweeps: price breaks a level then closes back.

    A sweep occurs when:
    - Price high exceeds a resistance level but close is below it (bull trap)
    - Price low exceeds a support level but close is above it (bear trap)

    Parameters
    ----------
    high, low, close : price arrays
    levels : List of liquidity levels to monitor
    sweep_threshold : minimum penetration as fraction of price

    Returns
    -------
    sweeps : List[LiquiditySweep]
    sweep_signal : np.ndarray  (+1 = bearish sweep above, -1 = bullish sweep below)
    """
    n = len(high)
    sweeps: List[LiquiditySweep] = []
    sweep_signal = np.zeros(n)

    for i in range(1, n):
        for level in levels:
            if level.swept or level.bar_index >= i:
                continue

            price = level.price
            min_penetration = price * sweep_threshold

            # Check for sweep above (wick above level, close below)
            if (level.level_type in ("eqh", "swing_high", "pdh", "pwh", "pmh")
                    and high[i] > price + min_penetration
                    and close[i] < price):
                sweep = LiquiditySweep(
                    index=i, price=price,
                    level_type=level.level_type, direction=1,
                )
                sweeps.append(sweep)
                sweep_signal[i] = 1
                level.swept = True
                level.sweep_index = i

            # Check for sweep below (wick below level, close above)
            elif (level.level_type in ("eql", "swing_low", "pdl", "pwl", "pml")
                    and low[i] < price - min_penetration
                    and close[i] > price):
                sweep = LiquiditySweep(
                    index=i, price=price,
                    level_type=level.level_type, direction=-1,
                )
                sweeps.append(sweep)
                sweep_signal[i] = -1
                level.swept = True
                level.sweep_index = i

    return sweeps, sweep_signal


def build_liquidity_levels(
    high: np.ndarray,
    low: np.ndarray,
    swing_highs: np.ndarray,
    swing_lows: np.ndarray,
    equal_levels: list,
    prev_daily_high: Optional[np.ndarray] = None,
    prev_daily_low: Optional[np.ndarray] = None,
    prev_weekly_high: Optional[np.ndarray] = None,
    prev_weekly_low: Optional[np.ndarray] = None,
) -> List[LiquidityLevel]:
    """
    Build a comprehensive list of liquidity levels from all SMC features.
    """
    levels = []

    # Swing highs/lows
    for i in range(len(swing_highs)):
        if not np.isnan(swing_highs[i]):
            levels.append(LiquidityLevel(
                price=swing_highs[i], level_type="swing_high", bar_index=i
            ))
        if not np.isnan(swing_lows[i]):
            levels.append(LiquidityLevel(
                price=swing_lows[i], level_type="swing_low", bar_index=i
            ))

    # Equal highs/lows
    for eq in equal_levels:
        lt = "eqh" if eq.is_high else "eql"
        levels.append(LiquidityLevel(
            price=eq.price, level_type=lt, bar_index=eq.index
        ))

    # Daily levels (sample at period boundaries)
    if prev_daily_high is not None:
        last_val = np.nan
        for i in range(len(prev_daily_high)):
            if prev_daily_high[i] != last_val and not np.isnan(prev_daily_high[i]):
                levels.append(LiquidityLevel(
                    price=prev_daily_high[i], level_type="pdh", bar_index=i
                ))
                last_val = prev_daily_high[i]
    if prev_daily_low is not None:
        last_val = np.nan
        for i in range(len(prev_daily_low)):
            if prev_daily_low[i] != last_val and not np.isnan(prev_daily_low[i]):
                levels.append(LiquidityLevel(
                    price=prev_daily_low[i], level_type="pdl", bar_index=i
                ))
                last_val = prev_daily_low[i]

    return levels


def compute_liquidity_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    levels: List[LiquidityLevel],
    bar_index: int,
    lookback: int = 100,
) -> dict:
    """Compute liquidity features for RL state."""
    price = close[bar_index]
    if price == 0:
        price = 1e-8

    above_count = 0
    below_count = 0
    nearest_above = np.inf
    nearest_below = np.inf

    for lev in levels:
        if not level_available(lev, bar_index, lookback):
            continue

        if lev.price > price:
            above_count += 1
            dist = (lev.price - price) / price
            if dist < nearest_above:
                nearest_above = dist
        else:
            below_count += 1
            dist = (price - lev.price) / price
            if dist < nearest_below:
                nearest_below = dist

    return {
        "liq_above_count": above_count,
        "liq_below_count": below_count,
        "nearest_liq_above": nearest_above if nearest_above != np.inf else 0.0,
        "nearest_liq_below": nearest_below if nearest_below != np.inf else 0.0,
        "liq_imbalance": above_count - below_count,  # positive = more above
    }
