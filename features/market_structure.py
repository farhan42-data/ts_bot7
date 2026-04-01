"""
Market Structure Detection Module (BOS / CHoCH)
=================================================
Exact translation of PineScript's displayStructure() function.

PineScript logic:
    displayStructure(bool internal = false) =>
        p_ivot = internal ? internalHigh : swingHigh
        t_rend = internal ? internalTrend : swingTrend
        
        # Bullish structure break
        if ta.crossover(close, p_ivot.currentLevel) and not p_ivot.crossed:
            tag = t_rend.bias == BEARISH ? CHOCH : BOS
            p_ivot.crossed = true
            t_rend.bias = BULLISH
        
        # Bearish structure break  
        p_ivot = internal ? internalLow : swingLow
        if ta.crossunder(close, p_ivot.currentLevel) and not p_ivot.crossed:
            tag = t_rend.bias == BULLISH ? CHOCH : BOS
            p_ivot.crossed = true
            t_rend.bias = BEARISH

Key behaviors:
    - BOS: break in the SAME direction as current trend
    - CHoCH: break AGAINST current trend (Change of Character)
    - Once a pivot is "crossed", it cannot generate another signal
    - Internal structure has a confluence filter (optional)
    - Pivot levels come from getCurrentStructure() → swing_points module
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from enum import IntEnum


class Bias(IntEnum):
    BEARISH = -1
    NEUTRAL = 0
    BULLISH = 1


class StructureType(IntEnum):
    BOS = 0
    CHOCH = 1


@dataclass
class StructureBreak:
    """Represents a detected BOS or CHoCH event."""
    index: int                      # bar index where break occurred
    price: float                    # pivot price that was broken
    break_type: StructureType       # BOS or CHoCH
    direction: Bias                 # BULLISH or BEARISH
    is_internal: bool               # internal vs swing structure
    pivot_index: int                # bar index of the pivot that was broken


@dataclass
class _PivotTracker:
    """
    Internal state for tracking a pivot level.
    Mirrors PineScript's pivot UDT.
    """
    current_level: float = np.nan
    last_level: float = np.nan
    crossed: bool = False
    bar_index: int = -1


def _crossover(current: float, prev: float, level: float) -> bool:
    """PineScript ta.crossover(close, level): prev <= level and current > level."""
    return prev <= level and current > level


def _crossunder(current: float, prev: float, level: float) -> bool:
    """PineScript ta.crossunder(close, level): prev >= level and current < level."""
    return prev >= level and current < level


def detect_structure(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    open_: np.ndarray,
    pivot_highs: np.ndarray,
    pivot_lows: np.ndarray,
    is_internal: bool = False,
    confluence_filter: bool = False,
    swing_pivot_highs: Optional[np.ndarray] = None,
    swing_pivot_lows: Optional[np.ndarray] = None,
) -> Tuple[List[StructureBreak], np.ndarray]:
    """
    Detect BOS and CHoCH structure breaks.

    This function iterates bar-by-bar exactly as PineScript does, maintaining
    stateful pivot trackers and trend bias.

    Parameters
    ----------
    close : np.ndarray           Close prices
    high : np.ndarray            High prices
    low : np.ndarray             Low prices
    open_ : np.ndarray           Open prices
    pivot_highs : np.ndarray     Pivot high prices (NaN where no pivot)
    pivot_lows : np.ndarray      Pivot low prices (NaN where no pivot)
    is_internal : bool           True for internal structure
    confluence_filter : bool     PineScript internalFilterConfluenceInput
    swing_pivot_highs : optional Swing-level pivots (for internal confluence check)
    swing_pivot_lows : optional  Swing-level pivots (for internal confluence check)

    Returns
    -------
    breaks : List[StructureBreak]    All detected structure breaks
    trend_bias : np.ndarray          Trend bias at each bar (+1, 0, -1)
    """
    n = len(close)
    breaks: List[StructureBreak] = []
    trend_bias = np.zeros(n, dtype=np.int32)

    # Stateful trackers - mirrors PineScript `var pivot swingHigh/swingLow`
    high_tracker = _PivotTracker()
    low_tracker = _PivotTracker()

    # Swing pivot trackers (for internal confluence filter)
    swing_high_level = np.nan
    swing_low_level = np.nan

    current_trend = Bias.NEUTRAL

    for i in range(1, n):
        # ---------------------------------------------------------------
        # Update pivot levels when new pivots are detected
        # PineScript: getCurrentStructure() updates pivot.currentLevel
        # ---------------------------------------------------------------
        if not np.isnan(pivot_highs[i]):
            high_tracker.last_level = high_tracker.current_level
            high_tracker.current_level = pivot_highs[i]
            high_tracker.crossed = False
            high_tracker.bar_index = i

        if not np.isnan(pivot_lows[i]):
            low_tracker.last_level = low_tracker.current_level
            low_tracker.current_level = pivot_lows[i]
            low_tracker.crossed = False
            low_tracker.bar_index = i

        # Update swing pivot levels for confluence filter
        if swing_pivot_highs is not None and not np.isnan(swing_pivot_highs[i]):
            swing_high_level = swing_pivot_highs[i]
        if swing_pivot_lows is not None and not np.isnan(swing_pivot_lows[i]):
            swing_low_level = swing_pivot_lows[i]

        # ---------------------------------------------------------------
        # Confluence filter for internal structure
        # PineScript:
        #   bullishBar = high - max(close,open) > min(close,open) - low
        #   bearishBar = high - max(close,open) < min(close,open) - low
        #   extraCondition = internal ? internalHigh.currentLevel != swingHigh.currentLevel and bullishBar : true
        # ---------------------------------------------------------------
        if confluence_filter and is_internal:
            body_top = max(close[i], open_[i])
            body_bottom = min(close[i], open_[i])
            upper_wick = high[i] - body_top
            lower_wick = body_bottom - low[i]
            bullish_bar = upper_wick > lower_wick
            bearish_bar = upper_wick < lower_wick
        else:
            bullish_bar = True
            bearish_bar = True

        # ---------------------------------------------------------------
        # Check for bullish structure break (close crosses ABOVE high pivot)
        # PineScript: ta.crossover(close, p_ivot.currentLevel)
        # ---------------------------------------------------------------
        if (not np.isnan(high_tracker.current_level)
                and not high_tracker.crossed
                and _crossover(close[i], close[i - 1], high_tracker.current_level)):

            # Internal confluence: pivot must differ from swing pivot
            extra_cond = True
            if is_internal and not np.isnan(swing_high_level):
                extra_cond = (high_tracker.current_level != swing_high_level) and bullish_bar

            if extra_cond:
                # BOS if trend already bullish, CHoCH if trend was bearish
                break_type = StructureType.CHOCH if current_trend == Bias.BEARISH else StructureType.BOS

                breaks.append(StructureBreak(
                    index=i,
                    price=high_tracker.current_level,
                    break_type=break_type,
                    direction=Bias.BULLISH,
                    is_internal=is_internal,
                    pivot_index=high_tracker.bar_index,
                ))

                high_tracker.crossed = True
                current_trend = Bias.BULLISH

        # ---------------------------------------------------------------
        # Check for bearish structure break (close crosses BELOW low pivot)
        # PineScript: ta.crossunder(close, p_ivot.currentLevel)
        # ---------------------------------------------------------------
        if (not np.isnan(low_tracker.current_level)
                and not low_tracker.crossed
                and _crossunder(close[i], close[i - 1], low_tracker.current_level)):

            extra_cond = True
            if is_internal and not np.isnan(swing_low_level):
                extra_cond = (low_tracker.current_level != swing_low_level) and bearish_bar

            if extra_cond:
                break_type = StructureType.CHOCH if current_trend == Bias.BULLISH else StructureType.BOS

                breaks.append(StructureBreak(
                    index=i,
                    price=low_tracker.current_level,
                    break_type=break_type,
                    direction=Bias.BEARISH,
                    is_internal=is_internal,
                    pivot_index=low_tracker.bar_index,
                ))

                low_tracker.crossed = True
                current_trend = Bias.BEARISH

        trend_bias[i] = int(current_trend)

    return breaks, trend_bias


def compute_structure_features(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    open_: np.ndarray,
    swing_pivot_highs: np.ndarray,
    swing_pivot_lows: np.ndarray,
    internal_pivot_highs: np.ndarray,
    internal_pivot_lows: np.ndarray,
    confluence_filter: bool = False,
) -> dict:
    """
    Compute all structure features (swing + internal).

    Returns
    -------
    dict with keys:
        'swing_breaks': List[StructureBreak]
        'swing_trend': np.ndarray
        'internal_breaks': List[StructureBreak]
        'internal_trend': np.ndarray
        'swing_bos_bull', 'swing_bos_bear': np.ndarray (binary signals)
        'swing_choch_bull', 'swing_choch_bear': np.ndarray
        'internal_bos_bull', 'internal_bos_bear': np.ndarray
        'internal_choch_bull', 'internal_choch_bear': np.ndarray
    """
    n = len(close)

    # Swing structure
    swing_breaks, swing_trend = detect_structure(
        close, high, low, open_,
        swing_pivot_highs, swing_pivot_lows,
        is_internal=False,
    )

    # Internal structure (with optional confluence filter)
    internal_breaks, internal_trend = detect_structure(
        close, high, low, open_,
        internal_pivot_highs, internal_pivot_lows,
        is_internal=True,
        confluence_filter=confluence_filter,
        swing_pivot_highs=swing_pivot_highs,
        swing_pivot_lows=swing_pivot_lows,
    )

    # Convert break lists to binary signal arrays for RL features
    def _to_signals(breaks_list):
        bos_bull = np.zeros(n)
        bos_bear = np.zeros(n)
        choch_bull = np.zeros(n)
        choch_bear = np.zeros(n)
        for b in breaks_list:
            if b.break_type == StructureType.BOS:
                if b.direction == Bias.BULLISH:
                    bos_bull[b.index] = 1
                else:
                    bos_bear[b.index] = 1
            else:
                if b.direction == Bias.BULLISH:
                    choch_bull[b.index] = 1
                else:
                    choch_bear[b.index] = 1
        return bos_bull, bos_bear, choch_bull, choch_bear

    sb_bull, sb_bear, sc_bull, sc_bear = _to_signals(swing_breaks)
    ib_bull, ib_bear, ic_bull, ic_bear = _to_signals(internal_breaks)

    return {
        "swing_breaks": swing_breaks,
        "swing_trend": swing_trend,
        "internal_breaks": internal_breaks,
        "internal_trend": internal_trend,
        "swing_bos_bull": sb_bull,
        "swing_bos_bear": sb_bear,
        "swing_choch_bull": sc_bull,
        "swing_choch_bear": sc_bear,
        "internal_bos_bull": ib_bull,
        "internal_bos_bear": ib_bear,
        "internal_choch_bull": ic_bull,
        "internal_choch_bear": ic_bear,
    }
