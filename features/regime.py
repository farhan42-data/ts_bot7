"""
Market Regime Detection Module
================================
Classifies market conditions into trending/ranging and high/low volatility.

Uses:
- ADX for trend strength
- ATR for absolute volatility
- Historical volatility for regime changes
- Efficiency ratio for trend quality
"""
import numpy as np
from typing import Tuple


def compute_atr(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Compute ATR using Wilder's RMA (matches PineScript ta.atr)."""
    n = len(high)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    atr = np.zeros(n)
    if n < period:
        atr[:] = np.mean(tr)
        return atr

    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    for i in range(period - 1):
        atr[i] = atr[period - 1]

    return atr


def compute_adx(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    period: int = 14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ADX, +DI, -DI using Wilder's method.

    Returns
    -------
    adx : np.ndarray
    plus_di : np.ndarray
    minus_di : np.ndarray
    """
    n = len(high)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    tr = np.zeros(n)

    tr[0] = high[0] - low[0]
    for i in range(1, n):
        up_move = high[i] - high[i - 1]
        down_move = low[i - 1] - low[i]

        plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0.0

        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    # Smooth with Wilder's RMA
    def _rma(src, length):
        out = np.zeros(len(src))
        if len(src) < length:
            out[:] = np.mean(src)
            return out
        out[length - 1] = np.mean(src[:length])
        for j in range(length, len(src)):
            out[j] = (out[j - 1] * (length - 1) + src[j]) / length
        for j in range(length - 1):
            out[j] = out[length - 1]
        return out

    smooth_tr = _rma(tr, period)
    smooth_plus = _rma(plus_dm, period)
    smooth_minus = _rma(minus_dm, period)

    # +DI and -DI
    plus_di = np.where(smooth_tr > 0, 100.0 * smooth_plus / smooth_tr, 0.0)
    minus_di = np.where(smooth_tr > 0, 100.0 * smooth_minus / smooth_tr, 0.0)

    # DX and ADX
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)
    adx = _rma(dx, period)

    return adx, plus_di, minus_di


def compute_efficiency_ratio(close: np.ndarray, period: int = 10) -> np.ndarray:
    """
    Kaufman's Efficiency Ratio: direction / volatility.
    ER = |close - close[period]| / sum(|close[i] - close[i-1]|, period)
    Range: 0 (choppy) to 1 (perfectly trending).
    """
    n = len(close)
    er = np.zeros(n)
    for i in range(period, n):
        direction = abs(close[i] - close[i - period])
        volatility = sum(abs(close[j] - close[j - 1]) for j in range(i - period + 1, i + 1))
        er[i] = direction / volatility if volatility > 0 else 0.0
    return er


def compute_historical_volatility(
    close: np.ndarray,
    period: int = 20,
) -> np.ndarray:
    """Log-return standard deviation (annualized for reference, raw for features)."""
    n = len(close)
    hv = np.zeros(n)
    log_returns = np.zeros(n)
    for i in range(1, n):
        if close[i - 1] > 0 and close[i] > 0:
            log_returns[i] = np.log(close[i] / close[i - 1])

    for i in range(period, n):
        hv[i] = np.std(log_returns[i - period + 1: i + 1])
    return hv


def classify_regime(
    adx: np.ndarray,
    atr: np.ndarray,
    close: np.ndarray,
    hist_vol: np.ndarray,
    adx_trending_threshold: float = 25.0,
    vol_lookback: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Classify market regime at each bar.

    Returns
    -------
    trend_regime : np.ndarray   0=ranging, 1=trending
    vol_regime : np.ndarray     0=low volatility, 1=high volatility
    """
    n = len(close)
    trend_regime = np.zeros(n, dtype=np.int32)
    vol_regime = np.zeros(n, dtype=np.int32)

    for i in range(vol_lookback, n):
        # Trend regime: ADX > threshold
        trend_regime[i] = 1 if adx[i] > adx_trending_threshold else 0

        # Volatility regime: current HV vs median of lookback
        median_hv = np.median(hist_vol[max(0, i - vol_lookback): i])
        vol_regime[i] = 1 if hist_vol[i] > median_hv else 0

    return trend_regime, vol_regime


def compute_regime_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr_period: int = 14,
    adx_period: int = 14,
    vol_period: int = 20,
    vol_lookback: int = 100,
) -> dict:
    """
    Compute all regime features.

    Returns dict with continuous and categorical features.
    """
    atr = compute_atr(high, low, close, atr_period)
    adx, plus_di, minus_di = compute_adx(high, low, close, adx_period)
    er = compute_efficiency_ratio(close, 10)
    hv = compute_historical_volatility(close, vol_period)
    trend_regime, vol_regime = classify_regime(adx, atr, close, hv, vol_lookback=vol_lookback)

    # Normalize ATR by price
    atr_norm = np.where(close > 0, atr / close, 0.0)

    return {
        "atr": atr,
        "atr_normalized": atr_norm,
        "adx": adx,
        "plus_di": plus_di,
        "minus_di": minus_di,
        "efficiency_ratio": er,
        "hist_volatility": hv,
        "trend_regime": trend_regime,
        "vol_regime": vol_regime,
        "di_spread": plus_di - minus_di,  # positive = bullish pressure
    }
