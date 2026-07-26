"""
Configuration for Turtle Soup (TS) Trading Bot
=================================================
ICT Turtle Soup reversal strategy:
  Liquidity sweep → MSS confirmation → Breaker Block entry → 1:3 RR
"""
from dataclasses import dataclass


@dataclass
class StrategyConfig:
    """Turtle Soup strategy parameters."""
    # --- Swing detection (LTF) ---
    swing_length: int = 20
    internal_length: int = 5

    # --- Swing detection (HTF bias) ---
    htf_swing_length: int = 15
    htf_internal_length: int = 5

    # --- Equal HL for liquidity ---
    eqhl_length: int = 3
    eqhl_threshold: float = 0.12

    # --- Turtle Soup: Sweep detection ---
    sweep_threshold: float = 0.001          # Min penetration for sweep
    sweep_require_htf_bias: bool = True     # Require HTF alignment
    sweep_max_bars_to_mss: int = 80         # Max bars from sweep to MSS

    # --- Turtle Soup: MSS (Market Structure Shift) ---
    mss_require_displacement: bool = True   # Require displacement candle at MSS
    mss_displacement_atr_mult: float = 0.5  # Displacement body >= X * ATR
    mss_displacement_body_ratio: float = 0.4  # Body/range ratio for displacement

    # --- Turtle Soup: Breaker Block ---
    breaker_max_bars_to_entry: int = 150    # Max bars from MSS to entry
    breaker_zone_atr_buffer: float = 0.1    # ATR buffer around breaker zone

    # --- Risk-Reward ---
    min_risk_reward: float = 2.5
    target_risk_reward: float = 3.0         # Primary target RR (1:3 from screenshots)
    max_risk_reward: float = 8.0
    fallback_risk_reward: float = 3.0
    liq_target_lookback: int = 200

    # --- Risk management ---
    # V9: 3% nominal. Bounded in practice by max_notional_frac x sl_distance_pct,
    # so real risk lands ~0.5-3% depending on stop width. Replay-optimal.
    risk_per_trade: float = 0.03
    commission: float = 0.0004
    slippage: float = 0.0002
    initial_balance: float = 10000.0
    max_drawdown: float = 0.25
    max_concurrent_trades: int = 3
    min_bars_between_trades: int = 8        # Cooldown

    # --- V8 LIVE-SAFETY LAYER (added 14 Jun 2026 after 238-trade forensic replay) ---
    # SL geometry: kills micro-SL trades (median SL dist was 0.68%, min 0.000% -> inf size).
    # 71% of paper trades required notional > account balance (impossible on spot).
    sl_atr_buffer: float = 0.3              # SL = sweep extreme -/+ 0.3*ATR (was fixed 0.1%)
    max_entry_deviation: float = 0.005      # market-order fallback guard (unused in LIMIT mode)

    # ============================================================
    # V9 EXECUTION LAYER  (14 Jun 2026)
    # Optimised against 238 real signals with a full cost model.
    # Headline result vs V8: +92% return / -9.9% maxDD / Calmar 9.32
    #                  (V8: +39% return / -21.9% maxDD / Calmar 1.77)
    # ============================================================

    # --- Entry style -------------------------------------------------------
    # Turtle Soup entries sit at a KNOWN price (the breaker zone). That means a
    # resting LIMIT order works, and a limit order cannot slip. Replay on the
    # 238 signals:
    #     filled by limit (58%) -> 37.2% WR, +$1039
    #     never reached  (42%) -> 25.7% WR,   -$22
    # The trades a limit order misses are the ones that lose money. This single
    # change removes 1.85% average slippage AND filters the worst setups.
    entry_order_type: str = "LIMIT"         # "LIMIT" (maker, no slip) | "MARKET" (legacy)
    limit_order_ttl_bars: int = 8           # cancel unfilled resting order after N LTF bars
    limit_offset_ticks: float = 0.0002      # place 0.02% inside the zone to improve fill odds

    # --- Fee model (Binance spot standard tier) ----------------------------
    maker_fee: float = 0.0002               # 0.02% — resting limit orders
    taker_fee: float = 0.0004               # 0.04% — market orders / stop fills
    exit_order_type: str = "MARKET"         # SL/TP exit via stop-market (taker). Realistic.

    # --- Stop-distance band ------------------------------------------------
    # Below the floor: position size explodes (SHIB trades had 0.000% SL -> infinite size).
    # Above the ceiling: the "3R" target is unreachable inside the holding window.
    # Sweep result: 0.5%-5.0% band gave the best Calmar (7.11 vs 5.54 unbanded).
    min_sl_distance_pct: float = 0.005      # 0.50% — reject tighter
    max_sl_distance_pct: float = 0.05       # 5.00% — reject wider

    # --- Sizing / execution venue ------------------------------------------
    # "spot": notional <= max_notional_frac x balance. The cap is not just a
    # legality constraint, it is a free risk filter — it automatically shrinks
    # the dangerous tight-stop trades. Spot 1x beat futures 3x on Calmar
    # (7.11 vs 6.51) in replay.
    execution_mode: str = "spot"            # "spot" | "futures"
    max_notional_frac: float = 0.95         # spot: fraction of balance deployable
    max_leverage: float = 3.0               # futures mode only

    # Effective risk per trade = min(risk_per_trade, max_notional_frac x sl_distance_pct).
    # With the 0.5%-5% SL band this self-limits to 0.48%-4.75%, so a 3% nominal
    # setting is bounded by the cap on most trades. Replay: +92% / -9.9% DD.
    # risk_per_trade is set to 0.03 below.

    # --- Instrumentation ---------------------------------------------------
    # Log excursions so the NEXT optimisation round is data-driven rather than
    # assumed (current reports carry no MFE/MAE, which blocks partial-TP tuning).
    track_excursions: bool = True

    # Equity throttles (replay: maxDD -36.6% -> -22.7% on same signal set).
    # Position-count caps were tested and REJECTED: they cut PnL ~60% for ~12pts of DD.
    daily_loss_limit: float = 0.05          # realized day PnL <= -5% of balance -> no new entries until next UTC day
    loss_streak_n: int = 3                  # after N consecutive SLs...
    loss_streak_mult: float = 0.5           # ...risk x0.5 until next win (worst observed streak: 12)
    dd_throttle_1: float = 0.12             # drawdown >12% from peak -> risk x dd_mult_1
    dd_mult_1: float = 0.5
    dd_throttle_2: float = 0.18             # drawdown >18% -> risk x dd_mult_2 (survival mode)
    dd_mult_2: float = 0.25

    # --- RL Confidence Scorer ---
    rl_enabled: bool = True
    rl_min_confidence: float = 0.3
    rl_learning_rate: float = 0.001
    rl_hidden_dim: int = 64
    rl_feature_dim: int = 24

    # --- OB/FVG support detection ---
    ob_filter: str = "atr"
    ob_mitigation: str = "highlow"
    fvg_auto_threshold: bool = True


@dataclass
class DataConfig:
    """Data paths and MTF configuration."""
    symbol: str = "BTCUSDT"
    htf: str = "4h"     # V9 backtest used 4H bias; 1h available via --htf
    ltf: str = "15m"
    csv_15m: str = "data/btcusdt_15m_2021_2026.csv"
    csv_1h: str = "data/btcusdt_1hr_2021_2026.csv"
    csv_4h: str = "data/btcusdt_4hr_2021_2026.csv"
    train_ratio: float = 0.8
