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
    risk_per_trade: float = 0.02
    commission: float = 0.0004
    slippage: float = 0.0002
    initial_balance: float = 10000.0
    max_drawdown: float = 0.25
    max_concurrent_trades: int = 3
    min_bars_between_trades: int = 8        # Cooldown

    # --- RL Confidence Scorer ---
    # V7.2: Disabled. Set to 0.0 because the V6 audit showed the model has
    # zero predictive power (-0.0095 PnL correlation, 8.3% WR in 0.8-1.0 band).
    # Re-enable only after 500+ live trades AND positive correlation is proven.
    rl_enabled: bool = True
    rl_min_confidence: float = 0.0          # V7.2: was 0.3 — effectively disabled
    rl_learning_rate: float = 0.001
    rl_hidden_dim: int = 64
    rl_feature_dim: int = 20                # V7.2: was 24 — dropped 4 always-zero FVG/OB dims

    # --- OB/FVG support detection ---
    ob_filter: str = "atr"
    ob_mitigation: str = "highlow"
    fvg_auto_threshold: bool = True


@dataclass
class DataConfig:
    """Data paths and MTF configuration."""
    symbol: str = "BTCUSDT"
    htf: str = "1h"
    ltf: str = "15m"
    csv_15m: str = "data/btcusdt_15m_2021_2026.csv"
    csv_1h: str = "data/btcusdt_1hr_2021_2026.csv"
    csv_4h: str = "data/btcusdt_4hr_2021_2026.csv"
    train_ratio: float = 0.8
