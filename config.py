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
    # --- Pivot causality (V9.1) ---
    # A leg change at bar i reveals a pivot that occurred at bar i-size. The
    # original port published it at i-size, back-dating every level by `size`
    # bars, so structure / liquidity / MSS all read levels before they existed
    # (20 bars on LTF swings, 5 on internal, 5x4h on HTF bias).
    # Measured on BTCUSDT 15m 2021-01→2026-01, 178,203 bars:
    #   leaky (False): 1396 trades  +397.8%  DD -46.1%  PF 1.25
    #   causal (True): 1534 trades  +177.8%  DD -43.9%  PF 1.15
    # The leak was worth roughly half the return and 0.10 of PF. Verified by
    # prefix-invariance tests in test_causality.py: the causal path is invariant
    # to truncating the future, the legacy path is not.
    # Leave True. False exists only to re-measure the leak.
    causal_pivots: bool = True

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
    # "closest_to_rr" = legacy: among qualifying liquidity levels, pick the one
    # nearest target_risk_reward. That makes the lookup cosmetic — R stays ~3 even
    # when a nearer pool qualifies, so the strategy's stated thesis never runs.
    # "nearest" = pick the nearest qualifying opposing pool, so R is determined by
    # measured distance. Workstream B tests the latter.
    liq_target_mode: str = "closest_to_rr"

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
    # RETRACTED: this block previously claimed "+92% / -9.9% maxDD / Calmar 9.32".
    # That came from replaying 238 recorded outcomes under new sizing, but V9
    # changes both entry price and stop placement, which changes which trades win.
    # It was never a backtest. See MIGRATION_V9.md.
    # Measured replacement (BTCUSDT 15m, 2021-01->2026-01, 178,203 bars, causal
    # pivots, fees on notional): 1534 trades, +177.8%, maxDD -43.9%, PF 1.15.
    # ============================================================

    # --- Entry style -------------------------------------------------------
    # Turtle Soup entries sit at a KNOWN price (the breaker zone), so a resting
    # LIMIT order works and cannot slip.
    # CAVEAT: the "limit orders filter out the losing cohort" claim (37.2% vs
    # 25.7% WR) was confounded — the fill flag proxied stop width, chi-square
    # p=0.083, and 67% of the subset PnL came from 10 trades. Treat it as
    # unestablished. Note also that limit-fill and TTL expiry are implemented
    # ONLY in run_live.py; backtest_v9.py enters at the breaker price on the
    # signal bar, so no backtest here validates the fill rate.
    #
    # MEASURED V9.2 — the live limit implementation is HARMFUL as written.
    # run_live places the order only AFTER the engine reports a breaker retest,
    # i.e. after price has already touched the zone. The resting order must then
    # wait for a SECOND touch. That is adverse selection: it fills when price
    # lingers or pushes through (the reversal failed) and misses the setups that
    # reversed immediately, which are disproportionately the winners.
    #   BTC  market PF 1.20 -> limit PF 0.97   ETH  1.13 -> 0.88
    #   SOL  1.48 -> 1.30                      DOGE 1.19 -> 1.02
    # 4/4 symbols worse, mean -0.21 PF, drawdown worse in all four. Robust to
    # offset (0.00%/0.02%) and TTL (8/24 bars): PF 0.95-0.98 on BTC throughout,
    # so it is the one-bar delay, not the price offset.
    # This also refutes the old "limit orders filter out the losing cohort"
    # claim: measured over 1,682 placements, the missed setups are the WINNING
    # cohort.
    # FIX: arm the resting order when the BREAKER IS DEFINED, so it fills on the
    # FIRST touch of the zone, instead of after a retest has been reported. The
    # backtest's market-entry path already models exactly that (first touch,
    # maker fee on entry) and is the PF 1.20 number — if anything conservative,
    # since it fills 0.02% worse than the zone.
    entry_order_type: str = "LIMIT"         # "LIMIT" (maker, no slip) | "MARKET" (legacy)
    limit_order_ttl_bars: int = 8           # cancel unfilled resting order after N LTF bars
    limit_offset_ticks: float = 0.0002      # place 0.02% inside the zone to improve fill odds
    # Simulate resting limit orders in the BACKTEST (fill on wick touch,
    # expire after limit_order_ttl_bars). Off by default so the historical
    # market-entry baseline is reproducible; turn on to A/B the V9 entry.
    backtest_limit_fills: bool = False

    # --- Fee model (Binance spot standard tier) ----------------------------
    maker_fee: float = 0.0002               # 0.02% — resting limit orders
    taker_fee: float = 0.0004               # 0.04% — market orders / stop fills
    exit_order_type: str = "MARKET"         # SL/TP exit via stop-market (taker). Realistic.

    # A3 (measured 2026-07-27). Two costs the model previously got wrong:
    #
    # 1. ENTRY FEE TIER. Both harnesses charged maker on entry while the entry
    #    model in use is a MARKET order (backtest_limit_fills=False, because the
    #    limit model measured worse). A market entry pays taker. The under-charge
    #    was taker-maker = 0.02% of notional = +0.0101R at the 1.98% mean stop.
    entry_is_taker: bool = True
    #
    # 2. BID-ASK SPREAD, previously not modelled at all. A market entry crosses
    #    the spread and a stop-market exit crosses it again, so a round trip pays
    #    two half-spreads. Measured from live Binance USD-M depth:
    #      BTC 0.0001%  ETH 0.0003%  BNB 0.0009%  SOL 0.0065%
    #      XRP 0.0045%  ADA 0.0302%  DOGE 0.0069%   (half-spread)
    #    ADA's is essentially ONE TICK on a sub-dollar asset — a tick floor, not
    #    illiquidity. Default below is a blended allowance well above the majors.
    #    Bar-based estimators (Abdi-Ranaldo, Corwin-Schultz) were tried and
    #    REJECTED: on 15m bars of a liquid perp they measure volatility, not
    #    spread, and overstate BTC by ~1000x. See a3_costs.py.
    spread_half_pct: float = 0.0002

    # --- Stop-distance band ------------------------------------------------
    # Below the floor: position size explodes (SHIB trades had 0.000% SL -> infinite size).
    # Above the ceiling: the "3R" target is unreachable inside the holding window.
    # The 7.11-vs-5.54 Calmar figure previously cited here came from the retracted
    # replay, not a backtest. The band's real justification is structural: a
    # sub-0.5% stop makes notional explode, and the 3R target on a >5% stop needs
    # a >15% move. Band retained on that basis, not on the replay number.
    min_sl_distance_pct: float = 0.005      # 0.50% — reject tighter
    max_sl_distance_pct: float = 0.05       # 5.00% — reject wider

    # --- Sizing / execution venue ------------------------------------------
    # "spot": notional <= max_notional_frac x balance. The cap is not just a
    # legality constraint, it is a free risk filter — it automatically shrinks
    # the dangerous tight-stop trades. Spot 1x beat futures 3x on Calmar
    # (retracted replay figures removed).
    execution_mode: str = "spot"            # "spot" | "futures"
    max_notional_frac: float = 0.95         # spot: fraction of balance deployable
    max_leverage: float = 3.0               # futures mode only

    # Effective risk per trade = min(risk_per_trade, max_notional_frac x sl_distance_pct).
    # With the 0.5%-5% SL band this self-limits to 0.48%-4.75%, so a 3% nominal
    # setting is bounded by the cap on most trades.
    # risk_per_trade is set to 0.03 below.

    # --- Trade management (V9.1) -------------------------------------------
    # Breakeven win rate for a fixed target R is 1/(1+R): R=3 hard-codes a 25%
    # WR requirement. Measured on BTCUSDT 2021-2026 the losing years are exactly
    # the years WR fell below it (2021 23.6%, 2022 22.2%; all profitable years
    # above). Scaling out part of the position at a nearer level lowers that
    # threshold structurally instead of retuning the target.
    #
    # Measured across 7 symbols (BTC/ETH/BNB/SOL/XRP/ADA/DOGE), same period,
    # 50% out at 1.0R vs baseline:
    #   keep original stop -> max DD -7.4pts (6/7 improved), PF +0.01 (a wash),
    #                         per-trade R dispersion -30% (7/7)
    #   move stop to BE    -> PF -0.06 (5/7 WORSE); on BTC it beat baseline
    #                         in-sample (+42% vs +8%) then lost out-of-sample
    #                         (+78% vs +253%). Regime-dependent. Do not enable.
    # This is a variance/drawdown reduction, NOT an edge improvement. Enabled
    # deliberately: on a system with a -44% drawdown, -7.4pts of drawdown and
    # -30% dispersion is worth a flat profit factor, because drawdown is what
    # ends deployments.
    partial_exit_r: float = 1.0             # take partial at +1R
    partial_exit_frac: float = 0.5          # close half
    breakeven_after_partial: bool = False   # measured harmful out-of-sample

    # --- Instrumentation ---------------------------------------------------
    # Log excursions so the NEXT optimisation round is data-driven rather than
    # assumed (current reports carry no MFE/MAE, which blocks partial-TP tuning).
    track_excursions: bool = True

    # Equity throttles (replay: maxDD -36.6% -> -22.7% on same signal set).
    # Position-count caps were tested and REJECTED: they cut PnL ~60% for ~12pts of DD.
    # Correlation control. Measured 15m return correlation across the 7 traded
    # majors averages 0.63 (BTC-ETH 0.85), so simultaneous same-direction
    # positions substantially stop together — aggregate same-direction risk is
    # the quantity that matters, not the number of symbols.
    # Measured (7 symbols, one $500 account, 2021-01→2026-01):
    #   spot    committed/equity max 1.00 -> aggregate same-dir risk max 4.80%
    #   futures 3x committed/equity max 3.00 -> max 12.72% (p95 7.30%)
    # A per-symbol cap of 2 barely moved futures (12.47%): concentration comes
    # from different correlated symbols, so symbol counting is the wrong lever.
    # Set to daily_loss_limit so one fully-correlated stop-out event cannot
    # exceed what the daily stop already tolerates. In spot this is a no-op
    # (capital already binds at 4.80%); in futures it is the binding constraint.
    max_directional_risk_frac: float = 0.05

    daily_loss_limit: float = 0.05          # realized day PnL <= -5% of balance -> no new entries until next UTC day
    loss_streak_n: int = 3                  # after N consecutive SLs...
    loss_streak_mult: float = 0.5           # ...risk x0.5 until next win (worst observed streak: 12)
    dd_throttle_1: float = 0.12             # drawdown >12% from peak -> risk x dd_mult_1
    dd_mult_1: float = 0.5
    dd_throttle_2: float = 0.18             # drawdown >18% -> risk x dd_mult_2 (survival mode)
    dd_mult_2: float = 0.25

    # --- RL Confidence Scorer ---
    # DISABLED (V9.1). The scorer is not repairable on any useful timeline, and
    # while enabled it gates live entries with a filter no backtest here models.
    #
    # Sample-size reason: per-trade R has std ~1.7 on this system, so the standard
    # error on a subset's expectancy is ~1.7/sqrt(n). Detecting a +0.1R improvement
    # at 95% needs n ~ 1,100 trades. There are ~238 real closed trades, and the
    # weights that exist were trained on ~464k replayed duplicates of them
    # (record_trade ran inside engine.run() on every scan), so the existing model
    # carries no usable signal either.
    #
    # Code is left in place and inert. Re-enabling requires ~1,100 real trades
    # recorded through the fixed path, then a measured A/B — not a judgement call.
    rl_enabled: bool = False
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
