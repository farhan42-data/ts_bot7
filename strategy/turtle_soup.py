"""
Turtle Soup (TS) Strategy Engine
===================================
ICT Turtle Soup reversal model:

Step 1: Spot Turtle Soup — liquidity sweep of a swing high/low
Step 2: Confirm MSS — Market Structure Shift (BOS/CHoCH against prior trend)
Step 3: Define Breaker Block — zone between MSS and sweep range
Step 4: Execute — entry on breaker block retest, SL beyond sweep extreme, TP at 1:3 RR

Uses HTF bias for directional filter.
Uses RL Confidence Scorer for quality filtering.
"""
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from enum import IntEnum

from features.swing_points import detect_all_pivots
from features.market_structure import (
    compute_structure_features, detect_structure,
    StructureBreak, Bias, StructureType,
)
from features.equal_high_low import detect_equal_highs_lows
from features.liquidity import (
    build_liquidity_levels, detect_liquidity_sweeps, level_available,
    LiquidityLevel, LiquiditySweep,
)
from features.zones import compute_trailing_extremes, compute_premium_discount_zones
from features.regime import compute_atr, compute_adx, compute_historical_volatility
from config import StrategyConfig

logger = logging.getLogger(__name__)


class Direction(IntEnum):
    LONG = 1
    SHORT = -1


class StrategyType(IntEnum):
    TURTLE_SOUP = 0


class SetupStage(IntEnum):
    SWEEP_DETECTED = 0
    MSS_CONFIRMED = 1
    BREAKER_DEFINED = 2
    WAITING_ENTRY = 3
    ENTERED = 4


@dataclass
class Trade:
    """A completed or active trade."""
    direction: Direction
    entry_bar: int
    entry_price: float
    stop_loss: float
    take_profit: float
    strategy_type: StrategyType
    exit_bar: int = -1
    exit_price: float = 0.0
    pnl: float = 0.0
    pnl_pct: float = 0.0
    result: str = ""
    position_size: float = 0.0
    bars_held: int = 0
    risk_reward: float = 0.0
    target_type: str = ""
    sweep_bar: int = -1
    sweep_type: str = ""
    bos_bar: int = -1
    fvg_bar: int = -1
    ob_bar: int = -1
    htf_bias: str = ""
    rl_confidence: float = 0.0
    rl_features: Optional[np.ndarray] = None
    # V9.1 excursion instrumentation, in R units, measured over the holding
    # period. run_live.track_excursion() records the same quantities live; these
    # make partial-exit / breakeven / trailing rules testable on backtest data
    # instead of waiting weeks for live samples.
    mfe_r: float = 0.0          # max favourable excursion
    mae_r: float = 0.0          # max adverse excursion (positive magnitude)
    bars_to_mfe: int = 0        # bars held when MFE was set
    # V9.1 partial-exit accounting. orig_stop_loss pins the R unit so moving the
    # stop to breakeven cannot rescale the R measurements.
    orig_stop_loss: float = 0.0
    partial_frac: float = 0.0        # fraction closed at the partial level
    partial_exit_price: float = 0.0
    partial_bar: int = -1        # bar the partial filled (funding accrues on the
                                 # full notional only up to this point)
    moved_to_be: bool = False
    realized_r: float = 0.0          # total R achieved, partial + remainder


@dataclass
class BreakerBlock:
    """Represents a breaker block zone formed after MSS."""
    top: float           # Top of the breaker zone
    bottom: float        # Bottom of the breaker zone
    bar_index: int       # Bar when breaker was defined (MSS bar)
    bias: int            # +1 bullish, -1 bearish
    mitigated: bool = False
    mitigation_index: int = -1


@dataclass
class PendingSetup:
    """Tracks a developing Turtle Soup setup through all stages."""
    direction: Direction
    stage: SetupStage
    # Sweep info
    sweep_bar: int = -1
    sweep_price: float = 0.0        # The liquidity level that was swept
    sweep_extreme: float = 0.0      # The extreme wick of the sweep candle
    sweep_type: str = ""
    # MSS info
    mss_bar: int = -1
    mss_price: float = 0.0          # The pivot price broken for MSS
    mss_pivot_index: int = -1
    # Breaker block
    breaker: Optional[BreakerBlock] = None
    # Meta
    created_bar: int = -1
    last_update_bar: int = -1
    displacement_size: float = 0.0


@dataclass
class PipelineMetrics:
    """Tracks rejection counts at every stage."""
    total_sweeps: int = 0
    total_bos: int = 0
    total_fvgs: int = 0
    total_obs: int = 0
    sweeps_wrong_htf_bias: int = 0
    sweeps_accepted: int = 0
    mss_no_pending_sweep: int = 0
    mss_sweep_too_old: int = 0
    mss_direction_mismatch: int = 0
    mss_no_displacement: int = 0
    mss_promoted: int = 0
    breaker_defined: int = 0
    entry_breaker_too_old: int = 0
    entry_breaker_mitigated: int = 0
    entry_no_retrace: int = 0
    entry_sl_invalid: int = 0
    entry_rr_too_low: int = 0
    entry_max_concurrent: int = 0
    entry_rl_rejected: int = 0
    entry_cooldown: int = 0
    entry_limit_placed: int = 0
    entry_limit_filled: int = 0
    entry_limit_expired: int = 0
    entries_turtle_soup: int = 0
    entries_total: int = 0
    setups_expired: int = 0
    # Compat aliases for V6 engine
    bos_promoted: int = 0
    bos_no_displacement: int = 0
    bos_no_matching_fvg: int = 0
    entries_sweep: int = 0
    entries_fvg_retrace: int = 0
    entries_ob_bounce: int = 0

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}

    def format_funnel(self) -> str:
        lines = [
            "======= TURTLE SOUP STRATEGY FUNNEL =======",
            f"  Sweeps detected:          {self.total_sweeps:>7,}",
            f"  BOS/MSS events:           {self.total_bos:>7,}",
            "",
            "TURTLE SOUP PIPELINE:",
            f"  Sweeps accepted (HTF OK): {self.sweeps_accepted:>7,}",
            f"  MSS confirmed:            {self.mss_promoted:>7,}",
            f"  Breakers defined:         {self.breaker_defined:>7,}",
            f"  Entries taken:            {self.entries_turtle_soup:>7,}",
            "",
            "REJECTIONS:",
            f"  HTF bias mismatch:        {self.sweeps_wrong_htf_bias:>7,}",
            f"  No displacement at MSS:   {self.mss_no_displacement:>7,}",
            f"  Sweep too old for MSS:    {self.mss_sweep_too_old:>7,}",
            f"  Direction mismatch:       {self.mss_direction_mismatch:>7,}",
            f"  Breaker too old:          {self.entry_breaker_too_old:>7,}",
            f"  Breaker mitigated:        {self.entry_breaker_mitigated:>7,}",
            f"  No retrace to breaker:    {self.entry_no_retrace:>7,}",
            f"  SL invalid:               {self.entry_sl_invalid:>7,}",
            f"  RR too low:               {self.entry_rr_too_low:>7,}",
            f"  RL rejected:              {self.entry_rl_rejected:>7,}",
            f"  Cooldown:                 {self.entry_cooldown:>7,}",
            f"  Max concurrent:           {self.entry_max_concurrent:>7,}",
            "",
            f"  TOTAL ENTRIES:            {self.entries_total:>7,}",
            "============================================",
        ]
        return "\n".join(lines)

    def top_bottleneck(self) -> str:
        rejections = {
            "HTF mismatch": self.sweeps_wrong_htf_bias,
            "No displacement": self.mss_no_displacement,
            "Sweep too old": self.mss_sweep_too_old,
            "RR too low": self.entry_rr_too_low,
            "RL rejected": self.entry_rl_rejected,
            "Max concurrent": self.entry_max_concurrent,
            "Cooldown": self.entry_cooldown,
            "No retrace": self.entry_no_retrace,
            "Breaker mitigated": self.entry_breaker_mitigated,
        }
        if not any(rejections.values()):
            return "No rejections"
        top = max(rejections, key=rejections.get)
        return f"{top} ({rejections[top]:,})"


def is_displacement_candle(
    open_: float, high: float, low: float, close: float,
    atr: float, atr_mult: float, body_ratio: float,
) -> Tuple[bool, int]:
    """Check if candle is a displacement (strong momentum) candle."""
    body = abs(close - open_)
    total_range = high - low
    if total_range <= 0 or atr <= 0:
        return False, 0
    if body / atr >= atr_mult and body / total_range >= body_ratio:
        direction = 1 if close > open_ else -1
        return True, direction
    return False, 0


def is_displacement_move(
    ltf_open, ltf_high, ltf_low, ltf_close,
    atr, bar_index, atr_mult, body_ratio, window=3,
) -> Tuple[bool, int]:
    """Check displacement over single candle or multi-bar window."""
    is_single, d = is_displacement_candle(
        ltf_open[bar_index], ltf_high[bar_index],
        ltf_low[bar_index], ltf_close[bar_index],
        atr[bar_index], atr_mult, body_ratio,
    )
    if is_single:
        return True, d

    start = max(0, bar_index - window + 1)
    combined_open = ltf_open[start]
    combined_close = ltf_close[bar_index]
    combined_high = np.max(ltf_high[start:bar_index + 1])
    combined_low = np.min(ltf_low[start:bar_index + 1])
    combined_body = abs(combined_close - combined_open)
    combined_range = combined_high - combined_low
    current_atr = atr[bar_index]
    if combined_range <= 0 or current_atr <= 0:
        return False, 0
    if combined_body / current_atr >= atr_mult and combined_body / combined_range >= body_ratio:
        direction = 1 if combined_close > combined_open else -1
        return True, direction
    return False, 0


def find_liquidity_target(
    direction: Direction,
    entry_price: float,
    stop_loss: float,
    liq_levels: List[LiquidityLevel],
    bar_index: int,
    config: StrategyConfig,
) -> Tuple[float, str, float]:
    """Find TP using liquidity levels or fallback to fixed RR."""
    sl_distance = abs(entry_price - stop_loss)
    if sl_distance <= 0:
        return 0.0, "", 0.0

    candidates = []
    for level in liq_levels:
        # Availability is evaluated AS OF bar_index. Testing level.swept directly
        # would use the end-of-run flag and hide ~97% of levels — see
        # features.liquidity.level_available.
        if not level_available(level, bar_index, config.liq_target_lookback):
            continue
        price = level.price
        if direction == Direction.LONG:
            if price <= entry_price:
                continue
            rr = (price - entry_price) / sl_distance
        else:
            if price >= entry_price:
                continue
            rr = (entry_price - price) / sl_distance
        if config.min_risk_reward <= rr <= config.max_risk_reward:
            candidates.append((price, level.level_type, rr))

    if not candidates:
        # Use fixed 1:3 RR as per Turtle Soup screenshots
        rr = config.target_risk_reward
        fallback_tp = entry_price + sl_distance * rr \
            if direction == Direction.LONG \
            else entry_price - sl_distance * rr
        return fallback_tp, "fixed_rr", rr

    # Prefer target closest to 1:3 RR
    # Target selection.
    #
    # "closest_to_rr" (legacy): pick the level nearest the fixed 3R target. This
    # makes the liquidity lookup cosmetic — even when a nearer pool qualifies, the
    # one closest to 3R wins, so R stays ~3 and the strategy's thesis never
    # executes. Lowering min_risk_reward alone does NOT change this.
    #
    # "nearest" (Workstream B): pick the NEAREST qualifying opposing pool, which
    # is what "price sweeps liquidity then runs to opposing liquidity" actually
    # means. R becomes structurally determined by measured distance.
    if getattr(config, 'liq_target_mode', 'closest_to_rr') == 'nearest':
        candidates.sort(key=lambda x: x[2])
    else:
        candidates.sort(key=lambda x: abs(x[2] - config.target_risk_reward))
    return candidates[0]


def compute_htf_bias(htf_close, htf_high, htf_low, htf_open, config):
    """Compute HTF directional bias using internal structure trend."""
    pivots = detect_all_pivots(
        htf_high, htf_low,
        swing_length=config.htf_swing_length,
        internal_length=config.htf_internal_length,
        causal=config.causal_pivots,
    )
    structure = compute_structure_features(
        htf_close, htf_high, htf_low, htf_open,
        pivots["swing_highs"], pivots["swing_lows"],
        pivots["internal_highs"], pivots["internal_lows"],
    )
    return structure["internal_trend"]


def map_htf_bias_to_ltf(htf_bias, htf_timestamps, ltf_timestamps):
    """Map HTF bias array to LTF bar resolution."""
    n_ltf = len(ltf_timestamps)
    ltf_bias = np.zeros(n_ltf, dtype=np.int32)
    htf_idx = 0
    n_htf = len(htf_timestamps)
    for i in range(n_ltf):
        while htf_idx < n_htf - 1 and htf_timestamps[htf_idx + 1] <= ltf_timestamps[i]:
            htf_idx += 1
        ltf_bias[i] = htf_bias[htf_idx]
    return ltf_bias


def define_breaker_block(
    direction: Direction,
    mss_bar: int,
    mss_price: float,
    sweep_bar: int,
    sweep_extreme: float,
    ltf_high: np.ndarray,
    ltf_low: np.ndarray,
    ltf_close: np.ndarray,
    ltf_open: np.ndarray,
) -> Optional[BreakerBlock]:
    """
    Define the breaker block zone between the MSS and the sweep.

    For BULLISH setup:
      - MSS is a break above a swing high (bullish BOS/CHoCH)
      - Breaker top = MSS price level
      - Breaker bottom = lowest low in the range between sweep and MSS
      - This creates a support zone for re-entry

    For BEARISH setup:
      - MSS is a break below a swing low (bearish BOS/CHoCH)
      - Breaker bottom = MSS price level
      - Breaker top = highest high in the range between sweep and MSS
      - This creates a resistance zone for re-entry
    """
    if sweep_bar >= mss_bar or sweep_bar < 0:
        return None

    range_start = sweep_bar
    range_end = mss_bar + 1  # inclusive

    if direction == Direction.LONG:
        # Bullish: breaker is support zone below MSS
        range_low = np.min(ltf_low[range_start:range_end])
        breaker_top = mss_price
        breaker_bottom = range_low
        # Ensure meaningful zone
        if breaker_top <= breaker_bottom:
            # Use the average of the range
            mid = (breaker_top + breaker_bottom) / 2
            breaker_top = mid + abs(mss_price - range_low) * 0.3
            breaker_bottom = mid - abs(mss_price - range_low) * 0.3
    else:
        # Bearish: breaker is resistance zone above MSS
        range_high = np.max(ltf_high[range_start:range_end])
        breaker_bottom = mss_price
        breaker_top = range_high
        if breaker_top <= breaker_bottom:
            mid = (breaker_top + breaker_bottom) / 2
            breaker_top = mid + abs(range_high - mss_price) * 0.3
            breaker_bottom = mid - abs(range_high - mss_price) * 0.3

    if breaker_top <= breaker_bottom:
        return None

    return BreakerBlock(
        top=breaker_top,
        bottom=breaker_bottom,
        bar_index=mss_bar,
        bias=int(direction),
    )


class TurtleSoupEngine:
    """
    Turtle Soup Strategy Engine.

    Implements the full TS flow:
    1. Detect liquidity sweep (Turtle Soup event)
    2. Confirm Market Structure Shift (MSS)
    3. Define breaker block zone
    4. Enter on breaker retest with 1:3 RR
    """

    def __init__(self, config: StrategyConfig = None, rl_scorer=None,
                 train_on_replay: bool = False):
        """
        train_on_replay
            When False (the default) the engine SCORES setups but never calls
            rl_scorer.record_trade(). run() re-executes the whole bar history on
            every invocation, so a live bot that scans every 15 minutes would
            otherwise re-learn the same historical outcomes on each scan — this
            produced ~464k recorded "trades" from ~238 real ones and left the
            scorer with near-zero correlation to live results.

            Offline training runs (run_backtest.py) pass True deliberately.
            Live trading records exactly one outcome per real closed position,
            in run_live.check_sl_tp().
        """
        self.config = config or StrategyConfig()
        self.rl_scorer = rl_scorer
        self.train_on_replay = train_on_replay

    def run(
        self,
        ltf_open, ltf_high, ltf_low, ltf_close, ltf_timestamps,
        htf_open, htf_high, htf_low, htf_close, htf_timestamps,
        ltf_volume=None,
    ) -> Tuple[List[Trade], PipelineMetrics]:
        n = len(ltf_close)
        cfg = self.config
        if ltf_volume is None:
            ltf_volume = np.zeros(n)

        logger.info(f"Running Turtle Soup Strategy on {n:,} LTF bars...")

        # =========== PHASE 1: HTF bias ===========
        htf_bias = compute_htf_bias(htf_close, htf_high, htf_low, htf_open, cfg)
        ltf_bias = map_htf_bias_to_ltf(htf_bias, htf_timestamps, ltf_timestamps)

        # =========== PHASE 2: Pre-compute all LTF detections ===========
        atr = compute_atr(ltf_high, ltf_low, ltf_close, period=14)
        adx_arr, plus_di, minus_di = compute_adx(ltf_high, ltf_low, ltf_close, period=14)
        hist_vol = compute_historical_volatility(ltf_close, period=20)

        pivots = detect_all_pivots(
            ltf_high, ltf_low,
            swing_length=cfg.swing_length,
            internal_length=cfg.internal_length,
            causal=cfg.causal_pivots,
        )
        structure = compute_structure_features(
            ltf_close, ltf_high, ltf_low, ltf_open,
            pivots["swing_highs"], pivots["swing_lows"],
            pivots["internal_highs"], pivots["internal_lows"],
        )

        # Index BOS/CHoCH by bar (these are MSS candidates)
        bos_at_bar: Dict[int, List[StructureBreak]] = {}
        for brk in structure["swing_breaks"] + structure["internal_breaks"]:
            bos_at_bar.setdefault(brk.index, []).append(brk)

        # EQH/EQL + Liquidity levels
        eq_levels, eqh_sig, eql_sig = detect_equal_highs_lows(
            ltf_high, ltf_low, ltf_close, cfg.eqhl_length, cfg.eqhl_threshold,
        )
        liq_levels = build_liquidity_levels(
            ltf_high, ltf_low,
            pivots["swing_highs"], pivots["swing_lows"],
            eq_levels,
        )
        sweeps, sweep_signal = detect_liquidity_sweeps(
            ltf_high, ltf_low, ltf_close, liq_levels,
            sweep_threshold=cfg.sweep_threshold,
        )
        sweep_at_bar: Dict[int, List[LiquiditySweep]] = {}
        for sw in sweeps:
            sweep_at_bar.setdefault(sw.index, []).append(sw)

        # Zones
        trailing_high, trailing_low = compute_trailing_extremes(
            ltf_high, ltf_low, pivots["swing_highs"], pivots["swing_lows"],
        )
        zones = compute_premium_discount_zones(trailing_high, trailing_low)

        all_breaks = structure["swing_breaks"] + structure["internal_breaks"]
        logger.info(f"  Detections: {len(sweeps)} sweeps, {len(all_breaks)} BOS/CHoCH, "
                     f"{len(liq_levels)} liquidity levels")

        # =========== PHASE 3: Bar-by-bar Turtle Soup scanning ===========
        metrics = PipelineMetrics()
        metrics.total_sweeps = len(sweeps)
        metrics.total_bos = len(all_breaks)

        pending_setups: List[PendingSetup] = []
        pending_orders: List[dict] = []      # resting limit orders (V9.2)
        trades: List[Trade] = []
        active_trades: List[Trade] = []
        last_entry_bar: Dict[str, int] = {}

        for i in range(1, n):
            # ----- 0. Manage active trades (SL/TP) -----
            still_active = []
            for trade in active_trades:
                trade.bars_held += 1

                # Excursion tracking, before the exit check so the exit bar's
                # own range counts. For a stopped-out trade mfe_r is how far in
                # profit it travelled first — the datum a breakeven or partial
                # rule is decided on.
                r_unit = abs(trade.entry_price - trade.orig_stop_loss)
                if cfg.track_excursions and r_unit > 0:
                    if trade.direction == Direction.LONG:
                        fav = (ltf_high[i] - trade.entry_price) / r_unit
                        adv = (trade.entry_price - ltf_low[i]) / r_unit
                    else:
                        fav = (trade.entry_price - ltf_low[i]) / r_unit
                        adv = (ltf_high[i] - trade.entry_price) / r_unit
                    if fav > trade.mfe_r:
                        trade.mfe_r = fav
                        trade.bars_to_mfe = trade.bars_held
                    trade.mae_r = max(trade.mae_r, adv)

                sl_hit = tp_hit = False
                if trade.direction == Direction.LONG:
                    sl_hit = ltf_low[i] <= trade.stop_loss
                    tp_hit = not sl_hit and ltf_high[i] >= trade.take_profit
                else:
                    sl_hit = ltf_high[i] >= trade.stop_loss
                    tp_hit = not sl_hit and ltf_low[i] <= trade.take_profit

                # ----- partial exit -----
                # Evaluated only when the stop was NOT hit this bar, so a bar
                # spanning both the stop and the partial level resolves against
                # us. The target sits beyond the partial level, so when TP also
                # hits this bar price passed through the partial first and both
                # fills are credited.
                # ASSUMPTION: a breakeven stop takes effect from the NEXT bar.
                # Within the trigger bar we do not also test the moved stop —
                # mildly optimistic, and the alternative (stopping at BE on the
                # same bar that reached +R) is mildly pessimistic.
                if (cfg.partial_exit_r > 0 and not sl_hit and r_unit > 0
                        and trade.partial_frac == 0.0):
                    lvl = (trade.entry_price + cfg.partial_exit_r * r_unit
                           if trade.direction == Direction.LONG
                           else trade.entry_price - cfg.partial_exit_r * r_unit)
                    reached = (ltf_high[i] >= lvl if trade.direction == Direction.LONG
                               else ltf_low[i] <= lvl)
                    if reached:
                        trade.partial_frac = cfg.partial_exit_frac
                        trade.partial_exit_price = lvl
                        trade.partial_bar = i
                        if cfg.breakeven_after_partial and not tp_hit:
                            trade.stop_loss = trade.entry_price
                            trade.moved_to_be = True

                if sl_hit or tp_hit:
                    exit_price = trade.stop_loss if sl_hit else trade.take_profit
                    slip = cfg.slippage
                    exit_price *= (1 - slip) if trade.direction == Direction.LONG else (1 + slip)
                    trade.exit_bar = i
                    trade.exit_price = exit_price
                    trade.result = "TP" if tp_hit else "SL"

                    # Total R achieved: the partial slice plus the remainder.
                    # Derived from actual fill prices, so exit slippage and a
                    # breakeven stop are both reflected. With partials disabled
                    # this reduces to the single remainder leg.
                    if r_unit > 0:
                        if trade.direction == Direction.LONG:
                            r_final = (exit_price - trade.entry_price) / r_unit
                            p_r = ((trade.partial_exit_price - trade.entry_price)
                                   / r_unit) if trade.partial_frac else 0.0
                        else:
                            r_final = (trade.entry_price - exit_price) / r_unit
                            p_r = ((trade.entry_price - trade.partial_exit_price)
                                   / r_unit) if trade.partial_frac else 0.0
                        f = trade.partial_frac
                        trade.realized_r = f * p_r + (1.0 - f) * r_final

                    # Gross, accounting for a partial slice if one filled.
                    f = trade.partial_frac
                    if trade.direction == Direction.LONG:
                        gross = (exit_price - trade.entry_price) * trade.position_size
                        if f:
                            gross = ((1 - f) * (exit_price - trade.entry_price)
                                     + f * (trade.partial_exit_price - trade.entry_price)
                                     ) * trade.position_size
                    else:
                        gross = (trade.entry_price - exit_price) * trade.position_size
                        if f:
                            gross = ((1 - f) * (trade.entry_price - exit_price)
                                     + f * (trade.entry_price - trade.partial_exit_price)
                                     ) * trade.position_size

                    # Fees on NOTIONAL, maker in / taker out — matching
                    # run_live.check_sl_tp and backtest_v9.execute. The old
                    # `abs(pnl) * commission` understated cost by ~25x on the
                    # trade set and is the reason the pre-V9 README figures were
                    # what they were.
                    entry_fee = (trade.entry_price * trade.position_size) * (
                        cfg.maker_fee if cfg.entry_order_type == "LIMIT" else cfg.taker_fee)
                    exit_notional = (f * trade.position_size * trade.partial_exit_price
                                     if f else 0.0) \
                        + (1 - f) * trade.position_size * exit_price
                    exit_fee = exit_notional * (
                        cfg.taker_fee if cfg.exit_order_type == "MARKET" else cfg.maker_fee)
                    raw_pnl = gross - entry_fee - exit_fee
                    trade.pnl = raw_pnl
                    trade.pnl_pct = raw_pnl / (cfg.initial_balance * cfg.risk_per_trade)
                    trades.append(trade)

                    # RL learning — offline training only. run() replays the full
                    # bar history on every call, so recording here during a live
                    # scan retrains on the same outcomes repeatedly. Gated behind
                    # train_on_replay (default False); live records real closes in
                    # run_live.check_sl_tp() instead.
                    if (self.train_on_replay and self.rl_scorer
                            and trade.rl_features is not None):
                        reward = trade.risk_reward if tp_hit else -1.0
                        self.rl_scorer.record_trade(trade.rl_features, reward)
                else:
                    still_active.append(trade)
            active_trades = still_active

            # ----- 0b. Resolve resting limit orders against this bar -----
            pending_orders = self._resolve_pending_orders(
                pending_orders, i, ltf_high, ltf_low, trades, active_trades,
                last_entry_bar, metrics, ltf_close, atr, adx_arr, hist_vol,
                structure, zones, cfg, liq_levels)

            at_max = len(active_trades) >= cfg.max_concurrent_trades

            def check_cooldown(direction_str):
                lb = last_entry_bar.get(direction_str, -999)
                return (i - lb) >= cfg.min_bars_between_trades

            # ===== STEP 1: Detect Turtle Soup (Liquidity Sweep) =====
            if i in sweep_at_bar:
                for sw in sweep_at_bar[i]:
                    # Sweep below = bullish opportunity (bears trapped)
                    if sw.direction == -1:
                        if cfg.sweep_require_htf_bias and ltf_bias[i] < 0:
                            metrics.sweeps_wrong_htf_bias += 1
                            continue
                        pending_setups.append(PendingSetup(
                            direction=Direction.LONG,
                            stage=SetupStage.SWEEP_DETECTED,
                            sweep_bar=i,
                            sweep_price=sw.price,
                            sweep_extreme=ltf_low[i],
                            sweep_type=sw.level_type,
                            created_bar=i,
                            last_update_bar=i,
                        ))
                        metrics.sweeps_accepted += 1

                    # Sweep above = bearish opportunity (bulls trapped)
                    elif sw.direction == 1:
                        if cfg.sweep_require_htf_bias and ltf_bias[i] > 0:
                            metrics.sweeps_wrong_htf_bias += 1
                            continue
                        pending_setups.append(PendingSetup(
                            direction=Direction.SHORT,
                            stage=SetupStage.SWEEP_DETECTED,
                            sweep_bar=i,
                            sweep_price=sw.price,
                            sweep_extreme=ltf_high[i],
                            sweep_type=sw.level_type,
                            created_bar=i,
                            last_update_bar=i,
                        ))
                        metrics.sweeps_accepted += 1

            # ===== STEP 2: Confirm MSS (Market Structure Shift) =====
            if i in bos_at_bar:
                # Check displacement
                if cfg.mss_require_displacement:
                    is_disp, disp_dir = is_displacement_move(
                        ltf_open, ltf_high, ltf_low, ltf_close, atr, i,
                        cfg.mss_displacement_atr_mult,
                        cfg.mss_displacement_body_ratio,
                        window=3,
                    )
                else:
                    is_disp, disp_dir = True, 0

                for brk in bos_at_bar[i]:
                    matched = False
                    for setup in pending_setups:
                        if setup.stage != SetupStage.SWEEP_DETECTED:
                            continue
                        if (i - setup.sweep_bar) > cfg.sweep_max_bars_to_mss:
                            metrics.mss_sweep_too_old += 1
                            continue

                        # BULLISH TS: sweep below + bullish MSS
                        if (setup.direction == Direction.LONG
                                and brk.direction == Bias.BULLISH):
                            if cfg.mss_require_displacement and (not is_disp or disp_dir != 1):
                                metrics.mss_no_displacement += 1
                                continue

                            setup.stage = SetupStage.MSS_CONFIRMED
                            setup.mss_bar = i
                            setup.mss_price = brk.price
                            setup.mss_pivot_index = brk.pivot_index
                            setup.displacement_size = abs(ltf_close[i] - ltf_open[i]) / (atr[i] + 1e-8)
                            setup.last_update_bar = i

                            # Define breaker block immediately
                            breaker = define_breaker_block(
                                Direction.LONG, i, brk.price,
                                setup.sweep_bar, setup.sweep_extreme,
                                ltf_high, ltf_low, ltf_close, ltf_open,
                            )
                            if breaker:
                                setup.breaker = breaker
                                setup.stage = SetupStage.WAITING_ENTRY
                                metrics.breaker_defined += 1
                            metrics.mss_promoted += 1
                            matched = True
                            break

                        # BEARISH TS: sweep above + bearish MSS
                        elif (setup.direction == Direction.SHORT
                              and brk.direction == Bias.BEARISH):
                            if cfg.mss_require_displacement and (not is_disp or disp_dir != -1):
                                metrics.mss_no_displacement += 1
                                continue

                            setup.stage = SetupStage.MSS_CONFIRMED
                            setup.mss_bar = i
                            setup.mss_price = brk.price
                            setup.mss_pivot_index = brk.pivot_index
                            setup.displacement_size = abs(ltf_close[i] - ltf_open[i]) / (atr[i] + 1e-8)
                            setup.last_update_bar = i

                            breaker = define_breaker_block(
                                Direction.SHORT, i, brk.price,
                                setup.sweep_bar, setup.sweep_extreme,
                                ltf_high, ltf_low, ltf_close, ltf_open,
                            )
                            if breaker:
                                setup.breaker = breaker
                                setup.stage = SetupStage.WAITING_ENTRY
                                metrics.breaker_defined += 1
                            metrics.mss_promoted += 1
                            matched = True
                            break

                    if not matched and not any(
                        s.stage == SetupStage.SWEEP_DETECTED for s in pending_setups
                    ):
                        metrics.mss_no_pending_sweep += 1

            # ===== STEP 3 & 4: Entry on Breaker Block Retest =====
            if not at_max:
                for setup in pending_setups:
                    if setup.stage != SetupStage.WAITING_ENTRY:
                        continue
                    if setup.breaker is None:
                        continue

                    breaker = setup.breaker

                    # Check age
                    if (i - setup.mss_bar) > cfg.breaker_max_bars_to_entry:
                        metrics.entry_breaker_too_old += 1
                        continue

                    # Check if breaker has been mitigated (price went through it)
                    if breaker.mitigated:
                        metrics.entry_breaker_mitigated += 1
                        continue

                    dir_str = "LONG" if setup.direction == Direction.LONG else "SHORT"
                    if not check_cooldown(dir_str):
                        metrics.entry_cooldown += 1
                        continue

                    entered = False

                    if setup.direction == Direction.LONG:
                        # Check if price retraces into the breaker zone
                        if ltf_low[i] <= breaker.top and ltf_close[i] >= breaker.bottom:
                            entry_price = breaker.top * (1 + cfg.slippage)
                            # V8: ATR-buffered SL (was fixed 0.1% -> micro-SLs, inf sizing)
                            sl_price = setup.sweep_extreme - cfg.sl_atr_buffer * atr[i]
                            sl_distance = entry_price - sl_price
                            if (sl_distance <= 0
                                    or sl_distance < entry_price * cfg.min_sl_distance_pct
                                    or sl_distance > entry_price * cfg.max_sl_distance_pct):
                                metrics.entry_sl_invalid += 1
                                continue

                            # TP: prefer 1:3 RR, check liquidity targets
                            tp_price, target_type, rr = find_liquidity_target(
                                Direction.LONG, entry_price, sl_price, liq_levels, i, cfg)
                            if not (tp_price > entry_price and rr >= cfg.min_risk_reward):
                                metrics.entry_rr_too_low += 1
                                continue

                            entered = self._enter_or_rest(
                                pending_orders, trades, active_trades,
                                last_entry_bar, metrics,
                                Direction.LONG, i, entry_price, sl_price, tp_price,
                                rr, target_type,
                                ltf_close, ltf_high, ltf_low, atr, adx_arr, hist_vol,
                                structure, zones, cfg,
                                setup.displacement_size, setup.sweep_bar,
                                setup.sweep_type, setup.mss_bar,
                                breaker.bar_index, "BULLISH", liq_levels,
                            )
                        else:
                            metrics.entry_no_retrace += 1

                        # Check breaker mitigation for bullish:
                        # if price closes decisively below breaker bottom
                        if ltf_close[i] < breaker.bottom - 0.5 * atr[i]:
                            breaker.mitigated = True
                            breaker.mitigation_index = i

                    elif setup.direction == Direction.SHORT:
                        if ltf_high[i] >= breaker.bottom and ltf_close[i] <= breaker.top:
                            entry_price = breaker.bottom * (1 - cfg.slippage)
                            # V8: ATR-buffered SL (was fixed 0.1%)
                            sl_price = setup.sweep_extreme + cfg.sl_atr_buffer * atr[i]
                            sl_distance = sl_price - entry_price
                            if (sl_distance <= 0
                                    or sl_distance < entry_price * cfg.min_sl_distance_pct
                                    or sl_distance > entry_price * cfg.max_sl_distance_pct):
                                metrics.entry_sl_invalid += 1
                                continue

                            tp_price, target_type, rr = find_liquidity_target(
                                Direction.SHORT, entry_price, sl_price, liq_levels, i, cfg)
                            if not (tp_price < entry_price and rr >= cfg.min_risk_reward):
                                metrics.entry_rr_too_low += 1
                                continue

                            entered = self._enter_or_rest(
                                pending_orders, trades, active_trades,
                                last_entry_bar, metrics,
                                Direction.SHORT, i, entry_price, sl_price, tp_price,
                                rr, target_type,
                                ltf_close, ltf_high, ltf_low, atr, adx_arr, hist_vol,
                                structure, zones, cfg,
                                setup.displacement_size, setup.sweep_bar,
                                setup.sweep_type, setup.mss_bar,
                                breaker.bar_index, "BEARISH", liq_levels,
                            )
                        else:
                            metrics.entry_no_retrace += 1

                        if ltf_close[i] > breaker.top + 0.5 * atr[i]:
                            breaker.mitigated = True
                            breaker.mitigation_index = i

                    if entered:
                        setup.stage = SetupStage.ENTERED
                        if len(active_trades) >= cfg.max_concurrent_trades:
                            break

            # ----- Cleanup expired setups -----
            max_lifetime = cfg.sweep_max_bars_to_mss + cfg.breaker_max_bars_to_entry + 50
            before = len(pending_setups)
            pending_setups = [
                s for s in pending_setups
                if s.stage != SetupStage.ENTERED and (i - s.created_bar) < max_lifetime
            ]
            metrics.setups_expired += (before - len(pending_setups))

        # Close remaining trades
        for trade in active_trades:
            trade.exit_bar = n - 1
            trade.exit_price = ltf_close[n - 1]
            trade.result = "OPEN_EOD"
            if trade.direction == Direction.LONG:
                trade.pnl = (ltf_close[n - 1] - trade.entry_price) * trade.position_size
            else:
                trade.pnl = (trade.entry_price - ltf_close[n - 1]) * trade.position_size
            trades.append(trade)

        # Set compat metrics
        metrics.entries_sweep = metrics.entries_turtle_soup
        metrics.bos_promoted = metrics.mss_promoted

        logger.info(f"  Turtle Soup complete: {metrics.entries_total} entries")
        logger.info(f"\n{metrics.format_funnel()}")
        return trades, metrics

    def _enter_or_rest(self, pending_orders, trades, active_trades, last_entry_bar,
                       metrics, direction, bar_index, entry_price, sl_price,
                       tp_price, rr, target_type, close, high, low, atr, adx,
                       hist_vol, structure, zones, cfg, displacement_size,
                       sweep_bar, sweep_type, bos_bar, breaker_bar, htf_bias_str,
                       liq_levels):
        """
        Market path: enter immediately at the zone price (legacy behaviour).

        Limit path (backtest_limit_fills): rest a maker order at the zone
        instead, mirroring run_live.place_limit_order + process_pending_order.
        The order is queued here and resolved on LATER bars only — the earliest
        possible fill is bar_index+1, matching live, where the order is placed
        after the signal bar closes.
        """
        if not getattr(cfg, 'backtest_limit_fills', False) or \
                cfg.entry_order_type != "LIMIT":
            return self._create_trade(
                trades, active_trades, last_entry_bar, metrics, direction,
                bar_index, entry_price, sl_price, tp_price, rr, target_type,
                StrategyType.TURTLE_SOUP, close, high, low, atr, adx, hist_vol,
                structure, zones, cfg, displacement_size, sweep_bar, sweep_type,
                bos_bar, breaker_bar, htf_bias_str, liq_levels)

        # Rest 0.02% inside the zone, as live does, and re-derive the target
        # from the limit price so the RR is what actually gets traded.
        off = cfg.limit_offset_ticks
        limit_price = (entry_price * (1 - off) if direction == Direction.LONG
                       else entry_price * (1 + off))
        sl_dist = abs(limit_price - sl_price)
        if sl_dist <= 0:
            metrics.entry_sl_invalid += 1
            return False
        sl_pct = sl_dist / limit_price
        if not (cfg.min_sl_distance_pct <= sl_pct <= cfg.max_sl_distance_pct):
            metrics.entry_sl_invalid += 1
            return False
        tp = (limit_price + sl_dist * rr if direction == Direction.LONG
              else limit_price - sl_dist * rr)

        pending_orders.append(dict(
            direction=direction, limit_price=limit_price, sl=sl_price, tp=tp,
            rr=rr, target_type=target_type, displacement_size=displacement_size,
            sweep_bar=sweep_bar, sweep_type=sweep_type, bos_bar=bos_bar,
            breaker_bar=breaker_bar, htf_bias=htf_bias_str,
            placed_bar=bar_index, bars_alive=0))
        metrics.entry_limit_placed += 1
        return True     # the setup is consumed either way

    def _resolve_pending_orders(self, pending_orders, i, ltf_high, ltf_low,
                                trades, active_trades, last_entry_bar, metrics,
                                ltf_close, atr, adx_arr, hist_vol, structure,
                                zones, cfg, liq_levels):
        """
        Fill or expire resting limit orders against bar i.

        Fill rule matches run_live.process_pending_order: a LONG buy-limit fills
        when the bar trades down through the price, a SHORT sell-limit when it
        trades up through it. Wick touch counts — optimistic versus a real book,
        where queue position decides an exact-touch fill.
        """
        if not pending_orders:
            return pending_orders
        still = []
        for po in pending_orders:
            lp = po['limit_price']
            filled = (ltf_low[i] <= lp if po['direction'] == Direction.LONG
                      else ltf_high[i] >= lp)
            if filled:
                if len(active_trades) >= cfg.max_concurrent_trades:
                    metrics.entry_max_concurrent += 1
                    continue
                if self._create_trade(
                        trades, active_trades, last_entry_bar, metrics,
                        po['direction'], i, lp, po['sl'], po['tp'], po['rr'],
                        po['target_type'], StrategyType.TURTLE_SOUP,
                        ltf_close, ltf_high, ltf_low, atr, adx_arr, hist_vol,
                        structure, zones, cfg, po['displacement_size'],
                        po['sweep_bar'], po['sweep_type'], po['bos_bar'],
                        po['breaker_bar'], po['htf_bias'], liq_levels):
                    metrics.entry_limit_filled += 1
                continue
            po['bars_alive'] += 1
            if po['bars_alive'] >= cfg.limit_order_ttl_bars:
                metrics.entry_limit_expired += 1
            else:
                still.append(po)
        return still

    def _create_trade(
        self, trades, active_trades, last_entry_bar, metrics,
        direction, bar_index, entry_price, sl_price, tp_price,
        rr, target_type, strategy_type,
        close, high, low, atr, adx, hist_vol,
        structure, zones, cfg,
        displacement_size, sweep_bar, sweep_type, bos_bar,
        breaker_bar, htf_bias_str, liq_levels,
    ) -> bool:
        """Create a trade with RL scoring. Returns True if trade was taken."""
        from rl.scorer import extract_rl_features

        n = len(close)
        i = bar_index

        liq_above = sum(1 for l in liq_levels
                        if level_available(l, i) and l.price > close[i])
        liq_below = sum(1 for l in liq_levels
                        if level_available(l, i) and l.price < close[i])

        range_size = zones["range_size"][i] if i < len(zones["range_size"]) else 1
        if range_size > 0:
            zone_pos = (close[i] - zones["discount_bottom"][i]) / range_size
        else:
            zone_pos = 0.5
        zone_cls = 0
        if close[i] >= zones["premium_bottom"][i]:
            zone_cls = 1
        elif close[i] <= zones["discount_top"][i]:
            zone_cls = -1

        rl_features = extract_rl_features(
            close, high, low, atr,
            structure["swing_trend"], structure["internal_trend"],
            adx, hist_vol,
            zone_pos, zone_cls,
            0, 0,  # No FVG tracking needed for TS
            0, 0,  # No OB tracking needed for TS
            liq_above, liq_below,
            bar_index, int(direction), int(strategy_type),
            rr, displacement_size,
        )

        rl_confidence = 0.5
        if self.rl_scorer and cfg.rl_enabled:
            rl_confidence = self.rl_scorer.score(rl_features)
            if rl_confidence < cfg.rl_min_confidence:
                metrics.entry_rl_rejected += 1
                return False

        sl_distance = abs(entry_price - sl_price)
        position_size = (cfg.initial_balance * cfg.risk_per_trade) / sl_distance

        dir_str = "LONG" if direction == Direction.LONG else "SHORT"

        trade = Trade(
            direction=direction,
            entry_bar=bar_index,
            entry_price=entry_price,
            stop_loss=sl_price,
            orig_stop_loss=sl_price,      # pins the R unit against a BE stop move
            take_profit=tp_price,
            strategy_type=strategy_type,
            position_size=position_size,
            result="OPEN",
            risk_reward=rr,
            target_type=target_type,
            sweep_bar=sweep_bar,
            sweep_type=sweep_type,
            bos_bar=bos_bar,
            ob_bar=breaker_bar,
            htf_bias=htf_bias_str,
            rl_confidence=rl_confidence,
            rl_features=rl_features,
        )
        active_trades.append(trade)
        last_entry_bar[dir_str] = bar_index

        metrics.entries_turtle_soup += 1
        metrics.entries_total += 1

        return True
