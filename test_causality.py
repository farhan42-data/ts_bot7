"""
Causality tests for the pivot / structure / liquidity chain.

The decisive property is PREFIX INVARIANCE: for any causal function f over a
bar series x, truncating the future must not change the past —

    f(x[:k])[j] == f(x)[j]   for all j < k

A function that fails this is reading data that does not exist yet. These tests
assert the causal path passes and the legacy path fails, so the leak cannot
silently return.

Run: python3 test_causality.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from config import StrategyConfig
from features.swing_points import detect_pivots, detect_all_pivots, compute_legs
from features.market_structure import compute_structure_features
from features.liquidity import build_liquidity_levels
from features.equal_high_low import detect_equal_highs_lows
from features.zones import compute_trailing_extremes
from strategy.turtle_soup import compute_htf_bias

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))


def series(n=2000, seed=11):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    close = np.abs(close) + 30
    high = close + np.abs(rng.normal(0, 0.35, n))
    low = close - np.abs(rng.normal(0, 0.35, n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum.reduce([high, open_, close])
    low = np.minimum.reduce([low, open_, close])
    return open_, high, low, close


O, H, L, C = series()
SIZE = 20


# ============================================================
print("\n[1] detect_pivots — publish index semantics")
# ============================================================
legs = compute_legs(H, L, SIZE)
change_bars = [i for i in range(1, len(H)) if legs[i] != legs[i - 1] and i - SIZE >= 0]
check("test series produces leg changes", len(change_bars) > 5, f"{len(change_bars)} changes")

i0 = change_bars[0]
pivot_bar = i0 - SIZE

ph_c, pl_c, _ = detect_pivots(H, L, SIZE, causal=True)
ph_l, pl_l, _ = detect_pivots(H, L, SIZE, causal=False)

is_high = legs[i0] - legs[i0 - 1] == -1
arr_c, arr_l, src = (ph_c, ph_l, H) if is_high else (pl_c, pl_l, L)

check("causal publishes at the CONFIRMATION bar", not np.isnan(arr_c[i0]),
      f"index {i0}")
check("causal leaves the pivot's own bar empty", np.isnan(arr_c[pivot_bar]),
      f"index {pivot_bar}")
check("legacy publishes at the PIVOT bar (back-dated by size)",
      not np.isnan(arr_l[pivot_bar]) and np.isnan(arr_l[i0]),
      f"legacy set index {pivot_bar}, {SIZE} bars early")
check("both carry the same price, taken from the pivot bar",
      arr_c[i0] == src[pivot_bar] == arr_l[pivot_bar],
      f"{arr_c[i0]:.4f}")
check("same number of pivots either way (no signal lost)",
      np.count_nonzero(~np.isnan(ph_c)) == np.count_nonzero(~np.isnan(ph_l))
      and np.count_nonzero(~np.isnan(pl_c)) == np.count_nonzero(~np.isnan(pl_l)),
      f"{np.count_nonzero(~np.isnan(ph_c))} highs, {np.count_nonzero(~np.isnan(pl_c))} lows")


# ============================================================
print("\n[2] Prefix invariance — detect_pivots")
# ============================================================
# A back-dated pivot only alters state for the `size` bars preceding a cut, so
# sparse cuts miss the leak by luck rather than by correctness. Sweep densely.
DENSE_CUTS = tuple(range(300, len(H) - 1, 12))


def prefix_violations(fn, cuts=DENSE_CUTS):
    """Return the number of past values that change when the future is removed."""
    full = fn(len(H))
    bad = 0
    for k in cuts:
        part = fn(k)
        for a_full, a_part in zip(full, part):
            f = np.asarray(a_full, dtype=float)[:k]
            p = np.asarray(a_part, dtype=float)[:k]
            bad += int(np.count_nonzero(
                ~((np.isnan(f) & np.isnan(p)) | (f == p))))
    return bad


v_causal = prefix_violations(
    lambda k: detect_pivots(H[:k], L[:k], SIZE, causal=True)[:2])
check("causal detect_pivots is prefix invariant", v_causal == 0,
      f"{v_causal} violations")

v_legacy = prefix_violations(
    lambda k: detect_pivots(H[:k], L[:k], SIZE, causal=False)[:2])
check("legacy detect_pivots VIOLATES prefix invariance (proves the leak)",
      v_legacy > 0, f"{v_legacy} past values change when the future is removed")


# ============================================================
print("\n[3] Prefix invariance — structure trend (feeds HTF bias)")
# ============================================================
def trend_arrays(k, causal):
    p = detect_all_pivots(H[:k], L[:k], swing_length=SIZE, internal_length=5,
                          causal=causal)
    s = compute_structure_features(
        C[:k], H[:k], L[:k], O[:k],
        p["swing_highs"], p["swing_lows"], p["internal_highs"], p["internal_lows"])
    return (s["internal_trend"], s["swing_trend"])


v = prefix_violations(lambda k: trend_arrays(k, True))
check("causal internal/swing trend is prefix invariant", v == 0, f"{v} violations")

v = prefix_violations(lambda k: trend_arrays(k, False))
check("legacy trend VIOLATES prefix invariance", v > 0,
      f"{v} past trend values change — this is what HTF bias reads")


# ============================================================
print("\n[4] Prefix invariance — compute_htf_bias")
# ============================================================
cfg_c = StrategyConfig(); cfg_c.causal_pivots = True
cfg_l = StrategyConfig(); cfg_l.causal_pivots = False

v = prefix_violations(lambda k: (compute_htf_bias(C[:k], H[:k], L[:k], O[:k], cfg_c),))
check("causal HTF bias is prefix invariant", v == 0, f"{v} violations")

v = prefix_violations(lambda k: (compute_htf_bias(C[:k], H[:k], L[:k], O[:k], cfg_l),))
check("legacy HTF bias VIOLATES prefix invariance", v > 0,
      f"{v} past bias values change with future data")


# ============================================================
print("\n[5] Liquidity levels become visible only once confirmed")
# ============================================================
def liq_bar_indices(causal):
    p = detect_all_pivots(H, L, swing_length=SIZE, internal_length=5, causal=causal)
    eq, _, _ = detect_equal_highs_lows(H, L, C, 3, 0.12)
    lv = build_liquidity_levels(H, L, p["swing_highs"], p["swing_lows"], eq)
    return p, lv


p_c, liq_c = liq_bar_indices(True)
p_l, liq_l = liq_bar_indices(False)

# For a swing-derived level, bar_index is the array index it was published at.
sw_c = [l for l in liq_c if l.level_type in ("swing_high", "swing_low")]
sw_l = [l for l in liq_l if l.level_type in ("swing_high", "swing_low")]
check("same count of swing liquidity levels", len(sw_c) == len(sw_l),
      f"{len(sw_c)} vs {len(sw_l)}")

# Every causal level's establishment bar must be >= the bar whose price it holds.
ok = True
for lev in sw_c:
    src = H if lev.level_type == "swing_high" else L
    # price came from bar_index - SIZE
    origin = lev.bar_index - SIZE
    if origin < 0:
        continue
    if not np.isclose(lev.price, src[origin]):
        ok = False
        break
check("causal level price originates SIZE bars before its establishment bar", ok)

med_shift = np.median([a.bar_index - b.bar_index for a, b in zip(sw_c, sw_l)])
check(f"causal levels establish later than legacy (median +{med_shift:.0f} bars)",
      med_shift > 0,
      "legacy made every level tradable before it was knowable")


# ============================================================
print("\n[6] Trailing extremes / premium-discount zones")
# ============================================================
def trail(k, causal):
    p = detect_all_pivots(H[:k], L[:k], swing_length=SIZE, internal_length=5,
                          causal=causal)
    return compute_trailing_extremes(H[:k], L[:k], p["swing_highs"], p["swing_lows"])


v = prefix_violations(lambda k: trail(k, True))
check("causal trailing extremes are prefix invariant", v == 0, f"{v} violations")

v = prefix_violations(lambda k: trail(k, False))
check("legacy trailing extremes VIOLATE prefix invariance", v > 0, f"{v} violations")


# ============================================================
print("\n[7] Config wiring")
# ============================================================
check("causal_pivots defaults to True", StrategyConfig().causal_pivots is True)

src_ts = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "strategy", "turtle_soup.py")).read()
check("both engine pivot call sites honour the flag",
      src_ts.count("causal=config.causal_pivots") == 1
      and src_ts.count("causal=cfg.causal_pivots") == 1,
      "HTF bias + LTF phase 2")

# Flipping the flag must actually change engine output.
check("detect_all_pivots passes the flag through",
      not np.array_equal(
          np.nan_to_num(detect_all_pivots(H, L, SIZE, 5, causal=True)["swing_highs"], nan=-1),
          np.nan_to_num(detect_all_pivots(H, L, SIZE, 5, causal=False)["swing_highs"], nan=-1)))


# ============================================================
print("\n[8] Liquidity level availability is evaluated as-of-bar")
# ============================================================
from features.liquidity import level_available, LiquidityLevel, detect_liquidity_sweeps

lv = LiquidityLevel(price=100.0, level_type='swing_high', bar_index=10)
check("level not yet formed is unavailable", not level_available(lv, 5))
check("level formed earlier is available", level_available(lv, 50))
check("level is unavailable on its own formation bar", not level_available(lv, 10))

lv.swept = True
lv.sweep_index = 40
check("BUGFIX: a level swept LATER is still available now",
      level_available(lv, 30), "sweep at 40, asked at 30")
check("level is unavailable once swept", not level_available(lv, 41))
check("unavailable exactly at the sweep bar boundary", level_available(lv, 40),
      "sweep_index < bar_index, so bar 40 itself still sees it")

check("lookback window enforced",
      not level_available(lv, 30, lookback=5) and level_available(lv, 30, lookback=100))

# A swept flag with no index must not silently hide the level.
lv2 = LiquidityLevel(price=50.0, level_type='swing_low', bar_index=1)
lv2.swept, lv2.sweep_index = True, -1
check("swept=True with sweep_index=-1 does not hide the level",
      level_available(lv2, 100), "defensive: -1 means 'index unknown'")

# End-to-end: the fraction of levels visible must now DECAY with bar index
# rather than being uniformly ~3%.
lv_list = [LiquidityLevel(price=100 + i, level_type='swing_high', bar_index=i)
           for i in range(0, 500, 5)]
for k, l in enumerate(lv_list):
    if k % 10 < 9:                     # 90% eventually swept
        l.swept = True
        l.sweep_index = l.bar_index + 300
avail_early = sum(1 for l in lv_list if level_available(l, 200))
formed_early = sum(1 for l in lv_list if l.bar_index < 200)
swept_by_early = sum(1 for l in lv_list
                     if l.swept and 0 <= l.sweep_index < 200)
check("availability == formed minus already-swept, at that bar",
      avail_early == formed_early - swept_by_early,
      f"{avail_early} == {formed_early} - {swept_by_early}")

# Hold the bar fixed and vary only WHEN the sweep happens.
before = LiquidityLevel(price=1.0, level_type='swing_high', bar_index=10)
before.swept, before.sweep_index = True, 150
after = LiquidityLevel(price=1.0, level_type='swing_high', bar_index=10)
after.swept, after.sweep_index = True, 250
check("at bar 200: swept-at-150 hidden, swept-at-250 visible",
      not level_available(before, 200) and level_available(after, 200),
      "the end-of-run flag is identical for both; only the index separates them")

old_style_early = sum(1 for l in lv_list if not l.swept and l.bar_index < 200)
check("old end-of-run test hid most levels that were live at bar 200",
      old_style_early < avail_early,
      f"old {old_style_early} vs corrected {avail_early}")

# ============================================================
print("\n[9] Order-block mitigation is as-of (third instance of the bug class)")
# ============================================================
from features.order_blocks import OrderBlock, OBBias, compute_ob_features

def mk_ob(creation, mitigated_at):
    ob = OrderBlock(bar_high=105.0, bar_low=95.0, bar_index=creation,
                    bias=OBBias.BULLISH, creation_index=creation)
    if mitigated_at is not None:
        ob.mitigated = True
        ob.mitigation_index = mitigated_at
    return ob

close_arr = np.full(400, 100.0)
live = mk_ob(10, 300)      # mitigated LATER than the bar we ask about
dead = mk_ob(10, 100)      # mitigated BEFORE it
unborn = mk_ob(250, None)  # not created yet

hi_arr = np.full(400, 101.0)
lo_arr = np.full(400, 99.0)
ctx_live = compute_ob_features(close_arr, hi_arr, lo_arr, [live], 200)
ctx_dead = compute_ob_features(close_arr, hi_arr, lo_arr, [dead], 200)
ctx_unborn = compute_ob_features(close_arr, hi_arr, lo_arr, [unborn], 200)

def counted(ctx):
    return any(v for k, v in ctx.items() if 'count' in k)

check("BUGFIX: OB mitigated LATER still counts now", counted(ctx_live),
      "end-of-run flag identical to the dead case; only the index separates them")
check("OB mitigated EARLIER is excluded", not counted(ctx_dead))
check("OB not yet created is excluded", not counted(ctx_unborn))

# ============================================================
print(f"\n{'='*60}\n{len(PASS)} passed, {len(FAIL)} failed")
if FAIL:
    print("FAILED:")
    for f in FAIL:
        print("  -", f)
print("=" * 60)
sys.exit(1 if FAIL else 0)
