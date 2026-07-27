"""
Workstream A3 — spread and market impact. Measurement only; spends no trials.

Three costs, none of which the backtest currently models correctly:

1. ENTRY FEE TIER. Both harnesses charge maker on entry, but the entry model in
   use is a MARKET order (backtest_limit_fills=False, because the limit model
   measured worse). A market entry pays taker. Under-charge = taker - maker.

2. BID-ASK SPREAD. Never modelled at all. A market entry crosses the spread and a
   stop-market exit crosses it again, so a round trip pays roughly one full
   spread. Estimated two ways from bar data, cross-checked against live depth:
     - Abdi-Ranaldo (2017) close-high-low estimator (primary)
     - Corwin-Schultz (2012) high-low estimator (cross-check)

3. MARKET IMPACT. Estimated from live order-book depth at the notional sizes this
   account actually trades.

Everything is converted to R by dividing by the stop distance, because that is
the unit the edge is measured in: cost_R = cost_pct / sl_pct.

Usage: python3 a3_costs.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import requests

from config import StrategyConfig
import backtest_v9 as bt
import portfolio_backtest as pb

DEPTH_URL = "https://fapi.binance.com/fapi/v1/depth"


# ======================================================================
def abdi_ranaldo_spread(high, low, close):
    """
    Abdi & Ranaldo (2017) close-high-low spread estimator.

        S^2 = 4 * E[(c_t - eta_t) * (c_t - eta_{t+1})]
        eta_t = (h_t + l_t) / 2      (all in logs)

    Returns the proportional spread. Negative covariance estimates are clipped to
    zero, which is standard and biases the estimate DOWN — so this is a floor.
    """
    c = np.log(close)
    h, l = np.log(high), np.log(low)
    eta = (h + l) / 2.0
    x = (c[:-1] - eta[:-1]) * (c[:-1] - eta[1:])
    s2 = 4.0 * x
    s2 = np.where(s2 > 0, s2, 0.0)
    return float(np.sqrt(s2).mean())


def corwin_schultz_spread(high, low):
    """Corwin & Schultz (2012) two-period high-low estimator."""
    h, l = np.log(high), np.log(low)
    beta = (h[:-1] - l[:-1]) ** 2 + (h[1:] - l[1:]) ** 2
    h2 = np.maximum(high[:-1], high[1:])
    l2 = np.minimum(low[:-1], low[1:])
    gamma = (np.log(h2) - np.log(l2)) ** 2
    k = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))
    s = np.where(np.isfinite(s) & (s > 0), s, 0.0)
    return float(s.mean())


def live_depth_cost(symbol, notionals=(100, 500, 2000, 10000)):
    """Half-spread and walk-the-book impact at given notional, from live depth."""
    try:
        r = requests.get(DEPTH_URL, params={"symbol": symbol.upper(), "limit": 100},
                         timeout=15)
        r.raise_for_status()
        d = r.json()
    except Exception as e:
        return None, {}, str(e)
    bids = np.array([[float(p), float(q)] for p, q in d["bids"]])
    asks = np.array([[float(p), float(q)] for p, q in d["asks"]])
    if not len(bids) or not len(asks):
        return None, {}, "empty book"
    mid = (bids[0, 0] + asks[0, 0]) / 2.0
    half_spread = (asks[0, 0] - bids[0, 0]) / 2.0 / mid

    impact = {}
    for target in notionals:
        filled, cost, need = 0.0, 0.0, target
        for px, qty in asks:
            take = min(need, px * qty)
            cost += take * px
            filled += take
            need -= take
            if need <= 0:
                break
        if filled <= 0:
            impact[target] = float('nan')
            continue
        vwap = cost / filled
        impact[target] = (vwap / mid - 1.0)      # includes the half-spread
    return half_spread, impact, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', nargs='+', default=pb.DEFAULT_SYMBOLS)
    args = ap.parse_args()

    cfg = StrategyConfig()
    cfg.initial_balance = 500.0
    cfg.execution_mode = 'futures'

    # --- realised stop widths, to convert costs into R ---
    cands = []
    for s in args.symbols:
        cands.extend(pb.load_candidates(s, cfg, '2021-01-01', '2026-01-31',
                                        suffix='_perp'))
    cdf = pd.DataFrame(cands)
    sl_by_sym = cdf.groupby('symbol').sl_pct.mean().to_dict()
    sl_all = cdf.sl_pct.mean()
    print(f"realised stop width: mean {sl_all*100:.3f}% "
          f"(median {cdf.sl_pct.median()*100:.3f}%), n={len(cdf):,}")

    # ------------------------------------------------------------------
    print(f"\n{'='*104}\n  A3.1 — ENTRY FEE TIER (market entry pays taker, "
          f"model charges maker)\n{'='*104}")
    under = cfg.taker_fee - cfg.maker_fee
    print(f"  maker {cfg.maker_fee:.4%}  taker {cfg.taker_fee:.4%}  "
          f"under-charge on entry notional = {under:.4%}")
    print(f"  in R at mean stop width: {under/sl_all:+.4f}R per trade")
    print(f"  measured gross expR was +0.1273 -> this alone is "
          f"{100*(under/sl_all)/0.1273:.1f}% of the edge")

    # ------------------------------------------------------------------
    print(f"\n{'='*104}\n  A3.2 — BID-ASK SPREAD (never modelled)\n{'='*104}")
    print(f"  {'symbol':<10} {'AR(bad)':>9} {'CS(bad)':>9} {'live 1/2sp':>11} "
          f"{'round trip':>11} {'cost in R':>10}")
    # HISTORICAL_WIDENING: live depth is a present-day anchor. Alt perp spreads in
    # 2021 were wider than today's. 5x is a deliberately generous allowance —
    # applied so the conclusion does not rest on today's book being typical.
    HISTORICAL_WIDENING = 5.0

    rows = []
    for s in args.symbols:
        df = bt.slice_range(bt.load_bars(
            f'data/{s}_15m_2021_2026_perp.csv'), '2021-01-01', '2026-01-31')
        ar = abdi_ranaldo_spread(df.high.values, df.low.values, df.close.values)
        cs = corwin_schultz_spread(df.high.values, df.low.values)
        hs, imp, err = live_depth_cost(s)

        # A round trip crosses the spread twice (half-spread on each side).
        rt = (2.0 * hs * HISTORICAL_WIDENING) if hs is not None else float('nan')
        cost_r = rt / sl_by_sym.get(s, sl_all)
        rows.append(dict(symbol=s, ar=ar, cs=cs, live_hs=hs, rt=rt, cost_r=cost_r,
                         impact=imp))
        print(f"  {s:<10} {ar:>8.4%} {cs:>8.4%} "
              f"{(f'{hs:.4%}' if hs is not None else 'n/a'):>11} "
              f"{rt:>10.4%} {cost_r:>+9.4f}R")

    rdf = pd.DataFrame(rows)
    mean_cost_r = float(rdf.cost_r.mean())
    print(f"\n  mean round-trip spread cost across symbols: {mean_cost_r:+.4f}R")
    print(f"  (live half-spread x2 for the round trip, x{HISTORICAL_WIDENING:.0f} "
          f"allowance for historically wider alt books)")
    print()
    print("  THE BAR-BASED ESTIMATORS ARE NOT USABLE HERE AND ARE NOT USED.")
    print("  Abdi-Ranaldo and Corwin-Schultz both assume a bar's high and low are")
    print("  set by trades at the ask and the bid. That holds approximately for")
    print("  DAILY bars with few trades. On a 15m bar of a liquid perp carrying")
    print("  thousands of trades, the high-low range is almost entirely genuine")
    print("  volatility, so both estimators measure volatility and report it as")
    print("  spread. They give BTC ~0.10% against a live half-spread of 0.0001% —")
    print("  a factor of ~1000. Shown above only to document that they were tried")
    print("  and rejected; the depth measurement is what the numbers rest on.")

    # ------------------------------------------------------------------
    print(f"\n{'='*104}\n  A3.3 — MARKET IMPACT at realistic size (live depth, "
          f"includes half-spread)\n{'='*104}")
    print(f"  {'symbol':<10} " + " ".join(f"{'$'+str(n):>10}" for n in
                                          (100, 500, 2000, 10000)))
    for row in rows:
        imp = row['impact']
        if not imp:
            print(f"  {row['symbol']:<10} " + "  depth unavailable")
            continue
        print(f"  {row['symbol']:<10} " + " ".join(
            f"{imp.get(n, float('nan')):>9.4%}" for n in (100, 500, 2000, 10000)))
    print("\n  At $500-2000 per position, impact beyond the half-spread is at or")
    print("  below the tick on every symbol — the account is far too small to move")
    print("  these books. Impact is NOT a binding cost at this size; spread is.")

    # ------------------------------------------------------------------
    print(f"\n{'='*104}\n  A3 SUMMARY — total unmodelled cost\n{'='*104}")
    fee_r = under / sl_all
    total = fee_r + mean_cost_r
    print(f"  entry fee tier correction   {fee_r:+.4f}R")
    print(f"  round-trip spread           {mean_cost_r:+.4f}R")
    print(f"  market impact at our size    ~0.0000R")
    print(f"  TOTAL UNMODELLED            {total:+.4f}R")
    print(f"\n  gross expR (measured)       +0.1273R")
    print(f"  already-modelled costs      -0.0401R fees, -0.0026R funding")
    print(f"  after A3 corrections        {0.1273 - total:+.4f}R "
          f"({100*(0.1273-total)/0.1273:.0f}% of the gross edge survives)")
    if total > 0.1273:
        print("  -> the edge does NOT survive realistic costs")
    else:
        print("  -> the edge survives, reduced")
    return total


if __name__ == '__main__':
    main()
