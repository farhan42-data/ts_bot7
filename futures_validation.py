"""
Futures rebuild: funding, leverage, margin safety, risk re-derivation, and
long/short symmetry.

Everything here runs on the unified-balance simulator, so figures describe one
account rather than seven. Funding is the headline: perpetuals settle every 8h
and no backtest in this repo has ever charged it.

Usage: python3 futures_validation.py [--tag p1]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from config import StrategyConfig
import portfolio_backtest as pb
import phase0_validation as p0


def cfg_for(risk=None, leverage=None, dircap=None):
    c = StrategyConfig()
    c.initial_balance = 500.0
    c.execution_mode = 'futures'
    if risk is not None:
        c.risk_per_trade = risk
    if leverage is not None:
        c.max_leverage = leverage
    if dircap is not None:
        c.max_directional_risk_frac = dircap
    return c


def run(cands, cfg, funding, leverage, gap=0.0, max_concurrent=8):
    return pb.simulate(cands, cfg, start=500.0, max_concurrent=max_concurrent,
                       min_notional=5.0, funding=funding, leverage=leverage,
                       gap_slippage=gap)


def line(label, r, extra=""):
    exp = np.mean([x['realized_r'] for x in r['recs']]) if r['recs'] else 0.0
    print(f"  {label:<30} {r['ret']:>+10.1f}%  DD {r['mdd']:>6.1f}%  "
          f"n={r['n']:>5d}  PF {r['pf']:>5.2f}  expR {exp:>+.4f}  "
          f"fund ${r.get('funding', 0.0):>8.2f} {extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='p1')
    ap.add_argument('--boot', type=int, default=10000)
    args = ap.parse_args()

    df = p0.load_cache(args.tag)
    cands = df.to_dict('records')
    print(f"loaded {len(cands):,} candidates, {df.symbol.nunique()} symbols")
    longs = (df.direction == 'LONG').mean() * 100
    print(f"direction mix: {longs:.1f}% LONG / {100 - longs:.1f}% SHORT")

    missing = [s for s in df.symbol.unique()
               if len(pb.load_funding(s)[0]) == 0]
    if missing:
        print(f"  !! NO FUNDING DATA for {missing} — those trades pay zero")

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [1] FUNDING — before / after, futures 1x\n{'='*108}")
    base = cfg_for(leverage=1.0)
    r_off = run(cands, base, funding=False, leverage=1.0)
    r_on = run(cands, base, funding=True, leverage=1.0)
    line("1x, funding OFF", r_off)
    line("1x, funding ON", r_on)
    d_ret = r_on['ret'] - r_off['ret']
    d_pf = r_on['pf'] - r_off['pf']
    print(f"\n  funding paid ${r_on['funding']:.2f} over {r_on['n']} trades "
          f"(${r_on['funding']/max(r_on['n'],1):.4f}/trade)")
    print(f"  delta: return {d_ret:+.1f}pp   PF {d_pf:+.3f}   "
          f"expR {np.mean([x['realized_r'] for x in r_on['recs']]) - np.mean([x['realized_r'] for x in r_off['recs']]):+.4f}")
    if r_on['pf'] < 1.0 <= r_off['pf']:
        print("  -> FUNDING ALONE TAKES THE SYSTEM BELOW BREAK-EVEN")

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [2] LEVERAGE 1x / 2x / 3x (funding ON)\n{'='*108}")
    lev_results = {}
    for lev in (1.0, 2.0, 3.0):
        c = cfg_for(leverage=lev)
        r = run(cands, c, funding=True, leverage=lev)
        lev_results[lev] = r
        x = r['exposure']
        line(f"{lev:.0f}x", r,
             f"| notional/eq max {x['notional_max']:.2f} dirRisk max "
             f"{x['dirrisk_max']*100:.1f}%")
    print(f"\n  liquidation distance: "
          + "  ".join(f"{l:.0f}x={pb.liquidation_distance_pct(l)*100:.1f}%"
                      for l in (1, 2, 3)))
    print(f"  widest permitted stop = {base.max_sl_distance_pct*100:.1f}% -> "
          f"safe at all three; rejected-as-unsafe counts: "
          + ", ".join(f"{l:.0f}x:{lev_results[l].get('rej_liquidation',0)}"
                      for l in (1.0, 2.0, 3.0)))

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [3] STOP-GAP SENSITIVITY (funding ON, 1x)\n{'='*108}")
    print("  Extra loss beyond the stop when price gaps through it, in R:")
    for gap in (0.0, 0.25, 0.5, 1.0):
        r = run(cands, cfg_for(leverage=1.0), funding=True, leverage=1.0, gap=gap)
        line(f"gap +{gap:.2f}R on stops", r)

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [4] RISK PER TRADE, re-derived under futures "
          f"(funding ON, 1x)\n{'='*108}")
    print("  On spot the 0.95x notional cap silently limited real risk to "
          "0.5-2.9%.\n  On futures risk_per_trade binds directly, so it must be "
          "swept fresh.")
    for risk in (0.005, 0.01, 0.02, 0.03, 0.05):
        c = cfg_for(risk=risk, leverage=1.0)
        r = run(cands, c, funding=True, leverage=1.0)
        line(f"risk {risk:.1%}", r, f"| Calmar {r['calmar']:>6.2f}")

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [5] LONG vs SHORT SYMMETRY (funding ON, 1x)\n{'='*108}")
    r = run(cands, cfg_for(leverage=1.0), funding=True, leverage=1.0)
    rec = pd.DataFrame(r['recs'])
    for d in ('LONG', 'SHORT'):
        g = rec[rec['dir'] == d]
        if not len(g):
            continue
        gp = g.loc[g.pnl > 0, 'pnl'].sum()
        gl = abs(g.loc[g.pnl < 0, 'pnl'].sum())
        rr = g.realized_r.values
        ci = 1.96 * rr.std(ddof=1) / np.sqrt(len(rr))
        print(f"  {d:<6} n={len(g):>5}  PF {gp/max(gl,1e-9):>5.2f}  "
              f"expR {rr.mean():>+.4f} +/-{ci:.4f}  "
              f"pnl ${g.pnl.sum():>+9.2f}  "
              f"{'significant' if abs(rr.mean())>ci else 'NOT significant'}")

    # funding by direction, measured directly
    fl = fs = 0.0
    for c_ in r['recs']:
        pass
    tot_by_dir = {'LONG': 0.0, 'SHORT': 0.0}
    for cd in cands:
        f = pb.funding_cost(cd['symbol'], cd['direction'], 1000.0,
                            cd['entry_ts'], cd['exit_ts'])
        tot_by_dir[cd['direction']] += f
    print(f"\n  funding on a constant $1000 notional, summed over ALL candidates:")
    print(f"    LONG  ${tot_by_dir['LONG']:>+10.2f}   "
          f"SHORT ${tot_by_dir['SHORT']:>+10.2f}   "
          f"NET ${sum(tot_by_dir.values()):>+10.2f}")
    print("    (positive = paid away. A balanced book largely self-hedges.)")

    # ---------------------------------------------------------------
    print(f"\n{'='*108}\n  [6] BOOTSTRAP at the pre-committed default "
          f"(1x, funding ON)\n{'='*108}")
    p0.report_bootstrap(lev_results[1.0], 'futures-1x-funded', n_boot=args.boot)
    return lev_results


if __name__ == '__main__':
    main()
