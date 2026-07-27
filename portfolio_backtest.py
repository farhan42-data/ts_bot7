"""
Unified-balance portfolio backtest.

The per-symbol harness (backtest_v9.py) gives every symbol its own private $500
and its own equity curve, so a 7-symbol panel describes seven separate accounts,
not one achievable account. This module runs ONE balance:

  * positions across all symbols compete for the same capital
  * spot capital is actually consumed: free cash = balance - committed notional
    (run_live.size_position passes TOTAL balance, so with max_trades=8 it can
    commit 8 x 95% = 760% of a spot account — modelled correctly here)
  * a venue minimum notional can make a trade unplaceable when cash is short
  * equity throttles measure drawdown against TOTAL account equity
  * the daily loss stop is portfolio-wide

Entry-model agnostic: it consumes whatever trade set the engine produces, so the
same simulator serves the current market-entry model and a limit-fill model.

Drawdown is realized-only (equity marked at closes, open positions held at entry
price), matching backtest_v9. True drawdown including open excursion is deeper.

Usage:
    python3 portfolio_backtest.py
    python3 portfolio_backtest.py --symbols btcusdt ethusdt --max-concurrent 3
    python3 portfolio_backtest.py --compare
"""
import argparse
import heapq
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

logging.disable(logging.INFO)

from config import StrategyConfig
from strategy.turtle_soup import Direction
import backtest_v9 as bt

DEFAULT_SYMBOLS = ['btcusdt', 'ethusdt', 'bnbusdt', 'solusdt',
                   'xrpusdt', 'adausdt', 'dogeusdt']


_FUNDING_CACHE = {}


def load_funding(symbol):
    """
    Perp funding settlements: (timestamp_ms, rate) sorted ascending.

    Positive rate = longs pay shorts. Returns empty arrays if the file is
    missing, in which case funding is silently zero — callers should check.
    """
    if symbol in _FUNDING_CACHE:
        return _FUNDING_CACHE[symbol]
    path = f'data/{symbol}_funding.csv'
    if not os.path.exists(path):
        _FUNDING_CACHE[symbol] = (np.array([]), np.array([]))
        return _FUNDING_CACHE[symbol]
    d = pd.read_csv(path)
    # Binance stamps some settlements a couple of milliseconds past the hour, so
    # the column mixes "…00:00:00+00:00" and "…00:00:00.002000+00:00".
    ts = (pd.to_datetime(d['timestamp'], utc=True, format='ISO8601')
          .astype('int64') // 10 ** 6).to_numpy()
    _FUNDING_CACHE[symbol] = (ts, d['rate'].to_numpy(float))
    return _FUNDING_CACHE[symbol]


def funding_cost(symbol, direction, notional, entry_ts, exit_ts,
                 partial_ts=None, partial_frac=0.0):
    """
    Funding paid over the life of a position, in quote currency.

    Charged at every 8h settlement strictly inside (entry_ts, exit_ts]. A LONG
    pays notional*rate when the rate is positive; a SHORT receives it. When a
    partial exit has already reduced the position, the remaining settlements
    accrue on the smaller notional — modelling this matters because the runner
    is held longest and would otherwise be over-charged.

    Sign convention: the returned value is a COST (subtract from PnL). It is
    negative when the position earns funding.
    """
    ts, rate = load_funding(symbol)
    if len(ts) == 0 or exit_ts <= entry_ts:
        return 0.0
    lo = np.searchsorted(ts, entry_ts, side='right')
    hi = np.searchsorted(ts, exit_ts, side='right')
    if hi <= lo:
        return 0.0
    sign = 1.0 if direction == 'LONG' else -1.0

    if partial_ts is None or partial_frac <= 0:
        return float(sign * notional * rate[lo:hi].sum())

    mid = np.searchsorted(ts, partial_ts, side='right')
    mid = min(max(mid, lo), hi)
    full_leg = rate[lo:mid].sum() * notional
    rest_leg = rate[mid:hi].sum() * notional * (1.0 - partial_frac)
    return float(sign * (full_leg + rest_leg))


def load_candidates(symbol, cfg, start, end, suffix=''):
    """
    Run the engine for one symbol and return its trades as timeline events.

    suffix='_perp' selects USD-M perpetual klines, which are the correct bars for
    a futures bot: mean basis vs spot is only ~0.02%, but individual wick
    differences reach 1-3% and this strategy triggers on wick touches.
    """
    ltf_df = bt.slice_range(bt.load_bars(
        f'data/{symbol}_15m_2021_2026{suffix}.csv'), start, end)
    htf_df = bt.slice_range(bt.load_bars(
        f'data/{symbol}_4hr_2021_2026{suffix}.csv'), start, end)
    ltf, htf = bt.to_arrays(ltf_df), bt.to_arrays(htf_df)
    trades, _ = bt.run_engine(ltf, htf, cfg)

    ts = ltf['ts']
    out = []
    for t in trades:
        if t.result not in ('TP', 'SL'):
            continue
        entry_stop = t.orig_stop_loss or t.stop_loss
        sl_dist = abs(t.entry_price - entry_stop)
        if sl_dist <= 0:
            continue
        sl_pct = sl_dist / t.entry_price
        if not (cfg.min_sl_distance_pct <= sl_pct <= cfg.max_sl_distance_pct):
            continue
        xb = t.exit_bar if t.exit_bar >= 0 else len(ts) - 1
        pb_ = t.partial_bar if getattr(t, 'partial_bar', -1) >= 0 else -1
        out.append(dict(
            symbol=symbol,
            direction='LONG' if t.direction == Direction.LONG else 'SHORT',
            entry_ts=int(ts[t.entry_bar]), exit_ts=int(ts[min(xb, len(ts) - 1)]),
            partial_ts=int(ts[min(pb_, len(ts) - 1)]) if pb_ >= 0 else -1,
            entry_price=t.entry_price, sl_dist=sl_dist, sl_pct=sl_pct,
            realized_r=t.realized_r, result=t.result,
            partial_frac=t.partial_frac, partial_price=t.partial_exit_price,
            exit_price=t.exit_price,
        ))
    return out


def liquidation_distance_pct(leverage, maint_margin_rate=0.005):
    """
    Approximate distance from entry to liquidation, as a fraction of entry.

    Isolated margin, ignoring fees: initial margin is 1/leverage of notional and
    is exhausted once the adverse move consumes it down to the maintenance
    margin. Binance USD-M maintenance is 0.4-0.5% in the lowest brackets for
    majors; 0.5% is used as the conservative default.
    """
    return max(1.0 / leverage - maint_margin_rate, 1e-9)


def simulate(cands, cfg, start=500.0, max_concurrent=8, min_notional=5.0,
             use_throttles=True, fees=True, per_symbol_cap=None,
             funding=False, leverage=None, gap_slippage=0.0):
    """
    Event-driven single-balance simulation.

    Exits at a given timestamp are processed before entries at that timestamp,
    so capital freed by a close is available to a same-bar entry. That is
    mildly optimistic; the alternative starves entries by one bar.
    """
    cands = sorted(cands, key=lambda c: c['entry_ts'])

    balance = peak = start
    committed = 0.0
    open_heap = []          # (exit_ts, seq, position)
    seq = 0
    eq = [start]
    consec = 0
    day = None
    day_pnl = 0.0
    per_symbol_open = {}

    taken = capped = 0
    rej_capital = rej_minnotional = rej_concurrent = rej_daily = 0
    rej_dirrisk = dir_shrunk = rej_liquidation = 0
    fee_total = 0.0
    funding_total = 0.0
    max_liq_breach = 0.0
    liq_breaches = 0
    recs = []
    # Exposure instrumentation — answers whether correlated concentration
    # actually occurs, rather than assuming it does.
    exposure = []       # (concurrent, committed/equity, same_dir_risk/equity)
    open_positions = {}   # seq -> position, for live exposure accounting

    def close_position(pos):
        nonlocal balance, committed, consec, day_pnl, peak, fee_total, funding_total
        gross = pos['realized_r'] * pos['risk']
        if gap_slippage and pos['realized_r'] <= -0.999:
            # A stop that gaps through fills worse than the stop price. On spot
            # the position simply exits; on futures the loss can exceed 1R and
            # eats margin, so it must be modelled explicitly.
            gross -= gap_slippage * pos['risk']
        fund = 0.0
        if funding:
            fund = funding_cost(
                pos['symbol'], pos['direction'], pos['notional'],
                pos['entry_ts'], pos['exit_ts'],
                pos.get('partial_ts', -1) if pos.get('partial_ts', -1) > 0 else None,
                pos.get('partial_frac', 0.0))
            funding_total += fund
        fee = pos['fee_exit'] if fees else 0.0
        fee += fund
        # Cash flow at close covers the exit leg only — the entry fee already
        # left the account at entry. The REPORTED pnl attributes both legs to
        # the trade, so sum(recorded pnl) == balance - start.
        balance += gross - fee
        pnl = gross - fee - pos.get('fee_entry', 0.0)
        committed -= pos['notional']
        open_positions.pop(pos['seq'], None)
        per_symbol_open[pos['symbol']] = per_symbol_open.get(pos['symbol'], 1) - 1
        day_pnl += pnl
        consec = consec + 1 if pnl < 0 else 0
        peak = max(peak, balance)
        eq.append(balance)
        fee_total += fee
        recs.append(dict(symbol=pos['symbol'], ts=pos['entry_ts'],
                         exit_ts=pos['exit_ts'], dir=pos['direction'],
                         result=pos['result'], realized_r=pos['realized_r'],
                         risk=pos['risk'], notional=pos['notional'],
                         pnl=pnl, bal=balance, sl_pct=pos['sl_pct'],
                         # Recorded so cost components can be attributed. Both
                         # are expressed in R by dividing by risk: funding_r is
                         # what funding cost (or earned, if negative) this trade.
                         funding=fund, funding_r=fund / max(pos['risk'], 1e-12),
                         fee_r=(fee - fund + pos.get('fee_entry', 0.0))
                         / max(pos['risk'], 1e-12)))

    for c in cands:
        now = c['entry_ts']

        # --- settle every exit that happened before this entry ---
        while open_heap and open_heap[0][0] <= now:
            _, _, pos = heapq.heappop(open_heap)
            close_position(pos)

        if balance <= start * 0.1:
            break

        d = pd.Timestamp(now, unit='ms', tz='UTC').date()
        if day != d:
            day, day_pnl = d, 0.0

        if use_throttles and day_pnl <= -cfg.daily_loss_limit * balance:
            rej_daily += 1
            continue

        if len(open_heap) >= max_concurrent:
            rej_concurrent += 1
            continue

        if per_symbol_cap is not None and \
                per_symbol_open.get(c['symbol'], 0) >= per_symbol_cap:
            rej_concurrent += 1
            continue

        mult = 1.0
        if use_throttles:
            if consec >= cfg.loss_streak_n:
                mult *= cfg.loss_streak_mult
            dd = (balance - peak) / peak
            if dd <= -cfg.dd_throttle_2:
                mult *= cfg.dd_mult_2
            elif dd <= -cfg.dd_throttle_1:
                mult *= cfg.dd_mult_1

        risk = balance * cfg.risk_per_trade * mult
        size = risk / c['sl_dist']
        notional = size * c['entry_price']

        # Spot: only uncommitted cash can be deployed.
        free = balance - committed
        lev = leverage if leverage is not None else cfg.max_leverage
        if cfg.execution_mode == 'futures':
            # Aggregate initial margin across concurrent positions must fit the
            # account: sum(notional)/leverage <= equity, i.e. sum(notional) <=
            # equity*leverage. `committed` already carries the open notional.
            room = balance * lev - committed
        else:
            room = min(free, balance * cfg.max_notional_frac)

        # The entry cost is paid in cash too, so a position that consumes exactly
        # the free balance leaves nothing to pay it with. Reserve it — at the rate
        # actually charged (taker + half-spread for a market entry), not the maker
        # rate, or the reservation is short and committed can exceed equity.
        _entry_rate = (cfg.taker_fee if getattr(cfg, 'entry_is_taker', False)
                       and not getattr(cfg, 'backtest_limit_fills', False)
                       else cfg.maker_fee)
        room = room / (1.0 + _entry_rate + getattr(cfg, 'spread_half_pct', 0.0))

        if room <= 0:
            rej_capital += 1
            continue
        if notional > room:
            size = room / c['entry_price']
            notional = room
            risk = size * c['sl_dist']
            capped += 1

        # --- correlation control: cap aggregate SAME-DIRECTION risk ---
        # Correlated positions stop together, so N same-direction trades are one
        # event of size sum(risk). Shrink into the remaining room, or skip.
        dir_cap = getattr(cfg, 'max_directional_risk_frac', 0.0)
        if dir_cap and dir_cap > 0:
            open_dir_risk = sum(p['risk'] for p in open_positions.values()
                                if p['direction'] == c['direction'])
            room_risk = dir_cap * balance - open_dir_risk
            if room_risk <= 0:
                rej_dirrisk += 1
                continue
            if risk > room_risk:
                scale = room_risk / risk
                risk *= scale
                size *= scale
                notional *= scale
                dir_shrunk += 1

        if notional < min_notional:
            rej_minnotional += 1
            continue

        # Liquidation must sit BEYOND the stop, or the exchange closes the
        # position before the strategy does. Checked per position at the
        # effective leverage of THIS position (notional / margin committed).
        if cfg.execution_mode == 'futures':
            liq_pct = liquidation_distance_pct(lev)
            if c['sl_pct'] >= liq_pct:
                liq_breaches += 1
                max_liq_breach = max(max_liq_breach, c['sl_pct'] / liq_pct)
                rej_liquidation += 1
                continue

        # A3: market entry pays TAKER, and crossing the spread costs a
        # half-spread on each leg.
        entry_rate = (cfg.taker_fee if getattr(cfg, 'entry_is_taker', False)
                      and not getattr(cfg, 'backtest_limit_fills', False)
                      else cfg.maker_fee)
        half_sp = getattr(cfg, 'spread_half_pct', 0.0)
        fee_entry = notional * (entry_rate + half_sp) if fees else 0.0
        exit_notional = ((c['partial_frac'] * size * c['partial_price'])
                         if c['partial_frac'] else 0.0) \
            + (1 - c['partial_frac']) * size * c['exit_price']
        fee_exit = exit_notional * (cfg.taker_fee + half_sp) if fees else 0.0

        balance -= fee_entry
        fee_total += fee_entry
        committed += notional
        per_symbol_open[c['symbol']] = per_symbol_open.get(c['symbol'], 0) + 1
        taken += 1
        seq += 1
        pos = dict(**c, risk=risk, notional=notional, size=size,
                   fee_exit=fee_exit, fee_entry=fee_entry, seq=seq)
        open_positions[seq] = pos
        heapq.heappush(open_heap, (c['exit_ts'], seq, pos))

        # Snapshot aggregate exposure at the moment of maximum commitment.
        long_risk = sum(p['risk'] for p in open_positions.values()
                        if p['direction'] == 'LONG')
        short_risk = sum(p['risk'] for p in open_positions.values()
                         if p['direction'] == 'SHORT')
        exposure.append((len(open_positions), committed / max(balance, 1e-9),
                         max(long_risk, short_risk) / max(balance, 1e-9),
                         (long_risk + short_risk) / max(balance, 1e-9)))

    # settle the tail
    while open_heap:
        _, _, pos = heapq.heappop(open_heap)
        close_position(pos)

    e = np.array(eq)
    pk = np.maximum.accumulate(e)
    mdd = ((e - pk) / pk).min() * 100 if len(e) > 1 else 0.0
    wins = sum(1 for r in recs if r['pnl'] > 0)
    gp = sum(r['pnl'] for r in recs if r['pnl'] > 0)
    gl = abs(sum(r['pnl'] for r in recs if r['pnl'] < 0))
    ret = (balance / start - 1) * 100

    ex = np.array(exposure) if exposure else np.zeros((1, 4))
    return dict(exposure=dict(
                    conc_max=int(ex[:, 0].max()), conc_mean=float(ex[:, 0].mean()),
                    notional_max=float(ex[:, 1].max()),
                    notional_p95=float(np.percentile(ex[:, 1], 95)),
                    dirrisk_max=float(ex[:, 2].max()),
                    dirrisk_p95=float(np.percentile(ex[:, 2], 95)),
                    totrisk_max=float(ex[:, 3].max())),
                final=balance, ret=ret, mdd=mdd, n=taken, capped=capped,
                wins=wins, wr_pnl=wins / taken * 100 if taken else 0,
                pf=gp / gl if gl > 0 else float('inf'),
                calmar=ret / max(abs(mdd), 1), fees=fee_total, recs=recs,
                rej_capital=rej_capital, rej_minnotional=rej_minnotional,
                rej_concurrent=rej_concurrent, rej_daily=rej_daily,
                rej_dirrisk=rej_dirrisk, dir_shrunk=dir_shrunk,
                rej_liquidation=rej_liquidation, funding=funding_total,
                liq_breaches=liq_breaches, max_liq_breach=max_liq_breach,
                candidates=len(cands))


def report(label, r):
    print(f"  {label:<34} ${r['final']:>8.0f} {r['ret']:>+9.1f}% "
          f"DD {r['mdd']:>6.1f}%  n={r['n']:>5d}/{r['candidates']:<5d} "
          f"W$ {r['wr_pnl']:>5.1f}%  PF {r['pf']:>5.2f}  Calmar {r['calmar']:>7.2f}")


def per_year(r):
    if not r['recs']:
        return []
    df = pd.DataFrame(r['recs'])
    df['year'] = pd.to_datetime(df['ts'], unit='ms', utc=True).dt.year
    rows = []
    for y, g in df.groupby('year'):
        gp = g.loc[g.pnl > 0, 'pnl'].sum()
        gl = abs(g.loc[g.pnl < 0, 'pnl'].sum())
        rows.append(dict(year=int(y), n=len(g),
                         wr=(g.pnl > 0).mean() * 100,
                         pf=(gp / gl) if gl > 0 else float('inf'),
                         pnl=g.pnl.sum(), equity=g.bal.iloc[-1]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbols', nargs='+', default=DEFAULT_SYMBOLS)
    ap.add_argument('--start', default='2021-01-01')
    ap.add_argument('--end', default='2026-01-31')
    ap.add_argument('--balance', type=float, default=500.0)
    ap.add_argument('--max-concurrent', type=int, default=8)
    ap.add_argument('--min-notional', type=float, default=5.0)
    ap.add_argument('--per-symbol-cap', type=int, default=None)
    ap.add_argument('--no-throttles', action='store_true')
    ap.add_argument('--compare', action='store_true',
                    help='also show the sum of independent per-symbol accounts')
    ap.add_argument('--dump', default=None)
    args = ap.parse_args()

    cfg = StrategyConfig()
    cfg.initial_balance = args.balance

    print(f"\nEngine: {len(args.symbols)} symbols, {args.start} -> {args.end}")
    print(f"  partial={cfg.partial_exit_r}R frac={cfg.partial_exit_frac} "
          f"BE={cfg.breakeven_after_partial} | mode={cfg.execution_mode} "
          f"risk={cfg.risk_per_trade:.1%} | RL={'on' if cfg.rl_enabled else 'off'}")

    all_c = []
    per_symbol_results = {}
    for s in args.symbols:
        c = load_candidates(s, cfg, args.start, args.end)
        all_c.extend(c)
        print(f"  {s:<10} {len(c):>5} candidate trades")
        if args.compare:
            per_symbol_results[s] = simulate(
                c, cfg, start=args.balance, max_concurrent=3,
                min_notional=args.min_notional,
                use_throttles=not args.no_throttles)

    print(f"\n  total candidates: {len(all_c)}")

    if args.compare:
        print(f"\n{'='*118}")
        print("  INDEPENDENT ACCOUNTS — each symbol gets its own $%.0f "
              "(what the earlier panel measured)" % args.balance)
        print(f"{'='*118}")
        tot_final = 0.0
        for s, r in per_symbol_results.items():
            report(s, r)
            tot_final += r['final']
        n_acc = len(per_symbol_results)
        print(f"\n  {n_acc} accounts, ${args.balance*n_acc:.0f} deployed -> "
              f"${tot_final:.0f}  ({(tot_final/(args.balance*n_acc)-1)*100:+.1f}%)")

    print(f"\n{'='*118}")
    print(f"  UNIFIED BALANCE — one ${args.balance:.0f} account, "
          f"max {args.max_concurrent} concurrent, min notional ${args.min_notional:.0f}")
    print(f"{'='*118}")

    r = simulate(all_c, cfg, start=args.balance,
                 max_concurrent=args.max_concurrent,
                 min_notional=args.min_notional,
                 per_symbol_cap=args.per_symbol_cap,
                 use_throttles=not args.no_throttles)
    report('portfolio', r)
    print(f"    rejected: capital {r['rej_capital']}  min-notional "
          f"{r['rej_minnotional']}  concurrent {r['rej_concurrent']}  "
          f"daily-stop {r['rej_daily']}  dir-risk {r['rej_dirrisk']}  "
          f"liq-unsafe {r.get('rej_liquidation', 0)}  "
          f"| notional-capped {r['capped']}  dir-shrunk {r['dir_shrunk']}  "
          f"fees ${r['fees']:.2f}")
    took = r['n'] / r['candidates'] * 100 if r['candidates'] else 0
    print(f"    took {r['n']}/{r['candidates']} candidates ({took:.1f}%)")
    x = r['exposure']
    print(f"    exposure: concurrent max {x['conc_max']} mean {x['conc_mean']:.2f} | "
          f"committed/equity max {x['notional_max']:.2f} p95 {x['notional_p95']:.2f}")
    print(f"    aggregate risk if all same-direction positions stop together: "
          f"max {x['dirrisk_max']*100:.2f}% of equity "
          f"(p95 {x['dirrisk_p95']*100:.2f}%), both directions max "
          f"{x['totrisk_max']*100:.2f}%")

    print()
    rows = per_year(r)
    print(f"  {'Year':6} {'n':>5} {'W$':>7} {'PF':>7} {'PnL':>10} {'Equity':>10}")
    for x in rows:
        pf = '  inf' if x['pf'] == float('inf') else f"{x['pf']:6.2f}"
        print(f"  {x['year']:<6} {x['n']:5d} {x['wr']:6.1f}% {pf:>7s} "
              f"{x['pnl']:+10.2f} {x['equity']:10.2f}")

    if args.dump:
        pd.DataFrame(r['recs']).to_csv(args.dump, index=False)
        print(f"\n  wrote {len(r['recs'])} records -> {args.dump}")
    return r


if __name__ == '__main__':
    main()
