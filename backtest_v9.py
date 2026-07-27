"""
V9 backtest harness — real bars, real fills, real fees.

The engine enters at the breaker zone price (limit semantics), simulates SL/TP
bar-by-bar, and returns a trade list. This script layers the V9 execution model
on top: notional-capped sizing, maker/taker fees on notional, equity throttles,
and sequential compounding.
"""
import sys, os, argparse, logging, numpy as np, pandas as pd
sys.path.insert(0, '.')
logging.disable(logging.INFO)

from config import StrategyConfig
from strategy.turtle_soup import TurtleSoupEngine, Direction


def load_bars(path):
    """Accepts .csv (fetch_data.py output) or .xlsx (the original hand-built series)."""
    if path.lower().endswith(('.xlsx', '.xls')):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def slice_range(df, start=None, end=None):
    if start:
        df = df[df['timestamp'] >= pd.Timestamp(start, tz='UTC')]
    if end:
        df = df[df['timestamp'] <= pd.Timestamp(end, tz='UTC') + pd.Timedelta(days=1)]
    return df.reset_index(drop=True)


def resample(df, rule):
    d = df.set_index('timestamp')
    o = d.resample(rule).agg({'open': 'first', 'high': 'max', 'low': 'min',
                              'close': 'last', 'volume': 'sum'}).dropna()
    return o.reset_index()


def to_arrays(df):
    return dict(
        open=df['open'].to_numpy(float), high=df['high'].to_numpy(float),
        low=df['low'].to_numpy(float), close=df['close'].to_numpy(float),
        volume=df['volume'].to_numpy(float),
        ts=(df['timestamp'].astype('int64') // 10**6).to_numpy(),
    )


def run_engine(ltf, htf, cfg):
    eng = TurtleSoupEngine(cfg, rl_scorer=None)
    trades, metrics = eng.run(
        ltf['open'], ltf['high'], ltf['low'], ltf['close'], ltf['ts'],
        htf['open'], htf['high'], htf['low'], htf['close'], htf['ts'],
        ltf['volume'])
    return trades, metrics


def execute(trades, ltf_ts, cfg, start=500.0, use_throttles=True, fees=True):
    """Apply V9 sizing / fees / throttles sequentially over closed trades."""
    closed = [t for t in trades if t.result in ('TP', 'SL')]
    closed.sort(key=lambda t: t.entry_bar)

    bal = peak = start
    eq = [start]
    consec = 0
    day = None
    day_pnl = 0.0
    taken = capped = skipped = 0
    fee_total = 0.0
    recs = []

    for t in closed:
        # Size from the stop that existed AT ENTRY. t.stop_loss is mutated when a
        # breakeven move happens, which would otherwise read as a zero-width stop
        # and drop the trade entirely.
        entry_stop = getattr(t, 'orig_stop_loss', 0.0) or t.stop_loss
        sl_dist = abs(t.entry_price - entry_stop)
        if sl_dist <= 0:
            continue
        sl_pct = sl_dist / t.entry_price
        if not (cfg.min_sl_distance_pct <= sl_pct <= cfg.max_sl_distance_pct):
            continue
        if bal <= start * 0.1:
            break

        d = pd.Timestamp(ltf_ts[t.entry_bar], unit='ms', tz='UTC').date()
        if day != d:
            day, day_pnl = d, 0.0
        if use_throttles and day_pnl <= -cfg.daily_loss_limit * bal:
            skipped += 1
            continue

        mult = 1.0
        if use_throttles:
            if consec >= cfg.loss_streak_n:
                mult *= cfg.loss_streak_mult
            dd = (bal - peak) / peak
            if dd <= -cfg.dd_throttle_2:
                mult *= cfg.dd_mult_2
            elif dd <= -cfg.dd_throttle_1:
                mult *= cfg.dd_mult_1

        risk = bal * cfg.risk_per_trade * mult
        size = risk / sl_dist
        max_notional = bal * (cfg.max_leverage if cfg.execution_mode == 'futures'
                              else cfg.max_notional_frac)
        if size * t.entry_price > max_notional:
            size = max_notional / t.entry_price
            risk = size * sl_dist
            capped += 1

        # realized_r accounts for the partial slice, the breakeven stop and exit
        # slippage. Falls back to the binary R for engines predating the field.
        r_mult = t.realized_r if getattr(t, 'realized_r', 0.0) else (
            t.risk_reward if t.result == 'TP' else -1.0)
        gross = r_mult * risk
        fee = 0.0
        if fees:
            # Exit notional is split across the partial and the remainder when a
            # partial filled, so each leg is charged taker on its own fill price.
            f = getattr(t, 'partial_frac', 0.0) or 0.0
            exit_notional = ((f * size * t.partial_exit_price) if f else 0.0) \
                + (1.0 - f) * size * t.exit_price
            # A3: market entry pays TAKER; each leg crosses a half-spread.
            entry_rate = (cfg.taker_fee
                          if getattr(cfg, 'entry_is_taker', False)
                          and not getattr(cfg, 'backtest_limit_fills', False)
                          else cfg.maker_fee)
            half_sp = getattr(cfg, 'spread_half_pct', 0.0)
            fee = (size * t.entry_price) * (entry_rate + half_sp) \
                + exit_notional * (cfg.taker_fee + half_sp)
        pnl = gross - fee
        fee_total += fee

        bal += pnl
        day_pnl += pnl
        eq.append(bal)
        peak = max(peak, bal)
        consec = consec + 1 if pnl < 0 else 0
        taken += 1
        recs.append(dict(bar=t.entry_bar, ts=ltf_ts[t.entry_bar],
                         dir='LONG' if t.direction == Direction.LONG else 'SHORT',
                         result=t.result, rr=t.risk_reward, sl_pct=sl_pct,
                         pnl=pnl, bal=bal,
                         mfe_r=t.mfe_r, mae_r=t.mae_r, bars_to_mfe=t.bars_to_mfe,
                         bars_held=t.bars_held, htf_bias=t.htf_bias,
                         target_type=t.target_type, risk=risk,
                         notional=size * t.entry_price, entry=t.entry_price))

    e = np.array(eq)
    pk = np.maximum.accumulate(e)
    mdd = ((e - pk) / pk).min() * 100 if len(e) > 1 else 0.0
    wins = sum(1 for r in recs if r['result'] == 'TP')
    gp = sum(r['pnl'] for r in recs if r['pnl'] > 0)
    gl = abs(sum(r['pnl'] for r in recs if r['pnl'] < 0))

    # wr is the TP-hit rate. With partial exits a breakeven stop closes as 'SL'
    # while netting positive, so wr_pnl (share of trades that made money) is the
    # meaningful figure once partials are enabled.
    profitable = sum(1 for r in recs if r['pnl'] > 0)
    return dict(final=bal, ret=(bal / start - 1) * 100, mdd=mdd, n=taken,
                capped=capped, skipped=skipped, wins=wins,
                wr_pnl=profitable / taken * 100 if taken else 0,
                wr=wins / taken * 100 if taken else 0,
                pf=gp / gl if gl > 0 else float('inf'),
                fees=fee_total, recs=recs,
                calmar=((bal / start - 1) * 100) / max(abs(mdd), 1))


def report(name, r):
    print(f"  {name:34s} ${r['final']:8.0f} ({r['ret']:+7.1f}%)  "
          f"DD {r['mdd']:6.1f}%  n={r['n']:4d}  WR {r['wr']:4.1f}%  "
          f"PF {r['pf']:5.2f}  Calmar {r['calmar']:6.2f}")


def per_year(r, start=500.0):
    """Year-by-year breakdown derived from the sequential equity path."""
    if not r['recs']:
        return []
    df = pd.DataFrame(r['recs'])
    df['year'] = pd.to_datetime(df['ts'], unit='ms', utc=True).dt.year
    out = []
    for y, g in df.groupby('year'):
        gp = g.loc[g.pnl > 0, 'pnl'].sum()
        gl = abs(g.loc[g.pnl < 0, 'pnl'].sum())
        wins = int((g.result == 'TP').sum())
        out.append(dict(year=int(y), n=len(g), wr=wins / len(g) * 100,
                        pf=(gp / gl) if gl > 0 else float('inf'),
                        pnl=g.pnl.sum(), equity=g.bal.iloc[-1]))
    return out


def print_year_table(rows):
    print(f"  {'Year':6s} {'n':>5s} {'WR':>7s} {'PF':>7s} {'PnL':>10s} {'Equity':>10s}")
    for r in rows:
        pf = '  inf' if r['pf'] == float('inf') else f"{r['pf']:6.2f}"
        print(f"  {r['year']:<6d} {r['n']:5d} {r['wr']:6.1f}% {pf:>7s} "
              f"{r['pnl']:+10.2f} {r['equity']:10.2f}")


def main():
    ap = argparse.ArgumentParser(description='V9 backtest harness')
    ap.add_argument('--ltf', default='data/btcusdt_15m_2021_2026.csv')
    ap.add_argument('--htf', default='data/btcusdt_4hr_2021_2026.csv',
                    help="native HTF file; use --resample to derive from LTF instead")
    ap.add_argument('--resample', default=None,
                    help="derive HTF from LTF with this pandas rule (e.g. 4h) instead of --htf")
    ap.add_argument('--start', default='2021-01-01')
    ap.add_argument('--end', default='2026-01-31')
    ap.add_argument('--balance', type=float, default=500.0)
    ap.add_argument('--risk', type=float, default=None, help='override risk_per_trade')
    ap.add_argument('--mode', default=None, choices=['spot', 'futures'])
    ap.add_argument('--partial-r', type=float, default=None,
                    help='take partial profit at +N R (0 or omitted = disabled)')
    ap.add_argument('--partial-frac', type=float, default=None,
                    help='fraction of position closed at the partial level')
    ap.add_argument('--no-breakeven', action='store_true',
                    help='keep the original stop after a partial instead of moving to BE')
    ap.add_argument('--longs-only', action='store_true')
    ap.add_argument('--limit-fills', action='store_true',
                    help='simulate resting limit orders (fill on touch, TTL expiry)')
    ap.add_argument('--leaky-pivots', action='store_true',
                    help='restore the pre-V9.1 look-ahead pivot publishing (A/B only)')
    ap.add_argument('--no-throttles', action='store_true')
    ap.add_argument('--no-fees', action='store_true')
    ap.add_argument('--label', default=None)
    ap.add_argument('--dump', default=None,
                    help='write the per-trade record to this CSV for analysis')
    args = ap.parse_args()

    cfg = StrategyConfig()
    if args.leaky_pivots:
        cfg.causal_pivots = False
    if args.risk is not None:
        cfg.risk_per_trade = args.risk
    if args.mode:
        cfg.execution_mode = args.mode
    if args.partial_r is not None:
        cfg.partial_exit_r = args.partial_r
    if args.partial_frac is not None:
        cfg.partial_exit_frac = args.partial_frac
    if args.no_breakeven:
        cfg.breakeven_after_partial = False
    if args.limit_fills:
        cfg.backtest_limit_fills = True
    cfg.initial_balance = args.balance

    ltf_df = slice_range(load_bars(args.ltf), args.start, args.end)
    if args.resample:
        htf_df = resample(ltf_df, args.resample)
        htf_src = f'resampled {args.resample} from LTF'
    else:
        htf_df = slice_range(load_bars(args.htf), args.start, args.end)
        htf_src = os.path.basename(args.htf)

    print(f"\nLTF {os.path.basename(args.ltf)}: {len(ltf_df):,} bars  "
          f"{ltf_df.timestamp.min()} -> {ltf_df.timestamp.max()}")
    print(f"HTF {htf_src}: {len(htf_df):,} bars")
    print(f"cfg: risk={cfg.risk_per_trade:.1%} mode={cfg.execution_mode} "
          f"SL band {cfg.min_sl_distance_pct:.2%}-{cfg.max_sl_distance_pct:.2%} "
          f"fees {cfg.maker_fee}/{cfg.taker_fee} "
          f"pivots={'CAUSAL' if cfg.causal_pivots else 'LEAKY(look-ahead)'}")
    if cfg.partial_exit_r > 0:
        print(f"     partial: {cfg.partial_exit_frac:.0%} out at +{cfg.partial_exit_r}R, "
              f"breakeven after={cfg.breakeven_after_partial}")
    if args.longs_only:
        print("     LONGS ONLY")
    if cfg.backtest_limit_fills:
        print(f"     LIMIT fills: offset {cfg.limit_offset_ticks:.4%} "
              f"TTL {cfg.limit_order_ttl_bars} bars")

    ltf, htf = to_arrays(ltf_df), to_arrays(htf_df)
    trades, metrics = run_engine(ltf, htf, cfg)
    if args.longs_only:
        trades = [t for t in trades if t.direction == Direction.LONG]
    closed = [t for t in trades if t.result in ('TP', 'SL')]
    print(f"\nengine: {len(trades)} trades emitted, {len(closed)} closed TP/SL")
    if cfg.backtest_limit_fills:
        pl, fl, ex = (metrics.entry_limit_placed, metrics.entry_limit_filled,
                      metrics.entry_limit_expired)
        print(f"  limit orders: {pl} placed, {fl} filled, {ex} expired "
              f"({fl/max(pl,1)*100:.1f}% fill rate)")

    r = execute(trades, ltf['ts'], cfg, start=args.balance,
                use_throttles=not args.no_throttles, fees=not args.no_fees)
    label = args.label or ('throttles ON' if not args.no_throttles else 'throttles OFF')
    print()
    report(label, r)
    print(f"  fees paid ${r['fees']:.2f} | notional-capped {r['capped']} | "
          f"daily-stop skipped {r['skipped']}")
    print()
    print_year_table(per_year(r, args.balance))
    if args.dump:
        pd.DataFrame(r['recs']).to_csv(args.dump, index=False)
        print(f"\nwrote {len(r['recs'])} trade records -> {args.dump}")
    return r


if __name__ == '__main__':
    main()
