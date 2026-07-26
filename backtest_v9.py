"""
V9 backtest harness — real bars, real fills, real fees.

The engine enters at the breaker zone price (limit semantics), simulates SL/TP
bar-by-bar, and returns a trade list. This script layers the V9 execution model
on top: notional-capped sizing, maker/taker fees on notional, equity throttles,
and sequential compounding.
"""
import sys, logging, numpy as np, pandas as pd
sys.path.insert(0, '.')
logging.disable(logging.INFO)

from config import StrategyConfig
from strategy.turtle_soup import TurtleSoupEngine, Direction


def load_bars(path):
    df = pd.read_excel(path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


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
        sl_dist = abs(t.entry_price - t.stop_loss)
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

        r_mult = t.risk_reward if t.result == 'TP' else -1.0
        gross = r_mult * risk
        fee = 0.0
        if fees:
            fee = (size * t.entry_price) * cfg.maker_fee + \
                  (size * t.exit_price) * cfg.taker_fee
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
                         pnl=pnl, bal=bal))

    e = np.array(eq)
    pk = np.maximum.accumulate(e)
    mdd = ((e - pk) / pk).min() * 100 if len(e) > 1 else 0.0
    wins = sum(1 for r in recs if r['result'] == 'TP')
    gp = sum(r['pnl'] for r in recs if r['pnl'] > 0)
    gl = abs(sum(r['pnl'] for r in recs if r['pnl'] < 0))

    return dict(final=bal, ret=(bal / start - 1) * 100, mdd=mdd, n=taken,
                capped=capped, skipped=skipped, wins=wins,
                wr=wins / taken * 100 if taken else 0,
                pf=gp / gl if gl > 0 else float('inf'),
                fees=fee_total, recs=recs,
                calmar=((bal / start - 1) * 100) / max(abs(mdd), 1))


def report(name, r):
    print(f"  {name:34s} ${r['final']:8.0f} ({r['ret']:+7.1f}%)  "
          f"DD {r['mdd']:6.1f}%  n={r['n']:4d}  WR {r['wr']:4.1f}%  "
          f"PF {r['pf']:5.2f}  Calmar {r['calmar']:6.2f}")
