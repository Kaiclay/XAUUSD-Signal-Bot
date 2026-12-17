"""H1 Donchian breakout in the H4 trend direction - SIGNAL ONLY (never places trades).

Exact live copy of the backtested winner  DON|tf=h1|trend=h4|sl=1.0|exit=('trail', 2.5)
from src/research/xauusd_strategies.py:
  * H1 bars built from M1 (UTC-aligned hours). Signal when an H1 CLOSE breaks the highest high
    (buy) / lowest low (sell) of the PRIOR 20 H1 bars, and it is the first such close (one signal per break).
  * Session: the H1 close is between 07:00 and 20:00 Europe/London (UK time; = UTC in winter, UTC+1 in summer).
  * H4 trend = sign(EMA20 - EMA50) of the last CLOSED H4 bar (EMA adjust=False); must match direction.
  * Entry: market at the open of the first M1 bar at/after the H1 close (within 10 min). BUY pays the spread.
  * Initial SL = entry -/+ 1.0 x H1 ATR(14) (simple mean of true range of the last closed H1 bar).
  * Trailing stop: after the entry minute, on every M1 close: new = close -/+ 2.5 x entry ATR,
    moved only if it tightens and the trade is in profit (measured on the close).
  * Stops checked on every M1 bar (BUY on bid, SELL on ask); gap through stop fills at the open.
  * 24 h max hold (exit at that M1 close). One position at a time. Backtest daily rules: no new trade on a
    Prague day already at -2% / +2% realised or with 3 trades.
  * ADDED for live use (not in the backtest): Friday pre-close exit at/before 20:45 UTC.
Prices: M1 BID OHLC indexed by UTC bar-open time, plus spread_usd.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

LON = ZoneInfo("Europe/London")
PRG = ZoneInfo("Europe/Prague")
PIP = 0.10
CONTRACT = 100.0          # 1 lot XAUUSD = 100 oz
NS_MIN = 60_000_000_000

DEFAULTS = dict(donchian_n=20, atr_period=14, sl_atr_mult=1.0, trail_atr_mult=2.5, max_hold_hours=24,
                session_london=["07:00", "20:00"], friday_exit_utc="20:45", trail_alert_min_move_usd=1.0,
                daily_loss_cap_pct=2.0, daily_profit_stop_pct=2.0, max_trades_per_day=3,
                ftmo_daily_loss_pct=5.0, ftmo_max_loss_pct=10.0, ftmo_buffer_pct=0.5, funded_news_block_min=2)


@dataclass
class PaperAccount:
    balance: float = 100_000.0
    initial: float = 100_000.0
    day_start_balance: float = 100_000.0
    realised_today_pct: float = 0.0
    trades_today: int = 0
    day: object = None


def lot_size(balance: float, risk_pct: float, sl_usd: float, step: float = 0.01) -> float:
    """Lots = risk $ / (stop distance $ x 100 oz), floored to 0.01."""
    if sl_usd <= 0:
        return 0.0
    lots = balance * risk_pct / 100.0 / (sl_usd * CONTRACT)
    return math.floor(lots / step + 1e-9) * step


def resample(m1: pd.DataFrame, rule: str, minutes: int, atr_period: int = 14) -> pd.DataFrame:
    """Same as research tf(): UTC-aligned bars, ATR = rolling mean of true range, EMAs adjust=False."""
    b = m1[["open", "high", "low", "close"]].resample(rule).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    tr = pd.concat([b.high - b.low, (b.high - b.close.shift()).abs(), (b.low - b.close.shift()).abs()], axis=1).max(axis=1)
    b["atr"] = tr.rolling(atr_period).mean()
    b["ema20"] = b.close.ewm(span=20, adjust=False).mean()
    b["ema50"] = b.close.ewm(span=50, adjust=False).mean()
    b["known"] = (b.index + pd.Timedelta(minutes=minutes)).as_unit("ns").asi8
    return b


def _hm(s: str) -> int:
    h, m = s.split(":"); return int(h) * 60 + int(m)


def prepare(m1: pd.DataFrame, cfg: dict | None = None):
    c = {**DEFAULTS, **(cfg or {})}
    m1 = m1.sort_index()
    return m1, resample(m1, "1h", 60, c["atr_period"]), resample(m1, "4h", 240, c["atr_period"])


def signals(m1: pd.DataFrame, cfg: dict | None = None) -> list[dict]:
    """All entry candidates (before one-position / daily filters), like research donchian()."""
    c = {**DEFAULTS, **(cfg or {})}
    m1, h1, h4 = prepare(m1, c)
    n = int(c["donchian_n"])
    hh = h1.high.rolling(n).max().shift(1).to_numpy(); ll = h1.low.rolling(n).min().shift(1).to_numpy()
    cl = h1.close.to_numpy(); kn = h1.known.to_numpy(); atr = h1.atr.to_numpy()
    lon = pd.DatetimeIndex(pd.to_datetime(kn, utc=True)).tz_convert(LON)
    lm = (lon.hour * 60 + lon.minute).to_numpy()
    up = (cl > hh) & ~(np.roll(cl, 1) > np.roll(hh, 1)); dn = (cl < ll) & ~(np.roll(cl, 1) < np.roll(ll, 1))
    up[0] = dn[0] = False
    s0, s1 = _hm(c["session_london"][0]), _hm(c["session_london"][1])
    ins = (lm >= s0) & (lm < s1)
    t = m1.index.as_unit("ns").asi8; N = len(t)
    spr = np.nan_to_num(m1["spread_usd"].to_numpy(float), nan=0.30) if "spread_usd" in m1 else np.full(N, 0.30)
    h4k = h4.known.to_numpy(); h4tr = np.sign((h4.ema20 - h4.ema50).to_numpy())
    out = []
    for j in np.flatnonzero((up | dn) & ins):
        i = int(np.searchsorted(t, kn[j]))
        if i >= N - 1 or t[i] - kn[j] > 10 * NS_MIN:
            continue
        sgn = 1 if up[j] else -1
        k4 = int(np.searchsorted(h4k, t[i], side="right")) - 1
        tr4 = h4tr[k4] if k4 >= 0 else 0
        if tr4 != sgn:
            continue
        A = atr[j]
        if not np.isfinite(A) or A <= 0:
            continue
        px = float(m1.open.iat[i] + (spr[i] if sgn == 1 else 0.0))
        out.append(dict(i=i, j=int(j), sgn=sgn, direction="BUY" if sgn == 1 else "SELL", fill=px, atr=float(A),
                        time=m1.index[i], h1_close_time=pd.Timestamp(kn[j], tz="UTC"),
                        level=float(hh[j] if sgn == 1 else ll[j]), h4_trend=int(tr4)))
    return out


def friday_exit_time(ts: pd.Timestamp, hhmm: str) -> pd.Timestamp | None:
    if ts.weekday() != 4:
        return None
    h, m = map(int, hhmm.split(":"))
    return ts.normalize() + pd.Timedelta(hours=h, minutes=m)


def run(m1: pd.DataFrame, cfg: dict | None = None, start=None, end=None, risk_pct: float = 1.5,
        balance: float = 100_000.0, friday_guard: bool = True, news_block=None, mode: str = "challenge"):
    """Event-driven paper simulation. Returns (events, open_trade_or_None, account).
    events: dicts with kind in signal | trail | exit | blocked. Open trade at the end is returned as state."""
    c = {**DEFAULTS, **(cfg or {})}
    m1 = m1.sort_index()
    cands = signals(m1, c)
    t = m1.index; N = len(m1)
    spr = np.nan_to_num(m1["spread_usd"].to_numpy(float), nan=0.30) if "spread_usd" in m1 else np.full(N, 0.30)
    o, h, l, cl = (m1[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    prday = np.array(t.tz_convert(PRG).date)
    acct = PaperAccount(balance, balance, balance)
    events, busy = [], -1
    start = pd.Timestamp(start) if start is not None else None
    end = pd.Timestamp(end) if end is not None else None
    trail_mult, sl_mult = float(c["trail_atr_mult"]), float(c["sl_atr_mult"])
    min_move = float(c["trail_alert_min_move_usd"])
    open_trade = None

    def roll(day):
        if acct.day != day:
            acct.day = day; acct.day_start_balance = acct.balance
            acct.realised_today_pct = 0.0; acct.trades_today = 0

    for s in cands:
        i, sgn, fill, A = s["i"], s["sgn"], s["fill"], s["atr"]
        if i <= busy:
            continue
        ts = t[i]
        if start is not None and ts < start:
            continue
        if end is not None and ts >= end:
            continue
        roll(prday[i])
        R = sl_mult * A
        base = dict(direction=s["direction"], time=ts, entry=fill, atr=A, level=s["level"], h4_trend=s["h4_trend"])
        why = []
        if acct.realised_today_pct <= -c["daily_loss_cap_pct"] or acct.realised_today_pct >= c["daily_profit_stop_pct"]:
            why.append(f"daily {acct.realised_today_pct:+.2f}% reached the -{c['daily_loss_cap_pct']:g}%/+{c['daily_profit_stop_pct']:g}% day limit")
        if acct.trades_today >= c["max_trades_per_day"]:
            why.append(f"already {acct.trades_today} trades today")
        if friday_guard and ts.weekday() == 4 and ts >= friday_exit_time(ts, c["friday_exit_utc"]):
            why.append("Friday pre-close")
        if ts.weekday() >= 5:
            why.append("weekend")
        lots = lot_size(acct.balance, risk_pct, R)
        risk_usd = lots * R * CONTRACT
        if (acct.balance - acct.day_start_balance - risk_usd) < -(c["ftmo_daily_loss_pct"] - c["ftmo_buffer_pct"]) / 100 * acct.initial:
            why.append("FTMO daily loss limit would be at risk")
        if (acct.balance - risk_usd) < acct.initial * (1 - (c["ftmo_max_loss_pct"] - c["ftmo_buffer_pct"]) / 100):
            why.append("FTMO max loss limit would be at risk")
        if lots <= 0:
            why.append("lot size rounds to zero")
        if news_block is not None:
            nb = news_block(ts)
            if nb:
                why.append(f"funded news block: {nb}")
        if why:
            events.append(dict(kind="blocked", reasons=why, **base))
            continue
        sl0 = fill - sgn * R
        tr = dict(direction=s["direction"], sgn=sgn, entry=fill, entry_time=ts, atr=A, R=R, sl=sl0, initial_sl=sl0,
                  best=fill, lots=lots, risk_usd=risk_usd, risk_pct=risk_pct, balance_at_entry=acct.balance,
                  mode=mode, alerted_sl=sl0, level=s["level"])
        events.append(dict(kind="signal", time=ts, **tr, trail_dist=trail_mult * A))
        end_ns = ts + pd.Timedelta(hours=c["max_hold_hours"])
        k, exit_px, reason = i, None, None
        while k < N:
            sp = spr[k]
            if sgn == 1: lo, hi, cc = l[k], h[k], cl[k]
            else: lo, hi, cc = l[k] + sp, h[k] + sp, cl[k] + sp
            adverse = lo if sgn == 1 else hi
            if (sgn == 1 and adverse <= tr["sl"]) or (sgn == -1 and adverse >= tr["sl"]):
                exit_px = tr["sl"]
                op = o[k] if sgn == 1 else o[k] + sp
                if k > i and ((sgn == 1 and op < tr["sl"]) or (sgn == -1 and op > tr["sl"])):
                    exit_px = op
                reason = "stop_loss" if abs(tr["sl"] - sl0) < 1e-9 else "trailing_stop"
                break
            if friday_guard:
                fx = friday_exit_time(t[k], c["friday_exit_utc"])
                if fx is not None and t[k] >= fx:
                    exit_px = o[k] if sgn == 1 else o[k] + sp; reason = "friday_close"; break
            if t[k] >= end_ns:
                exit_px = cc; reason = "time_exit"; break
            if k == N - 1:
                break
            if k > i:
                new = cc - sgn * trail_mult * A
                if sgn * (new - tr["sl"]) > 0 and sgn * (cc - fill) > 0:
                    tr["sl"] = new
                    tr["best"] = cc if sgn * (cc - tr["best"]) > 0 else tr["best"]
                    if sgn * (new - tr["alerted_sl"]) >= min_move - 1e-9:
                        events.append(dict(kind="trail", time=t[k] + pd.Timedelta(minutes=1), sl=new, prev_sl=tr["alerted_sl"],
                                           direction=tr["direction"], sgn=sgn, entry=fill, price=cc,
                                           R=tr["R"], risk_pct=tr["risk_pct"]))
                        tr["alerted_sl"] = new
            k += 1
        if exit_px is None:
            open_trade = dict(tr); busy = N
            break
        r = sgn * (exit_px - fill) / R
        pnl = sgn * (exit_px - fill) * lots * CONTRACT
        acct.balance += pnl
        exit_t = t[k] if reason == "friday_close" else t[k] + pd.Timedelta(minutes=1)
        roll(prday[i])
        acct.realised_today_pct += r * risk_pct; acct.trades_today += 1
        events.append(dict(kind="exit", time=exit_t, reason=reason, exit=float(exit_px), r=float(r), pnl_usd=float(pnl),
                           pnl_pct=float(pnl / tr["balance_at_entry"] * 100), balance=acct.balance, **{kk: tr[kk] for kk in
                           ("direction", "sgn", "entry", "entry_time", "initial_sl", "sl", "lots", "risk_pct", "mode", "R")}))
        busy = k
    return events, open_trade, acct
