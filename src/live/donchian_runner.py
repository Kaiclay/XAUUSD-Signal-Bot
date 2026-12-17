"""Live / replay runner for the H1 Donchian H4-trend breakout. SIGNAL ONLY - never places trades.

Windows (FTMO MT5 terminal open and logged in), from the bot folder:
    py -V:3.12 -m src.live.donchian_runner --live --mode challenge      # 1-month paper test, Telegram alerts
    py -V:3.12 -m src.live.donchian_runner --live --mode challenge --once   # single check (for Task Scheduler)
Any machine, dry run on saved FTMO prices (never sends Telegram):
    python -m src.live.donchian_runner --replay --days 30
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from src.strategy import donchian_h1 as S
from src.delivery import telegram

ROOT = Path(__file__).resolve().parents[2]
UK = ZoneInfo("Europe/London")
CFG_PATH = ROOT / "config" / "bot_config.json"
FTMO_CSV = ROOT / "data" / "prices" / "ftmo" / "XAUUSD_M1_ftmo.csv"
RESTRICTED = ("FOMC", "NFP", "CPI", "GDP_ADVANCE", "GDP", "FOMC_MINUTES")
REASONS = {"stop_loss": "Stopped out", "trailing_stop": "Trailing stop hit", "time_exit": "24h time exit",
           "friday_close": "Friday pre-close exit"}


def load_cfg(path=CFG_PATH) -> dict:
    c = json.loads(Path(path).read_text()) if Path(path).exists() else {}
    return {**S.DEFAULTS, **c}


def risk_for(cfg, mode):
    return float(cfg.get("risk_pct", {}).get(mode, 1.5 if mode == "challenge" else 0.5))


def mode_label(mode, risk):
    return f"{mode.upper()} {risk:g}%"


def uk(ts) -> str:
    return pd.Timestamp(ts).tz_convert(UK).strftime("%a %d %b %H:%M UK")


# ---------------- alert templates ----------------
def fmt_signal(e, balance) -> str:
    return "\n".join([
        "ENTRY",
        "",
        f"{e['direction']} XAUUSD {e['entry']:.2f}",
        f"Lots {e['lots']:.2f} ({e['risk_pct']:g}% risk)",
        f"SL {e['initial_sl']:.2f} {e['R'] / S.PIP:.0f}pips",
        "TP OPEN",
    ])


def fmt_trail(e) -> str:
    sgn = int(e.get("sgn", 1 if e["direction"] == "BUY" else -1))
    entry = float(e["entry"])
    price = float(e.get("price", e["sl"]))
    move_pips = sgn * (price - entry) / S.PIP
    R = float(e.get("R") or 1.0)
    risk_pct = float(e.get("risk_pct") or 1.5)
    move_pct = (sgn * (price - entry) / R) * risk_pct
    return "\n".join([
        "SL UPDATE",
        "",
        f"{e['direction']} XAUUSD",
        f"Move SL to {e['sl']:.2f}",
        f"Now: {move_pips:+.0f}pips ({move_pct:+.2f}%) from entry {entry:.2f}",
    ])


def fmt_exit(e) -> str:
    sgn = 1 if e["direction"] == "BUY" else -1
    pips = sgn * (float(e["exit"]) - float(e["entry"])) / S.PIP
    return "\n".join([
        "CLOSE",
        "",
        f"{e['direction']} XAUUSD",
        f"Entry {e['entry']:.2f} -> Close {e['exit']:.2f}",
        f"Result: {pips:+.0f}pips ({e['pnl_pct']:+.2f}%)",
    ])


def fmt_blocked(e) -> str:
    return "\n".join([
        "SKIP",
        "",
        f"{e['direction']} XAUUSD",
    ])


def format_event(e, balance) -> str:
    return {"signal": lambda: fmt_signal(e, balance), "trail": lambda: fmt_trail(e), "exit": lambda: fmt_exit(e),
            "blocked": lambda: fmt_blocked(e)}[e["kind"]]()


# ---------------- data ----------------
def server_to_utc(idx) -> pd.DatetimeIndex:
    t = pd.DatetimeIndex(idx) - pd.Timedelta(hours=7)          # FTMO server = New York time + 7 h
    return t.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward").tz_convert("UTC")


def load_csv(path=FTMO_CSV) -> pd.DataFrame:
    from src.data.prices import load_ftmo
    if Path(path) == FTMO_CSV:
        return load_ftmo()
    d = pd.read_csv(path)
    d.index = server_to_utc(pd.to_datetime(d["time"]))
    d = d[d.index.notna()]
    d["spread_usd"] = d["spread"] * 0.01
    return d[["open", "high", "low", "close", "spread_usd"]]


def fetch_mt5(cfg, now_utc: pd.Timestamp) -> pd.DataFrame:
    """Read-only: copies M1 bars from the running MT5 terminal. Drops the still-forming minute."""
    import MetaTrader5 as mt5
    kw = {"path": cfg["mt5_terminal_path"]} if cfg.get("mt5_terminal_path") else {}
    if not mt5.initialize(**kw):
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        sym = cfg.get("symbol", "XAUUSD")
        mt5.symbol_select(sym, True)
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M1, 0, int(cfg.get("history_days", 150)) * 1440)
    finally:
        mt5.shutdown()
    if rates is None or not len(rates):
        raise RuntimeError("MT5 returned no M1 bars")
    d = pd.DataFrame(rates)
    d.index = server_to_utc(pd.to_datetime(d["time"], unit="s"))
    d = d[d.index.notna()]
    d["spread_usd"] = d["spread"] * 0.01
    d = d[["open", "high", "low", "close", "spread_usd"]]
    d = d[~d.index.duplicated()].sort_index()
    return d[d.index + pd.Timedelta(minutes=1) <= now_utc]      # closed minutes only


def make_news_block(cfg, mode):
    if mode not in cfg.get("news_block_modes", ["funded"]):
        return None
    try:
        from src.news.calendar import load
        ev = load()
    except Exception:
        return None
    ev = ev[ev.event.isin(RESTRICTED)]
    mins = float(cfg.get("funded_news_block_min", 2))
    last = ev.time_utc.max() if len(ev) else None

    def check(ts):
        if last is not None and ts > last:
            return "news calendar out of date - check the FTMO news calendar manually"
        d = (ts - ev.time_utc).dt.total_seconds().abs() / 60
        hit = ev[d <= mins]
        return f"{hit.event.iat[0]} at {hit.time_utc.iat[0]:%H:%M} UTC" if len(hit) else None
    return check


# ---------------- state ----------------
def key(e) -> str:
    extra = f"|{e['sl']:.2f}" if e["kind"] == "trail" else ""
    return f"{e['kind']}|{pd.Timestamp(e['time']).isoformat()}|{e.get('direction')}{extra}"


def read_state(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def write_state(p: Path, st: dict):
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(st, indent=1, default=str))


def append_trade(p: Path, e: dict):
    p.parent.mkdir(exist_ok=True)
    new = not p.exists()
    with p.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["mode", "direction", "entry_time_utc", "entry", "initial_sl", "lots", "risk_pct", "exit_time_utc",
                        "exit", "exit_reason", "r", "pnl_usd", "pnl_pct", "paper_balance"])
        w.writerow([e["mode"], e["direction"], pd.Timestamp(e["entry_time"]).isoformat(), round(e["entry"], 2),
                    round(e["initial_sl"], 2), e["lots"], e["risk_pct"], pd.Timestamp(e["time"]).isoformat(),
                    round(e["exit"], 2), e["reason"], round(e["r"], 3), round(e["pnl_usd"], 2), round(e["pnl_pct"], 3),
                    round(e["balance"], 2)])


def simulate(m1, cfg, mode, start=None):
    bal = float(cfg.get("account_balance", 100000))
    return S.run(m1, cfg, start=start, risk_pct=risk_for(cfg, mode), balance=bal,
                 news_block=make_news_block(cfg, mode), mode=mode)


# ---------------- commands ----------------
def replay(cfg, mode, days, csv=FTMO_CSV, quiet=False):
    m1 = load_csv(csv)
    end = m1.index[-1] + pd.Timedelta(minutes=1)
    start = end - pd.Timedelta(days=days)
    warm = m1[m1.index >= start - pd.Timedelta(days=int(cfg.get("history_days", 150)))]
    events, open_trade, acct = simulate(warm, cfg, mode, start=start)
    ev = [e for e in events if pd.Timestamp(e["time"]) >= start]
    trades = [e for e in ev if e["kind"] == "exit"]
    cnt = {k: sum(e["kind"] == k for e in ev) for k in ("signal", "trail", "exit", "blocked")}
    fri = sum(e["reason"] == "friday_close" for e in trades)
    rs = [e["r"] for e in trades]
    out = dict(window=f"{start:%Y-%m-%d %H:%M} -> {end:%Y-%m-%d %H:%M} UTC", mode=mode, risk_pct=risk_for(cfg, mode),
               counts=cnt, friday_exits=fri, closed_trades=len(trades),
               total_r=round(sum(rs), 2), win_rate=round(100 * float(np.mean([r > 0 for r in rs])), 1) if rs else None,
               paper_pnl_pct=round(sum(e["pnl_pct"] for e in trades), 2), open_trade_at_end=bool(open_trade))
    if not quiet:
        print(json.dumps(out, indent=1))
        print("\n--- trades ---")
        for e in trades:
            print(f"{e['entry_time']:%Y-%m-%d %H:%M} {e['direction']:4} in {e['entry']:.2f} sl0 {e['initial_sl']:.2f} "
                  f"{e['lots']:.2f} lots -> {e['time']:%m-%d %H:%M} {e['exit']:.2f} {e['reason']:13} {e['r']:+.2f}R {e['pnl_pct']:+.2f}%")
        for e in ev:
            if e["kind"] == "blocked":
                print(f"blocked {e['time']:%Y-%m-%d %H:%M} {e['direction']}: {'; '.join(e['reasons'])}")
        if open_trade:
            print(f"open at end: {open_trade['direction']} from {open_trade['entry_time']} @ {open_trade['entry']:.2f}, SL {open_trade['sl']:.2f}")
        sig = next((e for e in ev if e["kind"] == "signal"), None)
        if sig:
            print("\n--- sample NEW SIGNAL alert ---\n" + fmt_signal(sig, float(cfg.get("account_balance", 100000))))
        tr = next((e for e in ev if e["kind"] == "trail"), None)
        if tr:
            print("\n--- sample TRAILING STOP alert ---\n" + fmt_trail(tr))
        ex = next((e for e in trades if e["reason"] == "friday_close"), trades[0] if trades else None)
        if ex:
            print("\n--- sample EXIT alert ---\n" + fmt_exit(ex))
    return out, ev


def fetch_cloud(now=None) -> pd.DataFrame:
    """Fetch 1 month of H1 gold bars (Yahoo GC=F) anchored to live Swissquote spot XAUUSD."""
    import urllib.request
    req_sq = urllib.request.Request(
        "https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/XAU/USD",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    sq = json.loads(urllib.request.urlopen(req_sq, timeout=10).read())[0]["spreadProfilePrices"][0]
    spot_bid, spot_ask = float(sq["bid"]), float(sq["ask"])
    spot_mid = 0.5 * (spot_bid + spot_ask)
    spread_usd = max(spot_ask - spot_bid, 0.30)

    req_gc = urllib.request.Request(
        "https://query1.finance.yahoo.com/v8/finance/chart/GC=F?interval=1h&range=1mo",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    res = json.loads(urllib.request.urlopen(req_gc, timeout=10).read())["chart"]["result"][0]
    q = res["indicators"]["quote"][0]
    df = pd.DataFrame({
        "time": pd.to_datetime(res["timestamp"], unit="s", utc=True),
        "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
    }).dropna()
    df["time"] = df["time"].dt.floor("h")
    df = df.groupby("time", as_index=True).last().sort_index()
    now_floor = pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert("UTC").floor("h")
    df = df[df.index < now_floor]
    offset = spot_mid - float(df["close"].iloc[-1])
    for col in ("open", "high", "low", "close"):
        df[col] = df[col] + offset
    df["spread"] = spread_usd
    live_row = pd.DataFrame(
        {"open": [spot_mid], "high": [spot_mid], "low": [spot_mid], "close": [spot_mid], "spread": [spread_usd]},
        index=pd.DatetimeIndex([now_floor], name="time"),
    )
    return pd.concat([df, live_row])


def live_step(cfg, mode, send_alerts=True, now=None, source="mt5"):
    now = now or pd.Timestamp(datetime.now(timezone.utc))
    m1 = fetch_cloud(now) if source == "cloud" else fetch_mt5(cfg, now)
    default_state = "logs/cloud_donchian_state.json" if source == "cloud" else "logs/donchian_state.json"
    state_p = ROOT / (default_state if source == "cloud" else cfg.get("state_file", default_state))
    trades_p = ROOT / cfg.get("paper_trades_file", "logs/paper_trades.csv")
    st = read_state(state_p)
    events, open_trade, acct = simulate(m1, cfg, mode)
    bal = float(cfg.get("account_balance", 100000))
    if not st:
        # first start: do not replay old history to Telegram; remember what already happened
        st = dict(mode=mode, started_utc=now.isoformat(), sent=[key(e) for e in events])
        write_state(state_p, st)
        msg = (f"✅ Donchian H1 paper-test bot started - {mode_label(mode, risk_for(cfg, mode))}. "
               "Signal only. You will be alerted on the next new signal.")
        print(msg)
        if send_alerts:
            telegram.send(msg)
        return []
    sent = set(st.get("sent", []))
    fresh = [e for e in events if key(e) not in sent
             and pd.Timestamp(e["time"]) >= pd.Timestamp(st["started_utc"]) - pd.Timedelta(minutes=2)]
    for e in fresh:
        if e["kind"] == "blocked":
            sent.add(key(e))
            continue
        text = format_event(e, bal)
        print(text + "\n")
        if send_alerts:
            telegram.send(text)
        if e["kind"] == "exit":
            append_trade(trades_p, e)
        sent.add(key(e))
    st.update(mode=mode, sent=sorted(sent)[-2000:], last_check_utc=now.isoformat(),
              last_bar_utc=m1.index[-1].isoformat() if len(m1) else None,
              open_trade=open_trade, paper_balance=acct.balance)
    write_state(state_p, st)
    if not fresh:
        pos = f"open {open_trade['direction']} SL {open_trade['sl']:.2f}" if open_trade else "no open paper trade"
        print(f"{now:%Y-%m-%d %H:%M} UTC checked - nothing new ({pos})")
    return fresh


def main(argv=None):
    ap = argparse.ArgumentParser(description="H1 Donchian signal bot (signal only)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--cloud", action="store_true", help="read live spot XAUUSD feed from the box and send Telegram alerts")
    g.add_argument("--live", action="store_true", help="read MT5 (Windows) and send Telegram alerts")
    g.add_argument("--replay", action="store_true", help="dry run on saved FTMO prices, never sends Telegram")
    ap.add_argument("--mode", choices=["challenge", "funded"], default=None)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--once", action="store_true", help="live: check once and exit")
    ap.add_argument("--dry-run", action="store_true", help="live: never call Telegram, log only")
    ap.add_argument("--csv", default=str(FTMO_CSV))
    ap.add_argument("--config", default=str(CFG_PATH))
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    mode = a.mode or cfg.get("mode", "challenge")
    if a.replay:
        replay(cfg, mode, a.days, Path(a.csv))
        return
    while True:
        try:
            live_step(cfg, mode, send_alerts=not a.dry_run, source="cloud" if a.cloud else "mt5")
        except Exception as ex:
            print("ERROR:", ex, file=sys.stderr)
            if a.once:
                raise
        if a.once:
            return
        now = datetime.now(timezone.utc)
        time.sleep(60 - now.second + 5)      # wake ~5 s after the next minute close


if __name__ == "__main__":
    main()
