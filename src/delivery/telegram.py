"""Telegram alert formatter + sender (Telegram Bot API, sendMessage).

Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the environment. Without them it runs in
dry-run mode: the message is only written to logs/alerts.log. Signal-only: nothing is ever traded.
"""
from __future__ import annotations
import os, json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
UK = ZoneInfo("Europe/London")


def format_alert(sig: dict, decision, day_pnl_pct: float, cap_pct: float = 2.0) -> str:
    t = sig["time_utc"].astimezone(UK).strftime("%d %b %H:%M UK")
    tp = f"{sig['tp']:.2f}" if sig.get("tp") else "OPEN"
    lines = [
        f"{'🟢 BUY' if sig['direction'] == 'BUY' else '🔴 SELL'} XAUUSD  ({t})",
        f"Entry zone: {sig['entry_low']:.2f} - {sig['entry_high']:.2f}",
        f"SL: {sig['sl']:.2f} ({sig['sl_pips']:.0f} pips)   TP: {tp}",
        f"Size: {decision.lots:.2f} lots  (risk {decision.risk_pct:g}%)",
        f"Today: {day_pnl_pct:+.2f}% vs cap -{cap_pct:g}% / +{cap_pct:g}%",
        f"Setup: {sig.get('setup', '?')}  [{sig.get('status', 'CANDIDATE')}]",
        "Skip if price is >10 pips past the zone. Move SL to entry at +60 pips.",
    ]
    if not decision.allowed:
        lines.insert(0, "⛔ BLOCKED by risk layer: " + "; ".join(decision.reasons))
    return "\n".join(lines)


def send(text: str, dry_run: bool | None = None) -> dict:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not chat:
        chat_path = ROOT / "config" / "telegram_chat_id.txt"
        if chat_path.exists():
            chat = chat_path.read_text().strip()
    if dry_run is None:
        dry_run = not (token and chat)
    log = ROOT / "logs" / "alerts.log"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "dry_run": dry_run, "text": text}) + "\n")
    if dry_run:
        return {"ok": True, "dry_run": True}
    import requests
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      json={"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout=15)
    return r.json()


def sample_signal():
    """A clearly labelled TEST signal (made-up prices, not a trade idea)."""
    from src.risk.risk import RiskConfig, AccountState, evaluate
    now = datetime.now(timezone.utc)
    sig = dict(time_utc=now, direction="BUY", entry=2000.00, entry_low=2000.00, entry_high=2001.00,
               sl=1996.00, tp=2010.00, sl_pips=40, setup="TEST MESSAGE - ignore", status="TEST")
    dec = evaluate(AccountState(balance=100000, day_start_balance=100000), RiskConfig(), "BUY", 2000.0, 1996.0, 2000.0,
                   now.replace(hour=12, minute=0))   # 12:00 UTC is inside the 06-11 NY window
    return "🧪 TEST - not a signal\n" + format_alert(sig, dec, 0.0)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Telegram alerts for the XAUUSD signal bot")
    ap.add_argument("--test", action="store_true", help="send a sample (fake) signal to check the bot/chat setup")
    ap.add_argument("--dry-run", action="store_true", help="only print/log, never call Telegram")
    a = ap.parse_args()
    if a.test:
        text = sample_signal()
        res = send(text, dry_run=True if a.dry_run else None)
        print(text)
        print("RESULT:", "dry-run (logged to logs/alerts.log only; set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to send)"
              if res.get("dry_run") else ("sent OK" if res.get("ok") else f"Telegram error: {res.get('description')}"))
    else:
        ap.print_help()
