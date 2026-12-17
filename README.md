# XAUUSD H1 Donchian Telegram Signals

This repository runs an H1 Donchian H4-trend XAUUSD signal-only bot.
Challenge mode uses 1.5% risk and never places trades.
It sends ENTRY (with lot size), SL UPDATE, and CLOSE alerts to Telegram.
Set one GitHub Actions secret: TELEGRAM_BOT_TOKEN.
Add it under Settings -> Secrets and variables -> Actions.

Trigger a manual test: Actions -> XAUUSD H1 Donchian Telegram Signals -> Run workflow.
The workflow also runs every weekday hour from 06:01 to 21:01 UTC.
