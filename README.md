# EMA 9/15 crossover alerts → Telegram

Watches gold, silver, Bitcoin, Nifty 50 and Sensex and sends a Telegram message for every new
EMA 9/15 crossover signal and its exit. Runs free on GitHub Actions; separate from the TPC alerts,
with its own Telegram bot.

> Educational tool only, not financial advice. Backtest (Dec 2026, ~2 years of 1H data): +0.12R per trade
> over 640 trades, profitable on all 4 assets. 5m lost money and 15m was about breakeven.
> Paper-trade before risking money.

## Rules
- **BUY** when EMA 9 crosses above EMA 15 on a closed candle; **SELL** when it crosses below.
- **Entry:** next candle's open (the alert shows the signal candle's close as "Entry ~").
- **Stop:** lowest low of the last 5 candles, or 1 × ATR(14), whichever is further (mirror for SELL).
- **Target:** 3R, whole position.
- One trade at a time per asset and timeframe; an opposite crossover while in a trade is ignored.
- **Sessions (IST, 1H and below):** gold/silver 12:30–21:30 Mon–Fri, Nifty/Sensex 09:30–15:00
  (open index trades close at 15:15), BTC any time.
- **Daily circuit breaker:** after −3R in one IST day, no new signals until the next day.
- Gold and silver use COMEX futures; each alert adds spot XAUUSD/XAGUSD levels.

## Setup
1. **New Telegram bot:** @BotFather → `/newbot` → copy the token. Open the new bot and press **Start**.
   Your chat ID is the same number you used for the TPC bot (from @userinfobot).
2. **New public repository** `ema-alerts` → upload `ema915_alerts.py`, `requirements.txt`, `README.md`.
3. **Add file → Create new file** named `.github/workflows/ema-alerts.yml`, paste that file's contents, commit.
4. **Settings → Secrets and variables → Actions:** add `TELEGRAM_TOKEN` (the NEW bot's token) and
   `TELEGRAM_CHAT_ID`.
5. **Actions** tab → enable workflows → **EMA 9-15 alerts → Run workflow**. You should get "EMA 9/15 alerts started".
6. **Timer:** add `ema-alerts` to your GitHub token's repositories, then create a second cron-job.org job
   pointing at `https://api.github.com/repos/<your-username>/ema-alerts/actions/workflows/ema-alerts.yml/dispatches`
   with the same headers and body as the TPC job.

## Options
- More timeframes: repository variable `EMA_TIMEFRAMES` = `15m,1h` (or `5m,15m,1h`).
- State and log: `ema_state.json`, `ema_signals_log.csv`.
