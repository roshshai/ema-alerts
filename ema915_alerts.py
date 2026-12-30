"""
EMA 9/15 crossover alerts -> Telegram.  Standalone repository with its own GitHub Actions workflow and Telegram bot.

Rules (tested on ~2 years of 1H data for gold, silver, BTC and Nifty before building):
  BUY  when EMA 9 crosses ABOVE EMA 15 on a closed candle.
  SELL when EMA 9 crosses BELOW EMA 15 on a closed candle.
  Entry : next candle's open (alert shows the signal candle's close as "Entry ~").
  Stop  : lowest low of the last 5 candles, or 1 x ATR(14) below the close, whichever is further
          (mirror for SELL).
  Target: 3R, whole position. No partial exit.
  One trade at a time per asset and timeframe; an opposite crossover while in a trade is ignored.
  Sessions (IST, charts 1H and below): gold/silver 12:30-21:30 Mon-Fri, Nifty/Sensex 09:30-15:00
  (open index trades close at 15:15), BTC any time.

Educational tool only. Not financial advice.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone

import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import yfinance as yf


# ───────────────────────────── Shared helpers (data, Telegram, spot gap) ─────────────────────────────
ASSETS = {
    # name:      Yahoo symbol, kind
    "XAUUSD": ("GC=F", "metal"),     # COMEX gold futures (trades ~$10-40 above spot XAUUSD)
    "XAGUSD": ("SI=F", "metal"),     # COMEX silver futures
    "BTCUSD": ("BTC-USD", "crypto"),
    "NIFTY":  ("^NSEI", "index"),
    "SENSEX": ("^BSESN", "index"),   # moves almost identically to Nifty
}


TIMEFRAMES = {
    #        Yahoo interval, history, bar seconds, mode, higher timeframe
    "5m":  ("5m", "60d", 300, "Active", "60"),
    "15m": ("15m", "60d", 900, "Intraday", "60"),
    "1h":  ("60m", "730d", 3600, "Standard", "D"),
}


IST = 19800          # IST offset in seconds


def fetch(interval, period, symbols):
    """Download OHLCV for several symbols in one request. Returns {symbol: DataFrame}."""
    for attempt in range(3):
        try:
            raw = yf.download(symbols, period=period, interval=interval, group_by="ticker",
                              auto_adjust=False, progress=False, threads=False)
            out = {}
            for s in symbols:
                try:
                    df = raw[s].dropna(subset=["Open", "High", "Low", "Close"])
                except KeyError:
                    continue
                if len(df):
                    out[s] = df
            if out:
                for s in [s for s in symbols if s not in out]:   # retry anything the batch left out
                    for retry in range(2):
                        time.sleep(3)
                        try:
                            df = yf.download(s, period=period, interval=interval, auto_adjust=False,
                                             progress=False, multi_level_index=False)
                            df = df.dropna(subset=["Open", "High", "Low", "Close"])
                            if len(df):
                                out[s] = df
                                break
                        except Exception as e:
                            print(f"retry {s} {interval} failed: {e}", file=sys.stderr)
                return out
        except Exception as e:  # network hiccup / rate limit
            print(f"download {interval} attempt {attempt + 1} failed: {e}", file=sys.stderr)
        time.sleep(5 * (attempt + 1))
    return {}


def to_arrays(df, bar_sec, now_ts):
    t = (df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC"))
    t = np.array([int(x.timestamp()) for x in t])
    keep = t + bar_sec <= now_ts            # closed bars only
    vol = df["Volume"].fillna(0).to_numpy(float) if "Volume" in df else np.zeros(len(df))
    o = df["Open"].to_numpy(float)[keep]
    h = df["High"].to_numpy(float)[keep]
    l = df["Low"].to_numpy(float)[keep]
    c = df["Close"].to_numpy(float)[keep]
    # Bad-tick filter: cap wicks on candles whose range is > 8x the typical range of the last 50 candles
    rng = h - l
    typical = pd.Series(rng).rolling(50, min_periods=10).median().shift(1).bfill().to_numpy()
    bad = rng > 8 * np.maximum(typical, 1e-12)
    body_hi, body_lo = np.maximum(o, c), np.minimum(o, c)
    h = np.where(bad, np.minimum(h, body_hi + 2 * typical), h)
    l = np.where(bad, np.maximum(l, body_lo - 2 * typical), l)
    return {"t": t[keep], "o": o, "h": h, "l": l, "c": c, "v": vol[keep]}


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def in_session(kind, ts):
    m = ((ts + IST) % 86400) // 60
    wd = ((ts + IST) // 86400 + 4) % 7          # 0 = Sunday
    if kind == "metal":
        return 750 <= m < 1290 and 1 <= wd <= 5   # 12:30-21:30 IST, Mon-Fri
    if kind == "index":
        return 570 <= m < 900                     # 09:30-15:00 IST
    return True


def fmt(x):
    return f"{x:,.2f}"


def ist(ts):
    return datetime.fromtimestamp(ts + IST, tz=timezone.utc).strftime("%d %b %H:%M IST")


def send(text):
    token, chat = os.environ.get("TELEGRAM_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("[dry run]\n" + text + "\n")
        return True
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"https://api.telegram.org/bot{token}/sendMessage", data, timeout=20) as r:
                return r.status == 200
        except Exception as e:
            detail = ""
            try:
                detail = " - " + e.read().decode()[:200]          # Telegram's own explanation
            except Exception:
                pass
            print(f"telegram attempt {attempt + 1} failed: {e}{detail}", file=sys.stderr)
            time.sleep(3)
    return False


SPOT_API = {"XAUUSD": ("GC=F", "XAU"), "XAGUSD": ("SI=F", "XAG")}
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130 Safari/537.36",
      "Accept": "application/json"}


def _get_json(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.load(r)


def spot_price(metal):
    """Spot price for XAU or XAG, trying three free sources in turn. Returns None if all fail."""
    sources = [
        # Swissquote public quote feed: list of platforms, each with bid/ask
        ("swissquote", f"https://forex-data-feed.swissquote.com/public-quotes/bboquotes/instrument/{metal}/USD",
         lambda d: (d[0]["spreadProfilePrices"][0]["bid"] + d[0]["spreadProfilePrices"][0]["ask"]) / 2),
        ("gold-api", f"https://api.gold-api.com/price/{metal}", lambda d: d["price"]),
        ("goldprice.org", "https://data-asg.goldprice.org/dbXRates/USD",
         lambda d: d["items"][0]["xauPrice" if metal == "XAU" else "xagPrice"]),
    ]
    for name, url, pick in sources:
        try:
            v = float(pick(_get_json(url)))
            if v > 0:
                return v
        except Exception as e:
            print(f"spot {metal} via {name} failed: {e}", file=sys.stderr)
    return None


def spot_gaps():
    """Current futures-minus-spot gap for gold and silver, e.g. {"XAUUSD": 23.4}. Missing on failure."""
    gaps = {}
    try:
        fut = yf.download([f for f, _ in SPOT_API.values()], period="1d", interval="1m",
                          group_by="ticker", auto_adjust=False, progress=False, threads=False)
    except Exception as e:
        print(f"futures quote failed: {e}", file=sys.stderr)
        return gaps
    for name, (fsym, metal) in SPOT_API.items():
        try:
            f_last = float(fut[fsym]["Close"].dropna().iloc[-1])
            spot = spot_price(metal)
            if spot is None:
                continue                          # keep using the saved gap readings
            gap = f_last - spot
            if abs(gap) < 0.03 * spot:            # sanity check: ignore obviously bad quotes
                gaps[name] = gap
        except Exception as e:
            print(f"spot gap {name} failed: {e}", file=sys.stderr)
    return gaps


def smooth_gaps(state, fresh):
    """Keep the last 12 readings per metal and use their median (fetch-timing noise cancels out)."""
    hist = state.setdefault("gap_hist", {})
    out = {}
    for name in SPOT_API:
        h = hist.get(name, [])
        if name in fresh:
            h = (h + [round(fresh[name], 3)])[-12:]
        hist[name] = h
        if h:
            out[name] = float(np.median(h))
    return out


def spot_block(name, levels, gaps):
    if name not in gaps or not levels:
        return ""
    g = gaps[name]
    lines = "\n".join(f"{k} {fmt(v - g)}" for k, v in levels.items())
    return (f"\n\nSpot {name} equivalent (futures {g:+.2f} vs spot):\n{lines}")


STATE_FILE = "ema_state.json"
LOG_FILE = "ema_signals_log.csv"
STOP_SWING = 5
STOP_ATR = 1.0
TARGET_R = 3.0
DEFAULT_TIMEFRAMES = "15m,1h"      # backtest: 1H +0.12R/trade, 15m about breakeven, 5m lost money
HEARTBEAT_HOUR_IST = 9             # daily "still running" message after 09:00 IST


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {"keys": {}, "gap_hist": {}, "guard": {}}


def save_state(s):
    with open(STATE_FILE, "w") as f:
        json.dump(s, f, indent=1, sort_keys=True)


def log_row(ts, asset, tf, kind, text):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_ist", "asset", "timeframe", "event", "details"])
        w.writerow([ist(ts), asset, tf, kind, text.replace("\n", " | ")])


def signals(d, kind, bar_sec):
    """{bar index: (side, close, stop)} for every closed bar with a 9/15 crossover inside the session."""
    t, h, l, c = d["t"], d["h"], d["l"], d["c"]
    e9, e15 = ema(c, 9), ema(c, 15)
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(abs(h - prev_c), abs(l - prev_c)))
    atr = rma(tr, 14)
    out = {}
    for i in range(50, len(c)):
        up = e9[i] > e15[i] and e9[i - 1] <= e15[i - 1]
        dn = e9[i] < e15[i] and e9[i - 1] >= e15[i - 1]
        if not (up or dn):
            continue
        if bar_sec <= 3600 and not in_session(kind, int(t[i])):
            continue
        lo, hi = max(0, i - STOP_SWING + 1), i + 1
        if up:
            out[i] = (1, float(c[i]), float(min(l[lo:hi].min(), c[i] - STOP_ATR * atr[i])))
        else:
            out[i] = (-1, float(c[i]), float(max(h[lo:hi].max(), c[i] + STOP_ATR * atr[i])))
    return out


def manage(name, kind, tf, d, ks, guard, today, now, gaps, outbox):
    _, _, bar_sec, _, _ = TIMEFRAMES[tf]
    t, o, h, l, c = d["t"], d["o"], d["h"], d["l"], d["c"]
    if len(t) < 100:
        return
    tag = f"{name} ({tf} · EMA 9/15)"
    max_age = 3 * bar_sec + 1800
    if ks.get("last_bar") is None:           # first run for this key: start from now
        ks["last_bar"], ks["trade"] = int(t[-1]), None
        return
    new_idx = [i for i in range(len(t)) if int(t[i]) > ks["last_bar"]]
    if not new_idx:
        return
    sig = signals(d, kind, bar_sec)

    def emit(ts, ev, text, levels):
        if now - ts <= max_age:
            outbox.append((ts, name, tf, ev, text + spot_block(name, levels, gaps)))

    for i in new_idx:
        close_ts = int(t[i]) + bar_sec
        bar_day = (int(t[i]) + IST) // 86400
        tr = ks.get("trade")
        if tr and not tr["filled"]:
            side, entry = tr["side"], float(o[i])
            R = side * (entry - tr["sl"])
            if R <= 0:
                ks["trade"] = tr = None
            else:
                tr.update(filled=True, entry=entry, R=R, tp=entry + side * TARGET_R * R)
        if tr and tr["filled"]:
            side, entry, R = tr["side"], tr["entry"], tr["R"]
            exit_px, why = None, ""
            if (side > 0 and l[i] <= tr["sl"]) or (side < 0 and h[i] >= tr["sl"]):
                exit_px = min(o[i], tr["sl"]) if side > 0 else max(o[i], tr["sl"])
                why = "stop loss"
            elif (side > 0 and h[i] >= tr["tp"]) or (side < 0 and l[i] <= tr["tp"]):
                exit_px, why = tr["tp"], f"{TARGET_R:g}R target"
            elif kind == "index" and bar_sec <= 3600 and ((close_ts + IST) % 86400) // 60 >= 915:
                exit_px, why = float(c[i]), "15:15 square-off"
            if exit_px is not None:
                r = side * (exit_px - entry) / R
                if bar_day == today:
                    guard["r"] = guard.get("r", 0.0) + r
                emit(close_ts, "EXIT", f"EXIT {tag} {'LONG' if side > 0 else 'SHORT'}\nClosed at {fmt(exit_px)} by {why}.\n"
                     f"Trade result: {r:+.2f}R (before costs)", {"Closed at": exit_px})
                ks["trade"] = tr = None
        if tr is None and i in sig:
            side, C, sl = sig[i]
            r_ = side * (C - sl)
            tp = C + side * TARGET_R * r_
            ks["trade"] = {"side": side, "sl": sl, "filled": False}
            emit(close_ts, "SIGNAL", f"{'BUY' if side > 0 else 'SELL'} {tag}\nEntry ~{fmt(C)}\nSL {fmt(sl)}\n"
                 f"Target {fmt(tp)} ({TARGET_R:g}R, whole position)\nSignal bar closed {ist(close_ts)}",
                 {"Entry ~": C, "SL": sl, "Target": tp})
        ks["last_bar"] = int(t[i])


# ───────────────────────────── 5 EMA setup (Power of Stocks) ─────────────────────────────
FIVE_EMA_ASSETS = {"XAUUSD": ("GC=F", "metal", 2.0), "BTCUSD": ("BTC-USD", "crypto", 30.0),
                   "NIFTY": ("^NSEI", "index", 4.0)}

def check_5ema(state, now, today, outbox, gaps):
    """[5EMA] one open trade per asset+timeframe. Entry alert once, then
    [5EMA] TP HIT / SL HIT alert when target or stop is reached. No repeat
    entry alerts while a trade is open."""
    for name, (sym, kind, min_risk) in FIVE_EMA_ASSETS.items():
        for tf, direc in (("5m", -1), ("15m", 1)):
            interval, period, bar_sec, _, _ = TIMEFRAMES[tf]
            data = fetch(interval, period, [sym])
            if sym not in data:
                continue
            d = to_arrays(data[sym], bar_sec, now)
            t, h, l, c = d["t"], d["h"], d["l"], d["c"]
            if len(t) < 60:
                continue
            e5 = ema(c, 5)
            key = f"5EMA|{name}|{tf}"
            ks = state["keys"].setdefault(key, {})
            if ks.get("day") != today:
                ks["day"], ks["count"] = today, 0
            i = len(t) - 1
            # 1) open trade? check TP/SL on bars after entry bar
            tr = ks.get("trade")
            if tr:
                for k in range(len(t)):
                    if int(t[k]) <= tr["bar"]:
                        continue
                    hit = None
                    if tr["side"] > 0:
                        if l[k] <= tr["sl"]: hit = ("SL HIT", tr["sl"], -1.0)
                        elif h[k] >= tr["tp"]: hit = ("TP HIT", tr["tp"], 3.0)
                    else:
                        if h[k] >= tr["sl"]: hit = ("SL HIT", tr["sl"], -1.0)
                        elif l[k] <= tr["tp"]: hit = ("TP HIT", tr["tp"], 3.0)
                    if hit:
                        label, px, r = hit
                        word = "BUY" if tr["side"] > 0 else "SELL"
                        outbox.append((int(t[k]) + bar_sec, name, tf, "5EMA-EXIT",
                            f"[5EMA] {label} {name} ({tf} \u00b7 5 EMA setup)\n"
                            f"{word} entry {fmt(tr['entry'])} closed at {fmt(px)}.\n"
                            f"Result: {r:+.1f}R (before costs)"
                            + spot_block(name, {"Entry": tr['entry'], "Exit": px}, gaps)))
                        ks["trade"] = None
                        break
                if ks.get("trade"):
                    continue  # still open: no new entry alert
            # 2) no open trade: look for fresh setup broken by latest bar
            if int(t[i]) <= ks.get("last_bar", 0):
                continue
            ks["last_bar"] = int(t[i])
            if not in_session(kind, int(t[i])):
                continue
            setup = None
            for j in range(i - 1, max(i - 21, 10), -1):
                if direc == -1 and l[j] > e5[j] and l[i] < l[j] and h[i] <= h[j]:
                    setup = (j, float(l[j]), float(h[j])); break
                if direc == 1 and h[j] < e5[j] and h[i] > h[j] and l[i] >= l[j]:
                    setup = (j, float(h[j]), float(l[j])); break
            if not setup:
                continue
            j, entry, sl = setup
            if int(t[j]) == ks.get("last_setup"):
                continue  # same setup candle already alerted
            risk = abs(entry - sl)
            if risk < min_risk or ks.get("count", 0) >= 4:
                continue
            ks["last_setup"] = int(t[j])
            ks["count"] = ks.get("count", 0) + 1
            tp = entry + direc * 3 * risk
            ks["trade"] = {"side": direc, "entry": entry, "sl": sl, "tp": tp, "bar": int(t[i])}
            word = "BUY" if direc > 0 else "SELL"
            outbox.append((int(t[i]) + bar_sec, name, tf, "5EMA",
                f"[5EMA] {word} {name} ({tf} \u00b7 5 EMA setup)\n"
                f"Entry ~{fmt(entry)}\nSL {fmt(sl)}\nTarget {fmt(tp)} ({rr_target:g}R)\n"
                f"Setup candle {'below' if direc > 0 else 'above'} 5 EMA, break confirmed.\n"
                f"Next alert only on TP or SL hit. Paper-trade candidate. Not financial advice."
                + spot_block(name, {"Entry ~": entry, "SL": sl, "Target": tp}, gaps)))

# ───────────────────── 9/21 EMA swing (Nifty 5m, zip version) ─────────────────────
def check_921(state, now, today, outbox, gaps):
    """[9/21 SWING] Nifty 5m. Cross -> SETUP alert. Swing = 10 candles before
    cross. Entry on candle close beyond swing before 15:00 IST, SL 21 EMA -/+ 5,
    TARGET alerts at 1:1/1:2/1:3, EXIT at SL, 1:3 or 15:20 IST.
    Backtest 60d Nifty: 1:1 +19.6R, 1:2 +29.2R, 1:3 +34.1R (76 trades, paper only)."""
    name, sym, kind, tf, buf = "NIFTY", "^NSEI", "index", "5m", 5.0
    interval, period, bar_sec, _, _ = TIMEFRAMES[tf]
    data = fetch(interval, period, [sym])
    if sym not in data:
        return
    d = to_arrays(data[sym], bar_sec, now)
    t, h, l, c = d["t"], d["h"], d["l"], d["c"]
    if len(t) < 80:
        return
    e9, e21 = ema(c, 9), ema(c, 21)
    ks = state["keys"].setdefault("921|NIFTY|5m", {})
    i = len(t) - 1
    ist_min = ((int(t[i]) + IST) % 86400) // 60
    tr = ks.get("trade")
    if tr:
        side, entry, sl, risk = tr["side"], tr["entry"], tr["sl"], tr["risk"]
        word = "BUY" if side > 0 else "SELL"
        for k in range(len(t)):
            if int(t[k]) <= tr["bar"]:
                continue
            kmin = ((int(t[k]) + IST) % 86400) // 60
            for rr in (1, 2, 3):
                if rr in tr.get("hit", []):
                    continue
                tp = entry + side * rr * risk
                if (side > 0 and h[k] >= tp) or (side < 0 and l[k] <= tp):
                    tr.setdefault("hit", []).append(rr)
                    outbox.append((int(t[k]) + bar_sec, name, tf, "921-TARGET",
                        f"[9/21 SWING] TARGET 1:{rr} HIT {name} ({tf})\n"
                        f"{word} entry {fmt(entry)} -> {fmt(tp)} (+{rr}R before costs)"))
            exit_px = why = None
            if side > 0 and l[k] <= sl: exit_px, why = sl, "SL HIT"
            elif side < 0 and h[k] >= sl: exit_px, why = sl, "SL HIT"
            elif 3 in tr.get("hit", []): exit_px, why = entry + side * 3 * risk, "1:3 TARGET"
            elif kmin >= 920: exit_px, why = float(c[k]), "15:20 SQUARE-OFF"
            if exit_px is not None:
                r = (exit_px - entry) * side / risk
                plans = " · ".join(f"1:{rr} {'+' if rr in tr.get('hit',[]) else ''}{rr if rr in tr.get('hit',[]) else round(r,1)}R" for rr in (1,2,3))
                outbox.append((int(t[k]) + bar_sec, name, tf, "921-EXIT",
                    f"[9/21 SWING] EXIT {name} ({tf}) — {why}\n"
                    f"{word} entry {fmt(entry)} closed at {fmt(exit_px)}.\nPlans: {plans} (before costs)"))
                ks["trade"] = None
                break
        if ks.get("trade"):
            return
    if int(t[i]) <= ks.get("last_bar", 0):
        return
    ks["last_bar"] = int(t[i])
    if not in_session(kind, int(t[i])):
        ks["setup"] = None
        return
    setup = ks.get("setup")
    if setup:
        side, lvl = setup["side"], setup["lvl"]
        if (side > 0 and e9[i] < e21[i]) or (side < 0 and e9[i] > e21[i]):
            ks["setup"] = None
        elif ist_min < 900 and ((side > 0 and c[i] > lvl) or (side < 0 and c[i] < lvl)):
            entry = float(c[i])
            sl = float(e21[i] - buf) if side > 0 else float(e21[i] + buf)
            risk = abs(entry - sl)
            if risk > 0:
                ks["trade"] = {"side": side, "entry": entry, "sl": sl, "risk": risk,
                               "bar": int(t[i]), "hit": []}
                ks["setup"] = None
                word = "BUY" if side > 0 else "SELL"
                tg = " · ".join(f"1:{rr} {fmt(entry + side*rr*risk)}" for rr in (1,2,3))
                outbox.append((int(t[i]) + bar_sec, name, tf, "921",
                    f"[9/21 SWING] {word} {name} ({tf} \u00b7 9/21 EMA swing setup)\n"
                    f"Entry {fmt(entry)} (candle closed {'above' if side>0 else 'below'} swing {fmt(lvl)})\n"
                    f"SL {fmt(sl)} (21 EMA {'-' if side>0 else '+'}5) · risk {risk:.1f} pts\n"
                    f"Targets: {tg}\nSquare-off 15:20 IST. Paper-trade only. Not financial advice."))
                return
            ks["setup"] = None
    if not ks.get("setup") and not ks.get("trade"):
        if e9[i-1] <= e21[i-1] and e9[i] > e21[i]:
            lvl = float(max(h[i-10:i]))
            ks["setup"] = {"side": 1, "lvl": lvl}
            outbox.append((int(t[i]) + bar_sec, name, tf, "921-SETUP",
                f"[9/21 SWING] SETUP {name} ({tf}): 9 EMA crossed above 21 EMA.\n"
                f"Swing high {fmt(lvl)} — candle iske upar close de to BUY. Abhi entry nahi."))
        elif e9[i-1] >= e21[i-1] and e9[i] < e21[i]:
            lvl = float(min(l[i-10:i]))
            ks["setup"] = {"side": -1, "lvl": lvl}
            outbox.append((int(t[i]) + bar_sec, name, tf, "921-SETUP",
                f"[9/21 SWING] SETUP {name} ({tf}): 9 EMA crossed below 21 EMA.\n"
                f"Swing low {fmt(lvl)} — candle iske neeche close de to SELL. Abhi entry nahi."))

# ───────────────────── Pullback 5R (Martin Luk style, gold + BTC 1H) ─────────────────────
def check_pullback(state, now, today, outbox, gaps):
    """[PULLBACK 5R] Trend 9>21>50 EMA, pullback to 21 EMA, reclaim 9 EMA entry.
    SL beyond pullback extreme, target 5R. One entry, then TP/SL HIT.
    Backtest 1yr 1H: gold 222 trades +66.9R PF 1.37; BTC 206 +59.7R PF 1.36.
    Win rate ~22%, 17-loss streaks possible. Paper-trade only."""
    for name, sym, kind in (("XAUUSD", "GC=F", "metal"), ("BTCUSD", "BTC-USD", "crypto")):
        tf = "1h"
        interval, period, bar_sec, _, _ = TIMEFRAMES[tf]
        data = fetch(interval, period, [sym])
        if sym not in data:
            continue
        d = to_arrays(data[sym], bar_sec, now)
        t, h, l, c = d["t"], d["h"], d["l"], d["c"]
        if len(t) < 120:
            continue
        e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
        ks = state["keys"].setdefault(f"PULLBACK|{name}|1h", {})
        i = len(t) - 1
        tr = ks.get("trade")
        if tr:
            for k in range(len(t)):
                if int(t[k]) <= tr["bar"]:
                    continue
                hit = None
                if tr["side"] > 0:
                    if l[k] <= tr["sl"]: hit = ("SL HIT", tr["sl"], -1.0)
                    elif h[k] >= tr["tp"]: hit = ("TP HIT", tr["tp"], 5.0)
                else:
                    if h[k] >= tr["sl"]: hit = ("SL HIT", tr["sl"], -1.0)
                    elif l[k] <= tr["tp"]: hit = ("TP HIT", tr["tp"], 5.0)
                if hit:
                    label, px, r = hit
                    word = "BUY" if tr["side"] > 0 else "SELL"
                    outbox.append((int(t[k]) + bar_sec, name, tf, "PULLBACK-EXIT",
                        f"[PULLBACK 5R] {label} {name} ({tf} \u00b7 pullback setup)\n"
                        f"{word} entry {fmt(tr['entry'])} closed at {fmt(px)}.\n"
                        f"Result: {r:+.1f}R (before costs)"
                        + spot_block(name, {"Entry": tr['entry'], "Exit": px}, gaps)))
                    ks["trade"] = None
                    break
            if ks.get("trade"):
                continue
        if int(t[i]) <= ks.get("last_bar", 0):
            continue
        ks["last_bar"] = int(t[i])
        side = 0
        if e9[i] > e21[i] > e50[i] and e21[i] > e21[i-5] and l[i-1] <= e21[i-1] * 1.002 and c[i] > e9[i]:
            side = 1
        elif e9[i] < e21[i] < e50[i] and e21[i] < e21[i-5] and h[i-1] >= e21[i-1] * 0.998 and c[i] < e9[i]:
            side = -1
        if side == 0:
            continue
        entry = float(c[i])
        sl = float(min(l[i-2:i+1])) if side > 0 else float(max(h[i-2:i+1]))
        risk = abs(entry - sl)
        if risk <= 0:
            continue
        tp = entry + side * 5 * risk
        ks["trade"] = {"side": side, "entry": entry, "sl": sl, "tp": tp, "bar": int(t[i])}
        word = "BUY" if side > 0 else "SELL"
        outbox.append((int(t[i]) + bar_sec, name, tf, "PULLBACK",
            f"[PULLBACK 5R] {word} {name} ({tf} \u00b7 pullback setup)\n"
            f"Entry ~{fmt(entry)}\nSL {fmt(sl)}\nTarget {fmt(tp)} (5R)\n"
            f"Trend me 21 EMA pullback ke baad 9 EMA reclaim. Win rate ~22% hai, "
            f"lagatar losses aayenge — chhota risk rakho.\n"
            f"Next alert only on TP or SL hit. Paper-trade only. Not financial advice."
            + spot_block(name, {"Entry ~": entry, "SL": sl, "Target": tp}, gaps)))

# ───────────────────── Shaakuni OB 1H (gold + BTC) ─────────────────────
def _atr(h, l, c, n=14):
    import math
    out=[None]*len(c); trs=[]
    for i in range(len(c)):
        if i==0: tr=h[i]-l[i]
        else: tr=max(h[i]-l[i], abs(h[i]-c[i-1]), abs(l[i]-c[i-1]))
        trs.append(tr)
        if i>=n:
            out[i]=sum(trs[i-n+1:i+1])/n if out[i-1] is None else (out[i-1]*(n-1)+tr)/n
    return out

def check_shaakuni(state, now, today, outbox, gaps):
    """[SHAAKUNI OB] Fresh order block (swing break + 0.7 ATR impulse, Pine v1.4.0
    logic), entry on first touch of zone, SL beyond zone, target 2R, 1H.
    Backtest ~1yr: gold 195 trades +22.4R PF 1.18; BTC 201 +27.3R PF 1.21.
    Win rate ~40%. Paper-trade only."""
    for name, sym in (("XAUUSD", "GC=F"), ("BTCUSD", "BTC-USD")):
        tf="1h"; interval, period, bar_sec, _, _ = TIMEFRAMES[tf]
        data=fetch(interval, period, [sym])
        if sym not in data: continue
        d=to_arrays(data[sym], bar_sec, now)
        t,o,h,l,c=d["t"],d["o"],d["h"],d["l"],d["c"]
        if len(t)<120: continue
        ks=state["keys"].setdefault(f"SHAAKUNI|{name}|1h", {})
        zones=ks.setdefault("zones", [])
        # exit check
        tr=ks.get("trade")
        if tr:
            for k in range(len(t)):
                if int(t[k])<=tr["bar"]: continue
                hit=None
                if tr["side"]>0:
                    if l[k]<=tr["sl"]: hit=("SL HIT",tr["sl"],-1.0)
                    elif h[k]>=tr["tp"]: hit=("TP HIT",tr["tp"],2.0)
                else:
                    if h[k]>=tr["sl"]: hit=("SL HIT",tr["sl"],-1.0)
                    elif l[k]<=tr["tp"]: hit=("TP HIT",tr["tp"],2.0)
                if hit:
                    label,px,r=hit; word="BUY" if tr["side"]>0 else "SELL"
                    outbox.append((int(t[k])+bar_sec,name,tf,"SHAAKUNI-EXIT",
                        f"[SHAAKUNI OB] {label} {name} ({tf} \u00b7 order block)\n"
                        f"{word} entry {fmt(tr['entry'])} closed at {fmt(px)}.\n"
                        f"Result: {r:+.1f}R (before costs)"
                        + spot_block(name, {"Entry":tr['entry'],"Exit":px}, gaps)))
                    ks["trade"]=None; break
        # detect new zones on latest closed bar only
        i=len(t)-1
        if int(t[i])>ks.get("last_bar",0):
            ks["last_bar"]=int(t[i])
            a=_atr(h,l,c)
            if a[i]:
                # bull
                hh=float(h[i-1]); hOff=1
                for k in range(2,11):
                    if h[i-k]>hh: hh=float(h[i-k]); hOff=k
                if c[i]>hh and hOff>=3:
                    mnOff=1; mnLow=float(l[i-1])
                    for k in range(2,hOff):
                        if l[i-k]<mnLow: mnLow=float(l[i-k]); mnOff=k
                    dOff=-1
                    for k in range(0,mnOff):
                        oo=mnOff-1-k
                        if c[i-oo]>o[i-oo] and (c[i-oo]-o[i-oo])>=a[i]*0.7: dOff=oo; break
                    if dOff>=0:
                        obOff=mnOff
                        for j in range(dOff+1,mnOff+1):
                            if c[i-j]<o[i-j]: obOff=j; break
                        fresh=all(l[i-k]>h[i-obOff] for k in range(0,obOff-1)) if obOff>=2 else True
                        if fresh and ks.get("last_bull")!=int(t[i-obOff]):
                            ks["last_bull"]=int(t[i-obOff])
                            zones.append({"side":1,"top":float(h[i-obOff]),"bot":float(l[i-obOff]),"created":int(t[i])})
                ll=float(l[i-1]); lOff=1
                for k in range(2,11):
                    if l[i-k]<ll: ll=float(l[i-k]); lOff=k
                if c[i]<ll and lOff>=3:
                    mxOff=1; mxHigh=float(h[i-1])
                    for k in range(2,lOff):
                        if h[i-k]>mxHigh: mxHigh=float(h[i-k]); mxOff=k
                    dOff=-1
                    for k in range(0,mxOff):
                        oo=mxOff-1-k
                        if c[i-oo]<o[i-oo] and (o[i-oo]-c[i-oo])>=a[i]*0.7: dOff=oo; break
                    if dOff>=0:
                        obOff=mxOff
                        for j in range(dOff+1,mxOff+1):
                            if c[i-j]>o[i-j]: obOff=j; break
                        fresh=all(h[i-k]<l[i-obOff] for k in range(0,obOff-1)) if obOff>=2 else True
                        if fresh and ks.get("last_bear")!=int(t[i-obOff]):
                            ks["last_bear"]=int(t[i-obOff])
                            zones.append({"side":-1,"top":float(h[i-obOff]),"bot":float(l[i-obOff]),"created":int(t[i])})
            ks["zones"]=zones[-30:]
        # entry: first touch of a fresh zone on latest bar, no open trade
        if ks.get("trade"): continue
        for z in list(ks.get("zones",[])):
            if z["created"]>=int(t[i]): continue
            if h[i]>=z["bot"] and l[i]<=z["top"]:
                ks["zones"].remove(z)
                side=z["side"]
                entry=float(z["top"]) if side>0 else float(z["bot"])
                sl=float(z["bot"]) if side>0 else float(z["top"])
                risk=abs(entry-sl)
                if risk<=0: continue
                tp=entry+side*2*risk
                ks["trade"]={"side":side,"entry":entry,"sl":sl,"tp":tp,"bar":int(t[i])}
                word="BUY" if side>0 else "SELL"
                outbox.append((int(t[i])+bar_sec,name,tf,"SHAAKUNI",
                    f"[SHAAKUNI OB] {word} {name} ({tf} \u00b7 order block)\n"
                    f"Entry ~{fmt(entry)}\nSL {fmt(sl)}\nTarget {fmt(tp)} (2R)\n"
                    f"Fresh order block touch hua. Win rate ~40% hai, chhota risk rakho.\n"
                    f"Next alert only on TP or SL hit. Paper-trade only. Not financial advice."
                    + spot_block(name, {"Entry ~":entry,"SL":sl,"Target":tp}, gaps)))
                break


def main():
    now = int(time.time())
    today = (now + IST) // 86400
    state = load_state()
    first = not state["keys"]
    guard = state.setdefault("guard", {})
    if guard.get("day") != today:
        guard.clear()
        guard["day"] = today
    wanted = [x.strip() for x in os.environ.get("EMA_TIMEFRAMES", DEFAULT_TIMEFRAMES).split(",")
              if x.strip() in TIMEFRAMES]
    gaps = smooth_gaps(state, spot_gaps())
    outbox, errors = [], []
    for tf in wanted:
        interval, period, bar_sec, _, _ = TIMEFRAMES[tf]
        data = fetch(interval, period, [s for s, _ in ASSETS.values()])
        for name, (sym, kind) in ASSETS.items():
            key = f"{name}|{tf}"
            if sym not in data:
                errors.append(key)
                continue
            try:
                manage(name, kind, tf, to_arrays(data[sym], bar_sec, now),
                       state["keys"].setdefault(key, {}), guard, today, now, gaps, outbox)
            except Exception as e:
                print(f"{key} failed: {e}", file=sys.stderr)
                errors.append(key)

    try:
        check_5ema(state, now, today, outbox, gaps)
    except Exception as e:
        print(f"5EMA check failed: {e}", file=sys.stderr)
    try:
        check_921(state, now, today, outbox, gaps)
    except Exception as e:
        print(f"9/21 swing check failed: {e}", file=sys.stderr)
    try:
        check_pullback(state, now, today, outbox, gaps)
    except Exception as e:
        print(f"pullback check failed: {e}", file=sys.stderr)
    try:
        check_shaakuni(state, now, today, outbox, gaps)
    except Exception as e:
        print(f"shaakuni check failed: {e}", file=sys.stderr)
    for ts, name, tf, ev, text in sorted(outbox, key=lambda e: e[0]):
        if send(text):
            log_row(ts, name, tf, ev, text)
            state["sent_since_heartbeat"] = state.get("sent_since_heartbeat", 0) + 1

    save_state(state)
    today_ist = datetime.fromtimestamp(now + IST, tz=timezone.utc)
    if (not first and today_ist.hour >= HEARTBEAT_HOUR_IST
            and state.get("last_heartbeat") != today_ist.strftime("%Y-%m-%d")):
        open_lines = []
        for key, ks in sorted(state["keys"].items()):
            tr = ks.get("trade")
            if not tr:
                continue
            parts = key.split("|")
            name, tf = parts[-2], parts[-1]
            word = "LONG" if tr["side"] > 0 else "SHORT"
            if tr.get("filled"):
                open_lines.append(f"{name} {tf}: {word} from {fmt(tr['entry'])}, SL {fmt(tr['sl'])}, target {fmt(tr['tp'])}")
            else:
                open_lines.append(f"{name} {tf}: {word} signal waiting to fill")
        msg = (f"EMA 9/15 alerts running ({today_ist.strftime('%d %b')}).\n"
               f"Timeframes: {', '.join(wanted)}\n"
               f"Alerts since last check-in: {state.get('sent_since_heartbeat', 0)}\n"
               + ("Open trades:\n" + "\n".join(open_lines) if open_lines else "No open trades.")
               + "".join(f"\n{n} futures-spot gap {g:+.2f}" for n, g in gaps.items())
               + (f"\nData problems: {', '.join(errors)}" if errors else ""))
        if send(msg):
            state["last_heartbeat"] = today_ist.strftime("%Y-%m-%d")
            state["sent_since_heartbeat"] = 0

    if first:
        send("EMA 9/15 alerts started.\nWatching: " + ", ".join(ASSETS) + " on " + ", ".join(wanted)
                  + f"\nStop: 5-candle swing or 1 ATR. Target: {TARGET_R:g}R.")
    save_state(state)
    if errors:
        print("Data unavailable for: " + ", ".join(errors), file=sys.stderr)


if __name__ == "__main__":
    main()
