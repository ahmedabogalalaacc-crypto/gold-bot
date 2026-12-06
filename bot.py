"""
Gold 5m signal bot -> Telegram.
Same rules as the Pine Script indicator:
  - trend filter: 1h close vs 1h EMA50 (previous closed 1h bar)
  - entry: EMA9/EMA21 cross in trend direction + RSI filter
  - SL = ATR * 1.5, TP = 2R
Stateless: designed to run once every 5 minutes (GitHub Actions).
"""
import os
import sys
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import yfinance as yf

SYMBOL = os.getenv("SYMBOL", "GC=F")  # COMEX gold futures (close to XAUUSD)
HTF_EMA = 50
FAST, SLOW = 9, 21
RSI_LEN, ATR_LEN = 14, 14
ATR_MULT, RR = 1.5, 2.0
COOLDOWN = 12
RSI_LONG = (50, 70)
RSI_SHORT = (30, 50)
SESSION_START = int(os.getenv("SESSION_START_UTC", "7"))   # London open
SESSION_END = int(os.getenv("SESSION_END_UTC", "20"))      # NY afternoon
MAX_AGE_MIN = 6   # only alert if the signal candle closed < 6 min ago

TOKEN = os.getenv("TG_TOKEN", "")
CHAT_ID = os.getenv("TG_CHAT_ID", "")
FORCE_TEST = os.getenv("FORCE_TEST", "0") == "1"


def send(text: str) -> None:
    if not TOKEN or not CHAT_ID:
        print("Missing TG_TOKEN / TG_CHAT_ID")
        print(text)
        return
    r = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": text},
        timeout=20,
    )
    r.raise_for_status()


def fetch(interval: str, period: str) -> pd.DataFrame:
    df = yf.download(SYMBOL, period=period, interval=interval,
                     progress=False, auto_adjust=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data for {SYMBOL} {interval}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df[["open", "high", "low", "close"]].dropna()


def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1 / n, adjust=False).mean()


def calc_rsi(close: pd.Series, n: int) -> pd.Series:
    d = close.diff()
    up = rma(d.clip(lower=0), n)
    dn = rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + up / dn)


def calc_atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def main() -> int:
    now = datetime.now(timezone.utc)

    df = fetch("5m", "5d")
    df = df[df.index + timedelta(minutes=5) <= now]  # drop forming candle
    h = fetch("1h", "1mo")

    df["fast"] = df["close"].ewm(span=FAST, adjust=False).mean()
    df["slow"] = df["close"].ewm(span=SLOW, adjust=False).mean()
    df["rsi"] = calc_rsi(df["close"], RSI_LEN)
    df["atr"] = calc_atr(df, ATR_LEN)

    # higher-timeframe trend from the previous CLOSED 1h bar (no repaint)
    htf = pd.DataFrame({
        "hclose": h["close"].shift(1),
        "hema": h["close"].ewm(span=HTF_EMA, adjust=False).mean().shift(1),
    })
    htf = (htf.reindex(df.index.union(htf.index)).sort_index().ffill()
              .reindex(df.index))
    df["trend_up"] = htf["hclose"] > htf["hema"]
    df["trend_dn"] = htf["hclose"] < htf["hema"]

    hour = df.index.hour
    df["in_sess"] = (hour >= SESSION_START) & (hour < SESSION_END)

    cross_up = (df["fast"] > df["slow"]) & (df["fast"].shift() <= df["slow"].shift())
    cross_dn = (df["fast"] < df["slow"]) & (df["fast"].shift() >= df["slow"].shift())
    long_raw = (df["trend_up"] & cross_up & df["in_sess"]
                & df["rsi"].between(*RSI_LONG))
    short_raw = (df["trend_dn"] & cross_dn & df["in_sess"]
                 & df["rsi"].between(*RSI_SHORT))

    # apply cooldown like the Pine script does
    signals = [0] * len(df)
    last = -10**9
    for i in range(1, len(df)):
        if i - last < COOLDOWN:
            continue
        if long_raw.iloc[i]:
            signals[i], last = 1, i
        elif short_raw.iloc[i]:
            signals[i], last = -1, i

    row = df.iloc[-1]
    bar_close_time = df.index[-1] + timedelta(minutes=5)
    age_min = (now - bar_close_time).total_seconds() / 60
    trend = "صاعد" if row["trend_up"] else "هابط" if row["trend_dn"] else "محايد"

    if FORCE_TEST:
        send(f"✅ البوت شغال\nآخر سعر {SYMBOL}: {row['close']:.2f}\n"
             f"اتجاه الساعة: {trend}\nRSI: {row['rsi']:.1f}\n"
             f"عمر آخر شمعة: {age_min:.0f} دقيقة")
        return 0

    if age_min > MAX_AGE_MIN:
        print(f"Last candle is {age_min:.0f} min old (market closed/stale). Skip.")
        return 0

    sig = signals[-1]
    if sig == 0:
        print("No signal.")
        return 0

    price = float(row["close"])
    risk = float(row["atr"]) * ATR_MULT
    if sig == 1:
        sl, tp, side, icon = price - risk, price + risk * RR, "BUY شراء", "🟢"
    else:
        sl, tp, side, icon = price + risk, price - risk * RR, "SELL بيع", "🔴"

    send(
        f"{icon} {side} ذهب (5 دقائق)\n"
        f"الدخول التقريبي: {price:.2f}\n"
        f"الوقف: {sl:.2f}\n"
        f"الهدف: {tp:.2f}\n"
        f"المسافة: وقف {risk:.1f}$ | هدف {risk * RR:.1f}$ (R:R 1:{RR:g})\n"
        f"RSI: {row['rsi']:.1f} | اتجاه الساعة: {trend}\n\n"
        f"⚠️ السعر من العقود الآجلة ({SYMBOL}) وقد يختلف عن XAUUSD عند وسيطك. "
        f"طبّق المسافات على سعر الدخول الفعلي عندك. ليست توصية مالية."
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # keep the workflow log readable
        print("ERROR:", repr(e))
        sys.exit(1)
