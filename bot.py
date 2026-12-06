"""
Gold 5m SCALPING signal bot -> Telegram.
Strategy: pullback to EMA20 in the trend direction, confirmed by
Stoch RSI momentum + a reversal candle pattern.
Stateless: designed to run once every 5 minutes (GitHub Actions).
"""
import os
import sys
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import yfinance as yf

# ---------------- settings ----------------
SYMBOL = os.getenv("SYMBOL", "GC=F")   # COMEX gold futures (close to XAUUSD)
EMA_FAST, EMA_SLOW = 20, 50
SLOPE_BARS = 3          # EMAs must be rising/falling over this many bars
PB_LOOKBACK = 4         # pullback must touch EMA20 within the last N bars
TOUCH_ATR = 0.25        # "touch" = within 0.25 * ATR of EMA20
RSI_LEN, STOCH_LEN, K_SMOOTH, D_SMOOTH = 14, 14, 3, 3
STOCH_LOW, STOCH_HIGH = 20, 80
STOCH_LOOKBACK = 6      # Stoch must have been in the extreme zone within N bars
CROSS_LOOKBACK = 3      # K/D cross within the last N bars
ATR_LEN = 14
SL_BUFFER = 0.5         # $ beyond the confirmation candle
MIN_RISK, MAX_RISK = 1.5, 4.0   # skip trades whose stop is outside this range ($)
RR = 1.5
COOLDOWN = 6            # candles between signals (30 min)
MAX_TRADES_DAY = 3
SESSION_START, SESSION_END = 12, 17   # UTC (London/New York overlap)
MAX_AGE_MIN = 6         # only alert if the signal candle closed < 6 min ago
ACCOUNT_USD, RISK_PCT = 100.0, 1.0    # for the suggested cent-lot size

TOKEN = os.getenv("TG_TOKEN", "")
CHAT_ID = os.getenv("TG_CHAT_ID", "")
FORCE_TEST = os.getenv("FORCE_TEST", "0") == "1"


# ---------------- helpers ----------------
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


def stoch_rsi(close: pd.Series):
    r = calc_rsi(close, RSI_LEN)
    lo = r.rolling(STOCH_LEN).min()
    hi = r.rolling(STOCH_LEN).max()
    raw = 100 * (r - lo) / (hi - lo)
    k = raw.rolling(K_SMOOTH).mean()
    d = k.rolling(D_SMOOTH).mean()
    return k, d


# ---------------- strategy ----------------
def analyze(df: pd.DataFrame):
    d = df.copy()
    o, h, l, c = d["open"], d["high"], d["low"], d["close"]

    d["ema20"] = c.ewm(span=EMA_FAST, adjust=False).mean()
    d["ema50"] = c.ewm(span=EMA_SLOW, adjust=False).mean()
    d["atr"] = calc_atr(d, ATR_LEN)
    d["k"], d["d"] = stoch_rsi(c)

    # 1) trend
    up = ((d["ema20"] > d["ema50"]) & (d["ema20"] > d["ema20"].shift(SLOPE_BARS))
          & (d["ema50"] > d["ema50"].shift(SLOPE_BARS)) & (c > d["ema50"]))
    dn = ((d["ema20"] < d["ema50"]) & (d["ema20"] < d["ema20"].shift(SLOPE_BARS))
          & (d["ema50"] < d["ema50"].shift(SLOPE_BARS)) & (c < d["ema50"]))

    # 2) pullback touched EMA20 recently
    tol = TOUCH_ATR * d["atr"]
    touch_l = ((l - d["ema20"]) <= tol).astype(float).rolling(PB_LOOKBACK).max() > 0
    touch_s = ((d["ema20"] - h) <= tol).astype(float).rolling(PB_LOOKBACK).max() > 0

    # 3) Stoch RSI momentum
    k, dd = d["k"], d["d"]
    x_up = ((k > dd) & (k.shift() <= dd.shift())).astype(float)
    x_dn = ((k < dd) & (k.shift() >= dd.shift())).astype(float)
    mom_l = ((k.rolling(STOCH_LOOKBACK).min() < STOCH_LOW)
             & (x_up.rolling(CROSS_LOOKBACK).max() > 0) & (k > dd))
    mom_s = ((k.rolling(STOCH_LOOKBACK).max() > STOCH_HIGH)
             & (x_dn.rolling(CROSS_LOOKBACK).max() > 0) & (k < dd))

    # 4) candle patterns on the confirmation candle
    body = (c - o).abs()
    rng = h - l
    lower = pd.concat([o, c], axis=1).min(axis=1) - l
    upper = h - pd.concat([o, c], axis=1).max(axis=1)
    d["p_engulf_l"] = ((c > o) & (c.shift() < o.shift())
                       & (c >= o.shift()) & (o <= c.shift()))
    d["p_engulf_s"] = ((c < o) & (c.shift() > o.shift())
                       & (c <= o.shift()) & (o >= c.shift()))
    d["p_hammer"] = (rng > 0) & (lower >= 2 * body) & (upper <= body) & (c > o)
    d["p_star"] = (rng > 0) & (upper >= 2 * body) & (lower <= body) & (c < o)
    pat_l = (d["p_engulf_l"] | d["p_hammer"]) & (c > d["ema20"])
    pat_s = (d["p_engulf_s"] | d["p_star"]) & (c < d["ema20"])

    # 5) stop distance filter
    d["sl_l"] = l - SL_BUFFER
    d["sl_s"] = h + SL_BUFFER
    risk_l = c - d["sl_l"]
    risk_s = d["sl_s"] - c
    ok_l = risk_l.between(MIN_RISK, MAX_RISK)
    ok_s = risk_s.between(MIN_RISK, MAX_RISK)

    hour = d.index.hour
    in_sess = (hour >= SESSION_START) & (hour < SESSION_END)

    long_ok = (up & touch_l & mom_l & pat_l & ok_l & in_sess).values
    short_ok = (dn & touch_s & mom_s & pat_s & ok_s & in_sess).values

    # cooldown + max trades per day
    signals = [0] * len(d)
    last = -10**9
    per_day = {}
    for i in range(len(d)):
        if i - last < COOLDOWN:
            continue
        day = d.index[i].date()
        if per_day.get(day, 0) >= MAX_TRADES_DAY:
            continue
        if long_ok[i]:
            side = 1
        elif short_ok[i]:
            side = -1
        else:
            continue
        signals[i] = side
        last = i
        per_day[day] = per_day.get(day, 0) + 1
    return d, signals


def build_message(d: pd.DataFrame, i: int, side: int) -> str:
    row = d.iloc[i]
    price = float(row["close"])
    if side == 1:
        sl = float(row["sl_l"])
        risk = price - sl
        tp = price + risk * RR
        icon, name = "🟢", "BUY شراء"
        pats = []
        if row["p_engulf_l"]:
            pats.append("ابتلاعية صاعدة")
        if row["p_hammer"]:
            pats.append("مطرقة")
        be = price + risk
    else:
        sl = float(row["sl_s"])
        risk = sl - price
        tp = price - risk * RR
        icon, name = "🔴", "SELL بيع"
        pats = []
        if row["p_engulf_s"]:
            pats.append("ابتلاعية هابطة")
        if row["p_star"]:
            pats.append("شهاب (Shooting Star)")
        be = price - risk
    risk_usd = ACCOUNT_USD * RISK_PCT / 100
    lot = max(0.01, int(risk_usd / risk * 100) / 100)
    return (
        f"{icon} {name} سكالبينج ذهب (5 دقائق)\n"
        f"النموذج: {' + '.join(pats) if pats else '-'}\n"
        f"الدخول التقريبي: {price:.2f}\n"
        f"الوقف: {sl:.2f} (مسافة {risk:.1f}$)\n"
        f"الهدف: {tp:.2f} (مسافة {risk * RR:.1f}$ = {RR:g}R)\n"
        f"انقل الوقف للدخول عند: {be:.2f}\n"
        f"Stoch RSI: K {row['k']:.0f} / D {row['d']:.0f}\n"
        f"اللوت المقترح (سنت، مخاطرة {RISK_PCT:g}% من {ACCOUNT_USD:g}$): {lot:.2f} "
        f"- تأكد من مواصفات العقد\n\n"
        f"⚠️ قبل الدخول: تأكد إن السبريد صغير (أقل من 10% من مسافة الوقف)، "
        f"ومفيش أخبار أمريكية كبيرة قريبة. السعر من العقود الآجلة ({SYMBOL}) "
        f"وقد يختلف عن XAUUSD، فطبّق المسافات على سعرك الفعلي. "
        f"لو خسرت صفقتين ورا بعض، وقّف لباقي اليوم. ليست توصية مالية."
    )


def main() -> int:
    now = datetime.now(timezone.utc)
    df = fetch("5m", "5d")
    df = df[df.index + timedelta(minutes=5) <= now]  # drop forming candle
    d, signals = analyze(df)

    i = len(d) - 1
    row = d.iloc[i]
    bar_close_time = d.index[i] + timedelta(minutes=5)
    age_min = (now - bar_close_time).total_seconds() / 60
    trend = ("صاعد" if row["ema20"] > row["ema50"]
             else "هابط" if row["ema20"] < row["ema50"] else "محايد")

    if FORCE_TEST:
        send(f"✅ البوت (سكالبينج) شغال\nآخر سعر {SYMBOL}: {row['close']:.2f}\n"
             f"اتجاه EMA: {trend}\nStoch RSI K: {row['k']:.0f}\n"
             f"عمر آخر شمعة: {age_min:.0f} دقيقة")
        return 0

    if age_min > MAX_AGE_MIN:
        print(f"Last candle is {age_min:.0f} min old (market closed/stale). Skip.")
        return 0

    if signals[i] == 0:
        print("No signal.")
        return 0

    send(build_message(d, i, signals[i]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print("ERROR:", repr(e))
        sys.exit(1)
