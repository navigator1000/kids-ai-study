#!/usr/bin/env python3
"""価格データ取得（日足）。

BTC / ETH : data-api.binance.vision（Binance公開データ、日足は日本時間9:00に確定）
Gold      : query1.finance.yahoo.com（GC=F 金先物）
未確定の足（進行中の足）は取り除いて返す。
"""
import json
import sys
import os
import time
import urllib.request
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}


def _get(url):
    for k in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except Exception:
            if k == 2:
                raise
            time.sleep(2)


def binance_daily(symbol):
    rows, end = [], None
    while True:
        url = f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}&interval=1d&limit=1000"
        if end:
            url += f"&endTime={end}"
        d = _get(url)
        rows = d + rows
        if len(d) < 1000:
            break
        end = d[0][0] - 1
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 6]]
    df.columns = ["t", "open", "high", "low", "close", "close_time"]
    df = df.drop_duplicates("t")
    now_ms = time.time() * 1000
    df = df[df["close_time"].astype(float) < now_ms]          # 確定足のみ
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    return df.set_index("t")[["open", "high", "low", "close"]].astype(float)


def gold_daily():
    return yahoo_daily("GC=F")


def yahoo_daily(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           "?period1=946684800&period2=4102444800&interval=1d")
    r = _get(url)["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    df = pd.DataFrame({k: q[k] for k in ["open", "high", "low", "close"]},
                      index=pd.to_datetime(r["timestamp"], unit="s")).dropna()
    # 足の日付＝取引日。先物は米東部18時に翌取引日が始まるため、
    # 現在の取引日の足（進行中）を取り除く。
    df.index = (df.index + pd.Timedelta(hours=2)).normalize()
    now_et = datetime.now(ZoneInfo("America/New_York"))
    current_trade_date = pd.Timestamp((now_et + timedelta(hours=6)).date())
    df = df[df.index < current_trade_date]
    return df[~df.index.duplicated(keep="last")]


def binance_klines(symbol, interval="1h", start="2017-08-01"):
    """Binanceの足を古い順に全期間取得（確定足のみ）。"""
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    rows = []
    while True:
        d = _get(f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}"
                 f"&interval={interval}&limit=1000&startTime={start_ms}")
        if not d:
            break
        rows += d
        if len(d) < 1000:
            break
        start_ms = d[-1][0] + 1
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 6]]
    df.columns = ["t", "open", "high", "low", "close", "close_time"]
    df = df.drop_duplicates("t")
    df = df[df["close_time"].astype(float) < time.time() * 1000]
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    return df.set_index("t")[["open", "high", "low", "close"]].astype(float)


def binance_klines_full(symbol, interval="15m", start="2017-08-01"):
    """Binanceの足を古い順に全期間取得（確定足のみ）。出来高・売買代金・取引回数・成行の買いの出来高も残す。"""
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    rows = []
    while True:
        d = _get(f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}"
                 f"&interval={interval}&limit=1000&startTime={start_ms}")
        if not d:
            break
        rows += d
        if len(d) < 1000:
            break
        start_ms = d[-1][0] + 1
    return _klines_frame(rows)


def _klines_frame(rows):
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
    df.columns = ["t", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy"]
    df = df.drop_duplicates("t").sort_values("t")
    df = df[df["close_time"].astype(float) < time.time() * 1000]
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    return df.set_index("t")[["open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy"]].astype(float)


def binance_klines_fast(symbol, interval="1m", start="2024-01-01", end=None, workers=12):
    """binance_klines_full と同じ表を、期間を1000本ずつに分けて同時に取る（1回の問い合わせが遅い時の1分足など）。
    end（その時刻の前まで）を省くと今まで。1000本ごとに数字の配列にしてから集めるので、何年分でもメモリは小さい。"""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    step = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000}[interval] * 1000
    s0 = int(pd.Timestamp(start).timestamp() * 1000)
    e0 = int(pd.Timestamp(end).timestamp() * 1000) if end else int(time.time() * 1000)

    def one(t):
        d = _get(f"https://data-api.binance.vision/api/v3/klines?symbol={symbol}"
                 f"&interval={interval}&limit=1000&startTime={t}&endTime={min(t + step, e0) - 1}")
        return np.array([r[:10] for r in d], dtype=float).reshape(-1, 10)

    with ThreadPoolExecutor(workers) as ex:
        return _klines_frame(np.vstack(list(ex.map(one, range(s0, e0, step)))))


def load_all(cache_dir=None):
    out = {}
    for name, fn in (("BTC", lambda: binance_daily("BTCUSDT")),
                     ("ETH", lambda: binance_daily("ETHUSDT")),
                     ("Gold", gold_daily)):
        path = os.path.join(cache_dir, f"{name}.csv") if cache_dir else None
        if path and os.path.exists(path) and time.time() - os.path.getmtime(path) < 6 * 3600:
            out[name] = pd.read_csv(path, index_col=0, parse_dates=True)
            continue
        df = fn()
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            df.to_csv(path)
        out[name] = df
    return out


if __name__ == "__main__" and len(sys.argv) >= 4 and sys.argv[1] in ("klines", "klines_fast"):
    # 使い方: python3 project/tools/marketdata.py klines <銘柄（BTCUSDT）> <保存先のCSV> [足（15m）]
    #         python3 project/tools/marketdata.py klines_fast <銘柄> <保存先のCSV> <足（1m）> <始まりの日（2024-01-01）> [終わりの日（その前まで）]
    if sys.argv[1] == "klines":
        df = binance_klines_full(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else "15m")
    else:
        df = binance_klines_fast(sys.argv[2], sys.argv[4], sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else None)
    df.to_csv(sys.argv[3])
    print("DONE", sys.argv[2], len(df), df.index[0], df.index[-1])
