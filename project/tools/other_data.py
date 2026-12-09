#!/usr/bin/env python3
"""Binance 以外の公開データを取り、キャッシュに CSV でまとめる（新しいロジックの候補 YD01〜YD05 用）。

・coinbase(coin)：コインベース（ドル建て）の1時間足。api.exchange.coinbase.com（300本ずつ）
・upbit(coin)：韓国のアップビット（ウォン建て）の1時間足。api.upbit.com（200本ずつ）
・usdkrw()：ドル・ウォンの日足（Yahoo Finance の KRW=X）
・fng()：恐怖と強欲指数（日ごと、2018年2月〜）。api.alternative.me
・dvol(coin)：Deribit のオプションが予想する値動き（DVOL、1時間ごと、2021年3月〜）。www.deribit.com
・usdt()：USDT の発行残高（日ごと）。stablecoins.llama.fi
時刻はすべて UTC。キャッシュに CSV があれば取りに行かない。
使い方（前もって取っておく時）: python3 -I project/tools/other_data.py <キャッシュ>
"""
import json
import os
import sys
import time
import urllib.request

import pandas as pd

START, END = pd.Timestamp("2020-09-01"), pd.Timestamp("2026-11-26")
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


def _json(url, tries=5):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def coinbase(cache, coin):
    p = os.path.join(cache, f"{coin}_coinbase_1h.csv")
    if not os.path.exists(p):
        rows, t = [], START
        while t < END:
            t2 = min(t + pd.Timedelta(hours=300), END)
            d = _json(f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity=3600"
                      f"&start={t:%Y-%m-%dT%H:%M:%SZ}&end={t2:%Y-%m-%dT%H:%M:%SZ}")
            rows += d
            t = t2
            time.sleep(0.15)
        df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"], unit="s")
        df = df.drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  コインベース {coin}-USD：{len(df):,}本", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")


def upbit(cache, coin):
    p = os.path.join(cache, f"{coin}_upbit_1h.csv")
    if not os.path.exists(p):
        rows, t = [], END
        while t > START:
            d = _json(f"https://api.upbit.com/v1/candles/minutes/60?market=KRW-{coin}&count=200&to={t:%Y-%m-%dT%H:%M:%SZ}")
            if not d:
                break
            rows += d
            t = pd.Timestamp(d[-1]["candle_date_time_utc"])
            time.sleep(0.12)
        df = pd.DataFrame(rows)
        df = pd.DataFrame(dict(t=pd.to_datetime(df["candle_date_time_utc"]), open=df["opening_price"], high=df["high_price"],
                               low=df["low_price"], close=df["trade_price"], value=df["candle_acc_trade_price"]))
        df = df.drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  アップビット KRW-{coin}：{len(df):,}本", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")


def usdkrw(cache):
    p = os.path.join(cache, "USDKRW.csv")
    if not os.path.exists(p):
        a, b = int(START.timestamp()), int(END.timestamp())
        d = _json(f"https://query1.finance.yahoo.com/v8/finance/chart/KRW=X?period1={a}&period2={b}&interval=1d")
        r = d["chart"]["result"][0]
        df = pd.DataFrame(dict(t=pd.to_datetime(r["timestamp"], unit="s").normalize(), close=r["indicators"]["quote"][0]["close"]))
        df = df.dropna().drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  ドル・ウォン：{len(df):,}日", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")["close"]


def fng(cache):
    p = os.path.join(cache, "FNG.csv")
    if not os.path.exists(p):
        d = _json("https://api.alternative.me/fng/?limit=0&format=json")["data"]
        df = pd.DataFrame(dict(t=pd.to_datetime([int(v["timestamp"]) for v in d], unit="s"), value=[int(v["value"]) for v in d]))
        df = df.drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  恐怖と強欲指数：{len(df):,}日", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")["value"]


def dvol(cache, coin):
    p = os.path.join(cache, f"{coin}_dvol_1h.csv")
    if not os.path.exists(p):
        rows, end = [], int(END.timestamp() * 1000)
        st = int(pd.Timestamp("2021-01-01").timestamp() * 1000)
        while end > st:
            d = _json(f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency={coin}"
                      f"&start_timestamp={st}&end_timestamp={end}&resolution=3600")["result"]
            data = d.get("data") or []
            if not data:
                break
            rows += data
            first = min(v[0] for v in data)
            if first >= end:
                break
            end = first - 1
            time.sleep(0.15)
        df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"])
        df["t"] = pd.to_datetime(df["t"], unit="ms")
        df = df.drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  DVOL {coin}：{len(df):,}本", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")


def usdt(cache):
    p = os.path.join(cache, "USDT_supply.csv")
    if not os.path.exists(p):
        d = _json("https://stablecoins.llama.fi/stablecoincharts/all?stablecoin=1")
        df = pd.DataFrame(dict(t=pd.to_datetime([int(v["date"]) for v in d], unit="s"),
                               supply=[v.get("totalCirculatingUSD", {}).get("peggedUSD") for v in d]))
        df = df.dropna().drop_duplicates("t").sort_values("t")
        df.to_csv(p, index=False)
        print(f"  USDTの発行残高：{len(df):,}日", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")["supply"]


ALFRED_RID = {"nfp": 50, "cpi": 10, "ppi": 46, "pce": 54, "gdp": 53, "retail": 9}


def alfred_dates(cache, name):
    """米国の経済指標の発表日（ALFRED の版の日付）。季節調整の改定などの日も混ざるので、使う側で除く。"""
    p = os.path.join(cache, f"US_{name}_dates.csv")
    if not os.path.exists(p):
        req = urllib.request.Request(f"https://alfred.stlouisfed.org/release/downloaddates?rid={ALFRED_RID[name]}&ff=txt", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            txt = r.read().decode("utf-8", "replace")
        import re
        d = sorted(set(re.findall(r"^\s*(\d{4}-\d\d-\d\d)\s*$", txt, re.M)))
        pd.DataFrame(dict(date=d)).to_csv(p, index=False)
        print(f"  {name}の発表日：{len(d)}日", file=sys.stderr)
    return pd.to_datetime(pd.read_csv(p)["date"])


def yahoo_1h(cache, symbol, name):
    """Yahoo Finance の1時間足（過去730日まで）。足の時刻は始まり（UTC）。"""
    p = os.path.join(cache, f"{name}_1h_yahoo.csv")
    if not os.path.exists(p):
        d = _json(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=730d&interval=1h")["chart"]["result"][0]
        q = d["indicators"]["quote"][0]
        df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                          index=pd.to_datetime(d["timestamp"], unit="s")).dropna(subset=["close"])
        df.index.name = "t"
        df = df[~df.index.duplicated()].sort_index()
        df.to_csv(p)
        print(f"  {name}（{symbol}）の1時間足：{len(df):,}本", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"], index_col="t")


BREADTH = ("BTC ETH SOL XRP BNB DOGE ADA TRX LINK AVAX DOT LTC BCH XLM UNI ATOM ETC FIL NEAR "
           "APT ARB OP SUI INJ AAVE HBAR ICP VET ALGO SAND").split()


def daily_many(cache, coins=BREADTH):
    """Binance の現物（USDT建て）の日足の終値を、銘柄ごとの列にまとめる（市場の広がりを見るため）。"""
    p = os.path.join(cache, "breadth_daily.csv")
    if not os.path.exists(p):
        cols = {}
        for c in coins:
            rows, st = [], int(pd.Timestamp("2019-01-01").timestamp() * 1000)
            while True:
                d = _json(f"https://data-api.binance.vision/api/v3/klines?symbol={c}USDT&interval=1d&limit=1000&startTime={st}")
                if not d:
                    break
                rows += d
                if len(d) < 1000:
                    break
                st = d[-1][0] + 1
                time.sleep(0.1)
            if rows:
                s = pd.Series([float(r[4]) for r in rows], index=pd.to_datetime([r[0] for r in rows], unit="ms"))
                cols[c] = s[~s.index.duplicated()]
        df = pd.DataFrame(cols).sort_index()
        df.index.name = "t"
        df.to_csv(p)
        print(f"  日足 {len(cols)}銘柄", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"], index_col="t")


if __name__ == "__main__":
    cache = sys.argv[1]
    for c in ("BTC", "ETH"):
        coinbase(cache, c)
    fng(cache)
    usdt(cache)
    usdkrw(cache)
    for c in ("ETH", "BTC"):
        dvol(cache, c)
    for c in ("BTC", "ETH"):
        upbit(cache, c)
