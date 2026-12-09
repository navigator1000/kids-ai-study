#!/usr/bin/env python3
"""Binance の無期限先物（USDⓈ-M）の公開データを data.binance.vision から取り、キャッシュに1つのCSVにまとめる。

・metrics：5分ごとの建玉（sum_open_interest・sum_open_interest_value）、上位トレーダーのロング・ショート比率
  （count_toptrader_long_short_ratio＝口座の数・sum_toptrader_long_short_ratio＝建玉の量）、全体のロング・ショート比率
  （count_long_short_ratio）、成行の買い÷売り（sum_taker_long_short_vol_ratio）。日ごとのファイル（2021年12月〜）。
・perp：無期限先物の足（open・high・low・close・volume・quote_volume・trades・taker_buy）。月ごとのファイル＋最後の月は日ごと。
・premium：プレミアム指数の足（先物の値段が現物の指数よりどれだけ高いか）。月ごとのファイル＋最後の月は日ごと。
時刻はすべて UTC。キャッシュに CSV があれば取りに行かない。
使い方（前もって取っておく時）: python3 -I project/tools/binance_futures_data.py <キャッシュ> ETH BTC SOL
"""
import io
import os
import sys
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

BASE = "https://data.binance.vision/data/futures/um"
END = pd.Timestamp("2026-11-25")
KCOLS = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "taker_buy",
         "taker_buy_quote", "ignore"]


def _get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
    return None


def _csv(blob, header):
    z = zipfile.ZipFile(io.BytesIO(blob))
    raw = z.open(z.namelist()[0]).read()
    first = raw.split(b"\n", 1)[0]
    has_head = not first[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_head else None)
    if header is not None:                       # 見出しのあるファイルとないファイルがあるので、列の順番で名前をそろえる
        df.columns = header[:df.shape[1]]
    return df


def _fetch_all(urls, header, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        blobs = list(ex.map(_get, urls))
    parts = [_csv(b, header) for b in blobs if b]
    return parts, sum(b is None for b in blobs)


def metrics(cache, coin, start="2021-12-01", end=END):
    p = os.path.join(cache, f"{coin}_metrics.csv")
    if not os.path.exists(p):
        sym = f"{coin}USDT"
        days = pd.date_range(start, end, freq="D")
        urls = [f"{BASE}/daily/metrics/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip" for d in days]
        parts, miss = _fetch_all(urls, None)
        df = pd.concat(parts, ignore_index=True)
        df["time"] = pd.to_datetime(df["create_time"])
        df = df.drop(columns=["create_time", "symbol"]).drop_duplicates("time").sort_values("time")
        df.to_csv(p, index=False)
        print(f"  {coin}の先物のデータ（metrics）：{len(df):,}行・取れなかった日{miss}", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["time"]).set_index("time")


def _klines(cache, coin, kind, interval, start, end):
    p = os.path.join(cache, f"{coin}_{kind}_{interval}.csv")
    if not os.path.exists(p):
        sym = f"{coin}USDT"
        months = pd.date_range(start, end, freq="MS")
        last = months[-1]
        urls = [f"{BASE}/monthly/{kind}/{sym}/{interval}/{sym}-{interval}-{m:%Y-%m}.zip" for m in months[:-1]]
        urls += [f"{BASE}/daily/{kind}/{sym}/{interval}/{sym}-{interval}-{d:%Y-%m-%d}.zip" for d in pd.date_range(last, end, freq="D")]
        parts, miss = _fetch_all(urls, KCOLS)
        df = pd.concat(parts, ignore_index=True)
        ot = df["open_time"].astype("int64")
        ot = ot.where(ot < 10 ** 14, ot // 1000)          # マイクロ秒のファイルがあればミリ秒にそろえる
        df["t"] = pd.to_datetime(ot, unit="ms")
        df = df.drop_duplicates("t").sort_values("t")
        df[["t", "open", "high", "low", "close", "volume", "quote_volume", "trades", "taker_buy"]].to_csv(p, index=False)
        print(f"  {coin}の{kind}（{interval}）：{len(df):,}本・取れなかったファイル{miss}", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"]).set_index("t")


def perp(cache, coin, interval="5m", start="2020-09-01", end=END):
    return _klines(cache, coin, "klines", interval, start, end)


def premium(cache, coin, interval="5m", start="2020-09-01", end=END):
    return _klines(cache, coin, "premiumIndexKlines", interval, start, end)


def _depth_hourly(url):
    """1日分の板の深さ（約30秒ごと、今の値段から±1〜5%の範囲の量）を、1時間ごとにまとめる。"""
    blob = _get(url)
    if not blob:
        return None
    df = _csv(blob, None)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    w = df.pivot_table(index="timestamp", columns="percentage", values="notional", aggfunc="last")
    out = pd.DataFrame(index=w.index)
    for k in (1, 2, 5):
        if -k in w and k in w:
            b, a = w[-k], w[k]
            out[f"imb{k}"] = (b - a) / (b + a)         # 買い板が厚いほどプラス
    if -5 in w and 5 in w:
        out["tot5"] = w[-5] + w[5]
    h = out.resample("1h").mean()
    last = out.resample("1h").last().add_suffix("_last")
    return pd.concat([h, last], axis=1)


def book_depth(cache, coin, start="2023-01-01", end=END, workers=8):
    """無期限先物の板の深さ（bookDepth、2023年1月〜）を1時間ごとにまとめたもの。imbK は ±K% の範囲の（買い板−売り板）÷（合計）。"""
    p = os.path.join(cache, f"{coin}_bookdepth_1h.csv")
    if not os.path.exists(p):
        sym = f"{coin}USDT"
        days = pd.date_range(start, end, freq="D")
        urls = [f"{BASE}/daily/bookDepth/{sym}/{sym}-bookDepth-{d:%Y-%m-%d}.zip" for d in days]
        with ThreadPoolExecutor(workers) as ex:
            parts = list(ex.map(_depth_hourly, urls))
        miss = sum(x is None for x in parts)
        df = pd.concat([x for x in parts if x is not None]).sort_index()
        df = df[~df.index.duplicated()]
        df.index.name = "t"
        df.to_csv(p)
        print(f"  {coin}の板の深さ：{len(df):,}時間・取れなかった日{miss}", file=sys.stderr)
    return pd.read_csv(p, parse_dates=["t"], index_col="t")


if __name__ == "__main__":
    cache = sys.argv[1]
    for c in sys.argv[2:]:
        metrics(cache, c)
        perp(cache, c)
        premium(cache, c)
