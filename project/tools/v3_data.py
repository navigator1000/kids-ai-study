#!/usr/bin/env python3
"""第3の網羅探し（explore3.md）のデータ：Binance現物のUSDTの組の日足と1時間足を、上場廃止の銘柄も含めて集める。

使い方:
  python3 -I project/tools/v3_data.py daily  <キャッシュ>          今ある組と上場廃止の組（exchangeInfo の BREAK）の日足（2020年〜）
  python3 -I project/tools/v3_data.py hourly <キャッシュ> [60]     出来高の上位60に入ったことがある銘柄の1時間足（2020年〜）
  python3 -I project/tools/v3_data.py universe <キャッシュ> [60]   日ごとの上位の銘柄（確かめ用の表示）

・取る先は data-api.binance.vision（上場廃止の組も過去の足が取れる）。
・ステーブルコイン・法定通貨・レバレッジの組・包んだトークン・金のトークンは除く。値動きが小さすぎる組（30日の日々の動きのばらつき0.5%未満）も、
  日ごとの銘柄選びの時に除く（名前で漏れたステーブルコインのため）。
・同じ名前で中身が入れ替わった組（LUNA など）は、1日で20倍以上・20分の1以下に動いた所で切り、前の部分だけを使う。
・保存は numpy の npz（日足：日×銘柄の表、1時間足：銘柄ごと）。
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

API = "https://data-api.binance.vision/api/v3"
START = pd.Timestamp("2020-01-01")
STABLE = {"USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "UST", "USTC", "SUSD", "USDS", "USDSB", "USDSOLD", "AEUR", "EUR", "EURI",
          "GBP", "AUD", "BRL", "TRY", "RUB", "UAH", "NGN", "BIDR", "IDRT", "BVND", "BKRW", "ZAR", "PLN", "RON", "ARS", "JPY", "MXN", "COP",
          "CZK", "USD1", "XUSD", "BFUSD", "PYUSD", "RLUSD", "USDE", "USDD", "FRAX", "LUSD", "GUSD", "VAI", "USDJ", "USDX", "EURC", "U"}
WRAPPED = {"WBTC", "WBETH", "BETH", "WETH", "STETH", "PAXG", "XAUT", "BTCB", "WBNB", "RENBTC", "CBETH", "SOLV"}
FIELDS = ("o", "h", "l", "c", "qv", "tbq", "n")       # 始値・高値・安値・終値・出来高（USDT）・成行の買いの出来高（USDT）・約定の数


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research"}), timeout=60) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def symbols(cache):
    p = os.path.join(cache, "exinfo.json")
    if not os.path.exists(p):
        json.dump(get(f"{API}/exchangeInfo?permissions=SPOT"), open(p, "w"))
    d = json.load(open(p))
    bases = {x["baseAsset"] for x in d["symbols"]}
    out = []
    for x in d["symbols"]:
        b = x["baseAsset"]
        if x["quoteAsset"] != "USDT" or b in STABLE or b in WRAPPED:
            continue
        lev = any(b.endswith(sfx) and b[: -len(sfx)] in bases for sfx in ("UP", "DOWN", "BULL", "BEAR"))
        if lev or b in ("BULL", "BEAR"):
            continue
        out.append((x["symbol"], b, x["status"]))
    return out


def klines(sym, interval, start=START, end=None):
    """data-api の klines を1000本ずつ。返すのは [開始時刻(ms), o,h,l,c, qv, tbq, n] の配列。"""
    step = {"1d": 86_400_000, "1h": 3_600_000}[interval] * 1000
    s0 = int(start.timestamp() * 1000)
    e0 = int((end or pd.Timestamp.now(tz="UTC").tz_localize(None)).timestamp() * 1000)
    rows = []
    t = s0
    while t < e0:
        d = get(f"{API}/klines?symbol={sym}&interval={interval}&limit=1000&startTime={t}&endTime={min(t + step, e0) - 1}")
        if d:
            rows += [[r[0], r[1], r[2], r[3], r[4], r[7], r[10], r[8]] for r in d]
        t += step
    if not rows:
        return np.zeros((0, 8))
    a = np.array(rows, dtype=float)
    return a[np.unique(a[:, 0], return_index=True)[1]]


def cut_switch(a):
    """1本で20倍以上・20分の1以下に動いた所（中身の入れ替わり）で切り、前の部分だけを返す。"""
    c = a[:, 4]
    r = c[1:] / np.where(c[:-1] > 0, c[:-1], np.nan)
    bad = np.where((r > 20) | (r < 0.05))[0]
    return a[: bad[0] + 1] if len(bad) else a


def daily(cache):
    syms = symbols(cache)
    print(f"USDTの組 {len(syms)}（取引中 {sum(s[2] == 'TRADING' for s in syms)}・上場廃止 {sum(s[2] != 'TRADING' for s in syms)}）")

    def one(s):
        try:
            return s, cut_switch(klines(s[0], "1d"))
        except Exception as e:  # noqa: BLE001
            print("取れない", s[0], e, file=sys.stderr)
            return s, np.zeros((0, 8))

    with ThreadPoolExecutor(12) as ex:
        res = [r for r in ex.map(one, syms) if len(r[1])]
    days = pd.date_range(START, pd.Timestamp.now(tz="UTC").tz_localize(None).normalize(), freq="D")
    pos = {int(d.value // 10**6): i for i, d in enumerate(days)}
    M = {f: np.full((len(days), len(res)), np.nan, dtype=np.float64) for f in FIELDS}
    for j, (s, a) in enumerate(res):
        ii = np.array([pos.get(int(t), -1) for t in a[:, 0]])
        ok = ii >= 0
        for k, f in enumerate(FIELDS):
            M[f][ii[ok], j] = a[ok, k + 1]
    names = np.array([s[1] for s, _ in res])
    status = np.array([s[2] for s, _ in res])
    np.savez_compressed(os.path.join(cache, "daily.npz"), days=days.values.astype("datetime64[ns]"), names=names, status=status, **M)
    print(f"日足：{len(res)}銘柄 × {len(days)}日 を保存")


def load_daily(cache):
    z = np.load(os.path.join(cache, "daily.npz"), allow_pickle=False)
    days = pd.DatetimeIndex(z["days"])
    names = list(z["names"])
    D = {f: pd.DataFrame(z[f], index=days, columns=names) for f in FIELDS}
    D["status"] = dict(zip(names, z["status"]))
    return D


def is_stock(name, close):
    """Binance が2026年6月11日から出した株・ETFのトークン（名前の最後がB）。暗号資産ではないので除く。"""
    first = close.first_valid_index()
    return name.endswith("B") and first is not None and first >= pd.Timestamp("2026-06-01")


def universe(D, n=60, look=30, min_age=90):
    """日 d の銘柄選び：d の前の日までの30日の出来高（USDT）の中央値で上位 n。90日以上の足があり、値動きが小さすぎないもの。
    返すのは日×銘柄の True/False（d の朝（UTC0時）に選べる銘柄）。"""
    qv, c = D["qv"], D["c"]
    med = qv.rolling(look, min_periods=20).median().shift(1)
    age = c.notna().cumsum().shift(1)
    vol = np.log(c).diff().rolling(30, min_periods=20).std().shift(1)
    ok = (age >= min_age) & (vol >= 0.005) & c.shift(1).notna()
    ok.loc[:, [s for s in c.columns if is_stock(s, c[s])]] = False
    score = med.where(ok)
    rank = score.rank(axis=1, ascending=False, method="first")
    return rank <= n


def hourly(cache, n=60, since="2020-12-31", workers=12, min_days=30):
    D = load_daily(cache)
    U = universe(D, n)
    ever = [s for s in U.columns if U.loc[since:"2026-11-30", s].sum() >= min_days]   # 上位に30日以上いた銘柄（行の98%）
    out = os.path.join(cache, "h1")
    os.makedirs(out, exist_ok=True)
    todo = [s for s in ever if not os.path.exists(os.path.join(out, f"{s}.npz"))]
    print(f"上位{n}に入ったことがある銘柄 {len(ever)}（まだ取っていない {len(todo)}）")

    def one(s):
        first = D["c"][s].first_valid_index()
        last = D["c"][s].last_valid_index()
        a = cut_switch(klines(f"{s}USDT", "1h", max(START, first), last + pd.Timedelta(days=1)))
        np.savez_compressed(os.path.join(out, f"{s}.npz"), t=a[:, 0].astype(np.int64), **{f: a[:, k + 1].astype(np.float32) for k, f in enumerate(FIELDS)})
        return s, len(a)

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for k, (s, m) in enumerate(ex.map(one, todo)):
            if k % 20 == 0:
                print(f"  {k + 1}/{len(todo)} {s} {m:,}本（{time.time() - t0:.0f}秒）", flush=True)
    print("1時間足：完了")


def load_hourly(cache, names, start="2020-01-01", end=None, fields=("o", "h", "l", "c", "qv", "tbq")):
    """銘柄ごとの1時間足を、時刻×銘柄の表にそろえる（足がない所は NaN）。"""
    idx = pd.date_range(start, end or pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h"), freq="h", inclusive="left")
    t0 = idx[0].value // 10**6
    out = {f: np.full((len(idx), len(names)), np.nan, dtype=np.float32) for f in fields}
    for j, s in enumerate(names):
        p = os.path.join(cache, "h1", f"{s}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        ii = ((z["t"] - t0) // 3_600_000).astype(np.int64)
        ok = (ii >= 0) & (ii < len(idx))
        for f in fields:
            out[f][ii[ok], j] = z[f][ok]
    return idx, out


if __name__ == "__main__":
    kind, cache = sys.argv[1], sys.argv[2]
    os.makedirs(cache, exist_ok=True)
    if kind == "daily":
        daily(cache)
    elif kind == "hourly":
        hourly(cache, int(sys.argv[3]) if len(sys.argv) > 3 else 60)
    elif kind == "universe":
        D = load_daily(cache)
        U = universe(D, int(sys.argv[3]) if len(sys.argv) > 3 else 60)
        for d in ("2021-01-01", "2022-01-01", "2022-06-01", "2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01", "2026-11-01"):
            names = [s for s in U.columns if U.loc[d, s]]
            print(d, len(names), " ".join(sorted(names)[:80]))
