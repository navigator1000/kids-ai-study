#!/usr/bin/env python3
"""株価指数の日足の押し目買い（第12部、2026-12-23。計画書 research/index_dip.md）。

使い方（<日足> は Yahoo の日足の JSON、<指数> は sc11_lab.py と同じ場所で h/ に Dukascopy の時間足）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> check   道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> one     段階1：引けで売買した時に、効き目があるか（2009年〜2026年11月、11の指数）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> two     段階2：翌朝9時（日本時間）に売買した時の成績と、ランキングの物差し（S&P500 とナスダック100、2019年〜）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> old     B の確かめ：1990〜2008年（引けで売買）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> deep    条件を動かした96通り、5つの決まりを等分にした形、買っている日とふだんの日の差
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> wf      毎年1月に、その前までの成績だけで設定を選んだ時
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> real+v  Vantage の条件で、最小0.1ロットを97.5万円で持つ時（two+v・use+v などと書くと、スワップを Vantage の年7.9%にして research/index_dip/vantage/ に書く）
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> use     B の使い方：条件を変えた表、チャートの日足で見た時、含み損、0.1ロットの円、2026年12月
  python3 -I -W ignore project/tools/ix_lab.py <日足> <指数> mix <暗号> <金> <時間足> <1分足>   オススメの形（RB2-BE-1）に足した時

決まりは本や論文に出ている形のまま。買いだけ。
  A（本筋） RSI(2) が10未満で、終値が200日平均の上 → 買う。終値が5日平均の上に戻ったら売る（Connors・Alvarez 2008年）
  B  A から200日平均の条件を外したもの
  C  1日の値幅の中の終値の位置が下から20%未満で、200日平均の上 → 買う。位置が80%を超えたら売る（Pagonidis 2013年）
  D  3日続けて下げて、200日平均の上 → 買う。上げて引けたら売る
  E  終値が7日間でいちばん安く、200日平均の上 → 買う。7日間でいちばん高くなったら売る（Connors・Alvarez 2009年の「ダブル7」）
"""
import glob
import json
import lzma
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "index_dip")
YD, IDX = sys.argv[1], sys.argv[2]
IX = {"GSPC": "S&P500", "NDX": "ナスダック100", "DJI": "ダウ30", "RUT": "ラッセル2000", "N225": "日経225", "GDAXI": "DAX", "FTSE": "FTSE100", "FCHI": "CAC40", "STOXX50E": "ユーロ50", "HSI": "ハンセン", "AXJO": "豪州200"}
DUK = {"GSPC": "USA500IDXUSD", "NDX": "USATECHIDXUSD"}
MAIN = ("GSPC", "NDX")
COST, SWAP = 0.0002, 0.065                     # 往復0.02%、買いのスワップ 年6.5%（持った日数だけ）
if len(sys.argv) > 3 and sys.argv[3].endswith("+v"):      # Vantage の画面（2026-12-24）で見たスワップ。NAS100 6.0889ドル÷27,988.78＝年7.94%、SP500 1.5982ドル÷7,406.22＝年7.88%
    sys.argv[3], SWAP, OUT = sys.argv[3][:-2], 0.079, os.path.join(OUT, "vantage")
RULES, YEN = "ABCDE", 161.53                   # 円は1ドル161.53円で直す
T0, NM = 2009, (2026 - 2009) * 12 + 11         # 月の並び：2009年1月〜2026年11月


def r(v, k=2):
    return None if v is None or not np.isfinite(v) else round(float(v), k)


@lru_cache(None)
def load(s):
    j = json.load(open(os.path.join(YD, s + ".json")))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(j["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()).astype(float)
    d = d[d.close > 0]
    d = d[~d.index.duplicated(keep="last")]
    return d[d.index <= "2026-11-30"]


def rsi(c, n=2):
    """ワイルダー式の RSI"""
    d = c.diff()
    u, w = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 * u / (u + w).where(u + w > 0)


def rule(d, k):
    """その日の引けで分かる、買う印と売る印。k が (本数, 線, 売りの平均, 200日平均を見るか) なら、その条件の RSI の形"""
    c, up = d.close, d.close > d.close.rolling(200).mean()
    if isinstance(k, tuple):
        return (rsi(c, k[0]) < k[1]) & (up if k[3] else True), c > c.rolling(k[2]).mean()
    ibs = (c - d.low) / (d.high - d.low).where(d.high > d.low)
    if k in "AB":
        return (rsi(c) < 10) & (up if k == "A" else True), c > c.rolling(5).mean()
    if k == "C":
        return (ibs < 0.2) & up, ibs > 0.8
    if k == "D":
        dn = c < c.shift()
        return dn & dn.shift(fill_value=False) & dn.shift(2, fill_value=False) & up, c > c.shift()
    return (c <= c.rolling(7).min()) & up, c >= c.rolling(7).max()


def trades(d, k):
    """[買った日の番号, 売った日の番号]。1つずつ。最後まで売りの印が出なければ最後の日で終わり"""
    b, s = (np.asarray(v, bool) for v in rule(d, k))
    ok = np.asarray(d.close.rolling(200).mean().notna())
    out, i, n = [], 0, len(d)
    while i < n - 1:
        if b[i] and ok[i]:
            j = i + 1
            while j < n - 1 and not s[j]:
                j += 1
            out.append((i, j))
            i = j if not (b[j] and ok[j]) else j       # 売った日にまた買いの印があれば、その引けで買い直す
            if j == n - 1:
                break
            continue
        i += 1
    return np.array(out, int).reshape(-1, 2)


def atr(d):
    p = d.close.shift()
    return (np.maximum(d.high, p) - np.minimum(d.low, p)).rolling(14).mean()


def mon(t):
    return (t.year - T0) * 12 + t.month - 1


def monthly(px, t, tr, w=None, cost=COST, swap=SWAP, y0=T0, nm=NM):
    """持っている間の毎日の値動きを月に足す。px・t：売買に使う値段と時刻の並び、tr：[買い, 売り] の番号、w：量（None なら1）"""
    v = np.zeros(nm)
    for q, (i, j) in enumerate(tr):
        a = 1.0 if w is None else w[q]
        if not np.isfinite(a):
            continue
        g = np.diff(px[i:j + 1]) / px[i]
        dd = np.diff(t[i:j + 1]).astype("timedelta64[h]").astype(float) / 24
        m = np.array([mon(x) for x in pd.DatetimeIndex(t[i + 1:j + 1])]) + 12 * (T0 - y0)
        g = g - swap * dd / 365
        g[0] -= cost
        z = (m >= 0) & (m < nm)
        np.add.at(v, m[z], a * g[z])
    return v


def stab(v):
    s = v.std(ddof=1)
    return float(v.mean() / s * np.sqrt(12)) if s > 0 else np.nan


def maxdd(v):
    c = np.cumsum(v)
    return float((np.maximum.accumulate(np.r_[0.0, c])[1:] - c).max())


def tstat(v):
    s = v.std(ddof=1)
    return float(v.mean() / s * np.sqrt(len(v))) if s > 0 else np.nan


def each(d, tr, y0=2009, y1=2026):
    """1回ずつの、費用とスワップを引いた値動き"""
    t, c = d.index, d.close.to_numpy()
    tr = tr[(t[tr[:, 0]].year >= y0) & (t[tr[:, 0]].year <= y1)]
    days = (t[tr[:, 1]] - t[tr[:, 0]]).days.to_numpy()
    return c[tr[:, 1]] / c[tr[:, 0]] - 1 - COST - SWAP * days / 365, days, tr


def writer(name, rows):
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)


# ---------------------------------------------------------------- 段階1
def one():
    D = {s: load(s) for s in IX}
    TR = {(s, k): trades(D[s], k) for s in IX for k in RULES}
    V = {q: monthly(D[q[0]].close.to_numpy(), D[q[0]].index.to_numpy(), v) for q, v in TR.items()}
    a, b = slice(0, 120), slice(120, NM)       # 2009〜2018年、2019〜2026年11月
    rows = []
    for k in RULES:
        v = (V["GSPC", k] + V["NDX", k]) / 2
        g = [each(D[s], TR[s, k])[0] for s in MAIN]
        plus = [s for s in IX if each(D[s], TR[s, k])[0].mean() > 0]
        rows.append(dict(決まり=k, 回数_二つの合計=len(g[0]) + len(g[1]), 一回パーセント=r(100 * np.concatenate(g).mean(), 3), 勝率=r(100 * (np.concatenate(g) > 0).mean(), 1), 月ごとのt値=r(tstat(v)), 一年パーセント=r(1200 * v.mean()),
                         安定度_全部=r(stab(v)), 安定度_2009から2018年=r(stab(v[a])), 安定度_2019年から=r(stab(v[b])), プラスの指数_11の中=len(plus)))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("one.csv", rows)
    A = rows[0]
    v = (V["GSPC", "A"] + V["NDX", "A"]) / 2
    ln = [("1. S&P500 とナスダック100の合計で、費用とスワップの後がプラスで、月ごとの t 値が2以上", f"1回{A['一回パーセント']:+.3f}%、t {A['月ごとのt値']}", v.mean() > 0 and tstat(v) >= 2),
          ("2. 2009〜18年と2019〜26年がどちらもプラス", f"1年 {1200 * v[a].mean():+.2f}%・{1200 * v[b].mean():+.2f}%", v[a].mean() > 0 and v[b].mean() > 0), ("3. 11の指数のうち8つ以上でプラス", f"{A['プラスの指数_11の中']}", A["プラスの指数_11の中"] >= 8)]
    for q in ln:
        print(q)
    writer("lines_one.csv", [dict(合格の線=q, 結果=v, 判定="○" if g else "×") for q, v, g in ln])
    rows = []
    for s, nm in IX.items():
        for y0, y1, tx in ((2009, 2018, "2009〜18年"), (2019, 2026, "2019年から")):
            g, dd, _ = each(D[s], TR[s, "A"], y0, y1)
            rows.append(dict(指数=nm, 期間=tx, 回数=len(g), 一回パーセント=r(100 * g.mean(), 3), 勝率=r(100 * (g > 0).mean(), 1), 平均で持った日数=r(dd.mean(), 1), 一番の負けパーセント=r(100 * g.min(), 1)))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("each.csv", rows)


# ---------------------------------------------------------------- 段階2
@lru_cache(None)
def hourly(s):
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R = []
    for f in sorted(glob.glob(os.path.join(IDX, "h", DUK[s] + "_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), dt)
        a = a[a["v"] > 0]
        t0 = np.datetime64(f[-11:-4] + "-01T00", "h")
        R.append(pd.DataFrame({"o": a["o"] / 1000.0, "c": a["c"] / 1000.0}, index=t0 + (a["t"] // 3600).astype("timedelta64[h]")))
    return pd.concat(R)


@lru_cache(None)
def full_hourly(s):
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R = []
    for f in sorted(glob.glob(os.path.join(IDX, "h", DUK[s] + "_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), dt)
        a = a[a["v"] > 0]
        R.append(pd.DataFrame({k: a[k] / 1000.0 for k in "ohlc"}, index=np.datetime64(f[-11:-4] + "-01T00", "h") + (a["t"] // 3600).astype("timedelta64[h]")))
    return pd.concat(R)


def morning(s, hr=0):
    """平日の、日本時間9時（UTC 0時）の値段。hr：UTC の時"""
    H = hourly(s)
    t = pd.DatetimeIndex(H.index)
    q = H.o[(t.hour == hr) & (t.dayofweek < 5)]
    return pd.DatetimeIndex(q.index), q.to_numpy()


def shift(d, tr, t):
    """引けの印の日 → その後の最初の平日の朝の番号"""
    k = np.searchsorted(t.to_numpy(), (d.index + pd.Timedelta(days=1)).to_numpy(), "left")
    return np.stack([k[tr[:, 0]], k[tr[:, 1]]], 1)


def chart_days(s):
    """チャートの日足（ニューヨーク17時区切り）の CFD の終値・高値・安値。日付はニューヨークの日"""
    H = full_hourly(s)
    t = pd.DatetimeIndex(H.index).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None) + pd.Timedelta(hours=7)
    g = H.groupby(t.normalize())
    d = pd.DataFrame(dict(high=g.h.max(), low=g.l.min(), close=g.c.last(), n=g.c.size()))
    return d[(d.n >= 6) & (d.index.dayofweek < 5)]


def practical(k, cost=COST, swap=SWAP, hr=0, late=0, coins=MAIN, chart=False):
    """月ごとの R（量は ATR(14) 1つ分＝1R、指数の数で割る）と、1回ずつの表。chart：合図を CFD の日足で見る"""
    v, rows = np.zeros(NM), []
    for s in coins:
        d = chart_days(s) if chart else load(s)
        t, px = morning(s, hr)
        tr = trades(d, k)
        w = (d.close / atr(d)).to_numpy()
        m = shift(d, tr, t) + late
        z = (m[:, 1] < len(t)) & (m[:, 1] > m[:, 0]) & (d.index[tr[:, 0]] >= pd.Timestamp("2018-12-31")) & (d.index[tr[:, 0]] >= t[0])
        tr, m = tr[z], m[z]
        v += monthly(px, t.to_numpy(), m, w[tr[:, 0]], cost, swap) / len(coins)
        dd = (t[m[:, 1]] - t[m[:, 0]]).days.to_numpy()
        g = px[m[:, 1]] / px[m[:, 0]] - 1 - cost - swap * dd / 365
        rows.append(pd.DataFrame(dict(s=s, t0=t[m[:, 0]], t1=t[m[:, 1]], g=g, w=w[tr[:, 0]], days=dd, a=m[:, 0], b=m[:, 1])))
    return v, pd.concat(rows, ignore_index=True)


def three(v):
    return [r(stab(v[120:])), r(stab(v[144:180])), r(stab(v[180:]))]


def two():
    rows, rng = [], np.random.default_rng(20261223)
    for k in RULES:
        v, q = practical(k)
        a, c2 = three(v), three(practical(k, cost=2 * COST)[0])[0]
        # でたらめ：同じ回数・同じ長さで、2019年からの好きな日に買う
        F = []
        P = {s: morning(s) for s in MAIN}
        W = {s: (lambda d: (d.close / atr(d)).reindex(P[s][0].normalize() - pd.Timedelta(days=1), method="ffill").to_numpy())(load(s)) for s in MAIN}
        for _ in range(200):
            f = np.zeros(NM)
            for s in MAIN:
                z = q[q.s == s]
                t, px = P[s]
                i0 = int(np.searchsorted(t.to_numpy(), np.datetime64("2019-01-01")))
                h = (z.b - z.a).to_numpy()
                i = rng.integers(i0, len(t) - h.max() - 1, len(h))
                f += monthly(px, t.to_numpy(), np.stack([i, i + h], 1), W[s][i]) / len(MAIN)
            F.append(stab(f[120:]))
        f95 = float(np.quantile(F, 0.95))
        x = v[120:]
        raw = (stab(x), stab(x[24:60]), stab(x[60:]), stab(practical(k, cost=2 * COST)[0][120:]))      # 判定は、丸める前の数字で（1.00と書かれても0.997なら★にしない）
        star = raw[0] >= 1 and raw[1] >= 0.5 and raw[2] >= 0.5 and raw[3] >= 0.5 and raw[0] > f95
        rows.append(dict(決まり=k, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 勝率=r(100 * (q.g > 0).mean(), 1), 二〇一九年から=a[0], 丸める前=r(raw[0], 4), 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 費用2倍=c2, でたらめの95点=r(f95), 一年パーセント=r(6 * v[120:].mean()),
                         落ち込みパーセント=r(0.5 * maxdd(v[120:])), 平均で持った日数=r(q.days.mean(), 1), 判定="★" if star else "△" if raw[0] >= 0.5 and raw[3] >= 0 else "×"))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("two.csv", rows)
    rows = []
    for nm, kw in [("本筋（A、日本時間9時）", {}), ("1日おくれ", dict(late=1)), ("日本時間21時", dict(hr=12)), ("S&P500 だけ", dict(coins=("GSPC",))), ("ナスダック100だけ", dict(coins=("NDX",))), ("スワップなし", dict(swap=0.0)), ("スワップ年9%", dict(swap=0.09)), ("費用3倍", dict(cost=3 * COST))]:
        v, q = practical("A", **kw)
        a = three(v)
        rows.append(dict(変えた所=nm, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 二〇一九年から=a[0], 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 一年パーセント=r(6 * v[120:].mean())))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("more.csv", rows)
    v, q = practical("A")
    print("年ごとの R", {2019 + i: r(v[120 + 12 * i:132 + 12 * i].sum(), 1) for i in range(8)}, "　一番の負け", r(100 * q.g.min(), 1), "%", str(q.t0[q.g.idxmin()]))


# ---------------------------------------------------------------- 後から足した確かめ
def old():
    """1990〜2008年。B を呼び直すための線（先に計画書へ書いた）"""
    names = [q for q in IX if q != "STOXX50E"]
    D, rows, nm = {q: load(q) for q in names}, [], 19 * 12
    for k in RULES:
        V, plus = {}, []
        for q in names:
            tr = trades(D[q], k)
            V[q] = monthly(D[q].close.to_numpy(), D[q].index.to_numpy(), tr, y0=1990, nm=nm)
            g, _, _ = each(D[q], tr, 1990, 2008)
            plus.append(g.mean() > 0)
        g = np.concatenate([each(D[q], trades(D[q], k), 1990, 2008)[0] for q in MAIN])
        v = (V["GSPC"] + V["NDX"]) / 2
        rows.append(dict(決まり=k, 回数=len(g), 一回パーセント=r(100 * g.mean(), 3), 勝率=r(100 * (g > 0).mean(), 1), 月ごとのt値=r(tstat(v)), 安定度=r(stab(v)), 一九九〇年代=r(stab(v[:120])), 二〇〇〇から二〇〇八年=r(stab(v[120:])), 落ち込みパーセント=r(100 * maxdd(v), 1), 一番の負けパーセント=r(100 * g.min(), 1), プラスの指数_10の中=int(sum(plus))))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("old.csv", rows)
    b = rows[1]
    ln = [("1. S&P500 とナスダック100の合計がプラスで、月ごとの t 値が2以上", f"1回{b['一回パーセント']:+.3f}%、t {b['月ごとのt値']}", b["一回パーセント"] > 0 and b["月ごとのt値"] >= 2), ("2. 10の指数のうち7つ以上でプラス", str(b["プラスの指数_10の中"]), b["プラスの指数_10の中"] >= 7)]
    writer("lines_old.csv", [dict(合格の線=q, 結果=v, 判定="○" if g else "×") for q, v, g in ln])
    for q in ln:
        print(q)


def deep():
    rows = []
    D = {q: load(q) for q in MAIN}
    for n in (2, 3, 4):
        for lo in (5, 10, 15, 20):
            for ma in (3, 5, 7, 10):
                for up in (True, False):
                    k = (n, lo, ma, up)
                    v, q = practical(k)
                    e = sum(monthly(D[z].close.to_numpy(), D[z].index.to_numpy(), trades(D[z], k)) for z in MAIN) / 2
                    a = three(v)
                    rows.append(dict(RSIの本数=n, 線=lo, 売りの平均=ma, 二百日平均を見る="見る" if up else "見ない", 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 朝9時_2019年から=a[0], 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 引け_2009から2018年=r(stab(e[:120]))))
    X = pd.DataFrame(rows)
    writer("near.csv", rows)
    for nm, z in (("200日平均を見る48通り", X[X["二百日平均を見る"] == "見る"]), ("見ない48通り", X[X["二百日平均を見る"] == "見ない"]), ("96通り", X)):
        s9 = z["朝9時_2019年から"]
        print(nm, "朝9時の安定度（2019年から）の真ん中", r(s9.median()), "　10%点〜90%点", r(s9.quantile(.1)), "〜", r(s9.quantile(.9)), "　1.0以上", int((s9 >= 1).sum()), "　0.5以上", int((s9 >= .5).sum()), "　2009〜18年（引け）の真ん中", r(z["引け_2009から2018年"].median()), "　前と後ろの相関", r(z["引け_2009から2018年"].corr(s9, method="spearman")))
    # 5つの決まりを等分
    V = {k: practical(k)[0] for k in RULES}
    V2 = {k: practical(k, cost=2 * COST)[0] for k in RULES}
    v, v2 = sum(V.values()) / 5, sum(V2.values()) / 5
    rows = [dict(形="5つの決まりを等分", 安定度=three(v), 費用2倍=three(v2)[0], 一年パーセント=r(6 * v[120:].mean()), 落ち込みパーセント=r(0.5 * maxdd(v[120:])))]
    print(rows[0], "　決まりどうしの相関の平均", r(np.corrcoef([V[k][120:] for k in RULES])[np.triu_indices(5, 1)].mean()))
    writer("all5.csv", [{**rows[0], "安定度": " / ".join(map(str, rows[0]["安定度"]))}])
    # 買っている日と、ふだんの日
    for q in MAIN:
        g = D[q].close.pct_change().to_numpy()
        t = D[q].index
        for y0, y1 in ((1990, 2008), (2009, 2018), (2019, 2026)):
            z = (t.year >= y0) & (t.year <= y1)
            o = [f"ふだん {100 * np.nanmean(g[z]):+.3f}%"]
            for k in "AB":
                h = np.zeros(len(g), bool)
                for i, j in trades(D[q], k):
                    h[i + 1:j + 1] = True
                o.append(f"{k} を持つ日 {100 * np.nanmean(g[z & h]):+.3f}%（全体の{100 * (z & h).sum() / z.sum():.0f}%の日）")
            print(IX[q], f"{y0}〜{y1}年 1日あたり", "　".join(o))


def cands():
    return [(n, lo, ma, up) for n in (2, 3, 4) for lo in (5, 10, 15, 20) for ma in (3, 5, 7, 10) for up in (True, False)] + list("CDE")


def wf():
    """99通り（RSI の96通りと C・D・E）から、毎年1月に、その前までの引けの成績（安定度）で上位 K 個を選び、その年は朝9時の売買で数える"""
    D, KS = {q: load(q) for q in MAIN}, cands()
    y0 = 1990
    E = np.array([sum(monthly(D[z].close.to_numpy(), D[z].index.to_numpy(), trades(D[z], k), y0=y0, nm=(2027 - y0) * 12) for z in MAIN) / 2 for k in KS])
    P = np.array([practical(k)[0][120:] for k in KS])
    P2 = np.array([practical(k, cost=2 * COST)[0][120:] for k in KS])
    rows, picks = [], []
    for nm, back in (("1990年から全部", 99), ("直近10年", 10), ("直近5年", 5)):
        for K in (1, 3, 10):
            v, v2 = np.zeros(95), np.zeros(95)
            for y in range(2019, 2027):
                a, b = max((y - back - y0) * 12, 0), (y - y0) * 12
                x = E[:, a:b]
                top = np.argsort(-(x.mean(1) / x.std(1, ddof=1)))[:K]
                m = slice((y - 2019) * 12, min((y - 2018) * 12, 95))
                v[m], v2[m] = P[top][:, m].mean(0), P2[top][:, m].mean(0)
                if K == 3:
                    picks.append(dict(見る期間=nm, 年=y, 選んだ形="　".join(str(KS[i]) for i in top)))
            q = lambda z: r(stab(z))          # noqa: E731
            rows.append(dict(見る期間=nm, 上位=K, 二〇一九年から=q(v), 二〇二一から二三年=q(v[24:60]), 二〇二四から二六年=q(v[60:]), 費用2倍=q(v2), 一年パーセント=r(6 * v.mean()), 落ち込みパーセント=r(0.5 * maxdd(v))))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("wf.csv", rows)
    writer("wf_picks.csv", picks)
    for q in picks[:8]:
        print(q)


def paths(q):
    """1時間ごとの、閉じた取引と含み損の合計。資金の%（1R＝1%、1つの指数の1回が資金の0.5%＝オススメの形の1回と同じ）と、0.1ロットの円"""
    eq, yen, big = {}, {}, {}
    for s in MAIN:
        H, w = full_hourly(s), q[q.s == s]
        t, c, o = H.index.to_numpy(), H.c.to_numpy(), H.o.to_numpy()
        px = float(c[-1])
        a, y = np.zeros(len(t)), np.zeros(len(t))
        for z in w.itertuples():
            i, j = np.searchsorted(t, np.datetime64(z.t0)), np.searchsorted(t, np.datetime64(z.t1))
            dd = (t[i:j] - t[i]).astype("timedelta64[h]").astype(float) / 24
            u = c[i:j] / o[i] - 1 - COST - SWAP * dd / 365
            a[i:j] += 0.5 * z.w * u
            a[j:] += 0.5 * z.w * z.g
            y[i:j] += u * px * 0.1 * 161.53
            y[j:] += z.g * px * 0.1 * 161.53
        eq[s], yen[s], big[s] = pd.Series(a, t), pd.Series(y, t), px
    return eq, yen, big


def use():
    rows = []
    for nm, kw in [("B（朝9時）", {}), ("合図を CFD のチャートの日足で見る", dict(chart=True)), ("1日おくれ", dict(late=1)), ("日本時間21時", dict(hr=12)), ("S&P500 だけ", dict(coins=("GSPC",))), ("ナスダック100だけ", dict(coins=("NDX",))), ("スワップなし", dict(swap=0.0)), ("スワップ年9%", dict(swap=0.09)), ("費用3倍", dict(cost=3 * COST)), ("費用5倍（往復0.1%）", dict(cost=5 * COST))]:
        v, q = practical("B", **kw)
        a = three(v)
        rows.append(dict(変えた所=nm, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 勝率=r(100 * (q.g > 0).mean(), 1), 二〇一九年から=a[0], 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 一年パーセント=r(6 * v[120:].mean()), 落ち込みパーセント=r(0.5 * maxdd(v[120:]))))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("use.csv", rows)
    v, q = practical("B")
    print("年ごと（1R＝0.5%の時の%）", {2019 + i: r(0.5 * v[120 + 12 * i:132 + 12 * i].sum()) for i in range(8)}, "　負けの大きい5回", [(z.s, str(z.t0)[:10], r(100 * z.g, 1)) for z in q.nsmallest(5, "g").itertuples()], "　平均で持った日数", r(q.days.mean(), 1), "・いちばん長い", int(q.days.max()))
    eq, yen, big = paths(q)
    for nm, S2 in (("資金の%（1R＝1%）", eq), ("0.1ロットずつの円", yen)):
        Z = pd.concat(S2, axis=1).sort_index().ffill().fillna(0)
        Z = Z[Z.index >= "2019-01-01"].sum(axis=1)
        dd = Z.cummax() - Z
        mo = Z.resample("ME").last().diff().fillna(Z.resample("ME").last())
        y23 = Z[Z.index >= "2023-01-01"]
        print(nm, "1年", r(Z.iloc[-1] / (95 / 12), 1), "　2023年から1年", r((y23.iloc[-1] - y23.iloc[0]) / (47 / 12), 1), "　含み損も入れた落ち込み", r(dd.max(), 1), str(dd.idxmax())[:10], "　いちばん悪い月", r(mo.min(), 1), str(mo.idxmin())[:7])
    for k in MAIN:                                                             # 97.5万円で、1回（ATR 1つ分）を資金の0.5%にする時のロット
        d = load(k)
        u = float(atr(d).iloc[-1]) * 161.53
        print("97.5万円の時", IX[k], "ATR", r(u / 161.53, 1), "　", r(975_000 * 0.005 / u, 3), "ロット　持ち高", round(975_000 * 0.005 / u * float(d.close.iloc[-1]) * 161.53), "円　0.1ロットだと ATR 1つ分が資金の", r(100 * 0.1 * u / 975_000, 2), "%")
    print("今の値段", {IX[k]: v for k, v in big.items()}, "　0.1ロットの大きさ（円）", {IX[k]: round(v * 0.1 * 161.53) for k, v in big.items()})
    december()


def december():
    """2026年12月（データの終わりの後）。日足は <日足>/dec/ に別に取ったもの、朝9時の値段は先物の1時間足"""
    d0 = os.path.join(YD, "dec")
    if not os.path.isdir(d0):
        return
    rows = []
    for s, f in (("GSPC", "ESF_1h"), ("NDX", "NQF_1h")):
        j = json.load(open(os.path.join(d0, s + ".json")))["chart"]["result"][0]
        c = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()).dropna()
        c = c[~c.index.duplicated()]
        R, m5 = rsi(c), c.rolling(5).mean()
        q = j["indicators"]["quote"][0]
        a = pd.DataFrame({k: q[k] for k in ("high", "low", "close")}, index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()).dropna()
        w = (lambda z: z.close / atr(z))(a[~a.index.duplicated()])
        h = json.load(open(os.path.join(IDX, "yh", f + ".json")))
        H = pd.Series(h["indicators"]["quote"][0]["open"], index=pd.to_datetime(h["timestamp"], unit="s")).dropna()
        H = H[(H.index.hour == 0) & (H.index.minute == 0) & (H.index.dayofweek < 5)]
        hold, out = None, []
        for t in c.index[c.index >= "2026-11-27"]:
            nx = H[H.index >= t + pd.Timedelta(days=1)]
            if hold is not None and c[t] > m5[t] and len(nx):
                out.append(f"{str(hold[0])[:10]} 買い → {str(nx.index[0])[:10]} 売り {100 * (nx.iloc[0] / hold[1] - 1):+.2f}%")
                g = nx.iloc[0] / hold[1] - 1 - COST - SWAP * (nx.index[0] - hold[0]).days / 365
                rows.append(dict(指数=IX[s], 買い=str(hold[0])[:10], 売り=str(nx.index[0])[:10], 値動きパーセント=r(100 * (nx.iloc[0] / hold[1] - 1), 3), 費用とスワップの後パーセント=r(100 * g, 3), R=r(g * hold[2], 4)))
                hold = None
            if hold is None and R[t] < 10 and len(nx):
                hold = (nx.index[0], nx.iloc[0], w[t])
        print("12月", IX[s], out, "　持っている" if hold else "　持っていない", (str(hold[0])[:10], f"{100 * (H.iloc[-1] / hold[1] - 1):+.2f}%") if hold else "", "　最後の日足", str(c.index[-1])[:10], "RSI(2)", r(R.iloc[-1], 1))
    writer("december.csv", rows)


def mix():
    """オススメの形（RB2-BE-1）の144通りに、指数の押し目買いを足す。足す量1＝指数1つの1回が、オススメの形の1回と同じ大きさ"""
    sys.argv = [sys.argv[0]] + sys.argv[4:8]
    sys.path.insert(0, HERE)
    import rc_lab as R
    D, rows = R.Data(), []
    V = {k: practical(k)[0][120:] * 2 for k in RULES}                    # 2つの指数の合計（1回＝1R の時の R）
    V["5つ等分"] = sum(V[k] for k in RULES) / 5
    V["B：S&P500だけ"], V["B：ナスダック100だけ"] = (practical("B", coins=(c,))[0][120:] for c in MAIN)      # 片方しか持てない時
    writer("monthly.csv", pd.DataFrame({k: v.round(6) for k, v in V.items()}).assign(月=[f"{2019 + i // 12}-{i % 12 + 1:02d}" for i in range(95)]))
    T = pd.read_csv(os.path.join(HERE, "..", "research", "wild_all", "trades.csv"))          # BTC の急落買い（RL-BTC-3）
    m = (pd.to_datetime(T["入った時刻_UTC"]).dt.year - 2019) * 12 + pd.to_datetime(T["入った時刻_UTC"]).dt.month - 1
    rl = np.bincount(m[(m >= 0) & (m < 95)], ((T["値動きパーセント"] / 100 - 0.000535) * T["量"] / 6)[(m >= 0) & (m < 95)], 95)
    print("RL-BTC-3 だけの安定度", r(R.stab(rl)), "　B との相関", r(np.corrcoef(rl, V["B"])[0, 1]), "　2026年12月はふくまない")
    base = np.array([R.stab(v) for v in D.A.values()])
    for k in ("なし", "A", "B", "5つ等分", "B：S&P500だけ", "B：ナスダック100だけ"):
        for q in ((0,) if k == "なし" else (1, 2, 4)):
            x = 0 if k == "なし" else R.LAM * q * V[k]
            o = R.outlook(D, {m: x + np.zeros(95) for m in range(1, 13)})
            st = np.array([R.stab(v + x) for v in D.A.values()])
            rows.append(dict(足すもの=k, 量=q, 見込みの安定度=r(o[0]), 二〇二一から二三年=r(o[1]), 二〇二四から二六年=r(o[2]), 一年パーセント=r(o[3], 1), 月ごとの落ち込みパーセント=r(o[4], 1), 上がった通り=int((st > base).sum()), 相関=r(np.median([np.corrcoef(v, V[k])[0, 1] for v in D.A.values()])) if k != "なし" else None))
    for k in ("なし", "A", "B", "5つ等分"):                                  # BTC の急落買い（量2）も一緒に
        x = R.LAM * 2 * rl + (0 if k == "なし" else R.LAM * V[k])
        o = R.outlook(D, {m: x + np.zeros(95) for m in range(1, 13)})
        st = np.array([R.stab(v + x) for v in D.A.values()])
        rows.append(dict(足すもの="BTC の急落買い（量2）" + ("" if k == "なし" else "＋" + k), 量=1, 見込みの安定度=r(o[0]), 二〇二一から二三年=r(o[1]), 二〇二四から二六年=r(o[2]), 一年パーセント=r(o[3], 1), 月ごとの落ち込みパーセント=r(o[4], 1), 上がった通り=int((st > base).sum())))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("mix.csv", rows)
    X = {c: R.C.load(c) for c in R.COINS}                                   # 含み損も入れた落ち込み（1分ごと。指数は1時間ごとの終値）
    AP = [R.curve(*R.a_path(D, X, h)[:2]) for h in range(12)]
    Z = pd.concat(paths(practical("B")[1])[0], axis=1).sort_index().ffill().fillna(0)
    h0 = np.datetime64(R.C.T0, "m").astype("datetime64[h]")
    minute = lambda v: np.repeat(v.reindex(pd.DatetimeIndex(h0 + np.arange(len(AP[0]) // 60 + 1))).ffill().fillna(0).to_numpy(), 60)[:len(AP[0])]      # noqa: E731
    I, I1 = minute(Z.sum(axis=1)), minute(Z["GSPC"])
    rows = []
    for q, x, nm in ((0, I, "B"), (1, I, "B"), (2, I, "B"), (1, I1, "B：S&P500だけ"), (2, I1, "B：S&P500だけ")):
        z = np.array([R.dd24(e + q * x)[:2] for e in AP])
        rows.append(dict(形=nm, 足す量_B=q, 落ち込みパーセント_含み損も=r(np.median(z[:, 0]), 1), 悪い時刻では=r(z[:, 0].max(), 1), いちばん悪い24時間=r(np.median(z[:, 1]), 1), 九時21時の落ち込み=r(z[0, 0], 1)))
    print(pd.DataFrame(rows).to_string(index=False))
    writer("mix_dd.csv", rows)


# ---------------------------------------------------------------- Vantage の条件（最小0.1ロット）で、97.5万円から実際に持つ形
def real():
    """売買の時刻7通りの平均と、S&P500 だけ・0.1ロットきざみで持った時の円"""
    rows, Y = [], []
    for nm, k, c in [("S&P500 とナスダック100", "B", MAIN), ("S&P500 だけ", "B", ("GSPC",)), ("ナスダック100だけ", "B", ("NDX",))] + [("S&P500 とナスダック100", k, MAIN) for k in "ACDE"]:
        z = {h: stab(practical(k, hr=h, coins=c)[0][120:]) for h in (0, 1, 2, 3, 6, 9, 12)}
        v, q = practical(k, coins=c)
        a = three(v)
        rows.append(dict(形=nm, 決まり=k, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 勝率=r(100 * (q.g > 0).mean(), 1), 二〇一九年から=a[0], 丸める前=r(stab(v[120:]), 4), 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 費用2倍=three(practical(k, cost=2 * COST, coins=c)[0])[0],
                         チャートの日足=three(practical(k, chart=True, coins=c)[0])[0], 時刻7通りの平均=r(np.mean(list(z.values()))), 一年パーセント=r(6 * v[120:].mean()), 落ち込みパーセント=r(0.5 * maxdd(v[120:]))))
        print(nm, k, "売買の時刻ごと", {f"{h + 9}時": r(x) for h, x in z.items()})
        if k == "B":
            Y.append({"形": nm, **{f"{2019 + i}年": r(0.5 * v[120 + 12 * i:132 + 12 * i].sum(), 4) for i in range(8)}})      # 1R＝資金の0.5%の時の%
    print(pd.DataFrame(rows).to_string(index=False))
    writer("real.csv", rows)
    print(pd.DataFrame(Y).to_string(index=False))
    writer("years.csv", Y)
    _, q = practical("B")
    rows = []
    for s in MAIN:
        H, w = full_hourly(s), q[q.s == s]
        t, c, o = H.index.to_numpy(), H.c.to_numpy(), H.o.to_numpy()
        d = load(s)
        px, at = float(c[-1]), float(atr(d).iloc[-1])
        # 0.1ロットをずっと持つ：その時の指数の値段で数えた円（今より安かったころは小さい）と、今の値段に直した円
        for nm, f in (("その時の値段", lambda z, i: o[i]), ("今の値段に直す", lambda z, i: px)):
            y = np.zeros(len(t))
            for z in w.itertuples():
                i, j = np.searchsorted(t, np.datetime64(z.t0)), np.searchsorted(t, np.datetime64(z.t1))
                k = f(z, i) * 0.1 * YEN
                dd = (t[i:j] - t[i]).astype("timedelta64[h]").astype(float) / 24
                y[i:j] += (c[i:j] / o[i] - 1 - COST - SWAP * dd / 365) * k
                y[j:] += z.g * k
            Z = pd.Series(y, t)
            Z = Z[Z.index >= "2019-01-01"]
            y23, dn, mo = Z[Z.index >= "2023-01-01"], Z.cummax() - Z, Z.resample("ME").last().diff()
            rows.append(dict(指数=IX[s], 円の数え方=nm, 一年の円=r(Z.iloc[-1] / (95 / 12), 0), 二〇二三年から一年の円=r((y23.iloc[-1] - y23.iloc[0]) / (47 / 12), 0), 含み損も入れた落ち込みの円=r(dn.max(), 0), 落ち込みの日=str(dn.idxmax())[:10], 悪い月の円=r(mo.min(), 0), 一番の負けの円=r(min(z.g * f(z, np.searchsorted(t, np.datetime64(z.t0))) * 0.1 * YEN for z in w.itertuples()), 0)))
        u = at * YEN
        print(IX[s], "値段", px, "　0.1ロット", round(px * 0.1 * YEN), "円分　ATR", r(at, 1), "＝0.1ロットで", round(0.1 * u), "円（97.5万円の", r(100 * 0.1 * u / 975_000, 2), "%）　資金の0.5%にちょうどよい資金", round(0.1 * u / 0.005 / 10_000), "万円　スワップ 1日", round(px * 0.1 * YEN * SWAP / 365), "円")
    print(pd.DataFrame(rows).to_string(index=False))
    writer("real_yen.csv", rows)


# ---------------------------------------------------------------- 道具の確かめ
def check():
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    d = load("GSPC")
    c = d.close.to_numpy()
    # 1. RSI(2) を、1日ずつの足し引きで数え直す
    u = w = 0.0
    R = np.full(len(c), np.nan)
    for i in range(1, len(c)):
        x = c[i] - c[i - 1]
        u, w = (u + max(x, 0)) / 2, (w + max(-x, 0)) / 2
        R[i] = 100 * u / (u + w) if u + w else np.nan
    print("1. RSI(2)", bad(np.nanmax(np.abs(R[50:] - rsi(d.close).to_numpy()[50:])) < 1e-9))
    # 2. A の売買を、1日ずつ見て決める遅い数え方で（買う線をわざと11にした時は、ちがう売買になるはず）
    def slowly(lo):
        hold, T = None, []
        for i in range(200, len(c)):
            m5, m200 = c[i - 4:i + 1].mean(), c[i - 199:i + 1].mean()
            if hold is not None and (c[i] > m5 or i == len(c) - 1):
                T.append((hold, i))
                hold = None
            if hold is None and R[i] < lo and c[i] > m200 and i < len(c) - 1:
                hold = i
        return np.array(T)

    A = trades(d, "A")
    A = A[A[:, 0] >= 200]
    T, W = slowly(10), slowly(11)
    print("2. A の売買", len(A), "回。遅い数え方と", bad(T.shape == A.shape and (T == A).all()), "　買う線を11にすると", len(W), "回で、ちがう売買に", bad(W.shape != A.shape))
    # 3. 月ごとの足し上げと、1回ずつの合計（スワップと費用も）
    g, _, tr = each(d, A, 2009, 2026)
    v = monthly(c, d.index.to_numpy(), tr)
    print("3. 月ごとの合計と1回ずつの合計の差", f"{abs(v.sum() - g.sum()):.2e}", bad(abs(v.sum() - g.sum()) < 1e-9))
    # 4. 日付がそろっているか：Yahoo の引けと、その日のニューヨーク16時の CFD の値段
    for s in MAIN:
        H, y = hourly(s), load(s)
        t = (y.index + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        q = H.c.reindex(t - pd.Timedelta(hours=1)).to_numpy()
        e = 100 * np.abs(q / y.close.to_numpy() - 1)
        p = 100 * np.abs(H.c.reindex(t - pd.Timedelta(hours=25)).to_numpy() / y.close.to_numpy() - 1)
        f = np.isfinite(e)
        print(f"4. {IX[s]}：引けと16時の CFD の差の真ん中 {np.nanmedian(e):.3f}%・99%点 {np.nanquantile(e, .99):.3f}%（{int(f.sum())} 日）", bad(np.nanmedian(e) < 0.1), f"　1日ずらすと {np.nanmedian(p):.3f}%")
        tm, _ = morning(s)
        k = shift(y, np.stack([np.arange(len(y)), np.arange(len(y))], 1), tm)[:, 0]
        z = (k < len(tm)) & (y.index >= tm[0])
        gap = (tm[k[z]] - t[z]) / pd.Timedelta(hours=1)
        print(f"   引けから次の朝9時まで：いちばん短い {gap.min():.0f} 時間・真ん中 {np.median(gap):.0f} 時間・いちばん長い {gap.max():.0f} 時間", bad(gap.min() >= 3))


if __name__ == "__main__":
    dict(check=check, one=one, two=two, old=old, deep=deep, wf=wf, use=use, mix=mix, real=real)[sys.argv[3]]()
