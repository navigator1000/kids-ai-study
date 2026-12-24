#!/usr/bin/env python3
"""「何月は上がる」は使えるのか：季節の総当たり（第60部、2026-12-24）。計画書 research/seasons.md。

使い方：python3 -I -W ignore project/tools/sn_lab.py <Yahoo の日足> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "seasons")
YD, CMD = sys.argv[1:3]
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
# 名前: (ファイル, 数え始めの年, 往復の費用, 買いのスワップの年率)
MK = {"S&P500": ("GSPC_all", 1970, .0002, .079), "ナスダック100": ("NDX", 1990, .0002, .079), "日経225": ("N225", 1970, .0004, .079), "ドイツ40": ("GDAXI", 1988, .0002, .079), "英国100": ("FTSE", 1984, .0002, .079), "香港50": ("HSI", 1987, .0004, .079),
      "金": ("GCF", 2000, .0002, .079), "銀": ("SIF", 2000, .001, .079), "原油": ("CLF", 2000, .001, .10), "ドル円": ("USDJPYX", 1996, .00011, 0), "ユーロドル": ("EURUSDX", 2004, .00013, 0), "ポンドドル": ("GBPUSDX", 2004, .00014, 0), "豪ドル米ドル": ("AUDUSDX", 2006, .00022, 0)}
EXTRA = {"BTC": ("BTCD", 2014, .000535, .25)}
Y0, Y1 = 1970, 2026
SPLIT = 2013
SAY = [("S&P500", "5月に売れ（5〜10月の売り）", 5, 6, -1), ("S&P500", "11〜4月の買い", 11, 6, 1), ("S&P500", "9月の売り", 9, 1, -1), ("S&P500", "12月の買い（年末ラリー）", 12, 1, 1), ("S&P500", "1月の買い", 1, 1, 1),
       ("日経225", "11〜4月の買い", 11, 6, 1), ("日経225", "8月の売り", 8, 1, -1), ("金", "1月の買い", 1, 1, 1), ("金", "8〜9月の買い", 8, 2, 1), ("原油", "2〜6月の買い", 2, 5, 1),
       ("ドル円", "8月の売り（夏の円高）", 8, 1, -1), ("ドル円", "12月の買い", 12, 1, 1), ("BTC", "10月の買い（アップトーバー）", 10, 1, 1), ("BTC", "9月の売り", 9, 1, -1), ("BTC", "10〜12月の買い", 10, 3, 1)]


def monthly(f, y):
    j = json.load(open(os.path.join(YD, f + ".json")))["chart"]["result"][0]
    t = pd.to_datetime(np.array(j["timestamp"]) + j["meta"].get("gmtoffset", 0), unit="s")
    c = pd.Series(j["indicators"]["quote"][0]["close"], t).astype(float).dropna()
    c = c[(c.index < "2026-12-01") & (c > 0)]
    m = c.groupby(c.index.to_period("M")).last()
    r = (m / m.shift() - 1).iloc[1:]
    r = r[r.index >= pd.Period(f"{y}-01")]
    return r.reindex(pd.period_range(f"{Y0}-01", f"{Y1}-12", freq="M"))


def table(mk=MK):
    return np.stack([monthly(f, y).to_numpy() for f, y, _, _ in mk.values()], 1)      # 月 × 市場


def windows(R, mk=MK, mult=1.0):
    """年 × 始まりの月 × 長さ × 市場 × 向き の成績（複利、費用とスワップの後）"""
    n = len(R)
    L = np.log1p(R)
    out = np.full((n, 6, R.shape[1], 2), np.nan)
    cost, sw = (np.array([v[k] for v in mk.values()]) for k in (2, 3))
    cs = np.vstack([np.zeros(R.shape[1]), np.cumsum(np.nan_to_num(L), 0)])
    ok = np.vstack([np.zeros(R.shape[1]), np.cumsum(np.isfinite(L), 0)])
    for k in range(1, 7):
        g = np.expm1(cs[k:] - cs[:-k])
        g = np.where(ok[k:] - ok[:-k] == k, g, np.nan)
        out[:n - k + 1, k - 1, :, 0] = g - mult * cost - sw * k / 12
        out[:n - k + 1, k - 1, :, 1] = -g - mult * cost
    return out.reshape(n // 12, 12, 6, R.shape[1], 2)


def tv(x):
    n = np.isfinite(x).sum(0)
    with np.errstate(all="ignore"):
        t = np.nanmean(x, 0) / np.nanstd(x, 0, ddof=1) * np.sqrt(n)
    return np.where(n >= 7, t, np.nan)


def halves(W):
    k = SPLIT - Y0
    a, b = tv(W[:k]), tv(W[k:])
    z = np.isfinite(a) & np.isfinite(b)
    return np.where(z, a, np.nan), np.where(z, b, np.nan)


def check():
    R = table()
    for m, nm in enumerate(MK):
        z = np.where(np.isfinite(R[:, m]))[0]
        print(nm, f"{Y0 + z[0] // 12}-{z[0] % 12 + 1:02d}〜{Y0 + z[-1] // 12}-{z[-1] % 12 + 1:02d}", len(z), "か月、抜け", int(z[-1] - z[0] + 1 - len(z)), "　月の平均", r4(100 * np.nanmean(R[:, m]), 2), "%　最大", r4(100 * np.nanmax(np.abs(R[:, m])), 0), "%")
    W = windows(R)
    rng, bad = np.random.default_rng(1), 0
    for _ in range(3000):
        y, s, k, m, d = int(rng.integers(0, Y1 - Y0 + 1)), int(rng.integers(12)), int(rng.integers(1, 7)), int(rng.integers(len(MK))), int(rng.integers(2))
        f, _, c, sw = list(MK.values())[m]
        i = y * 12 + s
        v = [R[j, m] if j < len(R) else np.nan for j in range(i, i + k)]
        p = 1.0
        for q in v:
            p *= 1 + q
        w = (p - 1 - c - sw * k / 12) if d == 0 else (1 - p - c)
        h = W[y, s, k - 1, m, d]
        bad += not ((np.isnan(w) and np.isnan(h)) or abs(w - h) < 1e-9)
    print("数え直し 3000回、違い", bad)
    a, b = halves(W)
    print("数えられる形", int(np.isfinite(a).sum()))
    # でたらめの作り方の確かめ：年ごとに回しても、1年の合計は同じ
    Z = turn(R, np.random.default_rng(0))
    e = np.nanmax(np.abs(np.nansum(Z.reshape(-1, 12, len(MK)), 1) - np.nansum(R.reshape(-1, 12, len(MK)), 1)))
    print("年ごとに回した時の、1年の合計の違い", e)
    assert bad == 0 and e < 1e-9


def turn(R, rng):
    Q = R.reshape(-1, 12, R.shape[1])
    k = rng.integers(0, 12, len(Q))
    ix = (np.arange(12)[None] + k[:, None]) % 12
    return np.take_along_axis(Q, ix[:, :, None], 1).reshape(R.shape)


def run():
    os.makedirs(OUT, exist_ok=True)
    R, rng = table(), np.random.default_rng(60)
    W = windows(R)
    a, b = halves(W)
    pick = np.nan_to_num(a) >= 2
    hit = int((pick & (np.nan_to_num(b) >= 2)).sum())
    F = []
    for _ in range(500):
        x, y = halves(windows(turn(R, rng)))
        p = np.nan_to_num(x) >= 2
        F.append((p.sum(), (p & (np.nan_to_num(y) >= 2)).sum(), np.median(y[p]) if p.any() else np.nan))
    F = np.array(F)
    l = [bool(pick.any()) and np.median(b[pick]) >= 1, hit > np.quantile(F[:, 1], .95)]
    M = dict(数えた形=int(np.isfinite(a).sum()), 前半で2以上=int(pick.sum()), でたらめの真ん中=int(np.median(F[:, 0])), でたらめの95点=int(np.quantile(F[:, 0], .95)), その後のtの真ん中=r4(np.median(b[pick])) if pick.any() else "", でたらめのその後の真ん中=r4(np.nanmedian(F[:, 2])), 両方で2以上=hit, 両方のでたらめの真ん中=int(np.median(F[:, 1])), 両方のでたらめの95点=int(np.quantile(F[:, 1], .95)), 線="".join("○" if q else "×" for q in l))
    print(M)
    pd.DataFrame([M]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    nm = list(MK)
    k = SPLIT - Y0

    def row(i):
        s, n, m, d = np.unravel_index(i, a.shape)
        w = W[:, s, n, m, d]
        return dict(市場=nm[m], 向き="買い" if d == 0 else "売り", 期間=f"{s + 1}月から{n + 1}か月", 二〇一二年まで_平均=r4(100 * np.nanmean(w[:k])), t=r4(a[s, n, m, d]), 二〇一三年から_平均=r4(100 * np.nanmean(w[k:])), その後のt=r4(b[s, n, m, d]), その後の勝ち=f"{int((w[k:] > 0).sum())}/{int(np.isfinite(w[k:]).sum())}年")
    T = pd.DataFrame([row(i) for i in np.argsort(-np.nan_to_num(a, nan=-9).ravel())[:20]])
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print("2012年までで良かった20通り\n", T.to_string(index=False))
    q = np.minimum(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9))
    B = pd.DataFrame([row(i) for i in np.argsort(-q.ravel())[:12]])
    B.to_csv(os.path.join(OUT, "both.csv"), index=False)
    print("後から見て、両方が良かった12通り（候補にはしない）\n", B.to_string(index=False))
    E = pd.DataFrame([dict(市場=x, 前半で2以上=int(pick[:, :, m].sum()), そのうち後半も2以上=int((pick[:, :, m] & (np.nan_to_num(b[:, :, m]) >= 2)).sum()), その後のtの真ん中=r4(np.median(b[:, :, m][pick[:, :, m]])) if pick[:, :, m].any() else "") for m, x in enumerate(nm)])
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    A = {**MK, **EXTRA}
    RA = table(A)
    WA, W0 = windows(RA, A), windows(RA, {n: (v[0], v[1], 0, 0) for n, v in A.items()})
    G = []
    for x, tx, s, n, d in SAY:
        m, dd = list(A).index(x), 0 if d > 0 else 1
        w, g = WA[:, s - 1, n - 1, m, dd], W0[:, s - 1, n - 1, m, dd]
        z = np.isfinite(w)
        o = w[k:][z[k:]]
        G.append(dict(市場=x, 言い伝え=tx, 年数=int(z.sum()), 費用の前の平均=r4(100 * g[z].mean()), 費用の後の平均=r4(100 * w[z].mean()), 勝ち=f"{int((w[z] > 0).sum())}/{int(z.sum())}", t=r4(tv(w[:, None])[0]), 二〇一三年からの平均=r4(100 * o.mean()), 勝ち_2013年から=f"{int((o > 0).sum())}/{len(o)}", t_2013年から=r4(tv(o[:, None])[0]), 一番の負け=r4(100 * w[z].min(), 1)))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "sayings.csv"), index=False)
    print(G.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
