#!/usr/bin/env python3
"""サヤ取り（第44部、2026-12-24）。計画書 research/pair_index.md。

使い方：python3 -I -W ignore project/tools/pr_lab.py <Yahoo の日足> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "pair_index")
SWAP, SETS = 0.079, 2000
r4, stab, tval = Q.r4, Q.stab, Q.tval
PAIRS = {"ナスダック100とS&P500": ("NDX", "GSPC_all", .0004, "米"), "ナスダック100とダウ": ("NDX", "DIA", .0004, "米"), "金と銀": ("GLD", "SLV", .0012, "金"), "ドイツとフランス": ("GDAXI", "FCHI", .0006, "欧"), "ドイツと英国": ("GDAXI", "FTSE", .0006, "欧")}
BASE = (60, 2.0, 20)


def close(n):
    j = json.load(open(os.path.join(sys.argv[1], n + ".json")))["chart"]["result"][0]
    off = j["meta"].get("gmtoffset", 0)
    t = pd.to_datetime(np.array(j["timestamp"]) + max(off, 0), unit="s").normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], t, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s[(s.index >= "1990-01-01") & (s.index < "2026-12-01") & (s > 0)]


def ratio(p):
    a, b, _, _ = PAIRS[p]
    x = pd.concat([close(a), close(b)], axis=1).dropna()
    return np.log(x.iloc[:, 0] / x.iloc[:, 1])


def trades(L, n, z0, mx, late=0):
    """戻り向きの取引：入る番号・出る番号・向き（−1＝差が高いので売る）・差の動き・1R"""
    v = L.to_numpy()
    m, s = L.rolling(n).mean().to_numpy(), L.rolling(n).std().to_numpy()
    sd = L.diff().rolling(60).std().to_numpy()
    z = (v - m) / s
    T, i, N = [], max(n, 61), len(v)
    while i < N - 1:
        if not np.isfinite(z[i]) or abs(z[i]) < z0:
            i += 1
            continue
        d = -np.sign(z[i])
        j = i + 1
        while j < N - 1 and j - i < mx and np.sign(z[j]) == -d:
            j += 1
        a, b = min(i + late, N - 1), min(j + late, N - 1)
        T.append((a, b, d, d * (v[b] - v[a]), 2 * sd[i]))
        i = j + 1 if j > i else i + 1
    return np.array(T).reshape(-1, 5)


def result(L, T, c, side=1.0, mult=1.0):
    """side＝1 は戻り、−1 はつづき（取引ごとの並びでもよい）。費用とスワップ（片側だけ）の後"""
    a, b = T[:, 0].astype(int), T[:, 1].astype(int)
    days = (L.index[b] - L.index[a]).days.to_numpy()
    g = side * T[:, 3] - mult * (c + SWAP * days / 365)
    return L.index[a], g, g / T[:, 4]


def total(D, X, side=1.0, mult=1.0, start=2019, n=95, only=None):
    v, w = np.zeros(n), 0
    for p in D:
        if only and p != only:
            continue
        d, g, R = result(D[p], X[p], PAIRS[p][2], side if np.isscalar(side) else side[p], mult)
        m = np.asarray((d.year - start) * 12 + d.month - 1)
        z = (m >= 0) & (m < n)
        v += np.bincount(m[z], 0.5 * R[z], n)
        w += 1
    return v / w


def check():
    for p in PAIRS:
        L = ratio(p)
        T = trades(L, *BASE)
        print(p, L.index[0].date(), L.index[-1].date(), len(L), "日　1日の差の動き", r4(100 * L.diff().std()), "%　取引", len(T), "回、持った日数の真ん中", int(np.median(T[:, 1] - T[:, 0])))
        # 部品を使わない数え直し
        v, bad, free, k = L.tolist(), 0, 0, 0
        for i in range(61, len(v) - 1):
            if i < free:
                continue
            w = v[i - 59:i + 1]
            m = sum(w) / 60
            s = (sum((q - m) ** 2 for q in w) / 59) ** .5
            if abs(v[i] - m) < 2 * s:
                continue
            up, j = v[i] > m, i + 1
            while j < len(v) - 1 and j - i < 20:
                w = v[j - 59:j + 1]
                if (v[j] > sum(w) / 60) != up:
                    break
                j += 1
            e = (v[i] - v[j]) if up else (v[j] - v[i])
            bad += not (int(T[k, 0]) == i and int(T[k, 1]) == j and abs(T[k, 3] - e) < 1e-9)
            k, free = k + 1, j + 1
        print("  数え直し", k, "回、違い", bad)
        assert bad == 0 and k == len(T)


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, D = np.random.default_rng(44), {p: ratio(p) for p in PAIRS}
    X = {p: trades(D[p], *BASE) for p in D}
    Z = {p: trades(D[p], *BASE, late=1) for p in D}
    G = [(n, z, m) for n in (20, 60, 120) for z in (1.5, 2.0, 2.5) for m in (10, 20, 40)]
    N = {q: {p: trades(D[p], *q) for p in D} for q in G}
    grp = {p: PAIRS[p][3] for p in D}
    F = []
    for _ in range(SETS):                                                # 同じ組の仲間は、同じ月なら同じコイン
        coin = {g: rng.choice([-1.0, 1.0], 1000) for g in "米金欧"}
        F.append(stab(total(D, X, {p: coin[grp[p]][(D[p].index[X[p][:, 0].astype(int)].year - 1990) * 12 + D[p].index[X[p][:, 0].astype(int)].month] for p in D})))
    p95 = float(np.quantile(F, .95))
    rows, near, each = [], [], []
    for nm, s in (("1. 戻り", 1.0), ("2. つづき", -1.0)):
        old = total(D, X, s, start=1990, n=348)                          # 1990〜2018年
        v, v2 = total(D, X, s), total(D, X, s, 2.0)
        s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        md = []
        for q in G:
            md.append(stab(total(D, N[q], s)))
            near.append(dict(形=nm, 平均の日数=q[0], 離れ=q[1], 最長の日数=q[2], 安定度=r4(md[-1])))
        l = [old.mean() > 0 and tval(old) >= 1.5, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(md) >= .5]
        g = np.concatenate([result(D[p], X[p], PAIRS[p][2], s)[1][result(D[p], X[p], PAIRS[p][2], s)[0] >= "2019-01-01"] for p in D])
        rows.append(dict(形=nm, 二〇一八年までの安定度=r4(stab(old)), そのt値=r4(tval(old)), 二〇一九年からの回数=len(g), 一回パーセント=r4(100 * g.mean(), 3), 勝率=r4(100 * (g > 0).mean(), 1), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), 一日おくれ=r4(stab(total(D, Z, s))), でたらめの95点=r4(p95),
                         近い形の真ん中=r4(np.median(md)), 近い形の幅=f"{min(md):.2f}〜{max(md):.2f}", 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
        for p in D:
            d, g, R = result(D[p], X[p], PAIRS[p][2], s)
            o, y = 100 * g[d < "2019-01-01"], 100 * g[d >= "2019-01-01"]
            each.append(dict(形=nm, 組=p, 二〇一八年までの回数=len(o), その平均=r4(o.mean(), 3), そのt値=r4(tval(o)), 二〇一九年からの回数=len(y), 平均=r4(y.mean(), 3), t値=r4(tval(y)), 安定度=r4(stab(total(D, X, s, only=p))), いちばん悪い回=r4(100 * g.min(), 1), 費用とスワップの平均=r4(100 * (s * X[p][:, 3] - g).mean(), 3)))
    T, E = pd.DataFrame(rows), pd.DataFrame(each)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    E.to_csv(os.path.join(OUT, "pairs.csv"), index=False)
    print(T.T.to_string(header=False))
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
