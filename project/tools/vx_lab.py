#!/usr/bin/env python3
"""VIX が跳ねた時に S&P500 とナスダック100を買う（第37部、2026-12-24）。計画書 research/vix_dip.md。

使い方：python3 -I -W ignore project/tools/vx_lab.py <日足> <指数> <VIX.json の場所> check|run   （<日足>・<指数> は ix_lab.py と同じ場所）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
VJ, CMD = sys.argv[3], sys.argv[4]
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], "x+v"]                 # スワップは Vantage の年7.9%
import ix_lab as I                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "vix_dip")
SETS = 1000
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
base_rule = I.rule
SPX = None


def vix():
    j = json.load(open(os.path.join(VJ, "VIX.json")))["chart"]["result"][0]
    ix = pd.to_datetime([pd.Timestamp(0) + pd.Timedelta(seconds=x) for x in j["timestamp"]]).normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=ix, dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")]


VX = vix()


def rule(d, k):
    """k＝("V1", 離れ, 日数, 200日平均を見るか) か ("V2", 上からの割合, 持つ日数)。ほかは ix_lab のまま"""
    global SPX
    if not (isinstance(k, tuple) and str(k[0]).startswith("V")):
        return base_rule(d, k)
    if SPX is None:
        SPX = I.load("GSPC").close
    v = VX.reindex(d.index)                                              # VIX のない日は印を出さない
    if k[0] == "V1":
        hi = v > v.rolling(10).mean() * (1 + k[1])
        b = hi.rolling(k[2]).sum() == k[2]
        if k[3]:
            b &= (SPX > SPX.rolling(200).mean()).reindex(d.index).fillna(False).astype(bool)
        return b, I.rsi(d.close) > 65
    u = v.diff()
    b = u >= u.shift(1).rolling(250).quantile(1 - k[1])
    return b, pd.Series(False, d.index)                                  # 売りは下の trades で日数を見る


def trades(d, k):
    if isinstance(k, tuple) and k[0] == "V2":
        b = np.asarray(rule(d, k)[0].fillna(False), bool) & np.asarray(d.close.rolling(200).mean().notna())
        out, free = [], 0
        for i in np.flatnonzero(b):
            if i >= free and i + k[2] < len(d):
                out.append((i, i + k[2]))
                free = i + k[2]
        return np.array(out, int).reshape(-1, 2)
    return base_trades(d, k)


base_trades = I.trades
I.rule, I.trades = rule, trades
MAIN = {"V1": ("V1", 0.05, 3, True), "V2": ("V2", 0.05, 1)}
NEAR = {"V1": [("V1", a, n, u) for a in (.03, .05, .07, .10) for n in (1, 2, 3) for u in (True, False)], "V2": [("V2", a, n) for a in (.02, .05, .10) for n in (1, 2, 3, 5)]}


def check():
    d = I.load("GSPC")
    print("S&P500", len(d), d.index[0].date(), d.index[-1].date(), "　VIX", len(VX), "　S&P500 があって VIX がない日", int(VX.reindex(d.index)[d.index >= VX.index[0]].isna().sum()))
    q = I.practical("B", coins=("GSPC",))
    print("IXDIP-B（S&P500 だけ）の2019年からの安定度", r4(I.stab(q[0][120:])), "（前の数字 0.98）")
    assert abs(I.stab(q[0][120:]) - 0.98) < 0.01
    # 部品を使わない数え直し：V1 の買う日
    b = np.asarray(rule(d, MAIN["V1"])[0], bool)
    v, c = VX.to_dict(), d.close
    bad = n = 0
    L = list(d.index)
    for i in range(3000, len(L), 7):
        ok = c.iloc[i] > np.mean(c.iloc[i - 199:i + 1])
        for j in (i, i - 1, i - 2):
            w = [v.get(L[q]) for q in range(j - 9, j + 1)]
            ok = ok and all(x is not None for x in w) and w[-1] > np.mean(w) * 1.05
        n += 1
        bad += ok != b[i]
    print("V1 の合図の数え直し", n, "日、違い", bad)
    assert bad == 0
    for k, m in MAIN.items():
        t = trades(d, m)
        print(k, "S&P500 の回数", len(t), "　2019年から", int((d.index[t[:, 0]] >= "2019-01-01").sum()), "　持つ日数の平均", r4((t[:, 1] - t[:, 0]).mean(), 1))


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, rows, near = np.random.default_rng(37), [], []
    D = {s: I.load(s) for s in I.MAIN}
    P = {s: I.morning(s) for s in I.MAIN}
    W = {s: (D[s].close / I.atr(D[s])).reindex(P[s][0].normalize() - pd.Timedelta(days=1), method="ffill").to_numpy() for s in I.MAIN}
    dip = {}
    for i, j in base_trades(D["GSPC"], "B"):
        for q in range(i, j):
            dip[q] = True
    for nm, k in MAIN.items():
        g = np.concatenate([I.each(D[s], trades(D[s], k), 2009, 2018)[0] for s in I.MAIN])
        v, q = I.practical(k)
        w = I.practical(k, cost=2 * I.COST)[0]
        x = v[120:]
        s4 = [I.stab(x), I.stab(x[24:60]), I.stab(x[60:]), I.stab(w[120:])]
        F = []
        for _ in range(SETS):
            f = np.zeros(I.NM)
            for s in I.MAIN:
                z = q[q.s == s]
                t, px = P[s]
                i0 = int(np.searchsorted(t.to_numpy(), np.datetime64("2019-01-01")))
                h = (z.b - z.a).to_numpy()
                i = rng.integers(i0, len(t) - h.max() - 1, len(h))
                f += I.monthly(px, t.to_numpy(), np.stack([i, i + h], 1), W[s][i]) / len(I.MAIN)
            F.append(I.stab(f[120:]))
        p95 = float(np.quantile(F, .95))
        med = []
        for m in NEAR[nm]:
            med.append(I.stab(I.practical(m)[0][120:]))
            near.append(dict(形=nm, 決まり="・".join(str(z) for z in m[1:]), 安定度=r4(med[-1])))
        tr = trades(D["GSPC"], k)
        free = np.array([i not in dip for i, _ in tr])
        e = I.each(D["GSPC"], tr, 1990, 2026)[0]
        yy = (D["GSPC"].index[tr[:, 0]].year >= 1990) & (D["GSPC"].index[tr[:, 0]].year <= 2026)
        a = e[free[yy]]
        l = [g.mean() > 0 and I.tstat(g) >= 2, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(med) >= .5, a.mean() > 0 and I.tstat(a) >= 1.5]
        ans = "★（仮）" if all(l[:3]) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"
        z = q[q.t0 >= "2019-01-01"]
        rows.append(dict(形=nm, 二〇〇九から一八年=f"{len(g)}回 {100 * g.mean():+.3f}%（t {I.tstat(g):.2f}）", 二〇一九年からの回数=len(z), 一回パーセント=r4(100 * z.g.mean(), 3), t値=r4(I.tstat(z.g.to_numpy())), 勝率=r4(100 * (z.g > 0).mean(), 1), 一番の負け=r4(100 * z.g.min(), 1), 持つ日数=r4(z.days.mean(), 1),
                         二〇一九年から=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(med)), 近い形の幅=f"{min(med):.2f}〜{max(med):.2f}",
                         押し目買いが持っていない日=f"{len(a)}回 {100 * a.mean():+.3f}%（t {I.tstat(a):.2f}）", 押し目買いと重なる割合=r4(100 * (1 - free[yy].mean()), 0), 線="".join("○" if u else "×" for u in l), 答え=ans + ("" if l[3] else "、押し目買いと同じもの")))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    E = []
    for nm, k in MAIN.items():
        for a, b in ((1990, 1999), (2000, 2008), (2009, 2018), (2019, 2026)):
            for s in I.MAIN:
                g = I.each(D[s], trades(D[s], k), a, b)[0]
                E.append(dict(形=nm, 物=s, 年=f"{a}〜{b}", 回数=len(g), 一回パーセント=r4(100 * g.mean(), 3), t値=r4(I.tstat(g))))
    pd.DataFrame(E).to_csv(os.path.join(OUT, "eras.csv"), index=False)
    print(pd.DataFrame(E).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
