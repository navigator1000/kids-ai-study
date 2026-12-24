#!/usr/bin/env python3
"""週末の BTC の動きを見て、月曜の朝に株価指数を売買する（第40部、2026-12-24）。計画書 research/weekend_btc.md。

使い方：python3 -I -W ignore project/tools/wb_lab.py <指数の時間足> check|run <BTC_15m.csv の場所>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import im_lab as M                                                       # noqa: E402
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "weekend_btc")
COST, SWAP, SETS, H9 = 0.0002, 0.079 / 365, 2000, 3600
r4, stab, tval, months = Q.r4, Q.stab, Q.tval, Q.months
SYM = {"SP500": "USA500IDXUSD", "NAS100": "USATECHIDXUSD", "JPN225": "JPNIDXJPY"}


def btc():
    d = pd.read_csv(os.path.join(sys.argv[3], "BTC_15m.csv"))
    c = [x for x in d.columns if x.lower() in ("t", "time", "open_time", "date")][0]
    t = pd.to_datetime(d[c])
    t = t.dt.tz_localize(None) if t.dt.tz is not None else t
    d.index = (t - pd.Timestamp(0)).dt.total_seconds().astype(np.int64)
    g = d.groupby(d.index // 86400).agg(h=("high", "max"), l=("low", "min"), c=("close", "last"))
    p = g.c.shift()
    atr = ((np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean() / g.c)
    return d.open, atr


def table(nm, O, A):
    """1行＝週末。F 金曜の最後の値段、S 開いた値段、b BTC の動き（値幅の何倍）、q 窓（値幅の何倍）、i 入る足の番号"""
    H = M.hours(SYM[nm])
    t, o, h, l, c = (H[k].to_numpy() for k in ("t", "o", "h", "l", "c"))
    ny = (pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.normalize()
    g = H.assign(d=ny).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
    g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
    p = g.c.shift()
    atr = ((np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean() / g.c)
    L = []
    for i in np.flatnonzero(np.diff(t) >= 40 * 3600) + 1:
        a, b = t[i - 1] + 3600, t[i]
        if a not in O.index or b not in O.index or b - a > 80 * 3600:
            continue
        mon = (b // 86400 + (0 if pd.Timestamp(b, unit="s").dayofweek == 0 else 1)) * 86400      # 月曜の UTC 0時＝日本時間9時
        e = np.searchsorted(t, max(mon, b + 3600))
        if e + 49 >= len(t) or t[e] - b > 12 * 3600:
            continue
        z = atr.asof(pd.Timestamp(a, unit="s").normalize())
        v = A.asof(a // 86400 - 1)
        L.append(dict(k=i, i=e, d=pd.Timestamp(int(t[e]), unit="s"), F=c[i - 1], S=o[i], E=o[e], b=(O[b] / O[a] - 1) / v, q=(o[i] / c[i - 1] - 1) / z, z=z, raw=O[b] / O[a] - 1))
    return pd.DataFrame(L).dropna().reset_index(drop=True), (t, o, h, l)


def follow(T, P, cut=1.0, hold=24, b=None):
    t, o, h, l = P
    b = T.b.to_numpy() if b is None else b
    k = np.flatnonzero(np.abs(b) >= cut)
    s, i = np.sign(b[k]), T.i.to_numpy()[k]
    x = np.searchsorted(t, t[i] + hold * 3600)
    g = s * (o[x] / o[i] - 1) - SWAP * hold / 24 * (s > 0)
    return T.d.to_numpy()[k], g, 1 / T.z.to_numpy()[k]


def fill(T, P, gap=0.2, calm=0.5, hold=24, side=None):
    t, o, h, l = P
    k = np.flatnonzero((T.q.abs() >= gap) & (T.b.abs() < calm) & (np.sign(T.F - T.E) == -np.sign(T.q)))      # 9時にもう埋まっていれば入らない
    G = []
    for j, r in enumerate(T.iloc[k].itertuples()):
        s = -np.sign(r.q) * (1 if side is None else side[j])
        x = np.searchsorted(t, t[r.i] + hold * 3600)
        g = s * (o[x] / o[r.i] - 1)
        dist = abs(r.F / r.E - 1)
        for m in range(r.i, x):
            if (h[m] / r.E - 1 >= dist) if s > 0 else (1 - l[m] / r.E >= dist):
                g = dist
                break
        G.append(g - SWAP * hold / 24 * (s > 0))
    return T.d.to_numpy()[k], np.array(G), 1 / T.z.to_numpy()[k]


def month(L, mult=1.0):
    return sum(months(d, (g - mult * COST) * u) for d, g, u in L) / len(L)


def check():
    O, A = btc()
    print("BTC", len(O), "本", pd.Timestamp(int(O.index[0]), unit="s"), pd.Timestamp(int(O.index[-1]), unit="s"), "　値幅の真ん中", r4(100 * A.median(), 2), "%")
    for nm in SYM:
        T, P = table(nm, O, A)
        z = T.d.dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo")
        print(nm, "週末", len(T), T.d.iloc[0].date(), T.d.iloc[-1].date(), "　入る時刻（日本時間）", z.dt.hour.value_counts().to_dict(), "　BTC が1.0倍以上", int((T.b.abs() >= 1).sum()), "　窓0.2倍以上", int((T.q.abs() >= .2).sum()), "　窓と BTC の相関", r4(np.corrcoef(T.b, T.q)[0, 1], 2))
        assert (z.dt.dayofweek == 0).mean() > 0.97
    # 部品を使わない数え直し（S&P500、1の形）
    T, (t, o, h, l) = table("SP500", O, A)
    d, g, u = follow(T, (t, o, h, l))
    px = dict(zip(t.tolist(), o.tolist()))
    bad = n = 0
    for q, w in zip(d[::5], g[::5]):
        a = int((pd.Timestamp(q) - pd.Timestamp(0)).total_seconds())
        f = max(x for x in t[t < a] if (t[t > x].min() - x) >= 40 * 3600)
        s0 = int(t[t > f].min())
        r = O[s0] / O[int(f) + 3600] - 1
        e = a + 86400
        while e not in px:
            e += 3600
        v = np.sign(r) * (px[e] / px[a] - 1) - (SWAP if r > 0 else 0)
        n += 1
        bad += abs(v - w) > 1e-12
    print("数え直し", n, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    O, A = btc()
    X = {nm: table(nm, O, A) for nm in SYM}
    US = ("SP500", "NAS100")
    rng, rows, near = np.random.default_rng(40), [], []

    def judge(nm, L, med, fakes):
        g = np.concatenate([a[1] for a in L]) - COST
        d = np.concatenate([a[0] for a in L])
        # 同じ週末の2つの指数はまとめて1回と数える
        w = pd.Series(g).groupby(pd.DatetimeIndex(d).normalize()).mean()
        A_, B_ = w[w.index < "2022-01-01"], w[w.index >= "2022-01-01"]
        s4 = [stab(month(L)), stab(month(L)[24:60]), stab(month(L)[60:]), stab(month(L, 2))]
        p95, md = float(np.quantile(fakes, .95)), float(np.median(med))
        l = [w.mean() > 0 and tval(w) >= 2 and A_.mean() > 0 and B_.mean() > 0, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, md >= .5]
        rows.append(dict(形=nm, 週末の数=len(w), 一回パーセント=r4(100 * w.mean(), 3), t値=r4(tval(w)), 勝率=r4(100 * (w > 0).mean(), 1), 一番の負け=r4(100 * w.min(), 2), 二〇二一年まで=f"{100 * A_.mean():+.3f}%（{len(A_)}回）", 二〇二二年から=f"{100 * B_.mean():+.3f}%（{len(B_)}回）", 二〇一九年から=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]),
                         でたらめの95点=r4(p95), 近い形の真ん中=r4(md), 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
    med = []
    for cut in (0.5, 1.0, 1.5):
        for hold in (12, 24, 48):
            for lab, k in (("両方", US), ("S&P500", US[:1]), ("ナスダック100", US[1:]), ("日経225", ("JPN225",))):
                L = [follow(*X[a], cut, hold) for a in k]
                med.append(stab(month(L)))
                near.append(dict(形="1. BTC についていく", 決まり=f"BTC {cut}倍・{hold}時間・{lab}", 回数=len(L[0][0]), 一回パーセント=r4(100 * np.mean(np.concatenate([a[1] for a in L]) - COST), 3), 安定度=r4(med[-1])))
    F = []
    n = min(len(X[a][0]) for a in US)
    for _ in range(SETS):
        p = rng.permutation(n)
        F.append(stab(month([follow(*(X[a][0].iloc[-n:].reset_index(drop=True), X[a][1]), b=X[a][0].b.to_numpy()[-n:][p]) for a in US])))
    judge("1. BTC についていく", [follow(*X[a]) for a in US], med, F)
    med = []
    for gap in (0.1, 0.2, 0.3):
        for calm in (0.3, 0.5, 1.0):
            for hold in (12, 24, 48):
                L = [fill(*X[a], gap, calm, hold) for a in US]
                med.append(stab(month(L)))
                near.append(dict(形="2. BTC が動かなかった窓を埋める", 決まり=f"窓{gap}倍・BTC {calm}倍より小さい・{hold}時間", 回数=len(L[0][0]), 一回パーセント=r4(100 * np.mean(np.concatenate([a[1] for a in L]) - COST), 3), 安定度=r4(med[-1])))
    L = [fill(*X[a]) for a in US]
    R = [fill(*X[a], side=-np.ones(9999)) for a in US]
    F = []
    for _ in range(SETS):
        z = []
        for a, b in zip(L, R):
            c = rng.random(len(a[1])) < .5
            z.append((a[0], np.where(c, a[1], b[1]), a[2]))
        F.append(stab(month(z)))
    judge("2. BTC が動かなかった窓を埋める", L, med, F)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    print(pd.DataFrame(near).to_string(index=False))
    # 参考：BTC の動きの大きさごとに、月曜の指数がどう動いたか（向きは BTC に合わせる、費用の前）
    T, P = X["SP500"]
    W = []
    for lab, k in (("BTC が1.0倍以上 上げた", T.b >= 1), ("0.5〜1.0倍 上げた", (T.b >= .5) & (T.b < 1)), ("0.5倍より小さい", T.b.abs() < .5), ("0.5〜1.0倍 下げた", (T.b <= -.5) & (T.b > -1)), ("1.0倍以上 下げた", T.b <= -1)):
        i = T.i.to_numpy()[k]
        x = np.searchsorted(P[0], P[0][i] + 86400)
        g = 100 * (P[1][x] / P[1][i] - 1)
        W.append(dict(週末のBTC=lab, 回数=int(k.sum()), 開いた時の窓=r4(100 * (T.S / T.F - 1)[k].mean(), 2), 月曜9時からの24時間=r4(g.mean(), 2), t値=r4(tval(g))))
    pd.DataFrame(W).to_csv(os.path.join(OUT, "bins.csv"), index=False)
    print(pd.DataFrame(W).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
