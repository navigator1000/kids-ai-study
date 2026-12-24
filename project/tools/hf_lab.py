#!/usr/bin/env python3
"""月末の為替ヘッジの組み直しに、ロンドンの午後4時の前に乗る（第77部、2026-12-24）。計画書 research/hedge_fix.md。

使い方：python3 -I -W ignore project/tools/hf_lab.py <ユーロ・ポンド・豪ドルの時間足> <ドル円の時間足> <Yahoo の日足> <a144.npy> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FX, UJ, YD, A144, CMD = sys.argv[1:6]
sys.argv = ["x", FX, UJ, "x"]
import fs_lab as FS                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "hedge_fix")
r4, stab, tval, NM = FS.r4, FS.stab, FS.tval, FS.NM
HOME = {"EURUSD": ("GDAXI", "FCHI"), "GBPUSD": ("FTSE",), "AUDUSD": ("AXJO",), "USDJPY": ("N225",)}
A, B, SETS = 8, 16, 2000


def close(s):
    """その国の日付をつけた引け"""
    q = json.load(open(os.path.join(YD, s + ".json")))["chart"]["result"][0]
    t = pd.to_datetime(q["timestamp"], unit="s", utc=True).tz_convert(q["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize()
    v = pd.Series(np.array(q["indicators"]["quote"][0]["close"], float), index=t).dropna()
    return v[~v.index.duplicated(keep="last")]


def mtd(c, D):
    """D の前の日までに終わった引けで見た、月初めからの動き"""
    x, t = c.to_numpy(), c.index.to_numpy()
    k = np.searchsorted(t, D.to_numpy(), side="left") - 1                # D より前の最後の引け
    k0 = np.searchsorted(t, D.to_period("M").to_timestamp().to_numpy(), side="left") - 1                 # 前の月の最後の引け
    return x[k] / x[k0] - 1


class Tab:
    def __init__(self):
        self.P, self.us, self.rel = {}, {}, {}
        g = close("GSPC")
        for nm in FS.MK:
            P = FS.table(FS.raw(nm), "Europe/London")
            self.P[nm] = P
            u = mtd(g, P.index)
            self.us[nm] = u
            self.rel[nm] = u - np.mean([mtd(close(s), P.index) for s in HOME[nm]], axis=0)

    def side(self, nm, way):
        """ドルを売る向き（米国株が勝った月）を、その通貨の売り買いに直す"""
        return np.sign(self.rel[nm] if way == "差" else self.us[nm]) * FS.MK[nm][3]

    def rows(self, nm, a, b, way, rows=None, mult=1.0):
        P = self.P[nm]
        k = np.flatnonzero(FS.ends(P)) if rows is None else rows
        g, R, c, cc = FS.pay(P.iloc[k], a, b, self.side(nm, way)[k], FS.MK[nm][2])
        return P.index[k], g, R - mult * c, cc

    def month(self, a=A, b=B, way="差", mult=1.0, pick=None):
        v = np.zeros(NM)
        for nm in self.P:
            d, _, R, _ = self.rows(nm, a, b, way, None if pick is None else pick[nm], mult)
            v += FS.months(d, R) / len(self.P)
        return v

    def pct(self, a=A, b=B, way="差", net=False):
        """月ごとの、4つの平均の値動き（%）"""
        D = {}
        for nm in self.P:
            d, g, _, c = self.rows(nm, a, b, way)
            D[nm] = pd.Series(100 * (g - c if net else g), d.to_period("M"))
        return pd.DataFrame(D)


def check():
    T = Tab()
    # 部品を使わない数え直し：月末の日・前の日までの株の動き・朝8時と16時の値段
    bad = n = 0
    raws = {nm: dict(zip(*(lambda h: (h.t, h.o))(FS.raw(nm)))) for nm in FS.MK}
    cl = {s: close(s) for q in HOME.values() for s in q}
    cl["GSPC"] = close("GSPC")
    X = {nm: T.pct()[nm] for nm in FS.MK}
    for y in range(2017, 2027):
        for m in (1, 3, 6, 7, 10, 11):
            d = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
            while d.dayofweek > 4:
                d -= pd.Timedelta(days=1)

            def mv(s):
                c = cl[s]
                return c[c.index < d].iloc[-1] / c[c.index < pd.Timestamp(y, m, 1)].iloc[-1] - 1
            s0 = 1 if pd.Timestamp(d, tz="Europe/London").utcoffset().total_seconds() == 3600 else 0
            for nm, hm in HOME.items():
                r = mv("GSPC") - sum(mv(s) for s in hm) / len(hm)
                e, x = (raws[nm].get(int(d.timestamp()) + (k - s0) * 3600) for k in (A, B))
                if e is None or x is None or pd.Period(d, "M") not in X[nm].index:
                    continue
                g = 100 * (x / e - 1) * np.sign(r) * FS.MK[nm][3]
                n += 1
                bad += abs(g - X[nm][pd.Period(d, "M")]) > 1e-9
    print("月末の成績の数え直し", n, "個、違い", bad)
    assert bad == 0 and n > 200
    # わざと1日ずらした日付なら、合わなくなるか
    k = {nm: np.flatnonzero(FS.ends(P)) - 1 for nm, P in T.P.items()}
    print("1日前にずらすと、同じ値になる割合", r4(np.mean([np.isclose(T.rows(nm, A, B, "差", k[nm])[1] * 100, X[nm].to_numpy()).mean() for nm in FS.MK]), 3))
    for nm in FS.MK:
        e = FS.ends(T.P[nm])
        print(nm, "月末", int(e.sum()), "回　ドルを売る月の割合", r4(100 * (T.rel[nm][e] > 0).mean(), 0), "%　差の大きさの真ん中", r4(100 * np.median(np.abs(T.rel[nm][e])), 2), "%　S&P500 だけと同じ向き", r4(100 * (np.sign(T.rel[nm][e]) == np.sign(T.us[nm][e])).mean(), 0), "%")


def run():
    os.makedirs(OUT, exist_ok=True)
    T = Tab()
    v, v2 = T.month(), T.month(mult=2)
    s = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
    near = [dict(入る=a, 向き=w, 安定度=r4(stab(T.month(a=a, way=w))), 平均_費用の前=r4(T.pct(a=a, way=w).mean(axis=1).mean(), 3)) for a in (7, 8, 9, 10, 12, 14) for w in ("差", "S&P500だけ")]
    N = pd.DataFrame(near)
    N.to_csv(os.path.join(OUT, "near.csv"), index=False)
    med = float(np.median([stab(T.month(a=a, way=w)) for a in (7, 8, 9, 10, 12, 14) for w in ("差", "S&P500だけ")]))
    # でたらめ：同じ月の、月末でない日（月の6日目より後）
    rng, Z = np.random.default_rng(77), []
    U = {}
    for nm, P in T.P.items():
        m = np.asarray(P.index.year * 12 + P.index.month)
        e = FS.ends(P)
        k = pd.Series(m).groupby(m).cumcount().to_numpy()
        U[nm] = [np.flatnonzero((m == q) & ~e & (k >= 5) & np.isfinite(P[A].to_numpy() * P[B].to_numpy())) for q in np.unique(m[e])]
    for _ in range(SETS):
        u = rng.random(max(len(q) for q in U.values()))
        Z.append(stab(T.month(pick={nm: np.array([q[int(u[i] * len(q))] for i, q in enumerate(U[nm]) if len(q)]) for nm in U})))
    f95 = float(np.quantile(Z, .95))
    g, h = T.pct().mean(axis=1), T.pct(net=True).mean(axis=1)
    old = h[h.index < "2019-01"]
    t0 = tval(g)
    star = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > f95
    tri = s[0] >= .5 and s[3] >= 0
    L = ["★" if star else "△" if tri else "×", "○" if med >= .5 else "×", "○" if old.mean() > 0 and t0 >= 2 else "×"]
    R = pd.DataFrame([dict(安定度=r4(s[0]), 二一から二三=r4(s[1]), 二四から二六=r4(s[2]), 費用2倍=r4(s[3]), でたらめの真ん中=r4(np.median(Z)), でたらめの95点=r4(f95), 近い形の真ん中=r4(med), 平均_費用の前=r4(g.mean(), 4), t=r4(t0), 平均_費用の後=r4(h.mean(), 4), 一七から一八の後=r4(old.mean(), 4), 回数=len(g), 線="".join(L))])
    R.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(R.T.to_string(header=False))
    print(N.to_string(index=False))
    q = T.pct()
    E = pd.DataFrame({nm: dict(平均=r4(q[nm].mean(), 3), t=r4(tval(q[nm].dropna())), ドルを売る月=r4(q[nm][T.rows(nm, A, B, "差")[0].to_period("M")[T.side(nm, "差")[FS.ends(T.P[nm])] * FS.MK[nm][3] > 0]].mean(), 3), ドルを買う月=r4(q[nm][T.rows(nm, A, B, "差")[0].to_period("M")[T.side(nm, "差")[FS.ends(T.P[nm])] * FS.MK[nm][3] < 0]].mean(), 3)) for nm in FS.MK})
    E.to_csv(os.path.join(OUT, "each.csv"))
    print("通貨ごと（費用の前、%）\n", E.to_string())
    print("年ごと（費用の後、%の合計）", h.groupby(h.index.year).sum().round(2).to_dict())
    after = {}
    for b in (17, 18, 20):
        after[b] = {nm: T.rows(nm, 16, b, "差")[1] for nm in FS.MK}
    print("参考：16時の後、同じ向きに持ち続けた時の平均（%、費用の前）", {b: r4(100 * np.nanmean([np.nanmean(x) for x in q.values()]), 4) for b, q in after.items()})


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
