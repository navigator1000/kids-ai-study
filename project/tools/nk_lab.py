#!/usr/bin/env python3
"""日経225の朝9時：窓と逆に入る形と、昼間だけ売る形（第38部、2026-12-24）。計画書 research/nikkei_open.md。

使い方：python3 -I -W ignore project/tools/nk_lab.py <指数の時間足> check|run <N225.json の場所>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import im_lab as M                                                       # noqa: E402
import small_calc as Q                                                # noqa: E402

OUT = os.path.join(HERE, "..", "research", "nikkei_open")
COST, SETS, NM = 0.0004, 2000, 95
r4, stab, tval, months = Q.r4, Q.stab, Q.tval, Q.months


def days():
    """1行＝東京の営業日。h9〜h15 はその時刻の値段、p は前の営業日の15時の値段、atr は前の日までの14日平均"""
    H = M.hours("JPNIDXJPY")
    loc = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    d = loc.dt.normalize()
    P = pd.DataFrame({"d": d, "h": loc.dt.hour, "o": H.o}).pivot(index="d", columns="h", values="o")
    ny = (pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.normalize()
    g = H.assign(d=ny).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
    g = g[(g.n >= 8) & (g.index.dayofweek < 5)]
    p = g.c.shift()
    atr = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean()
    P = P[(P.index.dayofweek < 5) & P[9].notna() & P[15].notna()]
    # 東京の市場が休みの日を除く
    import holidays
    jp = holidays.Japan(years=range(2016, 2028))
    P = P[[x.date() not in jp and (x.month, x.day) not in ((12, 31), (1, 1), (1, 2), (1, 3)) for x in P.index]]
    k = atr.index.searchsorted(P.index) - 1                              # 朝9時より前に終わった日足
    P["atr"] = np.where(k >= 0, atr.to_numpy()[np.maximum(k, 0)], np.nan)
    P["p"] = P[15].shift()
    return P


def cash():
    j = json.load(open(os.path.join(sys.argv[3], "N225.json")))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime([pd.Timestamp(0) + pd.Timedelta(seconds=x + 32400) for x in j["timestamp"]]).normalize()).dropna()
    p = d.close.shift()
    d["atr"] = (np.maximum(d.high, p) - np.minimum(d.low, p)).rolling(14).mean().shift(1)
    d["p"] = p
    return d


def fade(P, k=0.5, b=15):
    z = (P[9] - P.p) / P.atr
    s = np.where(z.abs() >= k, -np.sign(z), 0)
    g = s * (P[b] / P[9] - 1).to_numpy()
    ok = (s != 0) & np.isfinite(g) & np.isfinite(P.atr.to_numpy())
    return P.index[ok], g[ok], (P[9] / P.atr).to_numpy()[ok], s[ok]


def sell(P, a=9, b=15):
    g = -(P[b] / P[a] - 1).to_numpy()
    u = (P[a] / P.atr).to_numpy()
    ok = np.isfinite(g) & np.isfinite(u)
    return P.index[ok], g[ok], u[ok], None


def check():
    P, d = days(), cash()
    print("営業日", len(P), P.index[0].date(), P.index[-1].date(), "　前の15時がない", int(P.p.isna().sum()))
    j = P.join(d[["open", "close"]], how="inner")
    j = j[j.index < "2024-11-05"]                                        # この日から東京の引けは15時30分
    print("9時の値段と日経平均の始値の差（%）の真ん中・95%点", r4(100 * (j[9] / j.open - 1).abs().median(), 2), r4(100 * (j[9] / j.open - 1).abs().quantile(.95), 2), "　15時と終値", r4(100 * (j[15] / j.close - 1).abs().median(), 2), r4(100 * (j[15] / j.close - 1).abs().quantile(.95), 2))
    print("昼間の動きの相関", r4(np.corrcoef(j[15] / j[9] - 1, j.close / j.open - 1)[0, 1], 3), "　窓の相関", r4(np.corrcoef((j[9] / j.p - 1).fillna(0), (j.open / j.close.shift() - 1).fillna(0))[0, 1], 3), "　日数", len(j), "　日経平均だけにある日", len(d.index[(d.index >= P.index[0]) & (d.index <= P.index[-1])].difference(P.index)))
    # 時刻が合っているか：1時間ずらすと、本物の昼間の動きとの相関が下がる（始値は寄り付きが遅れた株を前の値段で計算するので、1にはならない）
    C = {f"{x}→{y}時": r4(np.corrcoef((j[y] / j[x] - 1).fillna(0), j.close / j.open - 1)[0, 1], 3) for x, y in ((8, 14), (9, 15), (10, 16), (9, 14), (10, 15))}
    print("昼間の動きとの相関（時刻をずらした時）", C)
    assert max(C, key=C.get) == "9→15時" and C["9→15時"] > 0.85
    t, g, u, s = fade(P)
    print("窓と逆に入る回数", len(t), "　古い日経平均", len(d.loc["1990":"2016"]), "日、始値が前の終値と同じ日", int((d.loc["1990":"2016"].open == d.loc["1990":"2016"].p).sum()))


def run():
    os.makedirs(OUT, exist_ok=True)
    P, d = days(), cash()
    rng, rows, near = np.random.default_rng(38), [], []
    o = d.loc["1990-01-01":"2016-11-30"]
    z = (o.open - o.p) / o.atr
    old = {"1. 窓と逆": (-np.sign(z) * (o.close / o.open - 1))[z.abs() >= 0.5], "2. 昼間だけ売る": -(o.close / o.open - 1)}
    F = {"1. 窓と逆": (fade, [dict(k=k, b=b) for k in (.25, .5, .75, 1.0) for b in (11, 13, 15)]), "2. 昼間だけ売る": (sell, [dict(a=a, b=b) for a in (9, 10) for b in (13, 14, 15)])}
    for nm, (f, nb) in F.items():
        t, g, u, s = f(P)
        v, w = months(t, (g - COST) * u), months(t, (g - 2 * COST) * u)
        S4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(w)]
        med = []
        for k in nb:
            q = f(P, **k)
            med.append(stab(months(q[0], (q[1] - COST) * q[2])))
            near.append(dict(形=nm, **{str(a): b for a, b in k.items()}, 安定度=r4(med[-1])))
        Z = []
        if f is fade:
            for _ in range(SETS):
                c = np.where(rng.random(len(g)) < .5, 1, -1)
                Z.append(stab(months(t, (c * g - COST) * u)))
        else:
            R = {a: (-(P[a + 6] / P[a] - 1)).to_numpy() for a in (9, 16, 17)}      # 9・16・17時から6時間（前後が休みの時間にかからない所）
            A = np.stack([np.nan_to_num(x) for x in R.values()], 1)
            uu, k = (P[9] / P.atr).fillna(0).to_numpy(), np.arange(len(P))
            for _ in range(SETS):
                Z.append(stab(months(P.index, (A[k, rng.integers(0, A.shape[1], len(P))] - COST) * uu)))
        p95 = float(np.quantile(Z, .95))
        new = t >= "2019-01-01"
        n = 100 * (g - COST)[new]
        x = old[nm].dropna().to_numpy()
        l = [S4[0] >= 1 and min(S4[1:]) >= .5 and S4[0] > p95, np.median(med) >= .5, x.mean() > 0 and tval(x) >= 2]
        ans = "★（仮）" if all(l) else "△" if S4[0] >= .5 and S4[3] >= 0 and l[1] and l[2] else "×"
        rows.append(dict(形=nm, 回数=int(new.sum()), 費用の前パーセント=r4(100 * g[new].mean(), 3), 費用の前のt値=r4(tval(g[new])), 費用の後パーセント=r4(n.mean(), 3), t値=r4(tval(n)), 勝率=r4(100 * (n > 0).mean(), 1), 二〇一九年から=r4(S4[0]), 二〇二一から二三年=r4(S4[1]), 二〇二四から二六年=r4(S4[2]), 費用2倍=r4(S4[3]),
                         でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(med)), 古い日経平均=f"{len(x)}回 {100 * x.mean():+.3f}%（t {tval(x):.2f}）", 線="".join("○" if q else "×" for q in l), 答え=ans))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    print(pd.DataFrame(near).to_string(index=False))
    E = []
    for nm in old:
        x = old[nm].dropna()
        for a, b in ((1990, 1999), (2000, 2009), (2010, 2016)):
            q = x[(x.index.year >= a) & (x.index.year <= b)]
            E.append(dict(形=nm, 年=f"{a}〜{b}", 回数=len(q), 費用の前パーセント=r4(100 * q.mean(), 3), t値=r4(tval(q))))
        t, g, u, s = F[nm][0](P)
        for a, b in ((2017, 2018), (2019, 2020), (2021, 2023), (2024, 2026)):
            q = g[(t.year >= a) & (t.year <= b)]
            E.append(dict(形=nm, 年=f"{a}〜{b}", 回数=len(q), 費用の前パーセント=r4(100 * q.mean(), 3), t値=r4(tval(q))))
        if nm.startswith("1"):
            for lab, w in (("上に窓", s < 0), ("下に窓", s > 0)):
                E.append(dict(形=nm, 年="2017〜2026 " + lab, 回数=int(w.sum()), 費用の前パーセント=r4(100 * g[w].mean(), 3), t値=r4(tval(g[w]))))
    pd.DataFrame(E).to_csv(os.path.join(OUT, "eras.csv"), index=False)
    print(pd.DataFrame(E).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
