#!/usr/bin/env python3
"""月末の3〜4日だけ、米国債を買う（第74部、2026-12-24）。計画書 research/bond_month_end.md。

使い方：python3 -I -W ignore project/tools/bm_lab.py <Yahoo の日足> <a144.npy> check|run|more
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
YD, A144, CMD = sys.argv[1:4]
OUT = os.path.join(HERE, "..", "research", "bond_month_end")
COST = dict(IEF=.0004, TLT=.0006)
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def yahoo(s, adj=True):
    q = json.load(open(os.path.join(YD, s + ".json")))["chart"]["result"][0]
    v = q["indicators"]["adjclose"][0]["adjclose"] if adj and "adjclose" in q["indicators"] else q["indicators"]["quote"][0]["close"]
    d = pd.Series(v, index=pd.to_datetime(q["timestamp"], unit="s") - pd.Timedelta(hours=5)).dropna()
    d.index = d.index.normalize()
    return d[~d.index.duplicated(keep="last")].astype(float)


def excess(s):
    """短期金利の分を引いた、1日ごとの値動き"""
    p, rf = yahoo(s), yahoo("IRX", False)
    r = p.pct_change()
    days = np.r_[np.nan, np.diff(p.index.values).astype("timedelta64[D]").astype(float)]
    return (r - rf.reindex(p.index).ffill() / 100 * days / 360).dropna()


def par10():
    """10年債の利回りから、1日ごとの値動き（利回りと同じ利札の10年債を買い、次の日の利回りで値段を付け直す）"""
    y = yahoo("TNX", False) / 100
    rf = yahoo("IRX", False).reindex(y.index).ffill() / 100
    c, z = y.shift(1).to_numpy(), y.to_numpy()
    days = np.r_[np.nan, np.diff(y.index.values).astype("timedelta64[D]").astype(float)]
    n = 20 - days / 182.625                                              # 残りの半年の数（1日分だけ短くなる）
    price = lambda u: c / 2 * (1 - (1 + u / 2) ** -n) / (u / 2) + (1 + u / 2) ** -n                 # noqa: E731
    g = pd.Series(price(z) / price(c) - 1 + c * days / 365, y.index) - rf * days / 360
    return g.dropna()


def window(e, k, back=0):
    """月ごとに、月の最後から数えて k 日分の値動き（back：何日前へずらすか）。その月の日数が足りなければ NaN"""
    g = e.groupby([e.index.year, e.index.month])
    out = {}
    for (y, m), x in g:
        x = x.to_numpy()
        n = len(x)
        a, b = n - back - k, n - back
        out[pd.Period(year=y, month=m, freq="M")] = np.prod(1 + x[a:b]) - 1 if a >= 0 and n >= 15 else np.nan
    return pd.Series(out)


def stab(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * 12 ** .5)


def tval(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def mix(E, k, back=0, mult=1.0):
    """10年と超長期を、2002〜2018年のぶれが同じになる量で半分ずつ（10年を1、超長期を w）"""
    a, b = (window(E[s], k, back) - mult * COST[s] for s in ("IEF", "TLT"))
    w = E["IEF"]["2002":"2018"].std() / E["TLT"]["2002":"2018"].std()
    return (a + w * b) / 2


def check():
    E = {s: excess(s) for s in ("IEF", "TLT")}
    p = yahoo("IEF")
    # 素直な数え直し：カレンダーで月の最後の営業日を探し、引けから引けまで
    bad = 0
    for k in (2, 4, 7):
        w = window(E["IEF"], k)
        for y, m in ((2003, 2), (2010, 12), (2019, 5), (2024, 3), (2026, 11)):
            d = [t for t in p.index if t.year == y and t.month == m]
            i = list(p.index).index(d[-1])
            x = 1.0
            for j in range(i - k + 1, i + 1):
                rf = yahoo("IRX", False)
                rf = rf[rf.index <= p.index[j]].iloc[-1]
                x *= p.iloc[j] / p.iloc[j - 1] - rf / 100 * (p.index[j] - p.index[j - 1]).days / 360
            bad += abs(x - 1 - w[pd.Period(year=y, month=m, freq="M")]) > 1e-12
    print("月末の数え直し 15回、違い", bad)
    assert bad == 0
    # 利回りから作った値動きが、本物の ETF と同じように動くか
    g = par10()
    j = pd.concat([g, E["IEF"]], axis=1, keys=["利回りから", "IEF"]).dropna()
    print("利回りから作った10年債と IEF：1日ごとの相関", r4(j.corr().iloc[0, 1], 3), "　年の平均", (j.mean() * 252 * 100).round(2).to_dict(), "　ぶれ", (j.std() * 252 ** .5 * 100).round(1).to_dict())
    a, b = window(j["利回りから"], 4), window(j["IEF"], 4)
    print("月末4日の相関", r4(np.corrcoef(a.dropna(), b.dropna())[0, 1], 3), "　平均", r4(100 * a.mean(), 3), r4(100 * b.mean(), 3))
    print("期間", E["IEF"].index[0].date(), E["IEF"].index[-1].date(), g.index[0].date())


def run():
    os.makedirs(OUT, exist_ok=True)
    E = {s: excess(s) for s in ("IEF", "TLT")}
    G = par10()
    cut = lambda v, a, b: v[(v.index >= pd.Period(a, "M")) & (v.index <= pd.Period(b, "M"))]          # noqa: E731
    P = (("2002-08", "2018-12"), ("2019-01", "2026-11"), ("2021-01", "2023-12"), ("2024-01", "2026-11"))
    R = []
    for k in range(1, 9):
        v, v2, v0 = mix(E, k), mix(E, k, mult=2), mix(E, k, mult=0)
        R.append(dict(日数=k, 古い_1970から2002の平均=r4(100 * cut(window(G, k), "1970-02", "2002-07").mean(), 3), 古いt=r4(tval(cut(window(G, k), "1970-02", "2002-07"))), ETF_2002から18の平均=r4(100 * cut(v0, *P[0]).mean(), 3), ETFのt=r4(tval(cut(v0, *P[0]))), 本番の平均_費用の前=r4(100 * cut(v0, *P[1]).mean(), 3), 安定度=r4(stab(cut(v, *P[1]))), 二一から二三=r4(stab(cut(v, *P[2]))), 二四から二六=r4(stab(cut(v, *P[3]))), 費用2倍=r4(stab(cut(v2, *P[1]))), 二〇一八年まで=r4(stab(cut(v, *P[0])))))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(R.to_string(index=False))
    m = R[R.日数 == 4].iloc[0]
    # でたらめ：毎月、月末の4日を除いた所から、好きな4日
    rng, fk = np.random.default_rng(74), []
    W = {s: cut(pd.DataFrame({b: window(E[s], 4, b) for b in range(4, 17)}), *P[1]) for s in E}
    w = E["IEF"]["2002":"2018"].std() / E["TLT"]["2002":"2018"].std()
    Z = ((W["IEF"] - COST["IEF"]) + w * (W["TLT"] - COST["TLT"])).to_numpy() / 2
    for _ in range(2000):
        x = np.array([rng.choice(q[np.isfinite(q)]) for q in Z])
        fk.append(stab(x))
    f95 = np.quantile(fk, .95)
    star = m.安定度 >= 1 and min(m.二一から二三, m.二四から二六) >= .5 and m.費用2倍 >= .5 and m.安定度 > f95
    tri = m.安定度 >= .5 and m.費用2倍 >= 0
    l2 = m.古いt >= 2 and m.ETFのt >= 2
    l3 = R[R.日数.between(2, 7)].安定度.median() >= .5
    print("でたらめの4日の真ん中・95%点", r4(np.median(fk)), r4(f95), "　2〜7日の真ん中", r4(R[R.日数.between(2, 7)].安定度.median()))
    print("線1", "★" if star else "△" if tri else "×", "　線2", "○" if l2 else "×", "　線3", "○" if l3 else "×")
    # 月の中の、どの日にもうけがあるか（月末から数えて）
    D = []
    for b in range(0, 21):
        q = [window(G, 1, b), window(E["IEF"], 1, b), window(E["TLT"], 1, b)]
        D.append(dict(月末から=b + 1, 利回りから_1970から2002=r4(100 * cut(q[0], "1970-02", "2002-07").mean(), 3), IEF_2002から18=r4(100 * cut(q[1], *P[0]).mean(), 3), IEF_2019から=r4(100 * cut(q[1], *P[1]).mean(), 3), TLT_2019から=r4(100 * cut(q[2], *P[1]).mean(), 3)))
    D = pd.DataFrame(D)
    D.to_csv(os.path.join(OUT, "days.csv"), index=False)
    print("月の最後から数えた日ごとの平均（%、費用の前）\n", D.to_string(index=False))
    v = cut(mix(E, 4), *P[1])
    print("年ごと（10年と超長期を半分ずつ、%）", {y: r4(100 * v[v.index.year == y].sum(), 2) for y in range(2019, 2027)}, "　一番悪い月", r4(100 * v.min(), 2), "　勝率", r4(100 * (v > 0).mean(), 0))
    A = np.load(A144)[:, 24:119]
    q = []
    for y in A:
        z = y[:36].std() / v[:36].std()
        q.append([stab(y), stab(y + z * v.to_numpy()), stab(y[36:]), stab((y + z * v.to_numpy())[36:]), np.corrcoef(y, v)[0, 1]])
    q = np.median(q, 0)
    print("オススメの形に足す（同じぶれ）：", r4(q[0]), "→", r4(q[1]), "　2022年から", r4(q[2]), "→", r4(q[3]), "　相関", r4(q[4]))


def more():
    """後から足した確かめ（判定は変えない）：費用がいくらまでなら残るか・円でいくらか・10年だけと超長期だけ"""
    E = {s: excess(s) for s in ("IEF", "TLT")}
    P = [pd.Period(x, "M") for x in ("2019-01", "2026-11", "2022-01")]
    T = []
    for nm in ("IEF", "TLT"):
        for k in (2, 3, 4, 5):
            v = window(E[nm], k)
            v = v[(v.index >= P[0]) & (v.index <= P[1])]
            T.append(dict(中身={"IEF": "10年", "TLT": "超長期"}[nm], 日数=k, 平均=r4(100 * v.mean(), 3), ぶれ=r4(100 * v.std(), 2), **{f"費用{c}%": r4(stab(v - c / 100)) for c in (0, .02, .04, .06, .1)}, 百万円あたり1年=r4(12 * 1e6 * (v.mean() - COST[nm]), 0)))
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(OUT, "cost.csv"), index=False)
    print(T.to_string(index=False))
    G = par10()
    for a, b in (("1970-02", "1981-12"), ("1982-01", "2002-07")):
        for k in (1, 2, 3, 4):
            v = window(G, k)
            v = v[(v.index >= pd.Period(a, "M")) & (v.index <= pd.Period(b, "M"))]
            print(a, b, k, "日", r4(100 * v.mean(), 3), "t", r4(tval(v)), end="　")
        print()


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
