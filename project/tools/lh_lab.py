#!/usr/bin/env python3
"""長く持つ定番2つ（第45部、2026-12-24）。計画書 research/long_hold.md。

使い方：python3 -I -W ignore project/tools/lh_lab.py <Yahoo の日足> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "long_hold")
SETS = 2000
r4, stab, tval = Q.r4, Q.stab, Q.tval
AS = {"S&P500": ("GSPC_all", .0002, .079), "ナスダック100": ("NDX", .0002, .079), "日経225": ("N225", .0004, .079), "ドイツ40": ("GDAXI", .0002, .079), "英国100": ("FTSE", .0002, .079), "金": ("GCF", .0002, .079), "BTC": ("BTCD", .000535, .25), "ETH": ("ETHD", .001714, .35)}
BOJ = [("1990-01-01", .0), ("2006-07-14", .25), ("2007-02-21", .5), ("2008-10-31", .3), ("2008-12-19", .1), ("2016-01-29", -.1), ("2024-03-19", .1), ("2024-07-31", .25), ("2025-01-24", .5), ("2025-12-19", .75)]
MARKUP = 1.5


def close(n):
    j = json.load(open(os.path.join(sys.argv[1], n + ".json")))["chart"]["result"][0]
    off = j["meta"].get("gmtoffset", 0)
    t = pd.to_datetime(np.array(j["timestamp"]) + max(off, 0), unit="s").normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], t, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")]
    s = s[(s.index >= "1990-01-01") & (s.index < "2026-12-01") & (s > 0)]
    if n == "USDJPYX":                                                   # 値段の飛び：前後3日ずつの真ん中から4%以上離れた日を外す
        m = s.rolling(7, center=True, min_periods=4).median()
        s = s[(s / m - 1).abs() < .04]
    return s


# ---------------------------------------------------------------- A. 月1回の乗り換え
def table():
    """月の終わりごとの値段と、60日の値動きの大きさ（年率）"""
    P, V = {}, {}
    for k, (n, _, _) in AS.items():
        s = close(n)
        y = 365 if n in ("BTCD", "ETHD") else 252
        v = np.log(s).diff().rolling(60).std() * y ** .5
        m = s.index.to_period("M")
        P[k], V[k] = s.groupby(m).last(), v.groupby(m).last()
    P, V = pd.DataFrame(P), pd.DataFrame(V)
    return P[P.index >= "1994-12"], V[V.index >= "1994-12"]


def pick(P, n, top, names, rng=None):
    """その月の終わりに選んだもの（真偽の表）"""
    r = P[names] / P[names].shift(n) - 1
    if rng is not None:                                                  # でたらめ：12か月の値段があるものから、同じ数を選ぶ
        k = pick(P, n, top, names).sum(axis=1).to_numpy()
        u = np.where(r.notna(), rng.random(r.shape), 9.0)
        o = u.argsort(axis=1).argsort(axis=1)
        return pd.DataFrame((o < k[:, None]) & r.notna().to_numpy(), r.index, names)
    return (r.rank(axis=1, ascending=False, method="first") <= top) & (r > 0)


def carry(P, V, H, mult=1.0, swap=1.0):
    """選んだものを次の月の終わりまで持った時の、月ごとの損益（%）。月の番号は持っている月"""
    names = list(H.columns)
    w = (.10 / V[names]).clip(upper=3.0).where(H, 0.0) / 2               # 2つ持って年10%くらい
    r = (P[names].shift(-1) / P[names] - 1)
    days = pd.Series((P.index[1:].to_timestamp(how="end") - P.index[:-1].to_timestamp(how="end")).days.tolist() + [30], P.index)
    c = pd.Series({k: AS[k][1] for k in names})
    s = pd.Series({k: AS[k][2] for k in names})
    keep = H & H.shift(1, fill_value=False)                              # 持ちつづける時は、入れ替えの費用なし
    g = (w * r).fillna(0) - mult * swap * (w.mul(s, axis=1)).mul(days / 365, axis=0) - mult * (w.mul(c, axis=1)).where(~keep, 0)
    v = 100 * g.sum(axis=1)
    v.index = v.index + 1
    return v[v.index <= "2026-11"]


# ---------------------------------------------------------------- B. ドル円
def yen():
    s = close("USDJPYX")
    us = close("IRX").reindex(s.index, method="ffill")
    jp = pd.Series(np.nan, s.index)
    for d, x in BOJ:
        jp[s.index >= d] = x
    D = pd.DataFrame({"p": s, "sw": (us - jp - MARKUP) / 100, "vix": close("VIX").reindex(s.index, method="ffill")})
    D["vol"] = np.log(s).diff().rolling(60).std() * 252 ** .5
    return D


def hold(D, on, mult=1.0):
    """on＝その日の引けで持つか。次の引けまでの損益（%、年10%の揺れにそろえる）を月ごとに"""
    on = np.asarray(on, float)
    w = (.10 / D.vol).clip(upper=3.0).fillna(0).to_numpy() * on
    r = D.p.shift(-1) / D.p - 1
    days = pd.Series(D.index, D.index).diff().shift(-1).dt.days
    sw = D.sw.where(D.sw > 0, mult * D.sw)
    ch = np.abs(np.diff(np.r_[0.0, on]))
    g = 100 * (w * (r + sw * days / 365).fillna(0).to_numpy() - mult * .8 / 100 / D.p.to_numpy() * ch * (.10 / D.vol).clip(upper=3.0).fillna(0).to_numpy())
    return pd.Series(g, D.index).groupby(D.index.to_period("M")).sum()


def four(v, v2):
    z = v["2019-01":]
    return [stab(z), stab(v["2021-01":"2023-12"]), stab(v["2024-01":]), stab(v2["2019-01":])]


def check():
    P, V = table()
    print("月", P.index[0], P.index[-1], len(P), "　数え始め", {k: str(P[k].first_valid_index()) for k in P})
    H = pick(P, 12, 2, list(AS))
    print("1か月に持った数の平均", r4(H["1996":].sum(axis=1).mean()), "　持った月の数", H["2019":].sum().to_dict())
    # 数え直し：2024年3月に持つものを、手で選ぶ
    m = pd.Period("2024-02")
    r = {k: P[k][m] / P[k][m - 12] - 1 for k in AS}
    top = sorted((k for k in r if r[k] > 0), key=lambda k: -r[k])[:2]
    g = 0.0
    for k in top:
        w = min(.10 / V[k][m], 3) / 2
        g += w * (P[k][m + 1] / P[k][m] - 1 - AS[k][2] * 31 / 365) - w * AS[k][1] * (not H[k][m - 1])
    v = carry(P, V, H)
    print("2024年3月：手で選んだもの", top, r4(100 * g, 4), "　道具", [k for k in AS if H[k][m]], r4(v[m + 1], 4))
    assert abs(100 * g - v[m + 1]) < 1e-9
    D = yen()
    raw = json.load(open(os.path.join(sys.argv[1], "USDJPYX.json")))["chart"]["result"][0]["indicators"]["quote"][0]["close"]
    print("ドル円", D.index[0].date(), D.index[-1].date(), len(D), "日（元は", sum(q is not None for q in raw), "）　1日の動きの最大", r4(100 * D.p.pct_change().abs().max(), 1), "%", D.p.pct_change().abs().idxmax().date())
    print("年ごとの終わりの値段", {y: r4(q, 1) for y, q in D.p.groupby(D.index.year).last().items() if y % 3 == 0}, "　受け取りの年率（%）", {y: r4(100 * q) for y, q in D.sw.groupby(D.index.year).mean().items() if y % 3 == 0})
    b = hold(D, np.ones(len(D)))
    # 数え直し：2022年10月
    z, g = D["2022-09-30":"2022-11-01"], 0.0
    i = [q for q in range(len(z) - 1) if z.index[q].month == 10]
    for q in i:
        n = (z.index[q + 1] - z.index[q]).days
        g += min(.10 / z.vol.iloc[q], 3) * (z.p.iloc[q + 1] / z.p.iloc[q] - 1 + z.sw.iloc[q] * n / 365)
    print("2022年10月の買い持ち：数え直し", r4(100 * g, 4), "　道具", r4(b["2022-10"], 4))
    assert abs(100 * g - b["2022-10"]) < 1e-9


def judge(nm, v, v2, F, md, start, extra=None):
    o = v[start:"2018-12"]
    s4 = four(v, v2)
    p95 = float(np.quantile(F, .95)) if len(F) else np.nan
    l = [o.mean() > 0 and tval(o) >= 1.5, s4[0] >= 1 and min(s4[1:]) >= .5 and (not len(F) or s4[0] > p95), np.median(md) >= .5]
    d = np.maximum.accumulate(np.r_[0, v["2019-01":].cumsum()]) - np.r_[0, v["2019-01":].cumsum()]
    return dict(形=nm, 二〇一八年までの安定度=r4(stab(o)), そのt値=r4(tval(o)), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(md)), 近い形の幅=f"{min(md):.2f}〜{max(md):.2f}",
                年の利益パーセント=r4(v["2019-01":].mean() * 12, 1), いちばん深い落ち込み=r4(d.max(), 1), 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×", **(extra or {}))


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, rows, near = np.random.default_rng(45), [], []
    P, V = table()
    nc = [k for k in AS if k not in ("BTC", "ETH")]
    for nm, names in (("A. 月1回の乗り換え", list(AS)), ("A'. BTC と ETH を抜く", nc)):
        H = pick(P, 12, 2, names)
        v, v2 = carry(P, V, H), carry(P, V, H, 2.0)
        F = [stab(carry(P, V, pick(P, 12, 2, names, rng))["2019-01":]) for _ in range(SETS)]
        md = []
        for n in (3, 6, 9, 12):
            for t in (1, 2, 3):
                md.append(stab(carry(P, V, pick(P, n, t, names))["2019-01":]))
                near.append(dict(形=nm, 決まり=f"{n}か月・上位{t}つ", 安定度=r4(md[-1])))
        z = carry(P, V, H, swap=0.0)
        rows.append(judge(nm, v, v2, F, md, "1996-01", dict(参考_スワップなし=r4(stab(z["2019-01":])), 参考_スワップなし_2018年まで=r4(stab(z["1996-01":"2018-12"])))))
    # 参考：全部を同じ揺れで持ちつづける
    E = P.notna() & V.notna()
    b, b0 = carry(P, V, E) / 4, carry(P, V, E, swap=0.0) / 4
    print("参考：8つを全部持ちつづける　スワップあり", r4(stab(b["2019-01":])), "　なし", r4(stab(b0["2019-01":])), "　2018年まで", r4(stab(b["1996-01":"2018-12"])), r4(stab(b0["1996-01":"2018-12"])))
    D = yen()
    ma = {n: (D.p > D.p.rolling(n).mean()).to_numpy() for n in (50, 100, 200)}
    vx = {n: (D.vix < n).to_numpy() for n in (18, 20, 25)}
    for nm, on, fam in (("B1. ドル円をいつも持つ", np.ones(len(D), bool), None), ("B2. 200日平均より上だけ", ma[200], ma), ("B3. VIX が20より低い時だけ", vx[20], vx)):
        v, v2 = hold(D, on), hold(D, on, 2.0)
        F = [] if fam is None else [stab(hold(D, np.roll(on, int(rng.integers(120, len(D) - 120))))["2019-01":]) for _ in range(SETS)]
        md = [stab(v["2019-01":])] if fam is None else [stab(hold(D, q)["2019-01":]) for q in fam.values()]
        if fam:
            near += [dict(形=nm, 決まり=str(k), 安定度=r4(m)) for k, m in zip(fam, md)]
        rows.append(judge(nm, v, v2, F, md, "1997-02"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    Y = []
    fm = {"A": carry(P, V, pick(P, 12, 2, list(AS))), "A' (BTC・ETH なし)": carry(P, V, pick(P, 12, 2, nc)), "B1": hold(D, np.ones(len(D), bool)), "B2": hold(D, ma[200]), "B3": hold(D, vx[20])}
    for a, b_ in ((1997, 2001), (2002, 2006), (2007, 2012), (2013, 2018), (2019, 2020), (2021, 2023), (2024, 2026)):
        Y.append(dict(年=f"{a}〜{b_}", **{k: r4(stab(v[str(a):str(b_)])) for k, v in fm.items()}))
    print(pd.DataFrame(Y).to_string(index=False))
    pd.DataFrame(Y).to_csv(os.path.join(OUT, "years.csv"), index=False)


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
