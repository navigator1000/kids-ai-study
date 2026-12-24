#!/usr/bin/env python3
"""米国株の寄り付きの窓（第43部、2026-12-24）。計画書 research/cash_gap.md。

使い方：python3 -I -W ignore project/tools/cg_lab.py <Yahoo の日足 SPY.json・QQQ.json> check|run [<指数の時間足>]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "cash_gap")
COST, SETS = 0.0002, 2000
r4, stab, tval = Q.r4, Q.stab, Q.tval
ETF = {"S&P500": "SPY", "ナスダック100": "QQQ"}
NMS = {1: "1. 窓埋め", 2: "2. 窓についていく", 3: "3. 下の窓だけ買う"}
BASE = {1: (0.2, True), 2: (0.5, False), 3: (0.5, False)}
NEAR = {1: [(x, a) for x in (.1, .2, .3, .5) for a in (True, False)], 2: [(x, a) for x in (.3, .5, .7, 1.0) for a in (True, False)], 3: [(x, a) for x in (.3, .5, .7, 1.0) for a in (True, False)]}


def load(n):
    j = json.load(open(os.path.join(sys.argv[1], n + ".json")))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=t).astype(float)
    f = np.array(j["indicators"]["adjclose"][0]["adjclose"], float) / d.close
    d["div"] = (f / f.shift() - 1).abs() > 2e-4                          # 配当の権利落ちの日
    d = d.dropna()
    d = d[~d.index.duplicated(keep="last") & (d.index < "2026-12-01")]
    d["p"] = d.close.shift()
    d["atr"] = (np.maximum(d.high, d.p) - np.minimum(d.low, d.p)).rolling(14).mean().shift(1)
    return d


def form(d, k, x, a, mult=1.0, side=None):
    """k＝形、x＝窓の線、a＝前の日の引けで閉じるか（1と3は利確、2は損切り）。side＝でたらめの向き。戻り値は 日・1回の損益・R"""
    g = (d.open - d.p) / d.atr
    ok = (~d["div"]) & g.notna() & ((g <= -x) if k == 3 else (g.abs() >= x))
    e = d[ok]
    s = np.sign(e.open - e.p) * (1 if k == 2 else -1)
    out = e.close.copy()
    if a:
        hit = (e.low <= e.p) & (e.high >= e.p)
        out[hit] = e.p[hit]
    if side is not None:
        s, out = side(e.index), e.close
    r = s * (out / e.open - 1) - mult * COST
    return e.index, r.to_numpy(), (r * e.open / e.atr).to_numpy()


def both(D, k, x, a, mult=1.0, side=None):
    L = [form(d, k, x, a, mult, side) for d in D]
    return sum(Q.months(i, R) for i, r, R in L) / len(L), pd.concat([pd.Series(r, i) for i, r, R in L], axis=1)


def check():
    D = {k: load(v) for k, v in ETF.items()}
    for k, d in D.items():
        g = ((d.open - d.p) / d.atr).dropna()
        print(k, d.index[0].date(), d.index[-1].date(), len(d), "日、配当の日", int(d["div"].sum()), "　窓が ATR の0.2倍以上", r4(100 * (g.abs() >= .2).mean(), 1), "%、0.5倍以上", r4(100 * (g.abs() >= .5).mean(), 1), "%、下に0.5倍以上", int((g <= -.5).sum()))
        # 部品を使わない数え直し：1の形
        i, r, R = form(d, 1, .2, True)
        v, W = d.reset_index(names="t").to_dict("records"), {}
        for q in range(15, len(v)):
            tr = [max(v[z]["high"], v[z - 1]["close"]) - min(v[z]["low"], v[z - 1]["close"]) for z in range(q - 14, q)]
            at, c0, o = sum(tr) / 14, v[q - 1]["close"], v[q]["open"]
            if v[q]["div"] or abs(o - c0) < .2 * at:
                continue
            x = c0 if v[q]["low"] <= c0 <= v[q]["high"] else v[q]["close"]
            W[v[q]["t"]] = (x / o - 1 if o < c0 else 1 - x / o) - COST
        both_ = [q for q in i if q in W]
        bad = sum(abs(W[q] - w) > 1e-9 for q, w in zip(i, r) if q in W)
        print("  数え直し", len(both_), "回、違い", bad, "、片方にしかない日", len(set(i) ^ set(W)))
        assert bad == 0 and len(set(i) ^ set(W)) <= 3
    if len(sys.argv) > 3:                                                # 寄り付き→引けの動きが、指数の時間足と合うか
        import im_lab as M
        sys.argv[1] = sys.argv[3]
        for k, sym in (("S&P500", "USA500IDXUSD"), ("ナスダック100", "USATECHIDXUSD")):
            H = M.hours(sym)
            z = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
            p = pd.Series(H.o.to_numpy(), z)
            a, b = p[p.index.hour == 10], p[p.index.hour == 16]
            r = pd.Series(b.to_numpy(), b.index.normalize()) / pd.Series(a.to_numpy(), a.index.normalize()) - 1
            j = pd.concat([r, D[k].close / D[k].open - 1], axis=1).dropna()
            print(k, "時間足の10〜16時と、ETF の寄り付き→引けの相関", r4(j.corr().iloc[0, 1], 3), len(j), "日")


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, D = np.random.default_rng(43), [load(v) for v in ETF.values()]
    rows, near, years = [], [], []
    days = D[0].index.union(D[1].index)
    for k in (1, 2, 3):
        x, a = BASE[k]
        v, P = both(D, k, x, a)
        v2, _ = both(D, k, x, a, 2.0)
        y = P.mean(axis=1)
        o, n = 100 * y[:"2018"], 100 * y["2019":]
        s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        F = []
        for _ in range(SETS):
            if k < 3:
                coin = rng.choice([-1.0, 1.0], len(days))                # 2つの指数は、同じ日なら同じコイン
                F.append(stab(both(D, k, x, a, side=lambda i: coin[days.get_indexer(i)])[0]))
            else:
                L, u = [], rng.random(len(days))                         # 日ごとに同じくじを引き、小さい順に取る
                for d in D:
                    e = d["2019":].dropna()
                    m = int(((e.open - e.p) / e.atr <= -x).sum())
                    e = e.iloc[np.sort(np.argsort(u[days.get_indexer(e.index)])[:m])]
                    L.append(Q.months(e.index, (e.close / e.open - 1 - COST) * e.open / e.atr))
                F.append(stab(sum(L) / 2))
        p95 = float(np.quantile(F, .95))
        md = []
        for q in NEAR[k]:
            for nm, L in (("両方", D), ("S&P500", D[:1]), ("ナスダック100", D[1:])):
                md.append(stab(both(L, k, *q)[0]))
                near.append(dict(形=NMS[k], 窓の線=q[0], 前の引けで閉じる=q[1], 物=nm, 安定度=r4(md[-1])))
        l = [o.mean() > 0 and tval(o) >= 1.5, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(md) >= .5]
        rows.append(dict(形=NMS[k], 二〇一八年までの回数=len(o), その平均パーセント=r4(o.mean(), 3), そのt値=r4(tval(o)), 二〇一九年からの回数=len(n), 平均パーセント=r4(n.mean(), 3), t値=r4(tval(n)), 勝率=r4(100 * (n > 0).mean(), 1), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95),
                         近い形の真ん中=r4(np.median(md)), 近い形の幅=f"{min(md):.2f}〜{max(md):.2f}", 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
        z = 100 * y
        for p, q in ((1993, 1999), (2000, 2009), (2010, 2018), (2019, 2020), (2021, 2023), (2024, 2026)):
            w = z[str(p):str(q)]
            years.append(dict(形=NMS[k], 年=f"{p}〜{q}", 回数=len(w), 一回パーセント=r4(w.mean(), 3), t値=r4(tval(w))))
    T, Y = pd.DataFrame(rows), pd.DataFrame(years)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(T.T.to_string(header=False))
    print(Y.to_string(index=False))
    f = []
    for k, d in zip(ETF, D):                                             # 参考：窓がその日のうちに埋まった割合
        g = (d.open - d.p) / d.atr
        hit = (d.low <= d.p) & (d.high >= d.p)
        for p, q in ((.0, .1), (.1, .2), (.2, .5), (.5, 1), (1, 9)):
            z = (g.abs() >= p) & (g.abs() < q) & ~d["div"]
            f.append(dict(物=k, 窓の大きさ=f"ATR の{p}〜{q}倍", 日=int(z.sum()), その日に埋まった割合=r4(100 * hit[z].mean(), 1)))
    F = pd.DataFrame(f)
    F.to_csv(os.path.join(OUT, "filled.csv"), index=False)
    print(F.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
