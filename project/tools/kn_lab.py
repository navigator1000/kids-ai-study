#!/usr/bin/env python3
"""日本の個別株を夜だけ持つ（第116部、2026-12-25）。計画書 research/stock_night.md。

使い方
  python3 -I -W ignore project/tools/kn_lab.py build <銘柄ごとの npz の置き場> <作る npz>      1つの表にまとめる
  python3 -I -W ignore project/tools/kn_lab.py check|run <作った npz> <sv_lab.py の prep で作った npz>
"""
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "stock_night")
CMD, ARG = sys.argv[1], sys.argv[2:]
TOP, PICK, LOOK, LIQ, HOLD = 200, 10, 240, 60, 20                        # 売買代金の上位、選ぶ数、上がり方を見る日数、売買代金の日数、選び直しの間隔
FEE = dict(A=0.0, B=.0001)                                               # 1日の往復
HARD, LIMIT, GOOD, FIRST = .0005, .30, "2009-06-01", "2010-07-01"         # GOOD：これより前は寄りの値段が壊れている、FIRST：最初に選ぶ日
REIT = {*range(8951, 8988), 2971, 2972, 2979, 2989, 3226, 3227, 3234, 3240, 3249, 3263, 3269, 3278, 3279, 3281, 3282, 3283, 3285, 3287, 3290, 3292, 3295, 3296, 3298, 3308, 3309, 3451, 3453, 3455, 3459, 3462,
        3463, 3466, 3468, 3470, 3471, 3472, 3473, 3476, 3478, 3481, 3487, 3488, 3492}
ONE = dict(窓=2.88, 厳しい=1.787)                                         # いまの1位（第113部）
stab = lambda v: float(np.mean(v) / np.std(v, ddof=1) * 12 ** .5) if np.std(v) > 0 else 0.0  # noqa: E731
r4 = lambda x, n=2: f"{float(x):.{n}f}"                                  # noqa: E731


def build():
    fs = sorted(f for f in os.listdir(ARG[0]) if f.endswith(".npz"))

    def get(f):
        z = np.load(os.path.join(ARG[0], f))
        return f[:-4], str(z["kind"]), str(z["name"]), z["t"], z["v"], z["d"]
    with ThreadPoolExecutor(4) as p:
        R = [q for q in p.map(get, fs)]
    etf = next(q for q in R if q[0] == "1306")                           # 東証株価指数の投信（確かめ用）
    R = [q for q in R if q[1] == "EQUITY" and int(q[0]) not in REIT and not re.search(r"REIT|Investment Corp", q[2])]
    n = np.bincount(np.concatenate([q[3] for q in R]))
    days = np.flatnonzero(n > .2 * n.max())                              # 東証が開いていた日
    at = np.full(len(n), -1)
    at[days] = np.arange(len(days))
    O, C, V, D = (np.full((len(days), len(R)), np.nan, np.float32) for _ in range(4))
    D[:] = 0
    for j, (_, _, _, t, v, d) in enumerate(R):
        i = at[t]
        k = i >= 0
        O[i[k], j], C[i[k], j], V[i[k], j] = v[0, k], v[3, k], v[3, k] * v[4, k]
        for a, b in d:
            if a < len(at) and at[int(a)] >= 0:
                D[at[int(a)], j] += b
    e = np.full((len(days), 2), np.nan)
    k = at[etf[3]] >= 0
    e[at[etf[3][k]]] = etf[4][[0, 3]].T[k]
    np.savez_compressed(ARG[1], days=days.astype(np.int32), etf=e, code=np.array([q[0] for q in R]), name=np.array([q[2] for q in R]), O=O, C=C, V=V, D=D)
    print(len(fs), "銘柄のうち、投信と REIT を外して", len(R), "　日数", len(days), str(np.datetime64(int(days[0]), "D")), "〜", str(np.datetime64(int(days[-1]), "D")))


def load():
    global DAY, M, CODE, NAME, N, X, V, BAD, ETF, OFF
    z = np.load(ARG[0])
    DAY = z["days"].astype("datetime64[D]")
    M = (DAY.astype("datetime64[M]").astype(int) - 39 * 12)              # 2009年1月＝0
    CODE, NAME, ETF = z["code"], z["name"], z["etf"]
    O, C, D, V = (z[k].astype(np.float64) for k in "OCDV")
    O[~(O > 0)], C[~(C > 0)] = np.nan, np.nan
    N = np.full(O.shape, np.nan)                                         # N[j]：j-1 の引け → j の寄り
    N[1:] = (O[1:] + D[1:]) / C[:-1] - 1
    X = C / O - 1                                                        # X[j]：j の寄り → 引け
    BAD = int((np.abs(N) > LIMIT).sum()), int((np.abs(X) > LIMIT).sum())
    N[np.abs(N) > LIMIT] = np.nan
    X[np.abs(X) > LIMIT] = np.nan
    N[DAY < np.datetime64(GOOD)], X[DAY < np.datetime64(GOOD)] = np.nan, np.nan
    # 市場全体で寄りの値段がおかしい日：売買のある銘柄の5%以上が、5%を超えて離れて寄り、終値でほとんど戻っているのに、東証株価指数の投信は1%も離れていない
    a = (np.abs(N) > .05) & (np.abs((1 + N) * (1 + X) - 1) < .3 * np.abs(N))
    calm = np.abs(np.r_[0, ETF[1:, 0] / ETF[:-1, 1] - 1]) < .01
    OFF = np.flatnonzero(calm & (a.sum(1) > .05 * np.maximum(np.isfinite(N).sum(1), 1)))
    N[OFF], X[OFF] = np.nan, np.nan


def cum(Z):
    k = np.isfinite(Z)
    return np.vstack([np.zeros(Z.shape[1]), np.cumsum(np.where(k, Z, 0), 0)]), np.vstack([np.zeros(Z.shape[1]), np.cumsum(k, 0)])


def tables():
    global S
    S = dict(N=cum(N), X=cum(X), V=cum(V))


def back(k, z, n, least):
    """k より前の n 日の平均（k-n 〜 k-1 日目）。数が足りなければ欠け"""
    a, c = S[z]
    q = c[k] - c[k - n]
    return np.where(q >= least, (a[k] - a[k - n]) / np.maximum(q, 1), np.nan)


def pool(k, top=TOP):
    """k 日目の引けの前に分かっている数字だけで、売買代金の上位"""
    v = np.where(np.isfinite(back(k, "N", LOOK, 200)) & np.isfinite(back(k, "X", LOOK, 200)), back(k, "V", LIQ, 50), -1.0)
    v = np.nan_to_num(v, nan=-1.0)
    j = np.argsort(-v, kind="stable")[:top]
    return j[v[j] > 0]


def starts(off):
    return range(int(np.searchsorted(DAY, np.datetime64(FIRST))) + off, len(DAY) - 1, HOLD)


def series(off, form="A", n=PICK, look=LOOK, top=TOP, rng=None, picks=None):
    """日ごとの成績（費用の前）と、200銘柄の平均。A は寄りの日、B はその日に付ける"""
    r, u = np.zeros(len(DAY)), np.zeros(len(DAY))
    Z = N if form == "A" else X
    for k in starts(off):
        P = pool(k, top)
        s = back(k, "N" if form == "A" else "X", look, int(look * .8))[P]
        j = P[np.argsort(-s if form == "A" else s, kind="stable")[:n]] if rng is None else rng.choice(P, n, replace=False)
        if form == "A":
            d = np.arange(k + 1, min(k + HOLD, len(DAY) - 1) + 1)        # k の引けで買い、k+1 の寄りで売る、を20回
        else:
            d = np.arange(k, min(k + HOLD, len(DAY)))
        a = np.nan_to_num(Z[np.ix_(d, j)]).mean(1)
        r[d] += a if form == "A" else -a
        u[d] += np.nan_to_num(Z[np.ix_(d, P)]).mean(1) * (1 if form == "A" else -1)
        if picks is not None:
            picks.append((k, j))
    return r, u


def month(r):
    k = (M >= 0) & (M < 216)
    return np.bincount(M[k], r[k], 216)                                  # 2009年1月〜2026年12月


def five(m):
    """m：2009年1月からの月の成績（12月まで216）"""
    z = m[120:215]
    return dict(一位の窓=stab(z[53:]), 二〇一九年から=stab(z), 二一から二三年=stab(z[24:60]), 二四から二六年=stab(z[60:]), 二〇一〇から一八年=stab(m[19:120]), 手数料ゼロの後=stab(m[177:215]), 一年の平均=100 * z.mean() * 12)


def check():
    load()
    tables()
    print("消した日（市場全体で寄りがおかしい）", [str(DAY[k]) for k in OFF])
    ni, di = np.r_[np.nan, ETF[1:, 0] / ETF[:-1, 1] - 1], ETF[:, 1] / ETF[:, 0] - 1
    r, x, eq, w = np.zeros(len(DAY)), np.zeros(len(DAY)), np.full(len(DAY), np.nan), []
    for k in starts(0):
        P = pool(k)
        w.append(len(P))
        dd = np.arange(k + 1, min(k + HOLD, len(DAY) - 1) + 1)
        z = N[np.ix_(dd, P)]
        r[dd], x[dd], eq[dd] = np.nanmean(z, 1), np.nanmean(X[np.ix_(dd, P)], 1), (z == 0).mean(1)
    on = (r != 0) & np.isfinite(r) & np.isfinite(ni) & np.isfinite(di) & (np.abs(ni) < LIMIT)
    print("銘柄", len(CODE), "　上位に入った数（少ない時）", min(w), "　30%を超えて消した晩・昼", BAD)
    print("200銘柄の平均と東証株価指数の投信（1306）の動きの相関：夜", r4(np.corrcoef(r[on], ni[on])[0, 1], 3), "昼", r4(np.corrcoef(x[on], di[on])[0, 1], 3), "　わざと1日ずらした夜", r4(np.corrcoef(r[on][1:], ni[on][:-1])[0, 1], 3))
    y = DAY.astype("datetime64[Y]").astype(int) + 1970
    Y = range(2010, 2027)
    print(pd.DataFrame({"寄りが前の終値と同じ%": [100 * np.nanmean(eq[y == k]) for k in Y], "夜の相関": [np.corrcoef(r[on & (y == k)], ni[on & (y == k)])[0, 1] for k in Y]}, index=Y).round(2).T.to_string())


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    tables()
    H = np.load(ARG[1])
    rows, keep, pk = [], {}, []
    for nm, kw in {"A": {}, "B": dict(form="B")}.items():
        Z = [series(o, **kw, picks=pk if nm == "A" and o == 0 else None) for o in range(HOLD)]
        keep[nm] = Z
        for lab, fee in (("", FEE[nm]), ("、往復0.05%", HARD)):
            Q = pd.DataFrame([five(month(r - fee * (r != 0))) for r, _ in Z]).median()
            rows.append(dict(形=("A 夜だけ持つ" if nm == "A" else "B 昼だけ空売り") + lab, **Q))
    ex = {"A、5銘柄": dict(n=5), "A、20銘柄": dict(n=20), "A、40銘柄": dict(n=40), "A、直前60日で選ぶ": dict(look=60), "A、直前120日で選ぶ": dict(look=120), "A、売買代金の上位100から": dict(top=100), "A、上位500から": dict(top=500),
          "B、5銘柄": dict(form="B", n=5), "B、20銘柄": dict(form="B", n=20)}
    for nm, kw in ex.items():
        Q = pd.DataFrame([five(month(r - FEE[nm[0]] * (r != 0))) for r, _ in (series(o, **kw) for o in range(0, HOLD, 4))]).median()
        rows.append(dict(形="参考：" + nm, **Q))
    for nm in "AB":
        Q = pd.DataFrame([five(month(u)) for _, u in keep[nm][::4]]).median()
        rows.append(dict(形="参考：200銘柄全部を" + ("夜だけ持つ" if nm == "A" else "昼だけ空売り"), **Q))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(R.round(2).to_string())
    G, res = [], {}
    rng = np.random.default_rng(116)
    for nm in "AB":
        Z = keep[nm]
        fk = [stab(month(series(int(rng.integers(HOLD)), nm, rng=rng)[0])[120:215]) for _ in range(300)]
        f95 = float(np.quantile(fk, .95))
        a = np.mean([r for r, _ in Z], 0)
        b = np.mean([u for _, u in Z], 0)
        on = (M >= 120) & (M < 215)
        old = (M >= 19) & (M < 120)
        d = (Z[0][0] - Z[0][1])[on]
        t = d.mean() / d.std(ddof=1) * len(d) ** .5
        fee = FEE[nm]
        cut = float(np.clip((a[old].mean() - fee) / (a[on].mean() - fee), 0, 1))
        print(f"形{nm}：1日の平均（%）2010〜18年 {r4(100 * a[old].mean(), 3)}、2019年から {r4(100 * a[on].mean(), 3)}、200銘柄の平均 {r4(100 * b[old].mean(), 3)}・{r4(100 * b[on].mean(), 3)}　選び方の差の t {r4(t)}　割り引き {r4(cut, 3)}　でたらめの真ん中 {r4(np.median(fk))}・95%点 {r4(f95)}")
        P = np.array([month(r - fee * (r != 0)) for r, _ in Z])
        q, h = R.loc["A 夜だけ持つ" if nm == "A" else "B 昼だけ空売り"], R.loc[("A 夜だけ持つ" if nm == "A" else "B 昼だけ空売り") + "、往復0.05%"]
        st = float(np.median([stab(np.r_[m[120:215] - (1 - cut) * m[120:215].mean(), m[215]]) for m in P]))
        res[nm] = (P, cut, st)
        G += [(f"{nm}1. ★の決まり", q.二〇一九年から >= 1 and min(q.二一から二三年, q.二四から二六年, h.二〇一九年から) >= .5 and q.二〇一九年から > f95, "・".join(r4(v) for v in (q.二〇一九年から, q.二一から二三年, q.二四から二六年)) + f"、往復0.05%で{r4(h.二〇一九年から)}、でたらめ{r4(f95)}"),
              (f"{nm}2. 2010年8月〜2018年で0.5以上", q.二〇一〇から一八年 >= .5, r4(q.二〇一〇から一八年)),
              (f"{nm}3. 選び方の差の t が3以上", t >= 3, r4(t)),
              (f"{nm}4. 手数料ゼロの後（2023年10月〜）でも1.0以上", q.手数料ゼロの後 >= 1, r4(q.手数料ゼロの後)),
              (f"{nm}5. 1つだけで1位を超える（窓2.88・厳しい数え方1.787）", q.一位の窓 > ONE["窓"] and st > ONE["厳しい"], f"{r4(q.一位の窓)}・{r4(st)}")]
    # いまの1位に足す：現物67.5万円を4等分
    c5, dec = dict(zip("besgt", H["cut"])), dict(zip("besgt", H["dec"]))
    red = lambda v, q: v - (1 - q) * v.mean(-1, keepdims=True)           # noqa: E731
    o = []
    for nm in "AB":
        P, cut, _ = res[nm]
        i, j = np.arange(120) % 24, np.arange(120) % HOLD
        W = dict(b=1, e=1, s=.75, g=.75, t=.75)
        L = {k: w * H[k][i][:, 108:] for k, w in W.items()}
        z = 168_750 * P[j]
        x = sum(L.values()) + z[:, 120:215]
        y = sum(red(v, c5[k]) for k, v in L.items()) + red(z[:, 120:215], cut)
        dd = sum(W[k] * dec[k] for k in W) + z[:, 215]
        o.append(dict(形=f"国内だけの形＋{nm}（現物を4等分）", 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 一年の平均円=x.mean() * 12))
    o = pd.DataFrame(o).set_index("形")
    o.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(o.round(2).to_string())
    G.insert(5, ("A6. いまの1位に足すと、割り引き＋12月が1.887以上で、窓も下がらない", o.割り引き十二月.iloc[0] >= 1.887 and o.一位の窓.iloc[0] >= ONE["窓"], f"{r4(o.割り引き十二月.iloc[0])}・{r4(o.一位の窓.iloc[0])}"))
    yr = pd.DataFrame({nm: [100 * np.median(res[nm][0][:, 12 * k:12 * k + 12].sum(1)) for k in range(1, 18)] for nm in "AB"}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（置いたお金に対する%）\n" + yr.round(1).T.to_string())
    pd.DataFrame([dict(日=str(DAY[k]), 銘柄="・".join(f"{CODE[q]} {NAME[q]}" for q in j)) for k, j in pk]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print("今の10銘柄", [f"{CODE[q]} {NAME[q][:18]}" for q in pk[-1][1]], str(DAY[pk[-1][0]]))
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(build=build, check=check, run=run)[CMD]()
