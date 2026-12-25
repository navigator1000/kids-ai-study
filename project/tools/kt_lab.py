#!/usr/bin/env python3
"""小さい銘柄の、昼だけの上がりと、1週間の下げすぎの戻り（第120部、2026-12-25）。計画書 research/stock_day.md。

使い方
  python3 -I -W ignore project/tools/kt_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import ks_lab as F                                                       # noqa: E402
R, W, K, stab, r4, month, HOLD = F.R, F.W, F.K, F.stab, F.r4, F.month, F.HOLD
OUT = os.path.join(HERE, "..", "research", "stock_day")
LOOK, N10, WEEK, FIFTH = 240, 10, 5, 135_000


def load():
    global X, XY, TR, CANBUY, CANSELL, BACK5, TKC, O, C, D, Y, PY, LW
    R.load()
    z, e = np.load(ARG[0]), np.load(ARG[2])
    none = ~(K.V > 0)
    O, C, D = (z[k].astype(float) for k in "OCD")
    O[~(O > 0) | none | e["err"]], C[~(C > 0) | none] = np.nan, np.nan
    Y = np.where(none, np.nan, W.YEN)                                    # 当時の終値（円）
    D[1:][D[1:] > .1 * C[:-1]] = 0.0
    ff = lambda a: pd.DataFrame(a).ffill(limit=10).to_numpy()            # noqa: E731
    down1 = lambda a: np.vstack([np.full((1, a.shape[1]), np.nan), a[:-1]])   # noqa: E731
    # 終値の誤り：前の日の終値から値幅制限を超えて動いた（前の日が制限いっぱいの時・分割の日・間があいた時は、30%を超えたら誤り）
    pc, py = down1(C), down1(Y)
    w = W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(py, nan=1), side="right")].astype(float)
    tk = W.TICK * W.YEN
    same = np.abs((Y / C) / (py / pc) - 1) < .001
    lock = np.abs(py - down1(py)) >= down1(w) - .6
    far = np.abs(Y - py) > w + 1.5 * tk
    err = np.where(same & ~lock, far, np.abs(C / ff(pc) - 1) > .3)
    C[err & np.isfinite(C)] = np.nan
    PY, LW = py, w
    up, dn = Y >= py + w - .6, Y <= py - w + .6
    # D：寄り → 引け。寄りがストップ高なら買えない、引けがストップ安なら翌朝の寄りで売る
    oy = O / C * Y
    X = C / O - 1
    X[(oy >= py + w - .6) | (np.abs(X) > .5)] = np.nan
    nxt = np.vstack([O[1:] + D[1:], np.full((1, C.shape[1]), np.nan)])
    k = dn & np.isfinite(X) & np.isfinite(nxt)
    X[k] = (nxt / O - 1)[k]
    X[:int(np.searchsorted(W.DAY, np.datetime64(K.GOOD)))] = np.nan
    X[K.OFF] = np.nan
    XY = np.nan_to_num(oy)
    K.S["Z"] = K.cum(X)
    # R：配当込みの終値の指数
    f = ff(C)
    D = np.where(D > .1 * down1(f), 0.0, D)                              # 前の日の終値が欠けている日の、けた違いの配当（4722 の2015-12-28 の1件）も消す（第150部で見つけた直し）
    r = np.nan_to_num((f + D) / down1(f) - 1)
    TR = np.cumprod(1 + r, 0)
    CANBUY, CANSELL = np.isfinite(C) & ~up, np.isfinite(C) & ~dn
    BACK5 = np.full(C.shape, np.nan)
    BACK5[6:] = f[5:-1] / f[:-6] - 1                                     # k 日目に使うのは、k-1 日目の終値 ÷ k-6 日目の終値
    TKC = np.nan_to_num(W.TICK)


def dayform(off, lots=None, rng=None):
    D = len(W.DAY)
    r, t, u = np.zeros(D), np.zeros(D), np.zeros(D)
    for k in K.starts(off):
        P = R.group(k)
        if lots:
            P = P[W.YEN[k - 1, P] <= lots / N10]
        j = rng.choice(P, N10, replace=False) if rng is not None else P[np.argsort(-K.back(k, "Z", LOOK, int(LOOK * .8))[P], kind="stable")[:N10]]
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)                   # 夜の形と同じく、決めた次の日から20日
        z = X[np.ix_(d, j)]
        v = XY[np.ix_(d, j)] * np.minimum(np.floor(lots / N10 / W.YEN[k - 1, j]), 99) if lots else np.full(z.shape, 1 / N10)
        r[d], t[d] = (np.nan_to_num(z) * v).sum(1), np.where(np.isfinite(z), TKC[np.ix_(d - 1, j)] * v, 0).sum(1)
        if not lots:
            u[d] = np.nan_to_num(X[np.ix_(d, P)]).mean(1)
    return r, t, u


def weekform(off, lots=None, rng=None):
    D = len(W.DAY)
    r, t, u = np.zeros(D + 12), np.zeros(D + 12), np.zeros(D + 12)
    first = int(np.searchsorted(W.DAY, np.datetime64(K.FIRST)))
    for k in range(first + off, D - 1, WEEK):
        P = R.group(k)
        if lots:
            P = P[W.YEN[k - 1, P] <= lots / N10]
        j = rng.choice(P, N10, replace=False) if rng is not None else P[np.argsort(np.nan_to_num(BACK5[k, P], nan=9), kind="stable")[:N10]]
        for who, a in ((j, r), (P, u)):
            if a is u and lots:
                continue
            who = who[CANBUY[k, who]] if a is r else who
            if not len(who):
                continue
            amt = W.YEN[k, who] * np.minimum(np.floor(lots / N10 / W.YEN[k - 1, who]), 99) if lots else np.full(len(who), 1 / (N10 if a is r else len(P)))
            end = min(k + WEEK, D - 1)
            path = TR[k:end + 1, who] / TR[k, who] - 1
            a[k + 1:end + 1] += (np.diff(path, axis=0) * amt).sum(1)
            if a is r:
                t[end] += (TKC[k, who] * amt).sum()
                for m, q in enumerate(who):                              # 引けがストップ安で売れない時は、売れる日まで持つ
                    e = end
                    while e < min(end + 10, D - 1) and not CANSELL[e, q]:
                        e += 1
                        r[e] += (TR[e, q] - TR[e - 1, q]) / TR[k, q] * amt[m]
    return r[:D], t[:D], u[:D]


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    rows, G, home, yrs = [], [], [], {}
    NY = np.array([month(R.series(o, lots=FIFTH)[0]) for o in range(HOLD)])      # 夜だけの日本株、13.5万円
    nz = [R.series(o)[0] for o in range(HOLD)]
    ncut = float(np.clip(np.mean(nz, 0)[old].mean() / np.mean(nz, 0)[on].mean(), 0, 1))
    N4 = np.array([month(R.series(o, lots=R.PUT)[0]) for o in range(HOLD)])
    home += [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr)), dict(形="＋夜だけの日本株（4等分）", **F.home(H, N4, ncut, dr=dr))]
    for nm, fn, offs in (("D 昼だけ", dayform, 20), ("R 1週間の下げすぎ", weekform, 5)):
        Z = [fn(o) for o in range(offs)]
        f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
        a, b = f(0), f(1)
        m, u = np.mean([v[0] for v in Z], 0), np.mean([v[2] for v in Z], 0)
        d = np.mean([v[0] - v[2] for v in Z], 0)[on] if offs == 5 else (Z[0][0] - Z[0][2])[on]
        tt = d.mean() / d.std(ddof=1) * len(d) ** .5
        rng = np.random.default_rng(120)
        fk = [stab(month(fn(int(rng.integers(offs)), rng=rng)[0])[120:215]) for _ in range(100)]
        f95 = float(np.quantile(fk, .95))
        cut = float(np.clip(m[old].mean() / m[on].mean(), 0, 1)) if m[on].mean() > 0 else 0.0
        rows += [dict(形=nm, 約定="費用ゼロ", **a), dict(形=nm, 約定="往復1ティック不利", **b), dict(形=nm, 約定="範囲を全部", **pd.DataFrame([K.five(month(v[2])) for v in Z]).median())]
        Y = np.array([month(fn(o % offs, lots=FIFTH)[0]) for o in range(HOLD)])
        both = red_two(NY, Y, ncut, cut)
        h = F.home(H, NY + Y, both, w=.6, dr=dr)
        home.append(dict(形=f"＋夜だけの日本株＋{nm}（5等分）", **h))
        nm2 = np.median([month(r) for r in nz], 0)[120:215]
        print(nm, "1日の平均（%）", r4(100 * m[on].mean(), 3), "範囲の平均", r4(100 * u[on].mean(), 3), "選び方の差の t", r4(tt), "でたらめ95%点", r4(f95), "割り引き", r4(cut), "夜の形との月の連れ動き", r4(np.corrcoef(np.median([month(v[0]) for v in Z], 0)[120:215], nm2)[0, 1]))
        yrs[nm] = [100 * np.median([month(v[0])[12 * k:12 * k + 12].sum() for v in Z]) for k in range(1, 18)]
        G += [(nm, "1. ★の決まり", a.二〇一九年から >= 1 and min(a.二一から二三年, a.二四から二六年) >= .5 and a.二〇一九年から > f95, "・".join(r4(v) for v in (a.二〇一九年から, a.二一から二三年, a.二四から二六年)) + f"、でたらめ{r4(f95)}"),
              (nm, "2. 1ティック不利で0.5以上", b.二〇一九年から >= .5, r4(b.二〇一九年から)), (nm, "3. 選び方の差の t が3以上", tt >= 3, r4(tt)), (nm, "4. 2010〜18年でも0.5以上", a.二〇一〇から一八年 >= .5, r4(a.二〇一〇から一八年)),
              (nm, "5. 足して2.32以上・窓3.38以上", h["割り引き十二月"] >= 2.32 and h["一位の窓"] >= 3.38, f"{r4(h['割り引き十二月'])}・{r4(h['一位の窓'])}")]
    T, U = pd.DataFrame(rows).set_index(["形", "約定"]), pd.DataFrame(home).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    U.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(T.round(2).to_string())
    print(U.round(2).T.to_string())
    y = pd.DataFrame(yrs, index=range(2010, 2027))
    y.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print(y.round(0).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


def red_two(a, b, ca, cb):
    """2つを足したものの割り引き（それぞれの平均をそれぞれの割合だけ残す）を、1つの割合に直す"""
    ma, mb = a[:, 120:215].mean(), b[:, 120:215].mean()
    return float((ca * ma + cb * mb) / (ma + mb)) if ma + mb > 0 else 1.0


if __name__ == "__main__":
    dict(run=run)[CMD]()
