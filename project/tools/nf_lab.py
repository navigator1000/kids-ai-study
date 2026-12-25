#!/usr/bin/env python3
"""投信（ETF）を夜だけ持つ（第132部、2026-12-25）。計画書 research/fund_night.md。

使い方
  python3 -I -W ignore project/tools/nf_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> <銘柄ごとの npz の置き場>
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = T.F, T.R, T.W, T.K, T.stab, T.r4, T.W.month, T.HOLD
OUT = os.path.join(HERE, "..", "research", "fund_night")
SIZE, LOOK, SAME, HARD, FIFTH = 1e8, 240, .9, .0005, 135_000


def load():
    """東証の営業日 × 投信の表：夜の値動き Z、売買代金 B、番号と名前"""
    global Z, B, CODE, NAME, PX
    R.load()
    at = {int(d.astype(int)): i for i, d in enumerate(W.DAY)}

    def get(f):
        z = np.load(os.path.join(ARG[3], f))
        return None if str(z["kind"]) != "ETF" else (f[:-4], str(z["name"]), z["t"], z["v"], z["d"])
    with ThreadPoolExecutor(4) as p:
        Q = [q for q in p.map(get, sorted(os.listdir(ARG[3]))) if q]
    CODE, NAME = np.array([q[0] for q in Q]), np.array([q[1] for q in Q])
    S = (len(W.DAY), len(Q))
    Z, B, PX = np.full(S, np.nan), np.zeros(S), np.full(S, np.nan)
    for j, (_, _, t, v, dv) in enumerate(Q):
        o, c, vol = v[0], v[3], np.nan_to_num(v[4])
        i = np.array([at.get(int(a), -1) for a in t])
        k = (i >= 0) & (o > 0) & (c > 0) & (vol > 0)
        i, o, c, vol, t = i[k], o[k], c[k], vol[k], t[k]
        d = np.zeros(len(t))
        for a, b in dv:
            d[t == int(a)] += b
        d[1:][d[1:] > .1 * c[:-1]] = 0
        n = np.r_[np.nan, (o[1:] + d[1:]) / c[:-1] - 1]
        n[np.r_[True, np.diff(i) > 10]] = np.nan                         # 10営業日より長くあいたら数えない
        n[(n > .2) | (n < -.4)] = np.nan                                 # 40%を超える下げは、分割の直し忘れ（値幅制限ではありえない。1回目の計算の後に足した直し）
        Z[i, j], B[i, j], PX[i, j] = n, c * vol, c
    Z[W.DAY < np.datetime64(K.GOOD)] = np.nan
    Z[K.OFF] = np.nan


def choose(k, n, kind="e", rng=None):
    w = Z[k - LOOK:k]
    ok = (B[k - 60:k].mean(0) >= SIZE) & (np.isfinite(w).sum(0) >= LOOK * .8)
    P = np.flatnonzero(ok)
    if len(P) < n:
        return P[:0]
    if rng is not None:
        return rng.choice(P, n, replace=False)
    m, s = np.nanmean(w[:, P], 0), np.nanstd(w[:, P], 0)
    q = P[np.argsort(-(m / s if kind == "e" else m), kind="stable")]
    X = np.nan_to_num(w - np.nanmean(w, 0))
    X /= np.sqrt((X ** 2).sum(0)) + 1e-12
    got = []
    for j in q:
        if all(abs(X[:, j] @ X[:, g]) <= SAME for g in got):
            got.append(j)
        if len(got) == n:
            break
    return np.array(got)


def series(off, n=3, kind="e", rng=None, picks=None):
    r, held = np.zeros(len(W.DAY)), np.zeros(len(W.DAY))
    for k in K.starts(off):
        j = choose(k, n, kind, rng)
        if not len(j):
            continue
        d = np.arange(k + 1, min(k + HOLD, len(W.DAY) - 1) + 1)
        r[d], held[d] = np.nan_to_num(Z[np.ix_(d, j)]).sum(1) / n, np.isfinite(Z[np.ix_(d, j)]).sum(1) / n
        if picks is not None:
            picks.append((k, j))
    return r, held


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    c = [int(((B[k - 60:k].mean(0) >= SIZE) & (np.isfinite(Z[k - LOOK:k]).sum(0) >= LOOK * .8)).sum()) for k in K.starts(0)]
    print("範囲に入る投信の数：最初", c[0], "真ん中", int(np.median(c)), "今", c[-1])
    bk, rows = [], []
    for nm, kw in (("本命（3つ、点数 e）", {}), ("参考：1つだけ", dict(n=1)), ("参考：5つ", dict(n=5)), ("参考：3つ、点数 a（平均だけ）", dict(kind="a"))):
        Q = [series(o, picks=bk if (o == 0 and not kw) else None, **kw) for o in range(HOLD)]
        if not kw:
            keep = Q
        for h in (0, HARD):
            q = pd.DataFrame([K.five(month(r - h * a)) for r, a in Q]).median()
            rows.append(dict(形=nm, 毎晩の不利=h, 一晩の平均=100 * np.mean([(r - h * a)[on].mean() for r, a in Q]), **q))
    j = int(np.flatnonzero(CODE == "1330")[0])
    rows.append(dict(形="参考：日経平均の投信を毎晩", 毎晩の不利=0, 一晩の平均=100 * np.nanmean(Z[on, j]), **K.five(month(np.nan_to_num(Z[:, j])))))
    A = pd.DataFrame(rows).set_index(["形", "毎晩の不利"])
    A.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(A.round(2).to_string())
    rng = np.random.default_rng(132)
    f95 = float(np.quantile([stab(month(series(int(rng.integers(HOLD)), rng=rng)[0])[120:215]) for _ in range(300)], .95))
    m = np.mean([r for r, _ in keep], 0)
    cut = float(np.clip(m[old].mean() / m[on].mean(), 0, 1)) if m[on].mean() > 0 else 0.0
    H, dr = np.load(ARG[1]), F.draws()
    E4, E5 = (np.array([month(r) for r, _ in keep]) * v for v in (R.PUT, FIFTH))
    nz = np.mean([R.series(o)[0] for o in range(HOLD)], 0)
    ncut = float(np.clip(nz[old].mean() / nz[on].mean(), 0, 1))
    N4, N5 = (np.array([month(R.series(o, lots=v)[0]) for o in range(HOLD)]) for v in (R.PUT, FIFTH))
    U = pd.DataFrame([dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr)), dict(形="＋夜の投信（4等分）", **F.home(H, E4, cut, dr=dr)), dict(形="いまの1位の候補（夜の日本株）", **F.home(H, N4, ncut, dr=dr)),
                      dict(形="参考：候補に夜の投信も足す（5等分）", **F.home(H, N5 + E5, T.red_two(N5, E5, ncut, cut), w=.6, dr=dr))]).set_index("形")
    U.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(U.round(2).T.to_string(), "\nでたらめ95%点", r4(f95), "　割り引き", r4(cut, 3), "　夜の日本株との月の相関", r4(np.corrcoef(month(m)[120:215], month(nz)[120:215])[0, 1]))
    yr = pd.Series([100 * np.median([month(r)[12 * k:12 * k + 12].sum() for r, _ in keep]) for k in range(1, 18)], range(2010, 2027)).round(1)
    yr.rename("年の成績（%）").to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%）", yr.to_dict())
    pd.DataFrame([dict(日=str(W.DAY[k]), 投信="・".join(f"{CODE[a]} {NAME[a]}" for a in jj)) for k, jj in bk]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print("よく選ばれた投信", pd.Series(np.concatenate([CODE[jj] for k, jj in bk if len(jj) and W.M[k] >= 120])).value_counts().head(8).to_dict(), "　今", [f"{CODE[a]} {NAME[a][:30]}" for a in bk[-1][1]])
    p, h, a = A.iloc[0], A.iloc[1], U.iloc[1]
    G = [("1. ★の決まり", p.二〇一九年から >= 1 and min(p.二一から二三年, p.二四から二六年) >= .5 and p.二〇一九年から > f95, "・".join(r4(v) for v in (p.二〇一九年から, p.二一から二三年, p.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 毎晩0.05%の不利でも0.5以上", h.二〇一九年から >= .5, r4(h.二〇一九年から)), ("3. 2010〜18年でも0.5以上", p.二〇一〇から一八年 >= .5, r4(p.二〇一〇から一八年)),
         ("4. いまの1位に足して1.887以上・窓2.88以上", a.割り引き十二月 >= 1.887 and a.一位の窓 >= 2.88, f"{r4(a.割り引き十二月)}・{r4(a.一位の窓)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
