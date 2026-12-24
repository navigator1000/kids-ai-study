#!/usr/bin/env python3
"""夜に上がりやすい30銘柄のうち、前の日に下げた10銘柄だけを買う（第128部、2026-12-25）。計画書 research/night_dip.md。

使い方
  python3 -I -W ignore project/tools/nb_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3], "-"]
import la_lab as A                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = A.F, A.R, A.W, A.K, A.stab, A.r4, A.month, A.HOLD
OUT = os.path.join(HERE, "..", "research", "night_dip")
POOL, BUY = 30, 10


def load():
    """BACK1[d]：d 日目に買う時に使う、前の日の終値 ÷ 前の前の日の終値"""
    global BACK1
    A.load()
    z = np.load(ARG[0])
    C = np.where(K.V > 0, z["C"].astype(float), np.nan)
    f = pd.DataFrame(C).ffill(limit=10).to_numpy()
    BACK1 = np.full(f.shape, np.nan)
    BACK1[2:] = f[1:-1] / f[:-2] - 1


def series(off, group, how="low", lots=None, rng=None):
    """how：low（下げた10）・high（上げた10）・all（30銘柄を全部）・rand（くじ）。u は30銘柄の平均"""
    D = len(W.DAY)
    r, t, u = np.zeros(D), np.zeros(D), np.zeros(D)
    for k in K.starts(off):
        P = group(k)
        if len(P) < POOL:
            continue
        J = R.pick(k, P, POOL, lots / BUY if lots else None)
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)                   # 売る日。買うのは d-1 の引け
        z, tk = W.N[np.ix_(d, J)], W.TK[np.ix_(d, J)]
        b = np.nan_to_num(BACK1[np.ix_(d - 1, J)], nan=0.0)
        if how == "rand":
            b = rng.random(b.shape)
        s = np.argsort(b if how != "high" else -b, axis=1, kind="stable")[:, :BUY if how != "all" else POOL]
        w = np.zeros(z.shape)
        np.put_along_axis(w, s, 1 / s.shape[1], 1)
        if lots:
            y = W.YEN[d - 2][:, J]                                       # 株数は、前の日の終値で決める
            w = (w > 0) * np.nan_to_num(np.minimum(np.floor(lots / BUY / y), 99)) * R.LAST[np.ix_(d - 1, J)]
        r[d], t[d] = (np.nan_to_num(z) * w).sum(1), (np.where(np.isfinite(z), tk, 0) * w).sum(1)
        u[d] = np.nan_to_num(z).mean(1)
    return r, t, u


def gap(Z, on):
    d = np.mean([v[0] - v[2] for v in Z], 0)[on]
    return 100 * d.mean(), d.mean() / d.std(ddof=1) * len(d) ** .5


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    H, dr = np.load(ARG[1]), F.draws()
    deep = A.group(A.DEEP)
    f = lambda Z, q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    rows, keep = [], {}
    for nm, g, how in (("下げた10銘柄（本命）", A.BASE, "low"), ("30銘柄を全部", A.BASE, "all"), ("上げた10銘柄", A.BASE, "high"), ("2001〜3000位：下げた10銘柄", deep, "low")):
        Z = keep[nm] = [series(o, g, how) for o in range(HOLD)]
        a, b, (g1, t1), (g0, t0) = f(Z, 0), f(Z, 1), gap(Z, on), gap(Z, old)
        rows.append(dict(形=nm, 一晩の平均=100 * np.mean([v[0][on].mean() for v in Z]), 一位の窓=a.一位の窓, 二〇一九年から=a.二〇一九年から, 二〇一〇から一八年=a.二〇一〇から一八年, 一ティック不利=b.二〇一九年から, 一ティック不利_前半=b.二一から二三年, 一ティック不利_後半=b.二四から二六年,
                         三十銘柄との差=g1, 差のt=t1, 差_二〇一八年まで=g0, 差のt_二〇一八年まで=t0))
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(3).T.to_string())
    rng = np.random.default_rng(128)
    f95 = float(np.quantile([stab(month((lambda v: v[0] - v[1])(series(int(rng.integers(HOLD)), A.BASE, "rand", rng=rng)))[120:215]) for _ in range(100)], .95))
    m, tk = (np.mean([v[i] for v in keep["下げた10銘柄（本命）"]], 0) for i in range(2))
    cut = {q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}
    Y = [series(o, A.BASE, "low", lots=R.PUT) for o in range(HOLD)]
    y0, y1 = np.array([month(r) for r, _, _ in Y]), np.array([month(r - t) for r, t, _ in Y])
    n0 = [R.series(o) for o in range(HOLD)]
    mm, mt = (np.mean([v[i] for v in n0], 0) for i in range(2))
    c0 = {q: float(np.clip((mm - q * mt)[old].mean() / (mm - q * mt)[on].mean(), 0, 1)) for q in (0, 1)}
    N = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    B = pd.DataFrame([dict(形="いまの1位の候補", **F.home(H, np.array([month(r) for r, _, _ in N]), c0[0], dr=dr)), dict(形="いまの1位の候補、1ティック不利", **F.home(H, np.array([month(r - t) for r, t, _ in N]), c0[1], dr=dr)),
                      dict(形="選び方を替えた形", **F.home(H, y0, cut[0], dr=dr)), dict(形="選び方を替えた形、1ティック不利", **F.home(H, y1, cut[1], dr=dr))]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string(), "\n割り引き", {k: r4(v) for k, v in cut.items()}, "でたらめ95%点", r4(f95))
    p, q, h, h1 = T.iloc[0], T.iloc[3], B.iloc[2], B.iloc[3]
    G = [("1. 1ティック不利で★の決まり", p.一ティック不利 >= 1 and min(p.一ティック不利_前半, p.一ティック不利_後半) >= .5 and p.一ティック不利 > f95, f"{r4(p.一ティック不利)}・{r4(p.一ティック不利_前半)}・{r4(p.一ティック不利_後半)}、でたらめ{r4(f95)}"),
         ("2. 30銘柄の中の差の t が3以上", p.差のt >= 3, f"{r4(p.三十銘柄との差, 3)}%、t {r4(p.差のt)}"), ("3. 2010〜18年でも差がプラスで t 2以上", p.差のt_二〇一八年まで >= 2, f"{r4(p.差_二〇一八年まで, 3)}%、t {r4(p.差のt_二〇一八年まで)}"),
         ("4. 2001〜3000位でも差がプラスで t 2以上", q.差のt >= 2, f"{r4(q.三十銘柄との差, 3)}%、t {r4(q.差のt)}"),
         ("5. 取り替えて2.32以上・窓3.38以上・1ティック不利1.89以上", h.割り引き十二月 >= 2.32 and round(h.一位の窓, 2) >= 3.38 and h1.割り引き十二月 >= 1.885, f"{r4(h.割り引き十二月)}・{r4(h.一位の窓)}・{r4(h1.割り引き十二月)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
