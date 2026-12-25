#!/usr/bin/env python3
"""不動産投信（J-REIT）の指数の投信を、夜だけ持つ（第133部、2026-12-25）。計画書 research/reit_night.md。

使い方
  python3 -I -W ignore project/tools/ng_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> <銘柄ごとの npz の置き場> <投信の1時間足の json の置き場>
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = T.F, T.R, T.W, T.K, T.stab, T.r4, T.W.month, T.HOLD
OUT = os.path.join(HERE, "..", "research", "reit_night")
MAIN, HARD, FIFTH, SIZE = "1343", .0005, 135_000, 1e8


def one(code):
    """東証の営業日に並べた、夜（前の引け → 寄り、分配金を足す）・昼（寄り → 引け）・売買代金・寄り・引け・分配金"""
    z = np.load(os.path.join(ARG[3], code + ".npz"))
    at = {int(d.astype(int)): i for i, d in enumerate(W.DAY)}
    n, x, b, O, C, D = (np.full(len(W.DAY), np.nan) for _ in range(6))
    o, c, vol, t = z["v"][0], z["v"][3], np.nan_to_num(z["v"][4]), z["t"]
    i = np.array([at.get(int(a), -1) for a in t])
    k = (i >= 0) & (o > 0) & (c > 0) & (vol > 0)
    i, o, c, vol, t = i[k], o[k], c[k], vol[k], t[k]
    d = np.zeros(len(t))
    for a, q in z["d"]:
        d[t == int(a)] += q
    d[1:][d[1:] > .1 * c[:-1]] = 0
    g = np.r_[np.nan, (o[1:] + d[1:]) / c[:-1] - 1]
    g[np.r_[True, np.diff(i) > 10] | (g > .2) | (g < -.4)] = np.nan
    n[i], x[i], b[i], O[i], C[i], D[i] = g, c / o - 1, c * vol, o, c, d
    for v in (n, x):
        v[W.DAY < np.datetime64(K.GOOD)] = np.nan
        v[K.OFF] = np.nan
    return n, x, b, O, C, D


def tval(v):
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def reits():
    out = []
    for f in sorted(os.listdir(ARG[3])):
        c = f[:-4]
        if c.isdigit():
            z = np.load(os.path.join(ARG[3], f))
            if str(z["kind"]) == "EQUITY" and (int(c) in K.REIT or re.search(r"REIT|Investment Corp", str(z["name"]))):
                out.append(c)
    return out


def late(code, O, C, D):
    """9時5分ごろと15時24分ごろの値段（1時間足の最初の始値と最後の終値）"""
    q = json.load(open(os.path.join(ARG[4], code + ".json")))["chart"]["result"][0]
    t = np.array(q["timestamp"], np.int64) + 32400
    f = lambda k: np.array([np.nan if a is None else a for a in q["indicators"]["quote"][0][k]], float)   # noqa: E731
    o, c = f("open"), f("close")
    at = {int(d.astype(int)): i for i, d in enumerate(W.DAY)}
    O5, C5 = np.full(len(W.DAY), np.nan), np.full(len(W.DAY), np.nan)
    ok = (o > 0) & (t % 86400 < 15.45 * 3600)
    for d in np.unique(t[ok] // 86400):
        k, i = np.flatnonzero(ok & (t // 86400 == d)), at.get(int(d))
        if i is None:
            continue
        if t[k[0]] % 86400 < 10 * 3600:
            O5[i] = o[k[0]]
        if t[k[-1]] % 86400 >= 15 * 3600:
            C5[i] = c[k[-1]]
    O5[np.abs(O5 / O - 1) > .15], C5[np.abs(C5 / C - 1) > .15] = np.nan, np.nan
    use = (W.M >= 192) & (W.M < 215)
    P = {(a, b): np.r_[np.nan, (q_[1:] + np.nan_to_num(D[1:])) / p_[:-1] - 1] for a, p_ in (("公式の引け", C), ("15時24分ごろ", C5)) for b, q_ in (("公式の寄り", O), ("9時5分ごろ", O5))}
    ok = np.all([np.isfinite(v) & (np.abs(v) < .2) for v in P.values()], 0) & use
    G = pd.DataFrame([dict(買い=a, 売り=b, 一晩の平均=100 * v[ok].mean(), 安定度=stab(month(np.where(ok, v, 0))[192:215])) for (a, b), v in P.items()])
    G["残る割合"] = G.一晩の平均 / G.一晩の平均[0]
    return G, int(ok.sum())


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    n, x, b, O, C, D = one(MAIN)
    has = np.isfinite(n)
    N0, X0 = np.nan_to_num(n), np.nan_to_num(x)
    rows = []
    for nm, v in (("夜だけ", N0), ("夜だけ、毎晩0.05%の不利", N0 - HARD * has), ("参考：昼だけ", X0), ("参考：ずっと持つ", (1 + N0) * (1 + X0) - 1)):
        rows.append(dict(形=nm, 一日の平均=100 * v[on].mean(), t=tval(v[on]), **K.five(month(v))))
    A = pd.DataFrame(rows).set_index("形")
    A.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print("主役 1343\n" + A.round(2).to_string())
    rng = np.random.default_rng(133)
    f95 = float(np.quantile([stab(month(np.where(rng.random(len(N0)) < .5, N0, X0))[120:215]) for _ in range(2000)], .95))
    print("でたらめ95%点", r4(f95))
    # まだ見ていない個別の不動産投信
    J = reits()
    Q = [one(c) for c in J]
    Nn, Xx, Bb = (np.array([q[i] for q in Q]).T for i in range(3))
    size = pd.DataFrame(np.nan_to_num(Bb)).rolling(60, min_periods=50).mean().shift(2).to_numpy()   # 買う日より前に分かっている売買代金
    ok = (size >= SIZE) & np.isfinite(Nn) & np.isfinite(Xx)
    cnt = ok.sum(1)
    gn, gx = (np.where(cnt >= 5, np.nansum(np.where(ok, v, 0), 1) / np.maximum(cnt, 1), np.nan) for v in (Nn, Xx))
    U = pd.DataFrame([dict(期間=p, 銘柄の数=float(np.mean(cnt[w])), 夜の平均=100 * np.nanmean(gn[w]), 昼の平均=100 * np.nanmean(gx[w]), 夜のt=tval(gn[w]), 昼のt=tval(gx[w]), 差のt=tval((gn - gx)[w])) for p, w in (("2019年から", on), ("2010年8月〜2018年", old))]).set_index("期間")
    U.round(3).to_csv(os.path.join(OUT, "unseen.csv"))
    print("個別の不動産投信（", len(J), "銘柄のうち売買代金1億円以上の平均）\n" + U.round(3).to_string())
    print("　夜だけの安定度（2019年から・2010〜18年）", r4(stab(month(np.nan_to_num(gn))[120:215])), r4(stab(month(np.nan_to_num(gn))[19:120])))
    g, k = late(MAIN, O, C, D)
    g.round(4).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print("約定が数分ずれた時（", k, "晩）\n" + g.round(3).to_string(index=False))
    # いまの1位・1位の候補に足す
    m = month(N0)
    m1 = month(N0 - HARD * has)
    cu = {i: float(np.clip(v[19:120].mean() / v[120:215].mean(), 0, 1)) if v[120:215].mean() > 0 else 0.0 for i, v in ((0, m), (1, m1))}
    H, dr = np.load(ARG[1]), F.draws()
    tile = lambda v, p: np.tile(v * p, (HOLD, 1))                        # noqa: E731
    nz = np.mean([R.series(o)[0] for o in range(HOLD)], 0)
    nc = float(np.clip(nz[old].mean() / nz[on].mean(), 0, 1))
    N4, N5 = (np.array([month(R.series(o, lots=v)[0]) for o in range(HOLD)]) for v in (R.PUT, FIFTH))
    B = pd.DataFrame([dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr)), dict(形="＋不動産投信の夜（4等分）", **F.home(H, tile(m, R.PUT), cu[0], dr=dr)), dict(形="＋不動産投信の夜（4等分）、0.05%の不利", **F.home(H, tile(m1, R.PUT), cu[1], dr=dr)),
                      dict(形="いまの1位の候補（夜の日本株、4等分）", **F.home(H, N4, nc, dr=dr)), dict(形="候補＋不動産投信の夜（5等分）", **F.home(H, N5 + tile(m, FIFTH), T.red_two(N5, tile(m, FIFTH), nc, cu[0]), w=.6, dr=dr))]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string(), "\n割り引き", {k_: r4(v, 3) for k_, v in cu.items()}, "　夜の日本株との月の相関", r4(np.corrcoef(m[120:215], month(nz)[120:215])[0, 1]))
    yr = pd.DataFrame(dict(夜だけ=[100 * m[12 * q:12 * q + 12].sum() for q in range(1, 18)], 昼だけ=[100 * month(X0)[12 * q:12 * q + 12].sum() for q in range(1, 18)], 個別の平均の夜=[100 * month(np.nan_to_num(gn))[12 * q:12 * q + 12].sum() for q in range(1, 18)]), index=range(2010, 2027)).round(1)
    yr.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%）\n" + yr.T.to_string(), "\nいちばん悪い晩（%）", {str(W.DAY[i]): round(100 * N0[i], 1) for i in np.argsort(N0)[:5]})
    p, h, a, a1, c5 = A.iloc[0], A.iloc[1], B.iloc[1], B.iloc[2], B.iloc[4]
    G = [("1. ★の決まり", p.二〇一九年から >= 1 and min(p.二一から二三年, p.二四から二六年) >= .5 and p.二〇一九年から > f95, "・".join(r4(v) for v in (p.二〇一九年から, p.二一から二三年, p.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 毎晩0.05%の不利でも0.5以上", h.二〇一九年から >= .5, r4(h.二〇一九年から)), ("3. 2010〜18年でも0.5以上", p.二〇一〇から一八年 >= .5, r4(p.二〇一〇から一八年)),
         ("4. 個別の不動産投信でも、夜と昼の差の t が3以上・2以上", U.差のt.iloc[0] >= 3 and U.差のt.iloc[1] >= 2, f"{r4(U.差のt.iloc[0])}・{r4(U.差のt.iloc[1])}"),
         ("5. 数分ずれても50%以上が残る", g.残る割合.iloc[-1] >= .5, f"{r4(100 * g.残る割合.iloc[-1], 0)}%"),
         ("6. いまの1位に足して1.887以上・窓2.88以上・0.05%の不利で1.787以上", a.割り引き十二月 >= 1.887 and a.一位の窓 >= 2.88 and a1.割り引き十二月 >= 1.787, f"{r4(a.割り引き十二月)}・{r4(a.一位の窓)}・{r4(a1.割り引き十二月)}"),
         ("7. 1位の候補に足して2.32以上・窓3.38以上", c5.割り引き十二月 >= 2.32 and round(c5.一位の窓, 2) >= 3.38, f"{r4(c5.割り引き十二月)}・{r4(c5.一位の窓)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in G:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
