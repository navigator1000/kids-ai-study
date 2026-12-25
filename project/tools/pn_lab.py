#!/usr/bin/env python3
"""自信のある晩・自信のある銘柄を見分けられるか（第171部、2026-12-25）。計画書 research/confident_night.md。

2014〜18年だけを使う（点数は、毎年、前の年までの値段だけで学び直したもの）。2019年からの成績は開けない。
使い方（<置き場> は pb_lab.py と同じ。early_2014〜2018.npz が要る）
  python3 -I -W ignore project/tools/pn_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
sys.argv = ["x", "none", *ARG[:3], "none"]
import pb_lab as P                                                       # noqa: E402
M, W, Q, stab = P.M, P.W, P.Q, P.stab
OUT = os.path.join(HERE, "..", "research", "confident_night")


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready("2019-01-01")
    z, Z = np.load(os.path.join(ARG[3], "tab_main.npz")), [np.load(os.path.join(ARG[3], f"early_{Y}.npz")) for Y in range(2014, 2019)]
    e, lin, tree = (np.concatenate([q[k] for q in Z]) for k in ("e", "lin", "tree"))
    i, s, j = z["i"][e], z["s"][e], z["j"][e]
    k = M.DAY[s] < np.datetime64("2019-01-01")
    i, s, j, lin, tree = (v[k] for v in (i, s, j, lin, tree))
    g, sd, gap, x1 = np.nan_to_num(W.N[s, j]), np.nan_to_num(M.SDN[i - 1, j], nan=.01), M.N[i, j], np.nan_to_num(M.X[i - 1, j])
    _, st = np.unique(i, return_index=True)
    en = np.r_[st[1:], len(i)]
    G, V, rows = np.full((len(st), 60), np.nan), np.full((len(st), 60), np.nan), []
    for n, (a, b) in enumerate(zip(st, en)):
        o = a + np.argsort(-(P.pos(lin[a:b]) + P.pos(tree[a:b])), kind="stable")[:60]
        G[n, :len(o)], V[n, :len(o)] = g[o], sd[o]
        o, p = o[:10], (lin + tree)[a:b] / 2
        rows.append(dict(夜=g[o].mean(), 予想の大きさ=((lin[o] + tree[o]) / 2 * sd[o]).mean(), 予想の点=((lin[o] + tree[o]) / 2).mean(), 点の広がり=p.std(), 選んだ銘柄のばらつき=sd[o].mean(), 今朝の窓の平均=gap[a:b].mean(),
                         今朝の窓の広がり=np.nanstd(gap[a:b]), 前の昼の平均=x1[a:b].mean(), 空く日数=(M.DAY[s[a]] - M.DAY[i[a]]).astype(int)))
    T = pd.DataFrame(rows)
    T["直前5晩の成績"], T["直前20晩の成績"] = (T.夜.rolling(n).mean().shift(1) for n in (5, 20))
    h, out = len(T) // 2, []
    for c in [c for c in T.columns if c not in ("夜", "空く日数")]:
        m = 100 * T.夜.groupby(pd.qcut(T[c].rank(method="first"), 5, labels=False)).mean()
        r = lambda t: t[[c, "夜"]].rank().corr().iloc[0, 1]              # noqa: E731, B023
        out.append(dict(数字=c, **{f"{n + 1}組目": m[n] for n in range(5)}, 順位の相関=r(T), t=r(T) * len(T) ** .5, 前半=r(T[:h]), 後半=r(T[h:])))
    A = pd.DataFrame(out)
    A.round(3).to_csv(os.path.join(OUT, "nights.csv"), index=False)
    print("晩", len(T), " 全部の晩の平均 %.3f%%" % (100 * T.夜.mean()))
    print(A.round(3).to_string(index=False))
    g2 = (100 * T.夜).groupby(T.空く日数.clip(upper=4)).agg(["mean", "std", "count"]).round(3)
    g2.to_csv(os.path.join(OUT, "gaps.csv"))
    print(g2.to_string())
    out = []
    for a, b in ((0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 60)):
        m = np.nanmean(G[:, a:b], 1)
        out.append(dict(順位=f"{a + 1}〜{b}番目", 一晩の平均=100 * m.mean(), t=m.mean() / m.std() * len(m) ** .5, 一銘柄のぶれ=100 * np.nanstd(G[:, a:b])))
    B = pd.DataFrame(out)
    B.round(3).to_csv(os.path.join(OUT, "ranks.csv"), index=False)
    print(B.round(3).to_string(index=False))
    day, out = s[st], []
    for n in (5, 10, 15, 20, 30):
        w, iv = np.arange(n, 0, -1) / np.arange(n, 0, -1).sum(), 1 / np.maximum(V[:, :n], .003)
        for nm, u in (("同じ金額", np.full(n, 1 / n)), ("順位の重み", w), ("ばらつきの逆数", iv / iv.sum(1, keepdims=True))):
            r = np.nansum(G[:, :n] * u, 1)
            out.append(dict(銘柄=n, 配り方=nm, 安定度=stab(Q.month(np.bincount(day, r, len(M.DAY)))[60:120]), 一晩の平均=100 * r.mean()))
    C = pd.DataFrame(out)
    C.round(3).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    print(C.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
