#!/usr/bin/env python3
"""形 D の夜の株（点数 L、10銘柄、29.5万円）を、本気で疑う（第167部、2026-12-25）。計画書 research/doubt_night.md。

使い方
  python3 -I -W ignore project/tools/ph_lab.py <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
sys.argv = ["x", "none", *ARG[:4]]
import pc_lab as C                                                       # noqa: E402
M, F, R, W, K, Q, A, HOLD, stab, s3 = C.M, C.F, C.R, C.W, C.K, C.Q, C.A, C.HOLD, C.stab, C.s3
OUT, PUT = os.path.join(HERE, "..", "research", "doubt_night"), 1.75 * R.PUT


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    old, b = R.PUT, .75
    R.PUT = PUT
    o, u = C.P.play("main", 10)
    R.PUT = old
    z = np.load(ARG[0])
    DV, CL = z["D"], z["C"]
    T = pd.concat([pd.DataFrame(dict(d=d, e=e, c=c, 円=y, 成績=np.nan_to_num(g), 配当=np.nan_to_num(DV[e, c] / CL[d, c]))) for d, e, c, _, y, g in o["L 半分ずつ"][2]], ignore_index=True)
    T["もうけ"], T["月"], T["年"] = T.円 * T.成績, W.M[T.e], 2009 + W.M[T.e] // 12
    T = T[(T.月 >= 120)]
    L = T[T.月 < 215]
    mo = lambda x: x.groupby("月").もうけ.sum().reindex(range(120, 215), fill_value=0).to_numpy()      # noqa: E731
    ni = lambda x: 100 * x.groupby("e").もうけ.sum() / x.groupby("e").円.sum()                          # noqa: E731
    tv = lambda v: float(v.mean() / v.std() * len(v) ** .5)              # noqa: E731
    base, night = mo(L), ni(L)
    y = L.groupby("年").もうけ.sum()
    Y = pd.DataFrame(dict(円=y, 一晩の平均=[ni(L[L.年 == q]).mean() for q in y.index], 範囲の平均=[100 * u[np.unique(L.e[L.年 == q])].mean() for q in y.index], 勝った晩の割合=[100 * (ni(L[L.年 == q]) > 0).mean() for q in y.index],
                          安定度=[stab(mo(L)[12 * (q - 2019):12 * (q - 2018)]) for q in y.index], 銘柄の種類=[L.c[L.年 == q].nunique() for q in y.index]))
    Y.round(3).to_csv(os.path.join(OUT, "years.csv"))
    print("年ごと（形 D の量）\n" + Y.round(3).to_string())
    print("ぜんぶ：安定度", round(stab(base), 2), "　1晩の平均", round(night.mean(), 3), "%　t", round(tv(night), 1), "　晩の数", len(night))
    H, dr = np.load(ARG[1]), F.draws()
    y2 = np.tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=2.0)[0]), (HOLD, 1))
    full = np.zeros(216)
    full[120:216] = T.groupby("月").もうけ.sum().reindex(range(120, 216), fill_value=0)
    rng, crash = np.random.default_rng(167), np.tile(full, (HOLD, 1))
    for r in range(HOLD):
        for q in range(2019, 2027):
            for x in rng.choice(L.index[L.年 == q], 2, replace=False):
                crash[r, L.月[x]] += L.円[x] * (-.5 - L.成績[x])
    tot = lambda v: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(v, .748), (y2, .75)], dr)      # noqa: E731
    q0, q1 = tot(np.tile(full, (HOLD, 1))), tot(crash)
    by, two = L.groupby("e").もうけ.sum(), mo(L[L.月 >= 192])[72:]
    cut = by.sort_values(ascending=False).index[:round(.01 * len(by))]
    top = L.groupby("c").もうけ.sum().sort_values(ascending=False)
    c1, d1, e1, f1 = L[~L.e.isin(cut)], L[~L.c.isin(top.index[:20])], L[L.配当 == 0], L[L.成績.abs() <= .1]
    g1 = L.groupby("e").agg(月=("月", "first"), もうけ=("もうけ", "sum"), 円=("円", "sum"))
    g1["もうけ"] -= g1.円 * u[g1.index]
    late, worst = ni(L[L.月 >= 192]), by.idxmin()
    run5, eq = by.rolling(5).sum(), by.cumsum()
    V = [("1. 最近2年だけの安定度2.5以上・1晩の平均が全体の70%以上", stab(two) >= 2.5 and late.mean() >= .7 * night.mean(), f"{stab(two):.2f}、{100 * late.mean() / night.mean():.0f}%（{late.mean():.3f}%）"),
         ("2. 毎年2回、1銘柄が一晩で半分になっても、形 D の割り引き＋12月2.85以上", q1["割り引き十二月"] >= 2.85, f"{s3(q1)}（足す前 {s3(q0)}）"),
         ("3. もうけの大きい晩を1%抜いても、t が4以上", tv(ni(c1)) >= 4, f"t {tv(ni(c1)):.1f}（{len(cut)}晩、もうけの{100 * by[cut].sum() / by.sum():.0f}%を抜く）、安定度{stab(mo(c1)):.2f}"),
         ("4. もうけの大きい20銘柄を抜いても、安定度3.0以上", stab(mo(d1)) >= 3, f"{stab(mo(d1)):.2f}（{L.c.nunique()}銘柄のうち20、もうけの{100 * top[:20].sum() / top.sum():.0f}%を抜く）"),
         ("5. 配当落ちをまたぐ晩を抜いても、安定度3.0以上", stab(mo(e1)) >= 3, f"{stab(mo(e1)):.2f}（銘柄×晩の{100 * (L.配当 > 0).mean():.1f}%、もうけの{100 * L.もうけ[L.配当 > 0].sum() / L.もうけ.sum():.0f}%を抜く。配当そのものは{100 * (L.配当 * L.円).sum() / L.もうけ.sum():.0f}%）"),
         ("6. 一晩に10%より大きく動いた銘柄×晩を抜いても、安定度3.0以上", stab(mo(f1)) >= 3, f"{stab(mo(f1)):.2f}（上 {int((L.成績 > .1).sum())}回 {L.もうけ[L.成績 > .1].sum():+,.0f}円、下 {int((L.成績 < -.1).sum())}回 {L.もうけ[L.成績 < -.1].sum():+,.0f}円）"),
         ("7. 同じ晩の範囲の平均を引いても、安定度2.5以上", stab(mo(g1.reset_index())) >= 2.5, f"{stab(mo(g1.reset_index())):.2f}（t {tv(100 * g1.もうけ / g1.円):.1f}、もうけの{100 * g1.もうけ.sum() / L.もうけ.sum():.0f}%が残る）"),
         ("8. いちばん悪い1晩が2.95万円までの負け", by.min() >= -29_531, f"{by.min():,.0f}円（{W.DAY[worst]} の朝、{100 * by.min() / g1.円[worst]:.1f}%）")]
    pd.DataFrame(V, columns=["疑い", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])
    B = by.sort_values()[:8]
    print("悪い晩の上位", {str(W.DAY[k]): round(v) for k, v in B.items()})
    B.rename(index=lambda k: str(W.DAY[k])).round(0).to_csv(os.path.join(OUT, "worst.csv"))
    print("続けて5晩のいちばん悪い合計", round(run5.min()), "円（", str(W.DAY[run5.idxmin()]), "まで）　日ごとに見た、いちばん深い落ち込み", round((eq.cummax().clip(lower=0) - eq).max()), "円　負けた晩がいちばん長く続いた数", int((by <= 0).astype(int).groupby((by > 0).cumsum()).sum().max()))


if __name__ == "__main__":
    main()
