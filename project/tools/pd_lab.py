#!/usr/bin/env python3
"""守りの線を通る範囲で、夜の株をどこまで厚くできるか（第164部、2026-12-25）。計画書 research/night_size.md。

使い方
  python3 -I -W ignore project/tools/pd_lab.py run <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pc_lab as C                                                       # noqa: E402
M, F, R, K, Q, A, HOLD, r4, s3 = C.M, C.F, C.R, C.K, C.Q, C.A, C.HOLD, C.r4, C.s3
OUT = os.path.join(HERE, "..", "research", "night_size")
SIZES = (1.0, 1.25, 1.5, 1.75, 2.0)
COL = "L 半分ずつ"


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(C.P.ARG[1]), F.draws()
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    rows, cost = [], {}
    for a in SIZES:
        b = (4 - a) / 3                                                  # 残り3つの口（1口＝16万8,750円）
        y2, y4, y0 = (Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=t)[0]) for t in (2.0, 4.0, 0.0))
        for n in (10, 5):
            m0, tk = C.nights([COL], n, a * R.PUT)[COL]
            mu, tc, yb = m0[120:215].mean(), tk[120:215].mean(), y2 - y2[120:215].mean() - (y0 - y2)[120:215].mean()
            W = dict(ふつう=(m0, .748, y2, .75), 約定が不利=(m0 - tk, .597, y4, .75), 夜が効かない=(m0 - mu - tc, 1.0, y2, .75), 夜のもうけが半分=(m0 - .5 * mu, 1.0, y2, .75), 日本株の2つが効かない=(m0 - mu - tc, 1.0, yb, 1.0))
            for k, (v, c, y, cy) in W.items():
                rows.append(dict(夜の口=a, 銘柄=n, 場合=k, **Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (tile(y), cy)], dr)))
            cost[a, n] = 12 * tc
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "sizes.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    t = T.set_index(["夜の口", "銘柄", "場合"])
    out = []
    for n, nm in ((10, "形 D"), (5, "形 D5")):
        ok = [a for a in SIZES[1:4] if t.loc[(a, n, "夜が効かない")]["マイナスの見込み"] <= 20 and t.loc[(a, n, "夜が効かない")]["割り引き一年"] > 0]
        if not ok:
            print(nm, "守りの線を通る厚さがない")
            continue
        a = max(ok)
        q, w, d, h, j = (t.loc[(a, n, k)] for k in ("ふつう", "約定が不利", "夜が効かない", "夜のもうけが半分", "日本株の2つが効かない"))
        V = [("1. 2.85以上・窓3.65以上・2019年から4.05以上", q["割り引き十二月"] >= 2.85 and round(q["一位の窓"], 2) >= 3.65 and round(q["二〇一九年から"], 2) >= 4.05, s3(q)),
             ("2. 約定が不利でも2.38以上", w["割り引き十二月"] >= 2.38, s3(w)),
             ("3. 悪い5%が＋7.8万円以上・マイナス0.5%以下", q["悪い5パーセント"] >= 78_000 and q["マイナスの見込み"] <= .5, f"{q['悪い5パーセント']:,.0f}円、マイナス{q['マイナスの見込み']:.2f}%"),
             ("4. 夜の株のもうけが半分でも1.887以上", h["割り引き十二月"] >= 1.887, s3(h)),
             ("5. 日本株の2つが同時に効かなくなっても、真ん中がプラス", j["割り引き一年"] > 0, f"{j['割り引き一年']:,.0f}円、マイナス{j['マイナスの見込み']:.0f}%")]
        print(f"\n{nm}：夜の株{a}口（{a * R.PUT:,.0f}円、1銘柄{a * R.PUT / n:,.0f}円）、残り{(4 - a) / 3 * R.PUT:,.0f}円ずつ。夜が効かない時のマイナスの年 {d['マイナスの見込み']:.1f}%、真ん中{d['割り引き一年']:,.0f}円")
        for v in V:
            print("○" if v[1] else "×", v[0], "：", v[2])
            out.append(dict(形=nm, 夜の口=a, 線=v[0], 通ったか=v[1], 数字=v[2]))
    pd.DataFrame(out).to_csv(os.path.join(OUT, "lines.csv"), index=False)


if __name__ == "__main__":
    run()
