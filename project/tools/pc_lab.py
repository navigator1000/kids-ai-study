#!/usr/bin/env python3
"""形 B のお金の割り方（第163部、2026-12-25）。計画書 research/night_split.md。

使い方
  python3 -I -W ignore project/tools/pc_lab.py run <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pb_lab as P                                                       # noqa: E402
M, F, R, W, K, Q, A, HOLD, stab, r4, s3 = P.M, P.F, P.R, P.W, P.K, P.Q, P.A, P.HOLD, P.stab, P.r4, P.s3
OUT = os.path.join(HERE, "..", "research", "night_split")
ALL, LEG = 675_000, 225_000
SPLIT = {"S0 4等分": (1, 1, 1, 1), "S1 夜2口＋残り3等分": (2, 2 / 3, 2 / 3, 2 / 3), "S2 夜2口、暗号資産なし": (2, 1, 1, 0), "S3 夜2口、金と暗号資産を半分": (2, 1, .5, .5)}


def nights(key, n, put):
    """1口の円（put）を替えて、点数ごとの月の円と1ティックの円"""
    old = R.PUT
    R.PUT = put
    o, _ = P.play("main", n)
    R.PUT = old
    return {k: (Q.month(o[k][0]), Q.month(o[k][1])) for k in key}


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(P.ARG[1]), F.draws()
    names = {"L": "L 半分ずつ", "M": "M"}
    N = {(n, m): nights(names.values(), n, m * R.PUT) for n, m in ((10, 1), (10, 2), (5, 2))}
    Y = {}
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    rows = []
    for sp, (a, b, g, t) in SPLIT.items():
        for s, col in names.items():
            for n in (10, 5) if a == 2 else (10,):
                m0, tk = N[n, a][col]
                for nt, c, tm in (("", .748, 2.0), ("約定が不利", .597, 4.0), ("夜が効かない", 1.0, 2.0)):
                    v = m0 - tk if nt == "約定が不利" else m0 - m0[120:215].mean() - tk[120:215].mean() if nt == "夜が効かない" else m0
                    if (b, tm) not in Y:
                        Y[b, tm] = tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=tm)[0]))
                    q = Q.total(H, dict(s=0, g=.75 * g, t=.75 * t), [(tile(v), c), (Y[b, tm], .75)], dr)
                    rows.append(dict(割り方=sp, 点数=s, 銘柄=n, 場合=nt or "ふつう", **q))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "splits.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    t = T.set_index(["割り方", "点数", "銘柄", "場合"])
    best = max(list(SPLIT)[1:], key=lambda s: t.loc[(s, "L", 10, "ふつう")]["割り引き十二月"])
    for s, n in (("L", 10), ("M", 10), ("L", 5)):
        q, w, d = (t.loc[(best, s, n, x)] for x in ("ふつう", "約定が不利", "夜が効かない"))
        V = [("1. 2.85以上・窓3.65以上・2019年から4.05以上", q["割り引き十二月"] >= 2.85 and round(q["一位の窓"], 2) >= 3.65 and round(q["二〇一九年から"], 2) >= 4.05, s3(q)),
             ("2. 約定が不利でも2.38以上", w["割り引き十二月"] >= 2.38, s3(w)),
             ("3. 夜の株が効かなくなっても、真ん中がプラス・マイナス20%以下", d["割り引き一年"] > 0 and d["マイナスの見込み"] <= 20, f"{d['割り引き一年']:,.0f}円、マイナス{d['マイナスの見込み']:.0f}%"),
             ("4. 悪い5%が＋7.8万円以上・マイナス0.5%以下", q["悪い5パーセント"] >= 78_000 and q["マイナスの見込み"] <= .5, f"{q['悪い5パーセント']:,.0f}円、マイナス{q['マイナスの見込み']:.2f}%")]
        print(f"\n{best}　点数 {s}・{n}銘柄" + ("（本命）" if (s, n) == ("L", 10) else "（参考）"))
        for v in V:
            print("○" if v[1] else "×", v[0], "：", v[2])
        if (s, n) == ("L", 10):
            pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)


if __name__ == "__main__":
    run()
