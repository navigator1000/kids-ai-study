#!/usr/bin/env python3
"""触れない時刻がある人のための月1回版（第207部、2026-12-25）。計画書 research/less_touch.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qt_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "less_touch")
sys.argv = ["x", *ARG[:6]]
import qr_lab as X                                                       # noqa: E402
L, M, W, I, F, R, S = X.L, X.M, X.W, X.I, X.F, X.R, X.S
LN, PUT, KTH = X.LN, X.PUT, X.KTH
E3 = 2.5 / 3                                                             # 高配当株・金・暗号資産の口（1口＝16万8,750円）
# 名前: (ドル円, ユーロドル, 夜の株の口, 12時30分で買うか, 高配当株, 金, 暗号資産, 国内FX の万円, 夜の株の現金の倍率)
FORM = {"0 月1回版": (1, 1, 1.5, 0, E3, E3, E3, 30, 1),
        "1 ドル円なし": (0, 1, 1.5, 0, E3, E3, E3, 13, 1),
        "2 ユーロドルなし": (1, 0, 1.5, 0, E3, E3, E3, 30, 1),
        "3 国内FX なし": (0, 0, 1.5, 0, E3, E3, E3, 0, 1),
        "4 暗号資産なし": (1, 1, 1.5, 0, 1.25, 1.25, 0, 30, 1),
        "5 ユーロドルと暗号資産なし": (1, 0, 1.5, 0, 1.25, 1.25, 0, 30, 1),
        "6 ドル円と暗号資産なし": (0, 1, 1.5, 0, 1.25, 1.25, 0, 13, 1),
        "7 証券口座だけ": (0, 0, 1.5, 0, 1.25, 1.25, 0, 0, 1),
        "8 12時30分で買う": (1, 1, 1.5, 1, E3, E3, E3, 30, 1),
        "9 朝7時の10分だけ": (1, 1, 1., 1, 2 / 3, 2 / 3, 2 / 3, 30, 2),
        "10 朝7時の10分だけ、国内FX なし": (0, 0, 1., 1, 2 / 3, 2 / 3, 2 / 3, 0, 2)}


def noon(A):
    """12時30分で買った時の、1晩の平均の比と、ぶれの比（第202部と同じ測り方、2024〜26年）"""
    C, nn, z = np.load(ARG[0])["C"], np.load(ARG[5])["n"], []
    for d, e, p in A:
        if not (np.datetime64("2024-01-01") <= M.DAY[e] < np.datetime64("2026-12-01")) or not len(p):
            continue
        g, u = W.N[e, p], C[d, p] / nn[d, p]
        ok = np.isfinite(g) & (np.abs(u - 1) < .3)
        y = R.LAST[d, p] * np.minimum(np.floor(PUT / 5 / W.YEN[d - 1, p]), 99)
        z += [(e, y[r], g[r], (1 + g[r]) * u[r] - 1) for r in np.flatnonzero(ok)]
    T = pd.DataFrame(z, columns=["日", "円", "引け", "昼"])
    day = lambda c: (T[c] * T.円).groupby(T.日).sum() / T.円.groupby(T.日).sum()      # noqa: E731
    return (T.昼 * T.円).sum() / (T.引け * T.円).sum(), day("昼").std() / day("引け").std()


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    sl, Z = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), X.resting()
    G = {k: [(d, e, p[~Z[e, p]]) for d, e, p in L.pick(LN, sl, 20, 5, k, how="順")] for k in KTH}
    U = {k: noon(v) for k, v in G.items()}
    print("12時30分で買った時の、1晩の平均の比・ぶれの比", {k: (round(a, 2), round(b, 2)) for k, (a, b) in U.items()})
    rows = []
    for nm, (b_, e_, n, at, y, g, t, fx, cash) in FORM.items():
        q = dict(b=b_, e=e_, g=.75 * g, t=.75 * t, s=0)
        y2, y4 = ((tile(S.yields(y, c)), .75) for c in (2., 4.))
        for k in KTH:
            a, tk = L.yen(G[k], 5, R.PUT * n)
            mu = a[120:215].mean()
            if at:
                a = U[k][0] * mu + U[k][1] * (a - mu)
            on, dead = [(tile(a), .748)], [(tile(a - a[120:215].mean() - tk[120:215].mean()), 1.)]
            o, b, z = (I.total(H, q, v, dr) for v in (on + [y2], [(tile(a - tk), .597), y4], dead + [y2]))
            rows.append(dict(形=nm, 元手=fx + 16.875 * (n * cash + y + g + t), 選び直す日=k, 割り引き十二月=o["厳しい"], 一位の窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=b["厳しい"], 割り引いた一年=o["一年"], 悪い5=o["悪い5"], マイナス=o["マイナス"], 月末の落ち込み=o["月末の落ち込み"], 夜が止まった一年=z["一年"], 夜が止まったマイナス=z["マイナス"]))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "all.csv"), index=False)
    m = T.groupby("形", sort=False).mean(numeric_only=True).drop(columns="選び直す日").reset_index()
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    m["見分け"] = ["使ってよい" if r2(v.割り引き十二月) >= 2.43 and r2(v.約定が不利) >= 1.887 and v.夜が止まった一年 > 0 and v.夜が止まったマイナス <= 20 else "量を減らして様子を見る" if r2(v.割り引き十二月) >= 1.887 and r2(v.約定が不利) >= 1.5 and v.夜が止まった一年 > 0 else "使わない" for v in m.itertuples()]
    m.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(m.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
