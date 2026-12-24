#!/usr/bin/env python3
"""夜だけの日本株は、銘柄を選び直す間隔を延ばせるか（第126部、2026-12-25）。計画書 research/night_refresh.md。

使い方
  python3 -I -W ignore project/tools/lb_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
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
R, W, K, stab, r4, month = F.R, F.W, F.K, F.stab, F.r4, F.month
OUT = os.path.join(HERE, "..", "research", "night_refresh")


def leg(n, gap):
    """n 銘柄、gap 営業日ごと。始まりの日を等間隔にずらした20通り"""
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    R.HOLD = K.HOLD = gap                                                # 部品の側の間隔を替える
    offs = [o * gap // 20 for o in range(20)]
    Z = [R.series(o, n=n) for o in offs]
    Y = [R.series(o, n=n, lots=R.PUT) for o in offs]
    R.HOLD = K.HOLD = 20
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    return dict(f0=f(0), f1=f(1), 一晩=100 * m[on].mean(), cut={q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}, yen={q: np.array([month(r - q * t) for r, t, _ in Y]) for q in (0, 1)})


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    H, dr = np.load(ARG[1]), F.draws()
    rows, G, base = [], [], {}
    for n in (10, 5):
        for gap in (20, 60, 120):
            q = leg(n, gap)
            a, b = F.home(H, q["yen"][0], q["cut"][0], dr=dr), F.home(H, q["yen"][1], q["cut"][1], dr=dr)
            rows.append(dict(銘柄の数=n, 間隔=gap, 一晩の平均=q["一晩"], この形だけ_窓=q["f0"].一位の窓, この形だけ_二〇一九年から=q["f0"].二〇一九年から, この形だけ_一ティック不利=q["f1"].二〇一九年から, **a, 一ティック不利の厳しい数え方=b["割り引き十二月"]))
            if gap == 20:
                base[n] = a["割り引き十二月"]
                continue
            nm = f"{n}銘柄・{gap}日ごと"
            G += [(nm, "1. 1.887以上・窓2.88以上・2019年から3.02以上", a["割り引き十二月"] >= 1.887 and a["一位の窓"] >= 2.88 and a["二〇一九年から"] >= 3.02, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}・{r4(a['二〇一九年から'])}"),
                  (nm, "2. 1ティック不利でも1.787以上", b["割り引き十二月"] >= 1.787, r4(b["割り引き十二月"], 3)),
                  (nm, "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", a["悪い5パーセント"] >= 19_800 and a["マイナスの見込み"] <= 2.75, f"{a['悪い5パーセント']:,.0f}円・{r4(a['マイナスの見込み'], 1)}%"),
                  (nm, "4. 20日ごとより0.15より下がらない", a["割り引き十二月"] >= base[n] - .15, f"{r4(a['割り引き十二月'])}（20日ごとは{r4(base[n])}）")]
    T = pd.DataFrame(rows).set_index(["銘柄の数", "間隔"])
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(2).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


if __name__ == "__main__":
    dict(run=run)[CMD]()
