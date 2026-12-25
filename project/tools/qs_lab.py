#!/usr/bin/env python3
"""月1回版を、小さい元手・少ない柱で始められるか（第206部、2026-12-25）。計画書 research/small_start.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qs_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "small_start")
sys.argv = ["x", *ARG[:6]]
import qr_lab as X                                                       # noqa: E402
L, M, I, F, R, S, stab = X.L, X.M, X.I, X.F, X.R, X.S, X.stab
LN, PUT, KTH = X.LN, X.PUT, X.KTH
FORM = {"ア 国内FX＋夜の株": (1, 1, 0, 0, 0), "イ ア＋高配当株": (1, 1, 1, 0, 0), "ウ ア＋金": (1, 1, 0, 1, 0), "エ ア＋高配当株＋金": (1, 1, 1, 1, 0), "オ ぜんぶ（月1回版）": (1, 1, 1, 1, 1),
        "オの2分の1": (.5, .5, .5, .5, .5), "オの3分の1": (1 / 3,) * 5, "オの4分の1": (.25,) * 5, "アの2分の1": (.5, .5, 0, 0, 0), "アの3分の1": (1 / 3, 1 / 3, 0, 0, 0)}


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    sl, Z = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), X.resting()
    G = {k: [(d, e, p[~Z[e, p]]) for d, e, p in L.pick(LN, sl, 20, 5, k, how="順")] for k in KTH}
    rows = []
    for nm, (fx, n, y, g, t) in FORM.items():
        money = 30 * fx + PUT / 1e4 * n + 14.0625 * (y + g + t)
        q = dict(b=fx, e=fx, g=.625 * g, t=.625 * t, s=0)
        y2, y4 = ((tile(S.yields(2.5 / 3 * y, c)), .75) if y else None for c in (2., 4.))
        for k in KTH:
            a, tk = L.yen(G[k], 5, PUT * n)
            on, dead = [(tile(a), .748)], [(tile(a - a[120:215].mean() - tk[120:215].mean()), 1.)]
            o, b, z = (I.total(H, q, v, dr) for v in (on + ([y2] if y else []), [(tile(a - tk), .597)] + ([y4] if y else []), dead + ([y2] if y else [])))
            rows.append(dict(形=nm, 元手=money, 選び直す日=k, 割り引き十二月=o["厳しい"], 一位の窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=b["厳しい"], 割り引いた一年=o["一年"], 悪い5=o["悪い5"], マイナス=o["マイナス"], 月末の落ち込み=o["月末の落ち込み"], 夜が止まった一年=z["一年"], 夜が止まったマイナス=z["マイナス"], 夜の株の一年=12 * a[120:215].mean()))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "all.csv"), index=False)
    m = T.groupby("形", sort=False).mean(numeric_only=True).drop(columns="選び直す日").reset_index()
    m["元手に対する一年"] = m.割り引いた一年 / m.元手 / 100
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    m["見分け"] = ["使ってよい" if r2(v.割り引き十二月) >= 2.43 and r2(v.約定が不利) >= 1.887 and v.夜が止まった一年 > 0 and v.夜が止まったマイナス <= 20 else "量を減らして様子を見る" if r2(v.割り引き十二月) >= 1.887 and r2(v.約定が不利) >= 1.5 and v.夜が止まった一年 > 0 else "使わない" for v in m.itertuples()]
    m.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(m.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
