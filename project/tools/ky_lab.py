#!/usr/bin/env python3
"""もっと簡単な形（第123部、2026-12-25）。計画書 research/simple_forms.md。

使い方
  python3 -I -W ignore project/tools/ky_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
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
R, W, stab, r4, month, red, FIVE, HOLD = F.R, F.W, F.stab, F.r4, F.month, F.red, F.FIVE, F.HOLD
OUT = os.path.join(HERE, "..", "research", "simple_forms")
CAP, FX, THIRD = 975_000, 300_000, 225_000
FORM = {"いまの1位（国内だけの形）": ("be", "sgt", 0), "いまの1位の候補（＋夜の日本株）": ("be", "sgt", 1), "1 証券口座だけ": ("", "sg", 1), "2 FX なし": ("", "sgt", 1), "3 ドル円だけ足す": ("b", "sg", 1), "4 暗号資産なし": ("be", "sg", 1), "5 ユーロドルなし": ("b", "sgt", 1)}


def total(H, w, n, cut, dr):
    """w：中身ごとの倍率（H の円に掛ける）、n：夜の日本株（20通り×216か月の円）"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    L = {k: v * H[k][i][:, 108:] for k, v in w.items()}
    n = n[j]
    x = sum(L.values()) + n[:, 120:215]
    y = sum(red(v, c5[k]) for k, v in L.items()) + red(n[:, 120:215], cut)
    dd = sum(w[k] * dec[k] for k in w) + n[:, 215]
    full = sum(v * H[k][i] for k, v in w.items())[:, 7:] + n[:, 19:215]
    ii, tt = dr
    a = y[ii[:, None], tt].sum(1)
    yr = np.median([[v[12 * k + 5:12 * k + 17].sum() for k in range(16)] for v in full], 0)      # 2011〜2026年（2026年は11月まで）
    return dict(割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二〇一〇年から=np.median([stab(v) for v in full]),
                割り引いた一年=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの見込み=100 * (a < 0).mean(), 一番深い月末=np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in full]), マイナスの年=int((yr < 0).sum()))


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    Z = [R.series(o) for o in range(HOLD)]
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    cut = {q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}
    rows, G, memo = [], [], {}
    for nm, (fx, spot, night) in FORM.items():
        each = (CAP - (FX if fx else 0)) / (len(spot) + night)
        w = {**{k: 1 for k in fx}, **{k: each / THIRD for k in spot}}
        if night and each not in memo:
            Y = [R.series(o, lots=each) for o in range(HOLD)]
            memo[each] = np.array([month(r) for r, _, _ in Y]), np.array([month(r - t) for r, t, _ in Y])
        n0, n1 = memo[each] if night else (np.zeros((HOLD, 216)),) * 2
        a, b = total(H, w, n0, cut[0], dr), total(H, w, n1, cut[1], dr)
        rows.append(dict(形=nm, 一つに置く円=each, **a, 一ティック不利の厳しい数え方=b["割り引き十二月"], 一ティック不利の窓=b["一位の窓"]))
        if nm[0] in "12345":
            G += [(nm, "1. 厳しい数え方1.787以上", a["割り引き十二月"] >= 1.787, r4(a["割り引き十二月"])), (nm, "2. 窓2.88以上", round(a["一位の窓"], 2) >= 2.88, r4(a["一位の窓"])), (nm, "3. 1ティック不利でも1.5以上", b["割り引き十二月"] >= 1.5, r4(b["割り引き十二月"])),
                  (nm, "4. 悪い5%が＋2.0万円以上・マイナス2.7%以下", a["悪い5パーセント"] >= 19_800 and a["マイナスの見込み"] <= 2.75, f"{a['悪い5パーセント']:,.0f}円・{r4(a['マイナスの見込み'], 1)}%")]
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(2).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


if __name__ == "__main__":
    dict(run=run)[CMD]()
