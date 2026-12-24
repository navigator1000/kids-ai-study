#!/usr/bin/env python3
"""現物67.5万円の割り方（第122部、2026-12-25）。計画書 research/spot_split.md。

使い方
  python3 -I -W ignore project/tools/kx_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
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
OUT = os.path.join(HERE, "..", "research", "spot_split")
SPOT, THIRD = 675_000, 225_000                                           # H の s・g・t は、22.5万円ずつ置いた時の円


def total(H, w, n, cut):
    """w：S&P500・金・トレンドに置く円、n：夜の日本株（20通り×216か月の円）、cut：その割り引き"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    ww = dict(b=1, e=1, **{k: v / THIRD for k, v in w.items()})
    L = {k: v * H[k][i][:, 108:] for k, v in ww.items()}
    n = n[j]
    x = sum(L.values()) + n[:, 120:215]
    y = sum(red(v, c5[k]) for k, v in L.items()) + red(n[:, 120:215], cut)
    dd = sum(ww[k] * dec[k] for k in ww) + n[:, 215]
    full = sum(v * H[k][i] for k, v in ww.items())[:, 7:] + n[:, 19:215]
    return dict(割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二〇一〇年から=np.median([stab(v) for v in full]),
                一年の円=12 * np.median(x.mean(1)), 割り引いた一年の円=12 * np.median(y.mean(1)), 一番深い月末=np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in full]))


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    H = np.load(ARG[1])
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    Z = [R.series(o) for o in range(HOLD)]
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    cut = {q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}
    # C：2015年1月〜2018年12月の月の揺れ（1円あたり）
    sd = {k: float(np.median(H[k][:, 60:108].std(1, ddof=1))) / THIRD for k in "sgt"}
    sd["n"] = float(np.median([month(r)[72:120].std(ddof=1) for r, _, _ in Z]))
    inv = {k: 1 / v for k, v in sd.items()}
    C = {k: SPOT * v / sum(inv.values()) for k, v in inv.items()}
    print("月の揺れ（%、2015〜2018年）", {k: r4(100 * v) for k, v in sd.items()}, "　C の割り方（円）", {k: round(v, -2) for k, v in C.items()})
    form = {"A 4等分": dict.fromkeys("sgtn", SPOT / 4), "B S&P500 を抜いて3等分": dict(s=0, g=THIRD, t=THIRD, n=THIRD), "C 揺れで割る": C, "D 夜の日本株を2口": dict(s=SPOT / 5, g=SPOT / 5, t=SPOT / 5, n=2 * SPOT / 5)}
    rows, G = [], []
    for nm, w in form.items():
        Y = [R.series(o, lots=w["n"]) for o in range(HOLD)]
        n0, n1 = np.array([month(r) for r, _, _ in Y]), np.array([month(r - t) for r, t, _ in Y])
        spot = {k: w[k] for k in "sgt"}
        a, b = total(H, spot, n0, cut[0]), total(H, spot, n1, cut[1])
        dead = n0 - n0[:, 19:216].mean(1, keepdims=True)
        c = total(H, spot, dead, 1.0)
        rows.append(dict(形=nm, **{k: round(v) for k, v in w.items()}, **a, 一ティック不利の厳しい数え方=b["割り引き十二月"], 夜が効かない時の厳しい数え方=c["割り引き十二月"], 夜が効かない時の一年=c["割り引いた一年の円"]))
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(2).T.to_string())
    A = T.iloc[0]
    for nm, q in T.iloc[1:].iterrows():
        G += [(nm, "1. 厳しい数え方が2.32以上", q.割り引き十二月 >= 2.32, r4(q.割り引き十二月)), (nm, "2. 窓3.38以上・2019年から3.48以上", round(q.一位の窓, 2) >= 3.38 and round(q.二〇一九年から, 2) >= 3.48, f"{r4(q.一位の窓)}・{r4(q.二〇一九年から)}"),
              (nm, "3. 1ティック不利でも A を下回らない", q.一ティック不利の厳しい数え方 >= A.一ティック不利の厳しい数え方, f"{r4(q.一ティック不利の厳しい数え方)}（A は{r4(A.一ティック不利の厳しい数え方)}）"),
              (nm, "4. 夜の形が効かなくなっても、A より0.10より下がらない", q.夜が効かない時の厳しい数え方 >= A.夜が効かない時の厳しい数え方 - .10, f"{r4(q.夜が効かない時の厳しい数え方)}（A は{r4(A.夜が効かない時の厳しい数え方)}）")]
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


if __name__ == "__main__":
    dict(run=run)[CMD]()
