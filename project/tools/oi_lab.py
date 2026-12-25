#!/usr/bin/env python3
"""投信（ETF）を、週末だけ夜に持つ（第149部、2026-12-25）。計画書 research/fund_weekend.md。

使い方
  python3 -I -W ignore project/tools/oi_lab.py run <kn の npz> <sv の npz> <kw の npz> <銘柄ごとの npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import nf_lab as N                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = N.F, N.R, N.W, N.K, N.stab, N.r4, N.month, N.HOLD
OUT = os.path.join(HERE, "..", "research", "fund_weekend")


def tval(x):
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5)


def run():
    os.makedirs(OUT, exist_ok=True)
    N.load()
    d = W.DAY.astype("datetime64[D]")
    m = np.r_[1, (d[1:] - d[:-1]).astype(int)] >= 3
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    H, dr = np.load(ARG[1]), F.draws()
    j = int(np.flatnonzero(N.CODE == "1330")[0])
    one = np.nan_to_num(N.Z[:, j]), np.isfinite(N.Z[:, j]).astype(float)
    form = {"E1 3つの投信": [N.series(o) for o in range(HOLD)], "E2 日経平均の投信だけ": [one] * HOLD}
    O, A, G, res = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))], [], [], {}
    rng = np.random.default_rng(149)
    fake = float(np.quantile([stab(month(N.series(int(rng.integers(HOLD)), rng=rng)[0] * m)[120:215]) for _ in range(300)], .95))
    for nm, Q in form.items():
        base = np.mean([r for r, _ in Q], 0)
        for q, w in (("2010〜18年", old), ("2019年から", on)):
            A.append(dict(形=nm, 期間=q, 週末の晩の平均=100 * base[w & m].mean(), t=tval(base[w & m]), ほかの晩の平均=100 * base[w & ~m].mean(), ほかのt=tval(base[w & ~m])))
        for h in (0, N.HARD):
            Y = [(r - h * a) * m for r, a in Q]
            u = np.mean(Y, 0)
            cut = float(np.clip(u[old].mean() / u[on].mean(), 0, 1)) if u[on].mean() > 0 else 0.0
            p = pd.DataFrame([K.five(month(z)) for z in Y]).median()
            res[nm[:2], h] = F.home(H, np.array([month(z) for z in Y]) * R.PUT, cut, dr=dr), p
            O.append(dict(形=nm + ("" if h == 0 else "、1晩0.05%の不利"), 割り引き=cut, **res[nm[:2], h][0], 夜だけの窓=p.一位の窓, 夜だけの二〇一九年から=p.二〇一九年から, 夜だけの二〇一〇から一八年=p.二〇一〇から一八年))
        (a, p), (b, _) = res[nm[:2], 0], res[nm[:2], N.HARD]
        G += [(nm[:2], "1. 1.887以上・窓2.88以上・2019年から3.02以上", a["割り引き十二月"] >= 1.887 and a["一位の窓"] >= 2.88 and a["二〇一九年から"] >= 3.02, "・".join(r4(a[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))),
              (nm[:2], "2. 1晩0.05%の不利でも1.787以上", b["割り引き十二月"] >= 1.787, r4(b["割り引き十二月"])),
              (nm[:2], "3. それだけの安定度が、両方の期間で0.7以上", min(p.二〇一九年から, p.二〇一〇から一八年) >= .7, f"{r4(p.二〇一九年から)}・{r4(p.二〇一〇から一八年)}")]
        if nm[:2] == "E1":
            G.append(("E1", "4. でたらめの95%点より高い", p.二〇一九年から > fake, f"{r4(p.二〇一九年から)}（でたらめ {r4(fake)}）"))
    A, O = pd.DataFrame(A), pd.DataFrame(O).set_index("形")
    A.round(4).to_csv(os.path.join(OUT, "nights.csv"), index=False)
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(A.round(3).to_string(index=False))
    print(O.round(2).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


if __name__ == "__main__":
    dict(run=run)[CMD]()
