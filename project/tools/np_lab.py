#!/usr/bin/env python3
"""夜にいつも上がる銘柄を、毎日売り買いせずに持ち続ける（第134部、2026-12-25）。計画書 research/steady_hold.md。

使い方
  python3 -I -W ignore project/tools/np_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import nc_lab as S9                                                      # noqa: E402
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T                                                       # noqa: E402
A, F, R, W, K, stab, r4, month, HOLD = S9.A, S9.F, S9.R, S9.W, S9.K, S9.stab, S9.r4, S9.month, S9.HOLD
OUT = os.path.join(HERE, "..", "research", "steady_hold")
assert T.W is W                                                          # 部品が同じ表を見ていること


def load():
    S9.load()                                                            # 3000位までの順位と、点数の表
    keep = dict(K.S)
    T.load()                                                             # 配当込みの終値の指数 TR
    K.S.update(keep)


def hold(off, kind="e", group=None, lots=None, rng=None):
    """日ごとの成績（置いたお金に対する割合。lots があれば円）と、入れ替えた割合"""
    g = group or A.BASE
    D = len(W.DAY)
    r, last, swap = np.zeros(D), set(), []
    for k in K.starts(off):
        P = g(k)
        if len(P) < 10:
            last = set()
            continue
        if kind == "all":
            j = P
        elif rng is not None:
            j = rng.choice(P, 10, replace=False)
        else:
            Q = P[W.YEN[k - 1, P] <= lots / 10] if lots else P
            j = Q[np.argsort(-S9.score(k, Q, kind), kind="stable")[:10]]
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
        v = T.TR[np.r_[k, d]][:, j] / T.TR[k, j]
        ok = T.CANBUY[k, j]
        new = np.array([a not in last for a in j])
        tk = np.where(ok & new, W.TICK[k - 1, j], 0)                     # 入れ替えた銘柄だけ、往復で1ティック
        if lots:
            y = np.minimum(np.floor(lots / 10 / W.YEN[k - 1, j]), 99) * np.nan_to_num(R.LAST[k, j]) * ok
            r[d] = (np.diff(v, axis=0) * y).sum(1)
            r[d[0]] -= (tk * y).sum()
        else:
            r[d] = (np.diff(v, axis=0) * ok).mean(1)
            r[d[0]] -= tk.mean()
        swap.append(new.mean())
        last = set(j)
    return r, float(np.mean(swap[1:]))


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    five = lambda Z: pd.DataFrame([K.five(month(z)) for z, _ in Z]).median()   # noqa: E731
    G = {"501〜2000位": A.BASE, "2001〜3000位（未確認）": A.group(A.DEEP), "1〜500位（未確認）": lambda k, *_: A.BASE(k, (0, 500))}
    rows, keep = [], {}
    for g, f in G.items():
        for nm, kind in (("点数 e", "e"), ("点数 a", "a"), ("範囲の全部", "all")):
            Z = keep[g, kind] = [hold(o, kind, f) for o in range(HOLD)]
            rows.append(dict(範囲=g, 選び方=nm, **five(Z), 入れ替えた割合=100 * np.mean([s for _, s in Z])))
    B = pd.DataFrame(rows).set_index(["範囲", "選び方"])
    B.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(B.round(2).to_string())
    rng = np.random.default_rng(134)
    f95 = float(np.quantile([stab(month(hold(int(rng.integers(HOLD)), rng=rng)[0])[120:215]) for _ in range(200)], .95))
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    m = np.mean([z for z, _ in keep["501〜2000位", "e"]], 0)
    cut = float(np.clip(m[old].mean() / m[on].mean(), 0, 1)) if m[on].mean() > 0 else 0.0
    H, dr = np.load(ARG[1]), F.draws()
    Y = np.array([month(hold(o, lots=R.PUT)[0]) for o in range(HOLD)])
    U = pd.DataFrame([dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr)), dict(形="＋持ち続ける日本株（4等分）", **F.home(H, Y, cut, dr=dr))]).set_index("形")
    U.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    sp = np.median(H["s"], 0)[108:]
    print(U.round(2).T.to_string(), "\nでたらめ95%点", r4(f95), "　割り引き", r4(cut, 3), "　S&P500 との月の相関", r4(np.corrcoef(month(m)[120:215], sp)[0, 1]))
    yr = pd.DataFrame({f"{g}・{c}": [100 * np.median([month(z)[12 * k:12 * k + 12].sum() for z, _ in keep[g, c]]) for k in range(1, 18)] for g, c in (("501〜2000位", "e"), ("501〜2000位", "all"))}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%）\n" + yr.round(0).T.to_string())
    p, h = B.iloc[0], U.iloc[1]
    un = [g for g in G if "未確認" in g]
    L = [("1. ★の決まり", p.二〇一九年から >= 1 and min(p.二一から二三年, p.二四から二六年) >= .5 and p.二〇一九年から > f95, "・".join(r4(v) for v in (p.二〇一九年から, p.二一から二三年, p.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 2010〜18年でも0.5以上", p.二〇一〇から一八年 >= .5, r4(p.二〇一〇から一八年)),
         ("3. 見ていない範囲でも、範囲の全部より高い", all(B.loc[(g, "点数 e")].二〇一九年から > B.loc[(g, "範囲の全部")].二〇一九年から for g in un), "、".join(f"{g} {r4(B.loc[(g, '点数 e')].二〇一九年から)}（全部は{r4(B.loc[(g, '範囲の全部')].二〇一九年から)}）" for g in un)),
         ("4. いまの1位に足して1.887以上・窓2.88以上", h.割り引き十二月 >= 1.887 and h.一位の窓 >= 2.88, f"{r4(h.割り引き十二月)}・{r4(h.一位の窓)}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in L:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
