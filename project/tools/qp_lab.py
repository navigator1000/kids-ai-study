#!/usr/bin/env python3
"""月1回版の注文の回数を減らすと、強さはどこまで残るか（第204部、2026-12-25）。計画書 research/fewer_orders.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qp_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "fewer_orders")
sys.argv = ["x", "none", *ARG[:6]]
import ql_lab as L                                                       # noqa: E402
M, W, I, F, R, S, stab = L.M, L.W, L.I, L.F, L.R, L.S, L.stab
LN, PUT, KTH = next(iter(L.KEY)), 1.5 * R.PUT, (1, 6, 11, 16)


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, q = np.load(ARG[1]), F.draws(), {k: L.FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    sl = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy()
    G = {k: L.pick(LN, sl, 20, 10, k, how="順") for k in KTH}
    gap = lambda d, e: int((M.DAY[e] - M.DAY[d]).astype(int)) >= 3       # noqa: E731
    CASE = {"5銘柄（いまの月1回版）": (5, None, "1日10回", 2), "3銘柄": (3, None, "1日6回", 2), "2銘柄": (2, None, "1日4回", 2), "1銘柄": (1, None, "1日2回", 2),
            "週末の前だけ、5銘柄": (5, "週末", "週に約10回", 1), "週末の前だけ、10銘柄": (10, "週末", "週に約20回", 1), "5銘柄を1日おき（間は休む）": (5, "おき", "1日5回", 2)}
    rows = []
    for nm, (n, how, cnt, hit) in CASE.items():
        for k in KTH:
            A = [(d, e, p[:n]) for c, (d, e, p) in enumerate(G[k]) if how is None or (how == "週末" and gap(d, e)) or (how == "おき" and c % 2 == 0)]
            a, t = L.yen(A, n, PUT)
            o, b = I.total(H, q, [(tile(a), .748), (y2, .75)], dr), I.total(H, q, [(tile(a - t), .597), (y4, .75)], dr)
            e, y, g = (np.concatenate(v) for v in zip(*[(np.full(len(c), u), R.LAST[d, c] * np.minimum(np.floor(PUT / n / W.YEN[d - 1, c]), 99), np.nan_to_num(W.N[u, c])) for d, u, c in A if len(c)]))
            N1, rg = tile(a), np.random.default_rng(181)
            for h in range(S.HOLD):
                for Y in range(2019, 2027):
                    for c in rg.choice(np.flatnonzero(W.M[e] // 12 + 2009 == Y), hit, replace=False):
                        N1[h, W.M[e[c]]] += y[c] * (-.5 - g[c])
            z = I.total(H, q, [(N1, .748), (y2, .75)], dr)
            dd = np.bincount(e, y * g, len(M.DAY))[(W.M >= 120) & (W.M < 215)]
            eq = np.cumsum(dd)
            rows.append(dict(形=nm, 注文=cnt, 選び直す日=k, 割り引き十二月=o["厳しい"], 一位の窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=b["厳しい"], 大きな事故=z["厳しい"], 割り引いた一年=o["一年"], 悪い5=o["悪い5"], 夜の株の一年=12 * a[120:215].mean(), 夜の株の安定度=stab(a[120:215]),
                             一番悪い晩=dd.min(), 一番深い落ち込み=(np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "all.csv"), index=False)
    m = T.groupby(["形", "注文"], sort=False).median(numeric_only=True).drop(columns="選び直す日").reset_index()
    lo = T.groupby("形", sort=False).割り引き十二月.min()
    r2 = m[["割り引き十二月", "約定が不利", "大きな事故"]].round(2)
    m["いちばん低い組"] = m.形.map(lo)
    m["見分け"] = ["使ってよい" if a >= 2.43 and b >= 1.887 and c >= 1.887 else "量を減らして使う" if a >= 1.887 and b >= 1.5 and c >= 1.5 else "使わない" for a, b, c in r2.to_numpy()]
    m.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(m.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
