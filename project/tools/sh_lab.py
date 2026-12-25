#!/usr/bin/env python3
"""毎日の道具だけでやり直した一覧を、後から数えた計算とくらべる（第224部、2026-12-25）。記録 research/evening_replay.md。

使い方（先に form_e_list.py を、5年ぶんの日足と「さかのぼる日数」を付けて走らせ、一覧の csv を作る。後ろの8つは rd_lab.py と同じ）
  python3 -I -W ignore project/tools/sh_lab.py run <一覧の csv> <始まりの日 YYYY-MM-DD> <8つ>
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, LIST, FROM, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "evening_replay")
sys.argv = ["x", "none", *ARG]
import sd_lab as V                                                       # noqa: E402
M, L, E, T4, W, R = V.M, V.L, V.E, V.T4, V.W, V.R


def run():
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    code, LN, sc = np.array([str(c) for c in np.load(ARG[0])["code"]]), next(iter(L.KEY)), L.ranks("main")
    T, rows, mon = pd.read_csv(LIST, dtype={"銘柄": str}), [], []
    name = lambda d: str(M.DAY[d])[:10]                                  # noqa: E731

    def put(leg, n, v):
        a, b, same, tot = (np.array(x) for x in zip(*v))
        rows.append(dict(柱=leg, 銘柄=n, 日数=len(a), 同じ銘柄=100 * same.sum() / tot.sum(), 後から数えた円=a.sum(), 道具の円=b.sum(), 日ごとの相関=np.corrcoef(a, b)[0, 1], いちばん大きい違い=np.abs(a - b).max(), プラスの日=100 * (b > 0).mean()))
    for n, f in ((5, "N5・D5"), (10, "N・D")):
        g, v = T[(T.種類 == "夜の株") & (T.形 == f)].groupby("買う日"), []
        for d, e, p in V.lists(LN, sc, n)[1]:
            if name(d) < FROM or name(d) not in g.groups:
                continue
            w, c = g.get_group(name(d)), {code[j] for j in p}
            y = (np.nan_to_num(W.N[e, p]) * np.nan_to_num(R.LAST[d, p]) * np.minimum(np.floor(V.WIDE[n] * R.PUT / n / W.YEN[d - 1, p]), 99)).sum()
            v.append((y, w.円.sum(), len(set(w.銘柄) & c), len(c)))
            mon.append((n, name(d)[:7], *v[-1][:2]))
        put("夜の株", n, v)
    for n, f in ((5, "N5"), (10, "N")):
        g, v, D = T[(T.種類 == "昼の株") & (T.形 == f)].groupby("買う日"), [], {}
        for r in E.D.play(0, n, T4.DAY * R.PUT)[4]:
            D.setdefault(int(r[0]), []).append((code[int(r[2])], r[3] * r[4] * np.nan_to_num(r[5])))
        for s, x in D.items():
            if name(s) < FROM or name(s) not in g.groups:
                continue
            w = g.get_group(name(s))
            v.append((sum(y for _, y in x), w.円.sum(), len(set(w.銘柄) & {c for c, _ in x}), len(x)))
        put("昼の株（寄り→引けで数えた）", n, v)
    O = pd.DataFrame(rows)
    O.round(3).to_csv(os.path.join(OUT, "compare.csv"), index=False)
    print(O.round(2).to_string(index=False))
    m = pd.DataFrame(mon, columns=["銘柄", "月", "後から", "道具"]).groupby(["銘柄", "月"]).sum().round(0)
    m.to_csv(os.path.join(OUT, "months.csv"))
    print(m.unstack(0).to_string())


if __name__ == "__main__":
    globals()[CMD]()
