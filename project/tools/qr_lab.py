#!/usr/bin/env python3
"""配当の権利が落ちる晩は、配当の出る銘柄を休む（第205部、2026-12-25）。計画書 research/ex_night.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qr_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "ex_night")
sys.argv = ["x", "none", *ARG[:6]]
import ql_lab as L                                                       # noqa: E402
M, W, I, F, R, S, stab = L.M, L.W, L.I, L.F, L.R, L.S, L.stab
LN, PUT, KTH = next(iter(L.KEY)), 1.5 * R.PUT, (1, 6, 11, 16)
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def resting():
    """[権利落ちの日, 銘柄] = 休むか。前の年の同じ月に権利落ちがあった銘柄だけ。
    月末の権利落ちの日は暦で決まるので、ことし配当がなくなった会社も休む。月末でない会社は、権利落ちの日そのもの（会社の締め日で前もって分かる）"""
    D = np.nan_to_num(np.load(ARG[0])["D"]).astype(float) > 0
    mo = M.DAY.astype("datetime64[M]").astype(int)
    had = {}
    for t, c in zip(*np.nonzero(D)):
        had.setdefault((int(mo[t]), int(c)), int(t))
    big = {}                                                             # その月で、いちばん多くの銘柄の権利が落ちた日（月末の締めの日）
    for t in np.flatnonzero(D.sum(1) > 0):
        m = int(mo[t])
        if m not in big or D[t].sum() > D[big[m]].sum():
            big[m] = int(t)
    Z = np.zeros(D.shape, bool)
    for (m, c), t in had.items():
        n = m + 12
        if n in big and t == big[m]:
            Z[big[n], c] = True
        elif (n, c) in had:
            Z[had[n, c], c] = True
    return Z


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, q = np.load(ARG[1]), F.draws(), {k: L.FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    sl, Z = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), resting()
    ONE = PUT / 5
    rows, skip, stay = [], [], []

    def form(nm, k, A):
        a, t = L.yen(A, 5, PUT)
        o, b = I.total(H, q, [(tile(a), .748), (y2, .75)], dr), I.total(H, q, [(tile(a - t), .597), (y4, .75)], dr)
        rows.append(dict(形=nm, 選び直す日=k, 割り引き十二月=o["厳しい"], 一位の窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=b["厳しい"], 夜の株の安定度=stab(a[120:215]), 夜の株の一年=12 * a[120:215].mean(), 一番悪い月=a[120:215].min(), 十二月=a[215]))
    end = np.datetime64("2026-12-01")
    for k in KTH:
        A = L.pick(LN, sl, 20, 20, k, how="順")
        five = [(d, e, p[:5]) for d, e, p in A]
        form("月1回版（権利落ちの晩も持つ）", k, five)
        form("休む", k, [(d, e, p[~Z[e, p]]) for d, e, p in five])
        form("参考：次の順位に替える", k, [(d, e, p[~Z[e, p]][:5]) for d, e, p in A])
        for d, e, p in five:
            if M.DAY[e] < end:
                x, g = Z[e, p], np.nan_to_num(W.N[e, p])
                skip += [(e, v) for v in g[x]]
                stay += list(g[~x])
    A = L.pick(LN, sl, 20, 5, 1)
    form("参考：かんたん版（権利落ちの晩も持つ）", 1, A)
    form("参考：かんたん版で休む", 1, [(d, e, p[~Z[e, p]]) for d, e, p in A])
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    m = T.groupby("形", sort=False).mean(numeric_only=True).drop(columns="選び直す日")
    print(T.round(2).to_string(index=False), "\n\n4通りの平均\n", m.round(3).to_string())
    e, v = map(np.array, zip(*skip))
    by = pd.Series(v).groupby(e).mean()                                  # 同じ晩の銘柄はまとめて1つに数える
    stay = np.array(stay)
    d = v.mean() - stay.mean()
    t = (by.mean() - stay.mean()) / (by.std(ddof=1) / len(by) ** .5)
    print(f"\n休む晩 {len(v)}回（{len(by)}晩）　成績（配当こみ） {100 * v.mean():.3f}%　ほかの晩 {100 * stay.mean():.3f}%　差 {100 * d:.3f}%　晩でまとめた差の t {t:.1f}　銘柄ごとの t {tv(v - stay.mean()):.1f}　1銘柄{ONE:,.0f}円")
    a, b = m.loc["休む"], m.loc["月1回版（権利落ちの晩も持つ）"]
    V = [("1. 休む晩の成績が、ほかの晩より低い（t −1.5以下）", t <= -1.5, f"{100 * v.mean():.3f}%対{100 * stay.mean():.3f}%、t {t:.1f}"),
         ("2. 割り引き＋12月の4通りの平均が下がらない", a.割り引き十二月 >= b.割り引き十二月, f"{b.割り引き十二月:.3f} → {a.割り引き十二月:.3f}"),
         ("3. 夜の株の1年の円が下がらない", a.夜の株の一年 >= b.夜の株の一年, f"{b.夜の株の一年:,.0f}円 → {a.夜の株の一年:,.0f}円")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in V:
        print("○" if x[1] else "×", x[0], "：", x[2])


if __name__ == "__main__":
    main()
