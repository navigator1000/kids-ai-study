#!/usr/bin/env python3
"""不動産投信1銘柄を、ほかの形にも足す（第211部、2026-12-25）。計画書 research/reit_add.md。

使い方（メモリが足りなくなるので、2回に分ける）
  python3 -I -W ignore project/tools/qy_lab.py home    <qw_lab.py と同じ7つ>                          国内だけの形
  python3 -I -W ignore project/tools/qy_lab.py vantage <qw_lab.py と同じ7つ> <qj_lab.py prep の npz>  Vantage を続ける形
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "reit_add")
sys.argv = ["x", *ARG[:7]]
import qw_lab as V                                                       # noqa: E402
X, L, M, W, I, F, R, S, E, Q = V.X, V.L, V.M, V.W, V.I, V.F, V.R, V.S, V.E, V.Q
PUT, KTH, r2 = 1.5 * R.PUT, (1, 6, 11, 16), lambda v: round(float(v), 2)


def reit(money):
    """不動産投信1銘柄の、費用の後の月の円・1ティック不利の月の円・割り引き2つ・費用"""
    V.ONE = money
    a, c, t, _ = V.play(V.nights()[1], 1)
    cut = lambda v: float(np.clip(v[19:120].mean() / v[120:215].mean(), 0, .75))      # noqa: E731
    return a - c, a - t, cut(a - c), cut(a - t), c


def home():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    tile, y_ = lambda v: np.tile(v, (S.HOLD, 1)), lambda b: S.yields(b, 2.)           # noqa: E731
    r1, _, cr, _, _ = reit(168_750)
    sl, rest = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), X.resting()
    off = lambda A: [(d, e, p[~rest[e, p]]) for d, e, p in A]            # noqa: E731
    month = [L.yen(off(L.pick(X.LN, sl, 20, 5, k, how="順")), 5, PUT)[0] for k in KTH]
    easy = [L.yen(off(L.pick(X.LN, sl, 20, 5, 1)), 5, PUT)[0]]
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
        H1 = E.G.bars(ARG[4])[0]
        n = {k: E.D.CC_.nights(["L 半分ずつ"], k, S.NIGHT[k] * R.PUT)["L 半分ずつ"][0] for k in (5, 10)}
        d = {k: 1.25 * E.G.swap(H1, k)[2] for k in (5, 10)}
        E.Z.ready()
        h = E.Z.cases(E.Z.table(range(2014, 2027)), 2 * R.PUT)["ふつう"]
    w5, w10, rr = 1.25 / 3, 1 / 3, (r1, cr)
    same = lambda g, t=None: dict(b=1, e=1, s=0, g=.75 * g, t=.75 * (g if t is None else t))      # noqa: E731
    N = lambda v: (v, .748)                                              # noqa: E731
    Y = lambda v: (v, .75)                                               # noqa: E731
    PAIR = {"形 N5": [(same(w5), [N(n[5]), Y(d[5]), Y(y_(w5))])], "形 N5R": [(same(.25, 0), [N(n[5]), Y(d[5]), rr])],
            "形 N": [(same(w10), [N(n[10]), Y(d[10]), Y(y_(w10))])], "形 NR": [(same(0), [N(n[10]), Y(d[10]), rr])],
            "月1回版": [(same(2.5 / 3), [N(a), Y(y_(2.5 / 3))]) for a in month], "月1回版R": [(same(.5), [N(a), Y(y_(.5)), rr]) for a in month],
            "かんたん版": [(same(2.5 / 3), [N(a), Y(y_(2.5 / 3))]) for a in easy], "かんたん版R": [(same(.5), [N(a), Y(y_(.5)), rr]) for a in easy],
            "形 T": [(same(1.), [Y(h)])], "形 TR1": [(same(.5), [Y(h), rr])]}
    row = lambda v: np.tile(v[120:215], (120, 1))                        # noqa: E731

    def one(q, parts):
        o = I.total(H, q, [(tile(p), c) for p, c in parts], dr)
        z = sum(w * E.shift(H[k][i][:, 108:], float(c5[k]), True) for k, w in q.items() if w) + sum(E.shift(row(p), c, True) for p, c in parts)
        a = z[dr[0][:, None], dr[1]].sum(1)
        return dict(割り引き十二月=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 割り引いた一年=o["一年"], 悪い5=o["悪い5"], 月末の落ち込み=o["月末の落ち込み"], これからの一年=np.median(a), これからの悪い5=np.quantile(a, .05), これからのマイナス=100 * (a < 0).mean())
    T = {nm: pd.DataFrame([one(*a) for a in box]) for nm, box in PAIR.items()}
    low = {nm: v.割り引き十二月.min() for nm, v in T.items()}
    T = pd.DataFrame({nm: v.mean() for nm, v in T.items()}).T
    T["4通りでいちばん低い"] = pd.Series(low)
    judge(T, "home", (("形 N5", "形 N5R"), ("形 N", "形 NR"), ("月1回版", "月1回版R"), ("かんたん版", "かんたん版R"), ("形 T", "形 TR1")))


def vantage():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    r0, rt, c0, ct, cost = reit(400_000 - 253_125)
    sys.argv = ["x", "none", *ARG[:5], ARG[7]]
    import qj_lab as J                                                   # noqa: E402
    big = lambda v: np.tile(v[120:215], (144, 1))                        # noqa: E731
    with contextlib.redirect_stdout(io.StringIO()):
        base, bad = J.legs()
        base["r"], bad["r"] = (big(r0), r0[215], c0, -cost[120:215].mean()), (big(rt), rt[215], ct)
        J.JA["r"], J.OUT, J.legs = "夜の不動産投信", os.path.join(OUT, "vantage"), lambda: (base, bad)
        v3 = next(k for k in J.FORM if k.startswith("V3"))
        J.FORM = {"形 V3": J.FORM[v3], "形 V3R": dict(a=1, c=1, b=1, e=1, n=1.5, r=1)}
        os.makedirs(J.OUT, exist_ok=True)
        J.run()
    A = pd.read_csv(os.path.join(J.OUT, "forms.csv"))
    T = {}
    for nm in ("形 V3", "形 V3R"):
        a, b = (A[(A.形 == nm) & (A.場合 == s)].iloc[0] for s in ("ふつう", "これから"))
        T[nm] = dict(割り引き十二月=a.厳しい, 窓=a.窓, 二〇一九年から=a.二〇一九年から, 割り引いた一年=a.一年, 悪い5=a.悪い5, 月末の落ち込み=a.月末の落ち込み, これからの一年=b.一年, これからの悪い5=b.悪い5, これからのマイナス=b.マイナス)
    judge(pd.DataFrame(T).T, "vantage", (("形 V3", "形 V3R"),))


def judge(T, nm, pairs):
    T.round(3).to_csv(os.path.join(OUT, f"forms_{nm}.csv"))
    print(T.round(2).to_string())
    lines = []
    for a, b in pairs:
        x, y = T.loc[a], T.loc[b]
        one_, two = y.割り引き十二月 - x.割り引き十二月 >= .10 and r2(y.窓) >= r2(x.窓) and r2(y.二〇一九年から) >= r2(x.二〇一九年から), y.これからの一年 - x.これからの一年 >= -5_000 and y.これからの悪い5 >= x.これからの悪い5
        lines.append((a, b, bool(one_), bool(two), bool(one_ and two), f"{x.割り引き十二月:.2f}・{x.窓:.2f}・{x.二〇一九年から:.2f} → {y.割り引き十二月:.2f}・{y.窓:.2f}・{y.二〇一九年から:.2f}", f"これから {x.これからの一年 / 1e4:.1f}（悪い5% {x.これからの悪い5 / 1e4:+.1f}）→ {y.これからの一年 / 1e4:.1f}（{y.これからの悪い5 / 1e4:+.1f}）万円"))
        print("○" if one_ and two else "×", b, "　1", "○" if one_ else "×", lines[-1][5], "　2", "○" if two else "×", lines[-1][6])
    pd.DataFrame(lines, columns=["元の形", "足した形", "線1", "線2", "足す値打ち", "数字", "これから"]).to_csv(os.path.join(OUT, f"lines_{nm}.csv"), index=False)


if __name__ == "__main__":
    dict(home=home, vantage=vantage)[CMD]()
