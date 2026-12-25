#!/usr/bin/env python3
"""高配当株を売るのは「権利日」か「1か月前」か（第152部、2026-12-25）。計画書 research/sell_early.md。

使い方
  python3 -I -W ignore project/tools/ol_lab.py run <kn の npz> <sv の npz> <kw の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import ok_lab as A                                                       # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "sell_early")


def first():
    """U1：2009年9月〜2012年12月に権利日が来る組"""
    out = []
    for m in range(8, 48):
        P, b = J.cand(m, 3, None, (0, 2000))
        if len(P) < 3:
            continue
        s = J.score(m, 3, P, {}, "y")
        j = P[np.argsort(-s, kind="stable")[:3]]
        c, e = J.EV[m - 1], J.EV[m]
        out.append((m, (float(np.mean(J.ret(b, c)[j])) - J.avg(b, c)) / 2, float(np.mean(J.ret(c, e)[j])) - J.avg(c, e), 3))
    return pd.DataFrame(out, columns=["月", "前の2か月", "最後の1か月", "銘柄"])


def second():
    """U2：月末でない日が権利確定日の会社"""
    pay, ex = J.T.D > 0, {e + 1 for e in J.EV.values()}
    mo = W.DAY.astype("datetime64[M]").astype(int) - 39 * 12
    c = pay.sum(1)
    day = {}
    for m in range(-6, mo.max() + 1):
        k = [i for i in np.flatnonzero(mo == m) if i not in ex and c[i] >= 3]
        if k:
            day[m] = max(k, key=lambda i: c[i])                          # その月の、月末でない日でいちばん多かった配当落ちの日
    out = []
    for m, k in day.items():
        e = k - 1
        b = e - 63
        if m < 12 or m - 12 not in day or b < 80 or e >= len(W.DAY):
            continue
        y = day[m - 12]
        P = np.asarray(J.order(b)[:2000], int)
        P = P[pay[y][P] & J.T.CANBUY[b, P]]
        P = P[np.isfinite(J.T.C[max(y - 20, 0):y + 1, P]).sum(0) >= 10]
        if len(P) < 2:
            continue
        s = J.T.D[y, P] / J.T.C[b, P]
        j = P[np.argsort(-s, kind="stable")[:max(2, (len(P) + 1) // 2)]]
        c1 = e - 21
        out.append((m, (float(np.mean(J.ret(b, c1)[j])) - J.avg(b, c1)) / 2, float(np.mean(J.ret(c1, e)[j])) - J.avg(c1, e), len(j)))
    return pd.DataFrame(out, columns=["月", "前の2か月", "最後の1か月", "銘柄"])


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    U = {"U1 2009年9月〜2012年12月": first(), "U2 20日・15日締めの会社": second()}
    U["U1＋U2"] = pd.concat(U.values(), ignore_index=True)
    T = pd.DataFrame({k: dict(組の数=len(v), 銘柄の平均=v.銘柄.mean(), 前の2か月_1か月あたり=100 * v.前の2か月.mean(), 前のt=tval(v.前の2か月), 最後の1か月=100 * v.最後の1か月.mean(), 最後のt=tval(v.最後の1か月), 差のt=tval(v.前の2か月 - v.最後の1か月)) for k, v in U.items()}).T
    T.round(3).to_csv(os.path.join(OUT, "unseen.csv"), index_label="データ")
    print(T.round(2).to_string())
    v = U["U2 20日・15日締めの会社"]
    print("U2 の時期ごと：", {n: (len(g), round(100 * g.前の2か月.mean(), 2), round(100 * g.最後の1か月.mean(), 2)) for n, g in (("2010〜18年", v[v.月 < 120]), ("2019年から", v[v.月 >= 120]))})
    H, dr = np.load(ARG[1]), F.draws()
    d = W.DAY.astype("datetime64[D]")
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    N0, N1 = (np.array([Q.month(r) for r, *_ in Z]), .748), (np.array([Q.month(r - c) for r, c, *_ in Z]), .597)
    noS, rows = dict(s=0, g=.75, t=.75), []
    for nm, (L, q) in {"形 A（権利日に売る）": (3, 0), "形 A2（1か月前に売る）": (3, 1)}.items():
        n = A.SIZE[L - q] * (L - q)
        m2 = Q.month(A.leg(L, q, times=2.0)[0])
        cut = min(float(np.clip(m2[A.OLD[0]:A.OLD[1]].mean() / m2[120:215].mean(), 0, 1)), J.CAP)
        Y = {t: np.tile(Q.month(A.leg(L, q, one=R.PUT / n, times=t)[0]), (HOLD, 1)) for t in (2.0, 4.0)}
        for lab, N, t in (("", N0, 2.0), ("、不利な約定", N1, 4.0)):
            rows.append(dict(形=nm + lab, 割り引き=cut, **Q.total(H, noS, [N, (Y[t], cut)], dr), 二〇一三から一八年=A.past(H, noS, [(N[0], 1.0), (Y[t], .75)])[0]))
        y = Y[2.0][0]
        print(nm, "　この株だけの1年の円", r4(y[120:215].mean() * 12, 0), "　安定度", r4(stab(y[120:215])), "　いちばん悪い月", r4(y[120:215].min(), 0), "　12月", r4(y[215], 0), "　割り引き", r4(cut))
    O = pd.DataFrame(rows).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).to_string())
    a, b, c = (T.loc[k] for k in T.index)
    x, z = O.loc["形 A2（1か月前に売る）"], O.loc["形 A2（1か月前に売る）、不利な約定"]
    s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    f = lambda v: v.前の2か月_1か月あたり > 0 and v.前のt >= 1.5 and v.前の2か月_1か月あたり > v.最後の1か月      # noqa: E731
    g = lambda v: f"前の2か月 {r4(v.前の2か月_1か月あたり)}%（t {r4(v.前のt)}）、最後の1か月 {r4(v.最後の1か月)}%"      # noqa: E731
    G = [("1. U1 で、前の2か月の t が1.5以上、最後の1か月より大きい", f(a), g(a)), ("2. U2 で、同じ", f(b), g(b)), ("3. 合わせた差の t が1.65以上", c.差のt >= 1.65, r4(c.差のt)),
         ("4. 形 A2 が2.43以上・窓3.38以上・2019年から3.65以上", x["割り引き十二月"] >= 2.43 and round(x["一位の窓"], 2) >= 3.38 and round(x["二〇一九年から"], 2) >= 3.65, s3(x)), ("5. 不利な約定でも2.07以上", z["割り引き十二月"] >= 2.07, s3(z))]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in G:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
