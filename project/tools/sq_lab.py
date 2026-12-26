#!/usr/bin/env python3
"""1日30件の形（夜10銘柄・昼5銘柄、形 N30）を、見ていない2014〜18年と別の学び方で確かめる（第242部、2026-12-26）。計画書 research/thirty.md。

使い方（引数は sj_lab.py と同じ11個。guard はそのうしろに ru_lab.py prep の npz）
  python3 -I -W ignore project/tools/sq_lab.py old   <11個>            線1・2（2014〜18年）
  python3 -I -W ignore project/tools/sq_lab.py lgb   <11個>            線3（LightGBM で学んだ点数、2019年から）
  python3 -I -W ignore project/tools/sq_lab.py guard <11個> <npz>      線4・5（守りとやめる線）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "thirty")
FORM = {"形 N30": (10, 5), "形 N": (10, 10), "形 N5": (5, 5)}
os.makedirs(OUT, exist_ok=True)


def show(rows):
    for r in rows:
        print("○" if r[1] else "×", r[0], "：", r[2])
    f = os.path.join(OUT, "lines.csv")
    old = pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["線", "通ったか", "数字"])
    new = pd.DataFrame(rows, columns=["線", "通ったか", "数字"])
    pd.concat([old[~old.線.isin(new.線)], new]).sort_values("線").to_csv(f, index=False)


def old():
    sys.argv = ["x", "none", *ARG[:11]]
    import rj_lab as J                                                   # noqa: E402
    M, W, L, S, Q, D, V, R = J.M, J.W, J.L, J.S, J.Q, J.D, J.V, J.R
    M.ready()
    z, score = np.load(os.path.join(ARG[3], "tab_main.npz")), np.full(M.N.shape, np.nan)
    I_, J_ = z["i"], z["j"]
    for Y in range(2014, 2019):
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j, lin, tree = I_[q["e"]], J_[q["e"]], q["lin"], q["tree"]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(lin[a:b]) + L.P.pos(tree[a:b])) / 2
    with J.quiet():
        D.load(range(2014, 2019))
    H, LN, m, h, rows = np.load(ARG[1]), next(iter(L.KEY)), slice(60, 120), slice(48, 108), []
    mon = {}                                                             # 月ごとの円（24通りの真ん中）。ランキングのページの年ごとの表に使う
    stab = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                 # noqa: E731
    night = {n: L.yen([a for a in V.lists(LN, score, n, first="2014-01-06")[1] if a[1] < len(M.DAY) and M.DAY[a[1]] < np.datetime64("2019-01-01")], n, J.WIDE(n) * R.PUT) for n in (5, 10)}
    noon = {n: [Q.month(v) for v in D.play(0, n, R.PUT)[:2]] for n in (5, 10)}
    print("確かめ：夜の株の1年の円（5銘柄・10銘柄）", {n: round(12 * v[0][m].mean()) for n, v in night.items()}, " 昼の株", {n: round(12 * 1.25 * v[0][m].mean()) for n, v in noon.items()})
    for nm, (n, d) in FORM.items():
        b, (n0, nt), (x, c) = (4 - J.WIDE(n) - J.DAY) / 3, night[n], noon[d]
        r = dict(形=nm, 夜=n, 昼=d)
        for lab, bad in (("ふつう", 0), ("1ティック不利", 1)):
            y = n0 - bad * nt + J.DAY * (x - bad * c) + np.ravel(S.yields(b, 4. if bad else 2.))
            A = np.array([H["b"][i][h] + H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m] for i in range(24)])
            r[lab], r[lab + "：1年"], r[lab + "：一番悪い月"] = np.median([stab(v) for v in A]), np.median(A.mean(1) * 12), np.median(A.min(1))
            r[lab + "：マイナスの年"] = int((np.median(A, 0).reshape(5, 12).sum(1) < 0).sum())
            if not bad:
                mon[nm] = np.median(A, 0)
        rows.append(r)
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "old.csv"))
    pd.DataFrame(mon, index=pd.period_range("2014-01", "2018-12", freq="M")).round(0).to_csv(os.path.join(OUT, "months.csv"))
    print(T.round(2).to_string())
    a, b, c = (T.loc[k] for k in FORM)
    k, y = "1ティック不利", "1ティック不利：1年"
    show([("1. 2014〜18年、約定が不利な安定度が形 N5 以上・形 N−0.10以上", a[k] >= c[k] and a[k] >= b[k] - .1, f"30件 {a[k]:.2f}、形 N {b[k]:.2f}、形 N5 {c[k]:.2f}"),
          ("2. 2014〜18年、約定が不利な1年の円が、形 N・形 N5 より多い", a[y] > max(b[y], c[y]), f"30件 {a[y] / 1e4:.1f}万円、形 N {b[y] / 1e4:.1f}万円、形 N5 {c[y] / 1e4:.1f}万円")])


def lgb():
    sys.argv = ["x", "none", *ARG[:11]]
    import rj_lab as J                                                   # noqa: E402
    H, H1, dr, LN, _, _ = J.base()
    rows = []
    for lab in ("本番の点数", "LightGBM"):
        if lab == "LightGBM":
            J.D.DIR = os.path.join(ARG[3], "day_lgb")
            with J.quiet():
                J.D.load(range(2019, 2027))
        J.C.daytable()
        s, dd = J.L.ranks("main") if lab == "本番の点数" else J.J.B.lgb(), {m: J.noon(m, H1) for m in (5, 10)}
        for nm, (n, d) in FORM.items():
            rows.append(dict(点数=lab, 形=nm, **J.whole(J.K.lists(LN, s, n, None), n, d, H, dr, dd)))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "lgb.csv"), index=False)
    print(T.set_index(["点数", "形"]).T.to_string())
    a, b, c = (T[(T.点数 == "LightGBM") & (T.形 == k)].iloc[0] for k in FORM)
    show([("3. LightGBM の点数の厳しい計算が形 N5 以上・形 N−0.10以上", a.厳しい >= c.厳しい and a.厳しい >= b.厳しい - .1, f"30件 {a.厳しい:.2f}、形 N {b.厳しい:.2f}、形 N5 {c.厳しい:.2f}")])


def guard():
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, *rest = U.legs()
    import op_lab as G                                                   # noqa: E402
    w = dict(b=1, e=1, m=1.75, d=1, y=1 / 3, g=1 / 3, t=1 / 3)
    T = U.table({"形 N30 夕方版": w, "形 N5 夕方版（確かめ）": U.FORM["形 N5 夕方版"]}, L, *rest)
    T.round(3).to_csv(os.path.join(OUT, "guard.csv"))
    print(T.T.round(2).to_string())
    red, draw = rest[5], []
    for seed in (131, 238, 7):                                           # 第239部と同じくじ
        g = np.random.default_rng(seed)
        draw.append((g.integers(0, 144, 40000), (g.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)))
    cut, off = (sum(q * red(L[k][0], v) for k, q in w.items() for v in [f(L[k])]) for f in (lambda z: z[2] * z[0].mean(1, keepdims=True), lambda z: z[3]))
    top = [G.fall(cut[p[:, None], t]).max(1) for p, t in draw]
    x = np.ceil(1.05 * max(np.quantile(q, .9) for q in top) / 5000 - 1e-9) * 5000
    bad = [G.fall(off[p[:, None], t]) for p, t in draw]
    wrong, see = 100 * max((q >= x - 1e-9).mean() for q in top), 100 * min((b[:, :24].max(1) >= x).mean() for b in bad)
    a = T.loc["形 N30 夕方版"]
    show([("4. 守り：夜も昼も止まる・追い風なし・事故・約定不利", a["2つが止まる：1年"] > 0 and a["追い風なし：1年"] >= 1e5 and a["追い風なし：マイナス"] <= 10 and a.事故 >= 1.887 and a.約定が不利 >= 1.887,
           f"2つが止まる {a['2つが止まる：1年'] / 1e4:+.1f}万円、追い風なし {a['追い風なし：1年'] / 1e4:.1f}万円・マイナス{a['追い風なし：マイナス']:.1f}%、事故 {a.事故:.2f}、約定不利 {a.約定が不利:.2f}"),
          ("5. やめる線：間違ってやめる3年で8%以下・2年で95%以上気づける", wrong <= 8 and see >= 95, f"線 {x / 1e4:.1f}万円、間違ってやめる {wrong:.1f}%、2年で気づける {see:.1f}%")])


if __name__ == "__main__":
    dict(old=old, lgb=lgb, guard=guard)[CMD]()
