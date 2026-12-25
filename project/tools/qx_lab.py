#!/usr/bin/env python3
"""夜の不動産投信（形 R・R1・D5R）の守り（第210部、2026-12-25）。計画書 research/form_r_start.md。

使い方（<置き場> は qw_lab.py と同じ7つ。guard は最後に recount_reit.py の npz、late は1時間足の置き場）
  python3 -I -W ignore project/tools/qx_lab.py guard   <qw_lab の7つ> <recount_reit.py の npz>
  python3 -I -W ignore project/tools/qx_lab.py weights <qw_lab の7つ>
  python3 -I -W ignore project/tools/qx_lab.py late    <qw_lab の7つ> <不動産投信の1時間足の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
sys.argv = ["x", *ARG[:7]]
import qw_lab as V                                                       # noqa: E402
import op_lab as G                                                       # noqa: E402
M, I, F, R, S, E, Q, stab = V.M, V.I, V.F, V.R, V.S, V.E, V.Q, V.stab
OUT, RES = os.path.join(HERE, "..", "research", "form_r_start"), os.path.join(HERE, "..", "research")
LATE = slice(120, 215)                                                   # 2019年1月〜2026年11月
row = lambda v: np.tile(v[LATE], (120, 1))                               # noqa: E731
s3 = lambda r: f"{r['厳しい']:.2f}・{r['窓']:.2f}・{r['二〇一九年から']:.2f}"      # noqa: E731
FORM = {"ページの1位（国内だけの形）": dict(b=1, e=1, s=1, g=1, t=1),
        "形 D5": dict(b=1, e=1, g=.625, t=.625, y=2.5 / 3, n=1.5),
        "形 D5R": dict(b=1, e=1, g=.375, t=.375, y=.5, n=1.5, r1=1),
        "形 R": dict(b=1, e=1, g=.5, t=.5, y=2 / 3, r2=1),
        "形 R1": dict(b=1, e=1, g=.75, t=.75, y=1, r1=1)}
JA = {**G.JA, "n": "夜の株", "s": "S&P500", "r1": "夜の不動産投信", "r2": "夜の不動産投信"}


def cut(v):
    a, b = v[19:120].mean(), v[LATE].mean()
    return float(np.clip(a / b, 0, .75)) if b > 0 else 0.


def start(night=True):
    H, dr = np.load(ARG[1]), F.draws()
    M.ready()
    C, A = V.nights()
    if night:
        E.D.load(range(2019, 2027))
        n0, nt = E.D.CC_.nights(["L 半分ずつ"], 5, 1.5 * R.PUT)["L 半分ずつ"]
        return H, dr, C, A, n0, nt
    return H, dr, C, A


def whole(H, dr, nm, n0, v, c, yt=2.):
    """形ぜんぶの厳しい数え方・窓・2019年から。v は不動産投信の月の円（216か月、または組ごと×216）"""
    q, tile = FORM[nm], lambda x: x if np.ndim(x) == 2 else np.tile(x, (S.HOLD, 1))
    p = [(tile(v), c), (tile(S.yields(q["y"], yt)), .75)] + ([(tile(n0), .748)] if "n" in q else [])
    return I.total(H, {k: q.get(k, 0) for k in "besgt"}, p, dr)


def guard():
    os.makedirs(OUT, exist_ok=True)
    H, dr, C, A, n0, nt = start()
    RE = np.load(ARG[7])
    c5 = dict(zip(Q.FIVE, H["cut"]))
    i = np.arange(120) % 24
    P = {n: V.play(A, n) for n in (1, 2)}
    v = {n: P[n][0] - P[n][1] for n in P}
    L = {k: (H[k][i][:, 108:], float(c5[k])) for k in "besgt"}
    y1, y0 = S.yields(1., 2.), S.yields(1., 0.)
    L.update(n=(row(n0 / 1.5), .748), y=(row(y1), .75), r1=(row(v[1]), cut(v[1])), r2=(row(v[2]), cut(v[2])))
    # 1. これから
    print("柱の1年（円）", {k: (round(12 * a.mean()), round(12 * c * a.mean()), round(12 * a[:, E.RECENT].mean())) for k, (a, c) in L.items()}, "＝（2019年から、割り引き、直近23か月）")
    T1 = []
    for nm, q in FORM.items():
        r = dict(形=nm)
        for tag, soon in (("割り引き", False), ("これから", True)):
            a = sum(k * E.shift(*L[x], soon) for x, k in q.items())[dr[0][:, None], dr[1]].sum(1)
            r.update({f"{tag}：1年": np.median(a), f"{tag}：悪い5%": np.quantile(a, .05), f"{tag}：マイナス": 100 * (a < 0).mean()})
        T1.append(r)
    T1 = pd.DataFrame(T1).set_index("形")
    T1.round(2).to_csv(os.path.join(OUT, "coming.csv"))
    print(T1.round(1).to_string())
    lines = []
    for nm, n in (("形 D5R", 1), ("形 R", 2), ("形 R1", 1)):
        key, q, cost = f"r{n}", FORM[nm], P[n][1]
        base = whole(H, dr, nm, n0, v[n], cut(v[n]))
        # 2・3. どれかが止まった時と、やめる線
        U0 = {k: w * L[k][0] for k, w in q.items()}
        mean = {k: a.mean(1, keepdims=True) for k, a in U0.items()}
        dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0., n=-nt[LATE].mean(), y=-q["y"] * (y0 - y1)[LATE].mean(), r1=-cost[LATE].mean(), r2=-cost[LATE].mean())
        good = {k: a - (1 - L[k][1]) * mean[k] for k, a in U0.items()}
        bad = {k: a - mean[k] + dead[k] for k, a in U0.items()}
        rng = np.random.default_rng(131)
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        U = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in U0 for d in (0, 1)}
        su = lambda x: sum(U[k, int(k in x)] for k in U0)                # noqa: E731, B023
        two = {"夜の柱が2つとも効かない": ("n", key)} if "n" in q else {"不動産投信と高配当株が効かない": (key, "y")}
        W = []
        for w, x in (("全部効いている（割り引き）", ()), *((f"{JA[k]}だけ効かない", (k,)) for k in U0), *two.items(), ("国内FX の2つが同時に効かない", ("b", "e")), ("全部効かない", tuple(U0))):
            a = su(x)[:, :12].sum(1)
            W.append(dict(世界=w, 数=len(x), 一年の真ん中=np.median(a), 一年の悪い5パーセント=np.quantile(a, .05), 一年のマイナス=100 * (a < 0).mean()))
        W = pd.DataFrame(W)
        W.round(1).to_csv(os.path.join(OUT, f"worlds_{nm[2:]}.csv"), index=False)
        print(f"\n■ {nm}　{s3(base)}\n" + W.round(1).to_string(index=False))
        T = []
        for w, g, d, st in (("全体", su(()), su(tuple(U0)), 1000), *((JA[k], U[k, 0], U[k, 1], 500) for k in U0 if k in "beny" or k == key)):
            x = G.line(g, st)
            T.append(dict(線=w, 円=x, 間違ってやめる3年=G.hit(g, x, 36), 気づける1年=G.hit(d, x, 12), 気づける2年=G.hit(d, x, 24), 気づける3年=G.hit(d, x, 36)))
        T = pd.DataFrame(T)
        T.round(1).to_csv(os.path.join(OUT, f"stops_{nm[2:]}.csv"), index=False)
        print(T.round(1).to_string(index=False))
        X = sum(U0.values())
        deep, x = G.fall(X).max(1), T.円[0]
        yy = {Y: float(np.median(X[:, 12 * (Y - 2019):12 * (Y - 2018)].sum(1))) for Y in range(2019, 2027)}
        print("年ごとの円（割り引きなし）", {k: round(a, -2) for k, a in yy.items()}, "　いちばん深い月末の落ち込みの真ん中", round(np.median(deep)))
        # 4. 大きな事故：毎年1回、持っている1銘柄が一晩で15%下がる
        e, y, g = [], [], []
        for u, d in A.items():
            k = np.flatnonzero(d["u"] > 0)[:n]
            if len(np.flatnonzero(d["u"] > 0)) > 1:
                e += [u] * len(k)
                y += list(d["y"][k])
                g += list(np.nan_to_num(d["g"][k]))
        e, y, g = map(np.array, (e, y, g))
        mo = (M.DAY.astype("datetime64[M]").astype(int) - (2009 - 1970) * 12)
        X1, rg = np.tile(v[n], (S.HOLD, 1)), np.random.default_rng(210)
        for h in range(S.HOLD):
            for Y in range(2019, 2027):
                c = rg.choice(np.flatnonzero(mo[e] // 12 + 2009 == Y))
                X1[h, mo[e[c]]] += y[c] * (-.15 - g[c])
        hurt = whole(H, dr, nm, n0, X1, cut(v[n]))
        dd = np.bincount(e, y * g, len(M.DAY))
        k = (mo >= 120) & (mo < 215)
        eq, o5 = np.cumsum(dd[k]), np.argsort(dd[k])[:3]
        print("不動産投信の悪い晩", {str(M.DAY[k][c]): round(dd[k][c]) for c in o5}, "日ごとに見た一番深い落ち込み", round((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()), "続けて5晩の一番悪い合計", round(np.convolve(dd[k], np.ones(5), "valid").min()), "一番悪い続けて12か月", round(np.convolve(v[n][19:215], np.ones(12), "valid").min()))
        # 6. 数え直し
        r = RE[f"{n}_円"] - RE[f"{n}_費用"]
        again, gap = whole(H, dr, nm, n0, r, cut(v[n])), r[LATE].mean() / v[n][LATE].mean() - 1
        one, pair, lim, floor = W[W.数 == 1], W[W.数 == 2], 20 if n == 1 and "n" in q else 25, 3.02 if "n" in q else 1.887
        now, page = T1.loc[nm], T1.loc["ページの1位（国内だけの形）"]
        ok1 = (now["これから：1年"] >= 200_000 and now["これから：マイナス"] <= 1 and now["これから：悪い5%"] >= T1.loc["形 D5", "これから：悪い5%"]) if "n" in q else (now["これから：1年"] >= page["これから：1年"] and now["これから：マイナス"] <= page["これから：マイナス"])
        lines += [(nm, "1. これから", bool(ok1), f"真ん中{now['これから：1年']:,.0f}円、悪い5%{now['これから：悪い5%']:+,.0f}円、マイナス{now['これから：マイナス']:.1f}%"),
                  (nm, f"2. どれか1つが止まっても真ん中がプラス・マイナス{lim}%以下、2つでも真ん中がプラス", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= lim and (pair.一年の真ん中 > 0).all()), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん多いマイナス{one.一年のマイナス.max():.1f}%、2つ同時{pair.一年の真ん中.min():,.0f}円"),
                  (nm, "3. 全部止まった時に2年で気づける70%以上・線に触れる組10%以下", bool(T.気づける2年[0] >= 70 and (deep >= x).mean() <= .1), f"線{x:,.0f}円、{T.気づける2年[0]:.0f}%、{100 * (deep >= x).mean():.1f}%"),
                  (nm, f"4. 毎年1回15%下がっても{floor}以上", bool(round(hurt["厳しい"], 3) >= floor), s3(hurt)),
                  (nm, "6. 数え直しの差（1年の円5%以内、割り引き＋12月0.10以内）", bool(abs(gap) <= .05 and abs(again["厳しい"] - base["厳しい"]) <= .10), f"円{100 * gap:+.1f}%、{s3(again)}")]
    pd.DataFrame(lines, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "guard.csv"), index=False)
    print()
    for a in lines:
        print("○" if a[2] else "×", a[0], a[1], "：", a[3])


def weights():
    """5. 点数の重みを4通りに変える"""
    os.makedirs(OUT, exist_ok=True)
    H, dr, C, A, n0, _ = start()
    main = {n: V.play(A, n) for n in (1, 2)}
    c0 = {n: cut(main[n][0] - main[n][1]) for n in main}
    t = pd.read_csv(os.path.join(RES, "night_mix", "weights.csv"))
    easy = np.zeros(17)
    easy[[0, 7]] = 1, -1
    built = V.build()
    V.build = lambda: built                                              # 表は1回だけ作る
    _, N, Y, v60, _, FE = built
    a, b = np.zeros((17, 17)), np.zeros(17)
    for d in range(int(np.searchsorted(M.DAY, np.datetime64("2010-08-01"))), int(np.searchsorted(M.DAY, np.datetime64("2019-01-01"))) - 1):
        e = M.NEXT[d]
        if M.DAY[e] >= np.datetime64("2019-01-01"):
            continue
        P = np.flatnonzero((np.nan_to_num(v60[d - 1]) >= 5e7) & np.isfinite(N[d]) & np.isfinite(N[e]) & (Y[d - 1] > 0))
        if len(P) < 12:
            continue
        T = np.array([V.z(N[d, P])] + [V.z(f[d - 1, P]) for f in FE]).T
        a += T.T @ T
        b += T.T @ V.z(N[e, P])
    own = np.linalg.solve(a + .02 * np.trace(a) / 17 * np.eye(17), b)
    rows = []
    load = V.json.load
    for nm, w in (("いまの重み", None), ("株の前半（2010〜14年）だけ", t.前半 / 100), ("株の後半（2014〜18年）だけ", t.後半 / 100), ("不動産投信だけ（2010〜18年）で学ぶ", own), ("今朝の窓 − 昼の平均20日 だけ", easy)):
        if w is not None:
            V.json.load = lambda f, w=w: dict(w=list(w))
            A = V.nights()[1]
        r = dict(重み=nm)
        for n, forms in ((1, ("形 D5R", "形 R1")), (2, ("形 R",))):
            p, c, _, _ = V.play(A, n)
            x = p - c
            r[f"{n}銘柄：1年"], r[f"{n}銘柄：手堅さ"] = 12 * x[LATE].mean(), stab(x[LATE])
            for f in forms:
                z = whole(H, dr, f, n0, x, min(cut(x), c0[n]))
                r[f], r[f"{f}の厳しい"] = s3(z), z["厳しい"]
        rows.append(r)
    V.json.load = load
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    print(T.round(2).to_string(index=False))
    x = T.iloc[1:]
    for f, lim in (("形 D5R", 3.12), ("形 R", 1.887), ("形 R1", 1.887)):
        print("○" if (x[f"{f}の厳しい"] >= lim).all() else "×", f, f"5. 重みを4通りに変えても{lim}以上：", "・".join(f"{a:.2f}" for a in x[f"{f}の厳しい"]))


def late():
    """7. 約定が数分ずれた時（1時間足、2024年1月〜2026年11月）"""
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    C, A = V.nights()
    at = {int(d.astype(int)): i for i, d in enumerate(M.DAY)}
    T, J = len(M.DAY), len(C)
    B0, S0, BR, SR = (np.full((T, J), np.nan) for _ in range(4))         # 正式な引け・寄り、引けの直前の値段・寄りの直後の値段
    for q, c in enumerate(C):
        f = os.path.join(ARG[7], c + ".npz")
        if not os.path.exists(f):
            continue
        z, h = np.load(os.path.join(ARG[6], c + ".npz")), np.load(f)
        i = np.array([at.get(int(a), -1) for a in z["t"]])
        k = i >= 0
        S0[i[k], q], B0[i[k], q] = z["v"][0][k], z["v"][3][k]
        t = h["t"] + 32400
        d, m = t // 86400, t % 86400 // 60
        new = d >= 20032                                                 # 2024-11-05 から、引けは15時30分
        for a, u, w, o, cl in zip(d, m, new, h["open"], h["close"]):
            j = at.get(int(a), -1)
            if j < 0:
                continue
            if u == 540:
                SR[j, q] = o
            if np.isfinite(cl) and (u == 900 and w or u == 840 and (not w or not np.isfinite(BR[j, q]))):
                BR[j, q] = cl
    lo, hi = np.datetime64("2024-01-01"), np.datetime64("2026-12-01")
    prev = {int(M.NEXT[i]): i for i in range(T - 1)}
    rows = []
    for e, d in A.items():
        if not lo <= M.DAY[e] < hi or (d["u"] > 0).sum() < 2:
            continue
        i = prev[e]
        k = np.flatnonzero(d["u"] > 0)
        for rank, a in enumerate(k):
            p, g = d["P"][a], d["g"][a]
            x, y = BR[i, p] / B0[i, p], SR[e, p] / S0[e, p]
            if np.isfinite(g) and np.isfinite(x) and np.isfinite(y) and .9 < x < 1.1 and .9 < y < 1.1:
                rows.append((e, rank, g, (1 + g) / x - 1, g + (y - 1) * S0[e, p] / B0[i, p], (1 + g + (y - 1) * S0[e, p] / B0[i, p]) / x - 1, d["c"][a] / max(d["y"][a], 1), M.DAY[i] >= np.datetime64("2024-11-05")))
    D = pd.DataFrame(rows, columns=["晩", "順", "正式", "引けの直前で買う", "寄りの直後で売る", "両方", "費用", "新しい時間"])
    out = []
    for nm, k in (("1位の銘柄", D.順 < 1), ("2位まで", D.順 < 2), ("範囲ぜんぶ", D.順 >= 0), ("2位まで、2024年11月5日から", (D.順 < 2) & D.新しい時間)):
        x = D[k].groupby("晩").mean()
        out.append(dict(銘柄=nm, 晩=len(x), **{c: 100 * x[c].mean() for c in ("正式", "引けの直前で買う", "寄りの直後で売る", "両方", "費用")}, 直前の残り=100 * x.引けの直前で買う.mean() / x.正式.mean(), 直後の残り=100 * x.寄りの直後で売る.mean() / x.正式.mean(), 直前のt=V.tv(x.引けの直前で買う), 直後のt=V.tv(x.寄りの直後で売る)))
    O = pd.DataFrame(out)
    O.round(4).to_csv(os.path.join(OUT, "late.csv"), index=False)
    print(O.round(3).to_string(index=False))
    a = O.iloc[1]
    print("○" if a.直前の残り >= 50 and a.直後の残り >= 50 else "×", f"7. 約定が数分ずれても50%以上残る：引けの直前で買うと{a.直前の残り:.0f}%、寄りの直後で売ると{a.直後の残り:.0f}%")


if __name__ == "__main__":
    dict(guard=guard, weights=weights, late=late)[CMD]()
