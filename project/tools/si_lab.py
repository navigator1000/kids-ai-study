#!/usr/bin/env python3
"""計算できなかった日は、前の日の一覧をそのまま使ってよいか（夕方版、第225部、2026-12-25）。計画書 research/evening_stale.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/si_lab.py run <8つ>
  python3 -I -W ignore project/tools/si_lab.py every <8つ>   （後から足した確かめ：何営業日かに1回だけ計算した時）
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
OUT = os.path.join(HERE, "..", "research", "evening_stale")
sys.argv = ["x", "none", *ARG]
import op_lab as G                                                       # noqa: E402
import sd_lab as V                                                       # noqa: E402
T4, N, Z, M, W, R, E, S, Q, I, L = V.T4, V.N, V.Z, V.M, V.W, V.R, V.E, V.S, V.Q, V.I, V.L
stab, LATE, NOW, DAY, D = V.stab, V.LATE, V.NOW, T4.DAY, V.E.D
AGE, DAGE, Y25 = (0, 1, 2, 3, 5, 10), (0, 1, 2, 5), np.datetime64("2025-01-01")


def nights(score, key, n, age):
    """夕方版の一覧が age 営業日だけ古い時の、買う銘柄（けさ寄らなかった銘柄は休む）。age は数か、行の番号から古さを出す関数"""
    sl, o = pd.DataFrame(score).rolling(V.DAYS[n], min_periods=1).mean().to_numpy(), []
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2019-01-01"))), len(M.DAY)):
        if len(M.pool(i, *M.POOLS[key])) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        C = V.pool0(i, *M.POOLS[key])
        v = sl[i - 1 - (age(i - 1) if callable(age) else age), C]
        if np.isfinite(v).sum() >= n:
            p = C[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:n]]
            o.append((i, int(M.NEXT[i]), p[np.isfinite(M.N[i, p])]))
    return o


def daytable():
    """昼の株の点数（本番の範囲の中の順位）を、日×銘柄の表にする"""
    T, X = D.T, np.full(M.N.shape, np.nan, np.float32)
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == 0)
        if len(k):
            X[T["i"][a], T["j"][k]] = L.P.pos(T["lin"][k]) + L.P.pos(T["tree"][k])
    return X


def older(X, age):
    """D.T の点数を、age 営業日前の点数に入れかえる"""
    T = D.T
    day, v = [int(T["i"][a]) for a in T["st"]], np.full(len(T["i"]), -9., np.float32)
    for q, (a, b) in enumerate(zip(T["st"], T["en"])):
        g = age(day[q]) if callable(age) else age
        if q >= g:
            v[a:b] = np.nan_to_num(X[day[q - g], T["j"][a:b]], nan=-9.)
    T["lin"], T["tree"] = v, v


def form(nm, X, H, H1, dr):
    """いまの D.T の点数と、夜の一覧 X で、形の全部を数える（sg_lab.py の「全部」と同じ数え方）"""
    n, day = V.FORM[nm]
    b, i, c5 = (4 - V.WIDE[n] - (DAY if day else 0)) / 3, np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    tile, tl = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1)))      # noqa: E731
    a, t = L.yen(X, n, V.WIDE[n] * R.PUT)
    N.SIZE[f"n{n}"] = V.WIDE[n]
    x, u = N.night(f"n{n}", X)
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    red = lambda v, m: v - v.mean(1, keepdims=True) + m                  # noqa: E731
    q, y2, y4, y0 = Z.same(b), *(np.ravel(S.yields(b, k)) for k in (2., 4., 0.))
    U = {k: (q[k] * H[k][i][:, 108:], float(c5[k]), {"b": -G.FEE["b"], "e": -G.FEE["e"]}.get(k, 0.)) for k in "begt"}
    U["n"], U["y"] = (tl(a), .748, -t[LATE].mean()), (tl(y2), .75, -(y0 - y2)[LATE].mean())
    p1, p2 = [(tile(a), .748), (tile(y2), .75)], [(tile(a - t), .597), (tile(y4), .75)]
    if day:
        d = T4.legs(n, V.WIDE[n], H1)["d"]
        U["d"] = (tl(d[0]), .75, -d[4][LATE].mean())
        p1.append((tile(d[0]), .75))
        p2.append((tile(d[1]), .75))
    o, z = I.total(H, {"s": 0, **q}, p1, dr), I.total(H, {"s": 0, **q}, p2, dr)
    mean = lambda k: U[k][0].mean(1, keepdims=True)                      # noqa: E731
    soon = lambda k: red(U[k][0], np.minimum(U[k][1] * mean(k), U[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731
    MU = dict(n=skill(x, u, 0 * a, .748), y=b * skill(yp, yu, yc, .75))
    rng = np.random.default_rng(131)
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :4, None] + np.arange(3)).reshape(40000, 12)
    dead = sum(red(U[k][0], U[k][2] if k == "n" else U[k][1] * mean(k))[p[:, None], tt] for k in U).sum(1)
    flat = sum(red(U[k][0], 0 * mean(k)) if k in "bgt" else red(U[k][0], 0 * mean(k) + MU[k]) if k in MU else soon(k) for k in U)[dr[0][:, None], dr[1]].sum(1)
    r = dict(形=nm + " 夕方版", 厳しい=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=z["厳しい"], 一年=o["一年"], 悪い5=o["悪い5"], 夜が止まった1年=np.median(dead), 夜が止まったマイナス=100 * (dead < 0).mean(), 追い風なし=np.median(flat), 追い風なしのマイナス=100 * (flat < 0).mean())
    r["使ってよい"] = bool(r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["夜が止まった1年"] > 0 and r["夜が止まったマイナス"] <= 20 and r["追い風なしのマイナス"] <= 10)
    return r


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, rows, one = L.ranks("main"), [], {}
    for n in (5, 10):
        base = None
        for age in AGE:
            A = nights(score, LN, n, age)
            g = np.array([np.nan_to_num(W.N[e, p]).sum() / n for _, e, p in A])
            a, t = L.yen(A, n, V.WIDE[n] * R.PUT)
            w = [(a - t)[120 + 12 * y:132 + 12 * y][:11 if y == 7 else 12].sum() for y in range(8)]
            base = g.mean() if base is None else base
            one["夜", n, age] = (g.mean() / base, (a - t)[LATE].sum(), A)
            rows.append(dict(柱="夜の株", 銘柄=n, 古さ=age, 一回の平均=100 * g.mean(), 残る割合=100 * g.mean() / base, t=g.mean() / g.std(ddof=1) * len(g) ** .5, 安定度=stab(a[LATE]), 一ティック不利=stab((a - t)[LATE]), 一年の円=12 * a[LATE].mean(), 不利でプラスの年=sum(v > 0 for v in w)))
    X0, keep = daytable(), (D.T["lin"].copy(), D.T["tree"].copy())
    for n in (5, 10):
        base = None
        for age in DAGE:
            if age:
                older(X0, age)
            else:
                D.T["lin"], D.T["tree"] = keep
            g = np.array([np.nan_to_num(pm[np.argsort(-h, kind="stable")[:n]]).mean() for s, j, k, h, gap, am, pm in E.G.days(H1, D.T["g"] == 0, Y25)])
            _, _, x, c = E.G.swap(H1, n)
            x, c = DAY * x, DAY * c
            base = g.mean() if base is None else base
            one["昼", n, age] = (g.mean() / base,)
            rows.append(dict(柱="昼の株（2025年からの12時30分→引け）", 銘柄=n, 古さ=age, 一回の平均=100 * g.mean(), 残る割合=100 * g.mean() / base, t=g.mean() / g.std(ddof=1) * len(g) ** .5, 安定度=stab(x[LATE]), 一ティック不利=stab((x - c)[LATE]), 一年の円=12 * x[LATE].mean(), 不利でプラスの年=np.nan))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "ages.csv"), index=False)
    print(T.round(3).to_string(index=False), flush=True)
    out = []
    for age in (0, 1):
        if age:
            older(X0, age)
        else:
            D.T["lin"], D.T["tree"] = keep
        for nm, (n, _) in V.FORM.items():
            out.append(dict(一覧="いつも1日遅れ" if age else "ふつう", **form(nm, one["夜", n, age][2], H, H1, dr)))
    F = pd.DataFrame(out)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(F.round(2).to_string(index=False))
    f = F[F.一覧 == "いつも1日遅れ"].set_index("形")
    U = [("1. 夜の株は、1日古い一覧で75%以上残る（5・10銘柄）", all(one["夜", n, 1][0] >= .75 for n in (5, 10)), "・".join(f"{100 * one['夜', n, 1][0]:.0f}%" for n in (5, 10))),
         ("2. 夜の株は、1週間古い一覧で50%以上残り、毎晩1ティック不利でも合計がプラス", all(one["夜", n, 5][0] >= .5 and one["夜", n, 5][1] > 0 for n in (5, 10)), "・".join(f"{100 * one['夜', n, 5][0]:.0f}%（不利の合計{one['夜', n, 5][1] / 1e4:.1f}万円）" for n in (5, 10))),
         ("3. 昼の株は、1日古い一覧で50%以上残る（2025年からの12時30分→引け）", all(one["昼", n, 1][0] >= .5 for n in (5, 10)), "・".join(f"{100 * one['昼', n, 1][0]:.0f}%" for n in (5, 10))),
         ("4. いつも1日遅れの一覧でも、形 N5・N・D が「使ってよい」", all(f.loc[k + " 夕方版", "使ってよい"] for k in ("形 N5", "形 N", "形 D")), "、".join(f"{k} {f.loc[k, '厳しい']:.2f}・追い風なし{f.loc[k, '追い風なしのマイナス']:.1f}%" for k in f.index))]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in U:
        print("○" if v[1] else "×", v[0], "：", v[2])


def every():
    """k 営業日に1回だけ計算し、次に計算するまで同じ一覧を使う。始める日をずらした k 通りすべて"""
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, X0, out = L.ranks("main"), daytable(), []
    for k in (2, 3, 5):
        for off in range(k):
            age = lambda e: (e - off) % k                                # noqa: E731, B023
            older(X0, age)
            A = {n: nights(score, LN, n, age) for n in (5, 10)}
            for nm, (n, _) in V.FORM.items():
                out.append(dict(何営業日に1回=k, 始まり=off, **form(nm, A[n], H, H1, dr)))
    F = pd.DataFrame(out)
    F.round(3).to_csv(os.path.join(OUT, "every.csv"), index=False)
    g = F.groupby(["形", "何営業日に1回"])
    print(pd.concat([g[["厳しい", "窓", "二〇一九年から", "約定が不利", "一年", "悪い5", "夜が止まったマイナス", "追い風なし", "追い風なしのマイナス"]].mean().round(2), g.厳しい.min().round(2).rename("厳しいのいちばん低い"), g.使ってよい.sum().rename("使ってよい数")], axis=1).to_string())


if __name__ == "__main__":
    globals()[CMD]()
