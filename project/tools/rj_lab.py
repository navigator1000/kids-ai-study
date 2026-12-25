#!/usr/bin/env python3
"""注文の数と強さの地図：夕方版・週末版の、夜の株と昼の株の銘柄の数（第229部、2026-12-25）。計画書 research/order_map.md。

使い方（引数は sj_lab.py と同じ11個。check の <夜>・<昼> は、地図で選んだ銘柄の数）
  python3 -I -W ignore project/tools/rj_lab.py run <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
  python3 -I -W ignore project/tools/rj_lab.py check <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場> <夜> <昼>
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
OUT = os.path.join(HERE, "..", "research", "order_map")
sys.argv = ["x", "none", *ARG[:11]]
import ri_lab as K                                                       # noqa: E402
J = K.J
V, C, X_, Z, M, W, R, E, S, Q, I, L, D, N = J.V, J.C, J.X_, J.Z, J.M, J.W, J.R, J.E, J.S, J.Q, J.I, J.L, J.D, J.V.N
LATE, NOW, DAY, G = J.LATE, J.NOW, J.DAY, J.B.G
WIDE = lambda n: 1.5 if n <= 5 else 1.75                                 # noqa: E731
for q in (2, 3, 4, 7):
    V.DAYS[q] = 2 if q <= 5 else 3
quiet = lambda: contextlib.redirect_stdout(io.StringIO())                # noqa: E731


def noon(m, H1):
    """昼の株 m 銘柄の、月の円と1ティックの円（re_lab.legs の昼の株と同じ数え方）"""
    S.NIGHT.setdefault(m, DAY)
    with quiet():
        _, _, x, c = E.G.swap(H1, m)
    return DAY * x, DAY * c


def pair(n, A):
    """夜の株の円と、同じ円を範囲ぜんぶに置いた時の円（rd_lab.night を、銘柄の数を選べるようにしたもの）"""
    a, u, put = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), WIDE(n) * R.PUT
    LN = next(iter(L.KEY))
    for d, e, p in A:
        if len(p):
            y = R.LAST[d, p] * np.minimum(np.floor(put / n / W.YEN[d - 1, p]), 99)
            g = np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[LN])]).mean()
            a[e], u[e] = (np.nan_to_num(W.N[e, p]) * y).sum(), g * y.sum()
    return Q.month(a), Q.month(u)


def whole(X, n, m, H, dr, dd):
    """夜 n 銘柄・昼 m 銘柄の形を全部数える（si_lab.form と同じ数え方に、事故の試験を足したもの）"""
    b = (4 - WIDE(n) - (DAY if m else 0)) / 3
    i, c5 = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    tile, tl = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1)))      # noqa: E731
    a, t = L.yen(X, n, WIDE(n) * R.PUT)
    x, u = pair(n, X)
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    red = lambda v, k: v - v.mean(1, keepdims=True) + k                  # noqa: E731
    q, y2, y4 = Z.same(b), *(np.ravel(S.yields(b, k)) for k in (2., 4.))
    U = {k: (q[k] * H[k][i][:, 108:], float(c5[k])) for k in "begt"}
    U["n"], U["y"] = (tl(a), .748), (tl(y2), .75)
    p1, p2, hurt = [(tile(a), .748), (tile(y2), .75)], [(tile(a - t), .597), (tile(y4), .75)], [tile(a).copy()]
    if m:
        U["d"] = (tl(dd[m][0]), .75)
        p1.append((tile(dd[m][0]), .75))
        p2.append((tile(dd[m][0] - dd[m][1]), .75))
        hurt.append(tile(dd[m][0]).copy())
    rg = np.random.default_rng(212)
    for v, times, one in zip(hurt, (2, 1), (WIDE(n) * R.PUT / n, DAY * R.PUT / max(m, 1))):
        for h in range(S.HOLD):
            for Y in range(10, 18):
                for k in rg.integers(0, 11 if Y == 17 else 12, times):
                    v[h, 12 * Y + k] -= .5 * one
    w = {"s": 0, **q}
    o, z = I.total(H, w, p1, dr), I.total(H, w, p2, dr)
    c = I.total(H, w, [(hurt[0], .748), (tile(y2), .75), *([(hurt[1], .75)] if m else [])], dr)["厳しい"]
    mean = lambda k: U[k][0].mean(1, keepdims=True)                      # noqa: E731
    soon = lambda k: red(U[k][0], np.minimum(U[k][1] * mean(k), U[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731
    MU = dict(n=skill(x, u, 0 * a, .748), y=b * skill(yp, yu, yc, .75))
    rng = np.random.default_rng(131)
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :4, None] + np.arange(3)).reshape(40000, 12)
    dead = sum(red(U[k][0], -t[LATE].mean() if k == "n" else U[k][1] * mean(k))[p[:, None], tt] for k in U).sum(1)
    flat = sum(red(U[k][0], 0 * mean(k)) if k in "bgt" else red(U[k][0], 0 * mean(k) + MU[k]) if k in MU else soon(k) for k in U)[dr[0][:, None], dr[1]].sum(1)
    r = dict(注文=2 * (n + m), 夜=n, 昼=m, 厳しい=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=z["厳しい"], 事故=c, 一年=o["一年"], 悪い5=o["悪い5"], 夜が止まった1年=np.median(dead), 夜が止まったマイナス=100 * (dead < 0).mean(), 追い風なし=np.median(flat), 追い風なしのマイナス=100 * (flat < 0).mean())
    r["使ってよい"] = bool(r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["夜が止まった1年"] > 0 and r["夜が止まったマイナス"] <= 20 and r["追い風なしのマイナス"] <= 10 and c >= 1.887)
    return r


def base():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with quiet():
        D.load(range(2019, 2027))
    return np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY)), J.lastrow(0), X_.resting()


def run():
    H, H1, dr, LN, r0, K_ = base()
    score, X0, rows = L.ranks("main"), C.daytable(), []
    for ed, r in (("夕方版", None), ("週末版", r0)):
        if r is not None:
            C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        dd = {m: noon(m, H1) for m in (2, 3, 5, 10)}
        for n in (2, 3, 4, 5, 7, 10):
            X = K.lists(LN, score, n, r, rest=K_ if r is not None and n == 10 else None)
            for m in (0, 2, 3, 5, 10):
                rows.append(dict(版=ed, **whole(X, n, m, H, dr, dd)))
        print(ed, "済み", flush=True)
    F = pd.DataFrame(rows)
    F.round(3).to_csv(os.path.join(OUT, "map.csv"), index=False)
    print(F.sort_values(["版", "注文", "夜"]).assign(**{k: F[k] / 1e4 for k in ("一年", "悪い5", "夜が止まった1年", "追い風なし")}).round(2).to_string(index=False))
    g = F.groupby(["注文", "夜", "昼"]).agg(両方使ってよい=("使ってよい", "all"), 厳しいの低い方=("厳しい", "min"), 事故の低い方=("事故", "min"), 一年の低い方=("一年", "min")).reset_index()
    print("\n夕方版でも週末版でも使ってよい形（注文の少ない順）\n" + g[g.両方使ってよい].sort_values(["注文", "厳しいの低い方"], ascending=[True, False]).round(2).to_string(index=False))


def check():
    """地図で選んだ形を、見ていない3つの範囲と、LightGBM で学んだ点数で確かめる"""
    n, m = int(ARG[11]), int(ARG[12])
    H, H1, dr, LN, r0, K_ = base()
    U, rows, main = [], [], L.ranks("main")
    for ed, r in (("夕方版", None), ("週末版", r0)):
        for key, tab in L.KEY.items():
            v = 100 * V.power(key, K.lists(key, main if key == LN else L.ranks(tab), n, r, first="2019-02-01"))
            U.append(dict(版=ed, 範囲=key, 選ぶ力=v.mean(), t=K.tv(v)))
    X0 = C.daytable()
    for w, lab in enumerate(("週末", "月曜の夕方", "火曜の夕方", "水曜の夕方", "木曜の夕方")):      # 後から足した確かめ：一覧を作る曜日（第226部の線2）
        r = J.lastrow(w)
        C.older(X0, lambda e: e - r[min(e + 1, len(r) - 1)])
        rows.append(dict(版="週1回・" + lab, **whole(K.lists(LN, main, n, r, rest=K_ if n == 10 else None), n, m, H, dr, {m: noon(m, H1)} if m else {})))
    D.DIR = os.path.join(ARG[3], "day_lgb")
    with quiet():
        D.load(range(2019, 2027))
    X1, other = C.daytable(), J.B.lgb()
    for ed, r in (("夕方版", None), ("週末版", r0)):
        if r is not None:
            C.older(X1, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        rows.append(dict(版=ed + "・LightGBM", **whole(K.lists(LN, other, n, r), n, m, H, dr, {m: noon(m, H1)} if m else {})))
    U, F = pd.DataFrame(U), pd.DataFrame(rows)
    U.round(4).to_csv(os.path.join(OUT, "check_ranges.csv"), index=False)
    F.round(3).to_csv(os.path.join(OUT, "check_lgb.csv"), index=False)
    print(U.round(3).to_string(index=False))
    print(F.round(2).T.to_string())


if __name__ == "__main__":
    globals()[CMD]()
