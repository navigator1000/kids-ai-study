#!/usr/bin/env python3
"""触れない時刻がある人のための夕方版・週末版（第227部、2026-12-25）。計画書 research/evening_touch.md。

使い方（引数は sj_lab.py と同じ11個）
  python3 -I -W ignore project/tools/sb_lab.py run <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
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
OUT = os.path.join(HERE, "..", "research", "evening_touch")
sys.argv = ["x", "none", *ARG]
import sj_lab as J                                                       # noqa: E402
V, C, X_, T4, N, Z, M, W, R, E, S, Q, I, L, D = J.V, J.C, J.X_, J.T4, J.V.N, J.Z, J.M, J.W, J.R, J.E, J.S, J.Q, J.I, J.L, J.D
LATE, NOW, DAY, G = J.LATE, J.NOW, J.DAY, J.B.G


def noon(A, n, size):
    """12時30分で買った時の、1晩の平均の比と、ぶれの比（qt_lab.noon と同じ測り方、2024〜26年）"""
    c, nn, z = np.load(ARG[0])["C"], np.load(ARG[5])["n"], []
    for d, e, p in A:
        if not (np.datetime64("2024-01-01") <= M.DAY[e] < np.datetime64("2026-12-01")) or not len(p):
            continue
        g, u = W.N[e, p], c[d, p] / nn[d, p]
        y = R.LAST[d, p] * np.minimum(np.floor(size * R.PUT / n / W.YEN[d - 1, p]), 99)
        z += [(e, y[r], g[r], (1 + g[r]) * u[r] - 1) for r in np.flatnonzero(np.isfinite(g) & (np.abs(u - 1) < .3))]
    T = pd.DataFrame(z, columns=["日", "円", "引け", "昼"])
    day = lambda k: (T[k] * T.円).groupby(T.日).sum() / T.円.groupby(T.日).sum()      # noqa: E731
    return (T.昼 * T.円).sum() / (T.引け * T.円).sum(), day("昼").std() / day("引け").std(), len(T)


def whole(X, n, day, H, H1, dr, b=1., e=1., size=None, cash=1, at=None):
    """形の全部を数える（si_lab.form と同じ数え方に、為替の量・夜の株の口・12時30分の買いを足したもの）"""
    size = V.WIDE[n] if size is None else size
    rest = (4 - size * cash - (DAY if day else 0)) / 3
    i, c5 = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    tile, tl = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1)))      # noqa: E731
    a, t = L.yen(X, n, size * R.PUT)
    N.SIZE[f"n{n}"] = size
    x, u = N.night(f"n{n}", X)
    r1, r2 = at[:2] if at else (1., 1.)
    mu = a[LATE].mean()
    a = r1 * mu + r2 * (a - mu) if at else a
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    red = lambda v, m: v - v.mean(1, keepdims=True) + m                  # noqa: E731
    q, y2, y4, y0 = {**Z.same(rest), "b": b, "e": e}, *(np.ravel(S.yields(rest, k)) for k in (2., 4., 0.))
    U = {k: (q[k] * H[k][i][:, 108:], float(c5[k]), q[k] * {"b": -G.FEE["b"], "e": -G.FEE["e"]}.get(k, 0.)) for k in "begt" if q[k]}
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
    MU = dict(n=r1 * skill(x, u, 0 * a, .748), y=rest * skill(yp, yu, yc, .75))
    rng = np.random.default_rng(131)
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :4, None] + np.arange(3)).reshape(40000, 12)
    dead = sum(red(U[k][0], U[k][2] if k == "n" else U[k][1] * mean(k))[p[:, None], tt] for k in U).sum(1)
    flat = sum(red(U[k][0], 0 * mean(k)) if k in "bgt" else red(U[k][0], 0 * mean(k) + MU[k]) if k in MU else soon(k) for k in U)[dr[0][:, None], dr[1]].sum(1)
    fx = 0. if not (b or e) else 13. if not b else 30.
    r = dict(元手=fx + 67.5, 厳しい=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=z["厳しい"], 一年=o["一年"], 悪い5=o["悪い5"], 月末の落ち込み=o["月末の落ち込み"], 夜が止まった1年=np.median(dead), 夜が止まったマイナス=100 * (dead < 0).mean(), 追い風なし=np.median(flat), 追い風なしのマイナス=100 * (flat < 0).mean())
    ok = r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["夜が止まった1年"] > 0 and r["夜が止まったマイナス"] <= 20 and r["追い風なしのマイナス"] <= 10
    mid = r["厳しい"] >= 1.887 and r["約定が不利"] >= 1.5 and r["夜が止まった1年"] > 0
    return dict(r, 見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない")


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, r0, K_, X0, rows, U = L.ranks("main"), J.lastrow(0), X_.resting(), C.daytable(), [], []
    daily = {n: V.lists(LN, score, n)[1] for n in (5, 10)}
    week = {n: J.lists(LN, score, n, r0) for n in (5, 10)}
    week[10] = [(d, e, p[~K_[e, p]]) for d, e, p in week[10]]
    for ed, A in (("夕方版", daily), ("週末版", week)):
        if ed == "週末版":
            C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        for nm in ("形 N5", "形 N", "形 D"):
            n, day = V.FORM[nm]
            for k, kw in (("0 そのまま", {}), ("1 ドル円なし", dict(b=0.)), ("2 ユーロドルなし", dict(e=0.)), ("2半 ユーロドル半分", dict(e=.5)), ("3 国内FX なし", dict(b=0., e=0.))):
                rows.append(dict(版=ed, 形=nm, 触らない所=k, **whole(A[n], n, day, H, H1, dr, **kw)))
        for n, nm in ((10, "形 D"), (5, "形 D5")):
            for k, size, cash, kw in (("4 昼休みなし（12時30分買い）", V.WIDE[n], 1, {}), ("5 朝7時の10分だけ", 1., 2, {}), ("6 朝7時の10分と夜のユーロドル", 1., 2, dict(b=0.)), ("7 朝7時の10分だけ・国内FX なし", 1., 2, dict(b=0., e=0.))):
                at = noon(A[n], n, size)
                U.append(dict(版=ed, 銘柄=n, 口=size, 平均の比=at[0], ぶれの比=at[1], 晩と銘柄=at[2]))
                rows.append(dict(版=ed, 形=nm, 触らない所=k, **whole(A[n], n, False, H, H1, dr, size=size, cash=cash, at=at, **kw)))
        print(ed, "済み", flush=True)
    F, U = pd.DataFrame(rows), pd.DataFrame(U).drop_duplicates()
    F.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    U.round(3).to_csv(os.path.join(OUT, "noon.csv"), index=False)
    print(U.round(3).to_string(index=False))
    print(F.assign(**{k: F[k] / 1e4 for k in ("一年", "悪い5", "月末の落ち込み", "夜が止まった1年", "追い風なし")}).round(2).to_string(index=False))


if __name__ == "__main__":
    globals()[CMD]()
