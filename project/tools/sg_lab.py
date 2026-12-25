#!/usr/bin/env python3
"""夕方版を、少ない口座で回す（第223部、2026-12-25）。計画書 research/evening_accounts.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/sg_lab.py run <8つ>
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
OUT = os.path.join(HERE, "..", "research", "evening_accounts")
sys.argv = ["x", "none", *ARG]
import op_lab as G                                                       # noqa: E402
import sd_lab as V                                                       # noqa: E402
T4, N, Z, M, W, R, E, S, Q, I, L = V.T4, V.N, V.Z, V.M, V.W, V.R, V.E, V.S, V.Q, V.I, V.L
stab, LATE, NOW, DAY = V.stab, V.LATE, V.NOW, T4.DAY
KIND = {"全部": "benygtd", "暗号資産なし": "benygd", "証券口座だけ": "nygd", "日本株の夜と昼だけ": "nd"}


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, rows, c5, i = L.ranks("main"), [], dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    tile, tl = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1)))      # noqa: E731
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    red = lambda v, m: v - v.mean(1, keepdims=True) + m                  # noqa: E731
    rng = np.random.default_rng(131)                                     # 止まった1年のくじ（re_lab.world と同じ）
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :4, None] + np.arange(3)).reshape(40000, 12)
    year = lambda v: (np.median(v), np.quantile(v, .05), 100 * (v < 0).mean())      # noqa: E731
    for nm, (n, day) in V.FORM.items():
        X, b = V.lists(LN, score, n)[1], (4 - V.WIDE[n] - (DAY if day else 0)) / 3
        a, t = L.yen(X, n, V.WIDE[n] * R.PUT)
        N.SIZE[f"n{n}"] = V.WIDE[n]
        x, u = N.night(f"n{n}", X)
        q, y2, y4, y0 = Z.same(b), *(np.ravel(S.yields(b, k)) for k in (2., 4., 0.))
        # 柱：（組×95か月の円、割り引き、止まった時の平均、追い風なしの平均、直近23か月もみた平均）
        U = {k: (q[k] * H[k][i][:, 108:], float(c5[k]), {"b": -G.FEE["b"], "e": -G.FEE["e"]}.get(k, 0.)) for k in "begt"}
        U["n"], U["y"] = (tl(a), .748, -t[LATE].mean()), (tl(y2), .75, -(y0 - y2)[LATE].mean())
        money = dict(b=0, e=0, n=V.WIDE[n] * R.PUT, y=b * R.PUT, g=b * R.PUT, t=b * R.PUT, d=DAY * R.PUT if day else 0)
        if day:
            d = T4.legs(n, V.WIDE[n], H1)["d"]
            U["d"] = (tl(d[0]), .75, -d[4][LATE].mean())
        mean = lambda k: U[k][0].mean(1, keepdims=True)                  # noqa: E731, B023
        soon = lambda k: red(U[k][0], np.minimum(U[k][1] * mean(k), U[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731, B023
        MU = dict(n=skill(x, u, 0 * a, .748), y=b * skill(yp, yu, yc, .75))
        for kind, use in KIND.items():
            ks = [k for k in U if k in use]
            put = sum(money[k] for k in ks) + 300_000 * ("b" in ks)
            w = {k: v for k, v in q.items() if k in ks}
            o = I.total(H, {"s": 0, **{k: 0 for k in "begt"}, **w}, [(tile(a), .748), *([(tile(y2), .75)] if "y" in ks else []), *([(tile(d[0]), .75)] if "d" in ks else [])], dr)
            z = I.total(H, {"s": 0, **{k: 0 for k in "begt"}, **w}, [(tile(a - t), .597), *([(tile(y4), .75)] if "y" in ks else []), *([(tile(d[1]), .75)] if "d" in ks else [])], dr)
            dead = year(sum(red(U[k][0], U[k][2] if k == "n" else U[k][1] * mean(k))[p[:, None], tt] for k in ks).sum(1))
            both = year(sum(red(U[k][0], U[k][2] if k in "nd" else U[k][1] * mean(k))[p[:, None], tt] for k in ks).sum(1))
            flat = year(sum(red(U[k][0], 0 * mean(k)) if k in "bgt" else red(U[k][0], 0 * mean(k) + MU[k]) if k in MU else soon(k) for k in ks)[dr[0][:, None], dr[1]].sum(1))
            doubt = year(sum(red(U[k][0], 0 * mean(k)) if k in "bgt" else soon(k) for k in ks)[dr[0][:, None], dr[1]].sum(1))
            v = sum(U[k][0] for k in ks)
            deep = np.median(G.fall(v).max(1))
            ok = o["厳しい"] >= 2.43 and z["厳しい"] >= 1.887 and dead[0] > 0 and dead[2] <= 20 and flat[2] <= 10
            mid = o["厳しい"] >= 1.887 and z["厳しい"] >= 1.5 and dead[0] > 0
            rows.append(dict(形=nm + " 夕方版", 中身=kind, 元手=put / 1e4, 厳しい=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=z["厳しい"], 一年=o["一年"], 悪い5=o["悪い5"], マイナス=o["マイナス"], 広げた一年=o["一年"] * 975_000 / put,
                             広げた悪い5=o["悪い5"] * 975_000 / put, 夜が止まった1年=dead[0], 夜が止まったマイナス=dead[2], 両方止まった1年=both[0], 両方止まったマイナス=both[2], 疑った1年=doubt[0], 疑ったマイナス=doubt[2], 追い風なし=flat[0], 追い風なしのマイナス=flat[2], 月末の深い落ち込み=deep,
                             見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない"))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(T.round(2).T.to_string())


if __name__ == "__main__":
    globals()[CMD]()
