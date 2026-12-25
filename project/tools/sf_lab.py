#!/usr/bin/env python3
"""夕方版を小さく始める・大きくする（第222部、2026-12-25）。計画書 research/evening_size.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/sf_lab.py run <8つ>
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
OUT = os.path.join(HERE, "..", "research", "evening_size")
sys.argv = ["x", "none", *ARG]
import sd_lab as V                                                       # noqa: E402
T4, N, Z, M, W, R, E, S, Q, I, L = V.T4, V.N, V.Z, V.M, V.W, V.R, V.E, V.S, V.Q, V.I, V.L
stab, LATE, NOW, DAY, ONE = V.stab, V.LATE, V.NOW, T4.DAY, R.PUT
SIZE = {"4分の1": 1 / 4, "3分の1": 1 / 3, "2分の1": 1 / 2, "1倍": 1., "2倍": 2., "3倍": 3.}


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, yields0, rows = L.ranks("main"), S.yields, []
    B = {n: V.lists(LN, score, n)[1] for n in (5, 10)}
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    tile, tl, zero = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1))), (lambda v: v - v.mean(1, keepdims=True))      # noqa: E731
    yp, yu = N.dividend()                                                # 高配当株の選ぶ力は1口の大きさのまま
    yc = np.ravel(yields0(1., 0.) - yields0(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    for size, f in SIZE.items():
        S.yields = lambda b, t, f=f: yields0(b * f, t) / f               # 1倍の量に直した時の円（端数と99株の上限だけがちがう）
        R.PUT = f * ONE
        noon = {n: [v / f if isinstance(v, np.ndarray) else v for v in T4.legs(n, V.WIDE[n], H1)["d"][:5]] for n in (5, 10)}
        night, inv = {}, {}
        for n in (5, 10):
            a, t = (v / f for v in L.yen(B[n], n, V.WIDE[n] * R.PUT))
            N.SIZE[f"n{n}"] = V.WIDE[n]
            x, u = (v / f for v in N.night(f"n{n}", B[n]))
            night[n] = a, t, x, u
            inv[n] = np.mean([np.nansum(R.LAST[d, p] * np.minimum(np.floor(V.WIDE[n] * R.PUT / n / W.YEN[d - 1, p]), 99)) for d, _, p in B[n]]) / (V.WIDE[n] * R.PUT)
        R.PUT = ONE
        for nm, (n, day) in V.FORM.items():
            b = (4 - V.WIDE[n] - (DAY if day else 0)) / 3
            (a, t, x, u), q = night[n], Z.same(b)
            y2, y4 = (tile(np.ravel(S.yields(b, k))) for k in (2., 4.))
            p1, p2 = [(tile(a), .748), (y2, .75)], [(tile(a - t), .597), (y4, .75)]
            U = {"n": (a, a - t, .748, .597, t)}
            flat = zero(q["b"] * H["b"][i][:, 108:]) + E.shift(q["e"] * H["e"][i][:, 108:], float(c5["e"]), True) + zero(q["g"] * H["g"][i][:, 108:]) + zero(q["t"] * H["t"][i][:, 108:]) + zero(tl(x)) + skill(x, u, 0 * a, .748) + zero(tl(b * (yp - yc))) + b * skill(yp, yu, yc, .75)
            if day:
                d = noon[n]
                p1.append((tile(d[0]), .75))
                p2.append((tile(d[1]), .75))
                flat = flat + E.shift(tl(d[0]), .75, True)
                U["d"] = d
            o, w = I.total(H, {"s": 0, **q}, p1, dr), I.total(H, {"s": 0, **q}, p2, dr)
            z, dead = flat[dr[0][:, None], dr[1]].sum(1), T4.world(H, U, b, "n")
            ok = o["厳しい"] >= 2.43 and w["厳しい"] >= 1.887 and dead[0] > 0 and dead[1] <= 20 and 100 * (z < 0).mean() <= 10
            mid = o["厳しい"] >= 1.887 and w["厳しい"] >= 1.5 and dead[0] > 0
            rows.append(dict(形=nm + " 夕方版", 大きさ=size, 元手=round(97.5 * f, 1), 厳しい=o["厳しい"], 窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=w["厳しい"], 一年=f * o["一年"], 悪い5=f * o["悪い5"], マイナス=o["マイナス"], 夜が止まった1年=f * dead[0], 夜が止まったマイナス=dead[1],
                             追い風なし=f * np.median(z), 追い風なしのマイナス=100 * (z < 0).mean(), 夜の株に使えた割合=100 * inv[n], 見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない"))
        S.yields = yields0
        print(size, "済み", flush=True)
    T = pd.DataFrame(rows).sort_values(["形", "元手"])
    T.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    globals()[CMD]()
