#!/usr/bin/env python3
"""昼の株がある形（N5・N）で、夜の株をどこまで厚くできるか（第216部、2026-12-25）。計画書 research/night_thick.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/re_lab.py choose <8つ>     2016〜18年の安定度（厚さごと）
  python3 -I -W ignore project/tools/re_lab.py guard  <8つ>     夜が止まった1年・夜と昼が止まった1年で、厚さを1つに決める
  python3 -I -W ignore project/tools/re_lab.py run    <8つ>     選んだ厚さと元の形を、線1〜6でくらべる
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "night_thick")
sys.argv = ["x", "none", *ARG]
import rd_lab as N                                                       # noqa: E402
Z, M, W, R, E, S, Q = N.Z, N.M, N.W, N.R, N.E, N.S, N.Q
G, I, stab, LATE, DAY = Z.G, Z.I, Z.V.stab, slice(120, 215), 1.25
SIZES, NAME = {5: (1.5, 1.75, 2., 2.25, 2.5), 10: (1.75, 2., 2.25, 2.5)}, {5: "形 N5", 10: "形 N"}
rest = lambda a: (4 - DAY - a) / 3                                       # noqa: E731


def choose():
    os.makedirs(OUT, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2014, 2019))
    H, m, h, rows = np.load(ARG[1]), slice(84, 120), slice(72, 108), []
    for n, sizes in SIZES.items():
        x, c = (Q.month(v) for v in E.D.play(0, n, R.PUT)[:2])
        for a in sizes:
            (n0, nt), b, q = S.early(n, a * R.PUT), rest(a), {}
            for k, bad in (("ふつう", 0), ("1ティック不利", 1)):
                y = n0 - bad * nt + DAY * (x - bad * c) + np.ravel(S.yields(b, 4. if bad else 2.))
                L = [H["b"][i][h] + H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m] for i in range(24)]
                q[k], q[k + "の1年"] = np.median([stab(v) for v in L]), np.median([v.mean() * 12 for v in L])
            rows.append(dict(形=NAME[n], 夜の口=a, 残りの口=b, **q))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "choose.csv"), index=False)
    print(T.round(3).to_string(index=False))


def legs(n, a, H1):
    """形の中身：（ふつう、約定が不利、割り引き、不利の割り引き、1ティックの費用、事故＝年の回数・1銘柄の円）"""
    with contextlib.redirect_stdout(io.StringIO()):
        n0, nt = E.D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
        _, _, x, c = E.G.swap(H1, n)
    return {"n": (n0, n0 - nt, .748, .597, nt, (2, a * R.PUT / n)), "d": (DAY * x, DAY * (x - c), .75, .75, DAY * c, (1, DAY * R.PUT / n))}


def world(H, B, b, dead):
    """dead の柱が止まった1年（qz_lab.guard と同じくじ）"""
    i, c5 = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    U, cut = {k: w * H[k][i][:, 108:] for k, w in Z.same(b).items()}, {k: float(c5[k]) for k in "begt"}
    off = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0.)
    for k, v in B.items():
        U[k], cut[k], off[k] = np.tile(v[0][LATE], (120, 1)), v[2], -v[4][LATE].mean()
    U["y"], cut["y"], off["y"] = np.tile(np.ravel(S.yields(b, 2.))[LATE], (120, 1)), .75, -np.ravel(S.yields(b, 0.) - S.yields(b, 2.))[LATE].mean()
    rng = np.random.default_rng(131)
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    t = (s[:, :4, None] + np.arange(3)).reshape(40000, 12)
    a = sum((v - v.mean(1, keepdims=True) + (off[k] if k in dead else cut[k] * v.mean(1, keepdims=True)))[p[:, None], t] for k, v in U.items()).sum(1)
    return np.median(a), 100 * (a < 0).mean()


def guard():
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, rows = np.load(ARG[1]), E.G.bars(ARG[4])[0], []
    for n, sizes in SIZES.items():
        for a in sizes:
            B, b = legs(n, a, H1), rest(a)
            x, y = world(H, B, b, "n"), world(H, B, b, "nd")
            rows.append(dict(形=NAME[n], 夜の口=a, 夜が止まった1年=x[0], 夜が止まったマイナス=x[1], 両方止まった1年=y[0], 両方止まったマイナス=y[1], 守り="○" if x[0] > 0 and x[1] <= 20 and y[0] > 0 else "×"))
    T = pd.DataFrame(rows).merge(pd.read_csv(os.path.join(OUT, "choose.csv")), on=["形", "夜の口"])
    T.round(3).to_csv(os.path.join(OUT, "guard.csv"), index=False)
    print(T.round(2).to_string(index=False))
    pick = {nm: float(q[q.守り == "○"].sort_values("1ティック不利").iloc[-1].夜の口) for nm, q in T.groupby("形")}
    json.dump(pick, open(os.path.join(OUT, "pick.json"), "w"), ensure_ascii=False)
    print("選んだ厚さ：", pick)


def run():
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, pick = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), json.load(open(os.path.join(OUT, "pick.json")))
    P = E.D.CC_.P if hasattr(E.D.CC_, "P") else __import__("pb_lab")
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    tile, zero = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: v - v.mean(1, keepdims=True))      # noqa: E731
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    now = slice(192, 215)
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[now].mean()) - c[LATE].mean()      # noqa: E731
    rows = []
    for n, nm in NAME.items():
        A = [(d, e, p) for d, e, p, *_ in P.play("main", n)[0]["L 半分ずつ"][2]]
        day_d = E.D.play(0, n, DAY * R.PUT)[4]
        dd = np.bincount(day_d[:, 0].astype(int), day_d[:, 3] * day_d[:, 4] * np.nan_to_num(day_d[:, 5]), len(M.DAY))
        for lab, a in (("元の形", SIZES[n][0]), ("厚め", pick[nm])):
            B, b = legs(n, a, H1), rest(a)
            r = dict(形=nm, 版=lab, 夜の口=a, 残りの口=b)

            def total(way):
                p = [(tile(np.ravel(S.yields(b, 4. if way == "不利" else 2.))), .75)]
                for k, (v, bad, c, cb, _, (times, one)) in B.items():
                    x = tile(bad if way == "不利" else v).copy()
                    if way == "事故":
                        rg = np.random.default_rng(212)
                        for h in range(S.HOLD):
                            for Y in range(10, 18):
                                for z in rg.integers(0, 11 if Y == 17 else 12, times):
                                    x[h, 12 * Y + z] -= .5 * one
                    p.append((x, cb if way == "不利" else c))
                return I.total(H, {"s": 0, **Z.same(b)}, p, dr)
            o, bad, acc = total("ふつう"), total("不利"), total("事故")
            r.update(o, 約定が不利=bad["厳しい"], 事故=acc["厳しい"])
            # 追い風なしの1年（第215部と同じ）
            N.SIZE[f"n{n}"] = a
            x, u = N.night(f"n{n}", A)
            tl = lambda v: np.tile(v[LATE], (120, 1))                    # noqa: E731
            q = Z.same(b)
            v = zero(q["b"] * H["b"][i][:, 108:]) + E.shift(q["e"] * H["e"][i][:, 108:], float(c5["e"]), True) + zero(q["g"] * H["g"][i][:, 108:]) + zero(q["t"] * H["t"][i][:, 108:])
            v = v + zero(tl(x)) + skill(x, u, 0 * x, .748) + E.shift(tl(B["d"][0]), .75, True) + zero(tl(b * (yp - yc))) + b * skill(yp, yu, yc, .75)
            z = v[dr[0][:, None], dr[1]].sum(1)
            r.update({"追い風なし1年": np.median(z), "追い風なし：悪い5%": np.quantile(z, .05), "追い風なし：マイナス": 100 * (z < 0).mean()})
            old, R.PUT = R.PUT, a * R.PUT
            w = P.play("main", n)[0]["L 半分ずつ"][0] + dd
            R.PUT = old
            w = w[(W.M >= 120) & (W.M < 215)]
            eq = np.cumsum(w)
            r.update(一番悪い日=w.min(), 日ごとの深い落ち込み=(np.maximum.accumulate(np.maximum(eq, 0)) - eq).max())
            rows.append(r)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.round(2).T.to_string())
    L = []
    for nm, q in T.groupby("形"):
        a, b = (q[q.版 == k].iloc[0] for k in ("元の形", "厚め"))
        s3 = lambda v: "・".join(f"{v[k]:.2f}" for k in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731
        L += [(nm, "1. 割り引いた1年が1.1倍以上", b.一年 >= 1.1 * a.一年, f"{a.一年 / 1e4:.1f}万円 → {b.一年 / 1e4:.1f}万円"),
              (nm, "2. 手堅さの3つが0.05を超えて下がらない", all(b[k] >= a[k] - .05 for k in ("厳しい", "窓", "二〇一九年から")), f"{s3(a)} → {s3(b)}"),
              (nm, "3. 約定がいつも不利", b.約定が不利 >= a.約定が不利 - .05, f"{a.約定が不利:.2f} → {b.約定が不利:.2f}"),
              (nm, "4. 大きな事故", b.事故 >= a.事故 - .05, f"{a.事故:.2f} → {b.事故:.2f}"),
              (nm, "5. 追い風なしの1年が1.5万円以上ふえ、マイナスの年5%以下", b["追い風なし1年"] >= a["追い風なし1年"] + 15000 and b["追い風なし：マイナス"] <= 5, f"{a['追い風なし1年'] / 1e4:.1f}万円（{a['追い風なし：マイナス']:.1f}%） → {b['追い風なし1年'] / 1e4:.1f}万円（{b['追い風なし：マイナス']:.1f}%）"),
              (nm, "6. いちばん悪い日34,125円・深い落ち込み126,750円以内", b.一番悪い日 >= -34125 and b.日ごとの深い落ち込み <= 126750, f"{a.一番悪い日:,.0f}円・{a.日ごとの深い落ち込み:,.0f}円 → {b.一番悪い日:,.0f}円・{b.日ごとの深い落ち込み:,.0f}円")]
    pd.DataFrame(L, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in L:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


if __name__ == "__main__":
    globals()[CMD]()
