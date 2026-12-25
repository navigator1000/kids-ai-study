#!/usr/bin/env python3
"""不動産投信を足した5つの形の守り（第212部、2026-12-25）。計画書 research/reit_guard.md。

使い方
  python3 -I -W ignore project/tools/qz_lab.py guard <qw_lab.py と同じ7つ>    線1〜6
  python3 -I -W ignore project/tools/qz_lab.py daily <qw_lab.py と同じ7つ>    日ごとに見た悪い日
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
OUT = os.path.join(HERE, "..", "research", "reit_guard")
sys.argv = ["x", *ARG[:7]]
import qw_lab as V                                                       # noqa: E402
import op_lab as G                                                       # noqa: E402
X, L, M, W, I, F, R, S, E, Q = V.X, V.L, V.M, V.W, V.I, V.F, V.R, V.S, V.E, V.Q
PUT, KTH, LATE = 1.5 * R.PUT, (1, 6, 11, 16), slice(120, 215)
w5, w10 = 1.25 / 3, 1 / 3
same = lambda g, t=None: dict(b=1, e=1, g=.75 * g, t=.75 * (g if t is None else t))      # noqa: E731
FORM = {"形 N5": (same(w5), ("n5", "d5"), w5), "形 N5R": (same(.25, 0), ("n5", "d5", "r"), 0),
        "形 N": (same(w10), ("n10", "d10"), w10), "形 NR": (same(0), ("n10", "d10", "r"), 0),
        "月1回版": (same(2.5 / 3), ("m",), 2.5 / 3), "月1回版R": (same(.5), ("m", "r"), .5),
        "かんたん版": (same(2.5 / 3), ("z",), 2.5 / 3), "かんたん版R": (same(.5), ("z", "r"), .5),
        "形 T": (same(1.), ("h",), 0), "形 TR1": (same(.5), ("h", "r"), 0)}
PAIR = (("形 N5", "形 N5R"), ("形 N", "形 NR"), ("月1回版", "月1回版R"), ("かんたん版", "かんたん版R"), ("形 T", "形 TR1"))
JA = dict(b="ドル円", e="ユーロドル", g="金", t="暗号資産のトレンド", y="高配当株", n5="夜の株", n10="夜の株", m="夜の株", z="夜の株", d5="昼の株", d10="昼の株", h="学ぶ株", r="夜の不動産投信")
tile, row = lambda v: v if np.ndim(v) == 2 else np.tile(v, (S.HOLD, 1)), lambda v: np.tile(v[LATE], (120, 1))      # noqa: E731


def lists():
    """月1回版（4通り）とかんたん版の、（買う日、売る日、銘柄）。権利落ちの晩は休む"""
    sl, rest = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), X.resting()
    off = lambda A: [(d, e, p[~rest[e, p]]) for d, e, p in A]            # noqa: E731
    return {**{f"m{k}": off(L.pick(X.LN, sl, 20, 5, k, how="順")) for k in KTH}, "z": off(L.pick(X.LN, sl, 20, 5, 1))}


def shelf():
    """柱の棚：月の円（ふつう・約定が不利）、割り引き2つ、費用、事故（年の回数、1銘柄の円、下がる割合）"""
    B = {}
    a, c, t, _ = V.play(V.nights()[1], 1)
    cut = lambda v: float(np.clip(v[19:120].mean() / v[LATE].mean(), 0, .75))      # noqa: E731
    B["r"] = (a - c, a - t, cut(a - c), cut(a - t), c, (1, 168_750, .15))
    for k, A in lists().items():
        n, tk = L.yen(A, 5, PUT)
        B[k] = (n, n - tk, .748, .597, tk, (2, PUT / 5, .5))
    B["m"] = B["m1"]
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
        H1 = E.G.bars(ARG[4])[0]
        for k in (5, 10):
            n, tk = E.D.CC_.nights(["L 半分ずつ"], k, S.NIGHT[k] * R.PUT)["L 半分ずつ"]
            _, _, x, c = E.G.swap(H1, k)
            B[f"n{k}"] = (n, n - tk, .748, .597, tk, (2, S.NIGHT[k] * R.PUT / k, .5))
            B[f"d{k}"] = (1.25 * x, 1.25 * (x - c), .75, .75, 1.25 * c, (1, 1.25 * R.PUT / k, .5))
        E.Z.ready()
        h = E.Z.cases(E.Z.table(range(2014, 2027)), 2 * R.PUT)
    B["h"] = (h["ふつう"], h["約定が不利"], .75, .75, h["ふつう"] - h["約定が不利"], (2, 2 * R.PUT / 16, .5))
    return B


def guard():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, B = np.load(ARG[1]), F.draws(), shelf()
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24

    def total(nm, way):
        """way：ふつう・事故・不利。月1回版は4通りの平均"""
        q, ks, y = FORM[nm]
        o = []
        for m in ([f"m{k}" for k in KTH] if "m" in ks else [None]):
            p = [(tile(S.yields(y, 4. if way == "不利" else 2.)), .75)] if y else []
            for k in ks:
                v, bad, c, cb, _, (times, one, fall) = B[m if k == "m" else k]
                x = tile(bad if way == "不利" else v).copy()
                if way == "事故":
                    rg = np.random.default_rng(212)
                    for h in range(S.HOLD):
                        for Y in range(10, 18):
                            for z in rg.integers(0, 11 if Y == 17 else 12, times):
                                x[h, 12 * Y + z] -= fall * one
                p.append((x, cb if way == "不利" else c))
            r = I.total(H, {"s": 0, **q}, p, dr)
            o.append([r["厳しい"], r["窓"], r["二〇一九年から"]])
        return np.mean(o, 0)
    s3 = lambda v: "・".join(f"{x:.2f}" for x in v)                      # noqa: E731
    test = {(nm, w): total(nm, w) for nm in FORM for w in ("ふつう", "事故", "不利")}
    rows, lines = [], []
    for nm, (q, ks, y) in FORM.items():
        U0 = {k: w * H[k][i][:, 108:] for k, w in q.items() if w}
        cut = {k: float(c5[k]) for k in U0}
        dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0.)
        for k in ks:
            U0[k], cut[k], dead[k] = row(B[k][0]), B[k][2], -B[k][4][LATE].mean()
        if y:
            U0["y"], cut["y"], dead["y"] = row(S.yields(y, 2.)), .75, -(S.yields(y, 0.) - S.yields(y, 2.))[LATE].mean()
        mean = {k: a.mean(1, keepdims=True) for k, a in U0.items()}
        good, bad = {k: a - (1 - cut[k]) * mean[k] for k, a in U0.items()}, {k: a - mean[k] + dead[k] for k, a in U0.items()}
        rng = np.random.default_rng(131)                                 # これまでの守りと同じくじ
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        U = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in U0 for d in (0, 1)}
        su = lambda x: sum(U[k, int(k in x)] for k in U0)                # noqa: E731, B023
        jp = [k for k in ks if k[0] in "nmzhr"]
        box = [("全部効いている（割り引き）", ()), *((f"{JA[k]}だけ止まる", (k,)) for k in U0), ("夜の柱（学ぶ株）と不動産投信が止まる", tuple(jp)), ("国内FX の2つが止まる", ("b", "e")), ("日本の株と投信が全部止まる", tuple(k for k in U0 if k[0] in "nmzhrdy")), ("全部止まる", tuple(U0))]
        T = []
        for w, x in box:
            if w.startswith("夜の柱") and len(jp) < 2:
                continue
            a = su(x)[:, :12].sum(1)
            T.append(dict(形=nm, 世界=w, 数=len(x), 一年の真ん中=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの年=100 * (a < 0).mean()))
        rows += T
        T = pd.DataFrame(T)
        x = G.line(su(()), 1000)
        seen = G.hit(su(tuple(U0)), x, 24)
        deep = G.fall(sum(U0.values())).max(1)
        part = {JA[k]: G.line(U[k, 0], 500) for k in U0 if k not in "gt"}
        soon = lambda k: E.shift(U0[k], cut[k], True)                    # noqa: E731, B023
        doubt = sum((soon(k) - (soon(k).mean(1, keepdims=True) if k in "bgt" else 0)) for k in U0)[dr[0][:, None], dr[1]].sum(1)
        worst = lambda v: float(np.convolve(v[19:215] if v[19:120].any() else v[LATE], np.ones(12), "valid").min())      # noqa: E731
        y8 = {JA[k]: worst(B[k][0]) for k in ks if k != "h"}
        if "h" not in ks:
            y8.update(高配当株=-.5 * y * R.PUT, 金=-.15 * q["g"] / .75 * R.PUT, ドル円=12 * cut["b"] * float(np.median(mean["b"])), ユーロドル=12 * cut["e"] * float(np.median(mean["e"])))
        one = T[(T.数 == 1)]
        two = T[T.世界.str.startswith(("夜の柱", "国内FX"))]
        o = dict(形=nm, ふつう=s3(test[nm, "ふつう"]), 事故=s3(test[nm, "事故"]), 不利=s3(test[nm, "不利"]), 一つ止まった真ん中=one.一年の真ん中.min(), 一つ止まったマイナス=one.マイナスの年.max(), 二つ止まった真ん中=two.一年の真ん中.min(), 二つ止まったマイナス=two.マイナスの年.max(), やめる線=x, 気づける2年=seen, 触れる組=100 * (deep >= x).mean(), 疑った一年=np.median(doubt), 疑った悪い5=np.quantile(doubt, .05), 疑ったマイナス=100 * (doubt < 0).mean(), 二〇〇八年のような年=round(sum(y8.values())) if "h" not in ks else np.nan, 柱ごとの線=" ".join(f"{k}{v:.0f}" for k, v in part.items()))
        lines.append(o)
    T, O = pd.DataFrame(rows), pd.DataFrame(lines).set_index("形")
    T.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    O.round(2).to_csv(os.path.join(OUT, "guard.csv"))
    print(O.drop(columns="柱ごとの線").round(1).T.to_string())
    print(O.柱ごとの線.to_string())
    for a, b in PAIR:
        print("\n" + T[T.形 == b].drop(columns=["形", "数"]).round(0).to_string(index=False))
    out = []
    for a, b in PAIR:
        o = O.loc[b]
        for nm, ok, tx in (("1. どれか1つ止まっても真ん中プラス・マイナスの年20%以下", o.一つ止まった真ん中 > 0 and o.一つ止まったマイナス <= 20, f"{o.一つ止まった真ん中 / 1e4:.1f}万円、{o.一つ止まったマイナス:.1f}%"),
                           ("2. 2つ同時に止まっても真ん中プラス", o.二つ止まった真ん中 > 0, f"{o.二つ止まった真ん中 / 1e4:.1f}万円、マイナスの年{o.二つ止まったマイナス:.1f}%"),
                           ("3. やめる線（2年で気づける70%以上・触れる組10%以下）", o.気づける2年 >= 70 and o.触れる組 <= 10, f"{o.やめる線:,.0f}円、{o.気づける2年:.0f}%、{o.触れる組:.1f}%"),
                           ("4. 大きな事故でも元の形の同じ試験以上", round(test[b, "事故"][0], 2) >= round(test[a, "事故"][0], 2), f"{O.loc[a].事故} → {o.事故}"),
                           ("5. 約定がいつも不利でも元の形の同じ試験以上", round(test[b, "不利"][0], 2) >= round(test[a, "不利"][0], 2), f"{O.loc[a].不利} → {o.不利}"),
                           ("6. いちばん疑った1年（10万円以上・マイナスの年10%以下）", o.疑った一年 >= 1e5 and o.疑ったマイナス <= 10, f"{o.疑った一年 / 1e4:.1f}万円、悪い5% {o.疑った悪い5 / 1e4:+.1f}万円、{o.疑ったマイナス:.1f}%（元の形 {O.loc[a].疑った一年 / 1e4:.1f}万円、{O.loc[a].疑ったマイナス:.1f}%）")):
            out.append((b, nm, bool(ok), tx))
            print("○" if ok else "×", b, nm, "：", tx)
    pd.DataFrame(out, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)


def daily():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    n_ = len(M.DAY)
    D, A = {}, V.nights()[1]
    r = np.zeros(n_)
    for e, d in A.items():
        k = np.flatnonzero(d["u"] > 0)
        if len(k) > 1:
            r[e] = np.nan_to_num(d["g"][k[0]]) * d["y"][k[0]]
    D["r"] = r
    for k, box in lists().items():
        if k in ("m1", "z"):
            v = np.zeros(n_)
            for d, u, c in box:
                v[u] += (R.LAST[d, c] * np.minimum(np.floor(PUT / 5 / W.YEN[d - 1, c]), 99) * np.nan_to_num(W.N[u, c])).sum()
            D["m" if k == "m1" else k] = v
    P = E.D.CC_.P if hasattr(E.D.CC_, "P") else __import__("pb_lab")
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
        for k in (5, 10):
            old, R.PUT = R.PUT, S.NIGHT[k] * R.PUT
            D[f"n{k}"] = P.play("main", k)[0]["L 半分ずつ"][0]
            R.PUT = old
            b = E.D.play(0, k, 1.25 * R.PUT)[4]
            D[f"d{k}"] = np.bincount(b[:, 0].astype(int), b[:, 3] * b[:, 4] * np.nan_to_num(b[:, 5]), n_)
        E.Z.ready()
        rr, cc = E.Z.leg(E.Z.table(range(2014, 2027)), 2 * R.PUT)
        D["h"] = (np.asarray(rr) - np.asarray(cc))[:n_]
    k, out = (W.M >= 120) & (W.M < 215), []
    for nm, (_, ks, _) in FORM.items():
        v = sum(D[x][k] for x in ks)
        eq, o = np.cumsum(v), np.argsort(v)[:3]
        out.append(dict(形=nm, 一番悪い日="、".join(f"{M.DAY[k][z]} {v[z]:,.0f}" for z in o), 続けて5日=np.convolve(v, np.ones(5), "valid").min(), 続けて20日=np.convolve(v, np.ones(20), "valid").min(), 日ごとの深い落ち込み=(np.maximum.accumulate(np.maximum(eq, 0)) - eq).max(), 一年=v.sum() / 95 * 12))
    T = pd.DataFrame(out)
    T.round(0).to_csv(os.path.join(OUT, "daily.csv"), index=False)
    print(T.round(0).to_string(index=False))


if __name__ == "__main__":
    dict(guard=guard, daily=daily)[CMD]()
