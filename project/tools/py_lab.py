#!/usr/bin/env python3
"""形 J・J5 の守りと、形まるごとの数え直し（第181部、2026-12-25）。計画書 research/form_j_start.md。

使い方（<置き場> は pq_lab.py と同じ）
  python3 -I -W ignore project/tools/py_lab.py whole <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/py_lab.py crash <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/py_lab.py guard <kn の npz> <sv の npz> <kw の npz> <置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:4]]
import pv_lab as V                                                       # noqa: E402
S, D, P, M, K, Q, F, R, stab, s3 = V.S, V.D, V.P, V.M, V.K, V.Q, V.F, V.R, V.stab, V.s3
W, ML, OUT = S.W, ARG[3], os.path.join(HERE, "..", "research", "form_j_start")
NAME, DAY = {5: "形 J5", 10: "形 J"}, 1.25


def split(n):
    a = S.NIGHT[n]
    return a, (4 - a - DAY) / 3


def nights(way, n):
    """夜の株の、月の円と1ティックの円"""
    a = S.NIGHT[n]
    if way == "数え直し":
        z = np.load(os.path.join(ML, "re_tab.npz"))
        mo = pd.to_datetime(z["date"]).to_numpy().astype("datetime64[M]").astype(int) - (2009 - 1970) * 12
        i, s, yen, held, g, tk = (z[k] for k in ("i", "s", "yen", "held", "g", "tick"))
        r, c = np.zeros(216), np.zeros(216)
        for Y in range(2019, 2027):
            q = np.load(os.path.join(ML, f"re_{Y}.npz"))
            e, l, t = q["e"], q["lin"], q["tree"]
            cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
            for x, y in zip(cut[:-1], cut[1:]):
                o = e[x:y][np.argsort(-(P.pos(l[x:y]) + P.pos(t[x:y])), kind="stable")[:n]]
                w = np.minimum(np.floor(a * R.PUT / n / yen[o]), 99) * held[o]
                r[mo[s[o[0]]]] += (w * g[o]).sum()
                c[mo[s[o[0]]]] += (w * tk[o]).sum()
        return r, c
    keep = P.ARG[3]
    if way == "別の道具":
        P.ARG[3] = os.path.join(ML, "lgb")
    v = D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
    P.ARG[3] = keep
    return v


def whole():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, rows, tile = np.load(ARG[1]), F.draws(), [], (lambda v: np.tile(v, (S.HOLD, 1)))
    for n in (5, 10):
        a, b = split(n)
        for w in ("元", "数え直し", "別の道具"):
            (n0, nt), (x, c) = nights(w, n), V.month(w, n)
            q = {k: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(u), cu), (tile(DAY * v), .75), (tile(S.yields(b, t)), .75)], dr) for k, u, cu, v, t in (("ふつう", n0, .748, x, 2.), ("約定が不利", n0 - nt, .597, x - c, 4.))}
            o = q["ふつう"]
            rows.append(dict(形=NAME[n], 道具=w, 夜だけの安定度=stab(n0[120:215]), 昼だけの安定度=stab(x[120:215]), 夜と昼の月の相関=np.corrcoef(n0[120:215], x[120:215])[0, 1], 厳しい=o["割り引き十二月"], 窓=o["一位の窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=q["約定が不利"]["割り引き十二月"], 一年=o["割り引き一年"], 悪い5=o["悪い5パーセント"], マイナス=o["マイナスの見込み"]))
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "whole.csv"), index=False)
    print(T.round(2).to_string(index=False))


def crash():
    M.ready()
    H, dr, out, tile = np.load(ARG[1]), F.draws(), [], (lambda v: np.tile(v, (S.HOLD, 1)))
    for n in (5, 10):
        a, b = split(n)
        old, R.PUT = R.PUT, a * R.PUT
        bk = P.play("main", n)[0]["L 半分ずつ"][2]
        R.PUT = old
        e, y, g = (np.concatenate(v) for v in zip(*[(np.full(len(q[2]), q[1]), q[4], np.nan_to_num(q[5])) for q in bk]))
        D.load(range(2019, 2027))
        B = D.play(0, n, DAY * R.PUT)[4]
        s2, y2, g2 = B[:, 0].astype(int), B[:, 3] * B[:, 4], B[:, 5]
        N0, X0 = (np.bincount(W.M[p], u * v, 216)[:216] for p, u, v in ((e, y, g), (s2, y2, g2)))
        rng, N1, X1 = np.random.default_rng(181), tile(N0), tile(X0)
        for r in range(S.HOLD):
            for q in range(2019, 2027):
                k = np.flatnonzero(W.M[e] // 12 + 2009 == q)
                for x in rng.choice(k, 2, replace=False):
                    N1[r, W.M[e[x]]] += y[x] * (-.5 - g[x])
                x = rng.choice(np.flatnonzero((W.M[s2] // 12 + 2009 == q) & (y2 > 0)))
                X1[r, W.M[s2[x]]] += y2[x] * (-.5 - g2[x])
        tot = lambda u, v: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(u, .748), (v, .75), (tile(S.yields(b, 2.0)), .75)], dr)      # noqa: E731, B023
        o, z = tot(tile(N0), tile(X0)), tot(N1, X1)
        bd = (4 - a) / 3                                                 # 参考：昼の株を足さない形 D・D5 に、同じ夜の試験
        w = Q.total(H, dict(s=0, g=.75 * bd, t=.75 * bd), [(N1, .748), (tile(S.yields(bd, 2.0)), .75)], dr)
        print("参考　形", {5: "D5", 10: "D"}[n], "に同じ夜の試験（年2回、1銘柄が一晩で半分）", s3(w), flush=True)
        out.append(dict(形=NAME[n], 足す前=s3(o), 足した後=s3(z), 通ったか=bool(z["割り引き十二月"] >= 2.78), 一年=z["割り引き一年"], 悪い5=z["悪い5パーセント"], マイナス=z["マイナスの見込み"]))
        d = np.zeros(len(M.DAY))
        for p, u, v in ((e, y, g), (s2, y2, g2)):
            d += np.bincount(p, u * v, len(M.DAY))
        k = (W.M >= 120) & (W.M < 215)
        eq = np.cumsum(d[k])
        o = np.argsort(d[k])[:5]
        print(NAME[n], "日本株の2つを合わせた悪い日", {str(M.DAY[k][q]): round(d[k][q]) for q in o}, "日ごとに見た一番深い落ち込み", round((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()), "続けて5日の一番悪い合計", round(np.convolve(d[k], np.ones(5), "valid").min()))
    T = pd.DataFrame(out)
    T.round(2).to_csv(os.path.join(OUT, "crash.csv"), index=False)
    print(T.round(2).to_string(index=False))


def guard():
    import op_lab as G
    M.ready()
    H = np.load(ARG[1])
    for n in (5, 10):
        a, b = split(n)
        (n0, nt), (x, c) = nights("元", n), V.month("元", n)
        WT, JA = dict(b=1, e=1, g=.75 * b, t=.75 * b), {**G.JA, "n": "夜だけの日本株（点数 L）", "x": "昼だけの日本株（点数 H）"}
        i, j, c5 = np.arange(120) % 24, np.arange(120), dict(zip("besgt", H["cut"]))
        cut = dict(b=c5["b"], e=c5["e"], n=.748, x=.75, y=.75, g=c5["g"], t=c5["t"])
        L = {k: v * H[k][i][:, 108:] for k, v in WT.items()}
        L["n"], L["x"], L["y"] = (np.tile(v[120:215], (120, 1)) for v in (n0, DAY * x, S.yields(b, 2.0)))
        mean = {k: v.mean(1, keepdims=True) for k, v in L.items()}
        dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0.0, t=0.0, n=-nt[120:215].mean(), x=-DAY * c[120:215].mean(), y=-(S.yields(b, 0.0) - S.yields(b, 2.0))[120:215].mean())
        good, bad = {k: v - (1 - cut[k]) * mean[k] for k, v in L.items()}, {k: v - mean[k] + dead[k] for k, v in L.items()}
        rng = np.random.default_rng(131)                                 # 第131・154・161・165部と同じくじ
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        U = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in L for d in (0, 1)}
        tot = lambda q: sum(U[k, int(k in q)] for k in L)                # noqa: E731, B023
        rows = []
        for nm, q in (("7つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in JA), ("夜と昼が同時に効かない", "nx"), ("日本株の3つが同時に効かない", "nxy"), ("国内FX の2つが同時に効かない", "be"), ("全部効かない", "benxygt")):
            y = tot(q)[:, :12].sum(1)
            rows.append(dict(世界=nm, 記号=q, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
        T = pd.DataFrame(rows)
        T.round(1).to_csv(os.path.join(OUT, f"worlds_{NAME[n][2:]}.csv"), index=False)
        print(NAME[n], "\n" + T.round(1).to_string(index=False))
        Z = []
        for nm, g, d, st in (("全体（7つの合計）", tot(""), tot("benxygt"), 1000), *((JA[k], U[k, 0], U[k, 1], 500) for k in "benxy")):
            q = G.line(g, st)
            Z.append(dict(線=nm, 円=q, 間違ってやめる3年=G.hit(g, q, 36), 気づける1年=G.hit(d, q, 12), 気づける2年=G.hit(d, q, 24), 気づける3年=G.hit(d, q, 36)))
        Z = pd.DataFrame(Z)
        Z.round(1).to_csv(os.path.join(OUT, f"stops_{NAME[n][2:]}.csv"), index=False)
        print(Z.round(1).to_string(index=False))
        deep, q, one = G.fall(sum(L.values())).max(1), Z.円[0], T[T.記号.str.len() == 1]
        f1 = lambda k: 12 * float(np.median(mean[k])) * cut[k]           # noqa: E731, B023
        r12 = lambda v: float(np.convolve(v[120:215], np.ones(12), "valid").min())      # noqa: E731
        b8 = dict(夜だけの日本株=r12(n0), 昼だけの日本株=DAY * r12(x), 高配当株=-.5 * b * R.PUT, 金=-.15 * b * R.PUT, 暗号資産のトレンド=0.0, ドル円=f1("b"), ユーロドル=f1("e"))
        print("2008年のような年の見積もり", {k: round(v) for k, v in b8.items()}, "合計", round(sum(b8.values())))
        X = [("3. どれか1つが効かなくなっても、真ん中がプラス・マイナス20%以下", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん多いマイナス{one.一年のマイナス.max():.1f}%"),
             ("4. 全部が効かなくなった時に2年で気づける70%以上・本当の並びで線に触れる組10%以下", bool(Z.気づける2年[0] >= 70 and (deep >= q).mean() <= .1), f"線{q:,.0f}円、{Z.気づける2年[0]:.0f}%、{100 * (deep >= q).mean():.1f}%（いちばん深い月末の落ち込みの真ん中{np.median(deep):,.0f}円）")]
        pd.DataFrame(X, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, f"lines_{NAME[n][2:]}.csv"), index=False)
        for v in X:
            print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dict(whole=whole, crash=crash, guard=guard)[CMD]()
