#!/usr/bin/env python3
"""朝8時の前後10分だけ、1日1回で回す形 Q（第267部、2026-12-27）。計画書 research/eight_oclock.md。

使い方：python3 -I -W ignore project/tools/tu_lab.py run <su_lab.py touch と同じ11個> <ru_lab.py prep の npz>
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
OUT = os.path.join(HERE, "..", "research", "eight_oclock")
sys.argv = ["x", "none", *ARG]
import su_lab as SU                                                      # noqa: E402
SU.OUT = OUT
LATE, NOW, BOX = slice(120, 215), slice(192, 215), 168_750.
FORM = {"Q5": (5, 253_125., 562_500., 56_250.), "Q10": (10, 253_125., 562_500., 56_250.), "Q5K": (5, 300_000., 675_000., 0.)}      # 銘柄、1晩の円、夜の株のために置くお金、高配当株と金
STOP = {"夕方版": 55_000., "週末版": 65_000.}                            # 形 D5 のやめる線
TOP, SETS = 40, 20
quiet = lambda: contextlib.redirect_stdout(io.StringIO())                # noqa: E731


def run():
    os.makedirs(OUT, exist_ok=True)
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = SU.tools()
    import op_lab as G                                                   # noqa: E402
    _, _, _, LN, r0, K_ = J.base()                                       # 引ける値段などの表をそろえる
    M, W, Q, V, C = J.M, J.W, J.Q, J.V, J.C
    J.D.T = None
    f, T_ = np.load(ARG[0]), len(M.DAY)
    O, CL = (np.where((f[k] > 0) & np.isfinite(f[k]), f[k], np.nan) for k in "OC")
    move = CL / O - 1                                                    # その日の寄りから引けまで
    score = J.L.ranks("main")
    row = lambda x: np.tile(x, (144, 1))                                 # noqa: E731
    skill = lambda x, u: min(.748 * (x - u)[LATE].mean(), (x - u)[NOW].mean())      # noqa: E731
    pool = {}
    draw = []
    for seed in (131, 238, 7):
        g = np.random.default_rng(seed)
        draw.append((g.integers(0, 144, 40000), (g.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)))

    def stops(w, T, x):
        a, b = (sum(q * red(T[k][0], h(T[k])) for k, q in w.items()) for h in (lambda z: z[2] * z[0].mean(1, keepdims=True), lambda z: z[3]))
        return 100 * max((G.fall(a[p[:, None], t]).max(1) >= x - 1e-9).mean() for p, t in draw), 100 * min((G.fall(b[p[:, None], t])[:, :24].max(1) >= x).mean() for p, t in draw)

    def night(A, n, put, cash, hold_same=False):
        """夜の株。朝8時の注文は、きのう買った分のお金が戻る前に出す。
        返すもの：月の円、範囲に置いた円、1ティックの円、株数を減らした日の割合、続けて選ばれた割合、売りが遅れた日の損、買いが早すぎた日の損（どちらも1日の平均の円）"""
        y, u, t, cut, same, late, early, had = np.zeros(T_), np.zeros(T_), np.zeros(T_), 0, [], [], [], (None, None, None, 0.)
        for d, e, p in A:
            P = W.YEN[d - 1, p]
            q = np.minimum(np.floor(put / n / P), 99)
            used = had[3] if had[0] == d else 0.
            k = SU.shrink(q, SU.top(W, P), cash - used) if len(q) else q
            cut += int((k < q).any())
            w, g = R.LAST[d, p] * k, W.N[e, p]
            tick = np.where(np.isfinite(g), W.TICK[d, p], 0) * w
            if d not in pool:
                pool[d] = np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[LN])]).mean()
            y[e] += (np.nan_to_num(g) * w).sum()
            u[e] += pool[d] * w.sum()
            t[e] += tick.sum()
            m = np.nan_to_num(move[d, p])
            early.append((w / (1 + m) * m).sum())                        # きょうの引けでなく、寄りで買ってしまった
            m = np.nan_to_num(move[e, p])
            late.append((w * (1 + np.nan_to_num(g)) * m).sum())          # 次の朝の寄りでなく、その日の引けで売れた
            if had[0] == d and len(p):
                both = np.isin(p, had[1])
                same.append(both.mean())
                if hold_same and both.any():                             # 続けて選ばれた銘柄は、売らずに昼も持ち続ける
                    k0 = dict(zip(had[1], had[2]))
                    s = np.minimum(k, np.array([k0.get(j, 0) for j in p]))
                    m = np.nan_to_num(move[d, p])
                    y[d] += (s * R.LAST[d, p] / (1 + m) * m).sum()
                    t[d] -= (np.where(both, W.TICK[d, p], 0) * s * R.LAST[d, p]).sum()
            had = (e, p, k, float(w.sum()))
        return Q.month(y), Q.month(u), Q.month(t), 100 * cut / len(A), 100 * float(np.mean(same)), float(np.mean(late[-1943:])), float(np.mean(early[-1943:]))

    def count(name, ed, A, n, put, cash, side, hold_same=False, tag="ふつう"):
        x, u, t, cut, same, late, early = night(A, n, put, cash, hold_same)
        z = put / BOX
        T, B, M2 = dict(L), dict(BAD), dict(MU)
        T["v"] = (row(x[LATE] / z), x[215] / z, .748, -t[LATE].mean() / z)
        B["v"] = (row((x - t)[LATE] / z), (x - t)[215] / z, .597)
        M2["v"] = skill(x, u) / z
        w = dict(b=1, e=1, v=z, **({"y": side / BOX, "g": side / BOX} if side else {"y": 1e-9}))      # Q5K は高配当株も金もなし（数える道具が「2本目の柱」を要るので、ほぼゼロの量を入れる）
        r = U.table({name: w}, T, B, M2, dict(day), v, R, red, stab, {"v": n}).iloc[0]
        miss, see = stops(w, T, STOP[ed])
        ok = r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["事故"] >= 1.887 and r["夜が止まる：1年"] > 0 and r["夜が止まる：マイナス"] <= 20 and r["追い風なし：マイナス"] <= 10
        mid = r["厳しい"] >= 1.887 and r["約定が不利"] >= 1.5 and r["夜が止まる：1年"] > 0
        return dict(形=name, 版=ed, 場合=tag, 見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない", **{k: r[k] for k in SU.SHOW if k in r.index}, 夜の1か月=x[LATE].mean(), 夜の直近2年=x[NOW].mean(),
                    株数を減らした日=cut, 続けて選ばれた割合=same, 売りが遅れた日=late, 買いが早すぎた日=early, 三年で間違って当たる=miss, 二年で気づける=see)

    rows = []
    for ed, r_ in (("夕方版", None), ("週末版", r0)):
        A = {n: J.K.lists(LN, score, n, r_, rest=K_ if r_ is not None and n == 10 else None) for n in (5, 10)}
        for nm, (n, put, cash, side) in FORM.items():
            rows.append(count(nm, ed, A[n], n, put, cash, side))
            if nm != "Q5K":
                rows.append(count(nm, ed, A[n], n, put, cash, side, True, "続けて選ばれた銘柄は持ち続ける"))
        print(ed, "済み", flush=True)
    # 扱いのない銘柄が1割（夕方版の Q5）
    sl, far = pd.DataFrame(score).rolling(V.DAYS[5], min_periods=1).mean().to_numpy(), []
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2019-01-01"))), T_):
        if len(M.pool(i, *M.POOLS[LN])) < 50 or M.NEXT[i] >= T_:
            continue
        p0 = V.pool0(i, *M.POOLS[LN])
        s = sl[i - 1, p0]
        if np.isfinite(s).sum() >= 10:
            far.append((i, int(M.NEXT[i]), p0[np.argsort(-np.nan_to_num(s, nan=-9), kind="stable")[:TOP]]))
    rng, n, put, cash, side = np.random.default_rng(267), *FORM["Q5"]
    for k in range(SETS):
        miss = rng.random(M.N.shape[1]) < .1
        A = []
        for d, e, p in far:
            p = p[~miss[p]][:5]
            A.append((d, e, p[np.isfinite(M.N[d, p])]))
        rows.append(count("Q5", "夕方版", A, n, put, cash, side, tag=f"1割を扱わない{k + 1}"))
    F = pd.DataFrame(rows)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    P = F.copy()
    P[[k for k in F.columns if "：1年" in k or "悪い5%" in k]] /= 1e4
    main = P[~P.場合.str.startswith("1割")]
    print(main.assign(名=main.形 + main.版 + main.場合.replace("ふつう", "").str[:6]).set_index("名").drop(columns=["形", "版", "場合"]).T.to_string(float_format=lambda z: f"{z:.2f}"))
    D = P[P.場合.str.startswith("1割")]
    print(D.describe().loc[["min", "50%", "max"]].round(2).T.to_string())
    print(D.見分け.value_counts().to_dict())
    X = F.set_index(["形", "版", "場合"])
    a, b, c = (X.loc[("Q5", e, s)] for e, s in (("夕方版", "ふつう"), ("週末版", "ふつう"), ("夕方版", "続けて選ばれた銘柄は持ち続ける")))
    q = F[F.場合.str.startswith("1割")].median(numeric_only=True)
    good = q["厳しい"] >= 2.43 and q["約定が不利"] >= 1.887 and q["事故"] >= 1.887 and q["夜が止まる：1年"] > 0 and q["夜が止まる：マイナス"] <= 20 and q["追い風なし：マイナス"] <= 10
    slip = -12 * (a.売りが遅れた日 + a.買いが早すぎた日)
    U_ = [("1. Q5 夕方版が「使ってよい」", a.見分け == "使ってよい", f"{a.厳しい:.2f}・約定が不利{a.約定が不利:.2f}・事故{a.事故:.2f}・夜が止まる{a['夜が止まる：1年']/1e4:.1f}万円（{a['夜が止まる：マイナス']:.1f}%）・追い風なし{a['追い風なし：1年']/1e4:.1f}万円（{a['追い風なし：マイナス']:.1f}%）"),
          ("2. Q5 週末版も「使ってよい」", b.見分け == "使ってよい", f"{b.厳しい:.2f}・約定が不利{b.約定が不利:.2f}・事故{b.事故:.2f}・夜が止まる{b['夜が止まる：マイナス']:.1f}%・追い風なし{b['追い風なし：1年']/1e4:.1f}万円（{b['追い風なし：マイナス']:.1f}%）"),
          ("3. 割り引いた1年19.2万円以上・これから17.0万円以上", a["割り引き：1年"] >= 192_000 and a["これから：1年"] >= 170_000, f"{a['割り引き：1年']/1e4:.2f}万円・{a['これから：1年']/1e4:.2f}万円"),
          ("4. 扱わない銘柄が1割でも真ん中が「使ってよい」", bool(good), f"{q['厳しい']:.2f}・追い風なしのマイナス{q['追い風なし：マイナス']:.1f}%"),
          ("5. 8時をまたぎそこねた日が月に1回ずつでも、1年2.0万円まで", slip <= 20_000, f"{slip:,.0f}円（売りが遅れた日 {a.売りが遅れた日:,.0f}円、買いが早すぎた日 {a.買いが早すぎた日:,.0f}円）"),
          ("6. 続けて選ばれた銘柄を持ち続けても「量を減らして」に残る", c.見分け != "使わない", f"{c.厳しい:.2f}・約定が不利{c.約定が不利:.2f}、続けて選ばれた割合{a.続けて選ばれた割合:.0f}%")]
    pd.DataFrame(U_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for z in U_:
        print("○" if z[1] else "×", z[0], "：", z[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
