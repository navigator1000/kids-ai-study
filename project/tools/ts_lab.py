#!/usr/bin/env python3
"""moomoo 証券の「ひと株」の決まり（引けと朝の寄りだけ）で、形 N5 夕方版を回したら（第265部、2026-12-27）。計画書 research/second_broker.md。

使い方：python3 -I -W ignore project/tools/ts_lab.py run <su_lab.py touch と同じ11個> <ru_lab.py prep の npz>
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
OUT = os.path.join(HERE, "..", "research", "second_broker")
sys.argv = ["x", "none", *ARG]
import su_lab as SU                                                      # noqa: E402
SU.OUT = OUT
LATE, NOW = slice(120, 215), slice(192, 215)                             # 2019年1月〜2026年11月、2025年1月〜
BOX, TOP, SETS, LOST = 168_750., 40, 20, (.1, .3)                        # 上から40銘柄まで用意しておき、扱いのない銘柄を飛ばす


def run():
    os.makedirs(OUT, exist_ok=True)
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = SU.tools()
    M, W, Q, D, V = J.M, J.W, J.Q, J.D, J.V
    row, T_ = (lambda x: np.tile(x, (144, 1))), len(M.DAY)               # noqa: E731
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    LN, score = next(iter(J.L.KEY)), J.L.ranks("main")
    sl, A = pd.DataFrame(score).rolling(V.DAYS[5], min_periods=1).mean().to_numpy(), []
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2019-01-01"))), T_):      # ri_lab.lists（夕方版）と同じ条件で、上から40銘柄
        P = M.pool(i, *M.POOLS[LN])
        if len(P) < 50 or M.NEXT[i] >= T_:
            continue
        p0 = V.pool0(i, *M.POOLS[LN])
        s = sl[i - 1, p0]
        if np.isfinite(s).sum() >= 10:
            A.append((i, int(M.NEXT[i]), p0[np.argsort(-np.nan_to_num(s, nan=-9), kind="stable")[:TOP]], P))
    pool = {e: np.nan_to_num(W.N[e, P]).mean() for _, e, _, P in A}
    T, B = D.T, []
    for x, y in zip(T["st"], T["en"]):
        k = x + np.flatnonzero(T["g"][x:y] == 0)
        if len(k) >= 25:
            s = J.L.P.pos(T["lin"][k]) + J.L.P.pos(T["tree"][k])
            B.append((T["s"][x], k[np.argsort(-s, kind="stable")[:TOP]]))
    put = 1.5 * R.PUT

    def night(miss):
        """夜の株（引けで買い、翌朝の寄りで売る）の、1口あたりの月の円・範囲に置いた円・1ティックの円"""
        y, u, t = np.zeros(T_), np.zeros(T_), np.zeros(T_)
        for d, e, p, _ in A:
            p = p[~miss[p]][:5]
            p = p[np.isfinite(M.N[d, p])]                                # けさ寄らなかった銘柄は買わない（枠は空ける）
            if len(p):
                w, g = R.LAST[d, p] * np.minimum(np.floor(put / 5 / W.YEN[d - 1, p]), 99) / 1.5, W.N[e, p]
                y[e], u[e], t[e] = (np.nan_to_num(g) * w).sum(), pool[e] * w.sum(), (np.where(np.isfinite(g), W.TICK[d, p], 0) * w).sum()
        return Q.month(y), Q.month(u), Q.month(t)

    def noon(miss):
        """昼の株（朝の寄りで買い、引けで売る）の、1.25口の月の円・1ティックの円"""
        y, t = np.zeros(T_), np.zeros(T_)
        for s, o in B:
            o = o[~miss[T["j"][o]]][:5]
            w = np.minimum(np.floor(put / 5 / T["yen"][o]), 99) * T["px"][o]
            y[s], t[s] = (w * T["x"][o]).sum(), (w * T["tick"][o]).sum()
        return SU.DAY * Q.month(y) / 1.5, SU.DAY * Q.month(t) / 1.5
    cut = lambda x, share: share * x[LATE].mean() / x[LATE].mean()       # noqa: E731
    form = dict(b=1, e=1, y=70_312.5 / BOX, g=70_312.5 / BOX, v=1.5, d=1)
    rows = []

    def put_in(name, set_, miss):
        L2, B2, M2 = dict(L), dict(BAD), dict(MU)
        x, u, t = night(miss)
        L2["v"], B2["v"] = (row(x[LATE]), x[215], cut(x, .748), -t[LATE].mean()), (row((x - t)[LATE]), (x - t)[215], cut(x - t, .597))
        M2["v"] = min(.748 * (x - u)[LATE].mean(), (x - u)[NOW].mean())
        z, c = noon(miss)
        L2["d"], B2["d"] = (row(z[LATE]), z[215], cut(z, .75), -c[LATE].mean()), (row((z - c)[LATE]), (z - c)[215], cut(z - c, .75))
        r = U.table({name: form}, L2, B2, M2, dict(day), v, R, red, stab).iloc[0]
        ok = r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["夜が止まる：1年"] > 0 and r["夜が止まる：マイナス"] <= 20 and r["追い風なし：マイナス"] <= 10
        mid = r["厳しい"] >= 1.887 and r["約定が不利"] >= 1.5 and r["夜が止まる：1年"] > 0
        rows.append(dict(場合=name, 組=set_, 見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない", 夜の1口1か月=x[LATE].mean(), 昼の1か月=z[LATE].mean(), **{k: r[k] for k in SU.SHOW}))
    n = M.N.shape[1]
    put_in("全部の銘柄を扱う", 0, np.zeros(n, bool))
    print("第263部の場合 E と同じはずの行：", {k: round(float(rows[0][k]), 3) for k in ("厳しい", "窓", "二〇一九年から", "約定が不利")}, flush=True)
    for q in LOST:
        rng = np.random.default_rng(265)
        for k in range(SETS):
            put_in(f"{round(100 * q)}%を扱わない", k + 1, rng.random(n) < q)
        print("済み", q, flush=True)
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "sets.csv"), index=False)

    # 朝に値段が付かない銘柄（1時間足がある2024年1月から）
    code, first, late = np.load(ARG[0])["code"], {}, []
    dn = M.DAY.astype("datetime64[D]").astype(int)

    def opened(j, d):
        """その日に最初に値段が付いた時（時の数。足がなければ nan）"""
        if j not in first:
            f = os.path.join(ARG[4], f"{code[j]}.npz")
            first[j] = {}
            if os.path.exists(f):
                h = np.load(f)
                k = h["o"] > 0
                a, b = h["t"][k] // 86400, h["t"][k] % 86400 / 3600
                first[j] = pd.Series(b).groupby(a).min().to_dict()
        return first[j].get(int(dn[d]), np.nan)
    lo = np.searchsorted(M.DAY, np.datetime64("2024-01-01"))
    for s, o in B:
        if s >= lo:
            late += [dict(わけ="昼の株を朝に買う", 日=M.DAY[s], 銘柄=code[T["j"][k]], 最初の時=opened(T["j"][k], s), 売り買いの値段=bool(T["ok"][k])) for k in o[:5]]
    for d, e, p, _ in A:
        if e >= lo:
            late += [dict(わけ="夜の株を朝に売る", 日=M.DAY[e], 銘柄=code[j], 最初の時=opened(j, e), 売り買いの値段=bool(np.isfinite(W.N[e, j]))) for j in p[:5]]
    F = pd.DataFrame(late)
    F["昼から"] = F.最初の時 >= 12
    G = F.groupby("わけ").agg(件数=("昼から", "size"), 足がある=("最初の時", "count"), 朝に値段が付かず=("昼から", "sum")).assign(割合=lambda z: 100 * z.朝に値段が付かず / z.足がある)
    G.round(4).to_csv(os.path.join(OUT, "late.csv"))
    F[F.昼から].to_csv(os.path.join(OUT, "late_list.csv"), index=False)
    print(G.round(3).to_string())
    Y = X.copy()
    Y[[k for k in Y.columns if "1年" in k or "悪い5%" in k]] /= 1e4
    num = [k for k in Y.columns if k not in ("場合", "組", "見分け")]
    S_ = pd.concat({w: getattr(Y.groupby("場合")[num], w)() for w in ("median", "min", "max")}).round(2)
    S_.to_csv(os.path.join(OUT, "summary.csv"))
    print(S_.T.to_string())
    print(X.groupby("場合").見分け.value_counts().to_string())
    med = X.groupby("場合")[num].median()

    def judge(r):
        ok = r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["夜が止まる：1年"] > 0 and r["夜が止まる：マイナス"] <= 20 and r["追い風なし：マイナス"] <= 10
        return bool(ok)
    a, b = med.loc["10%を扱わない"], med.loc["30%を扱わない"]
    share = G.loc["昼の株を朝に買う", "割合"]
    U_ = [("1. 扱いのない銘柄が1割の時、真ん中が「使ってよい」", judge(a), f"厳しい{a.厳しい:.2f}、約定が不利{a.約定が不利:.2f}、追い風なしのマイナス{a['追い風なし：マイナス']:.1f}%"),
          ("2. 3割の時も、真ん中が「使ってよい」", judge(b), f"厳しい{b.厳しい:.2f}、約定が不利{b.約定が不利:.2f}、追い風なしのマイナス{b['追い風なし：マイナス']:.1f}%"),
          ("3. 3割のいちばん悪い組でも「量を減らして様子を見る」に残る", bool((X[X.場合 == "30%を扱わない"].見分け != "使わない").all()), f"厳しいのいちばん低い組{X[X.場合 == '30%を扱わない'].厳しい.min():.2f}"),
          ("4. 朝に値段が付かず引けに回る昼の株は、100件に1件より少ない", bool(share < 1), f"{share:.3f}%")]
    pd.DataFrame(U_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U_:
        print("○" if u[1] else "×", u[0], "：", u[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
