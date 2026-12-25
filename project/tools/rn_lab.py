#!/usr/bin/env python3
"""選ぶ力の弱まりが続いたら、おすすめの形はいつまで使えるか（第231部、2026-12-26）。計画書 research/shelf_life.md。

使い方（引数は sj_lab.py と同じ11個）
  python3 -I -W ignore project/tools/rn_lab.py series <11個>     日ごとの選ぶ力（2014〜26年）を research/shelf_life/daily.csv に書く
  python3 -I -W ignore project/tools/rn_lab.py run    <11個>     年ごとの表、3つの道すじ、形ごとの期限、健康診断の線A・B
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
OUT = os.path.join(HERE, "..", "research", "shelf_life")
sys.argv = ["x", "none", *ARG]
import sj_lab as J                                                       # noqa: E402
V, M, W, S, L, C, D, Z, E, R, T4, Q = J.V, J.M, J.W, J.S, J.L, J.C, J.D, J.Z, J.E, J.R, J.T4, J.Q
LATE, NOW, LN, G = J.LATE, J.NOW, next(iter(L.KEY)), J.E.G
LAST = [0.]
RAW = {}                                                                 # 昼の追い風（月の円）。第215部の数え方との差を出すため
YEARS, MAIN = range(2027, 2032), ("形 N5 夕方版", "形 N 夕方版", "形 D 夕方版")
V.DAYS[4], V.WIDE[4], V.FORM["形 D4"] = 2, 1.5, (4, False)
quiet = lambda: contextlib.redirect_stdout(io.StringIO())                # noqa: E731


def series():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    score, z = L.ranks("main"), np.load(os.path.join(ARG[3], "tab_main.npz"))
    for Y in range(2014, 2018):
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j = z["i"][q["e"]], z["j"][q["e"]]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(q["lin"][a:b]) + L.P.pos(q["tree"][a:b])) / 2
    s3, night = pd.DataFrame(score).rolling(3, min_periods=1).mean().to_numpy(), {}
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2014-02-01"))), len(M.DAY)):
        e = int(M.NEXT[i])
        if e >= len(M.DAY) or len(M.pool(i, *M.POOLS[LN])) < 200:
            continue
        P = V.pool0(i, *M.POOLS[LN])
        v = s3[i - 1, P]
        if np.isfinite(v).sum() < 200:
            continue
        p, ok = P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:50]], np.isfinite(M.N[i])
        night[e] = 100 * (np.nan_to_num(W.N[e, p[ok[p]]]).mean() - np.nan_to_num(W.N[e, P[ok[P]]]).mean())
    with quiet():
        D.load(range(2014, 2027))
    T, day = D.T, {}
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == 0)
        if len(k) >= 200:
            o = k[np.argsort(-(L.P.pos(T["lin"][k]) + L.P.pos(T["tree"][k])), kind="stable")[:50]]
            day[int(T["s"][a])] = 100 * (T["x"][o].mean() - T["x"][k].mean())
    F = pd.DataFrame({"夜": pd.Series(night), "昼": pd.Series(day)}).sort_index()
    F.insert(0, "日", [str(M.DAY[e])[:10] for e in F.index])
    F = F[F.日 >= "2014-02-01"]
    F.round(5).to_csv(os.path.join(OUT, "daily.csv"), index=False)
    print(F.iloc[[0, -1]].to_string(index=False), len(F))


def curve(y, v):
    """毎年同じ割合で減る線 a × exp(−b × (年 − 2020)) を、いちばん近く当てる"""
    b = np.linspace(-.1, .6, 701)
    x = np.exp(-np.outer(b, y - 2020))
    a = (x @ v) / (x * x).sum(1)
    k = np.argmin(((v - a[:, None] * x) ** 2).sum(1))
    return a[k], b[k]


def form(nm, X, H, H1, dr):
    """1年ぶんのくじ（夜と昼の選ぶ力を抜いたもの）と、月あたりの夜の選ぶ力・昼の選ぶ力・昼の範囲の平均（円）"""
    n, day = V.FORM[nm]
    b, i, c5 = (4 - V.WIDE[n] - (C.DAY if day else 0)) / 3, np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    tl, zero, q = (lambda v: np.tile(v[LATE], (120, 1))), (lambda v: v - v.mean(1, keepdims=True)), Z.same(b)      # noqa: E731
    x, u = np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    for d, e, p in X:
        if len(p):
            y = R.LAST[d, p] * np.minimum(np.floor(V.WIDE[n] * R.PUT / n / W.YEN[d - 1, p]), 99)
            x[e], u[e] = (np.nan_to_num(W.N[e, p]) * y).sum(), np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[LN])]).mean() * y.sum()
    x, u = Q.month(x), Q.month(u)
    yp, yu = V.N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    A = sum(zero(q[k] * H[k][i][:, 108:]) for k in "bgt") + E.shift(q["e"] * H["e"][i][:, 108:], float(c5["e"]), True) + zero(tl(x)) + zero(tl(b * (yp - yc))) + b * skill(yp, yu, yc, .75)
    mu, tail = 0., 0.
    if day:
        d = T4.legs(n, V.WIDE[n], H1)["d"][0]
        A, mu, t = A + zero(tl(d)), min(.75 * d[LATE].mean(), d[NOW].mean()), np.zeros(len(M.DAY))
        for s, j, k, h, gap, am, pm in G.days(H1, D.T["g"] == 0, G.FIRST):
            o = G.pick(h, n)
            y = np.minimum(np.floor(R.PUT / n / D.T["yen"][k[o]]), 99) * D.T["px"][k[o]] * (1 + np.nan_to_num(am[o])) * np.isfinite(pm[o])
            t[s] = np.nanmean(pm) * y.sum() if np.isfinite(pm).any() else 0.
        tail = C.DAY * Q.month(t)[NOW].mean()                             # 範囲ぜんぶの平均。プラスの分は追い風なので、選ぶ力からも抜いてゼロと置く
    LAST[0] = tail
    return A[dr[0][:, None], dr[1]].sum(1), skill(x, u, 0 * x, .748), mu - tail, min(tail, 0.)


def judge(m, p):
    return np.where((m >= 1e5) & (p <= 10), "○", np.where((m >= 5e4) & (p <= 20), "△", "×"))


def year(F, fn, fd):
    """夜の選ぶ力が fn 倍、昼が fd 倍の、追い風なしの1年（真ん中、マイナスの年の割合）"""
    z, n, d, t = F
    a = z + 12 * (n * fn + d * fd + t)
    return np.median(a), 100 * (a < 0).mean()


def run():
    F = pd.read_csv(os.path.join(OUT, "daily.csv"))
    per, now = pd.PeriodIndex(F.日, freq="M"), (F.日 >= "2025-01-01") & (F.日 < "2026-12-01")
    mon, rec = F[["夜", "昼"]].groupby(per).mean(), F[now][["夜", "昼"]].mean()
    y = np.arange(2014, 2027)
    Y = F[["夜", "昼"]].groupby(F.日.str[:4].astype(int)).mean().loc[y]
    print(Y.round(3).T.to_string(), "\n直近23か月", rec.round(4).to_dict())
    rng, path = np.random.default_rng(231), {}
    for k in "夜昼":
        a, b = curve(y, Y[k].to_numpy())
        g = {v: mon[k][mon.index.year == v].to_numpy() for v in y}
        P = []
        for _ in range(2000):
            w = rng.choice(y, len(y))
            if len(set(w)) >= 3:
                p, q = curve(w, np.array([rng.choice(g[v], len(g[v])).mean() for v in w]))
                P.append(p * np.exp(-q * (np.array(YEARS) - 2020)))
        path[k] = {"横ばい": np.full(len(YEARS), Y[k].loc[2024:2026].mean()), "続き": a * np.exp(-b * (np.array(YEARS) - 2020)), "悪い側": np.quantile(P, .1, 0)}
        print(f"{k}：1年に {100 * (1 - np.exp(-b)):.1f}% ずつ弱まる。", {n: np.round(v, 3).tolist() for n, v in path[k].items()})
    M.ready()
    with quiet():
        D.load(range(2019, 2027))
    H, H1, dr, score, r0, rest = np.load(ARG[1]), G.bars(ARG[4])[0], Z.F.draws(), L.ranks("main"), J.lastrow(0), J.X_.resting()
    X0, keep, B = C.daytable(), (D.T["lin"].copy(), D.T["tree"].copy()), {}
    for nm in ("形 N5", "形 N", "形 D", "形 D5", "形 D4"):
        B[nm + " 夕方版"] = form(nm, V.lists(LN, score, V.FORM[nm][0])[1], H, H1, dr)
        RAW[nm + " 夕方版"] = LAST[0]
    C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
    for nm in ("形 N5", "形 N", "形 D"):
        A = J.lists(LN, score, V.FORM[nm][0], r0)
        B[nm + " 週末版"] = form(nm, [(d, e, p[~rest[e, p]]) for d, e, p in A] if nm != "形 N5" else A, H, H1, dr)
        RAW[nm + " 週末版"] = LAST[0]
    D.T["lin"], D.T["tree"] = keep
    rows = []
    for nm, f in B.items():
        m, p = year(f, 1., 1.)
        rows.append(dict(形=nm, 道すじ="いま（直近23か月）", 年="", 夜=1., 昼=1., 追い風なしの1年=m, マイナスの年=p, 判定=str(judge(m, p))))
        for w in ("横ばい", "続き", "悪い側"):
            for c, t in enumerate(YEARS):
                a, b = (path[k][w][c] / rec[k] for k in "夜昼")
                m, p = year(f, a, b)
                rows.append(dict(形=nm, 道すじ=w, 年=t, 夜=a, 昼=b, 追い風なしの1年=m, マイナスの年=p, 判定=str(judge(m, p))))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "years.csv"), index=False)
    T["見る"] = [f"{a}{m / 1e4:.1f}({p:.0f}%)" for a, m, p in zip(T.判定, T["追い風なしの1年"], T.マイナスの年)]
    print(T[T.年 != ""].pivot(index=["道すじ", "形"], columns="年", values="見る").to_string())
    print(T[T.年 == ""][["形", "見る"]].to_string(index=False))
    s, edge = np.arange(0, 2.0001, .005), []
    for nm, f in B.items():
        j = np.array([str(judge(*year(f, x, x))) for x in s])
        ok, go = s[np.flatnonzero(j != "○").max() + 1] if (j != "○").any() else 0., s[np.flatnonzero(j == "×").max() + 1] if (j == "×").any() else 0.
        edge.append(dict(形=nm, 元の数字=year((f[0], f[1], f[2] + RAW.get(nm, 0.), 0.), 1., 1.)[0], 円_夜の選ぶ力=12 * f[1], 円_昼の選ぶ力=12 * f[2], 円_昼の範囲=12 * f[3], 円_ほか=np.median(f[0]), まるの境目=ok, ばつの境目=go, 夜のまるの境目=ok * rec.夜, 夜のばつの境目=go * rec.夜))
    K = pd.DataFrame(edge)
    K.round(4).to_csv(os.path.join(OUT, "edges.csv"), index=False)
    print(K.round(3).to_string(index=False))
    json.dump({"直近の強さ": rec.round(5).to_dict(), "形": {nm: dict(夜=round(12 * f[1]), 昼=round(12 * f[2]), 昼の範囲=round(12 * f[3]), 分位=np.quantile(f[0], np.linspace(0, 1, 201)).round().tolist()) for nm, f in B.items()}},
              open(os.path.join(OUT, "forms.json"), "w"), ensure_ascii=False)
    # 健康診断の線A・B（直前12か月の平均）
    x, res = mon.loc["2019-01":"2026-11"], {}
    lab = x.rolling(12).mean().dropna()
    H_ = pd.DataFrame({nm: [str(judge(*year(B[nm], a / rec.夜, b / rec.昼))) for a, b in lab[["夜", "昼"]].to_numpy()] for nm in B}, index=lab.index)
    H_.to_csv(os.path.join(OUT, "history.csv"))
    print(H_.apply(lambda v: v.value_counts()).fillna(0).astype(int).T.to_string())
    res["A"] = {nm: int((H_[nm] == "×").sum()) for nm in MAIN}
    late, zero = {nm: [] for nm in B}, x - x.mean()
    for c in range(12, len(x) - 24):                                     # c 番目の月から、効き目がゼロになる
        w = pd.concat([x.iloc[:c], zero.iloc[c:]]).rolling(12).mean().iloc[c:c + 24]
        for nm in B:
            j = [str(judge(*year(B[nm], a / rec.夜, b / rec.昼))) for a, b in w.to_numpy()]
            late[nm].append(j.index("×") + 1 if "×" in j else 99)
    res["B"] = {nm: (float(np.median(v)), int(np.max(v))) for nm, v in late.items()}
    a, b = max(res["A"].values()) == 0, max(res["B"][nm][0] for nm in MAIN) <= 12
    print("○" if a else "×", "線A 本命3つが × になった月末の数（84回のうち）", res["A"])
    print("○" if b else "×", "線B 効き目がゼロになってから × が出るまでの月数（真ん中、いちばん遅い）", res["B"])


if __name__ == "__main__":
    globals()[CMD]()
