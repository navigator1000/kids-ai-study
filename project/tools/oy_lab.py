#!/usr/bin/env python3
"""夜だけの日本株の選び方を、17の数字をまとめた点数にする（第159部、2026-12-25）。計画書 research/night_mix.md。

使い方
  python3 -I -W ignore project/tools/oy_lab.py fit|run <kn の npz> <sv の npz> <kw の npz> [<取引の一覧を書く場所>]
  python3 -I -W ignore project/tools/oy_lab.py list|gap|real <kn の npz> <sv の npz> <kw の npz> <1時間足 または 1分足の場所>
    fit：2018年12月までだけで重みを決めて保存する、run：確かめ、list：足りない銘柄の一覧、gap：約定が数分ずれた時（1時間足）、real：始値が本物か（1分足）
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "look", *ARG[:3]]
import ok_lab as A                                                       # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "night_mix")
ONE, N10, RIDGE = 16_875, 10, 5.0
MAIN = ((500, 2000), (0, .001))
POOLS = {"（本番）501〜2000位": MAIN, "A 2001〜3000位": ((2000, 3000), (0, .001)), "B 1〜500位": ((0, 500), (0, .001)), "C 1ティック0.1〜0.2%": ((500, 2000), (.001, .002))}
NAMES = ["今朝の窓", "夜の平均5日", "夜の平均20日", "夜の平均60日", "夜の平均240日", "夜の平均÷ばらつき240日", "昼の平均5日", "昼の平均20日", "昼の平均240日", "前の日の昼", "直前20日の上がり", "直前240日の上がり", "売買の増え方", "売買代金", "夜の値動きの大きさ", "昼の値動きの大きさ", "株価の高さ"]
s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731


def ready(end=None):
    global DAY, N, X, FE, SDN, NEXT, S0, END
    A.load()
    DAY = W.DAY.astype("datetime64[D]")
    N, X = W.N.copy(), K.X.copy()
    END = len(DAY) if end is None else int(np.searchsorted(DAY, np.datetime64(end)))
    N[END:], X[END:] = np.nan, np.nan
    rest = (np.nan_to_num(K.V) > 0).sum(1) < 300                         # 祝日なのに行がある日（2017〜18年に20日）
    NEXT = np.arange(len(DAY)) + 1
    for i in range(len(DAY) - 2, -1, -1):
        if rest[i + 1]:
            NEXT[i] = NEXT[i + 1]
    CC = (1 + N) * (1 + X) - 1
    m = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7)).mean().to_numpy()      # noqa: E731
    s = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7)).std().to_numpy()       # noqa: E731
    v5, v60 = m(np.nan_to_num(K.V), 5), m(np.nan_to_num(K.V), 60)
    sn, SDN = s(N, 240), s(N, 60)
    FE = [m(N, 5), m(N, 20), m(N, 60), m(N, 240), m(N, 240) / sn, m(X, 5), m(X, 20), m(X, 240), X, m(CC, 20), m(CC, 240), np.log(v5 / v60), np.log(np.maximum(v60, 1)), sn, s(X, 60), np.log(np.where(W.YEN > 0, W.YEN, np.nan))]
    S0 = int(np.searchsorted(DAY, np.datetime64("2010-08-01")))


def z(v):
    """範囲の中の順位を、平均0・ばらつき1に直す（欠けは0）"""
    k, o = np.isfinite(v), np.zeros(len(v))
    if k.sum() > 30:
        q = pd.Series(v[k]).rank().to_numpy()
        o[k] = (q - q.mean()) / max(q.std(), 1e-9)
    return o


def pool(i, rank, tick):
    """i の引けの注文の時に分かっている数字だけで決める範囲。今朝まだ寄っていない株は外す"""
    P = K.pool(i, 4500)
    t = W.TICK[i - 1, P]
    P = P[(t > 0) & (t <= .01)][rank[0]:rank[1]]
    t = W.TICK[i - 1, P]
    return P[(t > tick[0] * (1 + 1e-6)) & (t <= tick[1] * (1 + 1e-6)) & (np.nan_to_num(W.YEN[i - 1, P], nan=1e9) <= ONE) & np.isfinite(N[i, P])]


def table(i, P):
    return np.array([z(N[i, P])] + [z(f[i - 1, P]) for f in FE]).T


def slope(a):
    """1日ごとの横並びの回帰の係数"""
    B = []
    for i in range(*a):
        s = NEXT[i]
        P = pool(i, *MAIN)
        if s >= END or len(P) < 100:
            continue
        y, q = N[s, P], SDN[i - 1, P]
        k = np.isfinite(y) & (q > 0)
        if k.sum() < 100:
            continue
        P, y, q = P[k], y[k], np.maximum(q[k], .7 * np.median(q[k]))
        y = np.clip((y - (y / q).sum() / (1 / q).sum()) / q, -4, 4)
        T = table(i, P)
        B.append((i, *np.linalg.solve(T.T @ T + RIDGE * np.eye(T.shape[1]), T.T @ (y - y.mean()))))
    return B


def parts(a, b, n=8):
    e = np.linspace(a, b, n + 1).astype(int)
    return list(zip(e[:-1], e[1:]))


def fit():
    os.makedirs(OUT, exist_ok=True)
    ready("2019-01-01")
    with mp.get_context("fork").Pool(4) as p:
        B = np.array([v for q in p.map(slope, parts(S0, END - 1)) for v in q])
    i, B = B[:, 0], B[:, 1:]
    h = i < np.searchsorted(DAY, np.datetime64("2014-10-01"))
    t = lambda v: v.mean(0) / v.std(0, ddof=1) * len(v) ** .5            # noqa: E731
    T = pd.DataFrame(dict(数字=NAMES, 重み=100 * B.mean(0), t=t(B), 前半=100 * B[h].mean(0), 後半=100 * B[~h].mean(0)))
    T.round(3).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    json.dump(dict(names=NAMES, w=[float(v) for v in B.mean(0)], nights=len(B)), open(os.path.join(OUT, "weights.json"), "w"), ensure_ascii=False)
    print("重みを決めた夜の数", len(B))
    print(T.round(2).to_string(index=False))


def weights():
    w = np.array(json.load(open(os.path.join(OUT, "weights.json")))["w"])
    e = np.eye(len(NAMES))
    return {"M 17の数字": w, "S 窓−昼の平均20日": e[0] - e[7], "いまの点数（毎日選び直し）": e[4], "M から今朝の窓を抜く": w * (np.arange(len(NAMES)) > 0)}


def play(a):
    """日ごとの円（10銘柄 × 1万6,875円）と、1ティックの費用、範囲の平均（%）、選んだ銘柄"""
    (lo, hi), nm, ws, n, seed = a
    D = len(DAY)
    o = {k: [np.zeros(D), np.zeros(D), []] for k in ws}
    u = np.zeros(D)
    for i in range(lo, hi):
        s = NEXT[i]
        if s >= END:
            continue
        P = pool(i, *POOLS[nm])
        if len(P) < 5 * n:
            continue
        T = table(i, P)
        u[s] = np.nan_to_num(N[s, P]).mean()
        for k, w in ws.items():
            j = P[np.argsort(-(T @ w), kind="stable")[:n]] if w is not None else np.random.default_rng((seed, i, int(k))).choice(P, n, replace=False)
            q = np.minimum(np.floor(ONE * N10 / n / W.YEN[i - 1, j]), 99)
            y = R.LAST[i, j] * q
            g = N[s, j]
            o[k][0][s], o[k][1][s] = (np.nan_to_num(g) * y).sum(), (np.where(np.isfinite(g), W.TICK[i, j], 0) * y).sum()
            if w is not None:
                o[k][2].append((i, s, j, q, y, g))
    return o, u


def merge(Z):
    o = {k: [sum(z[0][k][0] for z in Z), sum(z[0][k][1] for z in Z), [v for z in Z for v in z[0][k][2]]] for k in Z[0][0]}
    return o, sum(z[1] for z in Z)


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    ws = weights()
    late = (W.M >= 120) & (W.M < 215)
    jobs = [(c, nm, ws, N10, 0) for nm in POOLS for c in parts(S0, len(DAY) - 1)]
    with mp.get_context("fork").Pool(4) as p:
        Z = p.map(play, jobs, chunksize=1)
        fk = p.map(play, [(c, "（本番）501〜2000位", {str(v): None for v in range(200)}, N10, 159) for c in parts(int(np.searchsorted(W.M, 120)) - 1, len(DAY) - 1)], chunksize=1)
    rows, keep = [], {}
    for g, nm in enumerate(POOLS):
        o, u = merge(Z[8 * g:8 * g + 8])
        keep[nm] = o
        for k, (r, t, bk) in o.items():
            m0, m1 = Q.month(r), Q.month(r - t)
            e = 100 * r[late] / (ONE * N10) - 100 * u[late]
            rows.append(dict(範囲=nm, 点数=k, 二〇一九年から=stab(m0[120:215]), 一ティック不利=stab(m1[120:215]), 二一から二三年=stab(m0[144:180]), 二四から二六年=stab(m0[180:215]), 一位の窓=stab(m0[173:215]), 二〇一〇から一八年=stab(m0[19:120]), 一〇から一八年の一ティック不利=stab(m1[19:120]),
                             一晩の平均=100 * r[late & (r != 0)].mean() / (ONE * N10), 範囲との差のt=tval(e), 一年の万円=m0[120:215].mean() * 12 / 1e4, 一年の一ティック=(m0 - m1)[120:215].mean() * 12 / 1e4, 悪い月=m0[120:215].min(), 十二月=m0[215]))
    T = pd.DataFrame(rows).set_index(["範囲", "点数"])
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(T.round(2).to_string())
    o, _ = merge(fk)
    f95 = float(np.quantile([stab(Q.month(v[0])[120:215]) for v in o.values()], .95))
    print("でたらめ200組の95%点", r4(f95))
    G = [R.series(v, lots=R.PUT) for v in range(HOLD)]
    a0, a1 = np.array([Q.month(x) for x, *_ in G]), np.array([Q.month(x - c) for x, c, *_ in G])
    olds = {k: float(np.median([stab(f(x)) for x in v])) for k, v, f in (("全体", a0, lambda x: x[120:215]), ("不利", a1, lambda x: x[120:215]), ("前半", a0, lambda x: x[144:180]), ("後半", a0, lambda x: x[180:215]))}
    print("いまの点数（20営業日ごとの選び直し、20通りの真ん中）", {k: round(v, 2) for k, v in olds.items()})
    H, dr = np.load(ARG[1]), F.draws()
    Y = {t: (np.tile(Q.month(A.leg(3, 0, one=R.PUT / 9, times=t)[0]), (HOLD, 1)), .75) for t in (2.0, 4.0)}
    cut = lambda v, c: min(c, max(0.0, float(v[19:120].mean() / max(v[120:215].mean(), 1))))      # noqa: E731
    L = [("形 A（いまの点数）", (a0, .748), Y[2.0]), ("形 A（約定が不利）", (a1, .597), Y[4.0])]
    main = keep["（本番）501〜2000位"]
    for k in ("M 17の数字", "S 窓−昼の平均20日", "M から今朝の窓を抜く"):
        r, t, _ = main[k]
        v0, v1 = Q.month(r), Q.month(r - t)
        L += [(f"夜の株を {k} に", (np.tile(v0, (HOLD, 1)), cut(v0, .748)), Y[2.0]), (f"夜の株を {k} に（約定が不利）", (np.tile(v1, (HOLD, 1)), cut(v1, .597)), Y[4.0])]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, dict(s=0, g=.75, t=.75), [n, y], dr), 夜の割り引き=n[1]) for nm, n, y in L]).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).to_string())
    x = Q.month(main["M 17の数字"][0])
    yr = pd.DataFrame({k: {y: Q.month(main[k][0])[12 * (y - 2009):12 * (y - 2009) + 12].sum() for y in range(2011, 2027)} for k in main})
    yr.round(-2).to_csv(os.path.join(OUT, "years.csv"))
    print("年ごとの円（M）", {y: int(v) for y, v in yr["M 17の数字"].round(-2).items()})
    print("月の相関（M、2019年から）：いまの点数の夜の株", r4(np.corrcoef(x[120:215], a0.mean(0)[120:215])[0, 1]), "・高配当", r4(np.corrcoef(x[120:215], Y[2.0][0][0][120:215])[0, 1]))
    np.savez_compressed(os.path.join(ARG[3], "night_mix_month.npz") if len(ARG) > 3 else os.path.join(OUT, "month.npz"), **{f"r{i}": np.array([Q.month(main[k][0]), Q.month(main[k][1])]) for i, k in enumerate(main)})
    if len(ARG) > 3:
        b = [(str(DAY[i]), str(DAY[s]), str(K.CODE[c]), int(q), float(R.LAST[i, c]), float(g)) for k in ("M 17の数字",) for i, s, j, qq, yy, gg in main[k][2] for c, q, g in zip(j, qq, gg)]
        pd.DataFrame(b, columns=["買った日", "売った日", "銘柄", "株数", "終値", "夜の成績"]).to_csv(os.path.join(ARG[3], "night_mix_trades.csv"), index=False)
    h, q, p1 = T.loc[("（本番）501〜2000位", "M 17の数字")], O.loc["夜の株を M 17の数字 に"], O.loc["夜の株を M 17の数字 に（約定が不利）"]
    oth = [(nm[:1], T.loc[(nm, "M 17の数字")].二〇一九年から, T.loc[(nm, "いまの点数（毎日選び直し）")].二〇一九年から) for nm in POOLS if nm[0] in "ABC"]
    V = [("1. M だけで3.0以上・1ティック不利で2.0以上・どちらの半分もいまの点数より高い", h.二〇一九年から >= 3 and h.一ティック不利 >= 2 and h.二一から二三年 > olds["前半"] and h.二四から二六年 > olds["後半"], "・".join(r4(h[k]) for k in ("二〇一九年から", "一ティック不利", "二一から二三年", "二四から二六年"))),
         ("2. 見ていない3つの範囲のすべてで、いまの点数より高い", all(b > c for _, b, c in oth), "、".join(f"{n} {r4(b)}（{r4(c)}）" for n, b, c in oth)),
         ("3. 取り替えて2.53以上・窓3.38以上・2019年から3.65以上", q["割り引き十二月"] >= 2.53 and round(q["一位の窓"], 2) >= 3.38 and round(q["二〇一九年から"], 2) >= 3.65, s3(q)),
         ("4. 約定が不利でも2.17以上", p1["割り引き十二月"] >= 2.17, s3(p1))]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


def recent(day, n):
    """day から後の、M といまの点数の上位 n 銘柄（買った日・売った日・銘柄）"""
    ready()
    ws = {k: v for k, v in weights().items() if k[0] in "Mい" and "抜く" not in k}
    lo = int(np.searchsorted(DAY, np.datetime64(day)))
    with mp.get_context("fork").Pool(4) as p:
        o, _ = merge(p.map(play, [(c, "（本番）501〜2000位", ws, n, 0) for c in parts(lo, len(DAY) - 1)], chunksize=1))
    return {k: v[2] for k, v in o.items()}


def codes():
    """1時間足（2025年から）と1分足（直近4週間、上位30）で、まだ手元にない銘柄"""
    a, b = recent("2024-12-30", N10), recent("2026-11-25", 30)
    u = lambda o: sorted({str(K.CODE[c]) for v in o.values() for x in v for c in x[2]})     # noqa: E731
    print("H1", " ".join(u(a)))
    print("M1", " ".join(u(b)))


def hourly(d1h, names=None):
    """kz_lab.prices と同じ決まり（最初の値段＝9時5分ごろ、最後の値段＝15時24分ごろ）を、日ごとの繰り返しなしで読む"""
    z = np.load(ARG[0])
    none = ~(K.V > 0)
    O, C, D = (z[k].astype(float) for k in "OCD")
    O[~(O > 0) | none | np.load(ARG[2])["err"]], C[~(C > 0) | none] = np.nan, np.nan
    O5, C5 = np.full(C.shape, np.nan), np.full(C.shape, np.nan)
    dn, col = z["days"].astype(int), {str(c): j for j, c in enumerate(K.CODE)}
    for f in names or os.listdir(d1h):
        h, j = np.load(os.path.join(d1h, f)), col[f[:4]]
        t, o, c = h["t"], h["o"], h["c"]
        k = (o > 0) & (t % 86400 < 15.45 * 3600)
        t, o, c = t[k], o[k], c[k]
        d, a = np.unique(t // 86400, return_index=True)
        b = np.r_[a[1:], len(t)] - 1
        i = np.minimum(np.searchsorted(dn, d), len(dn) - 1)
        g = dn[i] == d
        u, v = g & (t[a] % 86400 < 10 * 3600), g & (t[b] % 86400 >= 15 * 3600)
        O5[i[u], j], C5[i[v], j] = o[a[u]], c[b[v]]
    O5[np.abs(O5 / O - 1) > .15], C5[np.abs(C5 / C - 1) > .15] = np.nan, np.nan
    return O, C, D, O5, C5


def gap():
    rc = recent("2024-12-30", N10)
    O, C, D, O5, C5 = hourly(ARG[3])
    rows = []
    for k, bk in rc.items():
        i, s, j, w = (np.concatenate(v) for v in zip(*[(np.full(len(x[2]), x[0]), np.full(len(x[2]), x[1]), x[2], x[4]) for x in bk]))
        g = np.concatenate([x[5] for x in bk])
        have = np.isfinite(g) & np.isfinite(O5[s, j]) & np.isfinite(C5[i, j]) & np.isfinite(C[i, j]) & (W.M[s] < 215)
        for nb, B in (("公式の引け", C), ("15時24分ごろ", C5)):
            for ns, P in (("公式の寄り", O), ("9時5分ごろ", O5)):
                r = np.where(have, (P[s, j] + D[s, j]) / B[i, j] - 1, 0) * w
                y = np.bincount(s, r, len(DAY))
                rows.append(dict(点数=k, 買い=nb, 売り=ns, 一晩の平均=100 * r[have].sum() / w[have].sum(), 安定度=stab(Q.month(y)[192:215]), 値段のそろった割合=100 * have.sum() / np.isfinite(g).sum()))
    T = pd.DataFrame(rows)
    T["残る割合"] = 100 * T.一晩の平均 / T.groupby("点数").一晩の平均.transform("first")
    T.round(3).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print(T.round(3).to_string(index=False))
    h = T[T.点数.str.startswith("M")].残る割合.iloc[3]
    print("○" if h >= 50 else "×", "6. 約定が数分ずれても50%以上が残る ：", f"{h:.0f}%")


def real():
    z = np.load(ARG[0])
    O, C, D = (z[k].astype(float) for k in "OCD")
    first = {}
    rc = recent("2026-11-25", 30)
    at = {int(d.astype("datetime64[D]").astype(int)): i for i, d in enumerate(DAY)}
    col = {str(c): j for j, c in enumerate(K.CODE)}
    for d in ARG[3:]:
        for f in os.listdir(d):
            r = json.load(open(os.path.join(d, f)))["chart"]["result"][0]
            q = r["indicators"]["quote"][0]
            for t, o in zip(r["timestamp"], q["open"]):
                if o and (t + 32400) % 86400 == 9 * 3600 and (t + 32400) // 86400 in at:
                    first.setdefault((at[(t + 32400) // 86400], col[f[:4]]), o)
    rows = []
    for k, bk in rc.items():
        x = [(s, c, O[s, c], first[s, c], C[i, c], D[s, c], a < 10) for i, s, j, *_ in bk for a, c in enumerate(j) if (s, c) in first and O[s, c] > 0 and C[i, c] > 0]
        for nm, y in (("上位10", [v for v in x if v[6]]), ("上位30", x)):
            y = np.array([v[:6] for v in y], float)
            n0, n1 = (y[:, 2] + y[:, 5]) / y[:, 4] - 1, (y[:, 3] + y[:, 5]) / y[:, 4] - 1
            rows.append(dict(点数=k, 銘柄=nm, 銘柄と日の数=len(y), 同じ割合=100 * np.mean(np.abs(y[:, 2] / y[:, 3] - 1) < 1e-6), 差の平均=100 * np.mean(y[:, 2] / y[:, 3] - 1), 日足の始値で=100 * n0.mean(), 一分足の始値で=100 * n1.mean(), 残る割合=100 * n1.mean() / n0.mean()))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "real.csv"), index=False)
    print(T.round(3).to_string(index=False))
    h = T[T.点数.str.startswith("M")].残る割合.iloc[1]
    print("○" if h >= 80 else "×", "5. 1分足の始値で数え直しても80%以上が残る（上位30） ：", f"{h:.0f}%")


if __name__ == "__main__":
    dict(fit=fit, run=run, list=codes, gap=gap, real=real)[CMD]()
