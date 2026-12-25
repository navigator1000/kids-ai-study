#!/usr/bin/env python3
"""月1回つくる20銘柄の表を、毎朝「今朝の窓」で並べて5銘柄を選ぶ（第198部）。ひと月ずっと同じ5銘柄（第199部、2026-12-25）。計画書 research/watch_list.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/ql_lab.py run|fixed <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz>
  python3 -I -W ignore project/tools/ql_lab.py guard <同じ6つ> <recount_list.py の npz>                                        守りと数え直し（第200部）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "x", *ARG[:5]]
import qi_lab as I                                                       # noqa: E402
S, D, Q, F, R, stab = I.S, I.D, I.Q, I.F, I.R, I.stab
P = D.P if hasattr(D, "P") else D.CC_.P                                  # pb_lab
M, W, K = P.M, P.W, P.K
OUT = os.path.join(HERE, "..", "research", "watch_list")
KEY = {"（本番）501〜2000位": "main", "A 2001〜3000位": "A", "B 1〜500位": "B", "C 1ティック0.1〜0.2%": "C"}
FORM = dict(b=1, e=1, g=.625, t=.625, s=0)


def ranks(key):
    """点数 L（足し算と木の、範囲の中の順位の平均）を、日×銘柄の表にする。main は2018年から、ほかは2019年から"""
    z, L = np.load(os.path.join(ARG[3], f"tab_{key}.npz")), np.full(M.N.shape, np.nan, np.float32)
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    for Y in range(2018 if key == "main" else 2019, 2027):
        if Y == 2018:
            q = np.load(os.path.join(ARG[3], "early_2018.npz"))
            e, lin, tree = q["e"], q["lin"], q["tree"]
        else:
            q, e = np.load(os.path.join(ARG[3], f"score_{Y}.npz")), np.flatnonzero(yr[z["i"]] == Y)
            lin, tree = q[key + "_lin"], q[key + "_tree"]
        i, j = z["i"][e], z["j"][e]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            L[i[a], j[a:b]] = (P.pos(lin[a:b]) + P.pos(tree[a:b])) / 2
    return L


def pick(key, sl, size, n, kth=1, how="窓", first="2019-01-01", gap=None):
    """売る日 e ごとの、選んだ銘柄。表は毎月 kth 番目の営業日に作り直す"""
    gap = M.N if gap is None else gap
    lo = int(np.searchsorted(M.DAY, np.datetime64(first)))
    out, mem, month, c = [], None, None, 0
    for i in range(lo, len(M.DAY)):
        B = M.pool(i, *M.POOLS[key])
        if len(B) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        m = M.DAY[i].astype("datetime64[M]")
        month, c = (month, c + 1) if m == month else (m, 1)
        if c == kth or mem is None:
            v = sl[i - 1, B]
            if np.isfinite(v).sum() < size:
                continue
            mem = B[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:size]]
        q = mem[np.isin(mem, B)]
        if how == "窓":
            q = q[np.argsort(-np.nan_to_num(gap[i, q], nan=-9), kind="stable")]
        out.append((i, int(M.NEXT[i]), q[:n]))
    return out


def yen(A, n, put):
    """選んだ銘柄から、月の円と1ティックの円（pb_lab.play と同じ数え方）"""
    y, t = np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    for d, e, p in A:
        g = W.N[e, p]
        v = R.LAST[d, p] * np.minimum(np.floor(put / n / W.YEN[d - 1, p]), 99)
        y[e], t[e] = (np.nan_to_num(g) * v).sum(), (np.where(np.isfinite(g), W.TICK[d, p], 0) * v).sum()
    return Q.month(y), Q.month(t)


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    q = {k: FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    mean = lambda L: pd.DataFrame(L).rolling(20, min_periods=10).mean().to_numpy()       # noqa: E731
    put = 1.5 * R.PUT
    L = ranks("main")
    sl = mean(L)
    LN = next(iter(KEY))
    rows = []

    def form(nm, A, n=5):
        a, t = yen(A, n, put)
        o, b = I.total(H, q, [(tile(a), .748), (y2, .75)], dr), I.total(H, q, [(tile(a - t), .597), (y4, .75)], dr)
        r = dict(選び方=nm, **o, 約定が不利=b["厳しい"], 夜だけの安定度=stab(a[120:215]), 夜だけ一ティック不利=stab((a - t)[120:215]), 直近2年の安定度=stab(a[192:215]), 夜の一年=12 * a[120:215].mean(), 直近2年の一年=12 * a[192:215].mean(), 十二月=a[215])
        rows.append(r)
        return r, a, t
    n0, nt = D.CC_.nights(["L 半分ずつ"], 5, put)["L 半分ずつ"]
    o = I.total(H, q, [(tile(n0), .748), (y2, .75)], dr)
    rows.append(dict(選び方="形 D5（毎朝1,500銘柄を並べ直す）", **o, 約定が不利=I.total(H, q, [(tile(n0 - nt), .597), (y4, .75)], dr)["厳しい"], 夜だけの安定度=stab(n0[120:215]), 夜だけ一ティック不利=stab((n0 - nt)[120:215]), 直近2年の安定度=stab(n0[192:215]), 夜の一年=12 * n0[120:215].mean(), 直近2年の一年=12 * n0[192:215].mean(), 十二月=n0[215]))
    main_ = pick(LN, sl, 20, 5)
    A0, a0, t0 = form("本番：20銘柄の表 → 今朝の窓の5銘柄", main_)
    SH = [form(f"表を作り直すのが{k}番目の営業日", pick(LN, sl, 20, 5, k))[0] for k in (6, 11, 16)]
    form("参考：表の上から5銘柄をひと月そのまま", pick(LN, sl, 20, 5, how="順"))
    form("参考：30銘柄の表", pick(LN, sl, 30, 5))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.drop(columns=["月末の落ち込み"]).round(2).to_string(index=False))
    # 4. 見ていない3つの範囲
    U = []
    for nm, key in list(KEY.items())[1:]:
        s2 = mean(ranks(key))
        a, b = (yen(pick(nm, z, size, 5, how=h, first="2019-02-01"), 5, put)[0][121:215] for z, size, h in ((s2, 20, "窓"), (M.FE[3], 5, "順")))
        U.append(dict(範囲=nm, かんたん版=stab(a), 夜の平均240日=stab(b), かんたん版の一年=12 * a.mean(), 夜の平均240日の一年=12 * b.mean()))
    U = pd.DataFrame(U)
    U.round(3).to_csv(os.path.join(OUT, "ranges.csv"), index=False)
    print(U.round(2).to_string(index=False))
    # 5. 10時の前日比で並べる（1時間足がある銘柄だけ、2025年から）
    X, a = np.load(ARG[5]), np.load(ARG[0])
    O = np.where((a["O"] > 0) & (K.V > 0), a["O"], np.nan).astype(float)
    now = X["c"] / O * (1 + M.N) - 1                                     # 前の終値 → 9時の足の終わり（10時）
    now = np.where(np.abs(now) < .3, now, np.nan)
    both = np.where(np.isfinite(now), M.N, np.nan)
    g1, g2 = (pick(LN, sl, 20, 5, first="2025-01-06", gap=v) for v in (both, now))
    R1 = []
    for (d, e, p), (_, _, u) in zip(g1, g2):
        ok = np.isfinite(both[d, p]).all() and np.isfinite(now[d, u]).all()
        if ok:
            R1.append((np.nan_to_num(W.N[e, p]).mean(), np.nan_to_num(W.N[e, u]).mean(), np.isin(u, p).mean()))
    R1 = np.array(R1)
    print("10時の前日比：晩", len(R1), "始値で並べた1晩", round(100 * R1[:, 0].mean(), 3), "10時の前日比で並べた1晩", round(100 * R1[:, 1].mean(), 3), "同じ銘柄の割合", round(R1[:, 2].mean(), 3))
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    ratio = R1[:, 1].mean() / R1[:, 0].mean()
    V = [("1. 2.43以上・窓3.38以上・2019年から3.65以上", r2(A0["厳しい"]) >= 2.43 and r2(A0["窓"]) >= 3.38 and r2(A0["二〇一九年から"]) >= 3.65, f"{A0['厳しい']:.2f}・{A0['窓']:.2f}・{A0['二〇一九年から']:.2f}"),
         ("2. 約定が不利でも2.07以上", r2(A0["約定が不利"]) >= 2.07, f"{A0['約定が不利']:.2f}"),
         ("3. 作り直す日をずらしても3通りとも2.2以上", all(r2(v["厳しい"]) >= 2.2 for v in SH), "・".join(f"{v['厳しい']:.2f}" for v in SH)),
         ("4. 見ていない3つの範囲で、夜の平均240日を上回る", bool((U.かんたん版 > U.夜の平均240日).all()), "、".join(f"{x.かんたん版:.2f}対{x.夜の平均240日:.2f}" for x in U.itertuples())),
         ("5. 10時の前日比で並べても、1晩の平均が80%以上", ratio >= .8, f"{100 * ratio:.0f}%（{len(R1)}晩）")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


def fixed():
    """ひと月ずっと同じ5銘柄（第199部）"""
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    q = {k: FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    mean = lambda L: pd.DataFrame(L).rolling(20, min_periods=10).mean().to_numpy()       # noqa: E731
    put, LN, sl = 1.5 * R.PUT, next(iter(KEY)), mean(ranks("main"))
    rows = []

    def form(nm, A):
        a, t = yen(A, 5, put)
        o, b = I.total(H, q, [(tile(a), .748), (y2, .75)], dr), I.total(H, q, [(tile(a - t), .597), (y4, .75)], dr)
        rows.append(dict(選び方=nm, **o, 約定が不利=b["厳しい"], 夜だけの安定度=stab(a[120:215]), 夜だけ一ティック不利=stab((a - t)[120:215]), 直近2年の安定度=stab(a[192:215]), 夜の一年=12 * a[120:215].mean(), 十二月=a[215]))
        return rows[-1]

    def give(A):
        """銘柄ごとの、2019年からのもうけの合計"""
        g = {}
        for d, e, p in A:
            for c, y in zip(p, np.nan_to_num(W.N[e, p]) * R.LAST[d, p] * np.minimum(np.floor(put / 5 / W.YEN[d - 1, p]), 99)):
                g[int(c)] = g.get(int(c), 0) + float(y)
        return g
    G = {k: pick(LN, sl, 20, 10, k, how="順") for k in (6, 11, 16)}
    top = lambda A, a, b: [(d, e, p[a:b]) for d, e, p in A]              # noqa: E731
    C = {k: form(f"選び直すのが{k}番目の営業日", top(A, 0, 5)) for k, A in G.items()}
    keep = []
    for k, A in G.items():
        g = give(top(A, 0, 5))
        best = sorted(g, key=lambda c: -g[c])[:3]
        a = yen(top(A, 0, 5), 5, put)[0]
        b = yen([(d, e, p[~np.isin(p, best)]) for d, e, p in top(A, 0, 5)], 5, put)[0]
        keep.append(stab(b[120:215]) / stab(a[120:215]))
        print(f"{k}番目：使った銘柄 {len(g)}、いちばんもうけた3銘柄 {[str(K.CODE[c]) for c in best]}、もうけに占める割合 {sum(g[c] for c in best) / sum(g.values()):.0%}、外した後の安定度 {stab(b[120:215]):.2f}（外す前 {stab(a[120:215]):.2f}）")
    B1 = pick(LN, sl, 20, 10, 1, how="順")
    six = form("6〜10番目の5銘柄（最初の営業日に選び直す）", top(B1, 5, 10))
    turn = form("1〜5番目と6〜10番目を1日おきに交代", [(d, e, p[:5] if n % 2 == 0 else p[5:10]) for n, (d, e, p) in enumerate(B1)])
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "fixed.csv"), index=False)
    print(T.drop(columns=["月末の落ち込み"]).round(2).to_string(index=False))
    U = []
    for nm, key in list(KEY.items())[1:]:
        s2 = mean(ranks(key))
        a, b = (yen(pick(nm, z, 5, 5, how="順", first="2019-02-01"), 5, put)[0][121:215] for z in (s2, M.FE[3]))
        U.append(dict(範囲=nm, 月1回版=stab(a), 夜の平均240日=stab(b), 月1回版の一年=12 * a.mean(), 夜の平均240日の一年=12 * b.mean()))
    U = pd.DataFrame(U)
    U.round(3).to_csv(os.path.join(OUT, "fixed_ranges.csv"), index=False)
    print(U.round(2).to_string(index=False))
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    x = [r2(v["厳しい"]) for v in C.values()]
    V = [("1. 選び直す日の3通りで、真ん中2.7以上・いちばん低い組2.43以上", np.median(x) >= 2.7 and min(x) >= 2.43, "・".join(f"{v:.2f}" for v in x)),
         ("2. 6〜10番目の5銘柄でも2.43以上", r2(six["厳しい"]) >= 2.43, f"{six['厳しい']:.2f}・{six['窓']:.2f}・{six['二〇一九年から']:.2f}"),
         ("3. 見ていない3つの範囲で、夜の平均240日を上回る", bool((U.月1回版 > U.夜の平均240日).all()), "、".join(f"{v.月1回版:.2f}対{v.夜の平均240日:.2f}" for v in U.itertuples())),
         ("4. 約定が不利でも、3通りとも2.07以上", all(r2(v["約定が不利"]) >= 2.07 for v in C.values()), "・".join(f"{v['約定が不利']:.2f}" for v in C.values())),
         ("5. もうけた3銘柄を外しても、夜の株の安定度が70%以上残る", min(keep) >= .7, "・".join(f"{100 * v:.0f}%" for v in keep)),
         ("6. 1日おきに5銘柄ずつ交代する形で2.43以上", r2(turn["厳しい"]) >= 2.43, f"{turn['厳しい']:.2f}・{turn['窓']:.2f}・{turn['二〇一九年から']:.2f}")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "fixed_lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


def guard():
    """かんたん版・月1回版の守りと数え直し（第200部）。最後の引数は recount_list.py の npz"""
    import op_lab as G                                                   # noqa: E402
    M.ready()
    H, dr, RE = np.load(ARG[1]), F.draws(), np.load(ARG[6])
    q = {k: FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    b, put, LN = 2.5 / 3, 1.5 * R.PUT, next(iter(KEY))
    y0, y2 = S.yields(b, 0.), S.yields(b, 2.)
    sl = pd.DataFrame(ranks("main")).rolling(20, min_periods=10).mean().to_numpy()
    c5 = dict(zip("besgt", H["cut"]))
    cut = dict(b=c5["b"], e=c5["e"], n=.748, y=.75, g=c5["g"], t=c5["t"])
    JA = {**G.JA, "n": "夜の株"}
    for nm, how in (("かんたん版", "窓"), ("月1回版", "順")):
        A = pick(LN, sl, 20, 5, how=how)
        n0, nt = yen(A, 5, put)
        tot = lambda v: I.total(H, q, [(v, .748), (tile(y2), .75)], dr)  # noqa: E731, B023
        o = tot(tile(n0))
        # 1. 数え直し（2019年1月だけは、表が作れないので元の数字）
        r = n0.copy()
        r[121:216] = RE[nm + "_円"][1:96]
        z, d1 = tot(tile(r)), np.abs(RE[nm + "_円"][1:95] - n0[121:215])
        print(f"\n■ {nm}　元の数字 {s3(o)}　数え直し {s3(z)}　夜の株だけの安定度 {stab(n0[121:215]):.2f} → {stab(r[121:215]):.2f}　月ごとの円の相関 {np.corrcoef(r[121:215], n0[121:215])[0, 1]:.3f}　差の真ん中 {np.median(d1):,.0f}円")
        # 2・3・5. 守り
        i, j = np.arange(120) % 24, np.arange(120)
        V = {k: v * H[k][i][:, 108:] for k, v in q.items()}
        V["n"], V["y"] = np.tile(n0[120:215], (120, 1)), np.tile(y2[120:215], (120, 1))
        mean = {k: v.mean(1, keepdims=True) for k, v in V.items()}
        dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0., n=-nt[120:215].mean(), y=-(y0 - y2)[120:215].mean())
        good, bad = {k: v - (1 - cut[k]) * mean[k] for k, v in V.items()}, {k: v - mean[k] + dead[k] for k, v in V.items()}
        rng = np.random.default_rng(131)
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        U = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in V for d in (0, 1)}
        su = lambda x: sum(U[k, int(k in x)] for k in V)                 # noqa: E731, B023
        W_ = []
        for w, x in (("6つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in V), ("日本株の2つが同時に効かない", "ny"), ("国内FX の2つが同時に効かない", "be"), ("全部効かない", "benygt")):
            y = su(x)[:, :12].sum(1)
            W_.append(dict(世界=w, 記号=x, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
        W_ = pd.DataFrame(W_)
        W_.round(1).to_csv(os.path.join(OUT, f"worlds_{nm}.csv"), index=False)
        print(W_.round(1).to_string(index=False))
        T = []
        for w, g, d, st in (("全体（6つの合計）", su(""), su("benygt"), 1000), *((JA[k], U[k, 0], U[k, 1], 500) for k in "beny")):
            x = G.line(g, st)
            T.append(dict(線=w, 円=x, 間違ってやめる3年=G.hit(g, x, 36), 気づける1年=G.hit(d, x, 12), 気づける2年=G.hit(d, x, 24), 気づける3年=G.hit(d, x, 36)))
        T = pd.DataFrame(T)
        T.round(1).to_csv(os.path.join(OUT, f"stops_{nm}.csv"), index=False)
        print(T.round(1).to_string(index=False))
        X = sum(V.values())
        deep, x = G.fall(X).max(1), T.円[0]
        f1 = lambda k: 12 * float(np.median(mean[k])) * cut[k]           # noqa: E731, B023
        b8 = dict(夜の株=float(np.convolve(n0[120:215], np.ones(12), "valid").min()), 高配当株=-.5 * b * R.PUT, 金=-.15 * b * R.PUT, 暗号資産のトレンド=0., ドル円=f1("b"), ユーロドル=f1("e"))
        t8 = sum(b8.values())
        yy = {Y: float(np.median(X[:, 12 * (Y - 2019):12 * (Y - 2018)].sum(1))) for Y in range(2019, 2027)}
        print("2008年のような年", {k: round(v) for k, v in b8.items()}, "合計", round(t8), "　年ごとの円（割り引きなし）", {k: round(v, -2) for k, v in yy.items()})
        # 4. 大きな事故：毎年2回、1銘柄が一晩で半分
        e, y, g = (np.concatenate(v) for v in zip(*[(np.full(len(c), u), R.LAST[d, c] * np.minimum(np.floor(put / 5 / W.YEN[d - 1, c]), 99), np.nan_to_num(W.N[u, c])) for d, u, c in A]))
        N1, rg = tile(n0), np.random.default_rng(181)
        for h in range(S.HOLD):
            for Y in range(2019, 2027):
                for c in rg.choice(np.flatnonzero(W.M[e] // 12 + 2009 == Y), 2, replace=False):
                    N1[h, W.M[e[c]]] += y[c] * (-.5 - g[c])
        a = tot(N1)
        dd = np.bincount(e, y * g, len(M.DAY))
        k = (W.M >= 120) & (W.M < 215)
        eq, o5 = np.cumsum(dd[k]), np.argsort(dd[k])[:3]
        print("夜の株の悪い晩", {str(M.DAY[k][c]): round(dd[k][c]) for c in o5}, "日ごとに見た一番深い落ち込み", round((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()), "続けて5晩の一番悪い合計", round(np.convolve(dd[k], np.ones(5), "valid").min()))
        one, two = W_[W_.記号.str.len() == 1], W_[W_.記号.isin(["ny", "be"])]
        r2 = lambda v: round(float(v), 2)                                # noqa: E731
        E = [("1. 数え直しでも2.43以上", r2(z["厳しい"]) >= 2.43, s3(z)),
             ("2. どれか1つが止まっても真ん中がプラス・マイナス20%以下、2つ同時でも真ん中がプラス", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20 and (two.一年の真ん中 > 0).all()), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん多いマイナス{one.一年のマイナス.max():.1f}%、2つ同時{two.一年の真ん中.min():,.0f}円"),
             ("3. 全部止まった時に2年で気づける70%以上・線に触れる組10%以下", bool(T.気づける2年[0] >= 70 and (deep >= x).mean() <= .1), f"線{x:,.0f}円、{T.気づける2年[0]:.0f}%、{100 * (deep >= x).mean():.1f}%（いちばん深い月末の落ち込みの真ん中{np.median(deep):,.0f}円）"),
             ("4. 毎年2回、1銘柄が一晩で半分になっても2.0以上", r2(a["厳しい"]) >= 2.0, s3(a)),
             ("5. 2008年のような年でも−5万円より悪くならない", t8 >= -50_000, f"{t8:,.0f}円")]
        pd.DataFrame(E, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, f"guard_{nm}.csv"), index=False)
        for v in E:
            print("○" if v[1] else "×", v[0], "：", v[2])


s3 = lambda v: "・".join(f"{v[k]:.2f}" for k in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731


if __name__ == "__main__":
    dict(run=run, fixed=fixed, guard=guard)[CMD]()
