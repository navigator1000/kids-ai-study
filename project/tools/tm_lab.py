#!/usr/bin/env python3
"""2027年10月12日から引けの時刻が毎日ずれても、夜の株・昼の株は残るか（第260部、2026-12-27）。計画書 research/random_close.md。

使い方
  python3 -I -W ignore project/tools/tm_lab.py japan  <rn_lab.py と同じ最初の7個>      板寄せの直前の値段で数え直す（線1・2）
  python3 -I -W ignore project/tools/tm_lab.py europe <rq_lab.py の置き場>             国ごとの選ぶ力（線3・4）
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
OUT = os.path.join(HERE, "..", "research", "random_close")
FROM, TO = "2024-11-05", "2026-11-30"                                    # 引けの前に5分止まる、いまのやり方になってから
LAND = dict(DE="ドイツ", L="イギリス", PA="フランス", AS="オランダ", BR="ベルギー", ST="スウェーデン", HE="フィンランド", SW="スイス", MC="スペイン")


def t_(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def bars(code, folder):
    """日ごとの、12時30分の値段と、板寄せの直前の値段（15時30分より前に始まる足の、最後の終値）"""
    f = os.path.join(folder, f"{code}.npz")
    if not os.path.exists(f):
        return {}
    z = np.load(f)
    t, o, c = z["t"], z["o"], z["c"]
    d, s, out = t // 86400, t % 86400, {}
    ok = np.isfinite(c) & (c > 0) & (s < 15.5 * 3600)
    for x in np.unique(d[ok]):
        k = np.flatnonzero(ok & (d == x))
        noon = [a for a in k if s[a] // 3600 == 12 and np.isfinite(o[a])]
        out[int(x)] = (float(o[noon[0]]) if noon else np.nan, float(c[k[-1]]), int(s[k[-1]] // 3600))
    return out


def japan():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "none", *ARG]
    import rn_lab as B                                                   # noqa: E402
    V, M, W, L, LN, D, R = B.V, B.M, B.W, B.L, B.LN, B.D, B.R
    M.ready()
    score, C = L.ranks("main"), np.load(ARG[0])["C"]
    code = np.array([str(c)[:4] for c in M.K.CODE])
    num = M.DAY.astype("datetime64[D]").astype(int)
    lo, hi = np.datetime64(FROM), np.datetime64(TO)
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2024, 2027))
    rows, memo = [], {}

    def at(j, i):
        if j not in memo:
            memo[j] = bars(code[j], ARG[4])
        return memo[j].get(int(num[i]))
    for n in (5, 10):
        for i, e, p in V.lists(LN, score, n, first="2024-01-04")[1]:     # i：買う日、e：売る日
            for j in p:
                j = int(j)
                q = at(j, i)
                if q is None or not np.isfinite(W.N[e, j]) or not C[i, j] > 0:
                    continue
                g = 1 + float(W.N[e, j])
                rows.append(("夜", n, str(M.DAY[i])[:10], code[j], 100 * (g - 1), 100 * (g * C[i, j] / q[1] - 1), 100 * (C[i, j] / q[1] - 1), q[2]))
        book = D.play(0, n, 1.25 * R.PUT)[4]
        for s, j in zip(book[:, 0].astype(int), book[:, 2].astype(int)):
            q = at(j, s)
            if q is None or not np.isfinite(q[0]) or not C[s, j] > 0:
                continue
            rows.append(("昼", n, str(M.DAY[s])[:10], code[j], 100 * (C[s, j] / q[0] - 1), 100 * (q[1] / q[0] - 1), 100 * (C[s, j] / q[1] - 1), q[2]))
    T = pd.DataFrame(rows, columns=["柱", "銘柄数", "日", "銘柄", "公式", "直前", "板寄せのずれ", "直前の時"])
    A, U = [], []
    for (leg, n), G in T.groupby(["柱", "銘柄数"], sort=False):
        for nm, H in (("2024年11月5日〜2026年11月", G[(G.日 >= FROM) & (G.日 <= TO)]), ("（参考）2024年1月〜11月4日", G[G.日 < FROM])):
            d = H.groupby("日")[["公式", "直前"]].mean()
            A.append(dict(柱=leg, 銘柄=n, 期間=nm, 日=len(d), 件=len(H), 公式の値段=d.公式.mean(), t=t_(d.公式), 直前の値段=d.直前.mean(), t直前=t_(d.直前), 残る割合=d.直前.mean() / d.公式.mean(),
                          板寄せのずれの平均=H.板寄せのずれ.mean(), ずれのばらつき=H.板寄せのずれ.std(ddof=1), 差のt=t_(d.公式 - d.直前), 直前が15時台=100 * (H.直前の時 == 15).mean()))
    A = pd.DataFrame(A)
    A.round(4).to_csv(os.path.join(OUT, "before_auction.csv"), index=False)
    print(A.round(3).to_string(index=False))
    for k, leg in enumerate(("夜", "昼"), 1):
        x = A[(A.柱 == leg) & A.期間.str.startswith("2024年11月5日")].set_index("銘柄")
        U.append((f"{k}. {leg}の株：5銘柄も10銘柄も、板寄せの直前の値段で80%以上残る", bool((x.残る割合 >= .8).all()), "、".join(f"{n}銘柄 {x.公式の値段[n]:+.3f}% → {x.直前の値段[n]:+.3f}%（{100 * x.残る割合[n]:.0f}%）" for n in (5, 10))))
    say(U, "lines_japan.csv")


def europe():
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(ARG[0], "score_europe.npz"))
    N, X, L, H, day, bz = z["night"].astype(float), z["noon"].astype(float), z["L"], z["H"], z["date"], z["business"]
    land = np.array([str(c).split(".")[-1] for c in z["code"]])
    s3 = pd.DataFrame(L[bz]).rolling(3, min_periods=1).mean().to_numpy()
    o = []
    for a in range(3, len(bz) - 1):
        d, e = bz[a], bz[a + 1]                                          # d の引けで買い、e の寄りで売る。点数は a−1 まで
        if not "2019-01-01" <= day[d] < "2026-12-01":
            continue
        for w in LAND:
            k = land == w
            for leg, v, r, go in (("夜", s3[a - 1], N[e], e == d + 1), ("昼", H[bz[a - 1]], X[d], True)):
                j = np.flatnonzero(k & np.isfinite(v) & np.isfinite(r))
                if go and len(j) >= 10:
                    p = j[np.argsort(-v[j], kind="stable")[:max(2, int(round(.2 * len(j))))]]
                    o.append((day[d], w, leg, 100 * (r[p].mean() - r[j].mean()), len(j)))
    T = pd.DataFrame(o, columns=["日", "国", "柱", "選ぶ力", "銘柄"])
    G = T.groupby(["柱", "国"], sort=False).agg(日=("選ぶ力", "size"), 銘柄=("銘柄", "median"), 選ぶ力=("選ぶ力", "mean"), t=("選ぶ力", t_)).reset_index()
    late = T[T.日 >= "2024-01-01"].groupby(["柱", "国"])["選ぶ力"].agg(["mean", t_]).reset_index()
    late.columns = ["柱", "国", "2024年から", "t 2024年から"]
    G = G.merge(late, on=["柱", "国"])
    G["国"] = G.国.map(LAND)
    G.round(4).to_csv(os.path.join(OUT, "europe.csv"), index=False)
    print(G.round(3).to_string(index=False))
    n, d = G[G.柱 == "夜"], G[G.柱 == "昼"]
    say([("3. 欧州の夜：9つの国すべてで選ぶ力がプラス、t 2以上が6つ以上", bool(len(n) == 9 and (n.選ぶ力 > 0).all() and (n.t >= 2).sum() >= 6), f"プラス {(n.選ぶ力 > 0).sum()}、t 2以上 {(n.t >= 2).sum()}（{len(n)}か国）"),
         ("4. 欧州の昼：9つの国のうち7つ以上でプラス", bool((d.選ぶ力 > 0).sum() >= 7), f"プラス {(d.選ぶ力 > 0).sum()}、t 2以上 {(d.t >= 2).sum()}（{len(d)}か国）")], "lines_europe.csv")


def say(U, name):
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, name), index=False)
    for v in U:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(japan=japan, europe=europe)[CMD]()
