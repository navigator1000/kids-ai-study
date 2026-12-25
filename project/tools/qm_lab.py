#!/usr/bin/env python3
"""月1回版のための式：次の20晩の平均を直接学ばせた点数 LM（第201部、2026-12-25）。計画書 research/month_list.md。

使い方（<置き場> は pz_lab.py と同じ。<LM> は点数を置く新しい場所）
  python3 -I -W ignore project/tools/qm_lab.py learn <置き場> <LM>
  python3 -I -W ignore project/tools/qm_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz> <LM>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "month_list")
AHEAD, STEP, LEAD, SMOOTH = 20, 5, 10, 5                                 # 先の晩の数、学ぶ日の間隔、年の初めに前もって点数を付ける日、平均する日
TREE = dict(early_stopping=False, random_state=0, max_depth=4, max_iter=150, learning_rate=.05, min_samples_leaf=1000, l2_regularization=50.)
KEYS = ("main", "A", "B", "C")
pos = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)          # noqa: E731


def cuts(i):
    return np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]


def ahead(i, j, y):
    """行ごとに、次の日から先の20晩の平均（10晩以上あるものだけ）"""
    days = np.unique(i)
    n = np.searchsorted(days, i)
    Y = np.full((len(days), int(j.max()) + 1), np.nan, np.float32)
    Y[n, j] = y
    zero = np.zeros((1, Y.shape[1]))
    s, c = np.vstack([zero, np.cumsum(np.nan_to_num(Y), 0, dtype=float)]), np.vstack([zero, np.cumsum(np.isfinite(Y), 0)])
    a, b = np.minimum(n + 1, len(days)), np.minimum(n + 1 + AHEAD, len(days))
    m = c[b, j] - c[a, j]
    return days, n, np.where(m >= 10, (s[b, j] - s[a, j]) / np.maximum(m, 1), np.nan)


def learn():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    ml, to = ARG
    os.makedirs(to, exist_ok=True)
    year = np.load(os.path.join(ml, "days.npz"))["year"]
    T = {k: np.load(os.path.join(ml, f"tab_{k}.npz")) for k in KEYS}
    X = {k: np.load(os.path.join(ml, f"tab_{k}_X.npy"), mmap_mode="r") for k in KEYS}
    i, j, y = (T["main"][k] for k in "ijy")
    days, n, F = ahead(i, j, y)
    for Y in range(2019, 2027):
        first = int(np.searchsorted(year, Y))
        tr = np.flatnonzero((n < np.searchsorted(days, first) - AHEAD - 1) & (n % STEP == 0) & np.isfinite(F))
        A, B, w = np.asarray(X["main"][tr]), F[tr], []
        for a, b in zip(cuts(i[tr])[:-1], cuts(i[tr])[1:]):
            U = A[a:b].astype(float)
            w.append(np.linalg.solve(U.T @ U + 5 * np.eye(U.shape[1]), U.T @ (B[a:b] - B[a:b].mean())))
        w, m, o = np.mean(w, 0), HistGradientBoostingRegressor(**TREE).fit(A, B), {}
        for k in KEYS:
            r = T[k]["i"]
            e = np.flatnonzero((r >= first - LEAD) & (year[r] <= Y))
            U = np.asarray(X[k][e])
            o[k + "_e"], o[k + "_lin"], o[k + "_tree"] = e, U @ w, m.predict(U)
        np.savez(os.path.join(to, f"score_{Y}.npz"), **o)
        joblib.dump(dict(w=w, tree=m), os.path.join(to, f"model_{Y}.joblib"))
        print(Y, "学んだ行", len(tr), "学んだ最後の日の番号", int(i[tr].max()), "年の初め", first, flush=True)


def table(L, key):
    """点数 LM を、日×銘柄の表にして、直前5営業日を平均する"""
    z, S = np.load(os.path.join(ARG[3], f"tab_{key}.npz")), np.full(L.M.N.shape, np.nan, np.float32)
    for Y in range(2019, 2027):
        q = np.load(os.path.join(ARG[6], f"score_{Y}.npz"))
        e, a, b = (q[f"{key}_{k}"] for k in ("e", "lin", "tree"))
        i, j = z["i"][e], z["j"][e]
        for u, v in zip(cuts(i)[:-1], cuts(i)[1:]):
            S[i[u]] = np.nan
            S[i[u], j[u:v]] = (pos(a[u:v]) + pos(b[u:v])) / 2
    return pd.DataFrame(S).rolling(SMOOTH, min_periods=2).mean().to_numpy()


def run():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "none", *ARG[:6]]
    import ql_lab as L
    M, I, F, R, S, stab = L.M, L.I, L.F, L.R, L.S, L.stab
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    q, put, LN = {k: L.FORM[k] for k in "begt"}, 1.5 * R.PUT, next(iter(L.KEY))
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    old = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy()
    new, rows = table(L, "main"), []

    def form(nm, kind, A):
        a, t = L.yen(A, 5, put)
        o, b = I.total(H, q, [(tile(a), .748), (y2, .75)], dr), I.total(H, q, [(tile(a - t), .597), (y4, .75)], dr)
        rows.append(dict(点数=nm, 形=kind, **o, 約定が不利=b["厳しい"], 夜だけの安定度=stab(a[120:215]), 夜だけ一ティック不利=stab((a - t)[120:215]), 直近2年の安定度=stab(a[192:215]), 夜の一年=12 * a[120:215].mean(), 直近2年の一年=12 * a[192:215].mean(), 十二月=a[215]))
        return rows[-1]
    G = {}
    for k in (1, 6, 11, 16):
        for nm, sl in (("L", old), ("LM", new)):
            A = L.pick(LN, sl, 20, 10, k, how="順")
            G[nm, k] = form(nm, f"ひと月そのまま（{k}番目の営業日）", [(d, e, p[:5]) for d, e, p in A])
            if k == 1:
                G[nm, "次"] = form(nm, "6〜10番目の5銘柄", [(d, e, p[5:10]) for d, e, p in A])
                G[nm, "窓"] = form(nm, "参考：20銘柄の表→今朝の窓の5銘柄", L.pick(LN, sl, 20, 5, k))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.drop(columns=["月末の落ち込み"]).round(2).to_string(index=False))
    U = []
    for nm, key in list(L.KEY.items())[1:]:
        o2 = pd.DataFrame(L.ranks(key)).rolling(20, min_periods=10).mean().to_numpy()
        a, b = (L.yen(L.pick(nm, z, 5, 5, how="順", first="2019-02-01"), 5, put)[0][121:215] for z in (o2, table(L, key)))
        U.append(dict(範囲=nm, L=stab(a), LM=stab(b), Lの一年=12 * a.mean(), LMの一年=12 * b.mean()))
    U = pd.DataFrame(U)
    U.round(3).to_csv(os.path.join(OUT, "ranges.csv"), index=False)
    print(U.round(2).to_string(index=False))
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    K4 = (1, 6, 11, 16)
    s, w, y, y0 = ([G[n, k][c] for k in K4] for n, c in (("LM", "厳しい"), ("LM", "約定が不利"), ("LM", "夜の一年"), ("L", "夜の一年")))
    say = lambda v: "・".join(f"{x:.2f}" for x in v)                      # noqa: E731
    up = np.mean(y) / np.mean(y0) - 1
    V = [("1. 4通りの平均3.08以上・いちばん低い組2.43以上", r2(np.mean(s)) >= 3.08 and r2(min(s)) >= 2.43, f"{say(s)}（平均{np.mean(s):.2f}）"),
         ("2. 約定が不利な時の平均2.43以上", r2(np.mean(w)) >= 2.43, f"{say(w)}（平均{np.mean(w):.2f}）"),
         ("3. 夜の株だけの1年の円が5%以上多い", up >= .05, f"{np.mean(y):,.0f}円（L は{np.mean(y0):,.0f}円、{100 * up:+.1f}%）"),
         ("4. 見ていない3つの範囲のうち2つ以上で L を上回る", int((U.LM > U.L).sum()) >= 2, "、".join(f"{v.LM:.2f}対{v.L:.2f}" for v in U.itertuples())),
         ("5. 6〜10番目の5銘柄でも2.43以上", r2(G["LM", "次"]["厳しい"]) >= 2.43, f"{G['LM', '次']['厳しい']:.2f}")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(learn=learn, run=run)[CMD]()
