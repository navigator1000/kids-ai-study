#!/usr/bin/env python3
"""夜の株の範囲を501〜3000位に広げる（第169部、2026-12-25）。計画書 research/wide_night.md。

使い方（<置き場> は pb_lab.py と同じ。中に wide という場所を作って使う）
  python3 -I -W ignore project/tools/pl_lab.py table <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pl_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <年,年,…>
  python3 -I -W ignore project/tools/pl_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pc_lab as C                                                       # noqa: E402
P, M, F, R, W, K, Q, A, HOLD, stab, s3 = C.P, C.M, C.F, C.R, C.W, C.K, C.Q, C.A, C.HOLD, C.stab, C.s3
OUT, WIDE = os.path.join(HERE, "..", "research", "wide_night"), os.path.join(ARG[3], "wide")
M.POOLS["U"] = ((500, 3000), (0, .001))
SLOT, COL = 1.75, "L 半分ずつ"


def table():
    os.makedirs(WIDE, exist_ok=True)
    M.ready()
    P.more()
    y18 = int(np.searchsorted(M.DAY, np.datetime64("2018-12-20")))
    with mp.get_context("fork").Pool(4) as p:
        Z = [z for z in p.map(P.rows, [(c, "U") for c in M.parts(y18, len(M.DAY) - 1, 16)], chunksize=1) if z]
    i, s, j, X, y = (np.concatenate(v) for v in zip(*Z))
    np.savez(os.path.join(WIDE, "tab_U.npz"), i=i, s=s, j=j, y=y)
    np.save(os.path.join(WIDE, "tab_U_X.npy"), X)
    print("行", len(i), "　日", len(np.unique(i)), "　1日の銘柄", round(len(i) / len(np.unique(i))))


def learn():
    """pb_lab.py learn と同じ式を学び直し（同じ点数が出るかを確かめてから）、広げた範囲に点数を付ける。式も残す"""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X = np.load(os.path.join(ARG[3], "tab_main.npz")), np.load(os.path.join(ARG[3], "tab_main_X.npy"), mmap_mode="r")
    q, U = np.load(os.path.join(WIDE, "tab_U.npz")), np.load(os.path.join(WIDE, "tab_U_X.npy"), mmap_mode="r")
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    for Y in map(int, ARG[4].split(",")):
        n, old = int(np.searchsorted(yr[z["s"]], Y)), np.load(os.path.join(ARG[3], f"score_{Y}.npz"))
        k = np.isfinite(z["y"][:n])
        m = HistGradientBoostingRegressor(**P.TREE).fit(np.asarray(X[:n])[k], z["y"][:n][k])
        gap = np.abs(m.predict(np.asarray(X[np.flatnonzero(yr[z["i"]] == Y)])) - old["main_tree"]).max()
        T = np.asarray(U[np.flatnonzero(yr[q["i"]] == Y)])
        np.savez(os.path.join(WIDE, f"score_{Y}.npz"), w=old["w"], U_lin=T @ old["w"], U_tree=m.predict(T))
        joblib.dump(dict(w=old["w"], tree=m), os.path.join(ARG[3], f"model_{Y}.joblib"))
        print(Y, "形 D の点数とのいちばん大きい違い", float(gap), flush=True)


def picks(key, n=10):
    """(夜の円, 1ティックの円, 小さい銘柄だけ2ティックの円, 取引の表)"""
    old, R.PUT = R.PUT, SLOT * R.PUT
    keep = P.ARG[3]
    if key == "U":
        P.ARG[3] = WIDE
    o, u = P.play(key, n)
    R.PUT, P.ARG[3] = old, keep
    r, t, bk = o[COL]
    T = pd.concat([pd.DataFrame(dict(d=d, e=e, c=c, 円=y, 成績=g, 小さい=~np.isin(c, M.pool(d, *M.MAIN)) if key == "U" else False)) for d, e, c, _, y, g in bk], ignore_index=True)
    T["ティック"] = np.where(np.isfinite(T.成績), W.TICK[T.d, T.c], 0)
    two = np.zeros(len(M.DAY))
    np.add.at(two, T.e, T.ティック * T.円 * np.where(T.小さい, 2, 1))
    return r, t, two, T, u


def link():
    for f in ("days.npz",):
        if not os.path.exists(os.path.join(WIDE, f)):
            os.symlink(os.path.join(ARG[3], f), os.path.join(WIDE, f))


def run():
    os.makedirs(OUT, exist_ok=True)
    link()
    M.ready()
    H, dr, b = np.load(ARG[1]), F.draws(), (4 - SLOT) / 3
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    y2, y4 = (tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=t)[0])) for t in (2.0, 4.0))
    rows, keep, late = [], {}, (W.M >= 120) & (W.M < 215)
    for nm, key in (("形 D（501〜2000位）", "main"), ("形 G（501〜3000位）", "U")):
        r, t, two, T, u = picks(key)
        T.to_pickle(os.path.join(WIDE, f"picks_{key}.pkl"))
        m, m1, m2 = Q.month(r), Q.month(r - t), Q.month(r - two)
        tot = lambda v, c, y: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (y, .75)], dr)      # noqa: E731
        q, w1, w2 = tot(m, .748, y2), tot(m1, .597, y4), tot(m2, .597, y4)
        dead = tot(m - m[120:215].mean() - Q.month(two)[120:215].mean(), 1.0, y2)
        x, night = np.cumsum(m[120:215]), r[late]
        deep = (np.maximum.accumulate(np.maximum(x, 0)) - x).max()
        L = T[(W.M[T.e] >= 120) & (W.M[T.e] < 215)]
        keep[key] = (q, w1, w2, dead, night.min(), deep, L)
        rows.append(dict(形=nm, 夜の株だけ=stab(m[120:215]), 一ティック不利=stab(m1[120:215]), 小さい銘柄は二ティック=stab(m2[120:215]), 二一から二三年=stab(m[144:180]), 二四から二六年=stab(m[180:215]), 一晩=100 * (L.成績.fillna(0) * L.円).sum() / L.円.sum(), 年の万円=12 * m[120:215].mean() / 1e4,
                         悪い月=m[120:215].min(), 悪い晩=night.min(), 月末の落ち込み=deep, 小さい銘柄の割合=100 * L.小さい.mean(), 割り引き十二月=q["割り引き十二月"], 窓=q["一位の窓"], 二〇一九年から=q["二〇一九年から"], 割り引き一年=q["割り引き一年"], 悪い5=q["悪い5パーセント"], 一ティックの形=w1["割り引き十二月"], 二ティックの形=w2["割り引き十二月"], 十二月=m[215]))
    D = pd.DataFrame(rows)
    D.round(3).to_csv(os.path.join(OUT, "wide.csv"), index=False)
    print(D.round(3).T.to_string(header=False))
    q, w1, w2, dead, worst, deep, _ = keep["U"]
    V = [("1. 3.23以上・窓4.22以上・2019年から4.55以上", q["割り引き十二月"] >= 3.23 and round(q["一位の窓"], 2) >= 4.22 and round(q["二〇一九年から"], 2) >= 4.55, s3(q)),
         ("2. 約定が不利（小さい銘柄は2ティック）でも2.45以上", w2["割り引き十二月"] >= 2.45, s3(w2)),
         ("3. 悪い1晩が−2.95万円まで・月末の落ち込みが形 D より浅い", worst >= -29_531 and deep <= keep["main"][5], f"{worst:,.0f}円、{deep:,.0f}円（形 D {keep['main'][5]:,.0f}円）"),
         ("4. 効かなくなっても、真ん中がプラス・マイナス20%以下", dead["割り引き一年"] > 0 and dead["マイナスの見込み"] <= 20, f"{dead['割り引き一年']:,.0f}円、マイナス{dead['マイナスの見込み']:.1f}%")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])
    T = keep["U"][6]
    print("1時間足の要る番号", " ".join(sorted({str(K.CODE[c]) for c in T.c[W.M[T.e] >= 192]})), file=open(os.path.join(WIDE, "codes_h1.txt"), "w"))


if __name__ == "__main__":
    dict(table=table, learn=learn, run=run)[CMD]()
