#!/usr/bin/env python3
"""夜だけの日本株の点数を、31の数字と毎年の学び直しで作る（第162部、2026-12-25）。計画書 research/night_learn.md。

使い方（<置き場> は大きな途中のファイルを書く場所）
  python3 -I -W ignore project/tools/pb_lab.py data  <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pb_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <年,年,…>
  python3 -I -W ignore project/tools/pb_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pb_lab.py list|gap|real <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足 または 1分足の場所…>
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
sys.argv = ["x", "none", *ARG[:3]]
import oy_lab as M                                                       # noqa: E402
F, R, W, K, Q, stab, r4, HOLD, tval, A, s3 = M.F, M.R, M.W, M.K, M.Q, M.stab, M.r4, M.HOLD, M.tval, M.A, M.s3
OUT = os.path.join(HERE, "..", "research", "night_learn")
KEY = {"（本番）501〜2000位": "main", "A 2001〜3000位": "A", "B 1〜500位": "B", "C 1ティック0.1〜0.2%": "C"}
MORE = ["きのうの朝の窓", "夜プラスの割合20日", "夜プラスの割合60日", "昼マイナスの割合20日", "昼マイナスの割合60日", "夜の真ん中60日", "今朝の窓÷ばらつき", "昼のばらつき20日÷240日", "240日の高値から", "きのうの売買÷60日", "値段の付かない日60日", "1ティックの割合", "きのうの1日の動き", "夜の平均120日"]
YEARS = range(2019, 2027)
TREE = dict(early_stopping=False, random_state=0, max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50.)


def more():
    """足す14個。i の点数には i−1 の行を使う（今朝の窓÷ばらつきだけは、今朝の窓を使う）"""
    global EX
    N, X = M.N, M.X
    r = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7))      # noqa: E731
    pos, neg = np.where(np.isfinite(N), (N > 0) * 1., np.nan), np.where(np.isfinite(X), (X < 0) * 1., np.nan)
    CC, v = (1 + N) * (1 + X) - 1, np.nan_to_num(K.V)
    lv = np.nancumsum(np.log1p(np.nan_to_num(CC)), 0)
    EX = [N, r(pos, 20).mean().to_numpy(), r(pos, 60).mean().to_numpy(), r(neg, 20).mean().to_numpy(), r(neg, 60).mean().to_numpy(), r(N, 60).median().to_numpy(), None, (r(X, 20).std() / r(X, 240).std()).to_numpy(),
          lv - r(lv, 240).max().to_numpy(), np.log(np.maximum(v, 1) / np.maximum(r(v, 60).mean().to_numpy(), 1)), r((~(K.V > 0)) * 1., 60).mean().to_numpy(), W.TICK.astype(float), CC, r(N, 120).mean().to_numpy()]


def sheet(i, P):
    return np.concatenate([M.table(i, P), np.array([M.z(N_(i, P) if f is None else f[i - 1, P]) for f in EX]).T], 1).astype(np.float32)


def N_(i, P):
    return M.N[i, P] / M.SDN[i - 1, P]


def rows(a):
    (lo, hi), nm = a
    o = []
    for i in range(lo, hi):
        s = M.NEXT[i]
        if s >= len(M.DAY):
            continue
        P = M.pool(i, *M.POOLS[nm])
        if len(P) < 50:
            continue
        g, q = M.N[s, P], M.SDN[i - 1, P]
        q = np.where(q > 0, q, np.nan)
        q = np.maximum(q, .7 * np.nanmedian(q))
        q = np.where(np.isfinite(q), q, np.nanmedian(q))
        k, y = np.isfinite(g), np.full(len(P), np.nan)
        if k.sum() >= 50:
            v = np.clip((g[k] - (g[k] / q[k]).sum() / (1 / q[k]).sum()) / q[k], -4, 4)
            y[k] = v - v.mean()
        o.append((np.full(len(P), i, np.int32), np.full(len(P), s, np.int32), P.astype(np.int32), sheet(i, P), y.astype(np.float32)))
    return [np.concatenate(v) for v in zip(*o)] if o else None


def data():
    M.ready()
    more()
    y18 = int(np.searchsorted(M.DAY, np.datetime64("2018-12-20")))
    with mp.get_context("fork").Pool(4) as p:
        for nm, key in KEY.items():
            Z = [z for z in p.map(rows, [(c, nm) for c in M.parts(M.S0 if key == "main" else y18, len(M.DAY) - 1, 16)], chunksize=1) if z]
            i, s, j, X, y = (np.concatenate(v) for v in zip(*Z))
            np.savez(os.path.join(ARG[3], f"tab_{key}.npz"), i=i, s=s, j=j, y=y)
            np.save(os.path.join(ARG[3], f"tab_{key}_X.npy"), X)
            print(nm, "行", len(i), "日", len(np.unique(i)), flush=True)
    np.savez(os.path.join(ARG[3], "days.npz"), year=M.DAY.astype("datetime64[Y]").astype(int) + 1970)


def learn():
    """年ごとに、前の年の12月までの行だけで学び、その年の点数を付ける"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X = np.load(os.path.join(ARG[3], "tab_main.npz")), np.load(os.path.join(ARG[3], "tab_main_X.npy"), mmap_mode="r")
    i, s, y = z["i"], z["s"], z["y"]
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    for Y in map(int, ARG[4].split(",")):
        n = int(np.searchsorted(yr[s], Y))                               # 売る日が前の年までの行（i の順に並んでいる）
        T, v = np.asarray(X[:n]), y[:n]
        k = np.isfinite(v)
        B = []
        _, st = np.unique(i[:n], return_index=True)
        for a, b in zip(st, np.r_[st[1:], n]):
            f = k[a:b]
            if f.sum() >= 100:
                t = T[a:b][f].astype(float)
                B.append(np.linalg.solve(t.T @ t + 5 * np.eye(t.shape[1]), t.T @ v[a:b][f]))
        w = np.mean(B, 0)
        m = HistGradientBoostingRegressor(**TREE).fit(T[k], v[k])
        o = dict(w=w)
        for key in KEY.values():
            q = np.load(os.path.join(ARG[3], f"tab_{key}.npz"))
            e = np.flatnonzero(yr[q["i"]] == Y)
            U = np.asarray(np.load(os.path.join(ARG[3], f"tab_{key}_X.npy"), mmap_mode="r")[e])
            o[key + "_lin"], o[key + "_tree"] = U @ w, m.predict(U)
        np.savez(os.path.join(ARG[3], f"score_{Y}.npz"), **o)
        print(Y, "学んだ行", int(k.sum()), "晩", len(B), flush=True)


def load(key):
    q = np.load(os.path.join(ARG[3], f"tab_{key}.npz"))
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    i, s, j = q["i"], q["s"], q["j"]
    e = yr[i] >= 2019
    i, s, j = i[e], s[e], j[e]
    Z = [np.load(os.path.join(ARG[3], f"score_{Y}.npz")) for Y in YEARS]
    lin, tree = (np.concatenate([z[f"{key}_{k}"] for z in Z]) for k in ("lin", "tree"))
    assert len(lin) == len(i)
    M17 = np.load(os.path.join(ARG[3], f"tab_{key}_X.npy"), mmap_mode="r")[np.flatnonzero(e)][:, :17] @ np.array(json.load(open(os.path.join(HERE, "..", "research", "night_mix", "weights.json")))["w"])
    return i, s, j, dict(lin=lin, tree=tree, M=M17)


def pos(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)


def play(key, n=10, day0=0):
    """点数ごとの、日ごとの円・1ティックの円・範囲の平均・選んだ銘柄"""
    i, s, j, Z = load(key)
    _, st = np.unique(i, return_index=True)
    o = {k: [np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), []] for k in ("L 半分ずつ", "足し算だけ", "木だけ", "M")}
    u = np.zeros(len(M.DAY))
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        d, e, P = i[a], s[a], j[a:b]
        if d < day0 or len(P) < 50:
            continue
        g = W.N[e, P]
        u[e] = np.nan_to_num(g).mean()
        v = {k: x[a:b] for k, x in Z.items()}
        for k, x in (("L 半分ずつ", pos(v["lin"]) + pos(v["tree"])), ("足し算だけ", v["lin"]), ("木だけ", v["tree"]), ("M", v["M"])):
            c = np.argsort(-x, kind="stable")[:n]
            q = np.minimum(np.floor(R.PUT / n / W.YEN[d - 1, P[c]]), 99)
            y = R.LAST[d, P[c]] * q
            o[k][0][e], o[k][1][e] = (np.nan_to_num(g[c]) * y).sum(), (np.where(np.isfinite(g[c]), W.TICK[d, P[c]], 0) * y).sum()
            o[k][2].append((d, e, P[c], q, y, g[c]))
    return o, u


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    late, rows_, keep = (W.M >= 120) & (W.M < 215), [], {}
    for nm, key in KEY.items():
        for n in (10, 5) if key == "main" else (10,):
            o, u = play(key, n)
            for k, (r, t, bk) in o.items():
                m0, m1 = Q.month(r), Q.month(r - t)
                keep[key, n, k] = (m0, m1)
                rows_.append(dict(範囲=nm, 銘柄=n, 点数=k, 二〇一九年から=stab(m0[120:215]), 一ティック不利=stab(m1[120:215]), 二一から二三年=stab(m0[144:180]), 二四から二六年=stab(m0[180:215]), 一位の窓=stab(m0[173:215]), 一晩の平均=100 * r[late].sum() / sum(x[4].sum() for x in bk if 120 <= W.M[x[1]] < 215),
                                  範囲との差のt=tval(100 * r[late] / R.PUT - 100 * u[late]), 一年の万円=m0[120:215].mean() * 12 / 1e4, 悪い月=m0[120:215].min(), 十二月=m0[215]))
            if key == "main":
                pd.DataFrame([(str(M.DAY[d]), str(M.DAY[e]), str(K.CODE[c]), int(q), float(R.LAST[d, c]), float(g)) for d, e, j, qq, yy, gg in o["L 半分ずつ"][2] for c, q, g in zip(j, qq, gg)], columns=["買った日", "売った日", "銘柄", "株数", "終値", "夜の成績"]).to_csv(os.path.join(ARG[3], f"learn_trades_{n}.csv"), index=False)
    T = pd.DataFrame(rows_)
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"), index=False)
    print(T.round(2).to_string(index=False))
    H, dr = np.load(ARG[1]), F.draws()
    Y = {t: (np.tile(Q.month(A.leg(3, 0, one=R.PUT / 9, times=t)[0]), (HOLD, 1)), .75) for t in (2.0, 4.0)}
    L = []
    for nm, kk in (("形 B（点数 M）", ("main", 10, "M")), ("形 C（点数 L、10銘柄）", ("main", 10, "L 半分ずつ")), ("形 C5（点数 L、5銘柄）", ("main", 5, "L 半分ずつ")), ("参考：点数 M、5銘柄", ("main", 5, "M")), ("参考：足し算だけ、10銘柄", ("main", 10, "足し算だけ")), ("参考：木だけ、10銘柄", ("main", 10, "木だけ"))):
        for q, (c, tm, nt) in enumerate(((.748, 2.0, ""), (.597, 4.0, "・約定が不利"))):
            v = keep[kk][q]
            L.append(dict(形=nm + nt, **Q.total(H, dict(s=0, g=.75, t=.75), [(np.tile(v, (HOLD, 1)), c), Y[tm]], dr)))
    O = pd.DataFrame(L).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).to_string())
    x = keep["main", 10, "L 半分ずつ"][0]
    print("年ごとの円（L、10銘柄）", {y: int(round(x[12 * (y - 2009):12 * (y - 2009) + 12].sum(), -2)) for y in YEARS})
    np.savez(os.path.join(ARG[3], "learn_month.npz"), r0=np.array(keep["main", 10, "L 半分ずつ"]), r5=np.array(keep["main", 5, "L 半分ずつ"]))
    t = T.set_index(["範囲", "銘柄", "点数"])
    nm0 = next(iter(KEY))
    h, base = t.loc[(nm0, 10, "L 半分ずつ")], dict(A=3.35, B=1.30, C=2.15)
    oth = [(key, t.loc[(nm, 10, "L 半分ずつ")].二〇一九年から, t.loc[(nm, 10, "M")].二〇一九年から) for nm, key in KEY.items() if key != "main"]
    c, c1, f, f1 = (O.loc[v] for v in ("形 C（点数 L、10銘柄）", "形 C（点数 L、10銘柄）・約定が不利", "形 C5（点数 L、5銘柄）", "形 C5（点数 L、5銘柄）・約定が不利"))
    ge = lambda q, a, b, d: q["割り引き十二月"] >= a and round(q["一位の窓"], 2) >= b and round(q["二〇一九年から"], 2) >= d      # noqa: E731
    V = [("C-1. 3.9以上・1ティック不利2.9以上・2つの時期とも M（3.40・3.76）より高い", h.二〇一九年から >= 3.9 and h.一ティック不利 >= 2.9 and h.二一から二三年 > 3.40 and h.二四から二六年 > 3.76, "・".join(r4(h[k]) for k in ("二〇一九年から", "一ティック不利", "二一から二三年", "二四から二六年"))),
         ("C-2. 見ていない3つの範囲のうち2つ以上で M より高く、残りもいまの点数より高い", sum(a > b for _, a, b in oth) >= 2 and all(a > base[k] for k, a, _ in oth), "、".join(f"{k} {r4(a)}（M {r4(b)}）" for k, a, b in oth)),
         ("C-3. 2.80以上・窓3.65以上・2019年から4.05以上", ge(c, 2.80, 3.65, 4.05), s3(c)),
         ("C-4. 約定が不利でも2.38以上", c1["割り引き十二月"] >= 2.38, s3(c1)),
         ("C5. 5銘柄で2.70以上・窓3.65以上・2019年から4.05以上・約定が不利でも2.28以上", ge(f, 2.70, 3.65, 4.05) and f1["割り引き十二月"] >= 2.28, s3(f) + "、不利 " + r4(f1["割り引き十二月"]))]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


def recent(day, n):
    """oy_lab の gap・real に渡す、点数 L の取引の一覧"""
    M.ready()
    o, _ = play("main", n, int(np.searchsorted(M.DAY, np.datetime64(day))))
    return {"M（点数 L のこと）": o["L 半分ずつ"][2]}


def codes():
    a, b = recent("2024-12-30", 10), recent("2026-11-25", 30)
    u = lambda o: sorted({str(K.CODE[c]) for v in o.values() for x in v for c in x[2]})     # noqa: E731
    print("H1", " ".join(u(a)))
    print("M1", " ".join(u(b)))


if __name__ == "__main__":
    if CMD in ("gap", "real"):
        M.recent, M.OUT = recent, OUT
        M.ARG[:] = [*ARG[:3], *ARG[4:]]
        os.makedirs(OUT, exist_ok=True)
        getattr(M, CMD)()
    else:
        dict(data=data, learn=learn, run=run, list=codes)[CMD]()
