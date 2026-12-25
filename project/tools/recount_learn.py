#!/usr/bin/env python3
"""「31の数字と毎年の学び直しで作る点数 L」の夜だけの日本株を、銘柄ごとの生の値段から数え直す（第165部、2026-12-25）。

土台は第161部の数え直しの道具 recount_mix.py（値段の読み込み・範囲・17の数字）。元の道具（kn・kw・oy・pb）は読み込まない。足した14の数字、答えの作り方、学び、選び方をここで書き直した。
使い方（<置き場> は大きな途中のファイルを書く場所）
  python3 -I -W ignore project/tools/recount_learn.py table <銘柄ごとの npz の置き場> <weights.json> <置き場>
  python3 -I -W ignore project/tools/recount_learn.py learn <置き場> <年,年,…>
  python3 -I -W ignore project/tools/recount_learn.py match <置き場> <pb_lab が書いた取引の一覧 csv> <pf_lab.py month が書いた npz>
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, CMD, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1], sys.argv[2:]
sys.path.insert(0, HERE)
SETTING = dict(early_stopping=False, random_state=0, max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50.)


def part(a, i, n, j, least, what):
    """i より前の n 行のうち、値のある日についての割合や真ん中"""
    w = a[i - n:i][:, j]
    c = np.isfinite(w).sum(0)
    v = np.nanmedian(np.where(c > 0, w, 0.0), 0) if what == "真ん中" else ((w > 0) if what == "プラス" else (w < 0)).sum(0) / np.maximum(c, 1)
    return np.where(c >= least, v, np.nan)


def numbers(i, j):
    """31の数字（i の朝の寄りまでの値段だけで作る）と、60日のばらつき"""
    sd60 = C.spread(C.night, i, 60, j, 42)
    v60 = C.money[i - 60:i][:, j].mean(0)
    new = [C.night[i - 1, j], part(C.night, i, 20, j, 14, "プラス"), part(C.night, i, 60, j, 42, "プラス"), part(C.noon, i, 20, j, 14, "マイナス"), part(C.noon, i, 60, j, 42, "マイナス"), part(C.night, i, 60, j, 42, "真ん中"),
           C.night[i, j] / sd60, C.spread(C.noon, i, 20, j, 14) / C.spread(C.noon, i, 240, j, 168), LEVEL[i - 1, j] - LEVEL[i - 240:i][:, j].max(0), np.log(np.maximum(C.money[i - 1, j], 1) / np.maximum(v60, 1)),
           1 - (C.money[i - 60:i][:, j] > 0).mean(0), C.tick[i - 1, j], C.both[i - 1, j], C.mean(C.night, i, 120, j, 84)]
    return np.column_stack([C.sheet(i, j)] + [C.order(c) for c in new]), sd60


def one_day(i):
    """1日ぶんの、31の数字と答え（次の寄りまでの成績を、範囲の平均から引いて、60日のばらつきで割ったもの）"""
    j = C.group(i)
    if len(j) < 50 or i not in C.later:
        return None
    s = C.later[i]
    X, sd60 = numbers(i, j)
    g = C.night[s, j]
    q = np.where(sd60 > 0, sd60, np.nan)
    mid = np.nanmedian(q)
    q = np.where(np.isfinite(q), np.maximum(q, .7 * mid), np.nanmedian(np.maximum(q, .7 * mid)))
    y, k = np.full(len(j), np.nan), np.isfinite(g)
    if k.sum() >= 50:
        v = np.clip((g[k] - (g[k] / q[k]).sum() / (1 / q[k]).sum()) / q[k], -4, 4)
        y[k] = v - v.mean()
    n = len(j)
    return np.full(n, i), np.full(n, s), j, X.astype(np.float32), y, C.yen[i - 1, j], C.held[i, j], np.where(k, g, 0.0), np.where(k, C.tick[i, j], 0.0)


def some(days):
    return [r for r in map(one_day, days) if r]


def table():
    use = [int(i) for i in C.business if i >= C.FROM and int(i) in C.later]
    with mp.get_context("fork").Pool(4) as p:
        R = sorted((r for q in p.map(some, [use[a::32] for a in range(32)], chunksize=1) for r in q), key=lambda r: r[0][0])
    i, s, j, X, y, yen, held, g, tk = (np.concatenate(v) for v in zip(*R))
    np.save(os.path.join(ARG[2], "re_X.npy"), X)
    yr = C.date.astype("datetime64[Y]").astype(int) + 1970
    np.savez(os.path.join(ARG[2], "re_tab.npz"), i=i, s=s, j=j, y=y, yen=yen, held=held, g=g, tick=tk, ybuy=yr[i], ysell=yr[s], date=C.date.astype(str), code=np.array(C.code))
    print("行", len(i), "　日", len(R), f"　{time.time() - T0:.0f}秒")


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X = np.load(os.path.join(ARG[0], "re_tab.npz")), np.load(os.path.join(ARG[0], "re_X.npy"), mmap_mode="r")
    i, y, buy, sell = z["i"], z["y"], z["ybuy"], z["ysell"]
    for Y in map(int, ARG[1].split(",")):
        k = np.flatnonzero((sell < Y) & np.isfinite(y))                  # 売った日が前の年までの行だけで学ぶ
        A, v = np.asarray(X[k]), y[k].astype(np.float32)
        cut = np.r_[0, np.flatnonzero(np.diff(i[k])) + 1, len(k)]
        w = np.mean([np.linalg.lstsq(np.vstack([A[a:b].astype(float), np.sqrt(5.) * np.eye(31)]), np.r_[v[a:b], np.zeros(31)], rcond=None)[0] for a, b in zip(cut[:-1], cut[1:]) if b - a >= 100], 0)
        tree = HistGradientBoostingRegressor(**SETTING).fit(A, v)
        e = np.flatnonzero(buy == Y)
        U = np.asarray(X[e])
        np.savez(os.path.join(ARG[0], f"re_{Y}.npz"), e=e, lin=U @ w, tree=tree.predict(U))
        print(Y, "学んだ行", len(k), f"　{time.time() - T0:.0f}秒", flush=True)


def match():
    z = np.load(os.path.join(ARG[0], "re_tab.npz"))
    day, code, out = z["date"], z["code"], []
    i, s, j, yen, held, g, tk = (z[k] for k in ("i", "s", "j", "yen", "held", "g", "tick"))
    rank = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    for Y in range(2019, 2027):
        q = np.load(os.path.join(ARG[0], f"re_{Y}.npz"))
        e, l, t = q["e"], q["lin"], q["tree"]
        cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
        for a, b in zip(cut[:-1], cut[1:]):
            o = e[a:b][np.argsort(-(rank(l[a:b]) + rank(t[a:b])), kind="stable")[:10]]
            out += [(day[i[r]], day[s[r]], code[j[r]], n + 1, yen[r], held[r], g[r], tk[r]) for n, r in enumerate(o)]
    A = pd.DataFrame(out, columns=["買った日", "売った日", "銘柄", "順位", "前の日の終値", "終値", "成績", "ティック"])
    B = pd.read_csv(ARG[1], dtype={"銘柄": str})
    a, b = (T.groupby("買った日").銘柄.apply(frozenset) for T in (A, B))
    k = a.index.intersection(b.index)
    share = np.mean([len(x & y) / 10 for x, y in zip(a[k], b[k])])
    print("日の数：この計算", len(a), "　pb_lab", len(b), "　10銘柄がすべて同じ日", int((a[k] == b[k]).sum()), f"　同じ銘柄の割合 {100 * share:.2f}%")
    sd, W, res = (lambda v: v.mean() / v.std(ddof=1) * 12 ** .5), np.load(ARG[2]), []
    for f, n, put in (("D", 10, 295_312.5), ("D5", 5, 253_125.0)):
        T = A[A.順位 <= n]
        q = np.minimum(np.floor(put / n / T.前の日の終値), 99) * T.終値
        m = [(q * v).groupby(T.売った日.str[:7]).sum()["2019-01":"2026-11"].to_numpy() for v in (T.成績, T.成績 - T.ティック)]
        old = [W[f"{f}_yen"][120:215], W[f"{f}_yen"][120:215] - W[f"{f}_tick"][120:215]]
        for nm, x, y in zip(("ふつう", "1ティック不利"), m, old):
            res.append(dict(形=f, 数え方=nm, この計算の安定度=sd(x), 元の安定度=sd(y), この計算の1年の円=12 * x.mean(), 元の1年の円=12 * y.mean(), 月ごとの円の相関=np.corrcoef(x, y)[0, 1]))
    R = pd.DataFrame(res)
    print(R.round(3).to_string(index=False))
    R.assign(同じ銘柄の割合=100 * share).round(3).to_csv(os.path.join(HERE, "..", "research", "form_d_start", "recount.csv"), index=False)
    d = (R.この計算の安定度 - R.元の安定度).abs().max()
    print("○" if share >= .97 and d <= .1 else "×", f"1. 同じ銘柄97%以上・安定度の差0.1以下 ： {100 * share:.1f}%、{d:.3f}")


if CMD == "table":
    sys.argv = ["x", ARG[0], ARG[1], "none"]
    import recount_mix as C                                              # noqa: E402
    C.night[np.abs(C.night) < 1e-9] = 0.0                                # 配当の足し引きの丸めで、成績ちょうど0の晩がごく小さなプラス・マイナスになるのを戻す
    C.both = (1 + C.night) * (1 + C.noon) - 1
    LEVEL = np.cumsum(np.log1p(np.nan_to_num(C.both)), 0)
if __name__ == "__main__":
    dict(table=table, learn=learn, match=match)[CMD]()
