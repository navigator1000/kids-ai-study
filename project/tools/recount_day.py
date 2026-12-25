#!/usr/bin/env python3
"""「36の数字と毎年の学び直しで作る点数 H」の昼だけの日本株を、銘柄ごとの生の値段から数え直す（第178部、2026-12-25）。

土台は第161部の数え直しの道具 recount_mix.py（値段の読み込みだけを使う）。元の道具（kn・kw・oy・pb・pq）は読み込まない。範囲・36の数字・答え・学び・選び方・円の計算は、ここで書き直した。
使い方（<置き場> は大きな途中のファイルを書く場所）
  python3 -I -W ignore project/tools/recount_day.py table <銘柄ごとの npz の置き場> <weights.json> <置き場>
  python3 -I -W ignore project/tools/recount_day.py learn <置き場> <年,年,…>
  python3 -I -W ignore project/tools/recount_day.py match <置き場> <pq_lab が書いた trades_10.csv> <month_10.npz>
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


def prices():
    """高値・安値・始値・終値（売買のあった日だけ）"""
    out = [np.full(C.shape, np.nan) for _ in range(4)]
    for j, c in enumerate(C.code):
        _, t, v, _, _ = C.stock[c]
        k = np.isin(t, C.day) & (v[4] > 0)
        i = C.where[t[k]].to_numpy()
        for a, r in zip(out, range(4)):
            a[i, j] = v[r][k]
    return out


def market():
    """日ごとの市場の平均の動きと、銘柄ごとの「市場を抜いた動き」"""
    n = len(C.day)
    m, left = np.full(n, np.nan), np.full(C.shape, np.nan)
    for t in range(60, n):
        k = (C.money[t - 60:t].mean(0) > 2e7) & np.isfinite(C.both[t])
        if k.any():
            m[t] = np.clip(C.both[t][k], -.2, .2).mean()
    for t in range(180, n):
        w, x = C.both[t - 119:t + 1], m[t - 119:t + 1]
        a, b = np.isfinite(w), np.isfinite(x)
        ab = a & b[:, None]
        c1, c2 = ab.sum(0), a.sum(0)
        q = np.where(ab, w * np.where(b, x, 0)[:, None], 0).sum(0) / np.maximum(c1, 1) - np.where(a, w, 0).sum(0) / np.maximum(c2, 1) * x[b].mean()
        BETA[t] = np.where((c1 >= 80) & (c2 >= 80), np.clip(q / x[b].var(ddof=1), -1, 4), np.nan)
        left[t] = C.both[t] - BETA[t] * m[t]
    return left


def circle(i):
    """i の引けの後に分かる数字だけで決める範囲。0＝本番、9＝学ぶ時だけに使う"""
    w = slice(i - 239, i + 1)
    enough = (np.isfinite(C.night[w]).sum(0) >= 200) & (np.isfinite(C.noon[w]).sum(0) >= 200)
    v = C.turn[i - 59:i + 1]
    k = np.isfinite(v).sum(0)
    size = np.where(enough & (k >= 50), np.nansum(v, 0) / np.maximum(k, 1), -1)
    line = np.argsort(-size, kind="stable")[:4500]
    t = np.nan_to_num(C.tick[i])
    line = np.array([j for j in line if size[j] > 0 and 0 < t[j] <= .01][:2000])
    r, t, y = np.arange(len(line)), t[line], C.yen[i, line]
    ok = np.isfinite(C.both[i, line]) & (C.money[i, line] > 0) & (t <= .002 * (1 + 1e-6))
    kind = np.where((r >= 500) & (t <= .001 * (1 + 1e-6)) & (y <= 16875), 0, 9)
    return line[ok], kind[ok]


def numbers(i, j):
    """36の数字（i の引けまで）と、昼のばらつき60日"""
    e = i + 1
    avg = lambda a, n, least: C.mean(a, e, n, j, least)                  # noqa: E731
    dev = lambda a, n, least: C.spread(a, e, n, j, least)                # noqa: E731
    v60, v5, v1 = C.money[e - 60:e][:, j].mean(0), C.money[e - 5:e][:, j].mean(0), C.money[i, j]
    x240, sx = avg(C.noon, 240, 168), dev(C.noon, 60, 42)
    same = SAME[i, j]
    up = C.noon[e - 60:e][:, j]
    c = np.isfinite(up).sum(0)
    L = [C.noon[i, j], C.night[i, j], avg(C.noon, 5, 3), avg(C.night, 5, 3), avg(C.noon, 20, 14), avg(C.night, 20, 14), avg(C.noon, 60, 42), avg(C.night, 60, 42), x240, avg(C.night, 240, 168), x240 / dev(C.noon, 240, 168),
         avg(C.both, 5, 3), avg(C.both, 20, 14), avg(C.both, 60, 42), avg(C.both, 240, 168), LEFT[i, j], avg(LEFT, 5, 3), avg(LEFT, 20, 14), sx, dev(C.night, 60, 42),
         np.log(np.maximum(v1, 1) / np.maximum(v60, 1)), np.log(v5 / np.maximum(v60, 1)), np.log(np.maximum(v60, 1)), np.log(C.yen[i, j]),
         PLACE[i, j], avg(PLACE, 5, 3), avg(HEAD, 20, 14), avg(TAIL, 20, 14), WIDTH[i, j] / avg(WIDTH, 20, 14), BETA[i, j], same, np.where(c >= 42, (up > 0).sum(0) / np.maximum(c, 1), np.nan), C.noon[i - 1, j], C.noon[i - 2, j],
         LEVEL[i, j] - LEVEL[e - 240:e][:, j].max(0), LEVEL[i, j] - LEVEL[e - 60:e][:, j].min(0)]
    return np.column_stack([C.order(np.where(np.isfinite(v), v, np.nan)) for v in L]), sx


def one_day(i):
    j, kind = circle(i)
    if len(j) < 100:
        return None
    s = C.later[i]
    X, sx = numbers(i, j)
    g, q = C.noon[s, j], np.where(sx > 0, sx, np.nan)
    mid = np.nanmedian(q)
    q = np.where(np.isfinite(q), np.maximum(q, .7 * mid), np.nanmedian(np.maximum(q, .7 * mid)))
    y, k = np.full(len(j), np.nan), np.isfinite(g)
    if k.sum() >= 50:
        v = np.clip((g[k] - (g[k] / q[k]).sum() / (1 / q[k]).sum()) / q[k], -4, 4)
        y[k] = v - v.mean()
    pay = C.yen[i, j] * OP[s, j] / CL[i, j]                              # 寄りで払う1株の値段
    width = C.step(C.yen[i, j], C.LIMIT, False)
    floor = (C.yen[s, j] <= C.yen[i, j] - width + .6) & (np.abs(C.yen[s, j] / C.yen[i, j] / (CL[s, j] / CL[i, j]) - 1) < 1e-3)
    late = np.where(floor, np.nan_to_num(C.night[min(s + 1, len(C.day) - 1), j]), 0)
    fine = k & np.isfinite(pay)
    n = len(j)
    return np.full(n, i), np.full(n, s), j, kind, X.astype(np.float32), y, C.yen[i, j], np.where(fine, pay, 0), np.where(fine, (1 + np.nan_to_num(g)) * (1 + late) - 1, 0), C.tick[i, j]


def some(days):
    return [r for r in map(one_day, days) if r]


def table():
    use = [int(i) for i in C.business if i >= C.FROM and int(i) in C.later]
    with mp.get_context("fork").Pool(4) as p:
        R = sorted((r for q in p.map(some, [use[a::32] for a in range(32)], chunksize=1) for r in q), key=lambda r: r[0][0])
    i, s, j, kind, X, y, yen, pay, g, tk = (np.concatenate(v) for v in zip(*R))
    np.save(os.path.join(ARG[2], "rd_X.npy"), X)
    yr = C.date.astype("datetime64[Y]").astype(int) + 1970
    np.savez(os.path.join(ARG[2], "rd_tab.npz"), i=i, s=s, j=j, kind=kind, y=y, yen=yen, pay=pay, g=g, tick=tk, year=yr[s], date=C.date.astype(str), code=np.array(C.code))
    print("行", len(i), "　日", len(R), f"　{time.time() - T0:.0f}秒")


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X = np.load(os.path.join(ARG[0], "rd_tab.npz")), np.load(os.path.join(ARG[0], "rd_X.npy"), mmap_mode="r")
    i, y, yr = z["i"], z["y"], z["year"]
    for Y in map(int, ARG[1].split(",")):
        k = np.flatnonzero((yr < Y) & np.isfinite(y))
        A, v = np.asarray(X[k]), y[k].astype(np.float32)
        cut = np.r_[0, np.flatnonzero(np.diff(i[k])) + 1, len(k)]
        w = np.mean([np.linalg.lstsq(np.vstack([A[a:b].astype(float), np.sqrt(5.) * np.eye(36)]), np.r_[v[a:b], np.zeros(36)], rcond=None)[0] for a, b in zip(cut[:-1], cut[1:]) if b - a >= 100], 0)
        tree = HistGradientBoostingRegressor(**SETTING).fit(A, v)
        e = np.flatnonzero(yr == Y)
        U = np.asarray(X[e])
        np.savez(os.path.join(ARG[0], f"rd_{Y}.npz"), e=e, lin=U @ w, tree=tree.predict(U))
        print(Y, "学んだ行", len(k), f"　{time.time() - T0:.0f}秒", flush=True)


def match():
    z = np.load(os.path.join(ARG[0], "rd_tab.npz"))
    day, code = z["date"], z["code"]
    i, s, j, kind, yen, pay, g, tk = (z[k] for k in ("i", "s", "j", "kind", "yen", "pay", "g", "tick"))
    rank, out = (lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)), []      # noqa: E731
    years = [Y for Y in range(2019, 2027) if os.path.exists(os.path.join(ARG[0], f"rd_{Y}.npz"))]
    for Y in years:
        q = np.load(os.path.join(ARG[0], f"rd_{Y}.npz"))
        e, l, t = q["e"], q["lin"], q["tree"]
        cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
        for a, b in zip(cut[:-1], cut[1:]):
            k = np.flatnonzero(kind[e[a:b]] == 0)
            o = e[a:b][k[np.argsort(-(rank(l[a:b][k]) + rank(t[a:b][k])), kind="stable")[:10]]]
            out += [(day[s[r]], code[j[r]], yen[r], pay[r], g[r], tk[r]) for r in o]
    A = pd.DataFrame(out, columns=["売買の日", "銘柄", "前の終値", "寄り", "昼", "ティック"])
    B = pd.read_csv(ARG[1], dtype={"銘柄": str})
    B = B[B.売買の日.str[:4].astype(int).isin(years)]
    a, b = (T.groupby("売買の日").銘柄.apply(frozenset) for T in (A, B))
    k = a.index.intersection(b.index)
    share = np.mean([len(x & y) / 10 for x, y in zip(a[k], b[k])])
    y = np.minimum(np.floor(295_312.5 / 10 / A.前の終値), 99) * A.寄り
    mo = lambda v: v.groupby(A.売買の日.str[:7]).sum()                    # noqa: E731
    m0, m1 = mo(y * A.昼), mo(y * (A.昼 - A.ティック))
    W, ix = np.load(ARG[2]), [(int(v[:4]) - 2009) * 12 + int(v[5:]) - 1 for v in m0.index]
    ok = np.array(ix) < 215
    o0, o1 = W["yen"][ix], W["yen"][ix] - W["tick"][ix]
    sd = lambda v: np.mean(v) / np.std(v, ddof=1) * 12 ** .5             # noqa: E731
    print("年", years, "日の数", len(a), len(b), "10銘柄がすべて同じ日", int((a[k] == b[k]).sum()), f"同じ銘柄の割合 {100 * share:.2f}%")
    R = pd.DataFrame([dict(数え方=n, この計算の安定度=sd(p[ok]), 元の安定度=sd(q[ok]), この計算の1年の円=12 * p[ok].mean(), 元の1年の円=12 * q[ok].mean(), 月の円の相関=np.corrcoef(p[ok], q[ok])[0, 1]) for n, p, q in (("ふつう", m0.to_numpy(), o0), ("1ティック不利", m1.to_numpy(), o1))])
    print(R.round(3).to_string(index=False))
    R.assign(同じ銘柄の割合=100 * share).round(3).to_csv(os.path.join(HERE, "..", "research", "day_size", "recount.csv"), index=False)


if CMD == "table":
    sys.argv = ["x", ARG[0], ARG[1], "none"]
    import recount_mix as C                                              # noqa: E402
    C.night[np.abs(C.night) < 1e-9] = 0.0
    C.both = (1 + C.night) * (1 + C.noon) - 1
    LEVEL = np.cumsum(np.log1p(np.nan_to_num(C.both)), 0)
    OP, HI, LO, CL = prices()
    BETA = np.full(C.shape, np.nan)
    LEFT = market()
    PLACE = (CL - LO) / np.where(HI > LO, HI - LO, np.nan)
    HEAD, TAIL, WIDTH = (HI - np.maximum(OP, CL)) / CL, (np.minimum(OP, CL) - LO) / CL, (HI - LO) / CL
    week = pd.DatetimeIndex(C.date.astype("datetime64[ns]")).weekday.to_numpy()
    SAME = np.full(C.shape, np.nan)
    for t in range(200, len(C.day) - 1):                                 # 次の行と同じ曜日の、直前12回の昼の平均
        r = [q for q in range(t, max(t - 90, 0), -1) if week[q] == week[t + 1]][:12]
        w = C.noon[r]
        c = np.isfinite(w).sum(0)
        SAME[t] = np.where(c >= 8, np.nansum(w, 0) / np.maximum(c, 1), np.nan)
    print(f"下ごしらえ {time.time() - T0:.0f}秒", flush=True)
if __name__ == "__main__":
    dict(table=table, learn=learn, match=match)[CMD]()
