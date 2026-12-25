#!/usr/bin/env python3
"""「17の数字をまとめた点数 M で選ぶ、夜だけの日本株」を、銘柄ごとの生の値段から、この1つのファイルだけで数え直す（第161部、2026-12-25）。ほかの道具は読み込まない。

決まり（research/night_mix.md）
  1. 毎日、直前60日の売買代金の平均で順位を付け、501〜2000位を取り出す
  2. 1ティックが前の日の終値の0.1%以下・終値が16,875円以下・けさ寄り付いた株だけを残す
  3. 17の数字（けさの窓と、前の日の終値までの16個）を範囲の中の順位に直し、重みを付けて足す
     重みは2010年8月〜2018年12月の、1日ごとの横並びの回帰の平均。ここでも生の値段から計算し直す
  4. 点数の高い10銘柄を16,875円ずつ（株数は切り捨て、99株まで）引けで買い、次の営業日の寄りで売る
使い方
  python3 -I -W ignore project/tools/recount_mix.py <銘柄ごとの npz の置き場> <oy_lab が書いた weights.json> <oy_lab が書いた取引の一覧 csv> [<月の円を書く場所>]
"""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
SRC, WEIGHTS, TRADES = sys.argv[1:4]
# 投信（REIT）の番号。値段の動き方が株と違うので外す
REIT = set(range(8951, 8988)) | {2971, 2972, 2979, 2989, 3226, 3227, 3234, 3240, 3249, 3263, 3269, 3278, 3279, 3281, 3282, 3283, 3285, 3287, 3290, 3292, 3295, 3296, 3298, 3308, 3309, 3451, 3453,
                                 3455, 3459, 3462, 3463, 3466, 3468, 3470, 3471, 3472, 3473, 3476, 3478, 3481, 3487, 3488, 3492}
# 値幅制限：前の日の終値がこの値段より下なら、上下この幅まで
LIMIT = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000),
         (70000, 10000), (100000, 15000), (150000, 30000), (200000, 40000), (300000, 50000), (500000, 70000), (700000, 100000), (1000000, 150000), (1500000, 300000), (2000000, 400000), (3000000, 500000), (5000000, 700000), (10**15, 1000000)]
# 呼び値：値段がこれ以下なら、1ティックはこの円
TICK = [(3000, 1), (5000, 5), (30000, 10), (50000, 50), (300000, 100), (500000, 500), (3000000, 1000), (5000000, 5000), (30000000, 10000), (10**15, 50000)]


def step(price, table, inside):
    """表を下から順に当てはめる（inside：境目の値段ちょうどを、その段に入れるか）"""
    out = np.full(len(price), np.nan)
    for top, w in reversed(table):
        out[(price <= top) if inside else (price < top)] = w
    return out


stock = {}
for f in sorted(os.listdir(SRC)):
    z = np.load(os.path.join(SRC, f))
    name = str(z["name"])
    if str(z["kind"]) == "EQUITY" and int(f[:4]) not in REIT and "REIT" not in name and "Investment Corp" not in name:
        stock[f[:4]] = (name, z["t"], z["v"], z["d"], z["p"])
many = pd.Series(np.concatenate([s[1] for s in stock.values()])).value_counts()
day = np.sort(many.index[many > .2 * many.max()].to_numpy())             # 東証が開いていた日
where = pd.Series(np.arange(len(day)), index=day)
date = day.astype("datetime64[D]")
START, SKIP = int(np.searchsorted(date, np.datetime64("2009-06-01"))), int(np.searchsorted(date, np.datetime64("2011-02-14")))   # 前は寄りの値段が壊れている。この日は全銘柄の寄りがおかしい
code = list(stock)
shape = (len(day), len(code))
night, noon, turn, yen, tick, held = (np.full(shape, np.nan) for _ in range(6))
for j, c in enumerate(code):
    _, t, v, div, split = stock[c]
    keep = np.isin(t, day)
    fac = np.ones(len(t))
    for d, r in split:
        fac[t < d] *= r
    op, cl, vol = v[0], v[3], v[4]
    real_o, real_c = np.round(op * fac, 2), np.round(cl * fac, 2)        # 分割を戻した、当時の値段
    prev = np.concatenate([[np.nan], real_c[:-1]])
    prev[1:][fac[1:] != fac[:-1]] = np.nan
    tk = step(real_c, TICK, True)
    wide = step(np.where(np.isnan(prev), 1.0, prev), LIMIT, False)
    up, down = real_c >= prev + wide - .6, real_c <= prev - wide + .6
    after = np.concatenate([[False], (up | down)[:-1]])                  # 前の日が制限いっぱいで終わった翌日は、幅が広がることがあるので見ない
    wrong = ~after & ((real_o > prev + wide + 1.5 * tk) | (real_o < prev - wide - 1.5 * tk))
    wrong |= np.isnan(prev) & (np.abs(op / np.concatenate([[np.nan], cl[:-1]]) - 1) > .3)
    i = where[t[keep]].to_numpy()
    o, k = np.full(len(day), np.nan), np.full(len(day), np.nan)
    lim, traded = np.zeros(len(day), bool), np.zeros(len(day), bool)
    o[i], k[i], lim[i] = np.where(wrong, np.nan, op)[keep], cl[keep], up[keep]
    amount = (cl * vol)[keep]
    traded[i] = amount > 0
    turn[i, j], yen[i, j], tick[i, j] = amount, real_c[keep], (tk / real_c)[keep]
    m = i[(op[keep] > 0) & (cl[keep] > 0)]
    x = np.full(len(day), np.nan)
    x[i] = (cl / op - 1)[keep]
    noon[m, j] = np.where(np.abs(x[m]) <= .3, x[m], np.nan)
    buy = np.flatnonzero(traded & (k > 0))                               # 引けで買える日
    sell = np.flatnonzero(traded & (o > 0))                              # 寄りで売れる日
    pay = np.zeros(len(day))
    for d, a in div:
        if int(d) in where.index:
            pay[where[int(d)]] += a
    base = np.full(len(day), np.nan)
    base[buy] = k[buy]
    big = np.concatenate([[False], pay[1:] > .1 * base[:-1]])
    pay[big] = 0
    paid = np.cumsum(pay)
    spot = np.searchsorted(buy, sell) - 1                                # 売る日より前の、最後に買えた引け
    s, b = sell[spot >= 0], buy[spot[spot >= 0]]
    before = np.concatenate([[-1], sell[:-1]])[spot >= 0]                # 1つ前に売れた日
    r = (o[s] + paid[s] - paid[b]) / k[b] - 1
    ok = (s - b <= 10) & (before <= b)                                   # 前に売れた日が、買った日より後なら、もう持っていない
    ok &= ~lim[b] & (r <= .5) & ~((s - b > 1) & (r > .3)) & (s >= START) & (s != SKIP)
    night[s[ok], j] = r[ok]
    last = pd.Series(np.where(traded, yen[:, j], np.nan)).ffill(limit=10).to_numpy()
    held[:, j] = last
noon[:START], noon[SKIP] = np.nan, np.nan
print("銘柄", len(code), "　日数", len(day), "　晩", int(np.isfinite(night).sum()), f"　{time.time() - T0:.0f}秒", flush=True)
both = (1 + night) * (1 + noon) - 1
money = np.nan_to_num(turn)
opened = (money > 0).sum(1) >= 300                                       # 祝日なのに行がある日は、売買のある銘柄がほとんどない
business = np.flatnonzero(opened)
later = {int(a): int(b) for a, b in zip(business[:-1], business[1:])}    # 次の営業日
FROM, FIT = int(np.searchsorted(date, np.datetime64("2010-08-01"))), int(np.searchsorted(date, np.datetime64("2019-01-01")))


def mean(a, i, n, j, least):
    """i より前の n 行の平均（値が least 個より少なければ欠け）"""
    w = a[i - n:i][:, j]
    k = np.isfinite(w)
    c = k.sum(0)
    return np.where(c >= least, np.where(k, w, 0).sum(0) / np.maximum(c, 1), np.nan)


def spread(a, i, n, j, least):
    """同じ窓の、ばらつき（n−1 で割る）"""
    w = a[i - n:i][:, j]
    k = np.isfinite(w)
    c = k.sum(0)
    m = np.where(k, w, 0).sum(0) / np.maximum(c, 1)
    return np.where(c >= least, np.sqrt((np.where(k, w - m, 0) ** 2).sum(0) / np.maximum(c - 1, 1)), np.nan)


def order(v):
    """同じ値は平均の順位。平均0・ばらつき1に直す。欠けは0"""
    out, k = np.zeros(len(v)), np.flatnonzero(np.isfinite(v))
    if len(k) > 30:
        _, inv, cnt = np.unique(v[k], return_inverse=True, return_counts=True)
        r = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
        out[k] = (r - r.mean()) / max(np.sqrt(((r - r.mean()) ** 2).mean()), 1e-9)
    return out


def group(i):
    enough = (np.isfinite(night[i - 240:i]).sum(0) >= 200) & (np.isfinite(noon[i - 240:i]).sum(0) >= 200)
    size = np.where(enough & (np.isfinite(turn[i - 60:i]).sum(0) >= 50), np.nansum(turn[i - 60:i], 0) / np.maximum(np.isfinite(turn[i - 60:i]).sum(0), 1), -1)
    line = np.argsort(-size, kind="stable")[:4500]
    t = np.nan_to_num(tick[i - 1])
    line = np.array([j for j in line if size[j] > 0 and 0 < t[j] <= .01][500:2000])
    return np.array([j for j in line if t[j] <= .001 * (1 + 1e-6) and yen[i - 1, j] <= 16875 and np.isfinite(night[i, j])], int)


def sheet(i, j):
    """17の数字の表"""
    n240, s240 = mean(night, i, 240, j, 168), spread(night, i, 240, j, 168)
    v5, v60 = money[i - 5:i][:, j].mean(0), money[i - 60:i][:, j].mean(0)
    cols = [night[i, j], mean(night, i, 5, j, 3), mean(night, i, 20, j, 14), mean(night, i, 60, j, 42), n240, n240 / s240, mean(noon, i, 5, j, 3), mean(noon, i, 20, j, 14), mean(noon, i, 240, j, 168),
            noon[i - 1, j], mean(both, i, 20, j, 14), mean(both, i, 240, j, 168), np.log(v5 / v60), np.log(np.maximum(v60, 1)), s240, spread(noon, i, 60, j, 42), np.log(np.where(yen[i - 1, j] > 0, yen[i - 1, j], np.nan))]
    return np.column_stack([order(c) for c in cols])


def learn(days):
    """1日ごとの横並びの回帰。成績は、その銘柄の直前60日の夜のばらつきで割ってから比べる"""
    out = []
    for i in days:
        s = later[i]
        j = group(i)
        if s >= FIT or len(j) < 100:
            continue
        y, q = night[s, j], spread(night, i, 60, j, 42)
        k = np.isfinite(y) & (q > 0)
        if k.sum() < 100:
            continue
        j, y, q = j[k], y[k], q[k]
        q = np.maximum(q, .7 * np.median(q))
        y = np.clip((y - (y / q).sum() / (1 / q).sum()) / q, -4, 4)
        y = y - y.mean()
        X = sheet(i, j)
        big = np.vstack([X, np.sqrt(5.0) * np.eye(17)])                  # 縮める分を、行を足して表す
        out.append(np.linalg.lstsq(big, np.concatenate([y, np.zeros(17)]), rcond=None)[0])
    return out


def trade(arg):
    days, w = arg
    out = []
    for i in days:
        j = group(i)
        if len(j) < 50 or i not in later:
            continue
        ten = j[np.argsort(-(sheet(i, j) @ w), kind="stable")[:10]]
        for c in ten:
            q = min(int(16875 // yen[i - 1, c]), 99)
            g = night[later[i], c]
            out.append((i, later[i], code[c], q, held[i, c] * q * (g if np.isfinite(g) else 0.0), held[i, c] * q * tick[i, c] if np.isfinite(g) else 0.0))
    return out


if __name__ == "__main__":
    use = [int(i) for i in business if i >= FROM and int(i) in later]
    cut = lambda d, n: [d[a::n] for a in range(n)]                       # noqa: E731
    with mp.get_context("fork").Pool(4) as p:
        w = np.mean([v for q in p.map(learn, cut([i for i in use if i < FIT - 1], 8), chunksize=1) for v in q], 0)
    old = np.array(json.load(open(WEIGHTS))["w"])
    print("重みのくらべ：いちばん大きい違い", f"{np.abs(w - old).max():.2e}", "　（重みの大きさは", f"{np.abs(old).max():.3f}まで）", f"　{time.time() - T0:.0f}秒", flush=True)
    with mp.get_context("fork").Pool(4) as p:
        mine = sorted(v for q in p.map(trade, [(d, w) for d in cut(use, 8)], chunksize=1) for v in q)
    A = pd.DataFrame(mine, columns=["i", "s", "銘柄", "株数", "円", "ティック"])
    A["買った日"], A["売った日"] = date[A.i].astype(str), date[A.s].astype(str)
    B = pd.read_csv(TRADES, dtype={"銘柄": str})
    B["円"] = B.終値 * B.株数 * B.夜の成績.fillna(0)
    a, b = A.groupby("買った日").銘柄.apply(frozenset), B.groupby("買った日").銘柄.apply(frozenset)
    both_ = a.index.intersection(b.index)
    print("日の数：この計算", len(a), "　oy_lab", len(b), "　10銘柄がすべて同じ日", int((a[both_] == b[both_]).sum()), "　同じ銘柄の割合", f"{100 * np.mean([len(x & y) / 10 for x, y in zip(a[both_], b[both_])]):.2f}%")
    mo = lambda T: T.groupby(T.売った日.str[:7]).円.sum()                 # noqa: E731
    x, y = mo(A), mo(B)
    g = (x - y).abs()
    print("月の円のくらべ：", len(g), "か月のうち1円より大きく違う月", int((g > 1).sum()), "　いちばん大きい違い（円）", round(float(g.max()), 2))
    sd = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                   # noqa: E731
    one = A.assign(円=A.円 - A.ティック)
    print("この形だけの安定度 2019年1月〜2026年11月：この計算", round(sd(x["2019-01":"2026-11"]), 3), "　1ティック不利", round(sd(mo(one)["2019-01":"2026-11"]), 3), "　2010年8月〜2018年", round(sd(x["2010-08":"2018-12"]), 3), f"　{time.time() - T0:.0f}秒")
    if len(sys.argv) > 4:
        A.drop(columns=["i", "s"]).to_csv(os.path.join(sys.argv[4], "recount_mix_trades.csv"), index=False)
