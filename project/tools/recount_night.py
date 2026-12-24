#!/usr/bin/env python3
"""「夜だけの日本株」を、銘柄ごとの生の値段から、この1つのファイルだけで数え直す（第118部の確かめ、2026-12-25）。ほかの道具は読み込まない。

決まり
  1. 20営業日ごとに、直前60日の売買代金の平均で順位を付け、501〜2000位を取り出す
  2. 1ティックが前の日の終値の0.1%以下で、終値が16,875円以下の株だけを残す
  3. 直前240日の「前の日の引け → 朝の寄り」の上がりの平均が大きい10銘柄を、16,875円ずつ（株数は切り捨て、99株まで）、
     毎日引けで買い、翌朝の寄りで売る。次の選び直しまでの20営業日つづける
使い方
  python3 -I -W ignore project/tools/recount_night.py <銘柄ごとの npz の置き場> <kr_lab.py run が書き出した月の円の npz> <picks.csv>
"""
import csv
import os
import re
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
SRC, OTHER, PICKS = sys.argv[1:4]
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
    held[1:, j] = last[:-1]
noon[:START], noon[SKIP] = np.nan, np.nan
print("銘柄", len(code), "　日数", len(day), "　晩", int(np.isfinite(night).sum()), f"　{time.time() - T0:.0f}秒", flush=True)

roll = lambda a, n, least: pd.DataFrame(a).rolling(n, min_periods=least).mean().shift(1).to_numpy()            # noqa: E731  その日より前の n 日
count = lambda a, n: pd.DataFrame(np.isfinite(a).astype(float)).rolling(n, min_periods=1).sum().shift(1).to_numpy()  # noqa: E731
size, good = roll(turn, 60, 50), roll(night, 240, 192)
okay = (count(night, 240) >= 200) & (count(noon, 240) >= 200)
first = int(np.searchsorted(date, np.datetime64("2010-07-01")))
month = (date.astype("datetime64[M]").astype(int) - 39 * 12)
mine, picks = np.zeros((20, 216)), []
for off in range(20):
    for k in range(first + off, len(day) - 1, 20):
        s = np.where(okay[k] & (size[k] > 0), size[k], -1)
        order = [j for j in np.argsort(-s, kind="stable")[:3000] if s[j] > 0 and 0 < tick[k - 1, j] <= .01][500:2000]
        order = [j for j in order if tick[k - 1, j] <= .001 and yen[k - 1, j] <= 16875 and np.isfinite(good[k, j])]
        ten = sorted(order, key=lambda j: -good[k, j])[:10]
        for j in ten:
            q = min(int(16875 // yen[k - 1, j]), 99)
            for d in range(k + 1, min(k + 20, len(day) - 1) + 1):
                if np.isfinite(night[d, j]) and 0 <= month[d] < 216:
                    mine[off, month[d]] += night[d, j] * held[d, j] * q
        if off == 0:
            picks.append((str(date[k]), [code[j] for j in ten]))
other = np.load(OTHER)["yen"]
gap = np.abs(mine - other)
sd = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                        # noqa: E731
print("月の円のくらべ：20通り×216か月のうち、1円より大きく違う月", int((gap > 1).sum()), "　いちばん大きい違い（円）", round(float(gap.max()), 2))
print("この形だけの安定度（真ん中）2019年1月〜2026年11月：この計算", round(float(np.median([sd(v[120:215]) for v in mine])), 3), "　kr_lab", round(float(np.median([sd(v[120:215]) for v in other])), 3))
print("同じ窓（2023年6月〜）：この計算", round(float(np.median([sd(v[173:215]) for v in mine])), 3), "　kr_lab", round(float(np.median([sd(v[173:215]) for v in other])), 3))
rows = {r["日"]: re.findall(r"(?:^|・)([0-9]{4}) ", r["銘柄"]) for r in csv.DictReader(open(PICKS))}
print("選んだ10銘柄が同じだった回", sum(rows.get(d) == c for d, c in picks), "／", len(picks), f"　{time.time() - T0:.0f}秒")
