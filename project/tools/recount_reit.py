#!/usr/bin/env python3
"""夜の不動産投信を、ほかの道具を読み込まずに生の値段から数え直す（第210部、2026-12-25）。計画書 research/form_r_start.md。

使い方：python3 -I -W ignore project/tools/recount_reit.py <銘柄ごとの日足の置き場> <weights.json> <書き出す npz> [<取引の一覧の csv>]
"""
import csv
import datetime
import json
import math
import os
import re
import sys

import numpy as np

DIR, WEIGHT, OUT = sys.argv[1:4]
BUDGET, FLOOR = 168_750, 50_000_000
OLD = {2971, 2972, 2979, 2989, 3226, 3227, 3234, 3240, 3249, 3263, 3269, 3278, 3279, 3281, 3282, 3283, 3285, 3287, 3290, 3292, 3295, 3296, 3298, 3308, 3309, 3451, 3453, 3455, 3459, 3462, 3463, 3466, 3468, 3470, 3471, 3472, 3473, 3476, 3478, 3481, 3487, 3488, 3492, *range(8951, 8988)}
STEP = [(3e3, 1), (5e3, 5), (3e4, 10), (5e4, 50), (3e5, 100), (5e5, 500), (3e6, 1000), (5e6, 5000)]


def step(p):
    return next((s for top, s in STEP if p <= top), 10_000)


# 営業日：300銘柄以上が売買された日
count, book = {}, {}
for name in sorted(os.listdir(DIR)):
    z = np.load(os.path.join(DIR, name))
    traded = z["v"][4] > 0
    for d in z["t"][traded & (z["t"] >= 14000)]:
        count[int(d)] = count.get(int(d), 0) + 1
    code = name[:-4]
    if code.isdigit() and str(z["kind"]) == "EQUITY" and (int(code) in OLD or re.search(r"REIT|Investment Corp", str(z["name"]))):
        book[code] = {k: z[k] for k in ("t", "v", "d", "p")}
days = sorted(d for d, n in count.items() if n >= 300)
place = {d: k for k, d in enumerate(days)}
codes = sorted(book)
size = (len(days), len(codes))
night, daytime, money, price, units = (np.full(size, np.nan) for _ in range(5))
for c, code in enumerate(codes):
    b, last = book[code], None
    pays = {}
    for d, y in b["d"]:
        pays[int(d)] = pays.get(int(d), 0.) + float(y)
    cuts = [(int(d), float(r)) for d, r in b["p"]]
    for d, o, _, _, close, vol in zip(b["t"], *b["v"]):
        d = int(d)
        if d not in place or not (o > 0 and close > 0 and vol > 0):
            continue
        k, back = place[d], math.prod(r for t, r in cuts if d < t)       # back：分割の前の値段に戻す倍率
        if last is not None and k - last[0] <= 10:
            pay = pays.get(d, 0.)
            g = (o + (pay if pay <= .1 * last[1] else 0.)) / last[1] - 1
            if -.4 <= g <= .2:
                night[k, c] = g
        daytime[k, c], money[k, c], price[k, c], units[k, c] = close / o - 1, close * vol, close * back, vol / back
        last = (k, close)


def mean(a, k, n, need):
    """k 行目までの n 行の平均（欠けは飛ばす）"""
    b = a[max(k - n + 1, 0):k + 1]
    m = np.isfinite(b).sum(0)
    return np.where(m >= need, np.nansum(b, 0) / np.maximum(m, 1), np.nan)


def spread(a, k, n, need):
    b = a[max(k - n + 1, 0):k + 1]
    m, avg = np.isfinite(b).sum(0), mean(a, k, n, 1)
    return np.where(m >= need, np.sqrt(np.nansum((b - avg) ** 2, 0) / np.maximum(m - 1, 1)), np.nan)


def rank(v):
    ok, out = np.isfinite(v), np.zeros(len(v))
    if ok.sum() > 8:
        x = v[ok]
        r = np.array([(x < a).sum() + ((x == a).sum() + 1) / 2 for a in x])      # 同じ値は平均の順位
        out[ok] = (r - r.mean()) / max(r.std(ddof=1), 1e-9)
    return out


weight = np.array(json.load(open(WEIGHT))["w"])
flat, whole = np.nan_to_num(money), (1 + night) * (1 + daytime) - 1
flow = np.nan_to_num(units)
trades = {1: [], 2: []}
start = next(k for k, d in enumerate(days) if d >= (datetime.date(2010, 8, 1) - datetime.date(1970, 1, 1)).days)
for k in range(start, len(days) - 1):
    y = k - 1                                                            # 前の営業日までの数字
    m60 = mean(flat, y, 60, 42)
    here = np.flatnonzero((np.nan_to_num(m60) >= 1e7) & np.isfinite(night[k]) & (np.nan_to_num(price[y]) > 0))
    if len(here) < 12:
        continue
    with np.errstate(all="ignore"):
        s240 = spread(night, y, 240, 168)
        look = [night[k], mean(night, y, 5, 3), mean(night, y, 20, 14), mean(night, y, 60, 42), mean(night, y, 240, 168), mean(night, y, 240, 168) / s240, mean(daytime, y, 5, 3), mean(daytime, y, 20, 14), mean(daytime, y, 240, 168),
                daytime[y], mean(whole, y, 20, 14), mean(whole, y, 240, 168), np.log(mean(flat, y, 5, 3) / m60), np.log(np.maximum(m60, 1)), s240, spread(daytime, y, 60, 42), np.log(price[y])]
    score = sum(w * rank(v[here]) for w, v in zip(weight, look))
    order = here[np.argsort(-score, kind="stable")]
    order = [c for c in order if m60[c] >= FLOOR and price[y, c] <= BUDGET]
    if len(order) < 2:
        continue
    u60 = mean(flow, y, 60, 42)
    for n in (1, 2):
        for c in order[:n]:
            u = int(BUDGET // price[y, c])
            if not np.isfinite(price[k, c]):
                continue
            t = step(price[k, c]) / price[k, c]
            pay = t * min(math.exp(7.581 - .704 * math.log(max(u60[c] / u * 100, 1))), 6)
            g = night[k + 1, c]
            trades[n].append((days[k], days[k + 1], codes[c], u, price[k, c], g if np.isfinite(g) else 0., pay, t))
date = lambda d: str(datetime.date(1970, 1, 1) + datetime.timedelta(days=d))      # noqa: E731
save = {}
for n, B in trades.items():
    got, cost = np.zeros(216), np.zeros(216)                             # 2009年1月から
    for _, s, _, u, p, g, pay, _ in B:
        q = date(s)
        m = (int(q[:4]) - 2009) * 12 + int(q[5:7]) - 1
        got[m] += u * p * g
        cost[m] += u * p * pay
    save[f"{n}_円"], save[f"{n}_費用"] = got, cost
    x = (got - cost)[120:215]
    print(f"{n}銘柄：取引{len(B)}、2019年から費用の後の1年 {12 * x.mean():,.0f}円、手堅さ {x.mean() / x.std(ddof=1) * 12 ** .5:.2f}")
np.savez(OUT, **save)
if len(sys.argv) > 4:
    with open(sys.argv[4], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["銘柄の数", "買う日", "売る日", "銘柄", "口数", "買った値段", "成績", "自分の注文の費用", "1ティック"])
        w.writerows([(n, date(a), date(b), c, u, round(p), f"{g:.6f}", f"{e:.6f}", f"{t:.6f}") for n, B in trades.items() for a, b, c, u, p, g, e, t in B])
