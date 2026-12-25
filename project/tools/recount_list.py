#!/usr/bin/env python3
"""かんたん版・月1回版の銘柄選びを、ほかの道具を読み込まずに数え直す（第200部、2026-12-25）。計画書 research/watch_list.md。

使い方：python3 -I -W ignore project/tools/recount_list.py <recount_learn.py の置き場> <書き出す npz> [<取引の一覧を書く csv>]
  recount_learn.py が生の値段から作った表（re_tab.npz・re_X.npy の1列目＝今朝の窓の順位）と、学び直した式の点数（re_<年>.npz）だけを使う。
"""
import csv
import os
import sys

import numpy as np

DIR, OUT = sys.argv[1], sys.argv[2]
SIZE, HOLD, BACK, NEED, YEN = 20, 5, 20, 10, 253_125 / 5                  # 表の大きさ、買う銘柄、点数を平均する営業日、最低の日数、1銘柄の円


def place(v):
    """小さい順の順位（0〜1）"""
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r / len(v)


z = np.load(os.path.join(DIR, "re_tab.npz"))
day, sell, who, before, held, night, tick, date = (z[k] for k in ("i", "s", "j", "yen", "held", "g", "tick", "date"))
gap = np.load(os.path.join(DIR, "re_X.npy"), mmap_mode="r")[:, 0]
point = np.full(len(day), np.nan)
for year in range(2019, 2027):
    q = np.load(os.path.join(DIR, f"re_{year}.npz"))
    e, a, b = q["e"], q["lin"], q["tree"]
    edge = np.r_[0, np.flatnonzero(np.diff(day[e])) + 1, len(e)]
    for u, v in zip(edge[:-1], edge[1:]):
        point[e[u:v]] = (place(a[u:v]) + place(b[u:v])) / 2
use = np.flatnonzero(np.isfinite(point))
edge = np.r_[0, np.flatnonzero(np.diff(day[use])) + 1, len(use)]
days = [use[u:v] for u, v in zip(edge[:-1], edge[1:])]                    # 1日ごとの行
width = int(who.max()) + 1
past, lists, month = [], None, None
book = {"かんたん版": [], "月1回版": []}
for rows in days:
    d = int(day[rows[0]])
    m = str(date[d])[:7]
    if m != month:                                                       # 月の最初の営業日の前の日までの点数で、表を作り直す
        month = m
        if len(past) >= NEED:
            box = np.array(past[-BACK:])
            n = np.isfinite(box).sum(0)
            avg = np.where(n >= NEED, np.nansum(box, 0) / np.maximum(n, 1), np.nan)
            here = who[rows]
            lists = here[np.argsort(-np.where(np.isfinite(avg[here]), avg[here], -9), kind="stable")[:SIZE]]
    if lists is not None:
        spot = {int(c): r for c, r in zip(who[rows], rows)}
        row = [spot[int(c)] for c in lists if int(c) in spot]            # 表の順。範囲から外れた日・寄らなかった日は飛ばす
        for name, pick in (("月1回版", row[:HOLD]), ("かんたん版", sorted(row, key=lambda r: -gap[r])[:HOLD])):
            for r in pick:
                book[name].append((str(date[d]), str(date[int(sell[r])]), str(z["code"][who[r]]), int(min(YEN // before[r], 99)), float(held[r]), float(night[r]), float(tick[r])))
    line = np.full(width, np.nan)
    line[who[rows]] = point[rows]
    past = (past + [line])[-BACK:]
months = [f"{y}-{k:02d}" for y in range(2019, 2027) for k in range(1, 13)]
out = {}
for name, B in book.items():
    v, t = np.zeros(len(months)), np.zeros(len(months))
    for _, s, _, q, p, g, k in B:
        if np.isfinite(g):
            v[months.index(s[:7])] += q * p * g
            t[months.index(s[:7])] += q * p * k
    out[name + "_円"], out[name + "_ティック"] = v, t
    x = v[1:95]
    print(name, "取引", len(B), "　2019年2月〜2026年11月の1年の円", round(12 * x.mean()), "　安定度", round(float(x.mean() / x.std(ddof=1) * 12 ** .5), 3), "　1ティック不利", round(float((v - t)[1:95].mean() / (v - t)[1:95].std(ddof=1) * 12 ** .5), 3))
np.savez(OUT, **out)
if len(sys.argv) > 3:
    with open(sys.argv[3], "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["形", "買う日", "売る日", "銘柄", "株数", "買った値段", "成績", "1ティック"])
        w.writerows([(n, *r) for n, B in book.items() for r in B])
