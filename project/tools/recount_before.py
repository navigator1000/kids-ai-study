#!/usr/bin/env python3
"""「権利日の前の高配当株」を、銘柄ごとの生の値段から、この1つのファイルだけで数え直す（第154部、2026-12-25）。ほかの道具は読み込まない。

決まり
  1. 毎月の「権利付き最終日」（月末が権利確定日の会社の、配当落ちの前の営業日）の引けで売買する
  2. 3か月先に権利日が来る会社（1年前の同じ月の、月末の権利で配当を出した会社）のうち、直前60日の売買代金が2,000位まで、
     株価が18,750円以下、ストップ高で引けていない、1年前にも値段が付いていた株だけを候補にする
  3. 1年前の同じ月の配当 ÷ いまの株価 が高い3銘柄を18,750円ずつ（株数は切り捨て、99株まで）買い、3か月後の権利付き最終日の引けで売る
  4. 費用は、買う日の1ティックの2つぶん
使い方
  python3 -I -W ignore project/tools/recount_before.py <銘柄ごとの npz の置き場> <op_lab.py export の npz>
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
SRC, OTHER = sys.argv[1:3]
MONEY, TOP, PICK, AHEAD = 18_750, 2000, 3, 3
REIT = set(range(8951, 8988)) | {2971, 2972, 2979, 2989, 3226, 3227, 3234, 3240, 3249, 3263, 3269, 3278, 3279, 3281, 3282, 3283, 3285, 3287, 3290, 3292, 3295, 3296, 3298, 3308, 3309, 3451, 3453,
                                 3455, 3459, 3462, 3463, 3466, 3468, 3470, 3471, 3472, 3473, 3476, 3478, 3481, 3487, 3488, 3492}
LIMIT = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000), (30000, 5000), (50000, 7000),
         (70000, 10000), (100000, 15000), (150000, 30000), (200000, 40000), (300000, 50000), (500000, 70000), (700000, 100000), (1000000, 150000), (1500000, 300000), (2000000, 400000), (3000000, 500000), (10**15, 700000)]
TICK = [(3000, 1), (5000, 5), (30000, 10), (50000, 50), (300000, 100), (500000, 500), (3000000, 1000), (5000000, 5000), (30000000, 10000), (10**15, 50000)]


def band(price, table, inside):
    out = np.full(len(price), np.nan)
    for top, w in reversed(table):
        out[(price <= top) if inside else (price < top)] = w
    return out


raw = {}
for f in sorted(os.listdir(SRC)):
    z = np.load(os.path.join(SRC, f))
    nm = str(z["name"])
    if str(z["kind"]) == "EQUITY" and int(f[:4]) not in REIT and "REIT" not in nm and "Investment Corp" not in nm:
        raw[f[:4]] = (nm, z["t"], z["v"], z["d"], z["p"])
n_day = pd.Series(np.concatenate([v[1] for v in raw.values()])).value_counts()
day = np.sort(n_day.index[n_day > .2 * n_day.max()].to_numpy())          # 東証が開いていた日
ind = pd.Index(day)
date = pd.DatetimeIndex(day.astype("datetime64[D]"))
code, name = list(raw), [v[0] for v in raw.values()]
n, k = len(day), len(code)
close, value, yen, tick, div = (np.full((n, k), np.nan) for _ in range(5))
full = np.zeros((n, k), bool)                                            # ストップ高で引けた
for j, (_, t, v, dv, sp) in enumerate(raw.values()):
    s = pd.DataFrame(dict(c=v[3], q=v[4]), index=t)
    f = np.ones(len(t))
    for d, r in sp:
        f[t < d] *= r
    s["real"] = np.round(s.c * f, 2)
    p = s.real.shift(1).where(pd.Series(f, index=t).diff().abs().fillna(1) == 0)   # 分割の日は、前の日の値段と比べない
    w = band(p.fillna(1.0).to_numpy(), LIMIT, False)
    tk = band(s.real.to_numpy(), TICK, True)
    s["full"] = s.real >= p + w - .6
    pp = p.shift(1)
    stuck = (p - pp).abs() >= np.r_[np.nan, w[:-1]] - .6                 # 前の日が制限いっぱいで終わった
    far = (s.real - p).abs() > w + 1.5 * tk
    s["tk"] = tk
    s.loc[~(s.c * s.q > 0), ["c", "real"]] = np.nan
    ok = s.c.dropna()
    jump = (ok / ok.shift(1) - 1).abs().reindex(s.index)
    bad = far.where(p.notna() & ~stuck, jump > .3).fillna(False).astype(bool)
    at = ind.get_indexer(s.index)
    g = at >= 0
    close[at[g], j] = s.c.where(~bad)[g]
    value[at[g], j] = (v[3] * v[4])[g]
    yen[at[g], j], tick[at[g], j], full[at[g], j] = s.real[g], s.tk[g] / s.real[g], s.full[g]
    for d, a in dv:
        i = ind.get_indexer([int(d)])[0]
        if i >= 0:
            div[i, j] = np.nansum([div[i, j], a])
last = pd.DataFrame(close).ffill(limit=10).to_numpy()
prev = np.vstack([np.full((1, k), np.nan), last[:-1]])
div = np.nan_to_num(div)
paid = div.copy()                                                        # 配当の記録（会社を選ぶ時に使う）
gross = np.nan_to_num(np.where(div > .1 * prev, 0.0, div))
paid[paid > .1 * np.nan_to_num(prev, nan=np.inf)] = 0.0                  # 前の終値の10%を超える配当は、数字の誤りとみなす（前の日に値段が無ければ、最後に付いた終値と比べる）
daily = np.nan_to_num((last + gross) / prev - 1)                         # 配当込みの、1日の上がり
print("銘柄", k, "　日数", n, f"　{time.time() - T0:.0f}秒", flush=True)

ym = date.year * 12 + date.month - 1
FIRST = 2009 * 12
last_cum = {}                                                            # 月 → 権利付き最終日の番号
for m in range(2008 * 12, 2026 * 12 + 11):
    i = np.flatnonzero(ym == m)
    if len(i) < 6:
        continue
    tail = i[-6:]
    payers = (paid[tail] > 0).sum(1)
    back = 2 if date[i[-1]] < pd.Timestamp("2019-07-16") else 1
    last_cum[m] = (int(tail[np.argmax(payers)]) if payers.sum() >= 10 else int(i[-1]) - back) - 1
mean60 = pd.DataFrame(value).rolling(60, min_periods=50).mean().shift(1).to_numpy()
money = np.zeros(216)
book = {}
for m in range(2013 * 12, 2026 * 12 + 14):
    b, old = last_cum.get(m - AHEAD), last_cum.get(m - 12)
    if b is None or old is None:
        continue
    order = np.argsort(-np.nan_to_num(mean60[b]), kind="stable")[:TOP]
    c = [j for j in order if mean60[b, j] > 0 and paid[old + 1, j] > 0 and np.isfinite(close[b, j]) and not full[b, j] and yen[b, j] <= MONEY and np.isfinite(close[max(old - 20, 0):old + 1, j]).sum() >= 10]
    c = sorted(c, key=lambda j: -paid[old + 1, j] / close[b, j])[:PICK]
    if len(c) < PICK:
        continue
    e = min(last_cum.get(m, n - 1), n - 1)
    book[m] = [code[j] for j in c]
    for j in c:
        have = np.clip(MONEY // yen[b, j], 1, 99) * yen[b, j]
        worth = have * np.cumprod(1 + daily[b + 1:e + 1, j])
        gain = np.diff(np.r_[have, worth])
        assert np.isfinite(gain).all() and np.isfinite(tick[b, j]), (m, code[j], str(date[b])[:10], yen[b, j], tick[b, j])
        gain[0] -= 2 * tick[b, j] * have
        for d, g in zip(range(b + 1, e + 1), gain):
            money[ym[d] - FIRST] += g
z = np.load(OTHER)
mine, other = money, z["yen"]
theirs = {int(m) + FIRST: [str(x) for x in c] for m, c in zip(z["month"], z["code"])}
same = [set(book[m]) == set(theirs[m]) for m in book if m in theirs]
sd = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                       # noqa: E731
print("選んだ3銘柄が同じだった組", sum(same), "／", len(same), f"（{100 * np.mean(same):.1f}%）")
for m in sorted(book):
    if m in theirs and set(book[m]) != set(theirs[m]):
        print("  違った組", f"{m // 12}年{m % 12 + 1}月", "この計算", book[m], "元の道具", theirs[m])
for nm, (a, b) in {"2013〜18年": (51, 120), "2019年から": (120, 215), "1位と同じ窓": (173, 215)}.items():
    print(nm, "安定度：この計算", round(sd(mine[a:b]), 3), "　元の道具", round(sd(other[a:b]), 3), "　1年の円：この計算", round(mine[a:b].mean() * 12), "　元の道具", round(other[a:b].mean() * 12))
gap = np.abs(mine - other)[51:216]
print("月の円の違い：1円より大きい月", int((gap > 1).sum()), "／", len(gap), "　いちばん大きい違い", round(float(gap.max())), "円", f"　{time.time() - T0:.0f}秒")
