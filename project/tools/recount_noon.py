#!/usr/bin/env python3
"""形 N の昼の株（12時30分に買い、その日の引けで売る）を、銘柄ごとの生の日足と1時間足だけから数え直す（第190部、2026-12-25）。計画書 research/recount_n.md。

いままでの道具は1つも読み込まない。
使い方
  python3 -I -W ignore project/tools/recount_noon.py <日足の npz の置き場> <1時間足の npz の置き場> <recount_day.py の置き場> <元の一覧（10銘柄）> <元の一覧（5銘柄）> <書き出し先の npz>
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

DAILY, HOURLY, RD, LIST10, LIST5, OUT = sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__))
POT = 1.25 * 168_750                                                     # 昼の株のお金（21万938円）
LIMITS = [(100, 30), (200, 50), (500, 80), (700, 100), (1000, 150), (1500, 300), (2000, 400), (3000, 500), (5000, 700), (7000, 1000), (10000, 1500), (15000, 3000), (20000, 4000)]
START, END = "2025-01-01", "2026-12-01"


def limit(price):
    """1日の値幅の上限（東証の表）"""
    return next(w for top, w in LIMITS if price < top)


class Stock:
    """1銘柄の、日ごとの始値・終値・配当と、12時台の値段"""
    def __init__(self, code):
        z = np.load(os.path.join(DAILY, code + ".npz"), allow_pickle=True)
        day = z["t"].astype("datetime64[D]").astype(str)
        o, _, _, c, v = z["v"]
        self.day = [d for d, x in zip(day, v) if x > 0]                  # 売買のあった日だけ
        self.at = {d: k for k, d in enumerate(self.day)}
        k = v > 0
        self.o, self.c = o[k], c[k]
        f = np.ones(len(self.day))                                       # その日の本当の値段に戻す掛け算（あとから入った分割の分）
        for t, r in (z["p"] if z["p"].size else []):
            f[np.array(self.day) < str(np.datetime64(int(t), "D"))] *= r
        self.f = f
        self.div = {str(np.datetime64(int(t), "D")): float(y) for t, y in (z["d"] if z["d"].size else [])}
        self.noon, self.shares, self.later = {}, {}, {}
        p = os.path.join(HOURLY, code + ".npz")
        if os.path.exists(p):
            h = np.load(p)
            for t, x, w in zip(h["t"].tolist(), h["o"].tolist(), h["v"].tolist()):
                d, s = str(np.datetime64(int(t // 86400), "D")), t % 86400
                if x > 0 and 43200 <= s < 46800 and d not in self.noon:
                    self.noon[d], self.shares[d] = x, w
                if x > 0 and s >= 43200 and d not in self.later:
                    self.later[d] = x


stocks = {}


def stock(code):
    if code not in stocks:
        stocks[code] = Stock(code)
    return stocks[code]


def trade(day, code, before, n, way="決まり"):
    """1回の売買。(円, 成績, 買った円) を返す。買えなければ None"""
    s = stock(code)
    k = s.at.get(day)
    if k is None:
        return None
    buy = s.noon.get(day) if way != "後場の最初" else s.later.get(day)
    if buy is None or (way == "株数のある足だけ" and s.shares[day] <= 0) or abs(buy / s.o[k] - 1) > .3:
        return None
    sell, f = s.c[k], s.f[k]
    if k + 1 < len(s.day) and round(sell * f, 1) <= before - limit(before) + .6:      # 引けがストップ安なら、売れるのは次の寄り
        sell = s.o[k + 1] + s.div.get(s.day[k + 1], 0)
    r = sell / buy - 1
    y = min(np.floor(POT / n / before), 99) * buy * f
    return y * r, r, y


def original(path):
    with open(path, encoding="utf-8") as fh:
        for q in csv.DictReader(fh):
            if START <= q["売買の日"] < END:
                yield q["売買の日"], q["銘柄"], q["選んだ日"]


def rebuilt(n):
    """recount_day.py が作り直した点数で、日ごとの上位 n 銘柄"""
    z = np.load(os.path.join(RD, "rd_tab.npz"))
    date, code, i, s, j, kind = (z[k] for k in ("date", "code", "i", "s", "j", "kind"))
    order = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    for year in (2025, 2026):
        q = np.load(os.path.join(RD, f"rd_{year}.npz"))
        e, a, b = q["e"], q["lin"], q["tree"]
        cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
        for x, y in zip(cut[:-1], cut[1:]):
            k = np.flatnonzero(kind[e[x:y]] == 0)
            for r in e[x:y][k[np.argsort(-(order(a[x:y][k]) + order(b[x:y][k])), kind="stable")[:n]]]:
                if START <= date[s[r]] < END:
                    yield str(date[s[r]]), str(code[j[r]]), str(date[i[r]])


def month(rows, n, way="決まり"):
    """月ごとの円と、1回ごとの記録"""
    yen, book, miss = defaultdict(float), {}, 0
    for day, code, picked in rows:
        s = stock(code)
        p = s.at.get(picked)
        if p is None:                                                    # 選んだ日に売買がなければ、その前の最後の終値
            p = max((k for d, k in s.at.items() if d <= picked), default=None)
        before = s.c[p] * s.f[p]
        g = trade(day, code, before, n, way)
        yen[day[:7]] += g[0] if g else 0.0
        miss += g is None
        if g:
            book[day, code] = g
    m = [f"{y}-{k:02d}" for y in (2025, 2026) for k in range(1, 13)][:23]
    return np.array([yen[x] for x in m]), book, miss


def strength(v):
    return v.mean() / v.std(ddof=1) * 12 ** .5


out, rows = {}, []
for n, path in ((10, LIST10), (5, LIST5)):
    a, b = list(original(path)), list(rebuilt(n))
    same = len({x[:2] for x in a} & {x[:2] for x in b}) / len(a)
    for name, pick in (("同じ一覧", a), ("作り直した一覧", b)):
        for way in ("決まり", "株数のある足だけ", "後場の最初"):
            m, book, miss = month(pick, n, way)
            r = np.array([g[1] for g in book.values()])
            rows.append([n, name, way, len(pick), miss, 100 * same, 100 * r.mean(), m[:12].sum(), m[12:].sum(), strength(m), strength(m[:12]), strength(m[12:])])
            if way == "決まり":
                out[f"{name}{n}"] = m
                out[f"取引{name}{n}"] = np.array([(d, c, g[1], g[0]) for (d, c), g in book.items()], dtype=object)
head = ["銘柄の数", "一覧", "数え方", "取引", "買えない", "同じ銘柄の割合", "一回の平均", "二五年の円", "二六年の円", "安定度", "二五年の安定度", "二六年の安定度"]
os.makedirs(os.path.join(HERE, "..", "research", "recount_n"), exist_ok=True)
with open(os.path.join(HERE, "..", "research", "recount_n", "noon.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(head)
    for q in rows:
        w.writerow([x if isinstance(x, (str, int)) else round(float(x), 4) for x in q])
        print("　".join(f"{h}={x if isinstance(x, (str, int)) else round(float(x), 3)}" for h, x in zip(head, q)))
np.savez(OUT, **out)
