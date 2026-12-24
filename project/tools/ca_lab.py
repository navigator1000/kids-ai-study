#!/usr/bin/env python3
"""株価指数の暦の癖（第33部、2026-12-24）。計画書 research/calendar_index.md。

使い方：python3 -I -W ignore project/tools/ca_lab.py <日足の置き場（GSPC_all.json・NDX.json）> check|run|clock [<指数の時間足>]
"""
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "calendar_index")
COST, SWAP, SETS = 0.0002, 0.079 / 365, 2000
KNOWN = {"1. 祝日の前": 1991, "2. クリスマスから年始": 1973, "3. 火曜の戻り": 1991, "4. 満期の週": 2014}
r4 = lambda x, n=3: round(float(x) + 0.0, n)                             # noqa: E731


def load(n):
    j = json.load(open(os.path.join(sys.argv[1], n + ".json")))["chart"]["result"][0]
    ix = pd.to_datetime([pd.Timestamp(0) + pd.Timedelta(seconds=x) for x in j["timestamp"]]).normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=ix, dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")]
    return s[s.index < "2026-12-01"] if len(sys.argv) < 5 or sys.argv[2] != "clock" else s


def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    q = h + m - 7 * n + 114
    return dt.date(y, q // 31, q % 31 + 1)


def nth(y, m, wd, n):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(wd - d.weekday()) % 7 + 7 * (n - 1))
    return d


def closed(y):
    """決まった休み。土曜なら金曜、日曜なら月曜（元日が土曜の年は休みなし）"""
    def ob(d):
        return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d
    L = [easter(y) - dt.timedelta(days=2), ob(dt.date(y, 7, 4)), nth(y, 9, 0, 1), nth(y, 11, 3, 4), ob(dt.date(y, 12, 25))]
    if dt.date(y, 1, 1).weekday() != 5:
        L.append(ob(dt.date(y, 1, 1)))
    if y >= 1998:
        L.append(nth(y, 1, 0, 3))
    if y >= 1971:
        last = dt.date(y, 5, 31)
        L += [nth(y, 2, 0, 3), last - dt.timedelta(days=last.weekday())]
    if y >= 2022:
        L.append(ob(dt.date(y, 6, 19)))
    return sorted(L)


def pairs(c):
    """形ごとの（買う日の番号, 売る日の番号）"""
    ix, n = c.index, len(c)
    pos = lambda d: int(ix.searchsorted(pd.Timestamp(d)))                # noqa: E731  d 以後の最初の営業日
    P = {k: [] for k in KNOWN}
    for y in range(max(ix[0].year + 1, 1971), 2027):
        for h in closed(y):
            i = pos(h)
            if 2 <= i <= n - 1 and (i == n or ix[i] != pd.Timestamp(h)):
                P["1. 祝日の前"].append((i - 2, i - 1))
    for y in range(ix[0].year, 2026):
        e = pos(dt.date(y + 1, 1, 1))
        if e >= 6 and e + 1 < n and ix[e - 1].month == 12:
            P["2. クリスマスから年始"].append((e - 6, e + 1))
    wd = ix.dayofweek.to_numpy()
    v = c.to_numpy()
    for i in range(1, n - 1):
        if wd[i] == 0 and wd[i - 1] == 4 and (ix[i] - ix[i - 1]).days == 3 and v[i] < v[i - 1] and wd[i + 1] == 1 and (ix[i + 1] - ix[i]).days == 1:
            P["3. 火曜の戻り"].append((i, i + 1))
    for y in range(ix[0].year, 2027):
        for m in range(1, 13):
            f = nth(y, m, 4, 3)
            a, b = pos(f - dt.timedelta(days=6)) - 1, pos(f + dt.timedelta(days=1)) - 1      # 前の金曜まで／第3金曜まで（休みなら前の日）
            if a >= 0 and pd.Timestamp(f) <= ix[-1] and b > a and (ix[b] - pd.Timestamp(f)).days > -3:
                P["4. 満期の週"].append((a, b))
    return {k: np.array(sorted(x)) for k, x in P.items()}


def net(c, p):
    v = c.to_numpy()
    nights = np.array([(c.index[b] - c.index[a]).days for a, b in p])
    return v[p[:, 1]] / v[p[:, 0]] - 1 - COST - SWAP * nights


def tval(x):
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5) if len(x) > 2 else 0.0


def check():
    c = load("GSPC_all")
    print("S&P500", len(c), c.index[0].date(), c.index[-1].date(), "　土日", int((c.index.dayofweek > 4).sum()))
    # 決まった休みと、本当に値段のない平日が合うか
    for a, b in ((1971, 1997), (1998, 2021), (2022, 2026)):
        H = {pd.Timestamp(h) for y in range(a, b + 1) for h in closed(y) if pd.Timestamp(h) <= c.index[-1]}
        W = set(pd.date_range(f"{a}-01-01", min(pd.Timestamp(f"{b}-12-31"), c.index[-1]), freq="B")) - set(c.index)
        print(f"{a}〜{b}年：決まった休み {len(H)}、値段のない平日 {len(W)}、休みなのに値段がある {[str(x.date()) for x in sorted(H - W)]}、決まりにない休み {[str(x.date()) for x in sorted(W - H)]}")
        assert len(H - W) == 0 and len(W - H) < 14
    P = pairs(c)
    for k, p in P.items():
        q = p[-1]
        print(k, len(p), "回、最後の回", c.index[q[0]].date(), "→", c.index[q[1]].date(), "　持つ晩の数", sorted(set((c.index[b] - c.index[a]).days for a, b in p)))
    p = P["2. クリスマスから年始"]
    assert all(b - a == 7 for a, b in p) and all(c.index[b].month == 1 for a, b in p)


def run():
    os.makedirs(OUT, exist_ok=True)
    c, d = load("GSPC_all"), load("NDX")
    P, Q = pairs(c), pairs(d)
    rng, rows, era = np.random.default_rng(33), [], []
    yr = c.index.year.to_numpy()
    for k, p in P.items():
        g, y = net(c, p), yr[p[:, 0]]
        y0 = KNOWN[k]
        a, b = g[(y >= y0) & (y <= 2018)], g[y >= 2019]
        w = p[y >= y0]
        hold = w[:, 1] - w[:, 0]
        first = {q: np.flatnonzero(yr == q) for q in np.unique(yr[w[:, 0]])}
        F = []
        for _ in range(SETS):
            i = np.array([first[q][rng.integers(len(first[q]))] for q in yr[w[:, 0]]])
            i = np.minimum(i, len(c) - 1 - hold)
            F.append(net(c, np.c_[i, i + hold]).mean())
        p95, me = float(np.quantile(F, .95)), g[y >= y0].mean()
        q = Q[k]
        h, z = net(d, q), d.index.year.to_numpy()[q[:, 0]]
        e = h[(z >= max(y0, 1990)) & (z <= 2018)]
        l = [a.mean() > 0 and tval(a) >= 2, b.mean() > 0, me > p95, e.mean() > 0 and tval(e) >= 1.5]
        rows.append(dict(形=k, 知られた後から2018年=f"{len(a)}回 {100 * a.mean():+.3f}%（t {tval(a):.2f}）", 二〇一九年から=f"{len(b)}回 {100 * b.mean():+.3f}%（t {tval(b):.2f}）", 全部の平均=r4(100 * me), でたらめの95点=r4(100 * p95), でたらめの真ん中=r4(100 * np.median(F)),
                         ナスダック100=f"{len(e)}回 {100 * e.mean():+.3f}%（t {tval(e):.2f}）", 線="".join("○" if x else "×" for x in l), 答え="△（足す相手）" if all(l) else "×"))
        for s, t in ((1928, 1949), (1950, 1969), (1970, 1989), (1990, 2009), (2010, 2018), (2019, 2026)):
            x = g[(y >= s) & (y <= t)]
            if len(x) > 2:
                era.append(dict(形=k, 年=f"{s}〜{t}", 回数=len(x), 一回パーセント=r4(100 * x.mean()), t値=r4(tval(x), 2), 勝率=r4(100 * (x > 0).mean(), 1), 一番の負け=r4(100 * x.min(), 2)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(era).to_csv(os.path.join(OUT, "eras.csv"), index=False)
    print(T.T.to_string(header=False))
    print(pd.DataFrame(era).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
