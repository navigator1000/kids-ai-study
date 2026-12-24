#!/usr/bin/env python3
"""CME のビットコイン先物の清算日の前に売り、後に買う（第78部、2026-12-24）。計画書 research/cme_clock.md。

使い方：python3 -I -W ignore project/tools/cm_lab.py <BTC・ETH の15分足> <12銘柄の1時間足> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D15, D1, CMD = sys.argv[1:4]
OUT = os.path.join(HERE, "..", "research", "cme_clock")
COST, SWAP = dict(BTC=.000535, ETH=.001714), dict(BTC=.25, ETH=.35)
TEN = ["XRP", "BNB", "DOGE", "ADA", "LTC", "LINK", "DOT", "AVAX", "TRX", "BCH"]
NM = 95
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def stab(v):
    s = np.std(v, ddof=1)
    return float(np.mean(v) / s * 12 ** .5) if s > 0 else 0.0


def tdif(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((a.mean() - b.mean()) / (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** .5)


def coin(a):
    """1時間ごとの始値と、前の日までの日足 ATR（14日、値段に対する割合）"""
    if a in COST:
        d = pd.read_csv(os.path.join(D15, a + "_15m.csv"), parse_dates=["t"]).set_index("t")
        h = d.resample("h").agg(dict(open="first", high="max", low="min", close="last"))
    else:
        x = np.load(os.path.join(D1, a + ".npy"))
        h = pd.DataFrame(x[:, 1:5], index=pd.to_datetime(x[:, 0], unit="s"), columns=["open", "high", "low", "close"]).asfreq("h")
    c = h.close.ffill()
    h["open"] = h.open.fillna(c.shift())
    D = h.resample("D").agg(dict(high="max", low="min", close="last"))
    p = D.close.ffill().shift()
    tr = np.maximum(D.high, p) - np.minimum(D.low, p)
    atr = (tr.rolling(14).mean() / D.close.ffill()).shift(1)
    return h.open, atr


def easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    q = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * q) // 451
    n = h + q - 7 * m + 114
    return pd.Timestamp(y, n // 31, n % 31 + 1)


def utc16(d):
    return pd.Timestamp(d.year, d.month, d.day, 16, tz="Europe/London").tz_convert("UTC").tz_localize(None)


def fridays():
    """清算の時刻（UTC）と、同じ月のほかの金曜の同じ時刻"""
    last, rest = [], []
    for p in pd.period_range("2018-01", "2026-11", freq="M"):
        f = pd.date_range(p.start_time, p.end_time.normalize(), freq="W-FRI")
        x = f[-1]
        if x == easter(x.year) - pd.Timedelta(days=2) or (x.month, x.day) in ((12, 25), (1, 1)):
            x = x - pd.Timedelta(days=1)
        last.append(utc16(x))
        rest += [utc16(d) for d in f[:-1]]
    return pd.DatetimeIndex(last), pd.DatetimeIndex(rest)


def move(o, T, a, b):
    """T の a 時間後の始値から、b 時間後の始値までの動き"""
    return o.reindex(T + pd.Timedelta(hours=b)).to_numpy() / o.reindex(T + pd.Timedelta(hours=a)).to_numpy() - 1


FORM = {"1. 清算の前に売る": (-1, lambda h: (-h, 0)), "2. 清算の後に買う": (1, lambda h: (0, h))}


def month(C, T, side, a, b, mult=1.0):
    v = np.zeros(NM)
    m = np.asarray((T.year - 2019) * 12 + T.month - 1)
    for s in COST:
        o, atr = C[s]
        g = side * move(o, T, a, b) - mult * COST[s] - (SWAP[s] * (b - a) / 8760 if side > 0 else 0)
        R = g / atr.reindex((T + pd.Timedelta(hours=a)).normalize()).to_numpy()
        k = (m >= 0) & (m < NM) & np.isfinite(R)
        v += np.bincount(m[k], .5 * R[k], NM) / 2
    return v


def check():
    L, W = fridays()
    print("清算の日", len(L), "回、ほかの金曜", len(W), "回")
    know = {"2018-03": "2018-03-29", "2019-06": "2019-06-28", "2020-12": "2020-12-24", "2021-02": "2021-02-26", "2024-03": "2024-03-28", "2026-11": "2026-11-27"}
    got = {str(t.to_period("M")): str(t.date()) for t in L}
    print("知っている清算日と合うか", {k: got[k] == v for k, v in know.items()})
    assert all(got[k] == v for k, v in know.items())
    # 部品を使わない数え直し：15分足の表から直接
    d = pd.read_csv(os.path.join(D15, "BTC_15m.csv"), parse_dates=["t"]).set_index("t").open
    o, _ = coin("BTC")
    bad = n = 0
    for t in L[::5]:
        x = pd.Timestamp(t, tz="UTC").tz_convert("Europe/London")
        assert x.hour == 16
        for h in (3, 24, 48):
            a, b = d.get(t - pd.Timedelta(hours=h)), d.get(t)
            if a is None or b is None:
                continue
            n += 1
            bad += abs(b / a - 1 - move(o, pd.DatetimeIndex([t]), -h, 0)[0]) > 1e-12
    print("清算の前の動きの数え直し", n, "回、違い", bad)
    assert bad == 0 and n > 50
    for s in COST:
        o, atr = coin(s)
        print(s, "始値の空き", int(o["2018":].isna().sum()), "　ATR の真ん中", r4(100 * atr["2018":].median(), 2), "%")


def run():
    os.makedirs(OUT, exist_ok=True)
    L, W = fridays()
    C = {s: coin(s) for s in list(COST) + TEN}
    R, H = [], []
    for nm, (sd, f) in FORM.items():
        a, b = f(24)
        v, v2 = month(C, L, sd, a, b), month(C, L, sd, a, b, 2)
        s = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        q = lambda T, S, a, b: np.nanmean([100 * sd * move(C[x][0], T, a, b) for x in S], axis=0)    # noqa: E731
        g, g0 = q(L, COST, a, b), q(W, COST, a, b)
        T1, T0 = L[L >= "2018-07-01"], W[W >= "2018-07-01"]
        k, k0 = q(T1, TEN, a, b), q(T0, TEN, a, b)
        near = []
        for h in (3, 6, 12, 24, 48):
            a2, b2 = f(h)
            x, y = q(L, COST, a2, b2), q(W, COST, a2, b2)
            near.append(stab(month(C, L, sd, a2, b2)))
            H.append(dict(形=nm, 時間=h, 清算の日=r4(np.nanmean(x), 3), ほかの金曜=r4(np.nanmean(y), 3), 差のt=r4(tdif(x[np.isfinite(x)], y[np.isfinite(y)])), 二〇年まで=r4(np.nanmean(x[L.year <= 2020]), 3), 二一年から=r4(np.nanmean(x[L.year >= 2021]), 3), 勝率=r4(100 * np.mean(x > 0), 0), 安定度=r4(near[-1])))
        star = s[0] >= 1 and min(s[1:]) >= .5
        tri = s[0] >= .5 and s[3] >= 0
        t1, t2 = tdif(g[np.isfinite(g)], g0[np.isfinite(g0)]), tdif(k[np.isfinite(k)], k0[np.isfinite(k0)])
        ln = ["★" if star else "△" if tri else "×", "○" if t1 >= 2 else "×", "○" if np.median(near) >= .5 else "×", "○" if t2 >= 2 else "×"]
        R.append(dict(形=nm, 線="".join(ln), 安定度=r4(s[0]), 二一から二三=r4(s[1]), 二四から二六=r4(s[2]), 費用2倍=r4(s[3]), 清算の日の平均=r4(np.nanmean(g), 3), ほかの金曜=r4(np.nanmean(g0), 3), 差のt=r4(t1), 近い形の真ん中=r4(np.median(near)), 十銘柄の清算の日=r4(np.nanmean(k), 3), 十銘柄のほかの金曜=r4(np.nanmean(k0), 3), 十銘柄のt=r4(t2)))
    R, H = pd.DataFrame(R), pd.DataFrame(H)
    R.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    H.to_csv(os.path.join(OUT, "hours.csv"), index=False)
    print(R.T.to_string(header=False), "\n")
    print(H.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
