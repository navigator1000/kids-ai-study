#!/usr/bin/env python3
"""4つ一緒を、ほかの道具を1つも読み込まずに、生の値段から数え直す（第104部、2026-12-24）。計画書 research/recount4.md。

使い方：python3 -I -W ignore project/tools/recount4.py <BTC の15分足.csv> <ETH の15分足.csv> <ドル円の1分足の場所> <S&P500 の日足.json> <S&P500 の1時間足の場所> <ユーロドルの1時間足の場所> <作る場所> [<今までの道具の月の成績.npz>]

値段の形：15分足は t,open,high,low,close（世界標準時）。bi5 は Dukascopy の足（時刻・始値・終値・安値・高値・出来高、4バイトずつ）を LZMA で縮めたもの。日足は Yahoo の chart の JSON。
"""
import datetime as dt
import glob
import json
import lzma
import os
import struct
import sys
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

F_BTC, F_ETH, D_JPY, F_SPD, D_SPH, D_EUR, OUT = sys.argv[1:8]
OLD = sys.argv[8] if len(sys.argv) > 8 else None
NY, LDN, UTC, JST = (ZoneInfo(z) for z in ("America/New_York", "Europe/London", "UTC", "Asia/Tokyo"))
CAPITAL, YEN = 975_000, 161.53
MONTHS = [(y, m) for y in range(2017, 2027) for m in range(1, 13)][:-1]  # 2017年1月〜2026年11月
MI = {k: i for i, k in enumerate(MONTHS)}
LIST = []


def candles(path):
    """[(その月（日）の始まりからの秒, 始値, 高値, 安値, 終値)]。出来高0の足は捨てる"""
    raw = lzma.decompress(open(path, "rb").read())
    out = []
    for t, o, c, lo, h, v in struct.iter_unpack(">IIIIIf", raw):
        if v > 0:
            out.append((t, o, h, lo, c))
    return out


def sd(v):
    v = np.asarray(v, float)
    return float(np.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - 1)))


def stability(v):
    return float(np.mean(v) / sd(v) * 12 ** .5)


# ------------------------------------------------------------------ a：オススメの形
COST = {"BTC": .000535, "ETH": .001714}
SWAP = {"BTC": .2549 / 365, "ETH": .3549 / 365}


def quarter_hours(path):
    d = pd.read_csv(path)
    d["t"] = pd.to_datetime(d["t"])
    px = {t: (o, h, lo, c) for t, o, h, lo, c in d.itertuples(index=False)}
    t, last, out = pd.Timestamp("2017-08-18"), None, []
    end, step = pd.Timestamp("2026-11-30 23:45"), pd.Timedelta(minutes=15)
    while t <= end:
        q = px.get(t)
        if q is None:                                                    # 抜けた足は、前の終値のまま動かない
            q = (last, last, last, last)
        out.append(q)
        last = q[3]
        t += step
    return out


def days_of(bars, hour):
    """hour 時（世界標準時）に始まる24時間ずつの表"""
    out, i = [], hour * 4
    while i + 96 <= len(bars):
        b = bars[i:i + 96]
        out.append(dict(at=pd.Timestamp("2017-08-18") + pd.Timedelta(minutes=15 * i), o=b[0][0], h=max(q[1] for q in b), l=min(q[2] for q in b), c=b[-1][3], bars=b))
        i += 96
    tr, rel = [], []
    for k, d in enumerate(out):
        d["atr"] = sum(tr[-14:]) / 14 if len(tr) >= 14 else None
        d["range"] = out[k - 1]["h"] - out[k - 1]["l"] if k else None
        d["ma"] = {n: sum(q["c"] for q in out[k - n:k]) / n if k >= n else None for n in (3, 5, 10, 20, 50)}
        rel.append(d["atr"] / d["o"] if d["atr"] else None)
        w = [x for x in rel[-365:] if x is not None]
        d["calm"] = None if len(w) < 120 or rel[-1] is None else rel[-1] <= float(np.median(w))
        p = out[k - 1]["c"] if k else None
        tr.append(max(d["h"], p) - min(d["l"], p) if k else d["h"] - d["l"])
    return out


def line_of(d, k, n, side, mood):
    """その日に置く逆指値の値段。置かない日は None"""
    if d["atr"] is None or d["range"] is None or d["calm"] is None or d["range"] <= 0:
        return None
    if n and (d["ma"][n] is None or side * (d["o"] - d["ma"][n]) <= 1e-9 * d["o"]):
        return None
    if mood == "静か" and not d["calm"] or mood == "荒い" and d["calm"]:
        return None
    return d["o"] + side * k * d["range"]


def month_index(t):
    return MI.get((t.year, t.month))


def breakout():
    days = {(a, h): days_of(b, h) for a, b in (("BTC", quarter_hours(F_BTC)), ("ETH", quarter_hours(F_ETH))) for h in (0, 12)}
    forms = [(k, n, s, m) for k in (.3, .4, .5, .6, .7, .8, 1.0, 1.2) for n in (0, 3, 5, 10, 20, 50) for s in (1, -1) for m in ("なし", "静か", "荒い")]
    pnl, past, count = np.zeros(len(MONTHS)), {y: np.zeros(24) for y in range(2019, 2027)}, 0
    for h in (0, 12):
        score = np.zeros((len(forms), len(MONTHS)))
        for j, f in enumerate(forms):
            for a in ("BTC", "ETH"):
                for d in days[a, h]:
                    g = line_of(d, *f)
                    if g is None or not (d["h"] >= g if f[2] > 0 else d["l"] <= g):
                        continue
                    r = (f[2] * (d["c"] - g) - COST[a] * g - (SWAP[a] * g if f[2] > 0 else 0)) / d["atr"]
                    score[j, month_index(d["at"])] += .25 * r
        for y in range(2019, 2027):
            b = MI[y, 1]
            x = score[:, MI[2017, 12]:b]
            best, top = None, -1e9
            for j in range(len(forms)):
                v = x[j]
                if (v != 0).mean() >= .6 and v.mean() > 0 and v.mean() / v.std() > top:
                    best, top = j, v.mean() / v.std()
            k = min(24, b - MI[2017, 12])
            past[y][-k:] += score[best, b - k:b]
            for a in ("BTC", "ETH"):
                for d in days[a, h]:
                    if d["at"].year != y:
                        continue
                    f = forms[best]
                    g = line_of(d, *f)
                    if g is None:
                        continue
                    i = next((i for i, q in enumerate(d["bars"]) if (q[1] >= g if f[2] > 0 else q[2] <= g)), None)
                    if i is None:
                        continue
                    t = d["at"] + pd.Timedelta(minutes=15 * i)
                    ny = d["at"].tz_localize("UTC").tz_convert(NY)
                    close = ny.normalize() + pd.Timedelta(hours=17)
                    close = close if close >= ny else (ny + pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=17)
                    night = f[2] > 0 and t.tz_localize("UTC") <= close
                    r = (f[2] * (d["c"] - g) - COST[a] * g - (SWAP[a] * g if night else 0)) / d["atr"]
                    pnl[month_index(d["at"])] += .25 * r
                    count += 1
                    LIST.append(("オススメの形 " + a, t + pd.Timedelta(hours=9), d["at"] + pd.Timedelta(hours=33), "買い" if f[2] > 0 else "売り", g, d["c"], r * CAPITAL * .01 * .5, f"k={f[0]} 平均={f[1]} 日={f[3]}"))
    weight = {y: sd(v[-min(24, MI[y, 1] - MI[2017, 12]):]) for y, v in past.items()}
    return pnl, weight, count


# ------------------------------------------------------------------ b：仲値の後の売り
def after_fix():
    jp = holidays.Japan(years=range(2016, 2028))
    work = lambda d: d.weekday() < 5 and d not in jp and (d.month, d.day) not in ((12, 31), (1, 1), (1, 2), (1, 3))      # noqa: E731
    days = set()
    for y in range(2017, 2027):
        for m in range(1, 13):
            for k in (5, 10, 15, 20, 25, 30):
                if m == 2 and k == 30:
                    continue
                d = dt.date(y, m, k)
                while not work(d):
                    d -= dt.timedelta(days=1)
                days.add(d)
    pnl, count = np.zeros(len(MONTHS)), 0
    for d in sorted(days):
        f = os.path.join(D_JPY, f"USDJPY_{d}.bi5")
        if not dt.date(2017, 1, 1) <= d <= dt.date(2026, 11, 30):
            continue
        c = candles(f)
        at = lambda s: next((o for t, o, h, lo, cl in c if t == s), None) or [cl for t, o, h, lo, cl in c if t < s][-1]      # noqa: E731
        a, b = at(54 * 60) / 1000, at(80 * 60) / 1000                    # 世界標準時0:54＝9:54、1:20＝10:20
        top = max([h for t, o, h, lo, cl in c if 54 * 60 <= t < 80 * 60] or [0]) / 1000
        stop = 100 * (top - a) >= 30 - 1e-9
        p = (-32.0 if stop else 100 * (a - b)) - .6
        if (d.year, d.month) in MI:
            pnl[MI[d.year, d.month]] += p * 100                          # 0.1ロット（1万通貨）の円
        count += d.year >= 2019
        LIST.append(("仲値の後の売り", pd.Timestamp(d) + pd.Timedelta(hours=9, minutes=54), pd.Timestamp(d) + pd.Timedelta(hours=10, minutes=20), "売り", a, a + .32 if stop else b, p * 300, "損切り" if stop else ""))
    return pnl, count


# ------------------------------------------------------------------ c：S&P500 の押し目買い
def dip():
    j = json.load(open(F_SPD))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    tz, D, seen = ZoneInfo(j["meta"]["exchangeTimezoneName"]), [], {}
    for t, h, lo, c in zip(j["timestamp"], q["high"], q["low"], q["close"]):
        if c and c > 0:
            seen[dt.datetime.fromtimestamp(t, tz).date()] = (h, lo, c)
    D = [(d, *v) for d, v in sorted(seen.items()) if d <= dt.date(2026, 11, 30)]
    px = {}
    for f in sorted(glob.glob(os.path.join(D_SPH, "USA500IDXUSD_*.bi5"))):
        t0 = dt.datetime.strptime(f[-11:-4], "%Y-%m")
        for t, o, h, lo, c in candles(f):
            u = t0 + dt.timedelta(seconds=t)
            if u.hour == 0 and u.weekday() < 5:
                px[u] = o / 1000                                         # 日本時間の朝9時の値段
    T = sorted(px)
    nxt = lambda d: next((i for i, t in enumerate(T) if t >= dt.datetime(d.year, d.month, d.day) + dt.timedelta(days=1)), None)      # noqa: E731
    up = dn = None
    pnl, count, hold, tr = np.zeros(len(MONTHS)), 0, None, []
    for i, (d, h, lo, c) in enumerate(D):
        if i == 0:
            continue
        p = D[i - 1][3]
        u, w = max(c - p, 0), max(p - c, 0)
        up, dn = (u, w) if up is None else (.5 * up + .5 * u, .5 * dn + .5 * w)
        tr.append(max(h, p) - min(lo, p))
        rsi = 100 * up / (up + dn) if up + dn > 0 else None
        if hold is not None and c > sum(x[3] for x in D[i - 4:i + 1]) / 5:
            a, b = nxt(D[hold][0]), nxt(d)
            if a is not None and b is not None and b > a and pd.Timestamp(D[hold][0]) >= pd.Timestamp(T[0]):
                w14 = D[hold][3] / (sum(tr[hold - 14:hold]) / 14)
                tot = 0.0
                for k in range(a + 1, b + 1):
                    g = (px[T[k]] - px[T[k - 1]]) / px[T[a]] - .079 * (T[k] - T[k - 1]).total_seconds() / 86400 / 365 - (.0002 if k == a + 1 else 0)
                    tot += g
                    if (T[k].year, T[k].month) in MI:
                        pnl[MI[T[k].year, T[k].month]] += .5 * w14 * g
                count += T[a].year >= 2019
                LIST.append(("S&P500 の押し目買い", pd.Timestamp(T[a]) + pd.Timedelta(hours=9), pd.Timestamp(T[b]) + pd.Timedelta(hours=9), "買い", px[T[a]], px[T[b]], tot * 3 * 118_901, f"合図 {D[hold][0]}"))
            hold = None
        if hold is None and rsi is not None and rsi < 10 and i >= 199:
            hold = i
    return pnl, count


# ------------------------------------------------------------------ e：ユーロドルの2時間の売り
def euro():
    px, day = {}, {}
    for f in sorted(glob.glob(os.path.join(D_EUR, "EURUSD_*.bi5"))):
        t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=UTC).timestamp())
        for t, o, h, lo, c in candles(f):
            t += t0
            px[t] = o / 1e5
            n = (dt.datetime.fromtimestamp(t, NY).replace(tzinfo=None) + dt.timedelta(hours=7)).date()      # ニューヨーク17時に始まる1日
            q = day.setdefault(n, [0, 0.0, 1e9, 0.0])
            q[0], q[1], q[2], q[3] = q[0] + 1, max(q[1], h / 1e5), min(q[2], lo / 1e5), c / 1e5
    D = [(d, *q[1:]) for d, q in sorted(day.items()) if q[0] >= 12 and d.weekday() < 5 and d <= dt.date(2026, 12, 1)]
    atr, tr = {}, []
    for i, (d, h, lo, c) in enumerate(D):
        if len(tr) >= 14:
            atr[d] = sum(tr[-14:]) / 14
        if i:
            tr.append(max(h, D[i - 1][3]) - min(lo, D[i - 1][3]))
    pnl, count, d = np.zeros(len(MONTHS)), 0, dt.date(2016, 12, 1)
    while d <= dt.date(2026, 11, 30):
        a, b = (px.get(int(dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).timestamp())) for h in (11, 13))
        if d.weekday() < 5 and a and b and d in atr:
            pips = 1e4 * (a - b) - .7
            if (d.year, d.month) in MI:
                pnl[MI[d.year, d.month]] += .5 * pips / 1e4 / atr[d]
                count += d.year >= 2019
                s = dt.datetime(d.year, d.month, d.day, 11, tzinfo=LDN).astimezone(JST).replace(tzinfo=None)
                LIST.append(("ユーロドルの2時間の売り", pd.Timestamp(s), pd.Timestamp(s) + pd.Timedelta(hours=2), "売り", a, b, pips * YEN, ""))
        d += dt.timedelta(days=1)
    return pnl, count


def main():
    os.makedirs(OUT, exist_ok=True)
    a, wa, na = breakout()
    b, nb = after_fix()
    c, nc = dip()
    e, ne = euro()
    X, y0 = dict(a=a, b=b, c=c, e=e), MI[2019, 1]
    W = {k: {y: sd(v[max(0, MI[y, 1] - 24):MI[y, 1]]) for y in range(2019, 2027)} for k, v in X.items()}
    W["a"] = wa
    both = np.array([sum(X[k][i] / W[k][MONTHS[i][0]] for k in X) for i in range(y0, len(MONTHS))])
    w0 = MI[2023, 6] - y0
    R = [("取引の回数（2019年から）", *(n for n in (na, nb, nc, ne)), na + nb + nc + ne)]
    R.append(("1位と同じ窓", *(round(stability(X[k][y0 + w0:]), 4) for k in X), round(stability(both[w0:]), 4)))
    R.append(("2019年から", *(round(stability(X[k][y0:]), 4) for k in X), round(stability(both), 4)))
    T = pd.DataFrame(R, columns=["見るもの", "オススメの形", "仲値の後", "S&P500", "ユーロドル", "4つ一緒"])
    print(T.to_string(index=False))
    L = pd.DataFrame(LIST, columns=["形", "入る_日本時間", "出る_日本時間", "売買", "入った値", "出た値", "損益の円", "メモ"]).sort_values("入る_日本時間")
    L = L[L.入る_日本時間 >= "2019-01-01"]
    L["損益の円"] = L.損益の円.round(0).astype(int)
    L[["入った値", "出た値"]] = L[["入った値", "出た値"]].round(5)
    L.to_csv(os.path.join(OUT, "trades.csv"), index=False)
    g = L.assign(年=L.入る_日本時間.dt.year, 形=L.形.str.split(" ").str[0]).pivot_table(index="形", columns="年", values="損益の円", aggfunc="sum", margins=True, margins_name="合計")
    g.to_csv(os.path.join(OUT, "yen_by_year.csv"))
    print("97.5万円（1R＝1%・ドル円3万通貨・S&P500 0.3ロット・ユーロドル1万通貨）の円\n", g.to_string())
    pd.DataFrame({"月": [f"{y}-{m:02d}" for y, m in MONTHS], **{k: v for k, v in X.items()}}).round(6).to_csv(os.path.join(OUT, "months.csv"), index=False)
    if OLD:
        Z, rows = np.load(OLD), []
        for k, n in zip(X, (na, nb, nc, ne)):
            d = np.abs(X[k][y0:] - Z[k][y0:])
            rows.append((k, int(Z["n_" + k]), n, float(d.max() / sd(Z[k][y0:])) * 100, float(np.abs(np.array(list(W[k].values())) / Z["w_" + k] - 1).max()) * 100))
        Q = pd.DataFrame(rows, columns=["形", "今までの回数", "数え直しの回数", "いちばん違う月（ぶれの%）", "重さの違い（%）"])
        print(Q.round(4).to_string(index=False), "\n4つ一緒：今まで", np.round([stability(Z["mix"][w0:]), stability(Z["mix"])], 4), "　数え直し", np.round([stability(both[w0:]), stability(both)], 4))
        Q.to_csv(os.path.join(OUT, "compare.csv"), index=False)


if __name__ == "__main__":
    main()
