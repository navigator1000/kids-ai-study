#!/usr/bin/env python3
"""月曜だけ株価指数を買う（第41部、2026-12-24）。計画書 research/monday_index.md。

使い方：python3 -I -W ignore project/tools/md_lab.py <指数の時間足> check|run|old <Yahoo の日足>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import im_lab as M                                                       # noqa: E402
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "monday_index")
COST, SWAP, SETS = 0.0002, 0.079 / 365, 2000
r4, stab, tval, months = Q.r4, Q.stab, Q.tval, Q.months
US = {"SP500": "USA500IDXUSD", "NAS100": "USATECHIDXUSD"}
W8 = {"N225": "日本", "GDAXI": "ドイツ", "FTSE": "イギリス", "FCHI": "フランス", "HSI": "香港", "AXJO": "豪州", "GSPTSE": "カナダ", "KS11": "韓国"}
DOW = "月火水木金"


def yday(n):
    """Yahoo の終値。日付はその国の取引日"""
    j = json.load(open(os.path.join(sys.argv[3], n + ".json")))["chart"]["result"][0]
    off = j["meta"].get("gmtoffset", 0)
    t = pd.to_datetime(np.array(j["timestamp"]) + (off if off > 0 else 0), unit="s").normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s.index < "2026-12-01"]


def byday(s):
    """曜日ごとの1日の値動き。前の取引日から4日より空いた日は外す"""
    r = s.pct_change()
    gap = pd.Series(s.index, s.index).diff().dt.days
    r = r[(gap <= 4) & (s.index.dayofweek < 5)]
    return r


def hourly(sym):
    H = M.hours(sym)
    t, o, h, l, c = (H[k].to_numpy() for k in ("t", "o", "h", "l", "c"))
    ny = (pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None) + pd.Timedelta(hours=7)).dt.normalize()
    g = H.assign(d=ny).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
    g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
    p = g.c.shift()
    return (t, o, c, (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean())


def hold(P, wd=0, hr=0, n=24):
    """曜日 wd の UTC hr 時（日本時間＝＋9時）に買い、n 時間後に売る。金曜は、閉まる前の最後の値段で売る"""
    t, o, c, atr = P
    D = pd.date_range("2016-12-05", "2026-11-30", freq="D")
    D = D[D.dayofweek == wd]
    T = []
    for d in D:
        a = int(d.timestamp()) + hr * 3600
        i = np.searchsorted(t, a)
        if i >= len(t) or t[i] != a:
            continue
        x = np.searchsorted(t, a + n * 3600)
        if x < len(t) and t[x] - (a + n * 3600) <= 3 * 3600:
            e = o[x]
        else:                                                            # 週末や休みで閉じている：その前の最後の値段
            if x == 0 or t[x - 1] < a + 12 * 3600:
                continue
            e = c[x - 1]
        v = atr.iloc[atr.index.searchsorted(d) - 1] if atr.index.searchsorted(d) > 0 else np.nan
        if np.isfinite(v):
            T.append((d, e / o[i] - 1 - SWAP, o[i] / v))
    d, g, u = zip(*T)
    return pd.DatetimeIndex(d), np.array(g), np.array(u)


def month(L, mult=1.0):
    return sum(months(d, (g - mult * COST) * u) for d, g, u in L) / len(L)


def pair(L):
    """同じ日の2つの指数の平均（費用の後）"""
    return pd.concat([pd.Series(g - COST, d) for d, g, u in L], axis=1).mean(axis=1)


def check():
    P = {k: hourly(v) for k, v in US.items()}
    for k in US:
        L = [hold(P[k], w) for w in range(5)]
        print(k, "曜日ごとの回数", {DOW[w]: len(L[w][0]) for w in range(5)})
        t, o, c, _ = P[k]
        # 部品を使わない数え直し：月曜
        px, d, g = dict(zip(t.tolist(), o.tolist())), L[0][0], L[0][1]
        bad = n = 0
        for q, w in zip(d[::9], g[::9]):
            a = (q - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
            if a + 86400 in px:
                n += 1
                bad += abs(px[a + 86400] / px[a] - 1 - SWAP - w) > 1e-12
        print("  数え直し", n, "回、違い", bad)
        assert bad == 0
    a = yday("GSPC_all")
    b = byday(a)
    print("S&P500", a.index[0].date(), a.index[-1].date(), "　曜日の数（1990年から）", {DOW[w]: int((b["1990":].index.dayofweek == w).sum()) for w in range(5)})
    for n in ["NDX"] + list(W8):
        s = yday(n)
        q = byday(s)
        print(n, s.index[0].date(), s.index[-1].date(), "　2017年からの曜日の数", {DOW[w]: int((q["2017":].index.dayofweek == w).sum()) for w in range(5)}, "　土日", int((s.index.dayofweek >= 5).sum()))
    # 時間足の月曜（9時から24時間）と、Yahoo の月曜の値動きの相関
    d, g, u = hold(P["SP500"])
    j = pd.concat([pd.Series(g, d), b], axis=1).dropna()
    print("時間足の月曜と、Yahoo の月曜の相関", r4(j.corr().iloc[0, 1], 3), len(j))


def diff(x, mon):
    A, B = x[mon], x[~mon]
    return A.mean() - B.mean(), (A.mean() - B.mean()) / np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B))


def run():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(41)
    us = pd.concat([byday(yday("GSPC_all")), byday(yday("NDX"))], axis=1).mean(axis=1, skipna=False).dropna()
    o = us["1990":"2016"]
    mo = o.index.dayofweek == 0
    m1 = o[mo] - COST - SWAP
    d2, t2 = diff(o, mo)
    w = pd.concat([byday(yday(n)) for n in W8], axis=1)["2017":]
    w = w[w.notna().sum(axis=1) >= 4].mean(axis=1)
    d3, t3 = diff(w, w.index.dayofweek == 0)
    P = {k: hourly(v) for k, v in US.items()}
    L = [hold(P[k]) for k in US]
    v, v2 = month(L), month(L, 2)
    s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
    # でたらめ：毎週、曜日を1つ選ぶ
    A = {k: [hold(P[k], q) for q in range(5)] for k in US}
    wk = pd.date_range("2018-12-31", "2026-11-30", freq="W-MON")
    B = np.zeros((len(wk), 5, 2, 2))                                     # 週 × 曜日 ×（R・月）× 指数
    for a, k in enumerate(US):
        for q in range(5):
            d, g, u = A[k][q]
            i = wk.get_indexer(d - pd.to_timedelta(q, unit="D"))
            z = i >= 0
            B[i[z], q, 0, a] = ((g - COST) * u)[z]
            B[i[z], q, 1, a] = ((d.year - 2019) * 12 + d.month - 1)[z]
    F = []
    for _ in range(SETS):
        q = rng.integers(0, 5, len(wk))
        x = np.zeros(95)
        for a in (0, 1):
            m = B[np.arange(len(wk)), q, 1, a].astype(int)
            z = (m >= 0) & (m < 95)
            x += np.bincount(m[z], 0.5 * B[np.arange(len(wk)), q, 0, a][z], 95) / 2
        F.append(stab(x))
    p95 = float(np.quantile(F, .95))
    near = []
    for hr in (-1, 0, 1, 3, 6):
        for n in (18, 24, 30):
            for nm, ks in (("両方", list(US)), ("S&P500", ["SP500"]), ("ナスダック100", ["NAS100"])):
                q = [hold(P[k], 0, hr, n) if hr >= 0 else hold(P[k], 6, 23, n) for k in ks]
                near.append(dict(買う=f"月曜{9 + hr}時", 売る=f"{n}時間後", 物=nm, 回数=len(q[0][0]), 一回パーセント=r4(100 * pair(q).mean(), 3), 安定度=r4(stab(month(q)))))
    md = float(np.median([q["安定度"] for q in near]))
    y = pair(L)
    ln = [("1. 1990〜2016年の月曜（費用とスワップの後）がプラス、t 1.5以上", f"{len(m1)}回・{100 * m1.mean():+.3f}%（t {tval(m1):.2f}）", m1.mean() > 0 and tval(m1) >= 1.5),
          ("2. 1990〜2016年の、月曜 − ほかの4日がプラス、t 1.5以上", f"{100 * d2:+.3f}%（t {t2:.2f}）", d2 > 0 and t2 >= 1.5),
          ("3. ほかの8つの国の2017〜2026年の、月曜 − ほかの4日がプラス、t 1.5以上", f"{100 * d3:+.3f}%（t {t3:.2f}）", d3 > 0 and t3 >= 1.5),
          ("4. 安定度の物差し", f"2019年から {s4[0]:.2f}・2021〜23年 {s4[1]:.2f}・2024〜26年 {s4[2]:.2f}・費用2倍 {s4[3]:.2f}、でたらめの95%点 {p95:.2f}", s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95),
          ("5. 近い形45通りの真ん中が0.5以上", f"{md:.2f}（{min(q['安定度'] for q in near):.2f}〜{max(q['安定度'] for q in near):.2f}）", md >= .5)]
    k = [bool(q[2]) for q in ln]
    ans = "★（仮）" if all(k) else "×（この年代だけの偶然）" if sum(k[:3]) <= 1 else "△" if k[3] and k[4] and sum(k[:3]) == 2 else "×"
    for q in ln:
        print("○" if q[2] else "×", q[0], "：", q[1])
    print("答え：", ans, "　2017年からの月曜（費用の後）", len(y), "回", r4(100 * y.mean(), 3), "%（t", r4(tval(y)), "）勝率", r4(100 * (y > 0).mean(), 1), "%　一番の負け", r4(100 * y.min(), 2), "%", y.idxmin().date())
    pd.DataFrame([dict(線=q[0], 数字=q[1], 判定="○" if q[2] else "×") for q in ln] + [dict(線="答え", 数字=ans, 判定="")]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    # 曜日ごと
    rows = []
    for q in range(5):
        z = pair([A[k][q] for k in US])
        x = month([A[k][q] for k in US])
        rows.append(dict(買う曜日=DOW[q], 回数=len(z), 費用の後パーセント=r4(100 * z.mean(), 3), t値=r4(tval(z)), 二〇一九年からの安定度=r4(stab(x)), 二〇二一から二三年=r4(stab(x[24:60])), 二〇二四から二六年=r4(stab(x[60:]))))
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "days.csv"), index=False)
    E = []
    al = byday(yday("GSPC_all"))
    for a, b in ((1928, 1949), (1950, 1969), (1970, 1989), (1990, 1999), (2000, 2009), (2010, 2016), (2017, 2020), (2021, 2023), (2024, 2026)):
        z = al[str(a):str(b)]
        E.append(dict(年=f"{a}〜{b}", **{DOW[q]: r4(100 * z[z.index.dayofweek == q].mean(), 3) for q in range(5)}, 月曜のt値=r4(tval(z[z.index.dayofweek == 0]))))
    print("S&P500 の1日の値動き（終値から終値、費用の前、%）\n", pd.DataFrame(E).to_string(index=False))
    pd.DataFrame(E).to_csv(os.path.join(OUT, "eras.csv"), index=False)
    C = []
    for n, ja in W8.items():
        z = byday(yday(n))["2017":]
        C.append(dict(国=ja, 月曜パーセント=r4(100 * z[z.index.dayofweek == 0].mean(), 3), ほかの4日=r4(100 * z[z.index.dayofweek > 0].mean(), 3), 差のt値=r4(diff(z, z.index.dayofweek == 0)[1])))
    print(pd.DataFrame(C).to_string(index=False))
    pd.DataFrame(C).to_csv(os.path.join(OUT, "countries.csv"), index=False)


def old():
    """後から足した確かめ（判定は変えない）：先物の日足は日曜の夜に始まるので、月曜の「始値→終値」が、売買する時刻とほぼ同じになる"""
    rows = []
    for n, ja in (("ESF", "S&P500 の先物"), ("NQF", "ナスダック100の先物")):
        j = json.load(open(os.path.join(sys.argv[3], n + ".json")))["chart"]["result"][0]
        q = j["indicators"]["quote"][0]
        t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
        d = pd.DataFrame({k: q[k] for k in ("open", "close")}, index=t).dropna()
        d = d[~d.index.duplicated(keep="last") & (d.index.dayofweek < 5) & (d.index < "2026-12-01")]
        r = d.close / d.open - 1
        for a, b in (("2000", "2009"), ("2010", "2016"), ("2000", "2016"), ("2017", "2020"), ("2021", "2023"), ("2024", "2026")):
            x = r[a:b]
            m = x.index.dayofweek == 0
            rows.append(dict(物=ja, 年=f"{a}〜{b}", 月曜の回数=int(m.sum()), 月曜パーセント=r4(100 * x[m].mean(), 3), 月曜のt値=r4(tval(x[m])), ほかの4日=r4(100 * x[~m].mean(), 3), 差のt値=r4(diff(x, m)[1])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "futures.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, old=old)[sys.argv[2]]()
