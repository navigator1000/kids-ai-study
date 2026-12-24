#!/usr/bin/env python3
"""恐怖指数（VIX）の先物を売る（第49部、2026-12-24）。計画書 research/vix_short.md。

使い方：python3 -I -W ignore project/tools/vs2_lab.py <Yahoo の日足> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "vix_short")
INOUT, ROLL, SETS = 0.008, 0.008 / 21, 2000
r4, stab, tval = Q.r4, Q.stab, Q.tval


def raw(n):
    j = json.load(open(os.path.join(sys.argv[1], n + ".json")))["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    d = pd.DataFrame({k: j["indicators"]["quote"][0][k] for k in ("open", "close")}, index=t).astype(float)
    return d[~d.index.duplicated(keep="last")]


def load():
    v = raw("VIXY").dropna()
    D = pd.DataFrame({"o": v.open, "c": v.close})
    D["ratio"] = (raw("VIX").close / raw("VIX3M").close).reindex(D.index)
    D["r"] = D.o.shift(-1) / D.o - 1                                     # その日の始値から次の日の始値まで
    D["s"] = D.ratio.shift(1)                                            # 前の日の引けで分かっているもの
    for n in (20, 60, 120):
        D[f"v{n}"] = (D.o / D.o.shift(1) - 1).rolling(n).std()           # その日の始値までの値動き
    return D[D.index < "2026-12-01"]


def on(D, k, x=1.0, hold=10):
    s = D.s.to_numpy()
    if k == 1:
        return np.ones(len(D), bool)
    if k == 2:
        return s < x
    out, left = np.zeros(len(D), bool), 0
    for i in range(1, len(D)):
        if not np.isfinite(s[i]):
            continue
        if s[i] >= 1:
            left = 0
        elif s[i] < x and s[i - 1] >= x:
            left = hold
        out[i] = left > 0
        left -= left > 0
    return out


def pnl(D, h, n=60, mult=1.0):
    """1日ごとの R（1R＝1日の標準偏差）"""
    w = np.where(h, 1.0, 0.0) / D[f"v{n}"].to_numpy()
    ch = np.abs(np.diff(np.r_[0.0, h.astype(float)])) / D[f"v{n}"].to_numpy()
    return pd.Series(-w * D.r.to_numpy() - mult * (ROLL * w + INOUT / 2 * ch), D.index)


def mon(g, a=2019, n=95):
    z = g.dropna()
    m = np.asarray((z.index.year - a) * 12 + z.index.month - 1)
    b = (m >= 0) & (m < n)
    return np.bincount(m[b], 0.5 * z.to_numpy()[b], n)


def check():
    D = load()
    print(D.index[0].date(), D.index[-1].date(), len(D), "日、VIX3M のない日", int(D.ratio.isna().sum()), "　先の月ほど高い日", r4(100 * (D.ratio < 1).mean(), 1), "%")
    print("始値から始値までの大きな上げ（%）", [(str(a.date()), r4(100 * b, 1)) for a, b in D.r.nlargest(6).items()])
    x = raw("VXX").dropna()
    j = pd.concat([D.r, x.open.shift(-1) / x.open - 1], axis=1).dropna()
    print("別の ETF（VXX）との相関", r4(j.corr().iloc[0, 1], 3), len(j))
    sv = raw("SVXY").dropna()
    j = pd.concat([D.r, sv.open.shift(-1) / sv.open - 1], axis=1).dropna()["2012":"2017"]
    print("反対向きの ETF（SVXY、2017年まで−1倍）との相関", r4(j.corr().iloc[0, 1], 3), len(j))
    # 数え直し：3の形
    s, h = D.s.tolist(), on(D, 3)
    bad, start = 0, None
    for i in range(1, len(s)):
        if s[i] != s[i]:
            continue
        if s[i] >= 1:
            start = None
        elif s[i - 1] >= 1:
            start = i
        bad += h[i] != (start is not None and i - start < 10)
    print("3の形の数え直し", len(s), "日、違い", bad, "　売っている日の割合", {k: r4(100 * on(D, k).mean(), 1) for k in (1, 2, 3)})
    assert bad == 0
    g = pnl(D, on(D, 2))
    i = D.index.get_loc(pd.Timestamp("2021-06-16"))
    w = 1 / np.std([D.o.iloc[q] / D.o.iloc[q - 1] - 1 for q in range(i - 59, i + 1)], ddof=1)
    e = -(D.o.iloc[i + 1] / D.o.iloc[i] - 1) * w - .008 / 21 * w
    print("2021-06-16 の数え直し", r4(e, 6), r4(g.iloc[i], 6))
    assert abs(e - g.iloc[i]) < 1e-9


NEAR = {1: [(1.0, 10, n) for n in (20, 60, 120)], 2: [(x, 10, n) for x in (.90, .95, 1.0) for n in (20, 60, 120)], 3: [(x, h, 60) for x in (.95, 1.0) for h in (5, 10, 20)]}
NMS = {1: "1. いつも売る", 2: "2. 落ち着いている時だけ", 3: "3. 跳ねた後だけ"}


def run():
    os.makedirs(OUT, exist_ok=True)
    D, rng, rows, near = load(), np.random.default_rng(49), [], []
    years = {}
    for k in (1, 2, 3):
        h = on(D, k)
        g, g2 = pnl(D, h), pnl(D, h, mult=2.0)
        v, v2 = mon(g), mon(g2)
        s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        o = g["2011-10":"2018"].dropna()
        o = o[h[D.index.get_indexer(o.index)]]
        md = []
        for q in NEAR[k]:
            md.append(stab(mon(pnl(D, on(D, k, q[0], q[1]), q[2]))))
            near.append(dict(形=NMS[k], 線=q[0], 持つ日数=q[1], 量の日数=q[2], 安定度=r4(md[-1])))
        F = [] if k == 1 else [stab(mon(pnl(D, np.roll(h, int(rng.integers(60, len(D) - 60)))))) for _ in range(SETS)]
        p95 = float(np.quantile(F, .95)) if F else np.nan
        z = g["2011-10":].dropna()
        worst = .5 * z.min()
        c = np.r_[0, np.cumsum(.5 * z["2019":].to_numpy())]
        l = [o.mean() > 0 and tval(o) >= 1.5, s4[0] >= 1 and min(s4[1:]) >= .5 and (not F or s4[0] > p95), np.median(md) >= .5, worst >= -5]
        rows.append(dict(形=NMS[k], 売っていた日の割合=r4(100 * h.mean(), 1), 二〇一八年までの一日R=r4(o.mean(), 4), そのt値=r4(tval(o)), 二〇一八年までの安定度=r4(stab(mon(g, 2012, 84))), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95),
                         近い形の真ん中=r4(np.median(md)), 近い形の幅=f"{min(md):.2f}〜{max(md):.2f}", いちばん悪い一日パーセント=r4(worst, 1), その日=str(z.idxmin().date()), 二〇一九年からの落ち込みパーセント=r4((np.maximum.accumulate(c) - c).max(), 1), 一年の利益パーセント=r4(12 * v.mean(), 1), 線="".join("○" if q else "×" for q in l),
                         答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
        years[NMS[k]] = (.5 * z).groupby(z.index.year).sum().round(1)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    print(pd.DataFrame(near).to_string(index=False))
    Y = pd.DataFrame(years)
    Y.index.name = "年"
    Y.to_csv(os.path.join(OUT, "years.csv"))
    print(Y.to_string())
    # S&P500 を買うのと同じことか
    j = json.load(open(os.path.join(sys.argv[1], "SPY.json")))["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    s = pd.Series(j["indicators"]["quote"][0]["open"], t).astype(float)
    r = (s.shift(-1) / s - 1).reindex(D.index)
    for k in (2, 3):
        h = on(D, k)
        g = pnl(D, h)["2019":]
        x = pd.concat([g, r["2019":]], axis=1).dropna()
        x = x[h[D.index.get_indexer(x.index)]]
        b = np.polyfit(x.iloc[:, 1], x.iloc[:, 0], 1)
        e = x.iloc[:, 0] - b[0] * x.iloc[:, 1]
        print(NMS[k], "S&P500 の1日の動きとの相関", r4(x.corr().iloc[0, 1]), "　S&P500 で説明できない分", r4(e.mean(), 4), "R/日（t", r4(tval(e)), "）、元は", r4(x.iloc[:, 0].mean(), 4), "（t", r4(tval(x.iloc[:, 0])), "）")


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
