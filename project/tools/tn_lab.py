#!/usr/bin/env python3
"""現物で回すトレンド：長さの違う9本のブレイクをまとめる（第110部、2026-12-24）。計画書 research/spot_trend.md。

使い方：python3 -I -u -W ignore project/tools/tn_lab.py check|run <1時間足の置き場（BTC.npy・ETH.npy）> <jh_lab.py の b・c・e の npz> <同 オススメの形の npz> <BTC の日足 Yahoo> <12月までの1時間足の置き場（コインベース）>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "spot_trend")
CMD, H1, LEGS, LEGA, YB, CB = sys.argv[1:7]
LEN, VOL, COST, BAND = (5, 10, 20, 30, 60, 90, 150, 250, 360), .25, .00075, .10
TWO = ("BTC", "ETH")
DEC4 = dict(a=-7098.0, b=5400.0, c=600.0, e=5347.0)
r4 = lambda x, n=2: f"{float(x):.{n}f}"                                  # noqa: E731


def stab(x):
    x = np.asarray(x, float)
    assert np.isfinite(x).all() and len(x) > 2
    s = x.std(ddof=1)
    return x.mean() / s * 12 ** .5 if s > 0 else 0.0


@njit(cache=True)
def one(c, n):
    """1つの長さ：買っているか（その日の終値で決め、次の日から）"""
    p, stop, on = np.zeros(len(c)), 0.0, False
    for t in range(n - 1, len(c)):
        hi, lo = c[t - n + 1:t + 1].max(), c[t - n + 1:t + 1].min()
        mid = (hi + lo) / 2
        if on:
            stop = max(stop, mid)
            if c[t] < stop:
                on = False
        if not on and c[t] >= hi and c[t] > mid:
            on, stop = True, mid
        p[t] = on
    return p


@njit(cache=True)
def trade(tgt, r, cost, band):
    """目標の量 tgt（その日の終わりに決める）→ 次の日の損益。戻り値は損益と、払った費用、売買した日"""
    n = len(r)
    pos, out, fee, act = 0.0, np.zeros(n), np.zeros(n), np.zeros(n)
    for t in range(n):
        out[t] = pos * r[t]
        pos = pos * (1 + r[t])                                           # 値上がりで量も動く（箱の大きさは毎日1にそろえて見る）
        if abs(tgt[t] - pos) > band or (tgt[t] == 0.0 and pos > 0):
            fee[t] = abs(tgt[t] - pos) * cost
            pos = tgt[t]
            act[t] = 1
    return out, fee, act


def bars(a, h, box=None):
    """h 時（世界標準時）で区切った日の終値。戻り値は日付（終わりの時刻）と終値"""
    v = np.load(os.path.join(box or H1, a + ".npy"))
    t = v[:, 0].astype(np.int64)
    s = pd.Series(v[:, 4], pd.to_datetime(t + 3600, unit="s"))           # Binance は[時刻, 始, 高, 安, 終]、コインベースは[時刻, 安, 高, 始, 終]
    s = s[~s.index.duplicated()].reindex(pd.date_range(s.index[0], s.index[-1], freq="h")).ffill()
    return s[s.index.hour == h]


def sleeve(c, mult=1.0, lens=LEN, cap=1.0):
    x = c.to_numpy()
    r = np.r_[0.0, x[1:] / x[:-1] - 1]
    sig = np.mean([one(x, n) for n in lens], 0)
    sd = pd.Series(np.r_[np.nan, np.diff(np.log(x))]).rolling(90).std().to_numpy() * 365 ** .5
    tgt = np.where(np.isfinite(sd), sig * np.minimum(cap, VOL / np.where(sd > 0, sd, np.nan)), 0.0)
    out, fee, act = trade(np.nan_to_num(tgt), r, COST * mult, BAND)
    return pd.DataFrame(dict(out=out, fee=fee, act=act, tgt=tgt, r=r), c.index)


def mon(s, a="2019-01", b="2026-11"):
    m = s.groupby((s.index - pd.Timedelta(seconds=1)).to_period("M")).sum()
    return m.reindex(pd.period_range(a, b, freq="M")).to_numpy()


def book(h, mult=1.0, lens=LEN):
    z = {a: sleeve(bars(a, h), mult, lens) for a in TWO}
    return {a: z[a].out - z[a].fee for a in TWO}, z


def check():
    c = bars("BTC", 0)
    print("BTC の日足", c.index[0], c.index[-1], len(c), "　値", c.iloc[[0, -1]].tolist())
    x, n = c.to_numpy(), 20
    p, on, stop = [], False, 0.0
    for t in range(len(x)):                                              # 別の書き方：リストで素直に
        if t < n - 1:
            p.append(0.0)
            continue
        w = sorted(x[t - n + 1:t + 1])
        m = (w[0] + w[-1]) / 2
        if on:
            stop = max(stop, m)
            on = not x[t] < stop
        if not on and x[t] == w[-1] and x[t] > m:
            on, stop = True, m
        p.append(float(on))
    d = int((np.array(p) != one(x, n)).sum())
    print("20日の形を別の書き方で数え直し：違う日", d, "　買っている日の割合", r4(np.mean(p)))
    z = sleeve(c)
    out, fee, _ = trade(np.zeros(len(x)), z.r.to_numpy(), COST, BAND)
    z0 = sleeve(c, 0.0)
    print("量0の損益", np.abs(out).sum() + fee.sum(), "　費用0との差が費用と同じか", abs((z0.out - z0.fee).sum() - (z.out - z.fee).sum() - z.fee.sum()) < 1e-12, "　1年の売買の日数", r4(z.act["2019":].sum() / 7.92, 0))
    q, pos = z.iloc[400:460], None
    e = 0.0
    pos = 0.0
    for t in range(len(z)):                                              # 損益も素直に
        g = pos * z.r.iloc[t]
        e = max(e, abs(g - z.out.iloc[t]))
        pos += g
        tg = z.tgt.iloc[t] if np.isfinite(z.tgt.iloc[t]) else 0.0
        if abs(tg - pos) > BAND or (tg == 0 and pos > 0):
            pos = tg
    print("損益の数え直し、いちばん大きい違い", e, len(q))
    assert d == 0 and e < 1e-12


def run():
    os.makedirs(OUT, exist_ok=True)
    rows, X, XF, Fk, act = [], [], [], [], []
    for h in range(24):
        p, z = book(h)
        p2 = book(h, 2.0)[0]
        m = {a: mon(p[a]) for a in TWO}
        m["BTC＋ETH"] = (m["BTC"] + m["ETH"]) / 2
        x2 = (mon(p2["BTC"]) + mon(p2["ETH"])) / 2
        X.append(m["BTC＋ETH"])
        XF.append((mon(p["BTC"], "2018-01") + mon(p["ETH"], "2018-01")) / 2)
        act.append([z[a].act["2019":].sum() / 7.92 for a in TWO])
        for k, v in m.items():
            rows.append(dict(形=k, 時=(h + 9) % 24, 一位の窓=stab(v[53:]), 二〇一九年から=stab(v), 二一から二三年=stab(v[24:60]), 二四から二六年=stab(v[60:]), 費用2倍=stab(x2) if k == "BTC＋ETH" else np.nan, 論文の後=100 * v[76:].sum(), 一年のもうけ=100 * v.mean() * 12, 一番深い月末=100 * (np.maximum.accumulate(np.r_[0, np.cumsum(v)]) - np.r_[0, np.cumsum(v)]).max()))
        rng = np.random.default_rng(11000 + h)                           # でたらめ：売買の日程をずらす
        T = {a: z[a]["2018-08-20":] for a in TWO}
        n = min(len(t) for t in T.values())
        for sh in rng.integers(60, n - 60, 20):
            v = 0.0
            for a in TWO:
                t = T[a].iloc[-n:]
                o, f, _ = trade(np.nan_to_num(np.roll(t.tgt.to_numpy(), sh)), t.r.to_numpy(), COST, BAND)
                v = v + mon(pd.Series(o - f, t.index)) / 2
            Fk.append(stab(v))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "hours.csv"), index=False)
    g = R.drop(columns="時").groupby("形", sort=False).median()
    g["一位を超えた割合"] = R.groupby("形").一位の窓.apply(lambda v: 100 * (v > 1.273).mean())
    print(g.round(2).T.to_string())
    f95 = float(np.quantile(Fk, .95))
    X = np.array(X)
    print("でたらめ", len(Fk), "組の真ん中・95%点", r4(np.median(Fk)), r4(f95), "　1年に売買する日数（BTC・ETH）", np.round(np.mean(act, 0), 0))
    print("年ごとのもうけ（資金の%、真ん中）", {2019 + j: r4(100 * np.median(X[:, 12 * j:12 * j + 12].sum(1)), 1) for j in range(8)})
    s = []
    for n in LEN:
        v = [(lambda p: (mon(p["BTC"]) + mon(p["ETH"])) / 2)(book(h, 1.0, (n,))[0]) for h in range(0, 24, 3)]
        s.append(dict(長さ=n, 一位の窓=np.median([stab(x[53:]) for x in v]), 二〇一九年から=np.median([stab(x) for x in v])))
    s = pd.DataFrame(s)
    s.round(3).to_csv(os.path.join(OUT, "lengths.csv"), index=False)
    print(s.round(2).T.to_string())
    # 見ていない昔：Yahoo の BTC の日足（2014年9月から）
    q = json.load(open(YB))["chart"]["result"][0]
    c = pd.Series(q["indicators"]["quote"][0]["close"], pd.to_datetime(q["timestamp"], unit="s").normalize() + pd.Timedelta(days=1), dtype=float).dropna()
    c = c[~c.index.duplicated()]
    z = sleeve(c)
    v = mon(z.out - z.fee, "2015-10", "2018-12")
    print("BTC だけ、2015年10月〜2018年12月（Yahoo の日足）", r4(stab(v)), "　同じ元で2019年から", r4(stab(mon(z.out - z.fee))))
    # 4つ一緒に足す
    L, A = np.load(LEGS), np.load(LEGA)
    cut = dict(zip("abce", L["cut"]))
    y = np.arange(24, 119) // 12
    B, S = [], []
    keep = min(1.0, stab(v) / stab(mon(z.out - z.fee)))
    d = []
    for a in TWO:                                                        # 2026年12月（24日まで）はコインベースの値段で
        z = sleeve(bars(a, 0, CB))
        d.append(float((z.out - z.fee)["2026-12-01 01:00":].sum()))
    dec = sum(d) / 2
    XF = np.array(XF)
    sd = np.array([np.nan, np.nan] + [XF[:, max(0, 12 * (k - 1) - 24):12 * (k - 1)].std(1, ddof=1).mean() for k in range(2, 10)])
    for w in range(144):
        old = new = 0.0
        od = nd = 0.0
        for k in "abce":
            m = A["m"][w] if k == "a" else L[k]
            q9 = A["s"][w] if k == "a" else np.array([np.nan, np.nan] + [m[12 * j - 24:12 * j].std(ddof=1) for j in range(2, 10)])
            x = m[24:]
            old = old + (x - (1 - cut[k]) * x.mean()) / q9[y]
            od += DEC4[k] / q9[9]
        t = X[w % 24]
        new = old + (t - (1 - keep) * t.mean()) / sd[y]
        nd = od + dec / sd[9]
        B.append(stab(np.r_[old, od]))
        S.append(stab(np.r_[new, nd]))
    print("4つ一緒 → 足した時の割り引き＋12月", r4(np.median(B)), "→", r4(np.median(S)), "　トレンドの割り引き", r4(keep), "　12月", r4(100 * dec, 2), "%")
    ra = [np.corrcoef(A["m"][w][24:], X[w % 24])[0, 1] for w in range(144)]
    print("オススメの形との月の連れ動き", r4(np.median(ra)))
    m = g.loc["BTC＋ETH"]
    G = [("1. 1位と同じ窓が1.27を超え、8割以上で超える", m.一位の窓 > 1.273 and m.一位を超えた割合 >= 80, f"{r4(m.一位の窓)}・{r4(m.一位を超えた割合, 0)}%"),
         ("2. 2019年から1.0以上、前半・後半・費用2倍が0.5以上", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・{r4(m.費用2倍)}"),
         ("3. でたらめの95%点より上", m.二〇一九年から > f95, f"{r4(m.二〇一九年から)} 対 {r4(f95)}"),
         ("4. 論文の後（2025年5月〜2026年11月）もプラス", m.論文の後 > 0, f"{r4(m.論文の後, 1)}%"),
         ("5. 4つ一緒に足すと、割り引き＋12月が0.10以上よい", np.median(S) - np.median(B) >= .1, f"{r4(np.median(B))} → {r4(np.median(S))}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in G:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
