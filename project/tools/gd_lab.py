#!/usr/bin/env python3
"""金の押し目買い：RSI(2) が10を割ったら買い、5日平均の上に戻ったら売る（第22部、2026-12-24）。計画書 research/gold_dip.md。

使い方（最初の4つは ob_gold.py と同じ場所、<GC.json> は Yahoo の金の先物の日足）
  python3 -I -W ignore project/tools/gd_lab.py <暗号> <金> <時間足> <1分足> check|run <GC.json> [<a144.npy>]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dn_lab as DN  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "gold_dip")
COST, SWAP, NM = 0.0002, 0.079, 95
r4, stab = DN.r4, DN.stab


def rsi(c, n=2):
    d = np.diff(c)
    u, w, a, b = np.full(len(c), np.nan), None, 0.0, 0.0
    for i, x in enumerate(d, 1):
        g, l = max(x, 0), max(-x, 0)
        if i <= n:
            a, b = a + g / n, b + l / n
        else:
            a, b = (a * (n - 1) + g) / n, (b * (n - 1) + l) / n
        if i >= n:
            u[i] = 100.0 if b == 0 else 100 - 100 / (1 + a / b)
    return u


def deals(c, lo=10, ma=5, up=0):
    """(買う足, 売る足) の番号。足 i の終値で決める。まだ持っているものは数えない"""
    s, m = rsi(c), pd.Series(c).rolling(ma).mean().to_numpy()
    f = pd.Series(c).rolling(up).mean().to_numpy() if up else None
    out, a = [], None
    for i in range(len(c)):
        if a is None and s[i] < lo and (f is None or c[i] > f[i]):
            a = i
        elif a is not None and c[i] > m[i]:
            out.append((a, i))
            a = None
    return np.array(out, int).reshape(-1, 2)


def gold():
    """1行＝1つの日足。nine＝その終値のすぐ後の朝9時の値段（次の平日の朝9時）"""
    D = DN.days(DN.hours("金"))
    D["nine"], D["when"] = D[9].shift(-1), np.r_[D.index[1:].to_numpy(), np.datetime64("NaT")]
    return D


def practical(D, cost=COST, swap=SWAP, **kw):
    """月ごとの R（持っている間の毎日の値動きを、その月に付ける）と、取引の表"""
    T, x = deals(D.c.to_numpy(), **kw), np.zeros(NM)
    p, w = D.nine.to_numpy(), D.when.to_numpy().astype("datetime64[D]")
    atr, m, rows = D.atr.shift(-1).to_numpy(), D.m.shift(-1).to_numpy(), []      # 買う朝に分かっている、その日の終わりまでの14日平均
    for a, b in T:
        if not (np.isfinite(atr[a]) and np.isfinite(p[b])):
            continue
        k, g = p[a] / atr[a], 0.0
        for j in range(a, b):                           # その日の朝9時から、次の平日の朝9時まで
            z = (p[j + 1] - p[j]) / p[a] - swap / 365 * (w[j + 1] - w[j]).astype(int) - (cost if j == a else 0)
            g += z
            if 0 <= m[j] < NM:
                x[int(m[j])] += k * z
        rows.append(dict(買った日=str(w[a]), 売った日=str(w[b]), 買値=r4(p[a]), 売値=r4(p[b]), 一回パーセント=100 * g, R=k * g, 日=int((w[b] - w[a]).astype(int)), a=a, b=b))
    return x, pd.DataFrame(rows)


def old():
    q = json.load(open(OGA))["chart"]["result"][0]
    s = pd.Series(q["indicators"]["quote"][0]["close"], index=pd.to_datetime(q["timestamp"], unit="s").normalize()).dropna()
    return s[~s.index.duplicated()].loc["2000-01-01":"2018-12-31"]


OGA = DN.OG.ARG


def check():
    D = gold()
    x, q = practical(D)
    c, w, n = D.c.to_list(), [str(d.date()) for d in D.index], 0
    au = ad = 0.0                                       # 部品を使わない数え直し
    hold, res, tr = None, [], []
    for i in range(1, len(c)):
        g, l = max(c[i] - c[i - 1], 0), max(c[i - 1] - c[i], 0)
        au, ad = (au + g / 2, ad + l / 2) if i <= 2 else ((au + g) / 2, (ad + l) / 2)
        r = 100 if ad == 0 else 100 * au / (au + ad)
        hi, lo = D.hi.iloc[i], D.lo.iloc[i]
        tr.append(max(hi, c[i - 1]) - min(lo, c[i - 1]))
        if hold is None and i >= 2 and r < 10:
            hold = (i, sum(tr[-14:]) / 14 if len(tr) >= 14 else None)
        elif hold and i >= 4 and c[i] > sum(c[i - 4:i + 1]) / 5:
            if i + 1 < len(c) and hold[1]:
                p, s = D[9].iloc[hold[0] + 1], D[9].iloc[i + 1]
                dd = (D.index[i + 1] - D.index[hold[0] + 1]).days
                res.append((w[hold[0] + 1], ((s / p - 1) - COST - SWAP * dd / 365) * p / hold[1]))
            hold = None
    n = sum(a == b[0] and abs(r - b[1]) < 1e-9 for a, r, b in zip(q.買った日, q.R, res))
    s = old()
    print("金の日足", len(D), "本（", w[0], "〜", w[-1], "）取引", len(q), "回、数え直し", len(res), "回、同じ", n, "回", "OK" if n == len(q) == len(res) > 50 else "ちがう", "　月に分けた合計との差", f"{abs(x.sum() - q.R.sum()):.1e}")
    assert n == len(q) == len(res) > 50 and abs(x.sum() - q[q.買った日 >= "2019-01-01"].R.sum()) < 0.6
    print("わざと線を12にすると回数が変わる", len(practical(D, lo=12)[1]) != len(q), "　古い日足", len(s), "本（", s.index[0].date(), "〜", s.index[-1].date(), "）、取引", len(deals(s.to_numpy())), "回、1日で8%を超えた所", int((s.pct_change().abs() > .08).sum()))


def tval(v):
    v = np.asarray(v, float)
    return v.mean() / v.std(ddof=1) * np.sqrt(len(v))


def run():
    os.makedirs(OUT, exist_ok=True)
    D = gold()
    x, q = practical(D)
    q = q[q.買った日 >= "2019-01-01"].reset_index(drop=True)
    s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(practical(D, cost=2 * COST)[0])]
    rng, L = np.random.default_rng(22), (q.b - q.a).to_numpy()
    p, w, atr, m = D.nine.to_numpy(), D.when.to_numpy().astype("datetime64[D]").astype(float), D.atr.shift(-1).to_numpy(), D.m.shift(-1).to_numpy()
    i0, i1, fk = int(np.flatnonzero(m >= 0)[0]), len(D) - 2 - L.max(), []
    st = np.r_[(p[1:] - p[:-1]), np.nan]
    dy = np.r_[np.diff(w), np.nan]
    for _ in range(2000):                               # 同じ回数・同じ長さで、日だけでたらめ
        v = np.zeros(NM)
        for a, n in zip(rng.integers(i0, i1, len(L)), L):
            j = np.arange(a, a + n)
            z = (st[j] / p[a] - SWAP / 365 * dy[j]) * p[a] / atr[a]
            z[0] -= COST * p[a] / atr[a]
            np.add.at(v, np.minimum(m[j].astype(int), NM - 1), z)
        fk.append(stab(v))
    fk = np.array(fk)
    near = pd.DataFrame([[stab(practical(D, lo=lo, ma=ma)[0]) for ma in (3, 5, 10)] for lo in (5, 10, 15)], index=["RSI 5", "RSI 10", "RSI 15"], columns=["3日平均", "5日平均", "10日平均"])
    o = old()
    c, t = o.to_numpy(), deals(o.to_numpy())
    dd = (o.index[t[:, 1]] - o.index[t[:, 0]]).days.to_numpy()
    g = pd.Series(c[t[:, 1]] / c[t[:, 0]] - 1 - COST - SWAP * dd / 365, index=o.index[t[:, 0]])
    md = float(np.median(near.to_numpy()))
    l1, l2, l3 = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > np.quantile(fk, .95), md >= .8, g.mean() > 0 and tval(g) >= 2
    mid = s[0] >= .5 and s[3] >= 0 and md >= .5 and g.mean() > 0
    R = [dict(線=1, 内容="2019年から／2021〜23年／2024〜26年／費用2倍／でたらめの95%点", 数字="／".join(f"{v:.2f}" for v in s + [np.quantile(fk, .95)]), 判定="○" if l1 else "×"),
         dict(線=2, 内容="9通りの真ん中（下〜上）", 数字=f"{md:.2f}（{near.to_numpy().min():.2f}〜{near.to_numpy().max():.2f}）", 判定="○" if l2 else "×"),
         dict(線=3, 内容="2001〜2018年の1回の平均と t 値", 数字=f"{100 * g.mean():+.3f}%・{tval(g):.2f}（{len(g)}回）", 判定="○" if l3 else "×")]
    pd.DataFrame(R).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    near.round(2).to_csv(os.path.join(OUT, "near.csv"))
    print(pd.DataFrame(R).to_string(index=False), "\\n答え：", "★（仮）" if l1 and l2 and l3 else "△" if mid else "×")
    print(near.round(2).to_string())
    print(f"2019年から {len(q)}回、1回 {q.一回パーセント.mean():+.3f}%（t {tval(q.一回パーセント):.2f}）、勝率 {100 * (q.R > 0).mean():.1f}%、平均 {q.日.mean():.1f}日、いちばん悪い回 {q.一回パーセント.min():.2f}%（{q.R.min():.2f}R）　でたらめの真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= s[0]).sum())}/2000")
    Q = [dict(期間=f"{a}〜{b}年", 回数=len(v), 一回パーセント=r4(100 * v.mean(), 3), t値=r4(tval(v)), 勝率=r4(100 * (v > 0).mean(), 1), 一番の負けパーセント=r4(100 * v.min(), 1)) for a, b in ((2001, 2006), (2007, 2012), (2013, 2018), (2001, 2018)) for v in [g[(g.index.year >= a) & (g.index.year <= b)]]]
    pd.DataFrame(Q).to_csv(os.path.join(OUT, "old.csv"), index=False)
    print(pd.DataFrame(Q).to_string(index=False))
    yr = [dict(年=2019 + i, R=r4(x[12 * i:12 * i + 12].sum()), 回数=int((q.買った日.str[:4] == str(2019 + i)).sum())) for i in range(8)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).T.to_string(header=False))
    h = D[(D.m >= 0) & (D.m < NM)]
    b = pd.Series(100 * (h[9].shift(-1) / h[9] - 1 - SWAP / 365 * (h.index.to_series().shift(-1) - h.index.to_series()).dt.days).to_numpy(), index=h.m).groupby(level=0).sum()
    x200 = practical(D, up=200)
    print(f"参考：金を買ったまま（スワップ年7.9%）の安定度 {stab(b):.2f}　200日平均の上だけ {stab(x200[0]):.2f}（{len(x200[1])}回）　費用もスワップも0なら {stab(practical(D, cost=0, swap=0)[0]):.2f}")
    if len(sys.argv) > 7:
        A = np.load(sys.argv[7])[:, 24:]
        sd = DN.OG.stab
        print(f"オススメの形（1R＝1%）に1回0.5%で足すと：{np.median([sd(a) for a in A]):.3f} → {np.median([sd(a + 0.5 * x) for a in A]):.3f}、月の相関 {np.median([np.corrcoef(a, x)[0, 1] for a in A]):.2f}")
    q.drop(columns=["a", "b"]).round(4).to_csv(os.path.join(OUT, "trades.csv"), index=False)


if __name__ == "__main__":
    dict(check=check, run=run)[DN.OG.CMD]()
