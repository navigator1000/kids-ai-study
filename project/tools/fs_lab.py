#!/usr/bin/env python3
"""値決めの後にドルを売る形と、金の午後の値決め（第31部、2026-12-24）。計画書 research/fixings.md。

使い方：python3 -I -W ignore project/tools/fs_lab.py <ユーロ・ポンド・豪ドルの時間足> <ドル円の時間足> check|run <暗号> <金> <時間足> <1分足>   （後の4つは ob_gold.py と同じ場所。金に使う）
"""
import glob
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "fixings")
FX, UJ, CMD, REST = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:8]
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
# 名前: (場所, 割る数, 往復の費用, ドルを売る向き＝+1 なら買い)
MK = {"EURUSD": (FX, 1e5, 0.00014, 1), "GBPUSD": (FX, 1e5, 0.00018, 1), "AUDUSD": (FX, 1e5, 0.00015, 1), "USDJPY": (UJ, 1e3, 0.016, -1)}
NM, SETS = 95, 2000
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def stab(v):
    s = np.std(v, ddof=1)
    return float(np.mean(v) / s * 12 ** .5) if s > 0 else 0.0


def tval(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0


def raw(nm):
    d, k = MK[nm][:2]
    L = []
    for f in sorted(glob.glob(os.path.join(d, nm + "_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT)
        a = a[a["v"] > 0]
        L.append(pd.DataFrame({"t": int(np.datetime64(f[-11:-4] + "-01", "s").astype(np.int64)) + a["t"].astype(np.int64), **{q: a[q] / k for q in "ohlc"}}))
    H = pd.concat(L, ignore_index=True)
    return H[H.t < int(np.datetime64("2026-12-01", "s").astype(np.int64))].reset_index(drop=True)


def gold():
    sys.argv = [sys.argv[0]] + REST + ["check", "."]
    import ob_gold as OG
    H = OG.gold()[["hr", "o", "h", "l", "c"]].reset_index(drop=True)
    return pd.DataFrame({"t": H.hr.astype(np.int64) * 3600, **{q: H[q] for q in "ohlc"}})


def table(H, tz):
    """1行＝その場所の1つの営業日。列 0〜23 はその時刻の値段（1時間足の始値）、atr は前の日までの14日平均"""
    ny = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    g = H.assign(d=(ny + pd.Timedelta(hours=7)).dt.normalize().to_numpy()).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
    g = g[(g.n >= 12) & (g.index.dayofweek < 5)]
    p = g.c.shift()
    atr = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean().shift(1)
    loc = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    P = pd.DataFrame({"d": loc.dt.normalize().to_numpy(), "h": loc.dt.hour.to_numpy(), "o": H.o.to_numpy()}).drop_duplicates(["d", "h"]).pivot(index="d", columns="h", values="o")
    P = P[P.index.dayofweek < 5]
    P["atr"] = atr.reindex(P.index, method="ffill")
    return P


def pay(P, a, b, side, cost):
    """a 時に入り b 時に閉じる。値動き（費用の前）・その R・費用の R・費用。side は +1 か −1、または日ごとの配列。cost は値段の単位で、None なら値段の0.02%"""
    e, x = P[a].to_numpy(), P[b].to_numpy()
    g = np.broadcast_to(side, len(P)) * (x / e - 1)
    u = e / P.atr.to_numpy()
    c = np.full(len(P), 0.0002) if cost is None else cost / e
    return g, g * u, c * u, c


def months(ix, R):
    m = np.asarray((ix.year - 2019) * 12 + ix.month - 1)
    R = np.asarray(R, float)
    b = (m >= 0) & (m < NM) & np.isfinite(R)
    return np.bincount(m[b], 0.5 * R[b], NM)


class Form:
    """いくつかの物を同じ重みで。T：名前→日の表、C：名前→費用（値段の単位）、sg：名前→向き"""
    def __init__(self, T, C, sg):
        self.T, self.C, self.sg = T, C, sg

    def month(self, a, b, mult=1.0, last=False, look=None, days=None):
        v = np.zeros(NM)
        for nm, P in self.T.items():
            Q, s = self.use(nm, P, a, last, look, days)
            _, R, c, _ = pay(Q, a, b, s, self.C[nm])
            v += months(Q.index, R - mult * c) / len(self.T)
        return v

    def use(self, nm, P, a, last, look, days):
        Q = P.loc[days(P)] if days is not None else P[ends(P)] if last else P
        s = self.sg[nm] if look is None else -np.sign(Q[a].to_numpy() / Q[look].to_numpy() - 1)
        return Q, s

    def each(self, a, b, last=False, look=None):
        """日ごとの、物の平均の値動き（%、費用の前・後）"""
        G, N = {}, {}
        for nm, P in self.T.items():
            Q, s = self.use(nm, P, a, last, look, None)
            g, _, _, c = pay(Q, a, b, s, self.C[nm])
            G[nm], N[nm] = pd.Series(100 * g, Q.index), pd.Series(100 * (g - c), Q.index)
        return pd.DataFrame(G).mean(axis=1).dropna(), pd.DataFrame(N).mean(axis=1).dropna(), pd.DataFrame(N)


def ends(P):
    m = P.index.year * 12 + P.index.month
    e = np.r_[m[1:] != m[:-1], False]
    return e


def forms():
    H = {k: raw(k) for k in MK}
    TK, LD = {k: table(H[k], "Asia/Tokyo") for k in MK}, {k: table(H[k], "Europe/London") for k in MK}
    C, sg = {k: v[2] for k, v in MK.items()}, {k: v[3] for k, v in MK.items()}
    three = ("EURUSD", "GBPUSD", "AUDUSD")
    G = table(gold(), "Europe/London")
    F = {"1. 東京の後": (Form({k: TK[k] for k in three}, C, sg), dict(a=10, b=15), [dict(a=a, b=b) for a in (10, 11) for b in (12, 13, 14, 15, 16)]),
         "2. ロンドンの後": (Form(LD, C, sg), dict(a=16, b=21), [dict(a=a, b=b) for a in (16, 17) for b in (18, 19, 20, 21, 22)]),
         "3. 月末のロンドン": (Form(LD, C, sg), dict(a=16, b=17, last=True, look=15), [dict(a=16, b=b, last=True, look=k) for k in (13, 14, 15) for b in (17, 18, 19, 20)]),
         "4. 金の午後の値決め": (Form({"金": G}, {"金": None}, {"金": -1}), dict(a=14, b=16), [dict(a=a, b=b) for a in (13, 14, 15) for b in (16, 17, 18)])}
    return H, TK, LD, G, F


def check():
    H, TK, LD, G, F = forms()
    for k, h in H.items():
        t = pd.to_datetime(h.t, unit="s")
        print(k, len(h), "本", t.iloc[0], t.iloc[-1], "　値段", r4(h.o.min(), 4), "〜", r4(h.o.max(), 4), "　1時間の動きの最大", r4(100 * (h.o / h.o.shift() - 1).abs().max(), 2), "%　営業日", len(LD[k]), "　16時の空き", int(LD[k][16].isna().sum()), "　月末", int(ends(LD[k]).sum()))
        assert len(LD[k]) > 2500 and LD[k][16].isna().sum() < 60 and ends(LD[k]).sum() == 119
    t = pd.to_datetime(H["EURUSD"].t, unit="s")
    print("金", len(G), G.index[0].date(), G.index[-1].date())
    # 部品を使わない数え直し：ロンドンの16時・21時（夏は UTC 15時・20時）
    h, P, bad, n = H["EURUSD"], LD["EURUSD"], 0, 0
    o = dict(zip(h.t, h.o))
    for d in P.index[5::37]:
        y = d.year
        a = pd.Timestamp(y, 3, 31) - pd.Timedelta(days=(pd.Timestamp(y, 3, 31).dayofweek + 1) % 7)
        b = pd.Timestamp(y, 10, 31) - pd.Timedelta(days=(pd.Timestamp(y, 10, 31).dayofweek + 1) % 7)
        s = 1 if a <= d < b else 0
        for k in (16, 21):
            q = o.get(int(d.timestamp()) + (k - s) * 3600)
            n += 1
            bad += q is not None and abs(q - P.loc[d, k]) > 1e-12
    print("ロンドンの時刻の数え直し", n, "個、違い", bad)
    assert bad == 0
    # 値決めの時間は、ほかの時間より動くか（日付と時刻が合っている証拠）
    L = LD["EURUSD"]
    mv = pd.Series({k: 100 * (L[k + 1] / L[k] - 1).abs().mean() for k in range(8, 21)})
    lm = pd.Series({k: 100 * (L[k + 1] / L[k] - 1)[ends(L)].abs().mean() for k in range(8, 21)})
    print("ユーロドルの1時間の動きの大きさ（%）、毎日：", mv.round(3).to_dict(), "\n　月末：", lm.round(3).to_dict())


def run():
    os.makedirs(OUT, exist_ok=True)
    H, TK, LD, G, F = forms()
    rng, rows, near, each = np.random.default_rng(31), [], [], []
    for nm, (f, k, nb) in F.items():
        v, v2 = f.month(**k), f.month(mult=2, **k)
        s = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        med = []
        for q in nb:
            med.append(stab(f.month(**q)))
            near.append(dict(形=nm, 入る=q["a"], 閉じる=q["b"], 見る幅=q.get("look", ""), 安定度=r4(med[-1])))
        Z = []
        if k.get("last"):
            fk = {}
            for a, P in f.T.items():
                m = P.index.year * 12 + P.index.month
                fk[a] = {q: np.flatnonzero((m == q) & ~ends(P)) for q in np.unique(m[ends(P)])}
            L0 = list(f.T.values())[0]
            for _ in range(SETS):
                pick = {q: x[rng.integers(len(x))] for q, x in fk[list(f.T)[0]].items()}
                dd = pd.DatetimeIndex([L0.index[i] for i in pick.values()])
                Z.append(stab(f.month(k["a"], k["b"], look=k["look"], days=lambda P: P.index.intersection(dd))))
        else:
            hold, hrs = k["b"] - k["a"], [h for h in range(0, 24 - (k["b"] - k["a"])) if not (h < 1 or h + (k["b"] - k["a"]) > 21)]
            R = {}
            for a, P in f.T.items():
                R[a] = np.stack([(lambda z: np.nan_to_num(z[1] - z[2]))(pay(P, h, h + hold, f.sg[a], f.C[a])) for h in hrs], 1)
            for _ in range(SETS):
                x = np.zeros(NM)
                for a, P in f.T.items():
                    x += months(P.index, R[a][np.arange(len(P)), rng.integers(0, len(hrs), len(P))]) / len(f.T)
                Z.append(stab(x))
        p95 = float(np.quantile(Z, .95))
        g, n, by = f.each(**k)
        new = n.index >= "2019-01-01"
        if nm.startswith("4"):
            a_, b_ = n[(n.index < "2021-01-01")], n[n.index >= "2021-01-01"]
            l3, old = a_.mean() > 0 and b_.mean() > 0, a_
        else:
            old = n[~new]
            l3 = old.mean() > 0
        l1, l2 = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p95, np.median(med) >= .5
        ans = "★（仮）" if l1 and l2 and l3 else "△" if s[0] >= .5 and s[3] >= 0 and l2 and l3 else "×"
        rows.append(dict(形=nm, 回数=int(new.sum()), 費用の前パーセント=r4(g[g.index >= "2019-01-01"].mean(), 4), 費用の前のt値=r4(tval(g[g.index >= "2019-01-01"])), 費用の後パーセント=r4(n[new].mean(), 4), 費用の後のt値=r4(tval(n[new])), 二〇一九年から=r4(s[0]), 二〇二一から二三年=r4(s[1]), 二〇二四から二六年=r4(s[2]), 費用2倍=r4(s[3]),
                         でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(med)), 前の期間パーセント=r4(old.mean(), 4), 前の期間のt値=r4(tval(old)), 線1="○" if l1 else "×", 線2="○" if l2 else "×", 線3="○" if l3 else "×", 答え=ans))
        for c in by:
            z = by[c].dropna()
            z = z[z.index >= "2019-01-01"]
            each.append(dict(形=nm, 物=c, 回数=len(z), 費用の後パーセント=r4(z.mean(), 4), t値=r4(tval(z))))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    pd.DataFrame(each).to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(T.T.to_string(header=False))
    print(pd.DataFrame(each).to_string(index=False))
    # 参考：ロンドンの時刻ごとの、ドルの動き（4つの平均。プラスはドル高）
    W = []
    for h in range(24):
        q = pd.DataFrame({k: -MK[k][3] * 100 * ((P[h + 1] if h < 23 else P[0].shift(-1)) / P[h] - 1) for k, P in LD.items()}).mean(axis=1).dropna()
        a, b = q[q.index < "2020-01-01"], q[q.index >= "2020-01-01"]
        W.append(dict(ロンドンの時刻=h, 二〇一七から一九年=r4(a.mean(), 4), t値=r4(tval(a)), 二〇二〇年から=r4(b.mean(), 4), t値2=r4(tval(b))))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(OUT, "clock.csv"), index=False)
    print(W.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
