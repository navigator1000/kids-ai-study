#!/usr/bin/env python3
"""ほかの市場の前の日の動きで、次の24時間を当てる総当たり（第57部、2026-12-24）。計画書 research/lead_lag.md。

使い方：python3 -I -W ignore project/tools/ll_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FXD, UJD, CB, YD, CMD = sys.argv[7:12]
sys.argv = sys.argv[:7] + ["x"]
import or_lab as OR                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "lead_lag")
r4, stab = OR.r4, OR.stab
OR.FS.FX, OR.FS.UJ = FXD, UJD
OR.FS.MK = {"EURUSD": (FXD, 1e5), "GBPUSD": (FXD, 1e5), "AUDUSD": (FXD, 1e5), "USDJPY": (UJD, 1e3)}
D0, D1 = "2017-01-02", "2026-11-30"
# 名前: (費用：割合、または1に対する pips の幅, 買いのスワップの年率, 朝の時刻 UTC)
TG = {"BTC": (.000535, .25, 0), "ETH": (.001714, .35, 0), "金": (.0002, .079, 0), "S&P500": (.0002, .079, 0), "ナスダック100": (.0002, .079, 0), "ドイツ40": (.0002, .079, 0), "英国100": (.0002, .079, 0), "日経225": (.0004, .079, 0), "香港50": (.0004, .079, 1),
      "ドル円": (.016, 0, 0), "ユーロドル": (.00014, 0, 0), "ポンドドル": (.00018, 0, 0), "豪ドル米ドル": (.00015, 0, 0)}
FXN = {"ドル円": "USDJPY", "ユーロドル": "EURUSD", "ポンドドル": "GBPUSD", "豪ドル米ドル": "AUDUSD"}
YH = {"VIX": "VIX", "米10年債の利回り": "TNX", "債券（IEF）": "IEF", "原油": "CLF", "銀": "SIF", "米国の小型株": "IWM"}
IX = pd.bdate_range(D0, D1)


def hourly(nm):
    if nm in ("BTC", "ETH"):
        a = np.load(os.path.join(CB, nm + ".npy"))
        return pd.DataFrame({"t": a[:, 0].astype(np.int64), "o": a[:, 3], "h": a[:, 2], "l": a[:, 1], "c": a[:, 4]})
    if nm in FXN:
        return OR.FS.raw(FXN[nm])
    return OR.GOLD if nm == "金" else OR.M.hours(OR.MK[nm][0])


def load():
    """平日の朝の値段（日 × 市場）と、前の日までの14日の値幅"""
    P, A = {}, {}
    for nm, (_, _, h) in TG.items():
        H = hourly(nm)
        s = pd.Series(H.o.to_numpy(), pd.to_datetime(H.t, unit="s"))
        P[nm] = s.reindex(IX + pd.Timedelta(hours=h)).set_axis(IX)
        g = H.assign(d=(pd.to_datetime(H.t, unit="s") - pd.Timedelta(hours=h)).dt.normalize()).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        if nm not in ("BTC", "ETH"):
            g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
        p = g.c.shift()
        a = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean().shift(1)
        A[nm] = a.reindex(IX, method="ffill")
    return pd.DataFrame(P), pd.DataFrame(A)


def signals(P):
    """合図（日 × 38）。朝の時点で分かっているものだけ"""
    S = {}
    for nm in TG:
        for k in (1, 5):
            S[nm, k] = np.log(P[nm] / P[nm].shift(k))
    for nm, f in YH.items():
        j = json.load(open(os.path.join(YD, f + ".json")))["chart"]["result"][0]
        t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
        c = pd.Series(j["indicators"]["quote"][0]["close"], t).astype(float).dropna()
        c = c[~c.index.duplicated(keep="last") & (c > 0)]
        for k in (1, 5):
            r = np.log(c / c.shift(k))
            r.index = r.index + pd.Timedelta(days=1)                     # ニューヨークの引け → 次の日の朝9時
            z = r.reindex(IX.union(r.index)).ffill(limit=3).reindex(IX)
            S[nm, k] = z
    S = pd.DataFrame(S)
    return S / S.rolling(250, min_periods=120).std().shift(1)


def parts(P, A):
    """市場ごとの、1日の値動き（R）・費用（R）・買いのスワップ（R）"""
    G, C, W = {}, {}, {}
    for nm, (c, sw, _) in TG.items():
        p = P[nm].to_numpy()
        ok = np.isfinite(p)
        nx = np.full(len(p), np.nan)                                     # 次に値段のある平日の朝
        dd = np.full(len(p), np.nan)
        i = np.where(ok)[0]
        nx[i[:-1]], dd[i[:-1]] = p[i[1:]], (IX[i[1:]] - IX[i[:-1]]).days
        w = p / A[nm].to_numpy()
        w = np.where(dd <= 4, w, np.nan)
        G[nm] = (nx / p - 1) * w
        C[nm] = (c / p if nm in FXN else c) * w
        W[nm] = sw * dd / 365 * w
    return (pd.DataFrame(X, IX) for X in (G, C, W))


def forms(G, C, W, Z, mult=1.0):
    """日 × 形 の成績（R）。形の並び：市場 → 合図 → 線（0・1）→ 向き（同じ・反対）"""
    X = []
    z = np.nan_to_num(Z)
    for nm in TG:
        g, c, w = (np.nan_to_num(q[nm].to_numpy())[:, None] for q in (G, C, W))
        for th in (0.0, 1.0):
            s = np.sign(z) * (np.abs(z) > th)
            for d in (1, -1):
                q = d * s
                X.append(q * g - mult * c * (q != 0) - w * (q > 0))
    return np.concatenate(X, 1)


def names(cols):
    return [(nm, c, th, d) for nm in TG for th in (0.0, 1.0) for d in (1, -1) for c in cols]


MI = np.asarray((IX.year - 2018) * 12 + IX.month - 1)
A_, B_ = (MI >= 3) & (MI < 48), MI >= 48
MA, MB = (np.stack([(MI == k) * .5 for k in q]) for q in (range(3, 48), range(48, 107)))


def two(X):
    st = lambda V: np.nan_to_num(V.mean(0) / V.std(0, ddof=1) * 12 ** .5)      # noqa: E731
    return st(MA @ X), st(MB @ X)


def check():
    P, A = load()
    S = signals(P)
    print("朝の値段のある日", P.notna().sum().to_dict())
    print("2018年4月からの、朝の値段のある割合", (P["2018-04":].notna().mean() * 100).round(1).to_dict())
    print("合図の数", S.shape[1], "　2018年4月からの、合図のある割合の最小", r4(100 * S["2018-04":].notna().mean().min(), 1), "%")
    # 先の値段をのぞいていないか：後ろの値段を変えても、その日の合図は変わらない
    k = IX.get_loc(pd.Timestamp("2022-06-15"))
    P2 = P.copy()
    P2.iloc[k + 1:] *= 1.37
    d = (signals(P2).iloc[:k + 1] - S.iloc[:k + 1]).abs().max().max()
    print("後ろの値段を変えた時の、その日までの合図の違い", d)
    assert d < 1e-12
    G, C, W = parts(P, A)
    X = forms(G, C, W, S.to_numpy())
    N = names(list(S.columns))
    bad = 0
    rng = np.random.default_rng(1)
    for q in rng.integers(0, X.shape[1], 40):
        nm, col, th, dr = N[q]
        for i in rng.integers(300, len(IX) - 10, 30):
            z = S.iloc[i][col]
            s = 0 if not np.isfinite(z) or abs(z) <= th else dr * (1 if z > 0 else -1)
            v = 0.0
            if s and np.isfinite(P[nm].iloc[i]):
                j = i + 1
                while j < len(IX) and not np.isfinite(P[nm].iloc[j]):
                    j += 1
                dd = (IX[j] - IX[i]).days
                if dd <= 4 and np.isfinite(A[nm].iloc[i]):
                    p, e = P[nm].iloc[i], P[nm].iloc[j]
                    c, sw, _ = TG[nm]
                    v = (s * (e / p - 1) - (c / p if nm in FXN else c) - (sw * dd / 365 if s > 0 else 0)) * p / A[nm].iloc[i]
            bad += abs(v - X[i, q]) > 1e-9
    print("数え直し", 40 * 30, "回、違い", bad, "　形の数", X.shape[1])
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    P, A = load()
    S = signals(P)
    G, C, W = parts(P, A)
    Z = S.to_numpy()
    X = forms(G, C, W, Z)
    N = names(list(S.columns))
    s1, s2 = two(X)
    x1, x2 = two(forms(G, C, W, Z, 2.0))
    pick, rng = s1 >= 1, np.random.default_rng(57)
    hit = int((pick & (s2 >= 1)).sum())
    F = []
    for _ in range(500):
        k = int(rng.integers(60, len(IX) - 60))
        a, b = two(forms(G, C, W, np.roll(Z, k, 0)))
        F.append(((a >= 1).sum(), ((a >= 1) & (b >= 1)).sum(), np.median(b[a >= 1]) if (a >= 1).any() else np.nan))
    F = np.array(F)
    l = [bool(pick.any()) and np.median(s2[pick]) >= .5, hit > np.quantile(F[:, 1], .95)]
    R = dict(数えた形=X.shape[1], 前半で1以上=int(pick.sum()), でたらめの真ん中=int(np.median(F[:, 0])), でたらめの95点=int(np.quantile(F[:, 0], .95)), その後半の真ん中=r4(np.median(s2[pick])) if pick.any() else "", 両方で1以上=hit, 両方のでたらめの真ん中=int(np.median(F[:, 1])), 両方のでたらめの95点=int(np.quantile(F[:, 1], .95)), 前半と後半の相関=r4(np.corrcoef(s1, s2)[0, 1], 3), 線="".join("○" if q else "×" for q in l))
    print(R)
    pd.DataFrame([R]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    row = lambda i: dict(市場=N[i][0], 合図=N[i][1][0], 日数=N[i][1][1], 線=N[i][2], 向き="同じ" if N[i][3] > 0 else "反対", 前半=r4(s1[i]), 後半=r4(s2[i]), 後半_費用2倍=r4(x2[i]), 後半の一年パーセント=r4(12 * (MB @ X[:, i]).mean(), 1), 入る日の割合=r4(100 * (X[B_, i] != 0).mean(), 0))      # noqa: E731
    for f, ix, tx in (("top.csv", np.argsort(-s1)[:20], "前半でいちばん良かった20通り"), ("both.csv", np.argsort(-np.minimum(s1, s2))[:12], "後から見て、両方が良かった12通り（候補にはしない）")):
        D = pd.DataFrame([row(i) for i in ix])
        D.to_csv(os.path.join(OUT, f), index=False)
        print(tx + "\n", D.to_string(index=False))
    E = [dict(市場=m, 前半で1以上=int((k & pick).sum()), そのうち後半も1以上=int((k & pick & (s2 >= 1)).sum()), 後半の真ん中=r4(np.median(s2[k & pick])) if (k & pick).any() else "") for m in TG for k in [np.array([q[0] == m for q in N])]]
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    if all(l):
        i = int(np.argmax(s1))
        print("取り出した1つ", row(i), "→", "△の候補" if s2[i] >= .5 and x2[i] >= 0 else "×")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
