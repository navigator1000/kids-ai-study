#!/usr/bin/env python3
"""金と6つの株価指数で、時刻の総当たり（第55部、2026-12-24）。計画書 research/clock_all.md。

使い方：python3 -I -W ignore project/tools/ck_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> check|run   （or_lab.py と同じ場所）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[7]
sys.argv = sys.argv[:7] + ["x"]
import or_lab as OR                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "clock_all")
r4, stab, tval = OR.r4, OR.stab, OR.tval
NYC, SWAP = "America/New_York", 0.079 / 365 * 1.4
DAYS = pd.date_range("2017-01-01", "2026-11-30")
MI = np.asarray((DAYS.year - 2017) * 12 + DAYS.month - 1)
CK = {k: ((NYC, "Asia/Tokyo") if k in ("ナスダック100", "S&P500") else (OR.MK[k][1], NYC)) for k in OR.MK}
TOWN = {NYC: "ニューヨーク", "Asia/Tokyo": "東京", "Europe/London": "ロンドン", "Europe/Berlin": "ベルリン", "Asia/Hong_Kong": "香港"}


class Mk:
    def __init__(self, nm):
        self.nm, self.cost = nm, OR.MK[nm][6]
        H = OR.GOLD if OR.MK[nm][0] is None else OR.M.hours(OR.MK[nm][0])
        H = H[H.t < int(np.datetime64("2026-12-01", "s").astype(np.int64))]
        self.at = pd.Series(H.o.to_numpy(), H.t.to_numpy())
        ny = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(NYC).dt.tz_localize(None)
        g = H.assign(d=(ny + pd.Timedelta(hours=7)).dt.normalize().to_numpy()).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
        p = g.c.shift()
        self.atr = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean().shift(1)

    def leg(self, tz, a, k):
        """その町の a 時に入り k 時間持つ。値動き・量・往復の費用・またいだ晩の数"""
        s = (DAYS + pd.Timedelta(hours=a)).tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
        e = s + pd.Timedelta(hours=k)
        sec = lambda q: np.where(q.isna(), -1, q.as_unit("s").asi8)      # noqa: E731
        x, y = self.at.reindex(sec(s)).to_numpy(), self.at.reindex(sec(e)).to_numpy()
        n0, n1 = s.tz_convert(NYC).tz_localize(None), e.tz_convert(NYC).tz_localize(None)
        d0, d1 = (n0 + pd.Timedelta(hours=7)).normalize(), (n1 + pd.Timedelta(hours=7)).normalize()
        night = np.asarray((d1 - d0).days)
        ok = np.asarray(d0.dayofweek < 5) & np.asarray(d1.dayofweek < 5) & (night <= 1) & np.isfinite(x) & np.isfinite(y)
        for q in (n0, n1):
            ok &= ~np.asarray(q.hour.isin([17, 18]))
        w = x / self.atr.reindex(d0, method="ffill").to_numpy()
        nan = lambda v: np.where(ok, v, np.nan)                          # noqa: E731
        return nan(y / x - 1), nan(w), np.where(ok, self.cost, np.nan), np.where(ok, night, 0)


def check():
    from zoneinfo import ZoneInfo
    import datetime as dt
    bad = n = 0
    for nm in OR.MK:
        m = Mk(nm)
        at = dict(zip(m.at.index.tolist(), m.at.tolist()))
        for tz in CK[nm]:
            for a, k in ((9, 5), (20, 11), (3, 1)):
                g, w, c, night = m.leg(tz, a, k)
                for i in range(3, len(DAYS), 41):
                    q = DAYS[i].to_pydatetime().replace(hour=a, tzinfo=ZoneInfo(tz))
                    t0 = int(q.timestamp())
                    p, r = (dt.datetime.fromtimestamp(z, ZoneInfo(NYC)) for z in (t0, t0 + 3600 * k))
                    day = lambda z: (z.replace(tzinfo=None) + dt.timedelta(hours=7)).date()      # noqa: E731
                    ok = p.hour not in (17, 18) and r.hour not in (17, 18) and day(p).weekday() < 5 and day(r).weekday() < 5 and (day(r) - day(p)).days <= 1
                    want = at[t0 + 3600 * k] / at[t0] - 1 if ok and t0 in at and t0 + 3600 * k in at else np.nan
                    n += 1
                    bad += (np.isfinite(want) != np.isfinite(g[i])) or (np.isfinite(want) and (abs(want - g[i]) > 1e-12 or night[i] != (day(r) - day(p)).days))
        print(nm, len(m.at), "本　ATR の真ん中", r4(100 * (m.atr / m.at.groupby(np.arange(len(m.at)) // 24).last().median()).median(), 2), "%　時計", [TOWN[z] for z in CK[nm]])
    print("数え直し", n, "日、違い", bad)
    assert bad == 0


def forms():
    G, C, S, N = [], [], [], []
    for nm in OR.MK:
        m = Mk(nm)
        for tz in CK[nm]:
            for a in range(24):
                for k in range(1, 13):
                    g, w, c, night = m.leg(tz, a, k)
                    if np.isfinite(g).sum() < 1500:
                        continue
                    G.append(np.nan_to_num(g * w))
                    C.append(np.nan_to_num(c * w))
                    S.append(np.nan_to_num(SWAP * night * w))
                    N.append((nm, tz, a, k))
    return np.array(G).T, np.array(C).T, np.array(S).T, N


def run():
    os.makedirs(OUT, exist_ok=True)
    G, C, SW, N = forms()
    n = len(N)
    M = np.zeros((119, len(DAYS)))
    M[MI, np.arange(len(DAYS))] = .5
    st = lambda V: np.nan_to_num(V.mean(0) / V.std(0, ddof=1) * 12 ** .5)      # noqa: E731
    MC, MS, rng = M @ C, M @ SW, np.random.default_rng(55)

    def both(coin=None, k=1.0):
        X = M @ (G if coin is None else G * coin[:, None])
        W = np.concatenate([X - k * MC - MS, -X - k * MC], 1)
        return st(W[:48]), st(W[48:]), W

    s1, s2, W = both()
    pick = s1 >= 1
    hit = int((pick & (s2 >= 1)).sum())
    Z = np.array([(lambda q: ((q[0] >= 1).sum(), ((q[0] >= 1) & (q[1] >= 1)).sum()))(both(rng.choice([-1.0, 1.0], len(DAYS)))) for _ in range(500)])
    l = [bool(pick.any()) and np.median(s2[pick]) >= .5, hit > np.quantile(Z[:, 1], .95)]
    print("数えた形", 2 * n, "　2017〜2020年で1.0以上", int(pick.sum()), "（でたらめの真ん中", int(np.median(Z[:, 0])), "・95%点", int(np.quantile(Z[:, 0], .95)), "）　その2021年からの真ん中", r4(np.median(s2[pick])) if pick.any() else "なし",
          "　両方で1.0以上", hit, "（95%点", int(np.quantile(Z[:, 1], .95)), "）　線", "".join("○" if q else "×" for q in l), "　前半と後半の相関", r4(np.corrcoef(s1, s2)[0, 1], 3))
    side = lambda i: "買い" if i < n else "売り"                          # noqa: E731
    nm = lambda i: dict(市場=N[i % n][0], 時計=TOWN[N[i % n][1]], 入る=f"{N[i % n][2]}時", 持つ=f"{N[i % n][3]}時間", 向き=side(i))      # noqa: E731
    x2 = both(k=2.0)[1]
    row = lambda i: dict(nm(i), 前半=r4(s1[i]), 後半=r4(s2[i]), 後半_費用2倍=r4(x2[i]), 一年の利益パーセント_後半=r4(12 * W[48:, i].mean()))      # noqa: E731
    D = pd.DataFrame([row(i) for i in np.argsort(-s1)[:20]])
    D.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print("前半でいちばん良かった20通り\n", D.to_string(index=False))
    D = pd.DataFrame([row(i) for i in np.argsort(-np.minimum(s1, s2))[:12]])
    D.to_csv(os.path.join(OUT, "both.csv"), index=False)
    print("後から見て、両方が良かった12通り（候補にはしない）\n", D.to_string(index=False))
    E = []
    for m in OR.MK:
        for q in ("買い", "売り"):
            k = np.array([N[i % n][0] == m and side(i) == q for i in range(2 * n)])
            E.append(dict(市場=m, 向き=q, 形の数=int(k.sum()), 前半で1以上=int((k & pick).sum()), そのうち後半も1以上=int((k & pick & (s2 >= 1)).sum()), 後半の真ん中_選んだ形=r4(np.median(s2[k & pick])) if (k & pick).any() else "", 前半の最大=r4(s1[k].max()), 後半の最大=r4(s2[k].max())))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    pd.DataFrame([dict(数えた形=2 * n, 前半で1以上=int(pick.sum()), でたらめの真ん中=int(np.median(Z[:, 0])), でたらめの95点=int(np.quantile(Z[:, 0], .95)), 後半の真ん中=r4(np.median(s2[pick])) if pick.any() else "", 両方で1以上=hit, 両方のでたらめの95点=int(np.quantile(Z[:, 1], .95)), 線="".join("○" if q else "×" for q in l))]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    if all(l):
        i = int(np.argmax(s1))
        m, tz, a, k = N[i % n]
        ix = {v: j for j, v in enumerate(N)}
        near = [s2[ix[q] + (n if i >= n else 0)] for da in (-1, 0, 1) for dk in (-1, 0, 1) if (q := (m, tz, (a + da) % 24, k + dk)) in ix]
        same = [s2[j + (n if i >= n else 0)] for j, v in enumerate(N) if v[0] == m and v[1] == tz and v[3] == k]
        ok = s2[i] >= .5 and x2[i] >= 0 and np.median(near) >= .5
        print("取り出した1つ", nm(i), "　後半", r4(s2[i]), "　費用2倍", r4(x2[i]), "　近い形の真ん中", r4(np.median(near)), len(near), "通り　同じ長さのほかの時刻の後半の平均", r4(np.mean(same)), "　→", "△の候補" if ok else "×")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
