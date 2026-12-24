#!/usr/bin/env python3
"""原油（ブレント）と銀の、時間の癖（第89部、2026-12-24）。計画書 research/oil_silver.md。

使い方：python3 -I -W ignore project/tools/os_lab.py <ck_lab.py の6つの場所> check|run <原油と銀の1時間足> <Yahoo の日足>
"""
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, DKO, YD = sys.argv[7:10]
sys.argv = sys.argv[:7] + ["x"]
import ck_lab as CK                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "oil_silver")
r4, stab, NYC, DAYS, MI = CK.r4, CK.stab, CK.NYC, CK.DAYS, CK.MI
MK = {"ブレント": ("BRENTCMDUSD", .0005, "BZF"), "銀": ("XAGUSD", .0006, "SIF")}
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])


def hours(s):
    R = []
    for q in pd.period_range("2016-12", "2026-11", freq="M"):
        x = np.frombuffer(lzma.decompress(open(os.path.join(DKO, f"{s}_{q}.bi5"), "rb").read()), DT)
        x = x[x["v"] > 0]
        R.append(pd.DataFrame(dict(t=int(q.start_time.timestamp()) + x["t"].astype(np.int64), **{k: x[k] / 1000 for k in "ohlc"})))
    return pd.concat(R, ignore_index=True)


class Mk(CK.Mk):
    def __init__(self, nm):
        s, self.cost, self.y = MK[nm]
        self.nm, H = nm, hours(s)
        self.at = pd.Series(H.o.to_numpy(), H.t.to_numpy())
        self.H = H
        ny = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(NYC).dt.tz_localize(None)
        g = H.assign(d=(ny + pd.Timedelta(hours=7)).dt.normalize().to_numpy()).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
        p = g.c.shift()
        self.day = g
        self.atr = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean().shift(1)


def ny(d, h):
    return (d + pd.Timedelta(hours=h)).tz_localize(NYC, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")


def px(m, d, h):
    """日の並び d の、ニューヨーク h 時の始値"""
    t = ny(d, h)
    return m.at.reindex(np.where(t.isna(), -1, t.as_unit("s").asi8)).to_numpy()


def eia():
    """在庫統計の日と、発表を含む1時間の始まり（ニューヨーク）"""
    from pandas.tseries.holiday import USFederalHolidayCalendar
    H = USFederalHolidayCalendar().holidays("2016-12-01", "2026-12-31")
    w = DAYS[DAYS.dayofweek == 2]
    late = (w - pd.Timedelta(days=2)).isin(H)
    return pd.DatetimeIndex(np.where(late, w + pd.Timedelta(days=1), w)), np.where(late, 11, 10)


def trades():
    """B と C の12通り：[(名前, 日, 1回の値動き, 量, 費用)]"""
    O = []
    M = {k: Mk(k) for k in MK}
    m = M["ブレント"]
    d, a = eia()
    z = d <= DAYS[-1]
    d, a = d[z], a[z]
    at = lambda h: np.where(a == 11, px(m, d, h + 1), px(m, d, h))       # noqa: E731
    s = np.sign(at(11) / at(10) - 1)
    w = m.atr.reindex(d, method="ffill").to_numpy()
    last = px(m, d, 16) / px(m, d, 15) - 1
    for nm, g, p in (("在庫統計の後、14時まで", at(14) / at(11) - 1, at(11)), ("在庫統計の日の最後の1時間", last, px(m, d, 15))):
        for k, q in (("ついていく", 1), ("逆らう", -1)):
            O.append((f"ブレント・{nm}・{k}", d, q * s * g, p / w, m.cost))
    for nm, m in M.items():
        d = DAYS[DAYS.dayofweek < 5]
        b = d - pd.to_timedelta(np.where(d.dayofweek == 0, 3, 1), unit="D")
        s = np.sign(px(m, d, 10) / px(m, b, 16) - 1)
        w = m.atr.reindex(d, method="ffill").to_numpy()
        for lab, h in (("15〜16時", 15), ("14〜16時", 14)):
            g = px(m, d, 16) / px(m, d, h) - 1
            for k, q in (("ついていく", 1), ("逆らう", -1)):
                O.append((f"{nm}・朝の勢い・{lab}・{k}", d, q * s * g, px(m, d, h) / w, m.cost))
    return O, M


def check():
    from zoneinfo import ZoneInfo
    import datetime as dt
    O, M = trades()
    for nm, m in M.items():
        j = json.load(open(os.path.join(YD, m.y + ".json")))["chart"]["result"][0]
        c = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(NYC).tz_localize(None).normalize()).dropna()
        c = c[~c.index.duplicated()]
        q = pd.concat([m.day.c, c], axis=1, keys=["d", "y"]).dropna().pct_change().dropna()
        q = q[q.abs().max(axis=1) < .25]
        print(nm, len(m.H), "本、日の数", len(m.day), "　先物（Yahoo）との1日の値動きの相関", r4(q.d.corr(q.y), 3), "　わざと1日ずらすと", r4(q.d.shift(1).corr(q.y), 3), "　ATR の真ん中", r4(100 * (m.atr / m.day.c).median(), 2), "%　費用は ATR の", r4(100 * m.cost / (m.atr / m.day.c).median(), 1), "%")
        assert q.d.corr(q.y) > .8 and abs(q.d.shift(1).corr(q.y)) < .2
    m, bad, n = M["ブレント"], 0, 0
    at = dict(zip(m.H.t.tolist(), m.H.o.tolist()))
    d, a = eia()
    print("在庫統計の日", len(d), "　木曜へずれた週", int((a == 11).sum()), "　2026年", [str(x.date()) for x in d[(a == 11) & (d.year == 2026)]])
    nm, days, g, w, c = O[0]
    for i in range(0, len(days), 7):
        q = days[i].to_pydatetime()
        h = 11 if q.weekday() == 3 else 10
        t = [int(q.replace(hour=x, tzinfo=ZoneInfo(NYC)).timestamp()) for x in (h, h + 1, h + 4)]
        p = [at.get(x, np.nan) for x in t]
        v = np.sign(p[1] / p[0] - 1) * (p[2] / p[1] - 1)
        n += 1
        bad += (np.isfinite(v) != np.isfinite(g[i])) or (np.isfinite(v) and abs(v - g[i]) > 1e-12)
    nm, days, g, w, c = O[4]
    for i in range(3, len(days), 31):
        q = days[i].to_pydatetime()
        y = q - dt.timedelta(days=3 if q.weekday() == 0 else 1)
        f = lambda z, h: at.get(int(z.replace(hour=h, tzinfo=ZoneInfo(NYC)).timestamp()), np.nan)      # noqa: E731
        v = np.sign(f(q, 10) / f(y, 16) - 1) * (f(q, 16) / f(q, 15) - 1)
        n += 1
        bad += (np.isfinite(v) != np.isfinite(g[i])) or (np.isfinite(v) and abs(v - g[i]) > 1e-12)
    print("素直な書き方の数え直し", n, "日、違い", bad, "　使えた日の割合", {o[0]: r4(100 * np.isfinite(o[2] * o[3]).mean(), 0) for o in (O[0], O[2], O[4], O[8])})
    assert bad == 0 and n > 100
    # 数字の列に、後の値段が混ざっていないか：ATR は前の日まで
    k = m.day.index[500]
    p = m.day.iloc[486:500]
    q = m.day.c.iloc[485:499].to_numpy()
    assert abs((np.maximum(p.h, q) - np.minimum(p.l, q)).mean() - m.atr[k]) < 1e-9


def run():
    os.makedirs(OUT, exist_ok=True)
    O, M = trades()
    # A
    G, C, SW, N = [], [], [], []
    for nm, m in M.items():
        for tz in ("Europe/London", NYC):
            for a in range(24):
                for k in range(1, 13):
                    g, w, c, night = m.leg(tz, a, k)
                    if np.isfinite(g).sum() < 1500:
                        continue
                    G.append(np.nan_to_num(g * w))
                    C.append(np.nan_to_num(c * w))
                    SW.append(np.nan_to_num(CK.SWAP * night * w))
                    N.append((nm, CK.TOWN[tz], a, k))
    G, C, SW, n = np.array(G).T, np.array(C).T, np.array(SW).T, len(N)
    A = np.zeros((119, len(DAYS)))
    A[MI, np.arange(len(DAYS))] = .5
    st = lambda V: np.nan_to_num(V.mean(0) / V.std(0, ddof=1) * 12 ** .5)      # noqa: E731
    MC, MS, rng = A @ C, A @ SW, np.random.default_rng(89)

    def both(coin=None, k=1.0):
        X = A @ (G if coin is None else G * coin[:, None])
        W = np.concatenate([X - k * MC - MS, -X - k * MC], 1)
        return st(W[:48]), st(W[48:])

    s1, s2 = both()
    x2 = both(k=2.0)[1]
    pick = s1 >= 1
    hit = int((pick & (s2 >= 1)).sum())
    Z = np.array([(lambda q: ((q[0] >= 1).sum(), ((q[0] >= 1) & (q[1] >= 1)).sum()))(both(rng.choice([-1.0, 1.0], len(DAYS)))) for _ in range(500)])
    med = np.median(s2[pick]) if pick.any() else np.nan
    row = lambda i: dict(市場=N[i % n][0], 時計=N[i % n][1], 入る=f"{N[i % n][2]}時", 持つ=f"{N[i % n][3]}時間", 向き="買い" if i < n else "売り", 前半=r4(s1[i]), 後半=r4(s2[i]), 後半_費用2倍=r4(x2[i]))      # noqa: E731
    T = pd.DataFrame([dict(並べ方="前半で良い順", **row(i)) for i in np.argsort(-s1)[:12]] + [dict(並べ方="両方が良い順（後から見て）", **row(i)) for i in np.argsort(-np.minimum(s1, s2))[:12]])
    T.to_csv(os.path.join(OUT, "clock.csv"), index=False)
    print(T.to_string(index=False))
    L = [("1. A：前半1.0以上の形の、2021年からの真ん中が0.5以上", f"{int(pick.sum())}通り、{r4(med)}", bool(pick.any()) and med >= .5),
         ("2. A：両方の期間で1.0以上の数が、でたらめの95%点より多い", f"{hit} 対 {int(np.quantile(Z[:, 1], .95))}（数えた形 {2 * n}、前半1.0以上のでたらめの95%点 {int(np.quantile(Z[:, 0], .95))}）", hit > np.quantile(Z[:, 1], .95))]
    R = []
    for nm, d, g, w, c in O:
        z = np.isfinite(g * w) & (g != 0) & np.asarray(d >= "2017-01-01")
        r, r2, y = (g[z] - c) * w[z], (g[z] - 2 * c) * w[z], d.year[z]
        m = np.bincount((y - 2017) * 12 + d.month[z] - 1, r * .5, 119)
        R.append(dict(形=nm, 回数=int(z.sum()), 費用の前R=r4((g[z] * w[z]).mean(), 4), 一回R=r4(r.mean(), 4), t=r4(r.mean() / r.std(ddof=1) * len(r) ** .5), 費用の前のt=r4((g[z] * w[z]).mean() / (g[z] * w[z]).std(ddof=1) * len(r) ** .5), 前半=r4(r[y <= 2021].mean(), 4), 後半=r4(r[y >= 2022].mean(), 4), 費用2倍=r4(r2.mean(), 4), 安定度_2019年から=r4(stab(m[24:]))))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(R.to_string(index=False))
    ok = R[(R.t >= 2.5) & (R.前半 > 0) & (R.後半 > 0) & (R.費用2倍 > 0)]
    L += [("3〜5. B・C：t 値2.5以上・両方の期間でプラス・費用2倍でもプラス", f"12通りのうち{len(ok)}（t の最大 {R.t.max()}）", len(ok) > 0)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if v else "×") for p, q, v in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[2] else "×", q[0], "：", q[1])
    # 参考：在庫統計の形を、ほかの曜日でも
    m = M["ブレント"]
    E = []
    for wd in range(5):
        d = DAYS[DAYS.dayofweek == wd]
        s = np.sign(px(m, d, 11) / px(m, d, 10) - 1)
        w = m.atr.reindex(d, method="ffill").to_numpy()
        for lab, a, b in (("14時まで", 11, 14), ("最後の1時間", 15, 16)):
            v = s * (px(m, d, b) / px(m, d, a) - 1) * px(m, d, a) / w
            v = v[np.isfinite(v)]
            E.append(dict(曜日="月火水木金"[wd], 持つ=lab, 回数=len(v), ついていく_費用の前R=r4(v.mean(), 4), t=r4(v.mean() / v.std(ddof=1) * len(v) ** .5)))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "weekday.csv"), index=False)
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
