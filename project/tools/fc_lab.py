#!/usr/bin/env python3
"""為替の時刻の癖（第54部、2026-12-24）。計画書 research/fx_clock.md。

使い方：python3 -I -W ignore project/tools/fc_lab.py <ユーロ・ポンド・豪ドルの時間足> <ドル円の時間足> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[3]
sys.argv = sys.argv[:3] + ["x"]
import fs_lab as FS                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "fx_clock")
r4, stab, tval = FS.r4, FS.stab, FS.tval
PIP = {"EURUSD": 1.4e-4, "GBPUSD": 1.8e-4, "AUDUSD": 1.5e-4, "USDJPY": 1.6e-2}
JA = {"EURUSD": "ユーロドル", "GBPUSD": "ポンドドル", "AUDUSD": "豪ドル米ドル", "USDJPY": "ドル円"}
NYC = "America/New_York"
# 通貨: [(町, 入る, 出る, 向き)]
LEG = {"EURUSD": [("Europe/Berlin", 8, 16, -1), (NYC, 11, 16, 1)], "GBPUSD": [("Europe/London", 8, 16, -1), (NYC, 11, 16, 1)], "AUDUSD": [("Australia/Sydney", 11, 17, -1), (NYC, 9, 16, 1)], "USDJPY": [("Asia/Tokyo", 9, 17, 1), (NYC, 9, 16, -1)]}
CLOCK = {"東京": "Asia/Tokyo", "ロンドン": "Europe/London"}
NM0 = 12 * 10                                                            # 2017年1月〜2026年12月


class Pair:
    def __init__(self, nm):
        self.nm, H = nm, FS.raw(nm)
        self.t, self.o = H.t.to_numpy(), H.o.to_numpy()
        self.at = pd.Series(self.o, self.t)
        ny = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(NYC).dt.tz_localize(None)
        self.sess = (ny + pd.Timedelta(hours=7)).dt.normalize()          # ニューヨーク17時で区切った日
        g = H.assign(d=self.sess.to_numpy()).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        g = g[(g.n >= 12) & (g.index.dayofweek < 5)]
        p = g.c.shift()
        self.atr = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean().shift(1)

    def leg(self, tz, a, b, days):
        """その町の a 時に入り b 時（b<=a なら次の日）に閉じる。値動き（買いなら＋、値段の比）・量。値段のない日、ニューヨークの引けをまたぐ日は nan"""
        loc = lambda q, h: (q + pd.Timedelta(hours=h)).tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")      # noqa: E731
        s, e = loc(days, a), loc(days + pd.Timedelta(days=int(b <= a)), b)
        sec = lambda q: np.where(q.isna(), -1, q.as_unit("s").asi8)      # noqa: E731
        x, y = self.at.reindex(sec(s)).to_numpy(), self.at.reindex(sec(e)).to_numpy()
        k = lambda q: ((q.tz_convert(NYC).tz_localize(None) + pd.Timedelta(hours=7)).normalize())      # noqa: E731
        d0, d1 = k(s), k(e - pd.Timedelta(seconds=1))
        ok = np.asarray(d0 == d1) & np.asarray(d0.dayofweek < 5)
        for q in (s, e):                                                 # ニューヨーク17時・18時台は値の開きが広く、売値だけの表では動きが作り物になる
            ok &= ~np.asarray(q.tz_convert(NYC).hour.isin([17, 18]))
        w = x / self.atr.reindex(d0).to_numpy()
        return np.where(ok, y / x - 1, np.nan), np.where(ok, w, np.nan), PIP[self.nm] / x


def mon(D, R, n0="2017-01"):
    m = np.asarray((D.year - 2017) * 12 + D.month - 1)
    b = (m >= 0) & np.isfinite(R)
    return np.bincount(m[b], 0.5 * R[b], NM0)[:119]


DAYS = pd.date_range("2016-12-01", "2026-11-30")


def formA(P, da=0, db=0, mult=1.0, coin=None):
    """4つの通貨 × 2つの脚。月の成績（同じ重み）と、1回ごとの表"""
    v, L = 0, []
    for nm, legs in LEG.items():
        for tz, a, b, s in legs:
            g, w, c = P[nm].leg(tz, a + da, b + db, DAYS)
            z = s * g * (1 if coin is None else coin) - mult * c
            v = v + mon(DAYS, z * w) / 4
            L.append(pd.DataFrame(dict(d=DAYS, 通貨=JA[nm], 脚="昼間" if tz != NYC else "ニューヨーク", g=100 * s * g, n=100 * z)).dropna())
    return v, pd.concat(L)


def check():
    P = {k: Pair(k) for k in PIP}
    for k, p in P.items():
        print(JA[k], len(p.t), "本", pd.to_datetime(p.t[0], unit="s"), "〜", pd.to_datetime(p.t[-1], unit="s"), "　ATR の真ん中", r4(100 * (p.atr / p.at.median()).median(), 3), "%")
    # 部品を使わない数え直し：ユーロドル、ベルリン 8→16時
    from zoneinfo import ZoneInfo
    import datetime as dt
    bad = n = 0
    for nm, legs in LEG.items():
        for tz, a, b, _ in legs:
            g, w, c = P[nm].leg(tz, a, b, DAYS)
            at = dict(zip(P[nm].t.tolist(), P[nm].o.tolist()))
            for i in range(0, len(DAYS), 9):
                q = DAYS[i].to_pydatetime()
                e = [at.get(int(q.replace(hour=h, tzinfo=ZoneInfo(tz)).timestamp())) for h in (a, b)]
                hs = [q.replace(hour=h, tzinfo=ZoneInfo(tz)).astimezone(ZoneInfo(NYC)).hour for h in (a, b)]
                want = np.nan if None in e or set(hs) & {17, 18} else e[1] / e[0] - 1
                n += 1
                bad += (np.isfinite(want) != np.isfinite(g[i])) or (np.isfinite(want) and abs(want - g[i]) > 1e-12)
    print("論文の形の数え直し", n, "日、違い", bad)
    g, w, c = P["USDJPY"].leg("Asia/Tokyo", 23, 2, DAYS)
    i = DAYS.get_loc(pd.Timestamp("2021-06-16"))
    f = lambda y, m, d, h: P["USDJPY"].at[int(dt.datetime(y, m, d, h, tzinfo=ZoneInfo("Asia/Tokyo")).timestamp())]      # noqa: E731
    print("日をまたぐ形（ドル円、東京23時→2時、2021-06-16）", r4(1e4 * g[i], 3), r4(1e4 * (f(2021, 6, 17, 2) / f(2021, 6, 16, 23) - 1), 3))
    g, _, _ = P["USDJPY"].leg("Asia/Tokyo", 4, 8, DAYS)
    print("ニューヨークの引けをまたぐ形（東京4時→8時）は全部外れるか：残り", int(np.isfinite(g).sum()))
    assert bad == 0


def table(P):
    """総当たり。R[日 × 形]（費用の前、買いの向き）、C[日 × 形]（費用の R）、名前"""
    G, C, N = [], [], []
    for nm in PIP:
        for ck, tz in CLOCK.items():
            for a in range(24):
                for k in range(1, 13):
                    g, w, c = P[nm].leg(tz, a, (a + k) % 24, DAYS)
                    if np.isfinite(g).sum() < 1500:
                        continue
                    G.append(np.nan_to_num(g * w))
                    C.append(np.nan_to_num(np.where(np.isfinite(g), c * w, 0.0)))
                    N.append((nm, ck, a, k))
    return np.array(G).T, np.array(C).T, N


def run():
    os.makedirs(OUT, exist_ok=True)
    P, rng = {k: Pair(k) for k in PIP}, np.random.default_rng(54)
    v, T = formA(P)
    v2 = formA(P, mult=2.0)[0]
    a = v[24:]
    s4 = [stab(a), stab(a[24:60]), stab(a[60:]), stab(v2[24:])]
    legs = [(P[nm].leg(tz, x, y, DAYS), s) for nm, L in LEG.items() for tz, x, y, s in L]
    F = []
    for _ in range(2000):
        coin = rng.choice([-1.0, 1.0], len(DAYS))
        F.append(stab(sum(mon(DAYS, (s * coin * g - c) * w) for (g, w, c), s in legs)[24:]))
    p95 = float(np.quantile(F, .95))
    md = [stab(formA(P, da, db)[0][24:]) for da in (-1, 0, 1) for db in (-1, 0, 1)]
    old, new = T[T.d < "2019"], T[T.d >= "2019"]
    l = [s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(md) >= .5, old.n.mean() > 0]
    day = lambda q, c: tval(q.groupby("d")[c].mean())                    # noqa: E731
    R = dict(回数=len(new), 費用の前パーセント=r4(new.g.mean(), 4), 費用の前のt=r4(day(new, "g")), 費用の後パーセント=r4(new.n.mean(), 4), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(md)), 前の期間の費用の後=r4(old.n.mean(), 4), 前の期間の費用の前=r4(old.g.mean(), 4), 前の期間の費用の前のt=r4(day(old, "g")), 線="".join("○" if q else "×" for q in l),
             答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[1] and l[2] else "×")
    print("A", R)
    pd.DataFrame([R]).to_csv(os.path.join(OUT, "a.csv"), index=False)
    E = T.assign(期間=np.where(T.d < "2019", "2018年まで", "2019年から")).groupby(["通貨", "脚", "期間"]).agg(回数=("g", "size"), 費用の前=("g", "mean"), 費用の後=("n", "mean"), t=("g", tval)).round(4).reset_index()
    E.to_csv(os.path.join(OUT, "a_legs.csv"), index=False)
    print(E.to_string(index=False))
    # B
    G, C, N = table(P)
    m = np.asarray((DAYS.year - 2017) * 12 + DAYS.month - 1)
    M = np.zeros((119, len(DAYS)))
    M[m[m >= 0], np.where(m >= 0)[0]] = .5
    st = lambda V: np.nan_to_num(V.mean(0) / V.std(0, ddof=1) * 12 ** .5)      # noqa: E731
    MC = M @ C

    def both(coin):
        X = M @ (G * coin[:, None])
        W = np.concatenate([X - MC, -X - MC], 1)
        return st(W[:48]), st(W[48:]), W

    s1, s2, W = both(np.ones(len(DAYS)))
    pick = s1 >= 1
    hit = int((pick & (s2 >= 1)).sum())
    Z = []
    for _ in range(500):
        a1, a2, _w = both(rng.choice([-1.0, 1.0], len(DAYS)))
        Z.append(((a1 >= 1).sum(), ((a1 >= 1) & (a2 >= 1)).sum()))
    Z = np.array(Z)
    l = [bool(pick.any()) and np.median(s2[pick]) >= .5, hit > np.quantile(Z[:, 1], .95)]
    print("B　数えた形", W.shape[1], "　2017〜2020年で1.0以上", int(pick.sum()), "（でたらめの真ん中", int(np.median(Z[:, 0])), "・95%点", int(np.quantile(Z[:, 0], .95)), "）　その2021年からの安定度の真ん中", r4(np.median(s2[pick])) if pick.any() else "なし",
          "　両方で1.0以上", hit, "（でたらめの95%点", int(np.quantile(Z[:, 1], .95)), "）　線", "".join("○" if q else "×" for q in l))
    nm = lambda i: dict(通貨=JA[N[i % len(N)][0]], 時計=N[i % len(N)][1], 入る=f"{N[i % len(N)][2]}時", 持つ=f"{N[i % len(N)][3]}時間", 向き="買い" if i < len(N) else "売り")      # noqa: E731
    top = np.argsort(-s1)[:15]
    D = pd.DataFrame([dict(nm(i), 前半=r4(s1[i]), 後半=r4(s2[i]), 一年の利益パーセント_後半=r4(12 * W[48:, i].mean())) for i in top])
    D.to_csv(os.path.join(OUT, "b_top.csv"), index=False)
    print("前半でいちばん良かった15通り\n", D.to_string(index=False))
    k = np.argsort(-np.minimum(s1, s2))[:10]
    D = pd.DataFrame([dict(nm(i), 前半=r4(s1[i]), 後半=r4(s2[i]), 一年の利益パーセント_後半=r4(12 * W[48:, i].mean())) for i in k])
    D.to_csv(os.path.join(OUT, "b_both.csv"), index=False)
    print("後から見て、両方が良かった10通り（候補にはしない）\n", D.to_string(index=False))
    pd.DataFrame([dict(数えた形=W.shape[1], 前半で1以上=int(pick.sum()), でたらめの真ん中=int(np.median(Z[:, 0])), 後半の真ん中=r4(np.median(s2[pick])) if pick.any() else None, 両方で1以上=hit, でたらめの95点=int(np.quantile(Z[:, 1], .95)), 前半と後半の相関=r4(np.corrcoef(s1, s2)[0, 1], 3))]).to_csv(os.path.join(OUT, "b.csv"), index=False)
    print("前半と後半の安定度の相関", r4(np.corrcoef(s1, s2)[0, 1], 3))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
