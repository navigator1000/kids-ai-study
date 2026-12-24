#!/usr/bin/env python3
"""片方だけ抜けた時は、12時間後に降りる（第63部、2026-12-24）。計画書 research/both_break.md。

使い方：python3 -I -W ignore project/tools/bo_lab.py <cache_bw> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BW, CMD = sys.argv[1:3]
OUT = os.path.join(HERE, "..", "research", "both_break")
COINS, COST, SW = ("BTC", "ETH"), {"BTC": .000535, "ETH": .001714}, {"BTC": .2549 / 365, "ETH": .3549 / 365}
ST = [(k, n, s, v) for k in (.3, .4, .5, .6, .7, .8, 1.0, 1.2) for n in (0, 3, 5, 10, 20, 50) for s in (1, -1) for v in ("なし", "静か", "荒い")]
NM, M0 = 119, 24                                                         # 月は2017年1月から
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
_G = {}


def grid(a):
    """15分足を、抜けのない並びにする（抜けた足は、前の終値のまま動かない足にする）"""
    if a not in _G:
        d = pd.read_csv(os.path.join(BW, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        d = d[~d.index.duplicated()].sort_index()
        ix = pd.date_range("2017-08-18", "2026-11-30 23:45", freq="15min")
        c = d.close.reindex(ix).ffill()
        o, h, l = (d[x].reindex(ix).fillna(c.shift()).to_numpy() for x in ("open", "high", "low"))
        _G[a] = (ix, o, h, l, c.to_numpy())
    return _G[a]


class Day:
    """世界標準時の s 時に始まる24時間ごとの表（日 × 96本）"""
    def __init__(self, a, s):
        ix, o, h, l, c = grid(a)
        i0 = s * 4
        n = (len(ix) - i0) // 96
        cut = lambda x: x[i0:i0 + n * 96].reshape(n, 96)                 # noqa: E731
        self.O, self.H, self.L, self.C = map(cut, (o, h, l, c))
        self.t = ix[i0:i0 + n * 96:96]
        self.d = self.t.normalize()
        self.o, self.h, self.l, self.c = self.O[:, 0], self.H.max(1), self.L.min(1), self.C[:, -1]
        p = np.r_[np.nan, self.c[:-1]]
        tr = np.nanmax(np.vstack([self.h - self.l, np.abs(self.h - p), np.abs(self.l - p)]), 0)
        self.atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
        self.rng = np.r_[np.nan, (self.h - self.l)[:-1]]
        self.rel = self.atr / self.o
        self.med = pd.Series(self.rel).rolling(365, min_periods=120).median().to_numpy()
        self.ma = {n_: pd.Series(self.c).rolling(n_).mean().shift(1).to_numpy() for n_ in (3, 5, 10, 20, 50)}
        self.m = np.asarray((self.d.year - 2017) * 12 + self.d.month - 1)
        ro = (self.d + pd.Timedelta(hours=17)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        q = ((ro - self.t) // pd.Timedelta(minutes=15)).to_numpy().astype(int)
        self.roll = np.where(q < 0, q + 96, q)                           # スワップが付くのは、始まりから何本目か（季節の変わり目の1本のずれは気にしない）

    def ok(self, st):
        k, n, s, v = st
        with np.errstate(invalid="ignore"):
            z = (self.atr > 0) & (self.rng > 0) & np.isfinite(self.med)
            if n:
                z &= s * (self.o - self.ma[n]) > 1e-9 * self.o
            if v == "静か":
                z &= self.rel <= self.med
            elif v == "荒い":
                z &= self.rel > self.med
        return z, self.o + s * k * self.rng

    def fill(self, st):
        """入った足の番号（入らなければ999）と、線の値段"""
        z, g = self.ok(st)
        with np.errstate(invalid="ignore"):
            hit = (self.H >= g[:, None]) if st[2] > 0 else (self.L <= g[:, None])
        return np.where(z & hit.any(1), hit.argmax(1), 999), g


def grid_r(D, a):
    """288通りの月の R（元の形。スワップは毎回1日分）。設定を選ぶためだけに使う"""
    R = np.zeros((len(ST), NM))
    for j, st in enumerate(ST):
        z, g = D.ok(st)
        with np.errstate(invalid="ignore"):
            i = np.where(z & ((D.h >= g) if st[2] > 0 else (D.l <= g)))[0]
        r = (st[2] * (D.c[i] - g[i]) - COST[a] * g[i] - (SW[a] * g[i] if st[2] > 0 else 0)) / D.atr[i] * .25
        R[j] = np.bincount(D.m[i], r, NM)[:NM]
    return R


def picks(R, r):
    """毎年 r 月に、それまでの安定度で1つ選ぶ。[(始まりの月, 終わりの月, 設定)]"""
    out = []
    for b in range(12 + r, NM, 12):
        if b < 20:
            continue
        x = R[:, 11:b]                                                   # 2017年12月から（ATR の真ん中が出てから）
        sd = x.std(1)
        sc = np.where((sd > 0) & ((x != 0).mean(1) >= .6) & (x.mean(1) > 0), x.mean(1) / np.where(sd > 0, sd, 1), -np.inf)
        out.append((b, min(b + 12, NM), ST[int(np.argmax(sc))] if np.isfinite(sc.max()) else None))
    return out


def legs(DD, pk, mode="元", hours=12):
    """取引の表。mode：元・降りる・待つ"""
    out = []
    for b0, b1, st in pk:
        if st is None:
            continue
        s = st[2]
        f = {a: DD[a].fill(st) for a in COINS}
        fb, fe = f["BTC"][0], f["ETH"][0]
        q = hours * 4
        for a, me, ot in (("BTC", fb, fe), ("ETH", fe, fb)):
            D, g = DD[a], f[a][1]
            z = (D.m >= b0) & (D.m < b1)
            x, e, e_i = np.full(len(D.o), 96), g.copy(), me.copy()
            on = (me < 96) & z
            if mode == "降りる":
                one = (me < q) & (ot >= q)                               # 見回りの時に、自分だけ入っている
                x = np.where(one, q, 96)
                on &= ~((me >= q) & (me < 96) & (ot < q))                # もう片方だけが入っていて、自分の注文は消された
            elif mode == "待つ":
                e_i = np.maximum(fb, fe)
                on = (e_i < 95) & z
                e = np.where(e_i < 95, D.C[np.arange(len(D.o)), np.minimum(e_i, 95)], np.nan)
                e_i = e_i + 1
            i = np.where(on)[0]
            out_px = np.where(x[i] >= 96, D.c[i], D.O[i, np.minimum(x[i], 95)])
            gross = s * (out_px - e[i]) / D.atr[i]
            fee = COST[a] * e[i] / D.atr[i]
            sw = np.where((s > 0) & (e_i[i] <= D.roll[i]) & (x[i] > D.roll[i]), SW[a] * e[i] / D.atr[i], 0)
            out.append(pd.DataFrame(dict(coin=a, d=D.d[i], s=D.t.hour[0], m=D.m[i], i=i, ein=e_i[i], xout=x[i], gross=gross, net=gross - fee - sw, both=(fb[i] < 96) & (fe[i] < 96), side=s, e=e[i], k=st[0])))
    return pd.concat(out, ignore_index=True)


def months(T):
    return np.bincount(T.m, T.net * .25, NM)[:NM]


def stab(v):
    return float(v.mean() / v.std(ddof=1) * 12 ** .5)


def pair(h):
    """始まりが h 時と h+12 時の2つの回"""
    o = {}
    for s in (h, h + 12):
        DD = {a: Day(a, s) for a in COINS}
        n = min(len(DD[a].o) for a in COINS)
        assert len(DD["BTC"].o) == len(DD["ETH"].o) == n
        o[s] = (DD, sum(grid_r(DD[a], a) for a in COINS))
    return o


def check():
    P = pair(0)
    T = pd.concat([legs(DD, picks(R, 0)) for DD, R in P.values()])
    T = T[T.m >= M0]
    v = months(T)[M0:]
    print("元の形（9時と21時・1月）を作り直す：安定度", r4(stab(v), 3), "（od_lab.py は1.475）　取引", len(T), "（1842）")
    print("設定", {s: [st for _, _, st in picks(R, 0)][-3:] for s, (_, R) in P.items()})
    # 1つずつ、15分足を順に見て数え直す
    rng, bad, n = np.random.default_rng(1), 0, 0
    for mode, hrs in (("元", 12), ("降りる", 12), ("降りる", 8), ("待つ", 12)):
        for s, (DD, R) in P.items():
            pk = picks(R, 0)
            X = legs(DD, pk, mode, hrs)
            X = X[X.m >= M0]
            key = {(q.coin, q.i): q for q in X.itertuples()}
            for i in rng.integers(520, len(DD["BTC"].o), 500):
                st = [q for b0, b1, q in pk if b0 <= DD["BTC"].m[i] < b1][0]
                pos, res, line = {}, {}, {}
                for a in COINS:
                    z, g = DD[a].ok(st)
                    line[a] = g[i] if z[i] else None
                touched = {}
                for j in range(96):
                    if mode == "降りる" and j == hrs * 4 and len(pos) == 1:
                        a = list(pos)[0]
                        res[a] = (pos[a][0], j, pos[a][1], DD[a].O[i, j])
                        pos = {}
                        break
                    for a in COINS:
                        if line[a] is None or a in touched:
                            continue
                        if (DD[a].H[i, j] >= line[a]) if st[2] > 0 else (DD[a].L[i, j] <= line[a]):
                            touched[a] = j
                            if mode != "待つ":
                                pos[a] = (j, line[a])
                    if mode == "待つ" and len(touched) == 2 and not pos and j < 95:
                        pos = {a: (j + 1, DD[a].C[i, j]) for a in COINS}
                        break
                for a, (j, e) in pos.items():
                    res[a] = (j, 96, e, DD[a].C[i, 95])
                for a in COINS:
                    n += 1
                    q = key.get((a, i))
                    if (a in res) != (q is not None):
                        bad += 1
                        continue
                    if q is None:
                        continue
                    j, x, e, p = res[a]
                    D = DD[a]
                    t0, t1 = D.t[i] + pd.Timedelta(minutes=15 * j), D.t[i] + pd.Timedelta(minutes=15 * x)
                    ny = pd.date_range(D.t[i], D.t[i] + pd.Timedelta(days=1), freq="15min").tz_localize("UTC").tz_convert("America/New_York")
                    ro = [u.tz_convert("UTC").tz_localize(None) for u in ny if u.hour == 17 and u.minute == 0]
                    pay = any(t0 <= u < t1 for u in ro) and st[2] > 0
                    w = st[2] * (p - e) / D.atr[i] - COST[a] * e / D.atr[i] - (SW[a] * e / D.atr[i] if pay else 0)
                    bad += abs(w - q.net) > 1e-9
    print("数え直し", n, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    rows, first = [], None
    MODES = [("元", 12), ("降りる", 12), ("降りる", 4), ("降りる", 8), ("降りる", 16), ("待つ", 12)]
    for h in range(12):
        P = pair(h)
        for r in range(12):
            pk = {s: picks(R, r) for s, (_, R) in P.items()}
            m0 = max(M0, max(p[0][0] for p in pk.values()))
            q = dict(始まり=h, 選び直し=r + 1)
            for mode, hr in MODES:
                T = pd.concat([legs(DD, pk[s], mode, hr) for s, (DD, _) in P.items()])
                T = T[T.m >= M0]
                v = months(T)
                nm = mode + (str(hr) if mode == "降りる" else "")
                q.update({nm: stab(v[m0:]), nm + "_2021": stab(v[48:]), nm + "_年": 24 * v[m0:].mean(), nm + "_回": len(T)})      # 1R＝1% の時の1年（%）
                if h == 0 and r == 0 and mode == "元":
                    first = T
            rows.append(q)
    D = pd.DataFrame(rows)
    D.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    T = first
    a, b = T[T.both], T[~T.both]
    g = lambda z: np.bincount(z.m, z.gross, NM)[M0:]                     # noqa: E731
    se = (a.gross.var(ddof=1) / len(a) + b.gross.var(ddof=1) / len(b)) ** .5
    t = (a.gross.mean() - b.gross.mean()) / se
    # 同じ日の BTC と ETH は一緒に動くので、日ごとにまとめた t も出す
    da, db = (z.groupby(["d", "s"]).gross.mean() for z in (a, b))
    t2 = (da.mean() - db.mean()) / (da.var(ddof=1) / len(da) + db.var(ddof=1) / len(db)) ** .5
    md = D.median(numeric_only=True)
    up = int((D["降りる12"] > D["元"]).sum())
    l = [t2 >= 2, md["降りる12"] - md["元"] >= .1 and up >= 100, md["降りる12_2021"] > md["元_2021"], md["降りる12_年"] >= .9 * md["元_年"]]
    print("分けた時：両方", len(a), r4(a.gross.mean(), 3), "　片方だけ", len(b), r4(b.gross.mean(), 3), "　差の t（1回ずつ）", r4(t), "　差の t（日ごと、こちらで判定）", r4(t2))
    H = []
    for y0, y1 in ((2019, 2026), (2019, 2020), (2021, 2023), (2024, 2026)):
        for nm, z in (("両方", a), ("片方だけ", b)):
            z = z[(z.d.dt.year >= y0) & (z.d.dt.year <= y1)]
            H.append(dict(年=f"{y0}〜{y1}", 回=nm, 回数=len(z), 費用の前R=r4(z.gross.mean(), 3), 費用の後R=r4(z.net.mean(), 3), 勝率=r4(100 * (z.net > 0).mean(), 1)))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "split.csv"), index=False)
    print(H.to_string(index=False))
    M = []
    for mode, hr in MODES:
        nm = mode + (str(hr) if mode == "降りる" else "")
        M.append(dict(形={"元": "元の形", "待つ": "両方が抜けるまで待つ"}.get(mode, f"{hr}時間後に降りる"), 真ん中=r4(md[nm]), 二〇二一年から=r4(md[nm + "_2021"]), 一年パーセント=r4(md[nm + "_年"], 1), 取引=int(md[nm + "_回"]), 元より上がった通り="" if mode == "元" else int((D[nm] > D["元"]).sum()), 九時と21時の1月=r4(D[nm][0])))
    M = pd.DataFrame(M)
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.to_string(index=False))
    print("線", "".join("○" if x else "×" for x in l))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
