#!/usr/bin/env python3
"""急落買いと FOMC の前の買いを、見ていない2012〜2016年で（第47部、2026-12-24）。計画書 research/index_fall_old.md。

使い方：python3 -I -W ignore project/tools/io_lab.py <暗号> <金> <時間足> <1分足> days|check|count|run|both|fomc <古い指数> [<2017年からの指数>]
        （前の4つは sc6_lab.py と同じ場所。<古い指数> は h/ に2012〜2016年の時間足、m/ に1分足）
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, OLD, NEW = sys.argv[5], sys.argv[6], (sys.argv[7] if len(sys.argv) > 7 else "")
sys.argv = sys.argv[:5] + ["x", OLD, "SP500"]
import sc11_lab as T                                                     # noqa: E402

OUT = os.path.join(HERE, "..", "research", "index_fall", "old")
MK = {k: T.MK[k] for k in ("SP500", "NAS100", "JPN225")}
JA = dict(SP500="S&P500", NAS100="ナスダック100", JPN225="日経225")
DAY, G, r4 = T.DAY, T.G, T.r4
MN = T.MN
FOMC = """2012-01-25 2012-03-13 2012-04-25 2012-06-20 2012-08-01 2012-09-13 2012-10-24 2012-12-12 2013-01-30 2013-03-20 2013-05-01 2013-06-19 2013-07-31 2013-09-18 2013-10-30 2013-12-18
2014-01-29 2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17 2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29 2015-09-17 2015-10-28 2015-12-16
2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02""".split()
EARLY = {"2012-01-25", "2012-04-25", "2012-06-20", "2012-09-13", "2012-12-12"}    # 12時30分に声明が出た回


def pick(a, lo, hi):
    H = T.hours(a)
    d, hit = T.pick(H, MK[a][0])
    d = d[(d >= MN(lo) // DAY) & (d < MN(hi) // DAY)]
    return H, d, hit


def load(a, lo="2012-02-01", hi="2016-12-01"):
    H, d, _ = pick(a, lo, hi)
    f = lambda q: os.path.join(T.IDX, "m", f"{T.SYM[a]}_{np.datetime64(q, 'D')}.bi5")      # noqa: E731
    lack = [q for q in d.tolist() if not os.path.exists(f(q)) and not os.path.exists(f(q) + ".none")]
    assert not lack, f"{a} のまだ取れていない日 {len(lack)}"
    X = T.ready(T.minutes(a, d), H, d)
    q = T.trades(X, gate=MK[a][0])
    q = q[(q.t >= MN(lo)) & (q.t < MN(hi))].reset_index(drop=True)
    return H, d, X, q.assign(a=a, n=q.g - MK[a][1])


def days():
    for a in MK:
        H, d, hit = pick(a, "2012-02-01", "2016-12-01")
        h = H.hr.to_numpy()
        y = (h.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970)
        print(a, "時間足", len(H), "本、年ごと", {int(k): int((y == k).sum()) for k in np.unique(y)}, "　取る日", len(d))
        os.makedirs(os.path.join(OLD, "m"), exist_ok=True)
        with open(os.path.join(OLD, a + "_list.txt"), "w") as f:
            for q in d.tolist():
                s = str(np.datetime64(q, "D"))
                f.write(f"{T.SYM[a]}/{s[:4]}/{int(s[5:7]) - 1:02d}/{s[8:]}/BID_candles_min_1.bi5\t{os.path.join(OLD, 'm', T.SYM[a] + '_' + s)}.bi5\n")


def check():
    # 1. この道具で2017年からを数えると、前の部と同じになるか
    T.IDX = NEW
    for a, n0, m0 in (("SP500", 154, 0.187),):
        q = load(a, "2017-01-01", "2026-12-01")[3]
        print(a, "2017年から", len(q), "回・", r4(100 * q.n.mean(), 3), "%（前の部は", n0, "回・", m0, "%）")
        assert len(q) == n0 and abs(100 * q.n.mean() - m0) < 0.001
    T.IDX = OLD
    # 2. 古い1分足から作った時間足と、時間足のファイル
    for a in MK:
        f = sorted(glob.glob(os.path.join(OLD, "m", T.SYM[a] + "_*.bi5")))
        d = np.array([int(np.datetime64(q[-14:-4], "D").astype(int)) for q in f])
        M, H = T.minutes(a, d), T.hours(a)
        A = T.as_hours(M).merge(H, on="hr", suffixes=("", "_h"))
        e = np.max([np.abs(A[k] / A[k + "_h"] - 1).to_numpy() for k in "ohlc"], axis=0)
        print(a, "1分足", len(f), "日・", len(M["t"]), "本。時間足とちがう時間", int((e > 1e-6).sum()), "/", len(A), "（最大", r4(100 * e.max(), 3), "%）")
        # 部品を使わない出口の数え直し
        _, _, X, q = load(a)
        v = [T.slow(X[int(z)], int(i), u) for z, i, u in zip(q.z, q.i, q.u)]
        assert np.allclose([w[0] for w in v], q.g, atol=1e-9, rtol=0) and [w[1] for w in v] == q.H.tolist()
        print("  出口の数え直し", len(q), "回、違い 0")


def count():
    for a in MK:
        q = load(a)[3]
        y = T.year(q.t)
        print(a, len(q), "回・", len(np.unique(q.t // DAY)), "日", {int(k): int((y == k).sum()) for k in range(2012, 2017)}, "　値幅の真ん中", r4(100 * q.u.median(), 3), "%")


def tday(q, w=None):
    v = q.n.to_numpy() * (q.w.to_numpy() if w else 100)
    return G.tday(v, q.t.to_numpy() // DAY)


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, L, Z, rows = np.random.default_rng(47), [], np.zeros(4000), []
    for a in MK:
        _, _, X, q = load(a)
        P = T.pool(X, gate=MK[a][0])
        P = P[(P[:, 0] >= MN("2012-02-01")) & (P[:, 0] < MN("2016-12-01"))]
        z = np.array([(P[rng.integers(0, len(P), len(q)), 1] - MK[a][1]).sum() for _ in range(4000)])
        Z += z
        L.append(q)
        m, t = tday(q)
        R, tr = tday(q, 1)
        rows.append(dict(物=JA[a], 回数=len(q), 日数=len(np.unique(q.t // DAY)), 一回パーセント=r4(m, 3), t値=r4(t), 一回のR=r4(R, 4), Rのt値=r4(tr), 勝率=r4(100 * (q.n > 0).mean(), 1), 一番の負けパーセント=r4(100 * q.n.min(), 2), でたらめの平均パーセント=r4(100 * z.mean() / len(q), 3), でたらめより上=r4(100 * (q.n.sum() > z).mean(), 1)))
    q = pd.concat(L, ignore_index=True).sort_values("t", ignore_index=True)
    Z /= len(q)
    m, t = tday(q)
    R, tr = tday(q, 1)
    rows.append(dict(物="3つ合わせて", 回数=len(q), 日数=len(np.unique(q.t // DAY)), 一回パーセント=r4(m, 3), t値=r4(t), 一回のR=r4(R, 4), Rのt値=r4(tr), 勝率=r4(100 * (q.n > 0).mean(), 1), 一番の負けパーセント=r4(100 * q.n.min(), 2), でたらめの平均パーセント=r4(100 * Z.mean(), 3), でたらめより上=r4(100 * (q.n.mean() > Z).mean(), 1)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(D.to_string(index=False))
    s = q[q.a == "SP500"]
    l = [s.n.mean() > 0 and (s.n * s.w).mean() > 0, m > 0 and t >= 1.5, q.n.mean() > np.quantile(Z, .9)]
    ans = "見ていない年代でも効いた" if all(l) else "この年代だけの成績" if not l[0] and not l[1] else "はっきりしない"
    print("線", "".join("○" if v else "×" for v in l), "　でたらめの90%点", r4(100 * np.quantile(Z, .9), 3), "%　答え：", ans)
    y = T.year(q.t)
    Y = pd.DataFrame([dict(年=int(k), **{JA[a]: f"{int(((y == k) & (q.a == a)).sum())}回・{100 * q.n[(y == k) & (q.a == a)].mean():+.2f}%" if ((y == k) & (q.a == a)).any() else "—" for a in MK}) for k in range(2012, 2017)])
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    q.assign(入った時_UTC=[str(np.datetime64(int(v), "m")) for v in q.t], 値動きパーセント=(100 * q.g).round(4), 値幅パーセント=(100 * q.u).round(4), 量=q.w.round(3), 持った分=q.H)[["a", "入った時_UTC", "値動きパーセント", "値幅パーセント", "量", "持った分"]].to_csv(os.path.join(OUT, "trades.csv"), index=False)
    # でたらめの部分：2017年からと合わせた S&P500
    pd.DataFrame([dict(線=n, 判定="○" if v else "×") for n, v in zip(("A1", "A2", "A3"), l)] + [dict(線="答え", 判定=ans)]).to_csv(os.path.join(OUT, "lines.csv"), index=False)


def both():
    """参考（判定は変えない）：2017年からの取引と合わせた数字"""
    rows, al = [], []

    def line(nm, tx, z):
        m, t = tday(z)
        rows.append(dict(物=nm, いつ=tx, 回数=len(z), 一回パーセント=r4(m, 3), t=r4(t), 勝率=r4(100 * (z.n > 0).mean(), 0), 一番の負けパーセント=r4(100 * z.n.min(), 2)))
    for a in MK:
        T.IDX = OLD
        o = load(a)[3]
        T.IDX = NEW
        n = load(a, "2017-01-01", "2026-12-01")[3]
        q = pd.concat([o.assign(old=True), n.assign(old=False)], ignore_index=True)
        al.append(q)
        for tx, z in (("2013〜16年", o), ("2017〜26年", n), ("合わせて", q)):
            line(JA[a], tx, z)
    A = pd.concat(al, ignore_index=True)
    us = A[A.a != "JPN225"]
    line("S&P500 とナスダック100", "2013〜16年", us[us.old])
    line("S&P500 とナスダック100", "合わせて", us)
    line("3つ", "合わせて", A)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "both.csv"), index=False)
    print(D.to_string(index=False))


def fomc():
    os.makedirs(OUT, exist_ok=True)
    O = {}
    for a in ("SP500", "NAS100"):
        H = T.hours(a)
        O[a] = pd.Series(H.o.to_numpy(), pd.to_datetime(H.hr, unit="h", utc=True))
    at = lambda d, h: (pd.Timestamp(d) + pd.Timedelta(hours=h)).tz_localize("America/New_York").tz_convert("UTC")       # noqa: E731
    R = []
    for d in FOMC:
        p = pd.Timestamp(d) - pd.Timedelta(days=1)
        x = {}
        for a, s in O.items():
            e, c = s.get(at(p, 14)), s.get(at(d, 12 if d in EARLY else 13))
            x[JA[a]] = np.nan if e is None or c is None else 100 * (c / e - 1 - 0.0002 - 0.079 / 365)
        R.append(dict(日=d, **x))
    D = pd.DataFrame(R)
    D["平均"] = D[["S&P500", "ナスダック100"]].mean(axis=1, skipna=False)
    D.round(4).to_csv(os.path.join(OUT, "fomc.csv"), index=False)
    v = D["平均"].dropna()
    t = v.mean() / v.std(ddof=1) * len(v) ** .5
    print("FOMC", len(v), "回（値段がない回", int(D["平均"].isna().sum()), "）　費用の後", r4(v.mean(), 3), "%（t", r4(t), "）勝率", r4(100 * (v > 0).mean(), 1), "%　線", "○" if v.mean() > 0 and t >= 1.3 else "×")
    print("年ごと", {k: (len(w), r4(w.mean(), 3)) for k, w in v.groupby(D["日"].str[:4])}, "　真ん中", r4(v.median(), 3), "　S&P500 だけ", r4(D["S&P500"].mean(), 3), "　ナスダック100だけ", r4(D["ナスダック100"].mean(), 3))


if __name__ == "__main__":
    dict(days=days, check=check, count=count, run=run, both=both, fomc=fomc)[CMD]()
