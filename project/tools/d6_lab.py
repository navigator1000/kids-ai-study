#!/usr/bin/env python3
"""株価指数の押し目買い B を、6つの指数に広げる（第56部、2026-12-24）。計画書 research/index_dip6.md。

使い方：python3 -I -W ignore project/tools/d6_lab.py <Yahoo の日足> <指数> <a144.npy> check|run   （<指数> は h/ に Dukascopy の時間足）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
A144, CMD = sys.argv[3], sys.argv[4]
sys.argv = sys.argv[:3] + ["x+v"]
import ix_lab as L                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "index_dip", "six")
L.DUK.update(GDAXI="DEUIDXEUR", FTSE="GBRIDXGBP", N225="JPNIDXJPY", HSI="HKGIDXHKD")
SIX = {"GSPC": ("S&P500", .0002, 0), "NDX": ("ナスダック100", .0002, 0), "GDAXI": ("ドイツ40", .0002, 0), "FTSE": ("英国100", .0002, 0), "N225": ("日経225", .0004, 0), "HSI": ("香港50", .0004, 1)}
OLD2, NEW4 = ["GSPC", "NDX"], ["GDAXI", "FTSE", "N225", "HSI"]
stab, tstat, r = L.stab, L.tstat, L.r
B = "B"


def one(s, k=B, mult=1.0, dh=0, late=0):
    """1つの指数の月の成績（2009年1月から、R）と、1回ずつの表"""
    _, c, h = SIX[s]
    return L.practical(k, cost=mult * c, swap=L.SWAP, hr=h + dh, late=late, coins=(s,))


class Fast:
    """でたらめを早く数えるための形（L.monthly と同じ答えになることを check で確かめる）"""
    def __init__(self, s):
        self.s, self.c = s, SIX[s][1]
        self.t, self.px = L.morning(s, SIX[s][2])
        d = L.load(s)
        self.w = (d.close / L.atr(d)).reindex(self.t.normalize() - pd.Timedelta(days=1), method="ffill").to_numpy()
        self.mi = np.asarray((self.t.year - 2019) * 12 + self.t.month - 1)
        self.dd = np.r_[0.0, np.diff(self.t.to_numpy()).astype("timedelta64[h]").astype(float) / 24]
        self.i0 = int(np.searchsorted(self.t.to_numpy(), np.datetime64("2019-01-01")))

    def months(self, a, b, w=None):
        v = np.zeros(95)
        for q, (i, j) in enumerate(zip(a.tolist(), b.tolist())):
            g = np.diff(self.px[i:j + 1]) / self.px[i] - L.SWAP * self.dd[i + 1:j + 1] / 365
            g[0] -= self.c
            m = self.mi[i + 1:j + 1]
            z = (m >= 0) & (m < 95)
            np.add.at(v, m[z], (self.w[i] if w is None else w[q]) * g[z])
        return v

    def shifted(self, a, b, days):
        """取引を days 日（暦の日）ずらす。終わりを超えたら2019年の初めへ回す"""
        t = self.t.to_numpy()
        lo, hi = np.datetime64("2019-01-01"), np.datetime64("2026-12-01")
        x = t[a] + np.timedelta64(days, "D")
        x = np.where(x >= hi, x - (hi - lo), x)
        i = np.minimum(np.searchsorted(t, x), len(t) - 2)
        return i, np.minimum(i + (b - a), len(t) - 1)


def check():
    for s, (nm, c, h) in SIX.items():
        v, q = one(s)
        f = Fast(s)
        q0 = q[q.t0 >= "2019"]
        d = L.load(s)
        w = q0.w.to_numpy()
        e = np.abs(f.months(q0.a.to_numpy(), q0.b.to_numpy(), w) - v[120:]).max() if (q.t0 >= "2019").all() else np.abs((f.months(q.a.to_numpy(), q.b.to_numpy(), q.w.to_numpy()) - v[120:])).max()
        # 合図の数え直し（部品を使わない）：Wilder の RSI(2)
        x = d.close.to_numpy()
        u = p = None
        sig = np.zeros(len(x), bool)
        for i in range(1, len(x)):
            g = x[i] - x[i - 1]
            up, dn = max(g, 0.0), max(-g, 0.0)
            u, p = (up, dn) if u is None else ((u + up) / 2, (p + dn) / 2)
            sig[i] = u + p > 0 and 100 * u / (u + p) < 10
        have = np.asarray(L.rule(d, B)[0], bool)
        bad = int((sig[250:] != have[250:]).sum())
        # 引けと朝の値段の差（時刻のずれの確かめ）
        m = pd.Series(f.px, f.t.normalize())
        y = pd.concat([d.close.rename("y"), m.reindex(d.index + pd.Timedelta(days=1)).set_axis(d.index).rename("m")], axis=1)["2019":].dropna()
        y = y[y.index.dayofweek < 4]
        gap = 100 * (y.m / y.y - 1)
        print(nm, "取引", len(q), str(q.t0.min())[:10], "〜", str(q.t1.max())[:10], "　早い数え方との差", f"{e:.1e}", "　合図の違い", bad, "　引けと翌朝の値段の差（%）：真ん中", r(gap.median(), 3), "　端5%", r(gap.quantile(.05), 2), r(gap.quantile(.95), 2), "　平均の保有", r(q.days.mean(), 1), "日")
        assert e < 1e-9 and bad == 0
        assert (q.t0.to_numpy() > d.index.to_numpy()[np.searchsorted(d.index.to_numpy(), q.t0.dt.normalize().to_numpy()) - 1]).all()
    v = (one("GSPC")[0] + one("NDX")[0]) / 2
    print("前の部の形（2つの指数）を作り直す：", r(stab(v[120:]), 4), "（第12部は0.997）")
    assert abs(stab(v[120:]) - .997) < .002


def run():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(56)
    V, Q = {}, {}
    for s in SIX:
        v, q = one(s)
        V[s], Q[s] = v[120:], q
    V2 = {s: one(s, mult=2.0)[0][120:] for s in SIX}
    F = {s: Fast(s) for s in SIX}
    mean = lambda X, L_: sum(X[s] for s in L_) / len(L_)                 # noqa: E731
    Z = {k: [] for k in ("6つ", "2つ", "新しい4つ")}
    for _ in range(1000):
        d = int(rng.integers(20, 2870))
        f = {s: F[s].months(*F[s].shifted(Q[s].a.to_numpy(), Q[s].b.to_numpy(), d)) for s in SIX}
        for k, u in (("6つ", list(SIX)), ("2つ", OLD2), ("新しい4つ", NEW4)):
            Z[k].append(stab(mean(f, u)))
    near = []
    for n in (2, 3, 4):
        for lo in (10, 15, 20):
            for ma in (3, 5):
                near.append(stab(sum(one(s, (n, lo, ma, False))[0][120:] for s in SIX) / 6))
    rows = []
    for k, u in (("6つ", list(SIX)), ("2つ", OLD2), ("新しい4つ", NEW4)):
        v, v2 = mean(V, u), mean(V2, u)
        q = pd.concat([Q[s] for s in u])
        a = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        rows.append(dict(形=k, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 勝率=r(100 * (q.g > 0).mean(), 1), 月ごとのt=r(tstat(v)), 安定度=r(a[0], 3), 二〇二一から二三年=r(a[1]), 二〇二四から二六年=r(a[2]), 費用2倍=r(a[3], 3), でたらめの95点=r(np.quantile(Z[k], .95)), 一年パーセント=r(6 * v.mean()), 落ち込みパーセント=r(.5 * L.maxdd(v)), raw=a, p95=np.quantile(Z[k], .95), g=q.g.mean(), t=tstat(v)))
    b, n4 = rows[0], rows[2]
    l = [n4["g"] > 0 and n4["t"] >= 1.5, b["raw"][0] >= 1 and min(b["raw"][1:]) >= .5 and b["raw"][0] > b["p95"], np.median(near) >= .5]
    ans = "★（仮）" if all(l) else "△" if l[0] and l[2] and b["raw"][0] >= .5 and b["raw"][3] >= 0 else "S&P500 とナスダック100だけの△のまま" if not l[0] else "×"
    D = pd.DataFrame(rows).drop(columns=["raw", "p95", "g", "t"])
    D.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(D.T.to_string(header=False))
    print("近い形18通りの真ん中", r(np.median(near)), "　幅", r(min(near)), "〜", r(max(near)))
    print("線", "".join("○" if x else "×" for x in l), "　答え", ans)
    E = []
    for s, (nm, c, h) in SIX.items():
        q, v = Q[s], V[s]
        E.append(dict(指数=nm, 回数=len(q), 一回パーセント=r(100 * q.g.mean(), 3), 勝率=r(100 * (q.g > 0).mean(), 1), 安定度=r(stab(v)), 二〇二一から二三年=r(stab(v[24:60])), 二〇二四から二六年=r(stab(v[60:])), 一番の負け=r(100 * q.g.min(), 1), その日=str(q.t0[q.g.idxmin()])[:10], 近い形の真ん中=r(np.median([stab(one(s, (n, lo, ma, False))[0][120:]) for n in (2, 3, 4) for lo in (10, 15, 20) for ma in (3, 5)]))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(E.to_string(index=False))
    C = pd.DataFrame({SIX[s][0]: V[s] for s in SIX}).corr().round(2)
    C.to_csv(os.path.join(OUT, "corr.csv"))
    print(C.to_string())
    H = []
    for dh, late in ((0, 0), (3, 0), (6, 0), (9, 0), (12, 0), (0, 1)):
        x = {s: one(s, dh=dh, late=late)[0][120:] for s in SIX}
        H.append(dict(時刻="1日おくれ" if late else f"日本時間{9 + dh}時", 六つ=r(stab(mean(x, list(SIX)))), 二つ=r(stab(mean(x, OLD2))), 新しい4つ=r(stab(mean(x, NEW4)))))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "times.csv"), index=False)
    print(H.to_string(index=False))
    Y = pd.DataFrame({k: [.5 * mean(V, u)[12 * i:12 * i + 12].sum() for i in range(8)] for k, u in (("6つ", list(SIX)), ("2つ", OLD2), ("新しい4つ", NEW4))}, index=range(2019, 2027)).round(2)
    Y.to_csv(os.path.join(OUT, "years.csv"))
    print(Y.to_string())
    A = np.load(A144)[:, 24:]                                            # オススメの形：144通り × 95か月（1R＝1%）
    G = []
    for k, x in (("なし", np.zeros(95)), ("S&P500 だけ（量1）", V["GSPC"] / 2), ("2つの指数（量1）", mean(V, OLD2) ), ("6つの指数（合わせて量1）", mean(V, list(SIX))), ("6つの指数（合わせて量2）", 2 * mean(V, list(SIX))), ("6つの指数（1つずつ量1）", sum(V.values()) / 2)):
        z = A + x
        s = np.array([stab(q) for q in z])
        G.append(dict(足すもの=k, 見込み=r(np.median(s)), 二〇二一年から=r(np.median([stab(q[24:]) for q in z])), 二〇二四年から=r(np.median([stab(q[60:]) for q in z])), 一年パーセント=r(12 * z.mean(), 1), 落ち込みパーセント=r(np.median([L.maxdd(q) for q in z]), 1), 上がった通り=int((s > np.array([stab(q) for q in A])).sum())))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "mix.csv"), index=False)
    print(G.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
