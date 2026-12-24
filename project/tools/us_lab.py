#!/usr/bin/env python3
"""米国の大型株30社の押し目買い（第61部、2026-12-24）。計画書 research/us_stocks.md。

使い方：python3 -I -W ignore project/tools/us_lab.py <30社の日足> <指数> check|run   （<30社の日足> は Yahoo の JSON。GSPC.json も入れておく）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[3]
sys.argv = sys.argv[:3] + ["x+v"]
import ix_lab as L                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "us_stocks")
DOW = "HWM AXP BA BAC CAT CSCO CVX DD DIS GE HD HPQ IBM INTC JNJ JPM MDLZ KO MCD MMM MRK MSFT PFE PG T TRV RTX VZ WMT XOM".split()
FIX = {"MDLZ": "2012-10-02", "HWM": "2020-04-01"}                        # 切り出しが値段に直されていない朝
COST, SWAP = .002, L.SWAP
Y0, NM = 2010, 203                                                       # 2010年1月〜2026年11月
stab, tstat, r = L.stab, L.tstat, L.r
_D = {}


def day(s):
    if s not in _D:
        d = L.load(s).copy()
        if s in FIX:
            i = d.index.get_loc(pd.Timestamp(FIX[s]))
            d.iloc[:i] *= d.open.iloc[i] / d.close.iloc[i - 1]
        _D[s] = d
    return _D[s]


class Stock:
    def __init__(self, s, k="B"):
        d = day(s)
        self.s, self.d, self.o, self.t = s, d, d.open.to_numpy(), d.index
        tr = L.trades(d, k) + 1                                          # 印の次の日の寄り付き
        tr = tr[(tr[:, 1] < len(d))]
        self.tr = tr[d.index[tr[:, 0]] >= pd.Timestamp(f"{Y0}-01-01")]
        self.w = (d.close / L.atr(d)).shift(1).to_numpy()                # 前の日までの値幅
        self.m = np.asarray((d.index.year - Y0) * 12 + d.index.month - 1)
        self.dd = np.r_[0.0, np.diff(d.index.to_numpy()).astype("timedelta64[D]").astype(float)]
        g = L.load("GSPC").open.reindex(d.index).ffill().to_numpy()
        self.g = g

    def months(self, tr, cost=COST, swap=SWAP, base=False):
        """月の R。base：同じ日に S&P500 を持った時（費用なし、量は同じ）"""
        px, v = self.g if base else self.o, np.zeros(NM)
        for i, j in tr.tolist():
            a = np.diff(px[i:j + 1]) / px[i] - swap * self.dd[i + 1:j + 1] / 365
            a[0] -= cost
            m = self.m[i + 1:j + 1]
            z = (m >= 0) & (m < NM)
            np.add.at(v, m[z], self.w[i] * a[z])
        return v

    def each(self):
        i, j = self.tr.T
        q = (self.t[j] - self.t[i]).days.to_numpy()
        g = self.o[j] / self.o[i] - 1
        return pd.DataFrame(dict(s=self.s, t0=self.t[i], t1=self.t[j], raw=g, net=g - COST - SWAP * q / 365, idx=self.g[j] / self.g[i] - 1, w=self.w[i], days=q))

    def shifted(self, k):
        """取引を k 日（営業日）ずらす。終わりを超えたら2010年の初めへ回す"""
        lo = int(np.searchsorted(self.t, pd.Timestamp(f"{Y0}-01-04")))
        lo = max(lo, 15)
        n = len(self.t) - 1
        i, h = self.tr[:, 0], self.tr[:, 1] - self.tr[:, 0]
        a = lo + (i - lo + k) % (n - lo)
        return np.stack([a, np.minimum(a + h, n)], 1)


def check():
    bad = n = 0
    for s in DOW:
        S = Stock(s)
        d = S.d
        c, u, p, sig = d.close.to_numpy(), None, None, np.zeros(len(d), bool)
        for i in range(1, len(c)):
            g = c[i] - c[i - 1]
            up, dn = max(g, 0.0), max(-g, 0.0)
            u, p = (up, dn) if u is None else ((u + up) / 2, (p + dn) / 2)
            sig[i] = u + p > 0 and 100 * u / (u + p) < 10
        # 取引の並びを、1日ずつ見て作り直す
        out, i = [], 199
        while i < len(c) - 1:
            if sig[i]:
                j = i + 1
                while j < len(c) - 1 and not c[j] > c[j - 4:j + 1].mean():
                    j += 1
                if j + 1 < len(c) and d.index[i + 1] >= pd.Timestamp("2010-01-01"):
                    out.append((i + 1, j + 1))
                i = j
                if j == len(c) - 1:
                    break
                if not sig[j]:
                    i += 1
                continue
            i += 1
        have = [tuple(q) for q in S.tr.tolist()]
        n += len(out)
        bad += len(set(out) ^ set(have))
        e = S.each()
        v = sum(S.w[i] * (S.o[j] / S.o[i] - 1 - COST - SWAP * (S.t[j] - S.t[i]).days / 365) for i, j in out)
        assert abs(v - S.months(S.tr).sum()) < 1e-6 and abs(v - (e.w * e.net).sum()) < 1e-6, s
        g = pd.Series(S.o[1:] / c[:-1] - 1, d.index[1:])["2010":]
        assert g.abs().max() < .30, (s, g.abs().idxmax(), g.abs().max())
    print("取引の並びの作り直し", n, "回、違い", bad, "　一番早い取引", min(Stock(s).t[Stock(s).tr[0, 0]].date() for s in DOW))
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(61)
    S = {s: Stock(s) for s in DOW}
    E = pd.concat([x.each() for x in S.values()])
    k = np.maximum(sum(((x.m.min() <= np.arange(NM))).astype(float) for x in S.values()), 1)      # その月に値段のある会社の数
    avg = lambda f: sum(f(x) for x in S.values()) / k                    # noqa: E731
    v, v2 = avg(lambda x: x.months(x.tr)), avg(lambda x: x.months(x.tr, 2 * COST))
    ex = avg(lambda x: x.months(x.tr, 0, 0) - x.months(x.tr, 0, 0, True))
    i9 = 108
    F = [stab((avg(lambda x, q=int(rng.integers(20, 4200)): x.months(x.shifted(q))))[i9:]) for _ in range(500)]
    a = [stab(v[i9:]), stab(v[i9 + 24:i9 + 60]), stab(v[i9 + 60:]), stab(v2[i9:])]
    p95 = float(np.quantile(F, .95))
    l = [E.net.mean() > 0 and tstat(v) >= 2, (E.raw - E.idx).mean() > 0 and tstat(ex) >= 2, a[0] >= 1 and min(a[1:]) >= .5 and a[0] > p95]
    ans = "★（仮）" if all(l) else "△" if l[0] and l[1] and a[0] >= .5 and a[3] >= 0 else "×"
    R = dict(回数=len(E), 一回パーセント_費用の前=r(100 * E.raw.mean(), 3), 同じ日のSP500=r(100 * E.idx.mean(), 3), 費用の後=r(100 * E.net.mean(), 3), 勝率=r(100 * (E.net > 0).mean(), 1), 月ごとのt=r(tstat(v)), 株ごとの分=r(100 * (E.raw - E.idx).mean(), 3), 株ごとのt=r(tstat(ex)), 安定度=r(a[0], 3), 二一から二三=r(a[1]), 二四から二六=r(a[2]), 費用2倍=r(a[3], 3), でたらめの95点=r(p95), 二〇一〇から一八=r(stab(v[:i9])), 線="".join("○" if q else "×" for q in l), 答え=ans)
    print(R)
    pd.DataFrame([R]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    # 参考：5つの決まり
    g = L.load("GSPC")
    rows, IDX = [], None
    for q in "ABCDE":
        T = {s: Stock(s, q) for s in DOW}
        e = pd.concat([x.each() for x in T.values()])
        z = sum(x.months(x.tr) for x in T.values()) / k
        y = sum(x.months(x.tr, 0, 0) - x.months(x.tr, 0, 0, True) for x in T.values()) / k
        G = Stock.__new__(Stock)
        G.__dict__.update(s="GSPC", d=g, o=g.open.to_numpy(), t=g.index)
        t = L.trades(g, q) + 1
        t = t[t[:, 1] < len(g)]
        G.tr, G.w = t[g.index[t[:, 0]] >= pd.Timestamp(f"{Y0}-01-01")], (g.close / L.atr(g)).shift(1).to_numpy()
        G.m, G.dd, G.g = np.asarray((g.index.year - Y0) * 12 + g.index.month - 1), np.r_[0.0, np.diff(g.index.to_numpy()).astype("timedelta64[D]").astype(float)], g.open.to_numpy()
        u = G.months(G.tr, .0002)
        if q == "B":
            IDX = u
        rows.append(dict(決まり=q, 回数=len(e), 費用の前=r(100 * e.raw.mean(), 3), 費用の後=r(100 * e.net.mean(), 3), 株ごとの分=r(100 * (e.raw - e.idx).mean(), 3), 株ごとのt=r(tstat(y)), 全部の年の安定度=r(stab(z)), 二〇一九年から=r(stab(z[i9:])), 同じ決まりのSP500_全部の年=r(stab(u)), 同じ決まりのSP500_2019年から=r(stab(u[i9:])), 相関=r(np.corrcoef(z, u)[0, 1])))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "rules.csv"), index=False)
    print(D.to_string(index=False))
    C = E.groupby("s").agg(回数=("net", "size"), 費用の前=("raw", lambda x: r(100 * x.mean(), 2)), 費用の後=("net", lambda x: r(100 * x.mean(), 2)), 勝率=("net", lambda x: r(100 * (x > 0).mean(), 0)), 一番の負け=("net", lambda x: r(100 * x.min(), 1))).join((E.assign(x=E.raw - E.idx).groupby("s").x.mean() * 100).round(2).rename("株ごとの分")).sort_values("費用の後", ascending=False)
    C.to_csv(os.path.join(OUT, "stocks.csv"))
    print(C.to_string())
    Y = pd.DataFrame([dict(年=Y0 + i, 三十社=r(v[12 * i:12 * i + 12].sum(), 2), SP500=r(IDX[12 * i:12 * i + 12].sum(), 2), 株ごとの分=r(ex[12 * i:12 * i + 12].sum(), 2)) for i in range(17)])
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    print("S&P500 の押し目買いとの相関", r(np.corrcoef(v, IDX)[0, 1]), "　半分ずつの安定度", r(stab((v / v.std() + IDX / IDX.std())[i9:])), "　S&P500 だけ", r(stab(IDX[i9:])), "　費用が0なら", r(stab(avg(lambda x: x.months(x.tr, 0))[i9:])), "　往復0.1%なら", r(stab(avg(lambda x: x.months(x.tr, .001))[i9:])))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
