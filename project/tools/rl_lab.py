#!/usr/bin/env python3
"""持っているだけで減る先物を、売り続ける（第75部、2026-12-24）。計画書 research/roll_short.md。

使い方：python3 -I -W ignore project/tools/rl_lab.py <Yahoo の日足> <a144.npy> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
YD, A144, CMD = sys.argv[1:4]
sys.argv = ["x", YD, A144, "x"]
import bm_lab as BM                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "roll_short")
SET = dict(天然ガス=("UNG", "NGF"), 原油=("USO", "CLF"), ブレント=("BNO", "BZF"), ガソリン=("UGA", "RBF"), トウモロコシ=("CORN", "ZCF"), 小麦=("WEAT", "ZWF"), 大豆=("SOYB", "ZSF"), 砂糖=("CANE", "SBF"), 銅=("CPER", "HGF"))
COST, FEE, RISK = .004, .012, .005                                       # 毎月の往復、ETF の手数料（年）、1日の動きの大きさ
r4, stab, tval = BM.r4, BM.stab, BM.tval


class Mk:
    def __init__(self, nm):
        e, f = SET[nm]
        self.r = BM.excess(e) + FEE / 252                                # 先物そのものの値動き（短期金利を引いたもの）
        self.x = (1 + self.r).cumprod()
        fr = BM.yahoo(f, False)
        fr = fr[fr > 0].reindex(self.r.index).ffill()
        self.roll = np.log(self.x).diff(60) - np.log(fr).diff(60)        # 60日の、乗りかえの損（マイナス）か得（プラス）
        self.sd = self.r.rolling(20).std()
        self.ma = self.x.rolling(100).mean()

    def months(self, rule, mult=1.0):
        """月ごとの損益（資金に対する割合）と、日ごとの損益。月の最初の営業日の引けで決め、次の月の最初の営業日の引けまで"""
        ix = self.r.index
        k = np.where(ix.month != np.r_[-1, ix.month[:-1]])[0]            # 月の最初の営業日
        out, day = {}, np.zeros(len(ix))
        for a, b in zip(k, np.r_[k[1:], len(ix) - 1]):
            p = pd.Period(ix[a], "M")
            q = rule(self, a)
            if not (np.isfinite(self.sd.iloc[a]) and np.isfinite(q)) or b <= a:
                out[p] = np.nan
                continue
            z = RISK / self.sd.iloc[a] * q
            path = self.x.iloc[a:b + 1].to_numpy() / self.x.iloc[a] - 1
            day[a + 1:b + 1] = z * np.diff(path)
            out[p] = z * path[-1] - abs(z) * COST * mult
        return pd.Series(out), pd.Series(day, ix)


def a_(m, i):
    return -1.0


def b_(m, i):
    v = m.roll.iloc[i]
    return np.nan if np.isnan(v) else -1.0 if v < 0 else 0.0


def c_(m, i):
    v = m.ma.iloc[i]
    return np.nan if np.isnan(v) else -1.0 if m.x.iloc[i] < v else 0.0


def d_(m, i):
    v = m.roll.iloc[i]
    return np.nan if np.isnan(v) else -1.0 if v < 0 else 1.0


def forms(mult=1.0):
    ng = Mk("天然ガス")
    F = {n: ng.months(f, mult) for n, f in (("A 天然ガスをいつも売る", a_), ("B 損が出ている時だけ売る", b_), ("C 100日平均の下だけ売る", c_))}
    q = [Mk(n).months(d_, mult) for n in SET]
    m = pd.concat([x[0] for x in q], axis=1)
    m = m[m.notna().sum(1) >= 6]
    day = pd.concat([x[1] for x in q], axis=1).fillna(0).mean(1)
    F["D 9商品、損は売り・得は買い"] = (m.mean(1), day[day.index >= str(m.index[0])])
    return F


def cut(v, a, b):
    return v[(v.index >= pd.Period(a, "M")) & (v.index <= pd.Period(b, "M"))]


def dd(v):
    e = np.r_[0, np.cumsum(np.nan_to_num(v))]
    return float((np.maximum.accumulate(e) - e).max())


def check():
    m = Mk("天然ガス")
    raw = BM.yahoo("UNG")
    print("UNG：", raw.index[0].date(), r4(raw.iloc[0], 1), "→", raw.index[-1].date(), r4(raw.iloc[-1], 2), f"（{100 * (raw.iloc[-1] / raw.iloc[0] - 1):.1f}%）　先物そのものの年の平均", r4(100 * m.r.mean() * 252, 1), "%")
    # 素直な数え直し
    v, _ = m.months(b_)
    p, rf, fr = raw, BM.yahoo("IRX", False), BM.yahoo("NGF", False)
    ix = list(p.index)
    x = [1.0]
    for i in range(1, len(ix)):
        g = rf[rf.index <= ix[i]].iloc[-1]
        x.append(x[-1] * (p.iloc[i] / p.iloc[i - 1] - g / 100 * (ix[i] - ix[i - 1]).days / 360 + FEE / 252))
    x = pd.Series(x, p.index)
    bad = n = 0
    for y in (2009, 2014, 2018, 2022, 2026):
        for mo in (1, 4, 7, 10):
            d0 = [t for t in ix if (t.year, t.month) == (y, mo)][0]
            y2, m2 = (y, mo + 1) if mo < 12 else (y + 1, 1)
            d1 = [t for t in ix if (t.year, t.month) == (y2, m2)][0]
            i = ix.index(d0)
            sd = np.std([x.iloc[j] / x.iloc[j - 1] - 1 for j in range(i - 19, i + 1)], ddof=1)
            f = lambda t: fr[(fr.index <= t) & (fr > 0)].iloc[-1]        # noqa: E731
            ro = np.log(x.iloc[i] / x.iloc[i - 60]) - np.log(f(ix[i]) / f(ix[i - 60]))
            z = -RISK / sd if ro < 0 else 0.0
            w = z * (x[d1] / x[d0] - 1) - abs(z) * COST
            n += 1
            bad += abs(w - v[pd.Period(year=y, month=mo, freq="M")]) > 1e-9
    print("月の成績の数え直し", n, "回、違い", bad)
    assert bad == 0
    for nm in SET:
        k = Mk(nm)
        print(nm, k.r.index[0].date(), "〜　乗りかえの損が出ていた日の割合", r4(100 * (k.roll.dropna() < 0).mean(), 0), "%")


def run():
    os.makedirs(OUT, exist_ok=True)
    F, F2 = forms(), forms(2.0)
    A = np.load(A144)[:, 24:119]
    R, Y = [], {}
    for nm, (v, day) in F.items():
        w, w2 = cut(v, "2019-01", "2026-11"), cut(F2[nm][0], "2019-01", "2026-11")
        old = cut(v, "2007-01", "2018-12").dropna()
        s, a, b, c, o = stab(w), stab(cut(v, "2021-01", "2023-12")), stab(cut(v, "2024-01", "2026-11")), stab(w2), stab(old)
        mark = "★（仮）" if s >= 1 and min(a, b, c, o) >= .5 else "△" if s >= .5 and c >= 0 and o >= .3 else "×"
        x = w.fillna(0).to_numpy()
        q = [[stab(y), stab(y + y[:36].std() / x[:36].std() * x), stab(y[36:]), stab((y + y[:36].std() / x[:36].std() * x)[36:]), np.corrcoef(y, x)[0, 1]] for y in A]
        q = np.median(q, 0)
        dy = day[day.index >= "2007-06-01"]
        R.append(dict(形=nm, 判定=mark, 二〇一九年から=r4(s), 二一から二三=r4(a), 二四から二六=r4(b), 費用2倍=r4(c), 二〇一八年まで=r4(o), 数え始め=str(old.index[0]), 一年=r4(1200 * np.nanmean(w), 1), 落ち込み=r4(100 * dd(v.dropna().to_numpy()), 1), 一番悪い月=r4(100 * v.min(), 1), その月=str(v.idxmin()), 一番悪い日=r4(100 * dy.min(), 1), 足す=f"{q[0]:.2f}→{q[1]:.2f}", 足す2022=f"{q[2]:.2f}→{q[3]:.2f}", 相関=r4(q[4])))
        Y[nm] = {y: r4(100 * v[v.index.year == y].sum(), 1) for y in range(2008, 2027)}
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(R.T.to_string(header=False))
    Y = pd.DataFrame(Y).T
    Y.to_csv(os.path.join(OUT, "years.csv"))
    print("年ごと（1日の動き＝0.5%の量、%）\n", Y.to_string())
    E = []
    for nm in SET:
        v, _ = Mk(nm).months(a_)
        w, _ = Mk(nm).months(d_)
        E.append(dict(商品=nm, いつも売る_2018年まで=r4(stab(cut(v, "2007-01", "2018-12"))), いつも売る_2019年から=r4(stab(cut(v, "2019-01", "2026-11"))), 損は売り得は買い_2018年まで=r4(stab(cut(w, "2007-01", "2018-12"))), 損は売り得は買い_2019年から=r4(stab(cut(w, "2019-01", "2026-11")))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
