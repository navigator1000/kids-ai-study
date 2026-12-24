#!/usr/bin/env python3
"""オススメの形と「仲値の後の売り」の量（第46部、2026-12-24）。計画書 research/mix_size.md。

使い方：python3 -I -W ignore project/tools/mx_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> <2010〜2016年の1分足> check|run
"""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OLD, CMD = sys.argv[7], sys.argv[8]
sys.argv = sys.argv[:7] + ["x"]
import al_lab as AL                                                      # noqa: E402

AF, G, Y = AL.AF, AL.G, AL.Y
OUT = os.path.join(HERE, "..", "research", "mix_size")
CAP, N, NOW = AL.CAP, AL.N, 161.53
A, B, STOP, SLIP = 54, 80, 30.0, 2.0
LOT, FEE = (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0), (0.9, 1.3, 1.6, 2.0, 2.5)
r4 = AL.r4


def trades():
    """2010〜2026年の1回ずつ：日・今の値段に直した pips（費用の前、損切りなし・あり）"""
    L = []
    for md, a, b in ((OLD, dt.date(2010, 1, 1), dt.date(2016, 12, 31)), (AF.MD, G.D0, dt.date(2026, 11, 30))):
        AF.MD = md
        F = sorted(dt.date.fromisoformat(f[7:17]) for f in os.listdir(md) if f.endswith(".bi5"))
        D = F if md == OLD else [d for d in AF.want(a, b) if d in set(F)]    # 古い方は、ゴトー日だけを取ってある
        assert D and a <= D[0] and D[-1] <= b
        P, _ = AF.load(D)
        k = 100 * NOW / P[:, A]                                          # 1円の動きが、今の値段で何 pips か
        g = (P[:, A] - P[:, B]) * k
        x = np.nanmax((AF.highs(D, A, B) - P[:, [A]]) * k[:, None], 1)
        L.append(pd.DataFrame(dict(d=pd.to_datetime(D), g=g, s=np.where(x >= STOP, -STOP - SLIP, g), hit=x >= STOP)))
    T = pd.concat(L, ignore_index=True)
    assert T.d.is_monotonic_increasing and T.d.is_unique
    return T


def table(T, col="s", y0=2010, y1=2025):
    """年 × 12か月の、pips の合計と回数"""
    z = T[(T.d.dt.year >= y0) & (T.d.dt.year <= y1)]
    k = (z.d.dt.year - y0) * 12 + z.d.dt.month - 1
    n = (y1 - y0 + 1) * 12
    return np.bincount(k, z[col], n).reshape(-1, 12), np.bincount(k, minlength=n).reshape(-1, 12)


class Year:
    def __init__(self, T, col="s", y0=2010, y1=2025):
        self.d = AL.Draw()
        self.rb = Y.A[self.d.i[:, None], self.d.m] * CAP / 100           # 1R＝1% の時の円
        self.g, self.n = table(T, col, y0, y1)
        self.k = np.random.default_rng(46).integers(0, len(self.g), N)

    def look(self, lot, fee, base=1.0):
        y = base * self.rb + lot * 1000 * (self.g - fee * self.n)[self.k]    # 1ロット＝1pips で1,000円
        s, c = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
        dd = (np.maximum.accumulate(c, 1) - c).max(1)
        return dict(真ん中の円=round(np.median(s), -2), 悪い方から5パーセントの円=round(np.quantile(s, .05), -2), マイナスで終わる見込み=r4(100 * (s < 0).mean()), 落ち込みの真ん中パーセント=r4(100 * np.median(dd) / CAP, 2), 落ち込みが10パーセントを超える見込み=r4(100 * (dd > .1 * CAP).mean()), p=(s < 0).mean(), dd=np.median(dd) / CAP, m=np.median(s))


def show(z):
    return {k: v for k, v in z.items() if k not in ("p", "dd", "m")}


def check():
    T = trades()
    print("回数", len(T), T.d.iloc[0].date(), T.d.iloc[-1].date(), "　損切りにかかった回", int(T.hit.sum()))
    o, n = T[T.d < "2017"], T[T.d >= "2017"]
    for nm, z in (("2010〜2016年", o), ("2017〜2026年", n)):
        assert len(z) in (495, 700)
        print(nm, len(z), "回　今の値段で", r4(z.g.mean(), 2), "pips、損切りあり", r4(z.s.mean(), 2), "、t", r4(G.tval(z.g), 2), "　いちばん悪い回", r4(z.g.min()), r4(z.s.min()))
    y = Year(T)
    a = y.look(0, 1.6)
    print("オススメの形だけ", show(a), "（第30部は5.3万円・25.7%）")
    assert abs(a["マイナスで終わる見込み"] - 25.7) < 0.2
    # 数え直し：1つ目の年を、部品を使わずに
    q, lot, fee = 0, 0.3, 1.6
    yr = 2010 + int(y.k[q])
    s = sum(lot * 1000 * (w - fee) for d, w in zip(T.d, T.s) if d.year == yr) + sum(Y.A[y.d.i[q], m] * CAP / 100 for m in y.d.m[q])
    v = y.rb[q].sum() + lot * 1000 * (y.g - fee * y.n)[y.k[q]].sum()
    print("数え直し", round(s, 4), round(v, 4), "　引いた年", yr)
    assert abs(s - v) < 1e-6
    m = np.bincount((T.d.dt.year - 2010) * 12 + T.d.dt.month - 1, T.s, 17 * 12)[9 * 12:9 * 12 + 95]
    c = [np.corrcoef(m, p[24:])[0, 1] for p in Y.A]
    print("月ごとの相関（2019年1月〜2026年11月、144通りの真ん中と幅）", r4(np.median(c), 2), r4(min(c), 2), r4(max(c), 2))


def run():
    os.makedirs(OUT, exist_ok=True)
    T = trades()
    y = Year(T)
    z0, rows, prev, fit = y.look(0, 1.6), [], None, 0.0
    prev = z0
    ok = True
    for lot in LOT:
        z = y.look(lot, 1.6)
        l = (STOP * lot * 1000 <= .01 * CAP, z["dd"] - z0["dd"] < .01, z["p"] < prev["p"])
        ok = ok and all(l)
        if ok:
            fit = lot
        rows.append(dict(ロット=lot, 損切りで減る円=round(STOP * lot * 1000), **show(z), 線="".join("○" if q else "×" for q in l)))
        prev = z
    R = pd.DataFrame([dict(ロット=0, 損切りで減る円=0, **show(z0), 線="")] + rows)
    R.to_csv(os.path.join(OUT, "lots.csv"), index=False)
    print("往復1.6pips、オススメの形は1R＝1%\n", R.to_string(index=False), "\n合う量：", fit, "ロット")
    C = []
    for f in FEE:
        for lot in (0.1, 0.2, 0.3, 0.5):
            z = y.look(lot, f)
            C.append(dict(往復の費用=f, ロット=lot, **show(z), 足す値打ち="○" if z["m"] - z0["m"] >= 10_000 and z["p"] < z0["p"] else "×"))
    C = pd.DataFrame(C)
    C.to_csv(os.path.join(OUT, "fee.csv"), index=False)
    print(C.to_string(index=False))
    if fit:
        f = [q for q in np.arange(0.5, 5.01, .1) if (lambda z: z["m"] - z0["m"] >= 10_000 and z["p"] < z0["p"])(y.look(fit, q))]
        print("合う量で、足す値打ちが残る費用は、往復", r4(max(f)), "pips まで")
    h = y.look(0, 1.6, .5)
    M = [dict(オススメの形=f"1R＝{b}%", ロット=lot, **show(y.look(lot, 1.6, b))) for b in (0, .5, 1.0) for lot in (0, .1, .2, .3, .5) if b or lot]
    M = pd.DataFrame(M)
    M.to_csv(os.path.join(OUT, "matrix.csv"), index=False)
    print(M.to_string(index=False))
    E = []
    for nm, a in (("2010〜2025年（本筋）", {}), ("2010〜2016年だけ（見ていなかった年）", dict(y1=2016)), ("2017〜2025年だけ", dict(y0=2017)), ("本筋・損切りなし", dict(col="g"))):
        q = Year(T, **a)
        for lot in (.1, .3):
            E.append(dict(引く年=nm, ロット=lot, **show(q.look(lot, 1.6))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(E.to_string(index=False))
    g, n = table(T, y1=2026)
    W = pd.DataFrame(dict(年=range(2010, 2027), 回数=n.sum(1), 今の値段のpips=(g - 1.6 * n).sum(1).round(0), 点一ロットの円=((g - 1.6 * n).sum(1) * 100).round(-2)))
    W.to_csv(os.path.join(OUT, "each_year.csv"), index=False)
    print("仲値の後の売りだけ（往復1.6pips の後、今の値段に直して）\n", W.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
