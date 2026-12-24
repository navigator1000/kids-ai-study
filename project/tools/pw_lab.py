#!/usr/bin/env python3
"""論文に載っている株価指数の時間の癖2つ（第39部、2026-12-24）。計画書 research/paper_clock.md。

使い方：python3 -I -W ignore project/tools/pw_lab.py <指数の時間足> check|run <Yahoo の日足>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ff_lab as F                                                       # noqa: E402
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "paper_clock")
COST, SWAP, SETS = 0.0002, 0.079 / 365, 2000
r4, stab, tval, months, at = Q.r4, Q.stab, Q.tval, Q.months, F.at
IX = {"SP500": "GSPC", "NAS100": "NDX"}


# ------------------------------------------------------------ 1. 欧州が始まる1時間
def table():
    """1行＝平日。S&P500 の前の営業日の値動き、2つの指数の 0〜8時（ニューヨーク）と前の晩18〜23時の値段、ATR"""
    P = {k: F.index(k) for k in IX}
    O = P["SP500"][0]
    C = {}
    for d in pd.date_range("2016-12-01", "2026-11-30", freq="B"):
        c = O.get(at(d, 16))
        if c is not None and O.get(at(d, 10)) is not None:
            C[d] = c
    C = pd.Series(C)
    ret = C.pct_change()
    L = []
    for d in pd.date_range("2016-12-05", "2026-11-30", freq="B"):
        i = C.index.searchsorted(d) - 1
        if i < 1 or (d - C.index[i]).days > 4:
            continue
        r = dict(d=d, prev=ret.iloc[i])
        for k, (o, a) in P.items():
            r[k + "u"] = a.asof(C.index[i])
            for h in list(range(-6, 0)) + list(range(0, 9)):
                r[k, h] = o.get(at(d, h))
        L.append(r)
    return pd.DataFrame(L).set_index("d").astype(float)


def euro(T, a=2, b=3, cut=0.0):
    ok = np.ones(len(T), bool) if cut is None else (T.prev < -cut).to_numpy() if cut else (T.prev < 0).to_numpy()
    g, R, c = [], [], []
    for k in IX:
        e, x, u = T[k, a], T[k, b], T[k, a] / T[k + "u"]
        g.append((x / e - 1).to_numpy())
        R.append(((x / e - 1) * u).to_numpy())
        c.append((COST * u).to_numpy())
    g, R, c = (np.mean(z, 0) for z in (g, R, c))
    ok = ok & np.isfinite(R)
    return T.index[ok], g[ok], R[ok], c[ok]


# ------------------------------------------------------------ 2. FOMC の周期
def cal(ix, days, lo=-1, hi=3):
    """平日で数えた、声明の日からの日数。lo〜hi（と10日ごと）に入る日が True。次の会合の lo 日目で数え直す"""
    B = pd.date_range("2016-12-01", "2027-02-01", freq="B")
    p = B.get_indexer(pd.DatetimeIndex(days))
    n = np.full(len(B), -99)
    for i, q in enumerate(p):
        z = p[i + 1] + lo if i + 1 < len(p) else len(B)
        n[q + lo:z] = np.arange(lo, z - q)
    s = pd.Series(n, B).reindex(ix)
    e = ((s - lo) % 10 <= hi - lo) & (s > -99)
    return s, e


def daily(nm):
    d = F.ohlc(nm)
    p = d.close.shift()
    d["atr"] = (np.maximum(d.high, p) - np.minimum(d.low, p)).rolling(14).mean()
    return d[d.index >= "2016-12-01"]


def hold(D, days, lo=-1, hi=3, names=("SP500", "NAS100"), mult=1.0):
    """偶数の週だけ持つ。月ごとの損益（1R＝0.5%）"""
    v = 0
    for k in names:
        d = D[k]
        _, e = cal(d.index, days, lo, hi)
        e = e.to_numpy()
        c, u = d.close.to_numpy(), (d.close / d.atr).to_numpy()
        g, w = np.zeros(len(d)), np.nan
        nights = np.r_[0, np.diff(d.index.to_numpy()).astype("timedelta64[D]").astype(int)]
        for i in range(1, len(d)):
            if e[i] and not e[i - 1]:                                    # 前の日の引けで買う。量はその時の ATR
                w, b = u[i - 1], c[i - 1]
                g[i] -= mult * COST * w
            if e[i]:
                g[i] += w * ((c[i] - c[i - 1]) / b - SWAP * nights[i])
        v = v + months(d.index, g) / len(names)
    return v


def check():
    T = table()
    print("平日", len(T), T.index[0].date(), T.index[-1].date(), "　前の日が下げ", int((T.prev < 0).sum()), "　2時と3時の値段がない日", int(T["SP500", 2].isna().sum()), int(T["SP500", 3].isna().sum()))
    # 部品を使わない数え直し（S&P500 の時間足のファイルから、17日おき）
    H = F.M.hours("USA500IDXUSD")
    ny = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("America/New_York")
    key = {(str(a.date()), a.hour): o for a, o in zip(ny, H.o)}
    days = [d for d in T.index if (str(d.date()), 2) in key][::17]
    A, B = T["SP500", 2].to_dict(), T["SP500", 3].to_dict()
    same = lambda x, y: abs(x - y) < 1e-9 or (np.isnan(x) and np.isnan(y))  # noqa: E731
    bad = sum(not same(key[str(d.date()), 2], A[d]) or not same(key.get((str(d.date()), 3), np.nan), B[d]) for d in days)
    print("値段の数え直し", len(days), "日、違い", bad)
    assert bad == 0
    y = F.ohlc("GSPC").close.pct_change()
    j = pd.concat([T.prev, y.shift().reindex(T.index)], axis=1).dropna()
    print("前の日の値動きと、Yahoo の S&P500 の終値の相関", r4(j.corr().iloc[0, 1], 3))
    D = {k: daily(v) for k, v in IX.items()}
    s, e = cal(D["SP500"].index, F.fomc())
    f = pd.DatetimeIndex(F.fomc())
    print("FOMC", len(f), "回、その日の番号が0", int((s.reindex(f) == 0).sum()), "　偶数の週の日", int(e.sum()), "　奇数の週の日", int(((s > -99) & ~e).sum()), "　番号の最大", int(s.max()))
    print("例：2024年1月31日の会合から、偶数の週に入る日", [str(x.date()) for x in e["2024-01-29":"2024-03-15"].index[e["2024-01-29":"2024-03-15"]]])


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, rows, near = np.random.default_rng(39), [], []
    T = table()
    t, g, R, c = euro(T)
    v, w = months(t, R - c), months(t, R - 2 * c)
    s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(w)]
    n = 100 * (g - COST)
    L1, old = n[t >= "2021-01-01"], n[t < "2021-01-01"]
    med = []
    for a in (1, 2):
        for b in (3, 4, 5):
            for cut, nm in ((0.0, "下げた日"), (0.005, "0.5%以上下げた日"), (None, "毎日")):
                q = euro(T, a, b, cut)
                med.append(stab(months(q[0], q[2] - q[3])))
                near.append(dict(形="1. 欧州が始まる1時間", 決まり=f"{a}時→{b}時・{nm}", 回数=int((q[0] >= "2019-01-01").sum()), 費用の前パーセント=r4(100 * q[1][q[0] >= "2019-01-01"].mean(), 4), 安定度=r4(med[-1])))
    X = [euro(T, a, a + 1) for a in (-6, -5, -4, -3, -2, -1, 0, 3, 4, 5, 6, 7)]
    Z = np.full((len(T), len(X)), np.nan)
    for j, q in enumerate(X):
        Z[T.index.get_indexer(q[0]), j] = q[2] - q[3]
    Z = Z[T.index.get_indexer(t)]
    F1 = []
    for _ in range(SETS):
        z = Z[np.arange(len(t)), rng.integers(0, len(X), len(t))]
        F1.append(stab(months(t, np.nan_to_num(z))))
    p95 = float(np.quantile(F1, .95))
    l = [L1.mean() > 0 and tval(L1) >= 2, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(med) >= .5]
    rows.append(dict(形="1. 欧州が始まる1時間", 線1=f"2021年から {len(L1)}回 {L1.mean():+.3f}%（t {tval(L1):.2f}）", 論文の期間=f"2017〜20年 {len(old)}回 {old.mean():+.3f}%（t {tval(old):.2f}）、費用の前 {old.mean() + 100 * COST:+.3f}%", 二〇一九年から=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95),
                     近い形の真ん中=r4(np.median(med)), 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
    D = {k: daily(q) for k, q in IX.items()}
    f = F.fomc()
    s, e = cal(D["SP500"].index, f)
    y = 100 * pd.concat([D[k].close.pct_change() for k in IX], axis=1).mean(axis=1)
    y = y[(y.index >= "2017-02-01")]
    e, s = e.reindex(y.index), s.reindex(y.index)
    A, B = y[e], y[(s > -99) & ~e]
    diff, se = A.mean() - B.mean(), np.sqrt(A.var(ddof=1) / len(A) + B.var(ddof=1) / len(B))
    v, w = hold(D, f), hold(D, f, mult=2)
    s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(w)]
    med = []
    for lo in (-2, -1, 0):
        for hi in (2, 3, 4):
            for nm, k in (("両方", ("SP500", "NAS100")), ("S&P500", ("SP500",)), ("ナスダック100", ("NAS100",))):
                med.append(stab(hold(D, f, lo, hi, k)))
                near.append(dict(形="2. FOMC の周期", 決まり=f"{lo}〜{hi}日目・{nm}", 回数="", 費用の前パーセント="", 安定度=r4(med[-1])))
    F2 = [stab(hold(D, [x + pd.offsets.BDay(k) for x in f])) for k in range(1, 31)]
    p95 = float(np.quantile(F2, .95))
    l = [diff > 0 and diff / se >= 2, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(med) >= .5]
    rows.append(dict(形="2. FOMC の周期", 線1=f"偶数の週 {A.mean():+.3f}%/日（{len(A)}日）、奇数の週 {B.mean():+.3f}%/日（{len(B)}日）、差 {diff:+.3f}%（t {diff / se:.2f}）", 論文の期間="", 二〇一九年から=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95),
                     近い形の真ん中=r4(np.median(med)), 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
    T2 = pd.DataFrame(rows)
    T2.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    for q in rows:
        print("\n".join(f"  {a}：{b}" for a, b in q.items()), "\n")
    W = [dict(週=nm, 日数=int(k.sum()), 一日パーセント=r4(y[k].mean(), 3), t値=r4(tval(y[k]))) for nm, k in [(f"{10 * i // 5}週目（{-1 + 10 * i}〜{3 + 10 * i}日目）", s.between(-1 + 10 * i, 3 + 10 * i)) for i in range(4)] + [(f"{2 * i + 1}週目（{4 + 10 * i}〜{8 + 10 * i}日目）", s.between(4 + 10 * i, 8 + 10 * i)) for i in range(4)] if k.sum()]
    pd.DataFrame(W).to_csv(os.path.join(OUT, "weeks.csv"), index=False)
    print(pd.DataFrame(W).to_string(index=False))
    print("ずらした暦30通りの安定度", [r4(q) for q in F2])


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
