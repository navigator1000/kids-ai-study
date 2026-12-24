#!/usr/bin/env python3
"""仲値の後の売りは、円の動きが小さい時期に休む（第85部、2026-12-24）。計画書 research/after_fix_vol.md。

使い方：python3 -I -W ignore project/tools/jv_lab.py <bf_lab.py の9つの場所> check|run <Yahoo の日足の置き場>
"""
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, YD = sys.argv[10], sys.argv[11]
sys.argv = [*sys.argv[:10], "x"]
import gs_lab as GS                                                      # noqa: E402
BF, stab, r4 = GS.BF, GS.stab, GS.r4
OUT = os.path.join(BF.RES, "after_fix_vol")
FEE, WARM, J19, N = 1.6, 100, GS.J19, 14


def tr14(D):
    p = D.close.shift()
    return 100 * (np.maximum(D.high, p) - np.minimum(D.low, p)).rolling(N).mean()


def yahoo():
    j = json.load(open(os.path.join(YD, "USDJPYX.json")))["chart"]["result"][0]
    q, t = j["indicators"]["quote"][0], pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Europe/London")
    D = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=t.normalize().tz_localize(None)).dropna()
    return tr14(D[~D.index.duplicated()])


def duka():
    """ドル円の1時間足から、ロンドンの日で作った日足の ATR(14)。2017年から"""
    DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R, H = [], BF._A[4]
    for f in sorted(os.listdir(H)):
        x = np.frombuffer(lzma.decompress(open(os.path.join(H, f), "rb").read()), DT)
        x = x[x["v"] > 0]
        R.append(pd.DataFrame(dict(t=pd.Timestamp(f[7:14] + "-01") + pd.to_timedelta(x["t"].astype(int), unit="s"), h=x["h"] / 1000, l=x["l"] / 1000, c=x["c"] / 1000)))
    H = pd.concat(R).set_index("t")
    d = H.index.tz_localize("UTC").tz_convert("Europe/London").tz_localize(None).normalize()
    K = H.groupby(d).agg(high=("h", "max"), low=("l", "min"), close=("c", "last"), n=("c", "size"))
    return tr14(K[(K.index.dayofweek < 5) & (K.n > 5)])


def at(A, d):
    """その日より前に終わった日足までの ATR"""
    return A.reindex(pd.DatetimeIndex(d) - pd.Timedelta(days=1), method="ffill").to_numpy()


def on(raw, atr, mult):
    """それまでの「もうけ ÷ ATR」だけで、回す日を決める"""
    g, a = np.cumsum(raw), np.cumsum(atr)
    b = np.r_[np.nan, (g / a)[:-1]]
    b[:WARM] = np.nan
    return np.nan_to_num(b * atr, nan=-9.0) >= mult * FEE, b


def table():
    T, P = GS.data()
    T["atr"] = at(yahoo(), T.d)
    assert np.isfinite(T.atr).all()
    return T, P


def check():
    T, P = table()
    d = at(duka(), T.d)
    z = np.isfinite(d) & (T.d >= "2017-02-01").to_numpy()
    print("ATR：Yahoo と Dukascopy の相関", r4(np.corrcoef(T.atr[z], d[z])[0, 1], 3), "　比の真ん中", r4(np.median(T.atr[z] / d[z]), 2), "　日の数", int(z.sum()))
    assert np.corrcoef(T.atr[z], d[z])[0, 1] > .95
    # 先を見ていないか：ある日から後のもうけと ATR を変えても、その日までの決めは同じ
    w, b = on(T.rs.to_numpy(), T.atr.to_numpy(), 2.0)
    r2, a2 = T.rs.to_numpy().copy(), T.atr.to_numpy().copy()
    r2[700:] *= -3
    a2[701:] *= 5
    w2, b2 = on(r2, a2, 2.0)
    assert (w[:701] == w2[:701]).all() and np.allclose(b[100:701], b2[100:701]) and not np.allclose(b[702:], b2[702:])
    # 数え直し：1回ずつ足していく
    g = a = 0.0
    bad = 0
    for i, (r, q) in enumerate(zip(T.rs, T.atr)):
        go = i >= WARM and g / a * q >= 2 * FEE
        bad += go != w[i]
        g, a = g + r, a + q
    print("1回ずつの数え直し", len(T), "回、違い", bad, "　後の値段を変えても、それまでの決めは同じ")
    assert bad == 0
    e = yahoo()
    i = T.d.iloc[600]
    k = e.index[e.index < i][-1]
    print("ATR は前の日までか：", i.date(), "の日に使ったのは", k.date(), r4(e[k], 1), "=", r4(T.atr.iloc[600], 1))
    assert abs(e[k] - T.atr.iloc[600]) < 1e-9


def run():
    os.makedirs(OUT, exist_ok=True)
    T, P = table()
    y, raw, a = T.d.dt.year.to_numpy(), T.rs.to_numpy(), T.atr.to_numpy()
    R = []
    for nm, w in (("2010〜2016年（見ていない）", y <= 2016), ("2017〜2021年", (y >= 2017) & (y <= 2021)), ("2022〜2026年11月", y >= 2022), ("全部", y > 0)):
        hi = a > np.median(a[w])
        x, z = raw[w & hi], raw[w & ~hi]
        q = np.polyfit(a[w], raw[w], 1)
        e = raw[w] - np.polyval(q, a[w])
        se = (e @ e / (w.sum() - 2) / ((a[w] - a[w].mean()) ** 2).sum()) ** .5
        R.append(dict(期間=nm, 真ん中のATR=r4(np.median(a[w]), 0), 大きい半分の回数=len(x), 大きい半分pips=r4(x.mean()), 小さい半分の回数=len(z), 小さい半分pips=r4(z.mean()), 差pips=r4(x.mean() - z.mean()), 差のt値=r4(GS.welch(x, z)), 傾き_ATR100pipsあたり=r4(100 * q[0]), 傾きのt値=r4(q[0] / se), 取れる割合=r4(raw[w].sum() / a[w].sum(), 4)))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "split.csv"), index=False)
    print(R.T.to_string(header=False))
    k = T.k.to_numpy()
    f = lambda w, fee: GS.months(k, raw - fee, w.astype(float))          # noqa: E731
    G, W = {}, []
    for m in (0, 1.0, 1.5, 2.0, 2.5, 3.0):
        w = np.ones(len(T), bool) if m == 0 else on(raw, a, m)[0]
        G[m] = w
        z = w & (y >= 2019)
        W.append(dict(形="休まない" if m == 0 else f"費用の{m:g}倍に足りない日は休む", **dict(zip(("二〇一九年から", "二一から二三年", "二四から二六年", "一位の窓", "費用2倍"), np.round(GS.st5(f(w, FEE), f(w, 2 * FEE)), 3))), 回数=int(z.sum()), 一回pips=r4((raw[z] - FEE).mean()),
                      回した月=len(np.unique(k[z])), 合計pips=r4((raw[z] - FEE).sum(), 0)))
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(W.T.to_string(header=False))
    w, b = on(raw, a, 2.0)
    Y = pd.DataFrame([dict(年=q, ゴトー日=int((y == q).sum()), 回した日=int((w & (y == q)).sum()), ATRの平均=r4(a[y == q].mean(), 0), 取れる割合=r4(np.nanmean(b[y == q]), 4) if q > 2011 else "", 回す線のATR=r4(np.nanmean(2 * FEE / b[y == q]), 0) if q > 2011 else "",
                           全部pips=r4(raw[y == q].mean() - FEE), 回した分pips=r4((raw[w & (y == q)] - FEE).mean()) if (w & (y == q)).any() else "") for q in range(2010, 2027)])
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    s = np.flatnonzero(y >= 2019)
    F = []
    for h in range(1, len(s)):
        q = np.zeros(len(T), bool)
        q[s] = np.roll(w[s], h)
        F.append(stab(f(q, 2 * FEE)[J19:]))
    f95, me = np.quantile(F, .95), stab(f(w, 2 * FEE)[J19:])
    c, o = W.set_index("形"), R.iloc[0]
    m = c.loc["費用の2倍に足りない日は休む"]
    n1, n2 = c.loc["費用の1.5倍に足りない日は休む"].費用2倍, c.loc["費用の2.5倍に足りない日は休む"].費用2倍
    ln = [("1. 見ていない2010〜2016年で、ATR が大きい半分の方が大きい", f"{o.大きい半分pips:+} 対 {o.小さい半分pips:+}pips（t {o.差のt値}）", o.差pips > 0),
          ("2. 全部の年で傾きの t 値が2以上", R.iloc[3].傾きのt値, R.iloc[3].傾きのt値 >= 2),
          ("3. ★の決まり", f"2019年から{m.二〇一九年から:.2f}・2021〜23年{m.二一から二三年:.2f}・2024〜26年{m.二四から二六年:.2f}・費用2倍{m.費用2倍:.2f}", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5),
          ("4. 決めごとに頼らない（1.5倍・2.5倍、費用2倍）", f"{n1:.2f}・{n2:.2f}", min(n1, n2) >= .5),
          ("5. 休む時期をずらした形より良い（費用2倍）", f"{me:.3f} 対 95%点{f95:.3f}（上から{100 * (np.array(F) >= me).mean():.1f}%）", me > f95)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if v else "×") for p, q, v in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in ln:
        print("○" if q[2] else "×", q[0], "：", q[1])
    v = [q[2] for q in ln]
    print("答え：", "★（仮）" if all(v) else "使わない" if not v[0] else "△のまま")
    print("いまの割合", r4(raw.sum() / a.sum(), 4), "　いまの線（Yahoo の ATR）", r4(2 * FEE / (raw.sum() / a.sum()), 0), "pips　最後に見た ATR", r4(a[-1], 0))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
