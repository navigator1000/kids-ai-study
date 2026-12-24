#!/usr/bin/env python3
"""コインベース・プレミアムを合図にする（第42部、2026-12-24）。計画書 research/coinbase_premium.md。

使い方：python3 -I -W ignore project/tools/cp_lab.py <Binance の15分足 BTC_15m.csv・ETH_15m.csv> <コインベースの1時間足 BTC.npy・ETH.npy> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import small_calc as Q                                                   # noqa: E402

OUT = os.path.join(HERE, "..", "research", "coinbase_premium")
BW, CB, CMD = sys.argv[1], sys.argv[2], sys.argv[3]
COST, SWAP, SETS, NM = {"BTC": 0.000535, "ETH": 0.001714}, {"BTC": 0.25 / 360, "ETH": 0.35 / 360}, 2000, 95
r4, stab, tval = Q.r4, Q.stab, Q.tval


def load(a):
    """Binance の1時間の終値・プレミアム（1時間ごと）と、日本時間9時で区切った日足"""
    d = pd.read_csv(os.path.join(BW, a + "_15m.csv"), parse_dates=["t"]).set_index("t")
    h = d.close.groupby(d.index.floor("h")).last()
    n = d.close.groupby(d.index.floor("h")).size()
    h = h[n == 4]
    x = np.load(os.path.join(CB, a + ".npy"))
    c = pd.Series(x[:, 4], index=pd.to_datetime(x[:, 0], unit="s"))
    p = (c / h - 1).dropna()
    D = d.groupby(d.index.normalize()).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), n=("open", "size"))
    q = D.close.shift()
    D["atr"] = (np.maximum(D.high, q) - np.minimum(D.low, q)).rolling(14).mean().shift(1)
    D["ma"] = D.close.rolling(200).mean().shift(1)
    return h, c, p, D


def daily(p, D, n=24):
    """その日の UTC 0時（日本時間9時）までの n 時間の平均"""
    s = p.reindex(pd.date_range(p.index[0], p.index[-1], freq="h")).rolling(n, min_periods=n // 2).mean()
    s.index = s.index + pd.Timedelta(hours=1)                            # 1時間足の終値は、足の終わりの時刻に分かる
    return s.reindex(D.index)


def zscore(P, n=90):
    m, s = P.shift(1).rolling(n, min_periods=n // 2).mean(), P.shift(1).rolling(n, min_periods=n // 2).std()
    return (P - m) / s


def streak(P):
    """前の日まで、同じ側が何日続いていたか（上は＋、下は−）"""
    v, out, k = np.sign(P.fillna(0).to_numpy()), np.zeros(len(P)), 0
    for i in range(len(v)):
        out[i] = k
        k = k + v[i] if v[i] != 0 and np.sign(k) in (0, v[i]) else v[i]
    return out


def signal(k, P, D, a=None):
    """k＝形。戻り値は、その朝9時の向き（−1・0・＋1）"""
    if k == 1:
        b = P.shift(1).rolling(a, min_periods=a // 2).mean() if a else 0 * P
        return np.sign(P - b).fillna(0).to_numpy()
    if k == 2:
        return np.where(zscore(P) >= (a or 2), 1, 0)
    if k == 3:
        s, n = streak(P), a or 14
        return np.where((s <= -n) & (P > 0), 1, np.where((s >= n) & (P < 0), -1, 0))
    return np.where((zscore(P) <= -(a or 2)) & (D.close.shift(1) < D.ma), 1, 0)


def follow(S, D, a, mult=1.0, long_only=False):
    """1の形：毎朝、向きを見直す。1日ごとの R と、その日の値動き"""
    o, u = D.open.to_numpy(), (D.open / D.atr).to_numpy()
    s = np.where(S > 0, 1.0, 0.0 if long_only else -1.0) * (S != 0)
    r = np.r_[o[1:] / o[:-1] - 1, np.nan]
    ch = np.abs(np.diff(np.r_[0.0, s])) / 2
    g = s * r - SWAP[a] * (s > 0) - mult * COST[a] * ch
    return g, g * u


def events(S, D, a, hold, mult=1.0):
    o, u = D.open.to_numpy(), (D.open / D.atr).to_numpy()
    T, free = [], 0
    for i in np.flatnonzero(S):
        if i < free or i + hold >= len(o) or not np.isfinite(u[i]):
            continue
        g = S[i] * (o[i + hold] / o[i] - 1) - SWAP[a] * hold * (S[i] > 0) - mult * COST[a]
        T.append((i, g, g * u[i]))
        free = i + hold
    return np.array(T).reshape(-1, 3)


def mon(ix, R):
    return Q.months(ix, np.nan_to_num(np.asarray(R, float)))


def check():
    for a in ("BTC", "ETH"):
        h, c, p, D = load(a)
        r, q = np.log(h).diff(), np.log(c).diff()
        C = {k: r4(r.corr(q.shift(k)), 3) for k in (-1, 0, 1)}
        print(a, "Binance", len(h), "時間、コインベース", len(c), "時間　両方", len(p), "　1時間の値動きの相関（ずらし−1・0・＋1時間）", C)
        z = pd.concat([r, q], axis=1).dropna()
        print("  年ごとの相関", {int(y): r4(v.corr().iloc[0, 1], 3) for y, v in z.groupby(z.index.year)}, "　差が3%より大きい時間", int((p.abs() > .03).sum()), "（年ごと", {int(y): int((v.abs() > .03).sum()) for y, v in p.groupby(p.index.year) if (v.abs() > .03).sum()}, "）")
        assert C[0] > 0.95 and C[0] > max(C[-1], C[1]) + 0.5
        P = daily(p, D)
        print("  年ごとのプレミアムの真ん中（%）", {int(y): r4(100 * v.median(), 3) for y, v in P.groupby(P.index.year)}, "　プラスの日", {int(y): r4(100 * (v > 0).mean(), 0) for y, v in P.dropna().groupby(P.dropna().index.year)})
        print("  日の数", int(P.notna().sum()), "　合図の回数", {k: int(np.count_nonzero(signal(k, P, D))) for k in (2, 3, 4)}, "　15分足が96本でない日", int((D.n != 96).sum()))
    # 部品を使わない数え直し：BTC の3の合図と、24時間の平均
    h, c, p, D = load("BTC")
    P = daily(p, D)
    S = signal(3, P, D)
    H, K = h.to_dict(), c.to_dict()
    bad = n = 0
    V = {}
    for d in D.index:
        w = [K[d - pd.Timedelta(hours=j)] / H[d - pd.Timedelta(hours=j)] - 1 for j in range(1, 25) if (d - pd.Timedelta(hours=j)) in K and (d - pd.Timedelta(hours=j)) in H]
        V[d] = np.mean(w) if len(w) >= 12 else np.nan
    days = list(D.index)
    for i in range(40, len(days)):
        v = [V[x] for x in days[i - 14:i]]
        s = 1 if V[days[i]] > 0 and all(x < 0 for x in v) else -1 if V[days[i]] < 0 and all(x > 0 for x in v) else 0
        n += 1
        bad += s != S[i]
    e = max(abs(V[d] - P[d]) for d in days if np.isfinite(V[d]) and np.isfinite(P[d]))
    print("数え直し：3の合図", n, "日、違い", bad, "　24時間の平均の最大の差", f"{e:.1e}")
    assert bad == 0 and e < 1e-12


NEAR = {1: [(n, b, lo) for n in (6, 24, 72) for b in (0, 30, 90) for lo in (False, True)], 2: [(z, d) for z in (1.5, 2, 2.5) for d in (1, 3, 7)], 3: [(n, d) for n in (7, 14, 21) for d in (3, 7, 14)], 4: [(z, d) for z in (1.5, 2, 2.5) for d in (3, 7, 14)]}
NMS = {1: "1. 符号", 2: "2. 急な跳ね上がり", 3: "3. 反転", 4: "4. 下げ相場の深いマイナス"}
HOLD = {2: 3, 3: 7, 4: 7}


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, rows, near = np.random.default_rng(42), [], []
    for a in ("BTC", "ETH"):
        h, c, p, D = load(a)
        P = daily(p, D)
        ix = D.index
        w = (ix >= "2017-12-01") & (ix < "2026-12-01")
        for k in (1, 2, 3, 4):
            S = signal(k, P, D, 30 if k == 1 else None)

            def go(S, mult=1.0, hold=HOLD.get(k), lo=False):
                if k == 1:
                    g, R = follow(S, D, a, mult, lo)
                    return ix, g, R
                T = events(S, D, a, hold, mult)
                return ix[T[:, 0].astype(int)], T[:, 1], T[:, 2]
            d, g, R = go(S)
            v, v2 = mon(d, R), mon(*(lambda q: (q[0], q[2]))(go(S, 2.0)))
            s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
            z = (d >= "2017-12-01") & (d < "2026-11-30") & np.isfinite(g)
            x, y = 100 * g[z], d[z]
            md = []
            for q in NEAR[k]:
                if k == 1:
                    e = go(signal(1, daily(p, D, q[0]), D, q[1]), lo=q[2])
                    lab = f"{q[0]}時間・もとの線{q[1] or '0'}{'日平均' if q[1] else ''}・{'買いだけ' if q[2] else '売り買い'}"
                else:
                    e = go(signal(k, P, D, q[0]), hold=q[1])
                    lab = f"線{q[0]}・{q[1]}日持つ"
                md.append(stab(mon(e[0], e[2])))
                near.append(dict(物=a, 形=NMS[k], 決まり=lab, 安定度=r4(md[-1])))
            F = []
            for _ in range(SETS if a == "BTC" else 300):
                e = go(np.roll(S, int(rng.integers(60, len(S) - 60))))
                F.append(stab(mon(e[0], e[2])))
            p95 = float(np.quantile(F, .95))
            o1, o2 = x[y < "2022-01-01"], x[y >= "2022-01-01"]
            l = [x.mean() > 0 and tval(x) >= 2.5 and o1.mean() > 0 and o2.mean() > 0, s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(md) >= .5]
            rows.append(dict(物=a, 形=NMS[k], 回数=len(x), 一回パーセント=r4(x.mean(), 3), t値=r4(tval(x)), 勝率=r4(100 * (x > 0).mean(), 1), 二〇二一年まで=r4(o1.mean(), 3), 二〇二二年から=r4(o2.mean(), 3), 二〇一九年から=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]),
                             でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(md)), 近い形の幅=f"{min(md):.2f}〜{max(md):.2f}", 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[0] and l[2] else "×"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(T.T.to_string(header=False))
    gate(rng)


def gate(rng):
    """5. オススメの形の絞り込み"""
    sys.argv = ["x", BW]
    import od_lab as O
    O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
    O.SW.PRECISE["on"] = True
    cost = dict(O.V.COST)
    S = {h: O.TL.Session(BW, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), cost) for h in (0, 12)}
    T = O.form_rows(S, BW, (0, 12), cost, ("遅れなし", 0, 0, "-"))
    st = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                   # noqa: E731
    base = st(O.months(T, "R"))
    assert abs(base - 1.475) < 0.001
    _, _, p, _ = load("BTC")
    s = p.reindex(pd.date_range(p.index[0], p.index[-1], freq="h"))
    m24, m30 = s.rolling(24, min_periods=12).mean(), s.rolling(720, min_periods=360).mean()
    x = m24 - m30
    x.index = x.index + pd.Timedelta(hours=1)
    k = pd.to_datetime(T.d) + pd.to_timedelta(T.h, unit="h")
    T["up"] = x.reindex(k).to_numpy() > 0
    t = T[T.trade]
    a, b = t.R[t.up], t.R[~t.up]
    df = a.mean() - b.mean()
    tv = df / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    h = [(t[z & t.up].R.mean() - t[z & ~t.up].R.mean()) for z in (t.d < "2023-01-01", t.d >= "2023-01-01")]
    on = st(O.months(T.assign(R=T.R.where(T.up, 0.0)), "R"))
    F, i = [], np.flatnonzero(T.trade)
    for _ in range(2000):
        z = np.zeros(len(T), bool)
        z[rng.choice(i, len(a), replace=False)] = True
        F.append(st(O.months(T.assign(R=T.R.where(z, 0.0)), "R")))
    p95 = float(np.quantile(F, .95))
    l = [df > 0 and tv >= 2, min(h) > 0, on >= base + 0.1 and on > p95]
    r = dict(上の時の取引=len(a), 上の時の一回R=r4(a.mean(), 3), 下の時の取引=len(b), 下の時の一回R=r4(b.mean(), 3), 差=r4(df, 3), t値=r4(tv), 二〇二二年までの差=r4(h[0], 3), 二〇二三年からの差=r4(h[1], 3), もとの安定度=r4(base), 上の時だけの安定度=r4(on), でたらめに休んだ95点=r4(p95), 線="".join("○" if q else "×" for q in l), 答え="足す値打ちあり" if all(l) else "足さない")
    pd.DataFrame([r]).to_csv(os.path.join(OUT, "gate.csv"), index=False)
    print("5. 絞り込み", r)


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
