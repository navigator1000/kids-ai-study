#!/usr/bin/env python3
"""オススメの形の注文を、強いコインだけに出す（第76部、2026-12-24）。計画書 research/strong_coin.md。

使い方：python3 -I -W ignore project/tools/rk_lab.py <12銘柄の1時間足> <12時間足> <cache_bw> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, D12, BW, CMD = sys.argv[1:5]
sys.argv = ["x", BW, "x"]
import bo_lab as BL                                                      # noqa: E402
sys.argv = ["x", D12, BW, "x"]
import oc_lab as OC                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "strong_coin")
ALL = ["BTC", "ETH"] + OC.NEW
LS = (14, 7, 28)
r4, stab, tval, NM, M0 = BL.r4, OC.stab, OC.tval, 119, 24


def opens():
    """1時間足の始値（12銘柄、抜けは前の終値で埋める）"""
    D = {}
    for a in ALL:
        x = np.load(os.path.join(D1, a + ".npy"))
        d = pd.DataFrame(x[:, [1, 4]], index=pd.to_datetime(x[:, 0], unit="s"), columns=["o", "c"])
        ix = pd.date_range(d.index[0], "2026-11-30 23:00", freq="h")
        D[a] = d.o.reindex(ix).fillna(d.c.reindex(ix).ffill().shift())
    return pd.DataFrame(D)


def share(P, L):
    """上から数えた位置（0＝いちばん強い、1＝いちばん弱い）。まだ L 日たっていない銘柄は数えない"""
    r = P / P.shift(24 * L) - 1
    k = r.rank(axis=1, ascending=False, method="first") - 1
    n = r.notna().sum(axis=1)
    return k.div(n - 1, axis=0).where(n >= 6), r


def check():
    P = opens()
    S, r = share(P, 14)
    rng, bad = np.random.default_rng(76), 0
    raw = {a: {int(q[0]): q for q in np.load(os.path.join(D1, a + ".npy"))} for a in ALL}
    n = 0
    for t in rng.choice(P.index[P.index >= "2019-02-01"], 300, replace=False):
        t = pd.Timestamp(t)
        s = int((t - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1))
        v = {a: raw[a][s][1] / raw[a][s - 14 * 86400][1] - 1 for a in ALL if s in raw[a] and s - 14 * 86400 in raw[a]}
        if len(v) != r.loc[t].notna().sum():                             # 抜けた足の時は、埋めた値段を使っているので飛ばす
            continue
        o = sorted(v, key=lambda a: -v[a])
        n += 1
        bad += any(abs(o.index(a) / (len(o) - 1) - S.loc[t, a]) > 1e-12 for a in v)
    print("強さの順番の数え直し", n, "回、違い", bad)
    assert bad == 0 and n > 250
    X = OC.rows("BTC", OC.settings(), OC.load(["BTC"]), OC.BTC_COST, OC.BTC_SWAP)
    print("BTC の取引", len(X), "　2つの間の比べは、14日の上げ幅が大きいほう")


def run():
    os.makedirs(OUT, exist_ok=True)
    P = opens()
    F, Q = OC.load(OC.NEW), OC.settings()
    X = pd.concat([(lambda T: T[T.m >= OC.first(F, a)])(OC.rows(a, Q, F)) for a in OC.NEW], ignore_index=True)
    t = pd.DatetimeIndex(X.d) + pd.to_timedelta(X.回, unit="h")
    A, ok = [], []
    for L in LS:
        S, _ = share(P, L)
        s = S.stack()
        q = s.reindex(pd.MultiIndex.from_arrays([t, X.coin])).to_numpy()
        up = np.where(X.向き > 0, q < .5, q > .5)
        z = np.isfinite(q)
        g = X.gross.to_numpy()
        slot = pd.factorize(t)[0]

        def dif(w):
            """同じ回ごとに、強い側の平均 − 弱い側の平均。両方いる回だけ"""
            d = pd.DataFrame(dict(k=slot[w], u=up[w], g=g[w])).groupby(["k", "u"]).g.mean().unstack()
            return (d[True] - d[False]).dropna()
        y = X.d.dt.year.to_numpy()
        a, b, c = dif(z), dif(z & (y <= 2022)), dif(z & (y >= 2023))
        A.append(dict(日数=L, 強い側=f"{(z & up).sum()}回・{g[z & up].mean():+.3f}R", 弱い側=f"{(z & ~up).sum()}回・{g[z & ~up].mean():+.3f}R", 比べられた回=len(a), 差=r4(a.mean(), 3), t=r4(tval(a)), 差_2022年まで=r4(b.mean(), 3), 差_2023年から=r4(c.mean(), 3)))
        ok.append((a.mean(), tval(a), b.mean(), c.mean()))
        if L == 14:
            k = pd.cut(np.where(X.向き > 0, q, 1 - q), [-.01, .2, .4, .6, .8, 1.01], labels=["いちばん強い2割", "次", "まん中", "次の次", "いちばん弱い2割"])
            H = X.groupby(k, observed=True).gross.agg(["size", "mean"]).round(3)
            print("14日の強さの5つの組（費用の前）\n", H.to_string())
            H.to_csv(os.path.join(OUT, "fifth.csv"))
    A = pd.DataFrame(A)
    A.to_csv(os.path.join(OUT, "ten.csv"), index=False)
    print(A.to_string(index=False))
    l1 = [ok[0][0] > 0 and ok[0][1] >= 2 and ok[0][2] > 0 and ok[0][3] > 0, ok[1][0] > 0 and ok[2][0] > 0]
    print("段1の線", "".join("○" if x else "×" for x in l1))
    # 段2：BTC と ETH で、強いほうだけ
    r = (P[["BTC", "ETH"]] / P[["BTC", "ETH"]].shift(24 * 14) - 1)
    W = []
    for h in range(12):
        PP = BL.pair(h)
        for m in range(12):
            pk = {s: BL.picks(R, m) for s, (_, R) in PP.items()}
            m0 = max(M0, max(p[0][0] for p in pk.values()))
            T = pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in PP.items()], ignore_index=True)
            q = r.reindex(pd.DatetimeIndex(T.d) + pd.to_timedelta(T.s, unit="h"))
            btc = (q.BTC > q.ETH).to_numpy()
            st = np.where(T.side > 0, 1, -1) * np.where(T.coin == "BTC", 1, -1) * np.where(btc, 1, -1) > 0
            v, w = BL.months(T), BL.months(T[st])
            x = BL.months(T[~st])
            W.append(dict(始まり=h, 選び直し=m + 1, 元=stab(v[m0:]), 元_2022=stab(v[60:]), 強い=stab(w[m0:]), 強い_2022=stab(w[60:]), 弱い=stab(x[m0:]), 弱い_2022=stab(x[60:]), 元_年=24 * v[m0:].mean(), 強い_年=24 * w[m0:].mean() * v[m0:].std() / w[m0:].std(), 強い側のR=T.gross[st].mean(), 弱い側のR=T.gross[~st].mean()))
    W = pd.DataFrame(W)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = W.median()
    print("BTC と ETH の144通りの真ん中\n", md.drop(["始まり", "選び直し"]).round(3).to_string(), "\n上がった通り", int((W.強い > W.元).sum()))
    if all(l1):
        print("段2の線", "".join("○" if x else "×" for x in [md.強い - md.元 >= .1 and md.強い_2022 - md.元_2022 >= .1, md.強い_年 > md.元_年]))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
