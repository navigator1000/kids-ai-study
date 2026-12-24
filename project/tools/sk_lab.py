#!/usr/bin/env python3
"""オススメの形の持ち方：重なった時は休む・半分だけ先に利確する（第80部、2026-12-24）。計画書 research/stack.md。

使い方：python3 -I -W ignore project/tools/sk_lab.py <12銘柄の1時間足> <12時間足> <cache_bw> check|run
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, D12, BW, CMD = sys.argv[1:5]
sys.argv = ["x", D1, D12, BW, "x"]
import ew_lab as EW                                                      # noqa: E402
BL, OC = EW.BL, EW.OC

OUT = os.path.join(HERE, "..", "research", "stack")
r4, stab, NM, M0 = BL.r4, BL.stab, BL.NM, BL.M0
FORMS = {"元": ("", 0), "S1 重なったら休む": ("S", 0.0), "S2 重なったら半分": ("S", 0.5), "P1 1.0倍で半分利確": ("P", 1.0), "P2 1.5倍で半分利確": ("P", 1.5), "P3 2.0倍で半分利確": ("P", 2.0)}


def trades(P, r):
    """1つの組（始まりの時刻・選び直しの月）の取引。stack：注文を出す時に、前の回の2つが同じ向きで入ったままか"""
    T, F = {}, {}
    for s, (DD, R) in P.items():
        X = BL.legs(DD, BL.picks(R, r))
        n = len(DD["BTC"].o)
        f = {a: np.full(n, 999) for a in BL.COINS}
        sd = np.zeros(n)
        for a in BL.COINS:
            q = X[X.coin == a]
            f[a][q.i] = q.ein
            sd[q.i] = q.side
        T[s], F[s] = X, (np.maximum(f["BTC"], f["ETH"]), sd)
    h = min(P)
    for s, X in T.items():
        ot = h + 12 if s == h else h
        k = X.i.to_numpy() - (1 if s == h else 0)                        # 朝の回の前は、前の日の夜の回
        late, sd = F[ot]
        z = k >= 0
        X["dup"] = z & (late[np.maximum(k, 0)] < 48) & (sd[np.maximum(k, 0)] == X.side)
    return T


def walk(D, X, a, x=0.0):
    """15分ごとの損益（R）と、最後の R。x が正なら、その倍率の所で半分を利確"""
    i, e, A, s = X.i.to_numpy(), X.e.to_numpy(), D.atr[X.i], X.side.to_numpy(float)
    b, J = X.ein.to_numpy(), np.arange(96)[None]
    V = np.where(J >= b[:, None], s[:, None] * (D.C[i] - e[:, None]) / A[:, None], 0.0)
    q = np.full(len(i), 999)
    if x:
        t = (e + s * x * A)[:, None]
        hit = np.where(s[:, None] > 0, D.H[i] > t, D.L[i] < t) & (J > b[:, None])
        q = np.where(hit.any(1), hit.argmax(1), 999)
        V = np.where(J >= q[:, None], .5 * V + .5 * x, V)
    fee = BL.COST[a] * e / A
    ro = D.roll[i]
    sw = np.where((s > 0) & (b <= ro) & (ro < 96), BL.SW[a] * e / A, 0) * np.where(q <= ro, .5, 1.0)
    inc = np.diff(V, axis=1, prepend=0)
    k = np.arange(len(i))
    inc[k, b] -= fee
    inc[k, np.minimum(ro, 95)] -= sw
    return inc, V[:, -1] - fee - sw, V[:, -1], q


def account(P, T, form):
    """月ごとの R の合計（1回0.25）と、含み損も入れた資金の動き（1R＝1%、%）"""
    kind, x = FORMS[form]
    n = len(next(iter(P.values()))[0]["BTC"].o)
    eq, v, G = np.zeros((n + 2) * 96), np.zeros(NM), []
    for s, (DD, _) in P.items():
        for a in BL.COINS:
            X = T[s][T[s].coin == a]
            inc, net, gross, q = walk(DD[a], X, a, x if kind == "P" else 0.0)
            w = np.where(X.dup, x, 1.0) if kind == "S" else np.ones(len(X))
            v += np.bincount(X.m, net * w * .25, NM)[:NM]
            p = (X.i.to_numpy() * 96 + s * 4)[:, None] + np.arange(96)
            np.add.at(eq, p.ravel(), (inc * (.5 * w)[:, None]).ravel())
            G.append(pd.DataFrame(dict(m=X.m, dup=X.dup, net=net, gross=gross, w=w, hit=q < 999)))
    t0 = ((pd.Timestamp("2019-01-01") - next(iter(P.values()))[0]["BTC"].d[0]).days) * 96
    e = np.cumsum(eq[t0:])
    dd = float((np.maximum.accumulate(np.r_[0, e]) - np.r_[0, e]).max())
    return v, dd, float((e[96:] - e[:-96]).min()), pd.concat(G, ignore_index=True)


def ways(h):
    P = BL.pair(h)
    out = []
    for r in range(12):
        T = trades(P, r)
        for f in FORMS:
            v, dd, w24, G = account(P, T, f)
            m0 = max(M0, int(np.flatnonzero(v)[0]) if v.any() else M0)
            G = G[G.m >= M0]
            out.append(dict(始まり=h, 選び直し=r + 1, 形=f, 安定度=stab(v[m0:]), 二二年から=stab(v[60:]), 年=24 * v[m0:].mean(), 落ち込み=dd, 悪い24時間=w24, 重なり=float(G.dup.mean()), 重なりのR=float(G.gross[G.dup].mean()), ほかのR=float(G.gross[~G.dup].mean()), 平均R=float((G.gross * G.w).sum() / G.w.sum()), 利確に届いた=float(G.hit.mean())))
    return out


def ten():
    """見ていない10銘柄の、P1〜P3（費用の前の1回の平均）"""
    F, Q = OC.load(OC.NEW), OC.settings()
    R = []
    for a in OC.NEW:
        ix, o, h, l, c = EW.hourly(a)
        m1 = OC.first(F, a)
        for q in Q.itertuples():
            f = F[a, q.回]
            hit, g = OC.hits(f, q.線, q.平均, q.向き, q.日)
            i = np.where(hit & (f["y"] == q.年) & (f["m"] >= m1))[0]
            if not len(i):
                continue
            s = q.向き
            p0 = np.asarray(((pd.DatetimeIndex(f["d"][i]) + pd.Timedelta(hours=int(q.回))) - ix[0]) // pd.Timedelta(hours=1))
            J = p0[:, None] + np.arange(24)
            t = (h[J] >= g[i][:, None]) if s > 0 else (l[J] <= g[i][:, None])
            b = np.where(t.any(1), t.argmax(1), 0)
            gr = s * (f["c"][i] - g[i]) / f["atr"][i]
            d = dict(coin=a, y=q.年, 元=gr)
            for nm, (k, x) in FORMS.items():
                if k == "P":
                    u = (g[i] + s * x * f["atr"][i])[:, None]
                    z = ((h[J] > u) if s > 0 else (l[J] < u)) & (np.arange(24)[None] > b[:, None])
                    d[nm] = np.where(z.any(1), .5 * gr + .5 * x, gr)
            R.append(pd.DataFrame(d))
    return pd.concat(R, ignore_index=True)


def check():
    P = BL.pair(0)
    T = trades(P, 0)
    X = pd.concat(T.values())
    X = X[X.m >= M0]
    v, dd, w24, G = account(P, T, "元")
    print("元の形：取引", len(X), "（1842）　安定度", r4(stab(v[M0:]), 3), "（1.487前後）　含み損も入れた落ち込み", r4(dd, 1), "%　悪い24時間", r4(w24, 2), "%")
    assert len(X) == 1842
    # 1. 15分ごとの損益の合計が、取引の表と同じか
    for s, (DD, _) in P.items():
        for a in BL.COINS:
            q = T[s][T[s].coin == a]
            inc, net, _, _ = walk(DD[a], q, a)
            assert np.abs(net - q.net.to_numpy()).max() < 1e-9 and np.abs(inc.sum(1) - net).max() < 1e-9
    # 2. 重なりの印と、半分利確を、時刻から素直に数え直す
    A = pd.concat([x.assign(t0=pd.DatetimeIndex(x.d) + pd.Timedelta(hours=int(s)), s0=s) for s, x in T.items()], ignore_index=True)
    A["tin"] = A.t0 + pd.to_timedelta(A.ein * 15, unit="min")
    rng, bad, n = np.random.default_rng(80), 0, 0
    for j in rng.choice(len(A), 400, replace=False):
        q = A.iloc[j]
        z = A[(A.t0 == q.t0 - pd.Timedelta(hours=12)) & (A.tin < q.t0) & (A.side == q.side)]
        n += 1
        bad += (len(set(z.coin)) == 2) != q.dup
        D = P[q.s0][0][q.coin]
        for x in (1.0, 1.5, 2.0):
            half, i, at = None, int(q.i), D.atr[int(q.i)]
            for k in range(int(q.ein) + 1, 96):
                if (D.H[i, k] - (q.e + x * at) > 0) if q.side > 0 else (D.L[i, k] - (q.e - x * at) < 0):
                    half = k
                    break
            r = q.side * (D.C[i, 95] - q.e) / at
            r = r if half is None else .5 * r + .5 * x
            roll = D.roll[i]
            sw = BL.SW[q.coin] * q.e / at if q.side > 0 and q.ein <= roll < 96 else 0
            sw *= .5 if half is not None and half <= roll else 1
            one = A[(A.index == j)]
            net = walk(D, one, q.coin, x)[1][0]
            n += 1
            bad += abs(r - BL.COST[q.coin] * q.e / at - sw - net) > 1e-9
    print("重なりの印と半分利確の数え直し", n, "個、違い", bad)
    assert bad == 0
    # 3. 資金の動きの最後が、取引の合計と同じか
    s = float((X.net * .5).sum())
    P2 = {k: P[k] for k in P}
    e = account(P2, T, "元")
    print("取引の合計", r4(s, 6), "%、月の合計", r4(2 * e[0][M0:].sum(), 6), "%")
    assert abs(s - 2 * e[0][M0:].sum()) < 1e-9
    # 4. 休む形の合計：重なりの印を時刻から付け直して、その取引だけ抜く・半分にする
    A = A[A.m >= M0]
    al = pd.concat([x.assign(t0=pd.DatetimeIndex(x.d) + pd.Timedelta(hours=int(s))) for s, x in T.items()], ignore_index=True)
    al["tin"] = al.t0 + pd.to_timedelta(al.ein * 15, unit="min")
    ck = {(t, sd): set(z.coin) for (t, sd), z in al.assign(t1=al.t0 + pd.Timedelta(hours=12))[lambda z: z.tin < z.t1].groupby(["t1", "side"])}
    dup = np.array([len(ck.get((q.t0, q.side), ())) == 2 for q in A.itertuples()])
    for f, w in (("S1 重なったら休む", 0.0), ("S2 重なったら半分", 0.5)):
        got = 2 * account(P, T, f)[0][M0:].sum()
        want = float((A.net * np.where(dup, w, 1) * .5).sum())
        print(f, "合計", r4(got, 6), "%、数え直し", r4(want, 6), "%　重なった取引", int(dup.sum()))
        assert abs(got - want) < 1e-9
    Z = ten()
    print("10銘柄の取引", len(Z), "（7808）　元の平均", r4(Z.元.mean(), 4), "（0.092）")
    assert len(Z) == 7808


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(4) as pool:
        W = pd.DataFrame([x for q in pool.map(ways, range(12), 1) for x in q])
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    K = ["始まり", "選び直し"]
    B = W[W.形 == "元"].set_index(K)
    Z = ten()
    R = []
    for f in FORMS:
        q = W[W.形 == f].set_index(K).loc[B.index]
        d = dict(形=f, 安定度=r4(q.安定度.median()), 二二年から=r4(q.二二年から.median()), 上がった通り=int((q.安定度 > B.安定度).sum()), 年=r4(q.年.median(), 1), 落ち込み=r4(q.落ち込み.median(), 1), 悪い24時間=r4(q.悪い24時間.median(), 2), 平均R=r4(q.平均R.median(), 3))
        if f != "元":
            a, b = q.安定度.median() - B.安定度.median(), q.二二年から.median() - B.二二年から.median()
            l1 = a >= .05 and b >= .05 and d["上がった通り"] >= 100
            l2 = q.悪い24時間.median() >= .9 * B.悪い24時間.median()
            l3 = True if f[0] == "S" else Z[f].mean() >= .95 * Z.元.mean()
            d["十銘柄"] = "第65部 +0.002R と +0.096R" if f[0] == "S" else f"{Z.元.mean():+.3f}R → {Z[f].mean():+.3f}R"
            d["線"] = "".join("○" if x else "×" for x in (l1, l2, l3))
            d["答え"] = "候補" if l1 and l2 and l3 else "好みで" if (not l1) and l2 and l3 and min(a, b) >= -.05 else "×"
        R.append(d)
    R = pd.DataFrame(R).fillna("")
    R.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(R.to_string(index=False))
    print("重なる取引の割合", r4(100 * B.重なり.median(), 1), "%　重なった時の1回（費用の前）", r4(B.重なりのR.median(), 3), "R　ほか", r4(B.ほかのR.median(), 3), "R")
    for f in FORMS:
        if f[0] == "P":
            print(f, "利確に届いた割合", r4(100 * W[W.形 == f].利確に届いた.median(), 1), "%　10銘柄 2022年まで・2023年から", r4(Z[f][Z.y <= 2022].mean() - Z.元[Z.y <= 2022].mean(), 4), r4(Z[f][Z.y >= 2023].mean() - Z.元[Z.y >= 2023].mean(), 4))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
