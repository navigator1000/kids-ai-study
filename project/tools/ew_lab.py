#!/usr/bin/env python3
"""抜けた瞬間に入る・終値で確かめる・戻りを待つ（第70部、2026-12-24）。計画書 research/entry_way.md。

使い方：python3 -I -W ignore project/tools/ew_lab.py <12銘柄の1時間足> <12時間足> <cache_bw> check|run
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

OUT = os.path.join(HERE, "..", "research", "entry_way")
WAYS = ("元", "終値1時間", "終値4時間", "戻り0", "戻り0.1", "戻り0.25", "終値1時間＋戻り0")
r4, stab, tval, NM, M0 = BL.r4, OC.stab, OC.tval, 119, 24


def entry(O, H, L, C, i0, g, rng, s, way, n1):
    """1日ぶんの足（日 × 本数、n1：1時間の本数）と、触れた足の番号 i0 から、入る足の番号と値段。入らなければ -1。
    入る足の番号 j：その足の始まりから持つ（終値で入る時は、次の足の番号）"""
    N, W = C.shape
    k = np.arange(W)[None, :]
    out = lambda P: s * (P - g[:, None]) > 0                             # noqa: E731
    if way == "元":
        return i0.copy(), g.copy()
    on = i0 < W
    z = np.full(N, -1)
    e = np.full(N, np.nan)
    if way.startswith("終値"):
        step = n1 * (4 if "4時間" in way else 1)
        ends = (k % step == step - 1) & (k >= i0[:, None]) & (k < W - 1) & out(C) & on[:, None]
        hit = ends.any(1)
        j = ends.argmax(1)
        if "戻り" not in way:
            z[hit] = j[hit] + 1
            e[hit] = C[hit, j[hit]]
            return z, e
        start, line = np.where(hit, j + 1, W), g
    else:
        start = np.where(on, (i0 // n1 + 1) * n1, W)                     # 触れた1時間の、次の1時間から
        line = g - s * float(way[2:]) * rng
    with np.errstate(invalid="ignore"):
        t = ((L <= line[:, None]) if s > 0 else (H >= line[:, None])) & (k >= start[:, None])
    hit = t.any(1)
    j = t.argmax(1)
    z[hit] = j[hit]
    p = O[np.arange(N), np.minimum(j, W - 1)]
    e[hit] = (np.minimum(p, line) if s > 0 else np.maximum(p, line))[hit]                # 始値がもう指値より有利なら、始値で入る
    return z, e


_H = {}


def hourly(a):
    """1時間足を、抜けのない並びに"""
    if a not in _H:
        x = np.load(os.path.join(D1, a + ".npy"))
        ix = pd.date_range(pd.Timestamp(x[0, 0], unit="s").normalize() + pd.Timedelta(days=1), "2026-12-01 23:00", freq="h")
        d = pd.DataFrame(x[:, 1:5], index=pd.to_datetime(x[:, 0], unit="s"), columns=list("ohlc"))
        c = d.c.reindex(ix).ffill()
        _H[a] = (ix, *(d[k].reindex(ix).fillna(c.shift()).fillna(c).to_numpy() for k in "ohl"), c.to_numpy())
    return _H[a]


def ten(a, P, F):
    """10銘柄の1つ。元の取引（第62部と同じ日）ごとに、7つの入り方の R（費用とスワップの後）"""
    ix, o, h, l, c = hourly(a)
    out = []
    for q in P.itertuples():
        f = F[a, q.回]
        hit, g = OC.hits(f, q.線, q.平均, q.向き, q.日)
        i = np.where(hit & (f["y"] == q.年))[0]
        if not len(i):
            continue
        s = q.向き
        p0 = ((pd.DatetimeIndex(f["d"][i]) + pd.Timedelta(hours=int(q.回))) - ix[0]) // pd.Timedelta(hours=1)
        p0 = np.asarray(p0)
        J = p0[:, None] + np.arange(24)[None, :]
        O, H, L, C = o[J], h[J], l[J], c[J]
        g, rng, A = g[i], f["rng"][i], f["atr"][i]
        t = (H >= g[:, None]) if s > 0 else (L <= g[:, None])
        i0 = np.where(t.any(1), t.argmax(1), 999)
        T = pd.DataFrame(dict(coin=a, d=f["d"][i], 回=q.回, m=f["m"][i], i0=i0))
        for w in WAYS:
            z, e = entry(O, H, L, C, i0, g, rng, s, w, 1)
            if w == "元":
                z, e = np.where(z < 24, z, 0), g                         # 12時間足では触れていて1時間足では見つからない回があっても、元の成績はそのまま
            on = z >= 0
            r = np.zeros(len(i))
            gr = s * (f["c"][i] - e) / A
            fee = OC.COST * e / A
            sw = OC.SWAP * e / A if s > 0 else 0.0                       # 第62部と同じく、どの入り方でも1日分
            r[on] = (gr - fee - sw)[on]
            T[w], T[w + "_入"] = r, on
            T[w + "_前"] = np.where(on, gr, 0)
        out.append(T)
    return pd.concat(out, ignore_index=True)


def two(DD, pk, way):
    """BTC と ETH（15分足）。月の表"""
    v, n = np.zeros(NM), 0
    for b0, b1, st in pk:
        if st is None:
            continue
        s = st[2]
        for a in BL.COINS:
            D = DD[a]
            me, g = D.fill(st)
            z, e = entry(D.O, D.H, D.L, D.C, me, g, D.rng, s, way, 4)
            on = (z >= 0) & (me < 96) & (D.m >= b0) & (D.m < b1)
            i = np.where(on)[0]
            r = s * (D.c[i] - e[i]) / D.atr[i] - BL.COST[a] * e[i] / D.atr[i]
            r -= np.where((s > 0) & (z[i] <= D.roll[i]), BL.SW[a] * e[i] / D.atr[i], 0)
            v += np.bincount(D.m[i], r * .25, NM)[:NM]
            n += len(i)
    return v, n


def check():
    P, F = OC.settings(), OC.load(OC.NEW)
    n = d = 0
    for a in OC.NEW:
        T, X = ten(a, P, F), OC.rows(a, P, F)
        assert len(T) == len(X)
        d = max(d, np.abs(np.sort(T["元"]) - np.sort(X.net)).max())
        n += len(T)
        miss = int((T.i0 == 999).sum())
        if miss:
            print("  ", a, "1時間足で触れた足が見つからない回", miss)
    print("元の形：第62部と同じ取引", n, "（7,808＋数え始める前の回）　違いの最大", d)
    assert d < 1e-9
    v = sum(two(DD, BL.picks(R, 0), "元")[0] for DD, R in BL.pair(0).values())
    print("BTC と ETH の元の形", r4(stab(v[M0:]), 3), "（第63部は1.487）")
    assert abs(stab(v[M0:]) - 1.487) < .001
    # 1本ずつ順に見て数え直す
    rng, bad, cnt = np.random.default_rng(70), 0, 0
    DD, R = BL.pair(0)[0]
    pk = BL.picks(R, 0)
    st = pk[-2][2]
    st2 = (0.5, 0, -1, "なし")
    for stt in (st, st2):
        for a in BL.COINS:
            D = DD[a]
            me, g = D.fill(stt)
            s = stt[2]
            for way in WAYS[1:]:
                z, e = entry(D.O, D.H, D.L, D.C, me, g, D.rng, s, way, 4)
                for i in rng.choice(np.where(me < 96)[0], 60, replace=False):
                    pos, px, armed, line = -1, None, None, None
                    for j in range(96):
                        # 指値が先（この足の中で届くか）
                        if armed is not None and j >= armed:
                            if (D.L[i, j] <= line) if s > 0 else (D.H[i, j] >= line):
                                pos, px = j, (min(D.O[i, j], line) if s > 0 else max(D.O[i, j], line))
                                break
                        if j < me[i]:
                            continue
                        if way.startswith("終値"):
                            step = 16 if "4時間" in way else 4
                            if (j + 1) % step == 0 and j < 95 and s * (D.C[i, j] - g[i]) > 0 and armed is None:
                                if "戻り" in way:
                                    armed, line = j + 1, g[i]
                                else:
                                    pos, px = j + 1, D.C[i, j]
                                    break
                        elif armed is None and (j + 1) % 4 == 0:
                            armed, line = j + 1, g[i] - s * float(way[2:]) * D.rng[i]
                    cnt += 1
                    bad += pos != z[i] or (pos >= 0 and abs(px - e[i]) > 1e-9 * px)
    print("入り方の数え直し", cnt, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    P, F = OC.settings(), OC.load(OC.NEW)
    f0 = {a: OC.first(F, a) for a in OC.NEW}
    X = pd.concat([(lambda T: T[T.m >= f0[a]])(ten(a, P, F)) for a in OC.NEW], ignore_index=True)
    act = np.maximum(np.array([sum(f0[a] <= m for a in OC.NEW) for m in range(NM)], float), 1)
    mo = lambda c: (np.bincount(X.m, X[c] * .25, NM)[:NM] / act)[M0:]    # noqa: E731
    b = mo("元")
    A, keep = [], []
    for w in WAYS:
        v = mo(w)
        d = v - b
        on = X[w + "_入"]
        ok = w != "元" and tval(d) >= 1.5 and d[:48].mean() > 0 and d[48:].mean() > 0 and stab(v) - stab(b) >= .1
        keep += [w] if ok else []
        A.append(dict(入り方=w, 入った回=int(on.sum()), 入った割合=r4(100 * on.mean(), 0), 入った回の費用の前R=r4(X[w + "_前"][on].mean(), 3), 全部の回の費用の後R=r4(X[w].mean(), 3), 安定度=r4(stab(v)), 差のt="" if w == "元" else r4(tval(d)), 差_前半="" if w == "元" else r4(100 * d[:48].mean(), 1), 差_後半="" if w == "元" else r4(100 * d[48:].mean(), 1), 残る="○" if ok else ""))
    A = pd.DataFrame(A)
    A.to_csv(os.path.join(OUT, "ten.csv"), index=False)
    print("10銘柄（差の前半・後半は、月平均の100倍）\n", A.to_string(index=False))
    # 逃した回は、どんな回だったか
    B = []
    for w in WAYS[1:]:
        on = X[w + "_入"]
        B.append(dict(入り方=w, 入れた回の元の成績=r4(X["元_前"][on].mean(), 3), 逃した回の元の成績=r4(X["元_前"][~on].mean(), 3), 逃した割合=r4(100 * (~on).mean(), 0)))
    B = pd.DataFrame(B)
    B.to_csv(os.path.join(OUT, "missed.csv"), index=False)
    print("逃した回の、元の形での成績（費用の前 R）\n", B.to_string(index=False))
    W = []
    for h in range(12):
        PP = BL.pair(h)
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in PP.items()}
            m0 = max(M0, max(p[0][0] for p in pk.values()))
            q = dict(始まり=h, 選び直し=r + 1)
            for w in WAYS:
                t = [two(DD, pk[s], w) for s, (DD, _) in PP.items()]
                v = t[0][0] + t[1][0]
                q.update({w: stab(v[m0:]), w + "_2022": stab(v[60:]), w + "_年": 24 * v[m0:].mean(), w + "_回": t[0][1] + t[1][1]})
            W.append(q)
    W = pd.DataFrame(W)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = W.median(numeric_only=True)
    M = pd.DataFrame([dict(入り方=w, 真ん中=r4(md[w]), 二〇二二年から=r4(md[w + "_2022"]), 一年=r4(md[w + "_年"], 1), 取引=int(md[w + "_回"]), 上がった通り="" if w == "元" else int((W[w] > W["元"]).sum())) for w in WAYS])
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print("BTC と ETH の144通り\n", M.to_string(index=False))
    if not keep:
        print("段1で残ったもの：なし → ×")
    for w in keep:
        l = [md[w] - md["元"] >= .1 and md[w + "_2022"] - md["元_2022"] >= .1, (W[w] > W["元"]).sum() >= 100, md[w + "_年"] >= .9 * md["元_年"]]
        print("段1で残った", w, "　段2の線", "".join("○" if x else "×" for x in l))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
