#!/usr/bin/env python3
"""★どうしを組む：オススメの形＋BTC の急落買い（朝7時〜夜12時で終わる形）（第86部、2026-12-24）。計画書 research/two_stars.md。

使い方
  python3 -I -W ignore project/tools/ae_lab.py leg|legcheck <暗号> <金> <時間足> <1分足> <作る場所>    昼の急落買いの720通り・でたらめ・12月・昔の値段
  python3 -I -W ignore project/tools/ae_lab.py check|run <bf_lab.py の9つの場所> <leg で作った場所>
"""
import multiprocessing as mp
import os
import sys
import time

import numba as nb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
NFE = 240                                                                # 急落買いのでたらめの数（a のでたらめ5つずつと組んで1,200組）
OUT = os.path.join(HERE, "..", "research", "two_stars")
KIND = {"昼の形": (5, 7, 23, 1), "出口だけ夜中でもよい": (5, 7, 24, 0), "夕方6時〜夜11時だけ": (5, 18, 23, 1), "一日中・5分遅れ": (5, 0, 24, 0), "一日中・遅れなし（RL-BTC-3）": (0, 0, 24, 0)}      # 遅れ・始まり・終わり・24時に閉じる


@nb.njit(cache=True)
def sim2(k, u, can, gate, T, o, h, l, c, rr, HK, sl, tp, rx, dl):
    """sc8_lab.sim の買いだけ版。最長の時間 HK を合図ごとに変えられる"""
    n, free, m = len(o), 0, 0
    I, V, X, K = np.empty(len(k), np.int64), np.empty(len(k)), np.empty(len(k), np.int64), np.empty(len(k), np.int64)
    for j in range(len(k)):
        q = k[j]
        i = q + 1 + dl
        if i < free or i + 61 >= n or not can[q + 1] or u[q] < gate or T[i] - T[q] != 1 + dl:
            continue
        e, w = o[i], u[q]
        r, t = 0.0, i
        while True:
            a = o[t] / e - 1
            if t > i and (T[t] - T[i] >= HK[j] or (sl > 0 and a <= -sl * w) or (tp > 0 and a >= tp * w) or (rx == 1 and T[t] % 5 == 0 and rr[t] >= 50)):
                r, x = a, T[t]
                break
            if sl > 0 and l[t] / e - 1 <= -sl * w:
                r = -sl * w
                t += 1
                x = T[t - 1] + 1
                break
            if tp > 0 and h[t] / e - 1 > tp * w:
                r = tp * w
                t += 1
                x = T[t - 1] + 1
                break
            if t + 1 >= n or T[t + 1] - T[t] > 1:
                r = c[t] / e - 1
                t += 1
                x = T[t - 1] + 1
                break
            t += 1
        free = t
        I[m], V[m], X[m], K[m] = i, r, x, q
        m += 1
    return I[:m], V[:m], X[:m], K[:m]


def day(x, k, g, e, kind="昼の形", sh=0):
    """買いの合図 k を、起きている時間だけで回す。（入った分・値動き・持った分・合図の分）"""
    dl, lo, hi, cl = KIND[kind]
    if sh:
        k = np.sort((k + sh * S.DAY) % len(x["o"]))
    j = (k + 540) % 1440                                                 # 並びは世界時の0時から始まる
    k = k[(j >= 60 * lo) & (j < 60 * hi)]
    H = np.full(len(k), e[0], np.int64)
    if cl:
        H = np.minimum(H, 1440 - (k + 1 + dl + 540) % 1440)
    i, v, t, q = sim2(k, x["u"], x["can"], g, x["T"], x["o"], x["h"], x["l"], x["c"], x["rr"], H, float(e[1]), float(e[2]), e[3], dl)
    H = t - x["T"][i]
    return i, v - (x["nt"][np.minimum(i + H, len(x["nt"]) - 1)] - x["nt"][i]) * S.RATE["BTC"] / 360, H, q


def table(x, ks, e, kind, sh=0):
    """月ごとの [R, 量, 回数]。sc10_lab.table と同じ並び"""
    v = np.zeros((len(ks) * len(W.GB), 3, S.NM))
    for j, k in enumerate(ks):
        for n, g in enumerate(W.GB):
            i, r, *_ = day(x, k, g, e, kind, sh)
            for c, w in enumerate((r * x["w"][i], x["w"][i], np.ones(len(i)))):
                v[j * len(W.GB) + n, c] = np.bincount(x["mon"][i], weights=w, minlength=S.NM)
    return v


def imp():
    global W, S, M8, C, R
    sys.argv = ["x", *ARG[:4], "x"]
    import sc10_lab as W                                                 # noqa: E402
    S, M8, C, R = W.S, W.M8, W.C, W.R


def ready():
    global X, E, RSK
    X = W.fill(C.load("BTC"), "BTC")
    X["ln"] = [W.lines(X, h) for h in range(24)]
    E = W.exits()
    RSK = []
    for s5, s15 in M8.SHF:
        RSK.append([k[d > 0].astype(np.int64) for k, d in (M8.sig(X, tf, lo, s5 if tf == 5 else s15) for tf, lo in W.RS)])


ex = lambda z, b: M8.GRID[E[z, b]]                                       # noqa: E731


def tabs(v):
    """(引き金, 区切りか始まりの時, 出口) の、選ぶ時の表と、昼の形ほかの表"""
    p, z, e = v
    y, ks = (X, X["ln"][z]) if p == "線" else (M8.at(X, M8.SHF[z][0]), RSK[z])
    return v, dict({"選ぶ": W.table(y, ks, W.GB, e)}, **{n: table(y, ks, e, n) for n in KIND})


def past(P, bs):
    """毎年1月に知っている、いまの設定のぶれ（昼の形、費用の後）。直前24か月と、2017年9月からの全部の、大きい方。P：引き金ごとの (選んだ設定, 出口→表)"""
    s = np.full(10, np.nan)
    for y in range(2, 10):
        b = 12 * y
        n = max(j for j in range(len(bs) - 1) if bs[j] <= b)
        g = sum(net(t(bs[n]))[pk[n], S.M0:b].mean(0) if len(pk[n]) else np.zeros(b - S.M0) for pk, t in P) / 2
        s[y] = max(g[-24:].std(ddof=1), g.std(ddof=1))
    return s


CO = .000535
net = lambda v, m=1.0: v[:, 0] - m * CO * v[:, 1]                        # noqa: E731


def walk(sel, pay, bs, m=1.0):
    return W.follow(lambda b: net(sel(b)), lambda b: sel(b)[:, 2], lambda b: net(pay(b), m), 3, bs)


def fake(j):
    """合図を sh 日ずらして、選び直しからやり直す"""
    h, z, m = j % 12, j % 5, (j * 7) % 12 + 1
    sh = int(np.random.default_rng(8600 + j).integers(30, len(X["o"]) // S.DAY - 30))
    bs = R.anchors(m) + [S.NM]
    y = M8.at(X, M8.SHF[z][0])
    A, B = {}, {}
    for b in bs[:-1]:
        for D, q, ks, e in ((A, y, RSK[z], ex(z, b)), (B, X, X["ln"][h] + X["ln"][h + 12], ex(0, b))):
            if e not in D:
                D[e] = W.table(q, ks, W.GB, e, 0, sh), table(q, ks, e, "昼の形", sh)
    f = [walk(lambda b, D=D, z=q: D[ex(z, b)][0], lambda b, D=D, z=q: D[ex(z, b)][1], bs) for D, q in ((A, z), (B, 0))]
    return h, (f[0][0] + f[1][0]) / 2, past([(f[0][1], lambda b: A[ex(z, b)][1]), (f[1][1], lambda b: B[ex(0, b)][1])], bs)


def dec_x(out):
    """2026年10月20日〜12月23日の1分足"""
    t0 = M8.MN("2026-10-20")
    q = M8.klines("BTC", t0, M8.MN("2026-12-24"), os.path.join(out, "dec_BTC.npy"))
    x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
    x["ok"], x["v"], x["b"] = np.ones(len(q), bool), np.zeros(len(q)), np.zeros(len(q))
    x = M8.make(x)
    x["a"], x["nt"], x["i0"] = "BTC", W.nights_from(t0, len(q)), M8.MN("2026-12-01") - t0
    return x


def one_set(x, ks, js, e, kind, i0=0):
    """選んだ設定 js の、i0 分より後の取引。[(入った分, 費用の後の値動き, 量)]"""
    o = []
    for j in js:
        i, g, H, q = day(x, ks[j // len(W.GB)], W.GB[j % len(W.GB)], e, kind)
        z = i >= i0
        o.append(np.c_[i[z], g[z] - CO, x["w"][i[z]], H[z]])
    return o


def leg():
    out, t0 = ARG[4], time.time()
    os.makedirs(out, exist_ok=True)
    imp()
    ready()
    use = sorted({("RSI", z, ex(z, b)) for z in range(5) for b in range(S.M1, S.NM)} | {("線", h, ex(0, b)) for h in range(24) for b in range(S.M1, S.NM)}, key=str)
    with mp.get_context("fork").Pool(4) as p:
        T = dict(p.map(tabs, use, chunksize=2))
        print("表", len(use), "組まで", round(time.time() - t0), "秒", flush=True)
        F = p.map(fake, range(NFE), 1)
    print("でたらめまで", round(time.time() - t0), "秒", flush=True)
    xd = dec_x(out)
    ld = [W.lines(xd, h) for h in range(24)]
    rd = [[k[d > 0].astype(np.int64) for k, d in (M8.sig(xd, tf, lo, s5 if tf == 5 else s15) for tf, lo in W.RS)] for s5, s15 in M8.SHF]
    nk = list(KIND)
    A = {n: np.full((5, 12, 12, 3, 95), np.nan) for n in nk}             # 費用1倍・2倍・5倍
    SD, DEC = {n: np.full((5, 12, 12, 10), np.nan) for n in nk}, {n: np.full((5, 12, 12), np.nan) for n in nk}
    for m in range(1, 13):
        bs = R.anchors(m) + [S.NM]
        for n in nk:
            r, l = [], []
            for z in range(5):
                f = lambda k, z=z: (lambda b: T["RSI", z, ex(z, b)][k])      # noqa: E731
                q = [walk(f("選ぶ"), f(n), bs, u) for u in (1.0, 2.0, 5.0)]
                y = M8.at(xd, M8.SHF[z][0])
                r.append(([v[0] for v in q], q[0][1], f(n), sum((v[:, 1] * v[:, 2]).sum() for v in one_set(y, rd[z], q[0][1][-1], ex(z, bs[-2]), n, xd["i0"])) / 3))
            for h in range(12):
                f = lambda k, h=h: (lambda b: np.concatenate([T["線", h, ex(0, b)][k], T["線", h + 12, ex(0, b)][k]]))      # noqa: E731
                q = [walk(f("選ぶ"), f(n), bs, u) for u in (1.0, 2.0, 5.0)]
                l.append(([v[0] for v in q], q[0][1], f(n), sum((v[:, 1] * v[:, 2]).sum() for v in one_set(xd, ld[h] + ld[h + 12], q[0][1][-1], ex(0, bs[-2]), n, xd["i0"])) / 3))
            for z in range(5):
                for h in range(12):
                    A[n][z, h, m - 1] = (np.array(r[z][0]) + np.array(l[h][0])) / 2
                    SD[n][z, h, m - 1] = past([(r[z][1], r[z][2]), (l[h][1], l[h][2])], bs)
                    DEC[n][z, h, m - 1] = (r[z][3] + l[h][3]) / 2
                    if n == "昼の形" and (z, h, m) == (0, 0, 1):
                        PK = r[0][1], l[0][1]
    # 昔の BTC（2026年の設定）と、2019年からの本筋の1回の平均、円
    xo = W.oldx("BTC")
    lo = [k for h in (0, 12) for k in W.lines(xo, h)]
    ro = [k[d > 0].astype(np.int64) for k, d in (C.signal(xo, tf, 14, lv) for tf, lv in W.RS)]
    info = {}
    for n in nk:
        o = np.concatenate(one_set(xo, ro, PK[0][-1], ex(0, S.NM - 1), n) + one_set(xo, lo, PK[1][-1], ex(0, S.NM - 1), n))
        w = []
        for y in range(8):
            b, e = 24 + 12 * y, min(36 + 12 * y, S.NM)
            v = np.concatenate(one_set(X, RSK[0], PK[0][y], ex(0, b), n) + one_set(X, X["ln"][0] + X["ln"][12], PK[1][y], ex(0, b), n))
            mo = X["mon"][v[:, 0].astype(int)]
            z = (mo >= b) & (mo < e)
            w.append(np.c_[v[z], mo[z]])
        w = np.concatenate(w)
        t = lambda v, i: float(M8.G.tday(v[:, 1] * v[:, 2], i)[1])       # noqa: E731
        info[n] = [len(o), (o[:, 1] * o[:, 2]).mean(), t(o, o[:, 0] // S.DAY), len(w), (w[:, 1] * w[:, 2]).mean(), t(w, w[:, 0] // S.DAY), 100 * o[:, 1].mean(), 100 * w[:, 1].mean(), 100 * (w[:, 1] > 0).mean(), 100 * w[:, 1].min(), w[:, 3].mean()]
        if n == "昼の形":
            yen, tr = np.bincount(w[:, 4].astype(int) - 24, w[:, 1], 95), w
    np.savez(os.path.join(out, "day720.npz"), fh=np.array([f[0] for f in F]), fx=np.array([f[1] for f in F]), fs=np.array([f[2] for f in F]), yen=yen, tr=tr, info=np.array([info[n] for n in nk]), last=float(xd["o"][-1]),
             **{f"x{i}": A[n] for i, n in enumerate(nk)}, **{f"s{i}": SD[n] for i, n in enumerate(nk)}, **{f"d{i}": DEC[n] for i, n in enumerate(nk)})
    print("全部", round(time.time() - t0), "秒")


def legcheck():
    """部品の確かめ（成績は、もう知っている形だけ出す）"""
    imp()
    ready()
    n = 0
    for z in (0, 3):
        y = M8.at(X, M8.SHF[z][0])
        for k in (RSK[z][2], RSK[z][5], X["ln"][0][1]):
            for e in ((240, 0, 3, 1), (60, 0, 0, 0), (240, 5, 8, 1)):
                for dl in (0, 5):
                    a = M8.go(y, k, np.ones(len(k), np.int64), .004, e, dl)
                    b = sim2(k, y["u"], y["can"], .004, y["T"], y["o"], y["h"], y["l"], y["c"], y["rr"], np.full(len(k), e[0], np.int64), float(e[1]), float(e[2]), e[3], dl)
                    assert all(np.array_equal(p, q) for p, q in zip(a, b)) and len(a[0]) > 20
                    n += len(a[0])
    print("元の計算と、最長を変えられる計算が同じ：", n, "回の取引")
    # 昼の形を、素直な書き方で数え直す
    rng, bad, why = np.random.default_rng(86), 0, {}
    e, g, ks = (240, 0, 3, 1), .004, (RSK[0][5], X["ln"][12][1])
    for k in ks:
        i, v, H, q = day(X, k, g, e)
        o, h, r5 = X["o"], X["h"], X["rr"]
        for w in rng.permutation(len(i))[:150]:
            s, a = int(q[w]), int(i[w])
            jst = pd.Timestamp("2017-08-18 09:00") + pd.Timedelta(minutes=s)
            ent = pd.Timestamp("2017-08-18 09:00") + pd.Timedelta(minutes=a)
            assert 7 <= jst.hour < 23 and ent - jst == pd.Timedelta(minutes=6)
            end = min(a + 240, a + int((ent.normalize() + pd.Timedelta(days=1) - ent).total_seconds() // 60))
            t, res = a, None
            while res is None:
                if t > a and t >= end:
                    res = (o[t] / o[a] - 1, t, "24時か4時間")
                elif t > a and (o[t] / o[a] - 1 >= 3 * X["u"][s]):
                    res = (o[t] / o[a] - 1, t, "利確")
                elif t > a and t % 5 == 0 and r5[t] >= 50:
                    res = (o[t] / o[a] - 1, t, "RSI50")
                elif h[t] / o[a] - 1 > 3 * X["u"][s]:
                    res = (3 * X["u"][s], t + 1, "利確")
                else:
                    t += 1
            why[res[2]] = why.get(res[2], 0) + 1
            bad += abs(res[0] - v[w]) > 1e-12 or res[1] - a != H[w]
        c = pd.DatetimeIndex(pd.Timestamp("2017-08-18 09:00") + pd.to_timedelta(i + H, unit="min"))
        d = pd.DatetimeIndex(pd.Timestamp("2017-08-18 09:00") + pd.to_timedelta(i, unit="min"))
        assert (c <= d.normalize() + pd.Timedelta(days=1)).all()
    print("昼の形の数え直し", sum(why.values()), "回、違い", bad, "　出た理由", why, "　全部が24時までに終わる")
    assert bad == 0
    TB = {q: tabs(q)[1] for q in {("RSI", 0, ex(0, b)) for b in range(24, 119, 12)} | {("線", h, ex(0, b)) for h in (0, 12) for b in range(24, 119, 12)}}
    bs = R.anchors(1) + [S.NM]
    n = "一日中・遅れなし（RL-BTC-3）"
    a = walk(lambda b: TB["RSI", 0, ex(0, b)]["選ぶ"], lambda b: TB["RSI", 0, ex(0, b)][n], bs)
    b = walk(*(lambda b, k=k: np.concatenate([TB["線", 0, ex(0, b)][k], TB["線", 12, ex(0, b)][k]]) for k in ("選ぶ", n)), bs)
    print("RL-BTC-3 の安定度", S.r4(S.stab((a[0] + b[0]) / 2), 3), "（第10部は1.71）")
    assert abs(S.stab((a[0] + b[0]) / 2) - 1.71) < .006


# ---------------------------------------------------------------- 組み合わせ
SET = ("a", "e", "ae", "abce", "ace")


def load():
    global BF, Z, CUT
    sys.argv = ["x", *ARG[:9], CMD]
    import bf_lab as BF                                                  # noqa: E402
    BF.CMD = CMD
    Z = dict(np.load(os.path.join(ARG[9], "day720.npz")))
    G = BF.ready()
    q = Z["info"][0]
    CUT = dict(G["cut"], e=min(1.0, max(0.0, q[1] / q[4]), 1.45 / 1.71))
    return G


DEC = dict(a=-.364, b=1800.0, c=.076)                                    # 2026年12月（第82部・第83部と同じ数字）




def one(h):
    G = BF._G
    P = BF.BL.pair(h)
    b1, b2, *_ = G["b"]
    c1, c2, _ = G["c"]
    Sb, Sc = BF.trail(b1, 84), BF.trail(c1)
    rows, keep = [], []
    y = np.arange(24, 119) // 12
    for r in range(12):
        a1, a2, Sa = BF.rb(P, r)
        for z in range(5):
            for i, n in enumerate(KIND):
                e1, e2, e5 = Z[f"x{i}"][z, h, r]
                S = dict(a=Sa, b=Sb, c=Sc, e=Z[f"s{i}"][z, h, r])
                X1 = dict(a=a1, b=b1[84:], c=c1, e=np.r_[np.zeros(24), e1])
                X2 = dict(a=a2, b=b2[84:], c=c2, e=np.r_[np.zeros(24), e2])
                for q in SET if i == 0 else ("e", "ae"):
                    v = BF.blend(X1, S, q)
                    rows.append(dict(始まり=h, 月=r + 1, 区切り=z, 形=n, 組=q, **dict(zip(BF.NM_, BF.five(v, BF.blend(X2, S, q))))))
                    dec = sum((float(Z[f"d{i}"][z, h, r]) if k == "e" else DEC[k]) / S[k][9] for k in q)
                    u = BF.blend(X1, S, q, {k: -(1 - CUT[k]) * X1[k][24:].mean() for k in q})
                    rows.append(dict(始まり=h, 月=r + 1, 区切り=z, 形=n, 組=q + " 割り引き＋12月", **dict(zip(BF.NM_, [BF.stab(u[53:]), BF.stab(np.r_[u, dec]), BF.stab(u[24:60]), BF.stab(u[60:]), BF.stab(np.r_[v, dec])]))))
                if i == 0:
                    v5 = a1[24:] / Sa[y] - 0
                    keep.append((h, r, z, BF.blend(X1, S, "ae"), a1, e1, v5 + e5 / S["e"][y], BF.stab(e5)))
    rng, F = np.random.default_rng(8650 + h), []
    Rs = [q for _, q in P.values()]
    for w in np.flatnonzero(Z["fh"] == h):
        for _ in range(5):
            x, ps = np.zeros(119), np.zeros((10, 24))
            for q in Rs:
                for k in range(2, 10):
                    j = int(rng.integers(len(BF.BL.ST)))
                    x[12 * k:12 * k + 12] += q[j, 12 * k:12 * k + 12]
                    g = q[j, max(11, 12 * k - 24):12 * k]
                    ps[k, -len(g):] += g
            sa = np.array([np.nan, np.nan] + [ps[k][-min(24, 12 * k - 11):].std(ddof=1) for k in range(2, 10)])
            assert np.isfinite(sa[2:]).all() and (Z["fs"][w][2:] > 0).all(), (h, w)
            F.append([BF.stab(x[24:] / sa[y] + Z["fx"][w] / Z["fs"][w][y]), BF.stab(x[24:]), BF.stab(Z["fx"][w])])
    return rows, keep, F


def check():
    load()
    for i, n in enumerate(KIND):
        q = Z["info"][i]
        print(n, "：昔の BTC", int(q[0]), "回・1回", BF.r4(q[1], 3), "R（t", BF.r4(q[2], 1), "）　2019年から", int(q[3]), "回・1回", BF.r4(q[4], 3), "R（t", BF.r4(q[5], 1), "）")
        assert np.isfinite(Z[f"x{i}"]).all() and np.isfinite(Z[f"s{i}"][..., 2:]).all() and np.isfinite(Z[f"d{i}"]).all() and (Z[f"s{i}"][..., 2:] > 0).all()
    print("割り引き", {k: BF.r4(CUT[k], 2) for k in "ae"}, "　12月の e（R、720通りの真ん中と、朝9時・夜9時の1月）", BF.r4(np.median(Z["d0"]), 2), BF.r4(Z["d0"][0, 0, 0], 2), "　でたらめ", len(Z["fh"]))
    f = pd.read_csv(os.path.join(BF.RES, "wild_all", "fair.csv"))
    f = f[(f.形 == "RSI の買いだけ＋線") & (f.上位 == 3)].iloc[0]
    q = [np.median([BF.stab(v) for v in Z[f"x{i}"][..., 0, :].reshape(-1, 95)]) for i in (4, 3)]
    print("一日中の形の720通りの真ん中：遅れなし", BF.r4(q[0], 3), "・5分遅れ", BF.r4(q[1], 3), "（第10部は", f.真ん中, "・", f.五分遅れ, "）")
    assert abs(q[0] - f.真ん中) < .006 and abs(q[1] - f.五分遅れ) < .006
    # 組んだ成績を、部品を使わずに数え直す
    rows, keep, F = one(3)
    h, r, z, v, a1, e1, *_ = keep[17]
    _, _, sa = BF.rb(BF.BL.pair(h), r)
    bad = max(abs(a1[24 + i] / sa[(24 + i) // 12] + e1[i] / Z["s0"][z, h, r][(24 + i) // 12] - v[i]) for i in range(95))
    W2 = pd.read_csv(os.path.join(BF.OUT, "ways.csv"))
    W2 = W2[(W2.始まり == 3) & (W2.組 == "a")].sort_values("月").二〇一九年から.to_numpy()
    q = pd.DataFrame(rows)
    q = q[(q.組 == "a") & (q.区切り == 0)].sort_values("月").二〇一九年から.to_numpy()
    print("組んだ成績の数え直し、差の最大", f"{bad:.1e}", "　a だけの12通りと第82部の差の最大", f"{np.abs(q - W2).max():.1e}")
    assert bad < 1e-9 and np.abs(q - W2).max() < 1e-3


def run():
    G = load()
    r4 = BF.r4
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    A = pd.DataFrame([x for q in Q for x in q[0]])
    A[(A.形 == "昼の形")].round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    F = np.array([x for q in Q for x in q[2]])
    T = A.groupby(["形", "組"], sort=False)[list(BF.NM_)].median()
    T["一位を超えた数"] = A.groupby(["形", "組"]).一位の窓.apply(lambda v: int((v > 1.27).sum()))
    T.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print("720通りの真ん中（「割り引き＋12月」の行の費用2倍の列は、割り引かずに12月だけ足した2019年からの安定度）\n", T.round(2).to_string())
    f95 = np.quantile(F, .95, axis=0)
    print("でたらめ", len(F), "組の95%点（ae・a・e）", f95.round(2))
    m, D = T.loc[("昼の形", "ae")], T.loc["昼の形"]
    cut, best = D.loc["ae 割り引き＋12月"].二〇一九年から, max(D.loc["a"].二〇一九年から, D.loc["e"].二〇一九年から)
    ln = [("1. 1位と同じ物差しで1.27より上", r4(m.一位の窓, 3), m.一位の窓 > 1.27),
          ("2. ★の決まり", f"2019年から{r4(m.二〇一九年から)}・2021〜23年{r4(m.二一から二三年)}・2024〜26年{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめの95%点{r4(f95[0])}", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95[0]),
          ("3. 720通りの8割以上で1.27を超える", int(m.一位を超えた数), m.一位を超えた数 >= 576),
          ("4. 見ていないデータまで割り引き、2026年12月も足して1.0以上", r4(cut, 3), cut >= 1),
          ("5. 良い方の1つだけより0.1以上高い", f"{r4(m.二〇一九年から)} 対 {r4(best)}", m.二〇一九年から >= best + .1)]
    pd.DataFrame([dict(線=a, 数字=b, 判定="○" if c else "×") for a, b, c in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in ln:
        print("○" if q[2] else "×", q[0], "：", q[1])
    o = [q[2] for q in ln]
    print("答え：", "超えない" if not o[0] else "★（仮）のまま1位を超える" if all(o) else "1つだけで足りる" if all(o[:4]) else "1位を超えるが△")
    kp = [x for q in Q for x in q[1]]
    s = [x for x in kp if x[:3] == (0, 0, 0)][0]
    q = A[(A.形 == "昼の形") & (A.始まり == 0) & (A.月 == 1) & (A.区切り == 0)].set_index("組")[list(BF.NM_)]
    print("朝9時・夜9時、1月に選び直す形だけ\n", q.round(2).to_string())
    print("月ごとの相関 a と e", r4(np.median([np.corrcoef(x[4][24:], x[5])[0, 1] for x in kp])), "　費用5倍（e だけ5倍）：組", r4(np.median([BF.stab(x[6]) for x in kp])), "　e だけ", r4(np.median([x[7] for x in kp])))
    I = pd.DataFrame(Z["info"], index=list(KIND), columns=["昔の回数", "昔の1回R", "昔のt", "回数", "1回R", "t", "昔の1回パーセント", "1回パーセント", "勝率", "一番の負けパーセント", "持った分"]).round(3)
    I["12月のR（朝9時・夜9時の1月）"] = [r4(Z[f"d{i}"][0, 0, 0], 2) for i in range(len(KIND))]
    I["12月のR（真ん中）"] = [r4(np.median(Z[f"d{i}"]), 2) for i in range(len(KIND))]
    I.to_csv(os.path.join(OUT, "trades.csv"))
    print(I.T.to_string())
    Y = pd.DataFrame({n: [np.median([f(x)[12 * k:12 * k + 12].sum() for x in kp]) for k in range(8)] for n, f in (("a（1R＝1%、%）", lambda x: 2 * x[4][24:]), ("e（R）", lambda x: x[5]))}, index=range(2019, 2027)).round(2)
    # 97.5万円の1年：急落買いは6つの設定を0.01ロットずつ
    px = float(Z["last"]) * BF.L.YEN * .01
    u = 100 / BF.CAP
    ff, Dp = Z["yen"] * px * u, G["c"][2]
    Y["e（0.01ロットずつ、円）"] = [int(round((Z["yen"][12 * k:12 * k + 12].sum() * px), -2)) for k in range(8)]
    Y.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと\n", Y.to_string())
    print("BTC 0.01ロット", round(px), "円　e の1年（円、2019年から・2023年から）", round(Z["yen"].mean() * 12 * px), round(Z["yen"][48:].mean() * 12 * px), "　いちばん悪い月", round(Z["yen"].min() * px))
    u1 = .1 * float(BF.L.full_hourly("GSPC").c.iloc[-1]) * BF.L.YEN * u
    cc, bb = 2 * Dp.months(Dp.a, Dp.b, np.ones(len(Dp.a)))[24:] * u1, G["b"][0][84:][24:] * u
    rng, N = np.random.default_rng(860), 40000
    AA = np.array([2 * x[4][24:] for x in kp if x[2] == 0])
    i, s = rng.integers(0, len(AA), N), rng.integers(24, 93, (N, 4))     # 2021年1月から、続いた3か月を4つ
    mm = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    O = []
    for lab, g in (("数えたまま", lambda q: 1.0), ("間の値", lambda q: (1 + CUT[q]) / 2)):
        low = lambda x, q: x - (1 - g(q)) * (x[..., 24:].mean(-1, keepdims=True) if x.ndim > 1 else x[24:].mean())      # noqa: E731
        a_, b_, c_, e_ = low(AA, "a")[i[:, None], mm], low(bb, "b")[mm], low(cc, "c")[mm], low(ff, "e")[mm]
        for nm, y in (("a だけ（1R＝1%）", a_), ("a＋e 0.01ロットずつ", a_ + e_), ("a＋b 0.3＋c 0.3ロット", a_ + 3 * b_ + 3 * c_), ("a＋b 0.3＋c 0.3＋e 0.01ロットずつ", a_ + 3 * b_ + 3 * c_ + e_)):
            z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
            dd = (np.maximum.accumulate(q, 1) - q).max(1)
            O.append(dict(もうけ=lab, 回し方=nm, 一年の真ん中の円=round(np.median(z) * BF.CAP / 100, -2), 悪い方から5パーセントの円=round(np.quantile(z, .05) * BF.CAP / 100, -2), マイナスで終わる=r4(100 * (z < 0).mean(), 1), 落ち込みの真ん中の円=round(np.median(dd) * BF.CAP / 100, -2), 落ち込みの悪い方から5パーセントの円=round(np.quantile(dd, .95) * BF.CAP / 100, -2)))
    O = pd.DataFrame(O)
    O.to_csv(os.path.join(OUT, "year.csv"), index=False)
    print(O.to_string(index=False))


if __name__ == "__main__":
    dict(leg=leg, legcheck=legcheck, check=check, run=run)[CMD]()
