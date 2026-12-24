#!/usr/bin/env python3
"""水平線（レジサポ転換）とトレンドラインを13の市場で数える（第79部、2026-12-24）。計画書 research/hline.md。

使い方：python3 -I -W ignore project/tools/hl_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|run|more
"""
import itertools
import multiprocessing as mp
import os
import sys

import numba as nb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[11]
sys.argv = sys.argv[:11] + ["x"]
import sm_lab as SM                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "hline")
r4, TG, NM, LL = SM.r4, SM.TG, SM.NM, SM.LL
FORMS = list(itertools.product("ABCDE", (1, 4), (2, 3), ("利確2倍", "利確なし"), ("平均の向きだけ", "両方")))
NAME = {"A": "水平線の反発", "B": "水平線のブレイク", "C": "レジサポ転換", "D": "トレンドラインの反発", "E": "トレンドラインのブレイク"}
MAIN = ("C", 1, 2, "利確2倍", "平均の向きだけ")
W, LOOK, TOL, BACK = 5, 200, .25, 48
AGE = {"h": 200, "t": 100}


@nb.njit(cache=True)
def pivots(h, l, w):
    """山（+1）と谷（−1）：足の番号・値段・種類。同じ値が並んだ時は、最初の1本"""
    I, P, K = [], [], []
    for i in range(w, len(h) - w):
        top = bot = True
        for j in range(i - w, i + w + 1):
            if j < i:
                top &= h[j] < h[i]
                bot &= l[j] > l[i]
            elif j > i:
                top &= h[j] <= h[i]
                bot &= l[j] >= l[i]
        if top:
            I.append(i); P.append(h[i]); K.append(1)
        if bot:
            I.append(i); P.append(l[i]); K.append(-1)
    return np.array(I, np.int64), np.array(P, np.float64), np.array(K, np.int64)


@nb.njit(cache=True)
def flat(I, P, atr, need, w, look, tol, n):
    """水平線：分かった足・値段"""
    A, B = [], []
    for k in range(len(I)):
        c = I[k] + w
        if c >= n or not atr[c] > 0:
            continue
        s, m = P[k], 1
        for j in range(k - 1, -1, -1):
            if I[j] < I[k] - look:
                break
            if abs(P[j] - P[k]) <= tol * atr[c] + 1e-9 * P[k]:
                s += P[j]
                m += 1
        if m >= need:
            A.append(c); B.append(s / m)
    return np.array(A, np.int64), np.array(B, np.float64)


@nb.njit(cache=True)
def slope(I, P, K, c, atr, need, w, tol, n, g):
    """トレンドライン（g=+1 は切り上がる谷、−1 は切り下がる山）：分かった足・その足での線の値段・傾き"""
    A, B, S = [], [], []
    J = np.array([k for k in range(len(I)) if K[k] == -g], np.int64)
    for q in range(need - 1, len(J)):
        a, b, e = J[q - need + 1], J[q - need + 2], J[q]                 # 1つ目・2つ目・最後（2回なら b＝e）
        r = I[e] + w
        if r >= n or not atr[r] > 0 or I[b] <= I[a] or (P[b] - P[a]) * g <= 0:
            continue
        v = (P[b] - P[a]) / (I[b] - I[a])
        if need == 3:
            if I[e] <= I[b] or abs(P[a] + v * (I[e] - I[a]) - P[e]) > tol * atr[r] + 1e-9 * P[a]:
                continue
            v = (P[e] - P[a]) / (I[e] - I[a])
            if v * g <= 0:
                continue
        ok = True
        for t in range(I[a], r + 1):
            if (c[t] - (P[a] + v * (t - I[a]))) * g < -1e-9 * P[a]:
                ok = False
                break
        if ok:
            A.append(r); B.append(P[a] + v * (r - I[a])); S.append(v)
    return np.array(A, np.int64), np.array(B, np.float64), np.array(S, np.float64)


@nb.njit(cache=True)
def events(o, h, l, c, atr, A, B, S, G, kind, age, back):
    """線ごとに1回だけ：0 反発・1 ブレイク・2 抜けた後の戻り。戻り値 [足, 向き, 指値（すぐ入るなら NaN）, 損切り]"""
    R, n = [], len(c)
    for k in range(len(A)):
        i0, L0, v = A[k], B[k], S[k]
        s = (1 if c[i0] > L0 else -1) if G[k] == 0 else G[k]             # +1：線は下にある（支え）
        z = 1e-9 * abs(L0)                                              # 同じ値段とみなす幅
        if (c[i0] - L0) * s <= z:
            continue
        for j in range(i0 + 1, min(i0 + age + 1, n)):
            L = L0 + v * (j - i0)
            if kind == 0:
                if (l[j] <= L + z) if s > 0 else (h[j] >= L - z):
                    R.append((float(j - 1), float(s), L, L - s * atr[j - 1]))
                    break
            elif (c[j] - L) * s < -z:
                if kind == 1:
                    R.append((float(j), float(-s), np.nan, L + s * atr[j]))
                    break
                for q in range(j + 1, min(j + back + 1, n)):
                    M = L0 + v * (q - i0)
                    if (h[q] >= M - z) if s > 0 else (l[q] <= M + z):
                        R.append((float(q - 1), float(-s), M, M + s * atr[q - 1]))
                        break
                break
    return R


@nb.njit(cache=True)
def play(o, h, l, c, t, ma, mon, kh, q, two, trend, cost, swap, fx, wait, hold, nm):
    """第58部の sim と同じ数え方を、1つずつ順に見る形で速くしたもの（check で同じ答えかを確かめる）"""
    V, cnt, busy = np.zeros((3, nm)), 0, -1
    for z in range(len(q)):
        i, d, e, st = int(q[z, 0]), q[z, 1], q[z, 2], q[z, 4]
        if trend and not (c[i] - ma[i]) * d > 0:
            continue
        mk = np.isnan(e)
        if mk:
            e = o[i + 1]
        risk = (e - st) * d
        f = cost if fx else cost * e
        if not risk >= 10 * f or i < busy:
            continue
        b = -1
        for j in range(i + 1, i + 1 + wait):
            if mk or (l[j] <= e if d > 0 else h[j] >= e):
                b = j
                break
        if b < 0:
            busy = i + wait
            continue
        px = e if mk else (min(e, o[b]) if d > 0 else max(e, o[b]))
        T, x, y = e + 2 * risk * d, b + hold - 1, 0.0
        for j in range(b, b + hold):
            if (l[j] <= st) if d > 0 else (h[j] >= st):
                x, y = j, st if j == b else (min(st, o[j]) if d > 0 else max(st, o[j]))
                break
            if two and (j > b or mk) and ((h[j] >= T) if d > 0 else (l[j] <= T)):
                x, y = j, T if j == b else (max(T, o[j]) if d > 0 else min(T, o[j]))
                break
            y = c[j]
        busy = x
        g = (y - px) * d / risk
        fee, sw = f / risk, (swap * ((t[x] - t[b]) / 86400 + kh / 24) / 365 * e / risk if d > 0 else 0.0)
        m = mon[b]
        if 0 <= m < nm:
            V[0, m] += g
            V[1, m] += g - fee - sw
            V[2, m] += g - 2 * fee - sw
            cnt += 1
    return V, cnt


def fast(b, q, tp, trend, cost, swap, fx):
    return play(b.o, b.h, b.l, b.c, b.t, b.ma, np.asarray(b.m, np.int64), b.k, q, tp == "利確2倍", trend == "平均の向きだけ", cost, swap, fx, SM.WAIT, SM.HOLD, NM)


class Lines:
    """1つの市場・1つの足の線を全部"""
    def __init__(self, b):
        self.b = b
        n = len(b.c)
        I, P, K = pivots(b.h, b.l, W)
        self.L = {}
        for need in (2, 3):
            A, B = flat(I, P, b.atr, need, W, LOOK, TOL, n)
            self.L["h", need] = (A, B, np.zeros(len(A)), np.zeros(len(A), np.int64))
            q = [slope(I, P, K, b.c, b.atr, need, W, TOL, n, g) for g in (1, -1)]
            self.L["t", need] = tuple(np.concatenate([x[z] for x in q]) for z in range(3)) + (np.r_[np.ones(len(q[0][0]), np.int64), -np.ones(len(q[1][0]), np.int64)],)

    def find(self, pat, need, rng=None):
        b, z = self.b, "h" if pat in "ABC" else "t"
        A, B, S, G = self.L[z, need]
        if rng is not None:                                              # ずらした線
            B = B + rng.uniform(.5, 3, len(A)) * rng.choice([-1, 1], len(A)) * b.atr[A]
        R = events(b.o, b.h, b.l, b.c, b.atr, A, B, S, G, {"A": 0, "B": 1, "C": 2, "D": 0, "E": 1}[pat], AGE[z], BACK)
        q = np.array(R, float).reshape(-1, 4)
        q = np.column_stack([q[:, 0], q[:, 1], q[:, 2], q[:, 2], q[:, 3], b.c[q[:, 0].astype(int)] if len(q) else []])
        q = q[(q[:, 0] >= 200) & (q[:, 0] < len(b.c) - SM.WAIT - SM.HOLD - 2)]
        return q[np.argsort(q[:, 0], kind="stable")]


def market(a):
    """1つの市場の80通り。seeds の None は本物"""
    nm, seeds = a
    cost, swap, _ = TG[nm]
    fx = nm in LL.FXN
    B = {k: SM.Bars(nm, k) for k in (1, 4)}
    X = {k: Lines(B[k]) for k in B}
    R = []
    for sd in seeds:
        o, Q = [], {}
        for p, k, need, tp, tr in FORMS:
            if (p, k, need) not in Q:
                Q[p, k, need] = X[k].find(p, need, None if sd is None else np.random.default_rng([79, sd, k, need, "ABCDE".index(p)]))
            v, n = fast(B[k], Q[p, k, need], tp, tr, cost, swap, fx)
            o.append(np.r_[v.ravel(), n])
        R.append(o)
    return nm, np.array(R)


def fake_main(a):
    nm, seeds = a
    cost, swap, _ = TG[nm]
    p, k, need, tp, tr = MAIN
    b = SM.Bars(nm, k)
    X = Lines(b)
    return nm, np.array([fast(b, X.find(p, need, np.random.default_rng([790, s])), tp, tr, cost, swap, nm in LL.FXN)[0][1] for s in seeds])


def naive(b, pat, need, n):
    """線と合図を、素直な書き方で最初の n 本だけ数え直す"""
    h, l, c, atr = b.h[:n], b.l[:n], b.c[:n], b.atr[:n]
    pv = []
    for i in range(W, n - W):
        a, z = list(h[i - W:i]) + list(h[i + 1:i + W + 1]), list(l[i - W:i]) + list(l[i + 1:i + W + 1])
        if h[i] >= max(a) and h[i] > max(h[i - W:i]):
            pv.append((i, h[i], 1))
        if l[i] <= min(z) and l[i] < min(l[i - W:i]):
            pv.append((i, l[i], -1))
    L = []
    if pat in "ABC":
        for k, (i, p, _) in enumerate(pv):
            r = i + W
            if not atr[r] > 0:
                continue
            near = [p] + [q for j, q, _ in pv[:k] if j >= i - LOOK and abs(q - p) <= TOL * atr[r] + 1e-9 * p]
            if len(near) >= need:
                L.append((r, lambda t, y=float(np.mean(near)): y, 1 if c[r] > np.mean(near) else -1))
    else:
        for g in (1, -1):
            w = [x for x in pv if x[2] == -g]
            for q in range(need - 1, len(w)):
                t = w[q - need + 1:q + 1]
                r = t[-1][0] + W
                if not atr[r] > 0 or (t[1][1] - t[0][1]) * g <= 0:
                    continue
                v = (t[1][1] - t[0][1]) / (t[1][0] - t[0][0])
                if need == 3:
                    if abs(t[0][1] + v * (t[2][0] - t[0][0]) - t[2][1]) > TOL * atr[r] + 1e-9 * t[0][1]:
                        continue
                    v = (t[2][1] - t[0][1]) / (t[2][0] - t[0][0])
                    if v * g <= 0:
                        continue
                f = lambda x, p0=t[0][1], i0=t[0][0], v=v: p0 + v * (x - i0)                        # noqa: E731
                if all((c[x] - f(x)) * g >= -1e-9 * t[0][1] for x in range(t[0][0], r + 1)):
                    L.append((r, f, g))
    out = []
    for r, f, s in L:
        z = 1e-9 * abs(f(r))
        if (c[r] - f(r)) * s <= z:
            continue
        side = []
        for j in range(r + 1, min(r + AGE["h" if pat in "ABC" else "t"] + 1, n)):
            if pat in "AD":
                if l[j] <= f(j) + z if s > 0 else h[j] >= f(j) - z:
                    side = [(j - 1, s, f(j))]
                    break
            elif (c[j] - f(j)) * s < -z:
                if pat in "BE":
                    side = [(j, -s, np.nan)]
                else:
                    for q in range(j + 1, min(j + BACK + 1, n)):
                        if h[q] >= f(q) - z if s > 0 else l[q] <= f(q) + z:
                            side = [(q - 1, -s, f(q))]
                            break
                break
        out += side
    return sorted(x for x in out if x[0] >= 200)


def check():
    bad = n = 0
    for nm in ("BTC", "金", "ナスダック100", "ドル円"):
        cost, swap, _ = TG[nm]
        fx = nm in LL.FXN
        for k in (1, 4):
            b = SM.Bars(nm, k)
            X = Lines(b)
            txt = []
            for p in "ABCDE":
                for need in (2, 3):
                    q = X.find(p, need)
                    txt.append(f"{NAME[p]}{need}回 {len(q)}")
                    # 1. 線と合図の数え直し（最初の4,000本。終わりぎわは、先の足が足りないので比べない）
                    a = naive(b, p, need, 4000)
                    e = [(int(x[0]), int(x[1]), x[2]) for x in q if x[0] < 3990]
                    a, e = sorted(((x[0], x[1], -1.0 if np.isnan(x[2]) else round(x[2], 7)) for x in a if x[0] < 3990)), sorted((x[0], x[1], -1.0 if np.isnan(x[2]) else round(x[2], 7)) for x in e)
                    n += len(e)
                    bad += len(a) != len(e) or any(x[:2] != y[:2] or abs(x[2] - y[2]) > 1e-6 for x, y in zip(a, e))
                    # 2. 約定と出口の数え直し（1本ずつ見る別の数え方）
                    for tp in ("利確2倍", "利確なし"):
                        for tr in ("平均の向きだけ", "両方"):
                            u, v = SM.sim(b, q, "端", tp, tr, cost, swap, fx), fast(b, q, tp, tr, cost, swap, fx)
                            n += 1
                            bad += u[1] != v[1] or np.abs(u[0] - v[0]).max() > 1e-8
                        _, _, D = SM.sim(b, q, "端", tp, "両方", cost, swap, fx, detail=True)
                        busy, got = -1, []
                        for s in q[:150]:
                            if s[0] < busy:
                                continue
                            r = SM.plain(b, s, tp, cost, swap, fx, "端")
                            if r is None:
                                continue
                            busy = r[1]
                            if r[0] != "取り消し":
                                got.append(r[0])
                        have = D[D.keep & (D.i <= q[min(149, len(q) - 1), 0])].net.to_numpy() if len(q) else np.array([])
                        n += len(got)
                        bad += len(got) != len(have) or (len(got) > 0 and np.abs(np.array(got) - have).max() > 1e-9)
            # 3. 先の値段をのぞいていないか
            w = len(b.c) // 2
            b2 = SM.Bars.__new__(SM.Bars)
            b2.__dict__.update(b.__dict__)
            f = np.where(np.arange(len(b.c)) > w, 1.2, 1.0)
            b2.o, b2.h, b2.l, b2.c = b.o * f, b.h * f, b.l * f, b.c * f
            X2 = Lines(b2)
            for p in "ABCDE":
                x, y = X.find(p, 2), X2.find(p, 2)
                x, y = x[x[:, 0] < w - 1], y[y[:, 0] < w - 1]
                assert x.shape == y.shape and np.array_equal(np.nan_to_num(x), np.nan_to_num(y)), (nm, k, p)
            # 4. ずらした線は、本当にずれているか
            r = X.find("A", 2, np.random.default_rng(1))
            print(nm, f"{k}時間足", "・".join(txt), "　ずらした線の反発", len(r), flush=True)
    print("線・合図・約定の数え直し", n, "個、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(4) as pool:
        real = dict(pool.map(market, [(nm, [None]) for nm in TG], 1))
        fk = dict(pool.map(fake_main, [(nm, range(200)) for nm in TG], 1))
        q = pool.map(market, [(nm, range(s, s + 25)) for nm in TG for s in (0, 25, 50, 75)], 1)
    fake = {nm: np.concatenate([x for m, x in q if m == nm]) for nm in TG}
    nf = len(FORMS)
    V = np.stack([real[nm][0] for nm in TG])
    N = V[:, :, -1]
    V = V[:, :, :-1].reshape(len(TG), nf, 3, NM)
    F0 = np.stack([fake[nm] for nm in TG])
    FN = F0[:, :, :, -1]
    F0 = F0[:, :, :, :-1].reshape(len(TG), 100, nf, 3, NM)
    st = lambda x: np.nan_to_num(x.mean(-1) / np.where(x.std(-1, ddof=1) > 0, x.std(-1, ddof=1), np.nan) * 12 ** .5)     # noqa: E731
    im = FORMS.index(MAIN)
    p = V[:, im].mean(0)
    P = np.stack([fk[nm] for nm in TG]).mean(0)
    f95 = float(np.quantile(st(P[:, 24:]), .95))
    a = [st(p[1][24:]), st(p[1][48:84]), st(p[1][84:]), st(p[2][24:])]
    ans = "★（仮）" if a[0] >= 1 and min(a[1:]) >= .5 and a[0] > f95 else "△" if a[0] >= .5 and a[3] >= 0 else "×"
    print("本筋", dict(回数=int(N[:, im].sum()), 安定度=r4(a[0]), 二一から二三=r4(a[1]), 二四から二六=r4(a[2]), 費用2倍=r4(a[3]), 費用の前=r4(st(p[0][24:])), ずらした線の95点=r4(f95), ずらした線の真ん中=r4(np.median(st(P[:, 24:]))), 答え=ans))
    s1, s2 = st(V[:, :, 1, :48]), st(V[:, :, 1, 48:])
    f1, f2 = st(F0[:, :, :, 1, :48]), st(F0[:, :, :, 1, 48:])
    pick = s1 >= 1
    hit, fh = int((pick & (s2 >= 1)).sum()), ((f1 >= 1) & (f2 >= 1)).sum((0, 2))
    ln = [bool(pick.any()) and np.median(s2[pick]) >= .5, hit > np.quantile(fh, .95)]
    R = dict(数えた形=s1.size, 前半で1以上=int(pick.sum()), ずらした線の真ん中=int(np.median((f1 >= 1).sum((0, 2)))), その後の真ん中=r4(np.median(s2[pick])) if pick.any() else "", 両方で1以上=hit, 両方のずらした線の95点=int(np.quantile(fh, .95)), 線="".join("○" if x else "×" for x in ln))
    print("総当たり", R)
    pd.DataFrame([{"本筋の回数": int(N[:, im].sum()), "本筋の安定度": r4(a[0]), "二一から二三": r4(a[1]), "二四から二六": r4(a[2]), "費用2倍": r4(a[3]), "費用の前": r4(st(p[0][24:])), "本筋のずらした線の真ん中": r4(np.median(st(P[:, 24:]))), "本筋のずらした線の95点": r4(f95), "本筋の答え": ans, **R}]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    # 使い方ごと：本物の線とずらした線（費用の前の1回）
    G = []
    for pt in "ABCDE":
        for k in (1, 4):
            for need in (2, 3):
                z = [j for j, f in enumerate(FORMS) if f[:3] == (pt, k, need)]
                ff = F0[:, :, z, 0].sum((0, 2, 3)) / FN[:, :, z].sum((0, 2))
                v = V[:, z, 0].sum() / N[:, z].sum()
                G.append(dict(使い方=NAME[pt], 足=f"{k}時間", 止められた回数=need, 回数=int(N[:, z].sum() / len(z)), 本物の線=r4(v, 3), ずらした線の真ん中=r4(np.median(ff), 3), ずらした線の95点=r4(np.quantile(ff, .95), 3), 本物が上回った組=int((v > ff).sum()), 費用の後=r4(V[:, z, 1].sum() / N[:, z].sum(), 3), 一番良い形の安定度=r4(max(st(V[:, j].mean(0)[1][24:]) for j in z))))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "kinds.csv"), index=False)
    print(G.to_string(index=False))
    rows = []
    for j, (pt, k, need, tp, tr) in enumerate(FORMS):
        q = V[:, j].mean(0)
        rows.append(dict(使い方=NAME[pt], 足=f"{k}時間", 止められた回数=need, 出方=tp, 向き=tr, 回数=int(N[:, j].sum()), 費用の前の1回=r4(V[:, j, 0].sum() / N[:, j].sum(), 3), 費用の後の1回=r4(V[:, j, 1].sum() / N[:, j].sum(), 3), 安定度_費用の前=r4(st(q[0][24:])), 安定度=r4(st(q[1][24:])), プラスの市場=int((V[:, j, 1].sum(-1) > 0).sum())))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(D.sort_values("安定度", ascending=False).head(12).to_string(index=False))
    E = []
    for m, nm in enumerate(TG):
        q = V[m, im]
        E.append(dict(市場=nm, 本筋の回数=int(N[m, im]), 費用の前の1回=r4(q[0].sum() / max(N[m, im], 1), 3), 費用の後の1回=r4(q[1].sum() / max(N[m, im], 1), 3), 本筋の安定度=r4(st(q[1][24:])), 前半で1以上の形=int(pick[m].sum()), そのうち後半も1以上=int((pick[m] & (s2[m] >= 1)).sum()), 後半の真ん中=r4(np.median(s2[m][pick[m]])) if pick[m].any() else ""))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    o = np.argsort(-s1.ravel())[:12]
    T = pd.DataFrame([dict(市場=list(TG)[i // nf], 使い方=NAME[FORMS[i % nf][0]], 足=FORMS[i % nf][1], 止められた回数=FORMS[i % nf][2], 出方=FORMS[i % nf][3], 向き=FORMS[i % nf][4], 回数=int(N.ravel()[i]), 前半=r4(s1.ravel()[i]), 後半=r4(s2.ravel()[i])) for i in o])
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print(T.to_string(index=False))


def vary(a):
    """水平線の反発とレジサポ転換を、線の引き方を変えて。費用の前の合計と回数（本物、ずらした線40組）"""
    global W, TOL
    nm, w, tol = a
    W, TOL = w, tol
    cost, swap, _ = TG[nm]
    b = SM.Bars(nm, 1)
    X = Lines(b)
    R = []
    for sd in [None] + list(range(40)):
        for p in "AC":
            q = X.find(p, 2, None if sd is None else np.random.default_rng([791, sd, "AC".index(p)]))
            e = q[:, 0].astype(int) + 1                                   # 触れた足
            up = q[:, 1]
            # 触れた後の24本で、跳ね返る向き・抜けた向きに ATR いくつ分進んだか（費用も損切りもなし。線の値段から）
            r = (b.c[np.minimum(e + 23, len(b.c) - 1)] - q[:, 2]) * up / b.atr[q[:, 0].astype(int)]
            v = np.zeros(3), 0
            for tp in ("利確2倍", "利確なし"):
                x, n = fast(b, q, tp, "両方", cost, swap, nm in LL.FXN)
                v = v[0] + x.sum(1), v[1] + n
            R.append([v[0][0], v[1], np.nansum(r), np.isfinite(r).sum()])
    return a, np.array(R).reshape(41, 2, 4)


def more():
    """後から足した確かめ（判定は変えない）：線の引き方を変えても、本物の線は跳ね返りにくいか。市場ごとではどうか"""
    G = [(w, t) for w in (3, 5, 8) for t in (.15, .25, .4)]
    with mp.Pool(4) as pool:
        Q = dict(pool.map(vary, [(nm, w, t) for w, t in G for nm in TG], 1))
    T = []
    for w, t in G:
        x = np.stack([Q[nm, w, t] for nm in TG]).sum(0)
        for i, nm in enumerate(("水平線の反発", "レジサポ転換")):
            a, z = x[:, i, 0] / x[:, i, 1], x[:, i, 2] / x[:, i, 3]
            T.append(dict(使い方=nm, 山と谷の幅=w, 同じとみなす幅=t, 回数=int(x[0, i, 1] / 2), 本物=r4(a[0], 3), ずらした線の真ん中=r4(np.median(a[1:]), 3), 本物が上回った組=int((a[0] > a[1:]).sum()), 二四本後_本物=r4(z[0], 3), 二四本後_ずらした線=r4(np.median(z[1:]), 3), 二四本後に上回った組=int((z[0] > z[1:]).sum())))
    T = pd.DataFrame(T).sort_values(["使い方", "山と谷の幅"], ascending=[False, True])
    T.to_csv(os.path.join(OUT, "vary.csv"), index=False)
    print(T.to_string(index=False))
    E = []
    for nm in TG:
        x = Q[nm, 5, .25]
        a, z = x[:, 0, 0] / x[:, 0, 1], x[:, 0, 2] / x[:, 0, 3]
        E.append(dict(市場=nm, 反発_本物=r4(a[0], 3), ずらした線=r4(np.median(a[1:]), 3), 上回った組=int((a[0] > a[1:]).sum()), 二四本後_本物=r4(z[0], 3), 二四本後_ずらした線=r4(np.median(z[1:]), 3)))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "bounce_markets.csv"), index=False)
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
