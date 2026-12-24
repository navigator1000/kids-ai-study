#!/usr/bin/env python3
"""4時間足の勢いに、朝9時と夜9時だけ見て乗る（第67部、2026-12-24）。計画書 research/keltner.md。

使い方：python3 -I -W ignore project/tools/kc_lab.py <12銘柄の1時間足> <cache_bw> check|run
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, BW, CMD = sys.argv[1:4]
sys.argv = ["x", BW, "x"]
import bo_lab as BL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "keltner")
NEW = "XRP BNB DOGE ADA LTC LINK DOT AVAX TRX BCH".split()
NM, M0, M1 = 119, 24, 60                                                 # 月は2017年1月から。2019年1月が24番目、2022年1月が60番目
EMAS, MULT = (10, 15, 20, 30, 40), (1.0, 1.5, 2.0, 2.5, 3.0)
r4 = BL.r4


@njit(cache=False)
def states(h, l, c, n, k):
    """4時間足のケルトナーの、足が確定した時の持ち方"""
    N = len(c)
    s = np.zeros(N, np.int8)
    a, e, w, q, t = 2 / (n + 1), c[0], 0.0, 0, 0.0
    for i in range(N):
        p = c[i - 1] if i else c[0]
        tr = max(h[i], p) - min(l[i], p)
        if i:
            e += a * (c[i] - e)
        if i < 10:
            t += tr
            w = t / 10
            if i < 9:
                continue
        else:
            w += (tr - w) / 10
        if q == 1 and c[i] < e or q == -1 and c[i] > e:
            q = 0
        if c[i] > e + k * w:
            q = 1
        elif c[i] < e - k * w:
            q = -1
        s[i] = q
    return s


@njit(cache=False)
def money(s, p, atr, m, days, cost, sw, z0, k):
    """見る時刻ごとに s[i] へそろえる。p[i]：その時の値段。戻り値：費用の前・後・費用2倍 × 月（R×0.5％）、入った回数、持った回の割合"""
    N = len(s)
    R = np.zeros((3, 119))
    q, z, n, on = 0, 0.0, 0, 0
    for i in range(z0, N - 1):
        w = s[(i - k) % N]
        if m[i] < 0 or not (atr[i] > 0) or not (p[i] > 0) or not (p[i + 1] > 0):
            q = 0
            continue
        if w != q:
            f = 0.0
            if q:
                f += .5 * cost * p[i] * z
            if w:
                z = 1 / atr[i]
                f += .5 * cost * p[i] * z
                n += 1
            R[1, m[i]] -= f
            R[2, m[i]] -= 2 * f
            q = w
        if q:
            on += 1
            g = q * (p[i + 1] - p[i]) * z
            v = sw * days[i] / 365 * p[i] * z if q > 0 else 0.0
            R[0, m[i]] += g
            R[1, m[i]] += g - v
            R[2, m[i]] += g - v
    return R * .5, n, on


class Coin:
    def __init__(self, a):
        x = np.load(os.path.join(D1, a + ".npy"))
        ix = pd.date_range(pd.Timestamp(x[0, 0], unit="s").normalize() + pd.Timedelta(days=1), "2026-11-30 23:00", freq="h")
        d = pd.DataFrame(x[:, 1:5], index=pd.to_datetime(x[:, 0], unit="s"), columns=list("ohlc"))
        c = d.c.reindex(ix).ffill()
        self.ix, self.c = ix, c.to_numpy()
        self.o, self.h, self.l = (d[k].reindex(ix).fillna(c.shift()).fillna(c).to_numpy() for k in "ohl")
        self.a, self.cost, self.sw = a, *((.000535, .2549) if a == "BTC" else (.001714, .3549))
        self.t = (ix.asi8 // 10 ** 9 if ix.unit == "ns" else ix.as_unit("s").asi8) // 3600

    def bars(self, off):
        """世界標準時の off・off+4… 時に区切る4時間足。戻り値：高値・安値・終値・終わりの時刻（時間の番号）"""
        i0 = (off - int(self.t[0])) % 4
        n = (len(self.t) - i0) // 4
        cut = lambda x: x[i0:i0 + 4 * n].reshape(n, 4)                   # noqa: E731
        return cut(self.h).max(1), cut(self.l).min(1), cut(self.c)[:, -1], self.t[i0 + 3:i0 + 4 * n:4] + 1

    def look(self, h, step=12, lag=0):
        """見る時刻（世界標準時の h 時から step 時間ごと）と、その時に確定している最後の4時間足（lag 時間前に終わった足）の番号"""
        H, L, C, e = self.bars((h - lag) % 4)
        t = np.arange(self.t[0] + (h - self.t[0]) % step, self.t[-1] + 1, step)
        b = np.searchsorted(e, t - lag, side="right") - 1
        ok = b >= 0
        t, b = t[ok], b[ok]
        assert (e[b] == t - lag).all()
        i = t - self.t[0]
        # 日足の ATR：見る時刻 h に始まる24時間足で、その時までの14本
        i0 = int((h - self.t[0]) % 24)
        n = (len(self.t) - i0) // 24
        dh, dl, dc = self.h[i0:i0 + 24 * n].reshape(n, 24).max(1), self.l[i0:i0 + 24 * n].reshape(n, 24).min(1), self.c[i0 + 23:i0 + 24 * n:24]
        p = np.r_[np.nan, dc[:-1]]
        tr = np.fmax(dh, p) - np.fmin(dl, p)
        atr = pd.Series(tr).rolling(14).mean().to_numpy()
        de = self.t[i0 + 23:i0 + 24 * n:24] + 1                          # その日足が終わる時刻
        k = np.searchsorted(de, t, side="right") - 1
        A = np.where(k >= 0, atr[np.maximum(k, 0)], np.nan)
        dt = pd.to_datetime(t * 3600, unit="s")
        m = np.asarray((dt.year - 2017) * 12 + dt.month - 1)
        m = np.where((m >= 0) & (m < NM), m, -1).astype(np.int64)
        return (H, L, C), b, self.o[i], A, m, np.full(len(t), step / 24)

    def one(self, h, n=20, k=2.0, step=12, lag=0, shift=0, z0=0):
        (H, L, C), b, p, A, m, d = self.look(h, step, lag)
        s = states(H, L, C, n, k)[b]
        z0 = max(z0, int(np.searchsorted(b, 60)))
        return money(s, p, A, m, d, self.cost, self.sw, z0, shift)


stab, tval = BL.stab, lambda v: float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def first(K):
    """数え始める月：上場から2か月後の月。2019年1月より前にはしない"""
    d = K.ix[0] + pd.DateOffset(months=2)
    return max(M0, (d.year - 2017) * 12 + d.month - 1)


def check():
    sys.argv = ["x"] + [""] * 10 + ["x"]
    import importlib.util
    src = open(os.path.join(HERE, "pi_lab.py"), encoding="utf-8").read()
    ns = {"__name__": "pi", "np": np, "pd": pd, "njit": njit}
    exec(src[src.index("@njit(cache=False)\ndef ema"):src.index("@njit(cache=False)\ndef months")], ns)      # 指標の部分だけ読む
    rng, bad, n = np.random.default_rng(67), 0, 0
    for a in ("BTC", "ETH", "XRP", "AVAX"):
        K = Coin(a)
        for off in (0, 1, 2, 3):
            H, L, C, e = K.bars(off)
            assert (e % 4 == off).all() and C[7] == K.c[int(e[7] - 1 - K.t[0])]
            s = states(H, L, C, 20, 2.0)
            w = ns["states"](C, H, L, C)[18]
            n += len(s)
            bad += int((s != w).sum())
    print("第66部のケルトナーとの比べ", n, "本、違い", bad)
    assert bad == 0
    bad = 0
    for _ in range(40):
        a = str(rng.choice(["BTC", "ETH"] + NEW))
        K = Coin(a)
        h, e0, k = int(rng.integers(12)), int(rng.choice(EMAS)), float(rng.choice(MULT))
        st, lag = (12, int(rng.integers(3))) if rng.random() < .7 else (4, 0)
        R, cnt, on = K.one(h, e0, k, st, lag)
        # 素直な数え直し：1時間足を順に進み、見る時刻に、終わっている4時間足だけから持ち方を決める
        hc, hh, hl, ho, T = K.c, K.h, K.l, K.o, K.t
        ends = [j for j in range(3, len(T)) if (T[j] + 1) % 4 == (h - lag) % 4]
        ends = [j for j in ends if j - 3 >= 0]
        e = w = None
        q, trs, sig = 0, [], {}
        pc = None
        for j in ends:
            c_, h_, l_ = hc[j], max(hh[j - 3:j + 1]), min(hl[j - 3:j + 1])
            p_ = c_ if pc is None else pc
            tr = max(h_ - l_, abs(h_ - p_), abs(l_ - p_)) if pc is not None else max(h_, c_) - min(l_, c_)
            e = c_ if e is None else e * (1 - 2 / (e0 + 1)) + c_ * 2 / (e0 + 1)
            trs.append(tr)
            if len(trs) == 10:
                w = sum(trs) / 10
            elif len(trs) > 10:
                w = w * .9 + tr * .1
            if w is not None:
                q = 0 if q == 1 and c_ < e or q == -1 and c_ > e else q
                q = 1 if c_ > e + k * w else -1 if c_ < e - k * w else q
            sig[int(T[j]) + 1] = (q, len(trs) - 1)
            pc = c_
        got, z, pos, last = np.zeros(NM), 0.0, 0, None
        for j in range(len(T)):
            t = int(T[j])
            if (t - h) % st or t - lag not in sig or sig[t - lag][1] < 60:
                continue
            mo = pd.Timestamp(t * 3600, unit="s")
            m = (mo.year - 2017) * 12 + mo.month - 1
            if j + st >= len(T) or not 0 <= m < NM:
                break
            # 日足 ATR
            jd = j - (t - h) % 24
            if jd - 15 * 24 < 0:
                continue
            x = []
            for r in range(14):
                b1 = jd - 24 * r
                pr = hc[b1 - 25]
                x.append(max(max(hh[b1 - 24:b1]), pr) - min(min(hl[b1 - 24:b1]), pr))
            A = sum(x) / 14
            w_ = sig[t - lag][0]
            if w_ != pos:
                if pos:
                    got[m] -= .5 * K.cost * ho[j] * z
                if w_:
                    z = 1 / A
                    got[m] -= .5 * K.cost * ho[j] * z
                pos = w_
            if pos:
                got[m] += pos * (ho[j + st] - ho[j]) * z - (K.sw * st / 24 / 365 * ho[j] * z if pos > 0 else 0)
        d = np.abs(got * .5 - R[1])
        z0 = (K.ix[0].year - 2017) * 12 + K.ix[0].month + 2              # 上場から3か月は、数え始めの取り方がちがう
        if d[z0:].max() > 1e-9:
            bad += 1
            print("  ちがう", a, h, e0, k, st, lag, np.where(d > 1e-9)[0][:8], K.ix[0], d.max())
    print("成績の数え直し 40通り、違い", bad)
    assert bad == 0
    P = BL.pair(0)
    T = pd.concat([BL.legs(DD, BL.picks(R, 0)) for DD, R in P.values()])
    print("オススメの形（9時と21時・1月）の安定度", r4(stab(BL.months(T)[M0:]), 3), "（第63部は1.487）")
    print("数え始めの月", {a: first(Coin(a)) for a in NEW})


def run():
    os.makedirs(OUT, exist_ok=True)
    K = {a: Coin(a) for a in ["BTC", "ETH"] + NEW}
    f0 = {a: first(K[a]) for a in NEW}
    rng = np.random.default_rng(670)
    # 1・2：10銘柄
    act = np.array([sum(f0[a] <= m for a in NEW) for m in range(NM)], float)
    keep = lambda v, a: v * (np.arange(NM) >= f0[a])                     # noqa: E731
    res = {}
    for nm, st in (("A 4時間ごと", 4), ("B 1日2回", 12)):
        X = {a: K[a].one(0, step=st) for a in NEW}
        g = sum(keep(X[a][0][0], a) for a in NEW)[M0:] / act[M0:]
        v = {a: X[a][0][1] for a in NEW}
        pr = [dict(組=f"{p}・{q}", 安定度=stab((v[p] + v[q])[max(f0[p], f0[q]):]), 二〇二二年から=stab((v[p] + v[q])[max(f0[p], f0[q], M1):])) for p, q in itertools.combinations(NEW, 2)]
        res[nm] = (X, g, pd.DataFrame(pr))
    X, g, pr = res["B 1日2回"]
    fk = np.zeros(1000)
    L = {a: K[a].look(0) for a in NEW}
    S = {a: states(*L[a][0], 20, 2.0)[L[a][1]] for a in NEW}
    for j in range(1000):
        u = rng.uniform(.05, .95)
        w = sum(keep(money(S[a], L[a][2], L[a][3], L[a][4], L[a][5], 0.0, 0.0, 60, int(u * len(S[a])))[0][0], a) for a in NEW)[M0:] / act[M0:]
        fk[j] = w.mean()
    l = [tval(g) >= 2 and g.mean() > np.quantile(fk, .95) and tval(g[M1 - M0:]) >= 1, pr.安定度.median() >= .5]
    print("10銘柄（B、費用の前）月平均", r4(g.mean(), 3), "t", r4(tval(g)), "　でたらめの真ん中・95点", r4(np.median(fk), 3), r4(np.quantile(fk, .95), 3), "　2022年から t", r4(tval(g[M1 - M0:])))
    print("45組（B、費用の後）の真ん中", r4(pr.安定度.median()), "幅", r4(pr.安定度.quantile(.1)), r4(pr.安定度.quantile(.9)), "　2022年から", r4(pr.二〇二二年から.median()), "　A は", r4(res["A 4時間ごと"][2].安定度.median()), r4(res["A 4時間ごと"][2].二〇二二年から.median()))
    pr.round(3).to_csv(os.path.join(OUT, "pairs.csv"), index=False)
    E = []
    for a in ["BTC", "ETH"] + NEW:
        m0 = f0.get(a, M0)
        for nm, st in (("A", 4), ("B", 12)):
            R, n, on = K[a].one(0, step=st)
            E.append(dict(銘柄=a, 形=nm, 始まり=f"{2017 + m0 // 12}-{m0 % 12 + 1:02d}", 一年の回数=r4(n / (len(K[a].t) / 8766), 0), 持つ割合=r4(100 * on * st / len(K[a].t), 0), 費用の前=r4(stab(R[0][m0:])), 費用の後=r4(stab(R[1][m0:])), 二〇二二年から=r4(stab(R[1][M1:])), 費用2倍=r4(stab(R[2][m0:]))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "coins.csv"), index=False)
    print(E.to_string(index=False))
    # 3：BTC と ETH の300通り
    Q = []
    for h in range(12):
        for n in EMAS:
            for k in MULT:
                R = (K["BTC"].one(h, n, k)[0] + K["ETH"].one(h, n, k)[0]) / 2
                Q.append(dict(見る時刻=h, 本数=n, 倍=k, 安定度=stab(R[1][M0:]), 二〇一九から二〇二一=stab(R[1][M0:M1]), 二〇二二年から=stab(R[1][M1:]), 費用2倍=stab(R[2][M0:]), 一年=12 * R[1][M0:].mean()))
    Q = pd.DataFrame(Q)
    Q.round(4).to_csv(os.path.join(OUT, "around.csv"), index=False)
    md = Q.median(numeric_only=True)
    l.append(md.安定度 >= .7 and md.二〇二二年から >= .5 and md.費用2倍 >= .3)
    print("BTC と ETH の300通りの真ん中", {k: r4(md[k]) for k in ("安定度", "二〇一九から二〇二一", "二〇二二年から", "費用2倍", "一年")}, "　本筋の設定だけ（12通りの真ん中）", {k: r4(Q[(Q.本数 == 20) & (Q.倍 == 2)][k].median()) for k in ("安定度", "二〇二二年から", "費用2倍")})
    print(Q.pivot_table(index="本数", columns="倍", values="安定度", aggfunc="median").round(2).to_string())
    print(Q.pivot_table(index="本数", columns="倍", values="二〇二二年から", aggfunc="median").round(2).to_string())
    # 4：オススメの形に足す
    W = []
    for h in range(12):
        P = BL.pair(h)
        v = {}
        for nm, st, lag in (("B", 12, 0), ("B（2時間前の足）", 12, 2), ("A", 4, 0)):
            R = (K["BTC"].one(h, step=st, lag=lag)[0] + K["ETH"].one(h, step=st, lag=lag)[0]) / 2
            v[nm] = R[1]
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in P.items()}
            m0 = max(M0, max(p[0][0] for p in pk.values()))
            T = pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in P.items()])
            b = BL.months(T[T.m >= M0])
            q = dict(始まり=h, 選び直し=r + 1, 元=stab(b[m0:]), 元_2022=stab(b[M1:]))
            for nm, x in v.items():
                z = b[M0:M1].std() / x[M0:M1].std()                      # 量は2019〜21年のぶれでそろえる
                y = b + z * x
                q.update({nm + "_単独": stab(x[m0:]), nm + "_単独2022": stab(x[M1:]), nm + "_足す": stab(y[m0:]), nm + "_足す2022": stab(y[M1:]), nm + "_相関": np.corrcoef(b[m0:], x[m0:])[0, 1], nm + "_半分の量": stab((b + z / 2 * x)[m0:]), nm + "_半分の量2022": stab((b + z / 2 * x)[M1:])})
            W.append(q)
    W = pd.DataFrame(W)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = W.median(numeric_only=True)
    M = [dict(形="オススメの形だけ", 安定度=r4(md.元), 二〇二二年から=r4(md.元_2022))]
    for nm in ("B", "B（2時間前の足）", "A"):
        M.append(dict(形=nm + " だけ", 安定度=r4(md[nm + "_単独"]), 二〇二二年から=r4(md[nm + "_単独2022"]), 相関=r4(md[nm + "_相関"])))
        M.append(dict(形="オススメ＋" + nm, 安定度=r4(md[nm + "_足す"]), 二〇二二年から=r4(md[nm + "_足す2022"]), 上がった通り=f"{int((W[nm + '_足す'] > W.元).sum())}・{int((W[nm + '_足す2022'] > W.元_2022).sum())}"))
        M.append(dict(形="オススメ＋" + nm + "（半分の量）", 安定度=r4(md[nm + "_半分の量"]), 二〇二二年から=r4(md[nm + "_半分の量2022"])))
    M = pd.DataFrame(M).fillna("")
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.to_string(index=False))
    l.append(md["B_足す"] - md.元 >= .1 and md["B_足す2022"] - md.元_2022 >= .1)
    print("線", "".join("○" if x else "×" for x in l))


def dd(v):
    e = np.r_[0, np.cumsum(v)]
    return float((np.maximum.accumulate(e) - e).max())


def more():
    """後から足した確かめ（判定は変えない）：★の線に当てた時・年ごと・買いと売り（1R＝1% の時の数字）"""
    K = {a: Coin(a) for a in ("BTC", "ETH")}
    rng = np.random.default_rng(671)
    out, yr = [], []
    P = BL.pair(0)
    b = BL.months(pd.concat([BL.legs(DD, BL.picks(R, 0)) for DD, R in P.values()])) * 2
    V = {"オススメの形（9時と21時・1月）": (b, None)}
    for nm, st in (("形B（9時と21時）", 12), ("形A（4時間ごと）", 4)):
        R = sum(K[a].one(0, step=st)[0] for a in K)                      # BTC と ETH を半分ずつ、1R＝1%
        V[nm] = (R[1], R[2])
    z = b[M0:M1].std() / V["形B（9時と21時）"][0][M0:M1].std()
    V["オススメ＋形B（ぶれをそろえた量）"] = (b + z * V["形B（9時と21時）"][0], None)
    print("形B の量の倍率", r4(z))
    L = {a: K[a].look(0) for a in K}
    S = {a: states(*L[a][0], 20, 2.0)[L[a][1]] for a in K}
    fk = []
    for _ in range(2000):
        u = rng.uniform(.05, .95)
        fk.append(stab(sum(money(S[a], L[a][2], L[a][3], L[a][4], L[a][5], K[a].cost, K[a].sw, 60, int(u * len(S[a])))[0][1] for a in K)[M0:]))
    for nm, (v, v2) in V.items():
        w = v[M0:]
        out.append(dict(形=nm, 二〇一九年から=r4(stab(w)), 二〇一九から二〇=r4(stab(v[24:48])), 二〇二一から二三=r4(stab(v[48:84])), 二〇二四から二六=r4(stab(v[84:])), 費用2倍="" if v2 is None else r4(stab(v2[M0:])), 一年=r4(12 * w.mean(), 1), 落ち込み=r4(dd(w), 1), 一番悪い月=r4(w.min(), 1), プラスの月=f"{100 * (w > 0).mean():.0f}%"))
        yr.append(dict(形=nm, **{str(y): r4(v[12 * (y - 2017):12 * (y - 2016)].sum(), 1) for y in range(2019, 2027)}))
    print(pd.DataFrame(out).to_string(index=False))
    print("でたらめ2,000組の95%点（形B）", r4(np.quantile(fk, .95)), "　真ん中", r4(np.median(fk)))
    print(pd.DataFrame(yr).to_string(index=False))
    pd.DataFrame(out).to_csv(os.path.join(OUT, "star.csv"), index=False)
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    # 見る時刻12通りの、時期ごとの真ん中
    H = []
    for h in range(12):
        v = sum(K[a].one(h)[0] for a in K)
        H.append([stab(v[1][24:]), stab(v[1][48:84]), stab(v[1][84:]), stab(v[2][24:]), 12 * v[1][24:].mean(), dd(v[1][24:])])
    print("見る時刻12通りの真ん中（2019年から・21〜23年・24〜26年・費用2倍・1年・落ち込み）", np.median(H, 0).round(2), "　いちばん低い時刻", np.min(H, 0).round(2)[:4])
    # 買いと売り
    for a in K:
        for tx, f in (("買い", lambda s: np.maximum(s, 0)), ("売り", lambda s: np.minimum(s, 0))):
            R, n, on = money(f(S[a]).astype(np.int8), L[a][2], L[a][3], L[a][4], L[a][5], K[a].cost, K[a].sw, 60, 0)
            v = R[1] * 2
            print(a, tx, "回数", n, "2019年から", r4(stab(v[24:])), "21〜23年", r4(stab(v[48:84])), "24〜26年", r4(stab(v[84:])), "1年", r4(12 * v[24:].mean(), 1), "%")


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
