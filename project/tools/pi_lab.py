#!/usr/bin/env python3
"""有名な指標の通信簿：28の指標 × 13の市場 × 3つの時間足（第66部、2026-12-24）。計画書 research/popular.md。

使い方：python3 -I -W ignore project/tools/pi_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|check2|run|more
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[11]
sys.argv = sys.argv[:11] + ["x"]
import ll_lab as LL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "popular")
r4, TG = LL.r4, LL.TG
NM, A0, A1 = 119, 15, 60                                                 # 月は2017年1月から。前半は2018年4月（15番）〜2021年12月、後半は2022年1月（60番）〜
TF = ("1時間", "4時間", "日足")
NAMES = ["移動平均のクロス 5・25", "移動平均のクロス 25・75", "移動平均のクロス 50・200", "20本平均の上", "50本平均の上", "200本平均の上", "MACD シグナル", "MACD ゼロ", "スーパートレンド", "パラボリック SAR", "平均足の色", "一目 三役好転", "一目 雲の上", "ドンチャン 20・10", "ドンチャン 55・20", "ボリンジャー ±2σ 抜け", "DMI（ADX 25以上）", "3本の平均の並び", "ケルトナー抜け", "20本前より上",
         "RSI(14) 30・70 逆張り", "RSI(2) 10・90 逆張り", "ストキャスティクス 逆張り", "ボリンジャー ±2σ 逆張り", "ボリンジャー ±3σ 逆張り", "CCI ±100 逆張り", "平均から ATR 3つ分 逆張り", "RCI ±80 逆張り"]
TREND = 20
SIDE = ("両方", "買いだけ")


@njit(cache=False)
def ema(x, a):
    y = np.empty(len(x))
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


@njit(cache=False)
def wilder(x, n):
    """はじめは n 本の平均、その後は 1/n ずつ入れかえる"""
    y = np.full(len(x), np.nan)
    if len(x) < n:
        return y
    y[n - 1] = x[:n].mean()
    for i in range(n, len(x)):
        y[i] = y[i - 1] + (x[i] - y[i - 1]) / n
    return y


@njit(cache=False)
def hold(bi, bo, si, so):
    """買いの合図・買いを出る・売りの合図・売りを出る"""
    s = np.zeros(len(bi), np.int8)
    q = 0
    for i in range(len(bi)):
        if q == 1 and bo[i] or q == -1 and so[i]:
            q = 0
        if bi[i]:
            q = 1
        elif si[i]:
            q = -1
        s[i] = q
    return s


@njit(cache=False)
def supertrend(h, l, c, atr, k):
    s = np.zeros(len(c), np.int8)
    q, up, dn = 1, np.nan, np.nan                                        # up：上の線、dn：下の線
    for i in range(1, len(c)):
        if not np.isfinite(atr[i]):
            continue
        m = (h[i] + l[i]) / 2
        u, d = m + k * atr[i], m - k * atr[i]
        if np.isfinite(up):
            u = u if u < up or c[i - 1] > up else up
            d = d if d > dn or c[i - 1] < dn else dn
            if q == 1 and c[i] < d:
                q = -1
            elif q == -1 and c[i] > u:
                q = 1
        up, dn = u, d
        s[i] = q
    return s


@njit(cache=False)
def sar(h, l, a0, am):
    s = np.zeros(len(h), np.int8)
    q, p, e, a = 1, l[0], h[0], a0
    for i in range(1, len(h)):
        p = p + a * (e - p)
        if q == 1:
            p = min(p, l[i - 1], l[max(i - 2, 0)])
            if l[i] < p:
                q, p, e, a = -1, e, l[i], a0
            elif h[i] > e:
                e, a = h[i], min(a + a0, am)
        else:
            p = max(p, h[i - 1], h[max(i - 2, 0)])
            if h[i] > p:
                q, p, e, a = 1, e, h[i], a0
            elif l[i] < e:
                e, a = l[i], min(a + a0, am)
        s[i] = q
    return s


@njit(cache=False)
def heikin(o, h, l, c):
    s = np.zeros(len(o), np.int8)
    ho = (o[0] + c[0]) / 2
    for i in range(len(o)):
        hc = (o[i] + h[i] + l[i] + c[i]) / 4
        s[i] = 1 if hc > ho else -1 if hc < ho else 0
        ho = (ho + hc) / 2
    return s


@njit(cache=False)
def cci(tp, n):
    y = np.full(len(tp), np.nan)
    for i in range(n - 1, len(tp)):
        w = tp[i - n + 1:i + 1]
        m = w.mean()
        d = np.abs(w - m).mean()
        y[i] = (tp[i] - m) / (.015 * d) if d > 0 else 0.0
    return y


@njit(cache=False)
def rci(c, n):
    """順位相関（同じ値段は、平均の順位）"""
    y = np.full(len(c), np.nan)
    for i in range(n - 1, len(c)):
        s = 0.0
        for j in range(n):
            r = 0.0
            for k in range(n):
                r += (c[i - n + 1 + k] < c[i - n + 1 + j]) + .5 * (c[i - n + 1 + k] == c[i - n + 1 + j])
            s += (r + .5 - (j + 1)) ** 2
        y[i] = 100 * (1 - 6 * s / (n * (n * n - 1)))
    return y


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    u, v = wilder(np.maximum(d, 0)[1:], n), wilder(np.maximum(-d, 0)[1:], n)
    with np.errstate(all="ignore"):
        x = np.where(u + v > 0, 100 * u / (u + v), 50.0)
    x[~np.isfinite(u)] = np.nan
    return np.r_[np.nan, x]


def states(o, h, l, c):
    """28の指標の、足が確定した時の持ち方（+1 買い・−1 売り・0 なし）"""
    R = lambda x, n: pd.Series(x).rolling(n)                             # noqa: E731
    sma = {n: R(c, n).mean().to_numpy() for n in (5, 20, 25, 50, 60, 75, 200)}
    sg = lambda x: np.nan_to_num(np.sign(x)).astype(np.int8)             # noqa: E731
    p = np.r_[c[0], c[:-1]]
    tr = np.maximum(h, p) - np.minimum(l, p)
    out = [sg(sma[5] - sma[25]), sg(sma[25] - sma[75]), sg(sma[50] - sma[200]), sg(c - sma[20]), sg(c - sma[50]), sg(c - sma[200])]
    macd = ema(c, 2 / 13) - ema(c, 2 / 27)
    out += [sg(macd - ema(macd, .2)), sg(macd)]
    out += [supertrend(h, l, c, wilder(tr, 10), 3.0), sar(h, l, .02, .2), heikin(o, h, l, c)]
    mid = lambda n: ((R(h, n).max() + R(l, n).min()) / 2).to_numpy()     # noqa: E731
    te, ki = mid(9), mid(26)
    a = pd.Series((te + ki) / 2).shift(25).to_numpy()
    b = pd.Series(mid(52)).shift(25).to_numpy()
    c26 = pd.Series(c).shift(25).to_numpy()
    with np.errstate(invalid="ignore"):
        top, bot = np.maximum(a, b), np.minimum(a, b)
        cl = np.where(c > top, 1, np.where(c < bot, -1, 0)).astype(np.int8)
        out += [np.where((cl == 1) & (te > ki) & (c > c26), 1, np.where((cl == -1) & (te < ki) & (c < c26), -1, 0)).astype(np.int8), cl]
        for n, m in ((20, 10), (55, 20)):
            H, L, h2, l2 = (R(x, k).agg(f).shift(1).to_numpy() for x, k, f in ((h, n, "max"), (l, n, "min"), (h, m, "max"), (l, m, "min")))
            out.append(hold(c > H, c < l2, c < L, c > h2))
        sd = R(c, 20).std(ddof=0).to_numpy()
        m20 = sma[20]
        out.append(hold(c > m20 + 2 * sd, c < m20, c < m20 - 2 * sd, c > m20))
        up, dn = np.diff(h, prepend=h[0]), -np.diff(l, prepend=l[0])
        w = wilder(tr, 14)
        pd_, md_ = 100 * wilder(np.where((up > dn) & (up > 0), up, 0.0), 14) / w, 100 * wilder(np.where((dn > up) & (dn > 0), dn, 0.0), 14) / w
        dx = 100 * np.abs(pd_ - md_) / np.where(pd_ + md_ > 0, pd_ + md_, 1)
        k = int(np.argmax(np.isfinite(dx)))
        adx = np.r_[np.full(k, np.nan), wilder(dx[k:], 14)]
        out.append(np.where((adx >= 25) & (pd_ > md_), 1, np.where((adx >= 25) & (pd_ < md_), -1, 0)).astype(np.int8))
        out.append(np.where((sma[5] > m20) & (m20 > sma[60]), 1, np.where((sma[5] < m20) & (m20 < sma[60]), -1, 0)).astype(np.int8))
        e20, w10 = ema(c, 2 / 21), wilder(tr, 10)
        out.append(hold(c > e20 + 2 * w10, c < e20, c < e20 - 2 * w10, c > e20))
        out.append(sg(c - pd.Series(c).shift(20).to_numpy()))
        r14, r2 = rsi(c, 14), rsi(c, 2)
        out.append(hold(r14 < 30, r14 >= 50, r14 > 70, r14 <= 50))
        out.append(hold(r2 < 10, r2 >= 50, r2 > 90, r2 <= 50))
        hh, ll = R(h, 14).max().to_numpy(), R(l, 14).min().to_numpy()
        raw = np.where(hh > ll, 100 * (c - ll) / np.where(hh > ll, hh - ll, 1), 50.0)
        raw[~np.isfinite(hh)] = np.nan
        K = R(raw, 3).mean().to_numpy()
        D = R(K, 3).mean().to_numpy()
        pk, pd2 = np.r_[np.nan, K[:-1]], np.r_[np.nan, D[:-1]]
        out.append(hold((pk <= pd2) & (K > D) & (K < 20), K >= 80, (pk >= pd2) & (K < D) & (K > 80), K <= 20))
        for k in (2, 3):
            out.append(hold(c < m20 - k * sd, c >= m20, c > m20 + k * sd, c <= m20))
        x = cci((h + l + c) / 3, 20)
        out.append(hold(x < -100, x >= 0, x > 100, x <= 0))
        out.append(hold(c < sma[25] - 3 * w, c >= sma[25], c > sma[25] + 3 * w, c <= sma[25]))
        x = rci(c, 9)
        out.append(hold(x < -80, x >= 0, x > 80, x <= 0))
    return np.stack(out)


@njit(cache=False)
def months(st, k, g, c, w, m, z0):
    """合図の並びを k 本ずらして、月ごとの成績を足す。戻り値：両方・買いだけ × 費用（1倍・2倍）× 月、と売買の回数（前半）"""
    n = len(st)
    R = np.zeros((2, 2, 119))
    N = np.zeros(2)
    a = b = 0
    for i in range(z0, n):
        s = st[(i - k) % n]
        s2 = s if s > 0 else 0
        q = m[i]
        if q >= 0:
            x = abs(s - a) * .5 * c[i]
            y = s * g[i] - (w[i] if s > 0 else 0.0)
            R[0, 0, q] += y - x
            R[0, 1, q] += y - 2 * x
            x = abs(s2 - b) * .5 * c[i]
            y = s2 * (g[i] - w[i])
            R[1, 0, q] += y - x
            R[1, 1, q] += y - 2 * x
            if 15 <= q < 60:
                N[0] += s != a and s != 0
                N[1] += s2 != b and s2 != 0
        a, b = s, s2
    return R, N


class Mk:
    """市場ごとの、3つの時間足"""
    def __init__(self, nm):
        H = LL.hourly(nm)
        H = H[(H.t >= 1480550400) & (H.t < 1796083200)]                  # 2016年12月1日〜2026年11月30日
        cr = nm in ("BTC", "ETH")
        if not cr:
            H = H[H.h > H.l]
        H = H.reset_index(drop=True)
        d = pd.to_datetime(H.t, unit="s").dt.normalize()
        if not cr:                                                       # 土日の数時間は月曜へ
            wd = d.dt.dayofweek
            d = d + pd.to_timedelta(np.where(wd == 5, 2, np.where(wd == 6, 1, 0)), unit="D")
        day = H.assign(k=d).groupby("k").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        full = day if cr else day[day.n >= 6]
        p = full.c.shift()
        a = (np.maximum(full.h, p) - np.minimum(full.l, p)).rolling(14).mean().shift(1)      # 前の日まで
        cost, sw, _ = TG[nm]
        self.B = {}
        f4 = H.assign(k=H.t // 14400).groupby("k").agg(t=("t", "first"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
        for tf, q, key in (("1時間", H, d.to_numpy()), ("4時間", f4, None), ("日足", day, day.index.to_numpy())):
            if tf == "4時間":
                e = pd.to_datetime(q.t, unit="s").dt.normalize()
                if not cr:
                    e = e + pd.to_timedelta(np.where(e.dt.dayofweek == 5, 2, np.where(e.dt.dayofweek == 6, 1, 0)), unit="D")
                key = e.to_numpy()
            t, o, h, l, c = (q[x].to_numpy(float) for x in "tohlc")
            atr = a.reindex(a.index.union(pd.DatetimeIndex(key).unique())).ffill().reindex(pd.DatetimeIndex(key)).to_numpy()
            n = len(t)
            # i 番目の足の終わりの合図で、i+1 番目の始値から i+2 番目の始値まで持つ
            g, fee, w, m = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, -1)
            j = np.arange(n - 2)
            ok = np.isfinite(atr[j + 1]) & (atr[j + 1] > 0)
            j = j[ok]
            g[j] = (o[j + 2] - o[j + 1]) / atr[j + 1]
            fee[j] = (cost if nm in LL.FXN else cost * o[j + 1]) / atr[j + 1]
            w[j] = sw * (t[j + 2] - t[j + 1]) / 86400 / 365 * o[j + 1] / atr[j + 1]
            dt = pd.to_datetime(t[j + 1], unit="s")
            m[j] = (dt.year - 2017) * 12 + dt.month - 1
            m[(m >= NM) | (m < 0)] = -1
            self.B[tf] = dict(t=t, o=o, h=h, l=l, c=c, atr=atr, g=g, fee=fee, w=w, m=m.astype(np.int64), S=states(o, h, l, c))


def stab(x):
    s = x.std(-1, ddof=1)
    return np.where(s > 0, x.mean(-1) / np.where(s > 0, s, 1) * 12 ** .5, 0.0)


def grid(M, f=None):
    """市場 × 時間足 × 指標 × 向き × 費用 × 月。f：ずらす割合（市場ごと）"""
    V, N = np.zeros((13, 3, 28, 2, 2, NM)), np.zeros((13, 3, 28, 2))
    for a, nm in enumerate(TG):
        for b, tf in enumerate(TF):
            B = M[nm].B[tf]
            k = 0 if f is None else int(f[a] * len(B["t"]))
            for i in range(28):
                V[a, b, i], N[a, b, i] = months(B["S"][i], k, B["g"], B["fee"], B["w"], B["m"], 0)
    return V, N


def check():
    M = {nm: Mk(nm) for nm in TG}
    for nm in TG:
        print(nm, {tf: len(M[nm].B[tf]["t"]) for tf in TF})
    rng = np.random.default_rng(66)
    # 1. 先をのぞいていないか：途中で切った値段から作り直しても、その足までの合図は同じ
    bad = n = 0
    for nm in TG:
        for tf in TF:
            B = M[nm].B[tf]
            e = int(rng.integers(len(B["t"]) // 2, len(B["t"]) - 5))
            S = states(*(B[x][:e] for x in "ohlc"))
            bad += int((S != B["S"][:, :e]).sum())
            n += S.size
    print("途中で切って作り直した合図", n, "個、違い", bad)
    assert bad == 0
    # 2. 指標を、素直な書き方で作り直す（BTC の4時間足と、ドル円の日足、金の1時間足の終わり3,000本）
    diff = {}
    for nm, tf in (("BTC", "4時間"), ("ドル円", "日足"), ("金", "1時間")):
        B = M[nm].B[tf]
        o, h, l, c = (B[x][-3000:].tolist() for x in "ohlc")
        S = states(*(np.array(x) for x in (o, h, l, c)))
        N = len(c)
        me = lambda x, i, n: sum(x[i - n + 1:i + 1]) / n                 # noqa: E731
        for i in rng.integers(1200, N, 60).tolist():
            w = {}
            for q, (a, b) in enumerate(((5, 25), (25, 75), (50, 200))):
                w[q] = np.sign(me(c, i, a) - me(c, i, b))
            for q, a in ((3, 20), (4, 50), (5, 200)):
                w[q] = np.sign(c[i] - me(c, i, a))
            def em(x, n):
                y = [x[0]]
                for v in x[1:]:
                    y.append(y[-1] * (1 - 2 / (n + 1)) + v * 2 / (n + 1))
                return y
            mc = [a - b for a, b in zip(em(c[:i + 1], 12), em(c[:i + 1], 26))]
            w[6], w[7] = np.sign(mc[-1] - em(mc, 9)[-1]), np.sign(mc[-1])
            mid = lambda j, n: (max(h[j - n + 1:j + 1]) + min(l[j - n + 1:j + 1])) / 2      # noqa: E731
            sa, sb = (mid(i - 25, 9) + mid(i - 25, 26)) / 2, mid(i - 25, 52)
            cl = 1 if c[i] > max(sa, sb) else -1 if c[i] < min(sa, sb) else 0
            w[12] = cl
            w[11] = cl if cl and cl * (mid(i, 9) - mid(i, 26)) > 0 and cl * (c[i] - c[i - 25]) > 0 else 0
            w[17] = 1 if me(c, i, 5) > me(c, i, 20) > me(c, i, 60) else -1 if me(c, i, 5) < me(c, i, 20) < me(c, i, 60) else 0
            w[19] = np.sign(c[i] - c[i - 20])
            # 入る線と出る線のある形は、さかのぼって最後の合図を探す
            def back(f, x):
                j = i
                while j > 260:
                    v = f(j)
                    if v is not None:
                        return v
                    j -= 1
                return x
            def bb(j, k):
                m = me(c, j, 20)
                s = (sum((v - m) ** 2 for v in c[j - 19:j + 1]) / 20) ** .5
                return m, m + k * s, m - k * s
            def brk(j):
                m, u, d = bb(j, 2)
                return 1 if c[j] > u else -1 if c[j] < d else ("上" if c[j] >= m else "下")
            def last(sig, exl, exs):
                """合図の並びから、今の持ち方を決める（はじめから順に見る）"""
                q = 0
                for j in range(max(0, i - 900), i + 1):
                    v = sig(j)
                    if q == 1 and exl(j) or q == -1 and exs(j):
                        q = 0
                    q = v if v else q
                return q
            j0 = max(60, i - 900)
            sig = lambda j: 0 if j < j0 else 1 if c[j] > bb(j, 2)[1] else -1 if c[j] < bb(j, 2)[2] else 0      # noqa: E731
            w[15] = last(sig, lambda j: j >= j0 and c[j] < me(c, j, 20), lambda j: j >= j0 and c[j] > me(c, j, 20))
            w[23] = last(lambda j: -sig(j), lambda j: j >= j0 and c[j] >= me(c, j, 20), lambda j: j >= j0 and c[j] <= me(c, j, 20))
            for q, (a, b) in ((13, (20, 10)), (14, (55, 20))):
                w[q] = last(lambda j: 0 if j < j0 else 1 if c[j] > max(h[j - a:j]) else -1 if c[j] < min(l[j - a:j]) else 0, lambda j: j >= j0 and c[j] < min(l[j - b:j]), lambda j: j >= j0 and c[j] > max(h[j - b:j]))
            def cc(j):
                t = [(h[x] + l[x] + c[x]) / 3 for x in range(j - 19, j + 1)]
                m = sum(t) / 20
                return (t[-1] - m) / (.015 * sum(abs(v - m) for v in t) / 20)
            j1 = max(60, i - 300)
            w[25] = last(lambda j: 0 if j < j1 else 1 if cc(j) < -100 else -1 if cc(j) > 100 else 0, lambda j: j >= j1 and cc(j) >= 0, lambda j: j >= j1 and cc(j) <= 0)
            def rc(j):
                return 100 * pd.Series(c[j - 8:j + 1]).rank().corr(pd.Series(range(9)))
            if len(set(c[i - 60:i + 1])) == 61:
                j2 = i - 50
                w[27] = last(lambda j: 0 if j < j2 else 1 if rc(j) < -80.0000001 else -1 if rc(j) > 80.0000001 else 0, lambda j: j >= j2 and rc(j) >= -1e-9, lambda j: j >= j2 and rc(j) <= 1e-9)
            def wl(x, n):
                y = sum(x[:n]) / n
                for v in x[n:]:
                    y += (v - y) / n
                return y
            def rs(n, j):
                d = [c[x] - c[x - 1] for x in range(1, j + 1)]
                u, v = wl([max(x, 0) for x in d], n), wl([max(-x, 0) for x in d], n)
                return 100 * u / (u + v) if u + v else 50
            r = [rs(2, j) for j in range(i - 12, i + 1)]
            q = None
            for v in r:
                if v < 10:
                    q = 1
                elif v > 90:
                    q = -1
                elif q == 1 and v >= 50 or q == -1 and v <= 50:
                    q = 0
            if q is not None:
                w[21] = q
            for q, v in w.items():
                a = diff.setdefault(NAMES[q], [0, 0])
                a[0] += 1
                a[1] += int(v) != int(S[q][i])
    print("素直な書き方との比べ（数・違い）", {k: tuple(v) for k, v in diff.items()})
    assert sum(v[1] for v in diff.values()) == 0
    # 3. 成績を、売買を1つずつ追って数え直す
    bad = 0
    for _ in range(60):
        nm, tf, i, sd = list(TG)[rng.integers(13)], TF[rng.integers(3)], int(rng.integers(28)), int(rng.integers(2))
        B = M[nm].B[tf]
        R, N = months(B["S"][i], 0, B["g"], B["fee"], B["w"], B["m"], 0)
        c0, sw, _ = TG[nm]
        v, last_, tot = 0.0, 0, 0
        e0, e1 = 300 if tf != "日足" else 100, len(B["t"]) - 2
        got = {}
        for j in range(0, e1):
            s = int(B["S"][i][j])
            s = max(s, 0) if sd else s
            a = B["atr"][j + 1]
            mo = pd.Timestamp(B["t"][j + 1], unit="s")
            q = (mo.year - 2017) * 12 + mo.month - 1
            if np.isfinite(a) and a > 0 and 0 <= q < NM:
                p0, p1 = B["o"][j + 1], B["o"][j + 2]
                x = s * (p1 - p0) / a - (sw * (B["t"][j + 2] - B["t"][j + 1]) / 86400 / 365 * p0 / a if s > 0 else 0) - abs(s - last_) / 2 * (c0 if nm in LL.FXN else c0 * p0) / a
                got[q] = got.get(q, 0) + x
            last_ = s
        bad += max(abs(got.get(q, 0) - R[sd, 0, q]) for q in range(NM)) > 1e-6
    print("成績の数え直し 60通り、違い", bad)
    assert bad == 0


def check2():
    """check で比べていない9つの指標を、別の書き方（pandas と素直なくり返し）で作り直して比べる"""
    diff = {}
    for nm, tf in (("ETH", "4時間"), ("ポンドドル", "日足"), ("S&P500", "1時間"), ("日経225", "4時間")):
        B = Mk(nm).B[tf]
        q = pd.DataFrame({x: B[x][-4000:] for x in "ohlc"})
        S = states(*(q[x].to_numpy() for x in "ohlc"))
        o, h, l, c = (q[x].tolist() for x in "ohlc")
        N = len(q)
        pc = q.c.shift().fillna(q.c)
        tr = pd.concat([q.h - q.l, (q.h - pc).abs(), (q.l - pc).abs()], axis=1).max(axis=1)

        def wl(x, n):                                                    # 前の合計から n 分の1を引いて足す書き方
            y, t = [np.nan] * (n - 1), sum(x[:n])
            y.append(t / n)
            for v in x[n:]:
                t = t - t / n + v
                y.append(t / n)
            return np.array(y)
        # 平均足
        ho, w = [(o[0] + c[0]) / 2], []
        for i in range(N):
            hc = (o[i] + h[i] + l[i] + c[i]) / 4
            w.append(np.sign(hc - ho[-1]))
            ho.append((ho[-1] + hc) / 2)
        W = {10: w}
        # スーパートレンド（最後の線を先に全部作ってから、向きを決める書き方）
        at = wl(tr.tolist(), 10)
        bu, bl = (q.h + q.l) / 2 + 3 * at, (q.h + q.l) / 2 - 3 * at
        fu, fl = bu.tolist(), bl.tolist()
        for i in range(10, N):
            fu[i] = bu[i] if bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1] else fu[i - 1]
            fl[i] = bl[i] if bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1] else fl[i - 1]
        w, d = [0] * N, 1
        for i in range(10, N):
            d = -1 if d == 1 and c[i] < fl[i] else 1 if d == -1 and c[i] > fu[i] else d
            w[i] = d
        W[8] = w
        # パラボリック（次の足の線を、前の足のうちに決めておく書き方）
        w, up, ep, af, nxt = [0] * N, True, h[0], .02, l[0] + .02 * (h[0] - l[0])
        nxt = min(nxt, l[0])
        for i in range(1, N):
            if up and l[i] < nxt or not up and h[i] > nxt:
                up, nxt0 = not up, ep
                ep, af = (h[i] if up else l[i]), .02
            else:
                nxt0 = nxt
                if (h[i] > ep) if up else (l[i] < ep):
                    ep, af = (h[i] if up else l[i]), min(af + .02, .2)
            w[i] = 1 if up else -1
            nxt = nxt0 + af * (ep - nxt0)
            nxt = min(nxt, l[i], l[i - 1]) if up else max(nxt, h[i], h[i - 1])
        W[9] = w
        # DMI
        du, dd = q.h.diff().fillna(0), -q.l.diff().fillna(0)
        a14 = wl(tr.tolist(), 14)
        pp = 100 * wl(du.where((du > dd) & (du > 0), 0.0).tolist(), 14) / a14
        mm = 100 * wl(dd.where((dd > du) & (dd > 0), 0.0).tolist(), 14) / a14
        dx = (100 * abs(pp - mm) / (pp + mm))[13:]
        adx = np.r_[np.full(13, np.nan), wl(dx.tolist(), 14)]
        W[16] = [0 if not adx[i] >= 25 else np.sign(pp[i] - mm[i]) for i in range(N)]

        def walk(f):                                                     # f(i) → (買い, 買いを出る, 売り, 売りを出る)
            w, z = [], 0
            for i in range(N):
                a, b, e, g = f(i)
                z = 0 if z == 1 and b or z == -1 and g else z
                z = 1 if a else -1 if e else z
                w.append(z)
            return w
        e20 = q.c.ewm(span=20, adjust=False).mean().tolist()
        W[18] = walk(lambda i: (c[i] > e20[i] + 2 * at[i], c[i] < e20[i], c[i] < e20[i] - 2 * at[i], c[i] > e20[i]))
        ca = q.c.rolling(25).mean().tolist()
        W[26] = walk(lambda i: (ca[i] - c[i] > 3 * a14[i], c[i] >= ca[i], c[i] - ca[i] > 3 * a14[i], c[i] <= ca[i]))
        m, v = q.c.rolling(20).mean().tolist(), q.c.rolling(20).var(ddof=0).tolist()
        W[24] = walk(lambda i: (c[i] < m[i] and (m[i] - c[i]) ** 2 > 9 * v[i], c[i] >= m[i], c[i] > m[i] and (c[i] - m[i]) ** 2 > 9 * v[i], c[i] <= m[i]))
        x = q.c.diff().fillna(0)
        u, v = wl(x.clip(lower=0).tolist()[1:], 14), wl((-x).clip(lower=0).tolist()[1:], 14)
        r = [np.nan] + [100 - 100 / (1 + a / b) if b > 0 else 100 if a > 0 else 50 if a == 0 else np.nan for a, b in zip(u, v)]
        W[20] = walk(lambda i: (r[i] < 30, r[i] >= 50, r[i] > 70, r[i] <= 50))
        k = ((q.c - q.l.rolling(14).min()) / (q.h.rolling(14).max() - q.l.rolling(14).min()) * 100).rolling(3).mean()
        d = k.rolling(3).mean()
        z = (k - d).tolist()
        k = k.tolist()
        W[22] = walk(lambda i: (i and z[i - 1] <= 0 < z[i] and k[i] < 20, k[i] >= 80, i and z[i - 1] >= 0 > z[i] and k[i] > 80, k[i] <= 20))
        for i, w in W.items():
            a = diff.setdefault(NAMES[i], [0, 0])
            a[0] += N - 300
            a[1] += int((np.array(w[300:]) != S[i][300:]).sum())
    print("別の書き方との比べ（足の数・違い）", {k: tuple(v) for k, v in diff.items()})
    assert max(v[1] / v[0] for v in diff.values()) < .001


def run():
    os.makedirs(OUT, exist_ok=True)
    M = {nm: Mk(nm) for nm in TG}
    V, N = grid(M)
    s1, s2, d2 = stab(V[..., 0, A0:A1]), stab(V[..., 0, A1:]), stab(V[..., 1, A1:])      # 市場 × 時間足 × 指標 × 向き
    s1c = np.where(N >= 20, s1, 0)
    rng = np.random.default_rng(660)
    F1, F2 = [], []
    for _ in range(300):
        W, n = grid(M, rng.uniform(.05, .95, 13))
        a, b = stab(W[..., 0, A0:A1]), stab(W[..., 0, A1:])
        F1.append(np.where(n >= 20, a, 0))
        F2.append(b)
    F1, F2 = np.stack(F1), np.stack(F2)
    rows = []
    for tx, k in (("13の市場", slice(0, 13)), ("BTC と ETH を除いた11の市場", slice(2, 13))):
        pick, hit = s1c[k] >= 1, (s1c[k] >= 1) & (s2[k] >= 1)
        fp = (F1[:, k] >= 1).sum((1, 2, 3, 4))
        fh = ((F1[:, k] >= 1) & (F2[:, k] >= 1)).sum((1, 2, 3, 4))
        md = np.median(s2[k][pick])
        rows.append(dict(範囲=tx, 形=pick.size, 前半で1以上=int(pick.sum()), でたらめの真ん中と95点=f"{int(np.median(fp))}・{int(np.quantile(fp, .95))}", その後の真ん中=r4(md), 両方で1以上=int(hit.sum()), 両方のでたらめの真ん中と95点=f"{int(np.median(fh))}・{int(np.quantile(fh, .95))}", 線1="○" if md >= .5 else "×", 線2="○" if hit.sum() > np.quantile(fh, .95) else "×"))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(D.T.to_string(header=False))
    lo = np.minimum(np.median(s1, 0), np.median(s2, 0))                  # 時間足 × 指標 × 向き
    fl = np.minimum(np.median(F1, 1), np.median(F2, 1)).reshape(300, -1).max(1)
    b = np.unravel_index(np.argmax(lo), lo.shape)
    print("どの市場でも効く指標：一番良いもの", TF[b[0]], NAMES[b[1]], SIDE[b[2]], r4(lo[b]), "　でたらめの一番の真ん中・95%点", r4(np.median(fl)), r4(np.quantile(fl, .95)), "　線3", "○" if lo[b] >= .3 and lo[b] > np.quantile(fl, .95) else "×", "　0.3以上の数", int((lo >= .3).sum()))
    al = stab(V[..., 0, A0:])
    GR = {"暗号（2）": slice(0, 2), "金": slice(2, 3), "株価指数（6）": slice(3, 9), "為替（4）": slice(9, 13)}
    C = []
    for i, nm in enumerate(NAMES):
        for b, tf in enumerate(TF):
            C.append(dict(指標=nm, 足=tf, 十三の市場の真ん中=r4(np.median(al[:, b, i, 0])), 前半=r4(np.median(s1[:, b, i, 0])), 後半=r4(np.median(s2[:, b, i, 0])), 両方プラスの市場=int(((s1[:, b, i, 0] > 0) & (s2[:, b, i, 0] > 0)).sum()), **{g: r4(np.median(al[k, b, i, 0])) for g, k in GR.items()}, 買いだけの真ん中=r4(np.median(al[:, b, i, 1]))))
    C = pd.DataFrame(C)
    C.to_csv(os.path.join(OUT, "card.csv"), index=False)
    print(C.to_string(index=False))
    E = []
    for a, nm in enumerate(TG):
        for g, k in (("勢いについていく", slice(0, TREND)), ("逆張り", slice(TREND, 28))):
            E.append(dict(市場=nm, なかま=g, **{f"{tf}_{x}": r4(np.median(s[a, b, k, 0])) for b, tf in enumerate(TF) for x, s in (("前半", s1), ("後半", s2))}))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    T = []
    for x in np.argsort(-s1c.ravel())[:25]:
        a, b, i, d = np.unravel_index(x, s1c.shape)
        T.append(dict(市場=list(TG)[a], 足=TF[b], 指標=NAMES[i], 向き=SIDE[d], 前半の回数=int(N[a, b, i, d]), 前半=r4(s1[a, b, i, d]), 後半=r4(s2[a, b, i, d]), 後半_費用2倍=r4(d2[a, b, i, d])))
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print(T.to_string(index=False))
    z = (s1c[2:] >= 1) & (s2[2:] >= 1)
    print("11の市場で両方1以上：", [(list(TG)[a + 2], TF[b], NAMES[i], SIDE[d], r4(s1[a + 2, b, i, d]), r4(s2[a + 2, b, i, d])) for a, b, i, d in zip(*np.where(z))])


def more():
    """後から足した確かめ（判定は変えない）：費用とスワップがなかったとしたら"""
    M = {nm: Mk(nm) for nm in TG}
    V = np.zeros((13, 3, 28, 2, NM))                                     # 費用なし・費用あり（両方の向き）
    for a, nm in enumerate(TG):
        for b, tf in enumerate(TF):
            B = M[nm].B[tf]
            z = np.zeros(len(B["t"]))
            for i in range(28):
                V[a, b, i, 0] = months(B["S"][i], 0, B["g"], z, z, B["m"], 0)[0][0, 0]
                V[a, b, i, 1] = months(B["S"][i], 0, B["g"], B["fee"], B["w"], B["m"], 0)[0][0, 0]
    GR = {"暗号（2）": slice(0, 2), "金": slice(2, 3), "株価指数（6）": slice(3, 9), "為替（4）": slice(9, 13)}
    out = []
    for g, k in GR.items():
        for fam, q in (("勢いについていく", slice(0, TREND)), ("逆張り", slice(TREND, 28))):
            for b, tf in enumerate(TF):
                x = V[k, b, q]
                f = lambda y, a, c: r4(np.median(stab(y[..., a:c])))     # noqa: E731
                out.append(dict(市場=g, なかま=fam, 足=tf, 費用の前_前半=f(x[:, :, 0], A0, A1), 費用の前_後半=f(x[:, :, 0], A1, NM), 費用の後_前半=f(x[:, :, 1], A0, A1), 費用の後_後半=f(x[:, :, 1], A1, NM), 費用の前に両方プラス=f"{int(((stab(x[:, :, 0, A0:A1]) > 0) & (stab(x[:, :, 0, A1:]) > 0)).sum())}/{x.shape[0] * x.shape[1]}"))
    D = pd.DataFrame(out)
    D.to_csv(os.path.join(OUT, "free.csv"), index=False)
    print(D.to_string(index=False))
    al = stab(V[:, :, :, 0, A0:])
    T = []
    for x in np.argsort(-al[2:].ravel())[:15]:
        a, b, i = np.unravel_index(x, al[2:].shape)
        T.append(dict(市場=list(TG)[a + 2], 足=TF[b], 指標=NAMES[i], 費用の前=r4(al[a + 2, b, i]), 前半=r4(stab(V[a + 2, b, i, 0, A0:A1])), 後半=r4(stab(V[a + 2, b, i, 0, A1:])), 費用の後=r4(stab(V[a + 2, b, i, 1, A0:]))))
    print("11の市場で、費用の前がいちばん良かった15通り\n", pd.DataFrame(T).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, check2=check2, run=run, more=more)[CMD]()
