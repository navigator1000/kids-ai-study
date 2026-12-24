#!/usr/bin/env python3
"""有名な指標を毎年選び直したら、ケルトナーにたどり着けたか（第68部、2026-12-24）。計画書 research/trend_pick.md。

使い方：python3 -I -W ignore project/tools/tp_lab.py <2015年からの15分足> <cache_bw> <12銘柄の1時間足> <コインベースの1時間足> check|run|rank|mix|dec
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D15, BW, D1, CB, CMD = sys.argv[1:6]
sys.argv = ["x", D1, BW, "x"]
import kc_lab as KC                                                      # noqa: E402

BL = KC.BL
OUT = os.path.join(HERE, "..", "research", "trend_pick")
Y0, NM = 2015, 143                                                       # 月は2015年1月から2026年11月まで
MI = lambda y, m=1: (y - Y0) * 12 + m - 1                                # noqa: E731
TF = ("1時間", "4時間", "日足")
SIDE = ("両方", "買いだけ")
r4, stab = BL.r4, BL.stab
KELT = 28 + 18                                                           # 4時間足 × ケルトナー


def indicators():
    """第66部の道具から、指標の部分だけを読む"""
    src = open(os.path.join(HERE, "pi_lab.py"), encoding="utf-8").read()
    ns = {"__name__": "pi", "np": np, "pd": pd, "njit": njit}
    exec(src[src.index("NAMES = ["):src.index("TREND = 20")], ns)
    exec(src[src.index("@njit(cache=False)\ndef ema"):src.index("@njit(cache=False)\ndef months")], ns)
    return ns["states"], ns["NAMES"]


STATES, NAMES = indicators()


@njit(cache=False)
def money(s, p, atr, m, cost, sw, z0, k, nm):
    """見る時刻（12時間ごと）に s[i] へそろえる。戻り値：費用の後・費用2倍 × 月（1R＝1%）、持った月の印"""
    N = len(s)
    R = np.zeros((2, nm))
    H = np.zeros(nm)
    q, z = 0, 0.0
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
            R[0, m[i]] -= f
            R[1, m[i]] -= 2 * f
            q = w
        if q:
            H[m[i]] = 1
            g = q * (p[i + 1] - p[i]) * z - (sw * .5 / 365 * p[i] * z if q > 0 else 0.0)
            R[0, m[i]] += g
            R[1, m[i]] += g
    return R, H


class Coin:
    """1時間足（t：1970年からの時間の番号）と、28の指標を3つの足で"""
    def __init__(self, a, H=None):
        if H is None:
            d = pd.read_csv(os.path.join(D15, a + "_15m.csv"), index_col=0, parse_dates=True)
            H = pd.DataFrame(dict(o=d.open, h=d.high, l=d.low, c=d.close)).resample("h").agg(dict(o="first", h="max", l="min", c="last"))
        ix = pd.date_range(H.index[0].normalize() + pd.Timedelta(days=1), H.index[-1], freq="h")
        c = H.c.reindex(ix).ffill()
        self.c = c.to_numpy()
        self.o, self.h, self.l = (H[k].reindex(ix).fillna(c.shift()).fillna(c).to_numpy() for k in "ohl")
        self.t = ((ix - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)).to_numpy()
        self.a, self.cost, self.sw = a, *((.000535, .2549) if a == "BTC" else (.001714, .3549))
        self.mem = {}

    def bars(self, n, off):
        """n 時間足を、世界標準時の off 時（n で割った余り）で区切る。最後の値は、その足が終わる時刻"""
        i0 = (off - int(self.t[0])) % n
        k = (len(self.t) - i0) // n
        cut = lambda x: x[i0:i0 + n * k].reshape(k, n)                   # noqa: E731
        return cut(self.o)[:, 0], cut(self.h).max(1), cut(self.l).min(1), cut(self.c)[:, -1], self.t[i0 + n - 1:i0 + n * k:n] + 1

    def st(self, n, off):
        off %= n
        if (n, off) not in self.mem:
            o, h, l, c, e = self.bars(n, off)
            tr = np.fmax(h, np.r_[np.nan, c[:-1]]) - np.fmin(l, np.r_[np.nan, c[:-1]])
            self.mem[n, off] = (STATES(o, h, l, c), e, pd.Series(tr).rolling(14).mean().to_numpy() if n == 24 else None)
        return self.mem[n, off]

    def look(self, h):
        """見る時刻（世界標準時の h 時と h+12 時）ごとの、84通りの持ち方・値段・日足 ATR・月"""
        t = np.arange(self.t[0] + (h - self.t[0]) % 12, self.t[-1] + 1, 12)
        X = []
        for n in (1, 4, 24):
            S, e, atr = self.st(n, h)
            b = np.searchsorted(e, t, side="right") - 1
            if n < 24:
                assert (e[b[b >= 0]] == t[b >= 0]).all()
            X.append(np.where(b >= 0, S[:, np.maximum(b, 0)], 0))
        A = np.where(b >= 0, atr[np.maximum(b, 0)], np.nan)
        d = pd.to_datetime(t * 3600, unit="s")
        m = np.asarray((d.year - Y0) * 12 + d.month - 1)
        return np.concatenate(X).astype(np.int8), self.o[t - self.t[0]], A, np.where(m < NM, m, -1).astype(np.int64)

    def table(self, h, shift=0.0):
        """168通り × 費用（1倍・2倍）× 月 と、持った月の印"""
        S, p, A, m = self.look(h)
        k = int(shift * len(p))
        V, H = np.zeros((168, 2, NM)), np.zeros((168, NM))
        for i in range(84):
            for j in range(2):
                s = S[i] if j == 0 else np.maximum(S[i], 0)
                V[2 * i + j], H[2 * i + j] = money(s, p, A, m, self.cost, self.sw, 30, k, NM)
        return V, H


def name(i):
    return f"{NAMES[i // 2 % 28]}（{TF[i // 56]}・{SIDE[i % 2]}）"


def pick(V, H, r, top=1):
    """毎年 r 月（0〜11）に、2015年10月からその前の月までの成績で選ぶ。戻り値：月の成績（費用1倍・2倍）と、選んだ番号"""
    out, log = np.full((2, NM), np.nan), []
    for b in range(MI(2018) + r, NM, 12):
        x = V[:, 0, 9:b]
        sd = x.std(1)
        sc = np.where((sd > 0) & (H[:, 9:b].mean(1) >= .6) & (x.mean(1) > 0), x.mean(1) / np.where(sd > 0, sd, 1), -np.inf)
        q = np.argsort(-sc, kind="stable")[:top]
        q = q[np.isfinite(sc[q])]
        out[:, b:b + 12] = V[q][:, :, b:b + 12].mean(0) if len(q) else 0
        log.append((b, q.tolist()))
    return out, log


def tables(C, h, shift=0.0):
    a, b = (C[k].table(h, shift) for k in ("BTC", "ETH"))
    return (a[0] + b[0]) / 2, np.maximum(a[1], b[1])


def check():
    C = {a: Coin(a) for a in ("BTC", "ETH")}
    # 1. 第67部のケルトナーと同じになるか
    for a in C:
        V, _ = C[a].table(0)
        R = KC.Coin(a).one(0)[0]
        x, y = V[2 * KELT, 0, MI(2019):], R[1][24:] * 2
        print(a, "第67部のケルトナーとの月ごとの相関", r4(np.corrcoef(x, y)[0, 1], 5), "　安定度", r4(stab(x), 3), r4(stab(y), 3))
        assert np.corrcoef(x, y)[0, 1] > .9995
    # 2. 先をのぞいていないか：途中で切った値段でも、その時までの持ち方は同じ
    rng, bad, n = np.random.default_rng(68), 0, 0
    for a in C:
        d = pd.read_csv(os.path.join(D15, a + "_15m.csv"), index_col=0, parse_dates=True)
        H = pd.DataFrame(dict(o=d.open, h=d.high, l=d.low, c=d.close)).resample("h").agg(dict(o="first", h="max", l="min", c="last"))
        for h in (0, 5):
            t = pd.Timestamp("2018-01-01") + pd.Timedelta(hours=int(rng.integers(0, 70000)) // 12 * 12 + h)
            G = H[:t].copy()
            G.loc[t, ["h", "l", "c"]] = G.loc[t, "o"]                    # 見る時刻の始値だけ分かっている
            K = Coin(a, G)
            S, p, A, m = K.look(h)
            S0, p0, A0, _ = C[a].look(h)
            k = len(p)
            assert p[-1] == p0[k - 1] and K.t[-1] == (t - pd.Timestamp("1970-01-01")) // pd.Timedelta(hours=1)
            bad += int((S != S0[:, :k]).sum()) + int((np.nan_to_num(A) != np.nan_to_num(A0[:k])).sum())
            n += S.size
    print("途中で切った時の持ち方", n, "個、違い", bad)
    assert bad == 0
    # 3. 選び直しを、素直な書き方で
    V, H = tables(C, 3)
    bad = 0
    for r in (0, 4, 11):
        out, log = pick(V, H, r)
        for b, q in log:
            best, w = None, None
            for i in range(168):
                x = [V[i, 0, j] for j in range(9, b)]
                if sum(H[i, j] for j in range(9, b)) / len(x) < .6 or sum(x) <= 0:
                    continue
                mu = sum(x) / len(x)
                sc = mu / (sum((u - mu) ** 2 for u in x) / len(x)) ** .5
                if best is None or sc > best + 1e-12:
                    best, w = sc, i
            bad += [w] != q
            e = min(b + 12, NM)
            bad += abs(out[0, b:e] - V[w, 0, b:e]).max() > 1e-12
    print("選び直しの数え直し、違い", bad)
    assert bad == 0
    # 4. 1つの形の成績を、売買を追って数え直す
    bad = 0
    for _ in range(25):
        a, h, i = str(rng.choice(["BTC", "ETH"])), int(rng.integers(12)), int(rng.integers(168))
        S, p, A, m = C[a].look(h)
        s = S[i // 2].astype(int)
        s = np.maximum(s, 0) if i % 2 else s
        V, _ = C[a].table(h)
        got, pos, z = np.zeros(NM), 0, 0.0
        for j in range(30, len(p) - 1):
            if m[j] < 0 or not A[j] > 0:
                pos = 0
                continue
            if s[j] != pos:
                got[m[j]] -= C[a].cost / 2 * p[j] * z * (pos != 0)
                z = 1 / A[j]
                got[m[j]] -= C[a].cost / 2 * p[j] * z * (s[j] != 0)
                pos = s[j]
            got[m[j]] += pos * (p[j + 1] - p[j]) * z - (C[a].sw / 730 * p[j] * z if pos > 0 else 0)
        bad += abs(got - V[i, 0]).max() > 1e-9
    print("成績の数え直し 25通り、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    C = {a: Coin(a) for a in ("BTC", "ETH")}
    M19, M21, M22, M24 = MI(2019), MI(2021), MI(2022), MI(2024)
    # 2：見ていない2015年9月〜2017年7月のケルトナー
    lo, hi = MI(2015, 9), MI(2017, 8)

    def old(shift=None):
        v = np.zeros(NM)
        for a in C:
            S, p, A, m = C[a].look(0)
            z = m < hi
            s = S[KELT][z]
            k = 0 if shift is None else int(shift * z.sum())
            w = money(s, p[z], A[z], m[z], C[a].cost, C[a].sw, 30, k, NM)[0][0]
            if a == "ETH":
                w[:MI(2016, 8)] = 0
            v += w / 2
        return v[lo:hi]
    v = old()
    rng = np.random.default_rng(680)
    fk = np.array([stab(old(u)) for u in rng.uniform(.05, .95, 2000)])
    each = {}
    for a in C:
        w = C[a].table(0)[0][2 * KELT, 0]
        x = w[lo:hi] if a == "BTC" else w[MI(2016, 8):hi]
        each[a] = (r4(stab(x)), r4(x.sum(), 1))
    l2 = stab(v) >= 1 and stab(v) > np.quantile(fk, .95)
    hs = []
    for h in range(12):
        x = sum(C[a].table(h)[0][2 * KELT, 0] / 2 for a in C)
        hs.append(stab(x[lo:hi]))
    print("2015年9月〜2017年7月のケルトナー（9時と21時）安定度", r4(stab(v)), "　合計", r4(v.sum(), 1), "%　でたらめの真ん中・95点", r4(np.median(fk)), r4(np.quantile(fk, .95)), "　銘柄ごと（安定度・合計）", each, "　見る時刻12通りの真ん中・最低", r4(np.median(hs)), r4(min(hs)))
    W, log, KE = [], [], []
    for h in range(12):
        V, H = tables(C, h)
        ke = V[2 * KELT]
        P = BL.pair(h)
        for r in range(12):
            y, lg = pick(V, H, r)
            y3, _ = pick(V, H, r, 3)
            pk = {s: BL.picks(R, r) for s, (_, R) in P.items()}
            T = pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in P.items()])
            b = np.r_[np.zeros(24), BL.months(T) * 2]                    # 2015年からの番号へ、1R＝1%
            m0 = max(M19, max(p[0][0] for p in pk.values()) + 24)
            q = dict(見る時刻=h, 選び直し=r + 1, オススメ=stab(b[m0:]), オススメ_2022=stab(b[M22:]))
            for nm, x in (("選び直す", y[0]), ("上位3つ", y3[0]), ("ケルトナー", ke[0])):
                z = b[M19:M22].std() / x[M19:M22].std()
                q.update({nm: stab(x[M19:]), nm + "_2021から23": stab(x[M21:M24]), nm + "_2024から26": stab(x[M24:]), nm + "_2022": stab(x[M22:]), nm + "_足す": stab((b + z * x)[m0:]), nm + "_足す2022": stab((b + z * x)[M22:]), nm + "_相関": np.corrcoef(b[m0:], x[m0:])[0, 1], nm + "_1年": 12 * x[M19:].mean()})
            q.update({"選び直す_費用2倍": stab(y[1][M19:]), "上位3つ_費用2倍": stab(y3[1][M19:]), "ケルトナー_費用2倍": stab(ke[1][M19:])})
            W.append(q)
            log += [dict(見る時刻=h, 選び直し=f"{Y0 + b0 // 12}-{b0 % 12 + 1:02d}", 選んだ形=name(i[0]) if i else "なし", 次の12か月=r4(np.nansum(y[0][b0:b0 + 12]), 1)) for b0, i in lg]
    W, log = pd.DataFrame(W), pd.DataFrame(log)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    log.to_csv(os.path.join(OUT, "picks.csv"), index=False)
    md = W.median(numeric_only=True)
    M = [dict(形="オススメの形だけ", 二〇一九年から=r4(md.オススメ), 二〇二二年から=r4(md.オススメ_2022))]
    for nm in ("選び直す", "上位3つ", "ケルトナー"):
        M.append(dict(形=nm + " だけ", 二〇一九年から=r4(md[nm]), 二〇二二年から=r4(md[nm + "_2022"]), 二一から二三=r4(md[nm + "_2021から23"]), 二四から二六=r4(md[nm + "_2024から26"]), 費用2倍=r4(md[nm + "_費用2倍"]), 一年=r4(md[nm + "_1年"], 1), 相関=r4(md[nm + "_相関"])))
        M.append(dict(形="オススメ＋" + nm, 二〇一九年から=r4(md[nm + "_足す"]), 二〇二二年から=r4(md[nm + "_足す2022"]), 上がった通り=f"{int((W[nm + '_足す'] > W.オススメ).sum())}・{int((W[nm + '_足す2022'] > W.オススメ_2022).sum())}"))
    M = pd.DataFrame(M).fillna("")
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.to_string(index=False))
    l = [md["選び直す"] >= .7 and md["選び直す_2022"] >= .5, l2, md["選び直す_足す"] - md.オススメ >= .1 and md["選び直す_足す2022"] - md.オススメ_2022 >= .1, md["選び直す"] >= 1 and md["選び直す_2021から23"] >= .5 and md["選び直す_2024から26"] >= .5 and md["選び直す_費用2倍"] >= .5]
    print("線", "".join("○" if x else "×" for x in l))
    log["年"] = log.選び直し.str[:4]
    print("いちばん多く選ばれた形\n", log[log.年 >= "2019"].選んだ形.value_counts().head(12).to_string())
    print("9時と21時・1月の選び方\n", log[(log.見る時刻 == 0) & log.選び直し.str.endswith("-01")].to_string(index=False))
    pd.DataFrame([dict(安定度=r4(stab(v)), 合計=r4(v.sum(), 1), でたらめの真ん中=r4(np.median(fk)), でたらめの95点=r4(np.quantile(fk, .95)), BTC=each["BTC"], ETH=each["ETH"], 見る時刻12通りの真ん中=r4(np.median(hs)), 最低=r4(min(hs)))]).to_csv(os.path.join(OUT, "old.csv"), index=False)


def dec():
    """参考：2026年12月（24日まで）。コインベースの1時間足で、11月から続けて数える"""
    for a in ("BTC", "ETH"):
        x = np.load(os.path.join(CB, a + ".npy"))
        H = pd.DataFrame(dict(o=x[:, 3], h=x[:, 2], l=x[:, 1], c=x[:, 4]), index=pd.to_datetime(x[:, 0], unit="s"))
        K = Coin(a, H)
        for h in (0,):
            S, p, A, _ = K.look(h)
            t = np.arange(K.t[0] + (h - K.t[0]) % 12, K.t[-1] + 1, 12)
            d = pd.to_datetime(t * 3600, unit="s")
            m = np.where((d.year == 2026) & (d.month == 12), 1, 0).astype(np.int64)
            R, _ = money(S[KELT], p, A, m, K.cost, K.sw, 30, 0, 2)
            z = np.where((d.year == 2026) & (d.month == 12))[0]
            s = S[KELT]
            ch = [(str(d[i])[5:16], int(s[i]), r4(p[i], 1)) for i in z if s[i] != s[i - 1]]
            print(a, "12月", str(d[z[-1]])[:16], "まで　値段", r4(p[z[0]], 1), "→", r4(p[z[-1]], 1), f"（{100 * (p[z[-1]] / p[z[0]] - 1):+.1f}%）　ケルトナー", r4(R[0, 1], 2), "%（1R＝1%）　月初の持ち方", int(s[z[0]]), "　変わった時（世界標準時）", ch)


def rank():
    """後から足した確かめ（判定は変えない）：4時間足の20の指標のうち、ケルトナーは見ていないデータでも上の方にいるか"""
    import itertools
    lo, hi, M19, M22 = MI(2015, 9), MI(2017, 8), MI(2019), MI(2022)
    J = [2 * (28 + i) for i in range(20)]                                # 4時間足・両方の向き・勢いについていく20個
    C = {a: Coin(a) for a in ("BTC", "ETH")}
    old, new, nw2 = [], [], []
    for h in range(12):
        a, b = (C[k].table(h)[0][J, 0] for k in ("BTC", "ETH"))
        z = b.copy()
        z[:, :MI(2016, 8)] = 0
        old.append(stab_(((a + z) / 2)[:, lo:hi]))
        new.append(stab_(((a + b) / 2)[:, M19:]))
        nw2.append(stab_(((a + b) / 2)[:, M22:]))
    old, new, nw2 = (np.median(x, 0) for x in (old, new, nw2))
    V, f0 = {}, {}
    for a in KC.NEW:
        x = np.load(os.path.join(D1, a + ".npy"))
        H = pd.DataFrame(dict(o=x[:, 1], h=x[:, 2], l=x[:, 3], c=x[:, 4]), index=pd.to_datetime(x[:, 0], unit="s"))
        K = Coin(a, H)
        V[a] = np.stack([K.table(h)[0][J, 0] for h in (0, 3, 6, 9)])     # 見る時刻4通り
        f0[a] = KC.first(KC.Coin(a)) + 24
    ten, ten2 = [], []
    for w in range(4):
        q = [stab_((V[a][w] + V[b][w])[:, max(f0[a], f0[b]):]) for a, b in itertools.combinations(KC.NEW, 2)]
        u = [stab_((V[a][w] + V[b][w])[:, max(f0[a], f0[b], M22):]) for a, b in itertools.combinations(KC.NEW, 2)]
        ten.append(np.median(q, 0))
        ten2.append(np.median(u, 0))
    ten, ten2 = np.median(ten, 0), np.median(ten2, 0)
    R = lambda v: pd.Series(-v).rank().astype(int).to_numpy()            # noqa: E731
    D = pd.DataFrame(dict(指標=NAMES[:20], BTCとETH_2019年から=new.round(2), 順位=R(new), BTCとETH_2022年から=nw2.round(2), 見ていない2015から17年=old.round(2), 順位_2015=R(old), 見ていない10銘柄の45組=ten.round(2), 順位_10銘柄=R(ten), 十銘柄_2022年から=ten2.round(2)))
    D["見ていない2つの順位の和"] = D.順位_2015 + D.順位_10銘柄
    D = D.sort_values("見ていない2つの順位の和")
    D.to_csv(os.path.join(OUT, "rank.csv"), index=False)
    print(D.to_string(index=False))
    print("順位の相関：2019年からと2015〜17年", r4(np.corrcoef(R(new), R(old))[0, 1]), "　2019年からと10銘柄", r4(np.corrcoef(R(new), R(ten))[0, 1]), "　2015〜17年と10銘柄", r4(np.corrcoef(R(old), R(ten))[0, 1]))
    print("20個の真ん中", r4(np.median(new)), r4(np.median(nw2)), r4(np.median(old)), r4(np.median(ten)), r4(np.median(ten2)))


def mix():
    """後から足した確かめ（判定は変えない）：選ばずに、4時間足の20の指標を全部20分の1ずつ持つ"""
    J = [2 * (28 + i) for i in range(20)]
    C = {a: Coin(a) for a in ("BTC", "ETH")}
    M19, M22 = MI(2019), MI(2022)
    W, corr = [], []
    for h in range(12):
        V, _ = tables(C, h)
        x, x2 = V[J, 0].mean(0), V[J, 1].mean(0)
        P = BL.pair(h)
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in P.items()}
            b = np.r_[np.zeros(24), BL.months(pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in P.items()])) * 2]
            m0 = max(M19, max(p[0][0] for p in pk.values()) + 24)
            z = b[M19:M22].std() / x[M19:M22].std()
            q = dict(元=stab(b[m0:]), 元_2022=stab(b[M22:]), だけ=stab(x[M19:]), だけ_2022=stab(x[M22:]), だけ_費用2倍=stab(x2[M19:]), 相関=np.corrcoef(b[m0:], x[m0:])[0, 1])
            for tx, k in (("半分", .5), ("同じ", 1.0)):
                q.update({f"足す_{tx}": stab((b + k * z * x)[m0:]), f"足す_{tx}_2022": stab((b + k * z * x)[M22:])})
            W.append(q)
            corr.append([np.corrcoef(b[m0:], V[j, 0, m0:])[0, 1] for j in J])
    W = pd.DataFrame(W)
    md = W.median()
    print("20個を20分の1ずつ（144通りの真ん中）\n", md.round(2).to_string())
    print("上がった通り（同じ量）", int((W.足す_同じ > W.元).sum()), int((W.足す_同じ_2022 > W.元_2022).sum()), "　20個それぞれとオススメの形の相関の真ん中", r4(np.median(corr)))
    md.round(3).to_csv(os.path.join(OUT, "mix.csv"))


def stab_(x):
    s = x.std(-1, ddof=1)
    return np.where(s > 0, x.mean(-1) / np.where(s > 0, s, 1) * 12 ** .5, 0)


if __name__ == "__main__":
    dict(check=check, run=run, rank=rank, mix=mix, dec=dec)[CMD]()
