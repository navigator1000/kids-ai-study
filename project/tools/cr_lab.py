#!/usr/bin/env python3
"""強いコインを買い、弱いコインを売る（第71部、2026-12-24）。計画書 research/cross_rank.md。

使い方：python3 -I -W ignore project/tools/cr_lab.py <全銘柄の日足 npz> <a144.npy> check|run|more
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DAY, A144, CMD = sys.argv[1:4]
OUT = os.path.join(HERE, "..", "research", "cross_rank")
STABLE = set("RWUSD BFUSD RLUSD USDE USDS U USD1 USDC XUSD BUSD USDP FDUSD TUSD UST PAX KGST USDSB USDSOLD SUSD DAI EUR EURI AEUR GBP AUD PAXG XAUT WBTC WBETH BETH BNSOL USDEB".split())
COST, SWAP = .001714, .3549 / 365
LS, KS, TOP = (7, 14, 21, 28), (3, 5), 20
NM = 119                                                                 # 月は2017年1月から
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def stab(v):
    return float(v.mean() / v.std(ddof=1) * 12 ** .5)


def load():
    z = np.load(DAY)
    keep = []
    for s in z.files:
        a, d0 = s[:-4], pd.to_datetime(int(z[s][0, 0]), unit="D")
        if a in STABLE or re.search(r"(UP|DOWN|BULL|BEAR)$", a) and a not in ("JUP", "SYRUP"):
            continue
        if a.endswith("B") and d0 >= pd.Timestamp("2026-06-11"):         # 株を写した銘柄
            continue
        keep.append(s)
    ix = np.arange(min(int(z[s][0, 0]) for s in keep), int(pd.Timestamp("2026-11-30").to_datetime64().astype("datetime64[D]").astype(int)) + 1)
    n = len(ix)
    O, C, V = (np.full((n, len(keep)), np.nan) for _ in range(3))
    for j, s in enumerate(keep):
        x = z[s]
        i = x[:, 0].astype(int) - ix[0]
        q = i < n
        O[i[q], j], C[i[q], j], V[i[q], j] = x[q, 1], x[q, 4], x[q, 5]
    return pd.to_datetime(ix, unit="D"), [s[:-4] for s in keep], O, C, V


class Uni:
    def __init__(self):
        self.d, self.nm, self.O, self.C, self.V = load()
        ok = np.isfinite(self.O)
        self.ok = ok
        age = np.cumsum(ok, 0)
        v = pd.DataFrame(self.V).rolling(30, min_periods=30).mean().shift(1).to_numpy()          # 前の日までの30日
        v = np.where(ok & (age > 60), v, np.nan)
        self.v = v
        self.top = np.full((len(self.d), TOP), -1)
        for t in range(len(self.d)):
            q = np.where(np.isfinite(v[t]))[0]
            if len(q) >= 10:
                q = q[np.argsort(-v[t, q], kind="stable")][:TOP]
                self.top[t, :len(q)] = q
        self.m = np.asarray((self.d.year - 2017) * 12 + self.d.month - 1)
        # 日ごとの持ち値：始値から次の日の始値まで。次の日がなければ、その日の終値で閉じる
        nx = np.vstack([self.O[1:], np.full(self.O.shape[1], np.nan)])
        self.nx = np.where(np.isfinite(nx), nx, self.C)

    def past(self, t, L):
        """t の朝9時の始値が、L 日前の始値から何倍になったか"""
        q = self.top[t][self.top[t] >= 0]
        if t - L < 0:
            return q, np.full(len(q), np.nan)
        return q, self.O[t, q] / self.O[t - L, q] - 1


def book(U, L, k, w, rng=None):
    """週ごとの組。戻り値：[(t, 買い, 売り)]。rng があれば、でたらめに選ぶ"""
    out = []
    t0 = int(np.argmax(U.d >= pd.Timestamp("2018-01-01")))
    for t in range(t0, len(U.d) - 1):
        if U.d[t].dayofweek != w:
            continue
        q, r = U.past(t, L)
        z = np.isfinite(r)
        q, r = q[z], r[z]
        if len(q) < max(10, 2 * k):
            continue
        s = rng.permutation(len(q)) if rng is not None else np.argsort(-r, kind="stable")
        out.append((t, q[s[:k]], q[s[-k:]]))
    return out


def pay(U, B, side):
    """月の成績（資金に対する割合。買い1・売り1の金額）。side：AB＝買いと売り、B＝買いだけ。戻り値：費用の前・後・2倍、週ごとの入れ替え"""
    n = len(U.nm)
    G, F, S = np.zeros(NM), np.zeros(NM), np.zeros(NM)
    w0 = np.zeros(n)
    turn = 0.0
    for t, a, b in B:
        w = np.zeros(n)
        if side != "S":
            w[a] += 1 / len(a)
        if side in ("AB", "S"):
            w[b] -= 1 / len(b)
        x = np.abs(w - w0).sum() * COST / 2
        turn += np.abs(w - w0).sum() / 2
        F[U.m[t]] += x
        h = np.where(w != 0)[0]
        p0 = U.O[t, h]
        last = p0.copy()
        live = np.ones(len(h), bool)
        for u in range(t, min(t + 7, len(U.d))):
            live &= U.ok[u, h]                                            # 売買が止まったら、最後の終値で閉じたまま
            p = np.where(live, U.nx[u, h], last)
            if U.m[u] < NM:
                G[U.m[u]] += (w[h] * (p - last) / p0).sum()
                S[U.m[u]] += (np.maximum(w[h], 0) * last / p0 * live).sum() * SWAP
            last = p
        w0 = w
    return np.vstack([G, G - F - S, G - 2 * F - S]), turn / max(len(B), 1)


def check():
    U = Uni()
    print("使う銘柄", len(U.nm), "　20銘柄がそろう最初の日", U.d[int(np.argmax((U.top >= 0).sum(1) >= 20))].date(), "　10銘柄", U.d[int(np.argmax((U.top >= 0).sum(1) >= 10))].date())
    for d in ("2019-01-07", "2022-05-09", "2022-11-07", "2026-11-23"):
        t = int(np.where(U.d == d)[0][0])
        print(d, [U.nm[j] for j in U.top[t] if j >= 0])
    # 先をのぞいていないか、素直な数え直し
    rng, bad, n = np.random.default_rng(71), 0, 0
    day = {s: np.load(DAY)[s + "USDT"] for s in U.nm}
    D = {s: {int(q[0]): q for q in x} for s, x in day.items()}
    e0 = int(U.d[0].to_datetime64().astype("datetime64[D]").astype(int))
    for t in rng.choice(np.arange(520, len(U.d) - 8), 40, replace=False):
        e = e0 + int(t)
        v = {}
        for s in U.nm:
            x = D[s]
            if e not in x or sum(1 for u in x if u <= e) <= 60:
                continue
            q = [x[u][5] for u in range(e - 30, e) if u in x]
            if len(q) == 30:
                v[s] = sum(q) / 30
        top = sorted(v, key=lambda s: -v[s])[:TOP]
        bad += top != [U.nm[j] for j in U.top[t] if j >= 0]
        q, r = U.past(int(t), 21)
        for j, y in zip(q, r):
            s = U.nm[j]
            g = D[s][e][1] / D[s][e - 21][1] - 1 if e - 21 in D[s] else np.nan
            bad += not (np.isnan(g) and np.isnan(y)) and abs(g - y) > 1e-12
            n += 1
    print("20銘柄の選び方と過去の動きの数え直し", n, "個、違い", bad)
    assert bad == 0
    B = book(U, 21, 5, 0)
    R, _ = pay(U, B, "AB")
    G, F = np.zeros(NM), np.zeros(NM)
    old = {}
    for t, a, b in B:
        w = {U.nm[j]: .2 for j in a}
        for j in b:
            w[U.nm[j]] = w.get(U.nm[j], 0) - .2
        F[U.m[t]] += COST / 2 * sum(abs(w.get(s, 0) - old.get(s, 0)) for s in set(w) | set(old))
        old = w
        for s, y in w.items():
            e = e0 + t
            p0 = last = D[s][e][1]
            for u in range(e, e + 7):
                m = U.m[min(u - e0, len(U.d) - 1)]
                if u - e0 >= len(U.d) or u not in D[s]:
                    break
                p = D[s][u + 1][1] if u + 1 in D[s] and u + 1 - e0 < len(U.d) else D[s][u][4]
                G[m] += y * (p - last) / p0
                if y > 0:
                    F[m] += y * last / p0 * SWAP
                last = p
    d = max(np.abs(G - R[0]).max(), np.abs(G - F - R[1]).max())
    print("成績の数え直し", len(B), "週、違いの最大", d)
    assert d < 1e-9
    i = [k for k, (t, a, b) in enumerate(B) if any(U.nm[j] == "LUNA" for j in np.r_[a, b])]
    print("LUNA を売買した週（2022年5月の近く）", [(str(U.d[B[k][0]].date()), "買い" if any(U.nm[j] == "LUNA" for j in B[k][1]) else "売り") for k in i if "2022-04" <= str(U.d[B[k][0]].date()) <= "2022-06"])


def run():
    os.makedirs(OUT, exist_ok=True)
    U, rng = Uni(), np.random.default_rng(710)
    M19, M21, M22, M24 = 24, 48, 60, 84
    R = []
    keep = {}
    for L in LS:
        for k in KS:
            for w in range(7):
                B = book(U, L, k, w)
                for nm, side in (("A 買いと売り", "AB"), ("B 買いだけ", "B")):
                    v, tn = pay(U, B, side)
                    keep[nm, L, k, w] = v
                    R.append(dict(形=nm, L=L, k=k, 曜日=w, 費用の前=stab(v[0, M19:]), 費用の後=stab(v[1, M19:]), 二一から二三=stab(v[1, M21:M24]), 二四から二六=stab(v[1, M24:]), 二〇二二年から=stab(v[1, M22:]), 費用2倍=stab(v[2, M19:]), 前_2019から21=stab(v[0, M19:M22]), 前_2022から=stab(v[0, M22:]), 一年の前=1200 * v[0, M19:].mean(), 一年の後=1200 * v[1, M19:].mean(), 入れ替え=tn))
    R = pd.DataFrame(R)
    R.round(3).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    md = R.groupby("形").median(numeric_only=True)
    print("56通りの真ん中\n", md.drop(columns=["L", "k", "曜日"]).round(2).T.to_string())
    fk = {"AB": np.zeros(1000), "B": np.zeros(1000)}
    for j in range(1000):
        B = book_fast(U, 21, 5, 0, rng)
        for s in fk:
            fk[s][j] = stab(pay_fast(U, B, s)[M19:])
    main = {n: R[(R.形 == n) & (R.L == 21) & (R.k == 5) & (R.曜日 == 0)].iloc[0] for n in md.index}
    for n, s in (("A 買いと売り", "AB"), ("B 買いだけ", "B")):
        print("本筋", n, main[n].drop("形").astype(float).round(2).to_dict(), "　でたらめ1,000組（費用の前）の真ん中・95点", r4(np.median(fk[s])), r4(np.quantile(fk[s], .95)))
    a, b = md.loc["A 買いと売り"], md.loc["B 買いだけ"]
    l = [a.費用の前 >= .5 and main["A 買いと売り"].費用の前 > np.quantile(fk["AB"], .95)]
    for q in (a, b):
        l.append("★（仮）" if q.費用の後 >= 1 and min(q.二一から二三, q.二四から二六) >= .5 and q.費用2倍 >= .5 else "△" if q.費用の後 >= .5 and q.費用2倍 >= 0 else "×")
    print("線1", "○" if l[0] else "×", "　形A", l[1], "　形B", l[2])
    for n in md.index:
        print(n, "\n", R[R.形 == n].pivot_table(index="L", columns="k", values=["費用の前", "費用の後", "前_2022から"], aggfunc="median").round(2).to_string())
    V = keep["A 買いと売り", 21, 5, 0]
    print("本筋 A の年ごと（費用の前・後、%、買い1・売り1の金額）\n", pd.DataFrame({str(y): [r4(100 * V[c, 12 * (y - 2017):12 * (y - 2016)].sum(), 0) for c in (0, 1)] for y in range(2019, 2027)}, index=["前", "後"]).to_string())
    W = np.load(A144)                                                     # オススメの形の144通り
    for n in md.index:
        x = np.median([keep[n, L, k, w][1] for L in LS for k in KS for w in range(7)], 0)
        x = np.mean([keep[n, L, k, w][1] for L in LS for k in KS for w in range(7)], 0)
        q = []
        for y in W:
            z = y[M19:M22].std() / x[M19:M22].std()
            q.append([stab(y[M19:]), stab((y + z * x)[M19:]), stab(y[M22:]), stab((y + z * x)[M22:]), np.corrcoef(y[M19:], x[M19:])[0, 1]])
        q = np.median(q, 0)
        print("オススメの形に、56通りの平均を足す：", n, "　元", r4(q[0]), "→", r4(q[1]), "　2022年から", r4(q[2]), "→", r4(q[3]), "　相関", r4(q[4]))


def more():
    """後から足した確かめ（判定は変えない）：弱いコインを売るだけ・20銘柄を全部売るだけ・スワップがなかったら"""
    U = Uni()
    M19, M21, M22, M24 = 24, 48, 60, 84
    R, K = [], {}
    for L in LS:
        for k in KS:
            for w in range(7):
                B = book(U, L, k, w)
                K["弱いコインを売るだけ", L, k, w] = pay(U, B, "S")[0]
                if L == 21 and k == 5:
                    K["20銘柄を全部売るだけ", L, k, w] = pay(U, [(t, a, U.top[t][U.top[t] >= 0]) for t, a, b in B], "S")[0]
                v = pay(U, B, "AB")[0]
                G, F2 = v[0], v[1] - v[2]                                # F2：売買の費用だけ
                K["買いと売り、スワップがなかったら", L, k, w] = np.vstack([G, G - F2, G - 2 * F2])
    for (n, L, k, w), v in K.items():
        R.append(dict(形=n, L=L, k=k, 曜日=w, 費用の前=stab(v[0, M19:]), 費用の後=stab(v[1, M19:]), 二〇一九から二〇=stab(v[1, M19:M21]), 二一から二三=stab(v[1, M21:M24]), 二四から二六=stab(v[1, M24:]), 二〇二二年から=stab(v[1, M22:]), 費用2倍=stab(v[2, M19:]), 一年の後=1200 * v[1, M19:].mean(), 一番悪い月=100 * v[1, M19:].min()))
    R = pd.DataFrame(R)
    md = R.groupby("形").median(numeric_only=True).drop(columns=["L", "k", "曜日"]).round(2)
    print(md.T.to_string())
    md.to_csv(os.path.join(OUT, "more.csv"))
    W = np.load(A144)
    for n in md.index:
        x = np.mean([v[1] for q, v in K.items() if q[0] == n], 0)
        q = []
        for y in W:
            z = y[M19:M22].std() / x[M19:M22].std()
            q.append([stab(y[M19:]), stab((y + z * x)[M19:]), stab(y[M22:]), stab((y + z * x)[M22:]), np.corrcoef(y[M19:], x[M19:])[0, 1]])
        q = np.median(q, 0)
        print("オススメの形に足す：", n, "　元", r4(q[0]), "→", r4(q[1]), "　2022年から", r4(q[2]), "→", r4(q[3]), "　相関", r4(q[4]))
        print("   年ごと（費用の後、%）", {y: r4(100 * x[12 * (y - 2017):12 * (y - 2016)].sum(), 0) for y in range(2019, 2027)})


_P = {}


def weekly(U):
    """でたらめの組を速く数えるための、週ごとの銘柄の動き（日ごと・費用の前）"""
    if not _P:
        for t, a, b in book(U, 21, 5, 0):
            q, r = U.past(t, 21)
            q = q[np.isfinite(r)]
            p0 = U.O[t, q]
            last, live, D = p0.copy(), np.ones(len(q), bool), []
            for u in range(t, min(t + 7, len(U.d))):
                live &= U.ok[u, q]
                p = np.where(live, U.nx[u, q], last)
                D.append((p - last) / p0)
                last = p
            _P[t] = (np.array(D), U.m[t:t + len(D)])
    return _P


def book_fast(U, L, k, w, rng):
    P = weekly(U)
    return [(t, rng.permutation(D.shape[1])) for t, (D, m) in P.items()]


def pay_fast(U, B, side):
    v = np.zeros(NM + 1)
    for t, s in B:
        D, m = _P[t]
        g = D[:, s[:5]].mean(1) - (D[:, s[-5:]].mean(1) if side == "AB" else 0)
        np.add.at(v, np.minimum(m, NM), g)
    return v[:NM]


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
