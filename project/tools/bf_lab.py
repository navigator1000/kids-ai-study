#!/usr/bin/env python3
"""ランキング1位を超えられるか：通った形を、同じぶれの重さで一緒に回す（第82部、2026-12-24）。計画書 research/beat_first.md。

使い方：python3 -I -W ignore project/tools/bf_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> <2010〜2016年の1分足> <12銘柄の1時間足> <cache_bw> check|run|more   （more は環境変数 CBH にコインベースの1時間足の場所）
"""
import datetime as dt
import itertools
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, BW, CMD = sys.argv[8:11]
_A = sys.argv[:8]
sys.argv = _A + ["x"]
import mx_lab as MX                                                      # noqa: E402
L = MX.Y.I                                                               # ix_lab（S&P500 の押し目買い、スワップ年7.9%）
sys.argv = ["x", D1, BW, "x"]
import kc_lab as KC                                                      # noqa: E402
BL = KC.BL

RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "beat_first")
NM, M0, M1, CAP = 119, 24, 77, 975_000                                   # 月は2017年1月から。2019年1月が24番目、2023年6月が77番目
r4, stab = BL.r4, BL.stab
FIRST, FEE, NF = "MIX-ETH-RB2LSH|見た値", 1.6, 84                        # NF：始まりの時刻1つあたりの、でたらめの数（12倍で1,008組）
KEYS = "abcd"
CUT = dict(a=.64 / .94, c=.22, d=.47 / 1.13)                             # 見ていないデータまでの割り引き（b は数えて決める）


# ---------------------------------------------------------------- 形ごとの月の成績（費用1倍・2倍）
def leg_b():
    """ドル円：0.1ロットの円（pips × 100円）。2010年1月から204か月。
    戻り値：昔の値段のままの pips（判定に使う厳しい方）の費用1倍・2倍、1回ずつの表、月の番号、今の値段に直した pips（参考）の費用1倍・2倍"""
    T, O = MX.trades(), []
    for md, b in ((MX.OLD, dt.date(2016, 12, 31)), (_A[5], dt.date(2026, 11, 30))):
        MX.AF.MD = md
        D = [d.date() for d in T.d if (d.year <= 2016) == (md == MX.OLD)]
        assert max(D) <= b
        P, _ = MX.AF.load(D)
        g = 100 * (P[:, MX.A] - P[:, MX.B])
        hi = 100 * np.nanmax(MX.AF.highs(D, MX.A, MX.B) - P[:, [MX.A]], 1)
        O.append(pd.DataFrame(dict(d=pd.to_datetime(D), p=P[:, MX.A], raw=g, rs=np.where(hi >= MX.STOP, -MX.STOP - MX.SLIP, g))))
    T = T.merge(pd.concat(O), on="d", validate="1:1")
    assert len(T) == 1195 and np.abs(T.raw * MX.NOW / T.p - T.g).max() < 1e-9
    k = ((T.d.dt.year - 2010) * 12 + T.d.dt.month - 1).to_numpy()
    f = lambda g, fee: np.bincount(k, (g - fee) * 100, 204)[:203]        # noqa: E731  2026年11月まで
    return f(T.rs, FEE), f(T.rs, 2 * FEE), T, k, f(T.s, FEE), f(T.s, 2 * FEE)


class Dip:
    """S&P500 の押し目買い B：日本時間9時に売買。1R＝日足の ATR(14)、1R＝0.5%"""
    def __init__(self):
        d = L.load("GSPC")
        self.t, self.px = L.morning("GSPC", 0)
        tr = L.trades(d, "B")
        m = L.shift(d, tr, self.t)
        z = (m[:, 1] < len(self.t)) & (m[:, 1] > m[:, 0]) & (d.index[tr[:, 0]] >= self.t[0])
        w = (d.close / L.atr(d)).to_numpy()
        self.a, self.b, self.w = m[z, 0], m[z, 1], w[tr[z, 0]]
        self.wd = (d.close / L.atr(d)).reindex(self.t.normalize() - pd.Timedelta(days=1), method="ffill").to_numpy()
        self.mi = np.asarray((self.t.year - 2017) * 12 + self.t.month - 1)
        self.dd = np.r_[0.0, np.diff(self.t.to_numpy()).astype("timedelta64[h]").astype(float) / 24]

    def months(self, a, b, w, mult=1.0):
        v = np.zeros(NM)
        for i, j, q in zip(a.tolist(), b.tolist(), w.tolist()):
            g = np.diff(self.px[i:j + 1]) / self.px[i] - L.SWAP * self.dd[i + 1:j + 1] / 365
            g[0] -= mult * L.COST
            m = self.mi[i + 1:j + 1]
            z = (m >= 0) & (m < NM)
            np.add.at(v, m[z], q * g[z])
        return v * .5


def rb(P, r):
    """オススメの形：費用1倍・2倍の月の成績と、毎年1月に知っている「それまでのぶれ」"""
    x, x2, past = np.zeros(NM), np.zeros(NM), np.zeros((len(P), 10, 24)) * np.nan
    for q, (DD, R) in enumerate(P.values()):
        pk = [p for p in BL.picks(R, r) if p[2] is not None]
        T = BL.legs(DD, pk)
        at = np.where(T.coin == "BTC", DD["BTC"].atr[T.i], DD["ETH"].atr[T.i])
        fee = np.where(T.coin == "BTC", BL.COST["BTC"], BL.COST["ETH"]) * T.e / at
        x += np.bincount(T.m, T.net * .25, NM)[:NM]
        x2 += np.bincount(T.m, (T.net - fee) * .25, NM)[:NM]
        for y in range(2, 10):
            b = 12 * y
            on = [p for p in pk if p[0] <= b < p[1]]
            st, e = (on[0][2], b) if on else (pk[0][2], pk[0][0])        # まだ始まっていない年は、始まる時に知っている成績
            h = R[BL.ST.index(st), max(11, e - 24):e]
            past[q, y, -len(h):] = h
    return x, x2, np.nanstd(past.sum(0), 1, ddof=1)


def trail(v, off=0, lo=0):
    """毎年1月に知っている、直前24か月のぶれ。v の off 番目が2017年1月、lo は数え始めの月（2017年1月から）"""
    s = np.full(10, np.nan)
    for y in range(2, 10):
        h = v[max(off + lo, off + 12 * y - 24):off + 12 * y] if off == 0 else v[off + 12 * y - 24:off + 12 * y]
        s[y] = h.std(ddof=1)
    return s


def blend(X, S, keys, f=None):
    """X：{形: 月の成績}、S：{形: 年ごとのぶれ}。ぶれが同じになる量で足す（2019年から）"""
    y = np.arange(M0, NM) // 12
    return sum((X[k][M0:] if f is None else X[k][M0:] + f[k]) / S[k][y] for k in keys)


def five(v, v2=None):
    """2019年1月からの95か月の並びから：1位と同じ窓・2019年から・2021〜23年・2024〜26年・費用2倍"""
    return [stab(v[M1 - M0:]), stab(v), stab(v[24:60]), stab(v[60:]), stab(v2) if v2 is not None else np.nan]


NM_ = ("一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍")


def common():
    b1, b2, T, k, p1, p2 = leg_b()
    D = Dip()
    c1, c2 = D.months(D.a, D.b, D.w), D.months(D.a, D.b, D.w, 2.0)
    o, n = T[T.d < "2017"], T[T.d >= "2017"]
    CUT["b"] = (o.s.mean() - FEE) / (n.s.mean() - FEE)
    W = pd.read_csv(os.path.join(RES, "wild_all", "trades.csv"))
    t = pd.DatetimeIndex(pd.to_datetime(W["入った時刻_UTC"]))
    e = lambda q: np.bincount(np.asarray((t.year - 2017) * 12 + t.month - 1), (W["値動きパーセント"] / 100 - q * .000535) * W["量"], NM)[:NM]      # noqa: E731
    return dict(b=(b1, b2, T, k), p=(p1, p2), c=(c1, c2, D), e=(e(1), e(2)))


def one(h):
    """始まりの時刻1つ：12通りの選び直しの月と、でたらめ"""
    G = _G
    P = BL.pair(h)
    K = {a: KC.Coin(a) for a in BL.COINS}
    kd = {a: K[a].one(h) for a in K}
    d1, d2 = sum(q[0][1] for q in kd.values()) / 2, sum(q[0][2] for q in kd.values()) / 2
    b1, b2, T, kb = G["b"]
    c1, c2, D = G["c"]
    e1, e2 = G["e"]
    off = 84                                                             # b の並びで2017年1月は84番目
    Sb, Sc, Sd = trail(b1, off), trail(c1), trail(d1, 0, int(np.flatnonzero(d1)[0]))
    Se = np.where(np.arange(10) == 2, e1[24:36].std(ddof=1), trail(e1))  # 急落買いは2019年からしかないので、2019年だけはその年のぶれ（参考の数字）
    Se[3] = e1[24:36].std(ddof=1)
    X1 = dict(b=b1[off:], c=c1, d=d1, e=e1, p=G["p"][0][off:])
    X2 = dict(b=b2[off:], c=c2, d=d2, e=e2, p=G["p"][1][off:])
    Sp = trail(G["p"][0], off)
    rows, keep = [], []
    for r in range(12):
        a1, a2, Sa = rb(P, r)
        A1, A2, S = dict(X1, a=a1), dict(X2, a=a2), dict(a=Sa, b=Sb, c=Sc, d=Sd, e=Se, p=Sp)
        for n in range(1, 5):
            for q in itertools.combinations(KEYS, n):
                rows.append(dict(始まり=h, 月=r + 1, 組="".join(q), **dict(zip(NM_, five(blend(A1, S, q), blend(A2, S, q))))))
        for q, nm in (("abcde", "abcde"), ("p", "b（今の値段に直す）"), ("apcd", "abcd（ドル円を今の値段に直す）")):
            rows.append(dict(始まり=h, 月=r + 1, 組=nm, **dict(zip(NM_, five(blend(A1, S, q), blend(A2, S, q))))))
        cut = {k: -(1 - G["cut"][k]) * A1[k][M0:].mean() for k in KEYS}
        for q in ("a", "b", "c", "d", "ab", "abc", "abd", "abcd"):
            rows.append(dict(始まり=h, 月=r + 1, 組=q + " 割り引き", **dict(zip(NM_, five(blend(A1, S, q, cut))))))
        keep.append((h, r, blend(A1, S, "abcd"), A1["a"], A1["d"]))
    # でたらめ
    rng, F = np.random.default_rng(8200 + h), []
    Rs = [R for _, R in P.values()]
    sg = {a: (K[a].look(h),) for a in K}
    s0 = {a: KC.states(*sg[a][0][0], 20, 2.0)[sg[a][0][1]] for a in K}
    z0 = {a: int(np.searchsorted(sg[a][0][1], 60)) for a in K}
    ln = D.b - D.a
    for _ in range(NF):
        x, past = np.zeros(NM), np.full((10, 24), 0.0)
        for R in Rs:
            for y in range(2, 10):
                j = int(rng.integers(len(BL.ST)))
                x[12 * y:12 * y + 12] += R[j, 12 * y:12 * y + 12]
                g = R[j, max(11, 12 * y - 24):12 * y]
                past[y, -len(g):] += g
        Sa = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
        g = np.bincount(kb, (T.raw.to_numpy() * rng.choice((-1, 1), len(T)) - FEE) * 100, 204)[:203]
        i = rng.integers(0, len(D.t) - ln.max() - 1, len(ln))
        c = D.months(i, i + ln, D.wd[i])
        d = sum(KC.money(s0[a], sg[a][0][2], sg[a][0][3], sg[a][0][4], sg[a][0][5], K[a].cost, K[a].sw, z0[a], int(rng.uniform(.05, .95) * len(s0[a])))[0][1] for a in K) / 2
        Y = dict(a=x, b=g[off:], c=c, d=d)
        S = dict(a=Sa, b=trail(g, off), c=trail(c), d=trail(d, 0, int(np.flatnonzero(d)[0])))
        F.append([stab(blend(Y, S, q)) for q in ("abcd", "a", "b", "c", "d")])
    return rows, keep, F


_G = {}


def ready():
    G = common()
    G["cut"] = dict(CUT)
    _G.update(G)
    return G


def check():
    G = ready()
    b1, b2, T, k = G["b"]
    c1, c2, D = G["c"]
    print("割り引き", {q: r4(v) for q, v in sorted(G["cut"].items())})
    x = b1[84:]
    print("b：2019年から", r4(stab(x[M0:]), 3), "　2021〜23年", r4(stab(x[48:84])), "　2024〜26年", r4(stab(x[84:])), "　費用2倍", r4(stab(b2[84:][M0:]), 3), "（9時55分に売り、損切りなしの第25部は1.49・1.53・1.98・0.39）")
    x = G["p"][0][84:]
    print("　今の値段に直すと：2019年から", r4(stab(x[M0:]), 3), "　費用2倍", r4(stab(G["p"][1][84 + M0:]), 3))
    # 素直な数え直し：1分足の始値を1日ずつ読む
    bad = 0.0
    for i in np.random.default_rng(3).choice(len(T), 60, replace=False):
        d = T.d[i].date()
        MX.AF.MD = MX.OLD if d.year <= 2016 else _A[5]
        P, _ = MX.AF.load([d])
        w = 100 * (P[0, 54] - P[0, 80])
        h = 100 * (np.nanmax(MX.AF.highs([d], 54, 80)) - P[0, 54])
        bad = max(bad, abs((-32 if h >= 30 else w) - T.rs[i]))
    print("　1日ずつの数え直し60回、差の最大", f"{bad:.1e}")
    assert bad < 1e-9
    v, _ = L.practical("B", coins=("GSPC",))
    e = np.abs(c1[24:] - .5 * v[120:])
    print("c：2019年から", r4(stab(c1[M0:]), 3), "（第12部の S&P500 だけは0.98）　ix_lab との差の最大", f"{e[1:].max():.1e}", "　2019年1月の差", f"{e[0]:.1e}（年をまたいだ取引の分）")
    assert e[1:].max() < 1e-9
    P = BL.pair(0)
    x, x2, s = rb(P, 0)
    print("a（9時と21時・1月）：", r4(stab(x[M0:]), 3), "（第63部は1.487）　費用2倍", r4(stab(x2[M0:]), 3), "　年ごとのぶれ", s[2:].round(2))
    assert abs(stab(x[M0:]) - 1.487) < .003
    # 重さが先を見ていないか：ある年より後の成績を変えても、その年までの重さは同じ
    y = b1.copy()
    y[84 + 72:] += np.random.default_rng(1).normal(size=len(y[84 + 72:])) * 1e4
    s1, s2 = trail(b1, 84), trail(y, 84)
    assert np.allclose(s1[2:7], s2[2:7]) and not np.allclose(s1[7:], s2[7:])
    R = {q: (DD, R.copy()) for q, (DD, R) in P.items()}
    for q in R:
        R[q][1][:, 72:] = np.random.default_rng(2).normal(size=R[q][1][:, 72:].shape)
    s3 = rb(R, 0)[2]
    assert np.allclose(s[2:7], s3[2:7]) and not np.allclose(s[7:], s3[7:])
    print("後の成績を変えても、その年までの重さは同じ")
    # 重さの付け方の数え直し（部品を使わない）
    K = {a: KC.Coin(a) for a in BL.COINS}
    d = sum(K[a].one(0)[0][1] for a in K) / 2
    X, S = dict(a=x, b=b1[84:], c=c1, d=d), dict(a=s, b=s1, c=trail(c1), d=trail(d, 0, int(np.flatnonzero(d)[0])))
    have, bad = blend(X, S, KEYS), 0.0
    for m in range(M0, NM):
        yr, t = m // 12, 0.0
        for q in "bcd":
            z = {"b": b1[84:], "c": c1, "d": d}[q]
            if q == "b":
                h = [b1[84 + 12 * yr - 24 + i] for i in range(24)]
            else:
                h = [z[i] for i in range(max(0, 12 * yr - 24), 12 * yr)]
                if q == "d":
                    f0 = next(i for i in range(NM) if d[i] != 0)
                    h = [z[i] for i in range(max(f0, 12 * yr - 24), 12 * yr)]
            mu = sum(h) / len(h)
            t += z[m] / (sum((g - mu) ** 2 for g in h) / (len(h) - 1)) ** .5
        t += x[m] / s[yr]
        bad = max(bad, abs(t - have[m - M0]))
    print("重さをつけた合計の数え直し、差の最大", f"{bad:.1e}")
    assert bad < 1e-9
    M = pd.read_csv(os.path.join(RES, "rank", "months.csv"), index_col=0)[FIRST]
    print("いまの1位：", FIRST, r4(stab(M.to_numpy()), 3), "　月の数", len(M), M.index[0], M.index[-1])
    assert len(M) == NM - M1 and abs(stab(M.to_numpy()) - 1.27) < .006


def lots(G, a, d):
    """97.5万円で、本当に注文できる量で回した時（%）。a・d は1R＝0.5%の月の成績 → 2倍して1R＝1%"""
    b1, _, D = G["b"][0], None, G["c"][2]
    one_ = .1 * float(L.full_hourly("GSPC").c.iloc[-1]) * L.YEN / CAP * 100     # 0.1ロットの、資金に対する%
    c = 2 * D.months(D.a, D.b, np.ones(len(D.a))) * one_
    b = b1[84:] / CAP * 100
    return {"a だけ（1R＝1%）": 2 * a, "a＋b 0.3ロット": 2 * a + 3 * b, "a＋b 0.3＋c 0.1ロット": 2 * a + 3 * b + c, "a＋b 0.3＋c 0.3ロット": 2 * a + 3 * b + 3 * c, "a＋b 0.3＋c 0.3＋d（1R＝1%）": 2 * a + 3 * b + 3 * c + 2 * d,
            "半分ずつ：a と d を1R＝0.5%、b 0.3、c 0.3": a + d + 3 * b + 3 * c}


def run():
    os.makedirs(OUT, exist_ok=True)
    G = ready()
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in Q for x in q[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    F = np.array([x for q in Q for x in q[2]])
    assert np.isfinite(F).all() and np.isfinite(W[[c for c in W if c != "費用2倍"]].select_dtypes("number").to_numpy()).all()
    T = W.groupby("組")[list(NM_)].median()
    T["一位を超えた数"] = W.groupby("組").一位の窓.apply(lambda v: int((v > 1.27).sum()))
    T.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print("144通りの真ん中\n", T.round(2).to_string())
    f95 = np.quantile(F, .95, axis=0)
    print("でたらめ", len(F), "組の95%点（abcd・a・b・c・d）", f95.round(2))
    m, best = T.loc["abcd"], T.loc[list(KEYS)].二〇一九年から.max()
    ln = [("1. 1位と同じ物差しで1.27より上", r4(m.一位の窓), m.一位の窓 > 1.27),
          ("2. ★の決まり", f"2019年から{r4(m.二〇一九年から)}・2021〜23年{r4(m.二一から二三年)}・2024〜26年{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめの95%点{r4(f95[0])}", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95[0]),
          ("3. 144通りの8割以上で1.27を超える", int(m.一位を超えた数), m.一位を超えた数 >= 116),
          ("4. 見ていないデータまで割り引いても1.0以上", r4(T.loc["abcd 割り引き"].二〇一九年から), T.loc["abcd 割り引き"].二〇一九年から >= 1),
          ("5. いちばん良い1つだけより0.1以上高い", f"{r4(m.二〇一九年から)} 対 {r4(best)}", m.二〇一九年から >= best + .1)]
    pd.DataFrame([dict(線=a, 数字=b, 判定="○" if c else "×") for a, b, c in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in ln:
        print(q)
    o = [q[2] for q in ln]
    print("答え：", "超えない" if not o[0] else "1位を超える（★）" if all(o) else "1つだけで足りる" if all(o[:4]) else "1位を超えるが△")
    # 相関（144通りの真ん中）
    kp = [x for q in Q for x in q[1]]
    b, c, e = G["b"][0][84:][M0:], G["c"][0][M0:], G["e"][0][M0:]
    C = np.median([np.corrcoef([a[M0:], b, c, d[M0:], e]) for _, _, _, a, d in kp], 0)
    C = pd.DataFrame(C, index=list("abcde"), columns=list("abcde")).round(2)
    C.to_csv(os.path.join(OUT, "corr.csv"))
    print("月ごとの相関（2019年から）\n", C.to_string())
    # 本当の量
    Z = {}
    for _, _, _, a, d in kp:
        for k, v in lots(G, a, d).items():
            v = v[M0:]
            q = np.cumsum(v)
            Z.setdefault(k, []).append([stab(v[M1 - M0:]), stab(v), v.mean() * 12 * CAP / 100, v[24:].mean() * 12 * CAP / 100, (np.maximum.accumulate(np.r_[0, q]) - np.r_[0, q]).max(), v.min()])
    Z = pd.DataFrame({k: np.median(v, 0) for k, v in Z.items()}, index=["一位の窓", "二〇一九年から", "一年の円_2019年から", "一年の円_2021年から", "落ち込みパーセント", "いちばん悪い月パーセント"]).T.round(2)
    Z.to_csv(os.path.join(OUT, "lots.csv"))
    print("97.5万円、本当に注文できる量（144通りの真ん中）\n", Z.to_string())
    # 1位と同じ月を引いてくらべる
    M = pd.read_csv(os.path.join(RES, "rank", "months.csv"), index_col=0)[FIRST].to_numpy()
    rng, w = np.random.default_rng(82), np.stack([x[2][M1 - M0:] for x in kp])
    i, s = rng.integers(0, len(w), 20000), rng.integers(0, 40, (20000, 14))
    t = (s[:, :, None] + np.arange(3)).reshape(20000, 42)
    st = lambda v: v.mean(1) / v.std(1, ddof=1) * 12 ** .5               # noqa: E731
    A, B = st(w[i[:, None], t]), st(M[t])
    print("同じ月を引いてくらべた時に、4つ一緒の方が上：", r4(100 * (A > B).mean(), 1), "%　真ん中", r4(np.median(A)), "対", r4(np.median(B)))
    yr = pd.DataFrame([[np.median([x[2][12 * y:12 * y + 12].sum() for x in kp])] for y in range(8)], index=range(2019, 2027))
    sc = np.median([2 * x[3][M0:].std(ddof=1) / x[2].std(ddof=1) for x in kp])      # a だけ（1R＝1%）と同じぶれにした時の%
    yr = (yr[0] * sc).round(1)
    a = pd.Series([np.median([2 * x[3][M0 + 12 * y:M0 + 12 * y + 12].sum() for x in kp]) for y in range(8)], index=yr.index).round(1)
    Y = pd.DataFrame({"4つ一緒": yr, "a だけ（1R＝1%）": a})
    Y.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%、a だけ（1R＝1%）と同じぶれにした時）\n", Y.T.to_string())


def dec_d():
    """形 d の2026年12月（コインベースの1時間足、9時と21時）。1R＝0.5%の%"""
    out = {}
    for a in BL.COINS:
        x = np.load(os.path.join(CB, a + ".npy"))
        x = x[np.argsort(x[:, 0])]
        ix = pd.date_range("2026-01-01", pd.Timestamp(x[-1, 0], unit="s"), freq="h")
        q = pd.DataFrame(x[:, 1:5], index=pd.to_datetime(x[:, 0], unit="s"), columns=["l", "h", "o", "c"])      # 列は 安値・高値・始値・終値
        q = q[~q.index.duplicated()]
        K = KC.Coin.__new__(KC.Coin)
        c = q.c.reindex(ix).ffill()
        K.ix, K.c, K.a = ix, c.to_numpy(), a
        K.o, K.h, K.l = (q[k].reindex(ix).fillna(c.shift()).fillna(c).to_numpy() for k in "ohl")
        K.cost, K.sw = (.000535, .2549) if a == "BTC" else (.001714, .3549)
        K.t = ix.as_unit("s").asi8 // 3600
        (H, Lo, C), b, p, A, m, d = K.look(0)
        t = np.arange(K.t[0] + (0 - K.t[0]) % 12, K.t[-1] + 1, 12)
        t = t[len(t) - len(p):]
        w = pd.to_datetime(t * 3600, unit="s")
        mm = np.where(w >= "2026-12-01", 0, np.where(w >= "2026-11-01", 1, -1))      # 0：12月、1：11月（前の数字との照らし合わせ用）
        s_ = KC.states(H, Lo, C, 20, 2.0)[b]
        R, n, on = KC.money(s_, p, A, np.where(w >= "2026-03-01", np.where(mm < 0, 2, mm), -1).astype(np.int64), d, K.cost, K.sw, 60, 0)
        out[a] = (R[1][0], R[1][1], str(w[-1]))
    return out


def more():
    """後から足した確かめ（判定は変えない）：割り引きの間の値、97.5万円の1年、2026年12月"""
    G = ready()
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    kp = [x for q in Q for x in q[1]]
    cut = G["cut"]
    # 1. もうけの割り引きを変えた時の安定度（4つ一緒、重さはそのまま）
    rows = []
    c1, D = G["c"][0], G["c"][2]
    b1 = G["b"][0]
    Sb, Sc = trail(b1, 84), trail(c1)
    for nm, f in (("割り引かない", lambda q: 1.0), ("間の値（見つけた成績と、見ていない成績の真ん中）", lambda q: (1 + cut[q]) / 2), ("見ていない成績まで（判定の線4）", lambda q: cut[q]), ("もうけを半分", lambda q: .5), ("もうけをゼロ（費用だけは残る形ではなく、平均0）", lambda q: 0.0)):
        rows.append((nm, f))
    T = []
    for h, r, v, a, d in kp:
        S = dict(a=SA[h, r], b=Sb, c=Sc, d=trail(d, 0, int(np.flatnonzero(d)[0])))
        X = dict(a=a, b=b1[84:], c=c1, d=d)
        for nm, f in rows:
            k = {q: -(1 - f(q)) * X[q][M0:].mean() for q in KEYS}
            for w in ("abcd", "abc", "ab", "a"):
                T.append(dict(割り引き=nm, 組=w, **dict(zip(NM_[:4], five(blend(X, S, w, k))[:4]))))
    T = pd.DataFrame(T).groupby(["割り引き", "組"], sort=False).median().round(2)
    T.to_csv(os.path.join(OUT, "discount.csv"))
    print(T.to_string())
    # 2. 97.5万円の1年：2021年1月〜2026年11月から、続いた3か月を4つ引く（第30部と同じ作り方）
    rng = np.random.default_rng(820)
    N = 40000
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, 4))
    m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    A, Dd = np.array([2 * x[3] for x in kp]), np.array([2 * x[4] for x in kp])
    u = .1 * float(L.full_hourly("GSPC").c.iloc[-1]) * L.YEN / CAP * 100
    cc, bb = 2 * D.months(D.a, D.b, np.ones(len(D.a))) * u, b1[84:] / CAP * 100
    R = []
    for lab, f in (("数えたまま", lambda q: 1.0), ("間の値", lambda q: (1 + cut[q]) / 2), ("見ていない成績まで", lambda q: cut[q])):
        low = lambda x, q: x - (1 - f(q)) * x[..., 48:].mean(-1, keepdims=True)      # noqa: E731
        a_, d_, b_, c_ = low(A, "a"), low(Dd, "d"), low(bb, "b"), low(cc, "c")
        for nm, y in (("a だけ（1R＝1%）", a_[i[:, None], m]), ("a＋b 0.1ロット", a_[i[:, None], m] + b_[m]), ("a＋b 0.3ロット", a_[i[:, None], m] + 3 * b_[m]), ("a＋b 0.3＋c 0.1ロット", a_[i[:, None], m] + 3 * b_[m] + c_[m]), ("a＋b 0.3＋c 0.3ロット", a_[i[:, None], m] + 3 * b_[m] + 3 * c_[m]),
                      ("a＋b 0.3＋c 0.3＋d（1R＝1%）", a_[i[:, None], m] + 3 * b_[m] + 3 * c_[m] + d_[i[:, None], m]), ("b 0.3＋c 0.3ロット（暗号なし）", 3 * b_[m] + 3 * c_[m])):
            z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
            dd = (np.maximum.accumulate(q, 1) - q).max(1)
            R.append(dict(もうけ=lab, 回し方=nm, 一年の真ん中の円=round(np.median(z) * CAP / 100, -2), 悪い方から5パーセントの円=round(np.quantile(z, .05) * CAP / 100, -2), マイナスで終わる=r4(100 * (z < 0).mean(), 1), 落ち込みの真ん中=r4(np.median(dd), 1), 落ち込み10パーセント超え=r4(100 * (dd > 10).mean(), 1)))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "year.csv"), index=False)
    print(R.to_string(index=False))
    # 3. 決まりを固めた後の2026年12月
    e = dec_d()
    K = {a: KC.Coin(a).one(0)[0][1][118] for a in BL.COINS}
    print("形 d：コインベースで数えた2026年11月", {a: r4(v[1], 3) for a, v in e.items()}, "　バイナンス", {a: r4(v, 3) for a, v in K.items()}, "（1R＝0.5%の%、始まりの建て玉の扱いだけ違う）")
    print("形 d の2026年12月（1R＝1%、半分ずつの合計、円）", round(sum(v[0] for v in e.values()) * CAP / 100), "　最後に見た時刻", {a: v[2] for a, v in e.items()}, "　銘柄ごと（%）", {a: r4(v[0], 3) for a, v in e.items()})


CB = os.environ.get("CBH", "")
SA = {}


def fill_sa(h):
    P = BL.pair(h)
    return {(h, r): rb(P, r)[2] for r in range(12)}


if __name__ == "__main__":
    if CMD == "more":
        with mp.get_context("fork").Pool(4) as _p:
            for _q in _p.map(fill_sa, range(12), 1):
                SA.update(_q)
    dict(check=check, run=run, more=more)[CMD]()
