#!/usr/bin/env python3
"""国内の暗号資産レバレッジ1つの口座だけで1位を超えられるか（第102部、2026-12-24）。計画書 research/one_exchange.md。

使い方
  python3 -I -u -W ignore project/tools/oh_lab.py dip <暗号> <金> <時間足> <1分足> <作る場所> <dip144.npz> <rh_lab.py の作った場所>
  python3 -I -u -W ignore project/tools/oh_lab.py check|run <dip で作った場所> <rh_lab.py の作った場所> <te_lab.py と同じ引数（2003〜2006年の時間足から）>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "one_exchange")
COST, DAYC = dict(BTC=.0005, ETH=.0008), .0004
NFK = 40


# ---------------------------------------------------------------- f：荒れた日の買い指値
def past_sd(net, pk):
    v = np.full(10, np.nan)
    for y in range(2, 10):
        b = 12 * y
        ix = next(k for p, e, k in pk if p <= b < e)
        if len(ix):
            g = net[ix, D.S.M0:b].mean(0)
            v[y] = max(g[-24:].std(ddof=1), g.std(ddof=1))
    return v


def dip_one(h):
    TB = D.table(60 * h)
    X, X2, V, Z = np.zeros((12, 119)), np.zeros((12, 119)), np.full((12, 10), np.nan), np.zeros(12)
    net = D.C.net_of(TB, D.S.SETS[D.MAIN[0]])[0]
    for r in range(12):
        y, _, pk = D.walk(TB, *D.MAIN, r + 1)
        X[r, 24:], X2[r, 24:], V[r] = y, D.walk(TB, *D.MAIN, r + 1, 2.0)[0], past_sd(net, pk)
        for a in D.R.COINS:
            z = D.oldrun([D.ENT[i] for i in pk[-1][2]], a, x=DX[a], s_min=I0, off=60 * h)
            n = z[:, 4] - D.S.COST[a] - D.S.RATE[a] / 360 * np.maximum(1, np.round((z[:, 3] - z[:, 2]) / 1440))
            Z[r] += (n * z[:, 5]).sum() / len(pk[-1][2])
    F, FV = np.zeros((NFK, 119)), np.full((NFK, 10), np.nan)
    if ACCT == "国内":
        for n, sh in enumerate(np.random.default_rng(10200 + h).integers(60, 3392 - 60, NFK).tolist()):
            T = D.table(60 * h, sh)
            y, _, pk = D.walk(T, *D.MAIN, 1)
            F[n, 24:], FV[n] = y, past_sd(D.C.net_of(T, D.S.SETS[D.MAIN[0]])[0], pk)
    return X, X2, V, Z, F, FV


def dip():
    global D, DX, I0, ACCT
    out, old, rh = ARG[4:7]
    sys.argv = ["x", *ARG[:4], "x"]
    import sc9_lab as D                                                  # noqa: E402
    D.prep()
    t0 = D.E.MN("2026-10-20")
    I0, DX = D.E.MN("2026-12-01") - t0, {}
    for a in D.R.COINS:
        q = np.load(os.path.join(rh, f"dec_{a}.npy"))[:(D.E.MN("2026-12-24") - t0)]
        x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
        x["ok"] = np.ones(len(q), bool)
        DX[a] = D.base(D.E.make(x))
        DX[a]["can"][-305:] = True
    ACCT, Z0 = "Vantage", np.load(old)
    with mp.get_context("fork").Pool(4) as p:
        V = p.map(dip_one, range(12), 1)
    X = np.array([q[0] for q in V])
    print("Vantage の費用で第83部と同じか：いちばん大きい違い", np.abs(X - Z0["x"]).max(), "　12月の R（9時・21時の1月）", round(V[0][3][0], 2), "（−3.19）　真ん中", round(float(np.median([q[3] for q in V])), 2))
    assert np.abs(X - Z0["x"]).max() < 1e-9 and abs(V[0][3][0] + 3.19) < .02
    ACCT = "国内"
    D.S.COST.update(COST)
    D.S.RATE.update(BTC=DAYC * 360, ETH=DAYC * 360)
    for a, x in D.XS.items():
        n = len(x["o"])
        x["nt"] = ((np.arange(n) + 180) // 1440).astype(x["nt"].dtype)   # 世界標準時21時（朝6時）をまたいだ回数
        q = pd.date_range(str(D.S.START), periods=n, freq="min")
        x["can"] = x["can"] & ~np.asarray((q.dayofweek == 5) & (q.hour < 2))
    for a, x in DX.items():
        q = pd.date_range("2026-10-20", periods=len(x["o"]), freq="min")
        x["can"] = x["can"] & ~np.asarray((q.dayofweek == 5) & (q.hour < 2))
    with mp.get_context("fork").Pool(4) as p:
        V = p.map(dip_one, range(12), 1)
    pk = D.walk(D.table(), *D.MAIN)[2]
    T = D.allt(pk, D.MAIN[0])
    top, o = [D.ENT[i] for i in pk[-1][2]], []
    for a in D.R.COINS:
        z = D.oldrun(top, a)
        o.append((z[:, 4] - COST[a] - DAYC * np.maximum(1, np.round((z[:, 3] - z[:, 2]) / 1440))) * z[:, 5])
    o, n = np.concatenate(o), ((T.g - T.c) * T.w).to_numpy()
    H = {a: np.stack([np.r_[q["o"][k * 60:k * 60 + 1], q["h"][k * 60:k * 60 + 60].max(), q["l"][k * 60:k * 60 + 60].min(), q["c"][k * 60 + 59]] for k in range(len(q["o"]) // 60)]) for a, q in DX.items()}
    print("国内の費用：1回の平均 R、見ていない2015〜17年", round(o.mean(), 3), len(o), "回　2019年から", round(n.mean(), 3), len(n), "回　倍率", round(min(1, o.mean() / n.mean()), 3), "　12月の真ん中", round(float(np.median([q[3] for q in V])), 2))
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "dip_home.npz"), **{k: np.array([q[i] for q in V]) for i, k in enumerate(("x", "x2", "v", "d", "f", "fv"))}, cut=min(1, o.mean() / n.mean()), BTC=H["BTC"], ETH=H["ETH"])


# ---------------------------------------------------------------- d：4時間足ケルトナー
@njit(cache=False)
def money2(s, p, atr, m, cost, hold, z0, k):
    """見る時刻ごとに s[i] へそろえる。hold[i]：次の見る時刻までに払う持ち越しの費用の割合（売り買いとも）。戻り値：費用の後・費用2倍の月の成績"""
    N, R, q, z = len(s), np.zeros((2, 120)), 0, 0.0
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
            g = q * (p[i + 1] - p[i]) * z - hold[i] * p[i] * z
            R[0, m[i]] += g
            R[1, m[i]] += g
    return R * .5


def coin(a, on, dec):
    """KC.Coin に2026年12月をつなぎ、円に直したもの"""
    K = KC.Coin(a)
    h = dec[a][(pd.Timestamp("2026-12-01") - pd.Timestamp("2026-10-20")).days * 24:]
    for j, k in enumerate("ohlc"):
        setattr(K, k, np.r_[getattr(K, k), h[:, j]])
    K.t = np.r_[K.t, K.t[-1] + 1 + np.arange(len(h))]
    assert abs(K.o[-len(h)] / K.c[-len(h) - 1] - 1) < .01
    if on:
        t, p = Q.JX.usdjpy()
        x = np.interp(np.r_[K.t, K.t[-1] + 1] * 3600, t, p)
        O, C = K.o * x[:-1], K.c * x[1:]
        K.h, K.l = np.maximum(K.h * (x[:-1] + x[1:]) / 2, np.maximum(O, C)), np.minimum(K.l * (x[:-1] + x[1:]) / 2, np.minimum(O, C))
        K.o, K.c = O, C
    return K


def kel(K, h, shift=0):
    """国内の費用の月の成績（120か月目が2026年12月）"""
    (H, L, C), b, p, A, m, d = K.look(h)
    t = np.arange(K.t[0] + (h - K.t[0]) % 12, K.t[-1] + 1, 12)[-len(p):]
    w = pd.to_datetime(t * 3600, unit="s")
    m = np.asarray((w.year - 2017) * 12 + w.month - 1).astype(np.int64)
    late = np.where((w.dayofweek == 5) & (w.hour < 2), 2 - w.hour, 0)    # 土曜9〜11時は11時の値段で
    p = K.o[np.minimum(t - K.t[0] + late, len(K.o) - 1)]
    hold = np.where((21 - w.hour) % 24 < 12, DAYC, 0.0)
    s = KC.states(H, L, C, 20, 2.0)[b]
    return money2(s, p, A, m, COST[K.a], hold, int(np.searchsorted(b, 60)), shift)


# ---------------------------------------------------------------- 一緒に回す
def setup():
    global Q, T_, KC, BF, F, R, JX, HC, stab, r4
    sys.argv = ["x", CMD, *ARG[2:]]
    import te_lab as T_                                                  # noqa: E402
    Q = T_.Q
    HC, JX, stab, r4 = Q.HC, Q.JX, Q.stab, Q.r4
    T_.put("短い形（11〜13時）")
    BF = Q._G["BF"]
    KC = BF.KC
    F = dict(np.load(os.path.join(ARG[0], "dip_home.npz")))
    R = dict(np.load(os.path.join(ARG[1], "rh_ways.npz")))


SETS = ("a", "d", "f", "ad", "af", "df", "adf", "abce", "abcde", "abcef", "abcdef")
SETR = ("ar", "adr", "afr", "adfr", "abcer", "abcdefr")


def one(h):
    G = Q._G["G"]
    A1, A2, S0 = Q.legs()
    JX.yen(True)
    B = JX.Book(h, JX.HOME, rest=True)
    K = {a: coin(a, True, F) for a in ("BTC", "ETH")}
    d = sum(kel(K[a], h) for a in K) / 2
    d1, d2, dd = d[0, :119], d[1, :119], d[0, 119]
    Sd = BF.trail(d1, 0, int(np.flatnonzero(d1)[0]))
    cut = dict(G["cut"], b=HC.cut_b(.6), d=.47 / 1.13, f=float(F["cut"]), r=1.45 / 1.71)
    HC.DEC["d"] = dd
    rows, fk = [], []
    for r in range(12):
        a1, a2 = JX.mon(B.trades(r)), JX.mon(B.trades(r, 2.0))
        X1, X2 = dict(A1, a=a1, d=d1, f=F["x"][h, r]), dict(A2, a=a2, d=d2, f=F["x2"][h, r])
        S = dict(S0, a=B.past(r), d=Sd, f=F["v"][h, r])
        HC.DEC["f"] = float(F["d"][h, r])
        for q in SETS:
            rows.append(dict(組=q, 始まり=h, 月=r + 1, 区切り=0, **dict(zip(BF.NM_, BF.five(BF.blend(X1, S, q), BF.blend(X2, S, q)))), 割り引き十二月=stab(HC.with_dec(X1, S, q, cut))))
        for z in range(5):
            j = z * 144 + h * 12 + r
            X, Y = dict(X1, r=np.r_[np.zeros(24), R["国内|遅れなし|BTC"][j]]), dict(S, r=R["国内|遅れなし|BTC|V"][j])
            HC.DEC["r"] = float(R["国内|遅れなし|BTC|12"][j])
            for q in SETR:
                v = BF.blend(X, Y, q)
                rows.append(dict(組=q, 始まり=h, 月=r + 1, 区切り=z, **dict(zip(BF.NM_, BF.five(v))), 割り引き十二月=stab(HC.with_dec(X, Y, q, cut))))
    if CMD == "run":                                                     # でたらめ：a は設定を毎年くじで、d は合図の日を、f は荒れの印の日をずらす
        rng, Rs = np.random.default_rng(10250 + h), [t for _, _, t in B.S.values()]
        n = len(K["BTC"].look(h)[2])
        for w in range(NFK):
            x, past = np.zeros(BF.NM), np.zeros((10, 24))
            for t in Rs:
                for y in range(2, 10):
                    j = int(rng.integers(len(JX.ST)))
                    x[12 * y:12 * y + 12] += t[j, 12 * y:min(12 * y + 12, BF.NM)]
                    g = t[j, max(11, 12 * y - 24):12 * y]
                    past[y, -len(g):] += g
            Sa = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
            sh = int(rng.integers(120, n - 120))
            g = (sum(kel(K[a], h, sh) for a in K) / 2)[0, :119]
            fk.append(stab(BF.blend(dict(a=x, d=g, f=F["f"][h, w]), dict(a=Sa, d=BF.trail(g, 0, int(np.flatnonzero(g)[0])), f=F["fv"][h, w]), "adf")))
    return rows, fk, d1, dd


def check():
    setup()
    # d：Vantage の費用・ドル建てで第82部と同じか
    w = []
    for h in range(12):
        v = sum(KC.Coin(a).one(h)[0][1] for a in ("BTC", "ETH")) / 2
        w.append(BF.five(BF.blend(dict(d=v), dict(d=BF.trail(v, 0, int(np.flatnonzero(v)[0]))), "d"))[:2])
    w = np.median(w, 0)
    print("d（Vantage・ドル）1位と同じ窓・2019年からの真ん中", r4(w[0], 3), r4(w[1], 3), "（0.739・1.008）")
    assert np.abs(w - [.739, 1.008]).max() < .002
    # d：円の1組を素直に数え直す（BTC、始まり0時＝朝9時）
    K = coin("BTC", True, F)
    v = kel(K, 0)[0]
    q = pd.DataFrame(dict(o=K.o, h=K.h, l=K.l, c=K.c), index=pd.to_datetime(K.t * 3600, unit="s"))
    f = q.resample("4h").agg(dict(o="first", h="max", l="min", c="last"))
    f = f[f.index + pd.Timedelta(hours=4) <= q.index[-1] + pd.Timedelta(hours=1)]
    e, tr = f.c.ewm(span=20, adjust=False).mean(), np.maximum(f.h, f.c.shift().fillna(f.c)) - np.minimum(f.l, f.c.shift().fillna(f.c))
    tr.iloc[0] = f.h.iloc[0] - f.l.iloc[0] if f.c.iloc[0] <= f.h.iloc[0] else tr.iloc[0]
    a = tr.copy() * np.nan
    a.iloc[9] = tr.iloc[:10].mean()
    for i in range(10, len(a)):
        a.iloc[i] = a.iloc[i - 1] * .9 + tr.iloc[i] * .1
    day = q.resample("D").agg(dict(h="max", l="min", c="last"))
    dt_ = np.fmax(day.h, day.c.shift()) - np.fmin(day.l, day.c.shift())
    A = dt_.rolling(14).mean()
    st, s = {}, 0
    for t, c, m, k in zip(f.index, f.c, e, a):
        if not np.isfinite(k):
            continue
        s = 0 if s == 1 and c < m or s == -1 and c > m else s
        s = 1 if c > m + 2 * k else -1 if c < m - 2 * k else s
        st[t + pd.Timedelta(hours=4)] = s
    T = pd.date_range("2019-01-01", "2026-11-30 12:00", freq="12h")
    px = lambda t: q.o[t + pd.Timedelta(hours=2) if t.dayofweek == 5 and t.hour == 0 else t]      # noqa: E731
    s, z, tot = 0, 0.0, 0.0
    st0 = st[pd.Timestamp("2018-12-31 12:00")]
    for i, t in enumerate(T):
        n = st[t]
        if i == 0:                                                       # 2018年から持ちこした分は、道具の2019年1月からの合計と比べるために、前からたどる
            s, z = None, None
            for u in pd.date_range("2018-01-01", "2018-12-31 12:00", freq="12h"):
                if st[u] != s:
                    s, z = st[u], 1 / A[u.normalize() - pd.Timedelta(days=1)] if u.hour == 0 else 1 / A[u.normalize() - pd.Timedelta(days=1)]
        if n != s:
            tot -= .5 * .0005 * px(t) * (z if s else 0)
            z = 1 / A[t.normalize() - pd.Timedelta(days=1)] if n else 0
            tot -= .5 * .0005 * px(t) * z
            s = n
        if s:
            u = t + pd.Timedelta(hours=12)
            tot += s * (px(u) - px(t)) * z - (.0004 * px(t) * z if t.hour == 12 else 0)
    print("d（国内・円・BTC・9時と21時）2019年からの合計 R：道具", r4(2 * v[24:119].sum(), 3), "　素直に数え直し", r4(tot, 3), st0)
    assert abs(2 * v[24:119].sum() - tot) < .02
    rows = one(0)[0]
    print(pd.DataFrame(rows).groupby("組").size().to_dict())


def run():
    os.makedirs(OUT, exist_ok=True)
    setup()
    with mp.get_context("fork").Pool(4) as p:
        V = p.map(one, range(12), 1)
    W = pd.DataFrame([x for v in V for x in v[0]])
    g = W.groupby("組", sort=False)
    t = g[[*BF.NM_, "割り引き十二月"]].median()
    t["一位を超えた割合"] = g.一位の窓.apply(lambda v: 100 * (v > 1.273).mean())
    f95 = float(np.quantile([x for v in V for x in v[1]], .95))
    print(t.round(2).to_string(), "\nでたらめ", sum(len(v[1]) for v in V), "組の95%点", r4(f95), "　d の12月（真ん中）", r4(np.median([v[3] for v in V]), 3), "　f の倍率", r4(float(F["cut"]), 3))
    print("4つ一緒は第98部と同じか：", r4(t.loc["abce", "一位の窓"]), r4(t.loc["abce", "割り引き十二月"], 3), "（3.19・1.693。a の土曜の休みを入れた分だけ動く）")
    t.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    m, c, k = t.loc["adf"], t.割り引き十二月, t.loc["abce"]
    best = max(("abcde", "abcef", "abcdef"), key=lambda q: min(c[q] - c["abce"], t.loc[q, "二〇一九年から"] - k["二〇一九年から"]))
    L = [("1. 手で回す3つ一緒の、1位と同じ窓の真ん中が1.27を超え、8割以上の組で超える", m.一位の窓 > 1.273 and m.一位を超えた割合 >= 80, f"{r4(m.一位の窓)}、{r4(m.一位を超えた割合, 0)}%"),
         ("2. ★の決まりを真ん中で守る", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめ{r4(f95)}"),
         ("3. 割り引き＋12月が1.0以上", c["adf"] >= 1, r4(c["adf"], 3)),
         ("4. 自動の組：急落買いを足すと0.10以上よくなり、1.0以上", c["adfr"] >= 1 and c["adfr"] - c["adf"] >= .1, f"{r4(c['adf'], 3)} → {r4(c['adfr'], 3)}"),
         ("5. 4つ一緒に d か f を足すと、両方の数字が0.10以上よい", min(c[best] - c["abce"], t.loc[best, "二〇一九年から"] - k["二〇一九年から"]) >= .1, f"{best}：2019年から{r4(k['二〇一九年から'])} → {r4(t.loc[best, '二〇一九年から'])}、割り引き＋12月{r4(c['abce'], 3)} → {r4(c[best], 3)}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(dip=dip, check=check, run=run)[CMD]()
