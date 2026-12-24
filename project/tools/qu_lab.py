#!/usr/bin/env python3
"""4つ目にユーロドルの朝の売りを足す（第95部、2026-12-24）。計画書 research/four_safe.md。

使い方：python3 -I -u -W ignore project/tools/qu_lab.py check|run|real|fee <2026年12月のユーロドルの1分足> <2016年11月までのユーロドルの時間足> <ユーロなどの時間足> <ドル円の時間足> <Yahoo の日足 yd2> <bf_lab.py の9つの場所>
"""
import datetime as dt
import glob
import lzma
import multiprocessing as mp
import os
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, DECD, OLD, FXD, UJ, YD2, NINE = sys.argv[1], *sys.argv[2:7], sys.argv[7:16]
OUT = os.path.join(HERE, "..", "research", "four_safe")
sys.argv = ["x", "run", UJ, *NINE]
import jx_lab as JX                                                      # noqa: E402
sys.argv = ["x", "run", OLD, FXD, UJ, YD2, *NINE]
import eu_lab as EU                                                      # noqa: E402
sys.argv = ["x", "run", *NINE]
import hc_lab as HC                                                      # noqa: E402

r4, stab = JX.r4, JX.stab
_G = {}
ACC = (("Vantage", False, JX.VAN), ("国内", True, JX.HOME))
NFK = 84


def december(P, w):
    """2026年12月1日〜24日：1分足から、ロンドン9時に売り13時に買い戻した月の成績（1R＝0.5%の%）"""
    q = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R = []
    for f in sorted(glob.glob(os.path.join(DECD, "EURUSD_*.bi5"))):
        d = dt.date.fromisoformat(f[-14:-4])
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), q)
        a = a[a["v"] > 0]
        p = []
        for h in (9, 13):
            u = dt.datetime(d.year, d.month, d.day, h, tzinfo=ZoneInfo("Europe/London")).astimezone(dt.timezone.utc)
            i = np.searchsorted(a["t"], u.hour * 3600)
            p.append(a["o"][i] / 1e5 if i < len(a) and a["t"][i] < u.hour * 3600 + 300 else np.nan)
        R.append(dict(日=d, 売り=p[0], 買い戻し=p[1], pips=1e4 * (p[0] - p[1]) - .7, R=((1 - p[1] / p[0]) - .7e-4 / p[0]) * w))
    return pd.DataFrame(R)


def setup():
    os.makedirs(OUT, exist_ok=True)
    HC.load()
    G = HC.ready()
    P, _, _ = EU.both()
    z, c, w, v = EU.form(P)
    v2 = EU.form(P, fee=2.0)[3]
    o, n = (EU.DAYS < "2016-12-01") & np.isfinite(z), (EU.DAYS >= "2016-12-01") & np.isfinite(z)
    R = (z - c) * w
    D = december(P, w[np.isfinite(w)][-1])
    G["cut"]["e"] = float(np.clip(np.nanmean(R[o]) / np.nanmean(R[n]), 0, 1))
    assert np.isfinite(G["cut"]["e"])
    HC.DEC["e"] = .5 * D.R.sum()
    _G.update(G=G, BF=HC.BF, e=v, e2=v2, D=D, z=z, c=c, w=w, P=P)
    return G


def legs():
    G, BF = _G["G"], _G["BF"]
    b1, b2 = HC.fee_b(.6), HC.fee_b(1.2)
    c, c2 = G["C"].months(hold=HC.VAN), G["C"].months(mult=2.0, hold=HC.VAN)
    e, e2 = _G["e"][120:], _G["e2"][120:]
    S = dict(b=BF.trail(b1, 84), c=BF.trail(c), e=BF.trail(e))
    return dict(b=b1[84:], c=c, e=e), dict(b=b2[84:], c=c2, e=e2), S


SETS = ("a", "abc", "abe", "abce", "be", "bce")


def one(h):
    G, BF = _G["G"], _G["BF"]
    A1, A2, S0 = legs()
    cut = dict(G["cut"], b=HC.cut_b(.6))
    rows, F = [], []
    for nm, on, W in ACC:
        JX.yen(on)
        K = JX.Book(h, W)
        for r in range(12):
            a1, a2 = JX.mon(K.trades(r)), JX.mon(K.trades(r, 2.0))
            S = dict(S0, a=K.past(r))
            X1, X2 = dict(A1, a=a1), dict(A2, a=a2)
            for q in SETS:
                x = HC.with_dec(X1, S, q, cut)
                rows.append(dict(口座=nm, 始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(X1, S, q), BF.blend(X2, S, q)))), 割り引き十二月=stab(x)))
        if nm == "国内":                                                  # でたらめ：a は設定を毎年くじで、b と e は向きをくじで、c は同じ回数・同じ長さで好きな日に
            rng, D, T = np.random.default_rng(9500 + h), G["C"], G["T"]
            Rs, ln = [t for _, _, t in K.S.values()], D.b - D.a
            for _ in range(NFK):
                x, past = np.zeros(BF.NM), np.zeros((10, 24))
                for t in Rs:
                    for y in range(2, 10):
                        j = int(rng.integers(len(JX.ST)))
                        x[12 * y:12 * y + 12] += t[j, 12 * y:min(12 * y + 12, BF.NM)]
                        g = t[j, max(11, 12 * y - 24):12 * y]
                        past[y, -len(g):] += g
                Sa = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
                g = np.bincount(G["k"], (T.raw.to_numpy() * rng.choice((-1, 1), len(T)) - .6) * 100, 204)[:203]
                u = EU.form(_G["P"], coin=rng.choice((-1.0, 1.0), len(EU.DAYS)))[3][120:]
                while True:
                    i = rng.integers(0, len(D.t) - ln.max() - 1, len(ln))
                    c = D.months(i, i + ln, D.wd[i], hold=HC.VAN)
                    if (BF.trail(c)[2:] > 0).all():
                        break
                F.append(stab(BF.blend(dict(a=x, b=g[84:], c=c, e=u), dict(a=Sa, b=BF.trail(g, 84), c=BF.trail(c), e=BF.trail(u)), "abce")))
    return rows, F


def check():
    G = setup()
    v = _G["e"]
    print("e：2007〜2016年", r4(stab(v[:119])), "・2019年から", r4(stab(v[144:])), "・1位の窓", r4(stab(v[197:])), "（第92部は0.75・0.83・0.14）")
    assert abs(stab(v[:119]) - .75) < .006 and abs(stab(v[144:]) - .83) < .006
    D = _G["D"]
    print(D.round(5).to_string(index=False))
    print("割り引き", {k: r4(x, 3) for k, x in G["cut"].items()}, "　b", r4(HC.cut_b(.6), 3), "　12月（0.5%の%）", {k: r4(x, 3) for k, x in HC.DEC.items()})
    assert len(D) >= 16 and D.R.notna().sum() >= 16
    # 12月の数え方を、時間足と重なる11月で確かめる：同じ式で、時間足の値段から
    A1, _, S = legs()
    u, w = HC.fee_b(.6)[:84], HC.old(HC.HOLD)[240:324]
    y = u / u.std(ddof=1) + w / w.std(ddof=1)
    print("b＋c の2010〜2016年", r4(stab(y)), "（第91部は0.68）　e の見る月の数", len(A1["e"]), "　ぶれ", S["e"].round(3))
    assert abs(stab(y) - .68) < .006 and len(A1["e"]) == 119


def run():
    G = setup()
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in Q for x in q[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    T = W.groupby(["口座", "組"], sort=False).median(numeric_only=True).drop(columns=["始まり", "月"])
    T["一位を超えた数"] = W.groupby(["口座", "組"]).一位の窓.apply(lambda v: int((v > 1.273).sum()))
    T.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print(T.round(3).to_string())
    f95 = float(np.quantile([x for q in Q for x in q[1]], .95))
    u, w, e = HC.fee_b(.6)[:84], HC.old(HC.HOLD)[240:324], _G["e"][36:120]
    n = lambda x: x / x.std(ddof=1)                                      # noqa: E731
    y3, y2 = n(u) + n(w) + n(e), n(u) + n(w)
    print("2010〜2016年：1つずつ", [r4(stab(x)) for x in (u, w, e)], "　相関", np.corrcoef([u, w, e]).round(2).tolist())
    d = {k: T.loc[(k, "abce"), "割り引き十二月"] - T.loc[(k, "abc"), "割り引き十二月"] for k in ("Vantage", "国内")}
    m = T.loc[("国内", "abce")]
    L = [("1. 割り引き＋12月が、どちらの口座でも0.10以上よくなる", min(d.values()) >= .1, "　".join(f"{k} {r4(T.loc[(k, 'abc'), '割り引き十二月'], 3)} → {r4(T.loc[(k, 'abce'), '割り引き十二月'], 3)}" for k in d)),
         ("2. 見ていない2010〜2016年で、b＋c＋e が b＋c より0.10以上よい", stab(y3) - stab(y2) >= .1, f"{r4(stab(y2))} → {r4(stab(y3))}"),
         ("3. 1位の窓が2.0以上、144通りすべてで1.27を超える", all(T.loc[(k, "abce"), "一位の窓"] >= 2 and T.loc[(k, "abce"), "一位を超えた数"] == 144 for k in d), "　".join(f"{k} {r4(T.loc[(k, 'abce'), '一位の窓'])}（{int(T.loc[(k, 'abce'), '一位を超えた数'])}通り）" for k in d)),
         ("4. ★の決まり（国内）", m["二〇一九年から"] >= 1 and min(m["二一から二三年"], m["二四から二六年"], m["費用2倍"]) >= .5 and m["二〇一九年から"] > f95, f"2019年から{r4(m['二〇一九年から'])}・{r4(m['二一から二三年'])}・{r4(m['二四から二六年'])}・費用2倍{r4(m['費用2倍'])}・でたらめの95%点{r4(f95)}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in L:
        print("○" if x[1] else "×", x[0], "：", x[2])


def book_one(h):
    out = {}
    for nm, on, W in ACC:
        JX.yen(on)
        K = JX.Book(h, W, on)
        out[nm] = np.array([JX.mon(K.trades(r)) for r in range(12)])
    return out


def real():
    """97.5万円で本当に注文できる量のまま"""
    G = setup()
    BF, CAP, M0 = _G["BF"], _G["BF"].CAP, JX.M0
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(book_one, range(12), 1)
    X = {k: 2 * np.concatenate([q[k] for q in Q]) for k in ("Vantage", "国内")}      # 1R＝1%
    u = .1 * float(HC.L.full_hourly("GSPC").c.iloc[-1]) * HC.L.YEN / CAP * 100
    C, b = G["C"], HC.fee_b(.6)[84:] / CAP * 100
    c = 2 * C.months(C.a, C.b, np.ones(len(C.a)), hold=HC.VAN) * u
    x = _G["P"].at.reindex(EU.DAYS.tz_localize("Europe/London").tz_convert("UTC").as_unit("s").asi8 + 9 * 3600).to_numpy()
    y = (_G["z"] - _G["c"]) * x * 1e4 * 161.53 / CAP * 100               # 1万通貨の、資金に対する%
    ok = np.isfinite(y)
    e = np.bincount(EU.MI[ok], y[ok], EU.N0)[120:]
    dec = dict(a=2 * HC.DEC["a"], b=HC.DEC["b"] / CAP * 100, c=200 / CAP * 100, e=float(_G["D"].pips.sum()) * 161.53 / CAP * 100)
    k = dict(a=G["cut"]["a"], b=HC.cut_b(.6), c=.22, e=G["cut"]["e"])
    print("1か月のぶれ（資金の%）：a", {q: r4(np.median(v[:, M0:].std(1, ddof=1))) for q, v in X.items()}, "　b 1万通貨", r4(b[M0:].std(ddof=1)), "　c 0.1ロット", r4(c[M0:].std(ddof=1)), "　e 1万通貨", r4(e[M0:].std(ddof=1)), "　12月", {q: r4(v) for q, v in dec.items()})
    N, rng = 40000, np.random.default_rng(950)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, 4))
    m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    R = []
    for ac in ("Vantage", "国内"):
        A = X[ac]
        for la, lb, lc, le in ((1, 3, 3, 0), (1, 3, 3, 1), (1, 3, 3, 2), (1, 3, 0, 1), (1, 3, 0, 2), (0, 3, 0, 2), (0, 3, 3, 2), (1, 5, 3, 0), (1, 5, 3, 2), (.5, 3, 3, 1)):
            q = dict(口座=ac, 量=f"a {la}％・b {lb}万・c {lc / 10}・e {le}万")
            L = dict(a=la, b=lb, c=lc, e=le)
            V = la * A[:, M0:] + lb * b[M0:119] + lc * c[M0:] + le * e[M0:]
            D = V - (la * (1 - k["a"]) * A[:, M0:].mean(1, keepdims=True) + lb * (1 - k["b"]) * b[M0:119].mean() + lc * (1 - k["c"]) * c[M0:].mean() + le * (1 - k["e"]) * e[M0:].mean())
            D = np.c_[D, np.full(len(D), sum(L[z] * dec[z] for z in L))]
            md = lambda Z: r4(np.median([stab(z) for z in Z]))           # noqa: E731
            q.update(一位の窓=md(V[:, 53:]), 二〇一九年から=md(V), 割り引き十二月=md(D))
            for nm, f in (("見たまま", dict(a=1.0, b=1.0, c=1.0, e=1.0)), ("割り引き", k)):
                sh = lambda v, g: v - (1 - g) * v[..., 48:119].mean(-1, keepdims=True)      # noqa: E731
                Y = la * sh(A, f["a"])[i[:, None], m] + lb * sh(b, f["b"])[m] + lc * sh(c, f["c"])[m] + le * sh(e, f["e"])[m]
                z = Y.sum(1)
                q.update({nm + "_一年の円": round(np.median(z) * CAP / 100, -2), nm + "_悪い5％": round(np.quantile(z, .05) * CAP / 100, -2), nm + "_マイナス％": r4(100 * (z < 0).mean(), 0)})
            R.append(q)
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "real.csv"), index=False)
    print(R.to_string(index=False))
    for ac in ("Vantage", "国内"):
        z = R[R.口座 == ac].reset_index(drop=True)
        g, h = z.iloc[0], z.iloc[1]
        ok = h.割り引き十二月 - g.割り引き十二月 >= .05 and h["割り引き_マイナス％"] <= g["割り引き_マイナス％"] and h["見たまま_マイナス％"] <= g["見たまま_マイナス％"]
        print("○" if ok else "×", f"5. 本当に注文できる量（{ac}）：割り引き＋12月", g.割り引き十二月, "→", h.割り引き十二月, "、マイナスの1年", g["割り引き_マイナス％"], "→", h["割り引き_マイナス％"], "%（割り引き）、", g["見たまま_マイナス％"], "→", h["見たまま_マイナス％"], "%（見たまま）")


def fee():
    """後から足した確かめ（判定は変えない）：ユーロドルとドル円の往復の費用を変えた時（a 1R＝1%・b 3万通貨・c 0.3ロット・e 1万通貨）、年ごと"""
    G = setup()
    CAP, M0 = _G["BF"].CAP, JX.M0
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(book_one, range(12), 1)
    X = {k: 2 * np.concatenate([q[k] for q in Q]) for k in ("Vantage", "国内")}
    u = .1 * float(HC.L.full_hourly("GSPC").c.iloc[-1]) * HC.L.YEN / CAP * 100
    C = G["C"]
    c = 2 * C.months(C.a, C.b, np.ones(len(C.a)), hold=HC.VAN) * u
    x = _G["P"].at.reindex(EU.DAYS.tz_localize("Europe/London").tz_convert("UTC").as_unit("s").asi8 + 9 * 3600).to_numpy()
    R, Y = [], {}
    old_ = np.asarray(EU.DAYS < "2016-12-01")
    for qe in (.4, .7, 1.0, 1.4):
        k = _G["c"] * qe / .7
        y = (_G["z"] - k) * x * 1e4 * 161.53 / CAP * 100
        ok = np.isfinite(y)
        e = np.bincount(EU.MI[ok], y[ok], EU.N0)[120:]
        w = (_G["z"] - k) * _G["w"]                                      # 割り引きは計画のとおり R で
        ce = float(np.clip(np.nanmean(w[old_]) / np.nanmean(w[~old_]), 0, 1))
        de = float((_G["D"].pips - (qe - .7)).sum()) * 161.53 / CAP * 100
        for qb in (.6, .9, 1.2):
            b, cb = HC.fee_b(qb)[84:] / CAP * 100, HC.cut_b(qb)
            r = dict(ユーロドルの往復=qe, ドル円の往復=qb)
            for ac in X:
                A = X[ac]
                V = A[:, M0:] + 3 * b[M0:119] + 3 * c[M0:] + e[M0:]
                D = V - ((1 - G["cut"]["a"]) * A[:, M0:].mean(1, keepdims=True) + 3 * (1 - cb) * b[M0:119].mean() + 3 * .78 * c[M0:].mean() + (1 - ce) * e[M0:].mean())
                D = np.c_[D, np.full(len(D), 2 * HC.DEC["a"] + 3 * HC.DEC["b"] / CAP * 100 + 600 / CAP * 100 + de)]
                r.update({f"{ac}_1位の窓": r4(np.median([stab(v[53:]) for v in V])), f"{ac}_割り引き十二月": r4(np.median([stab(v) for v in D]))})
                if qe == .7 and qb == .6:
                    Y[ac] = {y_: int(round(np.median(V[:, 12 * j:12 * j + 12].sum(1)) * CAP / 100, -2)) for j, y_ in enumerate(range(2019, 2027))}
                    dd = [(np.maximum.accumulate(np.r_[0, np.cumsum(v)]) - np.r_[0, np.cumsum(v)]).max() for v in V]
                    Y[ac + "の落ち込み（月末、真ん中）"] = int(round(np.median(dd) * CAP / 100, -2))
            R.append(r)
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "fee.csv"), index=False)
    print(R.to_string(index=False))
    print("年ごとの円", Y)
    g = _G["z"][~old_]
    print("e の1回の値動き（費用の前）：平均", r4(1e4 * np.nanmean(g), 2), "ベーシスポイント、ぶれ", r4(1e4 * np.nanstd(g), 1), "、勝率（0.7pips の後）", r4(100 * np.nanmean((_G["z"] - _G["c"])[~old_][np.isfinite(g)] > 0), 1), "%、いちばん悪い日", r4(100 * np.nanmin(g), 2), "%")


if __name__ == "__main__":
    dict(check=check, run=run, real=real, fee=fee)[CMD]()
