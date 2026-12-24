#!/usr/bin/env python3
"""下げ相場の備えに、BTC と ETH の「売りだけの勢い」を足す（第72部、2026-12-24）。計画書 research/bear_hedge.md。

使い方：python3 -I -W ignore project/tools/hd_lab.py <2015年からの15分足> <cache_bw> <12銘柄の1時間足> <コインベースの1時間足> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[5]
sys.argv = sys.argv[:5] + ["x"]
import tp_lab as TP                                                      # noqa: E402

BL, KC = TP.BL, TP.KC
OUT = os.path.join(HERE, "..", "research", "bear_hedge")
NM, MI, r4, stab = TP.NM, TP.MI, TP.r4, TP.stab
M19, M21, M22, M24 = MI(2019), MI(2021), MI(2022), MI(2024)
FORMS = ("20個を等分", "いつも売り", "200本平均の下だけ", "ケルトナーの売りだけ")
J200, JK = [TP.NAMES.index(x) for x in ("200本平均の上", "ケルトナー抜け")]
tval = lambda v: float(v.mean() / v.std(ddof=1) * len(v) ** .5)          # noqa: E731


def short(K, h, form, shift=0):
    """売りだけの月の成績（費用1倍・2倍、1R＝1%）"""
    S, p, A, m = K.look(h)
    S = np.minimum(S[28:48], 0)                                          # 4時間足の20個、売りの側だけ
    pick = dict(zip(FORMS, (range(20), None, [J200], [JK])))[form]
    if pick is None:
        return TP.money(np.full(len(p), -1, np.int8), p, A, m, K.cost, K.sw, 30, 0, NM)[0]
    return np.mean([TP.money(S[j].astype(np.int8), p, A, m, K.cost, K.sw, 30, shift, NM)[0] for j in pick], 0)


def timing(K, h):
    """下向きの指標の割合 f と、次の12時間に売っていた時の R（費用の前）。月ごとの Σ(f−平均)×R"""
    S, p, A, m = K.look(h)
    f = (S[28:48, :-1] < 0).mean(0)
    x = -(p[1:] - p[:-1]) / A[:-1]
    z = (m[:-1] >= 0) & np.isfinite(x) & (np.arange(len(f)) >= 60)
    return f, x, m[:-1], z


def dd(v):
    e = np.r_[0, np.cumsum(v)]
    return float((np.maximum.accumulate(e) - e).max())


def coin(a):
    x = np.load(os.path.join(TP.D1, a + ".npy"))
    return TP.Coin(a, pd.DataFrame(dict(o=x[:, 1], h=x[:, 2], l=x[:, 3], c=x[:, 4]), index=pd.to_datetime(x[:, 0], unit="s")))


def check():
    C = {a: TP.Coin(a) for a in ("BTC", "ETH")}
    # 両方向＝買いだけ＋売りだけ（費用は、乗りかえの時も同じ合計になる）
    d = 0
    for a in C:
        S, p, A, m = C[a].look(0)
        for j in range(28, 48):
            q = [TP.money(f(S[j]).astype(np.int8), p, A, m, C[a].cost, C[a].sw, 30, 0, NM)[0][0] for f in (lambda s: s, lambda s: np.maximum(s, 0), lambda s: np.minimum(s, 0))]
            d = max(d, np.abs(q[0] - q[1] - q[2]).max())
    print("両方向＝買いだけ＋売りだけ、違いの最大", d)
    assert d < 1e-9
    # 素直な数え直し：20個を1つずつ、売りだけを追う
    bad = 0
    for a, h in (("BTC", 0), ("ETH", 7)):
        S, p, A, m = C[a].look(h)
        got = np.zeros(NM)
        for j in range(28, 48):
            on, z = False, 0.0
            for i in range(30, len(p) - 1):
                if m[i] < 0 or not A[i] > 0:
                    on = False
                    continue
                want = S[j, i] < 0
                if want != on:
                    got[m[i]] -= C[a].cost / 2 * p[i] * (z if on else 1 / A[i]) / 20
                    z = 1 / A[i] if want else z
                    on = want
                if on:
                    got[m[i]] -= (p[i + 1] - p[i]) * z / 20
        d = np.abs(got - short(C[a], h, FORMS[0])[0]).max()
        bad += d > 1e-9
        print(a, h, "時の数え直し、違いの最大", d)
    assert bad == 0
    # わざと先を見た合図なら、時機の効き目が大きく出るか（道具が働いているか）
    K = coin("XRP")
    f, x, m, z = timing(K, 0)
    g = (x > 0).astype(float)
    print("時機の効き目の確かめ：本物", r4(np.sum((f[z] - f[z].mean()) * x[z]), 1), "　先を見た合図", r4(np.sum((g[z] - g[z].mean()) * x[z]), 1), "　ばらばらの合図", r4(np.sum((np.random.default_rng(1).permutation(f[z]) - f[z].mean()) * x[z]), 1))


def run():
    os.makedirs(OUT, exist_ok=True)
    C = {a: TP.Coin(a) for a in ("BTC", "ETH")}
    # 1：見ていない10銘柄で、時機の効き目
    f0 = {a: KC.first(KC.Coin(a)) + 24 for a in KC.NEW}
    act = np.array([sum(f0[a] <= m for a in KC.NEW) for m in range(NM)], float)
    G, E = np.zeros(NM), []
    for a in KC.NEW + ["BTC", "ETH"]:
        K = coin(a) if a in KC.NEW else C[a]
        f, x, m, z = timing(K, 0)
        z &= m >= f0.get(a, M19)
        g = np.bincount(m[z], (f[z] - f[z].mean()) * x[z], NM)[:NM]
        s0 = f0.get(a, M19)
        E.append(dict(銘柄=a, 下向きの割合の平均=r4(f[z].mean()), いつも売りの1回のR=r4(x[z].mean(), 4), 時機の効き目のt=r4(tval(g[s0:])), 二〇二二年からのt=r4(tval(g[M22:]))))
        if a in KC.NEW:
            G += g
    G = (G / np.maximum(act, 1))[M19:]
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "timing.csv"), index=False)
    print(E.to_string(index=False))
    l = [tval(G) >= 2 and G[M22 - M19:].mean() > 0]
    print("10銘柄の時機の効き目：月平均", r4(G.mean(), 3), "R　t", r4(tval(G)), "　2022年から t", r4(tval(G[M22 - M19:])))
    # 2〜4：144通り
    btc = pd.read_csv(os.path.join(TP.D15, "BTC.csv"), index_col=0, parse_dates=True).close.resample("ME").last()
    chg = btc.pct_change()
    chg = np.array([chg.get(pd.Timestamp(TP.Y0 + k // 12, k % 12 + 1, 1) + pd.offsets.MonthEnd(0), np.nan) for k in range(NM)])
    W, one = [], None
    for h in range(12):
        X = {n: sum(short(C[a], h, n) for a in C) / 2 for n in FORMS}
        P = BL.pair(h)
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in P.items()}
            b = np.r_[np.zeros(24), BL.months(pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in P.items()])) * 2]
            m0 = max(M19, max(p[0][0] for p in pk.values()) + 24)
            q = dict(始まり=h, 選び直し=r + 1, 元=stab(b[m0:]), 元_2022=stab(b[M22:]), 元_21から23=stab(b[M21:M24]), 元_24から26=stab(b[M24:]), 元_年=12 * b[m0:].mean(), 元_落ち込み=dd(b[m0:]))
            dn, up = chg <= -.1, chg >= .1
            dn[:m0] = up[:m0] = False
            q.update(元_下げ月=b[dn].mean(), 元_上げ月=b[up].mean())
            for n in FORMS:
                x, x2 = X[n]
                z = b[M19:M22].std() / x[M19:M22].std() / 2
                y = b + z * x
                q.update({n + "_単独": stab(x[M19:]), n + "_単独2022": stab(x[M22:]), n: stab(y[m0:]), n + "_2022": stab(y[M22:]), n + "_21から23": stab(y[M21:M24]), n + "_24から26": stab(y[M24:]), n + "_年": 12 * y[m0:].mean(), n + "_落ち込み": dd(y[m0:]), n + "_下げ月": y[dn].mean(), n + "_上げ月": y[up].mean(), n + "_量": z, n + "_相関": np.corrcoef(b[m0:], x[m0:])[0, 1], n + "_費用2倍": stab((b + z * x2)[m0:])})
                if h == r == 0 and n == FORMS[0]:
                    one = (b, z * x)
            W.append(q)
    W = pd.DataFrame(W)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = W.median(numeric_only=True)
    M = [dict(形="オススメの形だけ", 二〇一九年から=r4(md.元), 二〇二二年から=r4(md.元_2022), 二一から二三=r4(md.元_21から23), 二四から二六=r4(md.元_24から26), 一年=r4(md.元_年, 1), 落ち込み=r4(md.元_落ち込み, 1), 下げ月=r4(md.元_下げ月), 上げ月=r4(md.元_上げ月))]
    for n in FORMS:
        M.append(dict(形="＋" + n, 二〇一九年から=r4(md[n]), 二〇二二年から=r4(md[n + "_2022"]), 二一から二三=r4(md[n + "_21から23"]), 二四から二六=r4(md[n + "_24から26"]), 一年=r4(md[n + "_年"], 1), 落ち込み=r4(md[n + "_落ち込み"], 1), 下げ月=r4(md[n + "_下げ月"]), 上げ月=r4(md[n + "_上げ月"]), 上がった通り=int((W[n] > W.元).sum()), 単独=r4(md[n + "_単独"]), 単独2022=r4(md[n + "_単独2022"]), 相関=r4(md[n + "_相関"]), 量=r4(md[n + "_量"])))
    M = pd.DataFrame(M).fillna("")
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print("BTC が10%以上下がった月", int((chg[M19:] <= -.1).sum()), "　上がった月", int((chg[M19:] >= .1).sum()))
    print(M.to_string(index=False))
    n = FORMS[0]
    l += [md[n] - md.元 >= .1 and md[n + "_2022"] - md.元_2022 >= .1, md[n + "_下げ月"] > md.元_下げ月 and md[n + "_上げ月"] >= .75 * md.元_上げ月, md[n + "_落ち込み"] < md.元_落ち込み and md[n + "_年"] >= md.元_年]
    print("線", "".join("○" if q else "×" for q in l))
    b, x = one
    print("年ごと（9時と21時・1月、1R＝1%）\n", pd.DataFrame({str(y): [r4(v[MI(y):MI(y + 1)].sum(), 1) for v in (b, x, b + x)] for y in range(2018, 2027)}, index=["オススメの形", "売りの備え", "合わせて"]).to_string())
    v = sum(short(C[a], 0, n)[0] * (np.arange(NM) >= (MI(2016, 8) if a == "ETH" else MI(2015, 9))) for a in C) / 2
    print("見ていない2015年9月〜2017年7月（上げ相場）の売りの備え：合計", r4(v[MI(2015, 9):MI(2017, 8)].sum() * md[n + "_量"], 1), "%（足す量で）")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
