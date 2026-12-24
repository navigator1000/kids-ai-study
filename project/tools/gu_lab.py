#!/usr/bin/env python3
"""4つ一緒の守り（第96部、2026-12-24）。計画書 research/four_guard.md。

使い方：python3 -I -u -W ignore project/tools/gu_lab.py check|run|real <qu_lab.py と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import qu_lab as Q                                                       # noqa: E402

HC, EU, JX, r4, stab = Q.HC, Q.EU, Q.JX, Q.r4, Q.stab
OUT = os.path.join(HERE, "..", "research", "four_guard")
CAP, N, NM, YEN = 975_000, 40_000, 36, 161.53
JA = dict(a="オススメの形", b="仲値の後の売り", c="S&P500 の押し目買い", e="ユーロドルの朝の売り")
KEYS = tuple("abce")


def book(h):
    out = {}
    for nm, on, W in Q.ACC:
        JX.yen(on)
        K = JX.Book(h, W, on)
        T = [K.trades(r) for r in range(12)]
        for t in T:
            t["cost"] = t.fee + t.hold
        out[nm] = np.array([JX.mon(t) for t in T]), np.array([JX.mon(t, "cost") for t in T])
    return out


def data():
    """毎月の円（a は144通り）、1か月の費用の円、割り引き、日ごとの国内FX"""
    Q.setup()
    G = Q._G["G"]
    with mp.get_context("fork").Pool(4) as p:
        B = p.map(book, range(12), 1)
    k = 2 * CAP / 100
    A = {nm: np.concatenate([b[nm][0] for b in B]) * k for nm in ("Vantage", "国内")}
    ca = {nm: np.concatenate([b[nm][1] for b in B])[:, 48:119].mean() * k for nm in A}
    u = .3 * float(HC.L.full_hourly("GSPC").c.iloc[-1]) * YEN                # 0.3ロットの建玉（円）
    C, one = G["C"], np.ones(len(G["C"].a))
    c, c0 = 2 * C.months(C.a, C.b, one, hold=HC.VAN) * u, 2 * C.months(C.a, C.b, one, mult=0.0, hold=0.0) * u
    b, b0 = 3 * HC.fee_b(.6)[84:203], 3 * HC.fee_b(0.0)[84:203]
    P, z, f = Q._G["P"], Q._G["z"], Q._G["c"]
    x = P.at.reindex(EU.DAYS.tz_localize("Europe/London").tz_convert("UTC").as_unit("s").asi8 + 9 * 3600).to_numpy()
    y, y0 = (z - f) * x * 1e4 * YEN, z * x * 1e4 * YEN
    ok = np.isfinite(y)
    m = lambda v: np.bincount(EU.MI[ok], v[ok], EU.N0)[120:239]          # noqa: E731
    V = dict(b=b, c=c, e=m(y))
    cost = dict(b=(b0 - b)[48:].mean(), c=(c0 - c)[48:].mean(), e=(m(y0) - m(y))[48:].mean())
    cut = dict(a=G["cut"]["a"], b=HC.cut_b(.6), c=.22, e=G["cut"]["e"])
    T = G["T"]
    D = pd.concat([pd.Series((T.rs.to_numpy() - .6) * 300, pd.DatetimeIndex(T.d)).rename("b"), pd.Series(y[ok], EU.DAYS[ok]).rename("e")], axis=1)
    return A, ca, V, cost, cut, D[(D.index >= "2010-01-01") & (D.index < "2026-12-01")].sort_index()


def worlds(A, ca, V, cost, cut, seed=96):
    """{手法: (効いている, 効かなくなった)}、どちらも N × 36（円）。4つは同じ月を使う"""
    rng = np.random.default_rng(seed)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, NM // 3))
    m = (s[:, :, None] + np.arange(3)).reshape(N, NM)
    out = {}
    for k in KEYS:
        if k == "a":
            v, mu, c = A[i[:, None], m], A[:, 48:119].mean(1)[i][:, None], ca
        else:
            v, mu, c = V[k][m], V[k][48:119].mean(), cost[k]
        out[k] = v - (1 - cut[k]) * mu, v - mu - c
    return out


def fall(v):
    """月末ごとの、いちばん高かった月末からの下がり（円）。始めの0も山に数える"""
    c = np.cumsum(v, 1)
    return np.maximum.accumulate(np.c_[np.zeros(len(v)), c], 1)[:, 1:] - c


def line(good, step):
    """3年で間違ってやめる割合が10%以下になる、いちばん浅い線（円）"""
    top = fall(good).max(1)
    x = step
    while (top >= x - 1e-9).mean() > .10:
        x += step
    return x


def hit(v, x, m):
    return float((fall(v)[:, :m].max(1) >= x - 1e-9).mean())


def deposit(D, cut, need=204_000):
    """どの営業日に始めても、1年のあいだ b に入る直前の残高が need を下回らないために要るお金（営業日ごと）"""
    b, e = D.b.to_numpy(), D.e.to_numpy()
    mb, me = np.nanmean(b), np.nanmean(e)
    out = {}
    for nm, (kb, ke) in dict(見たまま=(1.0, 1.0), 割り引き=(cut["b"], cut["e"])).items():
        v = np.nan_to_num(b - (1 - kb) * mb) + np.nan_to_num(e - (1 - ke) * me)
        q = np.r_[0.0, np.cumsum(v)]                                     # q[i]：i 日目の朝の、それまでの合計
        at = np.where(np.isfinite(b))[0]                                 # b に入る日
        days = D.index
        last = np.searchsorted(days, days + pd.DateOffset(years=1))
        R = []
        for i in range(len(days)):
            if days[i] + pd.DateOffset(years=1) > days[-1]:
                break
            j = at[(at >= i) & (at < last[i])]
            R.append(need - (q[j] - q[i]).min())
        out[nm] = np.array(R)
    return out, days[:len(R)]


def check():
    A, ca, V, cost, cut, D = data()
    print("1年の費用（円）：a", {k: round(12 * v) for k, v in ca.items()}, "（資金の", {k: r4(1200 * v / CAP) for k, v in ca.items()}, "%。第48部は Vantage で5.2%）", {JA[k]: round(12 * v) for k, v in cost.items()}, "　割り引き", {k: r4(v, 3) for k, v in cut.items()})
    print("S&P500 の1か月のぶれ（円）", round(V["c"][24:].std(ddof=1)), "（第95部は0.1ロットで資金の0.25%＝", round(.0025 * CAP * 3), "）")
    assert 4 < 1200 * ca["Vantage"] / CAP < 6.5 and abs(V["c"][24:].std(ddof=1) / (.0025 * CAP * 3) - 1) < .05 and cost["c"] * 12 > 3000
    for ac in A:
        W = worlds(A[ac], ca[ac], V, cost, cut)
        y = sum(W[k][0][:, :12].sum(1) for k in KEYS)
        print(ac, "効いている世界の1年：真ん中", round(np.median(y), -2), "円、悪い5%", round(np.quantile(y, .05), -2), "円、マイナス", r4(100 * (y < 0).mean(), 0), "%（第95部は", "11.3万円・−5.8万円・14%" if ac == "Vantage" else "13.6万円・−3.8万円・10%", "）")
    v = sum(W[k][0] for k in KEYS)[:300]
    f, bad = fall(v), 0
    for i in range(300):
        eq = top = 0.0
        for j in range(NM):
            eq += v[i, j]
            top = max(top, eq)
            bad += abs(top - eq - f[i, j]) > 1e-6
    print("落ち込みの数え直し", 300 * NM, "か月、違い", bad)
    assert bad == 0
    O, d = deposit(D, cut)
    # 1日だけ、ふつうに足し算で
    i = 1234
    end, bal, low = d[i] + pd.DateOffset(years=1), 0.0, 1e9
    for t, r in D.iloc[i:].iterrows():
        if t >= end:
            break
        if np.isfinite(r.b):
            low = min(low, bal)
        bal += np.nansum([r.b, r.e])
    print("口座のお金の数え直し", round(204_000 - low), round(O["見たまま"][i]), "　始める日の数", len(d), d[0].date(), "〜", d[-1].date())
    assert abs(204_000 - low - O["見たまま"][i]) < 1e-6


def run():
    os.makedirs(OUT, exist_ok=True)
    A, ca, V, cost, cut, D = data()
    R, L, ok1, ok2, ok3 = [], [], [], [], []
    leg = {}
    for ac in A:
        W = worlds(A[ac], ca[ac], V, cost, cut)
        tot = lambda dead: sum(W[k][int(k in dead)] for k in KEYS)       # noqa: E731
        for nm, dead in (("4つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in KEYS), ("4つとも効かない", "abce")):
            v = tot(dead)
            y, z = v[:, :12].sum(1), v.sum(1)
            R.append(dict(a_の口座=ac, 世界=nm, 一年の真ん中=round(np.median(y), -2), 一年の悪い5パーセント=round(np.quantile(y, .05), -2), 一年のマイナス=r4(100 * (y < 0).mean(), 0), 三年の真ん中=round(np.median(z), -2), 三年のマイナス=r4(100 * (z < 0).mean(), 0), 三年の落ち込みの真ん中=round(np.median(fall(v).max(1)), -2)))
            if len(dead) == 1:
                ok1.append(np.median(y) > 0)
                ok2.append((y < 0).mean() <= .40)
        x = line(tot(""), 1000)
        g = [hit(tot("abce"), x, m) for m in (12, 24, 36)]
        ok3.append(g[1] >= .70)
        L.append(dict(a_の口座=ac, 線="全体", 円=x, 間違ってやめる3年=r4(100 * hit(tot(""), x, 36)), 気づける1年=r4(100 * g[0], 0), 気づける2年=r4(100 * g[1], 0), 気づける3年=r4(100 * g[2], 0)))
        for k in KEYS:
            x = line(W[k][0], 500)
            g = [hit(W[k][1], x, m) for m in (12, 24, 36)]
            L.append(dict(a_の口座=ac, 線=JA[k], 円=x, 間違ってやめる3年=r4(100 * hit(W[k][0], x, 36)), 気づける1年=r4(100 * g[0], 0), 気づける2年=r4(100 * g[1], 0), 気づける3年=r4(100 * g[2], 0)))
            leg[ac, k] = g[2] >= .5
    R, L = pd.DataFrame(R), pd.DataFrame(L)
    R.to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    L.to_csv(os.path.join(OUT, "stops.csv"), index=False)
    print(R.to_string(index=False))
    print(L.to_string(index=False))
    O, d = deposit(D, cut)
    F = []
    for nm, v in O.items():
        F.append(dict(成績=nm, 三十万円で続けられた割合=r4(100 * (v <= 300_000).mean()), 九十五パーセントに要る円=int(np.ceil(np.quantile(v, .95) / 1000) * 1000), いちばん悪い日に始めた時=int(np.ceil(v.max() / 1000) * 1000), その日=d[int(v.argmax())].date()))
    F = pd.DataFrame(F)
    F.to_csv(os.path.join(OUT, "deposit.csv"), index=False)
    print(F.to_string(index=False))
    p5 = min((v <= 300_000).mean() for v in O.values())
    Z = [("1. どれか1つが効かなくなっても、1年の真ん中がプラス（8通り）", all(ok1), f"{sum(ok1)}通り"),
         ("2. その時、1年でマイナスになる割合が40%以下（8通り）", all(ok2), f"{sum(ok2)}通り"),
         ("3. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", all(ok3), "・".join(f"{q.a_の口座} {q.気づける2年}%" for q in L[L.線 == "全体"].itertuples())),
         *((f"4. 手法ごとの線（{JA[k]}）：3年で気づける割合が50%以上", all(leg[ac, k] for ac in A), "・".join(f"{q.a_の口座} {q.気づける3年}%" for q in L[L.線 == JA[k]].itertuples())) for k in KEYS),
         ("5. 国内FX に30万円で、1年続けられた割合が95%以上", p5 >= .95, f"低い方で{r4(100 * p5)}%")]
    pd.DataFrame(Z, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in Z:
        print("○" if q[1] else "×", q[0], "：", q[2])


def real():
    """後から足した確かめ（判定は変えない）：本当の並びに線を当てる・ユーロドルの年ごと"""
    A, ca, V, cost, cut, D = data()
    L = pd.read_csv(os.path.join(OUT, "stops.csv")).set_index(["a_の口座", "線"]).円
    mth = lambda j, y0: str(pd.Period(f"{y0}-01", "M") + int(j))         # noqa: E731
    R = []
    for ac in A:
        T = A[ac][:, 24:] + sum(V[k][24:119] for k in "bce")
        for nm, v in (("全体", T), (JA["a"], A[ac][:, 24:])):
            f = fall(v)
            x = L[ac, nm]
            on = (f >= x - 1e-9).any(1)
            R.append(dict(線=f"{nm}（a は{ac}）", 期間="2019-01〜2026-11", 額=x, 途中で触れた割合=r4(100 * on.mean(), 0), いちばん深い落ち込みの真ん中=round(np.median(f.max(1)), -2)))
    for k in "bce":
        y0 = 2019
        v = V[k][24:119][None]
        x, f = L["Vantage", JA[k]], fall(v)[0]
        R.append(dict(線=JA[k], 期間="2019-01〜2026-11", 額=x, 途中で触れた割合=int((f >= x).any()) * 100, いちばん深い落ち込みの真ん中=round(f.max(), -2)))
    m = lambda s: np.bincount((s.index.year - 2010) * 12 + s.index.month - 1, s.fillna(0), 204)[:203][None]      # noqa: E731
    for k in "be":
        f, x = fall(m(D[k]))[0], L["Vantage", JA[k]]
        R.append(dict(線=JA[k], 期間="2010-01〜2026-11", 額=x, 途中で触れた割合=int((f >= x).any()) * 100, いちばん深い落ち込みの真ん中=round(f.max(), -2), 触れた月=mth(np.argmax(f >= x), 2010) if (f >= x).any() else ""))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "real_path.csv"), index=False)
    print(R.fillna("").to_string(index=False))
    f = fall(m(D.e))[0]
    print("ユーロドルの朝の売りの下がり（1万通貨、円、2010年から）：深い月", {mth(j, 2010): int(round(f[j], -2)) for j in np.argsort(-f)[:12]}, "　いま", mth(202, 2010), int(round(f[-1], -2)), "　直前24か月の合計", int(round(m(D.e)[0][-24:].sum(), -2)))
    z, c = pd.Series(Q._G["z"], EU.DAYS).dropna() * 1e4, pd.Series(Q._G["c"], EU.DAYS)
    Y = z.groupby(z.index.year).agg(回数="size", 平均bp="mean", ぶれ="std")
    Y["t"] = Y.平均bp / Y.ぶれ * Y.回数 ** .5
    Y["一万通貨の円"] = (D.e.groupby(D.index.year).sum()).round(-2)
    Y.round(2).to_csv(os.path.join(OUT, "euro_years.csv"))
    print(Y.round(2).to_string())
    for nm, q in (("2007〜2016年11月", z[:"2016-11"]), ("2016年12月〜2023年5月", z["2016-12":"2023-05"]), ("2023年6月〜2026年11月", z["2023-06":])):
        print(nm, "費用の前の平均", r4(q.mean(), 2), "bp、t", r4(q.mean() / q.std() * len(q) ** .5), "、回数", len(q))


if __name__ == "__main__":
    dict(check=check, run=run, real=real)[CMD]()
