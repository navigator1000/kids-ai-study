#!/usr/bin/env python3
"""決まった時に出る大きな注文に乗る形（第27部、2026-12-24）。計画書 research/forced_flow.md。

使い方（<時間足> は Dukascopy の月ごとの時間足、<日足> は Yahoo の GSPC.json・TNX.json・IEF.json の場所）
  python3 -I -W ignore project/tools/ff_lab.py <時間足> check <日足>   道具と日付の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/ff_lab.py <時間足> run <日足>     本番
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fomc_dates as F                                                   # noqa: E402
import im_lab as M                                                       # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "forced_flow")
COST, SWAP, NM, SETS = 0.0002, 0.079 / 365, 95, 2000
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
# 予定の出ていた声明の日。2021年からは fomc_dates.py と同じ
OLD = """2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26 2017-09-20 2017-11-01 2017-12-13 2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11 2020-01-29 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16""".split()


def fomc():
    new = next(v for v in vars(F).values() if isinstance(v, (list, tuple, set, dict, str)) and "2021-01-27" in str(v))
    new = new.split() if isinstance(new, str) else [str(x)[:10] for x in new]
    return sorted(pd.Timestamp(x) for x in set(OLD) | {x for x in new if "2021" <= x < "2026-12-01"})


def daily(n):
    j = json.load(open(os.path.join(sys.argv[3], n + ".json")))["chart"]["result"][0]
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(pd.to_datetime(j["timestamp"], unit="s").date))
    return s[~s.index.duplicated(keep="last")].dropna()


def ohlc(n):
    j = json.load(open(os.path.join(sys.argv[3], n + ".json")))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime(pd.to_datetime(j["timestamp"], unit="s").date)).dropna()
    return d[d.index < "2026-12-01"]


def tval(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0


def months(dates, R, lo=0, n=NM):
    d = pd.DatetimeIndex(dates)
    m = np.asarray((d.year - 2019) * 12 + d.month - 1) - lo
    b = (m >= 0) & (m < n)
    return np.bincount(m[b], weights=0.5 * np.asarray(R, float)[b], minlength=n)


def four(dates, g, u, cost):
    """2019年から・2021〜23年・2024〜26年・費用2倍の安定度。g＝費用の前の値動き、u＝1つ分の値幅に対する量"""
    v, w = months(dates, (g - cost) * u), months(dates, (g - 2 * cost) * u)
    return M.stab(v), M.stab(v[24:60]), M.stab(v[60:]), M.stab(w)


# ------------------------------------------------------------ A. 月末の組み直し
def bond(y):
    """10年債を利回り y（%）で毎日組み直した時の1日の動き"""
    y = y / 100
    p = y.shift(1)
    dur = (1 - (1 + p / 2) ** -20) / p
    conv = 80.0
    dy = y - p
    return p / 252 - dur * dy + 0.5 * conv * dy ** 2


def ends(S, B, N=5):
    """月ごとの、見る日と閉じる日と、その時までの「株 − 債券」"""
    m = S.index.year * 12 + S.index.month
    last = np.flatnonzero(np.r_[m[1:] != m[:-1], True])                  # 月の最後の営業日
    c, b = S.close.to_numpy(), np.r_[1, np.cumprod(1 + B[1:])]
    L = []
    for a, z in zip(last[:-1], last[1:]):
        if z - N > a:
            i = z - N
            L.append((i, z, c[i] / c[a] - b[i] / b[a]))
    return L


def partA(S, B, N=5, X=0.0, sig=None):
    L = [q for q in ends(S, B, N) if S.index[q[1]] < pd.Timestamp("2026-12-01")]
    i, z = np.array([q[0] for q in L]), np.array([q[1] for q in L])
    s = np.array([q[2] for q in L]) if sig is None else sig
    c = S.close.to_numpy()
    side = np.where(np.abs(s) >= X, -np.sign(s), 0)
    nights = (S.index[z] - S.index[i]).days.to_numpy()
    g = side * (c[z] / c[i] - 1) - SWAP * nights * (side > 0)
    ok = (side != 0) & np.isfinite(S.atr.to_numpy()[i])
    return S.index[z][ok], g[ok], (c[i] / S.atr.to_numpy()[i])[ok], s, side[ok]


# ------------------------------------------------------------ B. FOMC の前
def index(nm):
    H = M.hours(M.MK[nm][0]).rename(columns={"h": "hp"})
    D = M.sessions(nm, H)
    return H.set_index("t").o, D.atr


def at(day, h, tz="America/New_York"):
    return int((day + pd.Timedelta(hours=h)).tz_localize(tz).timestamp())


def partB(days, P, a=14, b=13):
    """2つの指数の平均。前の営業日の a 時に買い、当日の b 時に閉じる"""
    L = []
    for d in days:
        p = d - pd.Timedelta(days=3 if d.dayofweek == 0 else 1)
        x = []
        for O, A in P.values():
            e, c = O.get(at(p, a)), O.get(at(d, b))
            v = A.get(d)
            x.append((np.nan, np.nan) if e is None or c is None or v is None or not v > 0 else (c / e - 1 - SWAP * (d - p).days, e / v))
        x = np.array(x)
        if np.isfinite(x).all():
            L.append((d, x[:, 0].mean(), x[:, 0] @ x[:, 1] / 2, COST * x[:, 1].mean()))
    d, g, R, c = zip(*L)
    return pd.DatetimeIndex(d), np.array(g), np.array(R), np.array(c)    # R は費用の前、c は R で見た費用


# ------------------------------------------------------------ C. 引け前の1時間
def partC(D, nm, k=1.0, h=15, n=14, cost=None, coin=None):
    cost = M.MK[nm][4] if cost is None else cost
    m = (D[h] / D.P0 - 1).to_numpy()
    u = pd.Series(np.abs(m)).rolling(n, min_periods=max(5, n * 2 // 3)).mean().shift(1).to_numpy()
    s = np.where(np.abs(m) > k * u, np.sign(m), 0)
    ok = (s != 0) & np.isfinite(u) & np.isfinite(D.X.to_numpy()) & (D.atr > 0).to_numpy()
    if coin is not None:
        s = np.where(ok, coin, 0)
    g = np.where(ok, s * (D.X.to_numpy() / D[h].to_numpy() - 1), 0.0)
    q = D[h].to_numpy() / D.atr.to_numpy()
    return ok, g, np.where(ok, q, 0.0), cost


def say(nm, v, extra=""):
    print(f"{nm}　2019年から {v[0]:.2f}、2021〜23年 {v[1]:.2f}、2024〜26年 {v[2]:.2f}、費用2倍 {v[3]:.2f}{extra}")


def check():
    S, y = ohlc("GSPC"), daily("TNX")
    S["atr"] = pd.concat([S.high - S.low, (S.high - S.close.shift()).abs(), (S.low - S.close.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
    B = bond(y.reindex(S.index).ffill())
    i = daily("IEF").pct_change().reindex(S.index)
    z = pd.concat([B, i], axis=1).loc["2002-08-01":].dropna()
    print("10年債の作り物と IEF（7〜10年債の ETF）の1日の動きの相関", r4(z.corr().iloc[0, 1], 3), "　1日の散らばり", r4(100 * z.iloc[:, 0].std(), 3), r4(100 * z.iloc[:, 1].std(), 3))
    assert z.corr().iloc[0, 1] > 0.9
    # A を、部品を使わずに数え直す
    d, g, u, s, side = partA(S, B.fillna(0).to_numpy())
    C, bad, n = S.close, 0, 0
    P = {str(a.date()): (x, w) for a, x, w in zip(d, g, side)}
    for ym in pd.period_range("1990-02", "2026-11", freq="M"):
        days = [t for t in C.index if t.to_period("M") == ym] if n < 60 else list(C[str(ym)].index)
        prev = C[C.index < days[0]].index[-1]
        e, x = days[-6], days[-1]
        st = C[e] / C[prev] - 1
        bo = 1.0
        for t in days[:-5]:
            bo *= 1 + B[t]
        w = -1 if st - (bo - 1) > 0 else 1
        q = w * (C[x] / C[e] - 1) - (SWAP * (x - e).days if w > 0 else 0)
        n += 1
        if str(x.date()) in P and (abs(P[str(x.date())][0] - q) > 1e-9 or P[str(x.date())][1] != w):
            bad += 1
    print("A：月", n, "　道具と違う月", bad, "　道具の回数", len(d))
    assert bad == 0 and n > 440
    # B の日付：声明の時刻（14時）の足が、ふだんより大きく動いているか
    H = M.hours("USA500IDXUSD")
    R = ((H.h - H.l) / H.o).set_axis(H.t)
    F0, hit = fomc(), []
    print("声明の日", len(F0), F0[0].date(), F0[-1].date(), "　年ごと", pd.Series([x.year for x in F0]).value_counts().sort_index().to_dict())
    for x in F0:
        a, b = R.get(at(x, 14)), R.get(at(x, 12))
        near = [R.get(at(x + pd.Timedelta(days=k), 14)) for k in (-7, -6, -5, 5, 6, 7)]
        near = [v for v in near if v is not None]
        hit.append(a is not None and a > 1.3 * np.median(near))
        if not hit[-1]:
            print("　　14時の足が大きくない日", x.date(), r4(100 * a, 2) if a else a, r4(100 * np.median(near), 2))
    print("14時の足が、前後の週の同じ時刻の1.3倍より動いた日", sum(hit), "/", len(hit))
    # C：時間足から直接引いた値と同じか
    for nm in ("NAS100", "SP500", "JPN225"):
        O, A = index(nm)
        D = M.load(nm)
        ok, g, q, c = partC(D, nm, h=15 if nm != "JPN225" else 14)
        tz, cl = M.MK[nm][1], M.MK[nm][3]
        e = 0
        for t in D.index[ok][::7]:
            p, x = O.get(at(t, cl - 1, tz)), O.get(at(t, cl, tz))
            w = g[D.index.get_loc(t)]
            e += p is not None and x is not None and abs(abs(x / p - 1) - abs(w)) > 1e-9
        print("C：", nm, "回数", int(ok.sum()), "　値動きが違う日", e)
        assert e == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(27)
    rows, near = [], []

    def close(nm, v, fake, med, old, cnt, mean, t):
        one = v[0] >= 1 and v[1] >= 0.5 and v[2] >= 0.5 and v[3] >= 0.5 and v[0] > fake
        two, three = med >= 0.5, old[0] > 0
        ans = "★（仮）" if one and two and three else "△" if v[0] >= 0.5 and v[3] >= 0 and two and three else "×"
        say(nm, v, f"　でたらめの95%点 {fake:.2f}　近い形の真ん中 {med:.2f}　前の期間 {old[0]:+.3f}%（t {old[1]:.2f}、{old[2]}回）　→ {ans}")
        print(f"　　　{cnt}回、1回 {mean:+.3f}%（t {t:.2f}）")
        rows.append(dict(形=nm, 回数=cnt, 一回パーセント=r4(mean, 3), t値=r4(t), 二〇一九年から=r4(v[0]), 二〇二一から二三年=r4(v[1]), 二〇二四から二六年=r4(v[2]), 費用2倍=r4(v[3]), でたらめの95点=r4(fake), 近い形の真ん中=r4(med),
                         前の期間パーセント=r4(old[0], 3), 前の期間のt値=r4(old[1]), 前の期間の回数=old[2], 線1="○" if one else "×", 線2="○" if two else "×", 線3="○" if three else "×", 答え=ans))

    # A
    S, y = ohlc("GSPC"), daily("TNX")
    S["atr"] = pd.concat([S.high - S.low, (S.high - S.close.shift()).abs(), (S.low - S.close.shift()).abs()], axis=1).max(axis=1).rolling(14).mean()
    B = bond(y.reindex(S.index).ffill()).fillna(0).to_numpy()
    d, g, u, s, side = partA(S, B)
    v = four(d, g, u, COST)
    n19 = d >= "2019-01-01"
    fake = np.quantile([four(*partA(S, B, sig=rng.permutation(s))[:3], COST)[0] for _ in range(SETS)], 0.95)
    med = []
    for N in (3, 4, 5, 6, 7):
        for X in (0, 0.01, 0.02, 0.03, 0.04):
            a = partA(S, B, N, X)
            med.append(four(*a[:3], COST)[0])
            near.append(dict(形="A 月末の組み直し", 一つめ=f"{N}営業日前", 二つめ=f"差{100 * X:.0f}%以上", 三つめ="", 安定度=r4(med[-1])))
    o = 100 * (g[~n19] - COST)
    close("A 月末の組み直し", v, fake, np.median(med), (o.mean(), tval(o), len(o)), int(n19.sum()), 100 * (g[n19] - COST).mean(), tval(g[n19] - COST))
    for nm, b in (("買い", side > 0), ("売り", side < 0)):
        for lab, w in (("1990〜2018年", ~n19), ("2019年から", n19)):
            q = 100 * (g[b & w] - COST)
            print(f"　　　{nm}・{lab}：{len(q)}回、1回 {q.mean():+.3f}%（t {tval(q):.2f}）")
            near.append(dict(形="A の向きと期間", 一つめ=nm, 二つめ=lab, 三つめ=f"{len(q)}回", 安定度=r4(q.mean(), 3)))

    # B
    P = {k: index(k) for k in ("NAS100", "SP500")}
    F0 = fomc()
    d, g, R, c = partB(F0, P)
    f4 = lambda d, R, c: (lambda v, w: (M.stab(v), M.stab(v[24:60]), M.stab(v[60:]), M.stab(w)))(months(d, R - c), months(d, R - 2 * c))      # noqa: E731
    v = f4(d, R, c)
    pool = {}
    bad = {x + pd.Timedelta(days=k) for x in F0 for k in range(-2, 3)}
    alld = [t for t in P["SP500"][1].index if t not in bad]
    al = partB(alld, P)
    val = {t: (a, b, q) for t, a, b, q in zip(*al)}
    for x in F0:
        pool[x] = [t for t in val if t.year == x.year and t.month == x.month and t.dayofweek == x.dayofweek] or [t for t in val if t.year == x.year and t.month == x.month]
    fk = []
    for _ in range(SETS):
        w = [pool[x][rng.integers(len(pool[x]))] for x in F0]
        q = np.array([val[t] for t in w])
        fk.append((f4(pd.DatetimeIndex(w), q[:, 1], q[:, 2])[0], q[:, 0].mean()))
    fk = np.array(fk)
    med = []
    for a in (10, 12, 13, 14, 15):
        for b in (10, 11, 12, 13, 14):
            q = partB(F0, P, a, b)
            med.append(f4(q[0], q[2], q[3])[0])
            near.append(dict(形="B FOMC の前", 一つめ=f"前の日の{a}時に買う", 二つめ=f"当日の{b}時に閉じる", 三つめ=f"1回 {100 * (q[1] - COST).mean():+.3f}%", 安定度=r4(med[-1])))
    n19 = d >= "2019-01-01"
    o = 100 * (g[~n19] - COST)
    close("B FOMC の前", v, np.quantile(fk[:, 0], 0.95), np.median(med), (o.mean(), tval(o), len(o)), int(n19.sum()), 100 * (g[n19] - COST).mean(), tval(g[n19] - COST))
    print(f"　　　全部で {len(g)}回、1回 {100 * (g - COST).mean():+.3f}%（t {tval(g - COST):.2f}）。でたらめな日の1回の平均 {100 * (fk[:, 1].mean() - COST):+.3f}%、本物以上 {(fk[:, 1] >= g.mean()).sum()}/{SETS}")
    for lab, w in (("2017〜2018年", ~n19), ("2019〜2021年", n19 & (d < "2022-01-01")), ("2022〜2026年", d >= "2022-01-01")):
        near.append(dict(形="B の期間", 一つめ=lab, 二つめ=f"{int(w.sum())}回", 三つめ=f"t {tval(g[w] - COST):.2f}", 安定度=r4(100 * (g[w] - COST).mean(), 3)))
        print(f"　　　{lab}：{int(w.sum())}回、1回 {100 * (g[w] - COST).mean():+.3f}%（t {tval(g[w] - COST):.2f}）")

    # C
    for nm, L in (("C 引け前の1時間（アメリカ）", ("NAS100", "SP500")), ("C 引け前の1時間（日経225、参考）", ("JPN225",))):
        T = {k: M.load(k) for k in L}
        last = 14 if L == ("JPN225",) else 15

        def mon(k=1.0, h=last, n=14, coin=False):
            v = w = 0
            for q in L:
                co = np.where(rng.random(len(T[q])) < 0.5, 1, -1) if coin else None
                ok, g, u, c = partC(T[q], q, k, h, n, coin=co)
                v, w = v + months(T[q].index, np.where(ok, (g - c) * u, 0)) / len(L), w + months(T[q].index, np.where(ok, (g - 2 * c) * u, 0)) / len(L)
            return M.stab(v), M.stab(v[24:60]), M.stab(v[60:]), M.stab(w)
        v = mon()
        fake = np.quantile([mon(coin=True)[0] for _ in range(SETS)], 0.95)
        med = []
        for k in (0, 0.5, 1, 1.5, 2):
            for h in (last - 2, last - 1, last):
                for n in (14, 30):
                    med.append(mon(k, h, n)[0])
                    near.append(dict(形=nm, 一つめ=f"{k:g}倍", 二つめ=f"{h}時に入る", 三つめ=f"{n}日", 安定度=r4(med[-1])))
        G, D0 = [], []
        for q in L:
            ok, g, u, c = partC(T[q], q, h=last)
            G.append(pd.Series(100 * (g - c)[ok], index=T[q].index[ok]))
        G = pd.concat(G).groupby(level=0).mean()
        n19 = G.index >= "2019-01-01"
        o = G[~n19].to_numpy()
        close(nm, v, fake, np.median(med), (o.mean(), tval(o), len(o)), int(n19.sum()), G[n19].mean(), tval(G[n19]))
        print(f"　　　費用の前の1回 {G[n19].mean() + 100 * c:+.3f}%（t {tval(G[n19] + 100 * c):.2f}）")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(near).to_csv(os.path.join(OUT, "near.csv"), index=False)


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
