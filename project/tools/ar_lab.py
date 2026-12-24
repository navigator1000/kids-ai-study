#!/usr/bin/env python3
"""発表の後の1時間の向きに、ついていく・逆らう（第59部、2026-12-24）。計画書 research/after_release.md。

使い方：python3 -I -W ignore project/tools/ar_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|run
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[11]
ARG = sys.argv[:11] + ["x"]
sys.argv = list(ARG)
import ll_lab as LL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "after_release")
r4, stab, TG, IX = LL.r4, LL.stab, LL.TG, LL.IX
MK = list(TG)
EV = ("FOMC", "雇用統計", "CPI")
HR = {"FOMC": 14, "雇用統計": 8, "CPI": 8}
FORMS = list(itertools.product(EV, (1, -1), ("引け", "1日", "3日"), (0.0, .3)))


def days():
    import ff_lab as FF
    nf, cp = FF.releases()
    fo = FF.fomc()
    sys.argv = list(ARG)
    f = lambda L: sorted(d for d in set(L) if pd.Timestamp("2017-01-01") <= d < pd.Timestamp("2026-12-01"))      # noqa: E731
    return {"FOMC": f(fo), "雇用統計": f(nf), "CPI": f(cp)}


def et(d, h):
    """米国東部の時刻 → 世界標準時の秒"""
    return np.asarray((pd.DatetimeIndex(d) + pd.Timedelta(hours=h)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None).astype("datetime64[s]").astype(np.int64))


def price(H, T, exact=False):
    """T の値段。足がなければ、6時間前までの最後の終値"""
    t, o, c = H.t.to_numpy(np.int64), H.o.to_numpy(float), H.c.to_numpy(float)
    i = np.searchsorted(t, T)
    j = np.minimum(i, len(t) - 1)
    hit = t[j] == T
    p = np.where(hit, o[j], np.nan)
    if not exact:
        k = np.maximum(i - 1, 0)
        p = np.where(~hit & (T - t[k] <= 6 * 3600) & (T > t[k]), c[k], p)
    return p


def table():
    """平日 × 市場 の、最初の動き・3つの出方の値動き（ATR 1つ分）・費用・スワップ。発表の時刻2通り（8時・14時）"""
    _, A = LL.load()
    nx = lambda k: IX[np.minimum(np.arange(len(IX)) + k, len(IX) - 1)]   # noqa: E731
    X = {}
    for h in (8, 14):
        F, G, C, W = np.full((len(IX), len(MK)), np.nan), np.full((len(IX), len(MK), 3), np.nan), np.full((len(IX), len(MK)), np.nan), np.full((len(IX), len(MK), 3), np.nan)
        for m, nm in enumerate(MK):
            H = LL.hourly(nm)
            if nm not in ("BTC", "ETH"):
                H = H[H.h > H.l]
            H = H[(H.t >= 1480550400) & (H.t < 1796601600)].reset_index(drop=True)
            a = A[nm].to_numpy()
            p0, e = price(H, et(IX, h), True), price(H, et(IX, h + 1), True)
            t = H.t.to_numpy(np.int64)
            i = np.minimum(np.searchsorted(t, et(IX, h)), len(t) - 1)
            p1 = np.where(t[i] == et(IX, h), H.c.to_numpy(float)[i], np.nan)
            F[:, m] = (p1 - p0) / a
            c, sw, _ = TG[nm]
            C[:, m] = (c if nm in LL.FXN else c * e) / a
            ex = [et(IX if h == 8 else nx(1), 16), et(nx(1), h + 1), et(nx(3), h + 1)]
            for q, T in enumerate(ex):
                x = price(H, T)
                G[:, m, q] = (x - e) / a
                W[:, m, q] = sw * (T - et(IX, h + 1)) / 86400 / 365 * e / a
        F[~np.isfinite(G).all(2)] = np.nan
        X[h] = (F, G, C, W)
    return X


def pnl(X, h, ix, d, q, th, mult=1.0):
    """日（ix）× 市場 の成績（R）。入らない所は NaN"""
    F, G, C, W = X[h]
    f = F[ix]
    s = np.sign(f) * d
    s = np.where((np.abs(f) >= th) & (s != 0) & np.isfinite(f), s, np.nan)
    return s * G[ix][:, :, q] - mult * C[ix] - np.where(s > 0, W[ix][:, :, q], 0)


def tval(v, ax=0):
    n = np.isfinite(v).sum(ax)
    with np.errstate(all="ignore"):
        return np.where(n >= 15, np.nanmean(v, ax) / np.nanstd(v, ax, ddof=1) * np.sqrt(n), 0.0)


def pool_day(v):
    """1日の中の市場をまとめる（平均）"""
    k = np.isfinite(v).any(1)
    return np.nanmean(np.where(k[:, None], v, 0), 1), k


def check():
    E, X = days(), table()
    print({k: (len(v), str(v[0].date()), str(v[-1].date())) for k, v in E.items()})
    for k, L in E.items():
        ix = IX.get_indexer(L)
        assert (ix >= 0).all()
        F = np.abs(X[HR[k]][0])
        o = np.setdiff1d(np.arange(len(IX)), np.concatenate([IX.get_indexer(v) for v in E.values()]))
        print(k, "最初の1時間の動き（ATR 比）の真ん中：発表の日", r4(np.nanmedian(F[ix]), 3), "　ほかの日", r4(np.nanmedian(F[o]), 3), "　値段のある日", {nm: int(np.isfinite(F[ix, m]).sum()) for m, nm in enumerate(MK)})
    # 表を使わない数え直し
    rng, bad, n = np.random.default_rng(1), 0, 0
    _, A = LL.load()
    for nm in ("BTC", "金", "ナスダック100", "香港50", "ドル円"):
        H = LL.hourly(nm)
        if nm not in ("BTC", "ETH"):
            H = H[H.h > H.l]
        S = H.set_index(pd.to_datetime(H.t, unit="s"))
        m = MK.index(nm)
        for _ in range(120):
            k = EV[rng.integers(3)]
            d = E[k][rng.integers(2, len(E[k]) - 2)]
            h = HR[k]
            z = lambda day, hh: (day + pd.Timedelta(hours=hh)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)     # noqa: E731
            q, dr, th = int(rng.integers(3)), int(rng.choice([1, -1])), float(rng.choice([0, .3]))
            bd = lambda k_: d + pd.offsets.BDay(k_)                      # noqa: E731
            te = [z(d if h == 8 else bd(1), 16), z(bd(1), h + 1), z(bd(3), h + 1)][q]
            have = pnl(X, h, IX.get_indexer([d]), dr, q, th)[0, m]
            n += 1

            def at(T):
                if T in S.index:
                    return S.o[T]
                b = S[(S.index < T) & (S.index >= T - pd.Timedelta(hours=6))]
                return b.c.iloc[-1] if len(b) else np.nan
            a = A[nm][d]
            allx = [at(x) for x in (z(d if h == 8 else bd(1), 16), z(bd(1), h + 1), z(bd(3), h + 1))]
            if z(d, h) not in S.index or z(d, h + 1) not in S.index or not np.isfinite(allx).all() or not np.isfinite(a):
                bad += np.isfinite(have)
                continue
            f, e = (S.c[z(d, h)] - S.o[z(d, h)]) / a, S.o[z(d, h + 1)]
            s = np.sign(f) * dr
            if s == 0 or abs(f) < th:
                bad += np.isfinite(have)
                continue
            c, sw, _ = TG[nm]
            v = s * (at(te) - e) / a - (c if nm in LL.FXN else c * e) / a - (sw * (te - z(d, h + 1)).total_seconds() / 86400 / 365 * e / a if s > 0 else 0)
            bad += not (abs(v - have) < 1e-9)
    print("数え直し", n, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    E, X = days(), table()
    I = {k: IX.get_indexer(v) for k, v in E.items()}
    ban = {j for v in I.values() for i in v for j in (i - 1, i, i + 1)}
    free = np.array([i for i in range(20, len(IX) - 5) if i not in ban])
    G = pd.Series(free).groupby([IX[free].year, IX[free].dayofweek]).apply(np.array).to_dict()
    rng = np.random.default_rng(59)
    fake = lambda k: np.array([rng.choice(G[(IX[i].year, IX[i].dayofweek)]) for i in I[k]])      # noqa: E731

    def main(ii, d, mult=1.0, th=.3, q=1):
        day, val = [], []
        for k in EV:
            v, ok = pool_day(pnl(X, HR[k], ii[k], d, q, th, mult))
            day.append(I[k][ok])
            val.append(v[ok])
        return np.concatenate(day), np.concatenate(val)
    # 1. 本筋
    dy, v = main(I, 1)
    g = main(I, 1, 0.0)[1]
    t1 = float(tval(v))
    d, w = (1, v) if t1 > -2 else (-1, main(I, -1)[1])
    F = [{k: fake(k) for k in EV} for _ in range(1000)]
    fm = np.array([main(f, d)[1].mean() for f in F])
    l1 = float(tval(w)) >= 2 and w.mean() > np.quantile(fm, .95)
    mi = np.asarray((IX[dy].year - 2017) * 12 + IX[dy].month - 1)
    st = lambda x: [stab(z) for z in (lambda s: (s[24:], s[48:84], s[84:]))(np.bincount(mi, x, 119))]      # noqa: E731
    a, a2 = st(w), st(main(I, d, 2.0)[1])
    print("本筋：ついていく", dict(日数=len(v), 一回R=r4(v.mean(), 3), t=r4(t1), 勝率=r4(100 * (v > 0).mean(), 1), 費用の前R=r4(g.mean(), 3), でたらめの真ん中=r4(np.median(fm), 3), でたらめの95点=r4(np.quantile(fm, .95), 3), 線1="○" if l1 else "×", 向き="ついていく" if d > 0 else "逆らう", 安定度=[r4(x) for x in a], 費用2倍=r4(a2[0])))
    # 2. 総当たり
    y = IX.year.to_numpy()

    def scan(ii):
        o = []
        for k, dr, ex, th in FORMS:
            z = pnl(X, HR[k], ii[k], dr, ("引け", "1日", "3日").index(ex), th)
            b = y[I[k]] <= 2021
            o.append((tval(z[b]), tval(z[~b]), np.isfinite(z).sum(0), np.nanmean(np.where(np.isfinite(z).any(0), z, 0), 0)))
        return [np.stack(q) for q in zip(*o)]
    s1, s2, n, mean = scan(I)
    pick = s1 >= 2
    hit = int((pick & (s2 >= 2)).sum())
    Z = np.array([(lambda q: ((q[0] >= 2).sum(), ((q[0] >= 2) & (q[1] >= 2)).sum()))(scan(f)) for f in F[:300]])
    l3 = [bool(pick.any()) and np.median(s2[pick]) >= 1, hit > np.quantile(Z[:, 1], .95)]
    R = dict(数えた形=s1.size, 前半で2以上=int(pick.sum()), でたらめの真ん中=int(np.median(Z[:, 0])), でたらめの95点=int(np.quantile(Z[:, 0], .95)), その後のtの真ん中=r4(np.median(s2[pick])) if pick.any() else "", 両方で2以上=hit, 両方のでたらめの95点=int(np.quantile(Z[:, 1], .95)), 線3="".join("○" if q else "×" for q in l3))
    print("総当たり", R)
    pd.DataFrame([dict(本筋の日数=len(v), 本筋の一回R=r4(v.mean(), 3), 本筋のt=r4(t1), 線1="○" if l1 else "×", 本筋の安定度=r4(a[0]), **R)]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    rows = []
    for k in EV:
        for ex in ("引け", "1日", "3日"):
            for th in (0.0, .3):
                q = ("引け", "1日", "3日").index(ex)
                z, ok = pool_day(pnl(X, HR[k], I[k], 1, q, th, 0.0))
                u, _ = pool_day(pnl(X, HR[k], I[k], -1, q, th))
                c, _ = pool_day(pnl(X, HR[k], I[k], 1, q, th))
                rows.append(dict(発表=k, 出方=ex, 大きさ="全部" if th == 0 else "大きい時だけ", 日数=int(ok.sum()), ついていく_費用の前R=r4(z[ok].mean(), 3), t=r4(tval(z[ok])), ついていく_費用の後R=r4(c[ok].mean(), 3), 逆らう_費用の後R=r4(u[ok].mean(), 3), 逆らうt=r4(tval(u[ok]))))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "events.csv"), index=False)
    print(D.to_string(index=False))
    o = np.argsort(-s1.ravel())[:15]
    row = lambda i: dict(市場=MK[i % 13], 発表=FORMS[i // 13][0], 向き="ついていく" if FORMS[i // 13][1] > 0 else "逆らう", 出方=FORMS[i // 13][2], 大きさ="全部" if FORMS[i // 13][3] == 0 else "大きい時だけ", 回数=int(n.ravel()[i]), 一回R=r4(mean.ravel()[i], 3), 前半のt=r4(s1.ravel()[i]), 後半のt=r4(s2.ravel()[i]))      # noqa: E731
    T = pd.DataFrame([row(i) for i in o])
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print("前半でいちばん良かった15通り\n", T.to_string(index=False))
    B = pd.DataFrame([row(i) for i in np.argsort(-np.minimum(s1, s2).ravel())[:10]])
    B.to_csv(os.path.join(OUT, "both.csv"), index=False)
    print("後から見て、両方が良かった10通り（候補にはしない）\n", B.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
