#!/usr/bin/env python3
"""毎日2銘柄だけ入れ替えて、8営業日ずつ持つ「学ぶ式の株」（点数 S）。細かい約定条件に頼らない柱になるか（第182部、2026-12-25）。計画書 research/two_a_day.md。

使い方（<置き場> は pq_lab.py と同じ。途中の大きなファイルは、その中の wk/ に書く）
  python3 -I -W ignore project/tools/pz_lab.py data   <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pz_lab.py learn  <kn の npz> <sv の npz> <kw の npz> <置き場> <年,年,…>
  python3 -I -W ignore project/tools/pz_lab.py choose <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pz_lab.py run    <kn の npz> <sv の npz> <kw の npz> <置き場>
    choose：2016〜18年だけで割り方を選ぶ、run：2019年からを1回だけ開けて、線と比べる
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
ML = ARG[3]
DD, WK, OUT = os.path.join(ML, "day"), os.path.join(ML, "wk"), os.path.join(HERE, "..", "research", "two_a_day")
N1, HOLD8, CAP = 2, 8, 16_875                                            # 1日の銘柄数、持つ営業日、1株の上限
D0 = np.datetime64


def lab():
    global S, D, P, M, W, K, Q, F, R, stab, s3, HOLD, X, N, T, day, OPEN
    sys.argv = ["x", "run", *ARG[:4]]
    import ps_lab as S_
    S = S_
    D, P, M, W, K, Q, F, R, stab, s3, HOLD = S.D, S.P, S.M, S.W, S.K, S.Q, S.F, S.R, S.stab, S.s3, S.HOLD


def ready(last=None):
    global X, N, T, day, OPEN
    M.ready(last)
    N, X, OPEN, T = np.nan_to_num(M.N), np.nan_to_num(M.X), np.isfinite(M.X), len(M.DAY)
    day = M.DAY.astype("datetime64[D]")
    held()


def data():
    """day/tab.npz（i の引けまでの36の数字）に、配当と季節の12の数字と、5日持った成績（寄り→5営業日後の寄り）を付ける"""
    lab(); ready()                                                       # noqa: E702
    os.makedirs(WK, exist_ok=True)
    z, a = np.load(os.path.join(DD, "tab.npz")), np.load(ARG[0])
    i, s, j, g = (z[k] for k in "isjg")
    J = N.shape[1]
    C0, DV = np.where(a["C"] > 0, a["C"], np.nan).astype(float), a["D"].astype(float)
    DV[1:][DV[1:] > .1 * np.nan_to_num(C0[:-1])] = 0                     # 前の終値の10%を超える配当は誤り
    dy = np.nan_to_num(DV / np.vstack([np.full(J, np.nan), C0[:-1]]))
    lN, lX = np.log1p(np.clip(N, -.9, 5)), np.log1p(np.clip(X, -.9, 5))
    sm = lambda v: np.vstack([np.zeros((1, J)), np.cumsum(v, 0, dtype=float)])      # noqa: E731
    cx, cn = sm(lX), sm(lN)
    e, r5 = s + 5, np.full(len(s), np.nan, np.float32)
    q = np.flatnonzero((e < T) & OPEN[s, j])
    r5[q] = np.expm1(cx[e[q], j[q]] - cx[s[q], j[q]] + cn[e[q] + 1, j[q]] - cn[s[q] + 1, j[q]])
    old = lambda y: np.clip(np.searchsorted(day, day - np.timedelta64(364 * y, "D")), 0, T - 1)      # noqa: E731
    at, ix, cd, FE = (lambda v, k: v[np.clip(k, 0, T)]), np.arange(T), sm(dy), {}      # noqa: E731
    for nm, u, v in (("この先5日に去年の配当", 1, 6), ("6〜20日先", 6, 21), ("21〜45日先", 21, 46), ("46〜80日先", 46, 81)):
        FE[nm] = at(cd, old(1) + v) - at(cd, old(1) + u)
    FE["直前240日の配当"], FE["直前10日の配当落ち"] = cd[1:] - at(cd, ix - 239), cd[1:] - at(cd, ix - 9)
    lr = np.where(np.isfinite(M.X) & np.isfinite(M.N), lN + lX, np.nan)
    ce = sm(np.nan_to_num(lr - np.nanmean(np.where(np.nan_to_num(K.V) > 2e7, lr, np.nan), 1)[:, None]))
    for h in (5, 20):                                                    # 1〜4年前の同じ時期の、次の h 日の上がり（市場を抜いたもの）の平均
        v, n = np.zeros((T, J)), np.zeros((T, 1))
        for y in (1, 2, 3, 4):
            ok = (day - np.timedelta64(364 * y, "D") >= day[0])[:, None]
            v, n = v + np.where(ok, at(ce, old(y) + 1 + h) - at(ce, old(y) + 1), 0), n + ok
        FE[f"同じ時期の次の{h}日"] = v / np.maximum(n, 1)
    FE["5日前から60日前の上がり"], FE["20日前から240日前の上がり"] = at(ce, ix - 4) - at(ce, ix - 59), at(ce, ix - 19) - at(ce, ix - 239)
    L = pd.DataFrame(lr)
    FE["240日のゆがみ"], FE["20日の最大の上げ"] = L.rolling(240, min_periods=160).skew().to_numpy(), L.rolling(20, min_periods=14).max().to_numpy()
    E = np.zeros((len(i), len(FE)), np.float32)
    cut = np.r_[0, np.flatnonzero((np.diff(i) != 0) | (np.diff((g == 1).astype(int)) != 0)) + 1, len(i)]      # 1〜2000位と2001〜3000位は別に順位へ
    for q, v in enumerate(FE.values()):
        col = v[i, j].astype(np.float32)
        for x, y in zip(cut[:-1], cut[1:]):
            E[x:y, q] = M.z(col[x:y])
    np.save(os.path.join(WK, "E.npy"), E)
    open(os.path.join(WK, "names.txt"), "w").write("\n".join(FE))
    sd = L.rolling(60, min_periods=40).std().to_numpy(np.float32)
    np.savez(os.path.join(WK, "tab.npz"), i=i, s=s, j=j, g=g, r5=r5, sd=sd[i, j], yen=W.YEN[i, j].astype(np.float32), tick=W.TICK[i, j].astype(np.float32), day=day.astype(int))
    print("行", len(i), "足した数字", len(FE))


def target(i, g, r, sd):
    """同じ日の中で、荒さで割って平均を引いた成績（−4〜4）"""
    y, cut = np.full(len(r), np.nan, np.float32), np.r_[0, np.flatnonzero((np.diff(i) != 0) | (np.diff((g == 1).astype(int)) != 0)) + 1, len(i)]
    for a, b in zip(cut[:-1], cut[1:]):
        x, q = r[a:b], np.where(sd[a:b] > 0, sd[a:b], np.nan)
        md = np.nanmedian(q) if np.isfinite(q).any() else 1
        q, k = np.where(np.isfinite(q), np.maximum(q, .7 * md), md), np.isfinite(x)
        if k.sum() < 100:
            continue
        v = (x[k] - (x[k] / q[k]).sum() / (1 / q[k]).sum()) / q[k]
        v = np.clip(v / v.std(), -4, 4)
        y[a:b][k] = v - v.mean()
    return y


def learn():
    """年ごとに、前の年までに終わった成績だけで、木の集まりを学ぶ"""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    z = np.load(os.path.join(WK, "tab.npz"))
    i, s, g = z["i"], z["s"], z["g"]
    y, yr = target(i, g, z["r5"], z["sd"]), z["day"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    U, E = (np.load(p, mmap_mode="r") for p in (os.path.join(DD, "tab_X.npy"), os.path.join(WK, "E.npy")))
    end = np.minimum(s + 6, len(yr) - 1)
    for Y in map(int, ARG[4].split(",")):
        k, e = np.flatnonzero((yr[end] < Y) & (g != 1) & np.isfinite(y)), np.flatnonzero(yr[s] == Y)
        A = np.empty((len(k), U.shape[1] + E.shape[1]), np.float32)
        A[:, :U.shape[1]], A[:, U.shape[1]:] = U[k], E[k]
        m = HistGradientBoostingRegressor(max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50., random_state=0, early_stopping=False).fit(A, y[k])
        del A
        np.savez(os.path.join(WK, f"score5_{Y}.npz"), e=e, tree=m.predict(np.hstack([np.asarray(U[e]), np.asarray(E[e])])))
        joblib.dump(m, os.path.join(WK, f"model_{Y}.joblib"))
        print(Y, "学んだ行", len(k), flush=True)


def table(years, keys=(0,)):
    """売買する日ごとの、範囲の銘柄（点数の高い順）・株価・1ティック"""
    z, q = np.load(os.path.join(WK, "tab.npz")), [np.load(os.path.join(WK, f"score5_{Y}.npz")) for Y in years]
    e, t = (np.concatenate([v[k] for v in q]) for k in ("e", "tree"))
    s, j, g, yen, tick = (z[k][e] for k in ("s", "j", "g", "yen", "tick"))
    B, st = {}, np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    for a, b in zip(st, np.r_[st[1:], len(s)]):
        k = a + np.flatnonzero(np.isin(g[a:b], keys) & (yen[a:b] <= CAP) & OPEN[s[a], j[a:b]])
        if len(k) >= 50:
            k = k[np.argsort(-t[k], kind="stable")]
            B[int(s[a])] = (j[k], yen[k].astype(float), tick[k].astype(float))
    return B


def held():
    """持っている間の夜の成績（ストップ高で引けた後の夜も入れる）と、ストップ高で引けた日。値段の誤りとみなす決まりは kw_lab.py と同じ"""
    global HN, UP
    a, z = np.load(ARG[0]), np.load(ARG[2])
    n = T
    O, C, V = (a[k][:n].astype(float) for k in "OCD")
    none = ~(K.V > 0)
    O[~(O > 0) | z["err"][:n] | none], C[~(C > 0) | none] = np.nan, np.nan
    V[1:][V[1:] > .1 * np.nan_to_num(C[:-1])] = 0
    J, UP = C.shape[1], z["up"][:n]
    HN, last, cum, cols = np.zeros((n, J)), np.full(J, -1), np.zeros(J), np.arange(J)
    for m in range(1, n):
        i = np.isfinite(C[m - 1])
        last[i], cum[i] = m - 1, 0.0
        cum += V[m]
        g = (last >= 0) & (m - last <= 10) & np.isfinite(O[m])
        c, u = cols[g], last[g]
        v = (O[m, c] + cum[c]) / C[u, c] - 1
        v[((u < m - 1) & (v > K.LIMIT)) | (v > .5)] = 0
        HN[m, c] = v
        last[g] = np.where(np.isfinite(C[m, c]), last[g], -1)


def leg(B, put, n=N1, hold=HOLD8, end=None, rng=None, avg=False, late=False, book=None):
    """毎日 n 銘柄を引けで買い、hold 営業日後の寄りで売る。日ごとの円（費用の前）と、1ティックの円（買いと売りの合計）
    株数は前の日の終値で決める。ストップ高で引けた銘柄は買えず、その枠は空ける。売る朝に寄らなければ、次に寄る朝に売る
    late：引けでなく次の朝の寄りで買う、rng：くじで選ぶ、avg：範囲の全部を同じ円ずつ買ったとみなす"""
    r, c, own, one = np.zeros(T), np.zeros(T), [], put / hold / n
    ds = [d for d in sorted(B) if end is None or d < end]
    for q, d in enumerate(ds):
        j, yen, tk = B[d]
        e = min(ds[q + hold] if q + hold < len(ds) else T, end or T)
        own = [h for h in own if h[0] >= d]                              # けさ売った銘柄も、その日は買い直さない
        if avg:
            j, tk = j[~UP[d, j]], tk[~UP[d, j]]
            y = np.full(len(j), put / hold / len(j))
        else:
            k = np.flatnonzero((yen <= one) & ~np.isin(j, [x for h in own for x in h[1]]))
            k = rng.permutation(k)[:n] if rng is not None else k[:n]
            k = k[~UP[d, j[k]]]
            j, tk, y = j[k], tk[k], np.floor(one / yen[k]) * W.YEN[d, j[k]]
        v, on = np.ones(len(j)), np.ones(len(j), bool)
        if late and d + 1 < T:
            y = y * (1 + HN[d + 1, j])
        c[d] += (y * tk).sum()
        ex = np.full(len(j), T)
        for u in range(d + 1, T):
            if not on.any() or (end and u >= end):
                break
            g = np.where(on, HN[u, j], 0) * (0 if late and u == d + 1 else 1)
            r[u] += (y * v * g).sum()
            v = v * (1 + g)
            if u >= e:                                                   # 売る朝。寄らない銘柄は、寄る朝まで持つ
                s = on & (OPEN[u, j] | (u >= e + 10))
                c[u] += (y * v * tk)[s].sum()
                ex[s], on = u, on & ~s
            g = np.where(on, X[u, j], 0)
            r[u] += (y * v * g).sum()
            v = v * (1 + g)
        if not avg:
            own.append((int(ex.max(initial=e)) if len(j) else e, j.tolist()))
        if book is not None:
            book += [(d, x, a_, b_, w - 1, t_) for x, a_, b_, w, t_ in zip(ex, j, y, v, tk)]
    return r, c


FAMILY = {"形 T（夜も昼も使わない）": (None, 0), "形 D5T": (5, 0), "形 DT": (10, 0), "形 J5T": (5, 1.25), "形 JT": (10, 1.25)}


def grid():
    for nm, (n, d) in FAMILY.items():
        a0 = S.NIGHT[n] if n else 0
        left = 4 - a0 - d
        for a in ((1., 1.5, 2., 2.5) if not n else (.5, 1., 1.5) if not d else (.25, .5, .75, 1.)):
            if a > left:
                continue
            for c in ((0., .5, 1.) if not n else (None,)):               # 形 T だけは、高配当株の口も選ぶ。ほかは残りを3等分
                b = (left - a - c) / 2 if c is not None else (left - a) / 3
                yield nm, n, a0, d, a, b if c is None else c, b


def choose():
    """2016年1月〜2018年12月だけで、学ぶ株の厚さを選ぶ（往復4ティック・夜と昼は1ティック不利の時に、いちばん安定度が高い割り方）"""
    lab()
    os.makedirs(OUT, exist_ok=True)
    D.load(range(2014, 2019))
    ready("2019-01-01")
    B, H, rows, m, h, V = table(range(2014, 2019)), np.load(ARG[1]), [], slice(84, 120), slice(72, 108), {}
    end = int(np.searchsorted(day, D0("2019-01-01")))
    E = {n: S.early(n, S.NIGHT[n] * R.PUT) for n in (5, 10)}
    G = {n: [Q.month(v) for v in D.play(0, n, R.PUT)[:2]] for n in (5, 10)}
    for nm, n, a0, d, a, c, b in grid():
        if a not in V:
            r, k = leg(B, a * R.PUT, end=end)
            V[a] = Q.month(r), Q.month(k)
        w = {}
        for bad in (0, 1):
            y = V[a][0] - (1 + bad) * V[a][1] + (S.yields(c, 4.0 if bad else 2.0) if c else 0)
            if n:
                y = y + E[n][0] - bad * E[n][1] + d * (G[n][0] - bad * G[n][1])
            w[bad] = np.median([stab(H["b"][i][h] + H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m]) for i in range(24)])
        rows.append(dict(形=nm, 学ぶ株の口=a, 高配当株の口=c, 金と暗号資産の口=b, ふつう=w[0], 約定が不利=w[1]))
    X_ = pd.DataFrame(rows)
    X_.round(4).to_csv(os.path.join(OUT, "choose.csv"), index=False)
    print(X_.round(3).to_string(index=False))
    pick = {nm: X_[X_.形 == nm].sort_values("約定が不利").iloc[-1][["学ぶ株の口", "高配当株の口", "金と暗号資産の口"]].astype(float).tolist() for nm in FAMILY}
    json.dump(pick, open(os.path.join(OUT, "pick.json"), "w"), ensure_ascii=False)
    print("選んだ割り方", pick)
    r, k = leg(B, R.PUT, end=end)
    v, u = Q.month(r - k)[60:120], Q.month(r - 2 * k)[60:120]
    print("学ぶ株1口、2014〜18年：安定度", round(stab(v), 2), "往復4ティック", round(stab(u), 2), "1年", round(v.mean() * 12))


def tval(v):
    v = v[np.isfinite(v)]
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def cases(B, put):
    """学ぶ株の月の円（費用の後）：ふつう・約定が不利・次の朝の寄りで買う・往復0.44%の費用・効かなくなった時"""
    r, c = leg(B, put)
    l, lc = leg(B, put, late=True)
    m, k, lm, lk = (Q.month(v) for v in (r, c, l, lc))
    n = Q.month(turn(B, put))
    v = dict(ふつう=m - k, 約定が不利=m - 2 * k, 次の朝に買う=lm - lk, 往復四十四銭=m - .0044 * n)
    v["効かなくなった"] = v["ふつう"] - v["ふつう"][120:215].mean()
    return v


def turn(B, put):
    """日ごとの、買った円の合計"""
    old = {d: (j, yen, np.ones(len(j))) for d, (j, yen, tk) in B.items()}
    _, c = leg(old, put)
    return c / 2                                                         # 買いと売りで1回ずつ数えているので、半分にする


def run():
    """2019年1月〜2026年11月を1回だけ開ける"""
    lab(); ready()                                                       # noqa: E702
    B, H, dr = table(range(2014, 2027)), np.load(ARG[1]), F.draws()
    pick, tile = json.load(open(os.path.join(OUT, "pick.json"))), (lambda v: np.tile(v, (HOLD, 1)))
    book = []
    r, c = leg(B, R.PUT, book=book)
    old, on = slice(60, 120), slice(120, 215)
    m, k = Q.month(r), Q.month(c)
    v, w = m - k, m - 2 * k
    cut = float(np.clip(v[old].mean() / v[on].mean(), 0, .75)) if v[on].mean() > 0 else .75
    bad = float(np.clip(w[old].mean() / w[on].mean(), 0, .75)) if w[on].mean() > 0 else .75
    one = dict(二〇一九年から=stab(v[on]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 往復四ティック=stab(w[on]), 二〇一四から一八年=stab(v[old]), 一年の円=v[on].mean() * 12, 一番悪い月=v[on].min(), 負けた月=int((v[on] < 0).sum()), 割り引き=cut, 割り引き_約定が不利=bad)
    rng = np.random.default_rng(182)
    G = []
    for _ in range(100):
        a, b = leg({d: q for d, q in B.items() if day[d] >= D0("2018-12-15")}, R.PUT, rng=rng)
        G.append(stab((Q.month(a) - Q.month(b))[on]))
    one["くじの上位5%"], one["くじの真ん中"] = np.quantile(G, .95), np.median(G)
    b = pd.DataFrame(book, columns=["買う日", "売る日", "銘柄", "円", "成績", "ティック"])
    b = b[(b.売る日 < T)]
    ab = {d: 0 for d in B}
    cs = np.log1p(np.clip(X, -.9, 5)), np.log1p(np.clip(HN, -.9, 5))
    sx, sn = (np.vstack([np.zeros((1, X.shape[1])), np.cumsum(q, 0, dtype=float)]) for q in cs)
    for d in ab:                                                         # 範囲の全部を、同じ日から同じだけ持った時の平均
        j, e = B[d][0], min(d + HOLD8, T - 1)
        ab[d] = np.nanmean(np.expm1(sx[e, j] - sx[d + 1, j] + sn[e + 1, j] - sn[d + 1, j]))
    b["差"] = b.成績 - b.買う日.map(ab)
    b["年"] = day[b.買う日].astype("datetime64[Y]").astype(int) + 1970
    f = b.groupby("買う日").差.mean()
    n19 = f[day[f.index] >= D0("2019-01-01")].to_numpy()
    nw = n19 - n19.mean()                                                # 8日ずつ重なるので、ずれの相関を入れた t
    s2 = (nw ** 2).mean() + 2 * sum((1 - h / 10) * (nw[h:] * nw[:-h]).mean() for h in range(1, 10))
    one["範囲との差"], one["差のt"] = 100 * n19.mean(), n19.mean() / (s2 / len(n19)) ** .5
    g = b[b.年 >= 2019].成績
    one["一回の平均"], one["一回の真ん中"], one["勝ち"] = 100 * g.mean(), 100 * g.median(), 100 * (g > 0).mean()
    Y = b.groupby("年").agg(回=("成績", "size"), 平均=("成績", lambda q: 100 * q.mean()), 差=("差", lambda q: 100 * q.mean()), 勝ち=("成績", lambda q: 100 * (q > 0).mean()))
    Y["円"] = [v[12 * (y - 2009):min(12 * (y - 2008), 215)].sum() for y in Y.index]
    Y.round(2).to_csv(os.path.join(OUT, "years.csv"))
    pd.Series(one).round(4).to_csv(os.path.join(OUT, "alone.csv"), header=["数字"])
    print(Y.round(2).to_string(), "\n", pd.Series(one).round(3).to_string())
    b.assign(買う日=day[b.買う日], 売る日=day[b.売る日], 銘柄=K.CODE[b.銘柄]).query("年 >= 2019").round(4).to_csv(os.path.join(OUT, "trades.csv.gz"), index=False)
    rows, KEY = [], dict(ふつう=(cut, 2.), 約定が不利=(bad, 4.), 次の朝に買う=(cut, 2.), 往復四十四銭=(cut, 4.), 効かなくなった=(1., 2.))
    for nm, (n, d) in FAMILY.items():
        a, h_, g_ = pick[nm]
        L = cases(B, a * R.PUT)
        a0 = S.NIGHT[n] if n else 0
        if n:
            n0, nt = D.CC_.nights(["L 半分ずつ"], n, a0 * R.PUT)["L 半分ずつ"]
            z = np.load(os.path.join(DD, f"month_{n}.npz"))
            x, xc = (z[q] * d / S.NIGHT[n] for q in ("yen", "tick"))
        for cs_, (q0, tm) in KEY.items():
            low = cs_ == "約定が不利"
            parts = [(tile(L[cs_]), q0)] + ([(tile(S.yields(h_, tm)), .75)] if h_ else []) + ([(tile(n0 - low * nt), .597 if low else .748)] if n else []) + ([(tile(x - low * xc), .75)] if d else [])
            rows.append(dict(形=nm, 場合=cs_, 夜の口=a0, 昼の口=d, 学ぶ株の口=a, 高配当株の口=h_, 金と暗号資産の口=g_, **Q.total(H, dict(s=0, g=.75 * g_, t=.75 * g_), parts, dr)))
    A = pd.DataFrame(rows)
    A.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(A.drop(columns=["二一から二三年", "二四から二六年", "夜の口", "昼の口"]).round(2).to_string(index=False))
    q = A.set_index(["形", "場合"])
    o, w_, l, s_ = (q.loc[("形 T（夜も昼も使わない）", x)] for x in ("ふつう", "約定が不利", "次の朝に買う", "効かなくなった"))
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    Z = [("1. 形 T が2.14以上・窓3.14以上・2019年から3.21以上", o["割り引き十二月"] >= 2.14 and r2(o["一位の窓"]) >= 3.14 and r2(o["二〇一九年から"]) >= 3.21, s3(o)),
         ("2. 学ぶ株だけで：2019年から1.0以上・2つの時期0.5以上・往復4ティック0.5以上・くじの上位5%より上", one["二〇一九年から"] >= 1 and min(one["二一から二三年"], one["二四から二六年"]) >= .5 and one["往復四ティック"] >= .5 and one["二〇一九年から"] > one["くじの上位5%"], "・".join(f"{one[x]:.2f}" for x in ("二〇一九年から", "二一から二三年", "二四から二六年", "往復四ティック", "くじの上位5%"))),
         ("3. 範囲の平均との差の t が2以上", one["差のt"] >= 2, f"{one['差のt']:.2f}"),
         ("4. 約定が不利でも1.79以上", w_["割り引き十二月"] >= 1.79, s3(w_)),
         ("5. 次の朝の寄りで買っても1.79以上", l["割り引き十二月"] >= 1.79, s3(l)),
         ("6. 効かなくなっても、真ん中がプラス・マイナスの年20%以下", s_["割り引き一年"] > 0 and s_["マイナスの見込み"] <= 20, f"{s_['割り引き一年']:,.0f}円・{s_['マイナスの見込み']:.1f}%"),
         ("7. 悪い5%が＋2.0万円以上・マイナスの年2.7%以下", o["悪い5パーセント"] >= 20_000 and o["マイナスの見込み"] <= 2.7, f"{o['悪い5パーセント']:,.0f}円・{o['マイナスの見込み']:.2f}%")]
    for nm, need in {"形 D5T": (3.12, 3.85, 4.41), "形 DT": (3.23, 4.22, 4.55), "形 J5T": (3.48, 4.42, 4.81), "形 JT": (3.47, 4.84, 4.80)}.items():
        g = q.loc[(nm, "ふつう")]
        Z.append((f"8. {nm} が{need[0]}以上・窓{need[1]}以上・2019年から{need[2]}以上", g["割り引き十二月"] >= need[0] and r2(g["一位の窓"]) >= need[1] and r2(g["二〇一九年から"]) >= need[2], s3(g)))
    pd.DataFrame(Z, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in Z:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(data=data, learn=learn, choose=choose, run=run)[CMD]()
