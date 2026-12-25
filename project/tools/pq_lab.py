#!/usr/bin/env python3
"""昼だけ（寄り → 引け）の日本株を、学ばせた点数 H で選ぶ（第177部、2026-12-25）。計画書 research/day_learn.md。

使い方（<置き場> は pb_lab.py と同じ場所。途中の大きなファイルは、その中の day/ に書く）
  python3 -I -W ignore project/tools/pq_lab.py data  <kn の npz> <sv の npz> <kw の npz> <置き場> <銘柄ごとの日足の場所>
  python3 -I -W ignore project/tools/pq_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <年,年,…>
  python3 -I -W ignore project/tools/pq_lab.py look  <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pq_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場>
    look：2014〜18年だけの成績（決まりを作るのに使った年）、run：2019年からを1回だけ開けて、線と比べる
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pc_lab as CC_                                                     # noqa: E402
P, M, W, K, Q, F, R, A, HOLD, stab, r4, s3 = CC_.P, CC_.M, CC_.W, CC_.K, CC_.Q, CC_.F, CC_.R, CC_.A, CC_.HOLD, CC_.stab, CC_.r4, CC_.s3
ML = ARG[3]
DIR, OUT, ONE = os.path.join(ML, "day"), os.path.join(HERE, "..", "research", "day_learn"), 16_875
GROUP = {"（本番）501〜2000位": 0, "A 2001〜3000位": 1, "B 1〜500位": 2, "C 1ティック0.1〜0.2%": 3}
f32 = lambda q: q.to_numpy(np.float32)                                   # noqa: E731
roll = lambda Z, n, m=None: pd.DataFrame(Z).rolling(n, min_periods=m or int(n * .7))      # noqa: E731


def bars():
    """始値・高値・安値・終値（分割を直した値段。売買ゼロの日は欠け）"""
    f = os.path.join(ML, "hl.npz")
    if not os.path.exists(f):
        V = {k: np.full(M.N.shape, np.nan, np.float32) for k in "OHLC"}
        dn = M.DAY.astype(int)
        for c, code in enumerate(K.CODE):
            z = np.load(os.path.join(ARG[4], f"{code}.npz"))
            q = np.searchsorted(dn, z["t"]) if z["t"].max() < 1e6 else np.searchsorted(dn, (z["t"] + 32400) // 86400)
            k = (q < len(dn)) & (z["v"][4] > 0)
            for r, n in enumerate("OHLC"):
                V[n][q[k], c] = z["v"][r, k]
        np.savez(f, **V)
    z = np.load(f)
    return [z[k] for k in "OHLC"]


def feats():
    """36の数字。i の行は、i の引けまでに分かるものだけ。次の営業日の昼を当てるのに使う"""
    N, X, V = M.N.astype(np.float32), M.X.astype(np.float32), np.nan_to_num(K.V).astype(np.float32)
    O, H, L, C = bars()
    CC, v60 = ((1 + N) * (1 + X) - 1).astype(np.float32), f32(roll(V, 60, 30).mean())
    big = np.vstack([np.zeros((1, N.shape[1]), bool), v60[:-1] > 2e7])
    mC = np.nanmean(np.where(big, np.clip(CC, -.2, .2), np.nan), 1).astype(np.float32)
    s = pd.Series(mC).rolling(120, min_periods=80)
    a = f32(pd.DataFrame(np.where(np.isfinite(CC), CC * mC[:, None], np.nan)).rolling(120, min_periods=80).mean())
    bC = np.clip((a - f32(roll(CC, 120, 80).mean()) * s.mean().to_numpy()[:, None]) / s.var().to_numpy()[:, None], -1, 4).astype(np.float32)
    res, clv, rr = CC - bC * mC[:, None], ((C - L) / np.where(H > L, H - L, np.nan)).astype(np.float32), (H - L) / C
    wd = (M.DAY.astype(int) + 3) % 7
    same, nxt = np.full(N.shape, np.nan, np.float32), np.r_[wd[1:], (wd[-1] + 1) % 5]
    for w in range(5):                                                   # 次の日と同じ曜日の、昼の平均（直前12回）
        r, d = np.flatnonzero(wd == w), np.flatnonzero(nxt == w)
        m, q = f32(pd.DataFrame(X[r]).rolling(12, min_periods=8).mean()), np.searchsorted(r, d, side="right") - 1
        same[d[q >= 0]] = m[q[q >= 0]]
    m = lambda Z, n: f32(roll(Z, n).mean())                              # noqa: E731
    sX, sN = f32(roll(X, 60).std()), f32(roll(N, 60).std())
    lag = lambda Z, n: np.vstack([np.full((n, Z.shape[1]), np.nan, np.float32), Z[:-n]])      # noqa: E731
    FE = {"きょうの昼": X, "今朝の窓": N, "昼5日": m(X, 5), "夜5日": m(N, 5), "昼20日": m(X, 20), "夜20日": m(N, 20), "昼60日": m(X, 60), "夜60日": m(N, 60), "昼240日": m(X, 240), "夜240日": m(N, 240),
               "昼240日÷ばらつき": m(X, 240) / f32(roll(X, 240).std()), "上がり5日": m(CC, 5), "上がり20日": m(CC, 20), "上がり60日": m(CC, 60), "上がり240日": m(CC, 240), "市場を抜いた1日": res, "市場を抜いた5日": m(res, 5), "市場を抜いた20日": m(res, 20),
               "昼の荒さ": sX, "夜の荒さ": sN, "きょうの売買÷60日": np.log(np.maximum(V, 1) / np.maximum(v60, 1)), "売買5日÷60日": np.log(m(V, 5) / np.maximum(v60, 1)), "売買代金": np.log(np.maximum(v60, 1)), "株価": np.log(np.where(W.YEN > 0, W.YEN, np.nan)),
               "終値の位置": clv, "終値の位置5日": f32(roll(clv, 5, 3).mean()), "上ひげ20日": m((H - np.maximum(O, C)) / C, 20), "下ひげ20日": m((np.minimum(O, C) - L) / C, 20), "値幅の広がり": rr / m(rr, 20), "市場への付き合い": bC, "同じ曜日の昼": same,
               "昼プラスの割合60日": m(np.where(np.isfinite(X), (X > 0) * 1., np.nan), 60), "1日前の昼": lag(X, 1), "2日前の昼": lag(X, 2)}
    lv = np.nancumsum(np.log1p(np.nan_to_num(CC)), 0)
    FE["240日の高値から"], FE["60日の安値から"] = (lv - f32(roll(lv, 240).max())).astype(np.float32), (lv - f32(roll(lv, 60).min())).astype(np.float32)
    return FE, sX, CC


def group(i):
    """i の引けの後に分かる数字だけで決める範囲。本番は、形 D の夜の株と同じ範囲"""
    J = K.pool(i + 1, 4500)
    t = W.TICK[i, J]
    J = J[(t > 0) & (t <= .01)][:3000]
    r, t, y = np.arange(len(J)), W.TICK[i, J], W.YEN[i, J]
    ok, thin = np.isfinite(CC0[i, J]) & (K.V[i, J] > 0), t <= .001 * (1 + 1e-6)
    g = np.full(len(J), -1, np.int8)
    g[(r >= 500) & (r < 2000) & thin & (y <= ONE)] = 0
    g[(r >= 2000) & thin & (y <= ONE)] = 1
    g[(r < 500) & thin & (y <= ONE)] = 2
    g[(r >= 500) & (r < 2000) & ~thin & (t <= .002 * (1 + 1e-6)) & (y <= ONE)] = 3
    g[(g < 0) & (r < 2000) & (t <= .002 * (1 + 1e-6))] = 9               # 学ぶ時だけに使う（1株1万6,875円より高い株）
    k = ok & (g >= 0)
    return J[k], g[k]


def rows(a):
    o = []
    hol = (np.nan_to_num(K.V[a[0]:a[1]]) > 0).sum(1) < 300
    for i in range(*a):
        s = M.NEXT[i]
        if s >= len(M.DAY) or hol[i - a[0]]:
            continue
        J, g = group(i)
        for part in (g != 1, g == 1):                                    # 1〜2000位は一緒に、2001〜3000位は別に、順位へ直す
            j = J[part]
            if len(j) < 100:
                continue
            x, q = M.X[s, j], SX[i, j]
            q = np.where(q > 0, q, np.nan)
            q = np.maximum(q, .7 * np.nanmedian(q))
            q = np.where(np.isfinite(q), q, np.nanmedian(q))
            k, y = np.isfinite(x), np.full(len(j), np.nan, np.float32)
            if k.sum() >= 50:
                v = np.clip((x[k] - (x[k] / q[k]).sum() / (1 / q[k]).sum()) / q[k], -4, 4)
                y[k] = v - v.mean()
            o.append((np.full(len(j), i, np.int32), np.full(len(j), s, np.int32), j.astype(np.int32), g[part], y, np.array([M.z(f[i, j]) for f in FE0.values()], np.float32).T))
    return [np.concatenate(v) for v in zip(*o)] if o else None


def data():
    global FE0, SX, CC0
    os.makedirs(DIR, exist_ok=True)
    M.ready()
    FE0, SX, CC0 = feats()
    with mp.get_context("fork").Pool(4) as p:
        Z = [z for z in p.imap(rows, M.parts(M.S0, len(M.DAY) - 1, 24)) if z]
    i, s, j, g, y, X = (np.concatenate(v) for v in zip(*Z))
    np.savez(os.path.join(DIR, "tab.npz"), i=i, s=s, j=j, g=g, y=y)
    np.save(os.path.join(DIR, "tab_X.npy"), X)
    open(os.path.join(DIR, "names.txt"), "w").write("\n".join(FE0))
    print("行", len(i), "日", len(np.unique(i)), "数字", X.shape[1], "本番の範囲 1日", int((g == 0).sum() / len(np.unique(i))))


def learn():
    """年ごとに、前の年までに終わった行だけで学ぶ（足し算の式と、木の集まり）"""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X = np.load(os.path.join(DIR, "tab.npz")), np.load(os.path.join(DIR, "tab_X.npy"), mmap_mode="r")
    i, s, g, y = (z[k] for k in "isgy")
    yr = M_year()
    for Y in map(int, ARG[4].split(",")):
        k = np.flatnonzero((yr[s] < Y) & (g != 1) & np.isfinite(y))
        T, v, B = np.asarray(X[k]), y[k], []
        st = np.r_[0, np.flatnonzero(np.diff(i[k])) + 1]
        for a, b in zip(st, np.r_[st[1:], len(k)]):
            if b - a >= 100:
                t = T[a:b].astype(float)
                B.append(np.linalg.solve(t.T @ t + 5 * np.eye(t.shape[1]), t.T @ v[a:b]))
        B = np.array(B)
        w, m = B.mean(0), HistGradientBoostingRegressor(**P.TREE).fit(T, v)
        e = np.flatnonzero(yr[s] == Y)
        U = np.asarray(X[e])
        np.savez(os.path.join(DIR, f"score_{Y}.npz"), e=e, lin=U @ w, tree=m.predict(U), w=w, t=w / B.std(0) * len(B) ** .5)
        joblib.dump(dict(w=w, tree=m), os.path.join(DIR, f"model_{Y}.joblib"))
        print(Y, "学んだ行", len(k), flush=True)


def M_year():
    return np.load(ARG[0])["days"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970


def load(years):
    """years の点数と、その日の値段"""
    global T
    M.ready("2019-01-01" if max(years) < 2019 else None)
    z, a = np.load(os.path.join(DIR, "tab.npz")), np.load(ARG[0])
    S = [np.load(os.path.join(DIR, f"score_{Y}.npz")) for Y in years]
    e, lin, tree = (np.concatenate([q[k] for q in S]) for k in ("e", "lin", "tree"))
    i, s, j, g = (z[k][e] for k in "isjg")
    O, C = (np.where((a[k] > 0) & (K.V > 0), a[k], np.nan) for k in "OC")
    x, yen, up = M.X[s, j], W.YEN[i, j], O[s, j] / C[i, j]
    dn = (W.YEN[s, j] <= yen - W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(yen, nan=1), side="right")] + .6) & (np.abs(W.YEN[s, j] / yen / (C[s, j] / C[i, j]) - 1) < 1e-3)
    late = np.where(dn, np.nan_to_num(M.N[np.minimum(s + 1, len(M.DAY) - 1), j]), 0)      # ストップ安で引けたら売れない。次の朝の寄りで売る
    ok = np.isfinite(x) & np.isfinite(up)
    st = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    T = dict(i=i, s=s, j=j, g=g, lin=lin, tree=tree, x=np.where(ok, (1 + np.nan_to_num(x)) * (1 + late) - 1, 0), yen=yen, px=np.where(ok, yen * np.nan_to_num(up), 0), tick=W.TICK[i, j], ok=ok, st=st, en=np.r_[st[1:], len(i)], dn=dn)


def play(key, n, put, seed=None, col="both"):
    """日ごとの円・1ティックの円・選んだ銘柄の平均・範囲の平均・取引の一覧"""
    D = len(M.DAY)
    r, c, m, u, B = np.zeros(D), np.zeros(D), np.full(D, np.nan), np.full(D, np.nan), []
    rng = np.random.default_rng(seed)
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == key)
        if len(k) < 5 * n:
            continue
        s = T["s"][a]
        if seed is not None:
            o = k[rng.permutation(len(k))[:n]]
        else:
            v = P.pos(T["lin"][k]) + P.pos(T["tree"][k]) if col == "both" else T[col][k]
            o = k[np.argsort(-v, kind="stable")[:n]]
        q = np.minimum(np.floor(put / n / T["yen"][o]), 99)
        y = q * T["px"][o]
        r[s], c[s] = (y * T["x"][o]).sum(), (y * T["tick"][o]).sum()
        m[s], u[s] = T["x"][o].mean(), T["x"][k].mean()
        if seed is None:
            B.append(np.array([np.full(n, s), T["i"][o], T["j"][o], q, T["px"][o], T["x"][o], T["tick"][o]]).T)
    return r, c, m, u, (np.concatenate(B) if B else None)


def tv(v):
    v = v[np.isfinite(v)]
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def leg(years, lo, hi):
    rows = []
    for nm, key in GROUP.items():
        for n, put in ((10, 1.75 * R.PUT), (5, 1.5 * R.PUT)):
            r, c, m, u, _ = play(key, n, put)
            w = np.isin(M.DAY.astype("datetime64[Y]").astype(int) + 1970, list(years))
            v, k = Q.month(r)[lo:hi], Q.month(c)[lo:hi]
            y = [100 * np.nanmean(m[(M.DAY.astype("datetime64[Y]").astype(int) + 1970) == Y]) for Y in years]
            rows.append(dict(範囲=nm, 銘柄=n, 昼の平均=100 * np.nanmean(m[w]), 範囲の平均=100 * np.nanmean(u[w]), 差のt=tv((m - u)[w]), 安定度=stab(v), 一ティック不利=stab(v - k), 一年の円=v.mean() * 12, 一番悪い月=v.min(), 負けた月=int((v < 0).sum()), 年ごと="・".join(f"{q:.2f}" for q in y)))
    return pd.DataFrame(rows)


def look():
    os.makedirs(OUT, exist_ok=True)
    load(range(2014, 2019))
    X = leg(range(2014, 2019), 60, 120)
    X.round(3).to_csv(os.path.join(OUT, "look.csv"), index=False)
    print(X.round(2).to_string(index=False))
    for c in ("lin", "tree"):
        r, k, m, u, _ = play(0, 10, 1.75 * R.PUT, col=c)
        print("参考", c, "だけ：安定度", r4(stab(Q.month(r)[60:120])), "一ティック", r4(stab(Q.month(r - k)[60:120])))
    q = np.load(os.path.join(DIR, "score_2018.npz"))["t"]
    n = open(os.path.join(DIR, "names.txt")).read().split("\n")
    print("足し算の式の重みの t：", {a: round(float(b), 1) for a, b in sorted(zip(n, q), key=lambda v: -abs(v[1]))[:14]})


def run():
    os.makedirs(OUT, exist_ok=True)
    load(range(2014, 2019))
    old = {n: [Q.month(v)[60:120].mean() for v in play(0, n, p)[:2]] for n, p in ((10, 1.75 * R.PUT), (5, 1.5 * R.PUT))}
    load(range(2019, 2027))
    X = leg(range(2019, 2027), 120, 215)
    X.round(3).to_csv(os.path.join(OUT, "legs.csv"), index=False)
    print(X.round(2).to_string(index=False))
    H, dr = np.load(ARG[1]), F.draws()
    tile, tot, L = (lambda v: np.tile(v, (HOLD, 1))), [], []             # noqa: E731
    yr = M.DAY.astype("datetime64[Y]").astype(int) + 1970
    for nm, n, a, b in (("形 H10", 10, 1.75, .5), ("形 H5", 5, 1.5, 1.0)):
        r, c, m, u, B = play(0, n, a * R.PUT)
        d0, d1 = Q.month(r), Q.month(c)
        bk = pd.DataFrame(B, columns=["売買の日", "選んだ日", "銘柄", "株数", "寄りの値段", "昼の上がり", "1ティック"])
        bk["売買の日"], bk["選んだ日"], bk["銘柄"] = M.DAY[bk["売買の日"].astype(int)], M.DAY[bk["選んだ日"].astype(int)], K.CODE[bk["銘柄"].astype(int)]
        bk.to_csv(os.path.join(DIR, f"trades_{n}.csv"), index=False)
        np.savez(os.path.join(DIR, f"month_{n}.npz"), yen=d0, tick=d1, day=r)
        fk = np.array([stab(Q.month(play(0, n, a * R.PUT, seed=q)[0])[120:215]) for q in range(200)])
        n0, nt = CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
        y2, y4 = (Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=t)[0]) for t in (2.0, 4.0))
        on, ot = d0[120:215].mean(), d1[120:215].mean()
        cd, cw = np.clip(old[n][0] / on, 0, .75), np.clip((old[n][0] - old[n][1]) / max(on - ot, 1e-9), 0, .75)
        cor = np.corrcoef(d0[120:215], n0[120:215])[0, 1]
        k0, kt = n0[120:215].mean(), nt[120:215].mean()
        V = dict(ふつう=(n0, .748, d0, cd, y2, .75), 約定が不利=(n0 - nt, .597, d0 - d1, cw, y4, .75), 夜が効かない=(n0 - k0 - kt, 1., d0, cd, y2, .75), 昼が効かない=(n0, .748, d0 - on - ot, 1., y2, .75), 夜も昼も効かない=(n0 - k0 - kt, 1., d0 - on - ot, 1., y2, .75), 昼のもうけが半分=(n0, .748, d0 - .5 * on, cd, y2, .75))
        res = {}
        for k, (v, cv, w, cx, y, cy) in V.items():
            res[k] = Q.total(H, dict(s=0, g=0, t=0), [(tile(v), cv), (tile(w), cx), (tile(y), cy)], dr)
            tot.append(dict(形=nm, 場合=k, 昼の割り引き=cx, **res[k]))
        l, q, w, d, e = X[(X.範囲 == "（本番）501〜2000位") & (X.銘柄 == n)].iloc[0], res["ふつう"], res["約定が不利"], res["夜が効かない"], res["昼が効かない"]
        h1, h2 = stab(d0[144:180]), stab(d0[180:215])
        ys = [np.nanmean(m[yr == Y]) for Y in range(2019, 2027)]
        o = X[(X.範囲 != "（本番）501〜2000位") & (X.銘柄 == n)]
        want = (3.25, 4.22, 4.55) if n == 10 else (3.14, 3.85, 4.41)
        Z = [("1. 昼の株だけで：2019年から1.0以上・前半と後半0.5以上・1ティック不利で0.5以上・くじの95%点より上", l.安定度 >= 1 and min(h1, h2) >= .5 and l.一ティック不利 >= .5 and l.安定度 > np.quantile(fk, .95), f"{l.安定度:.2f}（前半{h1:.2f}・後半{h2:.2f}）、不利{l.一ティック不利:.2f}、くじの95%点{np.quantile(fk, .95):.2f}"),
             ("2. 範囲との差の t が3以上", l.差のt >= 3, f"{l.差のt:.2f}"),
             ("3. 8年のうち7年以上で、昼の平均がプラス", sum(v > 0 for v in ys) >= 7, "・".join(f"{100 * v:.2f}" for v in ys)),
             ("4. ほかの3つの範囲のうち2つ以上で、差の t が2以上", (o.差のt >= 2).sum() >= 2, "・".join(f"{v:.1f}" for v in o.差のt)),
             (f"5. 全体で {want[0]}以上・窓{want[1]}以上・2019年から{want[2]}以上", q["割り引き十二月"] >= want[0] and round(q["一位の窓"], 2) >= want[1] and round(q["二〇一九年から"], 2) >= want[2], s3(q)),
             ("6. どの約定も1ティック不利でも、全体で2.38以上", w["割り引き十二月"] >= 2.38, s3(w)),
             ("7. 夜か昼のどちらかが効かなくなっても、マイナスの年20%以下・真ん中プラス", max(d["マイナスの見込み"], e["マイナスの見込み"]) <= 20 and min(d["割り引き一年"], e["割り引き一年"]) > 0, f"夜が無い {d['割り引き一年']:,.0f}円・{d['マイナスの見込み']:.1f}%、昼が無い {e['割り引き一年']:,.0f}円・{e['マイナスの見込み']:.1f}%")]
        print(f"\n{nm}：国内FX 30万円、夜と昼の株 {a * R.PUT:,.0f}円ずつ（1銘柄{a * R.PUT / n:,.0f}円）、高配当株 {b * R.PUT:,.0f}円。昼の割り引き{cd:.3f}（不利{cw:.3f}）、夜との月の相関{cor:.2f}")
        for v in Z:
            print("○" if v[1] else "×", v[0], "：", v[2])
            L.append(dict(形=nm, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
        print("　割り引いた1年", f"{q['割り引き一年']:,.0f}円、悪い5% {q['悪い5パーセント']:,.0f}円、マイナス{q['マイナスの見込み']:.2f}%、一番深い月末 {q['一番深い月末']:,.0f}円、いちばん悪い日 {r[M.DAY >= np.datetime64('2019-01-01')].min():,.0f}円")
    pd.DataFrame(L).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    t = pd.DataFrame(tot)
    t.round(3).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(t.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


if __name__ == "__main__":
    dict(data=data, learn=learn, look=look, run=run)[CMD]()
