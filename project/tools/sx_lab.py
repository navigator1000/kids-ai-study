#!/usr/bin/env python3
"""朝の株：9時の寄り付きで買い、12時30分に売る（第246部、2026-12-26）。計画書 research/morning_leg.md。

使い方
  python3 -I -W ignore project/tools/sx_lab.py power <all.npz> <lim.npz> <h1first.npz> <点数を書き出す npz>    線1〜3
  python3 -I -W ignore project/tools/sx_lab.py whole <su_lab.py と同じ11個> <legs.npz> <power の npz>            線4〜6
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "morning_leg")
START, KEEP = np.datetime64("2024-04-01"), 40
os.makedirs(OUT, exist_ok=True)
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def ma(x, k, least=.6):
    """前の日までの k 日平均"""
    f = np.isfinite(x)
    s, c = np.cumsum(np.where(f, x, 0), 0, dtype=np.float64), np.cumsum(f, 0)
    s, c = s - np.vstack([np.zeros((k, x.shape[1])), s[:-k]]), c - np.vstack([np.zeros((k, x.shape[1]), int), c[:-k]])
    m = np.where(c >= least * k, s / np.maximum(c, 1), np.nan)
    return np.vstack([np.full((1, x.shape[1]), np.nan), m[:-1]]).astype(np.float32)


def table():
    """前の日の引けまでに分かる29の数字と、朝の値動き（寄り→12時30分。12時30分の値段がなければ引けまで）"""
    a, z, h = np.load(ARG[0]), np.load(ARG[1]), np.load(ARG[2])
    day = a["days"].astype("datetime64[D]")
    lo = int(np.searchsorted(day, np.datetime64("2023-01-01")))
    day = day[lo:]
    O, C, V = (a[k][lo:].astype(np.float32) for k in "OCV")
    n, tick, yen, err = h["n"][lo:].astype(np.float32), z["tick"][lo:].astype(np.float32), z["yen"][lo:].astype(np.float32), z["err"][lo:]
    h1c, c11 = h["c"][lo:].astype(np.float32), h["c11"][lo:].astype(np.float32)
    bad = ~(V > 0)
    O[~(O > 0) | err | bad], C[~(C > 0) | bad] = np.nan, np.nan
    clean = lambda x: np.where(np.abs(x / O - 1) <= .3, x, np.nan)      # noqa: E731
    n, h1c, c11 = clean(n), clean(h1c), clean(c11)
    am, pm, dy, am1, am2 = n / O - 1, C / n - 1, C / O - 1, h1c / O - 1, n / h1c - 1
    pc = np.vstack([np.full((1, C.shape[1]), np.nan, np.float32), C[:-1]])
    cc, ng = C / pc - 1, O / pc - 1
    ng[np.abs(ng) > .3] = np.nan
    lag = lambda x, k=1: np.vstack([np.full((k, x.shape[1]), np.nan, np.float32), x[:-k]])      # noqa: E731
    sd = lambda x, k: np.sqrt(np.maximum(ma(x ** 2, k) - ma(x, k) ** 2, 1e-12))      # noqa: E731
    turn, s60 = ma(np.nan_to_num(V), 60), sd(cc, 60)
    F = {f"朝{k}": ma(am, k) for k in (10, 20, 60, 120)}
    for k in (20, 60, 120):
        F[f"午後{k}"], F[f"夜{k}"] = ma(pm, k), ma(ng, k)
    F["朝の1時間60"], F["朝の残り60"], F["昼休み60"] = ma(am1, 60), ma(am2, 60), ma(n / c11 - 1, 60)
    F["朝÷ゆれ60"] = ma(am, 60) / sd(am, 60)
    F["朝がプラスの割合60"] = ma(np.where(np.isfinite(am), (am > 0).astype(np.float32), np.nan), 60)
    for k in (1, 2):
        F[f"{k}日前の朝"], F[f"{k}日前の午後"], F[f"{k}日前の夜"] = lag(am, k) / s60, lag(pm, k) / s60, lag(ng, k) / s60
    F["きのうの前日比"], F["5日"], F["20日"], F["60日"] = lag(cc) / s60, ma(cc, 5) / s60, ma(cc, 20) / s60, ma(cc, 60) / s60
    F["ゆれ"], F["売買代金"], F["売買代金の伸び"], F["呼び値"] = s60, turn, ma(np.nan_to_num(V), 5) / turn, lag(tick)
    gain = np.where(np.isfinite(am), am, dy)
    return lo, day, F, gain, np.isfinite(am), s60, turn, lag(tick), lag(yen)


def pools(turn, tk, yn, i):
    """その日の朝に使える範囲（前の日まで）：主＝501〜2000位・1ティック0.1%まで、ほか＝見ていない銘柄"""
    P = np.argsort(-np.nan_to_num(turn[i], nan=-1), kind="stable")[:3400]
    P = P[np.isfinite(yn[i, P]) & (tk[i, P] > 0) & (tk[i, P] <= .01)]
    r, small, cheap = np.arange(len(P)), tk[i, P] <= .001 * (1 + 1e-6), yn[i, P] <= 16_875
    mid = (r >= 500) & (r < 2000)
    return P[mid & small & cheap], P[cheap & ((small & ((r < 500) | ((r >= 2000) & (r < 3000)))) | (mid & ~small & (tk[i, P] <= .002 * (1 + 1e-6))))]


def power():
    from sklearn.ensemble import HistGradientBoostingRegressor as Tree   # noqa: E402
    lo, day, F, gain, has, s60, turn, tk, yn = table()
    nm, R = list(F), {}
    for w in ("主", "ほか"):
        X, y, g, p, raw, ok12 = [], [], [], [], [], []
        for i in range(1, len(day)):
            if day[i] < START:
                continue
            P = pools(turn, tk, yn, i)[w == "ほか"]
            A = np.column_stack([F[k][i, P] for k in nm])
            ok = np.isfinite(A).all(1)
            P, A = P[ok], A[ok]
            m = np.nan_to_num(gain[i, P])
            q = np.clip((m - m.mean()) / s60[i, P], -4, 4)
            X.append(((np.argsort(np.argsort(A, 0, kind="stable"), 0, kind="stable") + .5) / len(P) - .5).astype(np.float32))
            y.append(q - q.mean()); g.append(np.full(len(P), i)); p.append(P); raw.append(m); ok12.append(has[i, P])
        R[w] = [np.concatenate(x) for x in (X, y, g, p, raw, ok12)]
    year = lambda g: day[g].astype("datetime64[Y]").astype(int) + 1970   # noqa: E731
    X, y, g = R["主"][:3]
    fit = {}
    for lab, ys in (("2025で学ぶ", (2025,)), ("2024で学ぶ", (2024,)), ("両方で学ぶ", (2024, 2025))):
        k = np.isin(year(g), ys)
        w = np.linalg.solve(X[k].T @ X[k] + 2000 * np.eye(X.shape[1]), X[k].T @ y[k])
        fit[lab] = (w, Tree(max_depth=4, max_iter=120, learning_rate=.05, min_samples_leaf=1500, l2_regularization=50, random_state=0).fit(X[k], y[k]))
        print(lab, "行", int(k.sum()), "重み：", "、".join(f"{nm[j]} {w[j]:+.3f}" for j in np.argsort(-np.abs(w))[:8]), flush=True)
    use, rows, save = {2024: "2025で学ぶ", 2025: "2024で学ぶ", 2026: "両方で学ぶ"}, [], {}
    for w, (X, y, g, p, raw, ok12) in R.items():
        s, yr = np.zeros(len(y)), year(g)
        for Y, lab in use.items():
            k = yr == Y
            s_, t_ = X[k] @ fit[lab][0], fit[lab][1].predict(X[k])
            a = np.r_[0, np.flatnonzero(np.diff(g[k])) + 1, k.sum()]
            o = np.zeros(k.sum())
            for b, e in zip(a[:-1], a[1:]):
                rk = lambda v: (np.argsort(np.argsort(v, kind="stable"), kind="stable") + .5) / (e - b)      # noqa: E731
                o[b:e] = rk(s_[b:e]) + rk(t_[b:e])
            s[k] = o
        a = np.r_[0, np.flatnonzero(np.diff(g)) + 1, len(g)]
        D = []
        for b, e in zip(a[:-1], a[1:]):
            q = np.argsort(-s[b:e], kind="stable")
            r, i = raw[b:e], g[b]
            D.append((i, e - b, r.mean(), *(r[q[:k]].mean() for k in (5, 10, 20, 50)), r[q[-50:]].mean(), ok12[b:e][q[:10]].mean()))
            if w == "主":
                save[i + lo] = p[b:e][q[:KEEP]]
        D = pd.DataFrame(D, columns=["i", "銘柄", "範囲", "上位5", "上位10", "上位20", "上位50", "下位50", "12時30分の値段あり"])
        D["日"] = day[D.i]
        D.drop(columns="i").to_csv(os.path.join(OUT, f"daily_{'main' if w == '主' else 'other'}.csv"), index=False, float_format="%.6f")
        yy = D.日.dt.year
        for lab, k in (*((str(Y), yy == Y) for Y in (2024, 2025, 2026)), ("2024〜26年", yy > 0)):
            z = D[k]
            r = dict(範囲=w, 期間=lab, 日数=len(z), 銘柄=z.銘柄.mean(), 平均=100 * z.範囲.mean(), 値段あり=100 * z["12時30分の値段あり"].mean())
            for c in ("上位5", "上位10", "上位20", "上位50", "下位50"):
                r[c], r[c + "の差"], r[c + "の差t"], r[c + "のt"] = 100 * z[c].mean(), 100 * (z[c] - z.範囲).mean(), tv((z[c] - z.範囲).to_numpy()), tv(z[c].to_numpy())
            rows.append(r)
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "power.csv"), index=False)
    print(T.round(3).T.to_string())
    d = sorted(save)
    np.savez(ARG[3], day=np.array(d), pick=np.array([save[i] for i in d]))
    at = lambda w, p, c: float(T[(T.範囲 == w) & (T.期間 == p)][c].iloc[0])      # noqa: E731
    L = [("1. 2026年も選べる（上位50の差の t 1.65以上）", at("主", "2026", "上位50の差t") >= 1.65, f"{at('主', '2026', '上位50の差'):.3f}%・t {at('主', '2026', '上位50の差t'):.1f}"),
         ("2. 2026年の上位5と10が、範囲より良く、0.03%以上", all(at("主", "2026", c + "の差") > 0 and at("主", "2026", c) >= .03 for c in ("上位5", "上位10")), "／".join(f"{c} {at('主', '2026', c):.3f}%（差 {at('主', '2026', c + 'の差'):.3f}%）" for c in ("上位5", "上位10"))),
         ("3. 見ていない銘柄でも選べる（上位50の差の t 2以上）", at("ほか", "2024〜26年", "上位50の差t") >= 2, f"{at('ほか', '2024〜26年', '上位50の差'):.3f}%・t {at('ほか', '2024〜26年', '上位50の差t'):.1f}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines_power.csv"), index=False)
    for a, b, c in L:
        print("○" if b else "×", a, "：", c)


def whole():
    Z, PK = np.load(ARG[11]), np.load(ARG[12])
    sys.argv = ["x", "none", *ARG[:11]]
    import su_lab as U                                                   # noqa: E402
    U.ARG = ARG[:11]
    J = U.tools()
    with contextlib.redirect_stdout(io.StringIO()):
        J.D.load(range(2019, 2027))
    H, H1, dr, LN, r0, K_ = J.base()
    ed, A, dd = next(iter(U.editions(J, H1, r0, K_)))
    W, M, Q, T = J.W, J.M, J.Q, J.D.T
    a, h = np.load(ARG[0]), np.load(ARG[5])["n"]
    O, C = a["O"], a["C"]
    pick = dict(zip(PK["day"].tolist(), PK["pick"]))
    BOX, DAY, n0, res = U.BOX, U.DAY, len(M.DAY), {}
    for n, m, cash in ((5, 5, 70_312.), (10, 10, 65_000.)):
        held = {e: p for d, e, p in A[n]}                                # その朝に売る夜の株
        noon = {}
        for x, y in zip(T["st"], T["en"]):
            k = x + np.flatnonzero(T["g"][x:y] == 0)
            if len(k) >= 5 * m:
                v = J.L.P.pos(T["lin"][k]) + J.L.P.pos(T["tree"][k])
                noon[T["s"][x]] = T["j"][k[np.argsort(-v, kind="stable")[:m]]]
        yen, tick, lack, none, skip = np.zeros(n0), np.zeros(n0), [], [], 0
        for i, P in pick.items():
            no = np.r_[held.get(i, []), noon.get(i, [])].astype(int)
            p = P[~np.isin(P, no)][:m]
            skip += int((~np.isin(P[:m], p)).sum())
            y0 = W.YEN[i - 1, p]
            q = np.minimum(np.floor(DAY * BOX / m / y0), 99)
            x = np.where(np.abs(h[i, p] / O[i, p] - 1) <= .3, h[i, p], np.nan)
            none.append(np.mean(~np.isfinite(x)))
            x = np.where(np.isfinite(x), x, C[i, p])
            g = np.nan_to_num(np.where(O[i, p] > 0, x / O[i, p] - 1, np.nan))
            g = np.where(np.abs(g) <= .3, g, 0)
            yen[i], tick[i] = (g * q * y0).sum(), (np.nan_to_num(W.TICK[i - 1, p]) * q * y0).sum()
            lack.append(np.floor(q * U.top(W, y0)).sum() - DAY * BOX - cash)
        lack = np.array(lack)
        # 夜の株の注文（13時〜14時）：朝の株を売ったお金が戻っている時に足りるか
        N_ = [z for z in U.night(J, A[n], n) if z[0] in pick]
        need = np.array([np.floor(q * lim).sum() - U.WIDE(n) * BOX - DAY * BOX + dd[m][1][d] - cash for d, e, p, q, lim in N_])
        nn = np.array([dd[m][0][i] - U.WIDE(n) * BOX - cash for i in pick if np.isfinite(dd[m][0][i])])
        res[n] = (np.ravel(Q.month(yen)), np.ravel(Q.month(tick)))
        print(f"形 N{'5' if n == 5 else ''}M：朝の注文でお金が足りない日 {100 * (lack > 0).mean():.2f}%、昼の注文 {100 * (nn > 0).mean():.2f}%、夜の注文 {100 * (need > 0).mean():.2f}%、12時30分の値段がない {100 * np.mean(none):.2f}%、飛ばした銘柄 {skip}")
        res[f"足りる{n}"] = 100 - max(100 * (lack > 0).mean(), 100 * (nn > 0).mean(), 100 * (need > 0).mean())
    # 形全体（2024年4月〜2026年11月の32か月＋12月）
    s, LATE, NOW = slice(63, 95), slice(183, 215), slice(192, 215)
    row = lambda v: np.tile(v, (144, 1))                                 # noqa: E731
    k_ = [k[2:] for k in Z.files if k.startswith("y_")]
    L = {k: (Z["y_" + k][:, s], Z["dec_" + k], float(Z["cut_" + k])) for k in k_}
    B = {k: (Z["bad_" + k][:, s], Z["dec_" + k], float(Z["badcut_" + k])) for k in k_ if "bad_" + k in Z.files}
    x, c = J.noon(10, H1)
    L["D"], B["D"] = (row(x[LATE]), x[215], .75), (row((x - c)[LATE]), (x - c)[215], .75)
    for n, key in ((5, "p"), (10, "q")):
        v, t = res[n]
        L[key], B[key] = (row(v[LATE]), v[215], .75), (row((v - t)[LATE]), (v - t)[215], .75)
    b1, fx = 1e4 / BOX, dict(b=1, e=1)
    FM = {"形 N5 夕方版": dict(**fx, v=1.5, d=1, y=7.03125 * b1, g=7.03125 * b1), "形 N5M（朝の株5銘柄を足す）": dict(**fx, v=1.5, d=1, y=7.03125 * b1, g=7.03125 * b1, p=1),
          "形 N30 夕方版": dict(**fx, m=1.75, d=1, y=4.9375 * b1, g=4.9375 * b1), "形 N 夕方版": dict(**fx, m=1.75, D=1, y=5.1875 * b1, g=5.1875 * b1), "形 NM（朝の株10銘柄を足す）": dict(**fx, m=1.75, D=1, y=5.1875 * b1, g=5.1875 * b1, q=1)}
    from ru_lab import POOL                                              # noqa: E402
    red, stab = (lambda v, k: v - v.mean(1, keepdims=True) + k), (lambda v: v.mean() / v.std(ddof=1) * 12 ** .5)      # noqa: E731
    rng = np.random.default_rng(246)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 30, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    mean = lambda T_, k: T_[k][0].mean(1, keepdims=True)                 # noqa: E731

    def strict(w, T_, hit=0):
        y = sum(q * red(T_[k][0], T_[k][2] * mean(T_, k)) for k, q in w.items())
        d = sum(q * np.broadcast_to(T_[k][1], (144,)) for k, q in w.items())
        if hit:                                                          # 大きな事故：夜の株は年2回、昼と朝の株は年1回、1銘柄が半分になる
            g = np.random.default_rng(212)
            for k, times in (("v", 2), ("m", 2), ("d", 1), ("D", 1), ("p", 1), ("q", 1)):
                if k in w:
                    one = {"v": 1.5 / 5, "m": 1.75 / 10, "d": DAY / 5, "D": DAY / 10, "p": DAY / 5, "q": DAY / 10}[k] * BOX
                    for r in range(144):
                        for z in g.integers(0, 32, round(times * 32 / 12)):
                            y[r, z] -= .5 * one
        return float(np.median([stab(np.r_[a_, b_]) for a_, b_ in zip(y, d)]))

    def year(y):
        v = y[ri[:, None], mi].sum(1)
        return np.median(v), np.quantile(v, .05), 100 * (v < 0).mean()

    pool = np.array([np.nan_to_num(np.where(np.abs(h[i] / O[i] - 1) <= .3, h[i] / O[i] - 1, np.nan)[P]).mean() if len(P) else 0. for i, P in pick.items()])
    PW = pd.read_csv(os.path.join(OUT, "daily_main.csv"))                # 追い風なし：朝の範囲ぜんぶの平均がプラスなら、その分を引く
    drift = max(PW.範囲.mean(), 0) * 245 / 12
    MU = {k: float(Z["mu_" + k]) for k in "vmy"}

    def quiet(k):
        if k in "bg":
            return red(L[k][0], 0 * mean(L, k))
        if k in MU:
            return red(L[k][0], 0 * mean(L, k) + MU[k])
        now = np.minimum(L[k][2] * mean(L, k), L[k][0][:, -23:].mean(1, keepdims=True))
        off = (POOL if k in "dD" else drift if k in "pq" else 0.) * DAY * BOX
        return red(L[k][0], now) - off
    rows = []
    for nm, w in FM.items():
        t = sum(q * L[k][0] for k, q in w.items())
        dy, qy = year(sum(q * red(L[k][0], L[k][2] * mean(L, k)) for k, q in w.items())), year(sum(q * quiet(k) for k, q in w.items()))
        rows.append(dict(形=nm, 厳しい=strict(w, L), そのまま=np.median([stab(y) for y in t]), 約定が不利=strict(w, {**L, **B}), 事故=strict(w, L, 1), 割り引いた1年=dy[0] / 1e4, 悪い5=dy[1] / 1e4, マイナス=dy[2], 追い風なし=qy[0] / 1e4, 追い風なしのマイナス=qy[2]))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(R.round(2).T.to_string())
    for key, lab in (("p", "朝の株5銘柄"), ("q", "朝の株10銘柄"), ("d", "昼の株5銘柄"), ("v", "夜の株5銘柄（1口）")):
        v = L[key][0].mean(0)
        print(f"{lab}：1年 {12 * v.mean() / 1e4:.2f}万円、手堅さ {stab(v):.2f}、年ごと {' '.join(f'{12 * v[a_:b_].mean() / 1e4:.1f}' for a_, b_ in ((0, 9), (9, 21), (21, 32)))}、12月 {float(np.mean(L[key][1])) / 1e4:+.2f}万円、夜の株との相関 {np.corrcoef(v, L['v'][0].mean(0))[0, 1]:.2f}、昼の株との相関 {np.corrcoef(v, L['d'][0].mean(0))[0, 1]:.2f}")
    a_, b_ = R.loc["形 N5 夕方版"], R.loc["形 N5M（朝の株5銘柄を足す）"]
    G = [("4. 形全体が良くなる（手堅さ＋0.15、1年＋2.5万円、悪い5%が下がらない）", b_.厳しい >= a_.厳しい + .15 and b_.割り引いた1年 >= a_.割り引いた1年 + 2.5 and b_.悪い5 >= a_.悪い5, f"手堅さ {a_.厳しい:.2f}→{b_.厳しい:.2f}、1年 {a_.割り引いた1年:.1f}→{b_.割り引いた1年:.1f}万円、悪い5% {a_.悪い5:+.1f}→{b_.悪い5:+.1f}万円"),
         ("5. 守りが弱くならない", b_.約定が不利 >= a_.約定が不利 and b_.事故 >= a_.事故 and b_.追い風なしのマイナス <= a_.追い風なしのマイナス, f"約定が不利 {a_.約定が不利:.2f}→{b_.約定が不利:.2f}、事故 {a_.事故:.2f}→{b_.事故:.2f}、追い風なしのマイナス {a_.追い風なしのマイナス:.1f}→{b_.追い風なしのマイナス:.1f}%"),
         ("6. お金が足りる日が99%以上", res["足りる5"] >= 99, f"{res['足りる5']:.2f}%")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines_whole.csv"), index=False)
    for x, y, z in G:
        print("○" if y else "×", x, "：", z)
    del pool


if __name__ == "__main__":
    dict(power=power, whole=whole)[CMD]()
