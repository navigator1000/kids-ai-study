#!/usr/bin/env python3
"""形 T（国内FX＋毎日2銘柄だけ入れ替える学ぶ株＋金・暗号資産）の守りと、別の学び方での数え直し（第185部、2026-12-25）。計画書 research/form_t_start.md。

使い方（<置き場> は pz_lab.py と同じ。学び直した点数は <置き場>/wk_<名前>/ に書く）
  python3 -I -W ignore project/tools/qc_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <seed1|seed2|seed3|lgb> <年,年,…> [<lightgbm の場所>]
  python3 -I -W ignore project/tools/qc_lab.py whole <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/qc_lab.py guard <kn の npz> <sv の npz> <kw の npz> <置き場>
    whole：学び方を変えた時・生の値段から数え直した時（recount_hold.py の結果）、guard：どれかが効かなくなった時・やめる線・大きな事故・2008年のような年
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pz_lab as Z                                                       # noqa: E402
WK, OUT, TWO = Z.WK, os.path.join(HERE, "..", "research", "form_t_start"), 337_500
WAYS = {"元": "wk", "乱数1": "wk_seed1", "乱数2": "wk_seed2", "乱数3": "wk_seed3", "別の道具（LightGBM）": "wk_lgb"}
ON = slice(120, 215)                                                     # 2019年1月〜2026年11月


def learn():
    """pz_lab.py の learn と同じ行・同じ答えで、木の作り方だけを変える"""
    way, d = ARG[4], os.path.join(Z.ML, "wk_" + ARG[4])
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, "tab.npz")):
        os.symlink(os.path.join(WK, "tab.npz"), os.path.join(d, "tab.npz"))
    if way == "lgb":
        sys.path.insert(0, ARG[6])
        import lightgbm as g
        make = lambda: g.LGBMRegressor(max_depth=5, num_leaves=31, n_estimators=200, learning_rate=.05, min_child_samples=2000, min_child_weight=0, reg_lambda=50., random_state=0, n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True)      # noqa: E731
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        make = lambda: HistGradientBoostingRegressor(max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50., random_state=int(way[-1]), early_stopping=False)      # noqa: E731
    z = np.load(os.path.join(WK, "tab.npz"))
    i, s, g_ = z["i"], z["s"], z["g"]
    y, yr = Z.target(i, g_, z["r5"], z["sd"]), z["day"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    U, E = (np.load(p, mmap_mode="r") for p in (os.path.join(Z.DD, "tab_X.npy"), os.path.join(WK, "E.npy")))
    end = np.minimum(s + 6, len(yr) - 1)
    for Y in map(int, ARG[5].split(",")):
        f = os.path.join(d, f"score5_{Y}.npz")
        if os.path.exists(f):
            continue
        k, e = np.flatnonzero((yr[end] < Y) & (g_ != 1) & np.isfinite(y)), np.flatnonzero(yr[s] == Y)
        A = np.empty((len(k), U.shape[1] + E.shape[1]), np.float32)
        A[:, :U.shape[1]], A[:, U.shape[1]:] = U[k], E[k]
        m = make().fit(A, y[k])
        del A
        np.savez(f, e=e, tree=m.predict(np.hstack([np.asarray(U[e]), np.asarray(E[e])])))
        print(way, Y, "学んだ行", len(k), flush=True)


def scores(way, years=range(2019, 2027)):
    Z.WK = os.path.join(Z.ML, WAYS[way])
    B = Z.table(years)
    Z.WK = WK
    return B


def whole():
    Z.lab(); Z.ready()                                                   # noqa: E702
    os.makedirs(OUT, exist_ok=True)
    H, dr, rows, tile = np.load(ARG[1]), Z.F.draws(), [], (lambda v: np.tile(v, (Z.HOLD, 1)))
    M_ = {}
    for w in WAYS:
        book = []
        B = scores(w)
        r, c = Z.leg(B, TWO, book=book)
        M_[w] = Z.Q.month(r), Z.Q.month(c)
        if w == "元":
            b = pd.DataFrame(book, columns=["買う日", "売る日", "銘柄", "円", "成績", "ティック"])
            b = b[b.売る日 < Z.T]
            b.assign(買う日=Z.day[b.買う日], 売る日=Z.day[b.売る日], 銘柄=Z.K.CODE[b.銘柄]).round(5).to_csv(os.path.join(WK, "trades_T.csv"), index=False)
            np.savez(os.path.join(WK, "month_T.npz"), yen=M_[w][0], tick=M_[w][1])
    f = os.path.join(Z.ML, "rh", "month.npz")
    if os.path.exists(f):
        z = np.load(f)
        M_["生の値段からの数え直し"] = z["yen"], z["tick"]
    for w, (m, k) in M_.items():
        q = {n: Z.Q.total(H, dict(s=0, g=.75, t=.75), [(tile(m - a * k), .75)], dr) for n, a in (("ふつう", 1), ("約定が不利", 2))}
        o, v = q["ふつう"], (m - k)[ON]
        rows.append(dict(学び方=w, 学ぶ株だけの安定度=Z.stab(v), 学ぶ株の1年の円=12 * v.mean(), 厳しい=o["割り引き十二月"], 窓=o["一位の窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=q["約定が不利"]["割り引き十二月"], 一年=o["割り引き一年"], 悪い5=o["悪い5パーセント"], マイナス=o["マイナスの見込み"]))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "whole.csv"), index=False)
    print(T.round(2).to_string(index=False))
    x = T[T.学び方 != "生の値段からの数え直し"].厳しい
    L = [("1. 学び方を変えた4つがどれも1.99以上、5つの真ん中が2.14以上", bool(x.min() >= 1.99 and x.median() >= 2.14), f"いちばん低い{x.min():.2f}、真ん中{x.median():.2f}")]
    if "生の値段からの数え直し" in M_:
        r = pd.read_csv(os.path.join(OUT, "recount.csv")).iloc[0]
        g = T.set_index("学び方").loc["生の値段からの数え直し"]
        L.append(("2. 生の値段からの数え直し：同じ銘柄75%以上・月の円の相関0.95以上・全体2.14以上", bool(r.同じ銘柄の割合 >= 75 and r.月の円の相関 >= .95 and g.厳しい >= 2.14), f"{r.同じ銘柄の割合:.1f}%・{r.月の円の相関:.3f}・{g.厳しい:.2f}"))
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines_whole.csv"), index=False)
    for v in L:
        print("○" if v[1] else "×", v[0], "：", v[2])


def guard():
    Z.lab(); Z.ready()                                                   # noqa: E702
    import op_lab as G
    os.makedirs(OUT, exist_ok=True)
    H, JA, book, Q = np.load(ARG[1]), {**G.JA, "x": "学ぶ株（点数 S）"}, [], Z.Q
    r, c = Z.leg(scores("元"), TWO, book=book)
    m, k = Q.month(r), Q.month(c)
    x, WT = m - k, dict(b=1, e=1, g=.75, t=.75)
    i, j, c5 = np.arange(120) % 24, np.arange(120), dict(zip("besgt", H["cut"]))
    cut = dict(b=c5["b"], e=c5["e"], x=.75, g=c5["g"], t=c5["t"])
    L = {q: v * H[q][i][:, 108:] for q, v in WT.items()}
    L["x"] = np.tile(x[ON], (120, 1))
    mean = {q: v.mean(1, keepdims=True) for q, v in L.items()}
    dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0.0, t=0.0, x=-k[ON].mean())
    good, bad = {q: v - (1 - cut[q]) * mean[q] for q, v in L.items()}, {q: v - mean[q] + dead[q] for q, v in L.items()}
    rng = np.random.default_rng(131)                                     # 第131・154・161・165・181部と同じくじ
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    U = {(q, d): (bad if d else good)[q][p[:, None], tt] for q in L for d in (0, 1)}
    tot = lambda w: sum(U[q, int(q in w)] for q in L)                    # noqa: E731
    rows = []
    for nm, w in (("5つとも効いている（割り引き）", ""), *((f"{JA[q]}だけ効かない", q) for q in "bexgt"), ("国内FX の2つが同時に効かない", "be"), ("学ぶ株と国内FX の1つが同時に効かない", "xe"), ("全部効かない", "bexgt")):
        y = tot(w)[:, :12].sum(1)
        rows.append(dict(世界=nm, 記号=w, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
    T = pd.DataFrame(rows)
    T.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    print(T.round(1).to_string(index=False))
    S = []
    for nm, g, d, st in (("全体（5つの合計）", tot(""), tot("bexgt"), 1000), *((JA[q], U[q, 0], U[q, 1], 500) for q in "bex")):
        q = G.line(g, st)
        S.append(dict(線=nm, 円=q, 間違ってやめる3年=G.hit(g, q, 36), 気づける1年=G.hit(d, q, 12), 気づける2年=G.hit(d, q, 24), 気づける3年=G.hit(d, q, 36)))
    S = pd.DataFrame(S)
    S.round(1).to_csv(os.path.join(OUT, "stops.csv"), index=False)
    print(S.round(1).to_string(index=False))
    deep, q0, one = G.fall(sum(L.values())).max(1), S.円[0], T[T.記号.str.len() == 1]
    lines = [("3. どれか1つが効かなくなっても、真ん中がプラス・マイナス20%以下", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん多いマイナス{one.一年のマイナス.max():.1f}%"),
             ("4. 全部が効かなくなった時に2年で気づける70%以上・本当の並びで線に触れる組10%以下", bool(S.気づける2年[0] >= 70 and (deep >= q0).mean() <= .1), f"線{q0:,.0f}円、{S.気づける2年[0]:.0f}%、{100 * (deep >= q0).mean():.1f}%（いちばん深い月末の落ち込みの真ん中{np.median(deep):,.0f}円）")]
    b = pd.DataFrame(book, columns=["買う日", "売る日", "銘柄", "円", "成績", "ティック"])
    b = b[(b.売る日 < Z.T) & (Z.W.M[b.売る日.clip(upper=Z.T - 1)] < 215)]
    mo, y, g = Z.W.M[b.売る日.to_numpy()], b.円.to_numpy(), b.成績.to_numpy()
    rg, V = np.random.default_rng(185), np.tile(x, (Z.HOLD, 1))
    for h in range(Z.HOLD):                                              # 毎年2回、持っている1銘柄が売るまでに半分になる
        for Y in range(2019, 2027):
            for z in rg.choice(np.flatnonzero(mo // 12 + 2009 == Y), 2, replace=False):
                V[h, mo[z]] += y[z] * (-.5 - g[z])
    a = Q.total(H, dict(s=0, g=.75, t=.75), [(V, .75)], Z.F.draws())
    lines.append(("5. 毎年2回、持っている1銘柄が半分になっても、全体が1.99以上", bool(a["割り引き十二月"] >= 1.99), f"{Z.s3(a)}、1年{a['割り引き一年']:,.0f}円、マイナスの年{a['マイナスの見込み']:.1f}%"))
    dd = (r - c)[(Z.W.M >= 120) & (Z.W.M < 215)]
    dn, eq, o = Z.day[(Z.W.M >= 120) & (Z.W.M < 215)], np.cumsum(dd), np.argsort(dd)[:5]
    print("学ぶ株の悪い日", {str(dn[q]): round(dd[q]) for q in o}, "続けて5日のいちばん悪い合計", round(np.convolve(dd, np.ones(5), "valid").min()), "日ごとに見た一番深い落ち込み", round((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()))
    w8, wd = crisis()
    f1 = lambda q: 12 * float(np.median(mean[q])) * cut[q]               # noqa: E731
    e8 = dict(学ぶ株=w8 * TWO, 金=-.15 * Z.R.PUT, 暗号資産のトレンド=0.0, ドル円=f1("b"), ユーロドル=f1("e"))
    al = sum(e8.values())
    print("2008年のような年の見積もり（範囲の平均、いちばん悪い12か月", f"{100 * w8:.1f}%、{wd}）", {q: round(v) for q, v in e8.items()}, "合計", round(al))
    lines.append(("6. 2008年のような年でも、全体の損が資金の10%（9.75万円）まで", bool(al >= -97_500), f"{al:,.0f}円（学ぶ株だけで{e8['学ぶ株']:,.0f}円）"))
    pd.DataFrame(lines, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines_guard.csv"), index=False)
    for v in lines:
        print("○" if v[1] else "×", v[0], "：", v[2])


def crisis():
    """2008〜2009年：いまと同じ決まりの範囲（501〜2000位・1ティック0.1%以下・16,875円以下）の全部を、毎日の引けで同じ円ずつ買い、8営業日後の引けまで持った時の、いちばん悪い12か月"""
    a = np.load(ARG[0])
    n = int(np.searchsorted(a["days"], int(np.datetime64("2010-04-01").astype(int))))
    C, V, D = (a[q][:n].astype(float) for q in "CVD")
    C = np.where((C > 0) & (V > 0), C, np.nan)
    on = np.flatnonzero(np.isfinite(C).sum(1) >= 300)                    # 売買のあった営業日だけ
    d, C, V, D = a["days"][:n][on].astype("datetime64[D]"), C[on], np.nan_to_num(V[on]), np.nan_to_num(D[on])
    L, paid, y = pd.DataFrame(C).ffill(limit=10).to_numpy(), np.cumsum(D, 0), np.zeros(len(on))
    for t in range(60, len(on) - Z.HOLD8):
        o = np.argsort(-V[t - 60:t].mean(0), kind="stable")
        tk = Z.W.TICK[on[t - 1], o]
        o = o[(tk > 0) & (tk <= .01)][500:2000]
        o = o[(Z.W.TICK[on[t - 1], o] <= .001 * (1 + 1e-6)) & (Z.W.YEN[on[t - 1], o] <= Z.CAP) & np.isfinite(C[t, o])]
        e = t + Z.HOLD8
        g = (L[e, o] + paid[e, o] - paid[t, o]) / C[t, o] - 1
        y[t] = np.nanmean(np.where(np.abs(g) < .7, g, np.nan)) / Z.HOLD8
    mo = pd.Series(y, index=d).groupby(d.astype("datetime64[M]")).sum()
    s = mo.rolling(12).sum()
    return float(s.min()), f"{str(s.idxmin() - pd.DateOffset(months=11))[:7]}〜{str(s.idxmin())[:7]}"


if __name__ == "__main__":
    dict(learn=learn, whole=whole, guard=guard)[CMD]()
