#!/usr/bin/env python3
"""個別の不動産投信（J-REIT）を、ふつうの1口注文で夜だけ持つ（第209部、2026-12-25）。計画書 research/reit_pick.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qw_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz> <銘柄ごとの日足の置き場>
"""
import contextlib
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "reit_pick")
sys.argv = ["x", *ARG[:6]]
import qr_lab as X                                                       # noqa: E402
L, M, W, I, F, R, S, stab = X.L, X.M, X.W, X.I, X.F, X.R, X.S, X.stab
E, Q, K = I.E, L.Q, L.K
ONE, LEAST, YEARS = 168_750, 5e7, slice(120, 215)                        # 1銘柄の予算、60日の売買代金の下限、2019年1月〜2026年11月
tv = lambda v: float(np.mean(v) / np.std(v, ddof=1) * len(v) ** .5)      # noqa: E731


def reits():
    out = []
    for f in sorted(os.listdir(ARG[6])):
        c = f[:-4]
        if c.isdigit():
            z = np.load(os.path.join(ARG[6], f))
            if str(z["kind"]) == "EQUITY" and (int(c) in K.REIT or re.search(r"REIT|Investment Corp", str(z["name"]))):
                out.append(c)
    return out


def build():
    """夜の上がり（分配金こみ）・昼・売買代金・当時の1口の値段・当時の口数・点数（株の重みのまま、不動産投信の中の順位）"""
    C, T, at = reits(), len(M.DAY), {int(d.astype(int)): i for i, d in enumerate(M.DAY)}
    N, D, B, Y, V = (np.full((T, len(C)), np.nan) for _ in range(5))
    for q, c in enumerate(C):
        z = np.load(os.path.join(ARG[6], c + ".npz"))
        o, cl, vol, t = z["v"][0], z["v"][3], np.nan_to_num(z["v"][4]), z["t"]
        i = np.array([at.get(int(a), -1) for a in t])
        k = (i >= 0) & (o > 0) & (cl > 0) & (vol > 0)
        i, o, cl, vol, t = i[k], o[k], cl[k], vol[k], t[k]
        d, f = np.zeros(len(t)), np.ones(len(t))
        for a, v in z["d"]:
            d[t == int(a)] += v
        d[1:][d[1:] > .1 * cl[:-1]] = 0
        for a, r in z["p"]:
            f[t < int(a)] *= r
        g = np.r_[np.nan, (o[1:] + d[1:]) / cl[:-1] - 1]
        g[np.r_[True, np.diff(i) > 10] | (g > .2) | (g < -.4)] = np.nan
        N[i, q], D[i, q], B[i, q], Y[i, q], V[i, q] = g, cl / o - 1, cl * vol, cl * f, vol / f
    N[K.OFF], D[K.OFF] = np.nan, np.nan
    m = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7)).mean().to_numpy()      # noqa: E731
    s = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7)).std().to_numpy()       # noqa: E731
    CC = (1 + N) * (1 + D) - 1
    v5, v60, sn = m(np.nan_to_num(B), 5), m(np.nan_to_num(B), 60), s(N, 240)
    FE = [m(N, 5), m(N, 20), m(N, 60), m(N, 240), m(N, 240) / sn, m(D, 5), m(D, 20), m(D, 240), D, m(CC, 20), m(CC, 240), np.log(v5 / v60), np.log(np.maximum(v60, 1)), sn, s(D, 60), np.log(Y)]
    return C, N, Y, v60, m(np.nan_to_num(V), 60), FE


def z(v):
    """平均0・ばらつき1の順位（銘柄が少ないので、9銘柄から）"""
    k, o = np.isfinite(v), np.zeros(len(v))
    if k.sum() > 8:
        q = pd.Series(v[k]).rank().to_numpy()
        o[k] = (q - q.mean()) / max(q.std(), 1e-9)
    return o


def ticks(p):
    return W.TICK_W[np.searchsorted(W.TICK_T, p, side="left")] / p


def nights():
    """晩ごとの、範囲の銘柄（点数の高い順）の表：夜の上がり、買えた円、自分の注文の費用の円、1ティックの円"""
    C, N, Y, v60, u60, FE = build()
    w = np.array(json.load(open(os.path.join(HERE, "..", "research", "night_mix", "weights.json")))["w"])
    A = {}
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2010-08-01"))), len(M.DAY)):
        e = M.NEXT[i]
        if e >= len(M.DAY):
            continue
        P = np.flatnonzero((np.nan_to_num(v60[i - 1]) >= 1e7) & np.isfinite(N[i]) & (Y[i - 1] > 0))
        if len(P) < 12:
            continue
        sc = pd.Series(np.array([z(N[i, P])] + [z(f[i - 1, P]) for f in FE]).T @ w).rank(pct=True).to_numpy()
        k = v60[i - 1, P] >= LEAST
        P, sc = P[k], sc[k]
        o = np.argsort(-sc, kind="stable")
        P = P[o]
        u = np.floor(ONE / Y[i - 1, P])                                  # 0 なら予算オーバーで買えない
        y, t, g = u * np.nan_to_num(Y[i, P]), np.nan_to_num(ticks(np.nan_to_num(Y[i, P], nan=1e9))), N[e, P]
        c = t * np.minimum(np.exp(7.581 - .704 * np.log(np.maximum(u60[i - 1, P] / np.maximum(u, 1) * 100, 1))), 6)      # 第138部の式
        A[e] = dict(P=P, u=u, g=g, y=y, c=c * y, t=t * y)
    return C, A


def play(A, n, rng=None):
    """n 銘柄を選んだ時の、月の円（費用の前）・自分の注文の費用・1ティック・晩ごとの上がりの平均"""
    a, c, t, one = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), {}
    for e, d in A.items():
        k = np.flatnonzero(d["u"] > 0)
        if len(k) < 2:
            continue
        k = k[:n] if rng is None else rng.choice(k, n, replace=False)
        g = np.nan_to_num(d["g"][k])
        a[e], c[e], t[e], one[e] = (g * d["y"][k]).sum(), d["c"][k].sum(), d["t"][k].sum(), g.mean()
    return Q.month(a), Q.month(c), Q.month(t), one


def main():
    os.makedirs(OUT, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        G = E.legs()
    H, dr = np.load(ARG[1]), F.draws()
    C, A = nights()
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    rows, keep = [], {}
    yr = M.DAY.astype("datetime64[Y]").astype(int) + 1970
    end = int(np.searchsorted(M.DAY, np.datetime64("2026-12-01")))
    for n in (2, 1):
        a, c, t, one = play(A, n)
        v = a - c
        cut = float(np.clip(v[19:120].mean() / v[YEARS].mean(), 0, .75)) if v[YEARS].mean() > 0 else 0.
        cutt = float(np.clip((v - t + c)[19:120].mean() / (a - t)[YEARS].mean(), 0, .75)) if (a - t)[YEARS].mean() > 0 else 0.
        keep[n] = v, cut, a - t, cutt, one
        for nm, s in (("2010年8月〜18年", slice(19, 120)), ("2019年から", YEARS), ("1位と同じ窓", slice(173, 215)), ("2021〜23年", slice(144, 180)), ("2024〜26年", slice(180, 215))):
            rows.append(dict(銘柄の数=n, 期間=nm, 一年=12 * a[s].mean(), 費用の後=12 * v[s].mean(), 安定度=stab(v[s]), 費用2倍=stab((a - 2 * c)[s]), 一ティック=stab((a - t)[s]), 一番悪い月=v[s].min(), 割り引き=cut))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "leg.csv"), index=False)
    print("不動産投信", len(C), "銘柄\n", T.round(2).to_string(index=False))
    # 選ぶ力
    D = pd.DataFrame([dict(e=e, 全部=np.nan_to_num(d["g"][d["u"] > 0]).mean(), 上位2=keep[2][4][e], 上位1=keep[1][4][e], 候補=int((d["u"] > 0).sum()), 上位3値段なし=np.nan_to_num(d["g"][:3]).mean(), 下位5=np.nan_to_num(d["g"][-5:]).mean(), 全部値段なし=np.nan_to_num(d["g"]).mean()) for e, d in A.items() if e in keep[2][4] and e < end])
    D["年"] = yr[D.e]
    late = D[D.年 >= 2019]
    diff = lambda q: 100 * (q.上位2 - q.全部)                            # noqa: E731
    Yr = D.groupby("年").agg(候補=("候補", "mean"), 全部=("全部", "mean"), 上位2=("上位2", "mean"), 上位1=("上位1", "mean"), 上位3値段なし=("上位3値段なし", "mean"), 全部値段なし=("全部値段なし", "mean"), 下位5=("下位5", "mean"))
    Yr.iloc[:, 1:] *= 100
    Yr["円（2銘柄、費用の後）"] = [keep[2][0][12 * (y - 2009):12 * (y - 2009) + 12].sum() for y in Yr.index]
    Yr.round(3).to_csv(os.path.join(OUT, "years.csv"))
    print(Yr.round(3).to_string())
    rng = np.random.default_rng(209)
    fake = np.array([stab((lambda q: q[0] - q[1])(play(A, 2, rng))[YEARS]) for _ in range(200)])
    # 形
    y_ = lambda b, k=2.: tile(S.yields(b, k))                            # noqa: E731
    h = tile(E.Z.cases(E.Z.table(range(2014, 2027)), 2 * R.PUT)["ふつう"])
    n5 = tile(E.D.CC_.nights(["L 半分ずつ"], 5, 1.5 * R.PUT)["L 半分ずつ"][0])
    fx, out = dict(b=1, e=1), []

    def form(nm, o, q, parts):
        r = I.total(H, {**fx, **q}, parts, dr)
        out.append(dict(形=nm, 注文=o, **{k: r[k] for k in ("厳しい", "窓", "二〇一九年から", "一年", "悪い5", "マイナス", "月末の落ち込み")}))
        return r
    v2, c2, w2, k2, _ = keep[2]
    v1, c1, w1, k1, _ = keep[1]
    form("ページの1位（国内だけの形）", 0, dict(s=1, g=1, t=1), [(tile(np.zeros(216)), 1.)])
    form("形 T", 4, dict(g=.75, t=.75, s=0), [(h, .75)])
    form("形 D5", 10, dict(g=.625, t=.625, s=0), [(n5, .748), (y_(2.5 / 3), .75)])
    fr = form("形 R（不動産投信2銘柄2口）", 4, dict(g=.5, t=.5, s=0), [(tile(v2), c2), (y_(2 / 3), .75)])
    form("　形 R、毎晩1ティック不利", 4, dict(g=.5, t=.5, s=0), [(tile(w2), k2), (y_(2 / 3, 4.), .75)])
    form("　参考：形 R1（1銘柄1口）", 2, dict(g=.75, t=.75, s=0), [(tile(v1), c1), (y_(1.), .75)])
    ft = form("形 TR（学ぶ株2口＋不動産投信2口）", 8, dict(g=0, t=0, s=0), [(h, .75), (tile(v2), c2)])
    fd = form("形 D5R（夜の株5＋不動産投信1）", 12, dict(g=.375, t=.375, s=0), [(n5, .748), (tile(v1), c1), (y_(.5), .75)])
    Z = pd.DataFrame(out)
    Z.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print("\n" + Z.round(2).to_string(index=False))
    n1 = np.tile(n5[0], 1)
    print("月の円の相関（2019年から、2銘柄）：夜の株", round(np.corrcoef(v2[YEARS], n1[YEARS])[0, 1], 2), "学ぶ株", round(np.corrcoef(v2[YEARS], h[0][YEARS])[0, 1], 2), "高配当株", round(np.corrcoef(v2[YEARS], y_(1.)[0][YEARS])[0, 1], 2), "S&P500", round(np.corrcoef(v2[YEARS], H["s"][0][108:203])[0, 1], 2))
    q = T[T.銘柄の数 == 2].set_index("期間")
    d, d1, d2 = diff(late), diff(late[late.年 <= 2022]), diff(late[late.年 >= 2023])
    a, b = q.loc["2019年から"], np.quantile(fake, .95)
    ok = lambda r, x: r["厳しい"] >= x[0] and round(r["窓"], 2) >= x[1] and round(r["二〇一九年から"], 2) >= x[2]      # noqa: E731
    s3 = lambda r: f"{r['厳しい']:.2f}・{r['窓']:.2f}・{r['二〇一九年から']:.2f}"      # noqa: E731
    V = [("1. 柱だけで★の決まり（2019年から1.0・前半後半0.5・費用2倍0.5・でたらめの95%点より上）", a.安定度 >= 1 and q.loc["2021〜23年"].安定度 >= .5 and q.loc["2024〜26年"].安定度 >= .5 and a.費用2倍 >= .5 and a.安定度 > b, f"{a.安定度:.2f}、{q.loc['2021〜23年'].安定度:.2f}・{q.loc['2024〜26年'].安定度:.2f}、費用2倍{a.費用2倍:.2f}、でたらめ{b:.2f}"),
         ("2. 選んだ2銘柄 − 範囲の平均が t 3以上、前半も後半もプラス", tv(d) >= 3 and d1.mean() > 0 and d2.mean() > 0, f"{d.mean():+.3f}%（t {tv(d):.1f}）、{d1.mean():+.3f}%・{d2.mean():+.3f}%"),
         ("3. 毎晩1ティック不利でも0.5以上", a.一ティック >= .5, f"{a.一ティック:.2f}"),
         ("4. 形 R が1.887・2.88・3.02以上", ok(fr, (1.887, 2.88, 3.02)), s3(fr)),
         ("5. 形 TR が2.46・3.17・3.57以上", ok(ft, (2.46, 3.17, 3.57)), s3(ft)),
         ("6. 形 D5R が3.12・3.85・4.41以上", ok(fd, (3.12, 3.85, 4.41)), s3(fd))]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in V:
        print("○" if x[1] else "×", x[0], "：", x[2])


if __name__ == "__main__":
    main()
