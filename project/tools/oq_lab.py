#!/usr/bin/env python3
"""月1回の組の選び方を、14の数字を合わせた点数にする（第155部、2026-12-25）。計画書 research/month_score.md。

使い方
  python3 -I -W ignore project/tools/oq_lab.py fit|run <kn の npz> <sv の npz> <kw の npz>
    fit：2018年12月までの数字だけで係数を決めて保存する、run：確かめ
"""
import json
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "look", *ARG]
import ok_lab as A                                                       # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "month_score")
NAMES = ["権利日が来る", "その利回り", "1年の利回り", "配当の増え方", "20日の上がり", "60日の上がり", "240日の上がり", "値動きの大きさ", "20日の最大の上げ", "売買代金", "売買の増え方", "夜の平均", "昼の平均", "株価の高さ"]
RIDGE = 50.0                                                             # 1か月1,500銘柄ほどに対する弱いリッジ
ONE = 18_750
INV = NormalDist().inv_cdf


def gauss(x):
    """銘柄の中の順位を、正規分布の値に直す（欠けは0）"""
    ok = np.isfinite(x)
    out = np.zeros(len(x))
    if ok.sum() > 10:
        r = pd.Series(x[ok]).rank().to_numpy()
        g = np.array([INV((i - .5) / ok.sum()) for i in range(1, ok.sum() + 1)])
        out[ok] = np.interp(r, np.arange(1, ok.sum() + 1), g)
    return out


def tables():
    global SUM12, RET, VOL, MAXR
    A.load()
    d = pd.DataFrame(J.T.D)
    SUM12 = d.rolling(245, min_periods=1).sum().to_numpy()               # 直前1年に配当落ちした配当の合計（円）
    r = pd.DataFrame(J.TR).pct_change()
    VOL = r.rolling(240, min_periods=150).std().to_numpy()
    MAXR = r.rolling(20, min_periods=15).max().to_numpy()


def feature(m, P):
    """買う日 b（3か月後の権利日が月 m）の、銘柄 P の14の数字。b の前の日までの値動きと、b の株価"""
    b = J.EV[m - 3]
    k = b - 1
    C, TR = J.T.C, J.TR
    px = np.where(np.isfinite(C[b, P]), C[b, P], np.nan)
    pay = J.MEM[m - 12][P]
    y3 = np.where(pay, J.DIV[m - 12][P] / px, np.nan)
    s1, s2 = SUM12[k, P], SUM12[k - 245, P]
    grow = np.where((s1 > 0) & (s2 > 0), np.log(np.maximum(s1, 1e-9) / np.maximum(s2, 1e-9)), np.nan)
    X = [pay - pay.mean(), gauss(y3), gauss(s1 / px), gauss(np.clip(grow, -1, 1)), gauss(TR[k, P] / TR[k - 20, P]), gauss(TR[k, P] / TR[k - 60, P]), gauss(TR[k - 20, P] / TR[k - 240, P]), gauss(VOL[k, P]), gauss(MAXR[k, P]),
         gauss(K.back(b, "V", 60, 50)[P]), gauss(K.back(b, "V", 20, 15)[P] / K.back(b, "V", 240, 150)[P]), gauss(K.back(b, "N", 240, 150)[P]), gauss(K.back(b, "X", 240, 150)[P]), gauss(J.T.Y[b, P])]
    return np.array(X).T


def cand(m, top=(0, 2000), one=ONE):
    b = J.EV.get(m - 3)
    if b is None or b >= len(W.DAY) or m - 12 not in J.MEM or b < 500:
        return np.zeros(0, int), b
    P = np.asarray(J.order(b)[top[0]:top[1]], int)
    P = P[J.T.CANBUY[b, P] & np.isfinite(J.TR[b, P]) & (np.nan_to_num(J.T.Y[b, P], nan=1e9) <= one)]
    return P, b


def fit():
    os.makedirs(OUT, exist_ok=True)
    tables()
    B, n = [], []
    for m in range(15, 120):                                             # 権利日が2010年4月〜2018年12月 ＝ 買う日は2010年1月〜2018年9月
        P, b = cand(m)
        e = J.EV[m]
        if len(P) < 300 or W.DAY[e] >= np.datetime64("2019-01-01"):
            continue
        y = np.clip(J.ret(b, e)[P], -.5, .5)
        ok = np.isfinite(y)
        X, y = feature(m, P[ok]), y[ok]
        X, y = X - X.mean(0), y - y.mean()
        B.append(np.linalg.solve(X.T @ X + RIDGE * np.eye(X.shape[1]), X.T @ y))
        n.append((m, len(y)))
    B = np.array(B)
    T = pd.DataFrame(dict(数字=NAMES, 係数=100 * B.mean(0), t=B.mean(0) / B.std(0, ddof=1) * len(B) ** .5))
    T.round(3).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    json.dump(dict(w=[float(v) for v in B.mean(0)], months=len(B)), open(os.path.join(OUT, "weights.json"), "w"))
    print("係数を決めた月", len(B), "（最初の権利の月", str(np.datetime64("2009-01") + n[0][0]), "、最後", str(np.datetime64("2009-01") + n[-1][0]), "）　銘柄の数の真ん中", int(np.median([v for _, v in n])))
    print(T.round(2).to_string(index=False), "\n（係数は、1標準偏差ぶん大きい時に3か月の成績が何%よくなるか）")


def leg(w, m0=15, m1=218, one=None, times=0.0, top=(0, 2000), n=3, book=None):
    D = len(W.DAY)
    r, g = np.zeros(D), np.zeros(D)
    for m in range(m0, m1 + 1):
        P, b = cand(m, top)
        if len(P) < 100:
            continue
        s = feature(m, P) @ w
        j = P[np.argsort(-s, kind="stable")[:n]]
        e = min(J.EV[m], D - 1)
        if e <= b:
            continue
        d = np.arange(b + 1, e + 1)
        x = np.nan_to_num(np.diff(np.vstack([np.ones(n), J.TR[d][:, j] / J.TR[b, j]]), axis=0))
        tick = np.nan_to_num(W.TICK[b, j])
        if one:
            y = np.floor(one / J.T.Y[b, j]).clip(1, 99) * J.T.Y[b, j]
            r[d] += x @ y
            r[b + 1] -= times * (tick * y).sum()
        else:
            r[d] += x.sum(1) / (3 * n)
            r[b + 1] -= times * tick.sum() / (3 * n)
            U = J.order(b)[top[0]:top[1]]
            g[d] += np.diff(np.r_[1, np.nan_to_num(J.TR[d][:, U] / J.TR[b, U], nan=1.0).mean(1)]) / 3
        if book is not None:
            book.append((m, b, j))
    return r, g


def run():
    os.makedirs(OUT, exist_ok=True)
    tables()
    w = np.array(json.load(open(os.path.join(OUT, "weights.json")))["w"])
    five = lambda v: dict(二〇一九年から=stab(v[120:215]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 二〇一〇から一八年=stab(v[16:120]), 一年の成績=100 * v[120:215].mean() * 12)      # noqa: E731
    rows, keep = [], {}
    y0 = np.zeros(14)
    y0[0], y0[1] = 10, 1                                                 # 第150部の形に当たる点数（権利日が来る株の中で、利回りだけ）
    for nm, v, top in (("14の数字の点数", w, (0, 2000)), ("利回りだけ（第150部に近い形）", y0, (0, 2000)), ("14の数字、2001〜3000位", w, (2000, 3000))):
        r, g = leg(v, top=top)
        r2, _ = leg(v, top=top, times=2.0)
        a = A.excess(r, g, (120, 215))
        b = A.excess(r, g, (16, 215))
        keep[nm] = (r, r2)
        rows.append(dict(形=nm, 差_一九年から=100 * a.mean(), t=tval(a), 差_一〇年から=100 * b.mean(), t_一〇年から=tval(b), **five(Q.month(r2))))
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(T.round(2).to_string())
    H, dr = np.load(ARG[1]), F.draws()
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    N0, N1 = (np.array([Q.month(r) for r, *_ in Z]), .748), (np.array([Q.month(r - c) for r, c, *_ in Z]), .597)
    noS, O = dict(s=0, g=.75, t=.75), []
    bk = []
    for nm, f in (("形 A（利回りの3銘柄）", lambda t: A.leg(3, 0, one=ONE, times=t)[0]), ("形 A の高配当株を、14の数字の点数に取り替え", lambda t: leg(w, m0=48, one=ONE, times=t, book=bk if t == 2.0 else None)[0])):
        for lab, N, t in (("", N0, 2.0), ("（約定が不利）", N1, 4.0)):
            y = Q.month(f(t))
            O.append(dict(形=nm + lab, **Q.total(H, noS, [N, (np.tile(y, (HOLD, 1)), .75)], dr), この株の一年の円=y[120:215].mean() * 12, この株の安定度=stab(y[120:215]), 夜の株との相関=np.corrcoef(y[120:215], N0[0].mean(0)[120:215])[0, 1]))
    O = pd.DataFrame(O).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).to_string())
    pd.DataFrame([dict(権利の月=str(np.datetime64("2009-01") + m), 買う日=str(W.DAY[b]), 銘柄="・".join(f"{K.CODE[i]} {K.NAME[i]}" for i in j)) for m, b, j in bk[-6:]]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    x, s = T.loc["14の数字の点数"], T.loc["14の数字、2001〜3000位"]
    p, p1 = O.loc["形 A の高配当株を、14の数字の点数に取り替え"], O.loc["形 A の高配当株を、14の数字の点数に取り替え（約定が不利）"]
    s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    G = [("1. 2019年からの差の t が3以上、安定度1.57以上、前半・後半0.5以上", x.t >= 3 and x.二〇一九年から >= 1.57 and min(x.二一から二三年, x.二四から二六年) >= .5, f"{r4(x.差_一九年から)}%・t {r4(x.t)}、安定度 " + "・".join(r4(x[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年"))),
         ("2. 小さい銘柄でも t が3以上", s.t_一〇年から >= 3, f"{r4(s.差_一〇年から)}%・t {r4(s.t_一〇年から)}"),
         ("3. 取り替えて2.53以上・窓3.38以上・2019年から3.65以上", p["割り引き十二月"] >= 2.53 and round(p["一位の窓"], 2) >= 3.38 and round(p["二〇一九年から"], 2) >= 3.65, s3(p)),
         ("4. 約定が不利でも2.07以上", p1["割り引き十二月"] >= 2.07, s3(p1))]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(fit=fit, run=run)[CMD]()
