#!/usr/bin/env python3
"""昼の売り買い（米国の業種の動き）を、小さな量へ作り直す（第158部、2026-12-25）。計画書 research/us_lead2.md。

使い方
  python3 -I -W ignore project/tools/ow_lab.py run <kn の npz> <sv の npz> <kw の npz> <米国の日足の置き場>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG]
import ov_lab as V                                                       # noqa: E402
A, J, F, R, W, K, Q, stab, r4, HOLD, tval, s3 = V.A, V.J, V.F, V.R, V.W, V.K, V.Q, V.stab, V.r4, V.HOLD, V.tval, V.s3
OUT = os.path.join(HERE, "..", "research", "us_lead2")
PUT5 = 135_000                                                           # 67.5万円の5等分


def ready(end=None):
    global SD, EX
    V.ready(end)
    SD = pd.DataFrame(V.X).rolling(60, min_periods=40).std().to_numpy()  # 直前60日の、昼の動きのばらつき
    e = np.load(ARG[0])["etf"]
    x = e[:, 1] / e[:, 0] - 1
    EX = np.nan_to_num(np.where(np.abs(x) < .12, x, 0))                  # 東証株価指数の投信（1306）の寄り→引け


def pool(i, P, s, pmax, clean):
    px, sd = V.YEN[i - 1, P], SD[i - 1, P]
    ok = np.isfinite(V.X[i, P]) & (px > 0) & (px <= pmax) & (sd > 0)
    if clean:
        ok &= ~V.SAME[i, P]
    return P[ok], s[ok], px[ok], sd[ok]


def long(sig, n=10, tot=R.PUT, clean=False, more=0.0, book=None):
    """L：買い n 銘柄（ばらつきの逆数で割り振る）＋ 投信の売り。more：1日の余分な費用（買いの金額に対して）"""
    r = np.zeros(len(V.DAY))
    for i, (P, s) in sig.items():
        m, s1, p, q = pool(i, P, s, tot / n, clean)
        if len(m) < 4 * n:
            continue
        q = np.maximum(q, .7 * np.median(q))
        j = np.argsort(-s1, kind="stable")[:n]
        w = (1 / q[j]) / (1 / q[j]).sum()
        a = np.maximum(1, np.floor(tot * w / p[j])) * p[j]
        r[i] = (a * V.X[i, m[j]]).sum() - a.sum() * (EX[i] + .00025 + more)
        if book is not None:
            book.append((i, m[j], a))
    return r


def both(sig, n=3, pmax=1500, risk=1333, cap=2000, fee=1e-4, clean=False):
    """B：買い n・売り n（100株）。1日のぶれをそろえる"""
    r = np.zeros(len(V.DAY))
    for i, (P, s) in sig.items():
        m, s1, p, sd = pool(i, P, s, pmax, clean)
        k = 100 * p * sd <= cap
        m, s1, p, sd = m[k], s1[k], p[k], sd[k]
        if len(m) < 4 * n:
            continue
        o = np.argsort(-s1, kind="stable")
        for g, j in ((1, o[:n]), (-1, o[-n:])):
            q = np.maximum(1, np.floor(risk / (100 * p[j] * sd[j]) + .5)) * 100
            a, x = q * p[j], m[j]
            y = g * a * V.X[i, x]
            if g < 0 and i + 1 < V.END:                                  # ストップ高で買い戻せない → 次の朝の寄り
                y -= a * np.where(J.T.CANBUY[i, x], 0, np.nan_to_num(V.N[i + 1, x]))
            r[i] += y.sum() - fee * a.sum() - (q * np.nan_to_num(W.TICK[i - 1, x]) * p[j] * np.exp(7.581 - .704 * np.log(np.maximum(np.nan_to_num(V.SH[i - 1, x]), 1e4)))).sum()
    return r


def job(o):
    g, h = V.signals(o), V.signals(o, (200, 500))
    return {"L 買い10＋投信の売り（16.9万円）": long(g), "L 始値の怪しい株を外す": long(g, clean=True), "L 1日0.05%の余分な費用": long(g, more=.0005), "L 見ていない201〜500位": long(h),
            "L 13.5万円": long(g, tot=PUT5), "L 13.5万円・余分な費用": long(g, tot=PUT5, more=.0005), "L 5銘柄": long(g, 5), "L 20銘柄・33.8万円": long(g, 20, 2 * R.PUT), "B 3＋3（ぶれをそろえる）": both(g), "B 5＋5（ぶれをそろえる）": both(g, 5)}


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    with mp.get_context("fork").Pool(4) as p:
        Z = p.map(job, range(HOLD), chunksize=1)
    D = {k: np.array([z[k] for z in Z]) for k in Z[0]}
    m = {k: np.array([Q.month(r) for r in v]) for k, v in D.items()}
    late = (W.M >= 120) & (W.M < 215)
    med = lambda f, v: float(np.median([f(x) for x in v]))               # noqa: E731
    T = pd.DataFrame([dict(形=k, t_一九年から=med(lambda r: tval(r[late & (r != 0)]), D[k]), 二〇一九年から=med(lambda x: stab(x[120:215]), v), 二一から二三年=med(lambda x: stab(x[144:180]), v), 二四から二六年=med(lambda x: stab(x[180:215]), v),
                           一位の窓=med(lambda x: stab(x[173:215]), v), 二〇一〇から一八年=med(lambda x: stab(x[19:120]), v), 一年の万円=med(lambda x: x[120:215].mean() * 12 / 1e4, v), 月のぶれ=med(lambda x: x[120:215].std(ddof=1) / 1e4, v),
                           悪い月=med(lambda x: x[120:215].min(), v), 十二月=med(lambda x: x[215], v)) for k, v in m.items()]).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(T.round(2).to_string())
    a = m["L 買い10＋投信の売り（16.9万円）"]
    y = {t: np.median(a[:, 12 * (t - 2009):12 * (t - 2009) + 12].sum(1)) for t in range(2011, 2027)}
    pd.Series(y).round(-2).to_csv(os.path.join(OUT, "years.csv"), header=["L の円"])
    print("年ごとの円（L）", {t: int(round(v, -2)) for t, v in y.items()})
    H, dr = np.load(ARG[1]), F.draws()

    def nights(tot):
        G = [R.series(o, lots=tot) for o in range(HOLD)]
        return (np.array([Q.month(x) for x, *_ in G]), .748), (np.array([Q.month(x - c) for x, c, *_ in G]), .597)
    yld = lambda one, t: (np.tile(Q.month(A.leg(3, 0, one=one, times=t)[0]), (HOLD, 1)), .75)      # noqa: E731
    cut = lambda v: min(.75, max(0.0, float(np.median(v[:, 19:120].mean(1) / np.maximum(v[:, 120:215].mean(1), 1)))))       # noqa: E731
    (N0, N1), (M0, M1) = nights(R.PUT), nights(PUT5)
    l0, l1 = m["L 13.5万円"], m["L 13.5万円・余分な費用"]
    A0, B0 = dict(s=0, g=.75, t=.75), dict(s=0, g=.6, t=.6)
    L = [("形 A（4等分）", A0, [N0, yld(R.PUT / 9, 2.0)]), ("5等分（昼の L を足す）", B0, [M0, yld(PUT5 / 9, 2.0), (l0, cut(l0))]), ("形 A（約定が不利）", A0, [N1, yld(R.PUT / 9, 4.0)]), ("5等分（約定が不利）", B0, [M1, yld(PUT5 / 9, 4.0), (l1, cut(l1))]),
         ("参考：5等分で、昼の L の枠を空けておく", B0, [M0, yld(PUT5 / 9, 2.0)]), ("参考：形 A に L 16.9万円を足すだけ（お金は別）", A0, [N0, yld(R.PUT / 9, 2.0), (a, cut(a))]), ("参考：暗号資産の枠を L に取り替え", dict(s=0, g=.75, t=0), [N0, yld(R.PUT / 9, 2.0), (a, cut(a))]),
         ("参考：形 A に B 3＋3 を足すだけ", A0, [N0, yld(R.PUT / 9, 2.0), (m["B 3＋3（ぶれをそろえる）"], cut(m["B 3＋3（ぶれをそろえる）"]))])]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, w, q, dr)) for nm, w, q in L]).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き", r4(cut(l0)), r4(cut(l1)))
    print(O.round(2).to_string())
    x = np.median(a, 0)
    print("月の相関（2019年から）：夜の株", r4(np.corrcoef(x[120:215], N0[0].mean(0)[120:215])[0, 1]), "・高配当", r4(np.corrcoef(x[120:215], yld(R.PUT / 9, 2.0)[0][0][120:215])[0, 1]))
    h, c, u, p, q, b = T.loc["L 買い10＋投信の売り（16.9万円）"], T.loc["L 始値の怪しい株を外す"], T.loc["L 見ていない201〜500位"], O.loc["5等分（昼の L を足す）"], O.loc["5等分（約定が不利）"], O.loc["形 A（約定が不利）"]
    X = [("1. L の t が2.5以上、安定度0.9以上、前半・後半0.5以上", h.t_一九年から >= 2.5 and h.二〇一九年から >= .9 and min(h.二一から二三年, h.二四から二六年) >= .5, f"t {r4(h.t_一九年から)}、" + "・".join(r4(h[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年"))),
         ("2. 始値の怪しい株を外しても0.8以上", c.二〇一九年から >= .8, r4(c.二〇一九年から)),
         ("3. 5等分で2.53以上・窓3.38以上・2019年から3.65以上", p["割り引き十二月"] >= 2.53 and round(p["一位の窓"], 2) >= 3.38 and round(p["二〇一九年から"], 2) >= 3.65, s3(p)),
         ("4. 約定が不利でも、形 A の同じ不利以上", q["割り引き十二月"] >= b["割り引き十二月"], f"{s3(q)}（形 A {r4(b['割り引き十二月'])}）"),
         ("5. 見ていない201〜500位でも t が2以上", u.t_一九年から >= 2, f"t {r4(u.t_一九年から)}（{r4(u.二〇一九年から)}）")]
    pd.DataFrame(X, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in X:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
