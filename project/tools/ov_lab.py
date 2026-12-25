#!/usr/bin/env python3
"""米国の業種の動き → 次の日の日本の大型株の昼（第157部、2026-12-25）。計画書 research/us_lead.md。

使い方
  python3 -I -W ignore project/tools/ov_lab.py look|run <kn の npz> <sv の npz> <kw の npz> <米国の日足の置き場>
    look：2018年12月までだけで形を比べる、run：2019年からの確かめ
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "look", *ARG[:3]]
import ok_lab as A                                                       # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "us_lead")
SEC = "XLB XLE XLF XLI XLK XLP XLU XLV XLY SMH XBI GDX XOP KRE IYT XHB".split()
LOOK, RIDGE, FEE = 500, 50.0, .0001
MAIN = dict(n=3, pmax=1500, yen=100_000)
s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731


def us():
    """日ごと：前の東京の引けの後に終わった米国の取引の、業種別の上がり方（16個の平均を引く）"""
    U = np.zeros((len(DAY), len(SEC)))
    for a, s in enumerate(SEC):
        z = np.load(os.path.join(ARG[3], s + ".npz"))
        d, c = z["t"].astype("datetime64[D]"), np.r_[0, np.cumsum(np.r_[0, np.diff(np.log(z["v"][2]))])]
        U[:, a] = c[np.searchsorted(d, DAY, "left")] - c[np.searchsorted(d, np.r_[DAY[0], DAY[:-1]], "left")]
    return U - U.mean(1, keepdims=True)


def ready(end=None):
    global DAY, U, X, N, CC, YEN, SH, SAME, END, S0
    A.load()
    DAY = W.DAY.astype("datetime64[D]")
    U = us()
    X, N, YEN = K.X.copy(), K.N, J.T.Y
    END = len(DAY) if end is None else int(np.searchsorted(DAY, np.datetime64(end)))
    X[END:] = np.nan
    CC = (1 + N) * (1 + X) - 1
    SH = pd.DataFrame(np.nan_to_num(K.V) / np.where(YEN > 0, YEN, np.nan)).rolling(60, min_periods=30).mean().to_numpy()      # 1日の株数のめやす
    a = np.load(ARG[0])
    O, C = a["O"].astype(float), a["C"].astype(float)
    SAME = np.zeros(O.shape, bool)
    SAME[1:] = np.abs(O[1:] / C[:-1] - 1) < 1e-7                         # 始値が前の終値とちょうど同じ
    S0 = int(np.searchsorted(DAY, np.datetime64("2010-07-01")))


def signals(off=0, top=(0, 200), look=LOOK, norm=True, sec=None):
    out = {}
    V = U if sec is None else U[:, sec]
    for k in range(S0 + off, END - 1, HOLD):
        P = J.order(k)[top[0]:top[1]]
        d = np.arange(k - min(look, k - 60), k)
        mu, sd = V[d].mean(0), V[d].std(0)
        Z = (V[d] - mu) / sd
        Y = np.nan_to_num(np.clip(CC[d][:, P], -.1, .1))
        Y = Y - Y.mean(1, keepdims=True)
        Y = Y - Y.mean(0)
        if norm:
            Y = Y / np.maximum(Y.std(0), 1e-4)
        B = np.linalg.solve(Z.T @ Z + RIDGE * np.eye(Z.shape[1]), Z.T @ Y)
        for i in range(k, min(k + HOLD, END)):
            if np.abs(U[i]).sum():
                out[i] = (P, ((V[i] - mu) / sd) @ B)
    return out


def play(sig, n=3, pmax=1500, yen=100_000, fee=FEE, imp=1.0, sides=(1, -1), clean=False, rng=None, book=None):
    """日ごとの円。寄成で買い n・売り n、引成で閉じる。100株単位"""
    r = np.zeros(len(DAY))
    for i, (P, s) in sig.items():
        px = YEN[i - 1, P]
        ok = np.isfinite(X[i, P]) & (px > 0) & (px <= pmax)                   # 株価0円：分割の記録が壊れている銘柄（結果を見た後に気付いて外した）
        if clean:
            ok &= ~SAME[i, P]
        P1, s1, p1 = P[ok], s[ok], px[ok]
        if len(P1) < 4 * n:
            continue
        o = np.argsort(-s1, kind="stable") if rng is None else rng.permutation(len(s1))
        for sd in sides:
            j = o[:n] if sd > 0 else o[-n:]
            q = np.maximum(1, np.round(yen / (100 * p1[j]))) * 100
            a, m = q * p1[j], P1[j]
            tick = np.nan_to_num(W.TICK[i - 1, m]) * p1[j]
            gain = sd * a * X[i, m]
            if sd < 0 and i + 1 < END:                                   # ストップ高で引けて買い戻せない → 次の朝の寄りで買い戻す
                gain -= a * np.where(J.T.CANBUY[i, m], 0, np.nan_to_num(N[i + 1, m]))
            r[i] += gain.sum() - fee * a.sum() - imp * (q * tick * np.exp(7.581 - .704 * np.log(np.maximum(np.nan_to_num(SH[i - 1, m]), 1e4)))).sum()
            if book is not None:
                book.append((i, sd, m, q, p1[j], gain))
    return r


def look():
    ready("2019-01-01")
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for top, lk, nm in (((0, 200), 500, True), ((0, 200), 500, False), ((0, 200), 1000, False), ((0, 300), 500, True), ((0, 500), 500, False)):
        g = signals(0, top, lk, nm)
        for n, p, y in ((5, 1500, 100_000), (3, 1500, 100_000), (2, 1500, 100_000), (3, 1000, 80_000)):
            v, c = (Q.month(play(g, n, p, y, clean=c))[19:120] for c in (False, True))
            rows.append(dict(範囲=f"{top[0] + 1}〜{top[1]}位", 日数=lk, ばらつきで割る=nm, 銘柄=f"{n}＋{n}", 株価の上限=p, 一銘柄=y, 安定度=stab(v), 始値の怪しい株を外す=stab(c), 一年の万円=v.mean() * 12 / 1e4))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "look.csv"), index=False)
    print(T.round(2).to_string(index=False))


def job(o):
    g, h = signals(o), signals(o, (200, 500))
    q = dict(本命=play(g), 始値の怪しい株を外す=play(g, clean=True), 費用を重く=play(g, fee=.0003, imp=2.0), 五つずつ=play(g, 5), 二つずつ=play(g, 2), 買いだけ=play(g, sides=(1,)), 売りだけ=play(g, sides=(-1,)), 見ていない201から500位=play(h))
    return q


def fake(a):
    g = signals(a % HOLD)
    return [Q.month(play(g, rng=np.random.default_rng(15700 + a * 10 + w))) for w in range(10)]


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    with mp.get_context("fork").Pool(4) as p:
        Z = p.map(job, range(HOLD), chunksize=1)
        fk = np.array([v for q in p.map(fake, range(20), chunksize=1) for v in q])
    D = {k: np.array([z[k] for z in Z]) for k in Z[0]}
    m = {k: np.array([Q.month(r) for r in v]) for k, v in D.items()}
    late = (W.M >= 120) & (W.M < 215)
    med = lambda f, v: float(np.median([f(x) for x in v]))               # noqa: E731
    rows = []
    for k, v in m.items():
        rows.append(dict(形=k, t_一九年から=med(lambda r: tval(r[late & (r != 0)]), D[k]), 二〇一九年から=med(lambda x: stab(x[120:215]), v), 二一から二三年=med(lambda x: stab(x[144:180]), v), 二四から二六年=med(lambda x: stab(x[180:215]), v),
                         一位の窓=med(lambda x: stab(x[173:215]), v), 二〇一〇から一八年=med(lambda x: stab(x[19:120]), v), 一年の万円=med(lambda x: x[120:215].mean() * 12 / 1e4, v), 一八年までの一年の万円=med(lambda x: x[19:120].mean() * 12 / 1e4, v),
                         悪い日=med(lambda r: r[late].min(), D[k]), 悪い月=med(lambda x: x[120:215].min(), v), 十二月=med(lambda x: x[215], v)))
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(T.round(2).to_string())
    f95 = float(np.quantile([stab(v[120:215]) for v in fk], .95))
    yr = pd.DataFrame({k: {y: np.median(m[k][:, 12 * (y - 2009):12 * (y - 2009) + 12].sum(1)) for y in range(2011, 2027)} for k in ("本命", "買いだけ", "売りだけ", "見ていない201から500位")})
    yr.round(-2).to_csv(os.path.join(OUT, "years.csv"))
    print("でたらめの95%点", r4(f95), "　年ごとの円（本命）", {y: int(v) for y, v in yr.本命.round(-2).items()})
    H, dr = np.load(ARG[1]), F.draws()
    G = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    N0, N1 = (np.array([Q.month(a) for a, *_ in G]), .748), (np.array([Q.month(a - b) for a, b, *_ in G]), .597)
    Y = {t: (np.tile(Q.month(A.leg(3, 0, one=R.PUT / 9, times=t)[0]), (HOLD, 1)), .75) for t in (2.0, 4.0)}
    cut = lambda v: min(.75, max(0.0, float(np.median(v[:, 19:120].mean(1) / np.maximum(v[:, 120:215].mean(1), 1)))))       # noqa: E731
    a, b = (m["本命"], cut(m["本命"])), (m["費用を重く"], cut(m["費用を重く"]))
    A0, B0 = dict(s=0, g=.75, t=.75), dict(s=0, g=.75, t=0)
    L = [("形 A", A0, [N0, Y[2.0]]), ("暗号資産の枠を、昼の売り買いに取り替え", B0, [N0, Y[2.0], a]), ("同じ、費用を重く", B0, [N0, Y[2.0], b]), ("形 A に足すだけ（お金は別に用意）", A0, [N0, Y[2.0], a]),
         ("形 A（夜1ティック・高配当4ティック不利）", A0, [N1, Y[4.0]]), ("取り替え（同じ不利＋費用を重く）", B0, [N1, Y[4.0], b]), ("夜の株なし：FX・金・高配当・昼の売り買い", B0, [Y[2.0], a])]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, w, p, dr)) for nm, w, p in L]).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き", r4(a[1]), r4(b[1]))
    print(O.round(2).to_string())
    x = np.median(m["本命"], 0)
    print("月の相関（2019年から）：夜の株", r4(np.corrcoef(x[120:215], N0[0].mean(0)[120:215])[0, 1]), "・高配当", r4(np.corrcoef(x[120:215], Y[2.0][0][0][120:215])[0, 1]))
    h, c, u, p, q = T.loc["本命"], T.loc["始値の怪しい株を外す"], T.loc["見ていない201から500位"], O.loc["暗号資産の枠を、昼の売り買いに取り替え"], O.loc["同じ、費用を重く"]
    V = [("1. 本命の t が3以上、安定度1.0以上、前半・後半0.5以上", h.t_一九年から >= 3 and h.二〇一九年から >= 1 and min(h.二一から二三年, h.二四から二六年) >= .5, f"t {r4(h.t_一九年から)}、" + "・".join(r4(h[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年"))),
         ("2. 始値の怪しい株を外しても1.0以上", c.二〇一九年から >= 1, r4(c.二〇一九年から)),
         ("3. 見ていない201〜500位でも t が2以上", u.t_一九年から >= 2, f"t {r4(u.t_一九年から)}（{r4(u.二〇一九年から)}）"),
         ("4. でたらめの95%点より上", h.二〇一九年から > f95, f"{r4(h.二〇一九年から)} と {r4(f95)}"),
         ("5. 取り替えて2.53以上・窓3.38以上・2019年から3.65以上", p["割り引き十二月"] >= 2.53 and round(p["一位の窓"], 2) >= 3.38 and round(p["二〇一九年から"], 2) >= 3.65, s3(p)),
         ("6. 費用を重くしても2.43を下回らない", q["割り引き十二月"] >= 2.43, s3(q))]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(look=look, run=run)[CMD]()
