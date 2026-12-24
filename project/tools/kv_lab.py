#!/usr/bin/env python3
"""夜に上がりやすい銘柄を、昼だけ空売りする（第121部、2026-12-25）。計画書 research/day_short.md。

使い方
  python3 -I -W ignore project/tools/kv_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = T.F, T.R, T.W, T.K, T.stab, T.r4, T.month, T.HOLD
OUT = os.path.join(HERE, "..", "research", "day_short")
FEE, N3, SHARES, CAP = .0001, 3, 100, 2000                               # 金利と貸株料（1日）、本当の量の銘柄数・株数・値段の上限


def load():
    """S[d]：d 日目の寄りで空売りし、引けで買い戻した時の、寄りの値段に対するもうけ（費用の前）"""
    global S, OY
    T.load()
    O, C, D, Y, py, w = T.O, T.C, T.D, T.Y, T.PY, T.LW
    OY = np.nan_to_num(O / C * Y)
    S = 1 - C / O
    S[(OY <= py - w + .6) | (np.abs(S) > .5)] = np.nan                   # 寄りがストップ安なら売らない
    nxt = np.vstack([O[1:] + D[1:], np.full((1, C.shape[1]), np.nan)])
    k = (Y >= py + w - .6) & np.isfinite(S) & np.isfinite(nxt)           # 引けがストップ高なら、翌朝の寄りで買い戻す
    S[k] = (1 - nxt / O)[k]
    S[:int(np.searchsorted(W.DAY, np.datetime64(K.GOOD)))] = np.nan
    S[K.OFF] = np.nan
    return int(k.sum())


def series(off, n=10, rng=None, real=False):
    D = len(W.DAY)
    r, t, u = np.zeros(D), np.zeros(D), np.zeros(D)
    for k in K.starts(off):
        P = R.group(k)
        j = R.pick(k, P, N3, CAP) if real else R.pick(k, P, n, None, rng)
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
        z = S[np.ix_(d, j)]
        v = OY[np.ix_(d, j)] * SHARES if real else np.full(z.shape, 1 / n)
        r[d] = ((np.nan_to_num(z) - FEE * np.isfinite(z)) * v).sum(1)
        t[d] = np.where(np.isfinite(z), T.TKC[np.ix_(d - 1, j)] * v, 0).sum(1)
        if not real:
            u[d] = np.nan_to_num(S[np.ix_(d, P)] - FEE).mean(1)
    return r, t, u


def run():
    os.makedirs(OUT, exist_ok=True)
    late = load()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    Z = [series(o) for o in range(HOLD)]
    f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    rows = {"寄りと引けの値段そのもの": f(0), "往復0.3ティック不利": f(.3), "往復1ティック不利": f(1), "範囲を全部": pd.DataFrame([K.five(month(u)) for _, _, u in Z]).median()}
    A = pd.DataFrame(rows).T
    A.round(3).to_csv(os.path.join(OUT, "forms.csv"), index_label="約定")
    print(A.round(2).to_string())
    m, tk, u = (np.mean([v[i] for v in Z], 0) for i in range(3))
    d = (Z[0][0] - Z[0][2])[on]
    tt = d.mean() / d.std(ddof=1) * len(d) ** .5
    rng = np.random.default_rng(121)
    fk = [stab(month((lambda v: v[0] - v[1])(series(int(rng.integers(HOLD)), rng=rng)))[120:215]) for _ in range(200)]
    f95 = float(np.quantile(fk, .95))
    print("1日の平均（%）2010〜18年", r4(100 * m[old].mean(), 3), "2019年から", r4(100 * m[on].mean(), 3), "　範囲の平均", r4(100 * u[on].mean(), 3), "　1ティック", r4(100 * tk[on].mean(), 3), "　選び方の差の t", r4(tt), "　でたらめ95%点", r4(f95), "　引けがストップ高で翌朝に買い戻した日（全部の銘柄）", late)
    cut = float(np.clip((m - tk)[old].mean() / (m - tk)[on].mean(), 0, 1)) if (m - tk)[on].mean() > 0 else 0.0
    # 本当の量：100株×3銘柄、往復1ティック不利
    Y = [series(o, real=True) for o in range(HOLD)]
    y1 = np.array([month(r - t) for r, t, _ in Y])
    N4 = np.array([month(R.series(o, lots=R.PUT)[0]) for o in range(HOLD)])
    nz = np.mean([R.series(o)[0] for o in range(HOLD)], 0)
    ncut = float(np.clip(nz[old].mean() / nz[on].mean(), 0, 1))
    B = pd.DataFrame([dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr)), dict(形="＋夜だけの日本株", **F.home(H, N4, ncut, dr=dr)),
                      dict(形="＋夜だけの日本株＋昼の空売り（1ティック不利）", **F.home(H, N4 + y1, T.red_two(N4, y1, ncut, cut), dr=dr)),
                      dict(形="＋夜だけの日本株＋昼の空売り（値段そのもの）", **F.home(H, N4 + np.array([month(r) for r, _, _ in Y]), T.red_two(N4, y1, ncut, cut), dr=dr))]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string())
    worst = [float((r - t).min()) for r, t, _ in Y]
    q = pd.DataFrame([K.five(v) for v in y1]).median()
    print("本当の量だけの安定度（1ティック不利）", {k: r4(v) for k, v in q.items() if k != "一年の平均"}, "　1年の平均（円）", round(12 * np.median(y1[:, 120:215].mean(1))), "　いちばん悪い日（真ん中・いちばん深い）", round(np.median(worst)), round(min(worst)))
    n2, h2 = np.median(N4, 0)[120:215], np.median(y1, 0)[120:215]
    print("連れ動き：夜の形", r4(np.corrcoef(n2, h2)[0, 1]), "　S&P500", r4(np.corrcoef(np.median(H["s"][:, 108:], 0), h2)[0, 1]), "　割り引き", r4(cut))
    yr = pd.DataFrame({nm: [100 * np.median([month(r - q * t)[12 * k:12 * k + 12].sum() for r, t, _ in Z]) for k in range(1, 18)] for nm, q in (("値段そのもの", 0), ("1ティック不利", 1))}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print(yr.round(0).T.to_string())
    a, h = rows["往復1ティック不利"], B.iloc[2]
    G = [("1. 1ティック不利で★の決まり", a.二〇一九年から >= 1 and min(a.二一から二三年, a.二四から二六年) >= .5 and a.二〇一九年から > f95, "・".join(r4(v) for v in (a.二〇一九年から, a.二一から二三年, a.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 選び方の差の t が3以上", tt >= 3, r4(tt)), ("3. 1ティック不利で、2010〜18年でも0.5以上", a.二〇一〇から一八年 >= .5, r4(a.二〇一〇から一八年)),
         ("4. 足して2.32以上・窓3.38以上", h.割り引き十二月 >= 2.32 and h.一位の窓 >= 3.38, f"{r4(h.割り引き十二月)}・{r4(h.一位の窓)}"),
         ("5. いちばん悪い日が−10万円より浅い", np.median(worst) > -100_000, f"{np.median(worst):,.0f}円")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
