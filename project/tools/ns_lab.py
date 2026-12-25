#!/usr/bin/env python3
"""朝の寄り付きで大きく下げた株を、寄りで買って、その日の引けで売る（第140部、2026-12-25）。計画書 research/open_drop.md。

使い方
  python3 -I -W ignore project/tools/ns_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T0                                                      # noqa: E402
import ks_lab as F                                                       # noqa: E402
R, W, K, stab, r4, month, red, FIVE, HOLD = F.R, F.W, F.K, F.stab, F.r4, F.month, F.red, F.FIVE, F.HOLD
OUT = os.path.join(HERE, "..", "research", "open_drop")
TOP, LOW, HIGH, SLOT, EACH, XS = 500, 500, 1500, 3, 150_000, (.02, .03, .04, .05, .07)


def picks(x):
    """日ごとの、3枠の平均の成績（費用の前、割合）、ティックの割合、範囲全体の平均との差、選んだ銘柄"""
    C1 = np.vstack([np.full((1, T0.C.shape[1]), np.nan), T0.C[:-1]])
    gap = (T0.O + T0.D) / C1 - 1
    D = len(W.DAY)
    r, t, df, n, bk = np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D), []
    for k in K.starts(0):
        P = W.ORD[k][:TOP]
        y = W.YEN[k - 1, P]
        P = P[(y >= LOW) & (y <= HIGH)]
        for d in range(k, min(k + HOLD, D)):
            g, z = gap[d, P], T0.X[d, P]
            ok = np.isfinite(g) & np.isfinite(z)
            c = np.flatnonzero(ok & (g <= -x))
            if not len(c):
                continue
            c = c[np.argsort(g[c], kind="stable")[:SLOT]]
            r[d], t[d], n[d] = z[c].sum() / SLOT, W.TICK[d - 1, P[c]].sum() / SLOT, len(c)
            df[d] = (z[c] - z[ok].mean()).sum() / SLOT
            bk += [(d, P[i], g[i], z[i]) for i in c]
    return r, t, df, n, bk


def total(H, q, parts, dr):
    """国内FX の2つ＋S&P500・金（q の重さ）＋parts（20通り×216か月の円、割り引き）"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    ww = dict(b=1, e=1, s=q["s"], g=q["g"], t=q["t"])
    L = {k: v * H[k][i][:, 108:] for k, v in ww.items() if v}
    x = sum(L.values()) + sum(p[j][:, 120:215] for p, _ in parts)
    y = sum(red(v, c5[k]) for k, v in L.items()) + sum(red(p[j][:, 120:215], c) for p, c in parts)
    dd = sum(ww[k] * dec[k] for k in ww) + sum(p[j][:, 215] for p, _ in parts)
    a = y[dr[0][:, None], dr[1]].sum(1)
    f = np.maximum.accumulate(np.maximum(np.cumsum(x, 1), 0), 1) - np.cumsum(x, 1)
    return dict(一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]),
                割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 割り引き一年=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの見込み=100 * (a < 0).mean(), 一番深い月末=np.median(f.max(1)))


def cut(r):
    """割り引き：2010〜18年の平均 ÷ 2019年からの平均（0〜1）"""
    on, old = r[(W.M >= 120) & (W.M < 215)].mean(), r[(W.M >= 19) & (W.M < 120)].mean()
    return float(np.clip(old / on, 0, 1)) if on > 0 else 0.0


def run():
    os.makedirs(OUT, exist_ok=True)
    T0.load()
    old, on = (W.M >= 12) & (W.M < 120), (W.M >= 120) & (W.M < 215)
    A = []
    Z = {x: picks(x) for x in XS}
    for x, (r, t, df, n, bk) in Z.items():
        for nm, w, a, b in (("2010〜18年", old, 12, 120), ("2019年から", on, 120, 215)):
            m = n[w].sum()
            e = [stab(month(r - f * t)[a:b]) for f in (0, 1, 2)]
            v = df[w][n[w] > 0]
            A.append(dict(x=f"{100 * x:.0f}%", 期間=nm, 売買の数=int(m), 売買のある日の割合=100 * (n[w] > 0).mean(), 一回の平均=100 * r[w].sum() * SLOT / m, 一ティックの後=100 * (r - t)[w].sum() * SLOT / m, 勝ち=100 * np.mean([q[3] > 0 for q in bk if w[q[0]]]),
                          範囲との差=100 * df[w].sum() * SLOT / m, 差のt=v.mean() / v.std(ddof=1) * len(v) ** .5, 安定度_費用なし=e[0], 安定度_1ティック=e[1], 安定度_2ティック=e[2], 一年の円=(r - t)[w].sum() * SLOT * EACH / ((b - a) / 12)))
    B = pd.DataFrame(A)
    B.round(3).to_csv(os.path.join(OUT, "grid.csv"), index=False)
    print(B.round(2).to_string(index=False))
    u = B[B.期間 == "2010〜18年"].set_index("x")["安定度_1ティック"]
    x = XS[int(np.argmax(u.to_numpy()))]
    r, t, df, n, bk = Z[x]
    e = B[(B.x == f"{100 * x:.0f}%") & (B.期間 == "2019年から")].iloc[0]
    m1 = month(r - t)
    h1, h2, wn = stab(m1[144:180]), stab(m1[180:215]), stab(m1[173:215])
    print("2010〜18年で選んだ x：", f"{100 * x:.0f}%", "　2021〜23年", r4(h1), "　2024〜26年", r4(h2), "　1位と同じ窓", r4(wn))
    Q = pd.DataFrame({f"{100 * a:.0f}%": [month(Z[a][0] - Z[a][1])[12 * y:12 * y + 12].sum() * SLOT * EACH for y in range(1, 18)] for a in XS}, index=range(2010, 2027)).round(-2).astype(int)
    Q.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごとの円（3枠×15万円、1ティックの後）\n" + Q.T.to_string())
    pd.DataFrame([dict(日=str(W.DAY[d]), 銘柄=str(K.CODE[j]), 名前=str(K.NAME[j]), 寄りの下げ=100 * g, 寄りから引け=100 * z) for d, j, g, z in bk[-60:]]).round(2).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    H, dr = np.load(ARG[1]), F.draws()
    day = np.tile(month((r - t) * SLOT * EACH), (HOLD, 1))
    c = cut(r - t)
    half = dict(s=.5, g=.5, t=0.0)
    night = np.array([month(R.series(o, lots=450_000)[0]) for o in range(HOLD)]) if e.安定度_1ティック > 0 else None
    G2 = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    d1 = total(H, half, [(day, c)], dr)
    G2 += [dict(形="FX の2つ＋S&P500・金＋朝の下げ買い45万円", **d1)]
    d2 = dict(割り引き十二月=np.nan, 一位の窓=np.nan)
    if night is not None:
        G2 += [dict(形="FX の2つ＋S&P500・金＋夜だけの日本株45万円", **total(H, half, [(night, .748)], dr))]
        d2 = total(H, half, [(day, c), (night, .748)], dr)
        G2 += [dict(形="FX の2つ＋S&P500・金＋同じ45万円を朝と夜に使う", **d2)]
    V = pd.DataFrame(G2).set_index("形")
    V.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き", r4(c), "\n" + V.round(2).T.to_string())
    G = [("1. 1ティックの後、2019年から1.0以上・21〜23年と24〜26年が0.5以上", e.安定度_1ティック >= 1 and min(h1, h2) >= .5, f"{r4(e.安定度_1ティック)}・{r4(h1)}・{r4(h2)}"), ("2. 2ティックでも0.5以上", e.安定度_2ティック >= .5, r4(e.安定度_2ティック)),
         ("3. 範囲の平均との差の t が3以上", e.差のt >= 3, r4(e.差のt)), ("4. いまの1位の現物を替えて、1.887以上・窓2.88以上", d1["割り引き十二月"] >= 1.887 and d1["一位の窓"] >= 2.88, f"{r4(d1['割り引き十二月'])}・{r4(d1['一位の窓'])}"),
         ("5. 朝と夜の両方に使って、2.32以上・窓3.38以上", d2["割り引き十二月"] >= 2.32 and round(d2["一位の窓"], 2) >= 3.38, f"{r4(d2['割り引き十二月'])}・{r4(d2['一位の窓'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
