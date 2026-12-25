#!/usr/bin/env python3
"""米国株が大きく上げた朝は、夜だけの日本株を売らずに持ち続ける（第141部、2026-12-25）。計画書 research/keep_day.md。

使い方
  python3 -I -W ignore project/tools/nt_lab.py run <kn の npz> <sv の npz> <kw の npz> <S&P500 の日足の json> <日経平均の日足の json>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import la_lab as A                                                       # noqa: E402
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T0                                                      # noqa: E402
F, R, W, K = A.F, A.R, A.W, A.K
stab, r4, month, HOLD = F.stab, F.r4, F.month, F.HOLD
OUT = os.path.join(HERE, "..", "research", "keep_day")
XS, N10, LOTS, CAP = (.005, .01, .015, .02), 10, R.PUT, .748


def daily(path):
    r = json.load(open(path))["chart"]["result"][0]
    c = np.array([np.nan if v is None else v for v in r["indicators"]["quote"][0]["close"]], float)
    d = (np.array(r["timestamp"]) // 86400).astype(int)                  # 米国は14時30分（世界標準時）の始まりなので、日付はそのまま
    k = np.isfinite(c)
    return d[k], c[k]


def signal():
    """朝7時に分かる、東証の前の引けのあとに終わった S&P500 の取引日ぶんの上がり"""
    d, c = daily(ARG[3])
    J = W.DAY.astype("datetime64[D]").astype(int)
    last = c[np.maximum(np.searchsorted(d, J, side="left") - 1, 0)]      # 日付が J より前の、いちばん新しい米国の終値
    s = np.full(len(J), np.nan)
    s[1:] = last[1:] / last[:-1] - 1
    return s


def form(off, sig, x, group=None, n=N10):
    """円の成績（夜＋持ち続けた昼）、1ティックの円、持ち続けた日の昼の平均（割合）、売った回数"""
    D = len(W.DAY)
    r, t, day, sold = np.zeros(D), np.zeros(D), np.full(D, np.nan), np.zeros(D)
    for k in K.starts(off):
        P = (group or R.group)(k)
        if len(P) < n:
            continue
        one = LOTS / n
        j = R.pick(k, P, n, one)
        if len(j) < n:
            continue
        q = np.minimum(np.floor(one / W.YEN[k - 1, j]), 99)
        end = min(k + HOLD, D - 1)
        for d in range(k + 1, end + 1):
            z, y = W.N[d, j], R.LAST[d - 1, j] * q
            r[d] += np.nansum(z * y)
            keep = d < end and np.isfinite(sig[d]) and sig[d] >= x
            if keep:                                                     # 売らない：寄り → 引けの動きをそのまま受ける
                h = T0.X[d, j]
                r[d] += np.nansum(h * y * (1 + np.nan_to_num(z)))
                day[d] = np.nanmean(h) if np.isfinite(h).any() else np.nan
            else:
                t[d] += np.where(np.isfinite(z), W.TK[d, j] * y, 0).sum()
                sold[d] = 1
    return r, t, day, sold


def tval(v):
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    T0.load()
    sig = signal()
    H, dr = np.load(ARG[1]), F.draws()
    old, on = (W.M >= 12) & (W.M < 120), (W.M >= 120) & (W.M < 215)
    h1, h2 = (W.M >= 120) & (W.M < 168), (W.M >= 168) & (W.M < 215)
    Z = {x: [form(o, sig, x) for o in range(HOLD)] for x in (9.0, *XS)}  # 9.0 は土台（いつも売る）
    A1, five = [], {}
    for x, v in Z.items():
        f = {c: pd.DataFrame([K.five(month(r - c * t)) for r, t, *_ in v]).median() for c in (0, 1)}
        five[x] = f
        day = np.nanmean([q[2] for q in v], 0)
        A1.append(dict(x="土台（いつも売る）" if x > 1 else f"{100 * x:.1f}%", 安定度_一八年まで=f[0].二〇一〇から一八年, 安定度_一九年から=f[0].二〇一九年から, 窓=f[0].一位の窓, 一ティック不利_一九年から=f[1].二〇一九年から, 一年の円_一九年から=np.mean([r[on].sum() for r, *_ in v]) / 95 * 12,
                       持ち続けた日の割合=100 * np.isfinite(day[on]).mean(), 昼の平均_一八年まで=100 * np.nanmean(day[old]) if x < 1 else np.nan, 昼の平均_一九年から=100 * np.nanmean(day[on]) if x < 1 else np.nan, t_一八年まで=tval(day[old]) if x < 1 else np.nan, t_一九年から=tval(day[on]) if x < 1 else np.nan,
                       一年に売る日=np.mean([q[3][on].sum() for q in v]) / 95 * 12))
    B = pd.DataFrame(A1).set_index("x")
    B.round(3).to_csv(os.path.join(OUT, "grid.csv"))
    print(B.round(2).T.to_string())
    x = XS[int(np.argmax([five[a][0].二〇一〇から一八年 for a in XS]))]
    print("2010〜18年で選んだ x：", f"{100 * x:.1f}%")
    # 参考：合図の段ごとの昼、その日の日経平均の動きごとの夜
    J = {o: {k: R.pick(k, R.group(k), N10, LOTS / N10) for k in K.starts(o)} for o in (0, 5, 10, 15)}
    ed = [-9, -.015, -.005, .005, .015, 9]
    d_, c_ = daily(ARG[4])
    nk = np.full(len(W.DAY), np.nan)
    at = np.searchsorted(d_, W.DAY.astype("datetime64[D]").astype(int))
    ok = (at < len(d_)) & (d_[np.minimum(at, len(d_) - 1)] == W.DAY.astype("datetime64[D]").astype(int))
    px = np.where(ok, c_[np.minimum(at, len(c_) - 1)], np.nan)
    nk[1:] = px[1:] / px[:-1] - 1
    dayx, nite = (np.full((4, len(W.DAY)), np.nan) for _ in range(2))
    for i, o in enumerate(J):
        for k, j in J[o].items():
            for d in range(k + 1, min(k + HOLD, len(W.DAY) - 1) + 1):
                dayx[i, d], nite[i, d] = np.nanmean(np.nan_to_num(T0.X[d, j])), np.nanmean(np.nan_to_num(W.N[d, j]))
    dayx, nite = dayx.mean(0), nite.mean(0)
    pre = np.r_[np.nan, nk[:-1]]
    C = []
    for nm, s, v in (("米国の夜の動き → その日の昼", sig, dayx), ("日経平均のその日の動き → その夜", pre, nite)):
        for a, b in zip(ed[:-1], ed[1:]):
            for pn, w in (("2010〜18年", old), ("2019年から", on)):
                u = v[w & (s >= a) & (s < b)]
                C.append(dict(合図=nm, 段=f"{100 * max(a, -.99):.1f}〜{100 * min(b, .99):.1f}%", 期間=pn, 日数=len(u), 平均=100 * np.nanmean(u), t=tval(u)))
    C = pd.DataFrame(C)
    C.round(3).to_csv(os.path.join(OUT, "steps.csv"), index=False)
    print(C.pivot_table(index=["合図", "段"], columns="期間", values=["日数", "平均", "t"], sort=False).round(2).to_string())
    # 組み合わせ
    v, b0 = Z[x], Z[9.0]
    day = np.nanmean([q[2] for q in v], 0)
    T = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    res = {}
    for nm, q in (("土台（第118部）", b0), (f"米国が{100 * x:.1f}%以上の朝は持ち続ける", v)):
        for c in (0, 1):
            m = np.mean([r - c * t for r, t, *_ in q], 0)
            own = float(np.clip(m[old].mean() / m[on].mean(), 0, 1)) if m[on].mean() > 0 else 0.0
            cut = min(own, CAP if c == 0 else .597)
            res[nm, c] = F.home(H, np.array([month(r - c * t) for r, t, *_ in q]), cut, .75, dr)
            T.append(dict(形=nm + ("" if c == 0 else "、1ティック不利"), 割り引き=cut, **res[nm, c]))
    T = pd.DataFrame(T).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(T.round(2).T.to_string())
    deep = [form(o, sig, x, A.group(A.DEEP)) for o in range(HOLD)]
    dd = np.nanmean([q[2] for q in deep], 0)
    base, new = five[9.0][0], five[x][0]
    y, y1 = res[f"米国が{100 * x:.1f}%以上の朝は持ち続ける", 0], res[f"米国が{100 * x:.1f}%以上の朝は持ち続ける", 1]
    G = [("1. 持ち続けた日の昼が、2019年からでプラス・t が3以上、2019〜22年と2023〜26年の両方でプラス", tval(day[on]) >= 3 and min(np.nanmean(day[h1]), np.nanmean(day[h2])) > 0, f"{100 * np.nanmean(day[on]):.3f}%・t {r4(tval(day[on]))}（{100 * np.nanmean(day[h1]):.3f}%・{100 * np.nanmean(day[h2]):.3f}%）"),
         ("2. 夜の日本株だけの安定度が、2019年からで＋0.1以上・窓でも土台以上", new.二〇一九年から >= base.二〇一九年から + .1 and new.一位の窓 >= base.一位の窓, f"{r4(new.二〇一九年から)}・{r4(new.一位の窓)}（土台 {r4(base.二〇一九年から)}・{r4(base.一位の窓)}）"),
         ("3. いまの1位に足して、2.32以上・窓3.38以上", y["割り引き十二月"] >= 2.32 and round(y["一位の窓"], 2) >= 3.38, f"{r4(y['割り引き十二月'])}・{r4(y['一位の窓'])}"),
         ("4. 見ていない2001〜3000位でも、持ち続けた日の昼の t が3以上", tval(dd[on]) >= 3, f"{100 * np.nanmean(dd[on]):.3f}%・t {r4(tval(dd[on]))}"),
         ("5. 1ティック不利でも、土台（1.89・3.07）以上", round(y1["割り引き十二月"], 2) >= 1.89 and round(y1["一位の窓"], 2) >= 3.07, f"{r4(y1['割り引き十二月'])}・{r4(y1['一位の窓'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
