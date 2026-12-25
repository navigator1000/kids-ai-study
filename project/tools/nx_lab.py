#!/usr/bin/env python3
"""米国株が大きく下げた朝は、夜だけの日本株を売らずに持ち続ける（第143部、2026-12-25）。計画書 research/keep_fall.md。

使い方
  python3 -I -W ignore project/tools/nx_lab.py run <kn の npz> <sv の npz> <kw の npz> <S&P500 の日足の json> <アジアの指数の日足の json の置き場>
  python3 -I -W ignore project/tools/nx_lab.py etf <同じ3つ> <S&P500 の日足の json> <投信の日足の json の置き場>        第144部（計画書 research/keep_fall2.md）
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
import nd_lab as G9                                                      # noqa: E402
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T0                                                      # noqa: E402
A, F, R, W, K = G9.A, G9.A.F, G9.A.R, G9.A.W, G9.A.K
stab, r4, month, HOLD = F.stab, F.r4, F.month, F.HOLD
OUT = os.path.join(HERE, "..", "research", "keep_fall")
XS, CAP, N10 = (.005, .01, .015, .02, .025), (.748, .597), 10


def yahoo(path):
    """日付（その市場の現地）・始値・終値"""
    r = json.load(open(path))["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    o, c = (np.array([np.nan if v is None else v for v in q[k]], float) for k in ("open", "close"))
    d = ((np.array(r["timestamp"]) + r["meta"]["gmtoffset"]) // 86400).astype(int)
    k = np.isfinite(c)
    return d[k], o[k], c[k]


def signal(J, us):
    """J（現地の日付）の朝に分かる、前の営業日より後に終わった S&P500 の動きの合計"""
    d, _, c = us
    last = c[np.maximum(np.searchsorted(d, J, side="left") - 1, 0)]
    return np.r_[np.nan, last[1:] / last[:-1] - 1]


def legs(group, dayr):
    """20通りの、夜の円・持ち続けた時の昼の円・1ティックの円・持ち続けてよい日（組の替わる日は×）・昼の平均（割合）"""
    D, out = len(W.DAY), []
    R.group = group
    for off in range(HOLD):
        r, h, t, can, avg = np.zeros(D), np.zeros(D), np.zeros(D), np.zeros(D, bool), np.full(D, np.nan)
        for k in K.starts(off):
            P = group(k)
            one = R.PUT / N10
            j = R.pick(k, P, N10, one) if len(P) >= N10 else []
            if len(j) < N10:
                continue
            q = np.minimum(np.floor(one / W.YEN[k - 1, j]), 99)
            d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
            z = W.N[np.ix_(d, j)]
            y = R.LAST[np.ix_(d - 1, j)] * q
            x = dayr[np.ix_(d, j)]
            r[d], t[d] = (np.nan_to_num(z) * y).sum(1), np.where(np.isfinite(z), W.TK[np.ix_(d, j)] * y, 0).sum(1)
            h[d] = (np.nan_to_num(x) * y * (1 + np.nan_to_num(z))).sum(1)
            avg[d] = np.nan_to_num(x).mean(1)
            can[d[:-1]] = True
        out.append((r, h, t, can, avg))
    R.group = A.BASE
    return out


def tval(v):
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5) if len(v) > 2 else np.nan


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    T0.load()
    W.DEEP = 3000
    dayr = T0.C / T0.O - 1
    dayr[np.abs(dayr) > .5] = np.nan
    dayr[K.OFF] = np.nan
    us = yahoo(ARG[3])
    sig = signal(W.DAY.astype("datetime64[D]").astype(int), us)
    H, dr = np.load(ARG[1]), F.draws()
    old, on = (W.M >= 19) & (W.M < 120), (W.M >= 120) & (W.M < 215)
    L = legs(A.BASE, dayr)

    def made(m, c=0, L=L):
        return [r + h * (m & can) - c * t * ~(m & can) for r, h, t, can, _ in L]

    def med(Z):
        return pd.DataFrame([K.five(month(z)) for z in Z]).median()
    no = np.zeros(len(W.DAY), bool)
    M = {"土台（毎朝売る）": no, **{f"{100 * x:.1f}%以上の下げ": np.nan_to_num(sig) <= -x for x in XS}}
    rows = []
    for nm, m in M.items():
        a, b = med(made(m)), med(made(m, 1))
        u = np.nanmean([np.where(can, v, np.nan) for *_, can, v in L], 0)
        rows.append(dict(形=nm, 安定度_一八年まで=a.二〇一〇から一八年, 安定度_一九年から=a.二〇一九年から, 窓=a.一位の窓, 一ティック不利_一九年から=b.二〇一九年から, 一年の円_一九年から=np.mean([z[on].sum() for z in made(m)]) / 95 * 12, いちばん悪い日=min(np.median(made(m), 0)),
                         持ち続けた日_一年=m[on].sum() / 95 * 12, 昼の平均_一八年まで=100 * np.nanmean(u[old & m]) if m.any() else np.nan, 昼の平均_一九年から=100 * np.nanmean(u[on & m]) if m.any() else np.nan, t_一八年まで=tval(u[old & m]) if m.any() else np.nan, t_一九年から=tval(u[on & m]) if m.any() else np.nan))
    B = pd.DataFrame(rows).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "grid.csv"))
    print(B.round(2).T.to_string())
    x = XS[int(np.argmax(B["安定度_一八年まで"].to_numpy()[1:]))]
    nm = f"{100 * x:.1f}%以上の下げ"
    m = M[nm]
    print("2010〜18年で選んだ境目：", f"{100 * x:.1f}%")
    T, res = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))], {}
    for a, k in (("土台（第118部）", no), (nm + "は持ち続ける", m)):
        for c in (0, 1):
            Z = made(k, c)
            u = np.mean(Z, 0)
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)), CAP[c])
            res[a, c] = F.home(H, np.array([month(z) for z in Z]), cut, .75, dr)
            T.append(dict(形=a + ("" if c == 0 else "、1ティック不利"), 割り引き=cut, **res[a, c]))
    T = pd.DataFrame(T).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(T.round(2).T.to_string())
    # 4. 見ていない指数
    I = []
    for f, ja, a, b in (("N225", "日経平均 1990〜2009年", "1990-01-01", "2010-01-01"), ("HSI", "香港 1993年〜", "1993-01-01", "2026-12-01"), ("KS11", "韓国 1997年〜", "1997-01-01", "2026-12-01"), ("TWII", "台湾 1997年7月〜", "1997-07-02", "2026-12-01"), ("N225", "（参考）日経平均 2010年〜", "2010-01-01", "2026-12-01")):
        d, o, c = yahoo(os.path.join(ARG[4], f + ".json"))
        s = signal(d, us)
        w = (d >= np.datetime64(a).astype(int)) & (d < np.datetime64(b).astype(int)) & np.isfinite(o) & (o > 0)
        v = c / np.where(o > 0, o, np.nan) - 1
        w &= np.abs(v) < .3
        for y in XS:
            u, e = v[w & (s <= -y)], v[w & (s > -y)]
            I.append(dict(指数=ja, 境目=f"{100 * y:.1f}%", 日数=len(u), 下げた朝の寄りから引け=100 * u.mean(), t=tval(u), ほかの日=100 * e.mean()))
    I = pd.DataFrame(I)
    I.round(3).to_csv(os.path.join(OUT, "indices.csv"), index=False)
    print(I.pivot_table(index="指数", columns="境目", values=["日数", "下げた朝の寄りから引け", "t"], sort=False).round(2).to_string())
    q = I[(I.境目 == f"{100 * x:.1f}%") & ~I.指数.str.startswith("（参考）")]
    # 5. 見ていない3つの範囲
    gr = []
    for g, f in G9.GROUPS.items():
        if g[0] not in "ABC":
            continue
        S = legs(f, dayr)
        u = np.nanmean([np.where(can, v, np.nan) for *_, can, v in S], 0)
        b0, b1 = med(made(no, 0, S)), med(made(m, 0, S))
        gr.append(dict(範囲=g, 昼の平均_一八年まで=100 * np.nanmean(u[old & m]), 昼の平均_一九年から=100 * np.nanmean(u[on & m]), t_一八年まで=tval(u[old & m]), t_一九年から=tval(u[on & m]), 土台_一九年から=b0.二〇一九年から, 持ち続ける_一九年から=b1.二〇一九年から, 土台_一八年まで=b0.二〇一〇から一八年, 持ち続ける_一八年まで=b1.二〇一〇から一八年))
    gr = pd.DataFrame(gr).set_index("範囲")
    gr.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    print(gr.round(2).T.to_string())
    ok5 = int(((gr.昼の平均_一八年まで > 0) & (gr.昼の平均_一九年から > 0)).sum())
    # 6. にせ物
    rng = np.random.default_rng(143)
    lo, hi = np.flatnonzero(W.M >= 19)[0], np.flatnonzero(W.M < 215)[-1] + 1
    mo, fake = W.M[lo:hi], []
    for _ in range(1000):
        k = np.roll(m[lo:hi], rng.integers(60, hi - lo - 60))
        z = np.array([np.bincount(mo, r[lo:hi] + h[lo:hi] * (k & can[lo:hi]), 216)[120:215] for r, h, _, can, _ in L[::4]])
        fake.append(np.median(z.mean(1) / z.std(1, ddof=1) * 12 ** .5))
    p95, real, base = float(np.quantile(fake, .95)), B.loc[nm, "安定度_一九年から"], B.iloc[0]
    a, b = res[nm + "は持ち続ける", 0], res[nm + "は持ち続ける", 1]
    v = "下げた朝の寄りから引け"
    G = [("1. 夜だけの安定度が、2019年からで＋0.1以上・窓でも土台以上", real >= base["安定度_一九年から"] + .1 and B.loc[nm, "窓"] >= base["窓"], f"{r4(real)}・{r4(B.loc[nm, '窓'])}（土台 {r4(base['安定度_一九年から'])}・{r4(base['窓'])}）"),
         ("2. いまの1位に足して、2.32以上・窓3.38以上", a["割り引き十二月"] >= 2.32 and round(a["一位の窓"], 2) >= 3.38, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}"),
         ("3. 1ティック不利でも、土台（1.89・3.07）以上", round(b["割り引き十二月"], 2) >= 1.89 and round(b["一位の窓"], 2) >= 3.07, f"{r4(b['割り引き十二月'])}・{r4(b['一位の窓'])}"),
         ("4. 見ていない4つの指数のうち3つ以上でプラス、2つ以上で t が1.5以上", (q[v] > 0).sum() >= 3 and (q.t >= 1.5).sum() >= 2, "・".join(f"{n.split(' ')[0]} {r_:.2f}%（t {t_:.1f}）" for n, r_, t_ in zip(q.指数, q[v], q.t))),
         ("5. 見ていない3つの範囲のうち2つ以上で、両方の期間がプラス", ok5 >= 2, f"{ok5}つ"),
         ("6. にせ物1,000通りの95%より高い", real > p95, f"{r4(real)}（にせ物の95% {r4(p95)}、真ん中 {r4(np.median(fake))}）")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


def etf():
    """第144部：本当に売買された始値がある、各国の指数の投信"""
    out = os.path.join(HERE, "..", "research", "keep_fall2")
    os.makedirs(out, exist_ok=True)
    us, X = yahoo(ARG[3]), .015
    rows, day, use = [], {}, []
    for f, ja in (("2800.HK", "香港"), ("069500.KS", "韓国"), ("0050.TW", "台湾"), ("ES3.SI", "シンガポール"), ("STW.AX", "オーストラリア"), ("NIFTYBEES.NS", "インド"), ("1321.T", "（参考）日経225の投信"), ("1306.T", "（参考）東証株価指数の投信")):
        path = os.path.join(ARG[4], f + ".json")
        d, o, c = yahoo(path)
        r = json.load(open(path))["chart"]["result"][0]
        vol = np.array([np.nan if q is None else q for q in r["indicators"]["quote"][0]["volume"]], float)[np.array([q is not None for q in r["indicators"]["quote"][0]["close"]])]
        s, y = signal(d, us), d.astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        same = np.r_[False, np.abs(o[1:] / c[:-1] - 1) < 1e-6]
        none = ~(vol > 0) | ~np.isfinite(o) | ~(o > 0)
        good = [a for a in np.unique(y) if (y == a).sum() >= 40 and same[y == a].mean() <= .2 and none[y == a].mean() <= .2]
        use.append(dict(市場=ja, 始まり=str(np.datetime64(int(d[0]), "D")), 使う年=" ".join(map(str, good)), 外した年=" ".join(str(a) for a in np.unique(y) if a not in good)))
        v = c / np.where(o > 0, o, np.nan) - 1
        w = np.isin(y, good) & ~none & np.isfinite(v) & (np.abs(v) < .3) & np.isfinite(s) & (d < np.datetime64("2026-12-01").astype(int))
        if ja.startswith("（参考）"):
            w &= d >= np.datetime64("2009-06-01").astype(int)
        a, b = v[w & (s <= -X)], v[w & (s > -X)]
        rows.append(dict(市場=ja, 下げた朝の日数=len(a), 下げた朝=100 * a.mean(), t=tval(a), ほかの日=100 * b.mean(), 勝ち=100 * (a > 0).mean()))
        if not ja.startswith("（参考）"):
            for k in np.flatnonzero(w):
                day.setdefault(int(d[k]), []).append((v[k], s[k]))
    U, T = pd.DataFrame(use), pd.DataFrame(rows)
    U.to_csv(os.path.join(out, "years_used.csv"), index=False)
    T.round(3).to_csv(os.path.join(out, "markets.csv"), index=False)
    print(U.to_string(index=False))
    print(T.round(2).to_string(index=False))
    # 日ごとにまとめる：下げた朝の市場だけの平均と、ほかの市場×日
    P = np.array([[np.mean([v for v, q in z if q <= -X]) if any(q <= -X for _, q in z) else np.nan, np.mean([v for v, q in z if q > -X]) if any(q > -X for _, q in z) else np.nan] for _, z in sorted(day.items())])
    a, b = P[np.isfinite(P[:, 0]), 0], P[np.isfinite(P[:, 1]), 1]
    df = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    n = int((T[~T.市場.str.startswith("（参考）")].下げた朝 > 0).sum())
    ds = np.array(sorted(day)).astype("datetime64[D]")[np.isfinite(P[:, 0])]
    for lo, hi in (("1999-01-01", "2010-01-01"), ("2010-01-01", "2019-01-01"), ("2019-01-01", "2027-01-01")):
        k = (ds >= np.datetime64(lo)) & (ds < np.datetime64(hi))
        print("  ", lo[:4], "〜", int(hi[:4]) - 1, "日数", int(k.sum()), f"平均 {100 * a[k].mean():.3f}%　t {tval(a[k]):.2f}")
    G = [("1. 日ごとにまとめた平均がプラスで、t が2以上", a.mean() > 0 and tval(a) >= 2, f"{100 * a.mean():.3f}%・t {tval(a):.2f}（{len(a)}日）"), ("2. 6つのうち4つ以上でプラス", n >= 4, f"{n}つ"),
         ("3. ほかの日より0.1%以上高く、差の t が2以上", a.mean() - b.mean() >= .001 and df >= 2, f"差 {100 * (a.mean() - b.mean()):.3f}%・t {df:.2f}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(out, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run, etf=etf)[CMD]()
