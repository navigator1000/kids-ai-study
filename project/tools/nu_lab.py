#!/usr/bin/env python3
"""日経平均が大きく下げた日の引けは、夜だけの日本株を買わない（第142部、2026-12-25）。計画書 research/skip_down.md。

使い方
  python3 -I -W ignore project/tools/nu_lab.py run <kn の npz> <sv の npz> <kw の npz> <日経平均の日足の json> <日経225 CFD の1時間足の置き場>
"""
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import nd_lab as G9                                                      # noqa: E402
A, F, R, W, K = G9.A, G9.A.F, G9.A.R, G9.A.W, G9.A.K
stab, r4, month, HOLD = F.stab, F.r4, F.month, F.HOLD
OUT = os.path.join(HERE, "..", "research", "skip_down")
XS, CAP = (.005, .01, .015, .02), (.748, .597)


def daily(path):
    r = json.load(open(path))["chart"]["result"][0]
    c = np.array([np.nan if v is None else v for v in r["indicators"]["quote"][0]["close"]], float)
    d = ((np.array(r["timestamp"]) + 32400) // 86400).astype(int)
    k = np.isfinite(c)
    return d[k], c[k]


def close_move():
    """日経平均の終値どうしの動き"""
    d, c = daily(ARG[3])
    J = W.DAY.astype("datetime64[D]").astype(int)
    at = np.minimum(np.searchsorted(d, J), len(d) - 1)
    p = pd.Series(np.where(d[at] == J, c[at], np.nan)).ffill(limit=5).to_numpy()
    return np.r_[np.nan, p[1:] / p[:-1] - 1]


def one_pm():
    """日経225 CFD の、前の営業日の15時 → その日の13時の動き（売値の1時間足の始値）"""
    T, P = [], []
    for f in sorted(os.listdir(ARG[4])):
        if not (f.startswith("JPNIDXJPY_") and f.endswith(".bi5")):
            continue
        raw = open(os.path.join(ARG[4], f), "rb").read()
        if not raw:
            continue
        a = np.frombuffer(lzma.decompress(raw), dtype=[("t", ">i4"), ("o", ">i4"), ("c", ">i4"), ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
        T.append(np.datetime64(f[10:17] + "-01", "s").astype(np.int64) + a["t"].astype(np.int64) + 32400)
        P.append(np.where(a["v"] > 0, a["o"], np.nan))
    T, P = np.concatenate(T), np.concatenate(P).astype(float)
    J = W.DAY.astype("datetime64[D]").astype(np.int64) * 86400
    at = lambda h: (lambda i: np.where((i < len(T)) & (T[np.minimum(i, len(T) - 1)] == J + h * 3600), P[np.minimum(i, len(T) - 1)], np.nan))(np.searchsorted(T, J + h * 3600))   # noqa: E731
    a, b = at(13), at(15)
    return np.r_[np.nan, a[1:] / b[:-1] - 1]


def mask(sig, x):
    """d 日目の寄りで売る夜（前の日 d-1 の引けで買った夜）を残すかどうか"""
    down = np.nan_to_num(sig, nan=0.0) <= -x
    return np.r_[True, ~down[:-1]]


def tdiff(a, b):
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def med(Z, w):
    return pd.DataFrame([K.five(month(r * w)) for r in Z]).median()


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    H, dr = np.load(ARG[1]), F.draws()
    old, on = (W.M >= 19) & (W.M < 120), (W.M >= 120) & (W.M < 215)
    sig = close_move()
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    Y = {c: [r - c * t for r, t, *_ in Z] for c in (0, 1)}
    one = np.ones(len(W.DAY), bool)
    M = {"土台（毎晩買う）": one, **{f"{100 * x:.1f}%以上の下げで休む": mask(sig, x) for x in XS}}
    rows = []
    for nm, w in M.items():
        a, b = med(Y[0], w), med(Y[1], w)
        m = np.mean(Y[0], 0)
        rows.append(dict(形=nm, 安定度_一八年まで=a.二〇一〇から一八年, 安定度_一九年から=a.二〇一九年から, 窓=a.一位の窓, 一ティック不利_一九年から=b.二〇一九年から, 休んだ夜の割合=100 * (~w[on]).mean(), 一年の円_一九年から=np.mean([(r * w)[on].sum() for r in Y[0]]) / 95 * 12,
                         休んだ夜の平均の円_一八年まで=m[old & ~w].mean() if (~w).any() else np.nan, 休んだ夜の平均の円_一九年から=m[on & ~w].mean() if (~w).any() else np.nan, 買った夜の平均の円_一八年まで=m[old & w].mean(), 買った夜の平均の円_一九年から=m[on & w].mean()))
    B = pd.DataFrame(rows).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "grid.csv"))
    print(B.round(2).T.to_string())
    x = XS[int(np.argmax(B["安定度_一八年まで"].to_numpy()[1:]))]
    nm = f"{100 * x:.1f}%以上の下げで休む"
    w = M[nm]
    print("2010〜18年で選んだ境目：", f"{100 * x:.1f}%")
    m = np.mean(Y[0], 0)
    t0, t1 = tdiff(m[old & w], m[old & ~w]), tdiff(m[on & w], m[on & ~w])
    T, res = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))], {}
    for a, k in (("土台（第118部）", one), (nm, w)):
        for c in (0, 1):
            u = m * 0 + np.mean(Y[c], 0) * k
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)), CAP[c])
            res[a, c] = F.home(H, np.array([month(r * k) for r in Y[c]]), cut, .75, dr)
            T.append(dict(形=a + ("" if c == 0 else "、1ティック不利"), 割り引き=cut, **res[a, c]))
    T = pd.DataFrame(T).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(T.round(2).T.to_string())
    # 見ていない3つの範囲
    gr, up = [], 0
    for g, f in G9.GROUPS.items():
        if g[0] not in "ABC":
            continue
        R.group = f
        S = [R.series(o)[0] for o in range(HOLD)]
        R.group = A.BASE
        a, b = med(S, one), med(S, w)
        ok = b.二〇一〇から一八年 > a.二〇一〇から一八年 and b.二〇一九年から > a.二〇一九年から
        up += ok
        q = np.mean(S, 0)
        gr.append(dict(範囲=g, 土台_一八年まで=a.二〇一〇から一八年, 休む_一八年まで=b.二〇一〇から一八年, 土台_一九年から=a.二〇一九年から, 休む_一九年から=b.二〇一九年から, 休んだ夜の平均_一八年まで=100 * q[old & ~w].mean(), 休んだ夜の平均_一九年から=100 * q[on & ~w].mean(), 買った夜の平均_一八年まで=100 * q[old & w].mean(), 買った夜の平均_一九年から=100 * q[on & w].mean(), 両方の期間で上がった=ok))
    gr = pd.DataFrame(gr).set_index("範囲")
    gr.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    print(gr.round(3).T.to_string())
    # 13時の数字
    pm = one_pm()
    v = mask(pm, x)
    s17 = lambda k: np.median([stab(month(r * k)[97:215]) for r in Y[0]])   # noqa: E731   2017年2月〜2026年11月
    have = (W.M >= 97) & (W.M < 215)
    e0, e1, e2 = s17(one), s17(w), s17(v)
    same = ((~v) & (~w) & have).sum() / max(1, ((~w) & have).sum())
    print("2017年2月から：土台", r4(e0), "　終値で決める", r4(e1), "　13時で決める", r4(e2), f"　13時の数字がある日 {100 * np.isfinite(pm[have]).mean():.0f}%　休む夜 {100 * (~w)[have].mean():.1f}%・{100 * (~v)[have].mean():.1f}%　終値で休む夜のうち13時でも休む {100 * same:.0f}%")
    # にせ物：休む日の並びを、そっくりずらす
    rng = np.random.default_rng(142)
    lo, hi = np.flatnonzero(W.M >= 19)[0], np.flatnonzero(W.M < 215)[-1] + 1
    real = B.loc[nm, "安定度_一九年から"]
    Q = np.array(Y[0])[:, lo:hi]
    mo = W.M[lo:hi]
    fake = []
    for _ in range(1000):
        k = np.roll(w[lo:hi], rng.integers(60, hi - lo - 60))
        z = np.array([np.bincount(mo, r * k, 216)[120:215] for r in Q[::4]])
        fake.append(np.median(z.mean(1) / z.std(1, ddof=1) * 12 ** .5))
    p95 = float(np.quantile(fake, .95))
    a, b = res[nm, 0], res[nm, 1]
    base = B.iloc[0]
    G = [("1. 夜だけの安定度が、2019年からで＋0.2以上・窓でも土台以上", real >= base["安定度_一九年から"] + .2 and B.loc[nm, "窓"] >= base["窓"], f"{r4(real)}・{r4(B.loc[nm, '窓'])}（土台 {r4(base['安定度_一九年から'])}・{r4(base['窓'])}）"),
         ("2. いまの1位に足して、2.32以上・窓3.38以上", a["割り引き十二月"] >= 2.32 and round(a["一位の窓"], 2) >= 3.38, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}"),
         ("3. 1ティック不利でも、土台（1.89・3.07）以上", round(b["割り引き十二月"], 2) >= 1.89 and round(b["一位の窓"], 2) >= 3.07, f"{r4(b['割り引き十二月'])}・{r4(b['一位の窓'])}"),
         ("4. 休んだ夜が買った夜より低い。差の t が両方の期間で2以上", min(t0, t1) >= 2, f"2010〜18年 {r4(t0)}・2019年から {r4(t1)}"),
         ("5. 見ていない3つの範囲のうち2つ以上で、両方の期間の安定度が上がる", up >= 2, f"{up}つ"),
         ("6. 13時で決めても、上がり方が半分以上残る", e1 > e0 and e2 - e0 >= .5 * (e1 - e0), f"土台{r4(e0)}・終値{r4(e1)}・13時{r4(e2)}"),
         ("7. にせ物1,000通りの95%より高い", real > p95, f"{r4(real)}（にせ物の95% {r4(p95)}、真ん中 {r4(np.median(fake))}）")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
