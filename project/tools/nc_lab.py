#!/usr/bin/env python3
"""夜だけの日本株の「選び方の点数」を、2010〜18年だけで選び直す（第129部、2026-12-25）。計画書 research/night_score.md。

使い方
  python3 -I -W ignore project/tools/nc_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3], "-"]
import la_lab as A                                                       # noqa: E402
F, R, W, K, stab, r4, month, HOLD = A.F, A.R, A.W, A.K, A.stab, A.r4, A.month, A.HOLD
OUT = os.path.join(HERE, "..", "research", "night_score")
NAMES = dict(a="240日の平均（いまの形）", b="120日の平均", c="480日の平均", d="60・120・240・480日の順位の平均", e="平均÷ばらつき", f="平均÷ばらつきの平方根", g="夜の平均−昼の平均", h="±3%で切った平均", i="平均−1ティック")
CAP, CAP1 = .748, .597                                                  # いまの形の割り引き（費用ゼロ、毎晩1ティック不利）


def load():
    A.load()
    K.S["Q"] = K.cum(W.N ** 2)
    K.S["H"] = K.cum(np.clip(W.N, -.03, .03))
    K.S["Y"] = K.cum(np.where(K.V > 0, K.X, np.nan))                     # 昼の動き。売買のない日は数えない


def score(k, P, kind):
    m = lambda n, z="N": K.back(k, z, n, int(n * .8))[P]                 # noqa: E731
    if kind in "abc":
        return m(dict(a=240, b=120, c=480)[kind])
    if kind == "d":
        q = [pd.Series(m(n)).rank(pct=True).to_numpy() for n in (60, 120, 240, 480)]
        return np.nanmean(q, 0)                                          # 上場して日が浅く480日がない銘柄は、ある分だけで平均する
    if kind == "g":
        return m(240) - m(240, "Y")
    if kind == "h":
        return m(240, "H")
    if kind == "i":
        return m(240) - W.TICK[k - 1, P]
    a = m(240)
    s = np.sqrt(np.maximum(m(240, "Q") - a * a, 1e-12))
    return a / (s if kind == "e" else np.sqrt(s))


def use(kind):
    """kr_lab の選び方を、この点数に差し替える"""
    def pick(k, P, n=10, top=None, rng=None):
        if top:
            P = P[W.YEN[k - 1, P] <= top]
        if rng is not None:
            return rng.choice(P, n, replace=False)
        return P[np.argsort(-score(k, P, kind), kind="stable")[:n]]
    R.pick = pick


def forms(kind, group):
    use(kind)
    R.group = group
    Z = [R.series(o) for o in range(HOLD)]
    R.group = A.BASE
    f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    return Z, f(0), f(1)


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    keep, rows = {}, []
    for c in NAMES:
        keep[c] = Z, a, b = forms(c, A.BASE)
        rows.append(dict(記号=c, 点数=NAMES[c], 選ぶ数字_一ティック不利_二〇一八年まで=b.二〇一〇から一八年, 費用ゼロ_二〇一八年まで=a.二〇一〇から一八年, 一晩の平均_二〇一八年まで=100 * np.mean([v[0][old].mean() for v in Z])))
    T = pd.DataFrame(rows).set_index("記号")
    print(T.round(3).to_string())
    best = T.選ぶ数字_一ティック不利_二〇一八年まで.idxmax()
    print("2010〜18年だけで選ばれた点数：", best, NAMES[best])
    if best == "a":
        T.round(3).to_csv(os.path.join(OUT, "scores.csv"))
        return
    # ここから2019年以降を見る
    H, dr, deep = np.load(ARG[1]), F.draws(), A.group(A.DEEP)
    Z, p0, p1 = keep[best]
    _, b0, b1 = keep["a"]
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    own = {q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}
    cut = {0: min(own[0], CAP), 1: min(own[1], CAP1)}
    use(best)
    Y = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    h, h1 = (F.home(H, np.array([month(r - q * t) for r, t, _ in Y]), cut[q], dr=dr) for q in (0, 1))
    use("a")
    N = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    n0, n1 = (F.home(H, np.array([month(r - q * t) for r, t, _ in N]), (CAP, CAP1)[q], dr=dr) for q in (0, 1))
    B = pd.DataFrame([dict(形="いまの1位の候補", **n0), dict(形="いまの1位の候補、1ティック不利", **n1), dict(形=f"点数を {best} に替えた形", **h), dict(形=f"点数を {best} に替えた形、1ティック不利", **h1)]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string(), "\n割り引き（その形の数字）", {k: r4(v, 3) for k, v in own.items()})
    d0, d1 = forms("a", deep)[2], forms(best, deep)[2]
    G = [("1. 2019年から：費用ゼロでも1ティック不利でも、いまの形より高い", p0.二〇一九年から > b0.二〇一九年から and p1.二〇一九年から > b1.二〇一九年から, f"{r4(p0.二〇一九年から)}・{r4(p1.二〇一九年から)}（いまの形{r4(b0.二〇一九年から)}・{r4(b1.二〇一九年から)}）"),
         ("2. 2001〜3000位でも、1ティック不利でいまの点数より低くない", d1.二〇一九年から >= d0.二〇一九年から, f"{r4(d1.二〇一九年から)}（いまの点数{r4(d0.二〇一九年から)}）"),
         ("3. 取り替えて2.32以上・窓3.38以上・1ティック不利1.89以上", h["割り引き十二月"] >= 2.32 and round(h["一位の窓"], 2) >= 3.38 and h1["割り引き十二月"] >= 1.885, f"{r4(h['割り引き十二月'])}・{r4(h['一位の窓'])}・{r4(h1['割り引き十二月'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])
    # 参考：判定の後に、ほかの点数の2019年からも並べる
    for c, (Z, a, b) in keep.items():
        T.loc[c, ["一位の窓", "二〇一九年から", "一ティック不利_二〇一九年から", "一ティック不利_前半", "一ティック不利_後半", "一晩の平均"]] = a.一位の窓, a.二〇一九年から, b.二〇一九年から, b.二一から二三年, b.二四から二六年, 100 * np.mean([v[0][on].mean() for v in Z])
    T.round(3).to_csv(os.path.join(OUT, "scores.csv"))
    print("参考（判定の後）\n" + T.iloc[:, 1:].round(2).to_string())


if __name__ == "__main__":
    dict(run=run)[CMD]()
