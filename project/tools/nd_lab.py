#!/usr/bin/env python3
"""夜に「いつも少しずつ」上がる銘柄を選ぶ（第130部、2026-12-25）。計画書 research/steady_night.md。

使い方
  python3 -I -W ignore project/tools/nd_lab.py list <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>        1時間足が要る銘柄の番号だけを出す
  python3 -I -W ignore project/tools/nd_lab.py run <同じ3つ> <1時間足の npz の置き場> [月の円を書き出す npz]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import nc_lab as S9                                                      # noqa: E402
A, F, R, W, K, stab, r4, month, HOLD = S9.A, S9.F, S9.R, S9.W, S9.K, S9.stab, S9.r4, S9.month, S9.HOLD
OUT = os.path.join(HERE, "..", "research", "steady_night")
E = "e"                                                                  # 平均 ÷ ばらつき


def wide(k, *_):
    P = W.ORD[k][500:2000]
    t = W.TICK[k - 1, P]
    return P[(t > .001 * (1 + 1e-6)) & (t <= .002 * (1 + 1e-6))]


def thick(k, *_):
    P = A.BASE(k)
    return P[K.back(k, "V", 60, 50)[P] >= 3e7]


GROUPS = {"A 2001〜3000位": A.group(A.DEEP), "B 1〜500位": lambda k, *_: A.BASE(k, (0, 500)), "C 1ティック0.1〜0.2%": wide, "（見た）501〜2000位": A.BASE, "（見た）売買代金3,000万円以上": thick}


def codes():
    S9.load()
    S9.use(E)
    u = {str(K.CODE[j]) for o in range(HOLD) for k in K.starts(o) if W.DAY[k] >= np.datetime64("2024-11-20") for j in R.pick(k, A.BASE(k), 10, R.PUT / 10)}
    print(" ".join(sorted(u)))


def run():
    os.makedirs(OUT, exist_ok=True)
    S9.load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    H, dr = np.load(ARG[1]), F.draws()
    rows, mon, keep = [], {}, {}
    for g, f in GROUPS.items():
        for c in ("a", E):
            Z, p0, p1 = keep[g, c] = S9.forms(c, f)
            mon[g, c] = np.array([month(r)[120:215] for r, _, _ in Z])
            rows.append(dict(範囲=g, 点数=c, 費用ゼロ_二〇一九年から=p0.二〇一九年から, 一ティック不利_二〇一九年から=p1.二〇一九年から, 一ティック不利_前半=p1.二一から二三年, 一ティック不利_後半=p1.二四から二六年, 費用ゼロ_二〇一八年まで=p0.二〇一〇から一八年, 一ティック不利_二〇一八年まで=p1.二〇一〇から一八年,
                             一晩の平均=100 * np.mean([v[0][on].mean() for v in Z]), ティック=100 * np.mean([v[1][on].mean() for v in Z])))
    T = pd.DataFrame(rows).set_index(["範囲", "点数"])
    T.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    print(T.round(2).to_string())
    new = [g for g in GROUPS if g[0] in "ABC"]
    # 差のくじ：3か月ずつ、3つの範囲と2つの点数で同じ月を引く
    rng = np.random.default_rng(130)
    med = lambda x: np.median(x.mean(1) / x.std(1, ddof=1)) * 12 ** .5   # noqa: E731
    d = []
    for _ in range(2000):
        s = (rng.integers(0, 93, 32)[:, None] + np.arange(3)).ravel()[:95]
        d.append(np.mean([med(mon[g, E][:, s]) - med(mon[g, "a"][:, s]) for g in new]))
    plus = 100 * float(np.mean(np.array(d) > 0))
    # 約定が数分ずれた時
    S9.use(E)
    gap = A.G4.compare(A.G4.prices(ARG[3]), A.BASE)
    gap.round(4).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print(gap.round(3).to_string(index=False))
    # 取り替える
    Z, p0, p1 = keep["（見た）501〜2000位", E]
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    own = {q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}
    cut = {0: min(own[0], S9.CAP), 1: min(own[1], S9.CAP1)}
    bk = []
    Y = [R.series(o, lots=R.PUT, book=bk if o == 0 else None) for o in range(HOLD)]
    if len(ARG) > 4:
        np.savez(ARG[4], yen=np.array([month(r) for r, _, _ in Y]), tick=np.array([month(t) for _, t, _ in Y]))
    h, h1 = (F.home(H, np.array([month(r - q * t) for r, t, _ in Y]), cut[q], dr=dr) for q in (0, 1))
    S9.use("a")
    N = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    n0, n1 = (F.home(H, np.array([month(r - q * t) for r, t, _ in N]), (S9.CAP, S9.CAP1)[q], dr=dr) for q in (0, 1))
    B = pd.DataFrame([dict(形="いまの1位の候補", **n0), dict(形="いまの1位の候補、1ティック不利", **n1), dict(形="点数を e に替えた形", **h), dict(形="点数を e に替えた形、1ティック不利", **h1)]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string(), "\n割り引き（この形の数字）", {k: r4(v, 3) for k, v in own.items()}, "　使った割り引き", {k: r4(v, 3) for k, v in cut.items()})
    yr = pd.DataFrame({nm: [100 * np.median([month(r - q * t)[12 * k:12 * k + 12].sum() for r, t, _ in Z]) for k in range(1, 18)] for nm, q in (("費用ゼロ", 0), ("1ティック不利", 1))}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%）\n" + yr.round(0).T.to_string())
    pd.DataFrame([dict(日=str(W.DAY[k]), 銘柄="・".join(f"{K.CODE[a]} {K.NAME[a]}（{W.YEN[k - 1, a]:,.0f}円×{b:.0f}株）" for a, b in zip(jj, q))) for k, jj, q in bk]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    v = np.concatenate([K.back(k, "V", 60, 50)[jj] for k, jj, _ in bk if k >= np.flatnonzero(on)[0]])
    w = np.median([x[0] for x in Y], 0)
    print("選んだ銘柄の1日の売買代金（万円）：真ん中", round(np.median(v) / 1e4), "下から10%", round(np.quantile(v, .1) / 1e4), "　いちばん悪い晩（円）", {str(W.DAY[i]): round(w[i]) for i in np.argsort(w)[:4]}, "　夜の日本株どうしの月の相関（a と e）", r4(np.corrcoef(np.median(mon["（見た）501〜2000位", "a"], 0), np.median(mon["（見た）501〜2000位", E], 0))[0, 1]))
    t = lambda g, c: T.loc[(g, c)]                                       # noqa: E731
    q, g5 = gap.iloc[-1], "（見た）売買代金3,000万円以上"
    G = [("1. 見ていない3つの範囲で、1ティック不利の2019年からが a より高い", all(t(g, E).一ティック不利_二〇一九年から > t(g, "a").一ティック不利_二〇一九年から for g in new), "、".join(f"{g[0]} {r4(t(g, E).一ティック不利_二〇一九年から)}（a は{r4(t(g, 'a').一ティック不利_二〇一九年から)}）" for g in new)),
         ("2. 安定度の差の平均が、くじの95%以上でプラス", plus >= 95, f"差の平均{r4(np.mean([t(g, E).費用ゼロ_二〇一九年から - t(g, 'a').費用ゼロ_二〇一九年から for g in new]))}、{r4(plus, 1)}%"),
         ("3. 2010〜18年でも、2つ以上で a より高い", sum(t(g, E).費用ゼロ_二〇一八年まで > t(g, "a").費用ゼロ_二〇一八年まで for g in new) >= 2, "、".join(f"{g[0]} {r4(t(g, E).費用ゼロ_二〇一八年まで)}（a は{r4(t(g, 'a').費用ゼロ_二〇一八年まで)}）" for g in new)),
         ("4. 数分ずれても50%以上が残り、安定度2.88以上", q.残る割合 >= .5 and q.安定度 >= 2.88, f"{r4(100 * q.残る割合, 0)}%・{r4(q.安定度)}（1晩{r4(q.一晩の平均, 3)}%）"),
         ("5. 売買代金3,000万円以上だけでも a より高い", t(g5, E).一ティック不利_二〇一九年から > t(g5, "a").一ティック不利_二〇一九年から, f"{r4(t(g5, E).一ティック不利_二〇一九年から)}（a は{r4(t(g5, 'a').一ティック不利_二〇一九年から)}）"),
         ("6. 取り替えて2.32以上・窓3.38以上・1ティック不利1.89以上", h["割り引き十二月"] >= 2.32 and round(h["一位の窓"], 2) >= 3.38 and h1["割り引き十二月"] >= 1.885, f"{r4(h['割り引き十二月'])}・{r4(h['一位の窓'])}・{r4(h1['割り引き十二月'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(list=codes, run=run)[CMD]()
