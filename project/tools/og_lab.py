#!/usr/bin/env python3
"""週末だけ、夜の日本株を持つ（第148部、2026-12-25）。計画書 research/weekend_night.md。

使い方
  python3 -I -W ignore project/tools/og_lab.py run <kn の npz> <sv の npz> <kw の npz> <S&P500 の日足の json> <指数の日足の json の置き場> <1分足の json の置き場> <銘柄ごとの npz の置き場>
    4つ目と5つ目は nx_lab を、6つ目と7つ目は nr_lab を読み込むためだけに使う
  few（同じ引数）：後から足した確かめ。単元未満株の銘柄の数を5つ・3つに減らし、週末の晩だけ持つ（判定には使わない）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:5]]
import nx_lab as X                                                       # noqa: E402
sys.argv = ["x", "run", *ARG[:3], *ARG[5:7]]
import nr_lab as V                                                       # noqa: E402
A, F, R, W, K, G9, stab, r4, month, HOLD = X.A, X.F, X.R, X.W, X.K, X.G9, X.stab, X.r4, X.month, X.HOLD
OUT = os.path.join(HERE, "..", "research", "weekend_night")
FEE_A, FEE_B = 7.581, -.704                                              # 第139部の式：往復のティック ＝ exp(a + b log 1日平均の株数)


def wide():
    """次の営業日まで3日以上空く晩（売る日の番号でそろえる）"""
    d = W.DAY.astype("datetime64[D]")
    return np.r_[1, (d[1:] - d[:-1]).astype(int)] >= 3


def run():
    os.makedirs(OUT, exist_ok=True)
    V.S9.load()
    m, no = wide(), np.ones(len(W.DAY), bool)
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    memo = {}

    def cost(k):
        if k not in memo:
            memo[k] = np.minimum(np.exp(FEE_A + FEE_B * np.log(np.maximum(np.nan_to_num(V.shares(k), nan=1.0), 1.0))), 6.0)
        return memo[k]

    def by_e(k, P):
        return P[np.argsort(-V.S9.score(k, P, "e"), kind="stable")[:V.N]]

    base = F.home(H, dr=dr)
    O, one, res = [dict(形="いまの1位（国内だけの形）", **base)], [], {}
    Z = [V.unit(o, by_e, cost, V.pool) for o in range(HOLD)]
    for nm, k in (("V2e 毎晩", no), ("K1 週末だけ", m)):
        r, c, df = (np.mean([v[i] for v in Z], 0) * k for i in range(3))
        for f in (0, 1, 2):
            u = r - f * c
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)) if u[on].mean() > 0 else 0.0, .84)
            Y = np.array([month((a - f * b) * k) for a, b, _ in Z])
            res[nm[:2], f] = V.J.total(H, V.FORM, Y, cut, dr)
            O.append(dict(形=f"{nm}、" + ("費用なし", "式の費用", "式の費用の2倍")[f], 割り引き=cut, **res[nm[:2], f]))
            p = pd.DataFrame([K.five(v) for v in Y]).median()
            one.append(dict(形=f"{nm}、" + ("費用なし", "式の費用", "式の費用の2倍")[f], 一位の窓=p.一位の窓, 二〇一九年から=p.二〇一九年から, 二一から二三年=p.二一から二三年, 二四から二六年=p.二四から二六年, 二〇一〇から一八年=p.二〇一〇から一八年, 一年の円_一九年から=u[on].sum() / 95 * 12, 一年の円_一八年まで=u[old].sum() / 101 * 12,
                            いちばん悪い晩=np.median([((a - f * b) * k)[old | on].min() for a, b, _ in Z])))
        dead = V.J.total(H, V.FORM, np.array([month(a * k) for a, *_ in Z]), 1, dr, -c[on].sum() / 95)
        res[nm[:2], "dead"] = dead
        O.append(dict(形=f"{nm}、夜が効かず費用だけ払う", **dead))
        g = [Z[0][2][w & k] for w in (old, on)]
        print(nm, "　選んだ3銘柄と範囲の平均の差の t：2010〜18年", r4(V.tval(g[0])), "2019年から", r4(V.tval(g[1])), "　差の平均", r4(100 * g[0].mean(), 3), r4(100 * g[1].mean(), 3), "　1年の費用の円", r4(c[on].sum() / 95 * 12, 0), "　1年の晩の数", r4(k[on].sum() / 95 * 12, 1))
        if nm[:2] == "K1":
            Yr = pd.DataFrame(dict(年=range(2010, 2027), 式の費用の後の円=[np.median([month((a - b) * k)[12 * y:12 * y + 12].sum() for a, b, _ in Z]) for y in range(1, 18)]))
            Yr.round(-2).to_csv(os.path.join(OUT, "years.csv"), index=False)
            print("K1 の年ごとの円（式の費用の後）", [int(round(v, -2)) for v in Yr.式の費用の後の円])
    A.load()
    W.DEEP = 3000
    zero = np.zeros_like(W.N)
    L = X.legs(A.BASE, zero)
    for c in (0, 1):
        Y = [(r - c * t) * m for r, _, t, *_ in L]
        u = np.mean(Y, 0)
        cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)), X.CAP[c])
        res["K2", c] = F.home(H, np.array([month(z) for z in Y]), cut, .75, dr)
        nm = "K2 単元未満株、週末だけ" + ("" if c == 0 else "、1ティック不利")
        O.append(dict(形=nm, 割り引き=cut, **res["K2", c]))
        p = pd.DataFrame([K.five(month(z)) for z in Y]).median()
        one.append(dict(形=nm, 一位の窓=p.一位の窓, 二〇一九年から=p.二〇一九年から, 二一から二三年=p.二一から二三年, 二四から二六年=p.二四から二六年, 二〇一〇から一八年=p.二〇一〇から一八年, 一年の円_一九年から=u[on].sum() / 95 * 12, 一年の円_一八年まで=u[old].sum() / 101 * 12, いちばん悪い晩=np.median([z[old | on].min() for z in Y])))
    O, one = pd.DataFrame(O).set_index("形"), pd.DataFrame(one).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    one.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(O.round(2).to_string())
    print(one.round(2).to_string())
    gr = []
    for g, f in G9.GROUPS.items():
        if g[0] not in "ABC":
            continue
        s = np.mean([r for r, *_ in X.legs(f, zero)], 0)
        for q, w in (("2010〜18年", old), ("2019年から", on)):
            a, b = s[w & m], s[w & ~m]
            gr.append(dict(範囲=g, 期間=q, 週末の晩の円=a.mean(), t=X.tval(a), ほかの晩の円=b.mean(), ほかのt=X.tval(b), 差のt=(a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))))
    gr = pd.DataFrame(gr)
    gr.round(3).to_csv(os.path.join(OUT, "groups.csv"), index=False)
    print(gr.round(2).to_string(index=False))
    good = int(gr.assign(ok=(gr.週末の晩の円 > gr.ほかの晩の円) & (gr.t >= 2)).groupby("範囲").ok.all().sum())
    x, y, d, a, b = res["K1", 1], res["K1", 2], res["K1", "dead"], res["K2", 0], res["K2", 1]
    s3 = lambda q: "・".join(r4(q[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    G = [("K1", "1. 式の費用を払って、1.887以上・窓2.88以上・2019年から3.02以上", x["割り引き十二月"] >= 1.887 and x["一位の窓"] >= 2.88 and x["二〇一九年から"] >= 3.02, s3(x)),
         ("K1", "2. 費用が2倍でも、1.787以上・窓2.88以上", y["割り引き十二月"] >= 1.787 and y["一位の窓"] >= 2.88, s3(y)),
         ("K1", "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", x["悪い5パーセント"] >= 19_800 and x["マイナスの見込み"] <= 2.75, f"{x['悪い5パーセント']:,.0f}円・{r4(x['マイナスの見込み'])}%"),
         ("K1", "4. 夜が効かず費用だけ払っても、真ん中がプラス・マイナス30%以下", d["割り引き一年"] > 0 and d["マイナスの見込み"] <= 30, f"{d['割り引き一年']:,.0f}円・{r4(d['マイナスの見込み'])}%"),
         ("共通", "5. 見ていない3つの範囲のうち2つ以上で、週末の晩がほかより大きく t が2以上（両方の期間）", good >= 2, f"{good}つ"),
         ("K2", "6. 1.887以上・窓2.88以上・2019年から3.02以上", a["割り引き十二月"] >= 1.887 and a["一位の窓"] >= 2.88 and a["二〇一九年から"] >= 3.02, s3(a)),
         ("K2", "7. 1ティック不利でも1.787以上", b["割り引き十二月"] >= 1.787, s3(b))]
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


def few():
    A.load()
    W.DEEP = 3000
    R.group = A.BASE
    m = wide()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    O = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    for n in (10, 5, 3):
        Z = [R.series(o, n=n, lots=R.PUT) for o in range(HOLD)]
        for c in (0, 1):
            Y = [(r - c * t) * m for r, t, _ in Z]
            u = np.mean(Y, 0)
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)), X.CAP[c])
            p = pd.DataFrame([K.five(month(z)) for z in Y]).median()
            O.append(dict(形=f"週末だけ、{n}銘柄" + ("" if c == 0 else "、1ティック不利"), 割り引き=cut, **F.home(H, np.array([month(z) for z in Y]), cut, .75, dr), 夜だけの二〇一九年から=p.二〇一九年から, 夜だけの二〇一〇から一八年=p.二〇一〇から一八年, 一年の円=u[on].sum() / 95 * 12, いちばん悪い晩=np.median([z[old | on].min() for z in Y])))
    O = pd.DataFrame(O).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "few.csv"))
    print(O.round(2).T.to_string())


if __name__ == "__main__":
    dict(run=run, few=few)[CMD]()
