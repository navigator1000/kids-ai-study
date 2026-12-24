#!/usr/bin/env python3
"""5つ一緒（4つ一緒＋荒れた日の買い指値）を97.5万円・3つの口座で回す（第106部、2026-12-24）。計画書 research/five_start.md。

使い方：python3 -I -u -W ignore project/tools/fv5_lab.py check|run <tw_lab.py と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import tw_lab as T                                                       # noqa: E402
OH = T.OH
OUT = os.path.join(HERE, "..", "research", "five_start")
CAP, YEN = T.CAP, 161.53
BOX = {"97.5万円を全部": 975_000, "55.5万円": 555_000}


def three():
    """b 3万通貨・c 0.3ロット・e 1万通貨の月の円（2019年1月から95か月）、1か月の費用、割り引き、12月の円"""
    sys.argv = ["x", "run", *T.REST[2:]]
    import fg_lab as FG                                                  # noqa: E402
    A, ca, V, cost, cut, _ = FG.data()
    d = float(OH.Q._G["D"].pips.sum()) * YEN if "D" in OH.Q._G else 33.1 * YEN
    dec = dict(b=3 * 1800.0, c=600.0, e=d)
    return {k: V[k][24:119] for k in "bce"}, cost, cut, dec, A["国内"][:, 24:119]


def book(h):
    """a と f の月の円。口座の大きさごと"""
    keep = {}
    for nm, box in BOX.items():
        T.LEV = 2 * .95 * box / CAP                                      # tw_lab の上限は CAP × LEV
        OH.NFK = 0
        rows, k, _ = T.one(h)
        keep[nm] = (rows, k)
    return keep


def run():
    os.makedirs(OUT, exist_ok=True)
    T.ready()
    stab, r4 = OH.stab, OH.r4
    X, cost, cut, dec, A0 = three()
    with mp.get_context("fork").Pool(4) as p:
        Z = p.map(book, range(12), 1)
    ca, cf = OH.Q._G["G"]["cut"]["a"], float(OH.F["cut"])
    b, c, e = X["b"], X["c"], X["e"]
    print("b・c・e の1年の円（2021年から）", {k: round(v[24:].mean() * 12, -2) for k, v in X.items()}, "　割り引き", {k: r4(v, 3) for k, v in cut.items()}, "　12月", dec)
    red = lambda v, q: v - (1 - q) * v.mean(-1, keepdims=True)           # noqa: E731
    fix, fixd = b + c + e, red(b, cut["b"]) + red(c, cut["c"]) + red(e, cut["e"])
    fdec = sum(dec.values())
    K = {nm: [x for z in Z for x in z[nm][1]] for nm in BOX}
    W = {nm: pd.DataFrame([x for z in Z for x in z[nm][0]]) for nm in BOX}
    Pa, Ha = np.stack([x[0] for x in K["55.5万円"]]), {nm: np.stack([x[1] for x in K[nm]]) for nm in BOX}
    da = CAP * 2 * OH.HC.DEC["a"] / 100
    rows, S = [], {}
    S["4つ一緒"] = (Pa + fix, red(Pa, ca) + fixd, np.full(len(Pa), da + fdec))
    for nm in BOX:
        df = np.array([x[3] for x in K[nm]]) - da
        S["5つ一緒（" + nm + "）"] = (Pa + Ha[nm] + fix, red(Pa, ca) + red(Ha[nm], cf) + fixd, da + fdec + df)
    mu, cs = Ha["55.5万円"].mean(1, keepdims=True), np.array([0.0])
    rng = np.random.default_rng(106)
    i, s = rng.integers(0, 144, 40000), rng.integers(24, 93, (40000, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(40000, 12)
    for nm, (v, w, d) in S.items():
        y0, y = v[i[:, None], t].sum(1), w[i[:, None], t].sum(1)
        rows.append(dict(形=nm, 一位の窓=np.median([stab(x[53:]) for x in v]), 二〇一九年から=np.median([stab(x) for x in v]), 割り引き十二月=np.median([stab(np.r_[x, q]) for x, q in zip(w, d)]), 見たまま一年=round(np.median(y0), -2), 割り引き一年=round(np.median(y), -2), 悪い5パーセント=round(np.quantile(y, .05), -2), マイナスの見込み=100 * (y < 0).mean(), 十二月=round(np.median(d), -2)))
    # f が効かなくなった世界：もうけの平均を、費用の分だけのマイナスにする
    cost_f = np.array([x for z in Z for x in [q["fの費用"] for q in z["55.5万円"][0]]])[:, None]
    dead = red(Pa, ca) + Ha["55.5万円"] - mu - cost_f + fixd
    y = dead[i[:, None], t].sum(1)
    rows.append(dict(形="5つ一緒（55.5万円、f だけ効かない）", 割り引き一年=round(np.median(y), -2), 悪い5パーセント=round(np.quantile(y, .05), -2), マイナスの見込み=100 * (y < 0).mean()))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print(R.round(2).to_string())
    w = W["55.5万円"]
    print("上限で減らした注文（真ん中）", r4(w.上限で減らした注文.median(), 1), "%、置けなかった注文", r4(w.置けなかった注文.median(), 1), "%　97.5万円なら", r4(W["97.5万円を全部"].上限で減らした注文.median(), 1), "%")
    print("a＋f の本当の量は第103部と同じか：", r4(W["97.5万円を全部"].本当の量の窓.median(), 3), r4(W["97.5万円を全部"].本当の量_割り引き十二月.median(), 3), "（1.442・1.166）")
    n = len(w)
    print("始まりの時刻ごとの、減らした注文の%", w.groupby("始まり").上限で減らした注文.median().round(1).to_dict(), n)
    o, f, g = R.loc["4つ一緒"], R.loc["5つ一緒（55.5万円）"], R.loc["5つ一緒（55.5万円、f だけ効かない）"]
    L = [("1. 割り引き＋12月が、4つ一緒より0.10以上よい", f.割り引き十二月 - o.割り引き十二月 >= .1, f"{r4(o.割り引き十二月)} → {r4(f.割り引き十二月)}"),
         ("2. 割り引いた1年が2万円以上多く、悪い5%とマイナスの見込みが悪くならない", f.割り引き一年 - o.割り引き一年 >= 20000 and f.悪い5パーセント >= o.悪い5パーセント and f.マイナスの見込み <= o.マイナスの見込み, f"{o.割り引き一年:,.0f}円・{o.悪い5パーセント:,.0f}円・{r4(o.マイナスの見込み, 1)}% → {f.割り引き一年:,.0f}円・{f.悪い5パーセント:,.0f}円・{r4(f.マイナスの見込み, 1)}%"),
         ("3. 口座の上限で減らした注文が20%以下", w.上限で減らした注文.median() <= 20, f"{r4(w.上限で減らした注文.median(), 1)}%"),
         ("4. f が効かなくなっても、真ん中がプラスでマイナスの見込み20%以下", g.割り引き一年 > 0 and g.マイナスの見込み <= 20, f"{g.割り引き一年:,.0f}円・{r4(g.マイナスの見込み, 1)}%")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])


def check():
    T.ready()
    X, cost, cut, dec, A0 = three()
    print({k: (len(v), round(v[24:].mean() * 12, -2)) for k, v in X.items()}, cost, cut, dec)
    z = book(0)
    print({k: [r4_(q["本当の量の窓"]) for q in v[0]][:4] for k, v in z.items()}, "上限", {k: round(np.median([q["上限で減らした注文"] for q in v[0]]), 1) for k, v in z.items()})


r4_ = lambda x: round(float(x), 3)                                       # noqa: E731

if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
