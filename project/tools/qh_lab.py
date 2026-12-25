#!/usr/bin/env python3
"""柱がどれも「直近2年の成績のまま」だった時の、形ごとの1年の見込みと、1日の注文の数（第193部、2026-12-25）。計画書 research/what_lasts.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qh_lab.py run <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:4]]
import pz_lab as Z                                                       # noqa: E402
Z.lab()
sys.argv = ["x", "run", *ARG[:5], ARG[4]]
import qd_lab as G                                                       # noqa: E402
S, D, Q, F, R, stab = G.S, G.D, G.Q, G.F, G.R, G.stab
OUT, RECENT = os.path.join(HERE, "..", "research", "what_lasts"), slice(72, 95)      # 95か月のうち、2025年1月から
NAME = dict(b="ドル円", e="ユーロドル", s="S&P500", g="金", t="暗号資産の現物トレンド", n="夜の株", d="昼の株", y="高配当株", h="8日持つ学ぶ株")


def legs():
    """1口（ドル円とユーロドルは3万・1万通貨）あたりの、組ごと×95か月の円と、割り引き"""
    H = np.load(ARG[1])
    i, j = np.arange(120) % 24, np.arange(120) % G.S.HOLD
    cut = dict(zip(Q.FIVE, H["cut"]))
    L = {k: (H[k][i][:, 108:], float(cut[k])) for k in Q.FIVE}
    row = lambda v: np.tile(v[120:215], (120, 1))                        # noqa: E731
    D.load(range(2019, 2027))
    H1 = G.bars(ARG[4])[0]
    for n in (10, 5):
        n0, _ = D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R.PUT)["L 半分ずつ"]
        x0, _, x1, _ = G.swap(H1, n)
        L[f"n{n}"], L[f"d{n}"], L[f"j{n}"] = (row(n0 / S.NIGHT[n]), .748), (row(x1), .75), (row(x0), .75)
    L["y"] = np.tile(S.yields(1., 2.), (1, 1)), .75
    v = L["y"][0]
    L["y"] = (np.asarray(v)[j][:, 120:215] if np.ndim(v) == 2 and len(v) > 1 else row(np.ravel(v))), .75
    Z.ready()
    B = Z.table(range(2014, 2027))
    L["h"] = row(Z.cases(B, 2 * R.PUT)["ふつう"] / 2), .75
    return L


def shift(v, c, soon):
    """平均を、割り引いた平均（soon なら、それと直近23か月の平均の低い方）に置きかえる"""
    m = v.mean(1, keepdims=True)
    t = c * m if not soon else np.minimum(c * m, v[:, RECENT].mean(1, keepdims=True))
    return v - m + t


def run():
    os.makedirs(OUT, exist_ok=True)
    L, dr = legs(), F.draws()
    rows = [dict(柱=NAME[k[0]] if k[0] != "j" else "昼の株（寄りで買う）", 銘柄=k[1:], 二〇一九年からの1年=12 * v.mean(), 割り引いた1年=12 * c * v.mean(), 直近二年の1年=12 * v[:, RECENT].mean(), これからの1年=12 * np.median(shift(v, c, True).mean(1)), 安定度=np.median([stab(x) for x in v]), 直近の安定度=np.median([stab(x[RECENT]) for x in v])) for k, (v, c) in L.items()]
    A = pd.DataFrame(rows)
    A.round(2).to_csv(os.path.join(OUT, "legs.csv"), index=False)
    print(A.round(2).to_string(index=False))
    fx, w = dict(b=1, e=1), {5: (4 - 1.5 - G.DAY) / 3, 10: (4 - 1.75 - G.DAY) / 3}
    FORM = {"ページの1位（国内だけの形）": (0, dict(s=1, g=1, t=1)),
            "第150部の形（権利日の前の高配当株）": (0, dict(s=.75, g=.75, t=.75, y=1)),
            "形 T（8日持つ学ぶ株）": (4, dict(g=.75, t=.75, h=2)),
            "形 D5（夜5銘柄）": (10, dict(g=.625, t=.625, y=2.5 / 3, n5=1.5)),
            "形 D（夜10銘柄）": (20, dict(g=.5625, t=.5625, y=.75, n10=1.75)),
            "形 J5（夜5＋昼5、寄りで買う）": (20, dict(g=.75 * w[5], t=.75 * w[5], y=w[5], n5=1.5, j5=G.DAY)),
            "形 N5（夜5＋昼5、12時30分）": (20, dict(g=.75 * w[5], t=.75 * w[5], y=w[5], n5=1.5, d5=G.DAY)),
            "形 J（夜10＋昼10、寄りで買う）": (40, dict(g=.75 * w[10], t=.75 * w[10], y=w[10], n10=1.75, j10=G.DAY)),
            "形 N（夜10＋昼10、12時30分）": (40, dict(g=.75 * w[10], t=.75 * w[10], y=w[10], n10=1.75, d10=G.DAY))}
    out = []
    for nm, (o, q) in FORM.items():
        q = {**fx, **q}
        r = dict(形=nm, 株の注文=o)
        for tag, soon in (("割り引き", False), ("これから", True)):
            y = sum(k * shift(*L[x], soon) for x, k in q.items())
            a = y[dr[0][:, None], dr[1]].sum(1)
            r.update({f"{tag}：1年": np.median(a), f"{tag}：悪い5%": np.quantile(a, .05), f"{tag}：マイナス": 100 * (a < 0).mean(), f"{tag}：安定度": np.median([stab(v) for v in y])})
        r["直近二年の1年"] = 12 * sum(k * L[x][0][:, RECENT].mean() for x, k in q.items())
        out.append(r)
    T = pd.DataFrame(out)
    T.round(2).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.round(2).to_string(index=False))
    t = T.set_index("形")
    step = [("ページの1位（国内だけの形）", "形 T（8日持つ学ぶ株）"), ("ページの1位（国内だけの形）", "形 D5（夜5銘柄）"), ("形 T（8日持つ学ぶ株）", "形 D5（夜5銘柄）"), ("形 D5（夜5銘柄）", "形 D（夜10銘柄）"), ("形 D5（夜5銘柄）", "形 N5（夜5＋昼5、12時30分）"), ("形 N5（夜5＋昼5、12時30分）", "形 N（夜10＋昼10、12時30分）")]
    L2 = []
    for a, b in step:
        g, h = (t.loc[b, c] - t.loc[a, c] for c in ("これから：1年", "これから：悪い5%"))
        L2.append((f"{a} → {b}", bool(g >= 30_000 and h >= 0), f"1年{g:+,.0f}円・悪い5%{h:+,.0f}円"))
        print("○" if L2[-1][1] else "×", *L2[-1][::2])
    pd.DataFrame(L2, columns=["段", "上がる値打ち", "数字"]).to_csv(os.path.join(OUT, "steps.csv"), index=False)


if __name__ == "__main__":
    dict(run=run)[CMD]()
