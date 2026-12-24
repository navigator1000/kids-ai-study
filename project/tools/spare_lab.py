#!/usr/bin/env python3
"""余ったお金の置き場所と、借り入れなしの3つ一緒（第111部、2026-12-24）。計画書 research/spare_money.md。

使い方：python3 -I -u -W ignore project/tools/spare_lab.py check|run|page <日足の置き場> <b・c・e の npz> <オススメの形の npz> <ドル円の1時間足 2010年から> <同 2016年12月から> <暗号資産の1時間足> <同 12月まで（コインベース）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "spare_money")
CMD, YD, LEGS, LEGA, HO, H, H1, CB = sys.argv[1:9]
sys.argv = ["x", "x", YD, LEGS, LEGA, HO, H]
import jh_lab as J                                                       # noqa: E402
sys.argv = ["x", "x", H1, LEGS, LEGA, os.path.join(YD, "BTCD.json"), CB]
import tn_lab as T                                                       # noqa: E402

stab, r4 = J.stab, J.r4
CAP, PUT = 975_000, 400_000
CUT = dict(s=.54, g=.66, t=.5)
BAD = dict(s=-.49, g=-.15, t=0.0)
PLACE = {"現金のまま": {}, "S&P500": dict(s=1), "S&P500 と金を半分ずつ": dict(s=.5, g=.5), "現物のトレンド": dict(t=1), "3等分": dict(s=1 / 3, g=1 / 3, t=1 / 3)}


def series():
    """月ごとの割合。s・g は (1, 95)、t は (24, 95)。12月は23〜24日まで"""
    X = J.yen()
    s, g = X["S&P500（配当込み）"], X["金（GLD）"]
    cut = lambda x: J.cut_months(x, "2019-01", "2026-11").to_numpy()     # noqa: E731
    t = []
    for h in range(24):
        p = T.book(h)[0]
        t.append((T.mon(p["BTC"]) + T.mon(p["ETH"])) / 2)
    d = []
    for a in T.TWO:
        z = T.sleeve(T.bars(a, 0, CB))
        d.append(float((z.out - z.fee)["2026-12-01 01:00":].sum()))
    return dict(s=np.tile(cut(s), (24, 1)), g=np.tile(cut(g), (24, 1)), t=np.array(t)), dict(s=float(s.loc["2026-12"]), g=float(g.loc["2026-12"]), t=sum(d) / 2)


def world(z, w, q=None, seen=False):
    """1年の置き場所のもうけ（置いたお金に対する割合）。3か月ずつ、12か月分を掛け合わせる。t の時刻は手法の始まりの時刻に合わせて回す"""
    i, t = q
    g = 0.0
    for k, v in w.items():
        x = z[k]
        x = x if seen else x - (1 - CUT[k]) * x.mean(1, keepdims=True)
        y = x[(i % 24)[:, None], t - 24]
        g = g + v * ((np.prod(1 + y, 1) - 1) if k != "t" else y.sum(1))
    return g


def draw():
    rng = np.random.default_rng(107)
    i, s = rng.integers(0, 144, 40000), rng.integers(24, 117, (40000, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(40000, 12)
    L, c = J.legs()
    red = lambda v, z: v - (1 - z) * v[:, 24:119].mean(1, keepdims=True)  # noqa: E731
    return (i, t), sum(red(L[k], c[k])[i[:, None], t] for k in "abce").sum(1)


def table(z):
    q, base = draw()
    rows = []
    for nm, w in PLACE.items():
        v = base + (PUT * world(z, w, q) if w else 0.0)
        rows.append(dict(置き場所=nm, 真ん中=np.median(v), 悪い5パーセント=np.quantile(v, .05), マイナスの見込み=100 * (v < 0).mean(), 二〇〇八年のような年=PUT * sum(BAD[k] * x for k, x in w.items())))
    return pd.DataFrame(rows).set_index("置き場所")


def check():
    z, d = series()
    print(table(z).iloc[:2].round(1).to_string(), "\n12月", {k: r4(100 * v, 2) for k, v in d.items()})


def run():
    os.makedirs(OUT, exist_ok=True)
    z, d = series()
    P = table(z)
    P.round(1).to_csv(os.path.join(OUT, "place.csv"))
    print(P.round(1).to_string())
    b = P.loc["現金のまま"]
    ok = {n: (p.真ん中 - b.真ん中 >= 30000, p.マイナスの見込み - b.マイナスの見込み < 1.0, p.二〇〇八年のような年 >= -100_000) for n, p in P.iloc[1:].iterrows()}
    print({n: "".join("○" if q else "×" for q in v) for n, v in ok.items()})
    good = [n for n, v in ok.items() if all(v)]
    best = max(good, key=lambda n: P.真ん中[n]) if good else "現金のまま"
    rows = []
    for nm, w in list(PLACE.items())[1:]:
        x = sum(v * z[k] for k, v in w.items())
        c = sum(v * (z[k] - (1 - CUT[k]) * z[k].mean(1, keepdims=True)) for k, v in w.items())
        dd = sum(v * d[k] for k, v in w.items())
        u = np.cumsum(x, 1)
        fall = (np.maximum.accumulate(np.c_[np.zeros(24), u], 1)[:, 1:] - u).max(1)
        s = [stab(v[53:]) for v in x]
        rows.append(dict(形=nm, 一位の窓=np.median(s), 一位を超えた割合=100 * (np.array(s) > 1.273).mean(), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]), 割り引き十二月=np.median([stab(np.r_[v, dd]) for v in c]), 一番深い月末=100 * np.median(fall), 一年の平均=100 * x.mean() * 12))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(R.round(2).T.to_string())
    q, _ = draw()
    Y = {f"{nm}（{lab}）": CAP * world(z, w, q, seen) for nm, w in list(PLACE.items())[1:] for lab, seen in (("見たまま", True), ("割り引き", False))}
    Y = pd.DataFrame({k: dict(真ん中=np.median(v), 悪い5パーセント=np.quantile(v, .05), マイナスの見込み=100 * (v < 0).mean()) for k, v in Y.items()}).T
    Y.round(1).to_csv(os.path.join(OUT, "alone_yen.csv"))
    print("97.5万円を全部置いた1年\n" + Y.round(0).to_string())
    cc = np.corrcoef([z["s"][0], z["g"][0], np.median(z["t"], 0)])
    print("月の連れ動き S&P500・金", r4(cc[0, 1]), "S&P500・トレンド", r4(cc[0, 2]), "金・トレンド", r4(cc[1, 2]))
    m = R.loc["3等分"]
    G = [("ア. 3本とも通った置き場所", bool(good), "・".join(good) + "　→ 勧めるのは " + best if good else "なし"),
         ("4. 3等分：1位と同じ窓が1.27を超え、8割以上で超える", m.一位の窓 > 1.273 and m.一位を超えた割合 >= 80, f"{r4(m.一位の窓)}・{r4(m.一位を超えた割合, 0)}%"),
         ("5. 2019年から1.0以上、前半・後半が0.5以上", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年) >= .5, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}"),
         ("6. 割り引き＋12月が1.0以上", m.割り引き十二月 >= 1, r4(m.割り引き十二月)),
         ("7. 一番深い落ち込みが20%以内", m.一番深い月末 <= 20, f"{r4(m.一番深い月末, 1)}%")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


def page():
    """ランキングのページ用：オススメの形を Vantage の費用で回した時の1年と、S&P500 を97.5万円持った時の1年・年ごとの円"""
    z = series()[0]
    L, c = J.legs()
    L = dict(L, a=np.load(LEGS)["van"])
    J.legs = lambda: (L, c)                                              # オススメの形だけ、Vantage の費用の月ごとの円に替える
    P = table(z)
    q, _ = draw()
    v = CAP * world(z, PLACE["S&P500"], q)
    rows = [dict(形="4つ一緒（Vantage、余りは現金）", **P.loc["現金のまま"]), dict(形="4つ一緒（Vantage、余り40万円は3等分）", **P.loc["3等分"]),
            dict(形="S&P500 を97.5万円持つだけ", 真ん中=np.median(v), 悪い5パーセント=np.quantile(v, .05), マイナスの見込み=100 * (v < 0).mean())]
    R = pd.DataFrame(rows).set_index("形")[["真ん中", "悪い5パーセント", "マイナスの見込み"]]
    R.round(3).to_csv(os.path.join(OUT, "page_year.csv"))
    print(R.round(1).to_string())
    x = J.cut_months(J.yen()["S&P500（配当込み）"], "2010-01", "2026-11")
    y = (CAP * x.groupby(x.index.year).sum()).round(-2)
    y.rename("S&P500 を97.5万円持つだけ").to_csv(os.path.join(OUT, "sp_years.csv"), index_label="年")
    print(y.to_dict())


if __name__ == "__main__":
    dict(check=check, run=run, page=page)[CMD]()
