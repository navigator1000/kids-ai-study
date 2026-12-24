#!/usr/bin/env python3
"""もっと小さい銘柄（売買代金2001〜3000位）を夜だけ持つ（第125部、2026-12-25）。計画書 research/tiny_night.md。

使い方
  python3 -I -W ignore project/tools/la_lab.py list <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>        1時間足が要る銘柄の番号だけを出す
  python3 -I -W ignore project/tools/la_lab.py run <同じ3つ> <1時間足の npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import kz_lab as G4                                                      # noqa: E402
sys.argv = ["x", "run", *ARG[:3]]
import ks_lab as F                                                       # noqa: E402
R, W, K, stab, r4, month, HOLD = F.R, F.W, F.K, F.stab, F.r4, F.month, F.HOLD
OUT = os.path.join(HERE, "..", "research", "tiny_night")
DEEP, WIDE, LEAST = (2000, 3000), (500, 3000), 5e6                       # 確かめの範囲、採用を考える範囲、売買代金の下限
BASE = R.group


def group(rank):
    def f(k, *_):
        P = BASE(k, rank)
        return P[K.back(k, "V", 60, 50)[P] >= LEAST]
    return f


def load():
    W.DEEP = 3000
    R.load()


def codes():
    load()
    u = set()
    for o in range(HOLD):
        for k in K.starts(o):
            if W.DAY[k] >= np.datetime64("2024-11-20"):
                for rk in (DEEP, WIDE, R.RANK):
                    u |= {str(K.CODE[j]) for j in R.pick(k, group(rk)(k), 10, R.PUT / 10)}
    print(" ".join(sorted(u)))


def leg(g):
    """範囲 g から10銘柄：割合の数字・割り引き・選び方の差の t・でたらめ・円の月"""
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    R.group = g
    Z = [R.series(o) for o in range(HOLD)]
    m, tk, u = (np.mean([v[i] for v in Z], 0) for i in range(3))
    d = (Z[0][0] - Z[0][2])[on]
    f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    Y = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    rng = np.random.default_rng(125)
    fk = [stab(month((lambda v: v[0] - v[1])(R.series(int(rng.integers(HOLD)), rng=rng)))[120:215]) for _ in range(100)]
    R.group = BASE
    return dict(f0=f(0), f1=f(1), t=d.mean() / d.std(ddof=1) * len(d) ** .5, 一晩=100 * m[on].mean(), 範囲=100 * u[on].mean(), ティック=100 * tk[on].mean(), でたらめ=float(np.quantile(fk, .95)),
                cut={q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)}, yen={q: np.array([month(r - q * t) for r, t, _ in Y]) for q in (0, 1)},
                年=[100 * np.median([month(r)[12 * k:12 * k + 12].sum() for r, _, _ in Z]) for k in range(1, 18)])


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    n = [len(group(DEEP)(k)) for k in K.starts(0)]
    print("2001〜3000位のうち、残った銘柄の数：少ない時", min(n), "真ん中", int(np.median(n)), "今", n[-1])
    H, dr, P = np.load(ARG[1]), F.draws(), G4.prices(ARG[3])
    Q = {"501〜2000位（いまの形）": leg(BASE), "2001〜3000位（見ていない）": leg(group(DEEP)), "501〜3000位（広げた形）": leg(group(WIDE))}
    gap = {nm: G4.compare(P, g) for nm, g in zip(Q, (BASE, group(DEEP), group(WIDE)))}
    rows, home = [], [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    for nm, q in Q.items():
        e = gap[nm]
        rows.append(dict(範囲=nm, **{f"費用ゼロ_{k}": v for k, v in q["f0"].items()}, **{f"1ティック不利_{k}": v for k, v in q["f1"].items()}, 選び方のt=q["t"], 一晩の平均=q["一晩"], 範囲の平均=q["範囲"], ティック=q["ティック"], でたらめ95=q["でたらめ"], 割り引き=q["cut"][0],
                         数分ずれの一晩=e.一晩の平均.iloc[-1], 数分ずれの残り=e.残る割合.iloc[-1], 数分ずれの安定度=e.安定度.iloc[-1]))
        home += [dict(形=f"＋夜の日本株 {nm}", **F.home(H, q["yen"][0], q["cut"][0], dr=dr)), dict(形=f"＋夜の日本株 {nm}、1ティック不利", **F.home(H, q["yen"][1], q["cut"][1], dr=dr))]
    T, U = pd.DataFrame(rows).set_index("範囲"), pd.DataFrame(home).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    U.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(T.round(2).T.to_string())
    print(U.round(2).to_string())
    pd.DataFrame({nm: q["年"] for nm, q in Q.items()}, index=range(2010, 2027)).round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print(pd.DataFrame({nm: q["年"] for nm, q in Q.items()}, index=range(2010, 2027)).round(0).T.to_string())
    a, w = Q["2001〜3000位（見ていない）"], T.loc["501〜3000位（広げた形）"]
    b, c = U.iloc[5], U.iloc[6]
    f1, tr = a["f1"], T.loc["2001〜3000位（見ていない）"]
    L = [("1. 2001〜3000位：1ティック不利でも★の決まり", f1.二〇一九年から >= 1 and min(f1.二一から二三年, f1.二四から二六年) >= .5 and f1.二〇一九年から > a["でたらめ"], "・".join(r4(v) for v in (f1.二〇一九年から, f1.二一から二三年, f1.二四から二六年)) + f"、でたらめ{r4(a['でたらめ'])}"),
         ("2. 2001〜3000位：選び方の差の t が3以上", a["t"] >= 3, r4(a["t"])), ("3. 2001〜3000位：数分ずれても半分以上残る", tr.数分ずれの残り >= .5, r4(100 * tr.数分ずれの残り, 0) + "%"),
         ("4. 広げた形を足す：2.32以上・窓3.38以上・2019年から3.48以上", b.割り引き十二月 >= 2.32 and round(b.一位の窓, 2) >= 3.38 and round(b.二〇一九年から, 2) >= 3.48, f"{r4(b.割り引き十二月)}・{r4(b.一位の窓)}・{r4(b.二〇一九年から)}"),
         ("5. 広げた形：1ティック不利でも1.89以上", c.割り引き十二月 >= 1.885, r4(c.割り引き十二月)), ("6. 広げた形：数分ずれの1晩の平均が、いまの形を下回らない", w.数分ずれの一晩 >= T.数分ずれの一晩.iloc[0], f"{r4(w.数分ずれの一晩, 3)}%（いまの形は{r4(T.数分ずれの一晩.iloc[0], 3)}%）")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in L:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(list=codes, run=run)[CMD]()
