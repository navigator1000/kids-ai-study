#!/usr/bin/env python3
"""前の日に注目が集まった株を、次の夜だけ持つ（第153部、2026-12-25）。計画書 research/attention_night.md。

使い方
  python3 -I -W ignore project/tools/om_lab.py look|run <kn の npz> <sv の npz> <kw の npz>
    look：2018年12月までの数字だけ（探す段階）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import ok_lab as A                                                       # noqa: E402
import nd_lab as G9                                                      # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "attention_night")
N10, ONE = 10, 16_875
A0 = 1.17                                                                # いまの点数 a の、選ぶ数字（第129部）


def signals():
    """d 行目：d-1 日目の昼までに分かる数字（d-2 日目の終値までと、d-1 日目の始値）。d 行目の夜（d-1 の引け → d の寄り）に使う"""
    C = pd.DataFrame(J.T.C).ffill(limit=5)
    V = pd.DataFrame(np.where(K.V > 0, K.V, 0.0))
    r = C / C.shift(1) - 1
    base = V.rolling(60, min_periods=50).mean()
    s = dict(up1=r, up5=C / C.shift(5) - 1, up20=C / C.shift(20) - 1, vol1=V / base.shift(1), vol5=V.rolling(5).mean() / base.shift(5), wild=r.rolling(20, min_periods=15).std(), daydn=-(C / pd.DataFrame(J.T.O) - 1))
    s["dn1"], s["dn5"], s["dn20"], s["abs1"] = -s["up1"], -s["up5"], -s["up20"], s["up1"].abs()
    s = {k: v.shift(2).to_numpy() for k, v in s.items()}
    g = (pd.DataFrame(J.T.O) / C.shift(1) - 1).shift(1).to_numpy()
    s["gapup"], s["gapdn"] = g, -g
    return s


def pools(f=None):
    """夜 d に使う範囲の銘柄（20営業日ごと、始まりは0日目）"""
    out = {}
    for k in K.starts(0):
        P = np.asarray((f or R.group)(k), int)
        P = P[W.YEN[k - 1, P] <= ONE]
        for d in range(k + 1, min(k + HOLD, len(W.DAY) - 1) + 1):
            out[d] = P
    return out


def play(s, pool, lots=None):
    """日ごとの成績（割合、lots があれば円）・1ティック・範囲の平均"""
    D = len(W.DAY)
    r, t, u = np.zeros(D), np.zeros(D), np.zeros(D)
    for d, P in pool.items():
        x = s[d, P]
        ok = np.isfinite(x)
        P, x = P[ok], x[ok]
        if len(P) < 3 * N10:
            continue
        j = P[np.argpartition(-x, N10)[:N10]]
        z = W.N[d, j]
        if lots:
            y = R.LAST[d - 1, j]
            y = np.minimum(np.floor(lots / N10 / y), 99) * y
            r[d], t[d] = np.nansum(z * y), np.nansum(np.where(np.isfinite(z), W.TK[d, j] * y, 0))
        else:
            r[d], t[d], u[d] = np.nan_to_num(z).mean(), np.where(np.isfinite(z), W.TK[d, j], 0).mean(), np.nan_to_num(W.N[d, P]).mean()
    return r, t, u


def look():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    P = pools()
    P = {d: v for d, v in P.items() if W.DAY[d] < np.datetime64("2019-01-01")}
    S, rows = signals(), []
    w = (W.M >= 19) & (W.M < 120)
    for k, s in S.items():
        r, t, u = play(s, P)
        rows.append(dict(合図=k, 費用ゼロ=stab(Q.month(r)[19:120]), 一ティック不利=stab(Q.month(r - t)[19:120]), 一晩の平均=100 * r[w].mean(), 範囲の平均=100 * u[w].mean(), 差のt=tval((r - u)[w]), ティック=100 * t[w].mean()))
    T = pd.DataFrame(rows).sort_values("一ティック不利", ascending=False)
    T.round(3).to_csv(os.path.join(OUT, "look_2010_2018.csv"), index=False)
    print(T.round(3).to_string(index=False))
    b = T.iloc[0]
    ok = b.一ティック不利 > A0
    json.dump(dict(sign=b.合図, go=bool(ok)), open(os.path.join(OUT, "pick.json"), "w"))
    print("選んだ合図：", b.合図 if ok else f"なし（いまの点数 a の{A0}を超えない。いちばん高いのは {b.合図} の {b.一ティック不利:.2f}）")


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    key = json.load(open(os.path.join(OUT, "pick.json")))["sign"]
    s = signals()[key]
    on, old, both = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120), (W.M >= 19) & (W.M < 215)
    r, t, u = play(s, pools())
    five = lambda v: dict(二〇一九年から=stab(v[120:215]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 二〇一〇から一八年=stab(v[19:120]), 一年の成績=100 * v[120:215].mean() * 12)      # noqa: E731
    F0, F1 = five(Q.month(r)), five(Q.month(r - t))
    T = pd.DataFrame({"費用ゼロ": F0, "毎晩1ティック不利": F1}).T
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"), index_label="形")
    print("合図", key, "\n" + T.round(2).to_string())
    print("一晩の平均（2019年から）", r4(100 * r[on].mean(), 3), "%　範囲の平均", r4(100 * u[on].mean(), 3), "%　差の t", r4(tval((r - u)[on])), "　いちばん悪い晩", r4(100 * r[both].min(), 1), "%")
    g = {}
    for nm, f in G9.GROUPS.items():
        if nm[0] not in "ABC":
            continue
        a, b, c = play(s, pools(f))
        g[nm] = {q: dict(差=100 * (a - c)[w].mean(), t=tval((a - c)[w]), 安定度=stab(Q.month(a)[m0:m1])) for q, w, m0, m1 in (("2010〜18年", old, 19, 120), ("2019年から", on, 120, 215), ("全部", both, 19, 215))}
    X = pd.DataFrame({(k, q): v for k, d in g.items() for q, v in d.items()}).T
    X.round(3).to_csv(os.path.join(OUT, "groups.csv"), index_label=["範囲", "期間"])
    print(X.round(2).to_string())
    good = sum(d["全部"]["t"] >= 3 for d in g.values())
    H, dr = np.load(ARG[1]), F.draws()
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    N = {0: (np.array([Q.month(x) for x, *_ in Z]), .748), 1: (np.array([Q.month(x - y) for x, y, *_ in Z]), .597)}
    m2 = Q.month(A.leg(3, 0, times=2.0)[0])
    cy = min(float(np.clip(m2[A.OLD[0]:A.OLD[1]].mean() / m2[120:215].mean(), 0, 1)), J.CAP)
    pool = pools()

    def new(pot, c):
        a, b, _ = play(s, pool, lots=pot)
        v = a - c * b
        return np.tile(Q.month(v), (HOLD, 1)), min(float(np.clip(v[old].mean() / v[on].mean(), 0, 1)), (.748, .597)[c])

    def yd(pot, tt):
        return np.tile(Q.month(A.leg(3, 0, one=pot / 9, times=tt)[0]), (HOLD, 1)), cy
    w4, w5 = dict(s=0, g=.75, t=.75), dict(s=0, g=.6, t=.6)
    O = []
    for c, tt, lab in ((0, 2.0, ""), (1, 4.0, "（約定が不利）")):
        n5 = np.array([Q.month(x - c * y) for x, y, *_ in (R.series(o, lots=135_000) for o in range(HOLD))]), (.748, .597)[c]
        O += [dict(形="形 A（いまの1位の候補）" + lab, **Q.total(H, w4, [N[c], yd(R.PUT, tt)], dr)), dict(形="形 A の夜の株を取り替え" + lab, **Q.total(H, w4, [new(R.PUT, c), yd(R.PUT, tt)], dr)), dict(形="形 A に5つ目として足す" + lab, **Q.total(H, w5, [n5, new(135_000, c), yd(135_000, tt)], dr))]
    O = pd.DataFrame(O).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    y = new(R.PUT, 0)
    print("16.9万円の時の1年の円", r4(y[0][0][120:215].mean() * 12, 0), "　割り引き", r4(y[1]), "　いまの夜の株との月の相関", r4(np.corrcoef(y[0][0][120:215], N[0][0].mean(0)[120:215])[0, 1]), "\n" + O.round(2).to_string())
    s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    win = lambda v, x: v["割り引き十二月"] >= 2.53 and round(v["一位の窓"], 2) >= 3.38 and round(v["二〇一九年から"], 2) >= 3.65 and x["割り引き十二月"] >= 2.07      # noqa: E731
    p, p1, q, q1 = (O.loc[k] for k in ("形 A の夜の株を取り替え", "形 A の夜の株を取り替え（約定が不利）", "形 A に5つ目として足す", "形 A に5つ目として足す（約定が不利）"))
    G = [("1. 2019年から、費用ゼロでも1ティック不利でも a（2.22・1.44）より高い", F0["二〇一九年から"] > 2.22 and F1["二〇一九年から"] > 1.44, f"{r4(F0['二〇一九年から'])}・{r4(F1['二〇一九年から'])}"),
         ("2. 見ていない3つの範囲のうち2つ以上で、差の t が3以上", good >= 2, "・".join(r4(d["全部"]["t"]) for d in g.values())),
         ("3. 取り替えて2.53以上・窓3.38以上・2019年から3.65以上・不利でも2.07以上", win(p, p1), s3(p) + "、不利 " + r4(p1["割り引き十二月"])),
         ("4. 5つ目として足して、同じ線", win(q, q1), s3(q) + "、不利 " + r4(q1["割り引き十二月"]))]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in G:
        print("○" if x[1] else "×", x[0], "：", x[2])


if __name__ == "__main__":
    dict(look=look, run=run)[CMD]()
