#!/usr/bin/env python3
"""5年続けた時の元手（もうけを足す・引き出す・毎月足す）。税金・癖の弱まり・やめる線こみ（第252部、2026-12-27）。計画書 research/five_years.md。

使い方：python3 -I -W ignore project/tools/td_lab.py <柱の npz（half/legs.npz）> <国内だけの形の npz（home7.npz、S&P500 用）> [1.5]
        最後に1.5を付けると、本命の形のやめる線を1.5倍（第253部で決めた深さ）にして、research/after_line/ に書き出す
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEEP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.
OUT = os.path.join(HERE, "..", "research", "after_line" if DEEP != 1 else "five_years")
PRE = "five_" if DEEP != 1 else ""
os.makedirs(OUT, exist_ok=True)
Z, H = np.load(sys.argv[1]), np.load(sys.argv[2])
BASE, BOX, N, YEARS = 975_000., 168_750., 40_000, 5
POOL = .000103 * 245 / 12 * 1.25 * BOX                                   # 昼の株が、市場の上がりだけでもらっている1か月の円（第231部）
WEAK = dict(v=.038, m=.038, y=.038, d=.066)                              # 1年ごとの弱まり（第231部）
KIND = dict(b="fx", e="fx", v="st", m="st", d="st", y="hold", g="hold", a="comp")
s = lambda x: x / BOX                                                    # noqa: E731
FORM = {"形 N5 夕方版": (dict(b=1, e=1, v=1.5, d=1, y=s(70_312), g=s(70_312)), 60_000.), "形 N30 夕方版": (dict(b=1, e=1, m=1.75, d=1, y=s(49_375), g=s(49_375)), 65_000.),
        "形 V6 夕方版": (dict(a=.5, b=1, e=1, v=1.5, d=1), 70_000.), "いまのまま（オススメの形だけ）": (dict(a=1), 151_000.)}
FORM = {k: (w, x * (1 if k[0] == "い" else DEEP)) for k, (w, x) in FORM.items()}
CASE = ("ふつう", "追い風なし", "2年目に夜と昼が消える", "2年目に全部消える")
FLOW = ("足す", "引き出す", "毎月足す")

rng = np.random.default_rng(252)
RI, ST = rng.integers(0, 144, N), rng.integers(0, 93, (N, 4 * YEARS))
MI = (ST[:, :, None] + np.arange(3)).reshape(N, 12 * YEARS)


def level(k, case):
    """柱 k の、年ごとの平均（1口・1か月の円）"""
    y = Z["y_" + k]
    mean, late = y.mean(1), y[:, -23:].mean(1)
    base = np.minimum(float(Z["cut_" + k]) * mean, late)
    dead = np.broadcast_to(np.ravel(Z["dead_" + k]), (144,)) if np.ravel(Z["dead_" + k]).size > 1 else np.full(144, float(Z["dead_" + k]))
    if case == "追い風なし":
        base = np.full(144, float(Z["mu_" + k])) if "mu_" + k in Z.files else 0 * base if k in "abg" else base - (POOL if k == "d" else 0)
    v = np.array([base * (1 - WEAK.get(k, 0.)) ** t for t in range(YEARS)]).T
    if case[:3] == "2年目":
        gone = "vmd" if "夜と昼" in case else "vmdybe"
        if k in gone:
            v[:, 1:] = dead[:, None]
    return v


def paths(form, case):
    """種類ごとの、道×60か月の円（倍率1の時）"""
    o = {g: np.zeros((N, 12 * YEARS)) for g in ("fx", "st", "hold", "comp")}
    yr = np.arange(12 * YEARS) // 12
    for k, q in FORM[form][0].items():
        y = Z["y_" + k]
        o[KIND[k]] += q * ((y - y.mean(1, keepdims=True))[RI[:, None], MI] + level(k, case)[RI][:, yr])
    return o


def tax(G):
    """税の種類ごとの1年の円から、税金（所得税20%の人。第203部と同じ数え方）"""
    own = np.maximum(G["fx"], 0) + np.maximum(G["comp"], 0)
    small = own <= 200_000
    t = np.maximum(G["fx"], 0) * np.where(small, .05, .20315) + np.maximum(G["comp"], 0) * np.where(small, .10, .20 * 1.021 + .10)
    return t + .20315 * np.maximum(G["st"] + G["hold"], 0)


def walk(form, case, flow, P):
    cap, pot, put = np.full(N, BASE), np.zeros(N), np.full(N, BASE)
    live, cum, top, stop = np.ones(N, bool), np.zeros(N), np.zeros(N), np.full(N, 999)
    out = []
    for t in range(YEARS):
        k = np.clip(cap / BASE, .25, 3.)
        big = (cap >= 2_000_000) & (form == "形 N5 夕方版")
        line = np.where(big, FORM["形 N30 夕方版"][1], FORM[form][1])
        G = {g: np.zeros(N) for g in P[form]}
        for m in range(12 * t, 12 * t + 12):
            u = {g: np.where(big, P["形 N30 夕方版"][g][:, m], P[form][g][:, m]) if form == "形 N5 夕方版" else P[form][g][:, m] for g in G}
            tot = sum(u.values())
            cum += np.where(live, tot, 0)
            for g in G:
                G[g] += np.where(live, k * u[g], 0)
            top = np.maximum(top, cum)
            hit = live & (top - cum >= line)
            stop[hit], live = m + 1, live & ~hit
        cap = cap + sum(G.values()) - tax(G)
        if flow == "引き出す":
            x = np.maximum(cap - BASE, 0)
            cap, pot = cap - x, pot + x
        if flow == "毎月足す":
            cap, put = cap + 360_000, put + 360_000
        w = cap + pot
        out.append(dict(形=form, 場合=case, お金=flow, 年=t + 1, 真ん中=np.median(w), 悪い5=np.quantile(w, .05), 悪い1=np.quantile(w, .01), 良い5=np.quantile(w, .95), 入れたお金=put[0], 入れたお金を下回る=100 * (w < put).mean(),
                        止まった道=100 * (stop < 999).mean(), 倍率の真ん中=np.median(k), 口座の真ん中=np.median(cap), 引き出した真ん中=np.median(pot)))
    return out, w


def hold():
    """S&P500 を97.5万円ぶん持つだけ（税金なし。平均は54%に割り引く）"""
    r = H["s"][:, 108:203] / 225_000.
    r = r - r.mean(1, keepdims=True) + float(H["cut"][2]) * r.mean(1, keepdims=True)
    p, o = np.cumprod(1 + r[RI % 24][np.arange(N)[:, None], MI], 1) * BASE, []
    for t in range(YEARS):
        w = p[:, 12 * t + 11]
        o.append(dict(形="S&P500 を持つだけ", 場合="ふつう", お金="足す", 年=t + 1, 真ん中=np.median(w), 悪い5=np.quantile(w, .05), 悪い1=np.quantile(w, .01), 良い5=np.quantile(w, .95), 入れたお金=BASE, 入れたお金を下回る=100 * (w < BASE).mean()))
    return o


rows, last = [], {}
for case in CASE:
    P = {f: paths(f, case) for f in FORM}
    if case == "ふつう":                                                  # 検算：1年目の税の前の円が、前の資料の「これからの1年」と合うか
        for f in FORM:
            a = sum(v[:, :12].sum(1) for v in P[f].values())
            print("検算", f, "これからの1年（税の前）", round(np.median(a) / 1e4, 1), "　悪い5%", round(np.quantile(a, .05) / 1e4, 1))
    for f in FORM:
        if f == "形 N30 夕方版":
            continue
        for flow in FLOW:
            o, w = walk(f, case, flow, P)
            rows += o
            last[f, case, flow] = w
rows += hold()
T = pd.DataFrame(rows)
T.round(2).to_csv(os.path.join(OUT, PRE + "paths.csv"), index=False)
X = T.copy()
yen = ["真ん中", "悪い5", "悪い1", "良い5", "入れたお金", "口座の真ん中", "引き出した真ん中"]
X[yen] = X[yen] / 1e4
print(X[X.年.isin([1, 3, 5])].round(1).to_string(index=False))
g = lambda case, flow, c: float(T[(T.形 == "形 N5 夕方版") & (T.場合 == case) & (T.お金 == flow) & (T.年 == 5)][c].iloc[0])      # noqa: E731
L = [("1 ふつう・足す：5年後に元手を下回る道が5%以下", g("ふつう", "足す", "入れたお金を下回る") <= 5, round(g("ふつう", "足す", "入れたお金を下回る"), 2)),
     ("2 追い風なし・足す：同じ割合が10%以下", g("追い風なし", "足す", "入れたお金を下回る") <= 10, round(g("追い風なし", "足す", "入れたお金を下回る"), 2)),
     ("3 2年目に夜と昼が消えても、悪い5%の道で元手の90%以上", g("2年目に夜と昼が消える", "足す", "悪い5") >= .9 * BASE, round(g("2年目に夜と昼が消える", "足す", "悪い5") / 1e4, 1)),
     ("4 5年後の合計は、ふつう・追い風なしの真ん中と悪い5%の4つとも「足す」が多い", all(g(c, "足す", q) > g(c, "引き出す", q) for c in CASE[:2] for q in ("真ん中", "悪い5")),
      [(round(g(c, "足す", q) / 1e4, 1), round(g(c, "引き出す", q) / 1e4, 1)) for c in CASE[:2] for q in ("真ん中", "悪い5")]),
     ("5 ふつう：癖が残っているのに止まる道が、5年で20%以下", g("ふつう", "足す", "止まった道") <= 20, round(g("ふつう", "足す", "止まった道"), 1))]
pd.DataFrame([dict(線=a, 判定="○" if b else "×", 数字=str(c)) for a, b, c in L]).to_csv(os.path.join(OUT, PRE + "lines.csv"), index=False)
for a, b, c in L:
    print("○" if b else "×", a, c)
