#!/usr/bin/env python3
"""新しい1位の候補の守り：1つが効かなくなった時の損・やめる線（第131部、2026-12-25）。計画書 research/home_night_start.md。

使い方
  python3 -I -W ignore project/tools/ne_lab.py run <sv_lab.py の prep の npz> <kr_lab.py run が書き出した月の円の npz> [nd_lab.py run が書き出した月の円の npz]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "home_night_start")
JA = dict(b="ドル円の仲値の後の売り", e="ユーロドルの2時間の売り", s="S&P500", g="金", t="現物トレンド", n="夜だけの日本株")
YEN = 161.53
FEE = dict(b=.006 * 30_000 * 74 / 12, e=.00007 * 10_000 * YEN * 250 / 12)  # 1か月の費用（円）：ドル円は年74回、ユーロドルは年250回
CUT_N, PUT = .748, 168_750
stab = lambda v: float(np.mean(v) / np.std(v, ddof=1) * 12 ** .5)        # noqa: E731


def fall(v):
    q = np.cumsum(v, 1)
    return np.maximum.accumulate(np.maximum(q, 0), 1) - q


def line(good, step):
    top, x = fall(good).max(1), step
    while (top >= x - 1e-9).mean() > .10:
        x += step
    return x


hit = lambda v, x, m: 100 * float((fall(v)[:, :m].max(1) >= x - 1e-9).mean())   # noqa: E731


def run():
    os.makedirs(OUT, exist_ok=True)
    H, Q = np.load(ARG[0]), np.load(ARG[1])
    i, j = np.arange(120) % 24, np.arange(120) % 20
    cut = dict(zip("besgt", H["cut"]), n=CUT_N)
    w = dict(b=1, e=1, s=.75, g=.75, t=.75)
    V = {k: a * H[k][i][:, 108:] for k, a in w.items()}                  # 2019年1月〜2026年11月、120通り
    V["n"] = Q["yen"][j][:, 120:215]
    tick = Q["tick"][:, 120:215].mean()
    mean = {k: v.mean(1, keepdims=True) for k, v in V.items()}
    dead = dict(b=-FEE["b"], e=-FEE["e"], s=0.0, g=0.0, t=0.0, n=-tick)
    G = {k: v - (1 - cut[k]) * mean[k] for k, v in V.items()}            # 効いている（割り引いた）世界
    B = {k: v - mean[k] + dead[k] for k, v in V.items()}                 # 効かなくなった世界
    rng = np.random.default_rng(131)
    a, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    P = {(k, d): (B if d else G)[k][a[:, None], tt] for k in V for d in (0, 1)}
    tot = lambda bad: sum(P[k, int(k in bad)] for k in V)                # noqa: E731
    R = []
    for nm, bad in (("6つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in V), ("国内FX の2つが同時に効かない", "be"), ("現物の4つが同時に効かない", "sgtn"), ("6つとも効かない", "besgtn")):
        y = tot(bad)[:, :12].sum(1)
        R.append(dict(世界=nm, 記号=bad, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
    R = pd.DataFrame(R)
    R.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    print(R.round(0).to_string(index=False), "\n効かない時の1年の費用（円）", {JA[k]: round(12 * v) for k, v in dead.items() if v})
    L = []
    for nm, good, bad, st in (("全体（6つの合計）", tot(""), tot("besgtn"), 1000), *((JA[k], P[k, 0], P[k, 1], 500) for k in "ben")):
        x = line(good, st)
        L.append(dict(線=nm, 円=x, 間違ってやめる3年=hit(good, x, 36), 気づける1年=hit(bad, x, 12), 気づける2年=hit(bad, x, 24), 気づける3年=hit(bad, x, 36)))
    if len(ARG) > 2:                                                     # 参考：点数 e（第130部）
        E = np.load(ARG[2])
        v = E["yen"][j][:, 120:215]
        m = v.mean(1, keepdims=True)
        g, d = (v - m + .649 * m)[a[:, None], tt], (v - m - E["tick"][:, 120:215].mean())[a[:, None], tt]
        x = line(g, 500)
        L.append(dict(線="参考：夜だけの日本株（点数 e）", 円=x, 間違ってやめる3年=hit(g, x, 36), 気づける1年=hit(d, x, 12), 気づける2年=hit(d, x, 24), 気づける3年=hit(d, x, 36)))
    L = pd.DataFrame(L).set_index("線")
    L.round(1).to_csv(os.path.join(OUT, "stops.csv"))
    print(L.round(1).to_string())
    X = sum(V.values())
    deep = fall(X).max(1)
    x = L.円.iloc[0]
    full = sum(a_ * H[k][i] for k, a_ in w.items())[:, 7:] + Q["yen"][j][:, 19:215]
    y12 = lambda z: np.array([[v[q:q + 12].sum() for q in range(z.shape[1] - 11)] for v in z])   # noqa: E731
    now = fall(full)[:, -1]
    n12 = y12(Q["yen"][:, 19:215])
    print("本当の並び（2019年から）で全体の線に触れる組", round(100 * float((deep >= x).mean()), 1), "%　いちばん深い落ち込みの真ん中", round(np.median(deep)), "　2010年8月からの、12か月のいちばん悪い合計（真ん中）", round(np.median(y12(full).min(1))),
          "　いま（2026年11月の月末）の、いちばん高い所からの下がり", round(np.median(now)), "　夜の日本株のいちばん悪い12か月", round(np.median(n12.min(1))), "　その線に触れる組（2010年から）", round(100 * float((fall(Q["yen"][:, 19:215]).max(1) >= L.円.iloc[3]).mean())), "%")
    f = lambda k: 12 * float(np.median(mean[k])) * cut[k]                # noqa: E731
    bad8 = dict(S500=-.5 * PUT, 金=-.15 * PUT, トレンド=0.0, 夜の日本株=float(np.median(n12.min(1))), ドル円=f("b"), ユーロドル=f("e"))
    print("2008年のような年の1年の合計（円）", {k: round(v) for k, v in bad8.items()}, "合計", round(sum(bad8.values())))
    one = R[R.記号.str.len() == 1]
    be = R[R.記号 == "be"].iloc[0]
    G_ = [("1. どれか1つが効かなくなっても、1年の真ん中がプラスで、マイナスが20%以下", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん高いマイナス{one.一年のマイナス.max():.1f}%"),
          ("2. 国内FX の2つが同時に効かなくなっても、1年の真ん中がプラス", be.一年の真ん中 > 0, f"{be.一年の真ん中:,.0f}円、マイナス{be.一年のマイナス:.1f}%"),
          ("3. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", L.気づける2年.iloc[0] >= 70, f"線{x:,.0f}円、{L.気づける2年.iloc[0]:.0f}%"),
          ("4. 夜の日本株の線：3年で気づける割合が50%以上", L.気づける3年.iloc[3] >= 50, f"線{L.円.iloc[3]:,.0f}円、{L.気づける3年.iloc[3]:.0f}%"),
          ("5. 本当の並びで、全体の線に触れる組が10%以下", (deep >= x).mean() <= .10, f"{100 * (deep >= x).mean():.1f}%")]
    pd.DataFrame(G_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G_:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
