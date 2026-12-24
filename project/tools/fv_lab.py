#!/usr/bin/env python3
"""4つ一緒に、BTC の急落買いを足した5つ一緒（第101部の「後から足した確かめ」、2026-12-24）。計画書 research/home_crash.md。

使い方：python3 -I -u -W ignore project/tools/fv_lab.py check|run <rh_lab.py が作った rh_ways.npz> <te_lab.py と同じ引数（2003〜2006年の時間足から）>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, NPZ = sys.argv[1:3]
sys.argv = ["x", CMD, *sys.argv[3:]]
import te_lab as T                                                       # noqa: E402

Q, HC, r4, stab = T.Q, T.HC, T.r4, T.stab
OUT = os.path.join(HERE, "..", "research", "home_crash")
SETS = ("abce", "r", "ar", "acr", "abcer")
WAYS = (("国内", "遅れなし"), ("国内", "5分遅れ"), ("Vantage", "遅れなし"))


def one(h):
    G, BF = Q._G["G"], Q._G["BF"]
    A1, A2, S0 = Q.legs()
    rows = []
    for nm, on, W in Q.ACC:
        Q.JX.yen(on)
        K = Q.JX.Book(h, W)
        for r in range(12):
            a1, a2 = Q.JX.mon(K.trades(r)), Q.JX.mon(K.trades(r, 2.0))
            Sa = K.past(r)
            for acc, dl in WAYS:
                if (nm == "国内") != (acc == "国内"):
                    continue
                k = f"{acc}|{dl}|BTC"
                for z in range(5):
                    j = z * 144 + h * 12 + r
                    x = np.r_[np.zeros(24), Z[k][j]]
                    S = dict(S0, a=Sa, r=Z[k + "|V"][j])
                    X = dict(A1, a=a1, r=x)
                    HC.DEC["r"] = float(Z[k + "|12"][j])
                    cut = dict(G["cut"], b=HC.cut_b(.6), r=1.45 / 1.71)
                    for q in SETS:
                        v = BF.blend(X, S, q)
                        rows.append(dict(口座=nm, 急落買い=f"{acc}・{dl}", 組=q, 始まり=h, 月=r + 1, 区切り=z, 一位の窓=stab(v[53:]), 二〇一九年から=stab(v), 二一から二三年=stab(v[24:60]), 二四から二六年=stab(v[60:]), 割り引き十二月=stab(HC.with_dec(X, S, q, cut))))
    return rows


def main():
    global Z
    Z = dict(np.load(NPZ))
    T.put("短い形（11〜13時）")
    with mp.get_context("fork").Pool(4) as p:
        R = pd.DataFrame([x for q in p.map(one, range(12), 1) for x in q])
    g = R.groupby(["口座", "急落買い", "組"], sort=False)
    t = g.median(numeric_only=True).drop(columns=["始まり", "月", "区切り"])
    t["一位を超えた割合"] = g.一位の窓.apply(lambda v: 100 * (v > 1.273).mean())
    print(t.round(2).to_string())
    m = t.loc[("Vantage", "Vantage・遅れなし", "abce")]
    print("4つ一緒は第98部と同じか：", r4(m.一位の窓, 2), r4(m.割り引き十二月, 3), "（3.03・1.558）　急落買いだけは第101部と同じか：", r4(t.loc[("国内", "国内・遅れなし", "r")].一位の窓, 2), "（1.67）")
    assert abs(m.割り引き十二月 - 1.558) < .002
    if CMD == "run":
        t.round(3).to_csv(os.path.join(OUT, "five.csv"))


if __name__ == "__main__":
    main()
