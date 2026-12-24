#!/usr/bin/env python3
"""国内の費用で、値幅ブレイク（工夫なし）の24の形を数え直す（第97部、2026-12-24）。計画書 research/home_rank.md。

使い方：python3 -I -u -W ignore project/tools/hz_lab.py check|run <ドル円の時間足> <bf_lab.py の9つの場所>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import jx_lab as JX                                                      # noqa: E402

BL, ST, NM, M0, M1, COINS, r4, stab = JX.BL, JX.ST, JX.NM, JX.M0, JX.M1, JX.COINS, JX.r4, JX.stab
OUT = os.path.join(HERE, "..", "research", "home_rank")
ACC = (("Vantage", False, JX.VAN), ("国内", True, JX.HOME))
SETS = dict(BTC=("BTC",), ETH=("ETH",), BE=("BTC", "ETH"))
KS = (1, 3, 5, 10)
NFK = 100


class Sess:
    """1つの始まりの時刻。P：選ぶための月の R、E1・E2：本当の費用（1倍・2倍）の月の R。どれも 288 × 119"""
    def __init__(self, s, W, rest):
        self.P, self.E1, self.E2 = {}, {}, {}
        for a in COINS:
            D = BL.Day(a, s)
            B = JX.shut(D) if rest else None
            if W["roll"] is not None:
                D.roll = np.full(len(D.o), ((W["roll"] - s) % 24) * 4)
            p, e1, e2 = (np.zeros((len(ST), NM)) for _ in range(3))
            for j, st in enumerate(ST):
                k, e = JX.fills(D, st, B)
                i = np.where(k < 96)[0]
                day = W["buy"][a] if st[2] > 0 else W["sell"]
                g, f = st[2] * (D.c[i] - e[i]) / D.atr[i], W["c"][a] * e[i] / D.atr[i]
                h = day * e[i] / D.atr[i]
                u = np.where(k[i] <= D.roll[i], h, 0)
                for q, v in ((p, g - f - h), (e1, g - f - u), (e2, g - 2 * f - u)):
                    q[j] = np.bincount(D.m[i], v, NM)[:NM]
            self.P[a], self.E1[a], self.E2[a] = p, e1, e2


def picks(R, r, K):
    """BL.picks と同じ選び方で、上から K 個"""
    out = []
    for b in range(12 + r, NM, 12):
        if b < 20:
            continue
        x = R[:, 11:b]
        sd = x.std(1)
        sc = np.where((sd > 0) & ((x != 0).mean(1) >= .6) & (x.mean(1) > 0), x.mean(1) / np.where(sd > 0, sd, 1), -np.inf)
        q = np.argsort(-sc, kind="stable")[:K]
        out.append((b, min(b + 12, NM), q[np.isfinite(sc[q])]))
    return out


def take(E, pk):
    x = np.zeros(NM)
    for b0, b1, q in pk:
        if len(q):
            x[b0:b1] = E[q, b0:b1].mean(0)
    return x


def one(h):
    """始まり h 時と h+12 時"""
    rows, F = [], []
    rng = np.random.default_rng(970 + h)
    for nm, on, W in ACC:
        JX.yen(on)
        S = {s: Sess(s, W, on) for s in (h, h + 12)}
        for cs, cc in SETS.items():
            T = {s: tuple(sum(d[a] for a in cc) for d in (q.P, q.E1, q.E2)) for s, q in S.items()}
            for K in KS:
                for r in range(12):
                    X = {}
                    for s, (P, E1, E2) in T.items():
                        pk = picks(P, r, K)
                        X[s] = take(E1, pk), take(E2, pk)
                        rows.append(dict(口座=nm, 形=f"RB-{cs}-{K}", 始まり=s, 月=r + 1, **dict(zip(JX.NM_, JX.five(*X[s])))))
                    v, v2 = (sum(X[s][i] for s in X) / 2 for i in (0, 1))
                    rows.append(dict(口座=nm, 形=f"RB2-{cs}-{K}", 始まり=h, 月=r + 1, **dict(zip(JX.NM_, JX.five(v, v2)))))
                if nm == "国内":                                          # でたらめ：毎年、くじで K 個の設定を選ぶ
                    for _ in range(NFK):
                        x = {}
                        for s, (P, E1, _) in T.items():
                            x[s] = take(E1, [(b, min(b + 12, NM), rng.choice(len(ST), K, replace=False)) for b in range(24, NM, 12)])
                            F.append((f"RB-{cs}-{K}", stab(x[s][M0:])))
                        F.append((f"RB2-{cs}-{K}", stab(sum(x.values())[M0:] / 2)))
    return rows, F


def check():
    JX.yen(False)
    S = {s: Sess(s, JX.VAN, False) for s in (0, 12)}
    x = sum(take(sum(q.E1[a] for a in COINS), picks(sum(q.P[a] for a in COINS), 0, 1)) for q in S.values()) / 2
    print("Vantage の RB2-BE-1（9時・1月）：2019年から", r4(stab(x[M0:]), 3), "（第63部は1.487）、1位の窓", r4(stab(x[M1:]), 3))
    assert abs(stab(x[M0:]) - 1.487) < .001
    K = JX.Book(0, JX.VAN)
    y = JX.mon(K.trades(0))
    print("取引を1つずつ並べた計算との差", f"{np.abs(x * .5 - y).max():.1e}")
    assert np.abs(x * .5 - y).max() < 1e-9
    # 上位 K 個の選び方を、ふつうの並べ替えで
    P = sum(S[0].P[a] for a in COINS)
    for b0, _, q in picks(P, 3, 5):
        z = []
        for j in range(len(ST)):
            v = P[j, 11:b0]
            if v.std() > 0 and np.mean(v != 0) >= .6 and v.mean() > 0:
                z.append((-v.mean() / v.std(), j))
        assert [j for _, j in sorted(z)[:5]] == list(q)
    print("上位5個の選び方の数え直し：一致")


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in Q for x in q[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    T = W.groupby(["口座", "形"], sort=False).median(numeric_only=True).drop(columns=["始まり", "月"])
    n = W.groupby(["口座", "形"], sort=False)
    T["一位を超えた割合"] = n.一位の窓.apply(lambda v: 100 * (v > 1.273).mean())
    o = W[(W.始まり == 0) & (W.月 == 1)].set_index(["口座", "形"])
    T["九時一月の一位の窓"], T["九時一月の二〇一九年から"] = o.一位の窓, o.二〇一九年から
    F = pd.DataFrame([x for q in Q for x in q[1]], columns=["形", "v"]).groupby("形").v
    T["でたらめの九五"] = [F.quantile(.95)[k[1]] if k[0] == "国内" else np.nan for k in T.index]
    T["くじの真ん中"] = [F.median()[k[1]] if k[0] == "国内" else np.nan for k in T.index]      # 後から足した：設定をくじで選んだ時の真ん中
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(2).to_string())
    g = T.loc["国内"]
    a, me = g.一位の窓.idxmax(), g.loc["RB2-BE-1"]
    m = g.loc[a]
    print("第93部との照らし合わせ（RB2-BE-1 国内）：", r4(me.二〇一九年から), r4(me.一位の窓), "（1.21・1.13）")
    assert abs(me.二〇一九年から - 1.21) < .02 and abs(me.一位の窓 - 1.13) < .02
    L = [("1. 候補の1位の窓の真ん中が1.27を超える", m.一位の窓 > 1.273, f"{a} {r4(m.一位の窓)}"),
         ("2. 候補が★の決まりを守る", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > m.でたらめの九五, f"2019年から{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめの95%点{r4(m.でたらめの九五)}"),
         ("3. 候補がオススメの形より0.10以上よい（1位の窓・2019年から）", min(m.一位の窓 - me.一位の窓, m.二〇一九年から - me.二〇一九年から) >= .1, f"{r4(me.一位の窓)} → {r4(m.一位の窓)}、{r4(me.二〇一九年から)} → {r4(m.二〇一九年から)}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in L:
        print("○" if x[1] else "×", x[0], "：", x[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
