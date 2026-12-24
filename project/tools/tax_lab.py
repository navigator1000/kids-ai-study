#!/usr/bin/env python3
"""税金を引いた後に、いくら残るか（第53部、2026-12-24）。計画書 research/after_tax.md。

使い方：python3 -I -W ignore project/tools/tax_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> <2010〜2016年の1分足> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[8]
sys.argv = sys.argv[:8] + ["x"]
import mx_lab as X                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "after_tax")
CAP, N, NY, r4 = X.CAP, 40_000, 10, X.r4
FREE = 200_000.0
A = X.Y.A


def overseas(p, inc):
    """1年の損益（円）→ 税。20万円以下は住民税だけ"""
    return np.where(p <= 0, 0.0, np.where(p <= FREE, .10 * p, (.10 + inc * 1.021) * p))


def domestic(P):
    """N × 年。損は3年まで持ち越す（古い損から使う）"""
    tax = np.zeros_like(P)
    old = np.zeros((len(P), 3))                                          # 3年前・2年前・1年前の、まだ使っていない損
    for j in range(P.shape[1]):
        g = np.maximum(P[:, j], 0.0)
        for q in range(3):
            u = np.minimum(g, old[:, q])
            g, old[:, q] = g - u, old[:, q] - u
        tax[:, j] = np.where(g <= FREE, .05 * g, .20315 * g)
        old = np.c_[old[:, 1:], np.maximum(-P[:, j], 0.0)]
    return tax


def years():
    """10年分の、1年ごとの損益（97.5万円の時の円）。{形: N × 10}"""
    rng = np.random.default_rng(53)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, NY, 4))
    m = (s[..., None] + np.arange(3)).reshape(N, -1)
    rb = (A[i[:, None], m] * CAP / 100).reshape(N, NY, 12).sum(2)
    g, n = X.table(X.trades(), "s", 2010, 2025)
    y = (g.sum(1) - 1.6 * n.sum(1))[rng.integers(0, len(g), (N, NY))] * 0.3 * 1000
    return {"オススメの形だけ": rb, "＋仲値の後の売り 0.3ロット": rb + y}


def check():
    Y = years()
    for k, p in Y.items():
        print(k, "1年の平均", round(p.mean()), "円　真ん中", round(np.median(p)), "円　マイナスの年", r4(100 * (p < 0).mean(), 1), "%　20万円を超える年", r4(100 * (p > FREE).mean(), 1), "%")
    # 手で確かめる
    assert overseas(np.array([-5e4, 1e5, 2e5, 3e5]), .2).round(2).tolist() == [0, 10000, 20000, round(3e5 * (.1 + .2042), 2)]
    t = domestic(np.array([[-3e5, 1e5, 4e5, -1e5, 0, 0, 0, 2e6]], float))[0]
    # 1年目 −30万円 → 2年目の10万円に10万円、3年目の40万円に20万円を使う（残り20万円に5%）。4年目の −10万円は5〜7年目だけに使えるので、8年目は全額に課税
    assert t.round(2).tolist() == [0, 0, 10000, 0, 0, 0, 0, round(2e6 * .20315, 2)], t
    print("手で作った例は合う")
    # 部品を使わない数え直し（1人ずつ、持ち越しを年の札つきで）
    P = Y["＋仲値の後の売り 0.3ロット"][:300] * 5
    T, bad = domestic(P), 0
    for k in range(len(P)):
        L = []
        for j, p in enumerate(P[k]):
            g = max(p, 0.0)
            for q in L:
                if j - q[0] <= 3:
                    u = min(g, q[1])
                    g, q[1] = g - u, q[1] - u
            bad += abs(T[k, j] - (.05 * g if g <= FREE else .20315 * g)) > 1e-6
            L.append([j, max(-p, 0.0)])
    print("持ち越しの数え直し", P.size, "年、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    Y, rows = years(), []
    for cap in (97.5, 195, 500, 1000):
        k = cap / 97.5
        for nm, p in Y.items():
            P = p * k
            dom = domestic(P)
            for inc in (.10, .20, .33):
                t = overseas(P, inc)
                net, netd = (P - t).mean(), (P - dom).mean()
                rows.append(dict(資金万円=cap, 形=nm, 所得税の率=f"{int(100 * inc)}%", 税の前=round(P.mean(), -2), 税=round(t.mean(), -2), 手取り=round(net, -2), 残る割合=r4(100 * net / P.mean(), 1), 手取りの利回り=r4(100 * net / (cap * 1e4), 2), 国内なら手取り=round(netd, -2), 国内との差_資金の何パーセント=r4(100 * (netd - net) / (cap * 1e4), 2),
                                 二十万円を超える年=r4(100 * (P > FREE).mean(), 0), 十年の合計がマイナス_税の後=r4(100 * ((P - t).sum(1) < 0).mean(), 1), 十年の合計がマイナス_税の前=r4(100 * (P.sum(1) < 0).mean(), 1)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "net.csv"), index=False)
    print(D.to_string(index=False))
    a = D[(D.資金万円 == 97.5)]
    print("見方1（97.5万円、いちばん少なく残る形と率）", a.残る割合.min(), "% →", "考えを変えることはない" if a.残る割合.min() >= 85 else "使い方に書く候補")
    for (c, i), g in D.groupby(["資金万円", "所得税の率"]):
        q = g.set_index("形").手取り
        assert len(q) == 2
        if q.iloc[1] <= q.iloc[0]:
            print("順番が入れ替わる：", c, i)
    # 国内との差が1%を超える資金
    p = Y["＋仲値の後の売り 0.3ロット"]
    for inc in (.10, .20, .33):
        for cap in np.arange(50, 3001, 10):
            P = p * cap / 97.5
            if ((overseas(P, inc) - domestic(P)).mean()) / (cap * 1e4) > .01:
                print("国内との差が1年に資金の1%を超えるのは、所得税", int(100 * inc), "% の人で", cap, "万円から")
                break
        else:
            print("所得税", int(100 * inc), "% の人では、3,000万円まで1%を超えない")
    # 20万円の段差
    for inc in (.10, .20, .33):
        r = .10 + inc * 1.021
        print("20万円の段差：所得税", int(100 * inc), "% なら、利益が20万円を超えて", r4(FREE * .9 / (1 - r) / 1e4, 1), "万円になるまでは、20万円ちょうどの時（手取り18万円）より手取りが少ない")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
