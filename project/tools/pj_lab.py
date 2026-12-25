#!/usr/bin/env python3
"""ふつうの100株の注文だけで夜の株を回す形 E（第168部、2026-12-25）。計画書 research/plain_night.md。

使い方
  python3 -I -W ignore project/tools/pj_lab.py <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
sys.argv = ["x", "none", *ARG[:4]]
import pc_lab as C                                                       # noqa: E402
P, M, F, R, W, K, Q, A, HOLD, stab, s3 = C.P, C.M, C.F, C.R, C.W, C.K, C.Q, C.A, C.HOLD, C.stab, C.s3
OUT = os.path.join(HERE, "..", "research", "plain_night")
FORM = dict(E2=dict(n=2, cap=1476, least=100e3, slot=1.75), E3=dict(n=3, cap=1125, least=50e3, slot=2.0))
EARLY = dict(E2=(.198, .034), E3=(.261, .054))                          # 2014〜18年の1晩の平均（費用の前、%）と費用。下調べの数字


def sheet(key):
    """点数・費用（往復のティック × 1ティックの割合）・100株の円をそろえた、行の表"""
    i, s, j, Z = P.load(key)
    sh = pd.DataFrame(np.nan_to_num(K.V) / np.where(W.YEN > 0, W.YEN, np.nan)).rolling(60, min_periods=30).mean().to_numpy()[i - 1, j]
    _, st = np.unique(i, return_index=True)
    en, L = np.r_[st[1:], len(i)], np.empty(len(i))
    for a, b in zip(st, en):
        L[a:b] = P.pos(Z["lin"][a:b]) + P.pos(Z["tree"][a:b])
    g = W.N[s, j]
    cost = np.minimum(np.exp(7.581 - .704 * np.log(np.maximum(np.nan_to_num(sh, nan=1), 1))), 6.) * W.TICK[i, j]
    return dict(i=i, s=s, j=j, L=L, st=st, en=en, sh=sh, yen=W.YEN[i - 1, j], g=np.nan_to_num(g), cost=np.where(np.isfinite(g), cost, 0), hold=100 * R.LAST[i, j])


def play(T, n, cap, least, rng=None, book=None, **_):
    """日ごとの円（費用の前）・費用の円・選んだ銘柄の平均（費用の前）・その費用・条件に合う銘柄の平均"""
    r, c = np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    m, f, u = (np.full(len(M.DAY), np.nan) for _ in range(3))
    for a, b in zip(T["st"], T["en"]):
        q = a + np.flatnonzero((T["yen"][a:b] <= cap) & (T["sh"][a:b] >= least))
        if len(q) < n:
            continue
        o = rng.choice(q, n, replace=False) if rng is not None else q[np.argsort(-T["L"][q], kind="stable")[:n]]
        e = T["s"][a]
        r[e], c[e] = (T["g"][o] * T["hold"][o]).sum(), (T["cost"][o] * T["hold"][o]).sum()
        m[e], f[e], u[e] = T["g"][o].mean(), T["cost"][o].mean(), T["g"][q].mean()
        if book is not None:
            book += [(T["i"][a], e, x) for x in o]
    return r, c, m, f, u


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, T, B = np.load(ARG[1]), F.draws(), sheet("main"), sheet("B")
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    late, rows, V = (W.M >= 120) & (W.M < 215), [], []
    for f, k in FORM.items():
        bk, b = [], (4 - k["slot"]) / 3
        r, c, m, w, u = play(T, book=bk, **k)
        x, y = Q.month(r - c), Q.month(r - 2 * c)
        on = late & np.isfinite(m)
        now = lambda z: float(np.clip((EARLY[f][0] - z * EARLY[f][1]) / (100 * (m[on] - z * w[on]).mean()), 0, .75)) if (m[on] - z * w[on]).mean() > 0 else 0.0      # noqa: E731, B023
        d = m[on] - w[on] - u[on]
        fake = np.quantile([stab(Q.month(np.subtract(*play(T, rng=np.random.default_rng(1000 + q), **k)[:2]))[120:215]) for q in range(300)], .95)
        rb, cb = play(B, **k)[:2]
        y2 = tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=2.0)[0]))
        tot = lambda v, x_: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), x_), (y2, .75)], dr)      # noqa: E731, B023
        fee = Q.month(c)[120:215].mean()
        q1, q2, q3 = tot(x, now(1)), tot(y, now(2)), tot(x - x[120:215].mean() - fee, 1.0)
        rows.append(dict(形=f, 夜の株だけ=stab(x[120:215]), 費用2倍=stab(y[120:215]), 二一から二三年=stab(x[144:180]), 二四から二六年=stab(x[180:215]), 窓=stab(x[173:215]), 一晩=100 * m[on].mean(), 費用=100 * w[on].mean(),
                         範囲との差のt=d.mean() / d.std() * len(d) ** .5, 年の万円=x[120:215].mean() * 12 / 1e4, 悪い月=x[120:215].min(), 悪い晩=(r - c)[on].min(), 晩=int(on.sum()), 割り引き=now(1), くじの95=fake, 一から五百位=stab(Q.month(rb - cb)[120:215]), 十二月=x[215]))
        v = rows[-1]
        L = [("1. 割り引き＋12月2.14以上・窓3.14以上・2019年から3.21以上", q1["割り引き十二月"] >= 2.14 and round(q1["一位の窓"], 2) >= 3.14 and round(q1["二〇一九年から"], 2) >= 3.21, f"{s3(q1)}、割り引いた1年{q1['割り引き一年']:,.0f}円、悪い5%{q1['悪い5パーセント']:,.0f}円"),
             ("2. 費用が2倍でも1.887以上・窓2.88以上", q2["割り引き十二月"] >= 1.887 and round(q2["一位の窓"], 2) >= 2.88, s3(q2)),
             ("3. 夜の株だけ1.5以上・前後半とも0.8以上", v["夜の株だけ"] >= 1.5 and min(v["二一から二三年"], v["二四から二六年"]) >= .8, f"{v['夜の株だけ']:.2f}（{v['二一から二三年']:.2f}・{v['二四から二六年']:.2f}）"),
             ("4. くじ300組の95%より上", v["夜の株だけ"] > fake, f"{v['夜の株だけ']:.2f} と {fake:.2f}"),
             ("5. 効かなくなっても、真ん中がプラス・マイナス30%以下", q3["割り引き一年"] > 0 and q3["マイナスの見込み"] <= 30, f"{q3['割り引き一年']:,.0f}円、マイナス{q3['マイナスの見込み']:.0f}%"),
             ("6. 1〜500位でも0.5以上", v["一から五百位"] >= .5, f"{v['一から五百位']:.2f}")]
        print(f"\n形 {f}")
        for z in L:
            print("○" if z[1] else "×", z[0], "：", z[2])
            V.append(dict(形=f, 線=z[0], 通ったか=bool(z[1]), 数字=z[2]))
        pd.DataFrame([(str(M.DAY[a]), str(M.DAY[e]), str(K.CODE[T["j"][o]]), round(float(T["hold"][o]) / 100, 1), round(100 * float(T["g"][o]), 3), round(100 * float(T["cost"][o]), 3)) for a, e, o in bk], columns=["買った日", "売った日", "銘柄", "終値", "夜の成績", "見積もった費用"]).to_csv(os.path.join(ARG[3], f"plain_{f}.csv"), index=False)
    D = pd.DataFrame(rows)
    D.round(3).to_csv(os.path.join(OUT, "alone.csv"), index=False)
    pd.DataFrame(V).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print("\n" + D.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
