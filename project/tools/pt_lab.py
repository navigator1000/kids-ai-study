#!/usr/bin/env python3
"""証券会社の条件が思っていたのと違った時、形 D はどこまで残るか（第175部、2026-12-25）。計画書 research/broker_cases.md。

使い方
  python3 -I -W ignore project/tools/pt_lab.py <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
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
OUT = os.path.join(HERE, "..", "research", "broker_cases")
FORM = {"D": (10, 1.75), "D5": (5, 1.5)}


def sheet():
    i, s, j, Z = P.load("main")
    _, st = np.unique(i, return_index=True)
    en, L = np.r_[st[1:], len(i)], np.empty(len(i))
    for a, b in zip(st, en):
        L[a:b] = P.pos(Z["lin"][a:b]) + P.pos(Z["tree"][a:b])
    return dict(i=i, s=s, j=j, L=L, st=st, en=en, g=W.N[s, j], tk=W.TICK[i, j], yen=W.YEN[i - 1, j], last=R.LAST[i, j])


def play(T, n, put, again=True, lack=None, part=1.0):
    """日ごとの円・1ティックの円・買った円。again=False は前の晩の銘柄を外す。lack は扱っていない銘柄の印"""
    r, t, y = (np.zeros(len(M.DAY)) for _ in range(3))
    old = set()
    for a, b in zip(T["st"], T["en"]):
        o = np.argsort(-T["L"][a:b], kind="stable")[:60] + a
        c = T["j"][o]
        k = np.ones(len(o), bool)
        if not again:
            k &= ~np.isin(c, list(old))
        if lack is not None:
            k &= ~lack[c]
        o = o[k][:n]
        e = T["s"][a]
        q = np.minimum(np.floor(part * put / n / T["yen"][o]), 99) * T["last"][o]
        f = np.isfinite(T["g"][o])
        r[e], t[e], y[e] = (np.nan_to_num(T["g"][o]) * q).sum(), (T["tk"][o] * q * f).sum(), (q * f).sum()
        old = set(T["j"][o].tolist())
    return r, t, y


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, T = np.load(ARG[1]), F.draws(), sheet()
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    on = (W.M >= 120) & (W.M < 215)
    rows = []
    for f, (n, a) in FORM.items():
        b, put = (4 - a) / 3, a * R.PUT
        y2, y4 = (tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=x)[0])) for x in (2.0, 4.0))
        tot = lambda v, c, y: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (y, .75)], dr)      # noqa: E731, B023

        def add(nm, r, t, y, fee=0.0):
            m, k = Q.month(r - fee * y), Q.month(t)                      # noqa: B023
            q, w = tot(m, .748, y2), tot(m - k, .597, y4)                # noqa: B023
            v = "使ってよい" if q["割り引き十二月"] >= 2.43 and w["割り引き十二月"] >= 1.887 else "量を減らして様子を見る" if q["割り引き十二月"] >= 1.887 else "使わない"
            return dict(形=f, 場合=nm, 夜の株だけ=stab(m[120:215]), 一晩=100 * (r - fee * y)[on].sum() / y[on].sum(), 年の万円=12 * m[120:215].mean() / 1e4, 割り引き十二月=q["割り引き十二月"], 一位の窓=q["一位の窓"], 二〇一九年から=q["二〇一九年から"], 不利を重ねる=w["割り引き十二月"], 割り引いた一年=q["割り引き一年"], 悪い5=q["悪い5パーセント"], 見分け=v)      # noqa: B023

        z = play(T, n, put)
        rows += [add("0 全部そろう", *z), add("1 今朝売った銘柄を買い直せない", *play(T, n, put, again=False)), add("2・3 売ったお金がその日に使えない（量が半分）", *play(T, n, put, part=.5))]
        for x in (.1, .3):
            u = [add("4 扱いのない銘柄%d割" % round(10 * x), *play(T, n, put, lack=np.random.default_rng(175 + q).random(len(K.CODE)) < x)) for q in range(20)]
            o = sorted(u, key=lambda v: v["割り引き十二月"])
            rows.append(dict(o[10], 場合=o[10]["場合"] + f"（20組の真ん中、いちばん下{o[0]['割り引き十二月']:.2f}）"))
        rows += [add(f"5 費用が毎晩{100 * c:.2f}%", *z, fee=c) for c in (.0003, .0005, .001, .002)]
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "cases.csv"), index=False)
    print(X.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
