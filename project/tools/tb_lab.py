#!/usr/bin/env python3
"""週1回の一覧を、何曜日の夕方に作るとよいか（第250部、2026-12-27）。計画書 research/list_day.md。

使い方（引数は sr_lab.py と同じ12個）
  python3 -I -W ignore project/tools/tb_lab.py check <11個> <2010〜13年の点数の置き場>     道具の確かめ：毎日作る夕方版が、第242部・第244部の道具と同じ円になるか
  python3 -I -W ignore project/tools/tb_lab.py run   <11個> <2010〜13年の点数の置き場>     成績と線
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT, BACK, ML = os.path.join(HERE, "..", "research", "list_day"), ARG[11], ARG[3]
sys.argv = ["x", "none", *ARG[:11]]
import rj_lab as J                                                       # noqa: E402
M, W, L, Q, D, V, R, C, K = J.M, J.W, J.L, J.Q, J.D, J.V, J.R, J.C, J.J
ERA = {"2010〜13年": (range(2010, 2014), "2010-09-01", "2014-01-01", BACK, slice(20, 60)), "2014〜18年": (range(2014, 2019), "2014-01-06", "2019-01-01", ML, slice(60, 120))}
stab = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                     # noqa: E731
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def rows(*w):
    """買う日 i の一覧を作った行。w：作る夕方（0は週末、1〜4は月〜木曜）。2つ以上なら、その日ごとに作り直す。空なら毎日"""
    if not w:
        return np.arange(len(M.DAY)) - 1
    a = [(M.DAY.astype("datetime64[D]").astype(int) + 3 - x) // 7 for x in w]
    r = np.zeros(len(M.DAY), int)
    for i in range(1, len(M.DAY)):
        r[i] = i - 1 if any(b[i] != b[i - 1] for b in a) else r[i - 1]
    return r


PLAN = {"夕方版（毎日）": (), "金曜（いまの週末版）": (0,), "月曜": (1,), "火曜": (2,), "水曜": (3,), "木曜": (4,), "週末と水曜（週2回）": (0, 3)}


def score(years, folder):
    z, s = np.load(os.path.join(ML, "tab_main.npz")), np.full(M.N.shape, np.nan)
    I_, J_ = z["i"], z["j"]
    for Y in years:
        q = np.load(os.path.join(folder, f"early_{Y}.npz"))
        i, j, lin, tree = I_[q["e"]], J_[q["e"]], q["lin"], q["tree"]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            s[i[a], j[a:b]] = (L.P.pos(lin[a:b]) + L.P.pos(tree[a:b])) / 2
    return s


def night(A, n, r):
    """日ごとの円と1ティックの円。寄らなかった銘柄は、次に寄った日の値段で売る"""
    y, t = np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    for d, e, p in A:
        a, b = W.YEN[r[d], p], R.LAST[d, p]
        v = np.where(b > 3 * a, a, b) * np.minimum(np.floor(J.WIDE(n) * R.PUT / n / a), 99)
        for c, m in zip(p, v):
            f = next((x for x in range(e, min(e + 11, len(M.DAY))) if np.isfinite(W.N[x, c])), None)
            if f is not None and m > 0:
                y[f] += W.N[f, c] * m
                t[f] += W.TICK[d, c] * m
    return y, t


def era(nm):
    years, first, last, folder, m = ERA[nm]
    LN, s, end = next(iter(L.KEY)), score(years, folder), np.datetime64(last)
    D.DIR = os.path.join(folder, "day")
    with J.quiet():
        D.load(years)
    X0, keep = C.daytable(), (D.T["lin"].copy(), D.T["tree"].copy())
    k = (M.DAY >= np.datetime64(first)) & (M.DAY < end)
    o, P = {}, []
    for lab, w in PLAN.items():
        r = rows(*w)
        if w:
            C.older(X0, lambda e: e - r[min(e + 1, len(r) - 1)])
        else:
            D.T["lin"], D.T["tree"] = (v.copy() for v in keep)
        for n in (5, 10):
            A = V.lists(LN, s, n, first=first)[1] if not w else K.lists(LN, s, n, r, first=first)
            A = [a for a in A if a[1] < len(M.DAY) and M.DAY[a[1]] < end]
            y, t = night(A, n, r)
            x, c, a, u, _ = D.play(0, n, R.PUT)
            x, c = (J.DAY * np.where(k, v, 0) for v in (x, c))
            o[lab, n] = [Q.month(v)[m] for v in (y, t, x, c)]
            p, g = 100 * V.power(LN, A), 100 * (a - u)[k & np.isfinite(a - u)]
            wd = (M.DAY[[a_[0] for a_ in A if len(a_[2])]].astype("datetime64[D]").astype(int) + 3) % 7
            P.append(dict(期間=nm, 作る日=lab, 銘柄=n, 夜の選ぶ力=p.mean(), 夜のt=tv(p), 昼の選ぶ力=g.mean(), 昼のt=tv(g), **{f"夜{q}": p[wd == h].mean() for h, q in enumerate("月火水木金")}))
    return o, P


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    G, P = {}, []
    for nm in ERA:
        G[nm], p = era(nm)
        P += p
    P = pd.DataFrame(P)
    P.round(4).to_csv(os.path.join(OUT, "power.csv"), index=False)
    print(P.round(3).to_string(index=False))
    T, both = [], {}
    for n in (5, 10):
        for lab in PLAN:
            v = [np.concatenate([G[nm][lab, n][q] for nm in ERA]) for q in range(4)]
            y, bad = v[0] + v[2], v[0] + v[2] - v[1] - v[3]
            both[lab, n] = (y, bad)
            cut = len(G["2010〜13年"][lab, n][0])
            f = both["金曜（いまの週末版）", n] if ("金曜（いまの週末版）", n) in both else None
            T.append(dict(形=f"形 N{'5' if n == 5 else ''}", 作る日=lab, 夜=12e-4 * v[0].mean(), 昼=12e-4 * v[2].mean(), 合計=12e-4 * y.mean(), 不利=12e-4 * bad.mean(), 夕方版に対して=100 * y.sum() / both["夕方版（毎日）", n][0].sum(), 手堅さ=stab(y), 不利の手堅さ=stab(bad), 悪い月=y.min() / 1e4,
                          二〇一〇から一三年=12e-4 * y[:cut].mean(), 二〇一四から一八年=12e-4 * y[cut:].mean(), 金曜との差=np.nan if f is None else (y - f[0]).mean(), 差のt=np.nan if f is None or lab.startswith("金曜") else tv(y - f[0])))
    T = pd.DataFrame(T)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.round(2).to_string(index=False))
    t = T.set_index(["形", "作る日"])
    a, b = ({f: t.loc[(f, k)] for f in ("形 N5", "形 N")} for k in ("水曜", "金曜（いまの週末版）"))
    e = {f: t.loc[(f, "週末と水曜（週2回）")].夕方版に対して for f in a}
    U = [("1. 水曜−金曜の月の差：両方の形でプラス、片方で t 1.5以上", "、".join(f"{f} {a[f].金曜との差:+,.0f}円（t {a[f].差のt:.1f}）" for f in a), all(a[f].金曜との差 > 0 for f in a) and max(a[f].差のt for f in a) >= 1.5),
         ("2. 形 N5 の差が、2つの期間のどちらでもプラス", "、".join(f"{q[:4]} {a['形 N5'][c] - b['形 N5'][c]:+.1f}万円/年" for q, c in (("2010", "二〇一〇から一三年"), ("2014", "二〇一四から一八年"))), all(a["形 N5"][c] > b["形 N5"][c] for c in ("二〇一〇から一三年", "二〇一四から一八年"))),
         ("3. いつも1ティック不利でも、水曜が金曜以上", "、".join(f"{f} {a[f].不利:.1f} と {b[f].不利:.1f}万円/年" for f in a), all(a[f].不利 >= b[f].不利 for f in a)),
         ("4. 手堅さが、水曜が金曜以上", "、".join(f"{f} {a[f].手堅さ:.2f} と {b[f].手堅さ:.2f}" for f in a), all(a[f].手堅さ >= b[f].手堅さ for f in a)),
         ("5. 週2回（週末と水曜）が、夕方版の90%以上", "、".join(f"{f} {e[f]:.0f}%" for f in e), min(e.values()) >= 90)]
    U = pd.DataFrame(U, columns=["線", "数字", "○か"])
    U["○か"] = U["○か"].map({True: "○", False: "×"})
    U.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(U.to_string(index=False))


def check():
    """毎日作る版だけを、前の道具の記録とくらべる（一覧を作る曜日の成績は出さない）"""
    global PLAN
    PLAN = {"夕方版（毎日）": ()}
    M.ready()
    for nm in ERA:
        o, _ = era(nm)
        for n in (5, 10):
            v = o["夕方版（毎日）", n]
            print(nm, n, "銘柄：夜", round(12 * v[0].mean()), "円/年、昼", round(12 * v[2].mean()), "円/年、月の数", len(v[0]))
    p = pd.read_csv(os.path.join(HERE, "..", "research", "back_in_time", "parts.csv"))
    print("第244部の記録（2010-09〜2013-12）", {c: round(12 * p[c].mean()) for c in ("夜の株5", "昼の株5", "夜の株10", "昼の株10")})
    a, b = rows(3), rows(0, 3)
    i = np.flatnonzero((M.DAY >= np.datetime64("2018-06-04")) & (M.DAY < np.datetime64("2018-06-18")))
    print("曜日の確かめ", [(str(M.DAY[x]), "月火水木金"[int((M.DAY[x].astype('datetime64[D]').astype(int) + 3) % 7)], str(M.DAY[a[x]])[5:], str(M.DAY[b[x]])[5:]) for x in i])


if __name__ == "__main__":
    dict(run=run, check=check)[CMD]()
