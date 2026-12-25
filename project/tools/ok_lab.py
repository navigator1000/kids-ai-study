#!/usr/bin/env python3
"""権利日の前の「上がる時期」だけを持つ（第151部、2026-12-25）。計画書 research/record_window.md。

使い方
  python3 -I -W ignore project/tools/ok_lab.py look|run <kn の npz> <sv の npz> <kw の npz>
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
sys.argv = ["x", "look", *ARG]
import oj_lab as J                                                       # noqa: E402
F, R, W, K, Q, stab, r4, HOLD, tval = J.F, J.R, J.W, J.K, J.Q, J.stab, J.r4, J.HOLD, J.tval
OUT = os.path.join(HERE, "..", "research", "record_window")
SIZE = {1: 10, 2: 5, 3: 3, 4: 3}                                          # 重なる組の数 → 1組の銘柄の数
OLD = (52, 120)                                                          # 2013年5月〜2018年12月
NEW = (120, 215)


def load():
    J.load()
    for m in range(218, 222):                                            # データの後の権利日（12月23日の値段で止めるだけなので、日付は大まかでよい）
        J.EV.setdefault(m, J.EV[217] + 20 * (m - 217))


def leg(L, q, m0=48, m1=218, n=None, one=None, times=0.0, top=(0, 2000), rng=None, book=None):
    """L か月前の権利付き最終日の引けで買い、q か月前の権利付き最終日の引けで売る。日ごとの成績（one があれば円、なければ割合）と、同じ日に「範囲の平均」を持った時の成績"""
    D, n = len(W.DAY), n or SIZE[L - q]
    r, g = np.zeros(D), np.zeros(D)
    for m in range(m0, m1 + 1):
        if m - L not in J.EV or m - 12 not in J.MEM:
            continue
        P, b = J.cand(m, L, one, top)
        if len(P) < n:
            continue
        s = J.score(m, L, P, {}, "y")
        j = rng.choice(P, n, replace=False) if rng is not None else P[np.argsort(-s, kind="stable")[:n]]
        e = min(J.EV[m - q], D - 1)
        if e <= b:
            continue
        d = np.arange(b + 1, e + 1)
        x = np.nan_to_num(np.diff(np.vstack([np.ones(n), J.TR[d][:, j] / J.TR[b, j]]), axis=0))
        tick = np.nan_to_num(W.TICK[b, j])
        if one:
            y = np.floor(one / J.T.Y[b, j]).clip(1, 99) * J.T.Y[b, j]
            r[d] += x @ y
            r[b + 1] -= times * (tick * y).sum()
        else:
            r[d] += x.sum(1) / (n * (L - q))
            r[b + 1] -= times * tick.sum() / (n * (L - q))
            if rng is None:
                A = J.order(b)[top[0]:top[1]]
                g[d] += np.diff(np.r_[1, np.nan_to_num(J.TR[d][:, A] / J.TR[b, A], nan=1.0).mean(1)]) / (L - q)
        if book is not None:
            book.append((m, b, j))
    return r, g


def excess(r, g, w):
    return (Q.month(r) - Q.month(g))[w[0]:w[1]]


def look():
    os.makedirs(OUT, exist_ok=True)
    load()
    rows = []
    for L in range(1, 5):
        for q in range(L):
            r, g = leg(L, q, m1=123)
            r2, _ = leg(L, q, m1=123, times=2.0)
            v = excess(r, g, OLD)
            rows.append(dict(買う=L, 売る=q, 銘柄=SIZE[L - q] * (L - q), 月ごとの差=100 * v.mean(), t=tval(v), 差の安定度=stab(v), 費用の後の安定度=stab(Q.month(r2)[OLD[0]:OLD[1]])))
    A = pd.DataFrame(rows)
    A.round(3).to_csv(os.path.join(OUT, "look_2013_2018.csv"), index=False)
    print(A.round(2).to_string(index=False))
    b = A.loc[A.差の安定度.idxmax()]
    ok = b.t >= 2
    json.dump(dict(L=int(b.買う) if ok else 3, q=int(b.売る) if ok else 0), open(os.path.join(OUT, "pick.json"), "w"))
    print("選んだ形：", f"{int(b.買う)}か月前に買い、{int(b.売る)}か月前に売る" if ok else "第150部の形のまま")


def past(H, w, parts):
    """2013〜18年の、組み合わせの安定度（parts：20通り×216か月の円と、その時期に当てる割り引き）"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    x = sum(v * H[k][i][:, 36:108] for k, v in dict(b=1, e=1, s=w["s"], g=w["g"], t=w["t"]).items() if v) + sum(J.Q.red(p[j][:, 48:120], c) for p, c in parts)
    return float(np.median([stab(v) for v in x])), float(np.median(x.sum(1)) / 6)


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    c = json.load(open(os.path.join(OUT, "pick.json")))
    L, q = c["L"], c["q"]
    G, five = [], lambda v: dict(二〇一九年から=stab(v[120:215]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 二〇一三から一八年=stab(v[52:120]), 一年の成績=100 * v[120:215].mean() * 12)      # noqa: E731
    rows = []
    for a, b in dict.fromkeys([(L, q), (3, 0), (2, 0), (1, 0), (3, 1), (4, 3), (3, 2), (2, 1)]):
        r, g = leg(a, b)
        r2, _ = leg(a, b, times=2.0)
        rs, gs = leg(a, b, top=(2000, 3000))
        v, u = excess(r, g, NEW), excess(rs, gs, (OLD[0], NEW[1]))
        rows.append(dict(形=f"{a}か月前→{b}か月前", 月ごとの差_一九年から=100 * v.mean(), t=tval(v), 小さい銘柄の差=100 * u.mean(), 小さい銘柄のt=tval(u), **five(Q.month(r2))))
    A = pd.DataFrame(rows).set_index("形")
    A.round(3).to_csv(os.path.join(OUT, "windows.csv"))
    print(A.round(2).to_string())
    x = A.iloc[0]
    keep = (L, q) == (3, 0)
    if not keep:
        rest = A.loc[f"{q}か月前→0か月前", "小さい銘柄の差"] if q and L == 3 else np.nan
        if np.isnan(rest):                                               # 3か月前→権利日のうち、選ばれなかった時期の平均
            z = [k for k in ((3, 2), (2, 1), (1, 0)) if not (k[0] <= L and k[1] >= q)]
            rest = float(np.mean([A.loc[f"{a}か月前→{b}か月前", "小さい銘柄の差"] for a, b in z])) if z else 0.0
        G = [("1. 2019年からの月ごとの差の t が3以上、差が1.24%より大きい", x.t >= 3 and x.月ごとの差_一九年から > 1.24, f"{r4(x.月ごとの差_一九年から)}%・t {r4(x.t)}"),
             ("2. それだけで1.37以上、前半・後半が0.5以上（往復2ティックの後）", x.二〇一九年から >= 1.37 and min(x.二一から二三年, x.二四から二六年) >= .5, "・".join(r4(x[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年"))),
             ("3. 小さい銘柄でも、選ばれた時期の差が残りより大きく、t が2以上", x.小さい銘柄の差 > rest and x.小さい銘柄のt >= 2, f"{r4(x.小さい銘柄の差)}%・t {r4(x.小さい銘柄のt)}（残りの時期 {r4(rest)}%）")]
        keep = not all(g[1] for g in G)
    if keep:
        L, q = 3, 0
    print("組み合わせに使う時期：", f"{L}か月前に買い、{q}か月前に売る")
    H, dr, n = np.load(ARG[1]), F.draws(), SIZE[L - q] * (L - q)
    m2 = Q.month(leg(L, q, times=2.0)[0])
    cut = min(float(np.clip(m2[OLD[0]:OLD[1]].mean() / m2[120:215].mean(), 0, 1)), J.CAP)
    Y = {(p, t): np.tile(Q.month(leg(L, q, one=p / n, times=t)[0]), (HOLD, 1)) for p in (R.PUT, 225_000) for t in (2.0, 4.0)}
    d = W.DAY.astype("datetime64[D]")
    wide = np.r_[1, (d[1:] - d[:-1]).astype(int)] >= 3
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)

    def night(t, k):
        u = [(r - t * c) * k for r, c, *_ in Z]
        a = np.mean(u, 0)
        return np.array([Q.month(v) for v in u]), min(float(np.clip(a[old].mean() / a[on].mean(), 0, 1)), (.748, .597)[t])
    every = np.ones(len(d), bool)
    N0, N1, B0, B1 = night(0, every), night(1, every), night(0, wide), night(1, wide)
    w4, noS, w3 = dict(s=.75, g=.75, t=.75), dict(s=0, g=.75, t=.75), dict(s=0, g=1, t=1)
    y0, y1 = (Y[R.PUT, 2.0], cut), (Y[R.PUT, 4.0], cut)
    T = [("いまの1位（国内だけの形）", dict(s=1, g=1, t=1), [(np.zeros((HOLD, 216)), 1.0)]), ("第118部の候補", w4, [N0]), ("第118部の候補（1ティック不利）", w4, [N1]), ("A 夜だけの日本株・権利日の前・金・暗号資産", noS, [N0, y0]), ("A（夜は1ティック不利、権利日の前は往復4ティック）", noS, [N1, y1]),
         ("第148部の週末だけの形", w4, [B0]), ("B 夜だけの日本株を週末だけに", noS, [B0, y0]), ("B（夜は1ティック不利、権利日の前は往復4ティック）", noS, [B1, y1]), ("C 権利日の前・金・暗号資産（夜だけの日本株なし）", w3, [(Y[225_000, 2.0], cut)]), ("C（往復4ティック）", w3, [(Y[225_000, 4.0], cut)])]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, w, p, dr)) for nm, w, p in T]).set_index("形")
    old_ = {}
    for nm, w, p in T:
        old_[nm] = past(H, w, [(a, .75 if any(a is v for v in Y.values()) else 1.0) for a, _ in p])
    O["二〇一三から一八年"] = [old_[k][0] for k in O.index]
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き（権利日の前）", r4(cut), "　（週末だけの夜）", r4(B0[1]), "\n" + O.round(2).to_string())
    a = O.loc["A 夜だけの日本株・権利日の前・金・暗号資産"]
    a1, b_, c_, p118 = O.loc["A（夜は1ティック不利、権利日の前は往復4ティック）"], O.loc["B 夜だけの日本株を週末だけに"], O.loc["C 権利日の前・金・暗号資産（夜だけの日本株なし）"], O.loc["第118部の候補"]
    need = 2.32 if keep else 2.43
    s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    win = lambda v, x, y, z: v["割り引き十二月"] >= x and round(v["一位の窓"], 2) >= y and round(v["二〇一九年から"], 2) >= z      # noqa: E731
    G += [(f"4. A が{need}以上・窓3.38以上・2019年から3.48以上", win(a, need, 3.38, 3.48), s3(a)),
          ("5. A が、見ていない2013〜18年でも第118部の候補より高い", a["二〇一三から一八年"] > p118["二〇一三から一八年"], f"{r4(a['二〇一三から一八年'])}（候補 {r4(p118['二〇一三から一八年'])}）"),
          ("6. A が、1ティック不利・往復4ティックでも1.89以上", a1["割り引き十二月"] >= 1.89, s3(a1)),
          ("7. B が2.22以上・窓3.38以上・2019年から3.48以上", win(b_, 2.22, 3.38, 3.48), s3(b_)),
          ("8. C が1.99以上・窓3.14以上・2019年から3.21以上", win(c_, 1.99, 3.14, 3.21), s3(c_))]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(look=look, run=run)[CMD]()
