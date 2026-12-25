#!/usr/bin/env python3
"""夜の株も、前の日の夕方の計算だけで選ぶ（夕方版、第219部、2026-12-25）。計画書 research/evening_list.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/sd_lab.py run <8つ>
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "evening_list")
sys.argv = ["x", "none", *ARG]
import re_lab as T4                                                      # noqa: E402
N, Z, M, W, R, E, S, Q, I, L = T4.N, T4.Z, T4.M, T4.W, T4.R, T4.E, T4.S, T4.Q, T4.I, T4.Z.L
K, stab, LATE, NOW = L.K, T4.stab, slice(120, 215), slice(192, 215)
DAYS, WIDE = {5: 2, 10: 3}, {5: 1.5, 10: 1.75}                           # 点数を平均する営業日、夜の株の口
FORM = {"形 N5": (5, True), "形 N": (10, True), "形 D5": (5, False), "形 D": (10, False)}


def pool0(i, rank, tick):
    """前の日の夕方に分かっている範囲（oy_lab.pool から「けさ寄った」の条件だけを外したもの）"""
    P = K.pool(i, 4500)
    t = W.TICK[i - 1, P]
    P = P[(t > 0) & (t <= .01)][rank[0]:rank[1]]
    t = W.TICK[i - 1, P]
    return P[(t > tick[0] * (1 + 1e-6)) & (t <= tick[1] * (1 + 1e-6)) & (np.nan_to_num(W.YEN[i - 1, P], nan=1e9) <= M.ONE)]


def lists(key, score, n, first="2019-01-01"):
    """（けさの始値まで使う表、前の日の夕方までの表、夕方に選んだのにけさ寄らなかった数）"""
    sl = pd.DataFrame(score).rolling(DAYS[n], min_periods=1).mean().to_numpy()
    a, b, miss = [], [], 0
    for i in range(int(np.searchsorted(M.DAY, np.datetime64(first))), len(M.DAY)):
        B = M.pool(i, *M.POOLS[key])
        if len(B) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        v = score[i, B]
        if np.isfinite(v).sum() >= n:
            a.append((i, int(M.NEXT[i]), B[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:n]]))
        C = pool0(i, *M.POOLS[key])
        v = sl[i - 1, C]
        if np.isfinite(v).sum() >= n:
            p = C[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:n]]
            ok = np.isfinite(M.N[i, p])
            miss += int((~ok).sum())
            b.append((i, int(M.NEXT[i]), p[ok]))
    return a, b, miss


def power(key, A):
    return np.array([np.nan_to_num(W.N[e, p]).mean() - np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[key])]).mean() for d, e, p in A if len(p)])


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    tile, tl, zero = (lambda v: np.tile(v, (S.HOLD, 1))), (lambda v: np.tile(v[LATE], (120, 1))), (lambda v: v - v.mean(1, keepdims=True))      # noqa: E731
    yp, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda x, u, c, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    score, rows, leg = L.ranks("main"), [], {}
    for n in (5, 10):
        A, B, miss = lists(LN, score, n)
        same = np.mean([np.isin(q, p).mean() for (_, _, p), (_, _, q) in zip(A, B) if len(q)])
        print(f"{n}銘柄：晩 {len(A)}・{len(B)}、同じ銘柄の割合 {same:.3f}、夕方に選んだのにけさ寄らなかった数 {miss}")
        for lab, X in (("元の形", A), ("夕方版", B)):
            a, t = L.yen(X, n, WIDE[n] * R.PUT)
            N.SIZE[f"n{n}"] = WIDE[n]
            x, u = N.night(f"n{n}", X)
            p = power(LN, X)
            leg[n, lab] = dict(a=a, t=t, x=x, u=u, 夜の一年=12 * a[LATE].mean(), 夜の直近23か月の一年=12 * a[NOW].mean(), 夜の安定度=stab(a[LATE]), 夜の一ティック不利=stab((a - t)[LATE]), 選ぶ力=100 * p.mean(), 選ぶ力のt=p.mean() / p.std(ddof=1) * len(p) ** .5, 年ごと="・".join(f"{a[120 + 12 * k:min(132 + 12 * k, 215)].sum() / 1e4:.1f}" for k in range(8)))
    noon = {n: T4.legs(n, WIDE[n], H1)["d"] for n in (5, 10)}
    for nm, (n, day) in FORM.items():
        b = (4 - WIDE[n] - (T4.DAY if day else 0)) / 3
        q = Z.same(b)
        base = zero(q["b"] * H["b"][i][:, 108:]) + E.shift(q["e"] * H["e"][i][:, 108:], float(c5["e"]), True) + zero(q["g"] * H["g"][i][:, 108:]) + zero(q["t"] * H["t"][i][:, 108:])
        for lab in ("元の形", "夕方版"):
            g = leg[n, lab]
            a, t = g["a"], g["t"]
            y2, y4 = (tile(np.ravel(S.yields(b, k))) for k in (2., 4.))
            p1, p2 = [(tile(a), .748), (y2, .75)], [(tile(a - t), .597), (y4, .75)]
            flat = base + zero(tl(g["x"])) + skill(g["x"], g["u"], 0 * a, .748) + zero(tl(b * (yp - yc))) + b * skill(yp, yu, yc, .75)
            soft = base + E.shift(tl(a), .748, True) + E.shift(tl(b * (yp - yc)), .75, True)
            if day:
                d = noon[n]
                p1.append((tile(d[0]), d[2]))
                p2.append((tile(d[1]), d[3]))
                flat, soft = (v + E.shift(tl(d[0]), .75, True) for v in (flat, soft))
            o, w = I.total(H, {"s": 0, **q}, p1, dr), I.total(H, {"s": 0, **q}, p2, dr)
            z, s = (v[dr[0][:, None], dr[1]].sum(1) for v in (flat, soft))
            rows.append(dict(形=nm, 版=lab, **o, 約定が不利=w["厳しい"], **{"疑った1年": np.median(s), "疑った：マイナス": 100 * (s < 0).mean(), "追い風なし1年": np.median(z), "追い風なし：悪い5%": np.quantile(z, .05), "追い風なし：マイナス": 100 * (z < 0).mean()}, **{k: v for k, v in g.items() if k not in "atxu"}))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.round(2).T.to_string())
    U = []
    for nm, key in list(L.KEY.items())[1:]:
        s = L.ranks(key)
        for n in (5, 10):
            A, B, _ = lists(nm, s, n, "2019-02-01")
            v, w = 100 * power(nm, A).mean(), 100 * power(nm, B).mean()
            U.append(dict(範囲=nm, 銘柄=n, 元の選び方=v, 夕方版=w, 残る割合=w / v))
    U = pd.DataFrame(U)
    U.round(4).to_csv(os.path.join(OUT, "ranges.csv"), index=False)
    print(U.round(3).to_string(index=False))
    V, s3 = [], lambda v: "・".join(f"{v[k]:.2f}" for k in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731
    for nm, (n, _) in FORM.items():
        a, b = (T[(T.形 == nm) & (T.版 == k)].iloc[0] for k in ("元の形", "夕方版"))
        c = U[U.銘柄 == n]
        V += [(nm, "1. 夜の株の1年の85%以上が残る", b.夜の一年 >= .85 * a.夜の一年, f"{a.夜の一年 / 1e4:.1f}万円 → {b.夜の一年 / 1e4:.1f}万円（{100 * b.夜の一年 / a.夜の一年:.0f}%）"),
              (nm, "2. 全体の手堅さが0.15を超えて下がらない", all(b[k] >= a[k] - .15 for k in ("厳しい", "窓", "二〇一九年から")), f"{s3(a)} → {s3(b)}"),
              (nm, "3. 約定がいつも不利が0.15を超えて下がらない", b.約定が不利 >= a.約定が不利 - .15, f"{a.約定が不利:.2f} → {b.約定が不利:.2f}"),
              (nm, "4. 追い風なしの1年が10万円以上・マイナスの年10%以下", b["追い風なし1年"] >= 1e5 and b["追い風なし：マイナス"] <= 10, f"{a['追い風なし1年'] / 1e4:.1f}万円・{a['追い風なし：マイナス']:.1f}% → {b['追い風なし1年'] / 1e4:.1f}万円・{b['追い風なし：マイナス']:.1f}%"),
              (nm, "5. 見ていない3つの範囲のうち2つ以上で、選ぶ力の75%以上が残る", int((c.残る割合 >= .75).sum()) >= 2, "、".join(f"{r.範囲} {100 * r.残る割合:.0f}%" for r in c.itertuples()))]
    pd.DataFrame(V, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


if __name__ == "__main__":
    globals()[CMD]()
