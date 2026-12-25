#!/usr/bin/env python3
"""一覧を2倍の長さで作り、朝の前日比で半分に絞る「朝えらび」（第228部、2026-12-25）。計画書 research/morning_pick.md。

使い方（引数は sj_lab.py と同じ11個）
  python3 -I -W ignore project/tools/ri_lab.py run <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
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
OUT = os.path.join(HERE, "..", "research", "morning_pick")
sys.argv = ["x", "none", *ARG]
import sj_lab as J                                                       # noqa: E402
V, C, X_, Z, M, W, R, E, L, D = J.V, J.C, J.X_, J.Z, J.M, J.W, J.R, J.E, J.L, J.D
LATE, NOW = J.LATE, J.NOW
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def lists(key, score, n, r=None, gap=None, rest=None, first="2019-01-01"):
    """夜の一覧。r：表を作った行（None なら毎日＝きのうの夕方）。gap：None なら上から n、あれば2倍の長さから gap の大きい n"""
    sl, tab, o = pd.DataFrame(score).rolling(V.DAYS[n], min_periods=1).mean().to_numpy(), {}, []
    for i in range(int(np.searchsorted(M.DAY, np.datetime64(first))), len(M.DAY)):
        if len(M.pool(i, *M.POOLS[key])) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        q, e = i - 1 if r is None else int(r[i]), int(M.NEXT[i])
        if q not in tab:
            P = V.pool0(q + 1, *M.POOLS[key])
            v = sl[q, P]
            tab[q] = P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:2 * n]] if np.isfinite(v).sum() >= 2 * n else None
        if tab[q] is None:
            continue
        p = tab[q] if gap is not None else tab[q][:n]
        p = p[np.isfinite(M.N[i, p])]
        if rest is not None:
            p = p[~rest[e, p]]
        if gap is not None:
            p = p[np.argsort(-np.nan_to_num(gap[i, p], nan=-9), kind="stable")[:n]]
        o.append((i, e, p))
    return o


def each(A):
    """買った日ごとの、選んだ銘柄の1晩の平均"""
    return pd.Series({d: np.nan_to_num(W.N[e, p]).mean() for d, e, p in A if len(p)})


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    f, z = np.load(ARG[0]), np.load(ARG[5])
    O, C_ = f["O"].astype(float), f["C"].astype(float)
    gap, ten = np.full(O.shape, np.nan), np.full(O.shape, np.nan)
    gap[1:], ten[1:] = O[1:] / C_[:-1] - 1, z["c"][1:].astype(float) / C_[:-1] - 1
    score, r0, K_, X0, rows, info = {k: L.ranks(k) for k in L.KEY.values()}, J.lastrow(0), X_.resting(), C.daytable(), [], []
    main = score[L.KEY[LN]]
    for ed, r in (("夕方版", None), ("週末版", r0)):
        if r is not None:
            C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        for n in (5, 10):
            rest = K_ if r is not None and n == 10 else None
            A, B, T = lists(LN, main, n, r, rest=rest), lists(LN, main, n, r, gap, rest), lists(LN, main, n, r, ten, rest)
            for nm, (m, _) in V.FORM.items():
                if m == n:
                    for lab, X in (("なし", A), ("朝えらび", B)):
                        rows.append(dict(版=ed, 朝えらび=lab, **C.form(nm, X, H, H1, dr)))
            a, b, t = each(A), each(B), each(T)
            k = (M.DAY[a.index] >= np.datetime64("2019-01-01")) & (M.DAY[a.index] < np.datetime64("2026-12-01"))
            d = (b - a)[k]
            have = [q for q, _, p in T if M.DAY[q] >= np.datetime64("2024-01-04") and np.isfinite(ten[q, p]).mean() > .8 and M.DAY[q] < np.datetime64("2026-12-01")]
            g = dict(版=ed, 銘柄=n, なし=100 * a[k].mean(), 朝えらび=100 * b[k].mean(), 差=100 * d.mean(), 差のt=tv(d), 直近23か月の差=100 * (b - a)[M.DAY[a.index] >= np.datetime64("2025-01-01")].mean(), 十時で並べた晩=len(have), 寄りで並べた1晩=100 * b[have].mean(), 十時で並べた1晩=100 * t[have].mean())
            for key, tab in L.KEY.items():
                if key != LN:
                    u, w = (100 * V.power(key, lists(key, score[tab], n, r, q, first="2019-02-01")).mean() for q in (None, gap))
                    g[f"{key} なし→朝えらび"] = f"{u:.3f}→{w:.3f}"
                    g[f"{key} 上"] = w > u
            info.append(g)
        print(ed, "済み", flush=True)
    F, U = pd.DataFrame(rows), pd.DataFrame(info)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    U.round(4).to_csv(os.path.join(OUT, "nights.csv"), index=False)
    print(F.round(2).to_string(index=False))
    print(U.round(3).T.to_string())
    g, u, out = F.set_index(["版", "形", "朝えらび"]), U.set_index(["版", "銘柄"]), []
    for ed in ("夕方版", "週末版"):
        for nm, (n, _) in V.FORM.items():
            a, b, q = g.loc[(ed, nm + " 夕方版", "なし")], g.loc[(ed, nm + " 夕方版", "朝えらび")], u.loc[(ed, n)]
            up = [q[c] for c in U.columns if c.endswith(" 上")]
            s3 = lambda v: "・".join(f"{v[k]:.2f}" for k in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731
            out += [(ed, nm, "1. 1晩の成績が高く、差の t 2.0以上", q.差のt >= 2, f"{q.なし:.3f}→{q.朝えらび:.3f}%、t {q.差のt:.2f}"),
                    (ed, nm, "2. 厳しい計算が下がらず、窓と2019年からが0.15を超えて下がらない", b.厳しい >= a.厳しい and b.窓 >= a.窓 - .15 and b.二〇一九年から >= a.二〇一九年から - .15, f"{s3(a)} → {s3(b)}"),
                    (ed, nm, "3. 割り引いた1年が1万円以上増える", b.一年 - a.一年 >= 10_000, f"{a.一年 / 1e4:.1f}→{b.一年 / 1e4:.1f}万円"),
                    (ed, nm, "4. 見ていない3つの範囲のうち2つ以上で選ぶ力が上", sum(up) >= 2, f"{sum(up)}/3"),
                    (ed, nm, "5. 約定が不利・追い風なしが下がらない", b.約定が不利 >= a.約定が不利 and b.追い風なし >= a.追い風なし, f"{a.約定が不利:.2f}→{b.約定が不利:.2f}、{a.追い風なし / 1e4:.1f}→{b.追い風なし / 1e4:.1f}万円"),
                    (ed, nm, "6. 10時の前日比で並べても95%以上", q.十時で並べた1晩 >= .95 * q.寄りで並べた1晩, f"{q.寄りで並べた1晩:.3f}→{q.十時で並べた1晩:.3f}%（{q.十時で並べた晩}晩）")]
    pd.DataFrame(out, columns=["版", "形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in out:
        print("○" if v[3] else "×", v[0], v[1], v[2], "：", v[4])


if __name__ == "__main__":
    globals()[CMD]()
