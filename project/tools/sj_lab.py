#!/usr/bin/env python3
"""夕方版の一覧を、週末に1回だけ作る形（第226部、2026-12-25）。計画書 research/weekly_calc.md。

使い方（引数は se_lab.py の guard と同じ11個。10個目は、2026年ぶんを form_e_list.py でやり直した一覧）
  python3 -I -W ignore project/tools/sj_lab.py run|stops <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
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
OUT = os.path.join(HERE, "..", "research", "weekly_calc")
sys.argv = ["x", "none", *ARG]
import se_lab as B                                                       # noqa: E402
sys.argv = ["x", "none", *ARG[:8]]
import si_lab as C                                                       # noqa: E402
import qr_lab as X_                                                      # noqa: E402
V, T4, Z, M, W, R, E, S, Q, I, L, D = B.V, B.T4, B.Z, B.M, B.W, B.R, B.E, B.S, B.Q, B.I, B.L, C.D
stab, LATE, NOW, DAY = V.stab, V.LATE, V.NOW, C.DAY
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def lastrow(w=0):
    """買う日 i の一覧を作った行（w＝0 は週末、1〜4 は月〜木曜の夕方）"""
    wk, r = (M.DAY.astype("datetime64[D]").astype(int) + 3 - w) // 7, np.zeros(len(M.DAY), int)
    for i in range(1, len(M.DAY)):
        r[i] = i - 1 if wk[i] != wk[i - 1] else r[i - 1]
    return r


def lists(key, score, n, r, first="2019-01-01", alone=False):
    """週の表から買う夜の株。alone：きのう買った銘柄を除いて、2倍の長さの表の上から買う"""
    sl, tab, o, y = pd.DataFrame(score).rolling(V.DAYS[n], min_periods=1).mean().to_numpy(), {}, [], np.zeros(0, int)
    for i in range(int(np.searchsorted(M.DAY, np.datetime64(first))), len(M.DAY)):
        if len(M.pool(i, *M.POOLS[key])) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        q = int(r[i])
        if q not in tab:
            P = V.pool0(q + 1, *M.POOLS[key])
            v = sl[q, P]
            tab[q] = P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:2 * n]] if np.isfinite(v).sum() >= 2 * n else None
        if tab[q] is None:
            continue
        p = tab[q][~np.isin(tab[q], y)][:n] if alone else tab[q][:n]
        p = p[np.isfinite(M.N[i, p])]
        y = p
        o.append((i, int(M.NEXT[i]), p))
    return o


def fixed(A, n, r):
    """株数を表のまま変えない時の、月の円"""
    y = np.zeros(len(M.DAY))
    for d, e, p in A:
        y[e] = (np.nan_to_num(W.N[e, p]) * R.LAST[d, p] * np.minimum(np.floor(np.nan_to_num(V.WIDE[n] * R.PUT / n / W.YEN[r[d], p])), 99)).sum()
    return Q.month(y)


def crash(nm, X, H, H1, dr):
    """1銘柄が1日で半分になる事故を足した時の、厳しい計算（se_lab.guard と同じくじ）"""
    n, day = V.FORM[nm]
    b, tile = (4 - V.WIDE[n] - (DAY if day else 0)) / 3, (lambda v: np.tile(v, (S.HOLD, 1)).copy())      # noqa: E731
    x, d = tile(L.yen(X, n, V.WIDE[n] * R.PUT)[0]), T4.legs(n, V.WIDE[n], H1)["d"] if day else None
    y, rg = tile(d[0]) if day else None, np.random.default_rng(212)
    for v, times, one in ((x, 2, V.WIDE[n] * R.PUT / n), *(((y, 1, DAY * R.PUT / n),) if day else ())):
        for h in range(S.HOLD):
            for Y in range(10, 18):
                for q in rg.integers(0, 11 if Y == 17 else 12, times):
                    v[h, 12 * Y + q] -= .5 * one
    return I.total(H, {"s": 0, **Z.same(b)}, [(x, .748), (tile(np.ravel(S.yields(b, 2.))), .75), *([(y, .75)] if day else [])], dr)["厳しい"]


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    quiet = contextlib.redirect_stdout(io.StringIO())
    with quiet:
        D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, X0, keep, rows = L.ranks("main"), C.daytable(), (D.T["lin"].copy(), D.T["tree"].copy()), []
    home, code = D.DIR, np.array([str(c) for c in np.load(ARG[0])["code"]])
    A = {}

    def put(lab, X, r=None):
        """昼の株を、行 r で作った表に入れかえてから、4つの形を数える"""
        if r is not None:
            C.older(X0 if lab != "LightGBM" else X1, lambda e: e - r[min(e + 1, len(r) - 1)])
        for nm, (n, _) in V.FORM.items():
            rows.append(dict(場合=lab, **C.form(nm, X[n], H, H1, dr)))
    put("毎日計算（いまの夕方版）", {n: V.lists(LN, score, n)[1] for n in (5, 10)})
    for w, lab in enumerate(("週末", "月曜の夕方", "火曜の夕方", "水曜の夕方", "木曜の夕方")):
        r = lastrow(w)
        A[w] = {n: lists(LN, score, n, r) for n in (5, 10)}
        put(lab, A[w], r)
    r0 = lastrow(0)
    solo = {n: lists(LN, score, n, r0, alone=True) for n in (5, 10)}
    put("朝に売った銘柄は買い直さない", solo, r0)
    boom = {nm: crash(nm, A[0][n], H, H1, dr) for nm, (n, _) in V.FORM.items()}
    D.DIR = os.path.join(ARG[3], "day_lgb")
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    X1, other = C.daytable(), B.lgb()
    put("LightGBM", {n: lists(LN, other, n, r0) for n in (5, 10)}, r0)
    D.DIR = home
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    F = pd.DataFrame(rows)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(F.round(2).to_string(index=False), flush=True)
    U = []
    for nm, key in list(L.KEY.items()):
        s = score if key == "main" else L.ranks(key)
        for n in (5, 10):
            v, w = (100 * V.power(nm, q) for q in (V.lists(nm, s, n, "2019-02-01")[1], lists(nm, s, n, r0, "2019-02-01")))
            m = M.DAY[[e for _, e, p in lists(nm, s, n, r0, "2019-02-01") if len(p)]] >= np.datetime64("2025-01-01")
            U.append(dict(範囲=nm, 銘柄=n, 毎日計算=v.mean(), 週末版=w.mean(), 残る割合=w.mean() / v.mean(), t=tv(w), 直近23か月の週末版=w[m].mean()))
    U = pd.DataFrame(U)
    U.round(4).to_csv(os.path.join(OUT, "ranges.csv"), index=False)
    print(U.round(3).to_string(index=False), flush=True)
    T, O = pd.read_csv(ARG[9], dtype={"銘柄": str}), []
    dn = np.array([str(d)[:10] for d in M.DAY])
    for n, f in ((5, "N5・D5"), (10, "N・D")):
        g, a, b = T[(T.種類 == "夜の株") & (T.形 == f)].groupby("買う日"), 0, 0
        for i, _, p in A[0][n]:
            k = dn[r0[i] + 1]                                            # その週の最初の営業日
            if r0[i] == i - 1 and k in g.groups and k >= "2026-01-05":
                a, b = a + len(set(g.get_group(k).銘柄) & {code[j] for j in p}), b + len(p)
        O.append((n, 100 * a / b, b // n))
    print("道具の一覧と同じ割合", O)
    x = [(n, 12 * L.yen(A[0][n], n, V.WIDE[n] * R.PUT)[0][LATE].mean(), 12 * fixed(A[0][n], n, r0)[LATE].mean()) for n in (5, 10)]
    print("夜の株の1年：株数を毎日数え直す・表のまま", [(n, round(a), round(b)) for n, a, b in x])
    K_, ex = X_.resting(), []
    for n in (5, 10):
        on, off = {}, []
        for d, e, p in A[0][n]:
            z, g = K_[e, p], np.nan_to_num(W.N[e, p])
            if z.any():
                on.setdefault(e, []).extend(g[z])
            off += list(g[~z])
        v, q = np.array([np.mean(q) for q in on.values()]), np.concatenate(list(on.values()))
        ex.append(dict(銘柄=n, 回数=len(q), 晩=len(v), 権利落ちの晩=100 * q.mean(), ほかの晩=100 * np.mean(off), 晩でまとめたt=(v.mean() - np.mean(off)) / (v.std(ddof=1) / len(v) ** .5)))
    ex = pd.DataFrame(ex)
    ex.round(4).to_csv(os.path.join(OUT, "ex_night.csv"), index=False)
    print(ex.round(3).to_string(index=False))
    g, V_ = F.set_index(["場合", "形"]), []
    for nm, (n, _) in V.FORM.items():
        k, u = nm + " 夕方版", U[(U.銘柄 == n) & (U.範囲 != LN)]
        a, s3 = g.loc[("週末", k)], lambda v: "・".join(f"{v[q]:.2f}" for q in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731
        five = [g.loc[(q, k)] for q in ("週末", "月曜の夕方", "火曜の夕方", "水曜の夕方", "木曜の夕方")]
        z, h = g.loc[("朝に売った銘柄は買い直さない", k)], g.loc[("LightGBM", k)]
        fl = 2.8 if nm.startswith("形 D") else 3.0
        V_ += [(nm, "1. 週末版が「使ってよい」", a.使ってよい, f"{s3(a)}、不利{a.約定が不利:.2f}、夜が止まった年{a.夜が止まったマイナス:.1f}%、追い風なし{a.追い風なし / 1e4:.1f}万円・{a.追い風なしのマイナス:.1f}%"),
               (nm, "2. 月〜金のどの夕方に作っても「使ってよい」", all(q.使ってよい for q in five), "・".join(f"{q.厳しい:.2f}（追い風なし{q.追い風なしのマイナス:.1f}%）" for q in five)),
               (nm, "3. 見ていない3つの範囲のうち2つ以上で、選ぶ力の65%以上が残る", int((u.残る割合 >= .65).sum()) >= 2, "、".join(f"{q.範囲} {100 * q.残る割合:.0f}%" for q in u.itertuples())),
               (nm, f"4. LightGBM で学んだ点数でも{fl}以上", h.厳しい >= fl, f"{h.厳しい:.2f}"),
               (nm, "5. 大きな事故でも2.2以上", boom[nm] >= 2.2, f"{boom[nm]:.2f}"),
               (nm, "6. 朝に売った銘柄を買い直さなくても「使ってよい」", z.使ってよい, f"{s3(z)}、追い風なし{z.追い風なし / 1e4:.1f}万円・{z.追い風なしのマイナス:.1f}%"),
               (nm, "7. 月1回版より0.15以上高い（3.05・4.50・4.50）", a.厳しい >= 3.20 and a.窓 >= 4.65 and a.二〇一九年から >= 4.65, s3(a)),
               (nm, "8. 毎日の道具の一覧と95%以上同じ（2026年）", dict((q[0], q[1]) for q in O)[n] >= 95, f"{dict((q[0], q[1]) for q in O)[n]:.1f}%")]
    pd.DataFrame(V_, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V_:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


def stops():
    """後から足した確かめ：権利落ちの晩を休む決まりを入れた時の強さと、やめる線・日ごとの落ち込み（数え方は se_lab.guard の7と同じ）"""
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN, G = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY)), B.G
    score, r0, K_, X0, rows, out = L.ranks("main"), lastrow(0), X_.resting(), C.daytable(), [], []
    C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
    A = {n: lists(LN, score, n, r0) for n in (5, 10)}
    rest = {n: [(d, e, p[~K_[e, p]]) for d, e, p in A[n]] for n in (5, 10)}
    for nm, (n, day) in V.FORM.items():
        for lab, X in (("そのまま", A[n]), ("権利落ちの晩は配当の出る銘柄を休む", rest[n])):
            rows.append(dict(決まり=lab, **C.form(nm, X, H, H1, dr)))
        X, b = rest[n] if n == 10 else A[n], (4 - V.WIDE[n] - (DAY if day else 0)) / 3
        a, t = L.yen(X, n, V.WIDE[n] * R.PUT)
        U = {"n": (a, a - t, .748, .597, t, None)}
        if day:
            U["d"] = T4.legs(n, V.WIDE[n], H1)["d"]
        i, c5 = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
        P_, cut, off = {q: v * H[q][i][:, 108:] for q, v in Z.same(b).items()}, {q: float(c5[q]) for q in "begt"}, dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0.)
        for q, v in U.items():
            P_[q], cut[q], off[q] = np.tile(v[0][LATE], (120, 1)), v[2], -v[4][LATE].mean()
        P_["y"], cut["y"], off["y"] = np.tile(np.ravel(S.yields(b, 2.))[LATE], (120, 1)), .75, -np.ravel(S.yields(b, 0.) - S.yields(b, 2.))[LATE].mean()
        rng = np.random.default_rng(131)
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        good = {q: (v - (1 - cut[q]) * v.mean(1, keepdims=True))[p[:, None], tt] for q, v in P_.items()}
        bad = {q: (v - v.mean(1, keepdims=True) + off[q])[p[:, None], tt] for q, v in P_.items()}
        real = G.fall(sum(P_.values())).max(1)
        for lab, g, d, st in (("全体", sum(good.values()), sum(bad.values()), 1000), *((B.JA[q], good[q], bad[q], 500) for q in P_ if q in "ndybe")):
            v = G.line(g, st)
            out.append(dict(形=nm + " 週末版", 線=lab, 円=v, 間違ってやめる3年=G.hit(g, v, 36), 気づける1年=G.hit(d, v, 12), 気づける2年=G.hit(d, v, 24), 本当の並びで線に触れる組=100 * (real >= v).mean() if lab == "全体" else np.nan))
        put, dd = V.WIDE[n] * R.PUT / n, np.zeros(len(M.DAY))
        for d, ex, pk in X:
            y0 = np.nan_to_num(W.YEN[d - 1, pk], nan=np.inf)
            dd[ex] += (np.minimum(np.floor(put / y0), 99) * np.nan_to_num(W.YEN[d, pk]) * np.nan_to_num(W.N[ex, pk])).sum()
        if day:
            T_ = D.play(0, n, DAY * R.PUT)[4]
            dd += np.bincount(T_[:, 0].astype(int), T_[:, 3] * T_[:, 4] * np.nan_to_num(T_[:, 5]), len(M.DAY))
        q = dd[(W.M >= 120) & (W.M < 215)]
        eq = np.cumsum(q)
        print(nm, f"日本株のいちばん悪い1日 {q.min():,.0f}円、日ごとに見た一番深い落ち込み {(np.maximum.accumulate(np.maximum(eq, 0)) - eq).max():,.0f}円")
    F, O = pd.DataFrame(rows), pd.DataFrame(out)
    F.round(3).to_csv(os.path.join(OUT, "rest.csv"), index=False)
    O.round(1).to_csv(os.path.join(OUT, "stops.csv"), index=False)
    print(F.round(2).to_string(index=False))
    print(O.round(1).to_string(index=False))


if __name__ == "__main__":
    globals()[CMD]()
