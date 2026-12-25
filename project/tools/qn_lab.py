#!/usr/bin/env python3
"""月1回版を、Vantage を続ける形に入れる・証券会社の条件が違う時（第202部、2026-12-25）。計画書 research/month_cases.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qn_lab.py keep  <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz> <qj_lab.py prep の npz>
  python3 -I -W ignore project/tools/qn_lab.py cases <同じ7つ>
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "month_cases")
sys.argv = ["x", "none", *ARG[:6]]
import ql_lab as L                                                       # noqa: E402
M, W, I, F, R, S, stab = L.M, L.W, L.I, L.F, L.R, L.S, L.stab
LN, PUT, KTH = next(iter(L.KEY)), 1.5 * R.PUT, (1, 6, 11, 16)
r2 = lambda v: round(float(v), 2)                                        # noqa: E731


def lists():
    M.ready()
    return pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy()


def keep():
    """A. V3・V2 の夜の株を、月1回版に取り替える"""
    sl = lists()
    sys.argv = ["x", "none", *ARG[:5], ARG[6]]
    import qj_lab as J                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        base, bad = J.legs()
    J.FORM.pop(next(iter(J.FORM)))                                       # V1（国内FX なし）は第195部で×なので外す
    row = lambda v: np.tile(v, (144, 1))                                 # noqa: E731
    A, B, legs0 = [], [], J.legs
    for k in KTH:
        n0, nt = L.yen(L.pick(LN, sl, 20, 5, k, how="順"), 5, PUT)
        G = dict(base, n=(row(n0[120:215]) / 1.5, n0[215] / 1.5, .748, -nt[120:215].mean() / 1.5))
        E = dict(bad, n=(row((n0 - nt)[120:215]) / 1.5, (n0 - nt)[215] / 1.5, .597))
        J.legs, J.OUT = (lambda G=G, E=E: (G, E)), os.path.join(OUT, f"day{k:02d}")
        os.makedirs(J.OUT, exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):
            J.run()
        for f, box in (("forms", A), ("lines", B)):
            box.append(pd.read_csv(os.path.join(J.OUT, f + ".csv")).assign(選び直す日=k))
        if k == 1:
            print("■ V3（1番目の営業日）の守り")
            J.guard()
    J.legs = legs0
    A, B = pd.concat(A), pd.concat(B)
    T = A[A.場合.isin(["ふつう", "これから"])]
    print("\n" + T[["形", "選び直す日", "場合", "厳しい", "窓", "二〇一九年から", "約定が不利", "一年", "悪い5", "マイナス", "月末の落ち込み"]].sort_values(["形", "場合", "選び直す日"]).round(2).to_string(index=False))
    T.round(3).to_csv(os.path.join(OUT, "keep_forms.csv"), index=False)
    B.to_csv(os.path.join(OUT, "keep_lines.csv"), index=False)
    for (f, v), g in B.groupby(["形", "線"], sort=False):
        print("○" if g.通ったか.all() else "×", f, v, "：", " ／ ".join(g.数字.astype(str)))


def cases():
    """B. 12時30分で買う　C. ほかの条件"""
    os.makedirs(OUT, exist_ok=True)
    sl, H, dr = lists(), np.load(ARG[1]), F.draws()
    q = {k: L.FORM[k] for k in "begt"}
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    y2, y4 = tile(S.yields(2.5 / 3, 2.)), tile(S.yields(2.5 / 3, 4.))
    tot = lambda v, c, y: I.total(H, q, [(tile(v), c), (y, .75)], dr)    # noqa: E731
    C, noon = np.load(ARG[0])["C"], np.load(ARG[5])["n"]
    rows, lines, bs = [], [], []

    def add(nm, case, a, t):
        o, w = tot(a, .748, y2), tot(a - t, .597, y4)
        x, y = r2(o["厳しい"]), r2(w["厳しい"])
        rows.append(dict(形=nm, 場合=case, 割り引き十二月=o["厳しい"], 一位の窓=o["窓"], 二〇一九年から=o["二〇一九年から"], 不利を重ねる=w["厳しい"], 割り引いた一年=o["一年"], 悪い5=o["悪い5"], 夜の株の一年=12 * a[120:215].mean(), 見分け="使ってよい" if x >= 2.43 and y >= 1.887 else "量を減らして様子を見る" if x >= 1.887 else "使わない"))
        return rows[-1]
    for nm, how in (("月1回版", "順"), ("かんたん版", "窓")):
        A = L.pick(LN, sl, 20, 5, how=how)
        n0, nt = L.yen(A, 5, PUT)
        # B. 12時30分
        z = []
        for d, e, p in A:
            if not (np.datetime64("2024-01-01") <= M.DAY[e] < np.datetime64("2026-12-01")):
                continue
            g, u = W.N[e, p], C[d, p] / noon[d, p]
            ok = np.isfinite(g) & (np.abs(u - 1) < .3)
            y = R.LAST[d, p] * np.minimum(np.floor(PUT / 5 / W.YEN[d - 1, p]), 99)
            z += [(e, y[r], g[r], (1 + g[r]) * u[r] - 1) for r in np.flatnonzero(ok)]
        T = pd.DataFrame(z, columns=["日", "円", "引け", "昼"])
        day = lambda c: (T[c] * T.円).groupby(T.日).sum() / T.円.groupby(T.日).sum()      # noqa: E731, B023
        a, b = day("引け"), day("昼")
        kp, wd, tv, mu = (T.昼 * T.円).sum() / (T.引け * T.円).sum(), b.std() / a.std(), b.mean() / b.std() * len(b) ** .5, n0[120:215].mean()
        v = kp * mu + wd * (n0 - mu)
        o = add(nm, "12時30分（後場の始値）で買う", v, nt)
        print(f"{nm}：12時30分の値段がある取引 {len(T)}（{len(a)}晩）　1晩の平均 引け {100 * (T.引け * T.円).sum() / T.円.sum():.3f}% → 12時30分 {100 * (T.昼 * T.円).sum() / T.円.sum():.3f}%　ぶれ {wd:.2f}倍")
        for x in ((1, "1. 70%以上残る", kp >= .7, f"{100 * kp:.0f}%"), (2, "2. t が2以上", tv >= 2, f"{tv:.1f}"), (3, "3. 割り引き＋12月1.887以上", o["割り引き十二月"] >= 1.887, f"{o['割り引き十二月']:.2f}・{o['一位の窓']:.2f}・{o['二〇一九年から']:.2f}"), (4, "4. 約定が不利でも1.787以上", o["不利を重ねる"] >= 1.787, f"{o['不利を重ねる']:.2f}")):
            lines.append(dict(形=nm, 線=x[1], 通ったか=bool(x[2]), 数字=x[3]))
            print("○" if x[2] else "×", x[1], "：", x[3])
        # C. ほかの条件
        add(nm, "全部そろう", n0, nt)
        if how == "順":
            X = [(d, e, p[:5] if n % 2 == 0 else p[5:10]) for n, (d, e, p) in enumerate(L.pick(LN, sl, 20, 10, how="順"))]
        else:
            X, old = [], np.array([], int)
            for d, e, p in L.pick(LN, sl, 20, 20, how="窓"):
                p = p[~np.isin(p, old)][:5]
                X.append((d, e, p))
                old = p
        add(nm, "同じ銘柄をその日に買い直せない", *L.yen(X, 5, PUT))
        add(nm, "朝に売ったお金がその日に使えない（毎晩半分の量）", *L.yen(A, 5, PUT / 2))
        for x in (.1, .3):
            U = []
            for r in range(20):
                s2 = sl.copy()
                s2[:, np.random.default_rng(202 + r).random(sl.shape[1]) < x] = np.nan
                a2, t2 = L.yen(L.pick(LN, s2, 20, 5, how=how), 5, PUT)
                U.append((I.total(H, q, [(tile(a2), .748), (y2, .75)], dr)["厳しい"], r, a2, t2))
            U.sort(key=lambda v: v[0])
            add(nm, f"扱いのない銘柄が{round(10 * x)}割（20組の真ん中。いちばん下{U[0][0]:.2f}）", *U[10][2:])
        gross = L.yen([(d, e, p[np.isfinite(W.N[e, p])]) for d, e, p in A], 5, PUT)[0]
        held = np.zeros(len(M.DAY))
        for d, e, p in A:
            held[e] = (R.LAST[d, p] * np.minimum(np.floor(PUT / 5 / W.YEN[d - 1, p]), 99) * np.isfinite(W.N[e, p])).sum()
        hm = L.Q.month(held)
        assert np.abs(gross - n0).max() < 1e-6
        for c in (.0003, .0005, .001, .002):
            add(nm, f"費用が毎晩、往復{100 * c:.2f}%", n0 - c * hm, nt)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "cases.csv"), index=False)
    pd.DataFrame(lines).to_csv(os.path.join(OUT, "noon_lines.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    dict(keep=keep, cases=cases)[CMD]()
