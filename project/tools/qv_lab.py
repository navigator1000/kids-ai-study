#!/usr/bin/env python3
"""何百回も試した中の「運」ではないか（第208部、2026-12-25）。計画書 research/luck_test.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qv_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz> <qj_lab.py prep の npz>
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "luck_test")
sys.argv = ["x", *ARG[:6]]
import qr_lab as X                                                       # noqa: E402
L, M, F, R, S = X.L, X.M, X.F, X.R, X.S
E = L.I.E
JA = {**E.NAME, "m5": "夜の株（月1回版）", "k5": "夜の株（かんたん版）", "n5": "夜の株（形 D5）", "n10": "夜の株（形 D）", "d5": "昼の株（5銘柄、12時30分）", "d10": "昼の株（10銘柄、12時30分）"}
tv = lambda v: float(v.mean() / v.std(ddof=1) * len(v) ** .5)            # noqa: E731


def main():
    os.makedirs(OUT, exist_ok=True)
    with contextlib.redirect_stdout(io.StringIO()):
        G = E.legs()
    H, dr = np.load(ARG[1]), F.draws()
    sl, Z = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), X.resting()
    for k, how in (("m5", "順"), ("k5", "窓")):
        a, _ = L.yen([(d, e, p[~Z[e, p]]) for d, e, p in L.pick(X.LN, sl, 20, 5, 1, how=how)], 5, X.PUT)
        G[k] = np.tile(a[120:215] / 1.5, (120, 1)), .748
    # 検査A
    med = lambda k, s: float(np.median([tv(v[s][np.abs(v[s]) > 0] if k == "t" else v[s]) for v in H[k]]))      # noqa: E731
    now, old = slice(0, 203), slice(0, 84)
    A = {k: (med(k, now), med(k, old) if k in "be" else np.nan) for k in "besgt"}
    row = {k: G[k][0][0] for k in G}
    y = np.ravel(S.yields(1., 2.))
    A["y"] = tv(y[12:215]), tv(y[120:215])
    for n in (5, 10):
        A[f"n{n}"] = tv(np.r_[S.early(n, R.PUT)[0][60:120], row[f"n{n}"]]), tv(row[f"n{n}"])
        A[f"d{n}"] = (tv(row[f"d{n}"]),) * 2
    for k in ("m5", "k5"):
        A[k] = (tv(row[k]),) * 2
    h = E.Z.cases(E.Z.table(range(2014, 2027)), 2 * R.PUT)["ふつう"] / 2
    A["h"] = tv(h[60:215]), tv(h[120:215])
    real = {k: bool(a >= 3.9 and b >= 2) for k, (a, b) in A.items()}
    T = pd.DataFrame([dict(柱=JA.get(k, k), 全部の期間のt=a, 見ていない数字のt=b, 判定="運では説明できない" if real[k] else "運かもしれない", これからの一年=12 * float(np.median(E.shift(*G[k], True).mean(1)))) for k, (a, b) in A.items()])
    T.round(2).to_csv(os.path.join(OUT, "legs.csv"), index=False)
    print(T.round(2).to_string(index=False))
    # 検査B・C
    w = {5: (4 - 1.5 - 1.25) / 3, 10: (4 - 1.75 - 1.25) / 3}
    FORM = {"ページの1位（国内だけの形）": dict(b=1, e=1, s=1, g=1, t=1),
            "月1回版": dict(b=1, e=1, g=.625, t=.625, y=2.5 / 3, m5=1.5), "かんたん版": dict(b=1, e=1, g=.625, t=.625, y=2.5 / 3, k5=1.5),
            "形 D5": dict(b=1, e=1, g=.625, t=.625, y=2.5 / 3, n5=1.5), "形 D": dict(b=1, e=1, g=.5625, t=.5625, y=.75, n10=1.75),
            "形 N5": dict(b=1, e=1, g=.75 * w[5], t=.75 * w[5], y=w[5], n5=1.5, d5=1.25), "形 N": dict(b=1, e=1, g=.75 * w[10], t=.75 * w[10], y=w[10], n10=1.75, d10=1.25),
            "形 T": dict(b=1, e=1, g=.75, t=.75, h=2)}

    def year(v, ri, mi):
        a = v[ri[:, None], mi].sum(1)
        return dict(一年=np.median(a), 悪い5=np.quantile(a, .05), マイナス=100 * (a < 0).mean())
    zero = lambda v: v - v.mean(1, keepdims=True)                        # noqa: E731
    rows = []
    for nm, q in FORM.items():
        nights = [k for k in q if k[0] in "nmk" and len(k) > 1]
        for f in ((1., .75, .5, .25, 0.) if nights else (1.,)):
            v = 0
            for k, c in q.items():
                z = E.shift(*G[k], True) if real[k] else zero(G[k][0])
                v = v + c * (zero(z) + (f if k in nights else 1.) * z.mean(1, keepdims=True))
            rows.append(dict(形=nm, 夜の株の強さ=f, **year(v, *dr)))
    sys.argv = ["x", "none", *ARG[:5], ARG[6]]
    import qj_lab as J                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        V = J.legs()[0]
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    soon = lambda k: J.red(V[k][0], np.minimum(V[k][2] * V[k][0].mean(1, keepdims=True), V[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731
    ok = {**real, "a": False, "c": False, "n": real["n5"]}
    for f in (1., .75, .5, .25, 0.):
        v = 0
        for k, c in J.FORM["V3（Vantage＋国内FX＋証券）"].items():
            z = soon(k) if ok[k] else zero(V[k][0])
            v = v + c * (zero(z) + (f if k == "n" else 1.) * z.mean(1, keepdims=True))
        rows.append(dict(形="形 V3", 夜の株の強さ=f, **year(v, ri, mi)))
    B = pd.DataFrame(rows)
    B["線"] = ["" if v.夜の株の強さ < 1 else "○" if v.一年 >= 1e5 and v.マイナス <= 10 else "×" for v in B.itertuples()]
    B.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print("\n" + B.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
