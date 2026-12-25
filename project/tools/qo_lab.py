#!/usr/bin/env python3
"""税金を引いた手取りで、形を並べ直す（第203部、2026-12-25）。計画書 research/take_home.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qo_lab.py <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <朝の1時間の npz> <qj_lab.py prep の npz>
  python3 -I -W ignore project/tools/qo_lab.py evening <ru_lab.py run と同じ12個>      第243部：夕方版・週末版と形 V6 の手取り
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
OUT = os.path.join(HERE, "..", "research", "take_home")
if ARG[0] != "evening":
    sys.argv = ["x", "none", *ARG[:6]]
    import ql_lab as L                                                   # noqa: E402
    M, F, R, E = L.M, L.F, L.R, L.I.E
FX, STOCK, HOLD_, COMP = ("b", "e"), ("n5", "n10", "d5", "d10", "h", "k", "m"), ("y", "g", "s"), ("t", "a", "c")
FORM = {"ページの1位（国内だけの形）": dict(b=1, e=1, s=1, g=1, t=1),
        "★（仮）形 T（1日4回）": dict(b=1, e=1, h=2, g=.75, t=.75),
        "★（仮）形 D5（1日10回、毎朝の計算）": dict(b=1, e=1, n5=1.5, y=2.5 / 3, g=.625, t=.625),
        "★（仮）かんたん版（1日10回、20銘柄を並べるだけ）": dict(b=1, e=1, k=1.5, y=2.5 / 3, g=.625, t=.625),
        "★（仮）月1回版（1日10回、毎日の計算なし）": dict(b=1, e=1, m=1.5, y=2.5 / 3, g=.625, t=.625),
        "形 D5 の暗号資産なし": dict(b=1, e=1, n5=1.5, y=1.25, g=.9375),
        "★（仮）形 N5（1日20回）": dict(b=1, e=1, n5=1.5, d5=1.25, y=1.25 / 3, g=.3125, t=.3125),
        "★（仮）形 N（1日40回）": dict(b=1, e=1, n10=1.75, d10=1.25, y=1 / 3, g=.25, t=.25),
        "★（仮）V3（Vantage を続ける）": dict(a=1, c=1, b=1, e=1, n5=1.5, y=40 / 16.875 - 1.5),
        "V3 の月1回版": dict(a=1, c=1, b=1, e=1, m=1.5, y=40 / 16.875 - 1.5)}
RATE = {"10%の人": .10, "20%の人": .20, "33%の人": .33}


def take(G, r, nisa=False):
    """税の種類ごとの1年の円から、手取りの1年の円"""
    fx, st, hold, comp = (G[k] for k in ("fx", "st", "hold", "comp"))
    own = np.maximum(fx, 0) + np.maximum(comp, 0)
    small = own <= 200_000
    t = np.maximum(fx, 0) * np.where(small, .05, .20315) + np.maximum(comp, 0) * np.where(small, .10, r * 1.021 + .10)
    t += .20315 * np.maximum(st if nisa else st + hold, 0)
    return fx + st + hold + comp - t


def main():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    A, dr = E.legs(), F.draws()
    sl, LN, put = pd.DataFrame(L.ranks("main")).rolling(20, min_periods=10).mean().to_numpy(), next(iter(L.KEY)), 1.5 * R.PUT
    row = lambda v: np.tile(v[120:215], (120, 1))                        # noqa: E731
    A["k"] = row(L.yen(L.pick(LN, sl, 20, 5), 5, put)[0] / 1.5), .748
    A["m"] = row(L.yen(L.pick(LN, sl, 20, 5, 11, how="順"), 5, put)[0] / 1.5), .748
    sys.argv = ["x", "none", *ARG[:5], ARG[6]]
    import qj_lab as J                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        B = J.legs()[0]
    V = {k: (B[k][0], B[k][2]) for k in "acbey"}
    V.update({k: (np.tile(A[k][0][:1], (144, 1)), .748) for k in ("n5", "m")})
    rng = np.random.default_rng(195)                                     # 第195部と同じくじ
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    rows = []
    for nm, w in FORM.items():
        T, (p, q) = (V, (ri, mi)) if "a" in w else (A, dr)
        for case, soon in (("割り引いた1年", False), ("これからの1年", True)):
            G = {}
            for g, ks in (("fx", FX), ("st", STOCK), ("hold", HOLD_), ("comp", COMP)):
                G[g] = sum((w[k] * E.shift(*T[k], soon)[p[:, None], q].sum(1) for k in ks if k in w), np.zeros(40000))
            y = sum(G.values())
            rows.append({"形": nm, "数え方": case, "税の前": np.median(y), "税の前の悪い5%": np.quantile(y, .05), **{f"手取り（所得税{k}）": np.median(take(G, r)) for k, r in RATE.items()}, "手取りの悪い5%（20%の人）": np.quantile(take(G, .20), .05), "金と高配当株を NISA に（20%の人）": np.median(take(G, .20, True)),
                         "申告が要る年（20万円超）": 100 * (np.maximum(G["fx"], 0) + np.maximum(G["comp"], 0) > 200_000).mean(), "国内FX": np.median(G["fx"]), "売り買いする株": np.median(G["st"]), "持つ株と投信": np.median(G["hold"]), "総合課税": np.median(G["comp"])})
    T = pd.DataFrame(rows)
    T.round(1).to_csv(os.path.join(OUT, "net.csv"), index=False)
    U = T.copy()
    U.iloc[:, 2:9] = (U.iloc[:, 2:9] / 1e4).round(1)
    U.iloc[:, 10:] = (U.iloc[:, 10:] / 1e4).round(1)
    print(U.round(1).to_string(index=False))


def evening():
    """第243部：いまの本命の形の手取り。くじは第195部・ru_lab.table と同じ"""
    sys.argv = ["x", "none", *ARG[1:]]
    import ru_lab as U                                                   # noqa: E402
    T, *rest = U.legs()
    red, Y5, Y0 = rest[5], (4 - 1.5 - 1.25) / 3, (4 - 1.5) / 3
    three = lambda q, **k: dict(b=1, e=1, y=q, g=q, t=q, **k)            # noqa: E731
    W = {"いまのまま（オススメの形だけ）": dict(a=1), "形 V7S 夕方版（証券口座を足した段）": U.ONE["形 V7S 夕方版"], "★（仮）形 V6 夕方版": U.FORM["形 V6 夕方版"], "★（仮）形 V6 夕方版（S&P500 の押し目買いなし）": {k: q for k, q in U.FORM["形 V6 夕方版"].items() if k != "c"},
         "★（仮）形 N5 夕方版": three(Y5, v=1.5, d=1), "★（仮）形 N5 週末版": three(Y5, w=1.5, h=1), "形 N30 夕方版（夜10・昼5）": three(1 / 3, m=1.75, d=1), "★（仮）形 D 夕方版": three(.75, m=1.75), "形 D5 夕方版": three(Y0, v=1.5)}
    kind = dict(fx="beBE", st="vwmdhsn", hold="yg", comp="act")
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi, rows = (st[:, :, None] + np.arange(3)).reshape(40000, 12), []
    mean = lambda k: T[k][0].mean(1, keepdims=True)                      # noqa: E731
    for case in ("割り引いた1年", "これからの1年"):
        X = {k: red(T[k][0], T[k][2] * mean(k) if case[0] == "割" else np.minimum(T[k][2] * mean(k), T[k][0][:, -23:].mean(1, keepdims=True))) for k in T}
        for nm, w in W.items():
            G = {g: sum((q * X[k][ri[:, None], mi].sum(1) for k, q in w.items() if k in ks), np.zeros(40000)) for g, ks in kind.items()}
            y, own = sum(G.values()), np.maximum(G["fx"], 0) + np.maximum(G["comp"], 0)
            rows.append({"数え方": case, "形": nm, "税の前": np.median(y), **{f"手取り（{k}）": np.median(take(G, r)) for k, r in RATE.items()}, "手取りの悪い5%（20%の人）": np.quantile(take(G, .20), .05), "NISA も使う（20%の人）": np.median(take(G, .20, True)),
                         "国内FX": np.median(G["fx"]), "売り買いする株": np.median(G["st"]), "持つ株と投信": np.median(G["hold"]), "総合課税": np.median(G["comp"]), "申告が要る年": 100 * (own > 200_000).mean()})
    Z = pd.DataFrame(rows)
    Z.round(1).to_csv(os.path.join(OUT, "evening.csv"), index=False)
    c = [k for k in Z.columns if k not in ("数え方", "形", "申告が要る年")]
    Z[c] = (Z[c] / 1e4).round(1)
    print(Z.round(1).to_string(index=False))


if __name__ == "__main__":
    evening() if ARG[0] == "evening" else main()
