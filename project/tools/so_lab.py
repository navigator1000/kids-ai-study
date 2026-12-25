#!/usr/bin/env python3
"""国内FX の量と、口座に置くお金を見直す（第240部、2026-12-26）。計画書 research/fx_size.md。

使い方
  python3 -I -W ignore project/tools/so_lab.py cap <te_lab.py と同じ引数>                    口座に要るお金
  python3 -I -W ignore project/tools/so_lab.py choose <rd_lab.py と同じ8つ>                  2014〜18年の安定度
  python3 -I -W ignore project/tools/so_lab.py guard|run <ru_lab.py run と同じ12個>     柱が止まった1年／選んだ量の確かめ
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "fx_size")
SIZE = [(3, 1), (2, 1), (1, 1), (3, .5), (2, .5), (1, .5)]               # ドル円、ユーロドル（万通貨）
ALL, NOW = 97.5, (3, 1)
name = lambda q: f"{q[0]}／{q[1]:g}"                                      # noqa: E731


def cap():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "run", *ARG]
    import fx2_lab as X                                                  # noqa: E402
    b, e = X.days()
    cut, rows = (X.FG.HC.cut_b(.6), .994), []
    soft = lambda s, c: s - (1 - c) * s.mean()                           # noqa: E731
    for q in SIZE:
        z = {}
        for f in range(50_000, 350_000, 50_000):
            z[f] = [100 * X.hold(soft(b, c), soft(e, d), *q, f)[0].mean() for c, d in ((1, 1), cut)]
        need = min(f for f, v in z.items() if min(v) >= 99)
        rows.append(dict(量=name(q), ドル円=q[0], ユーロドル=q[1], 口座=need, 見たまま=z[need][0], 割り引き=z[need][1], ひとつ下の額=min(z[need - 50_000]) if need > 50_000 else np.nan))
    T = pd.DataFrame(rows)
    T.round(2).to_csv(os.path.join(OUT, "cap.csv"), index=False)
    print(T.round(1).to_string(index=False))


def money():
    T = pd.read_csv(os.path.join(OUT, "cap.csv"))
    return {(int(r.ドル円), float(r.ユーロドル)): (ALL - r.口座 / 1e4) / 67.5 for r in T.itertuples()}      # 株と現物を何倍にできるか


def choose():
    sys.argv = ["x", "none", *ARG]
    import re_lab as T4                                                  # noqa: E402
    N, S, Q, E, R, stab = T4.N, T4.S, T4.Q, T4.E, T4.R, T4.stab
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2014, 2019))
    H, m, h, rows, big = np.load(ARG[1]), slice(60, 120), slice(48, 108), [], money()
    for n, a in ((5, 1.5), (10, 1.75)):
        x, c = (Q.month(v) for v in E.D.play(0, n, R.PUT)[:2])
        for q in SIZE:
            k, r = big[q], dict(銘柄=n, 量=name(q), 倍=big[q])
            (n0, nt), b = S.early(n, a * k * R.PUT), (4 - T4.DAY - a) / 3 * k
            for lab, bad in (("ふつう", 0), ("1ティック不利", 1)):
                y = n0 - bad * nt + T4.DAY * k * (x - bad * c) + np.ravel(S.yields(b, 4. if bad else 2.))
                L = [q[0] / 3 * H["b"][i][h] + q[1] * H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m] for i in range(24)]
                r[lab], r[lab + "の1年"] = np.median([stab(v) for v in L]), np.median([v.mean() * 12 for v in L])
            rows.append(r)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "choose.csv"), index=False)
    print(T.round(2).to_string(index=False))
    z = T.groupby("量")["1ティック不利"].mean().sort_values(ascending=False)
    print("5銘柄と10銘柄の平均（約定が不利）：", z.round(3).to_dict(), "　いまの量との差がいちばん大きいもの", round(z.iloc[0] - z[name(NOW)], 3))
    json.dump(list(z.index), open(os.path.join(OUT, "order.json"), "w"), ensure_ascii=False)


def forms(q, k, short="形 N5"):
    """量 q、株と現物は k 倍の、夕方版と週末版"""
    b = 1.25 / 3 * k
    fx = {z: v for z, v in (("b", q[0] / 3), ("e", q[1])) if v}
    return {f"{short} 夕方版（{name(q)}）": dict(**fx, v=1.5 * k, d=k, y=b, g=b, t=b), f"{short} 週末版（{name(q)}）": dict(**fx, w=1.5 * k, h=k, y=b, g=b, t=b)}


def ready():
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    return U, U.legs()


def guard():
    U, L = ready()
    big, F = money(), {}
    for q in SIZE:
        F.update(forms(q, big[q]))
    T = U.table(F, *L)
    keep = ["夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]
    T["守り"] = np.where((T[keep[0]] > 0) & (T[keep[1]] <= 20) & (T[keep[2]] > 0), "○", "×")
    T.to_pickle(os.path.join(ARG[-1] + ".pkl"))                          # もうけの数字は、選んだ後の run でだけ開ける
    T[[*keep, "守り"]].round(1).to_csv(os.path.join(OUT, "guard.csv"))
    print(T[[*keep, "守り"]].round(1).to_string())
    for nm in json.load(open(os.path.join(OUT, "order.json"))):
        if all(T.loc[f"形 N5 {v}（{nm}）", "守り"] == "○" for v in ("夕方版", "週末版")):
            json.dump(nm, open(os.path.join(OUT, "pick.json"), "w"), ensure_ascii=False)
            print("選んだ量：", nm)
            return


def run():
    T, nm = pd.read_pickle(ARG[-1] + ".pkl"), json.load(open(os.path.join(OUT, "pick.json")))
    show, V = ["厳しい", "窓", "二〇一九年から", "約定が不利", "事故", "割り引き：1年", "割り引き：悪い5%", "これから：1年", "これから：悪い5%", "追い風なし：1年", "追い風なし：マイナス", "月末の落ち込み"], []
    for v in ("夕方版", "週末版"):
        a, b = T.loc[f"形 N5 {v}（{name(NOW)}）"], T.loc[f"形 N5 {v}（{nm}）"]
        y = lambda k: f"{a[k] / 1e4:.1f} → {b[k] / 1e4:.1f}万円"          # noqa: E731
        V += [(v, "1. 厳しい数え方が0.10以上高く、窓・2019年からが0.05を超えて下がらない", b.厳しい >= a.厳しい + .1 and b.窓 >= a.窓 - .05 and b.二〇一九年から >= a.二〇一九年から - .05, "、".join(f"{a[k]:.2f} → {b[k]:.2f}" for k in show[:3])),
              (v, "2. 約定がいつも不利でも下がらない", b.約定が不利 >= a.約定が不利, f"{a.約定が不利:.2f} → {b.約定が不利:.2f}"),
              (v, "3. 割り引いた1年と、悪い5%の年が下がらない", b["割り引き：1年"] >= a["割り引き：1年"] and b["割り引き：悪い5%"] >= a["割り引き：悪い5%"], y("割り引き：1年") + "、悪い5% " + y("割り引き：悪い5%")),
              (v, "4. 追い風なしの1年が下がらず、マイナス10%以下", b["追い風なし：1年"] >= a["追い風なし：1年"] and b["追い風なし：マイナス"] <= 10, y("追い風なし：1年") + f"、マイナス {a['追い風なし：マイナス']:.1f}% → {b['追い風なし：マイナス']:.1f}%"),
              (v, "5. 大きな事故で1.887以上", b.事故 >= 1.887, f"{a.事故:.2f} → {b.事故:.2f}")]
    T = T[[*show, "夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]]
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print("選んだ量", nm, "\n", T.loc[[k for k in T.index if name(NOW) in k or f"（{nm}）" in k]].T.round(2).to_string())
    pd.DataFrame(V, columns=["版", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


if __name__ == "__main__":
    dict(cap=cap, choose=choose, guard=guard, run=run)[CMD]()
