#!/usr/bin/env python3
"""国内FX の口座のお金を減らして、浮いた分を株に回す（第274部、2026-12-27）。計画書 research/fx_cash.md

使い方
  python3 -I -W ignore project/tools/tz_lab.py cap <FX の日ごとの円 csv>                 残高が減ったらドル円の量を落とす決まりで、口座がもつか
  python3 -I -W ignore project/tools/tz_lab.py run <ru_lab.py run と同じ12個> <half/legs.npz>     選んだ額で、形の手堅さ・円・守り・やめる線
FX の日ごとの円 csv：列 b（ドル円の仲値の後、1万通貨、費用0.6pips）、e（ユーロドル、1万通貨、0.7pips）。fx2_lab.days() を書き出したもの"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "fx_cash")
os.makedirs(OUT, exist_ok=True)
CASH, NEED_B, NEED_E, CUT = (205_000, 225_000, 250_000, 275_000, 300_000), 68_000., 86_000., (.40403, .994)
ALL, NOW = 975_000., 300_000


def year(b, e, F, starts, n=262):
    """starts のそれぞれの日から1年（n 営業日）。(ドル円の量を落とした日があったか、FX の円、量を落とさない時の円、いちばん少ない残高)"""
    bal, full, low, cutdown = np.full(len(starts), float(F)), np.zeros(len(starts)), np.full(len(starts), float(F)), np.zeros(len(starts), bool)
    for d in range(n):
        x, y = b[starts + d], e[starts + d]
        q = np.clip(np.floor(bal / NEED_B), 0, 3)
        on = np.isfinite(x)
        cutdown |= on & (q < 3)
        bal = bal + np.where(on, q * np.nan_to_num(x), 0.)
        full += 3 * np.nan_to_num(x) + np.nan_to_num(y)
        low = np.minimum(low, bal)
        bal = bal + np.where(bal >= NEED_E, np.nan_to_num(y), 0.)
        low = np.minimum(low, bal)
    return cutdown, bal - F, full, low


def cap():
    D = pd.read_csv(ARG[0], index_col=0, parse_dates=True)
    b, e, Y = D.b.to_numpy(), D.e.to_numpy(), D.index.year.to_numpy()
    soft = lambda s, c: s - (1 - c) * np.nanmean(s)                      # noqa: E731
    span, rows = {"選ぶ（2010〜2017年に始める）": (2010, 2017), "確かめ（2018年から始める）": (2018, 2026)}, []
    for nm, (a, z) in span.items():
        i = np.flatnonzero((Y >= a) & (Y <= z))
        i = i[i + 262 <= len(b)]
        for lab, c in (("割り引き", CUT), ("見たまま", (1., 1.))):
            for F in CASH:
                k, got, full, low = year(soft(b, c[0]), soft(e, c[1]), F, i)
                rows.append(dict(期間=nm, もうけ=lab, 口座=F, 始めた日の数=len(i), 量を落とす割合=100 * k.mean(), もうけの減り=100 * (1 - got.mean() / full.mean()), いちばん少ない残高=low.min(), 一年の円=got.mean()))
    T = pd.DataFrame(rows)
    T["通る"] = (T.量を落とす割合 <= 15) & (T.もうけの減り <= 2) & (T.いちばん少ない残高 >= NEED_E)
    first = T[T.期間.str.startswith("選ぶ") & (T.もうけ == "割り引き")]
    print(first.round(2).to_string(index=False))
    good = first[first.通る].口座
    F = int(good.min()) if len(good) else NOW
    json.dump(F, open(os.path.join(OUT, "pick.json"), "w"))
    print("選んだ額", F)
    rest = T[T.期間.str.startswith("確かめ") & T.口座.isin([F, NOW])]
    print(rest.round(2).to_string(index=False))
    T[T.期間.str.startswith("選ぶ") | T.口座.isin([F, NOW])].round(3).to_csv(os.path.join(OUT, "cap.csv"), index=False)      # 選ばなかった額の確かめは残さない


def run():
    F = json.load(open(os.path.join(OUT, "pick.json")))
    k, box = (ALL - F) / (ALL - NOW), 70_312 / 168_750
    sys.argv = ["x", "none", *ARG[:12]]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L = U.legs()
    kinds = {"形 N5 夕方版": dict(b=1, e=1, v=1.5, d=1, y=box, g=box), "形 N5 週末版": dict(b=1, e=1, w=1.5, h=1, y=box, g=box), "形 V6 夕方版": dict(a=.5, b=1, e=1, v=1.5, d=1),
             "形 D 夕方版": dict(b=1, e=1, m=1.75, y=.75, g=.75, t=.75)}
    grow = lambda w: {q: v * (1 if q in "abe" else k) for q, v in w.items()}      # noqa: E731
    W = {**kinds, **{f"{n}（FX {F / 1e4:g}万円）": grow(w) for n, w in kinds.items()}}
    T = U.table(W, *L)
    keep = ["厳しい", "窓", "二〇一九年から", "約定が不利", "事故", "割り引き：1年", "割り引き：悪い5%", "これから：1年", "これから：悪い5%", "追い風なし：1年", "追い風なし：マイナス", "夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]
    T = T.set_index("形")[keep] if "形" in T.columns else T[keep]
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.T.round(2).to_string())
    del L
    os.environ["YEARS"] = "5"
    sys.argv = ["x", ARG[12]]
    import ty_lab as Y                                                   # noqa: E402
    Y.FORM = {k_: v for k_, v in Y.FORM.items() if k_ in ("形 N5 夕方版", "形 N5 週末版", "形 V6 夕方版")}
    stop = {}
    for f in ("形 N5 夕方版", "形 N5 週末版"):
        g = f + "（少ない口座）"
        Y.FORM[g] = (grow(Y.FORM[f][0]), *Y.FORM[f][1:])
        for n in (f, g):
            G, size = Y.walk(n, Y.paths(n, "これから"), Y.ill(n, "これから"), ramp=False)
            tot = sum(G.values()).sum(1)
            stop[n] = (100 * (size[:, -1] == 0).mean(), np.median(tot) / 1e4, np.quantile(tot, .05) / 1e4)
    print("いまの線のまま5年：（やめになった割合、5年の合計の真ん中、悪い5%）", {n: tuple(round(x, 1) for x in v) for n, v in stop.items()})
    V, man = [], 1e4
    for f in ("形 N5 夕方版", "形 N5 週末版"):
        a, z, s0, s1 = T.loc[f], T.loc[f"{f}（FX {F / 1e4:g}万円）"], stop[f], stop[f + "（少ない口座）"]
        four = ["厳しい", "窓", "二〇一九年から", "約定が不利"]
        V += [(f, "1. 手堅さが0.05を超えて下がらない", all(z[c] >= a[c] - .05 for c in four) and z.約定が不利 >= 1.887 and z.事故 >= 1.887, "、".join(f"{a[c]:.2f} → {z[c]:.2f}" for c in [*four, "事故"])),
              (f, "2. 1年の円が1.0万円以上増え、悪い5%が下がらない", all(z[c + "：1年"] >= a[c + "：1年"] + man and z[c + "：悪い5%"] >= a[c + "：悪い5%"] for c in ("割り引き", "これから")),
               "、".join(f"{c} {a[c] / man:.1f} → {z[c] / man:.1f}万円" for c in ("割り引き：1年", "割り引き：悪い5%", "これから：1年", "これから：悪い5%"))),
              (f, "3. 守り", z["追い風なし：1年"] >= a["追い風なし：1年"] and z["追い風なし：マイナス"] <= 10 and z["夜が止まる：1年"] > 0 and z["夜が止まる：マイナス"] <= 20 and z["2つが止まる：1年"] > 0,
               f"追い風なし {a['追い風なし：1年'] / man:.1f} → {z['追い風なし：1年'] / man:.1f}万円（マイナス{z['追い風なし：マイナス']:.1f}%）、夜が止まる {z['夜が止まる：1年'] / man:.1f}万円（{z['夜が止まる：マイナス']:.1f}%）、2つ {a['2つが止まる：1年'] / man:.1f} → {z['2つが止まる：1年'] / man:.1f}万円"),
              (f, "4. いまの線のまま、5年のまちがいが10%以下・2ポイントより増えない", s1[0] <= 10 and s1[0] <= s0[0] + 2, f"{s0[0]:.1f}% → {s1[0]:.1f}%")]
    pd.DataFrame(V, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


{"cap": cap, "run": run}[CMD]()
