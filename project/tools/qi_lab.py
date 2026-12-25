#!/usr/bin/env python3
"""形 D5 から柱を外して、口座と作業を減らせるか（第194部、2026-12-25）。計画書 research/simpler_d5.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qi_lab.py run <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
import qh_lab as E                                                       # noqa: E402
S, D, Q, F, R, stab = E.S, E.D, E.Q, E.F, E.R, E.stab
OUT, ALL = os.path.join(HERE, "..", "research", "simpler_d5"), 97.5 / 16.875
FORM = {"形 D5（いまの形）": dict(b=1, e=1, n=1.5, y=2.5 / 3, g=2.5 / 3, t=2.5 / 3),
        "甲 暗号資産なし": dict(b=1, e=1, n=1.5, y=1.25, g=1.25, t=0),
        "乙 暗号資産と高配当株なし": dict(b=1, e=1, n=1.5, y=0, g=2.5, t=0),
        "丙 暗号資産とユーロドルなし": dict(b=1, e=0, n=1.5, y=1.25, g=1.25, t=0),
        **{f"丁 証券口座だけ（夜{a}口）": dict(b=0, e=0, n=a, y=(ALL - a) / 2, g=(ALL - a) / 2, t=0) for a in (1.5, 2., 2.5)}}


def total(H, q, parts, dr):
    """ns_lab.total と同じ数え方で、ドル円とユーロドルも外せるようにしたもの"""
    i, j = np.arange(120) % 24, np.arange(120) % S.HOLD
    c5, dec = dict(zip(Q.FIVE, H["cut"])), dict(zip(Q.FIVE, H["dec"]))
    L = {k: v * H[k][i][:, 108:] for k, v in q.items() if v}
    x = sum(L.values()) + sum(p[j][:, 120:215] for p, _ in parts)
    y = sum(Q.red(v, c5[k]) for k, v in L.items()) + sum(Q.red(p[j][:, 120:215], c) for p, c in parts)
    dd = sum(q[k] * dec[k] for k in q) + sum(p[j][:, 215] for p, _ in parts)
    a = y[dr[0][:, None], dr[1]].sum(1)
    f = np.maximum.accumulate(np.maximum(np.cumsum(x, 1), 0), 1) - np.cumsum(x, 1)
    return dict(厳しい=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 一年=np.median(a), 悪い5=np.quantile(a, .05), マイナス=100 * (a < 0).mean(), 月末の落ち込み=np.median(f.max(1)))


def run():
    os.makedirs(OUT, exist_ok=True)
    L, H, dr = E.legs(), np.load(ARG[1]), F.draws()
    tile = lambda v: np.tile(v, (S.HOLD, 1))                             # noqa: E731
    one = {}
    rows, lines = [], []
    for nm, w in FORM.items():
        a = w["n"]
        if a not in one:
            one[a] = D.CC_.nights(["L 半分ずつ"], 5, a * R.PUT)["L 半分ずつ"]
        n0, nt = one[a]
        mu, tc = n0[120:215].mean(), nt[120:215].mean()
        q = {k: w[k] * (.75 if k in "gt" else 1) for k in "begt"}
        y = {t: tile(S.yields(w["y"], t)) if w["y"] else None for t in (0., 2., 4.)}
        yb = None if y[2.] is None else y[2.] - y[2.][:, 120:215].mean() - (y[0.] - y[2.])[:, 120:215].mean()
        P = dict(ふつう=(n0, .748, y[2.], .75), 約定が不利=(n0 - nt, .597, y[4.], .75), 夜が効かない=(n0 - mu - tc, 1., y[2.], .75), 日本株が全部効かない=(n0 - mu - tc, 1., yb, 1.))
        g = {k: total(H, q, [(tile(v), c)] + ([(z, cy)] if z is not None else []), dr) for k, (v, c, z, cy) in P.items()}
        fw = {"b": w["b"], "e": w["e"], "g": .75 * w["g"], "t": .75 * w["t"], "y": w["y"]}
        soon = sum(k * E.shift(*L[x], True) for x, k in fw.items() if k) + E.shift(np.tile(n0[120:215], (120, 1)), .748, True)
        z = soon[dr[0][:, None], dr[1]].sum(1)
        g["これから"] = dict(一年=np.median(z), 悪い5=np.quantile(z, .05), マイナス=100 * (z < 0).mean())
        rows += [dict(形=nm, 場合=k, **v) for k, v in g.items()]
        o, b, d, j, s = (g[k] for k in ("ふつう", "約定が不利", "夜が効かない", "日本株が全部効かない", "これから"))
        r2 = lambda v: round(float(v), 2)                                # noqa: E731
        V = [("1. 2.92以上・窓3.65以上・2019年から4.21以上", r2(o["厳しい"]) >= 2.92 and r2(o["窓"]) >= 3.65 and r2(o["二〇一九年から"]) >= 4.21, f"{o['厳しい']:.2f}・{o['窓']:.2f}・{o['二〇一九年から']:.2f}"),
             ("2. 約定が不利でも2.31以上", r2(b["厳しい"]) >= 2.31, f"{b['厳しい']:.2f}"),
             ("3. 夜が止まっても真ん中がプラス・マイナスの年20%以下", d["一年"] > 0 and d["マイナス"] <= 20, f"{d['一年']:,.0f}円・{d['マイナス']:.1f}%"),
             ("4. 日本株が全部止まっても真ん中がプラス", j["一年"] > 0, f"{j['一年']:,.0f}円・{j['マイナス']:.0f}%"),
             ("5. 直近2年のままで、1年20.8万円以上・悪い5%が＋7.8万円以上", s["一年"] >= 208_000 and s["悪い5"] >= 78_000, f"{s['一年']:,.0f}円・{s['悪い5']:,.0f}円・マイナス{s['マイナス']:.1f}%")]
        print(f"\n{nm}")
        for v in V:
            print("○" if v[1] else "×", v[0], "：", v[2])
            lines.append(dict(形=nm, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    pd.DataFrame(lines).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    dict(run=run)[CMD]()
