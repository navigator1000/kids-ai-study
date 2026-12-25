#!/usr/bin/env python3
"""広げた範囲（501〜3000位）で、守りの線を通る厚さと、約定のずれ（第170部、2026-12-25）。計画書 research/wide_size.md。

使い方（<置き場> は pb_lab.py・pl_lab.py と同じ）
  python3 -I -W ignore project/tools/pm_lab.py list <kn の npz> <sv の npz> <kw の npz> <置き場>                                  足の要る番号
  python3 -I -W ignore project/tools/pm_lab.py run  <kn の npz> <sv の npz> <kw の npz> <置き場>                                  厚さと線1〜4
  python3 -I -W ignore project/tools/pm_lab.py fill <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足の場所> <1分足の場所…>   線5〜7
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pl_lab as L                                                       # noqa: E402
P, M, F, R, W, K, Q, A, HOLD, stab, s3 = L.P, L.M, L.F, L.R, L.W, L.K, L.Q, L.A, L.HOLD, L.stab, L.s3
OUT = os.path.join(HERE, "..", "research", "wide_size")
SIZES = (1.0, 1.25, 1.5)


def picks(key, n, slot):
    L.SLOT = slot
    return L.picks(key, n)


def run():
    os.makedirs(OUT, exist_ok=True)
    L.link()
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    rows, V = [], []
    for a in SIZES:
        b = (4 - a) / 3
        y2, y4, y0 = (Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=t)[0]) for t in (2.0, 4.0, 0.0))
        for n in (10, 5):
            r, t, two, _, _ = picks("U", n, a)
            m, w = Q.month(r), Q.month(two)
            mu, fee, yb = m[120:215].mean(), w[120:215].mean(), y2 - y2[120:215].mean() - (y0 - y2)[120:215].mean()
            for k, (v, c, y, cy) in dict(ふつう=(m, .748, y2, .75), 約定が不利=(m - w, .597, y4, .75), 夜が効かない=(m - mu - fee, 1.0, y2, .75), 夜のもうけが半分=(m - .5 * mu, 1.0, y2, .75), 日本株の2つが効かない=(m - mu - fee, 1.0, yb, 1.0)).items():
                rows.append(dict(夜の口=a, 銘柄=n, 場合=k, **Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (tile(y), cy)], dr)))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "sizes.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    t = T.set_index(["夜の口", "銘柄", "場合"])
    for n, nm in ((10, "形 G"), (5, "形 G5")):
        ok = [a for a in SIZES if t.loc[(a, n, "夜が効かない")]["マイナスの見込み"] <= 20 and t.loc[(a, n, "夜が効かない")]["割り引き一年"] > 0]
        if not ok:
            print(nm, "守りの線を通る厚さがない")
            continue
        a = max(ok)
        q, w, d, h, j = (t.loc[(a, n, k)] for k in ("ふつう", "約定が不利", "夜が効かない", "夜のもうけが半分", "日本株の2つが効かない"))
        print(f"\n{nm}：夜の株{a}口（{a * R.PUT:,.0f}円、1銘柄{a * R.PUT / n:,.0f}円）、残り{(4 - a) / 3 * R.PUT:,.0f}円ずつ。夜が効かない時のマイナスの年 {d['マイナスの見込み']:.1f}%、真ん中{d['割り引き一年']:,.0f}円")
        for v in [("1. 3.23以上・窓4.22以上・2019年から4.55以上", q["割り引き十二月"] >= 3.23 and round(q["一位の窓"], 2) >= 4.22 and round(q["二〇一九年から"], 2) >= 4.55, s3(q) + f"、割り引いた1年{q['割り引き一年']:,.0f}円、悪い5%{q['悪い5パーセント']:,.0f}円、マイナス{q['マイナスの見込み']:.2f}%"),
                  ("2. 約定が不利でも2.45以上", w["割り引き十二月"] >= 2.45, s3(w)), ("3. 夜の株のもうけが半分でも1.887以上", h["割り引き十二月"] >= 1.887, s3(h)),
                  ("4. 日本株の2つが同時に効かなくなっても、真ん中がプラス", j["割り引き一年"] > 0, f"{j['割り引き一年']:,.0f}円、マイナス{j['マイナスの見込み']:.0f}%")]:
            print("○" if v[1] else "×", v[0], "：", v[2])
            V.append(dict(形=nm, 夜の口=a, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
    pd.DataFrame(V).to_csv(os.path.join(OUT, "lines.csv"), index=False)


def trades(day0):
    L.link()
    M.ready()
    return {n: picks("U", n, 1.0)[3].query("d >= @day0") for n in (10, 30)}


def listing():
    T = trades(int(np.searchsorted(M.DAY if hasattr(M, "DAY") else np.load(ARG[0])["days"].astype("datetime64[D]"), np.datetime64("2024-12-30"))))
    m = int(np.searchsorted(M.DAY, np.datetime64("2026-11-25")))
    with open(os.path.join(L.WIDE, "codes.txt"), "w") as f:
        print("H1", *sorted({str(K.CODE[c]) for c in T[10].c}), file=f)
        print("M1", *sorted({str(K.CODE[c]) for c in T[30].query("d >= @m").c}), file=f)
    print("書いた")


def noon(d, code):
    f = os.path.join(d, code + ".npz")
    if not os.path.exists(f):
        return {}
    h = np.load(f)
    s = h["t"] % 86400
    k = (h["o"] > 0) & (s >= 12 * 3600) & (s < 15.4 * 3600)
    dd, a = np.unique(h["t"][k] // 86400, return_index=True)
    return dict(zip(dd.tolist(), h["o"][k][a].tolist()))


def fill():
    os.makedirs(OUT, exist_ok=True)
    dn = np.load(ARG[0])["days"].astype(int)
    T = trades(int(np.searchsorted(dn, int(np.datetime64("2024-12-30").astype(int)))))
    m = int(np.searchsorted(dn, int(np.datetime64("2026-11-25").astype(int))))
    O, C, D, O5, C5 = M.hourly(ARG[4])
    rows, keep = [], {}
    for n in (10, 5):
        t = T[10] if n == 10 else picks("U", 5, 1.0)[3].query("d >= @T[10].d.min()")
        t = t[np.isfinite(t.成績) & (W.M[t.e] < 215)]
        NN = {c: noon(ARG[4], str(K.CODE[c])) for c in t.c.unique()}
        d, e, c, y = (t[k].to_numpy() for k in ("d", "e", "c", "円"))
        half = np.array([NN[a].get(int(dn[b]), np.nan) for a, b in zip(c, d)])
        half[np.abs(half / C[d, c] - 1) > .3] = np.nan
        for g, nm in ((np.ones(len(t), bool), "ぜんぶ"), (t.小さい.to_numpy(), "2001位より下"), (~t.小さい.to_numpy(), "2000位まで")):
            base = np.isfinite(O5[e, c]) & np.isfinite(C5[d, c]) & np.isfinite(O[e, c]) & np.isfinite(C[d, c]) & g
            h2 = np.isfinite(half) & np.isfinite(O[e, c]) & np.isfinite(C[d, c]) & g
            av = lambda s, b, k: 100 * (((s[e, c] + D[e, c]) / b - 1)[k] * y[k]).sum() / y[k].sum()      # noqa: E731, B023
            o1, o2 = av(O, C[d, c], base), av(O5, C5[d, c], base)
            q1, q2 = av(O, C[d, c], h2), av(O, half, h2)
            rows.append(dict(銘柄=n, 範囲=nm, 値段のそろった割合=100 * base.sum() / g.sum(), 公式の値段=o1, 数分ずれ=o2, 残る割合=100 * o2 / o1, 引けで買う=q1, 十二時半で買う=q2, 十二時半の残る割合=100 * q2 / q1))
            keep[n, nm] = rows[-1]
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "fill.csv"), index=False)
    print(X.round(3).to_string(index=False))
    t, out = T[30].query("d >= @m"), []
    px = {}
    for dd in ARG[5:]:
        for f in os.listdir(dd):
            if f.endswith(".json"):
                r = (json.load(open(os.path.join(dd, f)))["chart"]["result"] or [{}])[0]
                if "timestamp" in r:
                    s, o = np.array(r["timestamp"]) + 32400, np.array([np.nan if v is None else v for v in r["indicators"]["quote"][0]["open"]], float)
                    for x in np.unique(s // 86400):
                        k = np.flatnonzero((s // 86400 == x) & (o > 0) & (s % 86400 < 11 * 3600))
                        if len(k) and s[k[0]] % 86400 == 9 * 3600:       # 9時ちょうどの足がある日だけ
                            px[f[:-5], int(x)] = o[k[0]]
    for d, e, c, y in zip(t.d, t.e, t.c, t.円):
        v = px.get((str(K.CODE[c]), int(dn[e])))
        if v and np.isfinite(O[e, c]) and abs(v / O[e, c] - 1) < .15:
            out.append((y, (O[e, c] + D[e, c]) / C[d, c] - 1, (v + D[e, c]) / C[d, c] - 1))
    o = np.array(out)
    a, b = 100 * (o[:, 1] * o[:, 0]).sum() / o[:, 0].sum(), 100 * (o[:, 2] * o[:, 0]).sum() / o[:, 0].sum()
    same = 100 * (np.abs(o[:, 1] - o[:, 2]) < 1e-9).mean()
    Z = [("5. 数分ずれでも0.146%以上", keep[10, "ぜんぶ"]["数分ずれ"] >= .146, f"{keep[10, 'ぜんぶ']['数分ずれ']:.3f}%（残る割合{keep[10, 'ぜんぶ']['残る割合']:.0f}%）"),
         ("6. 12時30分に買っても0.231%以上", keep[10, "ぜんぶ"]["十二時半で買う"] >= .231, f"{keep[10, 'ぜんぶ']['十二時半で買う']:.3f}%（残る割合{keep[10, 'ぜんぶ']['十二時半の残る割合']:.0f}%）"),
         ("7. 1分足の始値で80%以上が残る（上位30）", b >= .8 * a, f"{100 * b / a:.0f}%（{len(o)}の銘柄×日、ぴったり同じ{same:.0f}%）")]
    pd.DataFrame(Z, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "fill_lines.csv"), index=False)
    for v in Z:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(run=run, fill=fill, list=listing)[CMD]()
