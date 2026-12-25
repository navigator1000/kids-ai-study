#!/usr/bin/env python3
"""昼の株（12時30分に買い、引けで売る）の点数 H に、直前60日の「午後の癖」を足す（第191部、2026-12-25）。計画書 research/noon_habit.md。

使い方（<置き場> は pq_lab.py と同じ）
  python3 -I -W ignore project/tools/qf_lab.py run <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <1時間足（ほかの銘柄）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import qd_lab as G                                                       # noqa: E402
D, P, M, K, Q, F, R, S, stab, tval = G.D, G.P, G.M, G.K, G.Q, G.F, G.R, G.S, G.stab, G.tval
OUT, SINCE, LONG = os.path.join(HERE, "..", "research", "noon_habit"), np.datetime64("2025-05-01"), 60


def habit(H):
    """銘柄ごとの、その日までの直前60営業日の「12時30分→引け」の平均÷ばらつき"""
    a = np.load(ARG[0])
    O, C = (np.where((a[k] > 0) & (K.V > 0), a[k], np.nan) for k in "OC")
    v = C / np.where(np.abs(H / O - 1) <= .3, H, np.nan) - 1
    b = int(np.searchsorted(M.DAY, np.datetime64("2024-12-27")))
    r = pd.DataFrame(np.clip(v[b:], -.1, .1)).rolling(LONG, min_periods=int(.7 * LONG))
    out = np.full(v.shape, np.nan)
    out[b:] = r.mean().to_numpy() / np.maximum(r.std().to_numpy(), .002)
    return out


def even(v):
    """順位の数字にそろえる（ない銘柄は真ん中）"""
    return P.pos(np.where(np.isfinite(v), v, np.nanmedian(v)))


def score(h, u, s):
    return even(h) + even(u) if M.DAY[s] >= SINCE else h


def look(name, H, U, use, lo, n):
    """日ごとの、癖だけの相関と、上位 n 銘柄の午後の平均（H だけ・H＋癖・範囲ぜんぶ）"""
    o = {}
    for s, j, k, h, gap, am, pm in G.days(H, use, lo):
        ok, u = np.isfinite(pm) & np.isfinite(gap), U[s - 1, j]
        if ok.sum() < 60:
            continue
        a, b = (G.pick(v[ok], n) for v in (h, score(h, u, s)))
        o[s] = (np.corrcoef(even(u[ok]), P.pos(pm[ok]))[0, 1], np.corrcoef(P.pos(h[ok]), P.pos(pm[ok]))[0, 1], pm[ok][a].mean(), pm[ok][b].mean(), pm[ok].mean(), len(set(a) & set(b)) / n)
    v = np.array(list(o.values()))
    d = v[:, 3] - v[:, 2]
    row = dict(範囲=name, 銘柄=n, 日=len(v), 癖の相関=v[:, 0].mean(), 癖のt=tval(v[:, 0]), H相関=v[:, 1].mean(), Hのt=tval(v[:, 1]), Hの午後=100 * v[:, 2].mean(), 足した午後=100 * v[:, 3].mean(), 範囲の午後=100 * v[:, 4].mean(), 差=100 * d.mean(), 差のt=tval(d), 足した方の範囲との差のt=tval(v[:, 3] - v[:, 4]), 同じ銘柄=v[:, 5].mean())
    return row, dict(zip(o, d))


def leg(H, U, n):
    """昼の株1口の、日ごとの円と1ティックの円（qd_lab.leg と同じ数え方で、点数だけ替える）"""
    r, c, T = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), D.T
    for s, j, k, h, gap, am, pm in G.days(H, T["g"] == 0, G.FIRST):
        o = G.pick(score(h, U[s - 1, j], s), n)
        y = np.minimum(np.floor(R.PUT / n / T["yen"][k[o]]), 99) * T["px"][k[o]] * (1 + np.nan_to_num(am[o]))
        late = T["x"][k[o]] - ((1 + np.nan_to_num(am[o])) * (1 + np.nan_to_num(pm[o])) - 1)
        g = np.where(np.isfinite(pm[o]), pm[o] + np.where(T["dn"][k[o]], late, 0), 0)
        r[s], c[s] = (y * g).sum(), (y * T["tick"][k[o]] * np.isfinite(pm[o])).sum()
    return Q.month(r), Q.month(c)


def run():
    os.makedirs(OUT, exist_ok=True)
    D.load(range(2019, 2027))
    (H1, _), (H2, new) = G.bars(ARG[4]), G.bars(ARG[5])
    U1, U2, T = habit(H1), habit(H2), D.T
    y26, rows = np.datetime64("2026-01-01"), []
    other = (T["g"] > 0) & (T["g"] < 9) & new[T["j"]]
    a, da = look("甲：501〜2000位、2026年", H1, U1, T["g"] == 0, y26, 10)
    b, db = look("乙：まだ見ていない銘柄、2025年5月から", H2, U2, other, SINCE, 30)
    rows += [a, b, look("甲（5銘柄）", H1, U1, T["g"] == 0, y26, 5)[0], look("甲（30銘柄）", H1, U1, T["g"] == 0, y26, 30)[0], look("乙（10銘柄）", H2, U2, other, SINCE, 10)[0]]
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "parts.csv"), index=False)
    both = np.array([np.mean([d[s] for d in (da, db) if s in d]) for s in sorted(set(da) | set(db))])
    B, dr, tile, out, ok3, ok4 = np.load(ARG[1]), F.draws(), (lambda v: np.tile(v, (S.HOLD, 1))), [], [], []
    late, on = np.arange(216) >= 192, slice(196, 215)                    # 2025年1月から／2025年5月〜2026年11月
    for n, need in ((10, (3.42, 5.01, 4.87, 2.44)), (5, (3.43, 4.58, 4.88, 2.53))):
        n0, nt = D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R.PUT)["L 半分ずつ"]
        x0, c0, x1, c1 = G.swap(H1, n)
        r, c = leg(H1, U1, n)
        x2, c2 = np.where(late, r, x0), np.where(late, c, c0)
        assert np.allclose(x1[:196], x2[:196])                           # 2025年4月までは同じ
        b_, g = (4 - S.NIGHT[n] - G.DAY) / 3, {}
        for nm, v, k_ in (("H だけ", x1, c1), ("H＋午後の癖", x2, c2)):
            for cs, low in (("ふつう", 0), ("約定が不利", 1)):
                q = Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(n0 - low * nt), .597 if low else .748), (tile(G.DAY * (v - low * k_)), .75), (tile(S.yields(b_, 4. if low else 2.)), .75)], dr)
                g[nm, cs] = q
                out.append(dict(形={5: "形 N5", 10: "形 N"}[n], 点数=nm, 場合=cs, 昼だけの安定度_替えた後=stab(v[on]), 昼だけの1年の円_替えた後=12 * G.DAY * v[on].mean(), 昼の1ティックの1年の円=12 * G.DAY * k_[on].mean(), **q))
        z = [round(float(g["H＋午後の癖", "ふつう"][k]), 2) for k in ("割り引き十二月", "一位の窓", "二〇一九年から")] + [round(float(g["H＋午後の癖", "約定が不利"]["割り引き十二月"]), 2)]
        ok3.append((all(p >= q for p, q in zip(z, need)), z))
        ok4.append((x2[on].mean() > x1[on].mean() and stab(x2[on]) > stab(x1[on]), f"{n}銘柄：1年{12 * G.DAY * x1[on].mean():,.0f}→{12 * G.DAY * x2[on].mean():,.0f}円、安定度{stab(x1[on]):.2f}→{stab(x2[on]):.2f}"))
    X = pd.DataFrame(out)
    X.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(X.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    L = [("1. 癖だけの相関の t が、甲でも乙でも3以上", a["癖のt"] >= 3 and b["癖のt"] >= 3, f"甲{a['癖のt']:.1f}・乙{b['癖のt']:.1f}"),
         ("2. 上位の午後が H だけより高い（甲10・乙30の差がどちらもプラス、つないだ t 1.65以上）", a["差"] > 0 and b["差"] > 0 and tval(both) >= 1.65, f"甲{a['差']:.3f}%（t {a['差のt']:.1f}）・乙{b['差']:.3f}%（t {b['差のt']:.1f}）・つないだ t {tval(both):.2f}（{len(both)}日）"),
         ("3. 全体が下がらない", all(v[0] for v in ok3), "・".join(str(v[1]) for v in ok3)),
         ("4. 昼の株だけの円と安定度が、10銘柄でも5銘柄でも上がる", all(v[0] for v in ok4), "／".join(v[1] for v in ok4))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in L:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
