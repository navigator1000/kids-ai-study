#!/usr/bin/env python3
"""Vantage を続ける形 V3 の高配当株を、昼の株に替える（形 V5、第217部、2026-12-25）。計画書 research/vantage_noon.md。
夜の株を「夕方版」の10銘柄に替えた形（V3・V5 の夕方版、第221部）。計画書 research/vantage_evening.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/rf_lab.py run     <8つ>     第217部
  python3 -I -W ignore project/tools/rf_lab.py evening <8つ>     第221部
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
OUT = os.path.join(HERE, "..", "research", "vantage_noon")
sys.argv = ["x", "none", *ARG]
import rd_lab as N                                                       # noqa: E402
Z, M, R, E, S, Q = N.Z, N.M, N.R, N.E, N.S, N.Q
SHARE = 40 / 16.875 - 1.5                                                # 証券40万円から夜の株1.5口を引いた残り（口）
FORM = {"形 V3（いまの形）": dict(a=1, c=1, b=1, e=1, n=1.5, y=SHARE), "形 V5（高配当株 → 昼の株）": dict(a=1, c=1, b=1, e=1, n=1.5, d=1)}
NEXT = {"形 V3（いまの形）": FORM["形 V3（いまの形）"], "形 V3 夕方版": dict(a=1, c=1, b=1, e=1, m=1.5, y=SHARE), "形 V5 夕方版": dict(a=1, c=1, b=1, e=1, m=1.5, d=1)}
JA = dict(a="オススメの形", c="S&P500 の押し目買い", b="ドル円", e="ユーロドル", n="夜の株", m="夜の株（夕方版）", y="高配当株", d="昼の株")


def noon():
    """昼の株 SHARE 口の、月の円と1ティックの円。2025年からは12時30分に買った値段、その前は寄りで買った値段（第186部と同じ控えめな数え方）"""
    put, old = SHARE * R.PUT, R.PUT
    x0, c0 = (Q.month(v) for v in E.D.play(0, 5, put)[:2])
    R.PUT = put
    r, c, _ = E.G.leg(E.G.bars(ARG[4])[0], 5, "H")
    R.PUT = old
    late = np.arange(216) >= 192
    return np.where(late, Q.month(r), x0), np.where(late, Q.month(c), c0)


def evening():
    global FORM, OUT
    FORM, OUT = NEXT, os.path.join(HERE, "..", "research", "vantage_evening")
    run()


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    sys.argv = ["x", "none", *ARG[:5], ARG[7]]
    import qj_lab as J                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        L, BAD = J.legs()
        P = E.D.CC_.P if hasattr(E.D.CC_, "P") else __import__("pb_lab")
        A = [(d, e, p) for d, e, p, *_ in P.play("main", 5)[0]["L 半分ずつ"][2]]
    row, red, stab = (lambda v: np.tile(v, (144, 1))), J.red, J.stab     # noqa: E731
    x, c = noon()
    L["d"] = row(x[120:215]), x[215], .75, -c[120:215].mean()
    BAD["d"] = row((x - c)[120:215]), (x - c)[215], .75
    (nx, nu), (yx, yu) = N.night("n5", A), N.dividend()
    if any("m" in w for w in FORM.values()):
        sys.argv = ["x", "none", *ARG]
        import sd_lab as V                                               # 夕方版の一覧（第219部）
        B = V.lists(next(iter(V.L.KEY)), V.L.ranks("main"), 10)[1]
        u, c = (v / 1.5 for v in V.L.yen(B, 10, 1.5 * R.PUT))
        L["m"], BAD["m"] = (row(u[120:215]), u[215], .748, -c[120:215].mean()), (row((u - c)[120:215]), (u - c)[215], .597)
        N.SIZE["n10"] = 1.5
        mx, mu = N.night("n10", B)
    yc, late, now = np.ravel(S.yields(1., 0.) - S.yields(1., 2.)), slice(120, 215), slice(192, 215)
    skill = lambda v, u, c, cut: min(cut * (v - u)[late].mean(), (v - u)[now].mean()) - c[late].mean()      # noqa: E731
    MU = dict(n=skill(nx, nu, 0 * nx, .748) / 1.5, y=skill(yx, yu, yc, .75))
    if "m" in L:
        MU["m"] = skill(mx, mu, 0 * mx, .748) / 1.5
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    mean = lambda k: L[k][0].mean(1, keepdims=True)                      # noqa: E731
    cutd = lambda k: red(L[k][0], L[k][2] * mean(k))                     # noqa: E731
    soon = lambda k: red(L[k][0], np.minimum(L[k][2] * mean(k), L[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731

    def strict(w, T):
        v = sum(q * red(T[k][0], T[k][2] * T[k][0].mean(1, keepdims=True)) for k, q in w.items())
        d = sum(q * np.broadcast_to(T[k][1], (144,)) for k, q in w.items())
        return float(np.median([stab(np.r_[a, b]) for a, b in zip(v, d)]))

    def crash(w):
        """夜の株は毎年2銘柄、昼の株は毎年1銘柄が、1日で半分になる"""
        T, rg = dict(L), np.random.default_rng(212)
        for k, times, one in (("n", 2, R.PUT / 5), ("m", 2, R.PUT / 10), ("d", 1, SHARE * R.PUT / 5)):
            if k in w:
                v = L[k][0].copy()
                for h in range(144):
                    for Y in range(8):
                        for z in rg.integers(0, 11 if Y == 7 else 12, times):
                            v[h, 12 * Y + z] -= .5 * one
                T[k] = (v, *L[k][1:])
        return strict(w, T)

    def year(v):
        a = v[ri[:, None], mi].sum(1)
        return np.median(a), np.quantile(a, .05), 100 * (a < 0).mean()
    rows = []
    for nm, w in FORM.items():
        t = sum(q * L[k][0] for k, q in w.items())
        h, o2 = "n" if "n" in w else "m", "y" if "y" in w else "d"         # 夜の株と、もう1つの日本株
        dead = {ks: year(sum(q * (red(L[k][0], L[k][3]) if k in ks else cutd(k)) for k, q in w.items())) for ks in (h, o2, h + o2, "a", "b", "e", "a" + h, "be")}
        flat = year(sum(q * (red(L[k][0], 0 * mean(k)) if k in "acb" else red(L[k][0], 0 * mean(k) + MU[k]) if k in MU else soon(k)) for k, q in w.items()))
        doubt = year(sum(q * (red(L[k][0], 0 * mean(k)) if k in "acb" else soon(k)) for k, q in w.items()))
        o, s = year(sum(q * cutd(k) for k, q in w.items())), year(sum(q * soon(k) for k, q in w.items()))
        r = dict(形=nm, 厳しい=strict(w, L), 窓=np.median([stab(v[53:]) for v in t]), 二〇一九年から=np.median([stab(v) for v in t]), 約定が不利=strict(w, {**L, **BAD}), 事故=crash(w),
                 月末の落ち込み=np.median((np.maximum.accumulate(np.maximum(np.cumsum(t, 1), 0), 1) - np.cumsum(t, 1)).max(1)))
        for tag, v in (("割り引き", o), ("これから", s), ("疑った", doubt), ("追い風なし", flat), *((("＋".join(JA[k] for k in ks) + "が止まる"), v) for ks, v in dead.items())):
            r[tag + "：1年"], r[tag + "：悪い5%"], r[tag + "：マイナス"] = v
        r["日本株が両方止まる：1年"] = dead[h + o2][0]
        r["夜の株が止まる：1年"], r["夜の株が止まる：マイナス"] = dead[h][0], dead[h][2]
        rows.append(r)
    T = pd.DataFrame(rows).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.T.round(2).to_string())
    print("昼の株の柱：2019年からの1年", round(12 * x[late].mean()), "直近23か月の1年", round(12 * x[now].mean()), "安定度", round(stab(x[late]), 2))
    done = []
    for nm in T.index[1:]:
        done += [(nm, *v) for v in judge(T.iloc[0], T.loc[nm])]
    pd.DataFrame(done, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in done:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


def judge(a, b):
    return [("1. 2.47・3.82・3.52以上", round(b.厳しい, 2) >= 2.47 and round(b.窓, 2) >= 3.82 and round(b.二〇一九年から, 2) >= 3.52, f"{a.厳しい:.2f}・{a.窓:.2f}・{a.二〇一九年から:.2f} → {b.厳しい:.2f}・{b.窓:.2f}・{b.二〇一九年から:.2f}"),
         ("2. 約定がいつも不利で1.82以上", round(b.約定が不利, 2) >= 1.82, f"{a.約定が不利:.2f} → {b.約定が不利:.2f}"),
         ("3. 夜の株が止まっても、真ん中プラス・マイナスの年20%以下", b["夜の株が止まる：1年"] > 0 and b["夜の株が止まる：マイナス"] <= 20, f"{b['夜の株が止まる：1年'] / 1e4:.1f}万円・{b['夜の株が止まる：マイナス']:.1f}%（V3 は{a['夜の株が止まる：1年'] / 1e4:.1f}万円・{a['夜の株が止まる：マイナス']:.1f}%）"),
         ("4. 夜と昼が両方止まっても、真ん中プラス", b["日本株が両方止まる：1年"] > 0, f"{b['日本株が両方止まる：1年'] / 1e4:.1f}万円"),
         ("5. 追い風なしの1年が10万円以上・マイナスの年10%以下", b["追い風なし：1年"] >= 1e5 and b["追い風なし：マイナス"] <= 10, f"{a['追い風なし：1年'] / 1e4:.1f}万円・{a['追い風なし：マイナス']:.1f}% → {b['追い風なし：1年'] / 1e4:.1f}万円・{b['追い風なし：マイナス']:.1f}%"),
         ("6. 大きな事故で、V3 の同じ試験から0.05を超えて下がらない", b.事故 >= a.事故 - .05, f"{a.事故:.2f} → {b.事故:.2f}")]


if __name__ == "__main__":
    globals()[CMD]()
