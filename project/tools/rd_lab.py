#!/usr/bin/env python3
"""市場の追い風が消えて、選ぶ力はいまの強さのまま、という1年（第215部、2026-12-25）。計画書 research/no_tailwind.md。

使い方
  python3 -I -W ignore project/tools/rd_lab.py run <qw_lab.py と同じ7つ> <qj_lab.py prep の npz>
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
OUT = os.path.join(HERE, "..", "research", "no_tailwind")
sys.argv = ["x", "none", *ARG[:7]]
import qz_lab as Z                                                       # noqa: E402
M, W, R, E, S, L, V = Z.M, Z.W, Z.R, Z.E, Z.S, Z.L, Z.V
Q, LATE, NOW = Z.Q, slice(120, 215), slice(192, 215)
JA = dict(n5="夜の株（毎日選ぶ、5銘柄）", n10="夜の株（毎日選ぶ、10銘柄）", m1="夜の株（月1回版）", z="夜の株（かんたん版）", h="8日持つ学ぶ株", r="夜の不動産投信", y="高配当株")
SIZE = dict(n5=1.5, n10=1.75, m1=1.5, z=1.5, h=2., r=1., y=1.)


def night(k, A):
    """選んだ銘柄を持った円と、同じ円を範囲ぜんぶに置いた時の円（月ごと）"""
    a, u, put = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), SIZE[k] * R.PUT
    n, mean = 10 if k == "n10" else 5, {}
    for d, e, p in A:
        if len(p):
            y = R.LAST[d, p] * np.minimum(np.floor(put / n / W.YEN[d - 1, p]), 99)
            g = np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[Z.X.LN])]).mean()
            a[e], u[e] = (np.nan_to_num(W.N[e, p]) * y).sum(), g * y.sum()
    return Q.month(a), Q.month(u)


def reit():
    a, u = np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    for e, d in V.nights()[1].items():
        k = np.flatnonzero(d["u"] > 0)
        if len(k) > 1:
            g = np.nan_to_num(d["g"])
            a[e], u[e] = g[k[0]] * d["y"][k[0]], g.mean() * d["y"][k[0]]
    return Q.month(a), Q.month(u)


def dividend():
    """高配当株（ok_lab.leg の 3か月前 → 権利日と同じ決まり）と、同じ円を1〜2000位の全部に置いた時"""
    A = S.A
    J, D, n, one = A.J, len(A.W.DAY), 3, R.PUT / 9
    a, u = np.zeros(D), np.zeros(D)
    for m in range(48, 219):
        if m - 3 not in J.EV or m - 12 not in J.MEM:
            continue
        P, b = J.cand(m, 3, one, (0, 2000))
        e = min(J.EV[m], D - 1) if m in J.EV else D - 1
        if len(P) < n or e <= b:
            continue
        j = P[np.argsort(-J.score(m, 3, P, {}, "y"), kind="stable")[:n]]
        d = np.arange(b + 1, e + 1)
        y = np.floor(one / J.T.Y[b, j]).clip(1, 99) * J.T.Y[b, j]
        a[d] += np.nan_to_num(np.diff(np.vstack([np.ones(n), J.TR[d][:, j] / J.TR[b, j]]), axis=0)) @ y
        U = J.order(b)[:2000]
        u[d] += np.diff(np.r_[1, np.nan_to_num(J.TR[d][:, U] / J.TR[b, U], nan=1.0).mean(1)]) * y.sum()
    return Q.month(a), Q.month(u)


def parts(B):
    """柱ごとの（もうけ全部、追い風、費用）の月の円。形で使う大きさのまま（高配当株と不動産投信は1口）"""
    o = {k: night(k, A) for k, A in Z.lists().items() if k in ("m1", "z")}
    P = E.D.CC_.P if hasattr(E.D.CC_, "P") else __import__("pb_lab")
    for k, n in (("n5", 5), ("n10", 10)):
        A = [(d, e, p) for d, e, p, *_ in P.play("main", n)[0]["L 半分ずつ"][2]]
        o[k] = night(k, A)
    o["r"], o["y"] = reit(), dividend()
    T = E.Z.table(range(2014, 2027))                                    # 形 T の柱（qz_lab.shelf）と同じ期間から数え始める
    a, c = E.Z.leg(T, 2 * R.PUT)
    book = []
    E.Z.leg(T, 2 * R.PUT, book=book)
    share = sum(b[3] for b in book) / (2 * R.PUT / E.Z.HOLD8 * len(T))
    o["h"] = Q.month(a), Q.month(E.Z.leg(T, 2 * R.PUT, avg=True)[0]) * share
    print("学ぶ株：枠のうち、本当に買えたお金の割合", round(share, 3))
    out = {}
    for k, (x, u) in o.items():
        fee = B["r"][4] if k == "r" else Q.month(c) if k == "h" else (S.yields(1., 0.) - S.yields(1., 2.)) if k == "y" else 0 * x
        out[k] = x, u, np.ravel(fee)
    return out


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, B = np.load(ARG[1]), Z.F.draws(), Z.shelf()
    c5, i = dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24
    O = parts(B)
    B["y"] = (np.ravel(S.yields(1., 2.)), None, .75)
    rows, MU = [], {}
    for k, (x, u, c) in O.items():
        net = B[k][0]
        gap = np.abs(x - c - net)[LATE].max()
        s, cut = x - u, B[k][2]
        new = min(cut * s[LATE].mean(), s[NOW].mean()) - c[LATE].mean()
        MU[k] = new
        f = 12 / SIZE[k]
        rows.append(dict(柱=JA[k], もうけ=f * net[LATE].mean(), 追い風=f * u[LATE].mean(), 選ぶ力=f * s[LATE].mean(), 費用=f * c[LATE].mean(), 直近の追い風=f * u[NOW].mean(), 直近の選ぶ力=f * s[NOW].mean(), これから=f * min(cut * net[LATE].mean(), net[NOW].mean()), 追い風なし=f * new, 数え方のずれの最大=gap))
    T = pd.DataFrame(rows)
    T.round(0).to_csv(os.path.join(OUT, "legs.csv"), index=False)
    print(T.round(0).to_string(index=False))
    # 形ごと
    w5 = 2.5 / 3
    FORM = {"ページの1位（国内だけの形）": (dict(b=1, e=1, s=1, g=1, t=1), (), 0), "第150部の形（月1回の売買だけ）": (dict(b=1, e=1, s=.75, g=.75, t=.75), (), 1),
            "形 D5": (Z.same(w5), ("n5",), w5), "形 D": (Z.same(.75), ("n10",), .75), "形 D5R": (Z.same(.5), ("n5", "r"), .5), **Z.FORM}
    zero, tile = (lambda v: v - v.mean(1, keepdims=True)), (lambda v: np.tile(v[LATE], (120, 1)))       # noqa: E731

    def year(v, ri, mi):
        a = v[ri[:, None], mi].sum(1)
        return np.median(a), np.quantile(a, .05), 100 * (a < 0).mean()

    def total(q, ks, y, how, shift=E.shift, base=None):
        v = 0
        for k, c in q.items():
            if c:
                x = c * H[k][i][:, 108:]
                v = v + (shift(x, float(c5[k]), True) if k == "e" else zero(x))
        for k in (*ks, *(("y",) if y else ())):
            k, c = {"m": "m1"}.get(k, k), y if k == "y" else 1
            x = c * tile(B[k][0])
            v = v + (zero(x) + c * MU[k] if how == "追い風なし" and k in MU else shift(x, B[k][2], True))
        return v
    out = []
    for nm, (q, ks, y) in FORM.items():
        r = dict(形=nm)
        for how in ("疑った", "追い風なし"):
            r[f"{how}1年"], r[f"{how}：悪い5%"], r[f"{how}：マイナス"] = year(total(q, ks, y, how), *dr)
        out.append(r)
    # 形 V3（くじは第195・208部と同じ）
    sys.argv = ["x", "none", *ARG[:5], ARG[7]]
    import qj_lab as J                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        G = J.legs()[0]
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    r = dict(形="形 V3（Vantage を続ける）")
    for how in ("疑った", "追い風なし"):
        v = 0
        for k, c in J.FORM["V3（Vantage＋国内FX＋証券）"].items():
            x, m = G[k][0], G[k][0].mean(1, keepdims=True)
            if k in "acb":
                z = zero(x)
            elif how == "追い風なし" and k in "ny":
                z = zero(x) + (MU["n5"] / SIZE["n5"] if k == "n" else MU["y"])
            else:
                z = zero(x) + np.minimum(G[k][2] * m, x[:, -23:].mean(1, keepdims=True))
            v = v + c * z
        r[f"{how}1年"], r[f"{how}：悪い5%"], r[f"{how}：マイナス"] = year(v, ri, mi)
    out.append(r)
    F = pd.DataFrame(out)
    a, b = F["追い風なし1年"], F["追い風なし：マイナス"]
    F["判定"] = np.where((a >= 1e5) & (b <= 10), "○", np.where((a >= 5e4) & (b <= 20), "△", "×"))
    F.round(2).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print("\n" + F.sort_values("追い風なし1年", ascending=False).round(1).to_string(index=False))


if __name__ == "__main__":
    globals()[CMD]()
