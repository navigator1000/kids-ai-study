#!/usr/bin/env python3
"""週に1回だけで回せる形 W：点数 L の夜の株を週末だけ持つ（第174部、2026-12-25）。計画書 research/weekend_learn.md。

使い方
  python3 -I -W ignore project/tools/pp_lab.py run <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場> <1時間足の場所>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pj_lab as E                                                       # noqa: E402
P, M, F, R, W, K, Q, A, HOLD, stab, s3 = E.P, E.M, E.F, E.R, E.W, E.K, E.Q, E.A, E.HOLD, E.stab, E.s3
OUT = os.path.join(HERE, "..", "research", "weekend_learn")
SIZES = (1.75, 2.0, 2.5, 3.0)
OLD100 = (.408, .052)                                                    # W100 の2014〜18年：1晩の平均（費用の前、%）と費用


def week():
    """売る日が、買う日から3日以上あとの晩"""
    m = np.zeros(len(M.DAY), bool)
    for i in range(len(M.DAY) - 1):
        s = M.NEXT[i]
        if s < len(M.DAY) and (M.DAY[s] - M.DAY[i]).astype(int) >= 3:
            m[s] = True
    return m


def only(r, w):
    return np.where(w, r, 0)


def noon(d, code):
    f = os.path.join(d, code + ".npz")
    if not os.path.exists(f):
        return {}
    h = np.load(f)
    s = h["t"] % 86400
    k = (h["o"] > 0) & (s >= 12 * 3600) & (s < 15.4 * 3600)
    dd, a = np.unique(h["t"][k] // 86400, return_index=True)
    return dict(zip(dd.tolist(), h["o"][k][a].tolist()))


def left(bk, w):
    """週末の晩だけで、12時30分に買った時に残る割合（公式の終値で買った時と比べる）"""
    dn, N, C = M.DAY.astype(int), {}, np.load(ARG[0])["C"]
    a = int(np.searchsorted(M.DAY, np.datetime64("2024-12-30")))
    o = []
    for d, e, c, _, y, g in bk:
        if d < a or not w[e] or W.M[e] >= 215:
            continue
        for x, m, v in zip(c, y, g):
            if x not in N:
                N[x] = noon(ARG[4], str(K.CODE[x]))
            h = N[x].get(int(dn[d]), np.nan)
            if np.isfinite(v) and np.isfinite(h) and abs(h / C[d, x] - 1) < .3:
                o.append((m, v, (1 + v) * C[d, x] / h - 1))
    o = np.array(o)
    q, z = (100 * (o[:, k] * o[:, 0]).sum() / o[:, 0].sum() for k in (1, 2))
    return q, z, len(o)


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, w = np.load(ARG[1]), F.draws(), week()
    late = (W.M >= 120) & (W.M < 215)
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    Y = {}

    def tot(v, c, b, tm=2.0):
        if (b, tm) not in Y:
            Y[b, tm] = tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=tm)[0]))
        return Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (Y[b, tm], .75)], dr)

    rows, V, alone = [], [], []
    i, s, j, _ = P.load("main")
    _, st = np.unique(i, return_index=True)
    en, base = np.r_[st[1:], len(i)], R.PUT
    for n in (10, 5):
        G = {}
        for a in SIZES:
            R.PUT = a * base
            o, _ = P.play("main", n)
            R.PUT = base
            r, t, bk = o["L 半分ずつ"]
            G[a] = (Q.month(only(r, w)), Q.month(only(t, w)), bk, only(r, w))
            m, k = G[a][:2]
            b, mu, fee = (4 - a) / 3, m[120:215].mean(), k[120:215].mean()
            for nm, (v, c, tm) in dict(ふつう=(m, .748, 2.0), 約定が不利=(m - k, .597, 4.0), 夜が効かない=(m - mu - fee, 1.0, 2.0), 夜のもうけが半分=(m - .5 * mu, 1.0, 2.0)).items():
                rows.append(dict(銘柄=n, 夜の口=a, 場合=nm, **tot(v, c, b, tm)))
        x = pd.DataFrame(rows).set_index(["銘柄", "夜の口", "場合"])
        ok = [a for a in SIZES if x.loc[(n, a, "夜が効かない")]["割り引き一年"] > 0 and x.loc[(n, a, "夜が効かない")]["マイナスの見込み"] <= 20]
        a = max(ok) if ok else SIZES[0]
        q, u, d, h = (x.loc[(n, a, k)] for k in ("ふつう", "約定が不利", "夜が効かない", "夜のもうけが半分"))
        m, k, bk, day = G[a]
        rng, fk = np.random.default_rng(174 + n), []
        for _ in range(300):
            r = np.zeros(len(M.DAY))
            for p, z in zip(st, en):
                e = s[p]
                if w[e]:
                    c = rng.integers(p, z, n)
                    r[e] = np.nan_to_num(W.N[e, j[c]]).mean()
            fk.append(stab(Q.month(r)[120:215]))
        me, f95 = stab(m[120:215]), np.quantile(fk, .95)
        q1, z1, cnt = left(bk, w)
        half = (stab(m[144:180]), stab(m[180:215]))
        on = late & w
        alone.append(dict(形=f"W{n}", 夜の口=a, 夜のお金=a * base, 一銘柄=a * base / n, 残り=(4 - a) / 3 * base, 夜の株だけ=me, 一ティック不利=stab((m - k)[120:215]), 二一から二三年=half[0], 二四から二六年=half[1], 窓=stab(m[173:215]), 晩=int(on.sum()),
                          年の万円=12 * m[120:215].mean() / 1e4, 悪い月=m[120:215].min(), 悪い晩=day[late].min(), くじの95=f95, 割り引いた一年=q["割り引き一年"], 悪い5=q["悪い5パーセント"], マイナス=q["マイナスの見込み"], 効かない時の一年=d["割り引き一年"], 効かない時のマイナス=d["マイナスの見込み"], 十二月=m[215]))
        for v in [("1. 2.10以上・窓3.06以上・2019年から3.18以上", q["割り引き十二月"] >= 2.10 and round(q["一位の窓"], 2) >= 3.06 and round(q["二〇一九年から"], 2) >= 3.18, s3(q)),
                  ("2. 約定が不利でも1.887以上", u["割り引き十二月"] >= 1.887, s3(u)), ("3. 夜の株のもうけが半分でも1.787以上", h["割り引き十二月"] >= 1.787, s3(h)),
                  ("4. 夜の株だけ1.5以上・前後半とも0.8以上・くじの95%点より上", me >= 1.5 and min(half) >= .8 and me > f95, f"{me:.2f}（{half[0]:.2f}・{half[1]:.2f}）、くじ{f95:.2f}"),
                  ("5. 12時30分に買っても80%以上が残る", z1 >= .8 * q1, f"{q1:.3f}% → {z1:.3f}%（{100 * z1 / q1:.0f}%、{cnt}の銘柄×晩）")]:
            V.append(dict(形=f"W{n}", 夜の口=a, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
    # W100：100株ずつ3銘柄
    T = E.sheet("main")
    r, c, m1, f1, _ = E.play(T, 3, 1125, 50e3)
    r, c = only(r, w), only(c, w)
    on = late & w & np.isfinite(m1)
    cut = lambda z: float(np.clip((OLD100[0] - z * OLD100[1]) / (100 * (m1[on] - z * f1[on]).mean()), 0, .75)) if (m1[on] - z * f1[on]).mean() > 0 else 0.0      # noqa: E731
    x1, x2 = Q.month(r - c), Q.month(r - 2 * c)
    q1, q2 = tot(x1, cut(1), 2 / 3), tot(x2, cut(2), 2 / 3)
    alone.append(dict(形="W100", 夜の口=2.0, 夜のお金=2 * base, 残り=2 / 3 * base, 夜の株だけ=stab(x1[120:215]), 一ティック不利=stab(x2[120:215]), 二一から二三年=stab(x1[144:180]), 二四から二六年=stab(x1[180:215]), 窓=stab(x1[173:215]), 晩=int(on.sum()), 年の万円=12 * x1[120:215].mean() / 1e4,
                      悪い月=x1[120:215].min(), 悪い晩=(r - c)[late].min(), 割り引いた一年=q1["割り引き一年"], 悪い5=q1["悪い5パーセント"], マイナス=q1["マイナスの見込み"], 十二月=x1[215]))
    V.append(dict(形="W100", 夜の口=2.0, 線="6. 2.14以上・窓3.14以上・2019年から3.21以上、費用2倍でも1.887以上", 通ったか=bool(q1["割り引き十二月"] >= 2.14 and round(q1["一位の窓"], 2) >= 3.14 and round(q1["二〇一九年から"], 2) >= 3.21 and q2["割り引き十二月"] >= 1.887), 数字=f"{s3(q1)}、費用2倍 {s3(q2)}"))
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "sizes.csv"), index=False)
    print(X.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    B = pd.DataFrame(alone)
    B.round(3).to_csv(os.path.join(OUT, "alone.csv"), index=False)
    print(B.round(3).T.to_string(header=False))
    V = pd.DataFrame(V)
    V.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V.itertuples():
        print(v.形, v.夜の口, "口", "○" if v.通ったか else "×", v.線, "：", v.数字)


if __name__ == "__main__":
    dict(run=run)[CMD]()
