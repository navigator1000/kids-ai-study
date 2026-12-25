#!/usr/bin/env python3
"""夜の不動産投信の売り方を変える：安く寄った朝は、寄りで売らない（第213部、2026-12-25）。計画書 research/reit_exit.md。

使い方
  python3 -I -W ignore project/tools/ra_lab.py early <qw_lab.py と同じ7つ>    2018年までだけ（道具の確かめ）
  python3 -I -W ignore project/tools/ra_lab.py run   <qw_lab.py と同じ7つ>    2019年からも開ける
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "reit_exit")
sys.argv = ["x", "none", *ARG[:7]]
import qz_lab as Z                                                       # noqa: E402
V, M, I, F, R, S, E, Q, stab = Z.V, Z.M, Z.I, Z.F, Z.R, Z.S, Z.E, Z.Q, Z.V.stab
WAY = {"いまの売り方（いつも寄り）": (None, ""), "A 引けまで待つ": (.003, "引け"), "B 不成の1本だけ": (.002, "不成")}
EARLY, LATE = slice(19, 120), slice(120, 215)                            # 2010年8月〜18年、2019年1月〜2026年11月
tile = lambda v: np.tile(v, (S.HOLD, 1))                                 # noqa: E731


def raw():
    """当時の値段の、始値・高値・終値、分配落ちの日、分割の倍率"""
    C, T, at = V.reits(), len(M.DAY), {int(d.astype(int)): i for i, d in enumerate(M.DAY)}
    O, H, L, X, B = (np.full((T, len(C)), np.nan) for _ in range(5))
    X[:] = 0
    for q, c in enumerate(C):
        z = np.load(os.path.join(ARG[6], c + ".npz"))
        t, v = z["t"], z["v"]
        f = np.ones(len(t))
        for a, r in z["p"]:
            f[t < int(a)] *= r
        i = np.array([at.get(int(a), -1) for a in t])
        k = (i >= 0) & (v[4] > 0) & (v[0] > 0) & (v[3] > 0)
        O[i[k], q], H[i[k], q], L[i[k], q], B[i[k], q] = (v[0] * f)[k], (v[1] * f)[k], (v[3] * f)[k], f[k]
        for a, _ in z["d"]:
            if int(a) in at:
                X[at[int(a)], q] = 1
    return O, H, L, X > 0, B


def play(A, P0, n, cut, way):
    """n 銘柄の、日ごとの円（費用の前・自分の注文の費用・1ティック）と、寄りで売らなかった分の（日、寄り→売った値段）"""
    O, H, C, X, B = P0
    T = len(M.DAY)
    a, c, t, held, late = np.zeros(T), np.zeros(T), np.zeros(T), [], {}
    prev = {}
    for i in range(T - 1):                                               # 日付だけあって値段の無い日があるので、いちばん早い日（本当に買った日）を使う
        prev.setdefault(int(M.NEXT[i]), i)
    for e in sorted(A):
        d, i = A[e], prev[e]
        k = np.flatnonzero(d["u"] > 0)
        if len(k) < 2:
            continue
        for z in k[:max(n - late.get(i, 0), 0)]:
            p, g = d["P"][z], d["g"][z]
            if not np.isfinite(g):
                continue
            if cut is not None and not X[e, p] and B[e, p] == B[i, p]:
                buy = C[i, p]
                s = V.ticks(np.array([buy]))[0] * buy
                lim = np.floor(buy * (1 - cut) / s + 1e-9) * s
                if O[e, p] < lim - 1e-6:
                    out = lim if way == "不成" and H[e, p] >= lim + s - 1e-6 else C[e, p]
                    late[e] = late.get(e, 0) + 1
                    held.append((e, out / O[e, p] - 1))
                    g = out / buy - 1
            a[e] += g * d["y"][z]
            c[e] += d["c"][z]
            t[e] += d["t"][z]
    return a, c, t, pd.DataFrame(held, columns=["日", "昼"])


def early():
    M.ready()
    A, P0 = V.nights()[1], raw()
    end = int(np.searchsorted(M.DAY, np.datetime64("2019-01-01")))
    A = {e: d for e, d in A.items() if e < end}
    for n in (1, 2):
        for nm, (x, w) in WAY.items():
            a, c, t, h = play(A, P0, n, x, w)
            v = Q.month(a - c)
            print(n, "銘柄", nm, f"1年{12 * v[EARLY].mean():,.0f}円　手堅さ{stab(v[EARLY]):.2f}　1ティック{stab(Q.month(a - t)[EARLY]):.2f}　待った回数{len(h)}　2019年からの合計（0のはず）{v[120:].sum():.0f}")


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, c5 = np.load(ARG[1]), F.draws(), None
    B = Z.shelf()
    A, P0 = V.nights()[1], raw()
    yr = M.DAY.astype("datetime64[Y]").astype(int) + 1970
    fall = lambda v: float((np.maximum.accumulate(np.maximum(np.cumsum(v), 0)) - np.cumsum(v)).max())      # noqa: E731
    on = np.flatnonzero((Z.W.M >= 120) & (Z.W.M < 215))
    rows, K, held = [], {}, {}
    for n in (1, 2):
        for nm, (x, w) in WAY.items():
            a, c, t, h = play(A, P0, n, x, w)
            v, bad = Q.month(a - c), Q.month(a - t)
            cut = lambda z: float(np.clip(z[EARLY].mean() / z[LATE].mean(), 0, .75))      # noqa: E731
            K[n, nm], held[n, nm] = (v, bad, cut(v), cut(bad), Q.month(c), (1, 168_750, .15)), h
            z = (a - c)[on]
            rows.append(dict(銘柄=n, 売り方=nm, 一八年まで=stab(v[EARLY]), 一九年から=stab(v[LATE]), 二一から二三=stab(v[144:180]), 二四から二六=stab(v[180:215]), 一ティック=stab(bad[LATE]), 一年=12 * v[LATE].mean(), 二四からの一年=12 * v[180:215].mean(), 割り引き=cut(v), 一番悪い月=v[LATE].min(), 一番悪い日=z.min(), 続けて5日=np.convolve(z, np.ones(5), "valid").min(), 日ごとの深い落ち込み=fall(z), 待った回数=int((h.日 >= on[0]).sum()) if len(h) else 0))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "leg.csv"), index=False)
    print(T.round(2).T.to_string())
    same, w5 = Z.same, 1.25 / 3
    FORM = {"形 R": (same(2 / 3), (), 2 / 3, 2), "形 R1": (same(1.), (), 1., 1), "形 D5R": (same(.5), ("n5",), .5, 1), "形 N5R": (same(.25, 0), ("n5", "d5"), 0, 1), "形 NR": (same(0), ("n10", "d10"), 0, 1),
            "月1回版R": (same(.5), ("m",), .5, 1), "かんたん版R": (same(.5), ("z",), .5, 1), "形 TR1": (same(.5), ("h",), 0, 1)}
    i, c5 = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"]))
    row = lambda v: np.tile(v[LATE], (120, 1))                           # noqa: E731
    out = []
    for f, (q, ks, y, n) in FORM.items():
        for nm in WAY:
            o = []
            for m in ([f"m{k}" for k in Z.KTH] if "m" in ks else [None]):
                p = [(tile(K[n, nm][0]), K[n, nm][2])] + ([(tile(S.yields(y, 2.)), .75)] if y else []) + [(tile(B[m if k == "m" else k][0]), B[m if k == "m" else k][2]) for k in ks]
                r = I.total(H, {"s": 0, **q}, p, dr)
                z = sum(w * E.shift(H[k][i][:, 108:], float(c5[k]), True) for k, w in q.items() if w) + sum(E.shift(row(u[0]), c, True) for u, c in p)
                a = z[dr[0][:, None], dr[1]].sum(1)
                o.append([r["厳しい"], r["窓"], r["二〇一九年から"], r["一年"], r["悪い5"], r["月末の落ち込み"], np.median(a), np.quantile(a, .05), 100 * (a < 0).mean()])
            out.append(dict(形=f, 売り方=nm, **dict(zip(("厳しい", "窓", "二〇一九年から", "割り引いた一年", "悪い5", "月末の落ち込み", "これからの一年", "これからの悪い5", "これからのマイナス"), np.mean(o, 0)))))
    G = pd.DataFrame(out)
    G.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print("\n" + G.round(2).to_string(index=False))
    now, lines = "いまの売り方（いつも寄り）", []
    tv = V.tv
    for nm in list(WAY)[1:]:
        h = held[2, nm]
        h = h[(h.日 >= on[0]) & (h.日 <= on[-1])]
        d = h.groupby("日").昼.mean()
        y = yr[d.index]
        a, b = T[(T.銘柄 == 1) & (T.売り方 == nm)].iloc[0], T[(T.銘柄 == 1) & (T.売り方 == now)].iloc[0]
        e = (K[1, nm][0] - K[1, now][0])[LATE]
        g, g0 = G[G.売り方 == nm].set_index("形"), G[G.売り方 == now].set_index("形")
        up = g.厳しい - g0.厳しい
        r2 = lambda v: np.round(v.astype(float), 2)                      # noqa: E731
        W = [("1. 待った分の寄り→引け（t 2以上、前半も後半もプラス）", tv(d.to_numpy()) >= 2 and d[y <= 2022].mean() > 0 and d[y >= 2023].mean() > 0, f"{100 * d.mean():+.3f}%（{len(d)}日、t {tv(d.to_numpy()):.1f}）、前半{100 * d[y <= 2022].mean():+.3f}%・後半{100 * d[y >= 2023].mean():+.3f}%"),
             ("2. 月ごとの円の差（1銘柄、t 2以上、前半も後半もプラス）", tv(e) >= 2 and e[:48].mean() > 0 and e[48:].mean() > 0, f"1年{12 * e.mean():+,.0f}円（t {tv(e):.1f}）、前半{12 * e[:48].mean():+,.0f}円・後半{12 * e[48:].mean():+,.0f}円"),
             ("3. 1銘柄の手堅さがどの期間もいま以上、1ティック不利でもいま以上", all(a[k] >= b[k] for k in ("一九年から", "二一から二三", "二四から二六", "一ティック")), "、".join(f"{b[k]:.2f}→{a[k]:.2f}" for k in ("一九年から", "二一から二三", "二四から二六", "一ティック"))),
             ("4. 日ごとの一番深い落ち込みが1.2倍以内", a.日ごとの深い落ち込み <= 1.2 * b.日ごとの深い落ち込み, f"{b.日ごとの深い落ち込み:,.0f}→{a.日ごとの深い落ち込み:,.0f}円"),
             ("5. 8つの形がどれもいま以上、うち5つ以上で＋0.05以上、窓と2019年からも下がらない", bool((up >= 0).all() and (up >= .05).sum() >= 5 and (r2(g.窓) >= r2(g0.窓)).all() and (r2(g.二〇一九年から) >= r2(g0.二〇一九年から)).all()), "、".join(f"{k} {g0.厳しい[k]:.2f}→{g.厳しい[k]:.2f}" for k in g.index))]
        print()
        for v in W:
            print("○" if v[1] else "×", nm, v[0], "：", v[2])
            lines.append((nm, v[0], bool(v[1]), v[2]))
    pd.DataFrame(lines, columns=["売り方", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    v = K[1, "A 引けまで待つ"][0]
    print("年ごとの円（1銘柄、A）", {2009 + k: round(v[12 * k:12 * k + 12].sum()) for k in range(2, 18)})


if __name__ == "__main__":
    dict(early=early, run=run)[CMD]()
