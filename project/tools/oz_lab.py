#!/usr/bin/env python3
"""夜だけの日本株を、週1回（または20営業日ごと）だけ選び直す（第160部、2026-12-25）。計画書 research/night_weekly.md。

使い方
  python3 -I -W ignore project/tools/oz_lab.py run <kn の npz> <sv の npz> <kw の npz> [<取引の一覧を書く場所>]
  python3 -I -W ignore project/tools/oz_lab.py list|gap <kn の npz> <sv の npz> <kw の npz> <1時間足の場所>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG]
import oy_lab as M                                                       # noqa: E402
F, R, W, K, Q, stab, r4, HOLD, tval, A, s3 = M.F, M.R, M.W, M.K, M.Q, M.stab, M.r4, M.HOLD, M.tval, M.A, M.s3
OUT = os.path.join(HERE, "..", "research", "night_weekly")
ONE, N10 = M.ONE, M.N10
# M.FE の並び（今朝の窓を除く）：1 夜20日、3 夜240日、6 昼20日、7 昼240日
SCORE = {"W": {1: 1, 6: -1, 3: 1, 7: -1}, "いまの点数": {3: 1}, "点数 e": {4: 1}, "20日だけ": {1: 1, 6: -1}, "240日だけ": {3: 1, 7: -1}}
BASE = "（本番）501〜2000位"


def pool(i, rank, tick):
    """i−1 の終値までで決める範囲"""
    P = K.pool(i, 4500)
    t = W.TICK[i - 1, P]
    P = P[(t > 0) & (t <= .01)][rank[0]:rank[1]]
    t = W.TICK[i - 1, P]
    return P[(t > tick[0] * (1 + 1e-6)) & (t <= tick[1] * (1 + 1e-6)) & (np.nan_to_num(W.YEN[i - 1, P], nan=1e9) <= ONE)]


def choose(a):
    """日ごとの上位10銘柄（買い始める日の前の日の終値まで）"""
    (lo, hi), nm = a
    o = []
    for i in range(lo, hi):
        P = pool(i, *M.POOLS[nm])
        if len(P) < 5 * N10:
            continue
        Z = {c: M.z(M.FE[c][i - 1, P]) for c in (1, 3, 4, 6, 7)}
        o.append((i, {k: P[np.argsort(-sum(w * Z[c] for c, w in d.items()), kind="stable")[:N10]] for k, d in SCORE.items()}))
    return o


def play(pick, k, starts):
    """starts の日に選び直し、次の選び直しの日の朝まで同じ10銘柄。円の成績・1ティック・取引の一覧"""
    r, t, bk = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), []
    for a, b in zip(starts, [*starts[1:], len(M.DAY)]):
        if a not in pick:
            continue
        j = pick[a][k]
        q = np.minimum(np.floor(ONE / W.YEN[a - 1, j]), 99)
        i = a
        while i < b and M.NEXT[i] < len(M.DAY):
            s = M.NEXT[i]
            y, g = R.LAST[i, j] * q, W.N[s, j]
            r[s], t[s] = (np.nan_to_num(g) * y).sum(), (np.where(np.isfinite(g), W.TICK[i, j], 0) * y).sum()
            bk.append((i, s, j, q, y, g))
            i = s
    return r, t, bk


def steps(h):
    d = [i for i in range(M.S0, len(M.DAY)) if i == M.S0 or M.NEXT[i - 1] == i]      # 休みの行を除いた営業日
    return [d[v::h] for v in range(h)]


def weeks():
    d = np.array([i for i in range(M.S0, len(M.DAY)) if M.NEXT[i - 1] == i])
    w = (M.DAY[d].astype(int) + 3) // 7
    return list(d[np.r_[True, w[1:] != w[:-1]]])


def picks(nm):
    with mp.get_context("fork").Pool(4) as p:
        return {i: o for q in p.map(choose, [(c, nm) for c in M.parts(M.S0, len(M.DAY), 12)], chunksize=1) for i, o in q}


def many(pick, k, h):
    return [play(pick, k, s) for s in steps(h)]


def table(Z, t=0):
    m = np.array([Q.month(r - t * c) for r, c, _ in Z])
    f = lambda a, b: float(np.median([stab(v[a:b]) for v in m]))         # noqa: E731
    return m, dict(二〇一九年から=f(120, 215), 二一から二三年=f(144, 180), 二四から二六年=f(180, 215), 一位の窓=f(173, 215), 二〇一〇から一八年=f(19, 120), 一年の万円=np.median(m[:, 120:215].mean(1)) * 12 / 1e4, 悪い月=np.median(m[:, 120:215].min(1)), 十二月=np.median(m[:, 215]))


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    rows, keep = [], {}
    for nm in M.POOLS:
        p = picks(nm)
        for h in (5, 20):
            for k in ("W", "いまの点数") if nm != BASE else SCORE:
                Z = many(p, k, h)
                m0, a = table(Z)
                m1, b = table(Z, 1)
                keep[nm, h, k] = (m0, m1, a, b)
                rows.append(dict(範囲=nm, 間隔=h, 点数=k, **a, 一ティック不利=b["二〇一九年から"], 一〇から一八年の一ティック不利=b["二〇一〇から一八年"]))
        if nm == BASE:
            for h in (1, 2, 3, 10):
                Z = many(p, "W", h)
                rows.append(dict(範囲=nm, 間隔=h, 点数="W（参考）", **table(Z)[1], 一ティック不利=table(Z, 1)[1]["二〇一九年から"]))
            Z = [play(p, "W", weeks())]
            cal = table(Z)[0], table(Z, 1)[0]
            rows.append(dict(範囲=nm, 間隔="暦の週", 点数="W", **table(Z)[1], 一ティック不利=table(Z, 1)[1]["二〇一九年から"]))
            if len(ARG) > 3:
                pd.DataFrame([(str(M.DAY[i]), str(M.DAY[s]), str(K.CODE[c]), int(q), float(R.LAST[i, c]), float(g)) for i, s, j, qq, yy, gg in Z[0][2] for c, q, g in zip(j, qq, gg)], columns=["買った日", "売った日", "銘柄", "株数", "終値", "夜の成績"]).to_csv(os.path.join(ARG[3], "night_weekly_trades.csv"), index=False)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"), index=False)
    print(T.round(2).to_string(index=False))
    H, dr = np.load(ARG[1]), F.draws()
    Y = {t: (np.tile(Q.month(A.leg(3, 0, one=R.PUT / 9, times=t)[0]), (HOLD, 1)), .75) for t in (2.0, 4.0)}
    cut = lambda v, c: min(c, max(0.0, float(v[:, 19:120].mean() / max(v[:, 120:215].mean(), 1))))      # noqa: E731
    G = [R.series(v, lots=R.PUT) for v in range(HOLD)]
    L = [("形 A", np.array([Q.month(x) for x, *_ in G]), .748, 2.0), ("形 A（約定が不利）", np.array([Q.month(x - c) for x, c, *_ in G]), .597, 4.0)]
    for h in (5, 20):
        for t, (c, nt, times) in enumerate(((.748, "", 2.0), (.597, "（約定が不利）", 4.0))):
            v = keep[BASE, h, "W"][t]
            L.append((f"C{h}{nt}", v[np.arange(HOLD) % len(v)], c, times))
    L += [("暦の週の形", np.tile(cal[0], (HOLD, 1)), .748, 2.0), ("暦の週の形（約定が不利）", np.tile(cal[1], (HOLD, 1)), .597, 4.0)]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, dict(s=0, g=.75, t=.75), [(v, c if nm[0] == "形" else cut(v, c)), Y[tm]], dr), 夜の割り引き=c if nm[0] == "形" else cut(v, c)) for nm, v, c, tm in L]).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).to_string())
    x = cal[0][0]
    print("年ごとの円（暦の週の形）", {y: int(round(x[12 * (y - 2009):12 * (y - 2009) + 12].sum(), -2)) for y in range(2011, 2027)})
    V = []
    for h in (5, 20):
        a, b = keep[BASE, h, "W"][2:]
        oth = [(n[:1], keep[n, h, "W"][2]["二〇一九年から"], keep[n, h, "いまの点数"][2]["二〇一九年から"]) for n in M.POOLS if n[0] in "ABC"]
        q, p1 = O.loc[f"C{h}"], O.loc[f"C{h}（約定が不利）"]
        V += [(f"C{h}-1. 2.7以上・1ティック不利で1.8以上・2つの時期ともいまの点数（2.38・2.51）より高い", a["二〇一九年から"] >= 2.7 and b["二〇一九年から"] >= 1.8 and a["二一から二三年"] > 2.38 and a["二四から二六年"] > 2.51, "・".join(r4(v) for v in (a["二〇一九年から"], b["二〇一九年から"], a["二一から二三年"], a["二四から二六年"]))),
              (f"C{h}-2. 見ていない3つの範囲のすべてで、いまの点数より高い", all(u > v for _, u, v in oth), "、".join(f"{n} {r4(u)}（{r4(v)}）" for n, u, v in oth)),
              (f"C{h}-3. 取り替えて2.53以上・窓3.38以上・2019年から3.65以上", q["割り引き十二月"] >= 2.53 and round(q["一位の窓"], 2) >= 3.38 and round(q["二〇一九年から"], 2) >= 3.65, s3(q)),
              (f"C{h}-4. 約定が不利でも2.17以上", p1["割り引き十二月"] >= 2.17, s3(p1))]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


def recent():
    M.ready()
    p, lo = picks(BASE), int(np.searchsorted(M.DAY, np.datetime64("2024-12-30")))
    return {(k, h): [[x for x in play(p, k, [i for i in s if i >= lo - h])[2] if x[0] >= lo] for s in steps(h)] for k, h in (("W", 5), ("W", 20), ("いまの点数", 20))}


def codes():
    u = {str(K.CODE[c]) for v in recent().values() for z in v for x in z for c in x[2]}
    print(" ".join(sorted(c for c in u if not os.path.exists(os.path.join(ARG[3], c + ".npz")))))


def gap():
    rc = recent()
    O, C, D, O5, C5 = M.hourly(ARG[3])
    rows = []
    for (k, h), many_ in rc.items():
        for nb, B in (("公式の引け", C), ("15時24分ごろ", C5)):
            for ns, P in (("公式の寄り", O), ("9時5分ごろ", O5)):
                e, st, cv = [], [], []
                for bk in many_:
                    i, s, j, w, g = (np.concatenate(v) for v in zip(*[(np.full(len(x[2]), x[0]), np.full(len(x[2]), x[1]), x[2], x[4], x[5]) for x in bk]))
                    ok = np.isfinite(g) & np.isfinite(O5[s, j]) & np.isfinite(C5[i, j]) & np.isfinite(C[i, j]) & (W.M[s] < 215)
                    r = np.where(ok, (P[s, j] + D[s, j]) / B[i, j] - 1, 0) * w
                    e.append(100 * r[ok].sum() / w[ok].sum())
                    st.append(stab(Q.month(np.bincount(s, r, len(M.DAY)))[192:215]))
                    cv.append(100 * ok.sum() / np.isfinite(g).sum())
                rows.append(dict(点数=k, 間隔=h, 買い=nb, 売り=ns, 一晩の平均=np.mean(e), 安定度=np.median(st), 値段のそろった割合=np.mean(cv)))
    T = pd.DataFrame(rows)
    T["残る割合"] = 100 * T.一晩の平均 / T.groupby(["点数", "間隔"]).一晩の平均.transform("first")
    T.round(3).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print(T.round(3).to_string(index=False))
    for h in (5, 20):
        v = T[(T.点数 == "W") & (T.間隔 == h)].残る割合.iloc[3]
        print("○" if v >= 50 else "×", f"C{h}-5. 約定が数分ずれても50%以上が残る ：", f"{v:.0f}%")


if __name__ == "__main__":
    dict(run=run, list=codes, gap=gap)[CMD]()
