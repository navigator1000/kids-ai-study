#!/usr/bin/env python3
"""夜だけ持つ形を、まだ見ていない銘柄で確かめる（第117部、2026-12-25）。計画書 research/stock_night2.md。

使い方
  python3 -I -W ignore project/tools/kw_lab.py build <銘柄ごとの npz の置き場> <kn_lab.py の build で作った npz> <作る npz>   ストップ高・値段の誤り・呼び値
  python3 -I -W ignore project/tools/kw_lab.py check|run <kn_lab.py の build で作った npz> <sv_lab.py の prep で作った npz> <この道具の build で作った npz>
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", CMD, *(ARG if CMD != "build" else ARG[1:])]
import kn_lab as K                                                       # noqa: E402
OUT = os.path.join(HERE, "..", "research", "stock_night2")
stab, r4, month = K.stab, K.r4, K.month
HOLD, LOOK, PICK = K.HOLD, K.LOOK, K.PICK
DEEP = 2000                                                              # 売買代金の順位を何位まで作るか（第125部だけ3000）
GR = {"1〜500位": (0, 500), "501〜1000位": (500, 1000), "1001〜2000位": (1000, 2000)}
# 東証の値幅制限（基準の値段がこれ未満 → 幅）と、呼び値（値段がこれ以下 → 1ティック。TOPIX500 の細かい呼び値は使わず、広い方でそろえる）
LIM_T = np.array([100, 200, 500, 700, 1e3, 1500, 2e3, 3e3, 5e3, 7e3, 1e4, 15e3, 2e4, 3e4, 5e4, 7e4, 1e5, 15e4, 2e5, 3e5, 5e5, 7e5, 1e6, 15e5, 2e6, 3e6, 5e6, 1e15])
LIM_W = np.array([30, 50, 80, 100, 150, 300, 400, 500, 700, 1e3, 1500, 3e3, 4e3, 5e3, 7e3, 1e4, 15e3, 3e4, 4e4, 5e4, 7e4, 1e5, 15e4, 3e5, 4e5, 5e5, 7e5, 1e6])
TICK_T = np.array([3e3, 5e3, 3e4, 5e4, 3e5, 5e5, 3e6, 5e6, 3e7, 1e15])
TICK_W = np.array([1, 5, 10, 50, 100, 500, 1e3, 5e3, 1e4, 5e4])


def build():
    z = np.load(ARG[1])
    days, code = z["days"], z["code"]
    at = np.full(int(days.max()) + 2, -1)
    at[days] = np.arange(len(days))

    def one(c):
        q = np.load(os.path.join(ARG[0], str(c) + ".npz"))
        t, v, f = q["t"], q["v"], np.ones(len(q["t"]))
        for d, r in q["p"]:
            f[t < d] *= r
        o, h, cl = (np.round(v[i] * f, 2) for i in (0, 1, 3))            # 当時の値段
        pc = np.r_[np.nan, cl[:-1]]
        pc[np.r_[True, f[1:] != f[:-1]]] = np.nan                        # 分割の日は基準が違うので見ない
        w = LIM_W[np.searchsorted(LIM_T, np.nan_to_num(pc, nan=1), side="right")]
        tk = TICK_W[np.searchsorted(TICK_T, np.nan_to_num(cl, nan=1), side="left")]
        up, dn = cl >= pc + w - .6, cl <= pc - w + .6
        lock = np.r_[False, (up | dn)[:-1]]
        err = ~lock & ((o > pc + w + 1.5 * tk) | (o < pc - w - 1.5 * tk))
        jump = np.abs(v[0] / np.r_[np.nan, v[3][:-1]] - 1) > K.LIMIT
        err |= np.isnan(pc) & jump                                       # 分割の日などで制限を確かめられない時は、30%を超えたら誤りとみなす
        return t, up, err, tk / cl, (h > pc + w + 1.5 * tk) & ~lock, np.isfinite(pc), cl
    with ThreadPoolExecutor(4) as p:
        R = list(p.map(one, code))
    S = (len(days), len(code))
    U, E, T, Y = np.zeros(S, bool), np.zeros(S, bool), np.full(S, np.nan, np.float32), np.full(S, np.nan, np.float32)
    over = tot = 0
    for j, (t, up, er, tk, ov, ok, cl) in enumerate(R):
        k = (t < len(at)) & (at[np.minimum(t, len(at) - 1)] >= 0)
        i = at[t[k]]
        U[i, j], E[i, j], T[i, j], Y[i, j] = up[k], er[k], tk[k], cl[k]
        g = t[k] >= 14790
        over, tot = over + int(ov[k][g].sum()), tot + int(ok[k][g].sum())
    np.savez_compressed(ARG[2], up=U, err=E, tick=T, yen=Y)
    print("2010年7月からの日数", tot, "　高値が制限を超えた日", over, "　ストップ高で引けた日", int(U[days >= 14790].sum()), "　制限の外の寄り", int(E[days >= 14790].sum()))


def load(real=True):
    """real：ストップ高は買えない・値段が付かない日は持ち続ける・制限の外の寄りは消す"""
    global DAY, M, N, X, TK, ORD, TICK, YEN
    K.load()
    DAY, M, X = K.DAY, K.M, K.X
    z, a = np.load(ARG[2]), np.load(ARG[0])
    TK = TICK = tick = np.nan_to_num(z["tick"].astype(float))
    YEN = z["yen"].astype(float)                                         # 当時の終値（円、分割を戻したもの）
    if real:
        O, C, D = (a[k].astype(np.float64) for k in "OCD")
        none = ~(K.V > 0)                                                # 売買がゼロの日は、Yahoo が前の日の値段をそのまま入れている。その日は買えないし、売れない
        O[~(O > 0) | z["err"] | none], C[~(C > 0) | none] = np.nan, np.nan
        D[1:][D[1:] > .1 * C[:-1]] = 0.0                                 # 前の終値の10%を超える配当は、数字の誤りとみなして足さない（本物でも、少なめに数える側）
        T, J = C.shape
        last = np.full(J, -1)
        N = np.full((T, J), np.nan)
        TB = np.zeros((T, J))
        cum = np.zeros(J)                                                # 最後に買えた引けより後の配当
        up, cols = z["up"], np.arange(J)
        for m in range(1, T):
            i = np.isfinite(C[m - 1])
            last[i], cum[i] = m - 1, 0.0
            cum += D[m]
            g = (last >= 0) & (m - last <= 10) & np.isfinite(O[m])
            c, u = cols[g], last[g]
            v = (O[m, c] + cum[c]) / C[u, c] - 1
            v[up[u, c]] = np.nan                                         # ストップ高の引けでは買えない
            v[((u < m - 1) & (v > K.LIMIT)) | (v > .5)] = np.nan         # 間があいた後の30%超、続いた日でも50%超の上がりは、値段の誤りとみなして消す（下がりは残す）
            N[m, c], TB[m, c] = v, TK[u, c]
            last[g] = np.where(np.isfinite(C[m, c]), last[g], -1)        # 寄りで売った後に終値が付かなければ、もう持っていない
        N[DAY < np.datetime64(K.GOOD)] = np.nan
        N[K.OFF] = np.nan
        TK = TB
    else:
        N = K.N
        TK = np.vstack([np.zeros(TK.shape[1]), TK[:-1]])
    K.N = N
    K.tables()
    # 選び直しに使う日ごとの、売買代金の順位（2000位まで）
    ORD = {}
    for off in range(HOLD):
        for k in K.starts(off):
            P = K.pool(k, 3000 if real else 2000) if DEEP <= 2000 else K.pool(k, 4500)
            ORD[k] = (P[(tick[k - 1, P] > 0) & (tick[k - 1, P] <= .01)] if real else P)[:DEEP]    # 1ティックが1%を超える株（100円未満）は外す


def series(off, a, b, n=PICK, look=LOOK, rng=None, picks=None):
    r, u, t = np.zeros(len(DAY)), np.zeros(len(DAY)), np.zeros(len(DAY))
    miss = [0, 0]
    for k in K.starts(off):
        P = ORD[k][a:b]
        j = P[np.argsort(-K.back(k, "N", look, int(look * .8))[P], kind="stable")[:n]] if rng is None else rng.choice(P, n, replace=False)
        d = np.arange(k + 1, min(k + HOLD, len(DAY) - 1) + 1)
        z = N[np.ix_(d, j)]
        r[d], t[d] = np.nan_to_num(z).mean(1), np.where(np.isfinite(z), TK[np.ix_(d, j)], 0).mean(1)
        u[d] = np.nan_to_num(N[np.ix_(d, P)]).mean(1)
        miss[0] += int(np.isnan(z).sum())
        miss[1] += z.size
        if picks is not None:
            picks.append((k, j))
    return r, u, t, 100 * miss[0] / max(miss[1], 1)


def check():
    load(False)
    q = pd.DataFrame([K.five(month(series(o, 0, 500)[0])) for o in range(0, HOLD, 4)]).median()
    print("処理を外した1〜500位：", r4(q.一位の窓, 3), r4(q.二〇一九年から, 3), "（第116部 2.55・1.98）")
    w = pd.read_csv(os.path.join(HERE, "..", "research", "stock_night", "forms.csv"), index_col=0).loc["参考：A、上位500から"]
    assert abs(q.一位の窓 - w.一位の窓) < .02 and abs(q.二〇一九年から - w.二〇一九年から) < .02


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    H = np.load(ARG[1])
    on, old = (M >= 120) & (M < 215), (M >= 19) & (M < 120)
    rows, Z, pk = [], {}, []
    for nm, (a, b) in GR.items():
        z = [series(o, a, b, picks=pk if a == 0 and o == 0 else None) for o in range(HOLD)]
        Z[nm] = z
        q = pd.DataFrame([K.five(month(r)) for r, _, _, _ in z]).median()
        h1 = np.median([stab(month(r - .0005 * (r != 0))[120:215]) for r, _, _, _ in z])
        h2 = np.median([stab(month(r - t)[120:215]) for r, _, t, _ in z])
        d = (z[0][0] - z[0][1])[on]
        m, g = np.mean([v[0] for v in z], 0), np.mean([v[1] for v in z], 0)
        rows.append(dict(範囲=nm, **q, 往復005=h1, 往復1ティック=h2, 選び方のt=d.mean() / d.std(ddof=1) * len(d) ** .5, 一晩の平均_2019から=100 * m[on].mean(), 範囲の平均_2019から=100 * g[on].mean(), 一晩の平均_2018まで=100 * m[old].mean(),
                         ティックの平均=100 * np.mean([v[2][on].mean() for v in z]), 買えなかった晩=np.mean([v[3] for v in z])))
        s = pd.DataFrame([K.five(month(v[1])) for v in z[::4]]).median()
        rows.append(dict(範囲=nm + "を全部", **s))
    R = pd.DataFrame(rows).set_index("範囲")
    R.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    print(R.round(2).T.to_string())
    A, B = R.loc["1〜500位"], R.loc["501〜1000位"]
    rng = np.random.default_rng(117)
    fk = [stab(month(series(int(rng.integers(HOLD)), 0, 500, rng=rng)[0])[120:215]) for _ in range(200)]
    f95 = float(np.quantile(fk, .95))
    cut = float(np.clip(B.一晩の平均_2019から / A.一晩の平均_2019から, 0, 1))
    P = np.array([month(v[0]) for v in Z["1〜500位"]])
    red = lambda v, q: v - (1 - q) * v.mean(-1, keepdims=True)           # noqa: E731
    st = float(np.median([stab(np.r_[red(m[120:215], cut), m[215]]) for m in P]))
    print("でたらめの真ん中", r4(np.median(fk)), "95%点", r4(f95), "　割り引き", r4(cut, 3), "　1つだけの割り引き＋12月", r4(st), "　12月（%）", r4(100 * np.median(P[:, 215])))
    c5, dec = dict(zip("besgt", H["cut"])), dict(zip("besgt", H["dec"]))
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    o = []
    for nm, w, y in (("いまの1位", dict(b=1, e=1, s=1, g=1, t=1), 0), ("4等分（S&P500・金・トレンド・夜の日本株）", dict(b=1, e=1, s=.75, g=.75, t=.75), 168_750), ("参考：トレンドの代わりに夜の日本株", dict(b=1, e=1, s=1, g=1, t=0), 225_000),
                     ("参考：現物を全部、夜の日本株", dict(b=1, e=1, s=0, g=0, t=0), 675_000), ("参考：FX なしで夜の日本株だけ97.5万円", dict(b=0, e=0, s=0, g=0, t=0), 975_000)):
        L = {k: v * H[k][i][:, 108:] for k, v in w.items()}
        n = y * P[j]
        x, u = sum(L.values()) + n[:, 120:215], sum(red(v, c5[k]) for k, v in L.items()) + red(n[:, 120:215], cut)
        dd = sum(w[k] * dec[k] for k in w) + n[:, 215]
        o.append(dict(形=nm, 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]),
                      割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(u, dd)]), 一年の平均円=x.mean() * 12, 割り引いた一年の平均円=u.mean() * 12, 一番深い月末=np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in x])))
    W = pd.DataFrame(o).set_index("形")
    W.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(W.round(2).to_string())
    L = [H[k][i][:, 108:] for k in "besgt"]
    print("月の連れ動き（夜の日本株と ドル円・ユーロドル・S&P500・金・トレンド）", [r4(np.corrcoef(np.median(P[:, 120:215], 0), np.median(v, 0))[0, 1]) for v in L])
    yr = pd.DataFrame({nm: [100 * np.median([month(v[0])[12 * k:12 * k + 12].sum() for v in Z[nm]]) for k in range(1, 18)] for nm in GR}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（置いたお金に対する%）\n" + yr.round(1).T.to_string())
    pd.DataFrame([dict(日=str(DAY[k]), 銘柄="・".join(f"{K.CODE[q]} {K.NAME[q]}" for q in j_)) for k, j_ in pk]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    x = np.median([v[0] for v in Z["1〜500位"]], 0)
    lo = np.argsort(x)[:8]
    print("いちばん悪い晩（1〜500位、%）", {str(DAY[k]): round(100 * x[k], 1) for k in lo})
    q = W.iloc[1]
    G = [("1. 見ていない501〜1000位：2019年から1.0以上、前半・後半0.5以上、手数料ゼロの後1.0以上", B.二〇一九年から >= 1 and min(B.二一から二三年, B.二四から二六年) >= .5 and B.手数料ゼロの後 >= 1, "・".join(r4(v) for v in (B.二〇一九年から, B.二一から二三年, B.二四から二六年, B.手数料ゼロの後))),
         ("2. 見ていない501〜1000位：選び方の差の t が3以上", B.選び方のt >= 3, r4(B.選び方のt)),
         ("3. 1〜500位：★の決まりを守る", A.二〇一九年から >= 1 and min(A.二一から二三年, A.二四から二六年) >= .5 and A.二〇一九年から > f95, "・".join(r4(v) for v in (A.二〇一九年から, A.二一から二三年, A.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("4. 1〜500位：往復1ティックでも0.5以上", A.往復1ティック >= .5, r4(A.往復1ティック)),
         ("5. 1〜500位だけで1位を超える（2.88・1.787）", A.一位の窓 > 2.88 and st > 1.787, f"{r4(A.一位の窓)}・{r4(st)}"),
         ("6. いまの1位に足すと、割り引き＋12月が1.887以上で、窓も2.88以上", q.割り引き十二月 >= 1.887 and q.一位の窓 >= 2.88, f"{r4(q.割り引き十二月)}・{r4(q.一位の窓)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(build=build, check=check, run=run)[CMD]()
