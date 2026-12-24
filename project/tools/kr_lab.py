#!/usr/bin/env python3
"""小さい銘柄を夜だけ持つ形を、本当に注文できる量で数える（第118部、2026-12-25）。計画書 research/small_night.md。

使い方
  python3 -I -W ignore project/tools/kr_lab.py check|run|more <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> [月の円を書き出す npz]
  python3 -I -W ignore project/tools/kr_lab.py auction <同じ3つ> <1分足の json の置き場>        寄りと引けに集まる株数（参考）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kw_lab as W                                                       # noqa: E402
K, stab, r4, month = W.K, W.stab, W.r4, W.month
OUT = os.path.join(HERE, "..", "research", "small_night")
HOLD, LOOK, N10 = W.HOLD, W.LOOK, 10
RANK, TMAX, PUT = (500, 2000), .001, 168_750                             # 売買代金の順位、1ティックの上限、この形に使う円
FIVE = "besgt"
red = lambda v, q: v - (1 - q) * v.mean(-1, keepdims=True)               # noqa: E731


def load():
    global LAST
    W.load()
    LAST = np.nan_to_num(pd.DataFrame(np.where(W.K.V > 0, W.YEN, np.nan)).ffill(limit=10).to_numpy())


def group(k, rank=RANK, tmax=TMAX):
    P = W.ORD[k][rank[0]:rank[1]]
    return P[W.TICK[k - 1, P] <= tmax * (1 + 1e-6)] if tmax else P       # 終値がちょうど1,000円の株も入れる（保存した数字の丸めで落ちないように）


def pick(k, P, n=N10, top=None, rng=None):
    """top：1銘柄に使える円（これより高い株は飛ばす）"""
    if top:
        P = P[W.YEN[k - 1, P] <= top]
    if rng is not None:
        return rng.choice(P, n, replace=False)
    return P[np.argsort(-K.back(k, "N", LOOK, int(LOOK * .8))[P], kind="stable")[:n]]


def series(off, rank=RANK, tmax=TMAX, n=N10, rng=None, lots=None, book=None):
    """日ごとの成績。r：割合（費用ゼロ）、t：1ティックの費用、u：範囲の平均。lots（円）があれば、株数を決めて円で"""
    D = len(W.DAY)
    r, t, u = np.zeros(D), np.zeros(D), np.zeros(D)
    for k in K.starts(off):
        P = group(k, rank, tmax)
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
        if len(P) < n:                                                   # 範囲に n 銘柄そろわない時は休む（第125部の小さい銘柄で、2010年代の初めだけ）
            continue
        if lots:
            one = lots / n
            j = pick(k, P, n, one, rng)
            q = np.minimum(np.floor(one / W.YEN[k - 1, j]), 99)          # 単元未満株なので99株まで
            z = W.N[np.ix_(d, j)]
            y = LAST[np.ix_(d - 1, j)] * q                               # 最後に付いた終値（前の日に値段が付かなかった晩も落とさない）
            r[d], t[d] = (np.nan_to_num(z) * y).sum(1), np.where(np.isfinite(z), W.TK[np.ix_(d, j)] * y, 0).sum(1)
            if book is not None:
                book.append((k, j, q))
            continue
        j = pick(k, P, n, None, rng)
        z = W.N[np.ix_(d, j)]
        r[d], t[d] = np.nan_to_num(z).mean(1), np.where(np.isfinite(z), W.TK[np.ix_(d, j)], 0).mean(1)
        u[d] = np.nan_to_num(W.N[np.ix_(d, P)]).mean(1)
        if book is not None:
            book.append((k, j, len(P)))
    return r, t, u


def check():
    load()
    g = pd.read_csv(os.path.join(HERE, "..", "research", "stock_night2", "groups.csv"), index_col=0)
    for nm, rk in (("501〜1000位", (500, 1000)), ("1001〜2000位", (1000, 2000))):
        q = pd.DataFrame([K.five(month(series(o, rk, None)[0])) for o in range(HOLD)]).median()
        print(nm, "絞り込みなし：", r4(q.一位の窓, 3), r4(q.二〇一九年から, 3), "（第117部", r4(g.一位の窓[nm], 3), r4(g.二〇一九年から[nm], 3), "）")
        assert abs(q.二〇一九年から - g.二〇一九年から[nm]) < .002
    c = [len(group(k)) for k in K.starts(0)]
    print("絞り込んだ後の銘柄の数：少ない時", min(c), "真ん中", int(np.median(c)), "今", c[-1])


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    H = np.load(ARG[1])
    M = W.M
    on, old = (M >= 120) & (M < 215), (M >= 19) & (M < 120)
    bk = []
    Z = [series(o, book=bk if o == 0 else None) for o in range(HOLD)]
    rows = []
    for nm, f in (("費用ゼロ（単元未満株）", 0), ("毎晩、往復で0.3ティック不利", .3), ("毎晩、往復で1ティック不利", 1)):
        q = pd.DataFrame([K.five(month(r - f * t)) for r, t, _ in Z]).median()
        rows.append(dict(約定=nm, **q))
    q = pd.DataFrame([K.five(month(u)) for _, _, u in Z]).median()
    rows.append(dict(約定="参考：範囲を全部（費用ゼロ）", **q))
    R = pd.DataFrame(rows).set_index("約定")
    R.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(R.round(2).to_string())
    m, tk, u = (np.mean([v[i] for v in Z], 0) for i in range(3))
    d = (Z[0][0] - Z[0][2])[on]
    t = d.mean() / d.std(ddof=1) * len(d) ** .5
    cut = {f: float(np.clip((m - f * tk)[old].mean() / (m - f * tk)[on].mean(), 0, 1)) for f in (0, 1)}
    print("1晩の平均（%）2010〜18年", r4(100 * m[old].mean(), 3), "2019年から", r4(100 * m[on].mean(), 3), "　範囲の平均", r4(100 * u[on].mean(), 3), "　1ティック", r4(100 * tk[on].mean(), 3), "　選び方の差の t", r4(t), "　割り引き", {k: r4(v, 3) for k, v in cut.items()})
    rng = np.random.default_rng(118)
    fk = [stab(month((lambda v: v[0] - v[1])(series(int(rng.integers(HOLD)), rng=rng)))[120:215]) for _ in range(200)]
    f95 = float(np.quantile(fk, .95))
    print("でたらめ（1ティック不利）の真ん中", r4(np.median(fk)), "95%点", r4(f95))
    # 本当の量で、いまの1位に足す
    bl = []
    Y = [series(o, lots=PUT, book=bl if o == 0 else None) for o in range(HOLD)]
    if len(ARG) > 3:
        np.savez(ARG[3], yen=np.array([month(r) for r, _, _ in Y]), tick=np.array([month(t_) for _, t_, _ in Y]))      # 数え直しとの照らし合わせ用
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    rng = np.random.default_rng(118)
    ii, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 4))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 12)
    o, keep = [], {}
    for nm, w, put, f in (("いまの1位（国内だけの形）", 1, 0, 0), ("＋夜の日本株（単元未満株、本当の量）", .75, 1, 0), ("＋夜の日本株（毎晩1ティック不利、本当の量）", .75, 1, 1)):
        ww = dict(b=1, e=1, s=w, g=w, t=w)
        L = {k: v * H[k][i][:, 108:] for k, v in ww.items()}
        n = put * np.array([month(r - f * t_) for r, t_, _ in Y])[j]
        x = sum(L.values()) + n[:, 120:215]
        y = sum(red(v, c5[k]) for k, v in L.items()) + red(n[:, 120:215], cut[f])
        dd = sum(ww[k] * dec[k] for k in ww) + n[:, 215]
        full = sum(v * H[k][i] for k, v in ww.items())[:, 7:] + n[:, 19:215]      # 2010年8月から
        a, a0 = y[ii[:, None], tt].sum(1), x[ii[:, None], tt].sum(1)
        o.append(dict(形=nm, 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]),
                      割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 二〇一〇年から=np.median([stab(v) for v in full]), 見たまま一年=np.median(a0), 割り引き一年=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの見込み=100 * (a < 0).mean(),
                      一番深い月末=np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in full])))
        keep[nm] = (x, n)
    O = pd.DataFrame(o).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).T.to_string())
    yn = np.median([v[0] for v in Y], 0)
    lo = np.argsort(yn)[:6]
    print("この形だけのいちばん悪い晩（円）", {str(W.DAY[k]): round(yn[k]) for k in lo}, "　使えた円（真ん中）", round(np.median([(W.YEN[k - 1, jj] * q).sum() for k, jj, q in bl])))
    yr = pd.DataFrame({nm: [100 * np.median([month(r - f * t_)[12 * k:12 * k + 12].sum() for r, t_, _ in Z]) for k in range(1, 18)] for nm, f in (("費用ゼロ", 0), ("1ティック不利", 1))}, index=range(2010, 2027))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（置いたお金に対する%）\n" + yr.round(1).T.to_string())
    print("連れ動き（ドル円・ユーロドル・S&P500・金・トレンド）", [r4(np.corrcoef(np.median(keep["＋夜の日本株（単元未満株、本当の量）"][1][:, 120:215], 0), np.median(H[k][:, 108:], 0))[0, 1]) for k in FIVE])
    pd.DataFrame([dict(日=str(W.DAY[k]), 銘柄="・".join(f"{K.CODE[a]} {K.NAME[a]}（{W.YEN[k - 1, a]:,.0f}円×{b:.0f}株）" for a, b in zip(jj, q))) for k, jj, q in bl]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    A, B1, P, Q = R.iloc[0], R.iloc[2], O.iloc[1], O.iloc[2]
    G = [("1. 毎晩1ティック不利でも★の決まりを守る", B1.二〇一九年から >= 1 and min(B1.二一から二三年, B1.二四から二六年) >= .5 and B1.二〇一九年から > f95, "・".join(r4(v) for v in (B1.二〇一九年から, B1.二一から二三年, B1.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 1ティック不利で、2010年8月〜2018年でも0.5以上", B1.二〇一〇から一八年 >= .5, r4(B1.二〇一〇から一八年)),
         ("3. 選び方の差の t が3以上", t >= 3, r4(t)),
         ("4. 1ティック不利で、手数料ゼロの後でも1.0以上", B1.手数料ゼロの後 >= 1, r4(B1.手数料ゼロの後)),
         ("5. いまの1位に足す：1.887以上・窓2.88以上・2019年から3.02以上", P.割り引き十二月 >= 1.887 and P.一位の窓 >= 2.88 and P.二〇一九年から >= 3.02, f"{r4(P.割り引き十二月)}・{r4(P.一位の窓)}・{r4(P.二〇一九年から)}"),
         ("6. 1ティック不利でも、割り引き＋12月が1.787を下回らない", Q.割り引き十二月 >= 1.787, r4(Q.割り引き十二月)),
         ("7. 割り引いた1年：13.8万円以上・悪い5%が＋2.0万円以上・マイナス2.7%以下", P.割り引き一年 >= 138_000 and P.悪い5パーセント >= 19_800 and P.マイナスの見込み <= 2.75, f"{P.割り引き一年:,.0f}円・{P.悪い5パーセント:,.0f}円・{r4(P.マイナスの見込み, 1)}%")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


def more():
    """後から足した確かめ（判定は変えない）：ストップ安で寄った朝は次の日まで売れない・売買の少ない銘柄を外す・この手法だけの厳しい数え方"""
    load()
    M, D = W.M, len(W.DAY)
    on, old = (M >= 120) & (M < 215), (M >= 19) & (M < 120)
    a = np.load(ARG[0])
    O, C = (np.where(W.K.V > 0, a[k].astype(float), np.nan) for k in "OC")
    base = np.vstack([np.full((1, C.shape[1]), np.nan), W.YEN[:-1]])
    wide = W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(base, nan=1), side="right")]
    low = O / C * W.YEN <= base - wide + .6                              # ストップ安の値段で寄った
    nxt = np.vstack([O[1:], np.full((1, C.shape[1]), np.nan)])
    keep = W.N.copy()
    hit = low & np.isfinite(W.N) & np.isfinite(nxt)
    W.N[hit] = ((1 + W.N) * nxt / O - 1)[hit]                            # 次の日の寄りまで売れなかったことにする
    size = lambda k: W.K.back(k, "V", 60, 50)                            # noqa: E731
    o, g0 = [], globals()["group"]

    def add(nm, f=0):
        Z = [series(v) for v in range(HOLD)]
        q = pd.DataFrame([K.five(month(r - f * t)) for r, t, _ in Z]).median()
        m = np.mean([r - f * t for r, t, _ in Z], 0)
        c = float(np.clip(m[old].mean() / m[on].mean(), 0, 1))
        x = [month(r - f * t) for r, t, _ in Z]
        o.append(dict(形=nm, **q, 割り引き=c, 割り引き十二月=np.median([stab(np.r_[red(v[120:215], c), v[215]]) for v in x]), 十二月=100 * np.median([v[215] for v in x])))
    add("ストップ安で寄った朝は、次の日の寄りで売る")
    W.N[:] = keep
    add("そのまま（費用ゼロ）")
    add("そのまま（1ティック不利）", 1)
    for lim in (1e7, 3e7):
        globals()["group"] = lambda k, rank=RANK, tmax=TMAX, lim=lim: (lambda P: P[size(k)[P] >= lim])(g0(k, rank, tmax))
        add(f"1日の売買代金が{lim / 1e4:,.0f}万円より少ない銘柄を外す")
    T = pd.DataFrame(o).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "more.csv"))
    print("ストップ安で寄った朝（全部の銘柄）", int(hit.sum()))
    print(T.round(2).T.to_string())


def auction():
    """1分足（最初の値がある分の出来高＝寄りから5分）と、日足の出来高 − 15時24分までの合計（＝引け）。
    Yahoo の1分足は、ときどき「その日のそこまでの合計」が1分に丸ごと入るので、それまでの合計以上の分は合計の置き換えとみなす"""
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for f in sorted(os.listdir(ARG[3])):
        r = json.load(open(os.path.join(ARG[3], f)))["chart"]["result"][0]
        q, ts = r["indicators"]["quote"][0], np.array(r["timestamp"]) + 32400
        one = np.unique(ts, return_index=True)[1]
        z = np.load(os.path.join(ARG[4], f[:4] + ".npz"))
        day = {int(a): (b, c) for a, b, c in zip(z["t"], z["v"][4], z["v"][3])}
        for k in np.unique(ts // 86400):
            i = [a for a in one if ts[a] // 86400 == k and q["open"][a] is not None and ts[a] % 86400 < 15.45 * 3600]
            if len(i) < 5 or int(k) not in day:
                continue
            v = [q["volume"][a] or 0 for a in i]
            tot = 0
            for n, w in enumerate(v):
                tot = w if n >= 10 and w >= .98 * tot else tot + w
            if v[0] > 0 and tot <= day[int(k)][0]:
                rows.append(dict(銘柄=f[:4], 日=str(np.datetime64(int(k), "D")), 値段=day[int(k)][1], 一日=day[int(k)][0], 寄りから5分=v[0], 引け=day[int(k)][0] - tot))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "auction.csv"), index=False)
    g = T.groupby("銘柄").median(numeric_only=True)
    g["百株が寄り5分の何%"], g["百株が引けの何%"] = 1e4 / g.寄りから5分, 1e4 / g.引け
    now = set(open(ARG[5]).read().split()) if len(ARG) > 5 else set()
    g["いまの組"] = [str(a) in now for a in g.index]
    print(g.round(1).to_string(), "\n真ん中：", g.drop(columns="いまの組").median().round(1).to_dict(), "\nいまの組の真ん中：", g[g.いまの組].drop(columns="いまの組").median().round(1).to_dict(), "　日数", len(T))


if __name__ == "__main__":
    dict(check=check, run=run, more=more, auction=auction)[CMD]()
