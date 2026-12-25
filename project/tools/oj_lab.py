#!/usr/bin/env python3
"""権利日の前に、いつも上がる銘柄を先に買う（第150部、2026-12-25）。計画書 research/before_record.md。

使い方
  python3 -I -W ignore project/tools/oj_lab.py look|run <kn の npz> <sv の npz> <kw の npz>
    look：2018年12月までの数字だけ（探す段階）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import kt_lab as T                                                       # noqa: E402
import ns_lab as Q                                                       # noqa: E402
F, R, W, K, stab, r4, HOLD = Q.F, Q.R, Q.W, Q.K, Q.stab, Q.r4, Q.HOLD
OUT = os.path.join(HERE, "..", "research", "before_record")
NUM = {1: 10, 2: 5, 3: 3}                                                 # L か月先を買う時の、1組の銘柄の数
YEARS, LEAST, CAP = 5, 4, .75
HOLI = ["2026-12-31", "2027-01-01", "2027-01-11", "2027-02-11", "2027-02-23", "2027-03-22"]   # データの後の、東証の休み（年末年始・祝日）


def load():
    """EV：月ごとの権利付き最終日の番号（2009年1月＝0）、MEM[月]：その月末の権利で配当を出した銘柄、DIV[月]：配当"""
    global EV, MEM, DIV, TR, DAYS
    T.load()
    W.DEEP = 3000
    R.load()
    W.DEEP = 3000
    TR = T.TR
    n = len(W.DAY)
    more = np.array([d for d in np.arange(W.DAY[-1] + 1, np.datetime64("2027-04-01")) if np.is_busday(d) and str(d) not in HOLI], "datetime64[D]")
    DAYS = np.r_[W.DAY.astype("datetime64[D]"), more]
    mo = (DAYS.astype("datetime64[M]").astype(int) - 39 * 12)
    EV, MEM, DIV = {}, {}, {}
    pay = T.D > 0
    odd = 0
    for m in range(-12, mo.max()):
        i = np.flatnonzero(mo == m)
        if not len(i):
            continue
        lag = 2 if DAYS[i[-1]] < np.datetime64("2019-07-16") else 1       # 配当落ちは、権利確定日（月の最後の営業日）の2営業日前（2019年7月からは1営業日前）
        ex = i[-1] - lag
        if ex < n:
            tail = i[-6:][i[-6:] < n]
            c = pay[tail].sum(1)
            if c.sum() >= 10 and tail[int(np.argmax(c))] != ex:
                odd += 1
                ex = int(tail[int(np.argmax(c))])                         # 暦の決まりと合わない月は、いちばん多かった日
            MEM[m], DIV[m] = pay[ex], T.D[ex]
        EV[m] = ex - 1
    print("権利の日", len(EV), "　暦の決まりと違った月", odd, "　配当落ちの銘柄の数（2015年）", [int(MEM[72 + q].sum()) for q in range(12)])


def ret(a, b):
    """番号 a の引け → b の引け（データの終わりまで）"""
    return TR[min(b, len(TR) - 1)] / TR[a] - 1


def avg(a, b, top=(0, 2000)):
    P = W.ORD[a][top[0]:top[1]] if len(W.ORD[a]) > top[0] else W.ORD[a][:0]
    return float(np.nanmean(ret(a, b)[P])) if len(P) else 0.0


def runup(L):
    """月ごとの、権利日の前 L か月の「上がり − 平均」（配当を出した銘柄だけ、ほかは欠け）"""
    U = {}
    for m, e in EV.items():
        if m in MEM and m - L in EV and EV[m - L] >= 60 and e < len(TR):
            u = ret(EV[m - L], e) - avg(EV[m - L], e)
            U[m] = np.where(MEM[m] & np.isfinite(u), np.clip(u, -.6, .6), np.nan)
    return U


def cand(m, L, one, top):
    """買う日の候補。one：1銘柄に使う円（None なら株価の上限なし）"""
    b = EV[m - L]
    if m - 12 not in MEM or b >= len(W.DAY):
        return np.zeros(0, int), b
    P = np.asarray(W.ORD[b][top[0]:top[1]], int)
    P = P[MEM[m - 12][P] & T.CANBUY[b, P] & np.isfinite(TR[b, P])]
    if one:
        P = P[np.nan_to_num(T.Y[b, P], nan=1e9) <= one]
    return P, b


def score(m, L, P, U, kind):
    b = EV[m - L]
    if kind == "y":
        return DIV[m - 12][P] / T.C[b, P]
    h = np.array([U[q][P] for q in U if m - 12 * YEARS <= q < m and EV[q] <= b])
    if not len(h):
        return np.full(len(P), np.nan)
    n = np.isfinite(h).sum(0)
    with np.errstate(all="ignore"):
        t = np.nanmean(h, 0) / np.maximum(np.nanstd(h, 0, ddof=1), .01) * n ** .5
    return np.where(n >= LEAST, t, np.nan)


def play(L, kind, U, m0, m1, one=None, times=0.0, top=(0, 2000), rng=None, book=None):
    """月 m0〜m1 に権利日が来る組。日ごとの成績（one があれば円、なければ割合）と、組ごとの「平均との差」"""
    D, n = len(W.DAY), NUM[L]
    r, ex = np.zeros(D), []
    for m in range(m0, m1 + 1):
        if m not in EV or m - L not in EV:
            continue
        P, b = cand(m, L, one, top)
        s = score(m, L, P, U, "h" if rng is not None else kind) if len(P) else P
        P = P[np.isfinite(s)] if len(P) else P
        if len(P) < n:
            continue
        s = s[np.isfinite(s)]
        j = rng.choice(P, n, replace=False) if rng is not None else P[np.argsort(-s, kind="stable")[:n]]
        e = min(EV[m], D - 1)
        d = np.arange(b + 1, e + 1)
        g = TR[d][:, j] / TR[b, j]
        g = np.nan_to_num(np.diff(np.vstack([np.ones(n), g]), axis=0))
        tick = np.nan_to_num(W.TICK[b, j])
        if one:
            y = np.floor(one / T.Y[b, j]).clip(1, 99) * T.Y[b, j]
            r[d] += g @ y
            r[b + 1] -= times * (tick * y).sum()
        else:
            r[d] += g.sum(1) / (n * L)
            r[b + 1] -= times * tick.sum() / (n * L)
        ex.append((m, float(np.mean(ret(b, e)[j])) - avg(b, e, top), len(P)))
        if book is not None:
            book.append((m, b, j))
    return r, pd.DataFrame(ex, columns=["月", "差", "候補の数"])


def tval(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5)


def look():
    os.makedirs(OUT, exist_ok=True)
    load()
    a, b = 48, 119                                                        # 2013年1月〜2018年12月に権利日が来る組
    rows = []
    for L in NUM:
        U = runup(L)
        for kind in "hy":
            r, x = play(L, kind, U, a, b)
            r1, _ = play(L, kind, U, a, b, times=2.0)
            m = Q.month(r1)[a:b + 1]
            rows.append(dict(L=L, 点数=kind, 組の数=len(x), 候補の数の真ん中=x.候補の数.median(), 平均との差=100 * x.差.mean(), 差のt=tval(x.差), 差の安定度=x.差.mean() / x.差.std(ddof=1) * 12 ** .5, 費用の後の安定度=stab(m), 一年の成績=100 * m.mean() * 12))
        g = [(m, np.nanmean(U[m])) for m in U if a <= m <= b]
        rows.append(dict(L=L, 点数="（配当を出す銘柄ぜんぶ）", 組の数=len(g), 平均との差=100 * np.mean([v for _, v in g]), 差のt=tval([v for _, v in g])))
    A = pd.DataFrame(rows)
    A.round(3).to_csv(os.path.join(OUT, "look_2013_2018.csv"), index=False)
    print(A.round(2).to_string(index=False))
    q = A[A.点数.isin(["h", "y"])]
    q = q.loc[q.差の安定度.idxmax()]
    ok = q.差のt >= 1
    json.dump(dict(L=int(q.L), kind=q.点数, go=bool(ok)), open(os.path.join(OUT, "pick.json"), "w"))
    print("選んだ形：", f"{int(q.L)}か月先・点数 {q.点数}" if ok else "なし（差の t が1.0に届かない）")


if __name__ == "__main__":
    dict(look=look)[CMD]()
