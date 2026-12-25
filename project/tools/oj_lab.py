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
LISTED = True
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


RANK = {}


def order(k):
    """k 日目の引けの前に分かる、直前60日の売買代金の順位（不動産投信は除く）"""
    if k not in RANK:
        v = np.nan_to_num(K.back(k, "V", 60, 50))
        v[np.isin(K.CODE.astype(int), list(K.REIT))] = 0
        i = np.argsort(-v, kind="stable")
        RANK[k] = i[v[i] > 0]
    return RANK[k]


def avg(a, b, top=(0, 2000)):
    P = order(a)[top[0]:top[1]]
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
    P = np.asarray(order(b)[top[0]:top[1]], int)
    P = P[MEM[m - 12][P] & T.CANBUY[b, P] & np.isfinite(TR[b, P])]
    if LISTED:                                                           # 1年前にはもう上場していた銘柄だけ（1回目の計算の後に足した直し。上場前の配当の記録が2件まじっていた）
        P = P[np.isfinite(T.C[max(EV[m - 12] - 20, 0):EV[m - 12] + 1, P]).sum(0) >= 10]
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


def play(L, kind, U, m0, m1, one=None, times=0.0, top=(0, 2000), rng=None, book=None, n=None, late=0, early=0):
    """月 m0〜m1 に権利日が来る組。日ごとの成績（one があれば円、なければ割合）と、組ごとの「平均との差」。late：買いが遅れる日数、early：売りを早める日数"""
    D, n = len(W.DAY), n or NUM[L]
    r, ex = np.zeros(D), []
    for m in range(m0, m1 + 1):
        if m not in EV or m - L not in EV:
            continue
        P, b = cand(m, L, one, top)
        s = score(m, L, P, U, kind) if len(P) else P
        P = P[np.isfinite(s)] if len(P) else P
        if len(P) < n:
            continue
        s = s[np.isfinite(s)]
        j = rng.choice(P, n, replace=False) if rng is not None else P[np.argsort(-s, kind="stable")[:n]]
        e, b = min(EV[m] - early, D - 1), b + late
        if b >= D - 1 or e <= b:
            continue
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


def run():
    os.makedirs(OUT, exist_ok=True)
    load()
    J = json.load(open(os.path.join(OUT, "pick.json")))
    L, kind = J["L"], J["kind"]
    U = runup(L)
    a, b, last = 120, 214, max(m for m in EV if m - L in EV and EV[m - L] < len(W.DAY))
    bk = []
    r0, x = play(L, kind, U, 48, last, book=bk)
    r2, _ = play(L, kind, U, 48, last, times=2.0)
    m0, m2 = Q.month(r0), Q.month(r2)
    x = x[(x.月 >= a) & (x.月 <= b)]
    five = lambda v: dict(二〇一九年から=stab(v[120:215]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 二〇一三から一八年=stab(v[48:120]))      # noqa: E731
    F0, F2 = five(m0), five(m2)
    print(pd.DataFrame({"費用なし": F0, "往復2ティックの後": F2}).round(2).T.to_string())
    print("組ごとの、平均との差", r4(100 * x.差.mean(), 3), "%　t", r4(tval(x.差)), "　候補の数", x.候補の数.min(), "〜", x.候補の数.max(), "　1年の成績（費用の後）", r4(100 * m2[120:215].mean() * 12, 1), "%")
    yr = pd.DataFrame(dict(年=range(2013, 2027), 成績=[100 * m2[12 * (y - 2009):12 * (y - 2009) + 12].sum() for y in range(2013, 2027)]))
    yr.round(1).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print("年ごと（%）", dict(zip(yr.年, yr.成績.round(1))))
    rng = np.random.default_rng(150)
    fake = [stab(Q.month(play(L, kind, U, a - 0, b, rng=rng)[0])[120:215]) for _ in range(300)]
    p95 = float(np.quantile(fake, .95))
    sm = {}
    for q, (c, d) in {"2013〜18年": (48, 119), "2019年から": (a, b), "全部": (48, b)}.items():
        _, y = play(L, kind, U, c, d, top=(2000, 3000))
        sm[q] = dict(組の数=len(y), 平均との差=100 * y.差.mean(), t=tval(y.差))
    print("見ていない小さい銘柄（2001〜3000位）\n", pd.DataFrame(sm).T.round(2).to_string())
    pd.DataFrame(sm).T.round(3).to_csv(os.path.join(OUT, "small.csv"), index_label="期間")
    H, dr = np.load(ARG[1]), F.draws()
    n = NUM[L] * L
    cut = min(float(np.clip(m2[48:120].mean() / m2[120:215].mean(), 0, 1)) if m2[120:215].mean() > 0 else 0.0, CAP)

    def yen(pot, times=2.0):
        r, _ = play(L, kind, U, 48, last, one=pot / n, times=times)
        return np.tile(Q.month(r), (HOLD, 1)), cut
    night = lambda pot: np.array([Q.month(R.series(o, lots=pot)[0]) for o in range(HOLD)])      # noqa: E731
    w4, w5 = dict(s=.75, g=.75, t=.75), dict(s=.6, g=.6, t=.6)
    N4, N5 = night(R.PUT), night(135_000)
    T4 = [("いまの1位（国内だけの形）", None, []), ("いまの1位＋権利日の前（4等分）", w4, [yen(R.PUT)]), ("第118部の候補（夜だけの日本株、4等分）", w4, [(N4, .748)]), ("第118部の候補＋権利日の前（5等分）", w5, [(N5, .748), yen(135_000)]),
          ("参考：夜だけの日本株の代わりに、S&P500 を外して足す", dict(s=0, g=.75, t=.75), [(N4, .748), yen(R.PUT)])]
    res = {nm: (Q.total(H, w, q, dr) if q else F.home(H, dr=dr)) for nm, w, q in T4}
    O = pd.DataFrame(res).T
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"), index_label="形")
    print("割り引き", r4(cut), "\n" + O.round(2).to_string())
    y = yen(R.PUT)[0][0]
    print("16.9万円の時の1年の円（2019年から）", r4(y[120:215].mean() * 12, 0), "　いちばん悪い月", r4(y[120:215].min(), 0), "　12月（23日まで）", r4(y[215], 0), "　夜だけの日本株との月の相関", r4(np.corrcoef(y[120:215], N4.mean(0)[120:215])[0, 1]), "　S&P500 との相関", r4(np.corrcoef(y[120:215], H["s"][0][108:])[0, 1]))
    pd.DataFrame([dict(権利の月=str(np.datetime64("2009-01") + m), 買う日=str(W.DAY[c]), 銘柄="・".join(f"{K.CODE[i]} {K.NAME[i]}（{T.Y[c, i]:,.0f}円、1年前の配当の利回り{100 * DIV[m - 12][i] / T.C[c, i]:.1f}%）" for i in j)) for m, c, j in bk[-6:]]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    p, q, t = res["いまの1位＋権利日の前（4等分）"], res["第118部の候補＋権利日の前（5等分）"], tval(x.差)
    G = [("1. 平均との差の t が2以上", t >= 2, f"{r4(100 * x.差.mean())}%・t {r4(t)}"),
         ("2. それだけで1.0以上、21〜23年・24〜26年が0.5以上（往復2ティックの後）", F2["二〇一九年から"] >= 1 and min(F2["二一から二三年"], F2["二四から二六年"]) >= .5, "・".join(r4(F2[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年"))),
         ("3. くじ300通りの95%点より高い", F0["二〇一九年から"] > p95, f"{r4(F0['二〇一九年から'])}（95%点 {r4(p95)}、真ん中 {r4(np.median(fake))}）"),
         ("4. いまの1位に足して、1.887以上・窓2.88以上・2019年から3.02以上", p["割り引き十二月"] >= 1.887 and p["一位の窓"] >= 2.88 and p["二〇一九年から"] >= 3.02, "・".join(r4(p[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))),
         ("5. 第118部の候補に足して、2.32以上・窓3.38以上", q["割り引き十二月"] >= 2.32 and round(q["一位の窓"], 2) >= 3.38, "・".join(r4(q[k]) for k in ("割り引き十二月", "一位の窓"))),
         ("6. 見ていない小さい銘柄でも、平均との差の t が2以上（2013〜2026年）", sm["全部"]["t"] >= 2, f"{r4(sm['全部']['平均との差'])}%・t {r4(sm['全部']['t'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


def more():
    """後から足した確かめ（判定には使わない）"""
    os.makedirs(OUT, exist_ok=True)
    load()
    J = json.load(open(os.path.join(OUT, "pick.json")))
    L, kind = J["L"], J["kind"]
    rows = []

    def line(nm, LL, k, **kw):
        U = runup(LL) if k == "h" else {}
        r, x = play(LL, k, U, 48, 217, times=2.0, **kw)
        v = Q.month(r)
        o, w = x[(x.月 >= 48) & (x.月 < 120)], x[(x.月 >= 120) & (x.月 <= 214)]
        rows.append(dict(形=nm, 差_一八年まで=100 * o.差.mean(), t_一八年まで=tval(o.差), 差_一九年から=100 * w.差.mean(), t_一九年から=tval(w.差), 安定度_一八年まで=stab(v[48:120]), 安定度_一九年から=stab(v[120:215]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215])))
    line("決めた形（3か月前・利回り・3銘柄ずつ）", L, kind)
    line("買いが1日遅れる", L, kind, late=1)
    line("売りを1日早める", L, kind, early=1)
    line("買いが5日遅れ、売りを5日早める", L, kind, late=5, early=5)
    for n in (2, 4, 5, 10):
        line(f"{n}銘柄ずつ", L, kind, n=n)
    line("2か月前に買う（5銘柄ずつ）", 2, kind)
    line("1か月前に買う（10銘柄）", 1, kind)
    for a, b in ((0, 500), (500, 1000), (1000, 2000)):
        line(f"売買代金{a + 1}〜{b}位だけ（その範囲の平均と比べる）", L, kind, top=(a, b))
    # 権利日の「前」だからなのか、利回りが高いだけなのか：同じ選び方で、権利日の後の3か月を持つ
    for nm, (x0, x1) in {"権利日の後の3か月（同じ銘柄の選び方）": (0, 3)}.items():
        g, D = [], len(W.DAY)
        for m in range(48, 215):
            if m + x1 not in EV or EV[m] >= D - 1:
                continue
            P = np.asarray(order(EV[m])[:2000], int)
            P = P[MEM[m][P] & T.CANBUY[EV[m], P]]
            if len(P) < 3:
                continue
            s_ = DIV[m][P] / T.C[EV[m], P]
            j = P[np.argsort(-s_, kind="stable")[:3]]
            b, e = EV[m] + 1, min(EV[m + x1], D - 1)
            if e > b:
                g.append((m, float(np.mean(ret(b, e)[j])) - avg(b, e)))
        g = pd.DataFrame(g, columns=["月", "差"])
        o, w = g[g.月 < 120], g[g.月 >= 120]
        rows.append(dict(形=nm, 差_一八年まで=100 * o.差.mean(), t_一八年まで=tval(o.差), 差_一九年から=100 * w.差.mean(), t_一九年から=tval(w.差)))
    A = pd.DataFrame(rows).set_index("形")
    A.round(3).to_csv(os.path.join(OUT, "more.csv"))
    print(A.round(2).to_string())


if __name__ == "__main__":
    dict(look=look, run=run, more=more)[CMD]()
