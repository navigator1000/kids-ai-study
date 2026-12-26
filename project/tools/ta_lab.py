#!/usr/bin/env python3
"""週末版（一覧は週に1回）を、見ていない2002〜2007年に当てる（第249部、2026-12-27）。計画書 research/week_old.md。値段の表と式の計算は sy_lab.py（第247部）の部品をそのまま使う。

使い方
  python3 -I -W ignore project/tools/ta_lab.py run|crash <直した昔の日足> <夜の式> <昼の式>                            2002年1月〜2007年9月の判定／2007年10月〜2008年12月の参考
  python3 -I -W ignore project/tools/ta_lab.py names <日足の置き場> <夜の式> <昼の式> <始まりの日> <最初> <最後> <csv>     道具の確かめ：週末版の一覧だけを書く
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
sys.argv = ["x", "run", *ARG]
import sy_lab as Y                                                       # noqa: E402
OUT = os.path.join(HERE, "..", "research", "week_old")
NAME = {-1: "夕方版（毎日）", 4: "週末版（金曜）", 0: "月曜に作る", 1: "火曜に作る", 2: "水曜に作る", 3: "木曜に作る"}


def score(use):
    """営業日ごとの、点数 L（銘柄の表）と点数 H（銘柄の並び）"""
    import multiprocessing as mp
    with mp.get_context("fork").Pool(4) as p:
        R = {i: (a, b) for q in p.map(Y.marks, [use[k::16] for k in range(16)], chunksize=1) for i, a, b in q}
    S = np.full((len(use), len(Y.C.code)), np.nan, np.float32)
    for k, i in enumerate(use):
        if R[i][0] is not None:
            S[k, R[i][0][0]] = R[i][0][1]
    return S, [R[i][1] for i in use]


def picks(k, use, S, H, m):
    """use[k] の夕方に作る一覧（夜の株 m、昼の株 m）。けさの寄りは、まだ分からない"""
    i, (_, d) = use[k], Y.NIGHT[m]
    P = Y.E.circle(i + 1)
    night = noon = np.zeros(0, int)
    if len(P) >= 50:
        v = S[k - d + 1:k + 1][:, P]
        c = np.isfinite(v).sum(0)
        night = P[np.argsort(-np.where(c > 0, np.nansum(v, 0) / np.maximum(c, 1), -9), kind="stable")[:m]]
    if H[k] is not None:
        noon = H[k][0][np.argsort(-H[k][1], kind="stable")[:m]]
    return P, night, noon


def period(day, w):
    """一覧を作る曜日 w（月0〜金4）の次の日から始まる週の番号。1970-01-01 は木曜"""
    return (int(day.astype("datetime64[D]").astype(int)) + 3 - (w + 1)) // 7


def price(i, e, a):
    """一覧を作った日 i に決めた株の、買う日 e の1株の値段。昔のデータには、ある日を境に値段の尺度が約1,000倍ずれている銘柄がある（4813、2004-04-05）。
    1週間で3倍を超えて大きくなった時は、一覧を作った日の値段のまま数える（2026-12-27、1回目の数え方の後に足した直し。5本の線の数字は変わらない）"""
    h, q = Y.C.held[e, a], Y.C.yen[i, a]
    return np.where(h > 3 * q, q, h)


def play(use, S, H, w, first, last, crash=False):
    C, D, E, LOST = Y.C, Y.D, Y.E, Y.LOST
    rows, n, memo, books = [], len(C.day), {}, []
    for k in range(3, len(use)):
        e = C.later.get(use[k])                                          # 買う日
        if e is None or not (np.datetime64(first) <= C.date[e] <= np.datetime64(last)):
            continue
        q = k
        if w >= 0:                                                       # 前の週の、最後の営業日の夕方に作った一覧
            while q >= 3 and period(C.date[use[q]], w) == period(C.date[e], w):
                q -= 1
            if q < 3:
                continue
        i, s, o = use[q], C.later.get(e), dict(日=str(C.date[e]))

        def sell(c):
            if LOST[s, c]:
                return np.nan
            f = next((x for x in range(e + 1, min(e + 11, n)) if np.isfinite(C.night[x, c])), None)
            return C.night[f, c] if f is not None else 0.0
        for m in (5, 10):
            if (q, m) not in memo:
                memo[q, m] = picks(q, use, S, H, m)
            P, a, b = memo[q, m]
            if m == 5:                                                   # 範囲の平均：その日の範囲の全銘柄（夜は買う日に寄った銘柄）
                G = E.circle(use[k] + 1)
                G = G[np.isfinite(C.night[e, G]) | LOST[e, G]] if len(G) else G
                o["夜の範囲"] = np.nanmean([sell(c) for c in G]) if len(G) >= 50 and s is not None else np.nan
                g = C.noon[e, H[k][0]] if H[k] is not None else np.zeros(0)
                o["昼の範囲"] = np.nanmean(g) if np.isfinite(g).sum() >= 50 else np.nan
                books += [(str(C.date[e]), "夜", str(C.date[i]), C.code[c]) for c in a] + [(str(C.date[e]), "昼", str(C.date[i]), C.code[c]) for c in b]
            if len(a) and s is not None:
                here = np.isfinite(C.night[e, a]) | LOST[e, a]            # けさ寄った銘柄だけ
                g = np.array([sell(c) if h else np.nan for c, h in zip(a, here)])
                y = np.minimum(np.floor(Y.NIGHT[m][0] / m / C.yen[i, a]), 99) * price(i, e, a)
                ok = np.isfinite(g) & np.isfinite(y)
                fill = here.sum() / max(ok.sum(), 1) if crash else 1.0
                o.update({f"夜{m}": np.nanmean(g) if ok.any() else np.nan, f"夜{m}円": (g[ok] * y[ok]).sum() * fill, f"夜{m}刻み": (C.tick[e, a][ok] * y[ok]).sum() * fill, f"夜{m}寄らず": int((~here).sum())})
            if len(b):
                z = C.noon[e, b]
                y = np.minimum(np.floor(Y.NOON[m] / m / C.yen[i, b]), 99) * C.yen[i, b] * D.OP[e, b] / D.CL[i, b]
                ok = np.isfinite(z) & np.isfinite(y)
                fill = m / max(ok.sum(), 1) if crash and ok.any() else 1.0
                o.update({f"昼{m}": np.nanmean(z) if ok.any() else np.nan, f"昼{m}円": (z[ok] * y[ok]).sum() * fill, f"昼{m}刻み": (C.tick[i, b][ok] * y[ok]).sum() * fill})
        rows.append(o)
    return pd.DataFrame(rows), pd.DataFrame(books, columns=["買う日", "柱", "一覧を作った日", "銘柄"])


def days(first, last):
    bz = [int(b) for b in Y.C.business]
    lo = int(np.searchsorted(Y.C.date[bz], np.datetime64(first))) - 12
    return bz[max(lo, 0):int(np.searchsorted(Y.C.date[bz], np.datetime64(last), side="right"))]


def one(w):
    use, S, H, first, last, crash = JOB
    return play(use, S, H, w, first, last, crash)[0]


def count(first, last, tag, crash=False):
    use = days(first, last)
    S, H = score(use)
    print(f"点数まで {time.time() - T0:.0f}秒", flush=True)
    import multiprocessing as mp
    global JOB
    JOB, R = (use, S, H, first, last, crash), []
    with mp.get_context("fork").Pool(4) as p:
        T = dict(zip(NAME, p.map(one, NAME, chunksize=1)))
    for w, nm in NAME.items():
        t, y = T[w], T[w].日.str[:4]
        t.round(6).to_csv(os.path.join(OUT, f"daily_{tag}_{w + 1}.csv"), index=False)
        for m in (5, 10):
            a, b = 100 * (t[f"夜{m}"] - t.夜の範囲).dropna(), 100 * (t[f"昼{m}"] - t.昼の範囲).dropna()
            v, c = t[f"夜{m}円"].fillna(0), t[f"昼{m}円"].fillna(0)
            both, cost = v + c, t[f"夜{m}刻み"].fillna(0) + t[f"昼{m}刻み"].fillna(0)
            mo = both.groupby(t.日.str[:7]).sum()
            x = np.r_[0, np.cumsum(mo)]
            R.append(dict(版=nm, 銘柄=m, 夜の選ぶ力=a.mean(), 夜のt=Y.tv(a), 昼の選ぶ力=b.mean(), 昼のt=Y.tv(b), 夜の円=v.sum() / 1e4, 昼の円=c.sum() / 1e4, 合計=both.sum() / 1e4, 不利の合計=(both - cost).sum() / 1e4,
                          手堅さ=Y.stab(mo), 悪い月=mo.min() / 1e4, 月末の落ち込み=(np.maximum.accumulate(x) - x).max() / 1e4, 寄らず=100 * t[f"夜{m}寄らず"].mean() / m,
                          **{k: g.sum() / 1e4 for k, g in both.groupby(y)}, **{f"不利{k}": g.sum() / 1e4 for k, g in (both - cost).groupby(y)}, **{f"夜{k}": g.mean() for k, g in a.groupby(y[a.index])}, **{f"昼{k}": g.mean() for k, g in b.groupby(y[b.index])}))
    R = pd.DataFrame(R)
    R.round(4).to_csv(os.path.join(OUT, f"{tag}.csv"), index=False)
    print(R.set_index(["版", "銘柄"]).T.round(3).to_string())
    return R.set_index(["版", "銘柄"])


def run():
    os.makedirs(OUT, exist_ok=True)
    Y.start(200)
    R = count("2002-01-01", "2007-09-28", "main")
    e, w = R.loc[("夕方版（毎日）", 5)], R.loc[("週末版（金曜）", 5)]
    yr = [str(q) for q in range(2002, 2008)]
    five = {nm: R.loc[(nm, 5)].合計 / e.合計 for k, nm in NAME.items() if k >= 0}
    L = [("1. 夜：プラスで t 3以上、夕方版の60%以上", f"{w.夜の選ぶ力:+.3f}%（t {w.夜のt:.1f}）、夕方版の{100 * w.夜の選ぶ力 / e.夜の選ぶ力:.0f}%", w.夜の選ぶ力 > 0 and w.夜のt >= 3 and w.夜の選ぶ力 >= .6 * e.夜の選ぶ力),
         ("2. 昼：プラスで t 2以上", f"{w.昼の選ぶ力:+.3f}%（t {w.昼のt:.1f}）、夕方版の{100 * w.昼の選ぶ力 / e.昼の選ぶ力:.0f}%", w.昼の選ぶ力 > 0 and w.昼のt >= 2),
         ("3. 6年ともプラス", "・".join(f"{q} {w[q]:+.1f}" for q in yr), all(w[q] > 0 for q in yr)),
         ("4. 1ティック不利でも通しでプラス、マイナスの年は1年まで", f"通し {w.不利の合計:+.1f}万円、" + "・".join(f"{w['不利' + q]:+.1f}" for q in yr), w.不利の合計 > 0 and sum(w["不利" + q] <= 0 for q in yr) <= 1),
         ("5. どの曜日に作っても、夕方版の50%以上", "・".join(f"{k[:2]} {100 * v:.0f}%" for k, v in five.items()), min(five.values()) >= .5)]
    L = pd.DataFrame(L, columns=["線", "数字", "○か"])
    L["○か"] = L["○か"].map({True: "○", False: "×"})
    L.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(L.to_string(index=False), f"\n{time.time() - T0:.0f}秒")


def crash():
    os.makedirs(OUT, exist_ok=True)
    Y.start(100)
    Y.blank()
    count("2007-10-01", "2008-12-30", "crash", True)
    print(f"{time.time() - T0:.0f}秒")


def names():
    Y.start(200, ARG[3])
    use = days(ARG[4], ARG[5])
    S, H = score(use)
    play(use, S, H, 4, ARG[4], ARG[5])[1].to_csv(ARG[6], index=False)
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(run=run, crash=crash, names=names)[CMD]()
