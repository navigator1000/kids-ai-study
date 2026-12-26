#!/usr/bin/env python3
"""いまの式を、まだ一度も見ていない2002〜2009年（下げ相場が2回ある）に当てる（第247部、2026-12-26）。計画書 research/two_crashes.md。

使い方（<昔> は新しく取る日足の置き場、<今> は2008年からの日足の置き場）
  python3 -I -W ignore project/tools/sy_lab.py get  <今> <昔>                              2000年1月〜2011年6月の日足を取る（分割は <今> の一覧も合わせる）
  python3 -I -W ignore project/tools/sy_lab.py clean <昔> <直した昔>                       祝日なのに少しだけ行がある日を落とす
  python3 -I -W ignore project/tools/sy_lab.py look <昔> <書く場所>                        値段の質だけを見る（成績は出さない）
  python3 -I -W ignore project/tools/sy_lab.py names <値段の置き場> <夜の式> <昼の式> <始まりの日> <最初の日> <最後の日> <csv>   道具の確かめ（選んだ銘柄だけを書く）
  python3 -I -W ignore project/tools/sy_lab.py run|crash <直した昔> <夜の式> <昼の式>        一覧を作り、成績を数える（run＝2002年1月〜2007年9月の判定、crash＝2007年10月〜2009年5月の参考）
  python3 -I -W ignore project/tools/sy_lab.py later <直した昔> <夜の式> <昼の式> <1日の売買代金の下限と上限、円>      後から足した確かめ
"""
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "two_crashes")
FROM, TO = 946684800, 1309478400                                         # 2000-01-01、2011-07-01（どちらも協定世界時）


def one(a):
    code, now, d = a
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.T?period1={FROM}&period2={TO}&interval=1d&events=div%2Csplit"
    for w in (0, 2, 6, 15):
        time.sleep(w)
        r = subprocess.run(["curl", "-s", "--compressed", "-m", "40", "-A", "Mozilla/5.0", url], capture_output=True).stdout
        try:
            x = json.loads(r)["chart"]
        except ValueError:
            continue
        if not x["result"]:
            return 0
        x = x["result"][0]
        if "timestamp" not in x:
            return 0
        q, m, e, D = x["indicators"]["quote"][0], x["meta"], x.get("events", {}), lambda s: (int(s) + 32400) // 86400
        v = np.array([[np.nan if z is None else z for z in q[k]] for k in ("open", "high", "low", "close", "volume")], np.float64)
        div = np.array([[D(z["date"]), z["amount"]] for z in e.get("dividends", {}).values()], np.float64).reshape(-1, 2)
        spl = {D(z["date"]): z["numerator"] / z["denominator"] for z in e.get("splits", {}).values()}
        f = os.path.join(now, code + ".npz")
        if os.path.exists(f):
            for t, r_ in np.load(f)["p"]:
                spl.setdefault(int(t), float(r_))                        # 2011年7月より後の分割も、当時の値段に戻すのに要る
        p = np.array(sorted(spl.items()), np.float64).reshape(-1, 2)
        np.savez(os.path.join(d, code + ".npz"), t=np.array([D(z) for z in x["timestamp"]], np.int32), v=v, d=div, p=p, kind=m.get("instrumentType", ""), name=m.get("longName") or m.get("shortName") or "")
        return 1
    return -1


def get():
    from concurrent.futures import ThreadPoolExecutor
    now, d = ARG
    os.makedirs(d, exist_ok=True)
    u = open(os.path.join(HERE, "..", "research", "form_d_start", "codes.txt")).read().split()
    u = sorted({*u, *(f[:-4] for f in os.listdir(now) if f.endswith(".npz"))} - {f[:-4] for f in os.listdir(d)})
    with ThreadPoolExecutor(8) as p:
        r = list(p.map(one, [(c, now, d) for c in u]))
    print("取れた", r.count(1), "　その頃は無い", r.count(0), "　返事が無い", r.count(-1), "／", len(u), f"　{time.time() - T0:.0f}秒")


def clean():
    """売買のあった銘柄が、前後60日の真ん中の6割に届かない日を、全銘柄から落とす"""
    from collections import Counter
    fs, n = sorted(os.listdir(ARG[0])), Counter()
    for f in fs:
        z = np.load(os.path.join(ARG[0], f))
        n.update(z["t"][np.nan_to_num(z["v"][4]) > 0].tolist())
    s = pd.Series(n).sort_index()
    bad = s.index[s < .6 * s.rolling(60, center=True, min_periods=20).median()].to_numpy()
    os.makedirs(ARG[1], exist_ok=True)
    for f in fs:
        z = np.load(os.path.join(ARG[0], f))
        k = ~np.isin(z["t"], bad)
        np.savez(os.path.join(ARG[1], f), t=z["t"][k], v=z["v"][:, k], d=z["d"], p=z["p"], kind=z["kind"], name=z["name"])
    print("落とした日", len(bad), "　2002年から：", [f"{np.datetime64(int(b), 'D')}（{s[b]}銘柄）" for b in bad if b >= 11688])


def tables(d, start="2000-01-01", need=200):
    """数え直しの道具 recount_mix.py を1字も変えずに読み、始まりの日の1か所だけを読み替えて動かす"""
    src = open(os.path.join(HERE, "recount_mix.py")).read()
    assert src.count('np.datetime64("2009-06-01")') == 1
    C = types.ModuleType("recount_mix")
    C.__file__ = os.path.join(HERE, "recount_mix.py")
    keep, sys.argv = sys.argv, ["x", d, "none", "none"]
    sys.modules["recount_mix"] = C
    src = src.replace('np.datetime64("2009-06-01")', f'np.datetime64("{start}")').replace(">= 200)", f">= {need})")      # need：240日のうち、値の分かる日が何日あれば範囲に入れるか（ふつうは200のまま）
    exec(compile(src, C.__file__, "exec"), C.__dict__)
    sys.argv = keep
    return C


def look():
    """値段の質：日ごとの、銘柄の数・始値が前の日の終値と同じ割合・始値と終値が同じ割合。成績は出さない"""
    C = tables(ARG[0])
    O, K = (np.full(C.shape, np.nan) for _ in range(2))
    for j, c in enumerate(C.code):
        _, t, v, _, _ = C.stock[c]
        k = np.isin(t, C.day) & (v[4] > 0)
        i = C.where[t[k]].to_numpy()
        O[i, j], K[i, j] = v[0][k], v[3][k]
    big = np.zeros(C.shape, bool)
    for i in range(60, len(C.day)):
        m = C.money[i - 60:i].mean(0)
        big[i, np.argsort(-m)[:500]] = True                              # 売買の多い500銘柄で見る（小さい銘柄は、もともと前の終値で寄ることが多い）
    prev = np.vstack([np.full(C.shape[1], np.nan), K[:-1]])
    ok = big & np.isfinite(O) & np.isfinite(prev)
    n = ok.sum(1)
    T = pd.DataFrame(dict(日=C.date.astype(str), 値段の付いた銘柄=(C.money > 0).sum(1), 見た銘柄=n, 前の終値と同じ=100 * (ok & (O == prev)).sum(1) / np.maximum(n, 1), 始値が無い=100 * (big & np.isfinite(K) & ~np.isfinite(O)).sum(1) / 500,
                          四つ同じ=100 * (big & (O == K)).sum(1) / np.maximum(n, 1)))
    os.makedirs(ARG[1], exist_ok=True)
    T.round(2).to_csv(os.path.join(ARG[1], "quality.csv"), index=False)
    T = T[T.見た銘柄 >= 100]
    y = T.日.str[:4] + np.where(T.日.str[5:7].astype(int) > 6, "後", "前")
    print(T.groupby(y).agg(日数=("日", "size"), 銘柄=("値段の付いた銘柄", "median"), 同じ_真ん中=("前の終値と同じ", "median"), 同じ_90点=("前の終値と同じ", lambda v: np.quantile(v, .9)), 同じ30超の日=("前の終値と同じ", lambda v: int((v > 30).sum())), 始値と終値が同じ=("四つ同じ", "median")).round(1).to_string())


def ready(need, first="2000-01-01"):
    """毎日の道具（form_e_list.py）と同じ部品を、昔の値段の上に組み立てる"""
    global C, L, E, D, JL
    C = tables(ARG[0], first, need)
    keep = sys.argv
    sys.argv = ["x", ARG[0]]
    import form_e_list as E                                              # noqa: E402
    L = E.L
    sys.argv = ["x", ARG[0]]
    import form_j_list as JL                                             # noqa: E402
    D = JL.L
    sys.argv = keep
    assert L.C is C and D.C is C and E.C is C


def raw():
    """その日の始値と、その前に売買のあった日の終値"""
    O, P = (np.full(C.shape, np.nan) for _ in range(2))
    for j, c in enumerate(C.code):
        _, t, v, _, _ = C.stock[c]
        k = np.isin(t, C.day) & (v[4] > 0)
        i = C.where[t[k]].to_numpy()
        O[i, j], P[i, j] = v[0][k], np.r_[np.nan, v[3][k][:-1]]
    return O, P


def blank():
    """2007年10月からの、始値が壊れている日：前の終値と同じ始値を「分からない」にする"""
    global LOST
    O, P = raw()
    LOST = np.zeros(C.shape, bool)
    for i in np.flatnonzero(C.date >= np.datetime64("2007-10-01")):
        big = np.argsort(-C.money[i - 60:i].mean(0))[:500]
        k = np.isfinite(O[i, big]) & np.isfinite(P[i, big])
        if k.sum() and (O[i, big] == P[i, big])[k].mean() > .2 and C.date[i] < np.datetime64("2009-06-01"):
            LOST[i] = O[i] == P[i]
    C.night[LOST], C.noon[LOST], D.OP[LOST] = np.nan, np.nan, np.nan     # 前の日からの動き（both）は正しいので、そのまま残す
    D.HEAD, D.TAIL = (D.HI - np.maximum(D.OP, D.CL)) / D.CL, (np.minimum(D.OP, D.CL) - D.LO) / D.CL
    for t in range(200, len(C.day) - 1):
        r = [q for q in range(t, max(t - 90, 0), -1) if D.week[q] == D.week[t + 1]][:12]
        w = C.noon[r]
        c = np.isfinite(w).sum(0)
        D.SAME[t] = np.where(c >= 8, np.nansum(w, 0) / np.maximum(c, 1), np.nan)


def marks(days):
    """営業日ごとの、点数 L（夜）と点数 H（昼）"""
    out = []
    for i in days:
        j = C.group(i)
        a = None
        if len(j) >= 50:
            X = L.numbers(i, j)[0].astype(np.float32)
            a = (j, (E.pos(X @ ZN["w"]) + E.pos(E.trees(ZN, X))) / 2)
        q, kind = D.circle(i)
        k = np.flatnonzero(kind == 0)
        b = None
        if len(k) >= 50:
            X = D.numbers(i, q)[0].astype(np.float32)
            b = (q[k], (E.pos((X @ ZD["w"])[k]) + E.pos(E.trees(ZD, X)[k])) / 2)
        out.append((i, a, b))
    return out


NIGHT, NOON = {5: (253_125, 2), 10: (295_312, 3)}, {5: 210_938, 10: 210_938}      # 銘柄の数 → お金（夜は、点数を平均する営業日も）
stab = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                     # noqa: E731
tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5                   # noqa: E731


def old_tick(y):
    """2008年より前の東証の呼び値（2,000円を超えると5円、3,000円を超えると10円）を、値段に対する割合で"""
    y = np.asarray(y, float)
    w = np.array([1, 5, 10, 50, 100, 1000, 10000.])[np.searchsorted([2000, 3000, 30000, 50000, 100000, 1000000], np.nan_to_num(y, nan=1.0), side="left")]
    return w / y


def trades(first, last, crash=False, keep=None):
    """営業日ごとの成績の表（買う日・売る日・夜と昼それぞれの、選んだ銘柄の平均・範囲の平均・円・1ティックの円）"""
    import multiprocessing as mp
    bz = [int(b) for b in C.business]
    lo = int(np.searchsorted(C.date[bz], np.datetime64(first))) - 4
    hi = int(np.searchsorted(C.date[bz], np.datetime64(last), side="right"))
    use = bz[max(lo, 0):hi]
    with mp.get_context("fork").Pool(4) as p:
        R = {i: (a, b) for q in p.map(marks, [use[k::16] for k in range(16)], chunksize=1) for i, a, b in q}
    S = np.full((len(use), len(C.code)), np.nan, np.float32)
    for k, i in enumerate(use):
        if R[i][0] is not None:
            S[k, R[i][0][0]] = R[i][0][1]
    rows, book, n = [], [], len(C.day)
    for k in range(3, len(use)):
        i, e = use[k], C.later.get(use[k])                               # i：計算した日、e：買う日
        if e is None or not (np.datetime64(first) <= C.date[e] <= np.datetime64(last)):
            continue
        s = C.later.get(e)
        o = dict(日=str(C.date[e]))
        P = E.circle(i + 1)
        P = P[np.isfinite(C.night[e, P]) | LOST[e, P]] if len(P) else P    # 朝に寄らなかった銘柄は買わない
        if keep is not None and len(P):
            P = P[keep(i, P)]                                            # 後から足した確かめ：銘柄をさらに絞る
        if len(P) >= 50 and s is not None:
            def sell(c):
                if LOST[s, c]:
                    return np.nan                                        # 売値が分からない
                f = next((x for x in range(e + 1, min(e + 11, n)) if np.isfinite(C.night[x, c])), None)
                return C.night[f, c] if f is not None else 0.0
            pool = np.nanmean([sell(c) for c in P])
            o.update(夜の範囲の銘柄=len(P), 夜の範囲=pool)
            for m, (put, d) in NIGHT.items():
                v = S[k - d + 1:k + 1][:, P]
                c = np.isfinite(v).sum(0)
                v = np.where(c > 0, np.nansum(v, 0) / np.maximum(c, 1), -9)
                w = P[np.argsort(-v, kind="stable")]
                g = np.array([sell(x) for x in w[:m]])
                y = np.minimum(np.floor(put / m / C.yen[i, w[:m]]), 99) * C.held[e, w[:m]]
                ok = np.isfinite(g) & np.isfinite(y)
                fill = m / max(ok.sum(), 1) if crash else 1.0              # 参考の期間だけ、分かる銘柄の平均で残りを埋める
                o.update({f"夜{m}": np.nanmean(g) if ok.any() else np.nan, f"夜{m}円": (g[ok] * y[ok]).sum() * fill, f"夜{m}刻み": (C.tick[e, w[:m]][ok] * y[ok]).sum() * fill, f"夜{m}昔の刻み": (old_tick(C.yen[e, w[:m]])[ok] * y[ok]).sum() * fill})
                if m == 5:
                    o["夜50"] = np.nanmean([sell(x) for x in w[:50]])
                    book += [(str(C.date[e]), "夜", C.code[x], float(a), float(b)) for x, a, b in zip(w[:5], g, y)]
        if R[i][1] is not None:
            q, h = R[i][1]
            if keep is not None:
                k_ = keep(i, q)
                q, h = q[k_], h[k_]
            g = C.noon[e, q]
            if np.isfinite(g).sum() >= 50:
                o.update(昼の範囲の銘柄=int(np.isfinite(g).sum()), 昼の範囲=np.nanmean(g))
                w = q[np.argsort(-h, kind="stable")]
                for m, put in NOON.items():
                    z, x = C.noon[e, w[:m]], w[:m]
                    y = np.minimum(np.floor(put / m / C.yen[i, x]), 99) * C.yen[i, x] * D.OP[e, x] / D.CL[i, x]
                    ok = np.isfinite(z) & np.isfinite(y)
                    fill = m / max(ok.sum(), 1) if crash else 1.0
                    o.update({f"昼{m}": np.nanmean(z) if ok.any() else np.nan, f"昼{m}円": (z[ok] * y[ok]).sum() * fill, f"昼{m}刻み": (C.tick[i, x][ok] * y[ok]).sum() * fill, f"昼{m}昔の刻み": (old_tick(C.yen[i, x])[ok] * y[ok]).sum() * fill})
                    if m == 5:
                        o["昼50"] = np.nanmean(C.noon[e, w[:50]])
                        book += [(str(C.date[e]), "昼", C.code[c], float(a), float(b)) for c, a, b in zip(x, z, y)]
        rows.append(o)
    return pd.DataFrame(rows), pd.DataFrame(book, columns=["買う日", "柱", "銘柄", "成績", "円"])


def report(T, name):
    """年ごとの選ぶ力と円。形 N5・N・D の日本株だけ"""
    y = T.日.str[:4]
    rows = []
    for lab, a, pool in (("夜の株 上位5", "夜5", "夜の範囲"), ("夜の株 上位10", "夜10", "夜の範囲"), ("夜の株 上位50", "夜50", "夜の範囲"), ("昼の株 上位5", "昼5", "昼の範囲"), ("昼の株 上位10", "昼10", "昼の範囲"), ("昼の株 上位50", "昼50", "昼の範囲")):
        v = 100 * (T[a] - T[pool]).dropna()
        rows.append(dict(柱=lab, 回数=len(v), 選ぶ力=v.mean(), t=tv(v), 範囲の平均=100 * T[pool].mean(), **{k: g.mean() for k, g in v.groupby(y[v.index])}))
    P = pd.DataFrame(rows)
    P.round(4).to_csv(os.path.join(OUT, f"power_{name}.csv"), index=False)
    print(P.round(3).to_string(index=False))
    F = {"N5": (T.夜5円, T.昼5円, T.夜5刻み + T.昼5刻み), "N": (T.夜10円, T.昼10円, T.夜10刻み + T.昼10刻み), "D": (T.夜10円, 0 * T.昼10円, T.夜10刻み)}
    G, months = [], {}
    for f, (a, b, c) in F.items():
        a, b, c = a.fillna(0), b.fillna(0), c.fillna(0)
        for lab, v in (("夜の株", a), ("昼の株", b), ("2本の合計", a + b), ("2本の合計・1ティック不利", a + b - c)):
            if f == "D" and lab in ("昼の株", "2本の合計"):
                continue
            m = v.groupby(T.日.str[:7]).sum()
            x = np.r_[0, np.cumsum(m)]
            G.append(dict(形=f, 柱=lab, 手堅さ=stab(m), 一年=12 * m.mean() / 1e4, 悪い月=m.min() / 1e4, 月末の落ち込み=(np.maximum.accumulate(x) - x).max() / 1e4, 悪い日=v.min() / 1e4, **{k: g.sum() / 1e4 for k, g in v.groupby(y)}))
            months[f"{f} {lab}"] = m
    G = pd.DataFrame(G)
    G.round(3).to_csv(os.path.join(OUT, f"yen_{name}.csv"), index=False)
    pd.DataFrame(months).round(0).to_csv(os.path.join(OUT, f"months_{name}.csv"))
    print(G.round(2).to_string(index=False))
    both = 100 * (T.夜の範囲.fillna(0) + T.昼の範囲.fillna(0)).groupby(y).sum()
    print("範囲の全銘柄の平均（夜と昼の合計、1年の%）", both.round(1).to_dict(), "　範囲の銘柄数", T.groupby(y)[["夜の範囲の銘柄", "昼の範囲の銘柄"]].median().astype(int).T.to_dict())
    return P.set_index("柱"), G.set_index(["形", "柱"]), both


def start(need, first="2000-01-01"):
    global ZN, ZD, LOST
    os.makedirs(OUT, exist_ok=True)
    ZN, ZD = dict(np.load(ARG[1])), dict(np.load(ARG[2]))
    ready(need, first)
    LOST = np.zeros(C.shape, bool)
    print(f"用意 {time.time() - T0:.0f}秒", flush=True)


def names():
    """道具の確かめ：選んだ銘柄だけを csv に書く（<値段の置き場> <夜の式> <昼の式> <始まりの日> <最初の日> <最後の日> <csv>）"""
    start(200, ARG[3])
    trades(ARG[4], ARG[5])[1].to_csv(ARG[6], index=False)
    print(f"{time.time() - T0:.0f}秒")


def run():
    start(200)
    T, B = trades("2002-01-01", "2007-09-28")
    B.to_csv(os.path.join(ARG[0], "..", "book_main.csv"), index=False)
    T.round(6).to_csv(os.path.join(OUT, "daily_main.csv"), index=False)
    P, G, both = report(T, "main")
    Y = [str(v) for v in range(2002, 2008)]
    n, d, a, w = P.loc["夜の株 上位5"], P.loc["昼の株 上位5"], G.loc[("N5", "2本の合計")], G.loc[("N5", "2本の合計・1ティック不利")]
    down = [v for v in Y if both[v] < 0] or [min(Y, key=lambda v: a[v])]
    U = [("1. 夜の株の選ぶ力がプラス、t が3以上、6年のうち5年以上プラス", n.選ぶ力 > 0 and n.t >= 3 and (n[Y] > 0).sum() >= 5, f"1晩 {n.選ぶ力:+.3f}%、t {n.t:.1f}、プラスの年 {(n[Y] > 0).sum()}"),
         ("2. 昼の株の選ぶ力がプラス、t が2以上、6年のうち5年以上プラス", d.選ぶ力 > 0 and d.t >= 2 and (d[Y] > 0).sum() >= 5, f"1日 {d.選ぶ力:+.3f}%、t {d.t:.1f}、プラスの年 {(d[Y] > 0).sum()}"),
         ("3. 範囲の平均がマイナスの年でも、形 N5 の日本株2本がプラス", all(a[v] > 0 for v in down), "、".join(f"{v}年 範囲{both[v]:+.1f}% → {a[v]:+.1f}万円" for v in down)),
         ("4. 月末の落ち込みが6.0万円に届かない", a.月末の落ち込み < 6.0, f"{a.月末の落ち込み:.1f}万円"),
         ("5. 1ティック不利でも合計がプラスで、マイナスの年が1年まで", w[Y].sum() > 0 and (w[Y] < 0).sum() <= 1, f"合計 {w[Y].sum():+.1f}万円、マイナスの年 {(w[Y] < 0).sum()}")]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in U:
        print("○" if v[1] else "×", v[0], "：", v[2])
    print(f"{time.time() - T0:.0f}秒")


def band(lo, hi, old):
    """範囲を、順位（501〜2000位）でなく1日の売買代金の幅で作る。old：当時の荒い呼び値で0.1%以下の銘柄だけ"""
    def size(e, n0, n1):
        enough = (np.isfinite(C.night[e - 240:e]).sum(0) >= 200) & (np.isfinite(C.noon[e - 240:e]).sum(0) >= 200)
        v = C.turn[e - 60:e]
        k = np.isfinite(v).sum(0)
        return np.where(enough & (k >= 50), np.nansum(v, 0) / np.maximum(k, 1), -1)

    def fine(e, j):
        t, y = np.nan_to_num(C.tick[e - 1, j]), np.nan_to_num(C.yen[e - 1, j], nan=1e9)
        ok = (t > 0) & (t <= .001 * (1 + 1e-6)) & (y <= 16_875)
        return ok & (old_tick(y) <= .001 * (1 + 1e-6)) if old else ok

    def circle(e):
        z = size(e, 0, 0)
        j = np.argsort(-z, kind="stable")
        j = j[(z[j] >= lo) & (z[j] <= hi)]
        return j[fine(e, j)]

    def group(i):
        j = circle(i)
        return j[np.isfinite(C.night[i, j])]

    def day(i):
        z = size(i + 1, 0, 0)
        j = np.argsort(-z, kind="stable")
        j = j[z[j] >= lo]
        ok = np.isfinite(C.both[i, j]) & (C.money[i, j] > 0) & (np.nan_to_num(C.tick[i, j], nan=1) <= .002 * (1 + 1e-6))
        j = j[ok]
        return j, np.where((z[j] <= hi) & fine(i + 1, j), 0, 9)
    C.group, E.circle, D.circle = group, circle, day


def later():
    """後から足した確かめ（判定は変えない）：当時の荒い呼び値、いまと同じ売買代金の幅の銘柄だけ"""
    start(200)
    lo, hi = float(ARG[3]), float(ARG[4])
    keep0 = C.group, E.circle, D.circle
    rows = []
    for nm, w, old in (("そのまま（501〜2000位）", None, False), (f"1日の売買代金が{lo / 1e4:,.0f}万〜{hi / 1e8:.1f}億円", 1, False), ("同じ幅で、当時の呼び値で0.1%以下だけ", 1, True)):
        C.group, E.circle, D.circle = keep0
        if w:
            band(lo, hi, old)
        T, B = trades("2002-01-01", "2007-09-28")
        T.round(6).to_csv(os.path.join(OUT, f"daily_later_{len(rows) // 2}.csv"), index=False)
        y = T.日.str[:4]
        for lab, a, pool in (("夜", "夜5", "夜の範囲"), ("昼", "昼5", "昼の範囲")):
            v = 100 * (T[a] - T[pool]).dropna()
            m, c = T[a + "円"].fillna(0), T[a + "昔の刻み"].fillna(0)
            k = v.groupby(y[v.index]).mean()
            z = (m - c).groupby(T.日.str[:7]).sum()
            rows.append(dict(範囲の作り方=nm, 柱=lab, 日数=len(v), 範囲の銘柄=T[lab + "の範囲の銘柄"].median(), 範囲の平均=100 * T[pool].mean(), 選ぶ力=v.mean(), t=tv(v), **{f"選ぶ力{q}": k.get(q, np.nan) for q in map(str, range(2002, 2008))}, 一年の万円=m.sum() / 5.75 / 1e4,
                             当時の1ティック不利=(m - c).sum() / 5.75 / 1e4, 不利の手堅さ=stab(z), **{f"円{q}": g.sum() / 1e4 for q, g in m.groupby(y)}))
        print(pd.DataFrame(rows[-2:]).round(3).T.to_string(), f"　{time.time() - T0:.0f}秒", flush=True)
    pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT, "later.csv"), index=False)


def crash():
    start(100)
    blank()
    k = (C.date >= np.datetime64("2007-10-01")) & (C.date < np.datetime64("2009-06-01"))
    print("分からない始値の割合", round(float(LOST[k].sum() / (C.money[k] > 0).sum()), 3))
    T, B = trades("2007-10-01", "2009-05-29", crash=True)
    T.round(6).to_csv(os.path.join(OUT, "daily_crash.csv"), index=False)
    report(T, "crash")
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(get=get, clean=clean, look=look, names=names, run=run, later=later, crash=crash)[CMD]()
