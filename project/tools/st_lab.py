#!/usr/bin/env python3
"""始まりの時刻と選び直しの月を変えても、オススメの形が残るか（2026-12-21、計画書 research/start_time.md）。

値幅ブレイク（工夫なし、BTC と ETH）を、日本時間の0〜23時の24通りの始まりで回し、毎年の選び直しを1〜12月の12通りで行う。
1日2回は12時間はなれた12組。費用は Vantage の仕様どおり、スワップは、入った時刻から決済までにまたぐサーバーの0時の数で数える。

使い方：python3 -I -W ignore project/tools/st_lab.py <cache_bw> run
       python3 -I -W ignore project/tools/st_lab.py <cache_bw> fine   後から足した確かめ（判定は変えない）：始まりを15分きざみで動かす（fine.csv）、
         前半に良い時刻が後半でも良いか（persist.csv）、時刻も毎年1月に選ぶ（pick_time.csv）
       python3 -I -W ignore project/tools/st_lab.py <cache_bw> brute   計算の確かめ：くじで選んだ日の R を15分足から素朴に計算し直して比べる（brute.csv）
       python3 -I -W ignore project/tools/st_lab.py <cache_bw> risk   後から足した確かめ：1R の目安を、時刻12組（RB2-BE-1）と24の時刻（RB-BE-1）で数え直す（risk12.csv）
       python3 -I -W ignore project/tools/st_lab.py <cache_bw> shift   後から足した確かめ：前半と後半の順位の相関を、時刻の並びをずらした時と比べる（shift.csv）
       python3 -I -W ignore project/tools/st_lab.py <cache_bw> dash   ランキングのページに足す表のデータ（dash_outlook.json・dash_starttime.json）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sw_lab as SW  # noqa: E402  （読み込むと、L.base と TL.load が時刻で数えたスワップの形に替わる。下でさらに替える）

V, VS, TL, L, P, RK, VB, WL = SW.V, SW.VS, SW.TL, SW.L, SW.P, SW.RK, SW.VB, SW.WL
OUT = os.path.join(HERE, "..", "research", "start_time")
COINS, KI = SW.COINS, SW.KI
PAIRS = tuple((h, h + 12) for h in range(12))   # UTC の時。日本時間では9時と21時、10時と22時、…、20時と8時
KS = (1, 3, 5, 10)
REF = {"RB2-BE-1": 1.475, "RB-BE-1": 1.323}     # swap_time の「時刻で数えたスワップ」
BAR = pd.Timedelta(minutes=15)
STEPS = {"1か月ごと": 1, "3か月ごと": 3, "6か月ごと": 6, "12か月ごと": 12, "24か月ごと": 24, "選び直さない": 0}
_D15, CHECK = {}, []


def jst(h):
    return (h + 9) % 24


def d15(cache, a):
    if (cache, a) not in _D15:
        d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        _D15[(cache, a)] = d[~d.index.duplicated()].sort_index()
    return _D15[(cache, a)]


def bars_fast(cache, a, h, last):
    """two_lab.bars と同じもの（15分足を読み直さないだけ）。"""
    d = d15(cache, a).copy(deep=False)
    d.index = d.index - pd.Timedelta(hours=h)
    g = d.resample("1D")
    df = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last())).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df[(df.index >= "2017-01-01") & (df.index <= last)]


def nights(cache, a, h, f):
    """日ごと・k ごとに、買いが払うスワップの晩の数。入った15分足より後で、決済（24時間後）までに来るサーバーの0時を数える。
    15分足が90本そろわない日と、15分足では線に届かない日は、始まりから持っていたとみなす（sw_lab と同じ）。"""
    d = d15(cache, a)
    t = d.index - pd.Timedelta(hours=h)
    day = t.floor("D")
    pos = ((t - day) // BAR).to_numpy().astype(int)
    idx = pd.DatetimeIndex(f["idx"])
    row = idx.get_indexer(day)
    ok = row >= 0
    H = np.full((len(idx), 96), -np.inf)
    H[row[ok], pos[ok]] = d["high"].to_numpy()[ok]
    full = np.bincount(row[ok], minlength=len(idx)) >= 90
    cm = np.maximum.accumulate(H, axis=1)
    sched = np.asarray(VS.FRI3, float)
    zero = []
    for j in (0, 1):   # その日と次の日のサーバーの0時（ニューヨークの17時）
        dd = idx + pd.Timedelta(days=j)
        roll = (dd + pd.Timedelta(hours=17)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        rp = ((roll - (idx + pd.Timedelta(hours=h))) // BAR).to_numpy().astype(int)
        zero.append((rp, (rp > 0) & (rp <= 96), sched[dd.dayofweek]))
    out = np.zeros((len(idx), len(VB.KS_)))
    with np.errstate(invalid="ignore"):
        for k, i in KI.items():
            hitm = cm >= (f["o"] + k * f["rng"])[:, None]
            ep = np.where(hitm.any(axis=1) & full, hitm.argmax(axis=1), -1)
            for rp, val, nt in zero:
                out[:, i] += np.where(val & (ep < rp), nt, 0.0)
    CHECK.append(dict(始まり=f"{jst(h)}時", 銘柄=a, 日=len(idx), 十五分足が90本未満の日=int((~full).sum()),
                      サーバーの0時をまたがない日=int((~zero[0][1] & ~zero[1][1]).sum()), 二つまたぐ日=int((zero[0][1] & zero[1][1]).sum())))
    return out


def load_hr(cache, coins, h):
    F = SW._load(cache, coins, h)
    for a, f in F.items():
        f["nights"] = nights(cache, a, h, f)
    return F


def base_hr(F, a, st, cost, DR, shift=0):
    """s1_lab.base の買いのスワップを、入った時刻から決済までの晩の数に替えたもの（ずらしたニセは使わない）。"""
    assert not shift
    R, hit = VS._prev(F, a, st, cost, DR, 0)
    if st[2] > 0:
        f = F[a]
        e = f["o"] + st[0] * f["rng"]
        with np.errstate(invalid="ignore", divide="ignore"):
            adj = np.nan_to_num((VS.RATE[a] / 36000 * f["nights"][:, KI[st[0]]] - VS.OLD) * e / f["atr"])
        R = np.where(hit, R - adj, R)
    return R, hit


def choose(R, K, bs):
    """WL.walk と同じ選び方を、好きな月（bs：選ぶ月の番号の並び）で行う。[(始め, 終わり, 選んだ行)]"""
    out = []
    for i, b in enumerate(bs):
        tr = R[:, WL.M0:b]
        sc = WL.stab_rows(tr)
        sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
        top = np.argsort(-sc)[:K]
        out.append((b, bs[i + 1] if i + 1 < len(bs) else WL.M1, top[np.isfinite(sc[top])]))
    return out


def series(R, picks):
    x = np.zeros(WL.M1 - 24)
    for b, e, top in picks:
        x[b - 24:e - 24] = R[top, b:e].mean(axis=0) if len(top) else 0.0
    return x


def anchors(m):
    """2019年1月（24）に選び、そのあと毎年 m 月に選び直す。"""
    return [24] + [b for b in range(24 + m - 1, WL.M1, 12) if b > 24]


def steps(n):
    return list(range(24, WL.M1, n)) if n else [24]


def star(r):
    return "★" if (r["安定度_2019年から"] >= 1.0 and r["2021-2023"] >= 0.5 and r["2024-2026"] >= 0.5 and r["コスト2倍"] >= 0.5) else "×"


def stats(x, x2):
    r = SW.fam_stats(x, x2)
    w = WL._row(x)
    r["いちばん大きい落ち込み"], r["プラスの年"] = w["落ち込み"], w["プラスの年"]
    r["判定"] = star(r)
    return r


def tval(x, x0):
    d = x - x0
    sd = d.std(ddof=1)
    return float(d.mean() / (sd / np.sqrt(len(d)))) if sd > 1e-12 else np.nan


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    SW.PRECISE["on"] = True
    old = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}   # 今までの計算（sw_lab のまま）
    TL.bars, TL.load, L.base = bars_fast, load_hr, base_hr
    S, N = {}, {}
    for h in range(24):
        S[h] = TL.Session(cache, coins, h, ST, cost)
        F = S[h].F
        N[h] = np.array([sum(np.bincount(F[a]["mi"], weights=hit.astype(float), minlength=L.NM)[:L.NM]
                             for a, lst in L.setting_parts(F, coins, st, cost, S[h].DR, S[h].cal).items() for _, hit, _ in lst) for st in ST])
    for h in (0, 12):
        assert np.abs(S[h].R - old[h].R).max() < 1e-9 and np.abs(S[h].R2 - old[h].R2).max() < 1e-9, "今までの計算と違う"
        for K in KS:
            pk = WL.walk(S[h].R, K)[1]
            assert all(list(pk[b]) == list(top) for b, _, top in choose(S[h].R, K, anchors(1))), "選び方が WL.walk と違う"
    print("24の時刻の準備", f"{time.time() - t0:.0f}秒", flush=True)

    # 時刻 × 月 × 上位K個 の、1つの回の月の損益
    X, X2, PK = {}, {}, {}
    for h in range(24):
        for K in KS:
            for m in range(1, 13):
                pk = choose(S[h].R, K, anchors(m))
                PK[(h, K, m)] = pk
                X[(h, K, m)], X2[(h, K, m)] = series(S[h].R, pk), series(S[h].R2, pk)
    pair = lambda D, h, K, m: (D[(h, K, m)] + D[(h + 12, K, m)]) / 2  # noqa: E731
    cnt = lambda h, K, m: float(series(N[h], PK[(h, K, m)]).sum() / (WL.M1 - 24) * 12)  # noqa: E731

    # 1. 時刻（1月の選び直し）
    rows, mons = [], {}
    for K in KS:
        for h, _ in PAIRS:
            x, x2 = pair(X, h, K, 1), pair(X2, h, K, 1)
            rows.append(dict(形=f"RB2-BE-{K}", 時刻=f"{jst(h)}時と{jst(h + 12)}時", 選ぶ数=K, **stats(x, x2), オススメの時刻との差のt値=tval(x, pair(X, 0, K, 1)),
                             年の取引回数=cnt(h, K, 1) + cnt(h + 12, K, 1)))
            if K == 1:
                mons[f"RB2-BE-1｜{jst(h)}時と{jst(h + 12)}時"] = x
        for h in range(24):
            x, x2 = X[(h, K, 1)], X2[(h, K, 1)]
            rows.append(dict(形=f"RB-BE-{K}", 時刻=f"{jst(h)}時", 選ぶ数=K, **stats(x, x2), オススメの時刻との差のt値=tval(x, X[(0, K, 1)]), 年の取引回数=cnt(h, K, 1)))
            if K == 1:
                mons[f"RB-BE-1｜{jst(h)}時"] = x
        xa, xa2 = (sum(D[(h, K, 1)] for h in range(24)) / 24 for D in (X, X2))
        rows.append(dict(形=f"24の回をならす・上位{K}個", 時刻="0〜23時", 選ぶ数=K, **stats(xa, xa2), オススメの時刻との差のt値=tval(xa, pair(X, 0, K, 1)),
                         年の取引回数=sum(cnt(h, K, 1) for h in range(24))))
        if K == 1:
            mons["24の回をならす・上位1個"] = xa
    T = pd.DataFrame(rows)
    for form, v in REF.items():
        g = T[(T.形 == form) & (T.時刻 == ("9時と21時" if form == "RB2-BE-1" else "9時"))].iloc[0]
        assert abs(g["安定度_2019年から"] - v) < 1e-3, (form, g["安定度_2019年から"])

    # 2. 選び直しの月と間隔
    rows = []
    for form in REF:
        get = (lambda D, m: pair(D, 0, 1, m)) if form == "RB2-BE-1" else (lambda D, m: D[(0, 1, m)])
        for m in range(1, 13):
            x, x2 = get(X, m), get(X2, m)
            rows.append(dict(形=form, 変えたもの="月", 選び直し=f"毎年{m}月", **stats(x, x2), 毎年1月との差のt値=tval(x, get(X, 1))))
    for nm, n in STEPS.items():
        pk = {h: choose(S[h].R, 1, steps(n)) for h in range(24)}
        sx = {h: (series(S[h].R, pk[h]), series(S[h].R2, pk[h])) for h in range(24)}
        for form, hs in (("RB2-BE-1", (0, 12)), ("RB-BE-1", (0,))):
            x, x2 = (sum(sx[h][i] for h in hs) / len(hs) for i in (0, 1))
            r = dict(形=form, 変えたもの="間隔", 選び直し=nm, **stats(x, x2), 毎年1月との差のt値=tval(x, pair(X, 0, 1, 1) if len(hs) == 2 else X[(0, 1, 1)]))
            al = [stats(*((sx[h][i] + sx[h + 12][i]) / 2 for i in (0, 1))) for h, _ in PAIRS] if len(hs) == 2 else [stats(*sx[h]) for h in range(24)]
            r["どの時刻でも：安定度の真ん中"] = float(np.median([q["安定度_2019年から"] for q in al]))
            r["どの時刻でも：★の割合"] = 100 * float(np.mean([q["判定"] == "★" for q in al]))
            rows.append(r)
    M = pd.DataFrame(rows)

    # 3. 時刻 × 月（上位1個）
    G = pd.DataFrame([dict(時刻=f"{jst(h)}時と{jst(h + 12)}時", 月=m, **stats(pair(X, h, 1, m), pair(X2, h, 1, m))) for h, _ in PAIRS for m in range(1, 13)])
    G1 = pd.DataFrame([dict(時刻=f"{jst(h)}時", 月=m, **stats(X[(h, 1, m)], X2[(h, 1, m)])) for h in range(24) for m in range(1, 13)])
    summ = []
    for form, g, tm in (("RB2-BE-1", G, "9時と21時"), ("RB-BE-1", G1, "9時")):
        me = g[(g.時刻 == tm) & (g.月 == 1)].iloc[0]
        for col in ("安定度_2019年から", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "年", "いちばん大きい落ち込み"):
            v = g[col].to_numpy()
            better = (v < me[col]).sum() if col == "いちばん大きい落ち込み" else (v > me[col]).sum()
            summ.append(dict(形=form, 数字=col, 組み合わせの数=len(v), 一番低い=v.min(), 下から5パーセント=np.quantile(v, 0.05), 下から25パーセント=np.quantile(v, 0.25),
                             真ん中=np.median(v), 上から25パーセント=np.quantile(v, 0.75), 上から5パーセント=np.quantile(v, 0.95), 一番高い=v.max(),
                             オススメの組み合わせ=me[col], オススメの順位=int(better) + 1, 星の割合=100 * float((g.判定 == "★").mean())))
    Q = pd.DataFrame(summ)

    # 最後の日に始まって24時間ぶんの値がない取引
    cut = []
    for h in range(1, 24):
        for K in (1,):
            for t in PK[(h, K, 1)][-1][2]:
                for a in COINS:
                    hit = L.base(S[h].F, a, ST[t], cost, S[h].DR)[1]
                    if hit[-1]:
                        cut.append(f"{jst(h)}時{a}")
    C = pd.DataFrame(CHECK)
    C["最後の日の取引"] = [f"{r.始まり}{r.銘柄}" in cut for r in C.itertuples()]

    T.round(4).to_csv(os.path.join(OUT, "times.csv"), index=False)
    M.round(4).to_csv(os.path.join(OUT, "reselect.csv"), index=False)
    G.round(4).to_csv(os.path.join(OUT, "grid.csv"), index=False)
    G1.round(4).to_csv(os.path.join(OUT, "grid1.csv"), index=False)
    Q.round(4).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    C.to_csv(os.path.join(OUT, "check.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    pd.DataFrame([dict(始まり=f"{jst(h)}時", 選んだ年=2017 + b // 12, 設定=L.key(ST[t])) for h in range(24) for b, _, top in PK[(h, 1, 1)] for t in top]
                 ).to_csv(os.path.join(OUT, "picks.csv"), index=False)

    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 40)
    print(C.to_string(index=False))
    print(T[T.選ぶ数 == 1].drop(columns=["選ぶ数"]).round(3).to_string(index=False))
    print(T[(T.選ぶ数 > 1) & ~T.形.str.startswith("RB-")].drop(columns=["選ぶ数"]).round(3).to_string(index=False))
    print(M.round(3).to_string(index=False))
    print(G.pivot(index="時刻", columns="月", values="安定度_2019年から").reindex([f"{jst(h)}時と{jst(h + 12)}時" for h, _ in PAIRS]).round(2).to_string())
    print(G.pivot(index="時刻", columns="月", values="判定").reindex([f"{jst(h)}時と{jst(h + 12)}時" for h, _ in PAIRS]).to_string())
    print(Q.round(3).to_string(index=False))
    print("おわり", f"{time.time() - t0:.0f}秒", flush=True)


def hm(h):
    j = (h + 9) % 24
    return f"{int(j)}:{int(round(j % 1 * 60)):02d}"


def fine(cache):
    """後から足した確かめ（判定は変えない）。
    (1) 始まりを15分きざみ（1日2回の48組）で動かし、9時と21時のまわりがなめらかかを見る。
    (2) 前半（2019〜2022年）に良かった時刻が、後半（2023年〜）でも良いかを順位の相関で見る。
    (3) 時刻も毎年1月に、その時までの成績で選ぶ（1時間きざみの12組から1組）。後から見た知識を使わない時の成績になる。"""
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    TL.bars, TL.load, L.base = bars_fast, load_hr, base_hr
    X, X2, PK, RR, RR2 = {}, {}, {}, {}, {}
    for i in range(96):
        h = i / 4
        Sh = TL.Session(cache, coins, h if i % 4 else i // 4, ST, cost)
        for K in (1, 10):
            pk = choose(Sh.R, K, anchors(1))
            X[(h, K)], X2[(h, K)], PK[(h, K)] = series(Sh.R, pk), series(Sh.R2, pk), pk
        if i % 4 == 0:
            RR[h], RR2[h] = Sh.R, Sh.R2
    print("96の時刻の準備", f"{time.time() - t0:.0f}秒", flush=True)
    rows = []
    for K in (1, 10):
        for i in range(48):
            h = i / 4
            x, x2 = (X[(h, K)] + X[(h + 12, K)]) / 2, (X2[(h, K)] + X2[(h + 12, K)]) / 2
            r = stats(x, x2)
            rows.append(dict(選ぶ数=K, 始まり=f"{hm(h)}と{hm(h + 12)}", **r, 前半_2019から2022=RK.stab(x[:48]), 後半_2023から=RK.stab(x[48:]),
                             年_前半=float(x[:48].mean() * 12), 年_後半=float(x[48:].mean() * 12)))
    Q = pd.DataFrame(rows)
    Q.round(4).to_csv(os.path.join(OUT, "fine.csv"), index=False)
    rc = lambda u, v: float(pd.Series(u).rank().corr(pd.Series(v).rank()))  # noqa: E731
    out = []
    for K in (1, 10):
        g = Q[Q.選ぶ数 == K].reset_index(drop=True)
        for nm, s in (("1時間きざみの12組", g[g.index % 4 == 0]), ("15分きざみの48組", g)):
            s = s.reset_index(drop=True)
            b1 = int(s.前半_2019から2022.argmax())
            me = s.始まり == "9:00と21:00"
            out.append(dict(選ぶ数=K, 組=nm, 前半と後半の順位の相関=rc(s.前半_2019から2022, s.後半_2023から), 前半の真ん中=s.前半_2019から2022.median(), 後半の真ん中=s.後半_2023から.median(),
                            オススメの前半=float(s.前半_2019から2022[me].iloc[0]), オススメの後半=float(s.後半_2023から[me].iloc[0]),
                            オススメの後半の順位=int((s.後半_2023から > float(s.後半_2023から[me].iloc[0])).sum()) + 1,
                            前半で一番の組=s.始まり[b1], その組の後半=s.後半_2023から[b1], その組の後半の順位=int((s.後半_2023から > s.後半_2023から[b1]).sum()) + 1,
                            隣どうしの安定度の差の真ん中=float(np.median(np.abs(np.diff(np.r_[s["安定度_2019年から"], s["安定度_2019年から"].iloc[0]]))))))
    H = pd.DataFrame(out)
    H.round(4).to_csv(os.path.join(OUT, "persist.csv"), index=False)
    # (3) 時刻も毎年1月に選ぶ
    sel = []
    for K in (1, 10):
        x, x2, who = np.zeros(WL.M1 - 24), np.zeros(WL.M1 - 24), []
        for j, b in enumerate(anchors(1)):
            best = None
            for h, _ in PAIRS:
                ta, tb = PK[(float(h), K)][j][2], PK[(float(h + 12), K)][j][2]
                if not (len(ta) and len(tb)):
                    continue
                past = (RR[float(h)][ta, WL.M0:b].mean(axis=0) + RR[float(h + 12)][tb, WL.M0:b].mean(axis=0)) / 2
                sc = WL._st(past)
                if best is None or sc > best[0]:
                    best = (sc, h)
            h = best[1]
            e = min(b + 12, WL.M1)
            x[b - 24:e - 24] = (X[(float(h), K)] + X[(float(h + 12), K)])[b - 24:e - 24] / 2
            x2[b - 24:e - 24] = (X2[(float(h), K)] + X2[(float(h + 12), K)])[b - 24:e - 24] / 2
            who.append(f"{2017 + b // 12}年 {jst(h)}時と{jst(h + 12)}時")
        sel.append(dict(選ぶ数=K, 形="時刻も毎年1月に選ぶ", **stats(x, x2), 選んだ時刻="／".join(who)))
    W = pd.DataFrame(sel)
    W.round(4).to_csv(os.path.join(OUT, "pick_time.csv"), index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 300)
    A = Q.pivot(index="始まり", columns="選ぶ数", values=["安定度_2019年から", "前半_2019から2022", "後半_2023から", "判定"])
    A.columns = [f"{v}｜上位{k}" for v, k in A.columns]
    print(A.reindex(Q[Q.選ぶ数 == 1].始まり).to_string(float_format=lambda v: f"{v:.2f}"))
    print(H.round(2).T.to_string())
    print(W.round(3).T.to_string())
    print("おわり", f"{time.time() - t0:.0f}秒", flush=True)


def brute(cache, nday=6000):
    """後から足した確かめ：くじで選んだ 時刻・銘柄・日・設定 の R を、日足の部品を使わず15分足から1日ずつ計算し直して、base_hr と比べる。
    （ボラの条件つきの設定は、過去365日の中央値が要るので省く。15日ぶんの15分足がそろう日だけ）"""
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    coins = TL.SETS["BTCとETH"]
    cost = dict(V.COST)
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    TL.bars, TL.load, L.base = bars_fast, load_hr, base_hr
    D = {}
    for a in COINS:
        d = d15(cache, a)
        D[a] = (d.index.to_numpy().astype("datetime64[m]").astype(np.int64), *(d[c].to_numpy(float) for c in ("open", "high", "low", "close")))
    rate = {"BTC": 0.25, "ETH": 0.35}
    night = {0: 1, 1: 1, 2: 1, 3: 1, 4: 3, 5: 0, 6: 0}
    rng = np.random.default_rng(20261222)
    F, memo = {}, {}
    used = hits = bad = 0
    worst, diffh, dr = 0.0, [], L.dirs
    ST = [st for st in P.family("RB", len(coins)) if st[3] == "なし"]
    for _ in range(nday):
        h, a, st = int(rng.integers(24)), COINS[int(rng.integers(2))], ST[int(rng.integers(len(ST)))]
        if h not in F:
            f_ = load_hr(cache, coins, h)
            F[h] = (f_, dr(f_))
        f, DR = F[h]
        i = int(rng.integers(500, len(f[a]["idx"]) - 1))
        T, O, H, Lo, C = D[a]
        s0 = int((f[a]["idx"][i] + pd.Timedelta(hours=h)).to_datetime64().astype("datetime64[m]").astype(np.int64))
        need = max(15, st[1] + 1)
        j0 = np.searchsorted(T, s0 - need * 1440)
        j1 = np.searchsorted(T, s0 + 1440)
        if j1 - j0 != (need + 1) * 96:
            continue
        used += 1
        o_, h_, l_, c_ = (z[j0:j1].reshape(need + 1, 96) for z in (O, H, Lo, C))
        op, prev = o_[-1, 0], h_[-2].max() - l_[-2].min()
        tr = [max(h_[q].max(), c_[q - 1, -1]) - min(l_[q].min(), c_[q - 1, -1]) for q in range(need - 14, need)]
        atr = sum(tr) / 14
        k, n, side = st[0], st[1], st[2]
        go = True if n == 0 else side * (op - np.mean([c_[need - q, -1] for q in range(1, n + 1)])) > 0
        line = op + side * k * prev
        bar = next((q for q in range(96) if (h_[-1, q] >= line if side > 0 else l_[-1, q] <= line)), None) if go else None
        R = 0.0
        if bar is not None:
            nt = 0
            if side > 0:
                t0 = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=s0)
                for q in range(-1, 3):
                    dd = (t0 + timedelta(days=q)).date()
                    z = datetime(dd.year, dd.month, dd.day, 17, tzinfo=ny).astimezone(timezone.utc)
                    if t0 + timedelta(minutes=15 * bar) < z <= t0 + timedelta(days=1):
                        nt += night[dd.weekday()]
            R = (side * (c_[-1, -1] - line) - cost[a] * line - rate[a] / 360 * nt * line) / atr
        key = (h, a, st)
        if key not in memo:
            memo[key] = base_hr(f, a, st, cost, DR)
        Rb, hb = memo[key]
        hits += bar is not None
        if bool(hb[i]) != (bar is not None):
            diffh.append((h, a, str(f[a]["idx"][i].date()), st))
        elif bar is not None:
            worst = max(worst, abs(R - Rb[i]))
            bad += abs(R - Rb[i]) > 1e-6
    r = dict(計算し直した日=used, 入った日=hits, 入ったかが食い違う日=len(diffh), Rの差が1e_6を超える日=bad, Rの差の一番大きい値=worst)
    print(r, diffh[:5])
    pd.DataFrame([r]).to_csv(os.path.join(OUT, "brute.csv"), index=False)


def risk(cache):
    """後から足した確かめ：1R の目安（risk_size.md の○△×）を、RB2-BE-1 は時刻12組、RB-BE-1 は24の時刻（どちらも1月の選び直し）で数え直す（複利・3年の道10,000本）。"""
    import rs_lab as RS
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    TL.bars, TL.load, L.base = bars_fast, load_hr, base_hr
    S = {h: TL.Session(cache, coins, h, ST, cost) for h in range(24)}
    rows, idx = [], None
    days = pd.date_range(RS.D0, RS.D1, freq="D")
    for form, hs in [("RB2-BE-1", h) for h in PAIRS] + [("RB-BE-1", (h,)) for h in range(24)]:
        T = RS.trades(S, hs, cost)
        u = (T.R * T.w).to_numpy()
        daily = pd.Series(u).groupby(T.d.to_numpy()).sum().reindex(days, fill_value=0.0).to_numpy()
        idx = RS.boot_index(len(daily)) if idx is None else idx
        for r in (0.005, 0.01, 0.02):
            _, _, E = RS.equity(T, u, r)
            dd = 100 * float((1 - E / np.maximum.accumulate(E)).max())
            z = RS.boot(daily, idx, r)["3年で落ち込み30%超の割合"]
            sn, sl, _ = RS.streaks(u, r)
            rows.append(dict(形=form, 時刻="と".join(f"{jst(h)}時" for h in hs), 一R=f"{100 * r:g}%", 一年の増え方_複利=100 * (E[-1] ** (1 / RS.YRS) - 1), いちばん大きい落ち込み=dd,
                             三年で30パーセント超=z, 最長の連敗=sn, 連敗で減った割合=sl, 目安="○" if dd <= 15 and z < 1 else ("△" if dd <= 25 and z < 5 else "×")))
    Q = pd.DataFrame(rows)
    Q.round(3).to_csv(os.path.join(OUT, "risk12.csv"), index=False)
    pd.set_option("display.width", 320)
    for form, G0 in Q.groupby("形", sort=False):
        o = list(dict.fromkeys(G0.時刻))
        print(form)
        print(G0.pivot(index="時刻", columns="一R", values=["一年の増え方_複利", "いちばん大きい落ち込み", "目安"]).reindex(o).to_string(float_format=lambda v: f"{v:.1f}"))
        G = G0.groupby("一R")
        print(G[["一年の増え方_複利", "いちばん大きい落ち込み", "三年で30パーセント超", "最長の連敗"]].median().round(2).to_string())
        print(G.目安.value_counts().unstack(fill_value=0).to_string())
    print("おわり", f"{time.time() - t0:.0f}秒", flush=True)


def shift(cache):
    """後から足した確かめ：前半と後半の順位の相関が、時刻の並びをずらしただけでどれくらい出るか（fine.csv だけを使う）。
    隣の時刻は同じ値動きを分け合うので、ばらばらに並べ替えず、後半の並びを輪のまま1つずつ回して比べる。"""
    Q = pd.read_csv(os.path.join(OUT, "fine.csv"))
    rows = []
    for K in (1, 10):
        g = Q[Q.選ぶ数 == K].reset_index(drop=True)
        for nm, s in (("1時間きざみの12組", g[g.index % 4 == 0]), ("15分きざみの48組", g)):
            a, b = s.前半_2019から2022.rank().to_numpy(), s.後半_2023から.rank().to_numpy()
            c = np.array([np.corrcoef(a, np.roll(b, j))[0, 1] for j in range(len(a))])
            rows.append(dict(選ぶ数=K, 組=nm, 本物の相関=c[0], ずらした時の相関の真ん中=float(np.median(c[1:])), ずらした時の一番高い相関=c[1:].max(),
                             本物以上になったずらし方=int((c[1:] >= c[0]).sum()), ずらし方の数=len(c) - 1, 割合=100 * float((c >= c[0]).mean())))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "shift.csv"), index=False)
    pd.set_option("display.width", 320)
    print(R.round(2).to_string(index=False))


def dash(cache):
    """ランキングのページに足す2つの表（見込みと、時刻12組）のデータを CSV から作る。"""
    import json
    r = lambda f: pd.read_csv(os.path.join(OUT, f))  # noqa: E731
    S, T, M, K = r("summary.csv").set_index(["形", "数字"]), r("times.csv"), r("reselect.csv"), r("risk12.csv")
    st, dd = "安定度_2019年から", "いちばん大きい落ち込み"
    out = []
    for f, nm, memo in (("RB2-BE-1", "値幅ブレイク・1日2回・上位1個ずつ（BTC・ETH）", "オススメ"), ("RB-BE-1", "値幅ブレイク・9時の回だけ・上位1個（BTC・ETH）", "")):
        h, m = T[T.形 == f], M[(M.形 == f) & (M.変えたもの == "月")]
        a = S.loc[(f, st)]
        row = dict(key=f, 形=f, 名前=nm, メモ=memo, 通り=int(a["組み合わせの数"]), 順位=int(a["オススメの順位"]), 星の割合=round(float(a["星の割合"]), 0),
                   時刻の数=len(h), 時刻の星=int((h.判定 == "★").sum()), 月の星=int((m.判定 == "★").sum()))
        for c, n, d in ((st, "安定度", 2), ("年", "年", 1), (dd, "落ち込み", 1)):
            row[f"{n}_今"], row[f"{n}_見込み"] = round(float(S.loc[(f, c)]["オススメの組み合わせ"]), d), round(float(S.loc[(f, c)]["真ん中"]), d)
        out.append(row)
    g, k = T[T.形 == "RB2-BE-1"], K[K.形 == "RB2-BE-1"].set_index(["時刻", "一R"]).目安
    memo = {"9時と21時": "今の形", "16時と4時": "続けやすければ使ってよい", "17時と5時": "続けやすければ使ってよい"}
    rows = [dict(key=x["時刻"], 始まり=x["時刻"], メモ=memo.get(x["時刻"], ""), 判定=x["判定"], 安定度=round(x[st], 2), 前の期間=round(x["2021-2023"], 2), 後の期間=round(x["2024-2026"], 2),
                 コスト2倍=round(x["コスト2倍"], 2), 年=round(x["年"], 1), 落ち込み=round(x[dd], 1), 目安1=k[(x["時刻"], "1%")], 目安2=k[(x["時刻"], "2%")],
                 t値=None if x["時刻"] == "9時と21時" else round(x["オススメの時刻との差のt値"], 1)) for x in g.to_dict("records")]
    assert len(rows) == 12 and {x["始まり"] for x in rows if x["判定"] == "★"} == set(memo)
    for nm, obj in (("dash_outlook.json", out), ("dash_starttime.json", rows)):
        with open(os.path.join(OUT, nm), "w", encoding="utf-8") as fo:
            json.dump(obj, fo, ensure_ascii=False)
        print(nm, len(obj))
        for x in obj:
            print("  ", x)


if __name__ == "__main__":
    {"run": run, "fine": fine, "brute": brute, "risk": risk, "shift": shift, "dash": dash}[sys.argv[2]](sys.argv[1])
