#!/usr/bin/env python3
"""★の24個を、始まりの時刻と選び直しの月を変えて数え直す（2026-12-22、計画書 research/start_time_stars.md）。

値幅ブレイク（RB）・S1の工夫つき（S1W）・注文の有効期限つき（S1F）を、日本時間の0〜23時の24通りの始まりと、1〜12月の選び直しで回す。
設定が多いので、k と向きごとに「条件55通り × 有効期限4通り」を1つの表（日×220）にして、まとめて計算する。
費用は Vantage の仕様どおり。スワップは、入った時刻から決済までにまたぐサーバーの0時の数で数える（st_lab と同じ）。

使い方：python3 -I -W ignore project/tools/ss_lab.py <cache_bw> check   計算の確かめ：前の数字・1つずつの計算・15分足からの素朴な計算と比べる
       python3 -I -W ignore project/tools/ss_lab.py <cache_bw> run     全部の組を数える
       python3 -I -W ignore project/tools/ss_lab.py <cache_bw> more    後から足した確かめ（判定は変えない）：同じ時刻・同じ月どうしで、工夫・回数・選ぶ数・
         銘柄の違いを比べる（choices.csv）、時刻ごとの★の数（by_time.csv）、ばらつきのうち時刻と月で決まる分（share.csv）
       python3 -I -W ignore project/tools/ss_lab.py <cache_bw> ends    後から足した確かめ（判定は変えない）：データの終わりを変えた時の★の割合（ends.csv）
"""
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from multiprocessing import get_context
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import st_lab as S0  # noqa: E402

V, VS, TL, L, P, VB, WL = S0.V, S0.VS, S0.TL, S0.L, S0.P, S0.VB, S0.WL
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "start_time_stars")
COINS, KS, SIDES = ("BTC", "ETH"), S0.KS, (1, -1)
COST = dict(V.COST)
DEADS = {"なし": 97, "12時間": 48, "16時間": 64, "20時間": 80}      # 始まりから何本目（15分）より前の約定だけ取るか
OLDNAME = {"なし": "なし", "12時間": "21時", "16時間": "1時", "20時間": "5時"}   # fill_lab での名前（9時始まり）
NDR = [(0, "自分")] + [(n, d) for n in VB.NS[1:] for d in ("自分", "BTC")]
SIZES = {"なし": 0, "2連敗で2倍": 1, "2連敗で2倍・合わせて": 2}
FAM = {"RB-BE": P.family("RB", 2), "RB-ETH": P.family("RB", 1), "S1W-BE": P.family("S1W", 2), "S1W-ETH": P.family("S1W", 1),
       "S1F-BE": [st + (c,) for st in P.family("S1W", 2) for c in DEADS]}
NOW = {1: 0, 2: 0}      # 今の時刻（UTC の時）：1日1回は9時、1日2回は9時と21時
OLDEND = "2026-11-17"    # vantage_cost.md とランキングの数字は、日足が11月16日までのデータで作ってあった
WORKERS = max(1, (os.cpu_count() or 2) - 1)


# ---- まとめて計算する部分 ----
def slots(cache, a, h, f):
    """日・k・向きごとに、逆指値に届いた15分足の番号（0〜95）。届かない日と、90本そろわない日は −1（fill_lab.intra と同じ決まり）。"""
    d = S0.d15(cache, a)
    t = d.index - pd.Timedelta(hours=h)
    day = t.floor("D")
    q = ((t - day) // S0.BAR).to_numpy().astype(int)
    row = pd.DatetimeIndex(f["idx"]).get_indexer(day)
    ok = row >= 0
    n = len(f["idx"])
    H, Lo = np.full((n, 96), -np.inf), np.full((n, 96), np.inf)
    H[row[ok], q[ok]], Lo[row[ok], q[ok]] = d["high"].to_numpy()[ok], d["low"].to_numpy()[ok]
    full = np.bincount(row[ok], minlength=n) >= 90
    cH, cL = np.maximum.accumulate(H, axis=1), np.minimum.accumulate(Lo, axis=1)
    out = np.full((n, len(VB.KS_), 2), -1)
    with np.errstate(invalid="ignore"):
        for i, k in enumerate(VB.KS_):
            for j, s in enumerate(SIDES):
                line = (f["o"] + s * k * f["rng"])[:, None]
                r = (cH >= line) if s > 0 else (cL <= line)
                out[:, i, j] = np.where(r.any(axis=1) & full, r.argmax(axis=1), -1)
    return out


def prep(cache, h, timed=True):
    """timed=False は前の数字との比べ用：vantage_cost.md と同じく、日足は11月16日まで、買いのスワップは毎日ぜんぶ払う"""
    load = VB.load
    if not timed:
        VB.load = lambda c, a: load(c, a).loc[lambda d: d.index < OLDEND]
    try:
        F = S0.load_hr(cache, COINS, h)
    finally:
        VB.load = load
    if not timed:
        for f in F.values():
            f["nights"] = np.repeat(np.asarray(VS.FRI3, float)[f["dow"]][:, None], len(VB.KS_), axis=1)
    cal = pd.date_range(min(f["idx"][0] for f in F.values()), max(f["idx"][-1] for f in F.values()), freq="D")
    return F, L.dirs(F), cal, {a: slots(cache, a, h, F[a]) for a in COINS}


def prev2(B):
    """前の日か、その前の日に True があるか（s1_lab.last2 と同じ範囲）"""
    out = np.zeros_like(B)
    out[1:] |= B[:-1]
    out[2:] |= B[:-2]
    return out


def batch(F, DR, cal, SL, cost):
    """月の損益。Z[銘柄] = (量の決まり2通り, k, 向き, 条件×有効期限, 月)、J = 「合わせて」の (k, 向き, 条件×有効期限, 月)"""
    nk, nc = len(VB.KS_), len(NDR) * len(L.VOLS) * len(DEADS)
    Z = {a: np.zeros((2, nk, 2, nc, L.NM)) for a in COINS}
    J = np.zeros((nk, 2, nc, L.NM))
    cond, first, mon, pos = {}, {}, {}, {}
    for a in COINS:
        f = F[a]
        n = len(f["idx"])
        first[a] = np.flatnonzero(np.r_[True, np.diff(f["mi"]) > 0])
        mon[a], pos[a] = f["mi"][first[a]], cal.get_indexer(f["idx"])
        with np.errstate(invalid="ignore"):
            vol = {"なし": np.ones(n, bool), "静か": f["atrp"] <= f["med"], "荒い": f["atrp"] > f["med"],
                   "静か10": f["rv"] < f["rvmed"], "荒い10": f["rv"] >= f["rvmed"]}
        for j, s in enumerate(SIDES):
            cond[(a, j)] = np.stack([(s * DR[1 if d == "BTC" else 0][(a, m)] > 0 if m else np.ones(n, bool)) & vol[v]
                                     for m, d in NDR for v in L.VOLS], axis=1)
    for i, k in enumerate(VB.KS_):
        for j, s in enumerate(SIDES):
            AH, AW, X = np.zeros((len(cal), nc), bool), np.zeros((len(cal), nc), bool), {}
            for a in COINS:
                R, hit = S0.base_hr(F, a, (k, 0, s, "なし", "自分", "なし"), cost, DR)      # 条件なしの、線に届いた日ぜんぶ
                live = np.stack([hit & (SL[a][:, i, j] < c) for c in DEADS.values()], axis=1)
                H = (cond[(a, j)][:, :, None] & live[:, None, :]).reshape(len(R), nc)
                x = np.where(H, R[:, None], 0.0)
                W = H & (x > 0)
                Z[a][0, i, j][:, mon[a]] = (np.add.reduceat(x, first[a], axis=0) * 0.5).T
                Z[a][1, i, j][:, mon[a]] = (np.add.reduceat(x * (1.0 + (prev2(H) & ~prev2(W))), first[a], axis=0) * 0.5).T
                AH[pos[a]] |= H
                AW[pos[a]] |= W
                X[a] = x
            m = 1.0 + (prev2(AH) & ~prev2(AW))
            for a in COINS:
                J[i, j][:, mon[a]] += (np.add.reduceat(X[a] * m[pos[a]], first[a], axis=0) * 0.5).T
    return Z, J


def rows_of(sts):
    return np.array([(VB.KS_.index(st[0]), SIDES.index(st[2]), (NDR.index((st[1], st[4])) * len(L.VOLS) + L.VOLS.index(st[3])) * len(DEADS)
                      + (list(DEADS).index(st[6]) if len(st) > 6 else 0), SIZES[st[5]]) for st in sts]).T


ROWS = {fam: rows_of(sts) for fam, sts in FAM.items()}


def mats(Z, J):
    """なかまごとの（設定×月）の表。並びは今までの道具と同じ（同点の時の選び方をそろえるため）"""
    be = np.concatenate([Z["BTC"] + Z["ETH"], J[None]])
    return {fam: np.ascontiguousarray((be if fam.endswith("BE") else Z["ETH"])[z, k, j, c]) for fam, (k, j, c, z) in ROWS.items()}


def both(cache, h, timed=True):
    pr = prep(cache, h, timed)
    return pr, mats(*batch(*pr, COST)), mats(*batch(*pr, {a: 2 * v for a, v in COST.items()}))


def order(R):
    """選ぶ月ごとの上から10個（st_lab.choose と同じ決まり。上位K個はその先頭）"""
    out = {}
    for b in range(24, WL.M1):
        tr = R[:, WL.M0:b]
        sc = WL.stab_rows(tr)
        sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
        top = np.argsort(-sc)[:max(KS)]
        out[b] = top[np.isfinite(sc[top])]
    return out


def one_hour(arg):
    cache, h, timed, months = arg
    _, A, B = both(cache, h, timed)
    X, pk = {}, {}
    for fam in FAM:
        od = order(A[fam])
        pk[fam] = {b: od[b] for b in S0.anchors(1)}
        for m in months:
            bs = S0.anchors(m)
            for K in KS:
                p = [(b, bs[i + 1] if i + 1 < len(bs) else WL.M1, od[b][:K]) for i, b in enumerate(bs)]
                X[(fam, K, m)] = (S0.series(A[fam], p), S0.series(B[fam], p))
    return h, X, pk


def setup(cache):
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    TL.bars, TL.load, L.base = S0.bars_fast, S0.load_hr, S0.base_hr
    for a in COINS:
        S0.d15(cache, a)      # 先に読んでおくと、分けた仕事どうしで使い回せる


def forms():
    """形の id → (なかま, 1日の回, 選ぶ数)"""
    out = {}
    for fam in FAM:
        f, sn = fam.split("-")
        for K in KS:
            out[f"{f}-{sn}-{K}"] = (fam, 1, K)
            if f != "S1F":
                out[f"{f}2-{sn}-{K}"] = (fam, 2, K)
    return out


def get(X, fam, n, K, h, m):
    if n == 1:
        return X[h][(fam, K, m)]
    p, q = X[h][(fam, K, m)], X[h + 12][(fam, K, m)]
    return (p[0] + q[0]) / 2, (p[1] + q[1]) / 2


def stars():
    E = pd.read_csv(os.path.join(RES, "rank", "ranking.csv"))
    E = E[(E.コスト == "見た値") & (E.判定 == "★")].set_index("id")
    assert len(E) == 24, len(E)
    return E


# ---- 確かめ ----
def nv_days(cache, h, last):
    """15分足だけから、日ごとの値と条件を1日ずつ素朴に作る（ほかの道具の計算は使わない）"""
    G = {}
    for a in COINS:
        d = S0.d15(cache, a)
        T = d.index.to_numpy().astype("datetime64[m]").astype(np.int64) - 60 * h
        O, H, Lo, C = (d[c].to_numpy(float) for c in ("open", "high", "low", "close"))
        day = T // 1440
        cut = np.flatnonzero(np.diff(day)) + 1
        G[a] = [dict(day=int(day[i]), o=O[i], hi=H[i:e].max(), lo=Lo[i:e].min(), c=C[e - 1], q=(T[i:e] - 1440 * day[i]) // 15, H=H[i:e], L=Lo[i:e])
                for i, e in zip(np.r_[0, cut], np.r_[cut, len(T)]) if day[i] <= last]
        g, nan = G[a], float("nan")
        for i, r in enumerate(g):
            p = g[i - 1] if i else None
            r["tr"] = max(r["hi"], p["c"]) - min(r["lo"], p["c"]) if p else r["hi"] - r["lo"]
            r["rng"] = p["hi"] - p["lo"] if p else nan
            r["atr"] = sum(g[j]["tr"] for j in range(i - 14, i)) / 14 if i >= 14 else nan
            r["ap"] = r["atr"] / r["o"]
            r["lr"] = np.log(r["c"] / p["c"]) if p else nan
            r["rv"] = np.std([g[j]["lr"] for j in range(i - 10, i)], ddof=1) if i >= 11 else nan
            for key, src, need in (("med", "ap", 120), ("rvmed", "rv", 200)):
                w = [g[j][src] for j in range(max(0, i - 364), i + 1) if g[j][src] == g[j][src]]
                r[key] = np.median(w) if len(w) >= need else nan
    return G, {a: {r["day"]: i for i, r in enumerate(G[a])} for a in COINS}


def nv_trade(G, at, h, a, i, st, cost):
    """1日ぶんの（入ったか, R）"""
    if i < 0:
        return False, 0.0
    r = G[a][i]
    k, n, s, v, dr = st[:5]
    if not (r["atr"] > 0 and r["rng"] > 0 and r["med"] == r["med"]):
        return False, 0.0
    if n:
        b = a if dr == "自分" else "BTC"
        j = at[b].get(r["day"], -1)
        if j < n or not s * (G[b][j]["o"] - sum(G[b][q]["c"] for q in range(j - n, j)) / n) > 0:
            return False, 0.0
    if not {"なし": True, "静か": r["ap"] <= r["med"], "荒い": r["ap"] > r["med"], "静か10": r["rv"] < r["rvmed"], "荒い10": r["rv"] >= r["rvmed"]}[v]:
        return False, 0.0
    line = r["o"] + s * k * r["rng"]
    touch = (lambda hi, lo: hi >= line) if s > 0 else (lambda hi, lo: lo <= line)
    if not touch(r["hi"], r["lo"]):
        return False, 0.0
    slot = next((int(q) for q, hi, lo in zip(r["q"], r["H"], r["L"]) if touch(hi, lo)), -1) if len(r["q"]) >= 90 else -1
    limit = {"なし": 24, "12時間": 12, "16時間": 16, "20時間": 20}[st[6]]
    if slot >= limit * 4:
        return False, 0.0
    pay = 0.0
    if s > 0:
        t0 = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(days=r["day"], hours=h)
        for q in range(-1, 3):
            dd = (t0 + timedelta(days=q)).date()
            z = datetime(dd.year, dd.month, dd.day, 17, tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
            if t0 + timedelta(minutes=15 * max(slot, 0)) < z <= t0 + timedelta(days=1):
                pay += (1, 1, 1, 1, 3, 0, 0)[dd.weekday()] * {"BTC": 0.25, "ETH": 0.35}[a] / 360
    return True, (s * (r["c"] - line) - cost[a] * line - pay * line) / r["atr"]


def nv_month(G, at, h, st, mi, cost):
    """1つの設定・1か月の損益（％、1R＝0.5%）"""
    memo, tot, n = {}, 0.0, 0

    def tr(a, i):
        if (a, i) not in memo:
            memo[(a, i)] = nv_trade(G, at, h, a, i, st, cost)
        return memo[(a, i)]
    for a in COINS:
        for i, r in enumerate(G[a]):
            d = datetime(1970, 1, 1) + timedelta(days=r["day"])
            if (d.year - 2017) * 12 + d.month - 1 != mi or not tr(a, i)[0]:
                continue
            if st[5] == "なし":
                old = []
            elif st[5] == "2連敗で2倍":
                old = [tr(a, i - q) for q in (1, 2)]
            else:
                old = [tr(b, at[b].get(r["day"] - q, -1)) for b in COINS for q in (1, 2)]
            old = [x for hit, x in old if hit]
            tot += tr(a, i)[1] * (2 if old and max(old) <= 0 else 1) * 0.5
            n += 1
    return tot, n


def check_hour(arg):
    """1つの時刻で、まとめた計算を（ア）1つずつの計算（fill_lab.base_fx）と（イ）15分足からの素朴な計算と比べる"""
    cache, h, n1, n2 = arg
    import fill_lab as FX      # 読み込むと L.base が base_fx になる
    (F, DR, cal, SL), A, B = both(cache, h)
    rng = np.random.default_rng(20261222 + h)
    out = []
    if h == 0:
        FX.intra(cache, F)      # 9時始まりは、届いた15分足の番号も fill_lab のものと比べる
        out.append(("届いた15分足の番号（9時始まり、fill_lab.intra と）", h, 32, max(int(np.abs(FX.INTRA[(a, k, s)][0] - SL[a][:, i, j]).max())
                                                               for a in COINS for i, k in enumerate(VB.KS_) for j, s in enumerate(SIDES))))
    FX.INTRA.clear()
    FX.INTRA.update({(a, k, s): (SL[a][:, i, j], None) for a in COINS for i, k in enumerate(VB.KS_) for j, s in enumerate(SIDES)})
    FX._orig, L.base = S0.base_hr, FX.base_fx
    for fam, coins in (("S1F-BE", COINS), ("S1W-BE", COINS), ("S1W-ETH", ("ETH",)), ("RB-BE", COINS), ("RB-ETH", ("ETH",))):
        w = 0.0
        for t in rng.choice(len(FAM[fam]), n1, replace=False):
            st = FAM[fam][t]
            st = st[:6] + ((OLDNAME[st[6]], "なし") if len(st) > 6 else ())
            for M, c in ((A, COST), (B, {a: 2 * v for a, v in COST.items()})):
                w = max(w, float(np.abs(L.monthly(F, L.setting_parts(F, coins, st, c, DR, cal)) - M[fam][t]).max()))
        out.append((f"1つずつの計算（{fam}）", h, n1, w))
    L.base = S0.base_hr
    last = int(F["BTC"]["idx"][-1].to_datetime64().astype("datetime64[D]").astype(int))
    G, at = nv_days(cache, h, last)
    w, used, cnt = 0.0, 0, 0
    for t in rng.choice(len(FAM["S1F-BE"]), n2, replace=False):
        mi, st = int(rng.integers(WL.M0, WL.M1)), FAM["S1F-BE"][t]
        for M, c in ((A, 1), (B, 2)):
            x, n = nv_month(G, at, h, st, mi, {a: COST[a] * c for a in COINS})
            w = max(w, abs(x - M["S1F-BE"][t, mi]))
        used += n > 0
        cnt += n
    out.append((f"15分足からの素朴な計算（{n2}か月、うち取引のあった月{used}、取引{cnt}回）", h, n2, w))
    return out


def check(cache):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    setup(cache)
    hrs = [0, 12] + sorted(int(h) for h in np.random.default_rng(20261222).choice([h for h in range(24) if h % 12], 4, replace=False))
    with get_context("fork").Pool(WORKERS) as pool:
        a1 = pool.map_async(check_hour, [(cache, h, 40, 60) for h in hrs], chunksize=1)
        a2 = pool.map_async(one_hour, [(cache, h, tm, (1,)) for tm in (False, True) for h in (0, 12)], chunksize=1)
        rows = [r for x in a1.get() for r in x]
        r4 = a2.get()
    old, new = ({h: x for h, x, _ in r4[i:i + 2]} for i in (0, 2))
    v = pd.read_csv(os.path.join(RES, "vantage_cost", "summary.csv"))
    v = v[v.コスト == "見た値"].set_index("id")
    f = pd.read_csv(os.path.join(RES, "swap_time", "family.csv"))
    f = f[f.スワップ.str.contains("時刻")].set_index("id")
    d1, d2, FM = [], [], forms()
    for i in stars().index:
        x, x2 = get(old, *FM[i], 0, 1)
        r = WL._row(x)
        d1 += [abs(r["安定度"] - v.loc[i, "安定度｜仕様どおり"]), abs(r["2021-2023"] - v.loc[i, "2021-2023｜仕様どおり"]),
               abs(r["2024-2026"] - v.loc[i, "2024-2026｜仕様どおり"]), abs(WL._st(x2) - v.loc[i, "コスト2倍｜仕様どおり"])]
    for i in f.index:
        r = S0.stats(*get(new, *FM[i], 0, 1))
        d2 += [abs(r[c] - f.loc[i, c]) for c in ("安定度_2019年から", "2021-2023", "2024-2026", "安定度_2023年6月から", "年", "コスト2倍")]
    rows += [("★の24個、スワップを全部払う数え方・11月16日まで（vantage_cost/summary.csv と）", "9時・21時", len(d1), max(d1)),
             (f"{len(f)}個の形、時刻で数えたスワップ（swap_time/family.csv と）", "9時・21時", len(d2), max(d2))]
    C = pd.DataFrame(rows, columns=["確かめ", "始まり", "比べた数", "一番大きい差"])
    C["始まり"] = [f"{S0.jst(h)}時" if isinstance(h, (int, np.integer)) else h for h in C.始まり]
    C.to_csv(os.path.join(OUT, "check.csv"), index=False)
    print(C.to_string(index=False))
    print("確かめ おわり", f"{time.time() - t0:.0f}秒")


# ---- 本番 ----
def label(p):
    return "◎ 時刻と月を変えても★" if p >= 50 else "当たり外れがある" if p >= 25 else "時刻と月の運に頼っていた"


def name(h, n):
    return f"{S0.jst(h)}時" if n == 1 else f"{S0.jst(h)}時と{S0.jst(h + 12)}時"


def everything(cache):
    """全部の形・時刻・月の成績の表と、選ばれた設定"""
    setup(cache)
    with get_context("fork").Pool(WORKERS) as pool:
        res = pool.map(one_hour, [(cache, h, True, tuple(range(1, 13))) for h in range(24)], chunksize=1)
    X = {h: x for h, x, _ in res}
    G = pd.DataFrame([dict(形=i, 時刻=name(h, n), 月=m, **S0.stats(*get(X, fam, n, K, h, m)))
                      for i, (fam, n, K) in forms().items() for h in range(24 // n) for m in range(1, 13)])
    return G, {h: p for h, _, p in res}


def run(cache):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    G, PK = everything(cache)
    print("24の時刻の計算", f"{time.time() - t0:.0f}秒", flush=True)
    E, FM = stars(), forms()

    # 前の検証（start_time.md）の全部の組と同じか
    for i, fn in (("RB2-BE-1", "grid.csv"), ("RB-BE-1", "grid1.csv")):
        o = pd.read_csv(os.path.join(RES, "start_time", fn)).set_index(["時刻", "月"])
        g = G[G.形 == i].set_index(["時刻", "月"]).loc[o.index]
        for c in ("安定度_2019年から", "2021-2023", "2024-2026", "コスト2倍", "年", "いちばん大きい落ち込み"):
            assert np.abs(g[c] - o[c]).max() < 1e-4, (i, c)
        assert (g.判定 == o.判定).all()

    rows = []
    for i, (fam, n, K) in FM.items():
        g = G[G.形 == i]
        s, ok = g["安定度_2019年から"], g.判定 == "★"
        me = g[(g.時刻 == name(NOW[n], n)) & (g.月 == 1)].iloc[0]
        jan, now = g[g.月 == 1], g[g.時刻 == name(NOW[n], n)]
        rk = int((s > me["安定度_2019年から"]).sum()) + 1
        rows.append(dict(形=i, 名前=E.loc[i, "名前"] if i in E.index else "", 今の判定="★" if i in E.index else "参考", 銘柄=fam.split("-")[1], 一日の回=n, 選ぶ数=K,
                         組の数=len(g), 星の割合=100 * ok.mean(), 分け方=label(100 * ok.mean()) if i in E.index else "",
                         真ん中=s.median(), 下から25パーセント=s.quantile(0.25), 上から25パーセント=s.quantile(0.75), 一番低い=s.min(), 一番高い=s.max(),
                         今の組=me["安定度_2019年から"], 今の順位=rk, 運のよい側="はい" if rk <= 0.1 * len(g) else "",
                         真ん中_2021から23=g["2021-2023"].median(), 真ん中_2024から26=g["2024-2026"].median(), 真ん中_コスト2倍=g["コスト2倍"].median(),
                         真ん中_年=g["年"].median(), 真ん中_落ち込み=g["いちばん大きい落ち込み"].median(),
                         時刻だけ_星=int((jan.判定 == "★").sum()), 時刻だけ_数=len(jan), 時刻だけ_真ん中=jan["安定度_2019年から"].median(),
                         月だけ_星=int((now.判定 == "★").sum()), 月だけ_真ん中=now["安定度_2019年から"].median(),
                         資金=E.loc[i, "必要な資金"] if i in E.index else np.nan, 年の取引回数=E.loc[i, "年の取引回数"] if i in E.index else np.nan))
    D = pd.DataFrame(rows).sort_values(["今の判定", "真ん中"], ascending=[False, False])
    D.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    G[G.形.isin(E.index)].round(4).to_csv(os.path.join(OUT, "grid.csv"), index=False)
    G[G.月 == 1].round(4).to_csv(os.path.join(OUT, "times.csv"), index=False)
    G[[r.時刻 == name(NOW[FM[r.形][1]], FM[r.形][1]) for r in G.itertuples()]].round(4).to_csv(os.path.join(OUT, "months.csv"), index=False)
    pd.DataFrame([dict(なかま=fam, 始まり=f"{S0.jst(h)}時", 年=2017 + b // 12, 順位=q + 1, 設定="・".join(str(z) for z in FAM[fam][t]))
                  for fam in FAM for h in (0, 12) for b, top in PK[h][fam].items() for q, t in enumerate(top)]).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D[["形", "今の判定", "組の数", "星の割合", "分け方", "真ん中", "下から25パーセント", "上から25パーセント", "今の組", "今の順位", "運のよい側", "真ん中_2021から23", "真ん中_2024から26",
             "真ん中_コスト2倍", "真ん中_年", "真ん中_落ち込み", "時刻だけ_星", "時刻だけ_数", "時刻だけ_真ん中", "月だけ_星", "月だけ_真ん中"]].round(2).to_string(index=False))
    print("おわり", f"{time.time() - t0:.0f}秒")


def more(cache):
    G, _ = everything(cache)
    E, FM = stars(), forms()
    c = "安定度_2019年から"
    T = {i: g.set_index(["時刻", "月"]) for i, g in G.groupby("形")}
    rows = []

    def add(kind, frm, to, a, b, n):
        """a → b に変えた時の差（同じ時刻・同じ月どうし）"""
        d, me = b[c] - a[c], [t == name(NOW[n], n) for t, _ in b.index]
        rows.append(dict(変えたこと=kind, 前=frm, 後=to, 組の数=len(d), 良くなった組の割合=100 * (d > 0).mean(), 差の真ん中=d.median(), 今の時刻での差の真ん中=d[me].median(),
                         コスト2倍の差の真ん中=(b["コスト2倍"] - a["コスト2倍"]).median(), 年の差の真ん中=(b["年"] - a["年"]).median(),
                         落ち込みの差の真ん中=(b["いちばん大きい落ち込み"] - a["いちばん大きい落ち込み"]).median()))
    for K in KS:
        for n, x, y, kind in ((1, "RB", "S1W", "S1の工夫を足す"), (2, "RB2", "S1W2", "S1の工夫を足す"), (1, "S1W", "S1F", "注文の有効期限を足す")):
            add(kind, f"{x}-BE-{K}", f"{y}-BE-{K}", T[f"{x}-BE-{K}"], T[f"{y}-BE-{K}"], n)
        for f in ("RB", "S1W"):
            for n, q in ((1, f), (2, f + "2")):
                add("ETHだけ→BTCとETH", f"{q}-ETH-{K}", f"{q}-BE-{K}", T[f"{q}-ETH-{K}"], T[f"{q}-BE-{K}"], n)
            for sn in ("BE", "ETH"):      # 1日2回は、その2つの時刻の1日1回どうしの平均と比べる
                one, two = T[f"{f}-{sn}-{K}"], T[f"{f}2-{sn}-{K}"]
                num = one.select_dtypes("number")
                av = pd.concat([(num.xs(f"{S0.jst(h)}時") + num.xs(f"{S0.jst(h + 12)}時")) / 2 for h in range(12)], keys=[name(h, 2) for h in range(12)], names=["時刻", "月"])
                add("1日1回→2回", f"{f}-{sn}-{K}（2つの時刻の平均）", f"{f}2-{sn}-{K}", av, two.loc[av.index], 2)
        if K > 1:
            for q in ("RB-BE", "RB2-BE", "S1W-BE", "S1W2-BE", "S1F-BE", "RB-ETH", "RB2-ETH", "S1W-ETH", "S1W2-ETH"):
                add("上位1個→もっと多く", f"{q}-1", f"{q}-{K}", T[f"{q}-1"], T[f"{q}-{K}"], FM[f"{q}-1"][1])
    C = pd.DataFrame(rows).sort_values(["変えたこと", "後"], kind="stable")
    C.round(4).to_csv(os.path.join(OUT, "choices.csv"), index=False)

    G = G[G.形.isin(E.index)].assign(回=[FM[i][1] for i in G.形[G.形.isin(E.index)]])
    B = pd.DataFrame([dict(一日の回=n, 時刻=t, 形の数=g.形.nunique(), 一月の星=int(((g.月 == 1) & (g.判定 == "★")).sum()), 全部の月の星の割合=100 * (g.判定 == "★").mean(),
                           安定度の真ん中=g[c].median(), 真ん中_2021から23=g["2021-2023"].median(), 真ん中_2024から26=g["2024-2026"].median())
                      for (n, t), g in G.groupby(["回", "時刻"], sort=False)])
    B.round(4).to_csv(os.path.join(OUT, "by_time.csv"), index=False)
    sh = lambda g, k: 100 * float((g.groupby(k)[c].transform("mean") - g[c].mean()).pow(2).sum() / (g[c] - g[c].mean()).pow(2).sum())  # noqa: E731
    Q = pd.DataFrame([dict(形=i, 時刻で決まる分=sh(g, "時刻"), 月で決まる分=sh(g, "月")) for i, g in G.groupby("形", sort=False)])
    Q.round(2).to_csv(os.path.join(OUT, "share.csv"), index=False)
    pd.set_option("display.width", 250)
    for t in (C, B, Q):
        print(t.round(2).to_string(index=False), "\n")


def ends(cache):
    """データの終わりを、11月16日まで（ランキングの数字と同じ）・最後の1日を除く・全部、の3通りにする。
    9時のほかの始まりでは、最後の1日（11月30日）の24時間ぶんの値がそろわないため。"""
    load, rows, E = VB.load, {}, stars()
    try:
        for nm, end in (("11月16日まで", OLDEND), ("11月29日まで", "2026-11-30"), ("11月30日まで（本番）", "2026-12-01")):
            VB.load = lambda c, a, e=end: load(c, a).loc[lambda d: d.index < e]
            for i, g in everything(cache)[0].groupby("形", sort=False):
                if i in E.index:
                    p = 100 * (g.判定 == "★").mean()
                    rows.setdefault(i, dict(形=i)).update({f"星の割合｜{nm}": p, f"真ん中｜{nm}": g["安定度_2019年から"].median(), f"分け方｜{nm}": label(p)[:1] if p >= 50 else label(p),
                                                          f"今の組｜{nm}": g["安定度_2019年から"].iloc[0]})
    finally:
        VB.load = load
    D = pd.DataFrame(list(rows.values()))
    D.round(4).to_csv(os.path.join(OUT, "ends.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D[["形"] + [c for c in D.columns if c.startswith(("星の割合", "真ん中", "今の組"))]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"check": check, "run": run, "more": more, "ends": ends}[sys.argv[2]](sys.argv[1])
