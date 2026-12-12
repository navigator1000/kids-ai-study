#!/usr/bin/env python3
"""建玉の偏りの続き（2026-12-12）：WC03（上位トレーダーと全体の口座のロング比率のずれ）と、合図が続く間は持ち続ける形を、正直な形で確かめる。

前の ls_lab.py（全体の口座のロング比率の逆張り）は、★との相関が平均0.09〜0.17で値幅ブレイクと違う動きをしたが、
見た値のコストに弱かった（ETH だけ・上位1個でコスト2倍0.09）。そこで次の2つを、流す前に決めた決まりで確かめる。
  1. WC03：上位トレーダー（証拠金の残高で上位20%の口座）のロング・ショート比率と、全体の口座の比率のずれ（対数の差）。
     口座の数の比率（count_toptrader_long_short_ratio）と、建玉の量の比率（sum_toptrader_long_short_ratio）の2つ。
     上位トレーダーの比率は2022年2〜4月・7〜11月が公開ファイルで抜けているので、選べるのは2024年から。
  2. 続ける：合図が同じ向きのまま続く日は、決済せずに持ち続ける（スプレッドを払うのは入る時だけ）。
     合図が消えるか逆になった日の9時に決済。損切りなし・ATR×1・ATR×2（入った日の ATR。日足の高値・安値で判定し、
     始値で越えていたら始値で決済）。損切りに掛かったら、次の日にまだ合図があれば入り直す。量は入った日の ATR で決めて変えない。
     買いは持った日ごとにスワップ年30%を1晩分。

決まり（流す前に決めたもの）
  比率：全体（count_long_short_ratio）・ずれ（口座の数）・ずれ（建玉の量）× 比率の銘柄（自分・BTC）
        × 上下の幅 q（1割・2割・3割）× 順位を見る日数（180日・365日）× 向き（逆張り・順張り）
        × 決済（翌朝9時・損切り ATR×1 と利確 ATR×2・続ける（損切りなし・ATR×1・ATR×2））＝360通り。
        ずれの順位は暦の日で数える（抜けた日は飛ばし、日数の半分そろうまで使わない）。全体は ls_lab.py と同じ。
  遅れ：公開ファイルの1日遅れ（日本時間9時の注文に、2日前の UTC の日の最後の値）。
  選び直し：毎年1月に、2022年1月〜前の年の12月の月ごとの成績で選ぶ。比率がそろっている月だけで数え、
            そろった月が6か月以上・その6割以上の月で取引・平均がプラスのものから、安定度の高い順に K 個（K＝1・3・5）。
  組：「全体（前の形）」48通り・「全体＋続ける」120通り・「ずれ」240通り・「全部」360通り
      × 銘柄（ETH だけ・BTC と ETH・ETH と SOL）。
  ニセ：入る日をずらした4通り（同じ決済の決まり）から設定ごとにでたらめに1つ選び、同じ選び直しを200回。
  判定：ls_lab.py と同じ「★相当（参考）」の線（2023年1月から1.0以上・ニセの95%点より上・2023〜24年と2025〜26年が0.5以上・
        コスト2倍で0.5以上）。ずれの組は2024年からしか選べないので、2024年からの数字も出す。

使い方：python3 -I -W ignore project/tools/ls2_lab.py <キャッシュ> check|run|rules|rank|rank_add|record（rank 以下は run と rules のあと）
"""
import os
import pickle
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import rank_lab as RK  # noqa: E402
import ls_lab as LS  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "ls_ratio2")
COINS, SETS, SID, COSTS = LS.COINS, LS.SETS, LS.SID, LS.COSTS
KS = (1, 3, 5)
NNULL = 200
SWAP = 30.0
NM = VB.NM
A0, T0, M1, W0 = LS.A0, LS.T0, LS.M1, LS.W0
Y24 = 84                          # 2024-01
SRCS = ("全体", "ずれ口座", "ずれ建玉")
CSS, QS, NS_, DIRS = ("自分", "BTC"), (0.1, 0.2, 0.3), (180, 365), (-1, 1)
EXITS = ("翌朝", "損切り利確", "続ける", "続ける1", "続ける2")
HOLD_K = {"続ける": 0, "続ける1": 1, "続ける2": 2}
GROUPS = {"全体（前の形）": lambda st: st[0] == "全体" and st[5] in ("翌朝", "損切り利確"),
          "全体＋続ける": lambda st: st[0] == "全体",
          "ずれ": lambda st: st[0] != "全体",
          "全部": lambda st: True}
SRC_NAME = {"全体": "全体の比率", "ずれ口座": "ずれ（口座の数）", "ずれ建玉": "ずれ（建玉の量）"}
EX_NAME = {"翌朝": "翌朝9時", "損切り利確": "損切りATR×1・利確ATR×2", "続ける": "続ける（損切りなし）",
           "続ける1": "続ける（損切りATR×1）", "続ける2": "続ける（損切りATR×2）"}


def settings():
    return [(s, c, q, n, d, ex) for s in SRCS for c in CSS for q in QS for n in NS_ for d in DIRS for ex in EXITS]


def key(st):
    s, c, q, n, d, ex = st
    return f"{SRC_NAME[s]}|{c}の比率|上下{int(q * 100)}%|{n}日|{'逆張り' if d < 0 else '順張り'}|{EX_NAME[ex]}"


def gap_day(met, top):
    t, g = met[top].astype(float), met["count_long_short_ratio"].astype(float)
    ok = (t > 0) & (g > 0)
    x = np.log(t[ok]) - np.log(g[ok])
    return x.groupby(x.index.normalize()).last().asfreq("D")


def load(cache):
    F, G0 = LS.load_all(cache)
    G = {}
    for a in COINS:
        met = pd.read_csv(os.path.join(cache, f"{a}_metrics.csv"), parse_dates=["time"]).set_index("time")
        G[("全体", a)] = G0[a]
        G[("ずれ口座", a)] = gap_day(met, "count_toptrader_long_short_ratio")
        G[("ずれ建玉", a)] = gap_day(met, "sum_toptrader_long_short_ratio")
    return F, G


_rk = {}


def side_of(F, G, a, st, shift=0, lag=2):
    s, c, q, n, d, ex = st
    sc = a if c == "自分" else "BTC"
    k = (s, sc, a, n, lag)
    if k not in _rk:
        _rk[k] = LS.ranks(G[(s, sc)], F[a]["idx"], n, lag)
    r = _rk[k]
    with np.errstate(invalid="ignore"):
        raw = np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0))
    side = (raw * d).astype(float)
    fin = np.isfinite(r)
    side[~fin] = 0
    if shift:
        live = np.flatnonzero(fin)
        seg = side[live]
        side = np.zeros_like(side)
        side[live] = np.roll(seg, shift)
    return side, fin


def hold(f, side, k):
    """続ける：合図が同じ向きの間は持ち続ける。戻り値は日ごとの（値動きの R・入った日のコストの単位・買いのスワップの単位・入った日・取引の番号）。"""
    o, h, l, c, atr = f["o"], f["h"], f["l"], f["c"], f["atr"]
    T = len(o)
    gross, cu, su = np.zeros(T), np.zeros(T), np.zeros(T)
    ent, run = np.zeros(T, bool), np.full(T, -1)
    nz = np.flatnonzero(side != 0)
    if not len(nz):
        return gross, cu, su, ent, run
    O, H, L, C, A, S = (x.tolist() for x in (o, h, l, c, atr, side))
    pos, E, ae, P, rid = 0, 0.0, 0.0, 0.0, -1
    for t in range(int(nz[0]), T):
        s = S[t]
        if pos != 0 and s != pos:
            pos = 0
        if pos == 0:
            if s != 0 and A[t] > 0:
                pos, E, ae, rid = int(s), O[t], A[t], t
                P = E - pos * k * ae
                ent[t] = True
                cu[t] = E / ae
            else:
                continue
        run[t] = rid
        if k:
            if pos > 0 and O[t] <= P or pos < 0 and O[t] >= P:
                pos = 0
                continue
            if pos > 0 and L[t] <= P or pos < 0 and H[t] >= P:
                gross[t] = (P - O[t]) / ae * pos
                su[t] = O[t] / ae if pos > 0 else 0.0
                pos = 0
                continue
        gross[t] = pos * (C[t] - O[t]) / ae
        su[t] = O[t] / ae if pos > 0 else 0.0
    return gross, cu, su, ent, run


def path(F, G, a, st, shift=0):
    f = F[a]
    side, fin = side_of(F, G, a, st, shift)
    ex = st[5]
    if ex in HOLD_K:
        g, cu, su, ent, run = hold(f, side, HOLD_K[ex])
        return g, cu, su, ent, run, fin
    ok = (side != 0) & (f["atr"] > 0)
    s = np.where(ok, side, 1.0)
    px = LS.exit_px(f, s, ex)
    e, atr = f["o"], f["atr"]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(ok, s * (px - e) / atr, 0.0)
        cu = np.where(ok, e / atr, 0.0)
        su = np.where(ok & (s > 0), e / atr, 0.0)
    run = np.where(ok, np.arange(len(ok)), -1)
    return np.nan_to_num(g), np.nan_to_num(cu), np.nan_to_num(su), ok, run, fin


def r_of(p, cost):
    g, cu, su, ent, run, fin = p
    return g - cost * cu - SWAP / 36500 * su


def month(F, a, x):
    return np.bincount(F[a]["mi"], weights=x, minlength=NM)[:NM]


def stab(x):
    return LS.stab(x)


def walk(B, V, K):
    """毎年1月に選び直す。比率がそろっている月だけで数え、6か月以上・6割以上の月で取引・平均プラスから安定度順に K 個。"""
    out, picks = np.full(NM, np.nan), {}
    for b in range(T0, M1, 12):
        tr, vm = B[:, A0:b], V[:, A0:b]
        nv = vm.sum(axis=1)
        with np.errstate(all="ignore"):
            act = ((tr != 0) & vm).sum(axis=1) / nv
            m = np.where(vm, tr, 0.0).sum(axis=1) / nv
            sd = np.sqrt(np.where(vm, (tr - m[:, None]) ** 2, 0.0).sum(axis=1) / nv)
            sc = np.where(sd > 0, m / sd * np.sqrt(12), -np.inf)
        sc[(nv < 6) | ~(act >= 0.6) | ~(m > 0)] = -np.inf
        top = np.argsort(-sc)[:K]
        top = top[np.isfinite(sc[top])]
        picks[b] = top
        e = min(b + 12, M1)
        out[b:e] = B[top, b:e].mean(axis=0) if len(top) else 0.0
    return out[T0:M1], picks


def seed_shift(a, st, z, n):
    return int(np.random.default_rng(zlib.crc32(f"ls2{a}{key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))


def check(cache):
    F, G = load(cache)
    print("ずれの日の値がある日数（年ごと）と、順位が出始める日（180日・365日、2日遅れ）")
    for a in COINS:
        for s in ("ずれ口座", "ずれ建玉"):
            x = G[(s, a)].dropna()
            first = {n: F[a]["idx"][np.isfinite(LS.ranks(G[(s, a)], F[a]["idx"], n, 2))].min() for n in NS_}
            print(a, s, x.groupby(x.index.year).size().to_dict(), {n: str(v)[:10] for n, v in first.items()})
    print("全体（前の形）を ls_lab と同じ選び方で流すと同じになるか（見た値・2023年1月からの安定度）")
    ST = [st for st in settings() if GROUPS["全体（前の形）"](st)]
    cost = COSTS["見た値"]
    R = {a: np.array([month(F, a, r_of(path(F, G, a, st), cost[a]) * 0.5) for st in ST]) for a in COINS}
    for sn, coins in SETS.items():
        B = sum(R[a] for a in coins)
        print(sn, [round(stab(LS.walk(B, K)[0]), 2) for K in KS], "（ls_lab：ETHだけ 0.77・0.66・0.73、BTCとETH 0.99・0.95・0.98、ETHとSOL −0.02・−0.15・−0.12）")
    print("続けるの確かめ：毎日向きが変わる合図なら、翌朝決済と同じになるか")
    f = F["ETH"]
    alt = np.where(np.arange(len(f["o"])) % 2 == 0, 1.0, -1.0)
    alt[:400] = 0
    g, cu, su, ent, run = hold(f, alt, 0)
    ok = (alt != 0) & (f["atr"] > 0)
    g2 = np.where(ok, alt * (f["c"] - f["o"]) / f["atr"], 0.0)
    print("差の最大", float(np.nanmax(np.abs(g - np.nan_to_num(g2)))), "入った回数", int(ent.sum()), int(ok.sum()))
    one = np.zeros(len(f["o"]))
    one[2000:2010] = 1
    g, cu, su, ent, run = hold(f, one, 0)
    i0 = 2000
    print("10日続けて買い：入った回数", int(ent.sum()), "値動きの R", round(float(g.sum()), 4),
          "期待", round(float((f["c"][2009] - f["o"][2000]) / f["atr"][2000]), 4), "スワップの日数", int((su > 0).sum()))
    g, cu, su, ent, run = hold(f, one, 1)
    stop = f["o"][i0] - f["atr"][i0]
    hit = np.flatnonzero(f["l"][i0:2010] <= stop)
    print("損切り ATR×1：入った回数", int(ent.sum()), "掛かった日", (i0 + hit[0]) if len(hit) else "なし", "R", round(float(g.sum()), 4))


def collect(F, G, ST):
    """設定ごと・銘柄ごとの月の損益（見た値・想定、コスト2倍、ニセ4通り）と、取引の回数・比率がそろった月。"""
    nS = len(ST)
    t0 = time.time()
    D = dict(real={cn: {a: np.zeros((nS, NM)) for a in COINS} for cn in COSTS},
             dbl={cn: {a: np.zeros((nS, NM)) for a in COINS} for cn in COSTS},
             nul={cn: {a: np.zeros((4, nS, NM)) for a in COINS} for cn in COSTS},
             cnt={a: np.zeros((nS, NM)) for a in COINS}, V={a: np.zeros((nS, NM), bool) for a in COINS})
    for a in COINS:
        for i, st in enumerate(ST):
            p = path(F, G, a, st)
            D["V"][a][i] = month(F, a, p[5].astype(float)) > 0
            D["cnt"][a][i] = month(F, a, p[3].astype(float))
            for cn, cost in COSTS.items():
                D["real"][cn][a][i] = month(F, a, r_of(p, cost[a]) * 0.5)
                D["dbl"][cn][a][i] = month(F, a, r_of(p, 2 * cost[a]) * 0.5)
            n = int(p[5].sum())
            for z in range(1, 5):
                pz = path(F, G, a, st, seed_shift(a, st, z, n))
                for cn, cost in COSTS.items():
                    D["nul"][cn][a][z - 1, i] = month(F, a, r_of(pz, cost[a]) * 0.5)
        print(a, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    return D


def walk_old(B, V, K):
    """ls_lab.py と同じ選び方（2022年1月からのすべての月で数え、6割以上の月で取引・平均プラス）。"""
    return LS.walk(B, K)


def evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap, walkfn=walk, tag="ls2"):
    coins = SETS[sn]
    R = sum(D["real"][cn][a][gi] for a in coins)
    N = sum(D["cnt"][a][gi] for a in coins)
    R2 = sum(D["dbl"][cn][a][gi] for a in coins)
    NZ = sum(D["nul"][cn][a][:, gi] for a in coins)
    VV = np.any([D["V"][a][gi] for a in coins], axis=0)
    rng = np.random.default_rng(zlib.crc32(f"{tag}{gname}{cn}{sn}{K}".encode()))
    x, pk = walkfn(R, VV, K)
    x2 = np.full(len(x), np.nan)
    for b, top in pk.items():
        e = min(b + 12, M1)
        x2[b - T0:e - T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
    nl = []
    for _ in range(NNULL):
        zc = rng.integers(0, 4, len(gi))
        nl.append(stab(walkfn(NZ[zc, np.arange(len(gi))], VV, K)[0]))
    nl = np.array(nl)
    w = x[W0 - T0:]
    cc = [float(np.corrcoef(w, CS[c].to_numpy())[0, 1]) for c in CS.columns]
    t1, t2 = CS[f"{top1}|見た値"].to_numpy(), CS[f"{cheap}|見た値"].to_numpy()
    tc = np.mean([N[top, b:min(b + 12, M1)].sum() / ((min(b + 12, M1) - b) / 12) for b, top in pk.items()])
    eq = np.cumsum(x)
    row = dict(組=gname, コスト=cn, 銘柄=sn, 選ぶ数=K, 安定度_2023年から=stab(x), **{"2023-2024": stab(x[:24]), "2025-2026": stab(x[24:])},
               安定度_2024年から=stab(x[Y24 - T0:]), 安定度_2023年6月から=stab(w), コスト2倍=stab(x2), コスト2倍_2024年から=stab(x2[Y24 - T0:]),
               年=float(np.mean(x) * 12), 年_2024年から=float(np.mean(x[Y24 - T0:]) * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
               ニセの平均=float(np.nanmean(nl)), ニセの95点=float(np.nanquantile(nl, 0.95)), ニセが本物以上=int((nl >= stab(x)).sum()),
               年の取引回数=float(tc), 星との相関_平均=float(np.mean(cc)), 星との相関_最小=float(np.min(cc)), 星との相関_最大=float(np.max(cc)),
               一位との相関=float(np.corrcoef(w, t1)[0, 1]), 一位だけ=stab(t1), 一位に25パーセント=stab(0.75 * t1 + 0.25 * w),
               一位と半分ずつ=stab(0.5 * (t1 + w)), 安い星との相関=float(np.corrcoef(w, t2)[0, 1]), 安い星だけ=stab(t2),
               安い星に25パーセント=stab(0.75 * t2 + 0.25 * w), 安い星と半分ずつ=stab(0.5 * (t2 + w)),
               始める資金=max(yen[a] for a in coins) * K / RK.RISK)
    ok = (row["安定度_2023年から"] >= 1.0 and row["安定度_2023年から"] > row["ニセの95点"] and row["2023-2024"] >= 0.5
          and row["2025-2026"] >= 0.5 and row["コスト2倍"] >= 0.5)
    row["判定"] = "★相当（参考）" if ok else "×"
    picks = [dict(組=gname, コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=j + 1, 設定=key(ST[gi[t]]))
             for b, top in pk.items() for j, t in enumerate(top)]
    return row, x, picks, ({b: gi[top] for b, top in pk.items()}, row)


def prep(cache):
    F, G = load(cache)
    ST = settings()
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in COINS}
    CS, top1 = LS.star_months()
    return F, G, ST, yen, CS, top1, "RB2-ETH-1"


COLS = ["組", "コスト", "銘柄", "選ぶ数", "安定度_2023年から", "2023-2024", "2025-2026", "安定度_2024年から", "安定度_2023年6月から", "コスト2倍",
        "コスト2倍_2024年から", "ニセの95点", "ニセが本物以上", "年の取引回数", "星との相関_平均", "一位に25パーセント", "安い星に25パーセント",
        "安い星と半分ずつ", "始める資金", "判定"]


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F, G, ST, yen, CS, top1, cheap = prep(cache)
    D = collect(F, G, ST)
    rows, picks, months, store = [], [], {}, {}
    for gname, fn in GROUPS.items():
        gi = np.array([i for i, st in enumerate(ST) if fn(st)])
        for cn in COSTS:
            for sn in SETS:
                for K in KS:
                    row, x, pk, sto = evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap)
                    rows.append(row)
                    months[(gname, cn, sn, K)] = x
                    picks += pk
                    store[(gname, cn, sn, K)] = sto
        print(gname, "おわり", flush=True)
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame({f"{g}|{c}|{s}|上位{k}": v for (g, c, s, k), v in months.items()},
                 index=pd.period_range("2023-01", periods=M1 - T0, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "ls2_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    print(R_[COLS].round(2).to_string(index=False))


def rules(cache):
    """選び方の決まりで結果が変わるかの確かめ：全体の2つの組を、ls_lab.py と同じ選び方でも流す。"""
    F, G, ST, yen, CS, top1, cheap = prep(cache)
    D = collect(F, G, ST)
    rows, picks, months, store = [], [], {}, {}
    for gname in ("全体（前の形）", "全体＋続ける"):
        gi = np.array([i for i, st in enumerate(ST) if GROUPS[gname](st)])
        for cn in COSTS:
            for sn in SETS:
                for K in KS:
                    row, x, pk, sto = evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap, walk_old, "ls2old")
                    row["選び方"] = "ls_lab と同じ（すべての月で数える）"
                    rows.append(row)
                    months[(gname, cn, sn, K)] = x
                    picks += pk
                    store[(gname, cn, sn, K)] = sto
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "rules.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "rules_picks.csv"), index=False)
    pd.DataFrame({f"{g}|{c}|{s}|上位{k}": v for (g, c, s, k), v in months.items()},
                 index=pd.period_range("2023-01", periods=M1 - T0, freq="M")).to_csv(os.path.join(OUT, "rules_months.csv"))
    with open(os.path.join(RK.tmp(cache), "ls2_rules.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    print(R_[COLS].round(2).to_string(index=False))


def trades(F, G, ST, pk, sn, cost, mult=1, daily=False, _pc={}):
    """選ばれた設定の取引の一覧（決済日・R・重み・銘柄）。続ける形は、持ち続けた日をまとめて1回の取引にする（年をまたぐ分は年で切る）。"""
    out = []
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        y1 = y0 + pd.DateOffset(years=1)
        for t in top:
            for a in SETS[sn]:
                if (a, t) not in _pc:
                    _pc[(a, t)] = path(F, G, a, ST[t])
                p = _pc[(a, t)]
                idx = F[a]["idx"]
                R = r_of(p, mult * cost[a])
                sel = np.asarray((p[4] >= 0) & (idx >= y0) & (idx < y1))
                d = pd.DataFrame(dict(d=idx[sel], R=R[sel], run=p[4][sel]))
                if not daily:
                    d = d.groupby("run").agg(d=("d", "max"), R=("R", "sum")).reset_index(drop=True)
                out.append(d.assign(w=1.0 / len(top), coin=a)[["d", "R", "w", "coin"]])
    return pd.concat(out, ignore_index=True)


def _txt(r):
    return (f"2023年1月から{r['安定度_2023年から']:.2f}（ニセの95%点{r['ニセの95点']:.2f}）・2023〜24年{r['2023-2024']:.2f}・"
            f"2025〜26年{r['2025-2026']:.2f}・コスト2倍{r['コスト2倍']:.2f}")


def rank_rows(cache, add=False):
    """ランキングと同じ形の数字。LS-*（前の形を、この回の選び方で計算し直したもの）と LSH-*（続けるも選べる形）。add なら足す（LS-* は置き換え）。"""
    F, G = load(cache)
    ST = settings()
    with open(os.path.join(RK.tmp(cache), "ls2_run.pkl"), "rb") as f:
        d = pickle.load(f)
    with open(os.path.join(RK.tmp(cache), "ls2_rules.pkl"), "rb") as f:
        old = pickle.load(f)["store"]
    rows, months = [], {}
    names = {"全体（前の形）": ("LS", "全体の口座のロング比率の逆張り（上位{K}個を毎年選び直す）",
                              "決済は翌朝9時か、損切り ATR×1・利確 ATR×2・翌朝9時から選ぶ。"),
             "全体＋続ける": ("LSH", "全体の口座のロング比率の逆張り・合図が続く間は持つ（上位{K}個を毎年選び直す）",
                           "決済は翌朝9時・損切り ATR×1 と利確 ATR×2・合図が続く間は持ち続ける（損切りなし・ATR×1・ATR×2）から選ぶ。"
                           "持ち続ける形は、合図が消えるか逆になった日の9時に決済し、スプレッドは入る時だけ払う。")}
    for (g, cn, sn, K), (pk, r) in d["store"].items():
        if g not in names:
            continue
        cost = COSTS[cn]
        tr, tr2 = trades(F, G, ST, pk, sn, cost), trades(F, G, ST, pk, sn, cost, 2)
        ro = old[(g, cn, sn, K)][1]
        pre, nm, ex = names[g]
        txt = _txt(r)
        meta = dict(id=f"{pre}-{SID[sn][0]}-{K}", 名前=nm.format(K=K), なかま="建玉の偏り", 銘柄=SID[sn][1], 時間足="日足",
                    選び方="毎年1月に、2022年1月からの成績で選び直す（比率は公開ファイルの1日遅れの値。比率がそろった月だけで数える）", 種類="正直",
                    メモ=("Binance 先物の全体の口座のロング・ショート比率が、過去180・365日の上から q なら売り・下から q なら買い（順張りも選べる）。"
                         f"9時に成行。{ex}データが2021年12月からなので2019年からの★の確かめはできない。"
                         f"同じ線を2023年からに当てはめると{r['判定']}（{txt}）。2024年からは{r['安定度_2024年から']:.2f}。"
                         f"選び方を前の ls_lab と同じ（すべての月で数える）にすると、2023年の選択が変わり{ro['判定']}（{_txt(ro)}、"
                         f"2023年6月からは{ro['安定度_2023年6月から']:.2f}）。2023年の選択は1年分（365日の形は半年分）のデータだけで選ぶので、決まりで大きく変わる。"
                         "ランキングには低い方（この回の選び方）を載せる"), 追加日="2026-12-12")
        er, em = RK.entry(meta, cn, tr, tr2, None, r["始める資金"])
        er["★の確かめ"] = "2019年からの確かめはできない（データが2021年12月から）。参考：" + txt + f"。前の選び方なら {_txt(ro)}"
        rows.append(er)
        months[(meta["id"], cn)] = em
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R_[["id", "コスト", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率", "最大の落ち込み", "年", "コスト2倍", "必要な資金"]].round(2).to_string(index=False))
    if add:
        RK.add_entries(rows, months)
        print("ランキングに足した", len(rows))


def record(cache):
    """results.csv に3行（見た値・上位1個：全体＋続ける の ETH だけ・BTCとETH、ずれの ETH だけ）。"""
    from registry import metrics_row, record as rec
    F, G = load(cache)
    ST = settings()
    with open(os.path.join(RK.tmp(cache), "ls2_run.pkl"), "rb") as f:
        d = pickle.load(f)
    with open(os.path.join(RK.tmp(cache), "ls2_rules.pkl"), "rb") as f:
        old = pickle.load(f)["store"]
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%・SOL {100 * c['SOL']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for g, sn in (("全体＋続ける", "ETHだけ"), ("全体＋続ける", "BTCとETH"), ("ずれ", "ETHだけ")):
        pk, r = d["store"][(g, "見た値", sn, 1)]
        T = trades(F, G, ST, pk, sn, COSTS["見た値"], daily=True)
        n_tr = len(trades(F, G, ST, pk, sn, COSTS["見た値"]))
        end = pd.to_datetime(T.d).max().normalize()
        dl = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.normalize()).sum()
              .reindex(pd.date_range("2023-01-01", end, freq="D"), fill_value=0.0))
        tpy = n_tr / ((end - pd.Timestamp("2023-01-01")).days / 365.25)
        if g == "ずれ":
            what = ("上位トレーダー（証拠金の残高で上位20%）の口座の数・建玉の量のロング比率と、全体の口座の比率のずれ（対数の差）が、"
                    "過去180・365日の上から q なら買い・下から q なら売り（逆も選べる）。上位トレーダーの比率は2022年の大半が抜けているので、選べるのは2024年から。")
            extra = ""
        else:
            ro = old[(g, "見た値", sn, 1)][1]
            what = "Binance 先物の全体の口座のロング・ショート比率が、過去180・365日の上から q なら売り・下から q なら買い（順張りも選べる）。"
            extra = f"選び方を前の ls_lab と同じにすると、2023年から{ro['安定度_2023年から']:.2f}・{ro['判定']}。"
        memo = (f"{what}9時に成行。決済は翌朝9時・損切り ATR×1 と利確 ATR×2・合図が続く間は持ち続ける（損切りなし・ATR×1・ATR×2）から、"
                f"毎年1月に2022年1月からの成績で上位1個を選び直す（比率は公開ファイルの1日遅れの値、そろった月だけで数える）。"
                f"月の安定度：2023年から {r['安定度_2023年から']:.2f}・2023〜24年 {r['2023-2024']:.2f}・2025〜26年 {r['2025-2026']:.2f}・"
                f"2024年から {r['安定度_2024年から']:.2f}。ニセ200回の95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。"
                f"コスト2倍で{r['コスト2倍']:.2f}。仮想通貨の★との月の相関は平均{r['星との相関_平均']:.2f}。{extra}"
                "データが2021年12月からなので2019年からの★の確かめはできない。")
        rec(グループ="建玉の偏りの続き", 計画ID="LS2", 名前=f"{'ロング比率の逆張り・合図が続く間は持つ' if g != 'ずれ' else '上位トレーダーと全体のロング比率のずれ'}・毎年選び直す（{sn}・上位1個・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）",
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を持った晩ごと）",
            **{"1回の量": "選んだ1個、1銘柄ごとに入った日の ATR1本分＝資金の0.5%"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(g, sn, {k_: m[k_] for k_ in ("期間", "年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "rules": rules, "rank": rank_rows, "rank_add": lambda c: rank_rows(c, True),
     "record": record}[sys.argv[2]](sys.argv[1])
