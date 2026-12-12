#!/usr/bin/env python3
"""全体の口座のロング比率の逆張り（WC03b）を、正直な形で確かめる（2026-12-12）。

前の短期第2回（z2_lab.py）で、WC03 を分けた後に見つけた形（WC03b）は、年+7.8%・安定度1.22（2022年7月〜）だった。
ただし結果を見てから決めた形で、コストも想定だった。値動きではなく建玉の偏りを見るので、値幅ブレイクと違う動きをする見込みがある。
ここでは、設定の組を先に決め、毎年1月にその時点までの成績で選び直す形にして、見た値のコスト・ニセ200回で確かめる。

決まり（流す前に決めたもの）
  比率：Binance 先物の「全体の口座のロング・ショート比率」（count_long_short_ratio、5分ごと、2021年12月から）の対数。
        UTC の1日の最後の値をその日の値とする。
  遅れ：公開ファイルは1日遅れで出るので、日本時間9時の注文には「2日前の UTC の日の最後の値」（＝前の日の8時55分の値）を使う。
        （参考として、注文の直前（その日の8時55分）の値を使う形も別に流す）
  設定：比率の銘柄（自分・BTC）× 上下の幅 q（1割・2割・3割）× 順位を見る日数 N（180日・365日、半分そろうまで使わない）
        × 向き（逆張り：上から q→売り・下から q→買い／順張り：その逆）× 決済（翌朝9時／損切り ATR×1・利確 ATR×2・翌朝9時）＝48通り。
  入り：日本時間9時（日足の始値）に成行。1R＝前の日までの ATR(14)。量は1R＝資金の0.5%（選んだ数で割る）。
        損切り・利確は15分足でたどり、同じ15分に両方届いたら損切りを先とする。15分足が欠けている日は翌朝9時の決済にする。
  コスト：rank_lab と同じ見た値と想定。買いはスワップ年30%を1晩分。
  銘柄の組：ETH だけ・BTC と ETH・ETH と SOL（前の WC03b の組）。
  選び直し：毎年1月に、2022年1月〜前の年の12月の月ごとの成績で、6割以上の月で取引があり平均がプラスのものから、安定度の高い順に K 個（K＝1・3・5）。
            確かめは2023年1月〜2026年11月。
  ニセ：入る日をずらした4通り（同じ決済の決まり）から設定ごとにでたらめに1つ選び、同じ選び直しを200回。
  判定：データが2021年12月からなので、ランキングの★（2019年からの安定度）は出せない。同じ線を2023年1月からに当てはめて
        「★相当（期間が短いので参考）」とする：2023年1月からの安定度1.0以上・ニセの95%点より上・2023〜24年と2025〜26年がどちらも0.5以上・コスト2倍で0.5以上。
  違う動きか：2023年6月〜2026年11月の月の損益で、ランキングの見た値の★との相関を出す。

使い方：python3 -I -W ignore project/tools/ls_lab.py <キャッシュ> run|rank|rank_add|record（rank と record は run のあと）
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

OUT = os.path.join(HERE, "..", "research", "ls_ratio")
COINS = ("BTC", "ETH", "SOL")
SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH"), "ETHとSOL": ("ETH", "SOL")}
SID = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH"), "ETHとSOL": ("ES", "ETH・SOL")}
COSTS = {"見た値": RK.COST["見た値"], "想定": RK.COST["想定"]}
KS = (1, 3, 5)
NNULL = 200
SWAP = 30.0
NM = VB.NM
A0, T0, M1 = 60, 72, 119          # 学びの始まり 2022-01・確かめの始まり 2023-01・2026-11 の次（月の番号は2017-01が0）
W0 = VB.W0                        # 2023-06
SRCS, QS, NS_, DIRS, EXITS = ("自分", "BTC"), (0.1, 0.2, 0.3), (180, 365), (-1, 1), ("翌朝", "損切り利確")


def settings():
    return [(src, q, n, d, ex) for src in SRCS for q in QS for n in NS_ for d in DIRS for ex in EXITS]


def key(st):
    src, q, n, d, ex = st
    return f"{src}の比率|上下{int(q * 100)}%|{n}日|{'逆張り' if d < 0 else '順張り'}|{'損切りATR×1・利確ATR×2' if ex == '損切り利確' else '翌朝9時'}"


def ratio_day(cache, a):
    met = pd.read_csv(os.path.join(cache, f"{a}_metrics.csv"), parse_dates=["time"]).set_index("time")
    s = met["count_long_short_ratio"].astype(float)
    s = s[s > 0]
    return np.log(s).groupby(s.index.normalize()).last()


def q15(cache, a, idx):
    """15分足の高値・安値を、UTC の日（行）×15分（列、96本）に並べる。"""
    d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].sort_index()
    day = d.index.floor("D")
    slot = np.asarray((d.index - day) / pd.Timedelta(minutes=15)).astype(int)
    pos = pd.Index(idx).get_indexer(day)
    ok = pos >= 0
    out = {}
    for x, col in (("H", "high"), ("L", "low")):
        m = np.full((len(idx), 96), np.nan)
        m[pos[ok], slot[ok]] = d[col].to_numpy()[ok]
        out[x] = m
    out["full"] = np.isfinite(out["H"]).sum(axis=1) >= 90
    return out


def load_all(cache):
    F = {a: VB.feats(VB.load(cache, a)) for a in COINS}
    G = {a: ratio_day(cache, a) for a in COINS}
    for a in COINS:
        F[a]["q"] = q15(cache, a, F[a]["idx"])
    return F, G


def ranks(G, idx, n, lag):
    """取引日 idx ごとの、比率の過去 n 日の中での順位（lag＝2 なら2日前の UTC の日の値、1 なら前の日の値）。"""
    r = G.rolling(n, min_periods=n // 2).rank(pct=True)
    return r.reindex(idx - pd.Timedelta(days=lag)).to_numpy()


def exit_px(f, side, kind):
    """決済の値段。損切り利確は15分足でたどる（同じ15分に両方なら損切り）。"""
    o, c, atr = f["o"], f["c"], f["atr"]
    if kind == "翌朝":
        return c
    q = f["q"]
    up = side > 0
    stop = np.where(up, o - atr, o + atr)
    tp = np.where(up, o + 2 * atr, o - 2 * atr)
    with np.errstate(invalid="ignore"):
        hs = np.where(up[:, None], q["L"] <= stop[:, None], q["H"] >= stop[:, None])
        ht = np.where(up[:, None], q["H"] >= tp[:, None], q["L"] <= tp[:, None])
    big = 999
    i_s = np.where(hs.any(axis=1), hs.argmax(axis=1), big)
    i_t = np.where(ht.any(axis=1), ht.argmax(axis=1), big)
    px = np.where((i_s <= i_t) & (i_s < big), stop, np.where(i_t < big, tp, c))
    return np.where(q["full"], px, c)


_rk = {}


def rday(F, G, a, st, cost, lag=2, shift=0):
    src, q, n, d, ex = st
    f = F[a]
    sc = a if src == "自分" else "BTC"
    if (sc, a, n, lag) not in _rk:
        _rk[(sc, a, n, lag)] = ranks(G[sc], f["idx"], n, lag)
    r = _rk[(sc, a, n, lag)]
    with np.errstate(invalid="ignore"):
        raw = np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0))
    side = (raw * d).astype(float)
    side[~np.isfinite(r)] = 0
    if shift:
        live = np.flatnonzero(np.isfinite(r))
        seg = side[live]
        side = np.zeros_like(side)
        side[live] = np.roll(seg, shift)
    ok = (side != 0) & (f["atr"] > 0)
    s = np.where(ok, side, 1.0)
    px = exit_px(f, s, ex)
    e = f["o"]
    with np.errstate(invalid="ignore"):
        R = np.where(ok, (s * (px - e) - cost * e - (SWAP / 36500 * e) * (s > 0)) / f["atr"], 0.0)
    return np.nan_to_num(R), ok


def one(F, G, a, st, cost, lag=2, shift=0):
    R, hit = rday(F, G, a, st, cost, lag, shift)
    mi = F[a]["mi"]
    return np.bincount(mi, weights=R * 0.5, minlength=NM)[:NM], np.bincount(mi, weights=hit.astype(float), minlength=NM)[:NM]


def stab(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 3 and x.std(ddof=1) > 0 else np.nan


def walk(B, K):
    out, picks = np.full(NM, np.nan), {}
    for b in range(T0, M1, 12):
        tr = B[:, A0:b]
        act = (tr != 0).mean(axis=1)
        m, sd = tr.mean(axis=1), tr.std(axis=1)
        with np.errstate(all="ignore"):
            sc = np.where(sd > 0, m / sd * np.sqrt(12), -np.inf)
        sc[(act < 0.6) | (m <= 0)] = -np.inf
        top = np.argsort(-sc)[:K]
        top = top[np.isfinite(sc[top])]
        picks[b] = top
        e = min(b + 12, M1)
        out[b:e] = B[top, b:e].mean(axis=0) if len(top) else 0.0
    return out[T0:M1], picks


def star_months():
    M = pd.read_csv(os.path.join(RK.OUT, "months.csv"), index_col=0)
    E = pd.read_csv(os.path.join(RK.OUT, "entries.csv"))
    st = E[(E["コスト"] == "見た値") & (E["★"].astype(str) == "True")].sort_values("安定度", ascending=False)
    return M[[f"{i}|見た値" for i in st["id"]]], st["id"].iloc[0]


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F, G = load_all(cache)
    ST = settings()
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in COINS}
    CS, top1 = star_months()
    cheap = "RB2-ETH-1"
    rows, picks, months, store = [], [], {}, {}
    for lag in (2, 1):
        for cn, cost in COSTS.items():
            if lag == 1 and cn != "見た値":
                continue
            t0 = time.time()
            real = {a: [one(F, G, a, st, cost[a], lag) for st in ST] for a in COINS}
            dbl = {a: np.array([one(F, G, a, st, 2 * cost[a], lag)[0] for st in ST]) for a in COINS}
            nul = {}
            for a in COINS:
                n = int(np.isfinite(ranks(G[a], F[a]["idx"], 180, lag)).sum())
                arr = np.zeros((4, len(ST), NM))
                for z in range(1, 5):
                    for i, st in enumerate(ST):
                        sh = int(np.random.default_rng(zlib.crc32(f"ls{a}{key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))
                        arr[z - 1, i] = one(F, G, a, st, cost[a], lag, sh)[0]
                nul[a] = arr
            for sn, coins in SETS.items():
                R = sum(np.array([m for m, _ in real[a]]) for a in coins)
                N = sum(np.array([c for _, c in real[a]]) for a in coins)
                R2 = sum(dbl[a] for a in coins)
                NZ = sum(nul[a] for a in coins)
                rng = np.random.default_rng(zlib.crc32(f"ls{lag}{cn}{sn}".encode()))
                for K in KS:
                    x, pk = walk(R, K)
                    x2 = np.full(len(x), np.nan)
                    for b, top in pk.items():
                        e = min(b + 12, M1)
                        x2[b - T0:e - T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                    nl = []
                    for _ in range(NNULL):
                        zc = rng.integers(0, 4, len(ST))
                        nl.append(stab(walk(NZ[zc, np.arange(len(ST))], K)[0]))
                    nl = np.array(nl)
                    w = x[W0 - T0:]
                    cc = [float(np.corrcoef(w, CS[c].to_numpy())[0, 1]) for c in CS.columns]
                    t1, t2 = CS[f"{top1}|見た値"].to_numpy(), CS[f"{cheap}|見た値"].to_numpy()
                    tc = np.mean([N[top, b:min(b + 12, M1)].sum() / ((min(b + 12, M1) - b) / 12) for b, top in pk.items()])
                    eq = np.cumsum(x)
                    row = dict(遅れ="公開ファイル（2日前の値）" if lag == 2 else "参考：注文の直前の値", コスト=cn, 銘柄=sn, 選ぶ数=K,
                               安定度_2023年から=stab(x), **{"2023-2024": stab(x[:24]), "2025-2026": stab(x[24:])},
                               安定度_2023年6月から=stab(w), コスト2倍=stab(x2), 年=float(np.mean(x) * 12),
                               落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
                               ニセの平均=float(np.nanmean(nl)), ニセの95点=float(np.nanquantile(nl, 0.95)), ニセが本物以上=int((nl >= stab(x)).sum()),
                               年の取引回数=float(tc), 星との相関_平均=float(np.mean(cc)), 星との相関_最小=float(np.min(cc)), 星との相関_最大=float(np.max(cc)),
                               一位との相関=float(np.corrcoef(w, t1)[0, 1]), 一位だけ=stab(t1), 一位に25パーセント=stab(0.75 * t1 + 0.25 * w),
                               一位と半分ずつ=stab(0.5 * (t1 + w)), 安い星との相関=float(np.corrcoef(w, t2)[0, 1]), 安い星だけ=stab(t2),
                               安い星に25パーセント=stab(0.75 * t2 + 0.25 * w), 始める資金=max(yen[a] for a in coins) * K / RK.RISK)
                    ok = (row["安定度_2023年から"] >= 1.0 and row["安定度_2023年から"] > row["ニセの95点"] and row["2023-2024"] >= 0.5
                          and row["2025-2026"] >= 0.5 and row["コスト2倍"] >= 0.5)
                    row["判定"] = "★相当（参考）" if ok else "×"
                    rows.append(row)
                    months[(lag, cn, sn, K)] = x
                    for b, top in pk.items():
                        for i, t in enumerate(top):
                            picks.append(dict(遅れ=lag, コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=i + 1, 設定=key(ST[t])))
                    store[(lag, cn, sn, K)] = (pk, row)
            print("遅れ", lag, cn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    # 参考：前の WC03b の形そのもの（結果を見てから決めた形）
    ref = []
    for cn, cost in COSTS.items():
        for sn in ("ETHとSOL", "ETHだけ"):
            st = ("BTC", 0.2, 365, -1, "損切り利確")
            x = sum(one(F, G, a, st, cost[a], 2)[0] for a in SETS[sn])[T0:M1]
            ref.append(dict(形="前の WC03b（BTC の比率・上下2割・365日・逆張り・損切り利確）", コスト=cn, 銘柄=sn, 安定度_2023年から=stab(x),
                            **{"2023-2024": stab(x[:24]), "2025-2026": stab(x[24:])}, 安定度_2023年6月から=stab(x[W0 - T0:]), 年=float(np.mean(x) * 12)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame({f"{l}|{c}|{s}|上位{k}": v for (l, c, s, k), v in months.items()},
                 index=pd.period_range("2023-01", periods=M1 - T0, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "ls_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    cols = ["遅れ", "コスト", "銘柄", "選ぶ数", "安定度_2023年から", "2023-2024", "2025-2026", "安定度_2023年6月から", "コスト2倍", "ニセの平均", "ニセの95点",
            "ニセが本物以上", "年の取引回数", "星との相関_平均", "一位との相関", "一位だけ", "一位に25パーセント", "安い星だけ", "安い星に25パーセント", "始める資金", "判定"]
    print(D[cols].round(2).to_string(index=False))
    print(pd.DataFrame(ref).round(2).to_string(index=False))


def rank_rows(cache, add=False):
    """ランキングと同じ形の数字（公開ファイルの遅れ・見た値と想定・3つの組・上位1・3・5個）。add なら entries.csv・months.csv に足す。"""
    F, G = load_all(cache)
    ST = settings()
    with open(os.path.join(RK.tmp(cache), "ls_run.pkl"), "rb") as f:
        d = pickle.load(f)
    rows, months, trades = [], {}, {}
    for (lag, cn, sn, K), (pk, r) in d["store"].items():
        if lag != 2:
            continue
        cost = COSTS[cn]
        parts = {1: [], 2: []}
        for b, top in pk.items():
            y0 = pd.Timestamp(2017 + b // 12, 1, 1)
            y1 = y0 + pd.DateOffset(years=1)
            for t in top:
                for a in SETS[sn]:
                    idx = F[a]["idx"]
                    for mult in (1, 2):
                        R, ok = rday(F, G, a, ST[t], mult * cost[a], lag)
                        sel = np.asarray(ok & (idx >= y0) & (idx < y1))
                        parts[mult].append(pd.DataFrame(dict(d=idx[sel], R=R[sel], w=1.0 / len(top), coin=a)))
        tr, tr2 = (pd.concat(parts[k], ignore_index=True) for k in (1, 2))
        txt = (f"2023年1月から{r['安定度_2023年から']:.2f}（ニセの95%点{r['ニセの95点']:.2f}）・2023〜24年{r['2023-2024']:.2f}・"
               f"2025〜26年{r['2025-2026']:.2f}・コスト2倍{r['コスト2倍']:.2f}")
        meta = dict(id=f"LS-{SID[sn][0]}-{K}", 名前=f"全体の口座のロング比率の逆張り（上位{K}個を毎年選び直す）", なかま="建玉の偏り",
                    銘柄=SID[sn][1], 時間足="日足", 選び方="毎年1月に、2022年1月からの成績で選び直す（比率は公開ファイルの1日遅れの値）", 種類="正直",
                    メモ=("Binance 先物の全体の口座のロング・ショート比率が、過去180・365日の上から q なら売り・下から q なら買い（順張りも選べる）。"
                         "9時に成行、翌朝9時か損切り ATR×1・利確 ATR×2 で決済。データが2021年12月からなので2019年からの★の確かめはできない。"
                         f"同じ線を2023年からに当てはめると {r['判定']}（{txt}）"), 追加日="2026-12-12")
        er, em = RK.entry(meta, cn, tr, tr2, None, r["始める資金"])
        er["★の確かめ"] = "2019年からの確かめはできない（データが2021年12月から）。参考：" + txt
        rows.append(er)
        months[(meta["id"], cn)] = em
        trades[(cn, sn, K)] = (tr, r)
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    with open(os.path.join(RK.tmp(cache), "ls_trades.pkl"), "wb") as f:
        pickle.dump(dict(trades=trades, months=months), f)
    pd.set_option("display.width", 250)
    print(R_[["id", "コスト", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率", "最大の落ち込み", "年", "コスト2倍", "必要な資金"]].round(2).to_string(index=False))
    if add:
        RK.add_entries(rows, months)
        print("ランキングに足した", len(rows))


def record(cache):
    """results.csv に3行（見た値：3つの組の上位1個）。rank を先に流しておく。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "ls_trades.pkl"), "rb") as f:
        d = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%・SOL {100 * c['SOL']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for sn in ("ETHだけ", "BTCとETH", "ETHとSOL"):
        tr, r = d["trades"][("見た値", sn, 1)]
        T = tr[pd.to_datetime(tr.d) >= pd.Timestamp("2023-01-01")]
        end = pd.to_datetime(T.d).max().normalize()
        dl = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.normalize()).sum()
              .reindex(pd.date_range("2023-01-01", end, freq="D"), fill_value=0.0))
        tpy = len(T) / ((end - pd.Timestamp("2023-01-01")).days / 365.25)
        why = [t for t, bad in (("2023年からが1.0に届かない", r["安定度_2023年から"] < 1.0),
                                ("ニセの95%点より下", not r["安定度_2023年から"] > r["ニセの95点"]),
                                ("2023〜24年が0.5に届かない", r["2023-2024"] < 0.5), ("2025〜26年が0.5に届かない", r["2025-2026"] < 0.5),
                                ("コスト2倍で0.5に届かない", r["コスト2倍"] < 0.5)) if bad]
        memo = (f"Binance 先物の全体の口座のロング・ショート比率（公開ファイルの1日遅れの値）の、過去180・365日の中の順位で、上から q なら売り・下から q なら買い"
                f"（順張りも選べる）。日本時間9時に成行、翌朝9時か損切り ATR×1・利確 ATR×2 で決済。毎年1月に2022年1月からの成績で上位1個を選び直す（48通りから）。"
                f"月の安定度：2023年から {r['安定度_2023年から']:.2f}・2023〜24年 {r['2023-2024']:.2f}・2025〜26年 {r['2025-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。"
                f"コスト2倍で{r['コスト2倍']:.2f}。仮想通貨の★との月の相関は平均{r['星との相関_平均']:.2f}（{r['星との相関_最小']:.2f}〜{r['星との相関_最大']:.2f}）。"
                f"データが2021年12月からなので2019年からの★の確かめはできない。同じ線を2023年からに当てはめても届かない（{'・'.join(why) or 'なし'}）。")
        rec(グループ="全体の口座のロング比率の逆張り", 計画ID="LS", 名前=f"ロング比率の逆張り・毎年選び直す（{sn}・上位1個・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）",
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分）",
            **{"1回の量": "選んだ1個、1銘柄ごとに ATR1本分＝資金の0.5%"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(sn, {k_: m[k_] for k_ in ("期間", "年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    # 2026-12-12〜：ランキングの LS-* は、選び方を見直した ls2_lab.py の rank_add で載せる（ここの rank_add は使わない）
    {"run": run, "rank": rank_rows, "rank_add": lambda c: print("LS-* は ls2_lab.py rank_add で載せる（ls_ratio2.md）"),
     "record": record}[sys.argv[2]](sys.argv[1])
