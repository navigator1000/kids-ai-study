#!/usr/bin/env python3
"""ロング比率の逆張り（持ち続ける形、LSH）を、見つける時に見ていない10銘柄で確かめる（2026-12-17）。

決まりは project/research/ls_other.md（流す前に書いた）。計算は ls2_lab.py の「全体＋続ける」120通りと同じ道具
（合図・持ち続ける決済・選び直し・ニセ）を使い、銘柄と費用だけを変える。
  銘柄：XRP・BNB・DOGE・ADA・LTC・LINK・DOT・AVAX・TRX・BCH（BTC・ETH・SOL は見つける時に使ったので入れない）。
        比率が2022年1月1日〜2026年11月25日の日数の9割未満の銘柄は外す。
  費用：どの銘柄も往復0.10%（本番）と0.05%。コスト2倍は本番の2倍。買いのスワップは年30%を持った日ごと（ls2_lab と同じ）。
  効くか：本番・上位1個で、①10銘柄の2023年1月からの安定度の中央値0.5以上 ②7割以上の銘柄でプラス
          ③10銘柄の平均の安定度がニセ（200回の番号をそろえて平均）の95%点より上、の3つを全部満たすか。
  2つめ：LSH-ETH-1 が毎年選んだ設定を、その年にそのまま10銘柄に当てる（選び直さない）。

使い方：python3 -I -W ignore project/tools/lsx_lab.py <キャッシュ> fetch|check|run
  fetch：10銘柄・BTC・ETH の比率（data.binance.vision）と、ETH・10銘柄の現物の日足と15分足（data-api.binance.vision）を取る。
  check：データの抜けを数え（ls_other/data.csv）、ETH の LSH（見た値・想定 × 上位1・3・5個）を ls_ratio2/wf.csv と比べる
         （取り直したデータのままと、前のデータに合わせた形。ls_other/check.csv）。
  run：銘柄ごと（ls_other/coins.csv）・10銘柄の平均（pool.csv）・ETH の設定をそのまま当てた形（transfer.csv）。
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ls2_lab as L2  # noqa: E402
import binance_futures_data as BF  # noqa: E402
import marketdata as MD  # noqa: E402

LS, VB = L2.LS, L2.VB
NEW = ("XRP", "BNB", "DOGE", "ADA", "LTC", "LINK", "DOT", "AVAX", "TRX", "BCH")
OUT = os.path.join(HERE, "..", "research", "ls_other")
CX = {"往復0.10%": 0.0010, "往復0.05%": 0.0005}
MAIN = "往復0.10%"
KS = (1, 3)
NNULL = 200
A0, T0, M1, NM = L2.A0, L2.T0, L2.M1, L2.NM
ST = L2.settings()
GI = np.array([i for i, st in enumerate(ST) if L2.GROUPS["全体＋続ける"](st)])
D0, D1 = pd.Timestamp("2022-01-01"), BF.END
YEARS = (2023, 2024, 2025, 2026)


def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    for a in ("BTC", "ETH") + NEW:
        BF.metrics(cache, a)
        print(a, "比率", f"{time.time() - t0:.0f}秒", flush=True)
    for a in ("ETH",) + NEW:
        p = os.path.join(cache, f"{a}.csv")
        if not os.path.exists(p):
            MD.binance_klines(f"{a}USDT", "1d", "2017-08-01").to_csv(p)
        p = os.path.join(cache, f"{a}_15m.csv")
        if not os.path.exists(p):
            d = MD.binance_klines_fast(f"{a}USDT", "15m", "2021-11-01", "2026-12-01")
            d[["open", "high", "low", "close"]].to_csv(p)
        print(a, "値段", f"{time.time() - t0:.0f}秒", flush=True)


def load(cache, coins):
    F = {}
    for a in coins:
        F[a] = VB.feats(VB.load(cache, a))
        F[a]["q"] = LS.q15(cache, a, F[a]["idx"])
    G = {("全体", a): LS.ratio_day(cache, a) for a in set(coins) | {"BTC"}}
    return F, G


def collect(F, G, a, costs):
    """「全体＋続ける」120通りの月の損益（費用ごと、コスト2倍、ニセ4通り）と、比率がそろった月・取引の数。"""
    D = dict(real={cn: np.zeros((len(ST), NM)) for cn in costs}, dbl={cn: np.zeros((len(ST), NM)) for cn in costs},
             nul={cn: np.zeros((4, len(ST), NM)) for cn in costs}, V=np.zeros((len(ST), NM), bool),
             cnt=np.zeros((len(ST), NM)))
    for i in GI:
        st = ST[i]
        p = L2.path(F, G, a, st)
        D["V"][i] = L2.month(F, a, p[5].astype(float)) > 0
        D["cnt"][i] = L2.month(F, a, p[3].astype(float))
        for cn, c in costs.items():
            D["real"][cn][i] = L2.month(F, a, L2.r_of(p, c) * 0.5)
            D["dbl"][cn][i] = L2.month(F, a, L2.r_of(p, 2 * c) * 0.5)
        n = int(p[5].sum())
        for z in range(1, 5):
            pz = L2.path(F, G, a, st, L2.seed_shift(a, st, z, n))
            for cn, c in costs.items():
                D["nul"][cn][z - 1, i] = L2.month(F, a, L2.r_of(pz, c) * 0.5)
    return D


def wf(D, cn, K, tag):
    """ls2_lab.evaluate と同じ選び直し・コスト2倍・ニセ200回。戻り値は（本物の月・コスト2倍の月・ニセ200回の月・選んだ設定）。"""
    R, R2, NZ, VV = D["real"][cn][GI], D["dbl"][cn][GI], D["nul"][cn][:, GI], D["V"][GI]
    x, pk = L2.walk(R, VV, K)
    x2 = np.full(len(x), np.nan)
    for b, top in pk.items():
        e = min(b + 12, M1)
        x2[b - T0:e - T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
    rng = np.random.default_rng(zlib.crc32(tag.encode()))
    nls = np.array([L2.walk(NZ[rng.integers(0, 4, len(GI)), np.arange(len(GI))], VV, K)[0] for _ in range(NNULL)])
    return x, x2, nls, pk


def row_of(x, x2, nls):
    s = L2.stab
    nl = np.array([s(v) for v in nls])
    r = {"安定度_2023年から": s(x), "2023-2024": s(x[:24]), "2025-2026": s(x[24:]), "安定度_2024年から": s(x[12:]),
         "コスト2倍": s(x2) if x2 is not None else np.nan, "年": float(np.mean(x) * 12),
         "落ち込み": float((np.maximum.accumulate(np.cumsum(x)) - np.cumsum(x)).max()),
         "ニセの平均": float(np.nanmean(nl)), "ニセの95点": float(np.nanquantile(nl, 0.95)),
         **{f"{y}年": float(np.sum(x[(y - 2023) * 12:(y - 2022) * 12])) for y in YEARS}}
    ok = (r["安定度_2023年から"] >= 1.0 and r["安定度_2023年から"] > r["ニセの95点"] and r["2023-2024"] >= 0.5
          and r["2025-2026"] >= 0.5 and r["コスト2倍"] >= 0.5)
    r["判定"] = "★相当（参考）" if ok else "×"
    return r


def coverage(cache, a):
    days = pd.date_range(D0, D1, freq="D")
    g = LS.ratio_day(cache, a)
    rr = g.reindex(days).notna().mean()
    out = {"銘柄": a, "比率がそろった日の割合": float(rr)}
    if a != "BTC":
        d = VB.load(cache, a)
        d = d[(d.index >= D0) & (d.index < "2026-12-01")]
        q = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        q = q[(q.index >= D0) & (q.index < "2026-12-01")]
        nd = len(pd.date_range(D0, "2026-11-30", freq="D"))
        out.update({"日足の日数": len(d), "日足の抜け": nd - len(d), "15分足の本数": len(q), "15分足の抜け": nd * 96 - len(q),
                    "日足の始まり": str(VB.load(cache, a).index[0].date())})
    out["使う"] = out["比率がそろった日の割合"] >= 0.9
    return out


CHK = ("安定度_2023年から", "2023-2024", "2025-2026", "安定度_2024年から", "コスト2倍", "年", "落ち込み", "ニセの平均", "ニセの95点")
REAL = CHK[:7]


def check(cache):
    os.makedirs(OUT, exist_ok=True)
    C = pd.DataFrame([coverage(cache, a) for a in ("BTC", "ETH") + NEW])
    C.to_csv(os.path.join(OUT, "data.csv"), index=False)
    print(C.to_string(index=False))
    # ETH の LSH（全体＋続ける・ETHだけ）を前の数字（ls_ratio2/wf.csv）と比べる。取り直したデータのままと、前のデータに合わせた形
    # （前の日足は2026-11-16まで。前の BTC の比率は2026-03-21の値が、今のファイルの3月22日0時の値と同じだった。どちらも流す前に調べてわかったこと。ls_other.md）
    W = pd.read_csv(os.path.join(HERE, "..", "research", "ls_ratio2", "wf.csv"))
    orig, rows = VB.load, []
    for name, end, fix in (("取り直したデータ", None, False),
                           ("前のデータに合わせる（日足は2026-11-16まで・BTC の比率の2026-03-21を3月22日0時の値に）", "2026-11-17", True)):
        VB.load = (lambda c, a, e=end: orig(c, a).loc[lambda d: d.index < e]) if end else orig
        L2._rk.clear()
        F, G = load(cache, ("ETH",))
        if fix:
            met = pd.read_csv(os.path.join(cache, "BTC_metrics.csv"), parse_dates=["time"]).set_index("time")
            G[("全体", "BTC")].loc[pd.Timestamp("2026-03-21")] = np.log(float(met.loc[pd.Timestamp("2026-03-22 00:00"), "count_long_short_ratio"]))
        D = collect(F, G, "ETH", {cn: L2.COSTS[cn]["ETH"] for cn in ("見た値", "想定")})
        for cn in ("見た値", "想定"):
            for K in (1, 3, 5):
                r = row_of(*wf(D, cn, K, f"ls2全体＋続ける{cn}ETHだけ{K}")[:3])
                w = W[(W["組"] == "全体＋続ける") & (W["コスト"] == cn) & (W["銘柄"] == "ETHだけ") & (W["選ぶ数"] == K)].iloc[0]
                rows.append({"データ": name, "コスト": cn, "選ぶ数": K, "本物の差の最大": max(abs(r[c] - w[c]) for c in REAL),
                             **{c: r[c] for c in CHK}, **{f"前の{c}": float(w[c]) for c in CHK}})
    VB.load = orig
    L2._rk.clear()
    K_ = pd.DataFrame(rows)
    K_.to_csv(os.path.join(OUT, "check.csv"), index=False)
    print(K_[["データ", "コスト", "選ぶ数", "本物の差の最大", "安定度_2023年から", "前の安定度_2023年から", "ニセの95点",
              "前のニセの95点"]].round(4).to_string(index=False))
    print("ETH の費用（見た値・想定、往復）", L2.COSTS["見た値"]["ETH"], L2.COSTS["想定"]["ETH"])


def picks_text(pk):
    return " / ".join(f"{2017 + b // 12}:" + "・".join(L2.key(ST[GI[t]]) for t in top) for b, top in pk.items())


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    C = pd.read_csv(os.path.join(OUT, "data.csv"))
    use = [a for a in NEW if bool(C.set_index("銘柄").loc[a, "使う"])]
    coins = ("ETH",) + tuple(use)
    t0 = time.time()
    F, G = load(cache, coins)
    rows, keep, Ds = [], {}, {}
    for a in coins:
        D = collect(F, G, a, CX)
        Ds[a] = D
        for cn in CX:
            for K in KS:
                x, x2, nls, pk = wf(D, cn, K, f"lsx{a}{cn}{K}")
                tc = np.mean([D["cnt"][GI][top, b:min(b + 12, M1)].sum() / ((min(b + 12, M1) - b) / 12) for b, top in pk.items()])
                rows.append({"銘柄": a, "使い方": "参考（見つける時に使った）" if a == "ETH" else "確かめ", "コスト": cn, "選ぶ数": K,
                             **row_of(x, x2, nls), "年の取引回数": float(tc), "選んだ設定": picks_text(pk)})
                keep[(a, cn, K)] = (x, x2, nls)
        print(a, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "coins.csv"), index=False)
    # 10銘柄の平均（ニセは200回の番号をそろえて平均）
    prow = []
    for cn in CX:
        for K in KS:
            xs = np.mean([keep[(a, cn, K)][0] for a in use], axis=0)
            x2 = np.mean([keep[(a, cn, K)][1] for a in use], axis=0)
            nls = np.mean([keep[(a, cn, K)][2] for a in use], axis=0)
            sub = R[(R["使い方"] == "確かめ") & (R["コスト"] == cn) & (R["選ぶ数"] == K)]
            med = float(sub["安定度_2023年から"].median())
            npos = int((sub["安定度_2023年から"] > 0).sum())
            r = row_of(xs, x2, nls)
            c1, c2, c3 = med >= 0.5, npos >= 0.7 * len(use), r["安定度_2023年から"] > r["ニセの95点"]
            prow.append({"コスト": cn, "選ぶ数": K, "銘柄の数": len(use), "中央値_2023年から": med, "プラスの銘柄": npos,
                         **{f"平均の{k}": v for k, v in r.items()}, "①中央値0.5以上": c1, "②7割以上プラス": c2, "③平均がニセの95点より上": c3,
                         "答え": "効く" if c1 and c2 and c3 else ("偶然の見込みが高い" if not (c1 or c2 or c3) else "はっきりしない")})
    P = pd.DataFrame(prow)
    P.to_csv(os.path.join(OUT, "pool.csv"), index=False)
    # ETH で選ばれた設定をそのまま当てる
    pk0 = pd.read_csv(os.path.join(HERE, "..", "research", "ls_ratio2", "picks.csv"))
    pk0 = pk0[(pk0["組"] == "全体＋続ける") & (pk0["コスト"] == "見た値") & (pk0["銘柄"] == "ETHだけ") & (pk0["選ぶ数"] == 1)]
    kidx = {L2.key(st): i for i, st in enumerate(ST)}
    yset = {int(r_["年"]): kidx[r_["設定"]] for _, r_ in pk0.iterrows()}
    trow = []
    for a in coins:
        D = Ds[a]
        x = np.zeros(M1 - T0)
        x2 = np.zeros(M1 - T0)
        for y, i in yset.items():
            b = (y - 2017) * 12
            e = min(b + 12, M1)
            x[b - T0:e - T0] = D["real"][MAIN][i, b:e]
            x2[b - T0:e - T0] = D["dbl"][MAIN][i, b:e]
        rng = np.random.default_rng(zlib.crc32(f"lsxT{a}".encode()))
        nls = []
        for _ in range(NNULL):
            v = np.zeros(M1 - T0)
            for y, i in yset.items():
                b = (y - 2017) * 12
                e = min(b + 12, M1)
                v[b - T0:e - T0] = D["nul"][MAIN][rng.integers(0, 4), i, b:e]
            nls.append(v)
        trow.append({"銘柄": a, "使い方": "参考（見つける時に使った）" if a == "ETH" else "確かめ", "コスト": MAIN,
                     **row_of(x, x2, np.array(nls)), "設定": " / ".join(f"{y}:{L2.key(ST[i])}" for y, i in yset.items())})
    T = pd.DataFrame(trow)
    T.to_csv(os.path.join(OUT, "transfer.csv"), index=False)
    pd.set_option("display.width", 250)
    cols = ["銘柄", "安定度_2023年から", "2023-2024", "2025-2026", "安定度_2024年から", "コスト2倍", "ニセの95点", "年", "判定"]
    for cn in CX:
        for K in KS:
            print(f"--- {cn} 上位{K}個")
            print(R[(R["コスト"] == cn) & (R["選ぶ数"] == K)][cols + ["年の取引回数"]].round(2).to_string(index=False))
    print(P[["コスト", "選ぶ数", "中央値_2023年から", "プラスの銘柄", "平均の安定度_2023年から", "平均のニセの95点", "平均の2023-2024",
             "平均の2025-2026", "平均のコスト2倍", "答え"]].round(2).to_string(index=False))
    print("--- ETH の設定をそのまま当てる", MAIN)
    print(T[cols].round(2).to_string(index=False))
    print("ETH の設定：", T["設定"].iloc[0])


if __name__ == "__main__":
    cache, mode = sys.argv[1], sys.argv[2]
    {"fetch": fetch, "check": check, "run": run}[mode](cache)
