#!/usr/bin/env python3
"""オススメの形を Deribit の無期限先物の値段で確かめる（2026-12-20、計画書 research/deribit_check.md）。

ねらい：オススメの形（値幅ブレイクを毎年選び直す BTC・ETH の形）と第2部の P5 の量が、Binance・コインベースとは別の第3の値段
（Deribit の BTC-PERPETUAL・ETH-PERPETUAL）でも残るかを見る。決まりは計画書に流す前に固定した。
  A：Binance で選び、Binance で取引（今まで）。D：Binance で選び、Deribit の値段で取引。
  費用は Vantage の仕様どおり（vs_lab.py）と、それにすべり0.02%・0.05%を足したもの。期間は2020年1月〜2026年11月。
  安定度は rank_lab.stab（標本の標準偏差）で数える。

使い方：
  python3 -I -W ignore project/tools/dr_lab.py - fetch <保存先>
      Deribit の1時間足を <保存先>（新しいフォルダ）に {銘柄}_1h.csv で取る（公開 API・1回200日分ずつ）。
  python3 -I -W ignore project/tools/dr_lab.py <cache_bw> build <保存先>
      1時間足から「<cache_bw>_deribit_cb」に、UTC 0時（日本時間9時）に始まる日足（{銘柄}.csv）と6時間足（{銘柄}_6h.csv）を作り、
      Binance との値段の差を research/deribit_check/check.csv に書く。名前が _cb で終わるので、21時の回の日足は
      cb_lab.bars_cb が6時間足から作る。
  python3 -I -W ignore project/tools/dr_lab.py <cache_bw> run
      family.csv（形16個）・p5.csv（使う候補×P5）・months.csv を書く。
"""
import json
import os
import sys
import time
import urllib.request
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cs2v_lab as V  # noqa: E402  （読み込むと vs_lab・cb_lab も読み込まれ、費用の差し替えと _cb のキャッシュの日足づくりが入る）

VS, C2, TL, L, P, RK, VB = V.VS, V.C2, V.TL, V.L, V.P, V.RK, V.VB
CB, WL = VS.CB, VS.WL
OUT = os.path.join(HERE, "..", "research", "deribit_check")
UA = {"User-Agent": "Mozilla/5.0"}
API = "https://www.deribit.com/api/v2/public/get_tradingview_chart_data"
INST = {"BTC": ("BTC-PERPETUAL", "2018-08-14"), "ETH": ("ETH-PERPETUAL", "2019-03-14")}
T_END = pd.Timestamp("2026-12-02")                       # 取る終わり
D_LAST = pd.Timestamp("2026-11-30")                      # 9時の日足の最後の日（Binance の VB.load と同じ）
H6_END = D_LAST + pd.Timedelta(hours=36)                 # 21時の回の最後の日（11月30日21時〜12月1日21時）まで
E0 = pd.Timestamp("2020-01-01")                          # 比べる期間の始まり
COINS = ("BTC", "ETH")
VARS = ("仕様どおり", "仕様どおり＋すべり0.02%", "仕様どおり＋すべり0.05%")
FORMS = {"1回": (0,), "2回": (0, 12)}
KS = (1, 3, 5, 10)
CANDS = {"RB": "RB2-BE-1", "S1W": "S1W2-BE-1"}
NM, I0 = C2.NM, C2.I0
S20 = 12                                                 # 95か月（2019年1月〜）のうち2020年1月の番号


def _get(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            res = d.get("result") if isinstance(d, dict) else None
            if not isinstance(res, dict) or res.get("status") not in ("ok", "no_data"):
                raise RuntimeError(str(d)[:200])
            return res
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def fetch(dest):
    os.makedirs(dest, exist_ok=True)
    ms = lambda t: int(t.value // 10**6)  # noqa: E731
    for coin, (inst, start) in INST.items():
        parts, t = [], pd.Timestamp(start)
        while t < T_END:
            t2 = min(t + pd.Timedelta(days=200), T_END)
            r = _get(f"{API}?instrument_name={inst}&start_timestamp={ms(t)}&end_timestamp={ms(t2)}&resolution=60")
            if r.get("status") == "ok" and r.get("ticks"):
                assert len(r["ticks"]) < 5000, "1回で取れる本数の上限に届いた（古い側が欠ける）"
                parts.append(pd.DataFrame({x: r[x] for x in ("ticks", "open", "high", "low", "close", "volume")}))
            t = t2
            time.sleep(0.3)
        df = pd.concat(parts, ignore_index=True).rename(columns={"ticks": "t"})
        df["t"] = pd.to_datetime(df["t"], unit="ms")
        df = df.drop_duplicates("t").sort_values("t")
        df = df[df.t < T_END]
        df[["t", "open", "high", "low", "close", "volume"]].to_csv(os.path.join(dest, f"{coin}_1h.csv"), index=False)
        print(coin, inst, len(df), df.t.iloc[0], df.t.iloc[-1], flush=True)


def build(cache, src):
    out = cache.rstrip("/") + "_deribit_cb"
    os.makedirs(out, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    for coin in COINS:
        d = pd.read_csv(os.path.join(src, f"{coin}_1h.csv"), index_col=0, parse_dates=True)
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        d = d[~d.index.duplicated()].sort_index()
        assert (d.index == d.index.floor("h")).all(), "1時間足の時刻がちょうどの時でない"
        d = d[d.index < H6_END]
        agg = lambda g: pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(),  # noqa: E731
                                          close=g["close"].last(), n=g["close"].count())).dropna()
        h6, day = agg(d.resample("6h")), agg(d.resample("1D"))
        h6[["open", "high", "low", "close"]].to_csv(os.path.join(out, f"{coin}_6h.csv"), index_label="t")
        day = day[day.index <= D_LAST]
        day[["open", "high", "low", "close"]].to_csv(os.path.join(out, f"{coin}.csv"), index_label="t")
        full = pd.date_range(day.index[0], D_LAST, freq="D")
        print(coin, "日足", len(day), day.index[0].date(), "〜", day.index[-1].date(), "抜けた日", len(full.difference(day.index)),
              "1時間足が24本そろわない日", int((day.n < 24).sum()), "（2020年から", int((day.n[day.index >= E0] < 24).sum()), "）",
              "20本未満の日", int((day.n < 20).sum()), "6時間足", len(h6), "6本そろわない6時間足", int((h6.n < 6).sum()), flush=True)
    check(cache, out)


def check(cache, dr):
    """2つの値段の違い（2020年1月〜2026年11月）：終値・高値・安値の差と、日々の動きの相関、線に届いたかの違い。"""
    rows = []
    for h in (0, 12):
        FB, FD = TL.load(cache, COINS, h), TL.load(dr, COINS, h)
        for a in COINS:
            b, c = FB[a], FD[a]
            j = pd.Index(b["idx"]).intersection(pd.Index(c["idx"]))
            j = j[(j >= E0) & (j <= D_LAST)]
            ib, ic = pd.Index(b["idx"]).get_indexer(j), pd.Index(c["idx"]).get_indexer(j)
            dif = {x: c[x][ic] / b[x][ib] - 1 for x in ("c", "h", "l")}
            rb, rc = np.diff(np.log(b["c"][ib])), np.diff(np.log(c["c"][ic]))
            nb = int(((pd.Index(b["idx"]) >= E0) & (pd.Index(b["idx"]) <= D_LAST)).sum())
            row = dict(回=TL.JST[h], 銘柄=a, Binanceの日_2020年から=nb, 両方ある日=len(j),
                       **{f"{nm}の差_{q}": 100 * float(f(np.abs(dif[x]))) for x, nm in (("c", "終値"), ("h", "高値"), ("l", "安値"))
                          for q, f in (("中央値", np.median), ("99点", lambda v: np.quantile(v, 0.99)), ("最大", np.max))},
                       終値の差が1パーセント超の日=int((np.abs(dif["c"]) > 0.01).sum()), 日々の動きの相関=float(np.corrcoef(rb, rc)[0, 1]),
                       ATRの比_中央値=float(np.nanmedian(c["atr"][ic] / b["atr"][ib])))
            for k in (0.5, 1.0):
                for s in (1, -1):
                    with np.errstate(invalid="ignore"):
                        hb = (b["h"][ib] >= b["o"][ib] + k * b["rng"][ib]) if s > 0 else (b["l"][ib] <= b["o"][ib] - k * b["rng"][ib])
                        hc = (c["h"][ic] >= c["o"][ic] + k * c["rng"][ic]) if s > 0 else (c["l"][ic] <= c["o"][ic] - k * c["rng"][ic])
                    ok = np.isfinite(b["rng"][ib]) & np.isfinite(c["rng"][ic])
                    row[f"k{k}{'買い' if s > 0 else '売り'}_届いた日_Binance"] = int((hb & ok).sum())
                    row[f"k{k}{'買い' if s > 0 else '売り'}_違う日"] = int(((hb != hc) & ok).sum())
            rows.append(row)
            big = np.argsort(-np.abs(dif["c"]))[:3]
            print(f"回{TL.JST[h]} {a}：終値の差が大きい日 " + "・".join(f"{j[i].date()} {100 * dif['c'][i]:+.2f}%" for i in big), flush=True)
    D = pd.DataFrame(rows)
    D.round(4).to_csv(os.path.join(OUT, "check.csv"), index=False)
    pd.set_option("display.width", 320)
    print(D.round(3).T.to_string())


def st20(mon):
    """95か月（2019年1月〜2026年11月）の月の損益から、2020年からの数字。"""
    s, m = RK.stab, mon[S20:]
    eq = np.cumsum(m)
    return {"安定度_2020年から": s(m), "2021-2023": s(mon[24:60]), "2024-2026": s(mon[60:]), "安定度_2023年6月から": s(mon[I0:]),
            "年_2020年から": float(m.mean() * 12), "落ち込み_2020年から": float((np.maximum.accumulate(eq) - eq).max()),
            "プラスの年_2020年から": f"{sum(m[i:i + 12].sum() > 0 for i in range(0, len(m), 12))}/{(len(m) + 11) // 12}"}


def p5_eval(T, n, seed):
    """V.evaluate と同じ量の入れ替えのニセ（銘柄×年の中で入れ替え）で、2020年からの数字を見る。"""
    sz, _ = V.p5_size(T, n)
    m20 = (T.d >= E0).to_numpy()
    miss = V.p5_size(T[m20].reset_index(drop=True), n)[1]
    mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
    rw, rw2 = (T.R * T.w * 0.5).to_numpy(), (T.R2 * T.w2 * 0.5).to_numpy()
    bc = lambda x: np.bincount(mi, weights=x, minlength=NM)[:NM]  # noqa: E731
    mon0, mon1 = bc(rw), bc(rw * sz)
    b0, r1 = st20(mon0), st20(mon1)
    g = T.groupby(["d", "coin", "s", "h"], sort=False).ngroup().to_numpy()
    gs = pd.Series(sz).groupby(g).first().to_numpy()
    assert np.allclose(gs[g], sz)
    gcoin = pd.Series(T.coin.to_numpy()).groupby(g).first().to_numpy()
    gyr = pd.Series(T.d.dt.year.to_numpy()).groupby(g).first().to_numpy()
    blocks = [np.flatnonzero((gcoin == a) & (gyr == Y)) for a in COINS for Y in range(2019, 2027)]
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    ns = []
    for _ in range(C2.NNULL):
        q = gs.copy()
        for bl in blocks:
            q[bl] = gs[rng.permutation(bl)]
        ns.append(RK.stab(bc(rw * q[g])[S20:]))
    hi, lo = (sz == C2.BIG) & m20, (sz == C2.SMALL) & m20
    row = dict(**r1, コスト2倍_2020年から=RK.stab(bc(rw2 * sz)[S20:]), もとの2020年から=b0["安定度_2020年から"],
               もとの2021_2023=b0["2021-2023"], もとの2024_2026=b0["2024-2026"], もとのコスト2倍=RK.stab(bc(rw2)[S20:]),
               もとの年=b0["年_2020年から"], もとの落ち込み=b0["落ち込み_2020年から"],
               上乗せ_2020年から=r1["安定度_2020年から"] - b0["安定度_2020年から"], 入れ替えたニセの95点=float(np.quantile(ns, 0.95)),
               ニセが本物以上の割合=100 * float((np.array(ns) >= r1["安定度_2020年から"]).mean()),
               取引の数=int(m20.sum()), 数えられない取引=miss, 平均の量=float(sz[m20].mean()),
               大きくした取引の平均R=float(T.R[hi].mean()), 小さくした取引の平均R=float(T.R[lo].mean()),
               安定度_2019年から=RK.stab(mon1), もとの2019年から=RK.stab(mon0))
    ok3 = (row["安定度_2020年から"] >= 1.0 and row["2021-2023"] >= 0.5 and row["2024-2026"] >= 0.5 and row["コスト2倍_2020年から"] >= 0.5)
    better = row["安定度_2020年から"] > row["もとの2020年から"]
    star = (ok3 and better and row["安定度_2020年から"] > row["入れ替えたニセの95点"]
            and row["2021-2023"] >= row["もとの2021_2023"] and row["2024-2026"] >= row["もとの2024_2026"])
    row["判定"] = "★" if star else ("△" if ok3 and better else "×")
    return row, mon0, mon1, sz


def same_class(n_a, n_d):
    """前の20日の上がった日の数で決まる量の区分（11日以上・10日・9日以下）が、2つの値段で同じになった日の割合（2020年から）。"""
    out = {}
    for a in COINS:
        x, y = n_a[a], n_d[a].reindex(n_a[a].index)
        m = (x.index >= E0) & (x.index <= D_LAST) & x.notna().to_numpy() & y.notna().to_numpy()
        out[a] = 100 * float((np.sign(x[m] - 10) == np.sign(y[m] - 10)).mean())
    return out


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    dr = cache.rstrip("/") + "_deribit_cb"
    coins = TL.SETS["BTCとETH"]
    n_bn, n_dr = V.updays(cache), V.updays(dr)
    cls = same_class(n_bn, n_dr)
    print("量の区分が Binance と Deribit で同じだった日の割合（2020年から）", {a: round(v, 1) for a, v in cls.items()}, flush=True)
    ref = pd.read_csv(os.path.join(V.OUT, "result.csv"))
    fam_rows, p5_rows, mons = [], [], {}
    for var in VARS:
        VS.CUR.update(VS.VARIANTS[var])
        cost = {a: v + VS.CUR["slip"] for a, v in V.COST.items()}
        for fam in ("RB", "S1W"):
            ST = P.family(fam, len(coins))
            SB = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
            SD = {h: TL.Session(dr, coins, h, ST, cost) for h in (0, 12)}
            for form, hs in FORMS.items():
                for K in KS:
                    pk = {h: WL.walk(SB[h].R, K)[1] for h in hs}
                    rid = VS.rid(fam, form, "BTCとETH", K)
                    xs = {}
                    for g, S in (("A", SB), ("D", SD)):
                        x = sum(CB.apply(pk[h], S[h].R) for h in hs) / len(hs)
                        x2 = sum(CB.apply(pk[h], S[h].R2) for h in hs) / len(hs)
                        xs[g] = x
                        row = dict(費用=var, 組=g, id=rid, 家族=fam, 形=form, 選ぶ数=K, **st20(x), コスト2倍_2020年から=RK.stab(x2[S20:]),
                                   安定度_2019年から=RK.stab(x))
                        row["判定"] = "★相当" if (row["安定度_2020年から"] >= 1.0 and row["2021-2023"] >= 0.5 and row["2024-2026"] >= 0.5
                                                and row["コスト2倍_2020年から"] >= 0.5) else "×"
                        if g == "D":
                            row["Aとの月の相関"] = float(np.corrcoef(xs["A"][S20:], x[S20:])[0, 1])
                        fam_rows.append(row)
                        mons[f"{rid}｜{g}｜{var}"] = x
            cand = CANDS[fam]
            TT = {}
            for g, S_tr, n in (("A", SB, n_bn), ("D", SD, n_dr)):
                T = V.trades(fam, SB, S_tr, cost)
                TT[g] = T
                row, mon0, mon1, sz = p5_eval(T, n, f"dr{cand}{g}{var}")
                row = dict(候補=f"{cand}×P5", 組=g, 費用=var, **row)
                fr = [r for r in fam_rows if r["id"] == cand and r["組"] == g and r["費用"] == var][0]
                row["形の表との差"] = abs(fr["安定度_2019年から"] - row["もとの2019年から"])
                if g == "A":
                    r0 = ref[(ref.候補 == f"{cand}×P5") & (ref.値段 == "A：Binance") & (ref.費用 == var)].iloc[0]
                    row["前の確かめとの差"] = max(abs(r0["安定度_2019年から"] - row["安定度_2019年から"]),
                                          abs(r0["もとの2019年から"] - row["もとの2019年から"]))
                else:
                    a = p5_rows[-1]
                    row["Aとの月の相関_P5"] = float(np.corrcoef(mons[f"{cand}×P5｜A｜{var}"][S20:], mon1[S20:])[0, 1])
                    key = lambda T: set(zip(T.d[T.d >= E0], T.coin[T.d >= E0], T.s[T.d >= E0], T.h[T.d >= E0]))  # noqa: E731
                    ka, kd = key(TT["A"]), key(T)
                    row["Aの取引のうちDにもある割合"] = 100 * len(ka & kd) / len(ka)
                    row["Dの取引のうちAにもある割合"] = 100 * len(ka & kd) / len(kd)
                    row["上乗せの差_DからA"] = row["上乗せ_2020年から"] - a["上乗せ_2020年から"]
                p5_rows.append(row)
                mons[f"{cand}×P5｜{g}｜{var}"] = mon1
                mons[f"{cand}（もと・取引から）｜{g}｜{var}"] = mon0
                print(cand, g, var, "2020年から", round(row["安定度_2020年から"], 3), "もと", round(row["もとの2020年から"], 3),
                      "ニセ95", round(row["入れ替えたニセの95点"], 3), "コスト2倍", round(row["コスト2倍_2020年から"], 3), row["判定"],
                      "確かめの差", round(row.get("前の確かめとの差", row["形の表との差"]), 5), f"{time.time() - t0:.0f}秒", flush=True)
    F, Q = pd.DataFrame(fam_rows), pd.DataFrame(p5_rows)
    assert (Q.形の表との差 < 1e-6).all(), "取引から数えたもとの手法と、形の表の数字が違う"
    assert (Q.前の確かめとの差.dropna() < 1e-3).all(), "A が前の確かめ（conf_size2_check）と違う"
    F.round(4).to_csv(os.path.join(OUT, "family.csv"), index=False)
    Q.round(4).to_csv(os.path.join(OUT, "p5.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    idx = ["費用", "id"]
    W = F.pivot_table(index=idx, columns="組", values=["安定度_2020年から", "2021-2023", "2024-2026", "コスト2倍_2020年から"], sort=False)
    J = F.pivot_table(index=idx, columns="組", values="判定", aggfunc="first", sort=False)
    W.columns = [f"{v}_{g}" for v, g in W.columns]
    print(W.round(2).join(J).to_string())
    print(F[F.組 == "D"].groupby("費用", sort=False).判定.apply(lambda v: f"{int((v == '★相当').sum())}/{len(v)}").to_string())
    print(Q[["候補", "組", "費用", "安定度_2020年から", "もとの2020年から", "上乗せ_2020年から", "2021-2023", "2024-2026", "コスト2倍_2020年から",
             "入れ替えたニセの95点", "ニセが本物以上の割合", "大きくした取引の平均R", "小さくした取引の平均R", "判定"]].round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[2] == "fetch":
        fetch(sys.argv[3])
    elif sys.argv[2] == "build":
        build(sys.argv[1], sys.argv[3])
    else:
        {"run": run}[sys.argv[2]](sys.argv[1])
