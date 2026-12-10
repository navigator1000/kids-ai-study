#!/usr/bin/env python3
"""第3の網羅探し・横断面（VA）：たくさんの銘柄を並べて、順位で選ぶ形（週1回の入れ替え）。explore3.md の「VA」。

使い方: python3 -I project/tools/v3_xs.py <キャッシュ（v3）> <出力のCSV>

決まり:
  ・銘柄はBinance現物のUSDTの組（上場廃止も含む）。日ごとに、前の日までの30日の出来高の中央値で上位N（20・40・80）。
  ・入れ替えは7日ごと（UTC0時＝日本時間9時）。始める曜日を7通りに変えて、曜日による偶然を見る。
  ・合図は入れ替えの前の日の終値までの値だけで作る。持つのは前の日の終値から7日後の前の日の終値まで（途中で足がなくなったら最後の値で手じまい）。
  ・上位20%を買う（L）、下位20%を売る（S）、上位を買って下位を売る（LS）。どれも同じ重さで、Lは資金の1倍、LSは買い1倍・売り1倍。
  ・コスト：入れ替えで動かした分だけ、片道 BTC・ETH 0.025%、SOL 0.05%、ほかは0.10%（往復0.2%）。買いはスワップ年30%（売りは0%）。
  ・前半（2021〜2023年）で見て、後半（2024年〜2026年11月）で確かめる。
  ・ニセ：同じ数の銘柄を毎週でたらめに選ぶ（200回）。合図の週を入れ替える（200回）。
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_data as V  # noqa: E402

FRONT = ("2021-01-01", "2023-12-31")
BACK = ("2024-01-01", "2026-11-30")
SWAP_L = 0.30 / 365
ONEWAY = {"BTC": 0.00025, "ETH": 0.00025, "SOL": 0.0005}
ONEWAY_OTHER = 0.0010
Q = 0.2


def signals(D):
    """日 d の値＝d の前の日の終値までで作った値（大きいほど「買い」の向きに並べる前の生の値）。"""
    C = D["c"]
    r = np.log(C).diff()
    btc = r["BTC"]
    S = {}
    for L in (7, 14, 28, 56, 84, 168):
        S[f"mom{L}"] = (C / C.shift(L) - 1).shift(1)
    S["mom28_skip7"] = (C.shift(7) / C.shift(35) - 1).shift(1)
    S["rev1"] = (C / C.shift(1) - 1).shift(1)
    S["rev3"] = (C / C.shift(3) - 1).shift(1)
    S["vol30"] = r.rolling(30, min_periods=20).std().shift(1)
    cov = r.rolling(60, min_periods=40).cov(btc)
    S["beta60"] = (cov.div(btc.rolling(60, min_periods=40).var(), axis=0)).shift(1)
    S["corr60"] = r.rolling(60, min_periods=40).corr(btc).shift(1)
    S["max30"] = r.rolling(30, min_periods=20).max().shift(1)
    S["skew30"] = r.rolling(30, min_periods=20).skew().shift(1)
    qv = D["qv"]
    S["illiq30"] = (r.abs() / qv.replace(0, np.nan)).rolling(30, min_periods=20).mean().shift(1)
    S["size30"] = np.log(qv.rolling(30, min_periods=20).median()).shift(1)
    S["vchg"] = np.log(qv.rolling(7, min_periods=5).mean() / qv.rolling(30, min_periods=20).mean()).shift(1)
    S["hi365"] = (C / C.rolling(365, min_periods=90).max()).shift(1)
    S["tbr7"] = (D["tbq"].rolling(7, min_periods=5).sum() / qv.rolling(7, min_periods=5).sum()).shift(1)
    S["age"] = C.notna().cumsum().shift(1)
    beta = S["beta60"].shift(-1)                                    # その日までのベータ（残りの勢いで使う）
    res = r - beta.mul(btc, axis=0)
    S["resmom28"] = res.rolling(28, min_periods=20).sum().shift(1)
    S["ntr"] = np.log(D["n"].rolling(7, min_periods=5).mean() / D["n"].rolling(30, min_periods=20).mean()).shift(1)
    return S


def cost_vec(names):
    return np.array([ONEWAY.get(s, ONEWAY_OTHER) for s in names])


def weekly_frames(D, U, offset):
    """offset 日目から7日ごとの入れ替えの日と、その週の値上がり（前の日の終値→7日後の前の日の終値）。"""
    C = D["c"]
    days = C.index
    start = pd.Timestamp("2020-12-28") + pd.Timedelta(days=offset)      # 2020-12-28 は月曜
    R = pd.date_range(start, BACK[1], freq="7D")
    R = R[(R > days[400])]
    Cf = C.ffill(limit=7)
    p0 = Cf.shift(1).reindex(R)                         # 入れ替えの前の日の終値
    p1 = Cf.shift(1).reindex(R + pd.Timedelta(days=7))  # 7日後の前の日の終値
    p1.index = R
    ret = p1 / p0 - 1
    alive = C.shift(1).reindex(R).notna()
    return R, ret.where(alive), U.reindex(R).fillna(False) & alive


def build_weights(sig_w, uni_w, side, q=Q):
    """週×銘柄の重さ。side: L（上位を買う）・S（下位を売る）・LS。"""
    v = sig_w.where(uni_w)
    rk = v.rank(axis=1, pct=True)
    n = v.notna().sum(axis=1)
    top = (rk > 1 - q) & (n >= 10).values[:, None]
    bot = (rk <= q) & (n >= 10).values[:, None]
    W = pd.DataFrame(0.0, index=v.index, columns=v.columns)
    if side in ("L", "LS"):
        W = W + top.div(top.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    if side in ("S", "LS"):
        W = W - bot.div(bot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return W


def run_w(W, ret, cv):
    """重さ W（週×銘柄）での週の損益（コスト・スワップ込み）。"""
    g = (W * ret.fillna(0)).sum(axis=1)
    turn = W.diff().abs().fillna(W.abs()) @ cv
    swap = W.clip(lower=0).sum(axis=1) * SWAP_L * 7
    return g - turn - swap


def stat(x):
    """週の損益 → 年の平均・安定度（月の損益の平均÷ばらつき×√12）・最大の落ち込み（単利）。"""
    x = x.dropna()
    if len(x) < 20:
        return dict(ann=np.nan, sr=np.nan, dd=np.nan, n=len(x))
    m = x.groupby(x.index.to_period("M")).sum()
    eq = x.cumsum()
    dd = float((eq.cummax() - eq).max())
    return dict(ann=float(x.mean() * 52), sr=float(m.mean() / m.std() * np.sqrt(12)) if m.std() > 0 else np.nan, dd=dd, n=len(x))


def main(cache, out):
    D = V.load_daily(cache)
    S = signals(D)
    names = list(D["c"].columns)
    cv = cost_vec(names)
    rows = []
    rng = np.random.default_rng(7)
    for N in (20, 40, 80):
        U = V.universe(D, N)
        for off in range(7):
            R, ret, uni = weekly_frames(D, U, off)
            for sname, sig in S.items():
                sw = sig.reindex(R)
                for dirn in (1, -1):
                    for side in ("L", "S", "LS"):
                        W = build_weights(sw * dirn, uni, side)
                        pnl = run_w(W, ret, cv)
                        f, b = stat(pnl[FRONT[0]:FRONT[1]]), stat(pnl[BACK[0]:BACK[1]])
                        rows.append(dict(N=N, off=off, sig=sname, dir=dirn, side=side, f_ann=f["ann"], f_sr=f["sr"], f_dd=f["dd"],
                                         b_ann=b["ann"], b_sr=b["sr"], b_dd=b["dd"], weeks=f["n"] + b["n"]))
            # 比べる物差し：同じ数の銘柄をでたらめに選ぶ（L・S）、全部を同じ重さで買う（EW）
            v = uni.astype(float)
            ew = v.div(v.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            pnl = run_w(ew, ret, cv)
            f, b = stat(pnl[FRONT[0]:FRONT[1]]), stat(pnl[BACK[0]:BACK[1]])
            rows.append(dict(N=N, off=off, sig="EW", dir=1, side="L", f_ann=f["ann"], f_sr=f["sr"], f_dd=f["dd"], b_ann=b["ann"], b_sr=b["sr"], b_dd=b["dd"],
                             weeks=f["n"] + b["n"]))
            if off == 0:
                for k in range(200):
                    rnd = pd.DataFrame(rng.random(uni.shape), index=uni.index, columns=uni.columns)
                    for side in ("L", "S", "LS"):
                        pnl = run_w(build_weights(rnd, uni, side), ret, cv)
                        f, b = stat(pnl[FRONT[0]:FRONT[1]]), stat(pnl[BACK[0]:BACK[1]])
                        rows.append(dict(N=N, off=0, sig=f"RND{k}", dir=1, side=side, f_ann=f["ann"], f_sr=f["sr"], f_dd=f["dd"],
                                         b_ann=b["ann"], b_sr=b["sr"], b_dd=b["dd"], weeks=f["n"] + b["n"]))
        print(f"N={N} 終わり", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(out, index=False)
    print("書いた:", out, len(T), "行")


def record_rows(cache):
    """主な形を results.csv に記録する（N=40・週の始まりは7通りのうち0番。数字は7通りの平均もメモに書く）。
    量：買い側・売り側それぞれ資金の100%（両方の形は合わせて200%）。"""
    from registry import metrics_row, record
    D = V.load_daily(cache)
    S = signals(D)
    names = list(D["c"].columns)
    cv = cost_vec(names)
    U = V.universe(D, 40)
    plans = [("ZB01", "mom28", 1, "L", "28日の上げが強い上位2割を買う（週ごと）"),
             ("ZB02", "mom28", 1, "LS", "28日の上げが強い上位2割を買い・弱い下位2割を売る（週ごと）"),
             ("VA01", "vol30", -1, "LS", "30日の値動きが小さい2割を買い・大きい2割を売る（週ごと）"),
             ("VA01", "vol30", -1, "S", "30日の値動きが大きい2割を売るだけ（週ごと）"),
             ("VA02", "max30", -1, "LS", "30日の一番大きな上げが小さい2割を買い・大きい2割を売る（週ごと）"),
             ("VA03", "corr60", 1, "LS", "BTCとの60日の連動が強い2割を買い・弱い2割を売る（週ごと）"),
             ("VA00", "EW", 1, "L", "比べる物差し：上位40銘柄を同じ重さで買う（週ごと）")]
    for pid, sname, dirn, side, label in plans:
        ps = []
        for off in range(7):
            R, ret, uni = weekly_frames(D, U, off)
            if sname == "EW":
                v = uni.astype(float)
                W = v.div(v.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            else:
                W = build_weights(S[sname].reindex(R) * dirn, uni, side)
            ps.append(run_w(W, ret, cv) * 100)
        x = ps[0].loc[FRONT[0]:BACK[1]]
        m = metrics_row(x, 52.0)
        fb = [(stat(p.loc[FRONT[0]:FRONT[1]] / 100)["sr"], stat(p.loc[BACK[0]:BACK[1]] / 100)["sr"]) for p in ps]
        f_mean, b_mean = np.mean([a for a, _ in fb]), np.mean([b for _, b in fb])
        record(グループ="第3の網羅探し", 計画ID=pid, 名前=f"{label}・上位40銘柄", 銘柄="上位40銘柄（上場廃止を含む）", 時間足="日足（週ごとに入れ替え）",
               期間=m["期間"], コストの前提="片道 BTC・ETH 0.025%・SOL 0.05%・ほか0.10%・買いのスワップ年30%・売りのスワップ0%（Vantage でアルトを売れるかは未確認）",
               **{"1回の量": "買い側・売り側それぞれ資金の100%"}, **{k: v for k, v in m.items() if k != "期間"},
               メモ=f"週の始まり7通りの平均の安定度：前半（2021〜2023）{f_mean:.2f}・後半（2024〜2026-11）{b_mean:.2f}。表の数字は週の始まり0番")
        print(f"{pid} {label}：年{m['年平均%']:+.1f}% 落ち込み{m['最大の落ち込み%']:.1f}% 安定{m['安定度']:.2f} ｜7通りの平均 前半{f_mean:.2f}・後半{b_mean:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "record":
        record_rows(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2])
