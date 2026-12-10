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


# Vantage で取引できる暗号資産（2026-12-11 のアプリの一覧。Binance に無い ORDER・CRO・OKB・APEX・MNT と、
# 株の ANTH・SPCX・OPENAI、通貨の組（BTCETH など）は除く）
VANTAGE = ("BTC ETH SOL ALGO XRP LTC DOGE LINK BNB NEAR HYPE CRV FIL ONDO ZEC WLD SUI UNI XLM WLFI ASTER ATOM TRX BCH ADA ETC "
           "SHIB SAND NEO SUSHI SKY LRC DOT BERA NXPC BAT AVAX 1INCH IOTA WIF MMT XTZ HBAR TRUMP GRT").split()


def run_w2(W, ret, cv, swap_s):
    """run_w に、売りのスワップ（年率 swap_s）を足したもの。"""
    g = (W * ret.fillna(0)).sum(axis=1)
    turn = W.diff().abs().fillna(W.abs()) @ cv
    swap = W.clip(lower=0).sum(axis=1) * SWAP_L * 7 + (-W.clip(upper=0)).sum(axis=1) * swap_s / 365 * 7
    return g - turn - swap


def vantage(cache, out, seed=7):
    """VA01〜03 を Vantage で取引できる銘柄だけで計算し直す。片道コスト（アルト）0.1〜1.0%、売りのスワップ0〜20%も試す。"""
    sys.path.insert(0, HERE)
    from registry import metrics_row, record
    D = V.load_daily(cache)
    keep = [x for x in VANTAGE if x in D["c"].columns]
    Dv = {k: (v[keep] if isinstance(v, pd.DataFrame) else v) for k, v in D.items()}
    U = V.universe(Dv, 200)
    S = signals(Dv)
    rng = np.random.default_rng(seed)
    plans = (("vol30", -1, "値動き（30日）"), ("max30", -1, "一番大きな上げ（30日）"), ("corr60", 1, "BTC との連動（60日）"))
    costs = (0.001, 0.003, 0.005, 0.01)
    rows, series = [], {}
    for off in range(7):
        R, ret, uni = weekly_frames(Dv, U, off)
        if off == 0:
            nco = uni.sum(axis=1)
            print("選べる銘柄の数（年ごとの平均）：" + " ".join(f"{y}:{v:.0f}" for y, v in nco.groupby(nco.index.year).mean().items()))
        for sname, dirn, label in plans:
            for side in ("LS", "S", "L"):
                for q in (0.2, 0.3):
                    W = build_weights(S[sname].reindex(R) * dirn, uni, side, q)
                    for oc in costs:
                        cv = np.array([ONEWAY.get(x, oc) for x in keep])
                        for ss in ((0.0, 0.1, 0.2) if oc == 0.003 else (0.0,)):
                            pnl = run_w2(W, ret, cv, ss)
                            f, b = stat(pnl[FRONT[0]:FRONT[1]]), stat(pnl[BACK[0]:BACK[1]])
                            rows.append(dict(sig=sname, side=side, q=q, cost=oc, swap_s=ss, off=off, f_ann=f["ann"], f_sr=f["sr"],
                                             b_ann=b["ann"], b_sr=b["sr"], dd=stat(pnl[FRONT[0]:BACK[1]])["dd"]))
                            if off == 0 and q == 0.2 and ss == 0.0:
                                series[(sname, side, oc)] = (pnl, W)
        if off == 0:
            for k in range(200):
                rnd = pd.DataFrame(rng.random(uni.shape), index=uni.index, columns=uni.columns)
                for side in ("LS", "S", "L"):
                    cv = np.array([ONEWAY.get(x, 0.003) for x in keep])
                    pnl = run_w2(build_weights(rnd, uni, side, 0.2), ret, cv, 0.0)
                    f, b = stat(pnl[FRONT[0]:FRONT[1]]), stat(pnl[BACK[0]:BACK[1]])
                    rows.append(dict(sig=f"RND{k}", side=side, q=0.2, cost=0.003, swap_s=0.0, off=0, f_ann=f["ann"], f_sr=f["sr"],
                                     b_ann=b["ann"], b_sr=b["sr"], dd=np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "xs_vantage.csv"), index=False)
    pd.set_option("display.width", 250)
    rnd = T[T.sig.str.startswith("RND")]
    rs = rnd.groupby("side")[["f_sr", "b_sr"]].agg(["median", lambda v: v.quantile(0.95)])
    print("でたらめ200回（片道0.3%）の安定度：中央・上位5%")
    print(rs.round(2).to_string())
    x = T[~T.sig.str.startswith("RND")]
    g = x[x.swap_s == 0].groupby(["sig", "side", "q", "cost"])[["f_sr", "b_sr", "f_ann", "b_ann", "dd"]].mean().reset_index()
    print("== 週の始まり7通りの平均（売りのスワップ0）")
    print(g.round(2).to_string(index=False))
    g2 = x[(x.cost == 0.003)].groupby(["sig", "side", "q", "swap_s"])[["f_sr", "b_sr"]].mean().unstack("swap_s")
    print("== 片道0.3%・売りのスワップ 0・10・20%（年）")
    print(g2.round(2).to_string())
    # 代表（値動き・買い売り両方・2割・片道0.3%）の中身
    pm = None
    try:
        from v3_breadth import pf12_monthly
        pm = pf12_monthly()
    except Exception as e:  # noqa: BLE001
        print("12個の月の損益が読めない", e)
    for (sname, side, oc), (pnl, W) in series.items():
        if sname != "vol30" or oc != 0.003:
            continue
        yr = pnl.groupby(pnl.index.year).apply(lambda v: stat(v)["sr"] if len(v) > 20 else np.nan)
        nL, nS = (W > 0).sum(axis=1).mean(), (W < 0).sum(axis=1).mean()
        chg = ((W != 0).astype(int).diff().abs().sum(axis=1) / 2).mean()
        print(f"vol30 {side}：年ごとの安定度 " + " ".join(f"{y}:{v:+.2f}" for y, v in yr.items()) +
              f" ｜買い{nL:.1f}銘柄・売り{nS:.1f}銘柄・毎週入れ替わる数{chg:.1f}・週のプラス{(pnl > 0).mean() * 100:.0f}%・"
              f"一番良い週{pnl.max() * 100:+.0f}%・一番悪い週{pnl.min() * 100:+.0f}%")
        if side in ("LS", "S"):
            top = (W < 0).sum().sort_values(ascending=False).head(12)
            print("   よく売った銘柄（週の数）：" + " ".join(f"{k}{v}" for k, v in top.items()))
            topL = (W > 0).sum().sort_values(ascending=False).head(8)
            if side == "LS":
                print("   よく買った銘柄（週の数）：" + " ".join(f"{k}{v}" for k, v in topL.items()))
        if pm is not None:
            mo = pnl.groupby(pnl.index.to_period("M")).sum() * 100
            j = pd.concat([pm, mo], axis=1, keys=["pf12", "new"]).dropna()
            for wgt in (0.05, 0.1, 0.2):
                ad = j["pf12"] + j["new"] * wgt
                print(f"   12個との月の相関{j['pf12'].corr(j['new']):+.2f}：資金の{wgt * 100:.0f}%ずつで足すと 12個の安定度"
                      f"{j['pf12'].mean() / j['pf12'].std() * np.sqrt(12):.2f}→{ad.mean() / ad.std() * np.sqrt(12):.2f}")
        m = metrics_row((pnl * 100).loc[FRONT[0]:BACK[1]], 52.0)
        mean7 = g[(g.sig == "vol30") & (g.side == side) & (g.q == 0.2) & (g.cost == oc)].iloc[0]
        name = {"LS": "Vantage の銘柄だけ：30日の値動きが小さい2割を買い・大きい2割を売る（週ごと）",
                "S": "Vantage の銘柄だけ：30日の値動きが大きい2割を売るだけ（週ごと）",
                "L": "Vantage の銘柄だけ：30日の値動きが小さい2割を買うだけ（週ごと）"}[side]
        record(グループ="第3の網羅探し", 計画ID="VA01V", 名前=name, 銘柄=f"Vantage の暗号資産{len(keep)}銘柄", 時間足="日足（週ごとに入れ替え）",
               期間=m["期間"], コストの前提="片道 BTC・ETH 0.025%・SOL 0.05%・ほか0.3%・買いのスワップ年30%・売りのスワップ0%",
               **{"1回の量": "買い側・売り側それぞれ資金の100%"}, **{k: v for k, v in m.items() if k != "期間"},
               メモ=(f"週の始まり7通りの平均の安定度：前半{mean7.f_sr:.2f}・後半{mean7.b_sr:.2f}。"
                    f"銘柄は今の Vantage の一覧（今も生きている銘柄だけなので、つぶれた銘柄を売る利益は入っていない）"))


def survivors(cache):
    """VA01 の利益はどこから来たか：上位40のうち「今も取引が続いている銘柄だけ」「Vantage にある銘柄だけ」に絞ると、どう変わるか。"""
    D = V.load_daily(cache)
    S = signals(D)
    names = list(D["c"].columns)
    cv = cost_vec(names)
    U = V.universe(D, 40)
    last = D["c"].apply(lambda x: x.last_valid_index())
    alive = (last >= pd.Timestamp("2026-11-30")).reindex(U.columns).fillna(False).values
    inv = np.array([c in VANTAGE for c in U.columns])
    masks = {"上位40の全部": np.ones(len(U.columns), bool), "上位40のうち今も取引が続く銘柄": alive,
             "上位40のうち取引が止まった銘柄を含む・Vantage に無い銘柄": ~inv, "上位40のうち Vantage にある銘柄": inv}
    for label, mk in masks.items():
        Uu = U & mk[None, :]
        out = []
        for side in ("LS", "S"):
            fs, bs = [], []
            for off in range(7):
                R, ret, uni = weekly_frames(D, Uu, off)
                pnl = run_w(build_weights(S["vol30"].reindex(R) * -1, uni, side), ret, cv)
                fs.append(stat(pnl[FRONT[0]:FRONT[1]])["sr"])
                bs.append(stat(pnl[BACK[0]:BACK[1]])["sr"])
            out.append(f"{side} 前半{np.nanmean(fs):+.2f}・後半{np.nanmean(bs):+.2f}")
        n = Uu.loc["2021":"2026"].sum(axis=1).mean()
        print(f"{label}（平均{n:.0f}銘柄）：" + "｜".join(out))

if __name__ == "__main__":
    if sys.argv[1] == "record":
        record_rows(sys.argv[2])
    elif sys.argv[1] == "vantage":
        vantage(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "survivors":
        survivors(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2])
