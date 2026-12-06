#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジ（計画書 project/research/ethsol_plan.md）第5回：残り。

候補は第4回の「ETHだけ・朝8時20分＋昼12時半＋夜（TA03を上下別々の注文にして、翌朝8時20分に決済）」。
  XL01 資金調達率（Binance の無期限先物 ETHUSDT・BTCUSDT。8時間ごと）
       ・それだけで向きを決める形（高い時に売り・低い時に買い、とその逆。8時20分に成行で入り、翌朝8時20分に決済）
       ・候補の取引を、注文を出す時に見えている資金調達率で分けた成績と、資金調達率で取引を絞る形
  XG03 の続き（XK05 の準備）：夜の注文が遅れた時（LINEの通知が遅れる時）の成績。抜けていたら見送り／成行で入る
資金調達率は Binance の公開データ（data.binance.vision の futures/um/monthly/fundingRate）。キャッシュに無ければ取りに行く。
量・コスト・複利の決まりは第1〜4回と同じ（xs1_lab.py〜xs4_lab.py）。結果は results.csv（グループ「計画・ETHSOL第5回」）と ethsol_plan.csv。
使い方: python3 project/tools/xs5_lab.py <キャッシュ（第1回と同じもの）>
"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import xs1_lab as XL  # noqa: E402
import xs2_lab as X2  # noqa: E402
import xs4_lab as X4  # noqa: E402  （読み込むと X2.GROUP が第4回になるので、下で第5回にする）
from registry import drop  # noqa: E402

GROUP = "計画・ETHSOL第5回"
X2.GROUP = GROUP
nan, cat, cday, D0, C0, DAY = XL.nan, X4.cat, X4.cday, XL.D0, X4.C0, X4.DAY
MANUAL = "朝・昼・夜の注文（夜は上下を別々に置き、翌朝まで残す）。決済は翌朝8時20分にまとめて"
FUND_URL = "https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{y}-{m:02d}.zip"
H = pd.Timedelta(hours=1)


# ---------------------------------------------------------------- 資金調達率
def funding(cache, coin):
    """8時間ごとの資金調達率（その時刻に払われた率）。index は UTC。"""
    p = os.path.join(cache, f"{coin}_funding.csv")
    if not os.path.exists(p):
        parts = []
        for mth in pd.date_range("2020-01-01", XL.END, freq="MS"):
            with urllib.request.urlopen(FUND_URL.format(s=f"{coin}USDT", y=mth.year, m=mth.month), timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            parts.append(pd.read_csv(z.open(z.namelist()[0])))
        df = pd.concat(parts, ignore_index=True)
        df["time"] = pd.to_datetime(df["calc_time"] // 1000, unit="s").dt.floor("min")
        df = df.drop_duplicates("time").sort_values("time")
        df[["time", "funding_interval_hours", "last_funding_rate"]].rename(
            columns={"funding_interval_hours": "hours", "last_funding_rate": "rate"}).to_csv(p, index=False)
    f = pd.read_csv(p, parse_dates=["time"])
    return f.set_index("time")["rate"]


def fstate(rate):
    """その時刻に見えている資金調達率：直近3回（24時間）の平均と、それが過去1年（3×365回）の中で上から・下から何割目か。"""
    f24 = rate.rolling(3).mean()
    past = f24.shift(1)
    lo10, lo20 = past.rolling(1095, min_periods=500).quantile(0.1), past.rolling(1095, min_periods=500).quantile(0.2)
    hi80, hi90 = past.rolling(1095, min_periods=500).quantile(0.8), past.rolling(1095, min_periods=500).quantile(0.9)
    return pd.DataFrame(dict(f24=f24, lo10=lo10, lo20=lo20, hi80=hi80, hi90=hi90))


def at(fs, t):
    """時刻 t（UTC）に見えている資金調達率（t 以前で最後の回）。"""
    i = fs.index.searchsorted(pd.DatetimeIndex(t), side="right") - 1
    out = fs.iloc[np.clip(i, 0, None)].reset_index(drop=True)
    out.loc[i < 0, :] = np.nan
    return out


def bucket(s):
    return np.where(s.f24 >= s.hi80, "高い（上から2割）", np.where(s.f24 <= s.lo20, "低い（下から2割）", "ふつう"))


# ---------------------------------------------------------------- 形
def night(a, X, days, k=0, mode="skip"):
    """夜の形（上下別々の注文・翌朝8時15分まで・翌朝8時20分に決済）。k：レンジが終わってから注文を置くまでの5分足の本数。
    mode＝skip：注文を置く時に、値段がすでに逆指値の先にあればその側は見送り。market：その時の値段（次の足の始値）で入る。"""
    if k == 0:
        return X4.ta03_820(a, X, days, indep=True)
    us, wk = XL.VX.summer(days), days.dayofweek.to_numpy() < 5
    x, nd = X[a], X[a]["nd"]
    Hm, Lm, Cm = (x["F"][c][:nd * 288].reshape(nd, 288) for c in ("H", "L", "C"))
    s0 = np.where(us, 162, 174)
    cols = s0[:, None] + np.arange(6)[None, :]
    hi, lo = np.take_along_axis(Hm, cols, 1).max(1), np.take_along_axis(Lm, cols, 1).min(1)
    st = s0 + 6 + k
    now = Cm[np.arange(nd), st - 1]                      # 注文を置く時の値段
    n, end, x820 = nan(nd), np.full(nd, 279), np.full(nd, 280)
    out = []
    for side in (1, -1):
        lvl, sl = (hi, lo) if side > 0 else (lo, hi)
        beyond = (now >= hi) if side > 0 else (now <= lo)
        if mode == "skip":
            ok, lv = wk & ~beyond, lvl
        else:
            ok, lv = wk, np.where(beyond, 0.0 if side > 0 else 1e12, lvl)   # 抜けていたら、次の足の始値で入る
        T = XL.brk5(a, x, lv if side > 0 else n, lv if side < 0 else n, sl if side > 0 else n, sl if side < 0 else n,
                    n, n, st, end, x820, ok)
        out.append(X2.add_swap(T))
    return cat(*out)


def decision_time(T, form, days):
    """注文を出す時刻（UTC）。朝＝8時20分、昼＝12時30分、夜＝米国株の始まりから30分後。"""
    te = pd.DatetimeIndex(T.te)
    if form == "朝":
        return C0 + pd.to_timedelta(cday(T), unit="D")
    if form == "昼":
        return te.normalize() + pd.Timedelta(hours=3, minutes=30)
    d = te.normalize()
    return d + pd.to_timedelta(np.where(XL.VX.summer(d), 14, 15), unit="h")


def fund_daily(X, fs, a="ETH"):
    """資金調達率だけで向きを決める形の材料：8時20分区切りの始値・終値・ATRと、8時20分に見えている資金調達率。"""
    s, m = X[a]["s"], X[a]["sm"]
    t0 = C0 + pd.to_timedelta(np.arange(m), unit="D")
    return dict(t0=t0, O=s["dO"][:m], C=s["dC"][:m], A=s["atr"][:m], f=at(fs, t0))


def fund_trades(a, d, side):
    """8時20分に成行で入り、翌朝8時20分に決済（side：日ごとの向き。0は取引なし）。"""
    k = np.flatnonzero((side != 0) & np.isfinite(d["A"]) & np.isfinite(d["O"]) & np.isfinite(d["C"]))
    s, e, xp, A = side[k], d["O"][k], d["C"][k], d["A"][k]
    T = pd.DataFrame(dict(coin=a, side=s.astype(int), e=e, xp=xp, te=d["t0"][k], tx=d["t0"][k] + DAY, A=A, w=1.0,
                          gross=s * (xp - e) / A, costR=XL.COST[a] * e / A))
    return X2.add_swap(T)


# ---------------------------------------------------------------- 本体
def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    X2.BAR = "5分足"
    am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    ni = night("ETH", X, days)
    C = cat(am, pm)
    CAND = cat(am, pm, ni)
    st = XL.strength(CAND)
    print(f"確かめ：候補（朝＋昼＋夜・上下別々）年{st['a']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）")

    # ---------------- XL01 資金調達率
    rate = {c: funding(cache, c) for c in ("ETH", "BTC")}
    fs = {c: fstate(rate[c]) for c in rate}
    print("\n==== XL01 資金調達率（Binanceの無期限先物・8時間ごと。直近3回の平均を、過去1年の中で比べる）")
    for c in rate:
        r = rate[c][(rate[c].index >= XL.START) & (rate[c].index < XL.END + DAY)]
        yr = r.groupby(r.index.year).mean() * 3 * 365 * 100
        print(f"  {c}：1回の平均{r.mean() * 100:.4f}%（年に直すと{r.mean() * 3 * 365 * 100:.1f}%）・マイナスの回{(r < 0).mean() * 100:.0f}%・"
              f"最大{r.max() * 100:.3f}%・最小{r.min() * 100:.3f}% ｜年ごと（年率）：" + " ".join(f"{y}年{v:+.0f}%" for y, v in yr.items()))

    # 資金調達率だけで向きを決める
    v = {}
    for c in ("ETH", "BTC"):
        d = fund_daily(X, fs[c])
        f = d["f"]
        hi8, lo2 = (f.f24 >= f.hi80).to_numpy(), (f.f24 <= f.lo20).to_numpy()
        hi9, lo1 = (f.f24 >= f.hi90).to_numpy(), (f.f24 <= f.lo10).to_numpy()
        for nm, side in ((f"{c}の資金調達率が上から2割なら売り・下から2割なら買い（逆張り）", np.where(hi8, -1, np.where(lo2, 1, 0))),
                         (f"{c}の資金調達率が上から2割なら買い・下から2割なら売り（順張り）", np.where(hi8, 1, np.where(lo2, -1, 0))),
                         (f"{c}の資金調達率が上から1割なら売り・下から1割なら買い（逆張り）", np.where(hi9, -1, np.where(lo1, 1, 0))),
                         (f"{c}の資金調達率が上から1割なら買い・下から1割なら売り（順張り）", np.where(hi9, 1, np.where(lo1, -1, 0))),
                         (f"{c}の資金調達率がマイナスなら買い（逆張り）", np.where(f.f24.to_numpy() < 0, 1, 0))):
            v[nm] = ((lambda side=side: fund_trades("ETH", fund_daily(X, fs["ETH"]), side)), "8時20分に成行（1日1回）")
    X4.item("XL01", "資金調達率だけで向きを決める（ETHを8時20分に成行で入り、翌朝8時20分に決済）", v, fx)

    # 候補の取引を、注文を出す時に見えている資金調達率で分ける
    print("\n  候補の取引（朝＋昼＋夜）を、注文を出す時に見えているETHの資金調達率で分けた成績（1回の平均R・勝率・回数）")
    parts = []
    for form, T in (("朝", am), ("昼", pm), ("夜", ni)):
        T = T.copy()
        T["form"] = form
        fe = at(fs["ETH"], decision_time(T, form, days))
        T["fb"] = bucket(fe)
        T["fhi"], T["flo"] = (fe.f24 >= fe.hi80).to_numpy(), (fe.f24 <= fe.lo20).to_numpy()
        T["fhi9"], T["flo1"] = (fe.f24 >= fe.hi90).to_numpy(), (fe.f24 <= fe.lo10).to_numpy()
        fb = at(fs["BTC"], decision_time(T, form, days))
        T["bhi"], T["blo"] = (fb.f24 >= fb.hi80).to_numpy(), (fb.f24 <= fb.lo20).to_numpy()
        parts.append(T)
    TT = cat(*parts)
    TT = TT[(TT.te >= XL.START) & (TT.te < XL.END + DAY)]
    TT["R"] = X4.rr(TT)
    TT["向き"] = np.where(TT.side > 0, "買い", "売り")
    tab = TT.groupby(["向き", "fb"]).R.agg(回数="size", 勝率=lambda r: (r > 0).mean() * 100, 平均R="mean")
    print("    " + tab.round(3).to_string().replace("\n", "\n    "))
    half = TT.assign(期間=np.where(TT.te < XL.SPLIT, "前半", "後半")).groupby(["期間", "向き", "fb"]).R.mean().unstack("fb")
    print("    前半（2021〜2023年）・後半（2024年〜）に分けた平均R\n    " + half.round(3).to_string().replace("\n", "\n    "))
    print(f"    1回のRのばらつき{TT.R.std():.2f}（回数1,000回なら平均の誤差は±{2 * TT.R.std() / np.sqrt(1000):.3f}くらい）")

    # 資金調達率で候補の取引を絞る
    def filt(mask_fn):
        return lambda: cat(*[T[~mask_fn(T)] for T in parts])
    v = {"候補（朝＋昼＋夜・上下別々）そのまま": ((lambda: CAND), MANUAL),
         "ETHの資金調達率が上から2割の時の買い・下から2割の時の売りをやめる（混んだ側を避ける）":
             (filt(lambda T: (T.side > 0) & T.fhi | (T.side < 0) & T.flo), MANUAL),
         "ETHの資金調達率が上から2割の時の売り・下から2割の時の買いをやめる":
             (filt(lambda T: (T.side < 0) & T.fhi | (T.side > 0) & T.flo), MANUAL),
         "ETHの資金調達率が上から1割か下から1割の日は休む": (filt(lambda T: T.fhi9 | T.flo1), MANUAL),
         "BTCの資金調達率が上から2割の時の買い・下から2割の時の売りをやめる":
             (filt(lambda T: (T.side > 0) & T.bhi | (T.side < 0) & T.blo), MANUAL)}
    X4.item("XL01", "資金調達率で候補（ETHの朝＋昼＋夜）の取引を絞る", v, fx)

    # ---------------- 夜の注文の遅れ
    v = {"夜：レンジが終わってすぐ注文（基準）": ((lambda: ni), "夜の注文")}
    for k, mn in ((1, 5), (2, 10), (3, 15), (6, 30)):
        v[f"夜：{mn}分遅れて注文・抜けていたら見送り"] = ((lambda k=k: night("ETH", X, days, k, "skip")), "夜の注文")
        v[f"夜：{mn}分遅れて注文・抜けていたら成行"] = ((lambda k=k: night("ETH", X, days, k, "market")), "夜の注文")
    res, _ = X4.item("XG03", "夜の注文が遅れた時（夜だけ。XK05の通知は遅れることがあるため）", v, fx, rs=(0.05,))
    print("  朝＋昼と一緒に回した時")
    for k, vv in res.items():
        st = XL.strength(cat(C, vv["T"]))
        print(f"    朝＋昼＋{k[:34]:34s} 安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}） ｜" + X4.cfmt(X4.csum(cat(C, vv["T"]), fx, (0.05,))))
    base = res["夜：レンジが終わってすぐ注文（基準）"]["T"]
    same = len(base) == len(ni) and np.allclose(base.gross.to_numpy(), ni.gross.to_numpy())
    print(f"  確かめ：基準は第4回の夜（上下別々・翌朝8時20分に決済）と同じ取引か：{same}")


if __name__ == "__main__":
    main(sys.argv[1])
