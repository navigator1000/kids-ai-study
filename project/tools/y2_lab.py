#!/usr/bin/env python3
"""新しいロジックの候補（new_logic_candidates.md）第2回：見込み「△」のうち、値段と Binance のデータで試せるもの。

  YA01 1日の最後の30分の勢い（最初の30分の向きに、最後の30分だけ乗る。Shen・Urquhart・Wang 2022）
  YA03 15分の区切りの最初の1分の成行の偏り（その向きに4〜12時間。arXiv 2607.09426）。区切りでない分（7分目）と比べる
  YB01 建玉と値段の組み合わせ（朝8時20分に、前の24時間で値段と建玉がどう動いたかを見る）
  YB03 大口（上位トレーダー）のロング・ショート比率の逆張り
  YB04 先物の上乗せ（プレミアム指数）の急な広がりの戻り・上乗せが極端な日の絞り込み
  YE02 フェアバリューギャップ（15分足の3本の隙間）への戻り
物差し・基準・記録の仕方は第1回（y1_lab.py）と同じ。結果は results.csv（グループ「新ロジック第2回」）。
使い方: python3 -I project/tools/y2_lab.py <キャッシュ> [YA01 YA03 YB01 YB03 YB04 YE02]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import binance_futures_data as BF  # noqa: E402
import y1_lab as Y1  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, nan, D0, C0, DAY, B5, trades, judge, with_cand, corr_daily, period  # noqa: E402

GROUP = "新ロジック第2回"


def setgroup():
    Y1.GROUP = GROUP
    X2.GROUP = GROUP


# ---------------------------------------------------------------- YA01 最後の30分
def last30(a, X, days, mkt="utc", strong=False):
    """最初の30分（6本）の向きに、最後の30分だけ乗る。utc：UTCの1日（日本時間9時〜翌9時、最後は8時半〜9時）。
    us：米国株の時間（最後は終わりの30分前から終わりまで）。strong：最初の30分の動きが過去30日の中央値より大きい日だけ。"""
    x, nd = X[a], X[a]["nd"]
    F = x["F"]
    O, C = F["O"], F["C"]
    if mkt == "utc":
        s0, n_bar, ok = np.zeros(nd, np.int64), 288, np.ones(nd, bool)
    else:
        s0, n_bar, ok = np.where(XL.VX.summer(days), 162, 174).astype(np.int64), 78, days.dayofweek.to_numpy() < 5
    b = np.arange(nd) * 288 + s0
    r1 = C[b + 5] / O[b] - 1
    mag = pd.Series(np.abs(r1)).rolling(30, min_periods=20).median().shift(1).to_numpy()
    sel = ok & np.isfinite(r1) & (r1 != 0) & np.isfinite(x["atr"][:nd])
    if strong:
        sel &= np.abs(r1) > np.nan_to_num(mag, nan=np.inf)
    d = np.flatnonzero(sel)
    return trades(a, x, d, np.sign(r1[d]), b[d] + n_bar - 6, b[d] + n_bar)


def ya01(X, days, fx, CAND):
    v = {"UTCの1日：最初の30分の向きに、翌朝8時半〜9時だけ乗る": (dict(mkt="utc"), "決まった時刻（8時半）"),
         "UTCの1日：最初の30分の動きが大きい日だけ": (dict(mkt="utc", strong=True), "決まった時刻（8時半）"),
         "米国株の時間：最初の30分の向きに、最後の30分だけ乗る": (dict(mkt="us"), "決まった時刻（日本時間4時半・冬は5時半）"),
         "米国株の時間：最初の30分の動きが大きい日だけ": (dict(mkt="us", strong=True), "決まった時刻（日本時間4時半・冬は5時半）")}
    vv = {k: ((lambda kw=kw: last30("ETH", X, days, **kw)), how) for k, (kw, how) in v.items()}
    res, bk = X4.item("YA01", "1日の最後の30分の勢い（ETH。最初の30分の向きに、最後の30分だけ乗る）", vv, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- YA03 15分の区切りの最初の1分
def minute_data(cache, a):
    cols = ["t", "volume", "taker_buy", "open"]
    parts = [pd.read_csv(os.path.join(cache, f), usecols=cols, parse_dates=["t"]) for f in (f"{a}_1m_old.csv", f"{a}_1m.csv")]
    m = pd.concat(parts).drop_duplicates("t").set_index("t").sort_index()
    return m[(m.index >= D0)]


def quarter(a, X, mdat, minute=0, q=0.01, hold=48):
    """15分の区切りの minute 分目（0＝区切りの最初の1分）の成行の偏り＝(買い−売り)÷出来高 が、過去30日の同じ分の上下 q に入ったら、
    その向きに hold 本（5分足）持つ。入るのはその1分が終わった後の最初の5分足の始値（区切りから5分後）。持っている間の合図は見送る。"""
    x = X[a]
    v = mdat["volume"].to_numpy()
    imb = np.where(v > 0, (2 * mdat["taker_buy"].to_numpy() - v) / np.where(v > 0, v, 1), np.nan)
    s = pd.Series(imb, index=mdat.index)
    s = s[(s.index.minute % 15) == minute]
    hi = s.rolling(2880, min_periods=1000).quantile(1 - q).shift(1)
    lo = s.rolling(2880, min_periods=1000).quantile(q).shift(1)
    side = np.where(s > hi, 1, np.where(s < lo, -1, 0))
    t = s.index[side != 0]
    sd = side[side != 0]
    k = ((t - D0) // B5).to_numpy() + 1                                # その1分を含む5分足の次の足
    n = min(x["nd"] * 288, len(x["F"]["O"]) - hold - 2)            # 入るのは日の一覧の中だけ
    rows, busy = [], -1
    for kk, ss in zip(k, sd):
        if kk <= busy or kk >= n:
            continue
        rows.append((kk // 288, ss, kk, kk + hold))
        busy = kk + hold
    d, s_, eb, xb = map(np.array, zip(*rows))
    return trades(a, x, d, s_, eb, xb)


def ya03(X, fx, cache, CAND):
    md = minute_data(cache, "ETH")
    v = {}
    for q in (0.01, 0.03):
        for hd, hn in ((48, "4時間"), (144, "12時間")):
            v[f"区切りの最初の1分が上下{q * 100:g}%に入ったら・{hn}持つ"] = ((lambda q=q, hd=hd: quarter("ETH", X, md, 0, q, hd)), "自動売買")
    res, bk = X4.item("YA03", "15分の区切りの最初の1分の成行の偏り（ETHの現物の1分足。その向きに持つ）", v, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    q, hd = next((q, hd) for q in (0.01, 0.03) for hd, hn in ((48, "4時間"), (144, "12時間")) if bk == f"区切りの最初の1分が上下{q * 100:g}%に入ったら・{hn}持つ")
    for mn in (7, 1):
        t = quarter("ETH", X, md, mn, q, hd)
        s1 = XL.strength(t)
        print(f"  比べ：区切りから{mn}分目の1分で同じ決まり 年{s1['a']:+.2f}%・安定度{s1['s']:.2f}（前半{s1['s1']:.2f}・後半{s1['s2']:.2f}）・1日{s1['perday']:.2f}回")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- YB01・YB03 先物のデータを朝8時20分に見る
def at820(X, ser, a="ETH"):
    """8時20分区切りの日ごとに、その時刻（UTC23時20分）までに見えている値（5分ごとのデータの最後の値）と、24時間前の値。"""
    m = X[a]["sm"]
    t0 = C0 + pd.to_timedelta(np.arange(m), unit="D")
    s = ser.dropna()
    i = s.index.searchsorted(t0, side="right") - 1
    j = s.index.searchsorted(t0 - DAY, side="right") - 1
    now = np.where(i >= 0, s.to_numpy()[np.maximum(i, 0)], np.nan)
    ago = np.where(j >= 0, s.to_numpy()[np.maximum(j, 0)], np.nan)
    now[(t0 - s.index[np.maximum(i, 0)]) > pd.Timedelta(hours=2)] = np.nan
    return t0, now, ago


def daily820(X, a="ETH"):
    x, m = X[a], X[a]["sm"]
    sd = x["s"]
    t0 = C0 + pd.to_timedelta(np.arange(m), unit="D")
    return dict(t0=t0, O=sd["dO"][:m], C=sd["dC"][:m], A=sd["atr"][:m])


def cand_filter(parts, keep_fn):
    """候補の取引（朝・昼・夜）を、8時20分区切りの日ごとの条件で絞る。keep_fn(T, c)：c は8時20分区切りの日の番号。"""
    out = []
    for f, T in parts.items():
        c = np.clip(X4.cday(T), 0, None)
        out.append(T[keep_fn(T, c)])
    return cat(*out)


def yb01(X, fx, cache, CAND, parts):
    met = BF.metrics(cache, "ETH")
    oi = met["sum_open_interest"].astype(float)
    oi = oi[oi > 0]
    t0, now, ago = at820(X, oi)
    doi = now / ago - 1
    d = daily820(X)
    m = len(d["O"])
    dp = np.r_[np.nan, d["C"][:-1] - d["O"][:-1]]              # 前の24時間（8時20分〜8時20分）の値動き
    dpn = np.sign(np.nan_to_num(dp))
    up_oi, dn_oi = doi > 0.0, doi < 0.0
    v = {"値段と建玉が一緒に増えた向きに乗る（建玉が増えた日だけ）": np.where(up_oi, dpn, 0),
         "建玉が減った日に、値段の動きと逆へ（買い戻し・投げ売りの後の戻り）": np.where(dn_oi, -dpn, 0),
         "建玉が2%以上増えた日だけ、値段の向きに乗る": np.where(doi > 0.02, dpn, 0),
         "建玉が2%以上減った日だけ、値段の動きと逆へ": np.where(doi < -0.02, -dpn, 0)}
    with period("2021-12-01"):
        vv = {k: ((lambda s=s: X5.fund_trades("ETH", d, s.astype(int))), "8時20分に成行（1日1回）") for k, s in v.items()}
        res, bk = X4.item("YB01", "建玉と値段（朝8時20分に、前の24時間の値段と建玉の動きで向きを決め、翌朝8時20分に決済）", vv, fx, (0.05,))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
        MAN = X5.MANUAL
        f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
             "建玉が減った日（前の24時間）は休む": ((lambda: cand_filter(parts, lambda T, c: ~(doi[np.minimum(c, m - 1)] < 0))), MAN),
             "建玉が増えた日は、値段の向きの側だけ入る": ((lambda: cand_filter(parts, lambda T, c: ~((doi[np.minimum(c, m - 1)] > 0) & (T.side.to_numpy() != dpn[np.minimum(c, m - 1)])))), MAN)}
        res2, bk2 = X4.item("YB01", "建玉と値段で、候補（ETHの朝＋昼＋夜）の取引を絞る（2021年12月から）", f, fx, (0.05,))
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


def yb03(X, fx, cache, CAND, parts):
    met = BF.metrics(cache, "ETH")
    d = daily820(X)
    m = len(d["O"])
    v, crowd = {}, {}
    for col, nm in (("sum_toptrader_long_short_ratio", "上位トレーダー（建玉の量）"), ("count_toptrader_long_short_ratio", "上位トレーダー（口座の数）"),
                    ("count_long_short_ratio", "全体（口座の数）")):
        s = met[col].astype(float)
        s = s[s > 0]
        _, now, _ = at820(X, s)
        ser = pd.Series(now)
        for q in (0.1, 0.2):
            hi = ser.rolling(365, min_periods=180).quantile(1 - q).shift(1).to_numpy()
            lo = ser.rolling(365, min_periods=180).quantile(q).shift(1).to_numpy()
            side = np.where(now > hi, -1, np.where(now < lo, 1, 0))
            v[f"{nm}の比率が過去1年の上下{q * 100:g}%なら逆へ"] = side
            crowd[(nm, q)] = side
    with period("2021-12-01"):
        vv = {k: ((lambda s=s: X5.fund_trades("ETH", d, s.astype(int))), "8時20分に成行（1日1回）") for k, s in v.items()}
        res, bk = X4.item("YB03", "ロング・ショート比率の逆張り（ETH。8時20分に成行で入り、翌朝8時20分に決済）", vv, fx, (0.05,))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
        MAN = X5.MANUAL
        sd = crowd[("上位トレーダー（建玉の量）", 0.2)]
        f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
             "上位トレーダーの比率が上下2割の日は、混んだ側（多い側）に入らない":
                 ((lambda: cand_filter(parts, lambda T, c: ~(T.side.to_numpy() == -sd[np.minimum(c, m - 1)]))), MAN)}
        res2, bk2 = X4.item("YB03", "ロング・ショート比率で候補の取引を絞る（2021年12月から）", f, fx, (0.05,))
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


# ---------------------------------------------------------------- YB04 先物の上乗せ（プレミアム指数）
def yb04(X, fx, cache, CAND, parts):
    x = X["ETH"]
    n = len(x["F"]["O"])
    pr = BF.premium(cache, "ETH")["close"].astype(float)
    g = pd.date_range(D0, periods=n, freq="5min")
    p5 = pr.reindex(g).to_numpy()                               # 5分足ごとのプレミアム（その足の終値）
    h = pd.Series(p5).rolling(12, min_periods=10).mean()        # 1時間の平均
    mu = h.rolling(8640, min_periods=4000).mean().shift(12)
    sdv = h.rolling(8640, min_periods=4000).std().shift(12)
    z = ((h - mu) / sdv).to_numpy()
    print("\n==== YB04 先物の上乗せ（プレミアム指数、5分ごと）")
    y = pd.Series(p5, index=g)
    y = y[y.index >= XL.START]
    print("  年ごとの平均：" + " ".join(f"{yy}年{v * 100:+.4f}%" for yy, v in y.groupby(y.index.year).mean().items()))

    def spikes(zth, hold, step=12):
        idx = np.arange(8700, min(x["nd"] * 288 - 1, n - hold - 2))
        idx = idx[(idx + 1) % step == 0]
        sig = np.where(z[idx] > zth, -1, np.where(z[idx] < -zth, 1, 0))
        rows, busy = [], -1
        for k, s in zip(idx[sig != 0], sig[sig != 0]):
            if k + 1 <= busy:
                continue
            rows.append((k // 288, s, k + 1, k + 1 + hold))
            busy = k + 1 + hold
        d, s_, eb, xb = map(np.array, zip(*rows))
        return trades("ETH", x, d, s_, eb, xb)
    v = {}
    for zt in (2.0, 3.0):
        for hd, hn in ((48, "4時間"), (144, "12時間")):
            v[f"1時間の上乗せが過去30日の平均から{zt:g}σ以上離れたら戻る向きに・{hn}"] = ((lambda zt=zt, hd=hd: spikes(zt, hd)), "LINEで知らせて手で成行（毎時0分に見る）")
    res, bk = X4.item("YB04", "先物の上乗せの急な広がりの戻り（ETH。上乗せが高すぎれば売り・低すぎれば買い）", v, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    # 候補の絞り込み：8時20分に見えている24時間の上乗せの平均が、過去1年の上下1割
    d24 = pd.Series(p5).rolling(288, min_periods=200).mean()
    m = x["sm"]
    k820 = XL.SH + np.arange(m) * 288 - 1
    k820 = np.clip(k820, 0, n - 1)
    s820 = d24.to_numpy()[k820]
    q9 = pd.Series(s820).rolling(365, min_periods=180).quantile(0.9).shift(1).to_numpy()
    q1 = pd.Series(s820).rolling(365, min_periods=180).quantile(0.1).shift(1).to_numpy()
    hi9, lo1 = s820 > q9, s820 < q1
    MAN = X5.MANUAL
    f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "上乗せが上から1割の日の買い・下から1割の日の売りをやめる":
             ((lambda: cand_filter(parts, lambda T, c: ~(((T.side.to_numpy() > 0) & hi9[np.minimum(c, m - 1)]) | ((T.side.to_numpy() < 0) & lo1[np.minimum(c, m - 1)])))), MAN),
         "上乗せが上下1割の日は休む": ((lambda: cand_filter(parts, lambda T, c: ~(hi9 | lo1)[np.minimum(c, m - 1)])), MAN)}
    res2, bk2 = X4.item("YB04", "先物の上乗せで候補（ETHの朝＋昼＋夜）の取引を絞る", f, fx, (0.05,))
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


# ---------------------------------------------------------------- YE02 フェアバリューギャップ
def fvg(a, X, min_gap=0.2, within=16, trend=None, entry="top", tp=2.0, xbar=80):
    """15分足。1本目の高値＜3本目の安値（上の隙間）ができたら、その後 within 本のうちに隙間の上端（entry='mid' なら真ん中）まで
    戻った時に買い（指値）。損切りは隙間の下端、利確は損切りまでの幅×tp。下も逆向きに。隙間の大きさが ATR×min_gap 以上の時だけ。
    trend：'BTC' なら BTC の5日平均の向きの側だけ。UTCの1日の中で、日本時間5時（80本目）に決済。持っている間の合図は見送る。"""
    x, nd = X[a], X[a]["nd"]
    O, H, L, C = x["O"], x["H"], x["L"], x["C"]
    A = x["atr"]
    bd, bod = x["bd"], x["bod"]
    N = len(O)
    rows, busy = [], -1
    up_gap = L[2:] - H[:-2]
    dn_gap = L[:-2] - H[2:]
    for i in range(2, N - 1):
        d = bd[i]
        if d >= nd or not np.isfinite(A[d]) or bod[i] >= xbar - 2 or i <= busy:
            continue
        side = 0
        if up_gap[i - 2] >= min_gap * A[d]:
            side, top, bot = 1, L[i], H[i - 2]
        elif dn_gap[i - 2] >= min_gap * A[d]:
            side, top, bot = -1, H[i], L[i - 2]
        if side == 0:
            continue
        if trend == "BTC" and x["sdir"][d] != side:
            continue
        lvl = top if entry == "top" else (top + bot) / 2
        sl = bot
        risk = abs(lvl - sl)
        tgt = lvl + side * tp * risk
        endb = d * 96 + xbar
        k = -1
        for j in range(i + 1, min(i + 1 + within, endb)):
            if (side > 0 and L[j] <= lvl) or (side < 0 and H[j] >= lvl):
                k = j
                break
        if k < 0:
            continue
        e = min(O[k], lvl) if side > 0 else max(O[k], lvl)
        xe, xp = endb, O[endb] if endb < N else C[N - 1]
        for j in range(k, endb):
            if (side > 0 and L[j] <= sl) or (side < 0 and H[j] >= sl):
                xe, xp = j + 1, (min(O[j], sl) if (side > 0 and j > k) else sl) if side > 0 else (max(O[j], sl) if j > k else sl)
                break
            if j > k and ((side > 0 and H[j] >= tgt) or (side < 0 and L[j] <= tgt)):
                xe, xp = j + 1, (max(O[j], tgt) if side > 0 else min(O[j], tgt))
                break
        rows.append((d, side, k, xe, e, xp))
        busy = xe
    d, sd, eb, xb, e, xp = map(np.array, zip(*rows))
    T = pd.DataFrame(dict(coin=a, side=sd, e=e, xp=xp, te=D0 + pd.to_timedelta(eb * 15, unit="m"), tx=D0 + pd.to_timedelta(xb * 15, unit="m"),
                          A=A[d], w=1.0, gross=sd * (xp - e) / A[d], costR=XL.COST[a] * e / A[d]))
    return X2.add_swap(T[np.isfinite(T.gross)].reset_index(drop=True))


def ye02(X, fx, CAND):
    v = {"隙間ATR×0.2以上・上端で入る": dict(min_gap=0.2), "隙間ATR×0.4以上・上端で入る": dict(min_gap=0.4),
         "隙間ATR×0.2以上・真ん中で入る": dict(min_gap=0.2, entry="mid"), "隙間ATR×0.2以上・BTCの5日平均の向きだけ": dict(min_gap=0.2, trend="BTC")}
    vv = {k: ((lambda kw=kw: fvg("ETH", X, **kw)), "自動売買（指値）", "15分足") for k, kw in v.items()}
    res, bk = X4.item("YE02", "フェアバリューギャップへの戻り（ETHの15分足。隙間まで戻ったら元の向きに。利確2R・日本時間5時に決済）", vv, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- 本体
def main(cache, which):
    setgroup()
    print(f"（「{GROUP}」の {'・'.join(which)} の古い行を {Y1.drop_ids(which)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    X2.BAR = "5分足"
    am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    ni = X5.night("ETH", X, days)
    CAND = cat(am, pm, ni)
    parts = {"朝": am, "昼": pm, "夜": ni}
    out = {}
    if "YA01" in which:
        out["YA01"] = ya01(X, days, fx, CAND)
    if "YA03" in which:
        out["YA03"] = ya03(X, fx, cache, CAND)
    if "YB01" in which:
        out["YB01"] = yb01(X, fx, cache, CAND, parts)
    if "YB03" in which:
        out["YB03"] = yb03(X, fx, cache, CAND, parts)
    if "YB04" in which:
        out["YB04"] = yb04(X, fx, cache, CAND, parts)
    if "YE02" in which:
        out["YE02"] = ye02(X, fx, CAND)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["YA01", "YA03", "YB01", "YB03", "YB04", "YE02"])
