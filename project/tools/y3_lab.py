#!/usr/bin/env python3
"""新しいロジックの候補（new_logic_candidates.md）第3回：残りの「△」「×〜△」「×」。

  YC01 CPI（米国の物価）の発表のあと（発表は米国東部時間8時半。日本時間22時半、米国の夏時間は21時半）
  YC02 FOMC（米国の金利）の日（声明は米国東部時間14時。日本時間4時、夏は3時）
  YD03 恐怖と強欲指数の極端（alternative.me）
  YD04 オプションが予想する値動き（Deribit の DVOL）：R02 の「静かな日」の判定に使う・候補を絞る
  YD02 韓国の取引所の上乗せ（アップビットのウォン建て÷（Binance×ドル円ならぬドル・ウォン））
  YD05 USDT の大きな発行（DefiLlama の発行残高）
  YE03 SOL と ETH の比の日中の戻り（2つを同時に、逆向きに持つ）
発表日：CPI は米国労働統計局（BLS）の発表の予定と記録、FOMC は連銀の会合の予定（2021年1月〜2026年11月）。
物差し・基準・記録の仕方は第1回（y1_lab.py）と同じ。結果は results.csv（グループ「新ロジック第3回」）。
使い方: python3 -I project/tools/y3_lab.py <キャッシュ> [YC01 YC02 YD03 YD04 YD02 YD05 YE03]
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import other_data as OD  # noqa: E402
import y1_lab as Y1  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, nan, D0, C0, DAY, B5, trades, judge, with_cand, corr_daily, period  # noqa: E402
from y2_lab import daily820, cand_filter  # noqa: E402

GROUP = "新ロジック第3回"

# CPI の発表日（BLS。2025年10月分は政府閉鎖で出ず、9月分は10月24日・11月分は12月18日に遅れた。2026年1月分は2月13日に遅れた）
CPI = """2021-01-13 2021-02-10 2021-03-10 2021-04-13 2021-05-12 2021-06-10 2021-07-13 2021-08-11 2021-09-14 2021-10-13 2021-11-10 2021-12-10
2022-01-12 2022-02-10 2022-03-10 2022-04-12 2022-05-11 2022-06-10 2022-07-13 2022-08-10 2022-09-13 2022-10-13 2022-11-10 2022-12-13
2023-01-12 2023-02-14 2023-03-14 2023-04-12 2023-05-10 2023-06-13 2023-07-12 2023-08-10 2023-09-13 2023-10-12 2023-11-14 2023-12-12
2024-01-11 2024-02-13 2024-03-12 2024-04-10 2024-05-15 2024-06-12 2024-07-11 2024-08-14 2024-09-11 2024-10-10 2024-11-13 2024-12-11
2025-01-15 2025-02-12 2025-03-12 2025-04-10 2025-05-13 2025-06-11 2025-07-15 2025-08-12 2025-09-11 2025-10-24 2025-12-18
2026-01-13 2026-02-13 2026-03-11 2026-04-10 2026-05-12 2026-06-10 2026-07-14 2026-08-12 2026-09-11 2026-10-14 2026-11-10""".split()
# FOMC の声明の日（予定どおりの会合の最終日。2021〜2026年11月に予定外の会合はない）
FOMC = """2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28""".split()


def setgroup():
    Y1.GROUP = GROUP
    X2.GROUP = GROUP


def add_swap_multi(T):
    """何日も持つ買いに、またいだスワップの時刻ごとのスワップを引く（金曜は3日分・土日はなし）。"""
    if not len(T):
        return T
    te, tx = pd.DatetimeIndex(T.te), pd.DatetimeIndex(T.tx)
    rate = np.array([XL.SWAP[a] for a in T.coin])
    long_ = T.side.to_numpy() > 0
    days = np.zeros(len(T))
    for k in range(0, 12):
        day = te.normalize() + pd.Timedelta(days=k)
        roll = day + pd.to_timedelta(np.where(XL.VX.summer(day), 21, 22), unit="h")
        cross = (roll > te) & (roll < tx) & long_
        days += np.where(cross, XL.SCHED[roll.dayofweek.to_numpy()], 0)
    T = T.copy()
    T["gross"] = T["gross"] - days * rate * T.e.to_numpy() / T.A.to_numpy()
    return T


def hold_trades(d, side, n=1, a="ETH"):
    """8時20分区切りの日 c の始値で入り、n 日後の8時20分に決済（持っている間の合図は見送る）。d は daily820 の形。"""
    rows, busy = [], -1
    m = len(d["O"])
    for c in np.flatnonzero(side != 0):
        if c <= busy or c + n - 1 >= m or not (np.isfinite(d["A"][c]) and np.isfinite(d["O"][c]) and np.isfinite(d["C"][c + n - 1])):
            continue
        rows.append((c, side[c]))
        busy = c + n - 1
    if not rows:
        return pd.DataFrame(columns=["coin", "side", "e", "xp", "te", "tx", "A", "w", "gross", "costR"])
    c, s = map(np.array, zip(*rows))
    e, xp, A = d["O"][c], d["C"][c + n - 1], d["A"][c]
    T = pd.DataFrame(dict(coin=a, side=s.astype(int), e=e, xp=xp, te=d["t0"][c], tx=d["t0"][c] + n * DAY, A=A, w=1.0,
                          gross=s * (xp - e) / A, costR=XL.COST[a] * e / A))
    return add_swap_multi(T)


def cycle_of(ts):
    """時刻（UTC）を含む8時20分区切りの日の番号。"""
    return ((pd.DatetimeIndex(ts) - C0) // DAY).to_numpy()


# ---------------------------------------------------------------- YC01・YC02
def event_bars(dates, et_hour, et_min, days):
    """発表の日（UTCの日の番号）と、その日の中の5分足の番号。米国東部時間 et_hour:et_min。"""
    dd = pd.DatetimeIndex(pd.to_datetime(dates))
    d = ((dd - D0) // DAY).to_numpy()
    ok = (d >= 0) & (d < len(days)) & (dd >= XL.START) & (dd <= XL.END)
    d, dd = d[ok], dd[ok]
    utc_h = et_hour + np.where(XL.VX.summer(dd), 4, 5)
    return d, ((utc_h * 60 + et_min) // 5).astype(int), dd


def event_trades(X, d, r, kind, k=3, xbar=280):
    """kind：'mom'（発表から k 本の向きに、k 本目の始値で入る）・'fade'（その逆）。xbar：決済の足（280＝日本時間の翌朝8時20分）。"""
    x = X["ETH"]
    O, C = x["F"]["O"], x["F"]["C"]
    b = d * 288 + r
    mv = C[b + k - 1] - O[b]
    sd = np.sign(mv) * (1 if kind == "mom" else -1)
    ok = (sd != 0) & np.isfinite(x["atr"][d])
    return trades("ETH", x, d[ok], sd[ok], b[ok] + k, d[ok] * 288 + xbar)


def straddle(X, d, r, pre=6, xbar=280):
    """発表の前 pre 本の高値・安値に、上下別々の逆指値（発表の足から）。損切りは反対側、決済は xbar の足。"""
    x, nd = X["ETH"], X["ETH"]["nd"]
    up, dn = nan(nd), nan(nd)
    st = np.zeros(nd, np.int64)
    ok = np.zeros(nd, bool)
    H, L = x["F"]["H"], x["F"]["L"]
    for dd, rr in zip(d, r):
        b = dd * 288 + rr
        up[dd], dn[dd], st[dd], ok[dd] = H[b - pre:b].max(), L[b - pre:b].min(), rr, True
    n_ = nan(nd)
    return cat(X2.add_swap(XL.brk5("ETH", x, up, n_, dn, n_, n_, n_, st, np.full(nd, xbar - 1), np.full(nd, xbar), ok)),
               X2.add_swap(XL.brk5("ETH", x, n_, dn, n_, up, n_, n_, st, np.full(nd, xbar - 1), np.full(nd, xbar), ok)))


def yc(X, days, fx, CAND, parts, pid, dates, hh, mm, label):
    d, r, dd = event_bars(dates, hh, mm, days)
    print(f"\n（{pid}：{label}の発表 {len(d)}回。日本時間の{'21時半〜22時半' if pid == 'YC01' else '3時〜4時'}）")
    if pid == "YC01":
        v = {"発表から15分の向きに入り、翌朝8時20分に決済": ((lambda: event_trades(X, d, r, "mom", 3)), "決まった時刻（発表の15分後）"),
             "発表から30分の向きに入り、翌朝8時20分に決済": ((lambda: event_trades(X, d, r, "mom", 6)), "決まった時刻（発表の30分後）"),
             "発表から15分の向きと逆に入り、翌朝8時20分に決済": ((lambda: event_trades(X, d, r, "fade", 3)), "決まった時刻（発表の15分後）"),
             "発表の前30分の高値・安値に上下の逆指値（損切りは反対側）": ((lambda: straddle(X, d, r)), "決まった時刻（発表の前に注文）")}
    else:
        v = {"翌朝8時20分に、声明から8時20分までの向きに入り、1日持つ": ((lambda: event_trades(X, d, r, "mom", 280 - r, 280 + 288)), "朝の注文"),
             "翌朝8時20分に、声明から8時20分までの向きと逆に入り、1日持つ": ((lambda: event_trades(X, d, r, "fade", 280 - r, 280 + 288)), "朝の注文"),
             "声明から1時間の向きに入り、翌朝8時20分に決済": ((lambda: event_trades(X, d, r, "mom", 12)), "自動売買（夜中）"),
             "声明の前30分の高値・安値に上下の逆指値（損切りは反対側）": ((lambda: straddle(X, d, r)), "自動売買（夜中）")}
    res, bk = X4.item(pid, f"{label}の発表のあと（ETH）", v, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    # 候補を休む形
    ev_t = D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")
    cyc = set(cycle_of(ev_t))
    MAN = X5.MANUAL
    f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         f"{label}の発表がある日（8時20分区切り）は、候補の注文を休む": ((lambda: cand_filter(parts, lambda T, c: ~np.isin(c, list(cyc)))), MAN)}
    res2, bk2 = X4.item(pid, f"{label}の日に候補（ETHの朝＋昼＋夜）を休む", f, fx, (0.05,))
    Tc = CAND[np.isin(X4.cday(CAND), list(cyc))]
    rr = X4.rr(Tc)
    print(f"  {label}の日の候補の取引：{len(Tc)}回・1回の平均{rr.mean():+.3f}R（ふだんは{X4.rr(CAND).mean():+.3f}R）・勝率{(rr > 0).mean() * 100:.0f}%")
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


# ---------------------------------------------------------------- YD03 恐怖と強欲指数
def yd03(X, fx, cache, CAND, parts):
    fg = OD.fng(cache)
    d = daily820(X)
    m = len(d["O"])
    day = d["t0"].normalize()                                      # 8時20分（UTC23時20分）の23時間前、UTC0時に出た値
    fv = fg.reindex(day).to_numpy().astype(float)
    print(f"\n（YD03：恐怖と強欲指数 {fg.index.min():%Y-%m-%d}〜。20以下の日{np.nanmean(fv <= 20) * 100:.0f}%・80以上の日{np.nanmean(fv >= 80) * 100:.0f}%）")
    v = {"20以下なら買い・80以上なら売り（逆張り・1日）": (np.where(fv <= 20, 1, np.where(fv >= 80, -1, 0)), 1),
         "25以下なら買い・75以上なら売り（逆張り・1日）": (np.where(fv <= 25, 1, np.where(fv >= 75, -1, 0)), 1),
         "80以上なら買い・20以下なら売り（順張り・1日）": (np.where(fv >= 80, 1, np.where(fv <= 20, -1, 0)), 1),
         "20以下なら買い・80以上なら売り（逆張り・5日持つ）": (np.where(fv <= 20, 1, np.where(fv >= 80, -1, 0)), 5)}
    vv = {k: ((lambda s=s, n=n: hold_trades(d, s.astype(int), n)), "8時20分に成行") for k, (s, n) in v.items()}
    res, bk = X4.item("YD03", "恐怖と強欲指数の極端（ETH。8時20分に成行で入る）", vv, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    MAN = X5.MANUAL
    f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "80以上の日の買い・20以下の日の売りをやめる": ((lambda: cand_filter(parts, lambda T, c: ~(((T.side.to_numpy() > 0) & (fv[np.minimum(c, m - 1)] >= 80)) | ((T.side.to_numpy() < 0) & (fv[np.minimum(c, m - 1)] <= 20))))), MAN),
         "20以下か80以上の日は休む": ((lambda: cand_filter(parts, lambda T, c: ~((fv[np.minimum(c, m - 1)] <= 20) | (fv[np.minimum(c, m - 1)] >= 80)))), MAN)}
    res2, bk2 = X4.item("YD03", "恐怖と強欲指数で候補（ETHの朝＋昼＋夜）の取引を絞る", f, fx, (0.05,))
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


# ---------------------------------------------------------------- YD04 DVOL
def r02_mask(X, quiet):
    """R02（今のLINE通知の決まり）の「静かな日」の判定を quiet（8時20分区切りの日ごと）に替えたもの。xs4_lab.r02 と同じ作り。"""
    x = X["ETH"]
    s, m, S = x["s"], x["sm"], x["S"]
    dd = s["sdir"][:m]
    up = np.where(dd > 0, s["dO"][:m] + 0.8 * s["rng"][:m], np.nan)
    dn = np.where(dd < 0, s["dO"][:m] - 0.8 * s["rng"][:m], np.nan)
    ok = quiet[:m] & np.isfinite(s["atr"][:m]) & np.isfinite(s["rng"][:m])
    o = XL.D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, 275, np.int64), np.full(m, 288, np.int64),
                    up, dn, nan(m), nan(m), nan(m), nan(m), nan(m), np.zeros(m, np.int64), ok)
    T = X2.add_swap(XL.table("ETH", x, o, 5, C0, s["atr"], w=lambda sd: np.where(sd > 0, 1.0, 0.5)))
    T = T.sort_values("te").reset_index(drop=True)
    day = X4.cday(T)
    res = dict(zip(day, ((T.gross - T.costR) > 0).to_numpy()))
    mult = []
    for k in day:
        r1 = [res[q] for q in (k - 1,) if q in res]
        r2 = [res[q] for q in (k - 2, k - 1) if q in res]
        mult.append(2.0 if (r2 and not any(r2)) else (0.5 if (r1 and all(r1)) else 1.0))
    T["w"] = T.w * np.array(mult)
    return T


def yd04(X, fx, cache, CAND, parts):
    dv = OD.dvol(cache, "ETH")["close"]
    m = X["ETH"]["sm"]
    t0 = C0 + pd.to_timedelta(np.arange(m), unit="D")
    i = dv.index.searchsorted(t0 - pd.Timedelta(hours=1), side="right") - 1
    now = np.where(i >= 0, dv.to_numpy()[np.maximum(i, 0)], np.nan)
    now[(i < 0)] = np.nan
    med = pd.Series(now).rolling(365, min_periods=180).median().shift(1).to_numpy()
    dq = ~(now >= med)                                   # 分からない日は「静か」とみなす（R02 と同じ扱い）
    rq = X["ETH"]["s"]["quiet"][:m]
    base = X4.r02("ETH", X)
    chk = r02_mask(X, rq)
    same = len(chk) == len(base) and np.allclose(np.sort(chk.gross.to_numpy()), np.sort(base.gross.to_numpy()))
    with period("2021-04-01"):
        print(f"\n（YD04：ETHのDVOL {dv.index.min():%Y-%m-%d}〜。2021年4月から見る。R02を作り直した形が元と同じか：{same}）")
        v = {"R02そのまま（過去10日の値動きで静かな日）": ((lambda: base), "朝の注文"),
             "R02の静かな日を、DVOLが過去1年の中央値より低い日に替える": ((lambda: r02_mask(X, dq)), "朝の注文"),
             "R02：過去10日の値動きもDVOLも静かな日だけ": ((lambda: r02_mask(X, rq & dq)), "朝の注文"),
             "R02：静かな日の判定なし（参考）": ((lambda: r02_mask(X, np.ones(m, bool))), "朝の注文")}
        res, bk = X4.item("YD04", "DVOL（オプションが予想する値動き）を R02 の静かな日の判定に使う（ETH）", v, fx, (0.05,))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
        MAN = X5.MANUAL
        hi = now >= med
        f = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
             "DVOLが過去1年の中央値より高い日だけ": ((lambda: cand_filter(parts, lambda T, c: hi[np.minimum(c, m - 1)])), MAN),
             "DVOLが過去1年の中央値より低い日だけ": ((lambda: cand_filter(parts, lambda T, c: ~hi[np.minimum(c, m - 1)])), MAN)}
        res2, bk2 = X4.item("YD04", "DVOLで候補（ETHの朝＋昼＋夜）の取引を絞る", f, fx, (0.05,))
    return dict(res=res, bk=bk, j=j, res2=res2, bk2=bk2)


# ---------------------------------------------------------------- YD02 韓国の上乗せ
def yd02(X, fx, cache):
    up = OD.upbit(cache, "ETH")["close"]
    krw = OD.usdkrw(cache)
    F = X["ETH"]["F"]["C"]
    k = ((up.index - D0) // B5).to_numpy() + 11
    okk = (k >= 0) & (k < len(F))
    bn = pd.Series(np.nan, index=up.index)
    bn[okk] = F[k[okk]]
    fxd = krw.reindex(up.index.normalize() - pd.Timedelta(days=1), method="ffill").to_numpy()    # 前の日のドル・ウォン
    prem = (up / (bn * fxd) - 1).dropna()
    p24 = prem.rolling(24, min_periods=12).mean()
    d = daily820(X)
    m = len(d["O"])
    i = p24.index.searchsorted(d["t0"] - pd.Timedelta(hours=1), side="right") - 1
    now = np.where(i >= 0, p24.to_numpy()[np.maximum(i, 0)], np.nan)
    prev = np.r_[np.nan, now[:-1]]
    q9 = pd.Series(now).rolling(365, min_periods=180).quantile(0.9).shift(1).to_numpy()
    q1 = pd.Series(now).rolling(365, min_periods=180).quantile(0.1).shift(1).to_numpy()
    y = prem[prem.index >= XL.START]
    print(f"\n（YD02：韓国の上乗せ（ETH、1時間ごと）の平均 {y.mean() * 100:+.2f}%・年ごと：" +
          " ".join(f"{yy}年{v * 100:+.2f}%" for yy, v in y.groupby(y.index.year).mean().items()) + "）")
    cross = (prev <= 0) & (now > 0)
    v = {"上乗せがマイナスからプラスに変わったら買い・7日持つ": (np.where(cross, 1, 0), 7),
         "上乗せがマイナスからプラスに変わったら買い・1日": (np.where(cross, 1, 0), 1),
         "上乗せが過去1年の上から1割なら売り・下から1割なら買い（1日）": (np.where(now > q9, -1, np.where(now < q1, 1, 0)), 1),
         "上乗せが過去1年の上から1割なら買い・下から1割なら売り（1日）": (np.where(now > q9, 1, np.where(now < q1, -1, 0)), 1)}
    vv = {kk: ((lambda s=s, n=n: hold_trades(d, s.astype(int), n)), "8時20分に成行") for kk, (s, n) in v.items()}
    res, bk = X4.item("YD02", "韓国の取引所の上乗せ（ETH。8時20分に成行で入る）", vv, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- YD05 USDT の発行
def yd05(X, fx, cache):
    s = OD.usdt(cache)
    s.index = s.index.normalize()
    ds = s.diff()
    d = daily820(X)
    day = d["t0"].normalize()                                      # 8時20分（UTC23時20分）の時点で、その日の UTC0時の残高まで見えている
    a0 = ds.reindex(day).to_numpy()
    a1 = ds.reindex(day - DAY).to_numpy()                          # 1日遅らせた形（その日の値が UTC0時の残高か分からない時の用心）
    q9 = pd.Series(a0).rolling(365, min_periods=180).quantile(0.9).shift(1).to_numpy()
    q9b = pd.Series(a1).rolling(365, min_periods=180).quantile(0.9).shift(1).to_numpy()
    print(f"\n（YD05：USDTの発行残高 {s.index.min():%Y-%m-%d}〜。1日の増え方の上から1割は、過去1年でおよそ{np.nanmedian(q9) / 1e6:,.0f}百万ドル以上）")
    v = {"USDTの1日の増え方が過去1年の上から1割の日の後、買い・1日": (np.where(a0 > q9, 1, 0), 1),
         "同じ・3日持つ": (np.where(a0 > q9, 1, 0), 3),
         "1日遅らせた増え方で、買い・1日": (np.where(a1 > q9b, 1, 0), 1),
         "USDTが5億ドル以上増えた日の後、買い・1日": (np.where(a0 > 5e8, 1, 0), 1)}
    vv = {kk: ((lambda s_=s_, n=n: hold_trades(d, s_.astype(int), n)), "8時20分に成行") for kk, (s_, n) in v.items()}
    res, bk = X4.item("YD05", "USDTの大きな発行の後の買い（ETH。8時20分に成行で入る）", vv, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- YE03 SOL と ETH の比
def pair(X, zt=2.0, mx=48, z_exit=0.5):
    E, S_ = X["ETH"], X["SOL"]
    nd = E["nd"]
    n = nd * 288
    CE, CS = E["F"]["C"][:n + 288], S_["F"]["C"][:n + 288]
    OE, OS = E["F"]["O"][:n + 288], S_["F"]["O"][:n + 288]
    lr = pd.Series(np.log(CS) - np.log(CE))
    mu = lr.rolling(288, min_periods=200).mean().shift(1)
    sd = lr.rolling(288, min_periods=200).std().shift(1)
    z = ((lr - mu) / sd).to_numpy()
    rows, i = [], 288
    cand = np.flatnonzero(np.abs(np.nan_to_num(z[:n])) > zt)
    busy = -1
    for i in cand:
        if i <= busy or i + 1 >= n:
            continue
        s = -int(np.sign(z[i]))                                   # z が高い（SOL が割高）なら SOL を売り・ETH を買い
        eb = i + 1
        seg = np.abs(np.nan_to_num(z[eb:eb + mx], nan=9))
        hit = np.flatnonzero(seg < z_exit)
        xb = eb + (hit[0] + 1 if len(hit) else mx)
        rows.append((eb // 288, s, eb, xb))
        busy = xb
    d, s, eb, xb = map(np.array, zip(*rows))
    Ts = trades("SOL", S_, d, s, eb, xb)
    Te = trades("ETH", E, d, -s, eb, xb)
    T = cat(Ts, Te)
    T["w"] = 0.5
    return T


def ye03(X, fx, CAND):
    v = {}
    for zt in (2.0, 3.0):
        for mx, hn in ((48, "4時間"), (144, "12時間")):
            v[f"SOL÷ETHが24時間の平均から{zt:g}σ離れたら戻る向き（最長{hn}）"] = ((lambda zt=zt, mx=mx: pair(X, zt, mx)), "自動売買（2つ同時）")
    res, bk = X4.item("YE03", "SOLとETHの比の日中の戻り（高い方を売り・安い方を買い。それぞれ半分の量）", v, fx, (0.05,))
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
    if "YC01" in which:
        out["YC01"] = yc(X, days, fx, CAND, parts, "YC01", CPI, 8, 30, "CPI")
    if "YC02" in which:
        out["YC02"] = yc(X, days, fx, CAND, parts, "YC02", FOMC, 14, 0, "FOMC")
    if "YD03" in which:
        out["YD03"] = yd03(X, fx, cache, CAND, parts)
    if "YD04" in which:
        out["YD04"] = yd04(X, fx, cache, CAND, parts)
    if "YD02" in which:
        out["YD02"] = yd02(X, fx, cache)
    if "YD05" in which:
        out["YD05"] = yd05(X, fx, cache)
    if "YE03" in which:
        out["YE03"] = ye03(X, fx, CAND)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["YC01", "YC02", "YD03", "YD04", "YD02", "YD05", "YE03"])
