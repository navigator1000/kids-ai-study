#!/usr/bin/env python3
"""短期トレードの検証 第1回（project/research/new_logic_candidates2.md の、短期で回せる候補）。

  ZA01 大きく動きそうな合図（DVOLの12時間の上げが過去1年で上から2%。今のBTCの通知と同じ）の時に、
       ETH・SOLの上下に逆指値を置き、先に届いた方だけに入る（OCO）。「続きそう」の時は24時間の向きに成行で入る形も。
  ZA02 その合図を、今の候補（ETHの朝＋昼＋夜・FOMCの日は休む）の量や休みに使う
  ZA03 FOMC以外の米国の大きな発表の日（雇用統計・CPI・PPI・PCE・GDP・小売売上高）も、候補を休む
  ZC01 注文の流れの偏り（VPIN・Amihud・Kyleのλ・Roll）を、大きな動きの前触れとして値幅をそろえて比べ、取引でも試す
  ZD01 上げと下げの値動きの偏り（上下別のボラ・実現スキュー）
  ZE01 米国株先物（NQ=F・ES=F）・ドル円の1時間の動きが先に出るか（Yahoo、2024年7月〜）、コインベースの上乗せの1時間の急な変化
  ZC02 板の厚みの偏り（Binance先物の bookDepth、2023年1月〜）
  ZB03 上げている銘柄の割合（30銘柄）で、候補の向きを決める
物差しは ETH・SOL の複利チャレンジと同じ（xs1_lab.py）：1R＝ATR1本分、ETH往復0.05%・SOL往復0.10%、買いのスワップ。
1次・2次・3次の基準も同じ（y1_lab.judge）。結果は results.csv（グループ「短期第1回」）。
使い方: python3 -I project/tools/z1_lab.py <キャッシュ> [ZA01 ZA02 ZA03 ZC01 ZD01 ZE01 ZC02 ZB03]
"""
import os
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import big_move_notify as BMN  # noqa: E402
import bm1_lab as B1  # noqa: E402
import other_data as OD  # noqa: E402
import registry as RG  # noqa: E402
import y1_lab as Y1  # noqa: E402
import y3_lab as Y3  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, D0, DAY, B5, judge, with_cand, period  # noqa: E402
from y2_lab import cand_filter  # noqa: E402

GROUP = "短期第1回"
MAN = X5.MANUAL
LINE_HOW = "LINEの合図を見て手で注文（合図の足が終わってから10分後に入ったことにする）"


def setgroup():
    Y1.GROUP = GROUP
    X2.GROUP = GROUP
    X2.BAR = "5分足"


def stab(T):
    s = XL.strength(T)
    return s["s"], s["s1"], s["s2"], s["a"]


def table(a, X, rows):
    """(side, e, xp, eb, xb) の一覧から取引の表（xs1_lab.table と同じ形）。"""
    x = X[a]
    if not rows:
        return pd.DataFrame(columns=["coin", "side", "e", "xp", "te", "tx", "A", "w", "gross", "costR"])
    s, e, xp, eb, xb = (np.array(v) for v in zip(*rows))
    Ad = x["atr"][np.minimum(eb // 288, len(x["atr"]) - 1)]   # 最後の日のあと（5分足は2日多い）に入った時は、最後の日のATR
    T = pd.DataFrame(dict(coin=a, side=s.astype(int), e=e, xp=xp, te=D0 + pd.to_timedelta(eb * 5, unit="m"),
                          tx=D0 + pd.to_timedelta((xb + 1) * 5, unit="m"), A=Ad, w=1.0, gross=s * (xp - e) / Ad, costR=XL.COST[a] * e / Ad))
    T = T[np.isfinite(T.gross)].reset_index(drop=True)
    return X2.add_swap(T)


def exit_scan(O, H, L, C, side, e, j, sl, tp, last):
    """入った足 j から last 本目の手前まで。損切りを先に見る（入った足でも）。利確は次の足から。"""
    for i in range(j, last):
        if side > 0:
            if L[i] <= sl:
                return (sl if i == j else min(O[i], sl)), i
            if i > j and np.isfinite(tp) and H[i] >= tp:
                return max(O[i], tp), i
        else:
            if H[i] >= sl:
                return (sl if i == j else max(O[i], sl)), i
            if i > j and np.isfinite(tp) and L[i] <= tp:
                return min(O[i], tp), i
    return C[last - 1], last - 1


def oco(X, a, bars, k, sl, tp, hold, watch=144, sides=None):
    """足の番号 bars（入る基準の足）ごとに、始値±ATR×k に逆指値。先に届いた方に入る（同じ足で両方に届いたら見送り）。
    sl：'opp'（反対側の線）か ATR の倍数。tp：ATR の倍数（0なら置かない）。hold：入ってから持つ本数。
    sides を渡すと、その向きの成行（入る基準の足の始値）で入る。"""
    x = X[a]
    O, H, L, C = (x["F"][c] for c in "OHLC")
    N = len(O)
    rows = []
    for n, b in enumerate(bars):
        b = int(b)
        if b < 0 or b + watch + hold + 2 >= N or b // 288 >= len(x["atr"]):
            continue
        At = x["atr"][b // 288]
        if not np.isfinite(At) or At <= 0:
            continue
        p0 = O[b]
        if sides is not None:
            side = int(np.sign(sides[n]))
            if side == 0:
                continue
            j, e = b, p0
            s_ = e - side * (sl if sl != "opp" else 1.0) * At
        else:
            U, D = p0 + k * At, p0 - k * At
            j, side = -1, 0
            for i in range(b, b + watch):
                u, v = H[i] >= U, L[i] <= D
                if u and v:
                    break
                if u or v:
                    j, side = i, (1 if u else -1)
                    e = max(O[i], U) if u else min(O[i], D)
                    break
            if j < 0:
                continue
            s_ = (D if side > 0 else U) if sl == "opp" else e - side * sl * At
        t_ = e + side * tp * At if tp else np.nan
        xp, xb = exit_scan(O, H, L, C, side, e, j, s_, t_, j + hold)
        rows.append((side, e, xp, j, xb))
    return table(a, X, rows)


def both_coins(fn):
    return lambda: cat(*[fn(a) for a in XL.COINS])


# ---------------------------------------------------------------- 大きく動きそうな合図
def hourly_of(X, a):
    F = X[a]["F"]
    n = len(F["O"]) // 12
    r = {c: F[c][:n * 12].reshape(n, 12) for c in "OHLC"}
    idx = D0 + pd.to_timedelta(np.arange(n), unit="h")
    return pd.DataFrame(dict(open=r["O"][:, 0], high=r["H"].max(1), low=r["L"].min(1), close=r["C"][:, -1]), index=idx)


def alerts(cache, X, src="BTC", t0="2021-09-01", t1="2026-11-24"):
    """今の通知と同じ合図（24時間は次を出さない）。t_known は合図の足が終わった時刻。"""
    h = B1.hourly(cache) if src == "BTC" else hourly_of(X, src)
    dv = pd.read_csv(os.path.join(cache, f"{src}_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    f = BMN.frame(h, dv)
    sig = f["sig"].fillna(False).to_numpy(bool)
    idx = f.index
    keep, last = [], None
    for i in np.flatnonzero(sig & np.asarray(idx >= pd.Timestamp(t0)) & np.asarray(idx < pd.Timestamp(t1))):
        if last is None or idx[i] - last >= pd.Timedelta(hours=BMN.COOL):
            keep.append(i)
            last = idx[i]
    A = f.iloc[keep][["close", "dvol", "up", "rank", "rk24", "ret24"]].copy()
    A["t_known"] = A.index + pd.Timedelta(hours=1)
    A["state"] = [BMN.state(v)[0] if np.isfinite(v) else "動き始め" for v in A["rk24"]]
    return A


def bars_of(times, delay_min=10):
    """合図がわかった時刻から delay_min 分後に始まる5分足の番号。"""
    t = pd.DatetimeIndex(times) + pd.Timedelta(minutes=delay_min)
    return np.ceil((t - D0) / B5).astype(np.int64)


def za01(cache, X, fx, CAND):
    A = alerts(cache, X, "BTC")
    print(f"\n（ZA01：BTCのDVOLの合図 {len(A)}回（2021年9月〜2026年11月）。状態：" +
          "・".join(f"{k}{v}回" for k, v in A["state"].value_counts().items()) + "）")
    b = bars_of(A.t_known)
    cont = (A["state"] == "続きそう").to_numpy()
    sgn = np.sign(A["ret24"].to_numpy())
    v = {"上下にATR×0.5・損切りは反対側・利確ATR×2・12時間": (both_coins(lambda a: oco(X, a, b, 0.5, "opp", 2.0, 144)), LINE_HOW),
         "上下にATR×0.5・損切りは反対側・利確なし・24時間": (both_coins(lambda a: oco(X, a, b, 0.5, "opp", 0.0, 288)), LINE_HOW),
         "上下にATR×0.25・損切りATR×1・利確ATR×2・12時間": (both_coins(lambda a: oco(X, a, b, 0.25, 1.0, 2.0, 144)), LINE_HOW),
         "上下にATR×1・損切りATR×1・利確ATR×2・24時間": (both_coins(lambda a: oco(X, a, b, 1.0, 1.0, 2.0, 288)), LINE_HOW),
         "続きそうな時だけ24時間の向きに成行・損切りATR×1・利確ATR×2・24時間": (both_coins(lambda a: oco(X, a, b[cont], 0, 1.0, 2.0, 288, sides=sgn[cont])), LINE_HOW),
         "続きそうでない時だけ上下にATR×0.5・反対側・利確ATR×2・12時間": (both_coins(lambda a: oco(X, a, b[~cont], 0.5, "opp", 2.0, 144)), LINE_HOW)}
    with period("2021-09-01"):
        res, bk = X4.item("ZA01", "大きく動きそうな合図の時に上下に逆指値（ETH・SOL、BTCのDVOLの合図）", v, fx, (0.03, 0.05, 0.08))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
        out = dict(res=res, bk=bk, j=j)
        # 同じ形で、ETHのDVOLの合図・遅れ
        AE = alerts(cache, X, "ETH")
        be = bars_of(AE.t_known)
        k, sl, tp, hold = {"上下にATR×0.5・損切りは反対側・利確ATR×2・12時間": (0.5, "opp", 2.0, 144),
                           "上下にATR×0.5・損切りは反対側・利確なし・24時間": (0.5, "opp", 0.0, 288),
                           "上下にATR×0.25・損切りATR×1・利確ATR×2・12時間": (0.25, 1.0, 2.0, 144),
                           "上下にATR×1・損切りATR×1・利確ATR×2・24時間": (1.0, 1.0, 2.0, 288)}.get(bk, (0.5, "opp", 2.0, 144))
        v2 = {f"ETHのDVOLの合図（{len(AE)}回）で同じ形": (both_coins(lambda a: oco(X, a, be, k, sl, tp, hold)), LINE_HOW),
              "BTCの合図で、気づくのが1時間遅れた時": (both_coins(lambda a: oco(X, a, bars_of(A.t_known, 60), k, sl, tp, hold)), LINE_HOW),
              "BTCの合図で、気づくのが3時間遅れた時": (both_coins(lambda a: oco(X, a, bars_of(A.t_known, 180), k, sl, tp, hold)), LINE_HOW)}
        res2, _ = X4.item("ZA01", f"「{bk[:20]}…」の形を、ETHのDVOLの合図・遅れで", v2, fx, (0.05,))
        out["res2"] = res2
    # 偶然との比べ：合図と同じ月に、ランダムな時刻で同じ形（200回）
    Tb = res[bk]["T"]
    rng = np.random.default_rng(3)
    months = pd.DatetimeIndex(A.t_known).to_period("M")
    real = XL.strength(Tb)["a"]
    sims = []
    for _ in range(200):
        tt = [pd.Timestamp(m.start_time) + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * m.days_in_month))) for m in months]
        bb = bars_of(tt)
        with period("2021-09-01"):
            Ts = cat(*[oco(X, a, bb, k, sl, tp, hold) if not bk.startswith("続きそう") else oco(X, a, bb[cont], 0, 1.0, 2.0, 288, sides=sgn[cont])
                       for a in XL.COINS])
            sims.append(XL.strength(Ts)["a"] if len(Ts) else 0.0)
    sims = np.array(sims)
    print(f"  偶然との比べ：同じ月のランダムな時刻に同じ形で入った200回の年平均は {np.percentile(sims, 5):+.2f}〜{np.percentile(sims, 95):+.2f}%"
          f"（中央値{np.median(sims):+.2f}%）。合図の時は{real:+.2f}%。同じか上になった割合{(sims >= real).mean() * 100:.1f}%")
    out["rand_time"] = float((sims >= real).mean() * 100)
    with_cand(CAND, Tb, fx, "候補（FOMCの日は休む）に足すと")
    return out


# ---------------------------------------------------------------- ZA02 合図を候補の量・休みに
def in_window(T, known, hours=24):
    te = T.te.to_numpy()
    kn = np.sort(pd.DatetimeIndex(known).to_numpy())
    pos = np.searchsorted(kn, te, side="right") - 1
    ok = pos >= 0
    out = np.zeros(len(T), bool)
    out[ok] = (te[ok] - kn[pos[ok]]) < np.timedelta64(hours, "h")
    return out


def za02(cache, X, fx, parts, fomc):
    A = alerts(cache, X, "BTC")
    base = cand_filter(parts, lambda T, c: ~np.isin(c, fomc))
    on = in_window(base, A.t_known)
    R = X4.rr(base)
    print(f"\n（ZA02：候補の取引のうち、合図から24時間以内に入ったもの {on.sum()}回・1回の平均{R[on].mean():+.3f}R・勝率{(R[on] > 0).mean() * 100:.0f}%"
          f"（ほかは{R[~on].mean():+.3f}R・{(R[~on] > 0).mean() * 100:.0f}%））")

    def wt(m):
        T = base.copy()
        T.loc[on, "w"] = T.loc[on, "w"] * m
        return T[T.w > 0].reset_index(drop=True)
    v = {"候補（FOMCの日は休む）そのまま": ((lambda: base), MAN),
         "合図から24時間は量を1.5倍": ((lambda: wt(1.5)), MAN),
         "合図から24時間は量を半分": ((lambda: wt(0.5)), MAN),
         "合図から24時間は休む": ((lambda: wt(0.0)), MAN)}
    res, bk = X4.item("ZA02", "大きく動きそうな合図を、候補の量・休みに使う", v, fx, (0.05,))
    return dict(res=res, bk=bk)


# ---------------------------------------------------------------- ZA03 米国の大きな発表の日を休む
def us_events(cache):
    """ALFRED の版の日付から、発表の日だけを残す（季節調整の改定・年1回の見直しの日を除く）。"""
    def get(n):
        d = OD.alfred_dates(cache, n)
        return d[(d >= "2021-01-01") & (d <= "2026-11-24")]
    nfp = get("nfp")
    nfp = nfp[~nfp.isin(pd.to_datetime(["2024-01-10", "2024-08-21"]))]
    ppi = get("ppi")
    ppi = ppi[~ppi.isin(pd.to_datetime(["2021-02-12", "2022-02-11", "2023-02-14", "2024-02-14"]))]
    gdp = get("gdp")
    gdp = gdp[((gdp.dt.dayofweek.isin([2, 3])) & (gdp.dt.day >= 20)) | (gdp.dt.year == 2026) | (gdp == pd.Timestamp("2025-12-23"))]
    ret = get("retail")
    ret = ret[~ret.isin(pd.to_datetime(["2021-04-26", "2022-04-25", "2023-04-24", "2024-04-23", "2025-04-25", "2026-09-28"]))]
    cpi = pd.Series(pd.to_datetime(Y3.CPI))
    return {"雇用統計": nfp, "CPI": cpi, "PPI": ppi, "PCE": get("pce"), "GDP": gdp, "小売売上高": ret}


def cycles_830(dates):
    t = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} 08:30").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None) for d in dates])
    return np.array(sorted(set(Y3.cycle_of(t))))


def za03(cache, X, days, fx, parts, fomc):
    EV = us_events(cache)
    cyc = {k: cycles_830(v) for k, v in EV.items()}
    allc = np.array(sorted(set().union(*[set(c) for c in cyc.values()])))
    print("\n（ZA03：発表の日（8時20分区切り）" + "・".join(f"{k}{len(c)}日" for k, c in cyc.items()) + f"、どれかがある日{len(allc)}日。FOMCの日は前から休む）")
    base = cand_filter(parts, lambda T, c: ~np.isin(c, fomc))

    def skip(c_):
        return cand_filter(parts, lambda T, c: ~np.isin(c, np.r_[fomc, c_]))
    R, cd = X4.rr(base), X4.cday(base)
    for k, c in cyc.items():
        m = np.isin(cd, c)
        print(f"  {k}の日の候補の取引：{m.sum()}回・1回の平均{R[m].mean():+.3f}R・勝率{(R[m] > 0).mean() * 100:.0f}%")
    m = np.isin(cd, allc)
    print(f"  どれかの日：{m.sum()}回・{R[m].mean():+.3f}R（ふだんの日{R[~m].mean():+.3f}R）")
    v = {"候補（FOMCの日は休む）そのまま": ((lambda: base), MAN)}
    for k, c in cyc.items():
        v[f"{k}の日も休む"] = ((lambda c=c: skip(c)), MAN)
    v["6つのどれかがある日は休む"] = ((lambda: skip(allc)), MAN)
    v["雇用統計とCPIの日だけ休む"] = ((lambda: skip(np.r_[cyc["雇用統計"], cyc["CPI"]])), MAN)
    res, bk = X4.item("ZA03", "FOMC以外の米国の大きな発表の日も、候補を休む", v, fx, (0.05,))
    # 偶然との比べ：発表のない平日（米国の日付）を同じ数だけ選んで休む
    wk = pd.DatetimeIndex([x for x in days if x.dayofweek < 5 and XL.START <= x <= XL.END])
    pool = np.array(sorted(set(Y3.cycle_of(wk + pd.Timedelta(hours=13))) - set(allc) - set(fomc)))
    rng = np.random.default_rng(5)
    b0 = stab(base)
    out = dict(res=res, bk=bk, rand={})
    for k in [bk] + (["6つのどれかがある日は休む"] if bk != "6つのどれかがある日は休む" else []):
        if k.startswith("候補"):
            continue
        n_ = len(np.unique(np.r_[allc] if k.startswith("6つ") else
                           np.r_[cyc["雇用統計"], cyc["CPI"]] if k.startswith("雇用統計と") else cyc[k.replace("の日も休む", "")]))
        real = stab(res[k]["T"])[0]
        sims = np.array([stab(skip(rng.choice(pool, n_, replace=False)))[0] for _ in range(300)])
        p = (sims >= real).mean() * 100
        print(f"  偶然との比べ（{k}）：発表のない平日を{n_}日選んで休んだ300回の安定度は {np.percentile(sims, 5):.2f}〜{np.percentile(sims, 95):.2f}"
              f"（中央値{np.median(sims):.2f}）。発表の日を休むと{real:.2f}（そのままは{b0[0]:.2f}）。同じか上になった割合{p:.1f}%")
        out["rand"][k] = p
    return out


# ---------------------------------------------------------------- ZC01 注文の流れの偏り（大きな動きの前触れとして）
def btc_1m(cache):
    cols = ["t", "close", "volume", "quote_volume", "taker_buy"]
    m = pd.concat([pd.read_csv(os.path.join(cache, f), usecols=cols, parse_dates=["t"], index_col="t") for f in ("BTC_1m_old.csv", "BTC_1m.csv")])
    m = m[~m.index.duplicated(keep="last")].sort_index()
    m = m.reindex(pd.date_range(m.index[0], m.index[-1], freq="1min"))
    m["close"] = m["close"].ffill()
    for c in ("volume", "quote_volume", "taker_buy"):
        m[c] = m[c].fillna(0.0)
    return m


def micro(cache, hidx):
    """BTCの1分足（成行の買いの量あり、2017年12月〜）から、1時間ごとの尺度。値はその足が終わった時点まででわかるもの。
    VPIN：出来高を「過去30日の1日の平均÷50」ずつに区切り、区切りごとの |買い−売り|÷出来高 の直近50区切りの平均（約1日）。
    AM：Amihud（1時間の値動きの大きさ÷売買代金の24時間平均）。KY：Kyleのλ（5分足の値動きを、成行の買い−売りの金額に
    当てはめた傾き、24時間）。ROLL：Rollの尺度（1分足の値動きが前の1分と逆向きになる強さ、24時間）。SI：24時間の成行の偏り。"""
    m = btc_1m(cache)
    idx = m.index
    c, v, dv = m["close"].to_numpy(), m["volume"].to_numpy(), m["quote_volume"].to_numpy()
    b = np.minimum(m["taker_buy"].to_numpy(), v)
    s = v - b
    H = pd.DataFrame(dict(B=b, S=s, V=v, DV=dv), index=idx).resample("1h").sum()
    hc = m["close"].resample("1h").last()
    hr = np.log(hc).diff()
    r24 = lambda x: x.rolling(24, min_periods=20).sum()  # noqa: E731
    out = pd.DataFrame(index=H.index)
    out["SI"] = (r24(H.B) - r24(H.S)) / r24(H.V)
    out["AM"] = (hr.abs() / H.DV.where(H.DV > 0)).rolling(24, min_periods=20).mean() * 1e9
    # VPIN（出来高の区切り）
    day_v = pd.Series(v, index=idx).resample("1D").sum()
    vb = (day_v.rolling(30, min_periods=10).mean().shift(1) / 50).reindex(idx.normalize()).to_numpy()
    okb = np.isfinite(vb) & (vb > 0)
    prog = np.cumsum(np.where(okb, v / np.where(okb, vb, 1.0), 0.0))
    bk = np.floor(prog).astype(np.int64)
    st = np.flatnonzero(np.r_[True, np.diff(bk) != 0])
    Bb, Sb, Vb = np.add.reduceat(b, st), np.add.reduceat(s, st), np.add.reduceat(v, st)
    ends = np.r_[st[1:] - 1, len(bk) - 1]
    vp = pd.Series(np.abs(Bb - Sb) / np.where(Vb > 0, Vb, np.nan)).rolling(50, min_periods=40).mean().to_numpy()
    hend = ((H.index + pd.Timedelta(hours=1) - idx[0]) // pd.Timedelta(minutes=1)).to_numpy() - 1
    pos = np.searchsorted(ends, hend, side="right") - 1
    out["VPIN"] = np.where(pos >= 0, vp[np.clip(pos, 0, None)], np.nan)
    # Kyle のλ（5分足・24時間）
    p5 = m["close"].resample("5min").last()
    r5 = np.log(p5).diff().fillna(0.0)
    q5 = pd.Series((b - s) * c, index=idx).resample("5min").sum() / 1e6
    n = 288
    Sx, Sy = q5.rolling(n).sum(), r5.rolling(n).sum()
    lam = ((q5 * r5).rolling(n).sum() - Sx * Sy / n) / ((q5 * q5).rolling(n).sum() - Sx * Sx / n)
    out["KY"] = lam.reindex(H.index + pd.Timedelta(minutes=55)).to_numpy() * 1e4
    # Roll（1分足・24時間）
    x = pd.Series(np.r_[0.0, np.diff(np.log(c))], index=idx)
    y = x.shift(1).fillna(0.0)
    n = 1440
    Sx, Sy = x.rolling(n).sum(), y.rolling(n).sum()
    cov = ((x * y).rolling(n).sum() - Sx * Sy / n) / (n - 1)
    roll = 2 * np.sqrt(np.clip(-cov.to_numpy(), 0, None)) * 1e4
    out["ROLL"] = roll[np.clip(hend, 0, len(roll) - 1)]
    out["COV"] = cov.to_numpy()[np.clip(hend, 0, len(roll) - 1)]
    return out.reindex(hidx)


def zc01_signals(cache):
    h = B1.hourly(cache)
    T = B1.targets(h)
    M = micro(cache, h.index)
    rk = lambda s: B1.rank1y(s)  # noqa: E731
    C, Hh, Lh = h["close"], h["high"], h["low"]
    rk24 = rk((Hh.rolling(24).max() - Lh.rolling(24).min()) / C)
    dv = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"].reindex(h.index)
    rdv = rk(dv - dv.shift(12))
    R = {k: rk(M[k]) for k in ("VPIN", "AM", "KY", "ROLL")}
    R["SIabs"] = rk(M["SI"].abs())
    R["dVPIN"] = rk(M["VPIN"] - M["VPIN"].shift(24))
    calm = rk24 <= 0.7
    sig = {"C01": ("VPINが高い（上から1割）", R["VPIN"] >= 0.9, ["VPIN"]),
           "C02": ("Amihudが高い（板が薄い、上から1割）", R["AM"] >= 0.9, ["AM"]),
           "C03": ("Kyleのλが高い（上から1割）", R["KY"] >= 0.9, ["KY"]),
           "C04": ("Rollが高い（上から1割）", R["ROLL"] >= 0.9, ["ROLL"]),
           "C05": ("24時間の成行の偏りが極端（上から1割）", R["SIabs"] >= 0.9, ["SIabs"]),
           "C06": ("VPINの24時間の上げ（上から1割）", R["dVPIN"] >= 0.9, ["dVPIN"]),
           "C07": ("VPINが高い（上から2%）", R["VPIN"] >= 0.98, ["VPIN"]),
           "C01q": ("VPINが高い・まだ動いていない時だけ", (R["VPIN"] >= 0.9) & calm, ["VPIN", "rk24"]),
           "C03q": ("Kyleのλが高い・まだ動いていない時だけ", (R["KY"] >= 0.9) & calm, ["KY", "rk24"]),
           "C06q": ("VPINの上げ・まだ動いていない時だけ", (R["dVPIN"] >= 0.9) & calm, ["dVPIN", "rk24"]),
           "M01": ("DVOLの12時間の上げ（上から1割）＋VPINが高い（上から2割）", (rdv >= 0.9) & (R["VPIN"] >= 0.8), ["rdv", "VPIN"]),
           "D02": ("くらべ用：DVOLの12時間の上げ（上から1割）だけ", rdv >= 0.9, ["rdv"]),
           "D01": ("くらべ用：DVOLの12時間の上げ（上から2%、今の通知）", rdv >= 0.98, ["rdv"]),
           "K01": ("くらべ用：もう動いている（24時間の値幅が上から1割）", rk24 >= 0.9, ["rk24"])}
    R["rk24"], R["rdv"] = rk24, rdv
    return h, T, M, R, sig


def zc01(cache, X, fx, CAND):
    h, T, M, R, sig = zc01_signals(cache)
    print("\n（ZC01：尺度どうしの相関（2021年〜の1時間ごとの順位）")
    w0 = h.index >= "2021-01-01"
    print(pd.DataFrame({k: R[k][w0] for k in ("VPIN", "AM", "KY", "ROLL", "SIabs", "rk24", "rdv")}).corr(method="spearman").round(2).to_string())
    ok = T["ok"].to_numpy()
    y2, y3 = (T["rel"] >= 2).to_numpy(), (T["rel"] >= 3).to_numpy()
    month = (h.index.year * 12 + h.index.month).to_numpy()
    dec = np.floor(R["rk24"].to_numpy() * 10).clip(0, 9)
    key_m = month.astype(float)
    key_mv = np.where(np.isnan(dec), np.nan, month * 10 + dec)
    rng = np.random.default_rng(11)
    okm = ok & np.asarray(h.index >= "2018-01-01")
    okv = okm & ~np.isnan(key_mv)
    pools_m = {k: np.flatnonzero((key_m == k) & okm) for k in np.unique(key_m[okm])}
    pools_v = {k: np.flatnonzero((key_mv == k) & okv) for k in np.unique(key_mv[okv])}
    print("\n合図の当たり（24時間以内にふだんの2倍以上）。ふだん：同じ月のランダム／同じ月・同じ値幅の順位のランダム（1,000回）")
    print("  ID    名前                                              期間          回数 当たり ふだん(月) 倍率 上位% ｜ ふだん(月・値幅) 倍率 上位% ｜特大の倍率")
    rows, today, alerts_ = [], pd.Timestamp.today().strftime("%Y-%m-%d"), {}
    for sid, (name, s, need) in sig.items():
        avail = np.ones(len(h), bool)
        for c_ in need:
            avail &= R[c_].notna().to_numpy()
        for p, (a, b_) in B1.PERIODS.items():
            w = ok & avail & np.asarray(h.index >= a) & np.asarray(h.index < b_)
            if w.sum() < 24 * 60:
                continue
            al = B1.fire(s.fillna(False).to_numpy() & w, w)
            r1 = cmp(al, y2, key_m, pools_m, rng)
            alv = al[~np.isnan(key_mv[al])]
            r2 = cmp(alv, y2, key_mv, pools_v, rng)
            r3 = cmp(alv, y3, key_mv, pools_v, rng)
            if r1 is None or r2 is None:
                continue
            n_, hit, rm, pm = r1
            _, _, rv, pv = r2
            big3 = r3[1] / r3[2] if r3 and r3[2] else np.nan
            print(f"  {sid:5s} {name:44s} {p:10s} {n_:5d} {hit * 100:5.1f}% {rm * 100:5.1f}% {hit / rm:4.2f} {pm * 100:5.1f} ｜ {rv * 100:5.1f}% {hit / rv:4.2f} {pv * 100:5.1f} ｜ {big3:4.2f}")
            months = w.sum() / (24 * 30.4)
            rows.append(dict(記録日=today, グループ=GROUP + "（ZC01 注文の流れ）", ID=sid, 名前=name, 期間=p, 合図の回数=n_, **{"1か月の合図": round(n_ / months, 2)},
                             **{"当たり（大）%": round(hit * 100, 1), "ふだん（同じ月）%": round(rm * 100, 1), "倍率（同じ月）": round(hit / rm, 2),
                                "上位%（同じ月）": round(pm * 100, 1), "ふだん（同じ月・同じ値幅の順位）%": round(rv * 100, 1),
                                "倍率（同じ月・同じ値幅の順位）": round(hit / rv, 2), "上位%（同じ月・同じ値幅の順位）": round(pv * 100, 1),
                                "特大の倍率（同じ月・同じ値幅の順位）": round(big3, 2) if np.isfinite(big3) else ""}))
            alerts_[(sid, p)] = al
    out_p = B1.OUT
    new = pd.DataFrame(rows)
    if os.path.exists(out_p):
        old = pd.read_csv(out_p)
        old = old[~(old["グループ"] == GROUP + "（ZC01 注文の流れ）")]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(out_p, index=False, encoding="utf-8")
    return dict(rows=rows, h=h, R=R, sig=sig, alerts=alerts_)


def cmp(al, y, keys, pools, rng, draws=1000):
    kk = keys[al]
    keep = np.array([k in pools for k in kk], dtype=bool)
    al, kk = al[keep], kk[keep]
    if len(al) < 5:
        return None
    sizes = np.array([len(pools[k]) for k in kk])
    r = rng.random((draws, len(al)))
    pick = np.empty((draws, len(al)), dtype=int)
    for j, k in enumerate(kk):
        pick[:, j] = pools[k][(r[:, j] * sizes[j]).astype(int)]
    hit = y[al].mean()
    rnd = y[pick].mean(axis=1)
    return len(al), hit, rnd.mean(), (rnd >= hit).mean()


# ---------------------------------------------------------------- 共通（合図で入る取引・期間の変更）
AUTO_HOW = "自動売買（合図の1時間足が終わってから5分後に成行で入る）"
OCO4 = {"上下にATR×0.5・損切りは反対側・利確ATR×2・12時間": (0.5, "opp", 2.0, 144),
        "上下にATR×0.5・損切りは反対側・利確なし・24時間": (0.5, "opp", 0.0, 288),
        "上下にATR×0.25・損切りATR×1・利確ATR×2・12時間": (0.25, 1.0, 2.0, 144),
        "上下にATR×1・損切りATR×1・利確ATR×2・24時間": (1.0, 1.0, 2.0, 288)}


@contextmanager
def period2(start, split):
    """前半・後半の区切りも変える（データが2023年・2024年からのもの）。複利の前半＝前半の中で終わる1年（なければ最初の1つ）、後半＝後半に始めた1年。"""
    keep = (XL.START, XL.SPLIT, XL.YRS, XL.STARTS, XL.H1S, XL.H2S)
    XL.START, XL.SPLIT = pd.Timestamp(start), pd.Timestamp(split)
    XL.YRS = (XL.END - XL.START).days / 365.25
    XL.STARTS = pd.date_range(XL.START, "2025-11-01", freq="MS")
    h1 = XL.STARTS[XL.STARTS <= XL.SPLIT - pd.DateOffset(months=12)]
    XL.H1S = h1 if len(h1) else XL.STARTS[:1]
    XL.H2S = XL.STARTS[XL.STARTS >= XL.SPLIT]
    try:
        yield
    finally:
        XL.START, XL.SPLIT, XL.YRS, XL.STARTS, XL.H1S, XL.H2S = keep


def fix_memo(pid, text):
    """X2.line のメモの「前半＝2021〜2023年・後半＝2024年〜」を、その計画の本当の区切りに直す。"""
    df = pd.read_csv(RG.PATH)
    hit = (df["グループ"] == GROUP) & (df["計画ID"] == pid)
    df.loc[hit, "メモ"] = df.loc[hit, "メモ"].astype(str).str.replace("前半＝2021〜2023年・後半＝2024年〜", text, regex=False)
    df.to_csv(RG.PATH, index=False)


def sig_trades(X, times, sides, hold, delay=5, sl=1.0, coins=None):
    """合図がわかった時刻 times（向き sides）から delay 分後の成行で入り、hold 本（5分足）持つ。損切りATR×sl・利確なし。
    持っている間に出た次の合図は使わない。"""
    t = pd.DatetimeIndex(times)
    s = np.asarray(sides, dtype=float)
    keep, last = [], None
    for i in np.argsort(t.values, kind="stable"):
        if last is None or t[i] - last >= pd.Timedelta(minutes=5 * hold):
            keep.append(i)
            last = t[i]
    t, s = t[keep], s[keep]
    b = bars_of(t, delay)
    return lambda: cat(*[oco(X, a, b, 0, sl, 0.0, hold, watch=1, sides=s) for a in (coins or XL.COINS)])


def rand_time_cmp(times, make, real, seed=3, n=200):
    """合図と同じ月のランダムな時刻に、同じ形で入った時の年平均%（n回）。make(bars) → 取引の表。"""
    rng = np.random.default_rng(seed)
    months = pd.DatetimeIndex(times).to_period("M")
    sims = []
    for _ in range(n):
        tt = [pd.Timestamp(m.start_time) + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * m.days_in_month))) for m in months]
        Ts = make(bars_of(tt))
        sims.append(XL.strength(Ts)["a"] if len(Ts) else 0.0)
    sims = np.array(sims)
    p = float((sims >= real).mean() * 100)
    print(f"  偶然との比べ：同じ月のランダムな時刻に同じ形で入った{n}回の年平均は {np.percentile(sims, 5):+.2f}〜{np.percentile(sims, 95):+.2f}%"
          f"（中央値{np.median(sims):+.2f}%）。合図の時は{real:+.2f}%。同じか上になった割合{p:.1f}%")
    return p


# ---------------------------------------------------------------- ZC01 の続き：M01 の合図で取引
def zc01_trade(cache, X, fx, CAND, z):
    h, R = z["h"], z["R"]
    name, s, need = z["sig"]["M01"]
    avail = np.ones(len(h), bool)
    for c_ in need:
        avail &= R[c_].notna().to_numpy()
    w = avail & np.asarray(h.index >= "2021-09-01") & np.asarray(h.index < "2026-11-24")
    al = B1.fire(s.fillna(False).to_numpy() & w, w)
    tk = h.index[al] + pd.Timedelta(hours=1)
    print(f"\n（ZC01の取引：M01（{name}）の合図 {len(al)}回（{tk[0]:%Y年%m月}〜）で、ETH・SOLの上下に逆指値。ZA01と同じ形）")
    b = bars_of(tk)
    v = {k: (both_coins(lambda a, p=p: oco(X, a, b, *p)), LINE_HOW) for k, p in OCO4.items()}
    with period("2021-09-01"):
        res, bk = X4.item("ZC01", "注文の流れ（VPIN）＋DVOLの上げの合図で上下に逆指値（ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
        p = OCO4[bk]
        real = XL.strength(res[bk]["T"])["a"]
        rp = rand_time_cmp(tk, lambda bb: cat(*[oco(X, a, bb, *p) for a in XL.COINS]), real)
    with_cand(CAND, res[bk]["T"], fx, "候補（FOMCの日は休む）に足すと")
    return dict(res=res, bk=bk, j=j, rand_time=rp, n=len(al))


# ---------------------------------------------------------------- ZD01 上げと下げの値動きの偏り
def zd01_feats(X, a):
    """8時20分区切りの日ごとに、5分足のリターンから：rv（全体）・rsp（上げの分）・rsn（下げの分）・sk（スキュー）・rsj（(上げ−下げ)÷全体）・
    sk5（5日分のスキュー）。その日の値（使う時は1日ずらす）。"""
    S, m = X[a]["S"], X[a]["sm"]
    r = np.r_[np.nan, np.diff(np.log(S["C"]))][:m * 288].reshape(m, 288)
    r = np.where(np.isfinite(r), r, 0.0)
    n = r.shape[1]
    rv = (r ** 2).sum(1)
    rsp = np.where(r > 0, r ** 2, 0.0).sum(1)
    rsn = np.where(r < 0, r ** 2, 0.0).sum(1)
    r3 = (r ** 3).sum(1)
    with np.errstate(all="ignore"):
        rv = np.where(rv > 0, rv, np.nan)
        sk = np.sqrt(n) * r3 / rv ** 1.5
        rsj = (rsp - rsn) / rv
        rv5 = pd.Series(rv).rolling(5).sum().to_numpy()
        sk5 = np.sqrt(5 * n) * pd.Series(r3).rolling(5).sum().to_numpy() / rv5 ** 1.5
    s = X[a]["s"]
    ret = s["dC"][:m] / s["dO"][:m] - 1
    return pd.DataFrame(dict(rv=rv, rsp=rsp, rsn=rsn, sk=sk, rsj=rsj, sk5=sk5, ret=ret))


def rk365(x):
    """前の日までの値の、過去365日の中での順位（その日の朝にわかる）。"""
    return pd.Series(x).shift(1).rolling(365, min_periods=180).rank(pct=True).to_numpy()


def zd01(cache, X, fx, CAND, parts, fomc):
    F = {a: zd01_feats(X, a) for a in XL.COINS}
    # (a) 値動きの大きさの予想：次の日の rv を、前の日の上げの分・下げの分・5日の平均で（対数で当てはめ）
    print("\n（ZD01(a)：次の日の値動きの大きさ（対数）を、前の日の上げの分・下げの分・前の5日の平均で当てはめた係数（Patton・Sheppard の形））")
    c0 = Y3.cycle_of(pd.DatetimeIndex([XL.START, XL.SPLIT, XL.END]))
    for a in XL.COINS:
        f = F[a]
        y = np.log(f.rv)
        xp, xn = np.log(f.rsp.shift(1)), np.log(f.rsn.shift(1))
        x5 = np.log(f.rv.shift(1).rolling(5).mean())
        cells = []
        for lab, (i0, i1) in (("前半", (c0[0], c0[1])), ("後半", (c0[1], c0[2]))):
            k = np.arange(len(f))
            ok = (k >= i0) & (k < i1) & np.isfinite(y) & np.isfinite(xp) & np.isfinite(xn) & np.isfinite(x5)
            A_ = np.c_[np.ones(ok.sum()), xp[ok], xn[ok], x5[ok]]
            b_, *_ = np.linalg.lstsq(A_, y[ok], rcond=None)
            cells.append(f"{lab}：上げの分{b_[1]:+.3f}・下げの分{b_[2]:+.3f}・5日{b_[3]:+.3f}（{ok.sum()}日）")
        print(f"  {a}：" + " ｜ ".join(cells))
    fe = F["ETH"]
    rj, rs = rk365(fe.rsj), rk365(fe.sk)
    base = cand_filter(parts, lambda T, c: ~np.isin(c, fomc))
    R, cd = X4.rr(base), X4.cday(base)
    cdi = np.clip(cd, 0, len(rj) - 1)
    for lab, m in (("前の日が下げ主導（RSJが下から2割）", rj[cdi] <= 0.2), ("前の日が上げ主導（RSJが上から2割）", rj[cdi] >= 0.8),
                   ("前の日のスキューが極端（上下1割）", (rs[cdi] <= 0.1) | (rs[cdi] >= 0.9))):
        print(f"  {lab}の日の候補の取引：{m.sum()}回・1回の平均{R[m].mean():+.3f}R・勝率{(R[m] > 0).mean() * 100:.0f}%（ほかは{R[~m].mean():+.3f}R）")

    def wt(cond, mult):
        T = base.copy()
        c = np.clip(X4.cday(T), 0, len(rj) - 1)
        m = cond[c]
        T.loc[m, "w"] = T.loc[m, "w"] * mult
        return T[T.w > 0].reset_index(drop=True)
    dn, up = np.nan_to_num(rj, nan=0.5) <= 0.2, np.nan_to_num(rj, nan=0.5) >= 0.8
    ext = (np.nan_to_num(rs, nan=0.5) <= 0.1) | (np.nan_to_num(rs, nan=0.5) >= 0.9)
    va = {"候補（FOMCの日は休む）そのまま": ((lambda: base), MAN),
          "前の日が下げ主導（RSJが下から2割）の日は量1.5倍": ((lambda: wt(dn, 1.5)), MAN),
          "前の日が下げ主導の日は休む": ((lambda: wt(dn, 0.0)), MAN),
          "前の日が上げ主導（RSJが上から2割）の日は休む": ((lambda: wt(up, 0.0)), MAN),
          "前の日のスキューが極端（上下1割）の日は休む": ((lambda: wt(ext, 0.0)), MAN)}
    resa, bka = X4.item("ZD01", "上げと下げの偏り（前の日）で、候補の量・休みを変える", va, fx, (0.05,))
    # (b) 向き：前の日（5日）のスキューが低ければ買い、高ければ売り（株の研究と同じ向き）。8時20分に成行、日本時間5時に決済
    def dirv(key, lo=0.2, hi=0.8, flip=1, mid=None):
        def fn(a):
            rk_ = rk365(F[a][key])
            d = np.arange(len(rk_))
            side = np.where(rk_ <= lo, 1, np.where(rk_ >= hi, -1, 0)) * flip
            m = side != 0
            if mid is not None:
                rm = rk365(F[a][mid])
                m &= (rm > 0.2) & (rm < 0.8)
            return oco(X, a, XL.SH + d[m] * 288, 0, 1.0, 2.0, XL.XS, watch=1, sides=side[m])
        return both_coins(fn)
    how = "朝8時20分に成行（損切りATR×1・利確ATR×2）、日本時間5時に決済"
    vb = {"前の日のスキュー：下から2割→買い・上から2割→売り": (dirv("sk"), how),
          "5日分のスキュー：下から2割→買い・上から2割→売り": (dirv("sk5"), how),
          "前の日のRSJ（上げ−下げ）：下から2割→買い・上から2割→売り": (dirv("rsj"), how),
          "前の日のスキューの向きに（上から2割→買い・下から2割→売り）": (dirv("sk", flip=-1), how)}
    resb, bkb = X4.item("ZD01", "上げと下げの偏り（スキュー）で朝の向きを決める（ETH・SOL）", vb, fx, (0.03, 0.05, 0.08))
    jb = judge(resb[bkb]["T"], fx, f"前半の安定度で選んだ「{bkb}」")
    if jb["stage"] != "1次不合格":
        with_cand(CAND, resb[bkb]["T"], fx, "候補（FOMCの日は休む）に足すと")
    # くらべ用：スキューは前の日の上げ・下げとよく似るので、前の日の値動き（始値→終値）の向きに入る形と比べる
    vr = {"くらべ用：前の日の値動き（始値→終値）の向きに（上から2割→買い・下から2割→売り）": (dirv("ret", flip=-1), how),
          "スキューの向きに入る形のうち、前の日の値動きが中くらい（2〜8割）の日だけ": (dirv("sk", flip=-1, mid="ret"), how)}
    resr, _ = X4.item("ZD01", "くらべ用：前の日の値動きの向きと、値動きが中くらいの日のスキュー（ETH・SOL）", vr, fx, (0.03, 0.05, 0.08))
    for a in XL.COINS:
        k1, k2 = rk365(F[a]["sk"]), rk365(F[a]["ret"])
        s1 = np.where(k1 >= 0.8, 1, np.where(k1 <= 0.2, -1, 0))
        s2 = np.where(k2 >= 0.8, 1, np.where(k2 <= 0.2, -1, 0))
        on = s1 != 0
        print(f"  {a}：スキューで向きが出た日のうち、前の日の値動きでも同じ向きが出た割合{(s2[on] == s1[on]).mean() * 100:.0f}%・"
              f"逆の向き{(s2[on] == -s1[on]).mean() * 100:.0f}%・順位の相関{pd.Series(k1).corr(pd.Series(k2), method='spearman'):+.2f}")
    k0 = list(resr)[0]
    print(f"  スキューの形と前の日の値動きの形の、日ごとの損益の相関{XL.daily_pnl(resb[bkb]['T']).corr(XL.daily_pnl(resr[k0]['T'])):+.2f}")
    return dict(resa=resa, bka=bka, resb=resb, bkb=bkb, jb=jb, resr=resr)


# ---------------------------------------------------------------- ZE01 米国株先物・ドル円・コインベースの上乗せの1時間の動き
def yahoo_z(cache, name, win=480):
    d = pd.read_csv(os.path.join(cache, f"{name}_1h_yahoo.csv"), parse_dates=["t"], index_col="t")
    d = d[(d.index.minute == 0) & (d.index.second == 0)]
    d = d[~d.index.duplicated(keep="last")].sort_index()
    gap = d.index.to_series().diff() == pd.Timedelta(hours=1)
    r = np.log(d["close"]).diff().where(gap)
    z = r / r.rolling(win, min_periods=win // 2).std().shift(1)
    return pd.DataFrame(dict(r=r, z=z))


def cb_z(cache, X, a, win=720):
    cb = pd.read_csv(os.path.join(cache, f"{a}_coinbase_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    cb = cb[~cb.index.duplicated(keep="last")].sort_index()
    bn = B1.hourly(cache)["close"] if a == "BTC" else hourly_of(X, a)["close"]
    j = pd.concat([cb.rename("cb"), bn.rename("bn")], axis=1).dropna()
    p = j.cb / j.bn - 1
    gap = j.index.to_series().diff() == pd.Timedelta(hours=1)
    dp = p.diff().where(gap)
    z = dp / dp.rolling(win, min_periods=win // 2).std().shift(1)
    return pd.DataFrame(dict(p=p, dp=dp, z=z))


def z_sig(Z, k, us_only=False, t0=None):
    z = Z["z"]
    m = np.array((z.abs() >= k).to_numpy(), dtype=bool)
    if us_only:
        et = Z.index.tz_localize("UTC").tz_convert("America/New_York")
        m &= np.asarray((et.hour >= 9) & (et.hour <= 15) & (et.dayofweek < 5))
    if t0 is not None:
        m &= np.asarray(Z.index >= t0)
    return Z.index[m] + pd.Timedelta(hours=1), np.sign(z.to_numpy()[m])


def ze01(cache, X, fx, CAND):
    out = {}
    NQ, ES, JY = yahoo_z(cache, "NQ"), yahoo_z(cache, "ES"), yahoo_z(cache, "USDJPY")
    st, sp = "2024-08-01", "2025-08-01"
    print(f"\n（ZE01：Yahooの1時間足（NQ {NQ.index[0]:%Y-%m}〜・ES {ES.index[0]:%Y-%m}〜・ドル円 {JY.index[0]:%Y-%m}〜）。"
          f"σは過去20日（480本）の1時間の動きの標準偏差。前半＝{st[:7]}〜{sp[:7]}・後半＝{sp[:7]}〜）")
    for lab, Z in (("NQ", NQ), ("ES", ES), ("ドル円", JY)):
        for k in (2.5, 3.0):
            t, s = z_sig(Z, k, t0=st)
            print(f"  {lab}が{k}σ以上：{len(t)}回（上げ{(s > 0).sum()}・下げ{(s < 0).sum()}）")
    # 同じ時刻のETHの1時間の動きとの相関（同時）と、次の1時間との相関（先行）
    eh = hourly_of(X, "ETH")
    er = np.log(eh["close"]).diff()
    for lab, Z in (("NQ", NQ), ("ES", ES), ("ドル円", JY)):
        j = pd.concat([Z["r"], er.rename("e"), er.shift(-1).rename("e1"), er.shift(-2).rename("e2")], axis=1).dropna()
        j = j[j.index >= st]
        big = j[np.abs(Z["z"].reindex(j.index)) >= 2.5]
        print(f"  {lab}の1時間の動きとETHの相関：同じ1時間{j.r.corr(j.e):+.2f}・次の1時間{j.r.corr(j.e1):+.3f}・2時間後{j.r.corr(j.e2):+.3f}"
              f" ｜2.5σ以上の時だけ（{len(big)}回）：同じ1時間{big.r.corr(big.e):+.2f}・次の1時間{big.r.corr(big.e1):+.3f}")

    def v_(Z, k, hold, us=False):
        t, s = z_sig(Z, k, us, t0=st)
        return sig_trades(X, t, s, hold)
    v = {"NQが3σ以上→同じ向きに1時間": (v_(NQ, 3.0, 12), AUTO_HOW),
         "NQが2.5σ以上→同じ向きに3時間": (v_(NQ, 2.5, 36), AUTO_HOW),
         "ESが3σ以上→同じ向きに1時間": (v_(ES, 3.0, 12), AUTO_HOW),
         "ドル円が3σ以上→同じ向き（円安→買い）に1時間": (v_(JY, 3.0, 12), AUTO_HOW),
         "NQが2.5σ以上・米国株の取引時間だけ→同じ向きに1時間": (v_(NQ, 2.5, 12, True), AUTO_HOW)}
    with period2(st, sp):
        res, bk = X4.item("ZE01", f"米国株先物・ドル円の1時間の大きな動きの向きに、ETH・SOLで入る（前半＝{st[:7]}〜・後半＝{sp[:7]}〜）", v, fx, (0.03, 0.05, 0.08))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    out.update(res=res, bk=bk, j=j)
    # コインベースの上乗せ（2021年〜、ふだんの期間）
    CB, CE = cb_z(cache, X, "BTC"), cb_z(cache, X, "ETH")
    for lab, Z in (("BTC", CB), ("ETH", CE)):
        t, s = z_sig(Z, 3.0, t0="2021-01-01")
        print(f"  コインベースの上乗せ（{lab}）の1時間の変化が3σ以上：{len(t)}回（上げ{(s > 0).sum()}・下げ{(s < 0).sum()}）。"
              f"上乗せの中央値{Z.p.median() * 100:+.3f}%")

    def vc(Z, k, hold):
        t, s = z_sig(Z, k, t0="2021-01-01")
        return sig_trades(X, t, s, hold)
    vc_ = {"BTCの上乗せが1時間で3σ以上動いた→同じ向きに1時間": (vc(CB, 3.0, 12), AUTO_HOW),
           "BTCの上乗せが3σ以上→同じ向きに3時間": (vc(CB, 3.0, 36), AUTO_HOW),
           "ETHの上乗せが3σ以上→同じ向きに1時間": (vc(CE, 3.0, 12), AUTO_HOW),
           "BTCの上乗せが2σ以上→同じ向きに1時間": (vc(CB, 2.0, 12), AUTO_HOW)}
    res2, bk2 = X4.item("ZE01", "コインベースの上乗せの1時間の急な変化の向きに、ETH・SOLで入る（2021年〜）", vc_, fx, (0.03, 0.05, 0.08))
    j2 = judge(res2[bk2]["T"], fx, f"前半の安定度で選んだ「{bk2}」")
    out.update(res2=res2, bk2=bk2, j2=j2)
    return out


# ---------------------------------------------------------------- ZC02 板の厚みの偏り
def zc02(cache, X, fx):
    B = pd.read_csv(os.path.join(cache, "ETH_bookdepth_1h.csv"), parse_dates=["t"], index_col="t")
    B = B[~B.index.duplicated(keep="last")].sort_index()
    B = B.reindex(pd.date_range(B.index[0], B.index[-1], freq="1h"))
    st, sp = "2023-02-01", "2025-01-01"
    rk = {c: B[c].rolling(720, min_periods=360).rank(pct=True) for c in ("imb1", "imb2", "imb5")}
    eh = hourly_of(X, "ETH")
    fr = {h_: np.log(eh["close"].shift(-h_) / eh["close"]) for h_ in (4, 12)}
    print(f"\n（ZC02：ETH先物の板（±1・2・5%以内の買い板と売り板の差÷合計、1時間の平均）。{B.index[0]:%Y-%m}〜{B.index[-1]:%Y-%m}・"
          f"抜けた時間{B['imb1'].isna().mean() * 100:.1f}%。順位は過去30日の中。前半＝{st[:7]}〜{sp[:7]}・後半＝{sp[:7]}〜）")
    for c in ("imb1", "imb2", "imb5"):
        cells = []
        for h_ in (4, 12):
            j = pd.concat([B[c], fr[h_].rename("f")], axis=1).dropna()
            j = j[j.index >= st]
            hi, lo = rk[c].reindex(j.index) >= 0.95, rk[c].reindex(j.index) <= 0.05
            cells.append(f"{h_}時間後：相関{j[c].corr(j.f, method='spearman'):+.3f}・上から5%の後{j.f[hi].mean() * 100:+.2f}%・下から5%の後{j.f[lo].mean() * 100:+.2f}%")
        print(f"  {c}：中央値{B[c].median():+.3f} ｜ " + " ｜ ".join(cells))

    def v_(c, q, follow, hold_h):
        r = rk[c]
        side = np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0)) * (1 if follow else -1)
        m = (side != 0) & np.asarray(B.index >= st)
        return sig_trades(X, B.index[m] + pd.Timedelta(hours=1), side[m], hold_h * 12, coins=("ETH",))
    v = {"1%以内の板の偏りが上下5%→厚い方へ4時間": (v_("imb1", 0.05, True, 4), AUTO_HOW),
         "1%以内→厚い方へ12時間": (v_("imb1", 0.05, True, 12), AUTO_HOW),
         "5%以内→厚い方へ12時間": (v_("imb5", 0.05, True, 12), AUTO_HOW),
         "2%以内→厚い方へ4時間": (v_("imb2", 0.05, True, 4), AUTO_HOW),
         "1%以内→逆（薄い方へ）4時間": (v_("imb1", 0.05, False, 4), AUTO_HOW),
         "5%以内→逆（薄い方へ）12時間": (v_("imb5", 0.05, False, 12), AUTO_HOW)}
    with period2(st, sp):
        res, bk = X4.item("ZC02", f"ETH先物の板の厚みの偏りで入る（ETHだけ・前半＝{st[:7]}〜・後半＝{sp[:7]}〜）", v, fx, (0.03, 0.05, 0.08))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- ZB03 市場の広がり
def breadth(cache):
    D = pd.read_csv(os.path.join(cache, "breadth_daily.csv"), parse_dates=["t"], index_col="t")
    ma = D.rolling(20, min_periods=20).mean()
    valid = D.notna() & ma.notna()
    n = valid.sum(1)
    share = (((D > ma) & valid).sum(1) / n.where(n > 0)).where(n >= 10)
    return share, n


def zb03(cache, X, days, fx, parts, fomc):
    share, n = breadth(cache)
    sh = share.reindex(days - pd.Timedelta(days=1)).to_numpy()   # UTCの日 d の朝（0時）にわかる、前の日の終値での割合
    bd = np.where(sh >= 0.6, 1, np.where(sh <= 0.4, -1, 0))
    bd50 = np.where(np.isfinite(sh), np.where(sh >= 0.5, 1, -1), 0)
    x = X["ETH"]
    sd = x["sdir"]
    k = (days >= XL.START) & (days <= XL.END)
    print(f"\n（ZB03：30銘柄のうち、自分の20日平均より上にある割合（数えられる銘柄{int(n[n.index >= '2021-01-01'].min())}〜{int(n.max())}）。"
          f"2021年〜：60%以上{(bd[k] > 0).mean() * 100:.0f}%の日・40%以下{(bd[k] < 0).mean() * 100:.0f}%の日・間{(bd[k] == 0).mean() * 100:.0f}%）")
    both = k & (bd != 0) & (sd != 0)
    print(f"  BTCの5日平均の向きと同じになった割合：60/40で向きが出た日の{(bd[both] == sd[both]).mean() * 100:.0f}%・"
          f"50%で分けた時{(bd50[k & (sd != 0)] == sd[k & (sd != 0)]).mean() * 100:.0f}%")

    def pm_with(dr):
        keep = x["sdir"]
        x["sdir"] = dr
        try:
            return X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
        finally:
            x["sdir"] = keep

    def cand(pm_):
        return cand_filter({"朝": parts["朝"], "昼": pm_, "夜": parts["夜"]}, lambda T, c: ~np.isin(c, fomc))
    base = cand(parts["昼"])

    def side_ok(T):
        di = ((T.te.dt.normalize() - pd.Timedelta(days=1) - D0) // DAY).to_numpy() + 1   # 前の日の終値の割合を使う日の番号（UTCの日）
        di = np.clip(di, 0, len(bd) - 1)
        b_ = bd[di]
        return (b_ == 0) | (b_ == T.side.to_numpy())
    v = {"候補（FOMCの日は休む）そのまま（昼の向きはBTCの5日平均）": ((lambda: base), MAN),
         "昼の向きを広がりで（60%以上→買い・40%以下→売り・間は見送り）": ((lambda: cand(pm_with(bd.astype(float)))), MAN),
         "昼の向きを広がりで（間はBTCの5日平均）": ((lambda: cand(pm_with(np.where(bd != 0, bd, sd).astype(float)))), MAN),
         "昼の向きを広がりで（50%で分ける）": ((lambda: cand(pm_with(bd50.astype(float)))), MAN),
         "昼はBTCの向きと広がりが同じ時だけ": ((lambda: cand(pm_with(np.where(bd == sd, sd, 0).astype(float)))), MAN),
         "候補全体を、広がりの向きの取引だけに（60/40、間は両方）": ((lambda: base[side_ok(base)].reset_index(drop=True)), MAN)}
    res, bk = X4.item("ZB03", "上げている銘柄の割合（30銘柄）で、候補の向きを決める", v, fx, (0.05,))
    return dict(res=res, bk=bk)


# ---------------------------------------------------------------- 本体
def drop_ids(ids):
    Y1.GROUP = GROUP
    return Y1.drop_ids(ids)


def main(cache, which):
    setgroup()
    print(f"（「{GROUP}」の {'・'.join(which)} の古い行を {drop_ids(which)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    setgroup()
    am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    ni = X5.night("ETH", X, days)
    parts = {"朝": am, "昼": pm, "夜": ni}
    d, r, dd = Y3.event_bars(Y3.FOMC, 14, 0, days)
    fomc = np.array(sorted(set(Y3.cycle_of(D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")))))
    CAND = cand_filter(parts, lambda T, c: ~np.isin(c, fomc))
    st = XL.strength(CAND)
    print(f"確かめ：候補（朝＋昼＋夜・FOMCの日は休む）年{st['a']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）")
    out = {}
    if "ZA01" in which:
        out["ZA01"] = za01(cache, X, fx, CAND)
    if "ZA02" in which:
        out["ZA02"] = za02(cache, X, fx, parts, fomc)
    if "ZA03" in which:
        out["ZA03"] = za03(cache, X, days, fx, parts, fomc)
    if "ZC01" in which:
        out["ZC01"] = zc01(cache, X, fx, CAND)
        out["ZC01t"] = zc01_trade(cache, X, fx, CAND, out["ZC01"])
    if "ZD01" in which:
        out["ZD01"] = zd01(cache, X, fx, CAND, parts, fomc)
    if "ZE01" in which:
        out["ZE01"] = ze01(cache, X, fx, CAND)
        fix_memo("ZE01", "前半＝2024年8月〜2025年7月・後半＝2025年8月〜（米国株先物・ドル円）。コインベースの上乗せは前半＝2021〜2023年・後半＝2024年〜")
    if "ZC02" in which:
        out["ZC02"] = zc02(cache, X, fx)
        fix_memo("ZC02", "前半＝2023年2月〜2024年・後半＝2025年〜")
    if "ZB03" in which:
        out["ZB03"] = zb03(cache, X, days, fx, parts, fomc)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["ZA01", "ZA02", "ZA03"])
