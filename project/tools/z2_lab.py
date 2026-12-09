#!/usr/bin/env python3
"""短期トレードの検証 第2回（project/research/short_term2.md の13件）。

  WA01 ETFの基準の時刻（米国東部16時・ロンドン16時）：基準の1時間（15〜16時）の動きのあとの戻り
  WA02 米国の発表（8時30分）の前に上下の逆指値（雇用統計・CPI・PPI・PCE・GDP・小売売上高）
  WA03 時間帯の引き継ぎ（欧州→米国、米国→次のアジア）
  WB01 バリューエリアの80%ルール（前の日の出来高の分布）
  WB02 前の日のPOC（出来高が一番多い値段）への戻り
  WB03 前の日の高値・安値を一度抜けて戻った時の逆（だまし）
  WC01 1回の約定の大きさ（大口の動き）
  WC02 成行の偏り（CVD）と値段のずれ
  WC03 上位トレーダーと全体のロング比率のずれ
  WC03b 全体の口座のロング比率の逆張り（WC03 を分けて見つけた形。結果を見たあとで足した）
  WC04 入る前1時間の建玉の増減で、候補の朝・昼の取引を選ぶ
  WD01 値段とDVOLの向きの組み合わせ
  WD02 朝の勢いの多数決（スキュー・値動き・上げと下げの出来高）
  WE01 30銘柄の短期の逆張り・勢い（1日）
物差しは ETH・SOL の複利チャレンジと同じ（xs1_lab.py）：1R＝ATR1本分、ETH往復0.05%・SOL往復0.10%、買いのスワップ。
1次・2次・3次の基準も同じ（y1_lab.judge）。結果は results.csv（グループ「短期第2回」）。
使い方: python3 -I project/tools/z2_lab.py <キャッシュ> [WA01 WA02 ... WE01]
        python3 -I project/tools/z2_lab.py <キャッシュ> EXTRA   （通った形の年ごと・中身の確かめ。results.csv には書かない）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import binance_futures_data as BF  # noqa: E402
import bm1_lab as B1  # noqa: E402
import registry as RG  # noqa: E402
import y1_lab as Y1  # noqa: E402
import y3_lab as Y3  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, D0, DAY, B5, judge, with_cand, period  # noqa: E402
from y2_lab import cand_filter  # noqa: E402
from z1_lab import table, exit_scan, oco, both_coins, sig_trades, rk365, zd01_feats, us_events  # noqa: E402

GROUP = "短期第2回"
MAN = X5.MANUAL
AUTO = "自動売買（合図の足が終わってから5分後に成行で入る）"
FIXED = "決まった時刻に成行（その時刻に手で入るか、自動売買）"
MORN = "朝8時20分に成行（損切りATR×1・利確ATR×2）、日本時間5時に決済"
SH, XS = XL.SH, XL.XS
NY, LON, TKY = "America/New_York", "Europe/London", "Asia/Tokyo"
ALL_IDS = ["WA01", "WA02", "WA03", "WB01", "WB02", "WB03", "WC01", "WC02", "WC03", "WC03b", "WC04", "WD01", "WD02", "WE01"]


def setgroup():
    Y1.GROUP = GROUP
    X2.GROUP = GROUP
    X2.BAR = "5分足"


def drop_ids(ids):
    Y1.GROUP = GROUP
    return Y1.drop_ids(ids)


def fix_memo(pid, text):
    df = pd.read_csv(RG.PATH)
    hit = (df["グループ"] == GROUP) & (df["計画ID"] == pid)
    df.loc[hit, "メモ"] = df.loc[hit, "メモ"].astype(str).str.replace("前半＝2021〜2023年・後半＝2024年〜", text, regex=False)
    df.to_csv(RG.PATH, index=False)


def verdict(res, bk, fx, CAND, add=True):
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    if add and j["stage"] != "1次不合格":
        with_cand(CAND, res[bk]["T"], fx, "候補（FOMCの日は休む）に足すと")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- 共通
def vol5(cache, a):
    """5分足の出来高・成行の買い・取引回数（X[a]['F'] と同じ並び）。"""
    g5 = pd.date_range(D0, XL.END + pd.Timedelta(days=2), freq="5min", inclusive="left")
    df = XL.read(cache, XL.F5[a]).reindex(g5)
    return {k: np.nan_to_num(df[c].to_numpy(float)) for k, c in (("V", "volume"), ("B", "taker_buy"), ("N", "trades"))}


def local_bars(dates, hh, mm, tz):
    """各日（その土地の日付）の hh:mm（その土地の時刻）に始まる5分足の番号（X[a]['F'] の並び）。夏時間も合わせる。"""
    loc = pd.DatetimeIndex(pd.to_datetime([f"{d:%Y-%m-%d} {hh:02d}:{mm:02d}" for d in dates]))
    utc = loc.tz_localize(tz, nonexistent="shift_forward", ambiguous=True).tz_convert("UTC").tz_localize(None)
    return np.asarray((utc - D0) // B5, dtype=np.int64)


def atr_at(x, b):
    return x["atr"][np.minimum(np.asarray(b) // 288, len(x["atr"]) - 1)]


def trade_px(X, a, rows):
    """(入る足 j, 向き, 入る値段（Noneなら始値）, 損切りの値段, 利確の値段（nanなら置かない）, 決済の足の手前 last) から取引の表。"""
    x = X[a]
    O, H, L, C = (x["F"][c] for c in "OHLC")
    N = len(O)
    out = []
    for j, side, e, sl, tp, last in rows:
        j, last, side = int(j), int(last), int(side)
        if j < 0 or last > N - 1 or last <= j or side == 0:
            continue
        e = O[j] if e is None else e
        if not (np.isfinite(e) and np.isfinite(sl)) or side * (e - sl) <= 0:
            continue
        if np.isfinite(tp) and side * (tp - e) <= 0:
            continue
        xp, xb = exit_scan(O, H, L, C, side, e, j, sl, tp, last)
        out.append((side, e, xp, j, xb))
    return table(a, X, out)


def morning(X, a, side, tp=2.0):
    """8時20分区切りの日 d ごとの向き side[d] で、朝8時20分に成行・損切りATR×1・利確ATR×tp・日本時間5時に決済。"""
    side = np.nan_to_num(np.asarray(side, float))
    d = np.arange(len(side))
    m = side != 0
    return oco(X, a, SH + d[m] * 288, 0, 1.0, tp, XS, watch=1, sides=side[m])


def rank_now(x, n=365, mp=180):
    """その日の値（その日の朝にわかる）の、過去 n 日の中での順位。"""
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=mp).rank(pct=True).to_numpy()


def hourly_flow(X, a, v):
    F = X[a]["F"]
    n = len(v["V"]) // 12
    r = {k: v[k][:n * 12].reshape(n, 12).sum(1) for k in ("V", "B", "N")}
    idx = D0 + pd.to_timedelta(np.arange(n), unit="h")
    return pd.DataFrame(dict(V=r["V"], B=r["B"], N=r["N"], O=F["O"][:n * 12].reshape(n, 12)[:, 0], C=F["C"][:n * 12].reshape(n, 12)[:, -1]), index=idx)


def per_coin(fn, coins=None):
    return lambda: cat(*[fn(a) for a in (coins or XL.COINS)])


# ---------------------------------------------------------------- WA01 ETFの基準の時刻
def wa01(cache, X, fx, CAND):
    days = pd.date_range("2021-01-01", "2026-11-23", freq="D")
    wd = days[days.dayofweek < 5]

    def fix(a, tz, hold, follow=False, m0=0.0, src=None):
        src = src or a
        b15, b16 = local_bars(wd, 15, 0, tz), local_bars(wd, 16, 0, tz)
        y, xs_ = X[src]["F"], X[src]
        M = (y["O"][b16] - y["O"][b15]) / atr_at(xs_, b16)
        side = np.sign(M) * (1 if follow else -1)
        m = np.isfinite(M) & (np.abs(M) >= m0) & (side != 0)
        return oco(X, a, b16[m], 0, 1.0, 0.0, hold, watch=1, sides=side[m])
    print("\n（WA01：米国の現物ETFの値段の基準は、米国東部15〜16時の取引で決まる（CF Benchmarks の BRRNY）。CMEの先物の基準はロンドン15〜16時（BRR）。"
          "平日だけ。前半＝2021〜2023年（ETFの前）・後半＝2024年〜（ETFの後））")
    v = {"米国東部16時：15〜16時の動きの逆に2時間": (both_coins(lambda a: fix(a, NY, 24)), FIXED),
         "米国東部16時：逆に4時間": (both_coins(lambda a: fix(a, NY, 48)), FIXED),
         "米国東部16時：15〜16時の動きの向きに2時間": (both_coins(lambda a: fix(a, NY, 24, follow=True)), FIXED),
         "米国東部16時：15〜16時にATR×0.3以上動いた日だけ、逆に2時間": (both_coins(lambda a: fix(a, NY, 24, m0=0.3)), FIXED),
         "米国東部16時：BTCの15〜16時の動きの逆に2時間": (both_coins(lambda a: fix(a, NY, 24, src="BTC")), FIXED),
         "ロンドン16時（CMEの基準）：15〜16時の動きの逆に2時間": (both_coins(lambda a: fix(a, LON, 24)), FIXED)}
    res, bk = X4.item("WA01", "ETFの基準の時刻（16時）の前後：基準の1時間の動きのあとの戻り（ETH・SOL、損切りATR×1）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


# ---------------------------------------------------------------- WA02 米国の発表の前に上下の逆指値
def wa02(cache, X, fx, CAND):
    EV = us_events(cache)
    all_d = pd.DatetimeIndex(sorted(set().union(*[set(pd.to_datetime(v)) for v in EV.values()])))
    cn_d = pd.DatetimeIndex(sorted(set(pd.to_datetime(EV["雇用統計"])) | set(pd.to_datetime(EV["CPI"]))))
    b_all, b_cn = local_bars(all_d, 8, 30, NY), local_bars(cn_d, 8, 30, NY)
    print(f"\n（WA02：発表の日 {len(all_d)}日（雇用統計とCPIは{len(cn_d)}日）。8時30分（日本時間22時30分、夏は21時30分）の足の始値の上下に、前もって逆指値を置く。"
          "逆指値は1時間だけ待つ）")

    def first15(a, b, hold):
        F = X[a]["F"]
        s = np.sign(F["C"][b + 2] - F["O"][b])
        return oco(X, a, b + 3, 0, 1.0, 0.0, hold, watch=1, sides=s)
    how = "発表の前に上下の逆指値を手で置く（片方が約定したらもう片方を消す）"
    v = {"6つの発表：上下ATR×0.25・損切りは反対側・利確なし・4時間": (both_coins(lambda a: oco(X, a, b_all, 0.25, "opp", 0.0, 48, watch=12)), how),
         "6つの発表：上下ATR×0.5・損切りは反対側・利確ATR×2・2時間": (both_coins(lambda a: oco(X, a, b_all, 0.5, "opp", 2.0, 24, watch=12)), how),
         "雇用統計とCPIだけ：上下ATR×0.25・損切りは反対側・利確なし・4時間": (both_coins(lambda a: oco(X, a, b_cn, 0.25, "opp", 0.0, 48, watch=12)), how),
         "6つの発表：最初の15分の向きに成行・損切りATR×1・4時間": (both_coins(lambda a: first15(a, b_all, 48)), FIXED)}
    res, bk = X4.item("WA02", "米国の大きな発表（8時30分）の前に上下の逆指値（ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


# ---------------------------------------------------------------- WA03 時間帯の引き継ぎ
def wa03(cache, X, fx, CAND):
    days = pd.date_range("2021-01-01", "2026-11-22", freq="D")
    wd = days[days.dayofweek < 5]
    lo, ny, nc = local_bars(wd, 8, 0, LON), local_bars(wd, 9, 30, NY), local_bars(wd, 16, 0, NY)
    nx = wd + pd.Timedelta(days=1)
    as0, lo2 = local_bars(nx, 9, 0, TKY), local_bars(nx, 8, 0, LON)

    def sess(a, kind, follow=True, m0=0.25):
        x = X[a]
        O = x["F"]["O"]
        s0, s1, e0, e1 = (lo, ny, ny, nc) if kind == "eu" else (ny, nc, as0, lo2)
        A = atr_at(x, e0)
        mv = (O[s1] - O[s0]) / A
        rows = []
        for i in np.flatnonzero(np.isfinite(mv) & (np.abs(mv) >= m0)):
            side = int(np.sign(mv[i])) * (1 if follow else -1)
            e = O[e0[i]]
            rows.append((e0[i], side, e, e - side * A[i], np.nan, e1[i]))
        return trade_px(X, a, rows)
    print("\n（WA03：欧州の時間＝ロンドン8時〜米国東部9時30分、米国の時間＝米国東部9時30分〜16時、次のアジアの時間＝日本時間9時〜ロンドン8時。"
          "前の時間帯にATR×0.25以上動いた平日だけ。損切りATR×1・時間帯の終わりに決済。TB01（アジア→その後）は試し済み）")
    v = {"欧州の時間の向きに、米国の時間を持つ": (both_coins(lambda a: sess(a, "eu")), FIXED),
         "欧州の時間の逆に、米国の時間を持つ": (both_coins(lambda a: sess(a, "eu", follow=False)), FIXED),
         "米国の時間の向きに、次のアジアの時間を持つ": (both_coins(lambda a: sess(a, "us")), FIXED),
         "米国の時間の逆に、次のアジアの時間を持つ": (both_coins(lambda a: sess(a, "us", follow=False)), FIXED)}
    res, bk = X4.item("WA03", "時間帯の引き継ぎ（前の時間帯の向き→次の時間帯、ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


# ---------------------------------------------------------------- WB 前の日の出来高の分布
def profiles(X, a, V, nb=50, va=0.7):
    """8時20分区切りの日ごとの出来高の分布（5分足の出来高を、その足の高値〜安値に均等に配る。値幅を nb 個に分ける）。
    POC（一番多い値段）と、POCから出来高の多い側へ広げて全体の70%を含む範囲（バリューエリア）の上端・下端。"""
    x, m = X[a], X[a]["sm"]
    F = x["F"]
    sl_ = slice(SH, SH + m * 288)
    H, L, W = F["H"][sl_].reshape(m, 288), F["L"][sl_].reshape(m, 288), V[sl_].reshape(m, 288)
    poc, vah, val = (np.full(m, np.nan) for _ in range(3))
    for d in range(m):
        h, l, v = H[d], L[d], W[d]
        lo_, hi_ = np.nanmin(l), np.nanmax(h)
        if not (np.isfinite(lo_) and np.isfinite(hi_) and hi_ > lo_ and v.sum() > 0):
            continue
        w = (hi_ - lo_) / nb
        i0 = np.clip(((l - lo_) / w).astype(int), 0, nb - 1)
        i1 = np.clip(((h - lo_) / w).astype(int), 0, nb - 1)
        n = i1 - i0 + 1
        diff = np.zeros(nb + 1)
        np.add.at(diff, i0, v / n)
        np.add.at(diff, i1 + 1, -v / n)
        prof = np.cumsum(diff)[:nb]
        k = int(np.argmax(prof))
        a0 = b0 = k
        acc, tgt = prof[k], va * prof.sum()
        while acc < tgt:
            up = prof[b0 + 1] if b0 + 1 < nb else -1.0
            dn = prof[a0 - 1] if a0 - 1 >= 0 else -1.0
            if up < 0 and dn < 0:
                break
            if up >= dn:
                b0 += 1
                acc += up
            else:
                a0 -= 1
                acc += dn
        poc[d], vah[d], val[d] = lo_ + (k + 0.5) * w, lo_ + (b0 + 1) * w, lo_ + a0 * w
    return poc, vah, val


def va_rule(X, a, P, mode="2x30", tp="edge"):
    """前の日のバリューエリアの外で始まった日。mode＝2x30：30分足が2本続けて中で終わったら、反対側の端へ（80%ルール）。
    1x30：1本で。accept：最初の2本が外で終わったら、外の向きへ（受け入れ）。"""
    x = X[a]
    O, H, L, C = (x["F"][c] for c in "OHLC")
    poc, vah, val = P
    rows = []
    for d in range(1, x["sm"]):
        b0 = SH + d * 288
        if b0 + XS >= len(O):
            break
        VH, VL, PC, A = vah[d - 1], val[d - 1], poc[d - 1], atr_at(x, b0)
        if not (np.isfinite(VH) and np.isfinite(A) and A > 0):
            continue
        o0 = O[b0]
        side = -1 if o0 > VH else 1 if o0 < VL else 0
        if side == 0:
            continue
        if mode == "accept":
            c1, c2 = C[b0 + 5], C[b0 + 11]
            if (side < 0 and c1 > VH and c2 > VH) or (side > 0 and c1 < VL and c2 < VL):
                s, j = -side, b0 + 12
                e = O[j]
                rows.append((j, s, e, (VH if s > 0 else VL) - s * 0.1 * A, e + s * 2.0 * A, b0 + XS))
            continue
        c30 = C[b0 + 5: b0 + 240: 6]
        ins = (c30 <= VH) & (c30 >= VL)
        k = next((i for i in range(len(ins)) if ins[i] and (mode == "1x30" or (i >= 1 and ins[i - 1]))), None)
        if k is None:
            continue
        j = b0 + 6 * (k + 1)
        ext = H[b0:j].max() if side < 0 else L[b0:j].min()
        tpx = (VL if side < 0 else VH) if tp == "edge" else PC
        rows.append((j, side, O[j], ext - side * 0.1 * A, tpx, b0 + XS))
    return trade_px(X, a, rows)


def poc_rule(X, a, P, k=0.5, sl=1.0):
    """朝8時20分の値段が、前の日のPOCから ATR×k 以上離れていたら、POCへ向けて成行（利確はPOC）。"""
    x = X[a]
    O = x["F"]["O"]
    poc = P[0]
    rows = []
    for d in range(1, x["sm"]):
        b0 = SH + d * 288
        if b0 + XS >= len(O):
            break
        A = atr_at(x, b0)
        dist = (poc[d - 1] - O[b0]) / A
        if not np.isfinite(dist) or abs(dist) < k:
            continue
        side = int(np.sign(dist))
        rows.append((b0, side, O[b0], O[b0] - side * sl * A, poc[d - 1], b0 + XS))
    return trade_px(X, a, rows)


def sweep(X, a, blk=6, tp="mid"):
    """前の日（8時20分区切り）の高値を ATR×0.1 以上抜けたあと、blk 本（5分足）の足が高値の下で終わったら売り（安値は逆）。
    損切りは抜けた先の一番高い値段＋ATR×0.1、利確は前の日の真ん中（mid）か ATR の倍数。1日に上下それぞれ1回まで。"""
    x = X[a]
    O, H, L, C = (x["F"][c] for c in "OHLC")
    s = x["s"]
    rows = []
    for d in range(1, x["sm"]):
        b0 = SH + d * 288
        if b0 + XS >= len(O):
            break
        PH, PL, A = s["dH"][d - 1], s["dL"][d - 1], atr_at(x, b0)
        if not (np.isfinite(PH) and np.isfinite(A) and PL < O[b0] < PH):
            continue
        hi_r, lo_r, done_s, done_l = -np.inf, np.inf, False, False
        for k in range(240 // blk):
            i0 = b0 + k * blk
            i1 = i0 + blk
            hi_r, lo_r = max(hi_r, H[i0:i1].max()), min(lo_r, L[i0:i1].min())
            c = C[i1 - 1]
            mid = (PH + PL) / 2
            if not done_s and hi_r > PH + 0.1 * A and c < PH:
                e = O[i1]
                rows.append((i1, -1, e, hi_r + 0.1 * A, mid if tp == "mid" else e - tp * A, b0 + XS))
                done_s = True
            if not done_l and lo_r < PL - 0.1 * A and c > PL:
                e = O[i1]
                rows.append((i1, 1, e, lo_r - 0.1 * A, mid if tp == "mid" else e + tp * A, b0 + XS))
                done_l = True
    return trade_px(X, a, rows)


def wb01(cache, X, fx, CAND, PF):
    for a in XL.COINS:
        poc, vah, val = PF[a]
        w = (vah - val) / X[a]["s"]["atr"][:len(vah)]
        print(f"  {a}：バリューエリアの幅の中央値 ATR×{np.nanmedian(w):.2f}")
    how = "朝8時20分に前の日の範囲を計算し、30分ごとに確かめて入る（LINEの合図か自動売買）"
    v = {"80%ルール：30分足2本が中で終わったら反対側の端へ（損切りは外の高値・安値）": (per_coin(lambda a: va_rule(X, a, PF[a], "2x30")), how),
         "80%ルール：30分足1本で": (per_coin(lambda a: va_rule(X, a, PF[a], "1x30")), how),
         "80%ルール：30分足2本・利確はPOC": (per_coin(lambda a: va_rule(X, a, PF[a], "2x30", tp="poc")), how),
         "受け入れ：最初の30分足2本が外で終わったら、外の向きへ（利確ATR×2）": (per_coin(lambda a: va_rule(X, a, PF[a], "accept")), how)}
    res, bk = X4.item("WB01", "前の日のバリューエリア（出来高の70%）の80%ルール（ETH・SOL、8時20分区切り・日本時間5時に決済）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


def wb02(cache, X, fx, CAND, PF):
    how = "朝8時20分に成行（利確はPOC、損切りあり）、日本時間5時に決済"
    v = {"8時20分にPOCからATR×0.5以上離れていたらPOCへ（損切りATR×1）": (per_coin(lambda a: poc_rule(X, a, PF[a], 0.5, 1.0)), how),
         "ATR×1以上離れていたらPOCへ（損切りATR×1）": (per_coin(lambda a: poc_rule(X, a, PF[a], 1.0, 1.0)), how),
         "ATR×0.5以上・損切りATR×0.5": (per_coin(lambda a: poc_rule(X, a, PF[a], 0.5, 0.5)), how),
         "ATR×0.25以上・損切りATR×1": (per_coin(lambda a: poc_rule(X, a, PF[a], 0.25, 1.0)), how)}
    res, bk = X4.item("WB02", "前の日のPOC（出来高が一番多い値段）への戻り（ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


def wb03(cache, X, fx, CAND):
    how = "前の日の高値・安値を見て、30分（1時間）ごとに確かめて入る（LINEの合図か自動売買）"
    v = {"30分足：抜けて戻ったら逆へ・利確は前の日の真ん中": (both_coins(lambda a: sweep(X, a, 6, "mid")), how),
         "1時間足：抜けて戻ったら逆へ・利確は前の日の真ん中": (both_coins(lambda a: sweep(X, a, 12, "mid")), how),
         "30分足：抜けて戻ったら逆へ・利確ATR×1": (both_coins(lambda a: sweep(X, a, 6, 1.0)), how),
         "30分足：抜けて戻ったら逆へ・利確ATR×2": (both_coins(lambda a: sweep(X, a, 6, 2.0)), how)}
    res, bk = X4.item("WB03", "前の日の高値・安値を一度抜けて戻った時の逆（だまし、ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


# ---------------------------------------------------------------- WC 約定・先物のデータ
def wc01(cache, X, fx, CAND, HF):
    def sig(a, q=0.95, hold=48, by="taker", src=None):
        h = HF[src or a]
        avg = h.V / h.N.where(h.N > 0)
        rk = avg.rolling(720, min_periods=360).rank(pct=True)
        d = np.sign(2 * h.B - h.V) if by == "taker" else np.sign(h.C - h.O)
        m = (rk >= q).to_numpy() & (d != 0).to_numpy() & np.asarray(h.index >= "2020-12-01")
        return sig_trades(X, h.index[m] + pd.Timedelta(hours=1), d.to_numpy()[m], hold, coins=(a,))()
    for a in ("BTC",) + XL.COINS:
        h = HF[a]
        avg = h.V / h.N.where(h.N > 0)
        yr = avg.groupby(avg.index.year).median()
        print(f"  {a}：1回の約定の大きさの中央値（枚）" + "・".join(f"{y}年{v:.3g}" for y, v in yr.items() if y >= 2021))
    v = {"1回の約定が過去30日の上から5%の1時間→その1時間の成行の向きに4時間": (per_coin(lambda a: sig(a)), AUTO),
         "同じ・12時間": (per_coin(lambda a: sig(a, hold=144)), AUTO),
         "同じ・その1時間の値動きの向きに4時間": (per_coin(lambda a: sig(a, by="price")), AUTO),
         "上から2%・成行の向きに4時間": (per_coin(lambda a: sig(a, q=0.98)), AUTO),
         "BTCの1回の約定が上から5%→BTCの成行の向きに、ETH・SOLで4時間": (per_coin(lambda a: sig(a, src="BTC")), AUTO)}
    res, bk = X4.item("WC01", "1回の約定の大きさ（出来高÷取引回数）が大きい1時間の向きに乗る（ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


def cyc_flow(X, a, v):
    """8時20分区切りの日ごとの、成行の偏り（買い−売り）÷出来高・値動き・上げの足と下げの足の出来高の比（対数）。"""
    m = X[a]["sm"]
    sl_ = slice(SH, SH + m * 288)
    S = X[a]["S"]
    Oc, Cc = S["O"].reshape(m, 288), S["C"].reshape(m, 288)
    Vc, Bc = v["V"][sl_].reshape(m, 288), v["B"][sl_].reshape(m, 288)
    V = Vc.sum(1)
    upv, dnv = np.where(Cc > Oc, Vc, 0).sum(1), np.where(Cc < Oc, Vc, 0).sum(1)
    with np.errstate(all="ignore"):
        return pd.DataFrame(dict(cvd=(2 * Bc.sum(1) - V) / np.where(V > 0, V, np.nan), ret=Cc[:, -1] / Oc[:, 0] - 1,
                                 udv=np.log((upv + 1) / (dnv + 1))))


def wc02(cache, X, fx, CAND, VO, HF):
    def daily(a, follow="cvd", lo=0.3, hi=0.7):
        f = cyc_flow(X, a, VO[a])
        rp, rc = rk365(f.ret), rk365(f.cvd)
        bear, bull = (rp >= hi) & (rc <= lo), (rp <= lo) & (rc >= hi)
        side = np.where(bear, -1, np.where(bull, 1, 0)) * (1 if follow == "cvd" else -1)
        return morning(X, a, side)

    def hourly(a, follow="cvd", q=0.2, hold=48):
        h = HF[a]
        cvd = (2 * h.B - h.V).rolling(12).sum() / h.V.rolling(12).sum()
        ret = np.log(h.C / h.C.shift(12))
        rp, rc = (s.rolling(720, min_periods=360).rank(pct=True) for s in (ret, cvd))
        bear, bull = ((rp >= 1 - q) & (rc <= q)).to_numpy(), ((rp <= q) & (rc >= 1 - q)).to_numpy()
        side = np.where(bear, -1, np.where(bull, 1, 0)) * (1 if follow == "cvd" else -1)
        m = (side != 0) & np.asarray(h.index >= "2020-12-01")
        return sig_trades(X, h.index[m] + pd.Timedelta(hours=1), side[m], hold, coins=(a,))()
    for a in XL.COINS:
        f = cyc_flow(X, a, VO[a])
        print(f"  {a}：前の日の値動きと成行の偏りの順位の相関{pd.Series(f.ret).corr(pd.Series(f.cvd), method='spearman'):+.2f}")
    v = {"朝：前の日に値段は上げ・成行は売り越し（ずれ）→成行の向き（売り）に。逆も": (per_coin(lambda a: daily(a)), MORN),
         "朝：同じずれで、値段の向きに（吸収されたとみる）": (per_coin(lambda a: daily(a, follow="price")), MORN),
         "1時間ごと：12時間のずれ（上下2割）→成行の向きに4時間": (per_coin(lambda a: hourly(a)), AUTO),
         "1時間ごと：12時間のずれ→値段の向きに4時間": (per_coin(lambda a: hourly(a, follow="price")), AUTO)}
    res, bk = X4.item("WC02", "成行の偏り（CVD）と値段のずれ（ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


def ls_gap(cache, a, top="sum_toptrader_long_short_ratio"):
    met = BF.metrics(cache, a)
    met = met[~met.index.duplicated(keep="last")].sort_index()
    t, g = met[top].astype(float), met["count_long_short_ratio"].astype(float)
    ok = (t > 0) & (g > 0)
    return np.log(t[ok]) - np.log(g[ok])


def wc03_daily(cache, X, a, follow=1, col="sum_toptrader_long_short_ratio"):
    G = ls_gap(cache, a, col)
    m = X[a]["sm"]
    t = XL.D0 + pd.Timedelta(minutes=5 * SH) + pd.to_timedelta(np.arange(m), unit="D") - pd.Timedelta(minutes=5)
    x = G.reindex(t, method="ffill").to_numpy()
    r = rank_now(x)
    side = np.where(r >= 0.8, 1, np.where(r <= 0.2, -1, 0)) * follow
    return morning(X, a, side)


def wc03_hourly(cache, X, a, q=0.05, hold=144):
    G = ls_gap(cache, a)
    hidx = pd.date_range("2021-12-01", "2026-11-24", freq="1h")
    x = G.reindex(hidx, method="ffill")
    r = x.rolling(720, min_periods=360).rank(pct=True)
    side = np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0))
    m = side != 0
    return sig_trades(X, hidx[m] + pd.Timedelta(minutes=5), side[m], hold, delay=0, coins=(a,))()


def wc03(cache, X, fx, CAND):
    daily = lambda a, **kw: wc03_daily(cache, X, a, **kw)  # noqa: E731
    hourly = lambda a, **kw: wc03_hourly(cache, X, a, **kw)  # noqa: E731
    for a in XL.COINS:
        G = ls_gap(cache, a)
        print(f"  {a}：上位トレーダー（建玉の量）のロング比率÷全体の口座のロング比率（対数）の中央値{G.median():+.3f}・"
              f"{G.index[0]:%Y-%m}〜{G.index[-1]:%Y-%m}")
    v = {"朝：上位トレーダーが全体よりロング寄り（過去1年の上から2割）→買い・ショート寄り→売り": (per_coin(lambda a: daily(a)), MORN),
         "朝：逆（全体の側に）": (per_coin(lambda a: daily(a, follow=-1)), MORN),
         "朝：上位トレーダーの口座の数の比率で、上位の側に": (per_coin(lambda a: daily(a, col="count_toptrader_long_short_ratio")), MORN),
         "1時間ごと：過去30日の上下5%→上位の側に12時間": (per_coin(lambda a: hourly(a)), AUTO)}
    with period("2022-07-01"):
        res, bk = X4.item("WC03", "上位トレーダーと全体のロング比率のずれ（ETH・SOL、2022年7月〜）", v, fx, (0.03, 0.05, 0.08))
        out = verdict(res, bk, fx, CAND, add=False)
    if out["j"]["stage"] != "1次不合格":
        with_cand(CAND, res[bk]["T"], fx, "候補（FOMCの日は休む）に足すと")
    return out


def wc03b(cache, X, fx, CAND):
    """WC03 を分けて見つけた形（結果を見たあとで決めたので、偶然の分を割り引いて読む）：全体の口座のロング比率の逆張り。"""
    CA = "count_long_short_ratio"
    G = {a: log_ratio(cache, a, CA) for a in ("BTC",) + XL.COINS}
    v = {"全体の口座のロング比率が過去1年の上から2割→売り・下から2割→買い": (per_coin(lambda a: morning_rank(X, a, G[a], -1, 0.2)), MORN),
         "上下1割": (per_coin(lambda a: morning_rank(X, a, G[a], -1, 0.1)), MORN),
         "上下3割": (per_coin(lambda a: morning_rank(X, a, G[a], -1, 0.3)), MORN),
         "BTCの全体の口座の比率（上下2割）で、ETH・SOLを逆に": (per_coin(lambda a: morning_rank(X, a, G["BTC"], -1, 0.2)), MORN)}
    with period("2022-07-01"):
        res, bk = X4.item("WC03b", "全体の口座のロング比率の逆張り（WC03を分けて見つけた形、ETH・SOL、2022年7月〜）", v, fx, (0.03, 0.05, 0.08))
        out = verdict(res, bk, fx, CAND, add=False)
        for nm, r_ in res.items():
            per_year(r_["T"], f"{nm}の年ごと")
    if out["j"]["stage"] != "1次不合格":
        with_cand(CAND, res[bk]["T"], fx, "候補（FOMCの日は休む）に足すと")
    return out


def wc04(cache, X, fx, parts, fomc):
    met = BF.metrics(cache, "ETH")
    oi = met["sum_open_interest"].astype(float)
    oi = oi[(oi > 0) & ~oi.index.duplicated(keep="last")].sort_index()

    def doi(T):
        te = pd.DatetimeIndex(T.te)
        now = oi.reindex(te, method="ffill").to_numpy()
        ago = oi.reindex(te - pd.Timedelta(hours=1), method="ffill").to_numpy()
        return now / ago - 1

    def cand(sel):
        p = dict(parts)
        for k, f in sel.items():
            T = p[k]
            p[k] = T[f(doi(T))].reset_index(drop=True)
        return cand_filter(p, lambda T, c: ~np.isin(c, fomc))
    with period("2022-01-01"):
        base = cand({})
        for k in ("朝", "昼", "夜"):
            T = parts[k]
            T = T[T.te >= XL.START]
            dd, R = doi(T), X4.rr(T)
            up = dd > 0
            print(f"  {k}の取引（2022年〜）：入る前1時間に建玉が増えた{up.sum()}回・1回の平均{R[up].mean():+.3f}R ｜ 減った{(~up).sum()}回・{R[~up].mean():+.3f}R")
        v = {"候補（FOMCの日は休む）そのまま（2022年〜）": ((lambda: base), MAN),
             "朝の取引は、入る前1時間に建玉が増えた時だけ": ((lambda: cand({"朝": lambda d: d > 0})), AUTO),
             "朝の取引は、建玉が減った時だけ": ((lambda: cand({"朝": lambda d: d <= 0})), AUTO),
             "朝・昼の取引は、建玉が増えた時だけ": ((lambda: cand({"朝": lambda d: d > 0, "昼": lambda d: d > 0})), AUTO)}
        res, bk = X4.item("WC04", "入る前1時間の建玉の増減で、候補の朝・昼の取引を選ぶ（ETH、2022年〜）", v, fx, (0.05,))
    return dict(res=res, bk=bk)


# ---------------------------------------------------------------- WD
def wd01(cache, X, fx, CAND):
    h = B1.hourly(cache)
    dv = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    dv = dv[~dv.index.duplicated(keep="last")].sort_index().reindex(h.index)
    m = X["ETH"]["sm"]
    t = XL.D0 + pd.Timedelta(minutes=5 * SH) + pd.to_timedelta(np.arange(m), unit="D") - pd.Timedelta(minutes=80)   # UTC22時の1時間足（23時に終わる）
    p, d = h["close"].reindex(t).to_numpy(), dv.reindex(t).to_numpy()
    rp, rd = rank_now(np.r_[np.nan, p[1:] / p[:-1] - 1]), rank_now(np.r_[np.nan, d[1:] - d[:-1]])

    def mk(cond, s):
        side = np.where(cond, s, 0)
        return per_coin(lambda a: morning(X, a, side))
    up, dn, vu, vd = rp >= 0.7, rp <= 0.3, rd >= 0.7, rd <= 0.3
    print(f"  BTCの24時間の値動きとDVOLの24時間の変化の相関{pd.Series(p).pct_change().corr(pd.Series(d).diff()):+.2f}。"
          f"値段もDVOLも上げ（上から3割ずつ）の日{np.mean(up & vu) * 100:.0f}%・値段は下げでDVOLは上げの日{np.mean(dn & vu) * 100:.0f}%")
    v = {"値段もDVOLも上げ（BTC、上から3割ずつ）→ETH・SOLを買い": (mk(up & vu, 1), MORN),
         "値段は下げ・DVOLは上げ（怖がり）→買い（逆張り）": (mk(dn & vu, 1), MORN),
         "値段は下げ・DVOLは上げ→売り（続き）": (mk(dn & vu, -1), MORN),
         "値段は上げ・DVOLは下げ（落ち着いた上げ）→買い": (mk(up & vd, 1), MORN)}
    with period("2021-10-01"):
        res, bk = X4.item("WD01", "BTCの値段とDVOLの24時間の向きの組み合わせで朝入る（ETH・SOL、2021年10月〜）", v, fx, (0.03, 0.05, 0.08))
        out = verdict(res, bk, fx, CAND, add=False)
    if out["j"]["stage"] != "1次不合格":
        with_cand(CAND, res[bk]["T"], fx, "候補（FOMCの日は休む）に足すと")
    return out


def wd02_vote(X, VO, a, need=2, only=None, tp=2.0):
    f, z = cyc_flow(X, a, VO[a]), zd01_feats(X, a)
    sg = lambda r: np.where(r >= 0.8, 1, np.where(r <= 0.2, -1, 0))  # noqa: E731
    s = {"sk": sg(rk365(z.sk)), "ret": sg(rk365(z.ret)), "udv": sg(rk365(f.udv))}
    if only:
        return morning(X, a, s[only], tp)
    tot = s["sk"] + s["ret"] + s["udv"]
    side = np.where(tot >= need, 1, np.where(tot <= -need, -1, 0))
    return morning(X, a, side, tp)


def wd02(cache, X, fx, CAND, VO):
    vote = lambda a, **kw: wd02_vote(X, VO, a, **kw)  # noqa: E731
    v = {"3つ（スキュー・値動き・上げと下げの出来高）のうち2つ以上が同じ向き": (per_coin(lambda a: vote(a)), MORN),
         "3つすべてが同じ向き": (per_coin(lambda a: vote(a, need=3)), MORN),
         "上げと下げの出来高の偏りだけ（上から2割→買い・下から2割→売り）": (per_coin(lambda a: vote(a, only="udv")), MORN),
         "2つ以上・利確なし（日本時間5時に決済）": (per_coin(lambda a: vote(a, tp=0.0)), MORN)}
    res, bk = X4.item("WD02", "朝の勢いの多数決（前の日のスキュー・値動き・上げと下げの出来高、ETH・SOL）", v, fx, (0.03, 0.05, 0.08))
    return verdict(res, bk, fx, CAND)


# ---------------------------------------------------------------- WE01 30銘柄の短期の逆張り・勢い
def we01(cache, X, fx):
    D = pd.read_csv(os.path.join(cache, "breadth_daily.csv"), parse_dates=["t"], index_col="t").sort_index()
    D = D[~D.index.duplicated(keep="last")]
    D = D.reindex(pd.date_range(D.index[0], D.index[-1], freq="D"))
    ad = D.diff().abs().rolling(14, min_periods=10).mean()
    days = X["ETH"]["idx"]
    k = float(np.nanmedian((pd.Series(X["ETH"]["atr"], index=days) / ad["ETH"].shift(1).reindex(days)).loc["2021":"2026"]))
    A = ad * k      # A.loc[d]：d の終値までにわかる、ATRの代わり（ETHで「終値の差の平均×k」をATRに合わせた）
    print(f"\n（WE01：30銘柄の日足の終値（UTC0時＝日本時間9時）。ATRの代わりは、14日の終値の差の平均×{k:.2f}（ETHで合わせた）。"
          "前の日の値動きで順位をつけ、日本時間9時に入って翌日9時に決済。今の30銘柄で選んだので、生き残った銘柄の偏りがある）")

    def build(look=1, nl=2, ns=2, mode="rev", cost=0.002):
        R = D.pct_change(look, fill_method=None)
        rows = []
        for i in range(len(D) - 1):
            t = D.index[i]
            if t < pd.Timestamp("2020-12-31") or t >= pd.Timestamp("2026-11-24"):
                continue
            r, c0, c1, a_ = R.iloc[i], D.iloc[i], D.iloc[i + 1], A.iloc[i]
            ok = r.notna() & c0.notna() & c1.notna() & a_.notna() & (a_ > 0)
            if ok.sum() < 20:
                continue
            rr = r[ok].sort_values()
            lo_, hi_ = list(rr.index[:max(nl, ns)]), list(rr.index[::-1][:max(nl, ns)])
            longs, shorts = (lo_[:nl], hi_[:ns]) if mode == "rev" else (hi_[:nl], lo_[:ns])
            for coin, side in [(c, 1) for c in longs] + [(c, -1) for c in shorts]:
                rows.append((side, c0[coin], c1[coin], t + DAY, a_[coin]))
        s, e, xp, te, Ad = (np.array(v) for v in zip(*rows))
        w = 2.0 / (nl + ns)
        T = pd.DataFrame(dict(coin="ETH", side=s.astype(int), e=e, xp=xp, te=pd.DatetimeIndex(te), tx=pd.DatetimeIndex(te) + DAY, A=Ad, w=w,
                              gross=s * (xp - e) / Ad, costR=cost * e / Ad))
        return X2.add_swap(T[np.isfinite(T.gross)].reset_index(drop=True))
    how = "毎朝9時に、前の日の値動きで順位をつけて成行（4銘柄）、翌朝9時に決済"
    v = {"逆張り：前の日に一番下げた2銘柄を買い・一番上げた2銘柄を売り（往復0.20%）": ((lambda: build()), how),
         "逆張り・買いだけ（下げた3銘柄）": ((lambda: build(nl=3, ns=0)), how),
         "勢い：上げた2銘柄を買い・下げた2銘柄を売り": ((lambda: build(mode="mom")), how),
         "3日の値動きで逆張り（2銘柄ずつ）": ((lambda: build(look=3)), how),
         "逆張り（2銘柄ずつ）・往復0.10%（コストが低い場合の参考）": ((lambda: build(cost=0.001)), how)}
    keep = XL.COST["ETH"]
    XL.COST["ETH"] = 0.002       # 複利の計算でも、ほかの銘柄のコスト（往復0.20%）にする
    try:
        res, bk = X4.item("WE01", "30銘柄の短期の逆張り・勢い（1日、ETH以外も含む。コストは往復0.20%、買いのスワップはETHと同じ年35%）", v, fx, (0.03, 0.05, 0.08))
        j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    finally:
        XL.COST["ETH"] = keep
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- 確かめ（results.csv には書かない）
def per_year(T, label):
    """暦年ごとの単利（年%と同じ物差し：1R＝0.5%）と回数。"""
    t = T[(T.te >= XL.START) & (T.te < XL.END + pd.Timedelta(days=1))]
    p = 0.5 * t.w * (t.gross - t.costR)
    yr = t.te.dt.year
    s, n = p.groupby(yr).sum(), t.groupby(yr).size()
    print(f"  {label}：" + "・".join(f"{y}年{v:+.1f}%（{n[y]}回）" for y, v in s.items()))


def brief(T, label):
    st = XL.strength(T)
    print(f"  {label}：年{st['a']:+.1f}%・前半{st['a1']:+.1f}%・後半{st['a2']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）・"
          f"PF{st['pf']:.2f}・1日{st['perday']:.2f}回・向きをランダムにした取引に負けた割合{XL.rand_p(T):.0f}%")


def log_ratio(cache, a, col):
    met = BF.metrics(cache, a)
    met = met[~met.index.duplicated(keep="last")].sort_index()
    s = met[col].astype(float)
    return np.log(s[s > 0])


def morning_rank(X, a, G, follow=1, q=0.2):
    """朝8時15分までの値 G の過去1年の順位が上から q → 買い・下から q → 売り（follow＝−1 で逆）。"""
    m = X[a]["sm"]
    t = XL.D0 + pd.Timedelta(minutes=5 * SH) + pd.to_timedelta(np.arange(m), unit="D") - pd.Timedelta(minutes=5)
    r = rank_now(G.reindex(t, method="ffill").to_numpy())
    return morning(X, a, np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0)) * follow)


def extra(cache, X, fx, CAND):
    print("\n==== 確かめ：通った形（WA02・WC03・WD02）の年ごとと中身、WE01 のコストの前")
    EV = us_events(cache)
    cn_d = pd.DatetimeIndex(sorted(set(pd.to_datetime(EV["雇用統計"])) | set(pd.to_datetime(EV["CPI"]))))
    b_cn = local_bars(cn_d, 8, 30, NY)
    per_year(both_coins(lambda a: oco(X, a, b_cn, 0.25, "opp", 0.0, 48, watch=12))(), "WA02（雇用統計とCPI・上下ATR×0.25）の年ごと")
    VO = {a: vol5(cache, a) for a in XL.COINS}
    wd = cat(*[wd02_vote(X, VO, a, need=3) for a in XL.COINS])
    per_year(wd, "WD02（3つすべてが同じ向き）の年ごと")
    for a in XL.COINS:
        per_year(wd[wd.coin == a], f"  うち{a}")

    CT, CA, ST = "count_toptrader_long_short_ratio", "count_long_short_ratio", "sum_toptrader_long_short_ratio"
    with period("2022-07-01"):
        gap = cat(*[wc03_daily(cache, X, a, col=CT) for a in XL.COINS])
        brief(gap, "WC03で選んだ形（上位の口座の数の比率÷全体の口座の比率、上位の側に）")
        per_year(gap, "  年ごと")
        for a in XL.COINS:
            per_year(gap[gap.coin == a], f"  うち{a}")
        brief(cat(*[morning_rank(X, a, log_ratio(cache, a, CT)) for a in XL.COINS]), "上位の口座の数の比率だけ（上から2割→買い・下から2割→売り）")
        brief(cat(*[morning_rank(X, a, log_ratio(cache, a, ST)) for a in XL.COINS]), "上位の建玉の量の比率だけ（同じ）")
        brief(cat(*[morning_rank(X, a, log_ratio(cache, a, CA), follow=-1) for a in XL.COINS]), "全体の口座の比率だけ、逆へ（上から2割→売り・下から2割→買い）")
        for a in XL.COINS:
            m = X[a]["sm"]
            t = XL.D0 + pd.Timedelta(minutes=5 * SH) + pd.to_timedelta(np.arange(m), unit="D") - pd.Timedelta(minutes=5)
            g = pd.Series(ls_gap(cache, a, CT).reindex(t, method="ffill").to_numpy())
            ca = pd.Series(log_ratio(cache, a, CA).reindex(t, method="ffill").to_numpy())
            s = X[a]["s"]
            prev = pd.Series(np.r_[np.nan, (s["dC"][:m] / s["dO"][:m] - 1)[:-1]])
            ok = np.asarray(t >= pd.Timestamp("2022-07-01"))
            print(f"  {a}（2022年7月〜）：ずれと全体の口座の比率の順位の相関{g[ok].corr(ca[ok], method='spearman'):+.2f}・"
                  f"ずれと前の日の値動きの順位の相関{g[ok].corr(prev[ok], method='spearman'):+.2f}")
        hr = cat(*[wc03_hourly(cache, X, a) for a in XL.COINS])
        per_year(hr, "1時間ごとの形（上下5%・12時間）の年ごと")
        judge(hr, fx, "参考：1時間ごとの形（前半の安定度では選ばれなかった）")
    with_cand(CAND, hr, fx, "参考：1時間ごとの形を候補（FOMCの日は休む）に足すと")

    D = pd.read_csv(os.path.join(cache, "breadth_daily.csv"), parse_dates=["t"], index_col="t").sort_index()
    D = D[~D.index.duplicated(keep="last")]
    D = D.reindex(pd.date_range(D.index[0], D.index[-1], freq="D"))
    R1, NX = D.pct_change(fill_method=None), D.shift(-1) / D - 1
    rows = []
    for t in D.index[(D.index >= "2020-12-31") & (D.index < "2026-11-24")]:
        r, n = R1.loc[t], NX.loc[t]
        ok = r.notna() & n.notna()
        if ok.sum() < 20:
            continue
        rr_ = r[ok].sort_values()
        mk = n[ok].mean()
        rows.append((t, n[rr_.index[:2]].mean() - mk, n[rr_.index[-2:]].mean() - mk, mk))
    E = pd.DataFrame(rows, columns=["t", "lo", "hi", "mk"]).set_index("t") * 100
    for nm, sel in (("前半", E.index < XL.SPLIT), ("後半", E.index >= XL.SPLIT)):
        e = E[sel]
        print(f"  WE01・{nm}（{sel.sum()}日）：前の日に一番下げた2銘柄の次の日（全体の平均との差）{e.lo.mean():+.3f}%・"
              f"一番上げた2銘柄{e.hi.mean():+.3f}%・逆張り（下げた2つ−上げた2つ）{(e.lo - e.hi).mean() / 2:+.3f}%（片側あたり）・全体の平均{e.mk.mean():+.3f}%")


# ---------------------------------------------------------------- 本体
def main(cache, which):
    if which == ["EXTRA"]:
        X, days, fx = XL.load(cache)
        setgroup()
        am = X2.hl820("ETH", X, 1.0, 2.0, 288)
        pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
        ni = X5.night("ETH", X, days)
        d, r, dd = Y3.event_bars(Y3.FOMC, 14, 0, days)
        fomc = np.array(sorted(set(Y3.cycle_of(D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")))))
        return extra(cache, X, fx, cand_filter({"朝": am, "昼": pm, "夜": ni}, lambda T, c: ~np.isin(c, fomc)))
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
    need_h = any(i in which for i in ("WC01", "WC02"))
    need_v = need_h or any(i in which for i in ("WB01", "WB02", "WD02"))
    VO = {a: vol5(cache, a) for a in (("BTC",) if need_h else ()) + XL.COINS} if need_v else {}
    HF = {a: hourly_flow(X, a, VO[a]) for a in VO} if need_h else {}
    PF = {a: profiles(X, a, VO[a]["V"]) for a in XL.COINS} if any(i in which for i in ("WB01", "WB02")) else {}
    out = {}
    fns = {"WA01": lambda: wa01(cache, X, fx, CAND), "WA02": lambda: wa02(cache, X, fx, CAND), "WA03": lambda: wa03(cache, X, fx, CAND),
           "WB01": lambda: wb01(cache, X, fx, CAND, PF), "WB02": lambda: wb02(cache, X, fx, CAND, PF), "WB03": lambda: wb03(cache, X, fx, CAND),
           "WC01": lambda: wc01(cache, X, fx, CAND, HF), "WC02": lambda: wc02(cache, X, fx, CAND, VO, HF), "WC03": lambda: wc03(cache, X, fx, CAND),
           "WC03b": lambda: wc03b(cache, X, fx, CAND),
           "WC04": lambda: wc04(cache, X, fx, parts, fomc), "WD01": lambda: wd01(cache, X, fx, CAND), "WD02": lambda: wd02(cache, X, fx, CAND, VO),
           "WE01": lambda: we01(cache, X, fx)}
    for i in which:
        out[i] = fns[i]()
    if "WC03" in which:
        fix_memo("WC03", "前半＝2022年7月〜2023年・後半＝2024年〜")
    if "WC03b" in which:
        fix_memo("WC03b", "前半＝2022年7月〜2023年・後半＝2024年〜")
    if "WC04" in which:
        fix_memo("WC04", "前半＝2022〜2023年・後半＝2024年〜")
    if "WD01" in which:
        fix_memo("WD01", "前半＝2021年10月〜2023年・後半＝2024年〜")
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ALL_IDS)
