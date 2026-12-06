#!/usr/bin/env python3
"""新しいロジックの候補（project/research/new_logic_candidates.md）第1回：見込み「○」と「△〜○」から順に。

  YA02 ノイズの幅のブレイク（Zarattini・Aziz・Barbon 2024 の SPY の形を ETH に）
       1日の始まりから「その時刻までに動いた幅」の過去14日の平均（σ）で、上の線＝始値×(1＋σ)・下の線＝始値×(1−σ)を作る。
       30分ごとに見て、上の線より上なら買い・下の線より下なら売り（次の5分足の始値で入る）。線の内側に戻ったら決済
       （論文の形は VWAP の外側に戻った時も決済）。1日の終わりに決済。1日の区切りは「日本時間9時（UTC0時）〜翌5時」と「米国株の時間」。
  YB02 清算の連鎖のあとの戻り（Binanceの先物の建玉が1時間で急に減り、値段も急に動いた後に、逆向きに入る）
  YE01 寄り付きの「だまし」の逆張り（ロンドン・ニューヨークの寄り付きでレンジを抜けて戻ったら、反対側へ）
  YB05 現物が引っぱる動きか、先物が引っぱる動きか（候補の注文を、現物の出来高の割合で絞る）
物差しは ETH・SOL の複利チャレンジ（ethsol_plan.md）と同じ：1R＝ATR1本分、ETH往復0.05%・SOL往復0.10%、買いのスワップ（時刻をまたいだ時）。
1次・2次・3次の基準も同じ。今の候補（ETHの朝＋昼＋夜）に足した時の成績も見る。
結果は results.csv（グループ「新ロジック第1回」）。
使い方: python3 -I project/tools/y1_lab.py <キャッシュ> [YA02 YB02 YE01 YB05]
"""
import os
import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import binance_futures_data as BF  # noqa: E402
import xs1_lab as XL  # noqa: E402
import xs2_lab as X2  # noqa: E402
import xs4_lab as X4  # noqa: E402
import xs5_lab as X5  # noqa: E402  （読み込むと X2.GROUP が第5回になるので、下で付け直す）
import registry as RG  # noqa: E402

GROUP = "新ロジック第1回"
X2.GROUP = GROUP
nan, cat, D0, C0, DAY = XL.nan, X4.cat, XL.D0, X4.C0, X4.DAY
RS = (0.03, 0.05, 0.08, 0.12)
B5 = pd.Timedelta(minutes=5)


# ---------------------------------------------------------------- 共通
@contextmanager
def period(start):
    """成績を見る期間の始まりを変える（先物のデータは2021年12月からなので、それより前の空の月で数字が薄まらないように）。"""
    keep = (XL.START, XL.YRS, XL.STARTS, XL.H1S)
    XL.START = pd.Timestamp(start)
    XL.YRS = (XL.END - XL.START).days / 365.25
    XL.STARTS = pd.date_range(XL.START, "2025-11-01", freq="MS")
    XL.H1S = XL.STARTS[XL.STARTS < "2023-01-01"]
    try:
        yield
    finally:
        XL.START, XL.YRS, XL.STARTS, XL.H1S = keep


def trades(a, x, d, side, eb, xb, A=None, e=None, xp=None):
    """UTCの日 d・5分足の番号 eb（入る足）・xb（決済の足、その足の始値で決済）の取引の一覧。e・xp を渡せばその値段。"""
    F = x["F"]
    d, side, eb, xb = (np.asarray(v, dtype=np.int64) for v in (d, side, eb, xb))
    e = F["O"][eb] if e is None else np.asarray(e, float)
    xp = F["O"][xb] if xp is None else np.asarray(xp, float)
    Ad = (x["atr"] if A is None else A)[d]
    T = pd.DataFrame(dict(coin=a, side=side, e=e, xp=xp, te=D0 + pd.to_timedelta(eb * 5, unit="m"),
                          tx=D0 + pd.to_timedelta(xb * 5, unit="m"), A=Ad, w=1.0, gross=side * (xp - e) / Ad,
                          costR=XL.COST[a] * e / Ad))
    T = T[np.isfinite(T.gross)].reset_index(drop=True)
    return X2.add_swap(T)


def judge(T, fx, label=""):
    """1次・2次・3次（ETH・SOL の計画書と同じ基準）。量は前半に始めた1年の中央値が一番大きいものを選び、後半で確かめる。"""
    st, st2 = XL.strength(T), XL.strength(T, cm=2.0)
    p1 = st["a"] > 0 and st["a1"] > 0 and st["a2"] > 0 and st["perday"] <= 4
    rp = XL.rand_p(T)
    p2 = p1 and st2["a"] > 0 and rp < 5
    cs = X4.csum(T, fx, RS)
    rb = max(cs, key=lambda r: cs[r]["m1"])
    c = cs[rb]
    p3 = p2 and c["m2"] > XL.JPY0 and c["ruin2"] <= 20
    stage = "3次まで合格" if p3 else "2次まで合格" if p2 else "1次まで合格" if p1 else "1次不合格"
    msg = (f"{label}：{stage}（年{st['a']:+.1f}%・前半{st['a1']:+.1f}%・後半{st['a2']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）・"
           f"PF{st['pf']:.2f}・1日{st['perday']:.2f}回・倍のコストで{st2['a']:+.1f}%・向きをランダムにした取引に負けた割合{rp:.0f}%・"
           f"前半で選んだ量{rb * 100:g}%で後半に始めた1年の中央値{c['m2']:,.0f}円（なくなった{c['ruin2']:.0f}%））")
    print("  → " + msg)
    return dict(stage=stage, msg=msg, st=st, rp=rp, rb=rb, c=c)


def with_cand(CAND, T, fx, label):
    """今の候補（ETHの朝＋昼＋夜）に足した時。"""
    st0, st = XL.strength(CAND), XL.strength(cat(CAND, T))
    c0, c = X4.csum(CAND, fx, (0.05,))[0.05], X4.csum(cat(CAND, T), fx, (0.05,))[0.05]
    msg = (f"候補に足すと 安定度{st0['s']:.2f}→{st['s']:.2f}（前半{st0['s1']:.2f}→{st['s1']:.2f}・後半{st0['s2']:.2f}→{st['s2']:.2f}）・"
           f"年{st0['a']:+.1f}%→{st['a']:+.1f}%・量5%で後半に始めた1年の中央値{c0['m2']:,.0f}円→{c['m2']:,.0f}円・"
           f"落ち込みの中央値{c0['ddm']:.0f}%→{c['ddm']:.0f}%")
    print(f"  {label}：{msg}")
    return msg


def corr_daily(A_, B_):
    a, b = XL.daily_pnl(A_, coins=("ETH",)), XL.daily_pnl(B_, coins=("ETH",))
    return float(a.corr(b))


# ---------------------------------------------------------------- YA02 ノイズの幅
def vol5(cache, a, n):
    v = XL.read(cache, XL.F5[a])["volume"]
    g5 = pd.date_range(D0, XL.END + pd.Timedelta(days=2), freq="5min", inclusive="left")
    return np.nan_to_num(v.reindex(g5).to_numpy())[:n]


def noise(a, X, days, V, anchor="utc", mult=1.0, step=6, exit_mode="band", lb=14, last_j=None, xbar=None):
    """exit_mode：band（線の内側に戻ったら決済・反対の線を超えたら持ち替え）、vwap（論文の形：買いは max(上の線, VWAP) を
    下回ったら決済）、hold（最初の合図で入り、1日の終わりまで持つ）。
    last_j：入るのを見る時刻を、始まりから (last_j＋1)×30分 までに限る（手で回す形）。xbar：1日の終わりの決済を、UTCの日の
    この番号の5分足の始値にする（280＝日本時間の翌朝8時20分）。"""
    x, nd = X[a], X[a]["nd"]
    F = x["F"]
    O, C = F["O"], F["C"]
    if anchor == "utc":
        s0, n_bar, ok = np.zeros(nd, np.int64), 240, np.ones(nd, bool)
    else:
        s0, n_bar, ok = np.where(XL.VX.summer(days), 162, 174).astype(np.int64), 78, days.dayofweek.to_numpy() < 5
    J = n_bar // step
    base = np.arange(nd) * 288 + s0
    op = O[base]
    cp = base[:, None] + (np.arange(J)[None, :] + 1) * step          # 決める時刻の足（この足の始値で入る・決済）
    pc = C[cp - 1]                                                   # 決める時刻の値段（直前の足の終値）
    mv = np.abs(pc / op[:, None] - 1)
    idx = np.flatnonzero(ok)
    sig = np.full((nd, J), np.nan)
    sig[idx] = pd.DataFrame(mv[idx]).rolling(lb).mean().shift(1).to_numpy()
    if anchor == "utc":
        ref_hi = ref_lo = op
    else:
        prev_close = np.full(nd, np.nan)
        prev_close[idx[1:]] = C[base[idx[:-1]] + n_bar - 1]
        ref_hi, ref_lo = np.fmax(op, prev_close), np.fmin(op, prev_close)
    UB = ref_hi[:, None] * (1 + mult * sig)
    LB = ref_lo[:, None] * (1 - mult * sig)
    if exit_mode == "vwap":
        tp = (F["H"] + F["L"] + F["C"]) / 3
        pv, vv = np.cumsum(tp * V), np.cumsum(V)
        st = base - 1
        num = pv[cp - 1] - np.where(st[:, None] >= 0, pv[np.maximum(st, 0)][:, None], 0)
        den = vv[cp - 1] - np.where(st[:, None] >= 0, vv[np.maximum(st, 0)][:, None], 0)
        vw = np.where(den > 0, num / np.where(den > 0, den, 1), pc)
    A = x["atr"]
    rd, rs, re, rx = [], [], [], []
    for d in idx:
        if not (np.isfinite(A[d]) and np.isfinite(sig[d, -1])):
            continue
        pos, eb = 0, 0
        jmax = J - 1 if last_j is None else last_j + 1
        for j in range(jmax):
            p, u, l_ = pc[d, j], UB[d, j], LB[d, j]
            if pos != 0 and exit_mode != "hold":
                if exit_mode == "vwap":
                    out = p < max(u, vw[d, j]) if pos > 0 else p > min(l_, vw[d, j])
                else:
                    out = p <= u if pos > 0 else p >= l_
                if out:
                    rd.append(d), rs.append(pos), re.append(eb), rx.append(cp[d, j])
                    pos = 0
            if pos == 0 and (exit_mode != "hold" or not rd or rd[-1] != d):
                if p > u:
                    pos, eb = 1, cp[d, j]
                elif p < l_:
                    pos, eb = -1, cp[d, j]
        if pos != 0:
            rd.append(d), rs.append(pos), re.append(eb), rx.append(cp[d, J - 1] if xbar is None else d * 288 + xbar)
    return trades(a, x, rd, rs, re, rx)


def ya02(X, days, fx, cache, CAND):
    V = {a: vol5(cache, a, len(X[a]["F"]["O"])) for a in XL.COINS}
    how = "自動売買（30分ごとに見る）"
    grid = {"日本時間9時〜翌5時・線の内側に戻ったら決済": dict(anchor="utc"),
            "日本時間9時〜翌5時・VWAPか線の内側で決済（論文の形）": dict(anchor="utc", exit_mode="vwap"),
            "日本時間9時〜翌5時・最初の合図で入り5時まで持つ": dict(anchor="utc", exit_mode="hold"),
            "日本時間9時〜翌5時・線を1.5倍に広げる": dict(anchor="utc", mult=1.5),
            "米国株の時間・線の内側に戻ったら決済": dict(anchor="us"),
            "米国株の時間・VWAPか線の内側で決済（論文の形）": dict(anchor="us", exit_mode="vwap"),
            "米国株の時間・最初の合図で入り終わりまで持つ": dict(anchor="us", exit_mode="hold"),
            "米国株の時間・線を1.5倍に広げる": dict(anchor="us", mult=1.5)}
    v = {k: ((lambda kw=kw: noise("ETH", X, days, V["ETH"], **kw)), how) for k, kw in grid.items()}
    res, bk = X4.item("YA02", "ノイズの幅のブレイク（ETH。30分ごとに、その時刻のふだんの値動きの幅を超えたら乗る）", v, fx, (0.05,))
    print("  SOLで同じ形（参考）：" + " ／ ".join(
        f"{k[:14]}…年{XL.strength(noise('SOL', X, days, V['SOL'], **kw))['a']:+.1f}%" for k, kw in list(grid.items())[:2] + list(grid.items())[4:6]))
    T = res[bk]["T"]
    j = judge(T, fx, f"前半の安定度で選んだ「{bk}」")
    print(f"  候補（朝＋昼＋夜）との日ごとの損益の相関 {corr_daily(CAND, T):+.2f}")
    m = with_cand(CAND, T, fx, "前半で選んだ形")

    print("\n  確かめ（米国株の時間・最初の合図で入る形。設定をずらす・手で回せる形にする）")
    us = dict(anchor="us", exit_mode="hold")
    chk = {"14日・30分ごと・米国株の終わりに決済（選んだ形）": us,
           "10日の平均で線を作る": dict(us, lb=10), "20日の平均で線を作る": dict(us, lb=20),
           "15分ごとに見る": dict(us, step=3), "60分ごとに見る": dict(us, step=12),
           "翌朝8時20分に決済": dict(us, xbar=280),
           "始まりから30分の時の1回だけ見る・翌朝8時20分に決済": dict(us, last_j=0, xbar=280),
           "始まりから30分・60分の2回だけ見る・翌朝8時20分に決済": dict(us, last_j=1, xbar=280),
           "始まりから2時間までに見る・翌朝8時20分に決済": dict(us, last_j=3, xbar=280)}
    sub = {}
    for k, kw in chk.items():
        t = noise("ETH", X, days, V["ETH"], **kw)
        s1 = XL.strength(t)
        c = X4.csum(t, fx, (0.05, 0.12))
        sub[k] = t
        print(f"    {k[:40]:40s} 年{s1['a']:+5.1f}% 安定度{s1['s']:5.2f}（前半{s1['s1']:5.2f}・後半{s1['s2']:5.2f}） PF{s1['pf']:4.2f} 1日{s1['perday']:.2f}回"
              f" ｜量12%で後半の中央値{c[0.12]['m2']:,.0f}円（なくなった{c[0.12]['ruin2']:.0f}%） ｜候補に足すと安定度{XL.strength(cat(CAND, t))['s']:.2f}")
    # 夜の形（TA03）と同じ日・同じ向きに入る割合
    def key(t):
        return set(zip((t.te - D0).dt.days, t.side))
    kn, ky = key(X5.night("ETH", X, days)), key(T)
    print(f"  夜の形（米国株の始まりから30分のレンジのブレイク）と同じ日に同じ向きで入る割合：YA02の取引の{len(kn & ky) / max(len(ky), 1) * 100:.0f}%")
    ni = X5.night("ETH", X, days)
    am_pm = CAND[~CAND.index.isin(range(len(CAND) - len(ni), len(CAND)))]
    for lab, t in (("朝＋昼＋夜（今の候補）", CAND), ("朝＋昼＋YA02（夜の代わりに）", cat(am_pm, T)),
                   ("朝＋昼＋夜＋YA02", cat(CAND, T)), ("朝＋昼＋夜＋YA02（2回だけ見る・翌朝決済）", cat(CAND, sub["始まりから30分・60分の2回だけ見る・翌朝8時20分に決済"]))):
        s1 = XL.strength(t)
        c = X4.csum(t, fx, (0.05,))[0.05]
        print(f"    {lab:34s} 年{s1['a']:+5.1f}% 安定度{s1['s']:.2f}（前半{s1['s1']:.2f}・後半{s1['s2']:.2f}） 1日{s1['perday']:.2f}回 ｜量5%：前半{c['m1']:,.0f}円・"
              f"後半{c['m2']:,.0f}円（{c['p10']:,.0f}〜{c['p90']:,.0f}）・なくなった{c['ruin2']:.0f}%・落ち込み中央値{c['ddm']:.0f}%・最大{c['ddx']:.0f}%")
    return dict(res=res, bk=bk, j=j, m=m, sub=sub)


# ---------------------------------------------------------------- YB02 清算の連鎖のあとの戻り
def oi_series(cache, coin, n):
    """5分足の番号ごとに、その足が終わった時刻の建玉（枚数）。0以下や、5分で3割を超える飛びは欠けとして前の値でうめない。"""
    m = BF.metrics(cache, coin)["sum_open_interest"].astype(float)
    m = m[m > 0]
    jump = (m / m.shift(1) - 1).abs() > 0.3
    m = m[~(jump & jump.shift(-1, fill_value=False))]          # 1点だけ飛んだ値は外す
    g = pd.date_range(D0, periods=n, freq="5min") + B5          # 足の終わりの時刻
    return m.reindex(g).to_numpy()


def cascade(a, X, oi, theta, k, hold, sides=(1, -1), step=12, delay=1, sl=None):
    """1時間（12本）で建玉が theta 以上減り、値段が ATR×k 以上動いた時に、値段の動きと逆向きに入る。
    step：何本ごとに見るか（12＝毎時0分。LINEで知らせて手で入る形）。delay：見た時刻から何本あとの足の始値で入るか。
    hold：持つ本数（'820' なら次の日本時間8時20分に決済）。sl：損切り（ATRの倍数）。持っている間の合図は見送る。"""
    x = X[a]
    F, A = x["F"], x["atr"]
    O, H, L, C = F["O"], F["H"], F["L"], F["C"]
    n = len(oi)
    i = np.arange(12, n - 300)
    i = i[(i + 1) % step == 0]
    doi = oi[i] / oi[i - 12] - 1
    Ai = A[i // 288]
    dp = (C[i] - C[i - 12]) / Ai
    sig = np.isfinite(doi) & np.isfinite(dp) & (doi <= -theta) & (np.abs(dp) >= k)
    rows, busy = [], -1
    for t in i[sig]:
        side = -int(np.sign(C[t] - C[t - 12]))
        if side not in sides or t + delay <= busy:
            continue
        eb = t + delay
        a_ = A[t // 288]
        xb = (eb // 288) * 288 + 280 if hold == "820" else eb + hold
        if hold == "820" and xb <= eb:
            xb += 288
        e, xp, xe = O[eb], O[xb], xb
        if sl is not None:
            stop = e - side * sl * a_
            for j in range(eb, xb):
                if (side > 0 and L[j] <= stop) or (side < 0 and H[j] >= stop):
                    xp, xe = (min(O[j], stop) if side > 0 else max(O[j], stop)), j + 1
                    break
        rows.append((t // 288, side, eb, xe, e, xp))
        busy = xe
    if not rows:
        return trades(a, x, [], [], [], [], e=[], xp=[])
    d, sd, eb, xb, e, xp = map(np.array, zip(*rows))
    return trades(a, x, d, sd, eb, xb, A=A, e=e, xp=xp)


def yb02(X, days, fx, cache, CAND):
    n = len(X["ETH"]["F"]["O"])
    oi = {a: oi_series(cache, a, n) for a in XL.COINS}
    how = "LINEで知らせて手で成行（毎時0分に見て、5分後に入る）"
    with period("2021-12-01"):
        st0 = XL.strength(CAND)
        print(f"（YB02 は建玉のデータがある2021年12月からで見る。この期間の候補：年{st0['a']:+.1f}%・安定度{st0['s']:.2f}（前半{st0['s1']:.2f}・後半{st0['s2']:.2f}））")
        v = {}
        for th in (0.02, 0.03, 0.05):
            for k in (0.5, 1.0):
                for hd, hn in ((48, "4時間"), (144, "12時間")):
                    v[f"建玉が1時間で{th * 100:g}%以上減り・値段がATR×{k:g}以上動いた後・{hn}持つ"] = (
                        (lambda th=th, k=k, hd=hd: cascade("ETH", X, oi["ETH"], th, k, hd)), how)
        res, bk = X4.item("YB02", "清算の連鎖のあとの戻り（ETH。建玉の急減＋急な値動きの後に逆向き。買い・売りの両方）", v, fx, (0.05,))
        T = res[bk]["T"]
        j = judge(T, fx, f"前半の安定度で選んだ「{bk}」")
        R = X4.rr(T)
        for sd, nm in ((1, "急落の後の買い"), (-1, "急騰の後の売り")):
            r = R[T.side.to_numpy() == sd]
            print(f"    {nm}：{len(r)}回・1回の平均{r.mean() if len(r) else np.nan:+.3f}R・勝率{(r > 0).mean() * 100 if len(r) else np.nan:.0f}%")
        print(f"  候補（朝＋昼＋夜）との日ごとの損益の相関 {corr_daily(CAND, T):+.2f}")
        m = with_cand(CAND, T, fx, "前半で選んだ形")
        # 確かめ
        th, k, hd = next((th, k, hd) for th in (0.02, 0.03, 0.05) for k in (0.5, 1.0) for hd, hn in ((48, "4時間"), (144, "12時間"))
                         if bk.startswith(f"建玉が1時間で{th * 100:g}%以上減り・値段がATR×{k:g}以上") and hn in bk)
        print("\n  確かめ（前半で選んだ形の設定をずらす）")
        chk = {"選んだ形": dict(), "買いだけ（急落の後）": dict(sides=(1,)), "売りだけ（急騰の後）": dict(sides=(-1,)),
               "5分ごとに見てすぐ入る（自動売買）": dict(step=1, delay=1), "毎時0分に見て15分後に入る": dict(delay=3),
               "損切りATR×1": dict(sl=1.0), "翌朝8時20分に決済": dict(hold="820")}
        for kk, kw in chk.items():
            kw = dict(dict(hold=hd), **kw)
            t = cascade("ETH", X, oi["ETH"], th, k, **kw)
            s1 = XL.strength(t)
            print(f"    {kk:26s} {len(t) / XL.YRS:5.1f}回/年 年{s1['a']:+5.2f}% 安定度{s1['s']:5.2f}（前半{s1['s1']:5.2f}・後半{s1['s2']:5.2f}） PF{s1['pf']:4.2f}"
                  f" ｜候補に足すと安定度{XL.strength(cat(CAND, t))['s']:.2f}")
        ts = cascade("SOL", X, oi["SOL"], th, k, hd)
        print(f"  SOLで同じ形（参考）：{len(ts) / XL.YRS:.1f}回/年・年{XL.strength(ts)['a']:+.2f}%・安定度{XL.strength(ts)['s']:.2f}")
    return dict(res=res, bk=bk, j=j, m=m)


# ---------------------------------------------------------------- YE01 寄り付きの「だまし」の逆張り
def uk_summer(days):
    """英国の夏時間（3月の最後の日曜〜10月の最後の日曜）。"""
    y = days.year
    mar = pd.to_datetime([f"{v}-03-31" for v in y])
    octo = pd.to_datetime([f"{v}-10-31" for v in y])
    st = mar - pd.to_timedelta((mar.dayofweek + 1) % 7, unit="D")
    en = octo - pd.to_timedelta((octo.dayofweek + 1) % 7, unit="D")
    return np.asarray((days >= st) & (days < en))


def fakeout(a, X, days, mkt="london", within=6, mode="auto", tp="2R", watch=24, xbar=240):
    """寄り付き（ロンドン8時・ニューヨーク9時半）の前のレンジ（UTC0時〜寄り付き）を、寄り付きから watch 本のうちに抜けたのに、
    within 本のうちに5分足の終値でレンジの中に戻ったら、反対側へ入る（次の足の始値）。損切りは抜けた後の一番先の値段。
    tp：'2R'（損切りまでの幅の2倍）・'range'（レンジの反対側）・None。xbar：決済の足（240＝日本時間5時）。
    mode：'auto'（戻った足で入る）・'fixed'（寄り付きから within 本の時に1回だけ見る。手で回す形）。平日だけ。"""
    x, nd = X[a], X[a]["nd"]
    F, A = x["F"], x["atr"]
    O, H, L, C = F["O"], F["H"], F["L"], F["C"]
    op = np.where(uk_summer(days), 84, 96) if mkt == "london" else np.where(XL.VX.summer(days), 162, 174)
    wk = days.dayofweek.to_numpy() < 5
    rows = []
    for d in np.flatnonzero(wk & np.isfinite(A[:nd])):
        b0, o = d * 288, op[d]
        hi, lo = H[b0:b0 + o].max(), L[b0:b0 + o].min()
        end = b0 + o + watch
        side, ent, ext = 0, -1, np.nan
        if mode == "fixed":
            j1 = b0 + o + within
            hh, ll = H[b0 + o:j1].max(), L[b0 + o:j1].min()
            up, dn = hh > hi, ll < lo
            if up != dn:
                c = C[j1 - 1]
                if up and c < hi:
                    side, ent, ext = -1, j1, hh
                elif dn and c > lo:
                    side, ent, ext = 1, j1, ll
        else:
            for j in range(b0 + o, end):
                up, dn = H[j] > hi, L[j] < lo
                if up and dn:
                    break
                if up or dn:
                    bs = 1 if up else -1
                    ext = H[j] if up else L[j]
                    for m in range(j, min(j + within + 1, b0 + xbar - 1)):
                        ext = max(ext, H[m]) if up else min(ext, L[m])
                        if (up and C[m] < hi) or (dn and C[m] > lo):
                            side, ent = -bs, m + 1
                            break
                    break
        if side == 0:
            continue
        e = O[ent]
        sl = ext
        if (side < 0 and sl <= e) or (side > 0 and sl >= e):
            continue
        risk = abs(e - sl)
        tgt = (e + side * 2 * risk) if tp == "2R" else ((lo if side < 0 else hi) if tp == "range" else np.nan)
        if np.isfinite(tgt) and (tgt - e) * side <= 0:
            tgt = np.nan
        xe, xp = b0 + xbar, O[b0 + xbar]
        for m in range(ent, b0 + xbar):
            if (side < 0 and H[m] >= sl) or (side > 0 and L[m] <= sl):
                xe, xp = m + 1, (max(O[m], sl) if side < 0 else min(O[m], sl))
                break
            if np.isfinite(tgt) and ((side < 0 and L[m] <= tgt) or (side > 0 and H[m] >= tgt)):
                xe, xp = m + 1, (min(O[m], tgt) if side < 0 else max(O[m], tgt))
                break
        rows.append((d, side, ent, xe, e, xp))
    if not rows:
        return trades(a, x, [], [], [], [], e=[], xp=[])
    d, sd, eb, xb, e, xp = map(np.array, zip(*rows))
    return trades(a, x, d, sd, eb, xb, e=e, xp=xp)


def ye01(X, days, fx, CAND):
    v = {"ロンドン・30分以内に戻ったら・利確2R": (dict(mkt="london", within=6), "自動売買"),
         "ロンドン・60分以内に戻ったら・利確2R": (dict(mkt="london", within=12), "自動売買"),
         "ロンドン・30分以内に戻ったら・利確はレンジの反対側": (dict(mkt="london", within=6, tp="range"), "自動売買"),
         "ロンドン・30分以内に戻ったら・利確なし（5時まで）": (dict(mkt="london", within=6, tp=None), "自動売買"),
         "ロンドン・寄り付きから60分の時に1回だけ見る・利確2R": (dict(mkt="london", within=12, mode="fixed"), "決まった時刻（17時台）"),
         "ニューヨーク・30分以内に戻ったら・利確2R": (dict(mkt="ny", within=6), "自動売買"),
         "ニューヨーク・60分以内に戻ったら・利確2R": (dict(mkt="ny", within=12), "自動売買"),
         "ニューヨーク・寄り付きから60分の時に1回だけ見る・利確2R": (dict(mkt="ny", within=12, mode="fixed"), "決まった時刻（夜）")}
    vv = {k: ((lambda kw=kw: fakeout("ETH", X, days, **kw)), how) for k, (kw, how) in v.items()}
    res, bk = X4.item("YE01", "寄り付きの「だまし」の逆張り（ETH。寄り付きの前のレンジを抜けたのに戻ったら反対側へ。平日・日本時間5時に決済）", vv, fx, (0.05,))
    T = res[bk]["T"]
    j = judge(T, fx, f"前半の安定度で選んだ「{bk}」")
    print("  SOLで同じ形（参考）：" + " ／ ".join(f"{k[:12]}…年{XL.strength(fakeout('SOL', X, days, **kw))['a']:+.1f}%"
                                          for k, (kw, _) in list(v.items())[:2] + list(v.items())[5:7]))
    print(f"  候補（朝＋昼＋夜）との日ごとの損益の相関 {corr_daily(CAND, T):+.2f}")
    m = with_cand(CAND, T, fx, "前半で選んだ形")
    kw = v[bk][0]
    t = fakeout("ETH", X, days, **dict(kw, xbar=280))
    s1 = XL.strength(t)
    print(f"  確かめ：同じ形で翌朝8時20分に決済 年{s1['a']:+.2f}%・安定度{s1['s']:.2f}（前半{s1['s1']:.2f}・後半{s1['s2']:.2f}）")
    return dict(res=res, bk=bk, j=j, m=m)


# ---------------------------------------------------------------- YB05 現物か先物か
def flows(cache, a, n):
    """5分足の番号ごとの、現物と先物の売買代金（ドル）と成行の買いの量・出来高。"""
    g5 = pd.date_range(D0, periods=n, freq="5min")
    sp = XL.read(cache, XL.F5[a]).reindex(g5)
    pp = BF.perp(cache, a).reindex(g5)
    f = lambda df, c: np.nan_to_num(df[c].to_numpy().astype(float))  # noqa: E731
    return dict(sq=f(sp, "quote_volume"), pq=f(pp, "quote_volume"), sv=f(sp, "volume"), pv=f(pp, "volume"),
                sb=f(sp, "taker_buy"), pb=f(pp, "taker_buy"))


def winsum(arr, st, ln):
    cs = np.r_[0.0, np.cumsum(arr)]
    return cs[st + ln] - cs[st]


def yb05(X, days, fx, cache, CAND, am, pm, ni):
    n = len(X["ETH"]["F"]["O"])
    fl = flows(cache, "ETH", n)
    nd = X["ETH"]["nd"]
    # 形ごとに、注文を出す時に見える窓（5分足の番号の始まり・本数）を、日ごとに作る
    cyc = np.arange(X["ETH"]["sm"])
    us = np.where(XL.VX.summer(days), 162, 174)
    win = {"朝": (XL.SH + (cyc - 1) * 288, 288, cyc), "昼": (np.arange(nd) * 288, 42, np.arange(nd)),
           "夜": (np.arange(nd) * 288 + us, 6, np.arange(nd))}
    feat = {}
    for form, (st, ln, idx) in win.items():
        okk = st >= 0
        st = np.where(okk, st, 0)
        sq, pq = winsum(fl["sq"], st, ln), winsum(fl["pq"], st, ln)
        share = np.where(sq + pq > 0, sq / np.where(sq + pq > 0, sq + pq, 1), np.nan)
        norm = pd.Series(share).rolling(30, min_periods=20).median().shift(1).to_numpy()
        sv, pv, sb, pb = (winsum(fl[k], st, ln) for k in ("sv", "pv", "sb", "pb"))
        imb_s = np.where(sv > 0, (2 * sb - sv) / np.where(sv > 0, sv, 1), np.nan)
        imb_p = np.where(pv > 0, (2 * pb - pv) / np.where(pv > 0, pv, 1), np.nan)
        feat[form] = dict(share=np.where(okk, share, np.nan), norm=norm, ds=imb_s - imb_p)
    parts = []
    for form, T in (("朝", am), ("昼", pm), ("夜", ni)):
        T = T.copy()
        k = X4.cday(T) if form == "朝" else ((T.te - D0) // DAY).to_numpy()
        f = feat[form]
        k = np.clip(k, 0, len(f["share"]) - 1)
        T["form"], T["hi"] = form, f["share"][k] > f["norm"][k]
        T["lead"] = T.side.to_numpy() * f["ds"][k] > 0
        T["known"] = np.isfinite(f["share"][k]) & np.isfinite(f["norm"][k])
        parts.append(T)
    TT = cat(*parts)
    TT = TT[(TT.te >= XL.START) & (TT.te < XL.END + DAY)]
    TT["R"] = X4.rr(TT)
    print("\n==== YB05 現物か先物か（候補の取引を、注文を出す時に見えている現物と先物の売買で分ける）")
    print(f"  現物の売買代金の割合（ETH・UTCの日ごと）：2021年{np.nanmean(feat['昼']['share'][(days.year == 2021)]) * 100:.0f}%→"
          f"2026年{np.nanmean(feat['昼']['share'][(days.year == 2026)]) * 100:.0f}%（昼の窓）")
    for col, nm in (("hi", "現物の割合がふつう（過去30日の中央値）より多い"), ("lead", "現物の成行の偏りが先物より取引の向きに強い")):
        g = TT[TT.known].groupby(["form", col]).R.agg(回数="size", 勝率=lambda r: (r > 0).mean() * 100, 平均R="mean").round(3)
        print(f"  {nm}か（True）どうか（False）で分けた、1回の平均R\n    " + g.to_string().replace("\n", "\n    "))
        h = TT[TT.known].assign(期間=np.where(TT[TT.known].te < XL.SPLIT, "前半", "後半")).groupby(["期間", col]).R.mean().unstack(col).round(3)
        print("    前半・後半の平均R（3つの形をまとめて）\n    " + h.to_string().replace("\n", "\n    "))

    def filt(fn):
        return lambda: cat(*[T[~T.known | fn(T)] for T in parts])
    MAN = X5.MANUAL
    v = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "現物の割合がふつうより多い時だけ入る": (filt(lambda T: T.hi), MAN),
         "現物の割合がふつうより少ない時だけ入る": (filt(lambda T: ~T.hi), MAN),
         "現物の成行の偏りが取引の向きに先物より強い時だけ": (filt(lambda T: T.lead), MAN),
         "現物の成行の偏りが取引の向きに先物より弱い時だけ": (filt(lambda T: ~T.lead), MAN)}
    res, bk = X4.item("YB05", "現物か先物か：候補の取引を、注文の時の現物・先物の売買で絞る", v, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j)


# ---------------------------------------------------------------- YD01 コインベースの上乗せ
def cb_premium(cache, X, coin):
    """1時間ごとの「コインベース（ドル）÷Binance（USDT）−1」。時刻は足の始まり（その足の終値どうしで比べる）。"""
    import other_data as OD
    cb = OD.coinbase(cache, coin)["close"]
    F = X[coin]["F"]["C"]
    k = ((cb.index - D0) // B5).to_numpy() + 11
    okk = (k >= 0) & (k < len(F))
    bn = pd.Series(np.nan, index=cb.index)
    bn[okk] = F[k[okk]]
    return (cb / bn - 1).dropna()


def prem_at(prem, t, hours=24):
    """時刻 t（UTC）までに終わった直近 hours 本の平均と、その値が過去30日（720本）の中央値より上か。"""
    m = prem.rolling(hours, min_periods=hours // 2).mean()
    rel = m - m.rolling(720, min_periods=360).median().shift(1)
    end = pd.DatetimeIndex(t) - pd.Timedelta(hours=1)          # t の時点で終わっている足は、始まりが t−1時間 以前のもの
    i = m.index.searchsorted(end, side="right") - 1
    ok = i >= 0
    v, r = np.full(len(t), np.nan), np.full(len(t), np.nan)
    v[ok], r[ok] = m.to_numpy()[i[ok]], rel.to_numpy()[i[ok]]
    return v, r


def noon_dir(X, dr):
    """昼の形（UTC0時〜3時半のレンジを、向きの側だけ抜けたら入る。損切りは反対側・利確ATR×2・翌朝8時20分に決済）を、向き dr で。"""
    x, nd = X["ETH"], X["ETH"]["nd"]
    Hm, Lm = x["F"]["H"][:nd * 288].reshape(nd, 288), x["F"]["L"][:nd * 288].reshape(nd, 288)
    hi, lo = Hm[:, :42].max(1), Lm[:, :42].min(1)
    A = x["atr"]
    return X2.day5("ETH", X, np.where(dr > 0, hi, np.nan), np.where(dr < 0, lo, np.nan), lo, hi, hi + 2 * A, lo - 2 * A, 42, 279, 280,
                   np.ones(nd, bool))


def yd01(X, days, fx, cache, CAND, am, pm, ni):
    prem = {c: cb_premium(cache, X, c) for c in ("BTC", "ETH")}
    print("\n==== YD01 コインベースの上乗せ（米国の買いの強さ）")
    for c, p_ in prem.items():
        y = p_[(p_.index >= XL.START)]
        print(f"  {c}：1時間の上乗せの平均{y.mean() * 100:+.3f}%・プラスの時間{(y > 0).mean() * 100:.0f}% ｜年ごとの平均：" +
              " ".join(f"{yy}年{v * 100:+.3f}%" for yy, v in y.groupby(y.index.year).mean().items()))
    x, m = X["ETH"], X["ETH"]["sm"]
    sd = x["s"]
    t0 = C0 + pd.to_timedelta(np.arange(m), unit="D")
    dd = dict(t0=t0, O=sd["dO"][:m], C=sd["dC"][:m], A=sd["atr"][:m])
    v = {}
    for c in ("BTC", "ETH"):
        raw, rel = prem_at(prem[c], t0)
        for nm, sig in ((f"{c}の上乗せ（24時間の平均）がプラスなら買い・マイナスなら売り", np.sign(np.nan_to_num(raw))),
                        (f"{c}の上乗せが過去30日の中央値より上なら買い・下なら売り", np.sign(np.nan_to_num(rel)))):
            v[nm] = ((lambda sig=sig: X5.fund_trades("ETH", dd, sig.astype(int))), "8時20分に成行（1日1回）")
    res0, bk0 = X4.item("YD01", "コインベースの上乗せだけで向きを決める（ETHを8時20分に成行で入り、翌朝8時20分に決済）", v, fx, (0.05,))
    j0 = judge(res0[bk0]["T"], fx, f"前半の安定度で選んだ「{bk0}」")
    print(f"  候補（朝＋昼＋夜）との日ごとの損益の相関 {corr_daily(CAND, res0[bk0]['T']):+.2f}")
    with_cand(CAND, res0[bk0]["T"], fx, "前半で選んだ形")

    # 候補の向きの判定に使う
    nd = x["nd"]
    noon_t = D0 + pd.to_timedelta(np.arange(nd), unit="D") + pd.Timedelta(hours=3, minutes=30)
    pb_raw, pb_rel = prem_at(prem["BTC"], noon_t)
    pe_raw, _ = prem_at(prem["ETH"], noon_t)
    pm_chk = noon_dir(X, x["sdir"])
    same = len(pm_chk) == len(pm) and np.allclose(pm_chk.gross.to_numpy(), pm.gross.to_numpy())
    print(f"  確かめ：向きを入れ替えられる昼の形が、候補の昼と同じ取引か：{same}")
    parts = {"朝": am, "昼": pm, "夜": ni}

    def side_ok(T, form, c, mode):
        tt = X5.decision_time(T, form, days)
        r_, l_ = prem_at(prem[c], tt)
        z = r_ if mode == "raw" else l_
        return ~np.isfinite(z) | (np.sign(z) == T.side.to_numpy())

    def filt(c, mode):
        return lambda: cat(*[T[side_ok(T, f, c, mode)] for f, T in parts.items()])
    MAN = X5.MANUAL
    v = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "昼の向きを、BTCの5日平均からBTCの上乗せ（24時間）に替える": ((lambda: cat(am, noon_dir(X, np.sign(np.nan_to_num(pb_raw))), ni)), MAN),
         "昼の向き：BTCの5日平均と上乗せが同じ向きの日だけ": ((lambda: cat(am, noon_dir(X, np.where(np.sign(np.nan_to_num(pb_raw)) == x["sdir"][:nd], x["sdir"][:nd], 0)), ni)), MAN),
         "朝・昼・夜とも、BTCの上乗せの向きの側だけ入る": (filt("BTC", "raw"), MAN),
         "朝・昼・夜とも、BTCの上乗せ（過去30日の中央値と比べる）の向きの側だけ": (filt("BTC", "rel"), MAN),
         "朝・昼・夜とも、ETHの上乗せの向きの側だけ入る": (filt("ETH", "raw"), MAN)}
    res, bk = X4.item("YD01", "コインベースの上乗せを候補（ETHの朝＋昼＋夜）の向きの判定・絞り込みに使う", v, fx, (0.05,))
    j = judge(res[bk]["T"], fx, f"前半の安定度で選んだ「{bk}」")
    return dict(res=res, bk=bk, j=j, res0=res0, bk0=bk0, j0=j0)


# ---------------------------------------------------------------- 本体
def drop_ids(ids):
    """results.csv から、このグループの今回回す計画IDの行だけを消す。"""
    if not os.path.exists(RG.PATH):
        return 0
    df = pd.read_csv(RG.PATH)
    hit = (df["グループ"] == GROUP) & df["計画ID"].isin(ids)
    df[~hit].to_csv(RG.PATH, index=False)
    return int(hit.sum())


def main(cache, which):
    print(f"（「{GROUP}」の {'・'.join(which)} の古い行を {drop_ids(which)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    X2.BAR = "5分足"
    am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    ni = X5.night("ETH", X, days)
    CAND = cat(am, pm, ni)
    st = XL.strength(CAND)
    print(f"確かめ：候補（朝＋昼＋夜・上下別々）年{st['a']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）")
    out = {}
    if "YA02" in which:
        out["YA02"] = ya02(X, days, fx, cache, CAND)
    if "YB02" in which:
        out["YB02"] = yb02(X, days, fx, cache, CAND)
    if "YE01" in which:
        out["YE01"] = ye01(X, days, fx, CAND)
    if "YB05" in which:
        out["YB05"] = yb05(X, days, fx, cache, CAND, am, pm, ni)
    if "YD01" in which:
        out["YD01"] = yd01(X, days, fx, cache, CAND, am, pm, ni)
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["YA02", "YB02", "YE01", "YB05"])
