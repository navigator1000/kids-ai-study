#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジ（計画書 project/research/ethsol_plan.md）第2回：XC（日中のブレイク）と XF（決済・損切り・利確）。

第1回で一番良かった「朝8時20分に直近24時間の高値・安値へ逆指値（上下それぞれ）」を土台に、決済の工夫を見る。
  XF01 損切り（ATR×0.5・1・1.5）と利確（ATR×1・2・3・なし）、決済は日本時間5時か翌朝8時20分
  XF02 追いかける損切り（ATR×1・1.5）　XF03 時間で決済（2・4・8時間）　XF04 含み益ATR×1で損切りを建値へ
  XF05 半分ずつ利確（半分はATR×1、残りはATR×2かなし）
  XC07 平日だけ・土日だけ　XC08 前日の値幅が直近4・7日で一番狭い日だけ（NR4・NR7）
ほかの時刻のブレイク：XC06 昼12時半（9時〜12時半のレンジ）、XC01 東京の寄り付き、XC02 ロンドンの寄り付き、XC03 ニューヨークを早く決済。
回し方：損切り・利確・翌朝8時20分の決済だけなら「朝の注文だけ」。日本時間5時の決済・時間で決済・追いかける損切り・建値へは、
その時刻の操作か自動売買が要る。
買いのスワップ（Vantage：ETH年35%・SOL年11.67%、金曜は3日分・土日なし）は、スワップの時刻（日本時間7時、夏は6時）をまたいだ取引に入れる。
量・コスト・複利の決まりは第1回（xs1_lab.py）と同じ（SOLは1ロット＝10SOL、往復0.10%は仮）。
結果は results.csv（グループ「計画・ETHSOL第2回」）と ethsol_plan.csv。
使い方: python3 project/tools/xs2_lab.py <キャッシュ（第1回と同じ）>
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt1_lab as DT  # noqa: E402
import dt2_lab as D2  # noqa: E402
import vantage_exit_time as VX  # noqa: E402
import xs1_lab as XL  # noqa: E402
from registry import drop, record  # noqa: E402

GROUP = "計画・ETHSOL第2回"
XL.GROUP = GROUP
COINS, nan, D0, SH = XL.COINS, XL.nan, XL.D0, XL.SH
RISKS = (0.03, 0.05, 0.08, 0.12)


def add_swap(T):
    """スワップの時刻（UTC22時、米国の夏時間は21時）をまたいだ買いに、スワップを引く（その日の曜日の日数分）。"""
    if not len(T):
        return T
    te, tx = pd.DatetimeIndex(T.te), pd.DatetimeIndex(T.tx)
    day = te.normalize()
    roll = day + pd.to_timedelta(np.where(VX.summer(day), 21, 22), unit="h")
    roll = roll.where(roll > te, roll + pd.Timedelta(days=1))
    rate = np.array([XL.SWAP[a] for a in T.coin])
    cross = (T.side.to_numpy() > 0) & (roll < tx)
    T = T.copy()
    T["gross"] = T["gross"] - np.where(cross, XL.SCHED[roll.dayofweek.to_numpy()] * rate * T.e.to_numpy() / T.A.to_numpy(), 0.0)
    return T


@njit
def brk_be(O, H, L, C, P, start, end, xbar, lvl, side, sl, tp, be, ok):
    """片側だけの逆指値（side＝1なら lvl 以上で買い、−1なら lvl 以下で売り）。損切り sl・利確 tp（nanなら置かない）。
    含み益が be（値段の幅、nanなら使わない）に届いたら、次の足から損切りを建値に移す。入った足で損切りにも届いたら損切りを先とみなす。"""
    nd = start.shape[0]
    N = O.shape[0]
    rd = np.empty(nd, np.int64)
    rs = np.empty(nd, np.int64)
    re = np.empty(nd)
    rx = np.empty(nd)
    rb = np.empty(nd, np.int64)
    rxb = np.empty(nd, np.int64)
    nt = 0
    for d in range(nd):
        if not ok[d] or np.isnan(lvl[d]):
            continue
        b0 = d * P
        last = b0 + xbar[d]
        if last > N:
            continue
        k = -1
        e = 0.0
        for j in range(b0 + start[d], min(b0 + end[d], last)):
            if (side == 1 and H[j] >= lvl[d]) or (side == -1 and L[j] <= lvl[d]):
                k = j
                e = max(O[j], lvl[d]) if side == 1 else min(O[j], lvl[d])
                break
        if k < 0:
            continue
        s_ = sl[d]
        moved = False
        x = C[last - 1]
        xb = last - 1
        for j in range(k, last):
            if side == 1:
                if (not np.isnan(s_)) and L[j] <= s_:
                    x = s_ if j == k else min(O[j], s_)
                    xb = j
                    break
                if j > k and (not np.isnan(tp[d])) and H[j] >= tp[d]:
                    x = max(O[j], tp[d])
                    xb = j
                    break
                if (not moved) and (not np.isnan(be[d])) and H[j] >= e + be[d]:
                    s_ = e
                    moved = True
            else:
                if (not np.isnan(s_)) and H[j] >= s_:
                    x = s_ if j == k else max(O[j], s_)
                    xb = j
                    break
                if j > k and (not np.isnan(tp[d])) and L[j] <= tp[d]:
                    x = min(O[j], tp[d])
                    xb = j
                    break
                if (not moved) and (not np.isnan(be[d])) and L[j] <= e - be[d]:
                    s_ = e
                    moved = True
        rd[nt], rs[nt], re[nt], rx[nt], rb[nt], rxb[nt] = d, side, e, x, k, xb
        nt += 1
    return rd[:nt], rs[:nt], re[:nt], rx[:nt], rb[:nt], rxb[:nt]


# ---------------------------------------------------------------- 8時20分の形（直近24時間の高値・安値、上下それぞれ）
def b820(a, x, up, dn, slu, sld, tpu, tpd, ok, xbar=288, trail=None, hold=0, w=1.0):
    S, m = x["S"], x["sm"]
    o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, xbar - 1, np.int64), np.full(m, xbar, np.int64),
                 up, dn, slu, sld, tpu, tpd, nan(m) if trail is None else trail, np.full(m, hold, np.int64), ok & np.isfinite(x["s"]["atr"]))
    T = XL.table(a, x, o, 5, D0 + pd.Timedelta(minutes=5 * SH), x["s"]["atr"])
    T["w"] = T["w"] * w
    return add_swap(T)


def hl820(a, X, sl=1.0, tp=2.0, xbar=288, trail=None, hold=0, mask=None, w=1.0):
    """上下それぞれの逆指値（独立）。sl・tp は ATR の倍数（None なら置かない）。trail は ATR の倍数。"""
    x = X[a]
    s, m = x["s"], x["sm"]
    ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
    A = s["atr"]
    ok = np.isfinite(ph) & (np.ones(m, bool) if mask is None else mask[a])
    tr = None if trail is None else trail * A
    up = b820(a, x, ph, nan(m), ph - sl * A if sl else nan(m), nan(m), ph + tp * A if tp else nan(m), nan(m), ok, xbar, tr, hold, w)
    dn = b820(a, x, nan(m), pl, nan(m), pl + sl * A if sl else nan(m), nan(m), pl - tp * A if tp else nan(m), ok, xbar, tr, hold, w)
    return pd.concat([up, dn], ignore_index=True)


def hl820_be(a, X, sl=1.0, tp=2.0, be=1.0, xbar=288):
    x = X[a]
    s, m = x["s"], x["sm"]
    ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
    A = s["atr"]
    S = x["S"]
    ok = np.isfinite(ph) & np.isfinite(A)
    out = []
    for side, lvl, slv, tpv in ((1, ph, ph - sl * A, ph + tp * A if tp else nan(m)), (-1, pl, pl + sl * A, pl - tp * A if tp else nan(m))):
        o = brk_be(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, xbar - 1, np.int64), np.full(m, xbar, np.int64),
                   lvl, side, slv, tpv, be * A, ok)
        out.append(add_swap(XL.table(a, x, o, 5, D0 + pd.Timedelta(minutes=5 * SH), A)))
    return pd.concat(out, ignore_index=True)


def both(f):
    return pd.concat([f(a) for a in COINS], ignore_index=True)


def cycle_wd(X):
    """8時20分区切りの日の、日本時間の曜日。"""
    m = X["ETH"]["sm"]
    return (D0 + pd.to_timedelta(np.arange(m), unit="D") + pd.Timedelta(hours=23, minutes=20) + pd.Timedelta(hours=9)).dayofweek.to_numpy()


def nr_mask(X, n):
    out = {}
    for a in COINS:
        s = X[a]["s"]
        rg = pd.Series(s["dH"] - s["dL"])
        prev = rg.shift(1)
        out[a] = (prev <= rg.shift(1).rolling(n).min()).to_numpy()
    return out


# ---------------------------------------------------------------- 9時区切り（UTCの日）の形
def day5(a, X, up, dn, slu, sld, tpu, tpd, start, end, xbar, ok, w=None, hold=0):
    x, nd = X[a], X[a]["nd"]
    F = x["F"]
    n = nd * 288
    bc = lambda v: np.broadcast_to(v, (nd,)).astype(np.int64).copy()  # noqa: E731
    o = D2.brk_p(F["O"][:n], F["H"][:n], F["L"][:n], F["C"][:n], 288, bc(start), bc(end), bc(xbar), up, dn, slu, sld, tpu, tpd,
                 nan(nd), bc(hold), ok & np.isfinite(x["atr"]))
    return add_swap(XL.table(a, x, o, 5, D0, x["atr"], w))


def range_brk(a, X, b0, b1, mode, sl, tp, xbar, start=None, hold=0, dirmode=None):
    """5分足の b0〜b1 本目の高値・安値を、その後に抜けたら入る。mode：indep（上下それぞれ）・oco・dir（向きで片側）。
    sl：'range'（レンジの反対側）か ATR の倍数。tp：ATR の倍数か None。"""
    x, nd = X[a], X[a]["nd"]
    Hm, Lm = x["F"]["H"][:nd * 288].reshape(nd, 288), x["F"]["L"][:nd * 288].reshape(nd, 288)
    cols = (np.asarray(b0).reshape(-1, 1) + np.arange(int(np.max(np.asarray(b1) - np.asarray(b0))) + 1)[None, :])
    cols = np.broadcast_to(cols, (nd, cols.shape[1]))
    hi, lo = np.take_along_axis(Hm, cols, 1).max(1), np.take_along_axis(Lm, cols, 1).min(1)
    A = x["atr"]
    st = (np.asarray(b1) + 1) if start is None else start
    slu = lo if sl == "range" else (hi - sl * A if sl else nan(nd))
    sld = hi if sl == "range" else (lo + sl * A if sl else nan(nd))
    tpu, tpd = (hi + tp * A, lo - tp * A) if tp else (nan(nd), nan(nd))
    ok = np.ones(nd, bool)
    if mode == "dir":
        dr = {"BTC": x["sdir"], "own": x["odir"]}[dirmode]
        return day5(a, X, np.where(dr > 0, hi, np.nan), np.where(dr < 0, lo, np.nan), slu, sld, tpu, tpd, st, xbar - 1, xbar, ok, hold=hold)
    if mode == "oco":
        return day5(a, X, hi, lo, slu, sld, tpu, tpd, st, xbar - 1, xbar, ok, hold=hold)
    return pd.concat([day5(a, X, hi, nan(nd), slu, nan(nd), tpu, nan(nd), st, xbar - 1, xbar, ok, hold=hold),
                      day5(a, X, nan(nd), lo, nan(nd), sld, nan(nd), tpd, st, xbar - 1, xbar, ok, hold=hold)], ignore_index=True)


# ---------------------------------------------------------------- 表示・記録
BAR = "5分足"   # 記録する時間足（第3回は形ごとに変える）


def line(pid, name, T, how, bar=None):
    st, st2 = XL.strength(T), XL.strength(T, cm=2.0)
    per = {a: XL.strength(T, coins=(a,)) for a in COINS}
    print(f"  {name:54s} 年{st['a']:+6.1f}% 落込{st['dd']:5.1f}% 安定度{st['s']:5.2f}（前半{st['s1']:5.2f}・後半{st['s2']:5.2f}） PF{st['pf']:4.2f}"
          f" 勝率{st['wr']:3.0f}% 1日{st['perday']:.1f}回 ｜倍のコスト{st2['a']:+.1f}% ｜"
          + " ".join(f"{a}{per[a]['a']:+.1f}%（{per[a]['s']:.2f}・後半{per[a]['s2']:.2f}）" for a in COINS))
    coins = ",".join(a for a in COINS if (T.coin == a).any()) or "ETH,SOL"
    record(グループ=GROUP, 計画ID=pid, 名前=f"{pid} {name}", 銘柄=coins, 時間足=bar or BAR,
           コストの前提="Vantage CFD（ETH往復0.05%・SOL往復0.10%は仮）・買いのスワップ ETH年35%・SOL年11.67%（時刻をまたいだ時）",
           メモ=f"回し方：{how}。前半＝2021〜2023年・後半＝2024年〜。安定度 前半{st['s1']:.2f}・後半{st['s2']:.2f}。PF{st['pf']:.2f}・勝率{st['wr']:.0f}%・"
                f"1日{st['perday']:.2f}回。倍のコストで年{st2['a']:+.2f}%。" + "・".join(f"{a}だけ年{per[a]['a']:+.2f}%（安定度{per[a]['s']:.2f}・後半{per[a]['s2']:.2f}）" for a in COINS),
           **st["r"])
    return dict(T=T, st=st, st2=st2, per=per, how=how)


def run(pid, title, variants):
    print(f"\n==== {pid} {title}")
    res = {}
    for name, (fn, how, *bar) in variants.items():
        res[name] = line(pid, name, fn(), how, *bar)
    bk = max(res, key=lambda k: res[k]["st"]["s1"] if res[k]["st"]["s1"] == res[k]["st"]["s1"] else -9)
    pos = np.mean([v["st"]["a"] > 0 for v in res.values()]) * 100
    print(f"  → 前半の安定度で選ぶと「{bk}」（{len(res)}通り中プラス{pos:.0f}%）")
    return res, bk


def comp_report(label, T, fx):
    print(f"  {label}")
    for r in RISKS:
        R = XL.rolling(T, r, fx)
        a1, a2 = XL.summ(R, XL.H1S), XL.summ(R, XL.H2S)
        h1, h2 = R[R.index < "2023-01-01"], R[R.index >= XL.SPLIT]
        yrs = []
        for y in range(2021, 2027):
            c = XL.compound(T, r, fx, pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y + 1}-01-01"), XL.END + pd.Timedelta(days=1)))
            yrs.append(f"{c['end']:,.0f}{'×' if c['resets'] else ''}")
        print(f"    r={r * 100:3g}%：前半 中央値{a1['med']:>8,.0f}円 なくなった{a1['ruin']:3.0f}% ｜後半 中央値{a2['med']:>8,.0f}円（{a2['p10']:>7,.0f}〜{a2['p90']:>8,.0f}）"
              f"なくなった{a2['ruin']:3.0f}%・10倍{a2['reach']:3.0f}% ｜1年の中の落ち込み 中央値{pd.concat([h1, h2]).mdd.median():.0f}%・最大{pd.concat([h1, h2]).mdd.max():.0f}%"
              f" ｜毎年1月から（2021〜2026年）：" + " ".join(yrs))


def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    us = VX.summer(days)
    uk = DT.uk_summer(days)
    wdj = cycle_wd(X)
    AM, FIXED, AUTO = "朝8時20分の注文だけ（損切り・利確つき、翌朝8時20分に決済）", "決まった時刻の操作か自動売買", "自動売買"
    out = {}
    # XF01 損切りと利確、決済の時刻
    v = {}
    for xb, xl in ((288, "翌朝8時20分"), (248, "日本時間5時")):
        for sl in (0.5, 1.0, 1.5):
            for tp in (1.0, 2.0, 3.0, None):
                v[f"8時20分・損切りATR×{sl:g}・利確{'ATR×' + format(tp, 'g') if tp else 'なし'}・決済{xl}"] = (
                    (lambda sl=sl, tp=tp, xb=xb: both(lambda a: hl820(a, X, sl, tp, xb))), AM if xb == 288 else FIXED)
    out["XF01"] = run("XF01", "朝8時20分の上下の逆指値：損切り・利確・決済の時刻（24通り）", v)
    # XF02 追いかける損切り
    v = {f"8時20分・損切りATR×1・追いかけATR×{tr:g}・利確なし・決済{xl}": ((lambda tr=tr, xb=xb: both(lambda a: hl820(a, X, 1.0, None, xb, trail=tr))), AUTO)
         for tr in (1.0, 1.5) for xb, xl in ((288, "翌朝8時20分"), (248, "日本時間5時"))}
    out["XF02"] = run("XF02", "追いかける損切り", v)
    # XF03 時間で決済
    v = {f"8時20分・損切りATR×1・利確ATR×2・{h // 12}時間で決済": ((lambda h=h: both(lambda a: hl820(a, X, 1.0, 2.0, 288, hold=h))), FIXED)
         for h in (24, 48, 96)}
    out["XF03"] = run("XF03", "入ってから時間で決済", v)
    # XF04 建値へ
    v = {f"8時20分・損切りATR×1・利確{'ATR×' + format(tp, 'g') if tp else 'なし'}・含み益ATR×{be:g}で建値へ": (
        (lambda be=be, tp=tp: both(lambda a: hl820_be(a, X, 1.0, tp, be))), AUTO) for be in (0.5, 1.0) for tp in (2.0, None)}
    out["XF04"] = run("XF04", "損切りを建値に移す（翌朝8時20分に決済）", v)
    # XF05 半分ずつ利確
    v = {f"8時20分・損切りATR×1・半分ATR×1・残り{'ATR×' + format(t2, 'g') if t2 else '利確なし'}": (
        (lambda t2=t2: both(lambda a: pd.concat([hl820(a, X, 1.0, 1.0, 288, w=0.5), hl820(a, X, 1.0, t2, 288, w=0.5)], ignore_index=True))), AM)
         for t2 in (2.0, 3.0, None)}
    out["XF05"] = run("XF05", "半分ずつ利確（2つの注文に分けて予約。翌朝8時20分に決済）", v)
    # XC07 平日・土日
    v = {f"8時20分・損切りATR×1・利確ATR×2・{lab}": ((lambda mk=mk: both(lambda a: hl820(a, X, 1.0, 2.0, 288, mask={c: mk for c in COINS}))), AM)
         for lab, mk in (("平日だけ", wdj < 5), ("土日だけ", wdj >= 5))}
    out["XC07"] = run("XC07", "平日だけ・土日だけ（8時20分の日本時間の曜日）", v)
    # XC08 NR4・NR7
    v = {f"8時20分・損切りATR×1・利確ATR×2・NR{n}の翌日だけ": ((lambda n=n: both(lambda a: hl820(a, X, 1.0, 2.0, 288, mask=nr_mask(X, n)))), AM) for n in (4, 7)}
    out["XC08"] = run("XC08", "前日の値幅が直近で一番狭い日だけ", v)
    # XC06 昼12時半：9時〜12時半のレンジ
    v = {}
    for mode, lab in (("indep", "上下それぞれ"), ("oco", "OCO"), ("dir", "BTCの向き")):
        for sl in ("range", 1.0):
            for tp in (2.0, None):
                for xb, xl in ((280, "翌朝8時20分"), (240, "日本時間5時")):
                    v[f"12時半・{lab}・損切り{'レンジの反対側' if sl == 'range' else 'ATR×1'}・利確{'ATR×2' if tp else 'なし'}・決済{xl}"] = (
                        (lambda mode=mode, sl=sl, tp=tp, xb=xb: both(lambda a: range_brk(a, X, 0, 41, mode, sl, tp, xb, dirmode="BTC"))),
                        "昼12時半の注文だけ（損切り・利確つき）" + ("、翌朝8時20分に決済" if xb == 280 else "、日本時間5時に決済（自動売買）"))
    out["XC06"] = run("XC06", "昼12時半に、9時〜12時半のレンジへ逆指値（24通り）", v)
    # XC01 東京の寄り付き
    v = {f"東京9時から{n * 5}分・上下それぞれ・損切り{'レンジの反対側' if sl else 'なし'}・日本時間5時に決済": (
        (lambda n=n, sl=sl: both(lambda a: range_brk(a, X, 0, n - 1, "indep", "range" if sl else None, None, 240))), FIXED)
         for n in (6, 12) for sl in (True, False)}
    out["XC01"] = run("XC01", "東京の寄り付き（9時）のレンジ", v)
    # XC02 ロンドンの寄り付き（英国の夏時間は UTC7時、冬は8時）
    s0 = np.where(uk, 84, 96)
    v = {f"ロンドン30分・上下それぞれ・損切りレンジの反対側・決済{xl}": (
        (lambda xb=xb: both(lambda a: range_brk(a, X, s0, s0 + 5, "indep", "range", None, xb))), FIXED)
         for xb, xl in ((np.where(us, 240, 252), "米国株の終わり"), (240, "日本時間5時"))}
    out["XC02"] = run("XC02", "ロンドンの寄り付きのレンジ", v)
    # XC03 ニューヨークを早く決済
    s0n, xbn = np.where(us, 162, 174), np.where(us, 240, 252)
    wk = {a: days.dayofweek.to_numpy() < 5 for a in COINS}
    def ny(a, hold):
        x = X[a]
        nd = x["nd"]
        T = range_brk(a, X, s0n, s0n + 5, "oco", "range", None, xbn, hold=hold)
        return T[np.asarray(wk[a])[pd.DatetimeIndex(T.te).normalize().map(lambda t: (t - D0).days).to_numpy().clip(0, nd - 1)]]
    v = {f"ニューヨーク30分・{lab}・平日だけ": ((lambda h=h: both(lambda a: ny(a, h))), FIXED) for h, lab in ((24, "2時間で決済"), (48, "4時間で決済"), (0, "米国株の終わりに決済（TA03）"))}
    out["XC03"] = run("XC03", "ニューヨークの寄り付きのレンジを早く決済", v)

    # 複利：手で回せる形（朝・昼の注文だけ）から、前半の安定度で一番良いもの
    print("\n==== 複利（5,000円・500円でやり直し）：朝・昼の注文だけで回せる形")
    manual = {k: v for pid in ("XF01", "XF05", "XC07", "XC08", "XC06") for k, v in out[pid][0].items() if v["how"].startswith(("朝", "昼")) and "自動売買" not in v["how"]}
    top = sorted(manual, key=lambda k: -(manual[k]["st"]["s1"] if manual[k]["st"]["s1"] == manual[k]["st"]["s1"] else -9))[:3]
    for k in top:
        T = manual[k]["T"]
        st = manual[k]["st"]
        print(f"\n  ・{k}（安定度{st['s']:.2f}・前半{st['s1']:.2f}・後半{st['s2']:.2f}）")
        comp_report("ETHだけ", T[T.coin == "ETH"], fx)
        comp_report("ETH＋SOL", T, fx)
    base = out["XF01"][0]["8時20分・損切りATR×1・利確ATR×2・決済翌朝8時20分"]
    print("\n  ・比べる相手：第1回の形（8時20分・損切りATR×1・利確ATR×2・翌朝8時20分に決済）")
    comp_report("ETHだけ", base["T"][base["T"].coin == "ETH"], fx)
    # XH02（一部）：朝8時20分と昼12時半の形を、ETHだけで一緒に回す（1日0〜3回）
    print("\n==== XH02（一部）朝8時20分の形＋昼12時半の形（どちらもETHだけ・翌朝8時20分に決済）")
    am = hl820("ETH", X, 1.0, 2.0, 288)
    pm = range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    a, b = XL.daily_pnl(am, coins=("ETH",)), XL.daily_pnl(pm, coins=("ETH",))
    print(f"  月の損益の相関：{a.resample('ME').sum().corr(b.resample('ME').sum()):+.2f}")
    combo = pd.concat([am, pm], ignore_index=True)
    st = XL.strength(combo, coins=("ETH",))
    print(f"  ETHだけ：年{st['a']:+.1f}% 落込{st['dd']:.1f}% 安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}） PF{st['pf']:.2f} 1日{st['perday']:.2f}回")
    record(グループ=GROUP, 計画ID="XH02", 名前="XH02 朝8時20分（直近24時間の高値・安値、上下それぞれ）＋昼12時半（BTCの向きに9時〜12時半のレンジ）・ETHだけ", 銘柄="ETH",
           時間足="5分足", コストの前提="Vantage CFD（ETH往復0.05%）・買いのスワップ年35%（時刻をまたいだ時）",
           メモ=f"どちらも翌朝8時20分に決済。前半＝2021〜2023年・後半＝2024年〜。安定度 前半{st['s1']:.2f}・後半{st['s2']:.2f}。PF{st['pf']:.2f}・1日{st['perday']:.2f}回",
           **st["r"])
    comp_report("ETHだけ（8時20分＋12時半）", combo, fx)
    return out


if __name__ == "__main__":
    main(sys.argv[1])
