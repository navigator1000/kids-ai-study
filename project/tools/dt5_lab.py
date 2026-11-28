#!/usr/bin/env python3
"""デイトレードの計画書（project/research/daytrade_plan.md）第5回：残りの「低」34件。

  TA07 6時間ごとの値幅ブレイク／TA08 S1を朝5時に決済／TA10 1時間足のはらみ足のブレイク／TA12 キリ番のブレイク／TA13 週の始まりのレンジ
  TB03 米国株の終わり前の1時間／TB06 曜日×時間帯の168マス（コスト込み）／TB07 月曜の朝（週末の動きの後）／TB09 昼休み（12〜13時）
  TC05 MACD（15分足）／TC08 一目均衡表（1時間足）／TC09 パラボリックSAR（15分足）／TC10 ADXが強い時だけ（1時間足）／TC11 同じ向きの足が続いた後
  TD04 ボリンジャーバンドの逆張り（15分足）／TD05 前日の高値・安値での反発／TD07 週末の動きの戻し／TD08 キリ番での反発
  TE03 時間帯ごとの値動きに合わせた量／TF01〜TF06 短い足の形（包み足・長いヒゲ・3本の反転・アウトサイドバー・フラッグ・窓）
  TG04 出来高の少ない時間は休む／TG06 取引回数の急増の後／TG07 上げと下げの出来高の偏り
  TH04 ETHが先に動いた時のBTC／TH05 ほかの銘柄が先に動いた時／TJ07 米国株の時間だけ（現物ETFの前後も）
  TK04 損切りを建値に移す／TK05 半分ずつ利確／TK07 損切りで反対に入り直す（TA03）／TL03 1日の取引回数の上限／TL05 勝った翌日は量を減らす
  決済・量の工夫（TE03・TG04・TK・TL）は、第4回の最後の形（TA03・TD01・TG05）に当てはめる。
共通の決まりは第1回（dt1_lab.py）と同じ。結果は results.csv（グループ「計画・デイトレ第5回」）と daytrade_plan.csv。
使い方: python3 project/tools/dt5_lab.py <キャッシュ（BTC_15m_vol.csv・ETH_15m_vol.csv・BTC_5m.csv・ETH_5m.csv・BTC_15m.csv・ETH_15m.csv・ほかの銘柄の _15m.csv）> [項目]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt1_lab as DT  # noqa: E402
import dt2_lab as D2  # noqa: E402
import dt3_lab as D3  # noqa: E402
import dt4_lab as D4  # noqa: E402
import more_methods_lab as MM  # noqa: E402
import round1_lab as R1  # noqa: E402
import round6_lab as R6  # noqa: E402
import round7_lab as R7  # noqa: E402
import vantage_exit_time as VX  # noqa: E402
from registry import drop  # noqa: E402

warnings.filterwarnings("ignore")
GROUP = "計画・デイトレ第5回"
DT.GROUP = GROUP
COINS, DAY, END, COST = DT.COINS, DT.DAY, DT.END, DT.COST
run = D2.run
NAN = None


# ---------------------------------------------------------------- 共通
def sigt(ctx, a, sig, H, mask=None, tpk=0.0, win=None):
    return D3.sig_trades(ctx, a, sig, H, mask, tpk=tpk, win=win)


def hourly(x):
    """15分足を1時間足に（1日24本、日本時間9時から）。"""
    n = len(x["C"]) // 4
    O = x["O"][:n * 4].reshape(n, 4)[:, 0]
    H = x["H"][:n * 4].reshape(n, 4).max(1)
    L = x["L"][:n * 4].reshape(n, 4).min(1)
    C = x["C"][:n * 4].reshape(n, 4)[:, -1]
    return O, H, L, C


def hour_sig_to_15m(x, sh):
    """1時間足の終値で出た合図（+1・−1）を、その時間の最後の15分足に置く。"""
    sig = np.zeros(len(x["C"]))
    sig[3::4][:len(sh)] = sh
    return sig


def hour_pos(x, ph):
    """1時間ごとの建玉（前の1時間の終わりで決めた値）を15分足に広げる。"""
    p = np.r_[0.0, np.asarray(ph, float)[:-1]]
    return np.repeat(p, 4)[:len(x["C"])]


def finals(ctx):
    """第4回の最後の形（TA03：もう一方の確認・平日だけ、TD01：1日全敗で2倍、TG05：利確ATR×1）の取引の一覧。"""
    nd = len(ctx["idx"])
    ta = D4.ta03_tl(ctx, confirm=True, weekday=True)
    td = {a: D4.doubled(D4.tl_sig(ctx, a, D4.td01_sig(ctx["X"][a]), 16), nd, 1, 2.0) for a in COINS}
    tg = {a: D4.tl_sig(ctx, a, D4.tg05_sig(ctx["X"][a]), 16, 1.0) for a in COINS}
    return {"TA03": ta, "TD01": td, "TG05": tg}


def entry_bar15(t):
    return t["eb"] // t["f"]


# ---------------------------------------------------------------- 逆張りの指値（上の値段で売り・下の値段で買い）
@njit
def fade_engine(O, H, L, C, start, end, xbar, up, dn, slu, sld, tpu, tpd, ok):
    """日ごとに、start〜end 本目の間で up に届いたら売り（指値）、dn に届いたら買い（先に届いた方）。同じ足で両方なら見送り。
    損切り（売りは slu、買いは sld）・利確（売りは tpu、買いは tpd）。約定した足で損切りにも届いていたら損切りを先とみなす。決済は xbar 本目の始まり。"""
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
        if not ok[d]:
            continue
        b0 = d * 96
        last = b0 + xbar[d]
        if last > N:
            continue
        k = -1
        side = 0
        e = 0.0
        for j in range(b0 + start[d], min(b0 + end[d], last)):
            u = (not np.isnan(up[d])) and H[j] >= up[d]
            v = (not np.isnan(dn[d])) and L[j] <= dn[d]
            if u and v:
                break
            if u:
                k, side, e = j, -1, max(O[j], up[d])
                break
            if v:
                k, side, e = j, 1, min(O[j], dn[d])
                break
        if k < 0:
            continue
        sl = slu[d] if side == -1 else sld[d]
        tp = tpu[d] if side == -1 else tpd[d]
        x = C[last - 1]
        xb = last - 1
        for j in range(k, last):
            if side == 1:
                if (not np.isnan(sl)) and L[j] <= sl:
                    x = sl if j == k else min(O[j], sl)
                    xb = j
                    break
                if j > k and (not np.isnan(tp)) and H[j] >= tp:
                    x = max(O[j], tp)
                    xb = j
                    break
            else:
                if (not np.isnan(sl)) and H[j] >= sl:
                    x = sl if j == k else max(O[j], sl)
                    xb = j
                    break
                if j > k and (not np.isnan(tp)) and L[j] <= tp:
                    x = min(O[j], tp)
                    xb = j
                    break
        rd[nt], rs[nt], re[nt], rx[nt], rb[nt], rxb[nt] = d, side, e, x, k, xb
        nt += 1
    return rd[:nt], rs[:nt], re[:nt], rx[:nt], rb[:nt], rxb[:nt]


def fade(x, a, start, end, xbar, up, dn, slu=None, sld=None, tpu=None, tpd=None, mask=None):
    nd = x["nd"]
    nan = np.full(nd, np.nan)
    f = lambda v: np.asarray(nan if v is None else v, float)
    as_i = lambda v: np.asarray(np.broadcast_to(v, (nd,)), np.int64)
    ok = np.isfinite(x["atr"]) & (np.ones(nd, bool) if mask is None else np.asarray(mask))
    d, s, e, xp, eb, xb = fade_engine(x["O"], x["H"], x["L"], x["C"], as_i(start), as_i(end), as_i(xbar), f(up), f(dn), f(slu), f(sld),
                                      f(tpu), f(tpd), ok)
    return DT.res_trades(x, a, d, s, e, xp, np.ones(len(d)), eb, xb)


# ---------------------------------------------------------------- TA03 の決済の工夫（5分足）
@njit
def ta03_x(O, H, L, C, start, end, xbar, up, dn, ok, be, tp1, rev):
    """TA03（5分足）：上下の逆指値の先に約定、損切りはレンジの反対側、米国株の終わりに決済。
    be：含み益がこの幅に届いたら損切りを建値へ（nan なら使わない）。tp1：この幅で半分を利確（nan なら使わない）。
    rev：損切りに届いたら、その値段で反対向きに入り直す（損切りは元の入った値段）。返り値は1本ずつの取引（量の重みつき）。"""
    nd = start.shape[0]
    N = O.shape[0]
    cap = nd * 3
    rd = np.empty(cap, np.int64)
    rs = np.empty(cap, np.int64)
    re = np.empty(cap)
    rx = np.empty(cap)
    rb = np.empty(cap, np.int64)
    rxb = np.empty(cap, np.int64)
    rw = np.empty(cap)
    nt = 0
    for d in range(nd):
        if not ok[d]:
            continue
        b0 = d * 288
        last = b0 + xbar[d]
        if last > N:
            continue
        k = -1
        side = 0
        e = 0.0
        for j in range(b0 + start[d], min(b0 + end[d], last)):
            u = H[j] >= up[d]
            v = L[j] <= dn[d]
            if u and v:
                break
            if u:
                k, side, e = j, 1, max(O[j], up[d])
                break
            if v:
                k, side, e = j, -1, min(O[j], dn[d])
                break
        if k < 0:
            continue
        legs = 0
        e0 = 0.0
        while legs < 2:
            legs += 1
            if legs == 1:
                sl = dn[d] if side == 1 else up[d]
            else:
                sl = e0
            x = C[last - 1]
            xb = last - 1
            half = False
            hx = 0.0
            hb = 0
            moved = False
            hit_sl = False
            for j in range(k, last):
                if side == 1:
                    if L[j] <= sl:
                        x = sl if j == k else min(O[j], sl)
                        xb = j
                        hit_sl = not moved
                        break
                    if j > k:
                        if (not half) and (not np.isnan(tp1[d])) and H[j] >= e + tp1[d]:
                            half, hx, hb = True, max(O[j], e + tp1[d]), j
                        if (not moved) and (not np.isnan(be[d])) and H[j] >= e + be[d]:
                            sl = max(sl, e)
                            moved = True
                else:
                    if H[j] >= sl:
                        x = sl if j == k else max(O[j], sl)
                        xb = j
                        hit_sl = not moved
                        break
                    if j > k:
                        if (not half) and (not np.isnan(tp1[d])) and L[j] <= e - tp1[d]:
                            half, hx, hb = True, min(O[j], e - tp1[d]), j
                        if (not moved) and (not np.isnan(be[d])) and L[j] <= e - be[d]:
                            sl = min(sl, e)
                            moved = True
            if half:
                rd[nt], rs[nt], re[nt], rx[nt], rb[nt], rxb[nt], rw[nt] = d, side, e, hx, k, hb, 0.5
                nt += 1
                rd[nt], rs[nt], re[nt], rx[nt], rb[nt], rxb[nt], rw[nt] = d, side, e, x, k, xb, 0.5
                nt += 1
            else:
                rd[nt], rs[nt], re[nt], rx[nt], rb[nt], rxb[nt], rw[nt] = d, side, e, x, k, xb, 1.0
                nt += 1
            if rev and legs == 1 and hit_sl and xb < last - 1:
                e0 = e
                side = -side
                e = x
                k = xb
                continue
            break
    return rd[:nt], rs[:nt], re[:nt], rx[:nt], rb[:nt], rxb[:nt], rw[:nt]


def ta03_variant(ctx, be=None, tp1=None, rev=False):
    """TA03 の最後の形（もう一方の確認・平日だけ）に、決済の工夫を足す。確認は1本目の取引で判定。"""
    X, X5, us = ctx["X"], ctx["X5"], ctx["us"]
    nd = len(ctx["idx"])
    s0, xb = np.where(us, 162, 174), np.where(us, 240, 252)
    wd = ctx["idx"].dayofweek.to_numpy()
    raw = {}
    for a in COINS:
        x5, x = X5[a], X[a]
        Hm, Lm = x5["H"].reshape(nd, 288), x5["L"].reshape(nd, 288)
        cols = s0[:, None] + np.arange(6)[None, :]
        hi, lo = np.take_along_axis(Hm, cols, 1).max(1), np.take_along_axis(Lm, cols, 1).min(1)
        A = x["atr"]
        bev = np.full(nd, np.nan) if be is None else be * A
        tpv = np.full(nd, np.nan) if tp1 is None else tp1 * A
        raw[a] = ta03_x(x5["O"], x5["H"], x5["L"], x5["C"], (s0 + 6).astype(np.int64), (xb - 1).astype(np.int64), xb.astype(np.int64),
                        hi, lo, np.isfinite(A) & (wd < 5), bev, tpv, rev)
    out = {}
    for a in COINS:
        d, s, e, xp, eb, xbb, w = raw[a]
        o = raw["ETH" if a == "BTC" else "BTC"]
        first = np.full(nd, 10 ** 9)
        side = np.zeros(nd)
        od, os_, oeb = o[0], o[1], o[4]
        firsts = np.r_[True, od[1:] != od[:-1]] if len(od) else np.zeros(0, bool)
        first[od[firsts]] = oeb[firsts] - od[firsts] * 288
        side[od[firsts]] = os_[firsts]
        mine_first = np.r_[True, d[1:] != d[:-1]] if len(d) else np.zeros(0, bool)
        fs = np.zeros(len(d))
        fe = np.zeros(len(d), np.int64)
        idxf = np.flatnonzero(mine_first)
        grp = np.cumsum(mine_first) - 1
        fs = s[idxf][grp] if len(d) else fs
        fe = eb[idxf][grp] if len(d) else fe
        k = (side[d] == fs) & (first[d] <= fe - d * 288)
        out[a] = DT.res_trades(X[a], a, d[k], s[k], e[k], xp[k], w[k], eb[k] // 3, xbb[k] // 3)
    return out


# ---------------------------------------------------------------- 各項目
def sec_ta(ctx):
    X = ctx["X"]
    v = {}
    for k in (0.5, 0.8):
        for own in (True, False):
            def fn(mask, k=k, own=own):
                out = {}
                for a in COINS:
                    x = X[a]
                    M = x["M"]
                    nd = x["nd"]
                    P = 24
                    hs = [M["H"][:, i * P:(i + 1) * P].max(1) for i in range(4)]
                    ls = [M["L"][:, i * P:(i + 1) * P].min(1) for i in range(4)]
                    os_ = [M["O"][:, i * P] for i in range(4)]
                    cl = np.column_stack([M["C"][:, (i + 1) * P - 1] for i in range(4)]).ravel()
                    ma = pd.Series(cl).rolling(5).mean().shift(1).to_numpy().reshape(nd, 4)
                    rs = []
                    for i in range(4):
                        rng = (hs[i - 1] - ls[i - 1]) if i else np.r_[np.nan, (hs[3] - ls[3])[:-1]]
                        dr = np.sign(os_[i] - ma[:, i]) if own else x["sdir"]
                        up = np.where(dr > 0, os_[i] + k * rng, np.nan)
                        dn = np.where(dr < 0, os_[i] - k * rng, np.nan)
                        rs.append(DT.brk(x, a, i * P, (i + 1) * P - 1, (i + 1) * P, up, dn, ws=0.5, mask=None if mask is None else mask[a]))
                    out[a] = D2.merge(*rs)
                return out
            v[f"k={k}・向きは{'6時間の5本平均' if own else 'S1の向き'}"] = fn
    run(ctx, "TA07", "値幅ブレイクを6時間ごとに（9・15・21・3時に区切る。売りは半分の量）", v)
    v = {}
    for xb, xl in ((80, "翌5時"), (96, "翌9時")):
        def fn(mask, xb=xb):
            out = {}
            for a in COINS:
                x = X[a]
                up = np.where(x["sdir"] > 0, x["dO"] + 0.8 * x["rng"], np.nan)
                dn = np.where(x["sdir"] < 0, x["dO"] - 0.8 * x["rng"], np.nan)
                m = x["q"] & (True if mask is None else np.asarray(mask[a]))
                out[a] = DT.brk(x, a, 0, min(92, xb - 1), xb, up, dn, ws=0.5, mask=m)
            return out
        v[f"S1・決済{xl}"] = fn
    run(ctx, "TA08", "S1（静かな日の値幅ブレイク）を、スワップの前（翌5時）に決済する", v)
    v = {}
    for valid in (4, 8):
        for hold in (8, 16):
            def fn(mask, valid=valid, hold=hold):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H, L, C = hourly(x)
                    inside = np.r_[False, (H[1:] < H[:-1]) & (L[1:] > L[:-1])]
                    setup = hour_sig_to_15m(x, inside.astype(float)) > 0
                    up = np.repeat(H, 4)[:len(x["C"])]
                    dn = np.repeat(L, 4)[:len(x["C"])]
                    w = DT.window(x) & DT.day_mask(x, None if mask is None else mask[a])
                    s_, e, xp, eb, xb = D2.setup_engine(x["O"], x["H"], x["L"], x["C"], setup, up, dn, dn, up, valid, hold, w)
                    out[a] = DT.res_trades(x, a, x["bd"][eb], s_, e, xp, np.ones(len(e)), eb, xb)
                return out
            v[f"注文は{valid * 0.25:g}時間・持つのは{hold * 0.25:g}時間まで"] = fn
    run(ctx, "TA10", "1時間足がはらみ足になったら、その高値・安値に逆指値（損切りは反対側）", v)

    def step_of(p):
        return 10.0 ** (np.floor(np.log10(p)) - 1)
    v = {}
    for H in (4, 16):
        for filt in (False, True):
            def fn(mask, H=H, filt=filt):
                out = {}
                for a in COINS:
                    x = X[a]
                    C = x["C"]
                    pc = np.r_[C[0], C[:-1]]
                    st = step_of(pc)
                    lvl_up = np.ceil(pc / st) * st
                    lvl_dn = np.floor(pc / st) * st
                    sig = np.where(C > lvl_up, 1.0, np.where(C < lvl_dn, -1.0, 0.0))
                    sig = np.where(pc == lvl_up, 0.0, sig)
                    if filt:
                        sig = np.where(sig * x["sdir"][x["bd"]] > 0, sig, 0.0)
                    out[a] = sigt(ctx, a, sig, H, mask)
                return out
            v[f"キリ番を終値で抜けたら・{H * 0.25:g}時間・{'S1の向き' if filt else '絞りなし'}"] = fn
    run(ctx, "TA12", "キリ番（BTCは1,000ドル、ETHは100ドル。安い時は1けた下）を終値で抜けたらその向き", v)
    v = {}
    for rl in (8, 16):
        for sl in (True, False):
            def fn(mask, rl=rl, sl=sl):
                out = {}
                for a in COINS:
                    x = X[a]
                    mon = x["wd"] == 0
                    hi, lo = x["M"]["H"][:, :rl].max(1), x["M"]["L"][:, :rl].min(1)
                    m = mon & (True if mask is None else np.asarray(mask[a]))
                    out[a] = DT.brk(x, a, rl, END - 1, END, hi, lo, lo if sl else NAN, hi if sl else NAN, mask=m)
                return out
            v[f"月曜の最初の{rl * 0.25:g}時間・損切り{'あり' if sl else 'なし'}"] = fn
    run(ctx, "TA13", "月曜（日本時間9時〜）の最初の数時間のレンジを、その後に抜けたらその向き（翌5時に決済）", v)


def sec_tb(ctx):
    X, idx = ctx["X"], ctx["idx"]
    wd = idx.dayofweek.to_numpy()
    v = {}
    for kind in ("買い", "売り", "米国株の時間の向き", "米国株の時間の逆"):
        def fn(mask, kind=kind):
            out = {}
            us = ctx["us"]
            for a in COINS:
                x = X[a]
                P = np.zeros((x["nd"], DAY))
                o = np.where(us, 54, 58)
                if kind in ("買い", "売り"):
                    P[:, 76:80] = 1.0 if kind == "買い" else -1.0
                else:
                    mv = np.sign(x["M"]["C"][:, 75] - x["M"]["O"][np.arange(x["nd"]), o])
                    P[:, 76:80] = (mv * (1 if kind.endswith("向き") else -1))[:, None]
                P *= (wd < 5)[:, None]
                if mask is not None:
                    P *= np.asarray(mask[a])[:, None]
                out[a] = DT.res_pos(x, a, np.nan_to_num(P).ravel() * np.isfinite(x["atr"][x["bd"]]))
            return out
        v[f"平日の4〜5時・{kind}"] = fn
    run(ctx, "TB03", "米国株の終わり前の1時間（日本時間4〜5時）", v)
    # TB06：曜日×時間帯（168マス）の平均を前半で調べ、上位・下位のマスだけ後半も売買する
    v = {}
    for top in (5, 10, 20):
        def fn(mask, top=top):
            out = {}
            for a in COINS:
                x = X[a]
                C = x["C"]
                hr = np.r_[np.nan, np.diff(np.log(C[3::4]))]
                nh = len(hr)
                hday = np.arange(nh) // 24
                cell = wd[np.clip(hday, 0, len(wd) - 1)] * 24 + np.arange(nh) % 24
                h1 = np.asarray(idx[np.clip(hday, 0, len(idx) - 1)] < pd.Timestamp("2023-01-01")) & np.asarray(idx[np.clip(hday, 0, len(idx) - 1)] >= MM.START)
                mean = pd.Series(hr[h1]).groupby(cell[h1]).mean()
                best, worst = mean.nlargest(top).index, mean.nsmallest(top).index
                ph = np.where(np.isin(cell, best), 1.0, np.where(np.isin(cell, worst), -1.0, 0.0))
                pos = np.repeat(ph, 4)[:len(C)]
                out[a] = DT.res_pos(x, a, pos * np.isfinite(x["atr"][x["bd"]]) * DT.day_mask(x, None if mask is None else mask[a]))
            return out
        v[f"前半の上位・下位{top}マス"] = fn
    run(ctx, "TB06", "曜日×時間帯の168マス：前半の平均の上位マスで買い・下位マスで売り（後半が確かめ）", v)
    v = {}
    for fol in (True, False):
        for H, hl in ((32, "8時間"), (80, "翌5時まで")):
            def fn(mask, fol=fol, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    P = np.zeros((x["nd"], DAY))
                    for d in np.flatnonzero(wd == 0):
                        if d < 2:
                            continue
                        mv = np.sign(x["dO"][d] - x["dO"][d - 2])
                        if mask is not None and not mask[a][d]:
                            continue
                        P[d, 0:H] = mv * (1 if fol else -1)
                    out[a] = DT.res_pos(x, a, np.nan_to_num(P).ravel() * np.isfinite(x["atr"][x["bd"]]))
                return out
            v[f"週末の動きの{'向き' if fol else '逆'}・{hl}"] = fn
    run(ctx, "TB07", "月曜の朝：週末（土曜9時〜月曜9時）の動きの向き・逆に、月曜9時から", v, family=lambda k: k.split("・")[0])
    v = {}
    for kind in ("買い", "売り", "午前の向き", "午前の逆"):
        def fn(mask, kind=kind):
            out = {}
            for a in COINS:
                x = X[a]
                P = np.zeros((x["nd"], DAY))
                if kind in ("買い", "売り"):
                    P[:, 12:16] = 1.0 if kind == "買い" else -1.0
                else:
                    mv = np.sign(x["M"]["C"][:, 11] - x["prevC"])
                    P[:, 12:16] = (mv * (1 if kind.endswith("向き") else -1))[:, None]
                if mask is not None:
                    P *= np.asarray(mask[a])[:, None]
                out[a] = DT.res_pos(x, a, np.nan_to_num(P).ravel() * np.isfinite(x["atr"][x["bd"]]))
            return out
        v[f"12〜13時・{kind}"] = fn
    run(ctx, "TB09", "昼休み（日本時間12〜13時）", v)


def sec_tc(ctx):
    X = ctx["X"]

    def finish(x, a, pos, filt, lo, mask):
        if filt:
            s = x["sdir"][x["bd"]]
            pos = np.where(pos * s > 0, pos, 0.0)
        if lo:
            pos = np.clip(pos, 0, None)
        return DT.res_pos(x, a, pos * DT.window(x) * DT.day_mask(x, None if mask is None else mask[a]))
    v = {}
    for filt in (False, True):
        for lo in (False, True):
            def fn(mask, filt=filt, lo=lo):
                out = {}
                for a in COINS:
                    x = X[a]
                    m = R6.ema(x["C"], 12) - R6.ema(x["C"], 26)
                    sgn = np.sign(m - R6.ema(m, 9))
                    out[a] = finish(x, a, np.r_[0.0, sgn[:-1]], filt, lo, mask)
                return out
            v[f"MACD・{'S1の向き' if filt else '絞りなし'}・{'買いだけ' if lo else '買い＋売り'}"] = fn
    run(ctx, "TC05", "15分足のMACDが合図線の上なら買い・下なら売り（9時〜翌5時）", v)
    v = {}
    for filt in (False, True):
        for lo in (False, True):
            def fn(mask, filt=filt, lo=lo):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H, L, C = hourly(x)
                    hh = lambda n: pd.Series(H).rolling(n).max().to_numpy()
                    ll = lambda n: pd.Series(L).rolling(n).min().to_numpy()
                    ten, kij = (hh(9) + ll(9)) / 2, (hh(26) + ll(26)) / 2
                    sa = np.r_[np.full(26, np.nan), ((ten + kij) / 2)[:-26]]
                    sb = np.r_[np.full(26, np.nan), ((hh(52) + ll(52)) / 2)[:-26]]
                    top, bot = np.fmax(sa, sb), np.fmin(sa, sb)
                    with np.errstate(invalid="ignore"):
                        ph = np.where((C > top) & (ten > kij), 1.0, np.where((C < bot) & (ten < kij), -1.0, 0.0))
                    out[a] = finish(x, a, hour_pos(x, ph), filt, lo, mask)
                return out
            v[f"一目・{'S1の向き' if filt else '絞りなし'}・{'買いだけ' if lo else '買い＋売り'}"] = fn
    run(ctx, "TC08", "1時間足の一目均衡表（雲の上で転換線が基準線の上なら買い、雲の下で逆なら売り）", v)
    v = {}
    for filt in (False, True):
        for lo in (False, True):
            def fn(mask, filt=filt, lo=lo):
                out = {}
                for a in COINS:
                    x = X[a]
                    dr = R6.psar_dir(x["H"], x["L"], 0.02, 0.2)
                    out[a] = finish(x, a, np.r_[0.0, np.asarray(dr, float)[:-1]], filt, lo, mask)
                return out
            v[f"SAR・{'S1の向き' if filt else '絞りなし'}・{'買いだけ' if lo else '買い＋売り'}"] = fn
    run(ctx, "TC09", "15分足のパラボリックSARの向き（9時〜翌5時）", v)
    v = {}
    for thr in (20, 30):
        for lo in (False, True):
            def fn(mask, thr=thr, lo=lo):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H, L, C = hourly(x)
                    pdi, mdi, adx = R6.dmi(H, L, C, 14)
                    with np.errstate(invalid="ignore"):
                        ph = np.where(adx > thr, np.sign(pdi - mdi), 0.0)
                    out[a] = finish(x, a, hour_pos(x, np.nan_to_num(ph)), False, lo, mask)
                return out
            v[f"ADX{thr}超・{'買いだけ' if lo else '買い＋売り'}"] = fn
    run(ctx, "TC10", "1時間足のADXが強い時だけ、DIの向きに（9時〜翌5時）", v)
    v = {}
    for n in (3, 4):
        for H in (4, 16):
            def fn(mask, n=n, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    d = np.sign(x["C"] - x["O"])
                    s = pd.Series(d)
                    up = (s.rolling(n).min() > 0).to_numpy()
                    dn = (s.rolling(n).max() < 0).to_numpy()
                    out[a] = sigt(ctx, a, np.where(up, 1.0, np.where(dn, -1.0, 0.0)), H, mask)
                return out
            v[f"{n}本続けて同じ向き・{H * 0.25:g}時間"] = fn
    run(ctx, "TC11", "15分足が続けて同じ向きなら、その向きに", v)


def sec_td(ctx):
    X = ctx["X"]
    v = {}
    for n in (20, 40):
        for kk in (2.0, 2.5):
            def fn(mask, n=n, kk=kk):
                out = {}
                for a in COINS:
                    x = X[a]
                    Cs = pd.Series(x["C"])
                    mid, sd = Cs.rolling(n).mean().to_numpy(), Cs.rolling(n).std().to_numpy()
                    sig = np.where(x["C"] > mid + kk * sd, -1.0, np.where(x["C"] < mid - kk * sd, 1.0, 0.0))
                    out[a] = sigt(ctx, a, sig, 4, mask)
                return out
            v[f"{n}本・{kk:g}σ・1時間"] = fn
    run(ctx, "TD04", "15分足のボリンジャーバンドの外に出たら逆に（1時間）", v)
    v = {}
    for tp in (True, False):
        for sl in (True, False):
            def fn(mask, tp=tp, sl=sl):
                out = {}
                for a in COINS:
                    x = X[a]
                    ph, pl = np.r_[np.nan, x["dH"][:-1]], np.r_[np.nan, x["dL"][:-1]]
                    mid = (ph + pl) / 2
                    A = x["atr"]
                    out[a] = fade(x, a, 0, END - 1, END, ph, pl, ph + 0.5 * A if sl else NAN, pl - 0.5 * A if sl else NAN,
                                  mid if tp else NAN, mid if tp else NAN, mask=None if mask is None else mask[a])
                return out
            v[f"利確{'は中値' if tp else 'なし'}・損切り{'ATR×0.5外' if sl else 'なし'}"] = fn
    run(ctx, "TD05", "前日の高値で売り・安値で買いの指値（先に届いた方。翌5時に決済）", v)
    wd = ctx["idx"].dayofweek.to_numpy()
    v = {}
    for k in (1.0, 2.0):
        for H, hl in ((32, "8時間"), (80, "翌5時まで")):
            def fn(mask, k=k, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    P = np.zeros((x["nd"], DAY))
                    for d in np.flatnonzero(wd == 0):
                        if d < 2 or not np.isfinite(x["atr"][d]):
                            continue
                        mv = x["dO"][d] - x["dO"][d - 2]
                        if abs(mv) < k * x["atr"][d] or (mask is not None and not mask[a][d]):
                            continue
                        P[d, 0:H] = -np.sign(mv)
                    out[a] = DT.res_pos(x, a, np.nan_to_num(P).ravel() * np.isfinite(x["atr"][x["bd"]]))
                return out
            v[f"週末にATR×{k:g}以上動いたら・{hl}"] = fn
    run(ctx, "TD07", "週末に大きく動いたら、月曜9時から戻る向きに", v)

    def step_of(p):
        return 10.0 ** (np.floor(np.log10(p)) - 1)
    v = {}
    for tp in (True, False):
        for sl in (True, False):
            def fn(mask, tp=tp, sl=sl):
                out = {}
                for a in COINS:
                    x = X[a]
                    st = step_of(x["dO"])
                    up, dn = np.ceil(x["dO"] / st) * st, np.floor(x["dO"] / st) * st
                    A = x["atr"]
                    out[a] = fade(x, a, 0, END - 1, END, up, dn, up + 0.5 * A if sl else NAN, dn - 0.5 * A if sl else NAN,
                                  up - 0.5 * A if tp else NAN, dn + 0.5 * A if tp else NAN, mask=None if mask is None else mask[a])
                return out
            v[f"利確{'ATR×0.5' if tp else 'なし'}・損切り{'ATR×0.5外' if sl else 'なし'}"] = fn
    run(ctx, "TD08", "9時の値段のすぐ上のキリ番で売り・すぐ下で買いの指値（翌5時に決済）", v)


def sec_te(ctx):
    X = ctx["X"]
    F = finals(ctx)
    prof = {}
    for a in COINS:
        x = X[a]
        ar = np.abs(np.r_[0.0, np.diff(np.log(x["C"]))])
        mat = ar.reshape(x["nd"], DAY).reshape(x["nd"], 24, 4).mean(2)
        prof[a] = pd.DataFrame(mat).rolling(60, min_periods=20).mean().shift(1).to_numpy()
    v = {}
    for pid in ("TA03", "TD01", "TG05"):
        v[f"{pid}・基準"] = (lambda mask, pid=pid: D4.to_res(ctx, F[pid]))

        def fn(mask, pid=pid):
            tl = {}
            for a in COINS:
                t = dict(F[pid][a])
                b = entry_bar15(t)
                d, h = b // DAY, (b % DAY) // 4
                pr = prof[a][d]
                w = np.clip(np.nanmedian(pr, 1) / pr[np.arange(len(d)), h], 0.5, 2.0)
                t["w"] = t["w"] * np.nan_to_num(w, nan=1.0)
                tl[a] = t
            return D4.to_res(ctx, tl)
        v[f"{pid}・その時間の値動きの大きさで量を割る"] = fn
    run(ctx, "TE03", "時間帯ごとの値動きの大きさ（直近60日）に合わせて量を変える", v, family=lambda k: k.split("・")[0])
    v = {}
    for pid in ("TA03", "TD01", "TG05"):
        v[f"{pid}・基準"] = (lambda mask, pid=pid: D4.to_res(ctx, F[pid]))

        def fn(mask, pid=pid):
            tl = {}
            for a in COINS:
                x = X[a]
                hv = x["V"].reshape(x["nd"], DAY).reshape(x["nd"], 24, 4).sum(2)
                sh = pd.DataFrame(hv / np.clip(hv.sum(1, keepdims=True), 1e-9, None)).rolling(60, min_periods=20).mean().shift(1).to_numpy()
                thr = np.nanquantile(sh, 1 / 3, axis=1)
                t = F[pid][a]
                b = entry_bar15(t)
                d, h = b // DAY, (b % DAY) // 4
                tl[a] = D4.keep(t, ~(sh[d, h] <= thr[d]))
            return D4.to_res(ctx, tl)
        v[f"{pid}・出来高の少ない時間（下から3分の1）は見送る"] = fn
    run(ctx, "TG04", "出来高の少ない時間の取引を見送る（第4回の最後の形）", v, family=lambda k: k.split("・")[0])
    v = {}
    for pid in ("TD01", "TG05"):
        v[f"{pid}・基準"] = (lambda mask, pid=pid: D4.to_res(ctx, F[pid]))
        for n in (1, 2):
            def fn(mask, pid=pid, n=n):
                tl = {}
                for a in COINS:
                    t = F[pid][a]
                    d = t["d"]
                    rank = pd.Series(np.ones(len(d))).groupby(d).cumsum().to_numpy()
                    tl[a] = D4.keep(t, rank <= n)
                return D4.to_res(ctx, tl)
            v[f"{pid}・1日{n}回まで"] = fn
    run(ctx, "TL03", "1日の取引回数の上限（銘柄ごと）", v, family=lambda k: k.split("・")[0])
    v = {}
    nd = len(ctx["idx"])
    for pid in ("TA03", "TD01", "TG05"):
        v[f"{pid}・基準"] = (lambda mask, pid=pid: D4.to_res(ctx, F[pid]))

        def fn(mask, pid=pid):
            tl = {}
            for a in COINS:
                t = dict(F[pid][a])
                n = np.bincount(t["d"], minlength=nd).astype(float)
                w_ = np.bincount(t["d"], weights=D4.win_of(t).astype(float), minlength=nd)
                won = R7.won_last(n, w_, 1)
                t["w"] = t["w"] * np.where(won, 0.5, 1.0)[t["d"]]
                tl[a] = t
            return D4.to_res(ctx, tl)
        v[f"{pid}・前日が全勝なら0.5倍"] = fn
    run(ctx, "TL05", "勝った翌日は量を減らす（第4回の最後の形）", v, family=lambda k: k.split("・")[0])


def sec_tk(ctx):
    v = {"TA03の最後の形（基準）": lambda mask: ta03_variant(ctx)}
    for be in (0.5, 1.0):
        v[f"含み益ATR×{be:g}で損切りを建値へ"] = (lambda mask, be=be: ta03_variant(ctx, be=be))
    run(ctx, "TK04", "TA03（最後の形、5分足）の損切りを建値に移す", v)
    v = {"TA03の最後の形（基準）": lambda mask: ta03_variant(ctx)}
    for tp in (0.5, 1.0):
        v[f"ATR×{tp:g}で半分を利確"] = (lambda mask, tp=tp: ta03_variant(ctx, tp1=tp))
    run(ctx, "TK05", "TA03（最後の形、5分足）で半分ずつ利確", v)
    v = {"TA03の最後の形（基準）": lambda mask: ta03_variant(ctx), "損切りで反対向きに入り直す": lambda mask: ta03_variant(ctx, rev=True)}
    run(ctx, "TK07", "TA03（最後の形、5分足）で、損切り（レンジの反対側）に届いたら反対向きに入り直す", v)


def sec_tf(ctx):
    X = ctx["X"]
    v = {}
    for tf in ("15分足", "1時間足"):
        for H in (4, 16):
            def fn(mask, tf=tf, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    if tf == "15分足":
                        O, H_, L, C = x["O"], x["H"], x["L"], x["C"]
                    else:
                        O, H_, L, C = hourly(x)
                    po, pcl = np.r_[np.nan, O[:-1]], np.r_[np.nan, C[:-1]]
                    with np.errstate(invalid="ignore"):
                        bull = (pcl < po) & (C > O) & (C >= po) & (O <= pcl)
                        bear = (pcl > po) & (C < O) & (C <= po) & (O >= pcl)
                    s = np.where(bull, 1.0, np.where(bear, -1.0, 0.0))
                    sig = s if tf == "15分足" else hour_sig_to_15m(x, s)
                    out[a] = sigt(ctx, a, sig, H, mask)
                return out
            v[f"{tf}・{H * 0.25:g}時間"] = fn
    run(ctx, "TF01", "包み足の向きに", v)
    v = {}
    for ext in (True, False):
        for H in (4, 16):
            def fn(mask, ext=ext, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H_, L, C = x["O"], x["H"], x["L"], x["C"]
                    body = np.abs(C - O)
                    rng = np.maximum(H_ - L, 1e-12)
                    lw, uw = np.minimum(O, C) - L, H_ - np.maximum(O, C)
                    bull = (lw >= 2 * body) & (lw >= 0.6 * rng)
                    bear = (uw >= 2 * body) & (uw >= 0.6 * rng)
                    if ext:
                        lo96 = pd.Series(L).rolling(96).min().to_numpy()
                        hi96 = pd.Series(H_).rolling(96).max().to_numpy()
                        bull &= L <= lo96
                        bear &= H_ >= hi96
                    out[a] = sigt(ctx, a, np.where(bull, 1.0, np.where(bear, -1.0, 0.0)), H, mask)
                return out
            v[f"{'1日の安値・高値で' if ext else 'どこでも'}・{H * 0.25:g}時間"] = fn
    run(ctx, "TF02", "15分足の長いヒゲの反対に（下ヒゲなら買い）", v)
    v = {}
    for tf in ("15分足", "1時間足"):
        for H in (4, 16):
            def fn(mask, tf=tf, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H_, L, C = (x["O"], x["H"], x["L"], x["C"]) if tf == "15分足" else hourly(x)
                    d = np.sign(C - O)
                    s = pd.Series(d)
                    dn3 = (s.shift(1).rolling(3).max() < 0).to_numpy()
                    up3 = (s.shift(1).rolling(3).min() > 0).to_numpy()
                    ph, pl = np.r_[np.nan, H_[:-1]], np.r_[np.nan, L[:-1]]
                    with np.errstate(invalid="ignore"):
                        sg = np.where(dn3 & (C > ph), 1.0, np.where(up3 & (C < pl), -1.0, 0.0))
                    sig = sg if tf == "15分足" else hour_sig_to_15m(x, sg)
                    out[a] = sigt(ctx, a, sig, H, mask)
                return out
            v[f"{tf}・{H * 0.25:g}時間"] = fn
    run(ctx, "TF03", "3本続けて下げた後に前の足の高値を超えたら買い（逆は売り）", v)
    v = {}
    for fol in (True, False):
        for H in (16, 32):
            def fn(mask, fol=fol, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    O, H_, L, C = hourly(x)
                    ph, pl = np.r_[np.nan, H_[:-1]], np.r_[np.nan, L[:-1]]
                    with np.errstate(invalid="ignore"):
                        outside = (H_ > ph) & (L < pl)
                    s = np.where(outside, np.sign(C - O), 0.0) * (1 if fol else -1)
                    out[a] = sigt(ctx, a, hour_sig_to_15m(x, s), H, mask)
                return out
            v[f"{'終値の向き' if fol else '逆'}・{H * 0.25:g}時間"] = fn
    run(ctx, "TF04", "1時間足のアウトサイドバー（前の足を包む）の後", v, family=lambda k: k.split("・")[0])
    v = {}
    for zk in (2.0, 3.0):
        for hold in (16, 32):
            def fn(mask, zk=zk, hold=hold):
                out = {}
                for a in COINS:
                    x = X[a]
                    lc = np.log(x["C"])
                    r4 = pd.Series(lc).diff(4)
                    sd = r4.rolling(672, min_periods=200).std().shift(4)
                    mv = (r4 / sd).shift(4).to_numpy()
                    hi4 = pd.Series(x["H"]).rolling(4).max().to_numpy()
                    lo4 = pd.Series(x["L"]).rolling(4).min().to_numpy()
                    mvsize = np.abs(pd.Series(lc).diff(4).shift(4).to_numpy())
                    narrow = (np.log(hi4 / lo4) < 0.5 * mvsize)
                    setup = (np.abs(np.nan_to_num(mv)) > zk) & narrow
                    up = np.where(np.nan_to_num(mv) > 0, hi4, np.nan)
                    dn = np.where(np.nan_to_num(mv) < 0, lo4, np.nan)
                    w = DT.window(x) & DT.day_mask(x, None if mask is None else mask[a])
                    s_, e, xp, eb, xb = D2.setup_engine(x["O"], x["H"], x["L"], x["C"], setup, up, dn, lo4, hi4, 8, hold, w)
                    out[a] = DT.res_trades(x, a, x["bd"][eb], s_, e, xp, np.ones(len(e)), eb, xb)
                return out
            v[f"1時間で{zk:g}σ動いた後の狭い1時間・{hold * 0.25:g}時間"] = fn
    run(ctx, "TF05", "日中のフラッグ：大きく動いた後に狭くもみ合ったら、その高値（安値）を抜けた向きに", v)
    v = {}
    gaps = {}
    for a in COINS:
        x = X[a]
        g = (x["O"] - np.r_[x["C"][0], x["C"][:-1]]) / x["atr"][x["bd"]]
        gaps[a] = g
    for k in (0.05, 0.1):
        for fol in (True, False):
            def fn(mask, k=k, fol=fol):
                out = {}
                for a in COINS:
                    g = np.nan_to_num(gaps[a])
                    s = np.where(np.abs(g) > k, np.sign(g), 0.0) * (1 if fol else -1)
                    sig = np.r_[s[1:], 0.0]
                    out[a] = sigt(ctx, a, sig, 4, mask)
                return out
            v[f"窓がATR×{k:g}超・{'窓の向き' if fol else '埋める向き'}"] = fn
    run(ctx, "TF06", "15分足の窓（始値と前の終値の差）の後1時間", v, family=lambda k: k.split("・")[-1])
    n_gap = {a: int((np.abs(np.nan_to_num(gaps[a])) > 0.05).sum()) for a in COINS}
    print(f"      窓（ATR×0.05超）の数：BTC{n_gap['BTC']}回・ETH{n_gap['ETH']}回（2017〜2026年）")


def sec_tg(ctx):
    X = ctx["X"]
    trades = {}
    for a in COINS:
        df = pd.read_csv(os.path.join(ctx["cache"], f"{a}_15m_vol.csv"), index_col=0, parse_dates=True, usecols=["t", "trades"])
        df = df[~df.index.duplicated()].sort_index()
        x = X[a]
        full = pd.date_range(x["idx"][0], x["idx"][-1] + pd.Timedelta(days=1), freq="15min", inclusive="left")
        trades[a] = df["trades"].reindex(full).fillna(0.0).to_numpy()[:len(x["C"])]
    v = {}
    for k in (3.0, 5.0):
        for fol in (True, False):
            def fn(mask, k=k, fol=fol):
                out = {}
                for a in COINS:
                    x = X[a]
                    tr = trades[a]
                    r = tr / pd.Series(tr).rolling(672, min_periods=200).mean().shift(1).to_numpy()
                    sig = np.where(np.nan_to_num(r) > k, np.sign(x["C"] - x["O"]), 0.0) * (1 if fol else -1)
                    out[a] = sigt(ctx, a, sig, 16, mask)
                return out
            v[f"取引回数{k:g}倍・{'足の向き' if fol else '逆'}・4時間"] = fn
    run(ctx, "TG06", "取引回数が急に増えた15分足の向き（と逆）に4時間", v, family=lambda k: k.split("・")[1])
    v = {}
    for L_ in (16, 48):
        for thr in (1.5, 2.0):
            def fn(mask, L_=L_, thr=thr):
                out = {}
                for a in COINS:
                    x = X[a]
                    upv = pd.Series(np.where(x["C"] > x["O"], x["V"], 0.0)).rolling(L_).sum()
                    dnv = pd.Series(np.where(x["C"] < x["O"], x["V"], 0.0)).rolling(L_).sum()
                    r = (upv / dnv.replace(0, np.nan)).to_numpy()
                    sig = np.where(r > thr, 1.0, np.where(r < 1 / thr, -1.0, 0.0))
                    out[a] = sigt(ctx, a, np.nan_to_num(sig), 16, mask)
                return out
            v[f"直近{L_ * 0.25:g}時間・{thr:g}倍の偏り"] = fn
    run(ctx, "TG07", "上げた足と下げた足の出来高の偏りの向きに4時間", v)


def sec_th(ctx):
    X = ctx["X"]
    b, e = X["BTC"], X["ETH"]
    lb, zb = DT.zscore(b)
    le, ze = DT.zscore(e)
    v = {}
    for k in (2.0, 3.0):
        for H in (4, 8):
            def fn(mask, k=k, H=H):
                lag = np.nan_to_num(zb) * np.sign(le) < k / 2
                sig = np.where((np.abs(np.nan_to_num(ze)) > k) & lag, np.sign(le), 0.0)
                return {"ETH": DT.empty(e), "BTC": sigt(ctx, "BTC", sig, H, mask)}
            v[f"ETHが{k:g}倍・BTCが半分未満・{H * 0.25:g}時間"] = fn
    run(ctx, "TH04", "ETHが15分で大きく動き、BTCが追いついていない時、BTCをその向きに（BTCだけ）", v, coins=("BTC",))
    # TH05：ほかの6銘柄の15分の値動きの平均が大きく動き、BTC・ETHが追いついていない時
    XA = {a: D4.load_alt(ctx["cache"], a) for a in D4.ALTS if os.path.exists(os.path.join(ctx["cache"], f"{a}_15m.csv"))}
    full = pd.date_range(b["idx"][0], b["idx"][-1] + pd.Timedelta(days=1), freq="15min", inclusive="left")[:len(b["C"])]
    zs = []
    for a, x in XA.items():
        lr = pd.Series(np.r_[0.0, np.diff(np.log(x["C"]))], index=pd.date_range(x["idx"][0], periods=len(x["C"]), freq="15min"))
        z = lr / lr.rolling(672, min_periods=200).std().shift(1)
        zs.append(z.reindex(full))
    zalt = pd.concat(zs, axis=1).mean(1).to_numpy()
    v = {}
    for k in (2.0, 3.0):
        for H in (4, 8):
            def fn(mask, k=k, H=H):
                out = {}
                for a in COINS:
                    x = X[a]
                    lr, z = DT.zscore(x)
                    lag = np.nan_to_num(z) * np.sign(np.nan_to_num(zalt)) < k / 2
                    sig = np.where((np.abs(np.nan_to_num(zalt)) > k) & lag, np.sign(np.nan_to_num(zalt)), 0.0)
                    out[a] = sigt(ctx, a, sig, H, mask)
                return out
            v[f"ほかの銘柄の平均が{k:g}倍・{H * 0.25:g}時間"] = fn
    run(ctx, "TH05", "ほかの6銘柄の平均が15分で大きく動き、BTC・ETHが追いついていない時、その向きに", v)


def sec_tj(ctx):
    X, idx = ctx["X"], ctx["idx"]
    wd = idx.dayofweek.to_numpy()
    us = ctx["us"]
    v = {}
    for kind in ("米国株の時間に買い", "米国株の時間に売り", "米国株の時間の外（9時〜）に買い", "米国株の時間の外（9時〜）に売り"):
        def fn(mask, kind=kind):
            out = {}
            for a in COINS:
                x = X[a]
                P = np.zeros((x["nd"], DAY))
                o = np.where(us, 54, 58)
                c = np.where(us, 80, 84)
                for d in np.flatnonzero(wd < 5):
                    if "外" in kind:
                        P[d, 0:o[d]] = 1.0 if kind.endswith("買い") else -1.0
                    else:
                        P[d, o[d]:min(c[d], END)] = 1.0 if kind.endswith("買い") else -1.0
                if mask is not None:
                    P *= np.asarray(mask[a])[:, None]
                out[a] = DT.res_pos(x, a, P.ravel() * np.isfinite(x["atr"][x["bd"]]))
            return out
        v[kind] = fn
    o = run(ctx, "TJ07", "米国株の取引時間（平日）だけ持つ・その外だけ持つ", v)
    # 現物ETFの前後（2024年1月11日から取引）で、米国株の時間の買いを比べる
    x_ = DT.SUM["TJ07"]
    print("      現物ETFの前後（米国株の時間に買い）：", end="")
    res = v["米国株の時間に買い"](None)
    s = DT.total(res, 1.0, COINS, idx)
    for lab, a_, b_ in (("2022〜2023年", "2022-01-01", "2024-01-10"), ("2024年1月〜", "2024-01-11", "2026-11-16")):
        ss = s[(s.index >= a_) & (s.index <= b_)]
        yrs = (pd.Timestamp(b_) - pd.Timestamp(a_)).days / 365.25
        print(f"{lab} 年{ss.sum() / yrs:+.1f}%", end="　")
    print()


SECTIONS = {"ta": sec_ta, "tb": sec_tb, "tc": sec_tc, "td": sec_td, "te": sec_te, "tk": sec_tk, "tf": sec_tf, "tg": sec_tg, "th": sec_th, "tj": sec_tj}


def main(cache, only=None):
    names = list(SECTIONS) if not only else only.split(",")
    if not only:
        print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X = DT.load(cache)
    idx = X["BTC"]["idx"]
    X5 = D2.C5.load5(cache, idx)
    D = R1.prep(cache)
    parts = R7.s1_parts(D, COINS, D["BTC"])
    per, _ = R7.build(parts, R7.size_rules(parts, COINS)["S4案"])
    s4 = R1.total(per)
    s4r = R1.stats(s4)
    R1.line("S4案（比べる相手）", s4r)
    ctx = dict(X=X, X5=X5, idx=idx, us=VX.summer(idx), s4=s4, s4r=s4r, cache=cache)
    for n in names:
        SECTIONS[n](ctx)
    print("\n==== まとめ（前半で一番良い形の判定）")
    for pid, o in DT.SUM.items():
        if "verdict" not in o:
            continue
        r = o["r"]
        print(f"  {pid} {o['verdict']:12s}「{o['best']}」：年{r['年平均%']:+.2f}% 落込{r['最大の落ち込み%']:.1f}% 安定度{r['安定度']:.2f}"
              f"（前半{r['_h1s']:.2f}・後半{r['_h2s']:.2f}）・倍のコストで年{r['_r2']['年平均%']:+.2f}%・1回{r['_gross']:+.3f}%・年{r['_n']:.0f}回"
              f"｜{o['n']}通り中{o['npos']}通りがプラス｜S4案と月の相関{o['corr']:+.2f}・足すと{o['mix']['安定度']:.2f}")
    return DT.SUM


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
