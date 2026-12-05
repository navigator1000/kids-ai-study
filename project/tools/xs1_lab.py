#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジ（計画書 project/research/ethsol_plan.md）第1回：優先「高」。

・XA01〜03 複利とやり直しの計算：5,000円から、取引に入る時の資金で量を決める（ATR1本分の値動きで資金の r%）。
  0.01ロットに丸め、最小0.01（Vantage の契約サイズ：ETHは1ロット＝1ETH、SOLは1ロット＝10SOL）。資金が500円以下になったら5,000円を入れ直す。
  毎月どこから始めても12か月回した結果（59通り）を並べる。前半（2021〜2022年に始めた24通り）で量を選び、
  後半（2024年1月〜2025年11月に始めた23通り）で確かめる。
・XB01〜06 これまでの勝ち形（TA03・TD01・TG05・TC07・TA05・TB04）をETH・SOLで。
・XC04・XC05 朝8時20分の予約注文だけで回せる形（直近24時間の高値・安値／始値±値幅×k の逆指値、損切り・利確つき、
  日本時間5時に決済）。両方の逆指値を置くと、OCO（片方が約定したらもう一方を取り消す）がない時は両方入ることがあるので、
  「先に約定した方だけ（OCO）」と「両方それぞれ（独立）」を分けて見る。
・XG01 SOLのコスト（往復0.10%を仮に置き、倍の0.20%も）。XG02 回し方の区別。XK01 向きだけをランダムにした取引（200回）。
・XK02 前半で選び、後半で確かめる。
形の強さは、これまでの物差し（1R＝ATR1本分＝資金の0.5%・単利）で、ETH＋SOLの合計と銘柄ごとに出す。
データ：Binance の15分足（ETH・SOL・BTC）と5分足（ETH・SOL・BTC）。期間 2021年1月〜2026年11月25日。
結果は results.csv（グループ「計画・ETHSOL第1回」）と ethsol_plan.csv。
使い方: python3 project/tools/xs1_lab.py <キャッシュ（BTC_15m_vol.csv・ETH_15m_vol.csv・SOL_15m.csv・BTC_5m.csv・ETH_5m.csv・SOL_5m.csv・USDJPY.csv）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt2_lab as D2  # noqa: E402
import registry as RG  # noqa: E402
import vantage_exit_time as VX  # noqa: E402
from registry import drop, metrics_row, record  # noqa: E402

GROUP = "計画・ETHSOL第1回"
COINS = ("ETH", "SOL")
F15 = {"BTC": "BTC_15m_vol.csv", "ETH": "ETH_15m_vol.csv", "SOL": "SOL_15m.csv"}
F5 = {"BTC": "BTC_5m.csv", "ETH": "ETH_5m.csv", "SOL": "SOL_5m.csv"}
D0, START, SPLIT, END = pd.Timestamp("2020-09-01"), pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-25")
COST = {"ETH": 0.0005, "SOL": 0.0010}       # 往復（SOLのスプレッドは「変動」なので仮）
CONTRACT = {"ETH": 1.0, "SOL": 10.0}        # 1ロットの枚数（Vantage）
JPY0, RESET = 5000.0, 500.0
RISKS = (0.005, 0.01, 0.02, 0.03, 0.05)
SH = 280                                     # 日本時間8時20分＝UTC23時20分＝5分足の280本目
XS = 248                                     # 8時20分から日本時間5時（UTC20時）まで、5分足で248本
YRS = (END - START).days / 365.25
OUT = []                                     # 報告用


# ---------------------------------------------------------------- データ
def read(cache, f):
    df = pd.read_csv(os.path.join(cache, f), index_col=0, parse_dates=True)
    return df[~df.index.duplicated()].sort_index()


def daily(dO, dH, dL, dC):
    pc = np.r_[np.nan, dC[:-1]]
    tr = np.nanmax(np.vstack([dH - dL, np.abs(dH - pc), np.abs(dL - pc)]), axis=0)
    lr = np.log(pd.Series(dC)).diff()
    rv = lr.rolling(10).std().shift(1)
    med = rv.rolling(365, min_periods=200).median()
    return dict(dO=dO, dH=dH, dL=dL, dC=dC, atr=pd.Series(tr).rolling(14).mean().shift(1).to_numpy(),
                rng=np.r_[np.nan, (dH - dL)[:-1]], ma5=pd.Series(dC).rolling(5).mean().shift(1).to_numpy(),
                quiet=(med.isna() | (rv < med)).to_numpy())


def load(cache):
    days = pd.date_range(D0, END, freq="D")
    nd = len(days)
    g15 = pd.date_range(D0, END + pd.Timedelta(days=1), freq="15min", inclusive="left")
    g5 = pd.date_range(D0, END + pd.Timedelta(days=2), freq="5min", inclusive="left")   # 8時20分区切りの最後の日のために1日多く
    X = {}
    for a in ("BTC",) + COINS:
        df = read(cache, F15[a]).reindex(g15)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c].ffill()
        df["volume"] = df["volume"].fillna(0.0)
        x = {k: np.ascontiguousarray(df[c].to_numpy()) for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("V", "volume"))}
        M = {k: x[k].reshape(nd, 96) for k in ("O", "H", "L", "C")}
        x.update(daily(M["O"][:, 0], M["H"].max(1), M["L"].min(1), M["C"][:, -1]))
        x.update(M=M, idx=days, nd=nd, bd=np.repeat(np.arange(nd), 96), bod=np.tile(np.arange(96), nd))
        f5 = read(cache, F5[a]).reindex(g5)
        for c in ("open", "high", "low", "close"):
            f5[c] = f5[c].ffill()
        x["F"] = {k: np.ascontiguousarray(f5[c].to_numpy()) for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"))}
        # 8時20分区切り（UTC23時20分から24時間）の足
        m = (len(x["F"]["O"]) - SH) // 288
        S = {k: np.ascontiguousarray(x["F"][k][SH:SH + m * 288]) for k in ("O", "H", "L", "C")}
        Sm = {k: S[k].reshape(m, 288) for k in S}
        x["S"] = S
        x["s"] = daily(Sm["O"][:, 0], Sm["H"].max(1), Sm["L"].min(1), Sm["C"][:, -1])
        x["sm"] = m
        X[a] = x
    for a in COINS:
        X[a]["sdir"] = np.nan_to_num(np.sign(X["BTC"]["dO"] - X["BTC"]["ma5"]))
        X[a]["odir"] = np.nan_to_num(np.sign(X[a]["dO"] - X[a]["ma5"]))
        m = X[a]["sm"]
        X[a]["s"]["sdir"] = np.nan_to_num(np.sign(X["BTC"]["s"]["dO"][:m] - X["BTC"]["s"]["ma5"][:m]))
    fx = read(cache, "USDJPY.csv")["close"]
    fx = fx.reindex(days.union(fx.index)).ffill().bfill().reindex(days)
    return X, days, fx


# ---------------------------------------------------------------- 取引の一覧
def table(a, x, out, bar_min, t0, A, w=None):
    d, s, e, xp, eb, xb = out
    te = t0 + pd.to_timedelta(eb * bar_min, unit="m")
    tx = t0 + pd.to_timedelta((xb + 1) * bar_min, unit="m")
    Ad = A[d]
    return pd.DataFrame(dict(coin=a, side=s.astype(int), e=e, xp=xp, te=te, tx=tx, A=Ad, w=np.ones(len(d)) if w is None else w(s),
                             gross=s * (xp - e) / Ad, costR=COST[a] * e / Ad))


def nan(n):
    return np.full(n, np.nan)


def brk5(a, x, up, dn, slu, sld, tpu, tpd, start, end, xbar, ok, w=None):
    """UTCの日（日本時間9時）区切りの5分足で逆指値。"""
    F, nd = x["F"], x["nd"]
    n = nd * 288
    o = D2.brk_p(F["O"][:n], F["H"][:n], F["L"][:n], F["C"][:n], 288, np.broadcast_to(start, (nd,)).astype(np.int64).copy(),
                 np.broadcast_to(end, (nd,)).astype(np.int64).copy(), np.broadcast_to(xbar, (nd,)).astype(np.int64).copy(),
                 up, dn, slu, sld, tpu, tpd, nan(nd), np.zeros(nd, np.int64), ok & np.isfinite(x["atr"]))
    return table(a, x, o, 5, D0, x["atr"], w)


def brk820(a, x, up, dn, slu, sld, tpu, tpd, ok, w=None):
    """日本時間8時20分区切りの5分足で逆指値。日本時間5時（248本目）に決済。"""
    S, m = x["S"], x["sm"]
    o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, XS - 1, np.int64), np.full(m, XS, np.int64),
                 up, dn, slu, sld, tpu, tpd, nan(m), np.zeros(m, np.int64), ok & np.isfinite(x["s"]["atr"]))
    return table(a, x, o, 5, D0 + pd.Timedelta(minutes=5 * SH), x["s"]["atr"], w)


SWAP = {"ETH": 0.35 / 360, "SOL": 0.116667 / 360}   # 買いのスワップ（1日・値段に対する割合。Vantage：ETH年35%・SOL年11.67%）
SCHED = np.array([1, 1, 1, 1, 3, 0, 0])          # 日本時間でその曜日に入った買いが払う日数（月〜日）


def brk820n(a, x, up, dn, slu, sld, tpu, tpd, ok):
    """8時20分区切りで、翌朝8時20分（288本目）に決済する形。スワップの時刻（日本時間7時、夏は6時）をまたいだ買いは、スワップを払う。"""
    S, m = x["S"], x["sm"]
    o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, 287, np.int64), np.full(m, 288, np.int64),
                 up, dn, slu, sld, tpu, tpd, nan(m), np.zeros(m, np.int64), ok & np.isfinite(x["s"]["atr"]))
    T = table(a, x, o, 5, D0 + pd.Timedelta(minutes=5 * SH), x["s"]["atr"])
    d, eb, xb = o[0], o[4] - o[0] * 288, o[5] - o[0] * 288
    cyc = D0 + pd.to_timedelta(d, unit="D") + pd.Timedelta(hours=23, minutes=20)
    roll = np.where(VX.summer(pd.DatetimeIndex(cyc + pd.Timedelta(days=1)).normalize()), 260, 272)
    wdj = pd.DatetimeIndex(cyc + pd.Timedelta(hours=9)).dayofweek.to_numpy()
    held = (T.side.to_numpy() > 0) & (eb < roll) & (xb >= roll)
    T["gross"] = T["gross"] - np.where(held, SCHED[wdj] * SWAP[a] * T.e.to_numpy() / T.A.to_numpy(), 0.0)
    return T


def sig15(a, x, sig, H=16, tpk=0.0):
    win = (x["bod"] < 80) & np.isfinite(x["atr"][x["bd"]])
    A = np.nan_to_num(x["atr"][x["bd"]])
    o = D2.sig_engine(x["O"], x["H"], x["L"], x["C"], np.nan_to_num(sig), A, x["bd"], H, 0.0, tpk, 0.0, 1e9, win)
    return table(a, x, o, 15, D0, x["atr"])


def both(f):
    return pd.concat([f(a) for a in COINS], ignore_index=True)


def indep(a, x, up, dn, **kw):
    """上下の逆指値を、それぞれ別の注文として（OCOなし）。"""
    n = len(up)
    return pd.concat([brk820(a, x, up, nan(n), kw["slu"], nan(n), kw["tpu"], nan(n), kw["ok"]),
                      brk820(a, x, nan(n), dn, nan(n), kw["sld"], nan(n), kw["tpd"], kw["ok"])], ignore_index=True)


# ---------------------------------------------------------------- 形
def forms(X, days):
    us = VX.summer(days)
    wk = days.dayofweek.to_numpy() < 5
    F = {}
    # XB01 TA03
    def ta03(a):
        x, nd = X[a], X[a]["nd"]
        s0, xb = np.where(us, 162, 174), np.where(us, 240, 252)
        cols = s0[:, None] + np.arange(6)[None, :]
        hi = np.take_along_axis(x["F"]["H"][:nd * 288].reshape(nd, 288), cols, 1).max(1)
        lo = np.take_along_axis(x["F"]["L"][:nd * 288].reshape(nd, 288), cols, 1).min(1)
        return brk5(a, x, hi, lo, lo, hi, nan(nd), nan(nd), s0 + 6, xb - 1, xb, wk)
    F["XB01"] = {"TA03 ニューヨーク30分・平日だけ": lambda: both(ta03)}
    # XB02 TD01
    def zsig(x, k):
        lr = np.r_[0.0, np.diff(np.log(x["C"]))]
        sd = pd.Series(lr).rolling(672, min_periods=200).std().shift(1).to_numpy()
        return np.where(np.abs(np.nan_to_num(lr / sd)) > k, np.sign(lr), 0.0)
    F["XB02"] = {f"TD01 {k:g}倍・4時間": (lambda k=k: both(lambda a: sig15(a, X[a], zsig(X[a], k)))) for k in (2.0, 3.0, 4.0)}
    # XB03 TG05
    def vsig(x, vm):
        nd = x["nd"]
        Hm, Lm = x["H"].reshape(nd, 96), x["L"].reshape(nd, 96)
        hi = np.c_[np.full(nd, np.inf), np.maximum.accumulate(Hm, 1)[:, :-1]].ravel()
        lo = np.c_[np.full(nd, -np.inf), np.minimum.accumulate(Lm, 1)[:, :-1]].ravel()
        vr = x["V"] / pd.Series(x["V"]).rolling(672, min_periods=200).mean().shift(1).to_numpy()
        big = np.nan_to_num(vr) > vm
        return np.where((x["H"] > hi) & big & (x["C"] > x["O"]), 1.0, np.where((x["L"] < lo) & big & (x["C"] < x["O"]), -1.0, 0.0))
    F["XB03"] = {f"TG05 出来高{vm:g}倍・4時間・利確ATR×1": (lambda vm=vm: both(lambda a: sig15(a, X[a], vsig(X[a], vm), tpk=1.0)))
                 for vm in (3.0, 5.0)}
    # XB04 TC07（9時から2時間のレンジ、翌5時に決済）
    def tc07(a, mode):
        x, nd = X[a], X[a]["nd"]
        Hm, Lm = x["F"]["H"][:nd * 288].reshape(nd, 288), x["F"]["L"][:nd * 288].reshape(nd, 288)
        hi, lo = Hm[:, :24].max(1), Lm[:, :24].min(1)
        dr = {"BTC": x["sdir"], "own": x["odir"], "none": None}[mode]
        up = hi if dr is None else np.where(dr > 0, hi, np.nan)
        dn = lo if dr is None else np.where(dr < 0, lo, np.nan)
        return brk5(a, x, up, dn, lo, hi, nan(nd), nan(nd), 24, 239, 240, np.ones(nd, bool))
    F["XB04"] = {f"TC07 最初の2時間・向き{lab}": (lambda mode=mode: both(lambda a: tc07(a, mode)))
                 for mode, lab in (("BTC", "はBTCの5日平均"), ("own", "は自分の5日平均"), ("none", "の絞りなし"))}
    # XB05 TA05（9時に前日の高値・安値、損切りは中値、翌5時）
    def ta05(a, tp):
        x, nd = X[a], X[a]["nd"]
        ph, pl = np.r_[np.nan, x["dH"][:-1]], np.r_[np.nan, x["dL"][:-1]]
        mid = (ph + pl) / 2
        tpu = ph + tp * x["atr"] if tp else nan(nd)
        tpd = pl - tp * x["atr"] if tp else nan(nd)
        return brk5(a, x, ph, pl, mid, mid, tpu, tpd, 0, 239, 240, np.isfinite(ph))
    F["XB05"] = {f"TA05 9時・利確{'ATR×' + format(tp, 'g') if tp else 'なし'}": (lambda tp=tp: both(lambda a: ta05(a, tp))) for tp in (None, 1.0, 2.0)}
    # XB06 TB04（S1の向きの値幅ブレイク、翌5時、平日だけ。売りは0.5倍）
    def tb04(a, k):
        x = X[a]
        up = np.where(x["sdir"] > 0, x["dO"] + k * x["rng"], np.nan)
        dn = np.where(x["sdir"] < 0, x["dO"] - k * x["rng"], np.nan)
        n = x["nd"]
        return brk5(a, x, up, dn, nan(n), nan(n), nan(n), nan(n), 0, 239, 240, wk, w=lambda s: np.where(s > 0, 1.0, 0.5))
    F["XB06"] = {f"TB04 9時・k={k:g}・平日だけ": (lambda k=k: both(lambda a: tb04(a, k))) for k in (0.5, 0.8, 1.0)}
    # XC04 朝8時20分：直近24時間の高値・安値に逆指値
    def xc04(a, oco, sl, tp):
        x = X[a]
        s, m = x["s"], x["sm"]
        ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
        A = s["atr"]
        slu = (ph + pl) / 2 if sl == "mid" else ph - sl * A
        sld = (ph + pl) / 2 if sl == "mid" else pl + sl * A
        tpu = ph + tp * A if tp else nan(m)
        tpd = pl - tp * A if tp else nan(m)
        ok = np.isfinite(ph)
        if oco:
            return brk820(a, x, ph, pl, slu, sld, tpu, tpd, ok)
        return indep(a, x, ph, pl, slu=slu, sld=sld, tpu=tpu, tpd=tpd, ok=ok)
    F["XC04"] = {f"8時20分・直近24時間の高値・安値・{'OCO' if oco else '独立'}・損切り{'中値' if sl == 'mid' else 'ATR×' + format(sl, 'g')}・"
                 f"利確{'ATR×' + format(tp, 'g') if tp else 'なし'}": (lambda oco=oco, sl=sl, tp=tp: both(lambda a: xc04(a, oco, sl, tp)))
                 for oco in (True, False) for sl in ("mid", 1.0) for tp in (None, 2.0)}
    # XC05 朝8時20分：始値±直近24時間の値幅×k
    def xc05(a, k, mode, br):
        x = X[a]
        s, m = x["s"], x["sm"]
        A, o, r = s["atr"], s["dO"], s["rng"]
        up, dn = o + k * r, o - k * r
        if mode == "BTC":
            up, dn = np.where(s["sdir"] > 0, up, np.nan), np.where(s["sdir"] < 0, dn, np.nan)
        slu, sld = (up - A, dn + A) if br else (nan(m), nan(m))
        tpu, tpd = (up + 2 * A, dn - 2 * A) if br else (nan(m), nan(m))
        ok = np.isfinite(r)
        if mode == "indep":
            return indep(a, x, up, dn, slu=slu, sld=sld, tpu=tpu, tpd=tpd, ok=ok)
        return brk820(a, x, up, dn, slu, sld, tpu, tpd, ok, w=(lambda s_: np.where(s_ > 0, 1.0, 0.5)) if mode == "BTC" else None)
    F["XC05"] = {f"8時20分・始値±値幅×{k:g}・{ {'BTC': 'BTCの向き', 'oco': '向きなしOCO', 'indep': '向きなし独立'}[mode]}・"
                 f"{'損切りATR×1・利確ATR×2' if br else '損切り・利確なし'}": (lambda k=k, mode=mode, br=br: both(lambda a: xc05(a, k, mode, br)))
                 for k in (0.3, 0.5, 0.8) for mode in ("BTC", "oco", "indep") for br in (False, True)}
    return F


EXEC = {"XB01": "決まった時刻（日本時間23時・冬は0時にレンジが決まってから注文）", "XB02": "自動売買",
        "XB03": "自動売買", "XB04": "決まった時刻（11時に注文）", "XB05": "朝9時の注文だけ", "XB06": "朝9時の注文だけ",
        "XC04": "朝8時20分の注文だけ", "XC05": "朝8時20分の注文だけ"}
NAMES = {"XB01": "TA03", "XB02": "TD01", "XB03": "TG05", "XB04": "TC07", "XB05": "TA05", "XB06": "TB04", "XC04": "8時20分・前日の高値・安値",
         "XC05": "8時20分・値幅ブレイク"}


# ---------------------------------------------------------------- 物差し
def daily_pnl(T, cm=1.0, coins=COINS):
    t = T[T.coin.isin(coins) & (T.te >= START) & (T.te < END + pd.Timedelta(days=1))]
    p = 0.5 * t.w * (t.gross - cm * t.costR)
    s = p.groupby(t.te.dt.normalize()).sum()
    return s.reindex(pd.date_range(START, END, freq="D")).fillna(0.0)


def strength(T, cm=1.0, coins=COINS):
    x = daily_pnl(T, cm, coins)
    t = T[T.coin.isin(coins) & (T.te >= START) & (T.te < END + pd.Timedelta(days=1))]
    R = (t.w * (t.gross - cm * t.costR)).to_numpy()
    win, loss = R[R > 0], R[R < 0]
    r = metrics_row(x, trades_per_year=len(t) / YRS)
    h1, h2 = x[x.index < SPLIT], x[x.index >= SPLIT]
    m1, m2 = RG._metrics(h1), RG._metrics(h2)
    r["前半の年平均%"], r["後半の年平均%"] = round(m1["annual"], 2), round(m2["annual"], 2)
    return dict(r=r, x=x, s=r["安定度"], s1=m1["stab"], s2=m2["stab"], a=r["年平均%"], a1=m1["annual"], a2=m2["annual"], dd=r["最大の落ち込み%"],
                pf=win.sum() / -loss.sum() if len(loss) else np.nan, wr=len(win) / max(len(R), 1) * 100, n=len(t) / YRS,
                perday=len(t) / ((END - START).days + 1))


def compound(T, r, fx, t_from, t_to, cm=1.0, start=JPY0, reset=RESET):
    """5,000円から、入る時の資金で量を決める複利。資金が reset 以下になったら start を入れ直す。"""
    t = T[(T.te >= t_from) & (T.te < t_to)]
    n = len(t)
    if not n:
        return dict(end=start, resets=0, reach=False, peak=start, mdd=0.0)
    te, tx = t.te.to_numpy(), t.tx.to_numpy()
    ev = np.r_[te, tx]
    kind = np.r_[np.ones(n, int), np.zeros(n, int)]           # 0＝決済（同じ時刻なら先）、1＝入る
    idx = np.r_[np.arange(n), np.arange(n)]
    order = np.lexsort((kind, ev))
    fxd = fx.reindex(pd.DatetimeIndex(te).normalize()).to_numpy()
    e, A, w = t.e.to_numpy(), t.A.to_numpy(), t.w.to_numpy()
    mv = t.gross.to_numpy() * A          # 値動き（ドル）。gross にはスワップ・すべりが入っている（2026-12-05 直す前は side×(xp−e) でスワップが抜けていた）
    c = np.array([COST[a] for a in t.coin]) * cm
    ct = np.array([CONTRACT[a] for a in t.coin])
    lots = np.zeros(n)
    eq, resets, peak, mdd, reach = start, 0, start, 0.0, False
    for j in order:
        i = idx[j]
        if kind[j] == 1:
            lots[i] = max(round(r * eq * w[i] / (A[i] * ct[i] * fxd[i]) / 0.01) * 0.01, 0.01)
        else:
            eq += lots[i] * ct[i] * (mv[i] - c[i] * e[i]) * fxd[i]
            peak = max(peak, eq)
            mdd = max(mdd, (peak - eq) / peak)
            if eq >= 10 * start:
                reach = True
            if eq <= reset:
                resets += 1
                eq, peak = start, start
    return dict(end=eq, resets=resets, reach=reach, peak=peak, mdd=mdd * 100)


STARTS = pd.date_range(START, "2025-11-01", freq="MS")
H1S = STARTS[STARTS < "2023-01-01"]
H2S = STARTS[STARTS >= SPLIT]


def rolling(T, r, fx, cm=1.0):
    rows = []
    for s0 in STARTS:
        c = compound(T, r, fx, s0, s0 + pd.DateOffset(months=12), cm)
        rows.append(dict(start=s0, end=c["end"], ruined=c["resets"] > 0, reach=c["reach"], mdd=c["mdd"]))
    return pd.DataFrame(rows).set_index("start")


def summ(R, sel):
    g = R.loc[R.index.isin(sel)]
    return dict(med=float(g.end.median()), p10=float(g.end.quantile(0.1)), p90=float(g.end.quantile(0.9)),
                ruin=float(g.ruined.mean() * 100), reach=float(g.reach.mean() * 100), n=len(g))


def kelly(T):
    """前半の取引で、ATR1本分の値動きで資金の f が動く量にした時の、1回あたりの対数の伸びが一番大きい f。"""
    t = T[(T.te >= START) & (T.te < SPLIT)]
    R = (t.w * (t.gross - t.costR)).to_numpy()
    fs = np.arange(0.0025, 0.2001, 0.0025)
    g = [np.mean(np.log(np.maximum(1 + f * R, 1e-9))) for f in fs]
    return float(fs[int(np.argmax(g))])


def rand_p(T, n=200, seed=7):
    """同じ取引の向きだけをランダムにした時（コストはそのまま）、1回の平均Rが今の値以上になる割合。"""
    t = T[(T.te >= START)]
    g, c, w = t.gross.to_numpy(), t.costR.to_numpy(), t.w.to_numpy()
    real = np.mean(w * (g - c))
    rng = np.random.default_rng(seed)
    sims = [np.mean(w * (rng.choice([-1.0, 1.0], len(g)) * g - c)) for _ in range(n)]
    return float(np.mean(np.array(sims) >= real) * 100)


# ---------------------------------------------------------------- 本体
def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X, days, fx = load(cache)
    for a in COINS:
        x = X[a]
        k = (days >= SPLIT)
        print(f"  {a}：2024年〜のATRの中央値{np.nanmedian(x['atr'][k]):,.2f}ドル・値段の中央値{np.nanmedian(x['dC'][k]):,.2f}ドル"
              f"（ATRは値段の{np.nanmedian(x['atr'][k] / x['dC'][k]) * 100:.1f}%）")
    # XA03 最小ロットの効き方
    print("\n==== XA03 最小ロット（0.01）の効き方：ATR1本分で資金の何%が動くか（2024年〜の中央値のATR・ドル円155円）")
    for a in COINS:
        A = np.nanmedian(X[a]["atr"][days >= SPLIT])
        cells = []
        for eq in (5_000, 10_000, 30_000, 100_000):
            for r in (0.01, 0.03):
                tgt = r * eq / (A * CONTRACT[a] * 155)
                lot = max(round(tgt / 0.01) * 0.01, 0.01)
                cells.append(f"{eq // 1000}千円・{r * 100:g}%→{lot:.2f}ロット（実際は{lot * CONTRACT[a] * A * 155 / eq * 100:.1f}%）")
        print(f"  {a}：" + " ｜ ".join(cells))
    F = forms(X, days)
    best = {}
    for pid, fam in F.items():
        print(f"\n==== {pid} {NAMES[pid]}（{EXEC[pid]}）")
        res = {}
        for name, fn in fam.items():
            T = fn()
            st = strength(T)
            res[name] = (T, st)
            per = {a: strength(T, coins=(a,)) for a in COINS}
            st2 = strength(T, cm=2.0)
            print(f"  {name:52s} 年{st['a']:+6.1f}% 落込{st['dd']:5.1f}% 安定度{st['s']:5.2f}（前半{st['s1']:5.2f}・後半{st['s2']:5.2f}）"
                  f" PF{st['pf']:4.2f} 勝率{st['wr']:3.0f}% 1日{st['perday']:.1f}回 ｜倍のコスト{st2['a']:+.1f}%（{st2['s']:.2f}）｜"
                  + " ".join(f"{a}{per[a]['a']:+.1f}%（{per[a]['s']:.2f}・後半{per[a]['s2']:.2f}）" for a in COINS))
            record(グループ=GROUP, 計画ID=pid, 名前=f"{pid} {name}", 銘柄="ETH,SOL", 時間足="5分足・15分足",
                   コストの前提="Vantage CFD（ETH往復0.05%・SOL往復0.10%は仮）・日本時間5時（米国株の終わりの形は6時）までに決済",
                   メモ=f"前半＝2021〜2023年・後半＝2024年〜。安定度 前半{st['s1']:.2f}・後半{st['s2']:.2f}。PF{st['pf']:.2f}・勝率{st['wr']:.0f}%・"
                        f"1日{st['perday']:.2f}回。倍のコストで年{st2['a']:+.2f}%。" + "・".join(f"{a}だけ年{per[a]['a']:+.2f}%（安定度{per[a]['s']:.2f}）" for a in COINS),
                   **st["r"])
        bk = max(res, key=lambda k: res[k][1]["s1"] if res[k][1]["s1"] == res[k][1]["s1"] else -9)
        best[pid] = (bk, *res[bk])
        print(f"  → 前半の安定度で選ぶと「{bk}」")
    # 選んだ形の確かめと複利
    print("\n==== 選んだ形：確かめ（倍のコスト・向きだけランダム）と複利（5,000円・500円でやり直し・毎月始めて12か月）")
    summary = {}
    for pid, (bk, T, st) in best.items():
        st2 = strength(T, cm=2.0)
        p = rand_p(T)
        per = {a: strength(T, coins=(a,)) for a in COINS}
        p1 = st["a"] > 0 and st["a1"] > 0 and st["a2"] > 0 and st["perday"] <= 4
        coin1 = [a for a in COINS if per[a]["a"] > 0 and per[a]["a1"] > 0 and per[a]["a2"] > 0]
        p2 = p1 and st2["a"] > 0 and p <= 5 and bool(coin1)
        kf = kelly(T)
        print(f"\n  {pid} {bk}：1次{'合格' if p1 else '不合格'}・2次{'合格' if p2 else '不合格'}（倍のコスト{st2['a']:+.1f}%・ランダムの上位{p:.0f}%・"
              f"1次を通る銘柄{'・'.join(coin1) or 'なし'}）｜前半の取引で伸びが一番大きい量：ATR1本分で資金の{kf * 100:.2f}%")
        comp = {}
        for r in RISKS:
            R = rolling(T, r, fx)
            comp[r] = (R, summ(R, H1S), summ(R, H2S), summ(R, STARTS))
            a1, a2 = comp[r][1], comp[r][2]
            full = compound(T, r, fx, START, END + pd.Timedelta(days=1))
            f24 = compound(T, r, fx, SPLIT, END + pd.Timedelta(days=1))
            print(f"    r={r * 100:3g}%：前半に始めた1年 中央値{a1['med']:>10,.0f}円（下から1割{a1['p10']:>9,.0f}・上から1割{a1['p90']:>11,.0f}）"
                  f"なくなった{a1['ruin']:3.0f}%・10倍{a1['reach']:3.0f}% ｜後半 中央値{a2['med']:>10,.0f}円（{a2['p10']:>9,.0f}〜{a2['p90']:>11,.0f}）"
                  f"なくなった{a2['ruin']:3.0f}%・10倍{a2['reach']:3.0f}% ｜2021年から続けると{full['end']:>13,.0f}円（入れ直し{full['resets']}回）"
                  f"・2024年からだと{f24['end']:>11,.0f}円（{f24['resets']}回）")
        ok = [r for r in RISKS if comp[r][1]["ruin"] <= 20]
        rsel = max(ok, key=lambda r: comp[r][1]["med"]) if ok else min(RISKS)
        a2 = comp[rsel][2]
        p3 = p2 and a2["med"] > JPY0 and a2["ruin"] <= 20
        verdict = "3次合格" if p3 else ("2次合格・3次不合格" if p2 else ("1次合格・2次不合格" if p1 else "1次不合格"))
        print(f"    → 前半で選んだ量 r={rsel * 100:g}%：後半に始めた1年の中央値{a2['med']:,.0f}円・なくなった{a2['ruin']:.0f}%。{verdict}")
        summary[pid] = dict(name=bk, st=st, st2=st2, p=p, per=per, kelly=kf, comp=comp, rsel=rsel, verdict=verdict, coin1=coin1)
    extra(X, days, fx, best, summary)
    return summary


def extra(X, days, fx, best, summary):
    """追加：量を8〜20%まで広げる・8時20分の形を翌朝8時20分に決済・SOLのコストを往復0.05%に。"""
    print("\n==== 追加1 量を広げる（3次合格の形）：r＝8・12・20%")
    for pid, v in summary.items():
        if not v["verdict"].startswith("3次"):
            continue
        T = best[pid][1]
        for r in (0.08, 0.12, 0.20):
            R = rolling(T, r, fx)
            a1, a2 = summ(R, H1S), summ(R, H2S)
            full = compound(T, r, fx, START, END + pd.Timedelta(days=1))
            f24 = compound(T, r, fx, SPLIT, END + pd.Timedelta(days=1))
            print(f"  {pid} r={r * 100:3g}%：前半 中央値{a1['med']:>10,.0f}円（{a1['p10']:>9,.0f}〜{a1['p90']:>11,.0f}）なくなった{a1['ruin']:3.0f}%・10倍{a1['reach']:3.0f}% ｜"
                  f"後半 中央値{a2['med']:>10,.0f}円（{a2['p10']:>9,.0f}〜{a2['p90']:>11,.0f}）なくなった{a2['ruin']:3.0f}%・10倍{a2['reach']:3.0f}% ｜"
                  f"2021年から{full['end']:>14,.0f}円（入れ直し{full['resets']}回）・2024年から{f24['end']:>12,.0f}円（{f24['resets']}回）")
    print("\n==== 追加2 XC04 を翌朝8時20分に決済（手で回す形。買いはスワップを払う）")
    def xc04n(a):
        x = X[a]
        s, m = x["s"], x["sm"]
        ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
        A = s["atr"]
        ok = np.isfinite(ph)
        return pd.concat([brk820n(a, x, ph, nan(m), ph - A, nan(m), ph + 2 * A, nan(m), ok),
                          brk820n(a, x, nan(m), pl, nan(m), pl + A, nan(m), pl - 2 * A, ok)], ignore_index=True)
    T = both(xc04n)
    st, st2 = strength(T), strength(T, cm=2.0)
    per = {a: strength(T, coins=(a,)) for a in COINS}
    print(f"  独立・損切りATR×1・利確ATR×2・翌朝8時20分に決済：年{st['a']:+.1f}% 落込{st['dd']:.1f}% 安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}）"
          f" PF{st['pf']:.2f} 1日{st['perday']:.1f}回 ｜倍のコスト{st2['a']:+.1f}% ｜" + " ".join(f"{a}{per[a]['a']:+.1f}%（{per[a]['s']:.2f}・後半{per[a]['s2']:.2f}）" for a in COINS))
    record(グループ=GROUP, 計画ID="XC04", 名前="XC04 8時20分・直近24時間の高値・安値・独立・損切りATR×1・利確ATR×2・翌朝8時20分に決済", 銘柄="ETH,SOL",
           時間足="5分足", コストの前提="Vantage CFD（ETH往復0.05%・SOL往復0.10%は仮）・買いのスワップ年35%（SOLは仮）",
           メモ=f"手で回す形（朝8時20分の注文と決済だけ）。前半＝2021〜2023年・後半＝2024年〜。安定度 前半{st['s1']:.2f}・後半{st['s2']:.2f}。PF{st['pf']:.2f}。"
                + "・".join(f"{a}だけ年{per[a]['a']:+.2f}%（安定度{per[a]['s']:.2f}）" for a in COINS), **st["r"])
    for coins, lab in ((COINS, "ETH＋SOL"), (("ETH",), "ETHだけ")):
        Tc = T[T.coin.isin(coins)]
        for r in (0.02, 0.05, 0.08, 0.12):
            R = rolling(Tc, r, fx)
            a1, a2 = summ(R, H1S), summ(R, H2S)
            full = compound(Tc, r, fx, START, END + pd.Timedelta(days=1))
            f24 = compound(Tc, r, fx, SPLIT, END + pd.Timedelta(days=1))
            print(f"    {lab} r={r * 100:3g}%：前半 中央値{a1['med']:>9,.0f}円 なくなった{a1['ruin']:3.0f}% ｜後半 中央値{a2['med']:>9,.0f}円（{a2['p10']:>8,.0f}〜{a2['p90']:>10,.0f}）"
                  f"なくなった{a2['ruin']:3.0f}%・10倍{a2['reach']:3.0f}% ｜2021年から{full['end']:>13,.0f}円（{full['resets']}回）・2024年から{f24['end']:>11,.0f}円（{f24['resets']}回）")
    print("\n==== 追加3 SOLのコストを往復0.05%にした時（選んだ形のSOLだけ）")
    old = COST["SOL"]
    for pid, (bk, T, st) in best.items():
        COST["SOL"] = old
        a = strength(T, coins=("SOL",))
        COST["SOL"] = 0.0005
        T2 = T.copy()
        T2.loc[T2.coin == "SOL", "costR"] = T2.loc[T2.coin == "SOL", "costR"] * 0.5
        b = strength(T2, coins=("SOL",))
        print(f"  {pid} {bk[:34]:34s} SOL 往復0.10%：年{a['a']:+5.1f}%（{a['s']:5.2f}）→ 往復0.05%：年{b['a']:+5.1f}%（{b['s']:5.2f}・前半{b['s1']:5.2f}・後半{b['s2']:5.2f}）")
    COST["SOL"] = old


if __name__ == "__main__":
    main(sys.argv[1])
