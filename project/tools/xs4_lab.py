#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジ（計画書 project/research/ethsol_plan.md）第4回：量の工夫・形の比べ・組み合わせ・順番の入れ替え・残り。

候補は第2回の「ETHだけ・朝8時20分の形＋昼12時半の形」（どちらも翌朝8時20分に決済）。複利はスワップを入れた計算（2026-12-05 に直した後）。
  XA04 1日の損失の上限（いつでも止める／昼12時半に見て止める）　XA05 連敗・連勝で量を変える
  XA06 資金が増えたら量の%を下げる　XA07 毎月、増えた分の一部を引き出す　XA08 やり直しの線（500・1,000・2,500円）
  XA09 証拠金（同時に持つ建玉の合計が資金の何倍か）と最大ロット
  XB07 S1・R02（翌朝まで持つ形、今のLINE通知と同じ決まり）をSOLで　XB08 ETHだけ・SOLだけ・両方で回した時
  XH01 ETHとSOLの取引の重なり　XH02 2〜4つの形を重ねる（1日4回まで。夜の形を翌朝8時20分にまとめて決済する形、上下を別々の注文にした形も）
  XH03 今のLINE通知（ETHのR02）との月の動きの比べ
  XK03 日を引き直した複利（1,000回）　XK04 SOLの2021年の大相場を除く　XL02 SOLのネットワークが止まった日を除く
量・コスト・複利の決まりは第1〜3回と同じ（xs1_lab.py・xs2_lab.py・xs3_lab.py）。結果は results.csv（グループ「計画・ETHSOL第4回」）と ethsol_plan.csv。
使い方: python3 project/tools/xs4_lab.py <キャッシュ（第1回と同じもの）>
"""
import os
import sys

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt2_lab as D2  # noqa: E402
import dt3_lab as D3  # noqa: E402
import xs1_lab as XL  # noqa: E402
import xs2_lab as X2  # noqa: E402
import xs3_lab as X3  # noqa: E402  （読み込むと X2.GROUP が第3回になるので、下で第4回に戻す）
from registry import drop  # noqa: E402

GROUP = "計画・ETHSOL第4回"
X2.GROUP = GROUP
COINS, nan, D0, SH = XL.COINS, XL.nan, XL.D0, XL.SH
C0 = D0 + pd.Timedelta(minutes=5 * SH)          # 日本時間8時20分の区切りの起点（UTC23時20分）
DAY = pd.Timedelta(days=1)
FULL = (XL.START, XL.END + DAY)                  # 2021年1月〜2026年11月25日を続けて回す
LATE = (XL.SPLIT, XL.END + DAY)                  # 2024年1月から続けて回す
MANUAL = "朝・昼の注文だけ"
# SOLのネットワークが止まった・大きく遅くなった日（UTC）。Solana財団の報告と報道で確かめた日付。前後1日も除く
OUTAGES = ("2021-09-14", "2022-01-22", "2022-04-30", "2022-06-01", "2022-10-01", "2023-02-25", "2024-02-06")


# ---------------------------------------------------------------- 共通
def cat(*Ts):
    return pd.concat(Ts, ignore_index=True)


def cday(T):
    """8時20分区切りの日の番号。"""
    return ((T.te - C0) // DAY).to_numpy()


def rr(T):
    return (T.w * (T.gross - T.costR)).to_numpy()


def csum(T, fx, rs=(0.05, 0.08)):
    out = {}
    for r in rs:
        R = XL.rolling(T, r, fx)
        a1, a2 = XL.summ(R, XL.H1S), XL.summ(R, XL.H2S)
        h = R[R.index.isin(XL.H1S) | R.index.isin(XL.H2S)]
        out[r] = dict(m1=a1["med"], m2=a2["med"], p10=a2["p10"], p90=a2["p90"], ruin1=a1["ruin"], ruin2=a2["ruin"], reach2=a2["reach"],
                      ddm=float(h.mdd.median()), ddx=float(h.mdd.max()))
    return out


def cfmt(cs):
    parts = []
    for r, v in cs.items():
        ru = "".join(f"・なくなった{h}{v[k]:.0f}%" for h, k in (("前半", "ruin1"), ("後半", "ruin2")) if v[k])
        parts.append(f"量{r * 100:g}%：前半{v['m1']:,.0f}円・後半{v['m2']:,.0f}円（{v['p10']:,.0f}〜{v['p90']:,.0f}）{ru}・落ち込み中央値{v['ddm']:.0f}%・最大{v['ddx']:.0f}%")
    return " ｜ ".join(parts)


def item(pid, title, variants, fx, rs=(0.05, 0.08)):
    res, bk = X2.run(pid, title, variants)
    print("  複利（5,000円・毎月始めた1年の中央値。前半＝2021〜2022年に始めた1年、後半＝2024年以降。かっこは後半の下から1割〜上から1割）")
    for k, v in res.items():
        print(f"    {k[:44]:44s} " + cfmt(csum(v["T"], fx, rs)))
    return res, bk


def sub_metrics(T, coins, since=None, drop_mask=None):
    t = T if drop_mask is None else T[~drop_mask]
    x = XL.daily_pnl(t, coins=coins)
    if since is not None:
        x = x[x.index >= since]
    m = XL.RG._metrics(x)
    return m["annual"], m["stab"]


# ---------------------------------------------------------------- 複利（引き出し・量の段階・やり直しの線・建玉の大きさも見る）
def sim(T, fx, t_from, t_to, r, rsched=None, start=XL.JPY0, reset=XL.RESET, wd=0.0):
    """XL.compound と同じ複利に、次を足したもの。rsched：[(資金の線, r), ...]（線を超えたらその r）。wd：月が変わった時、前の月に増えた分の
    この割合を引き出す。資金が reset 以下になったら start まで入れ直す（入れた額を数える）。同時に持つ建玉の合計（入った時の値段×量）÷資金も見る。"""
    t = T[(T.te >= t_from) & (T.te < t_to)]
    n = len(t)
    out = dict(end=start, resets=0, dep=start, wdr=0.0, mdd=0.0, maxlev=0.0, medlev=0.0, maxlots=0.0, reach=False)
    if not n:
        return out
    te, tx = t.te.to_numpy(), t.tx.to_numpy()
    ev = np.r_[te, tx]
    kind = np.r_[np.ones(n, int), np.zeros(n, int)]
    idx = np.r_[np.arange(n), np.arange(n)]
    order = np.lexsort((kind, ev))
    mon = pd.DatetimeIndex(ev[order])
    mkey = (mon.year * 12 + mon.month).to_numpy()
    fxd = fx.reindex(pd.DatetimeIndex(te).normalize()).to_numpy()
    e, A, w = t.e.to_numpy(), t.A.to_numpy(), t.w.to_numpy()
    mv = t.gross.to_numpy() * A
    c = np.array([XL.COST[a] for a in t.coin])
    ct = np.array([XL.CONTRACT[a] for a in t.coin])
    lots, notion = np.zeros(n), np.zeros(n)
    eq, dep, wdr, resets, peak, mdd, reach = start, start, 0.0, 0, start, 0.0, False
    opn, levs, maxlots = 0.0, [], 0.0
    m0, meq = mkey[0], start
    for p, j in enumerate(order):
        i = idx[j]
        if wd > 0 and mkey[p] != m0:
            g = eq - meq
            if g > 0:
                take = wd * g
                eq -= take
                wdr += take
                peak = max(peak - take, eq)
            m0, meq = mkey[p], eq
        r_now = r
        if rsched:
            for th, rv in rsched:
                if eq >= th:
                    r_now = rv
        if kind[j] == 1:
            lots[i] = max(round(r_now * eq * w[i] / (A[i] * ct[i] * fxd[i]) / 0.01) * 0.01, 0.01)
            notion[i] = lots[i] * ct[i] * e[i] * fxd[i]
            opn += notion[i]
            levs.append(opn / eq)
            maxlots = max(maxlots, lots[i])
        else:
            opn -= notion[i]
            eq += lots[i] * ct[i] * (mv[i] - c[i] * e[i]) * fxd[i]
            peak = max(peak, eq)
            mdd = max(mdd, (peak - eq) / peak)
            reach = reach or eq >= 10 * start
            if eq <= reset:
                resets += 1
                dep += start - eq
                eq, peak = start, start
    return dict(end=eq, resets=resets, dep=dep, wdr=wdr, mdd=mdd * 100, maxlev=max(levs), medlev=float(np.median(levs)), maxlots=maxlots, reach=reach)


def sroll(T, fx, r, **kw):
    return pd.DataFrame([dict(start=s0, **sim(T, fx, s0, s0 + pd.DateOffset(months=12), r, **kw)) for s0 in XL.STARTS]).set_index("start")


def half(R, sel, col="end"):
    g = R.loc[R.index.isin(sel)]
    return g[col].median()


# ---------------------------------------------------------------- XA04・XA05
def daycap(T, k, noon=False):
    """その日（8時20分区切り）の確定した損失が k R に届いたら、その後は入らない。noon＝True は、昼12時半に1回だけ見て止める
    （12時半までに確定した損失が k R 以上なら、昼の注文を出さず、まだ約定していない朝の注文も取り消す）。"""
    T = T.sort_values("te", kind="stable").reset_index(drop=True)
    R, d = rr(T), cday(T)
    te, tx = T.te.to_numpy(), T.tx.to_numpy()
    keep = np.ones(len(T), bool)
    for dd in np.unique(d):
        ids = np.where(d == dd)[0]
        nt = np.datetime64(C0 + int(dd) * DAY + pd.Timedelta(minutes=250))
        taken = []
        for i in ids:
            if noon and te[i] < nt:
                taken.append(i)
                continue
            chk = nt if noon else te[i]
            if sum(R[j] for j in taken if tx[j] <= chk) <= -k:
                keep[i] = False
            else:
                taken.append(i)
    return T[keep].reset_index(drop=True)


def last_closed(T, n):
    """入る時点で決済が済んでいる取引のうち、直近 n 回の結果（入る順に並べた T に対して）。"""
    R = rr(T)
    te, tx = T.te.to_numpy(), T.tx.to_numpy()
    oe = np.argsort(tx, kind="stable")
    stx = tx[oe]
    out = []
    for i in range(len(T)):
        k = np.searchsorted(stx, te[i], side="right")
        out.append(R[oe[k - n:k]] if k >= n else None)
    return out


def streak(T, n, up, dn):
    T = T.sort_values("te", kind="stable").reset_index(drop=True)
    mult = np.ones(len(T))
    for i, res in enumerate(last_closed(T, n)):
        if res is not None:
            if (res < 0).all():
                mult[i] = up
            elif (res > 0).all():
                mult[i] = dn
    T = T.copy()
    T["w"] = T.w * mult
    return T


def cond_table(T, n=2):
    T = T.sort_values("te", kind="stable").reset_index(drop=True)
    R = rr(T)
    g = []
    for res in last_closed(T, n):
        g.append("—" if res is None else ("連敗の後" if (res < 0).all() else ("連勝の後" if (res > 0).all() else "勝ち負けまじり")))
    df = pd.DataFrame(dict(g=g, R=R))
    return df.groupby("g").R.agg(回数="size", 勝率=lambda v: (v > 0).mean() * 100, 平均R="mean")


# ---------------------------------------------------------------- XB07（S1・R02）
def s1(a, X):
    """S1：日本時間9時に、自分の始値が5日平均より上なら始値＋前日の値幅×0.8に買い、下なら−0.8に売り（売りは半分）。翌朝9時に決済。"""
    x, nd = X[a], X[a]["nd"]
    d = x["odir"][:nd]
    up = np.where(d > 0, x["dO"] + 0.8 * x["rng"], np.nan)
    dn = np.where(d < 0, x["dO"] - 0.8 * x["rng"], np.nan)
    return X2.day5(a, X, up, dn, nan(nd), nan(nd), nan(nd), nan(nd), 0, 287, 288, np.isfinite(x["rng"]),
                   w=lambda s: np.where(s > 0, 1.0, 0.5))


def r02(a, X, streak_on=True):
    """R02（今のLINE通知と同じ決まり）：8時20分区切り。BTCの8時20分の値段が5日平均より上なら買い・下なら売り。静かな日（10日のばらつき＜過去1年の中央値）だけ。
    始値±前日の値幅×0.8に逆指値（23時間まで）、翌朝8時20分に決済。売りは半分。直近2日の取引が全部負けなら2倍、前日の取引が全部勝ちなら0.5倍。"""
    x = X[a]
    s, m, S = x["s"], x["sm"], x["S"]
    d = s["sdir"][:m]
    up = np.where(d > 0, s["dO"][:m] + 0.8 * s["rng"][:m], np.nan)
    dn = np.where(d < 0, s["dO"][:m] - 0.8 * s["rng"][:m], np.nan)
    ok = s["quiet"][:m] & np.isfinite(s["atr"][:m]) & np.isfinite(s["rng"][:m])
    o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.zeros(m, np.int64), np.full(m, 275, np.int64), np.full(m, 288, np.int64),
                 up, dn, nan(m), nan(m), nan(m), nan(m), nan(m), np.zeros(m, np.int64), ok)
    T = X2.add_swap(XL.table(a, x, o, 5, C0, s["atr"], w=lambda sd: np.where(sd > 0, 1.0, 0.5)))
    if streak_on:
        T = T.sort_values("te").reset_index(drop=True)
        day = cday(T)
        res = dict(zip(day, ((T.gross - T.costR) > 0).to_numpy()))
        mult = []
        for dd in day:
            r1 = [res[k] for k in (dd - 1,) if k in res]
            r2 = [res[k] for k in (dd - 2, dd - 1) if k in res]
            mult.append(2.0 if (r2 and not any(r2)) else (0.5 if (r1 and all(r1)) else 1.0))
        T["w"] = T.w * np.array(mult)
    return T


# ---------------------------------------------------------------- XH
def ta03_820(a, X, days, indep=False):
    """夜の形（TA03：ニューヨークの最初の30分のレンジを抜けた向き・平日だけ）の決済を、米国株の終わり（日本時間5時、冬は6時）から
    翌朝8時20分に変えた形。翌朝まで持つ買いはスワップの時刻をまたぐので、スワップを引く。
    indep=False：上下どちらかが約定したら、もう片方は取り消す（OCO。元のTA03と同じ）。注文は米国株の終わりで取り消す。
    indep=True：上下を別々の注文として置き、翌朝8時15分まで残す（手で置く時の形。片方が損切りになった値段で、もう片方が約定しうる）。"""
    us, wk = XL.VX.summer(days), days.dayofweek.to_numpy() < 5
    x, nd = X[a], X[a]["nd"]
    s0 = np.where(us, 162, 174)
    cols = s0[:, None] + np.arange(6)[None, :]
    hi = np.take_along_axis(x["F"]["H"][:nd * 288].reshape(nd, 288), cols, 1).max(1)
    lo = np.take_along_axis(x["F"]["L"][:nd * 288].reshape(nd, 288), cols, 1).min(1)
    n, x820 = nan(nd), np.full(nd, 280)
    if not indep:
        return X2.add_swap(XL.brk5(a, x, hi, lo, lo, hi, n, n, s0 + 6, np.where(us, 239, 251), x820, wk))
    end = np.full(nd, 279)
    return cat(X2.add_swap(XL.brk5(a, x, hi, n, lo, n, n, n, s0 + 6, end, x820, wk)),
               X2.add_swap(XL.brk5(a, x, n, lo, n, hi, n, n, s0 + 6, end, x820, wk)))


def cap_day(T, nmax=4):
    """1日（8時20分区切り）に入るのは、早く約定した順に nmax 回まで。"""
    T = T.sort_values("te", kind="stable").reset_index(drop=True)
    d = cday(T)
    k = pd.Series(d).groupby(d).cumcount().to_numpy()
    return T[k < nmax].reset_index(drop=True)


def overlap(T):
    E, S_ = T[T.coin == "ETH"], T[T.coin == "SOL"]
    de, ds = set(zip(cday(E), E.side)), set(zip(cday(S_), S_.side))
    same = np.mean([k in ds for k in de]) * 100
    pe = pd.Series(rr(E)).groupby(cday(E)).sum()
    ps = pd.Series(rr(S_)).groupby(cday(S_)).sum()
    both = pe.index.intersection(ps.index)
    corr = pe.loc[both].corr(ps.loc[both])
    lose2 = ((pe.loc[both] < 0) & (ps.loc[both] < 0)).mean() * 100
    return same, corr, lose2, len(both) / max(len(pe), 1) * 100


def monthly(T):
    return XL.daily_pnl(T).resample("ME").sum()


# ---------------------------------------------------------------- XK03 日を引き直した複利
@njit
def _mc(kind, tr, ptr, samp, r, e, A, mv, c, ct, fxd, w, start, reset):
    runs, nd = samp.shape
    lots = np.zeros(e.shape[0])
    end, ruin, reach, mdd = np.empty(runs), np.zeros(runs), np.zeros(runs), np.zeros(runs)
    for k in range(runs):
        eq, peak, dd = start, start, 0.0
        for q in range(nd):
            d = samp[k, q]
            for p in range(ptr[d], ptr[d + 1]):
                i = tr[p]
                if kind[p] == 1:
                    lt = np.round(r * eq * w[i] / (A[i] * ct[i] * fxd[i]) / 0.01) * 0.01
                    lots[i] = lt if lt > 0.01 else 0.01
                else:
                    eq += lots[i] * ct[i] * (mv[i] - c[i] * e[i]) * fxd[i]
                    if eq > peak:
                        peak = eq
                    v = (peak - eq) / peak
                    if v > dd:
                        dd = v
                    if eq >= 10 * start:
                        reach[k] = 1.0
                    if eq <= reset:
                        ruin[k] = 1.0
                        eq, peak = start, start
        end[k], mdd[k] = eq, dd * 100
    return end, ruin, reach, mdd


def mc_prep(T, fx):
    t = T[(T.te >= XL.START) & (T.te < XL.END + DAY)].sort_values("te").reset_index(drop=True)
    d = cday(t)
    dmin, dmax = int((pd.Timestamp(XL.START) - C0) // DAY), int((pd.Timestamp(XL.END) - C0) // DAY)
    kinds, trs, ptr = [], [], [0]
    te, tx = t.te.to_numpy(), t.tx.to_numpy()
    for dd in range(dmin, dmax + 1):
        ids = np.where(d == dd)[0]
        ev = sorted([(te[i], 1, i) for i in ids] + [(tx[i], 0, i) for i in ids], key=lambda z: (z[0], z[1]))
        kinds += [z[1] for z in ev]
        trs += [z[2] for z in ev]
        ptr.append(len(kinds))
    arr = dict(kind=np.array(kinds, np.int64), tr=np.array(trs, np.int64), ptr=np.array(ptr, np.int64),
               e=t.e.to_numpy(float), A=t.A.to_numpy(float), mv=(t.gross * t.A).to_numpy(float),
               c=np.array([XL.COST[a] for a in t.coin]), ct=np.array([XL.CONTRACT[a] for a in t.coin]),
               fxd=fx.reindex(pd.DatetimeIndex(t.te).normalize()).to_numpy(float), w=t.w.to_numpy(float))
    first_late = int((pd.Timestamp(XL.SPLIT) - C0) // DAY) - dmin
    return arr, dmax - dmin + 1, first_late


def mc(T, fx, rs=(0.03, 0.05, 0.08, 0.12), runs=1000, seed=11, start=XL.JPY0, reset=XL.RESET, late_only=False):
    a, ndays, fl = mc_prep(T, fx)
    rng = np.random.default_rng(seed)
    out = {}
    pools = (("2024年以降の日から", fl),) if late_only else (("2021〜2026年の日から", 0), ("2024年以降の日から", fl))
    for lab, lo in pools:
        samp = rng.integers(lo, ndays, size=(runs, 365)).astype(np.int64)
        for r in rs:
            end, ruin, reach, mdd = _mc(a["kind"], a["tr"], a["ptr"], samp, r, a["e"], a["A"], a["mv"], a["c"], a["ct"], a["fxd"], a["w"],
                                        float(start), float(reset))
            out[(lab, r)] = dict(med=np.median(end), p10=np.quantile(end, 0.1), p90=np.quantile(end, 0.9), ruin=ruin.mean() * 100,
                                 reach=reach.mean() * 100, loss=(end < start).mean() * 100, ddm=np.median(mdd), dd90=np.quantile(mdd, 0.9))
    return out


# ---------------------------------------------------------------- 本体
def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    X2.BAR = "5分足"
    am = {a: X2.hl820(a, X, 1.0, 2.0, 288) for a in COINS}
    pm = {a: X2.range_brk(a, X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC") for a in COINS}
    C = cat(am["ETH"], pm["ETH"])
    nr4 = {a: X2.hl820(a, X, 1.0, 2.0, 288, mask=X2.nr_mask(X, 4)) for a in COINS}
    F = XL.forms(X, days)
    ta = F["XB01"]["TA03 ニューヨーク30分・平日だけ"]()
    xc04 = F["XC04"]["8時20分・直近24時間の高値・安値・独立・損切りATR×1・利確ATR×2"]()
    vw = {}
    for a in COINS:
        x = X[a]
        dev = (x["C"] - D3.vwap(x)) / x["atr"][x["bd"]]
        vw[a] = X2.add_swap(X3.sigT(a, x, np.where(dev > 1.0, -1.0, np.where(dev < -1.0, 1.0, 0.0)), 16))

    # 確かめ：直した複利で、第2回の朝＋昼（量5%・後半の中央値）と同じか。sim と XL.compound が同じか
    m2 = XL.summ(XL.rolling(C, 0.05, fx), XL.H2S)["med"]
    s2 = half(sroll(C, fx, 0.05), XL.H2S)
    print(f"確かめ：朝＋昼・量5%・後半に始めた1年の中央値 {m2:,.0f}円（sim {s2:,.0f}円）")
    assert abs(m2 - s2) < 1

    # ---------------- XA04 1日の損失の上限
    v = {"上限なし（基準）": ((lambda: C), MANUAL)}
    for k in (1.0, 1.5, 2.0):
        v[f"その日の損失が{k:g}Rに届いたら、その日はもう入らない"] = ((lambda k=k: daycap(C, k)), "その日の損失を見ながら（自動売買か、こまめに見る）")
        v[f"昼12時半に見て、損失が{k:g}R以上なら昼は入らず朝の残りも取り消す"] = ((lambda k=k: daycap(C, k, noon=True)), MANUAL)
    res_a4, _ = item("XA04", "1日の損失の上限（ETHの朝＋昼）", v, fx)

    # ---------------- XA05 連敗・連勝で量を変える
    print("\n  直近2回の結果ごとの、次の取引（ETHの朝＋昼）")
    print(cond_table(C, 2).round(2).to_string().replace("\n", "\n    "))
    v = {"量はいつも同じ（基準）": ((lambda: C), MANUAL)}
    for n in (2, 3):
        for up, dn in ((1.5, 1.0), (1.0, 0.5), (1.5, 0.5)):
            v[f"直近{n}回が全部負けなら×{up:g}・全部勝ちなら×{dn:g}"] = ((lambda n=n, up=up, dn=dn: streak(C, n, up, dn)), MANUAL)
    res_a5, _ = item("XA05", "連敗・連勝で量を変える（ETHの朝＋昼）", v, fx)
    print("  平均の量をそろえた比べ（量を変える形の平均の倍率を、量を変えない形の量にかけた時。量5%）")
    for k, vv in res_a5.items():
        mw = float(vv["T"].w.mean())
        if abs(mw - 1) < 1e-9:
            continue
        same = XL.summ(XL.rolling(C, 0.05 * mw, fx), XL.H2S)["med"]
        same1 = XL.summ(XL.rolling(C, 0.05 * mw, fx), XL.H1S)["med"]
        print(f"    {k:34s} 平均の倍率{mw:.2f} → 量を変えずに{5 * mw:.1f}%にすると 前半{same1:,.0f}円・後半{same:,.0f}円")

    # ---------------- XA06 資金が増えたら量の%を下げる・XA09 建玉の大きさ
    print("\n==== XA06 資金が増えたら量の%を下げる（ETHの朝＋昼）・XA09 同時に持つ建玉の合計と最大ロット")
    plans = [("量5%のまま", 0.05, None), ("量8%のまま", 0.08, None), ("量12%のまま", 0.12, None),
             ("8%→5万円から5%→50万円から3%", 0.08, [(50_000, 0.05), (500_000, 0.03)]),
             ("12%→5万円から8%→50万円から5%", 0.12, [(50_000, 0.08), (500_000, 0.05)]),
             ("5%→5万円から3%→50万円から2%", 0.05, [(50_000, 0.03), (500_000, 0.02)])]
    for lab, r, sch in plans:
        f, l8 = sim(C, fx, *FULL, r, rsched=sch), sim(C, fx, *LATE, r, rsched=sch)
        R = sroll(C, fx, r, rsched=sch)
        h = R[R.index.isin(XL.H1S) | R.index.isin(XL.H2S)]
        print(f"  {lab:28s} 2021年1月から続けると{f['end']:>13,.0f}円（落ち込み最大{f['mdd']:.0f}%・入れ直し{f['resets']}回）"
              f"・2024年1月からだと{l8['end']:>11,.0f}円（{l8['mdd']:.0f}%）｜1年：前半{half(R, XL.H1S):,.0f}円・後半{half(R, XL.H2S):,.0f}円・"
              f"落ち込み中央値{h.mdd.median():.0f}%・最大{h.mdd.max():.0f}% ｜建玉の合計は資金の最大{f['maxlev']:.1f}倍（中央値{f['medlev']:.1f}倍）・"
              f"1回の最大{f['maxlots']:.2f}ロット")
    e24 = X["ETH"]["s"]["dO"]
    cyc = pd.DatetimeIndex(C0 + pd.to_timedelta(np.arange(len(e24)), unit="D"))
    p24 = np.nanmedian(e24[(cyc >= XL.SPLIT) & (cyc <= XL.END)])
    fx24 = fx[fx.index >= XL.SPLIT].median()
    print(f"  0.01ロット（0.01ETH）の建玉：2024年以降の値段の中央値{p24:,.0f}ドル×ドル円{fx24:.0f}円で約{0.01 * p24 * fx24:,.0f}円"
          f"（5,000円の{0.01 * p24 * fx24 / 5000:.1f}倍。朝の上下と昼が全部約定すると約{3 * 0.01 * p24 * fx24 / 5000:.1f}倍）")

    # ---------------- XA07 引き出し
    print("\n==== XA07 毎月、前の月に増えた分の一部を引き出す（ETHの朝＋昼）")
    for r in (0.05, 0.08):
        for wd in (0.0, 0.5, 1.0):
            f = sim(C, fx, *FULL, r, wd=wd)
            R = sroll(C, fx, r, wd=wd)
            R["net"] = R.end + R.wdr - R.dep
            print(f"  量{r * 100:g}%・{'引き出さない' if wd == 0 else f'増えた分の{wd * 100:.0f}%を引き出す':16s} 1年（後半に始めた中央値）：口座{half(R, XL.H2S):,.0f}円・"
                  f"引き出し{half(R, XL.H2S, 'wdr'):,.0f}円・入れた額{half(R, XL.H2S, 'dep'):,.0f}円 → 増えた額{half(R, XL.H2S, 'net'):,.0f}円"
                  f"（前半{half(R, XL.H1S, 'net'):,.0f}円）｜2021年1月から続けると 口座{f['end']:,.0f}円＋引き出し{f['wdr']:,.0f}円−入れた額{f['dep']:,.0f}円"
                  f"＝{f['end'] + f['wdr'] - f['dep']:,.0f}円（入れ直し{f['resets']}回）")

    # ---------------- XA08 やり直しの線
    print("\n==== XA08 やり直しの線（資金がこの額以下になったら、5,000円まで入れ直す）")
    stress = [("朝＋昼・量12%", C, 0.12), ("朝＋昼・すべり片道0.05%・量8%", X3.slip(C, 0.0005), 0.08),
              ("朝＋昼・すべり片道0.05%・量12%", X3.slip(C, 0.0005), 0.12), ("XC04（ETH＋SOL・日本時間5時に決済）・量12%", xc04, 0.12)]
    for lab, T, r in stress:
        for L in (500.0, 1000.0, 2500.0):
            f = sim(T, fx, *FULL, r, reset=L)
            R = sroll(T, fx, r, reset=L)
            R["net"] = R.end - R.dep
            h = R[R.index.isin(XL.H1S) | R.index.isin(XL.H2S)]
            print(f"  {lab:34s} {L:>5,.0f}円以下で入れ直す：2021年1月から続けると 入れた額{f['dep']:>7,.0f}円（入れ直し{f['resets']}回）・"
                  f"終わり{f['end']:>11,.0f}円 ｜1年：入れ直した1年{(h.resets > 0).mean() * 100:3.0f}%・増えた額（終わり−入れた額）の中央値"
                  f" 前半{half(R, XL.H1S, 'net'):>7,.0f}円・後半{half(R, XL.H2S, 'net'):>8,.0f}円")

    # ---------------- XB07 S1・R02 をSOLで
    v = {}
    for a in COINS:
        v[f"S1（9時・自分の5日平均の向き）{a}"] = ((lambda a=a: s1(a, X)), "朝9時の注文だけ（翌朝まで持つ）")
        v[f"R02（今のLINE通知と同じ決まり）{a}"] = ((lambda a=a: r02(a, X)), "朝8時20分の注文だけ（翌朝まで持つ）")
        v[f"R02・量の倍率なし {a}"] = ((lambda a=a: r02(a, X, False)), "朝8時20分の注文だけ（翌朝まで持つ）")
    res_b7, _ = item("XB07", "S1・R02（翌朝まで持つ形）をSOLで（参考）", v, fx, rs=(0.01, 0.03))

    # ---------------- XB08・XH01 ETHだけ・SOLだけ・両方
    print("\n==== XB08 ETHだけ・SOLだけ・両方で回す ／ XH01 ETHとSOLの取引の重なり")
    fms = {"朝8時20分の形": cat(am["ETH"], am["SOL"]), "昼12時半の形": cat(pm["ETH"], pm["SOL"]),
           "朝＋昼": cat(am["ETH"], am["SOL"], pm["ETH"], pm["SOL"]), "TA03（夜のニューヨーク）": ta,
           "朝（前日の値幅が狭い日だけ・NR4）": cat(nr4["ETH"], nr4["SOL"])}
    for name, T in fms.items():
        print(f"  {name}")
        for cs in (("ETH",), ("SOL",), ("ETH", "SOL")):
            st = XL.strength(T, coins=cs)
            cc = csum(T[T.coin.isin(cs)], fx, (0.05,))[0.05]
            print(f"    {'＋'.join(cs):8s} 年{st['a']:+5.1f}% 安定度{st['s']:5.2f}（前半{st['s1']:5.2f}・後半{st['s2']:5.2f}）"
                  f" ｜量5%の1年：前半{cc['m1']:>7,.0f}円・後半{cc['m2']:>7,.0f}円・落ち込み中央値{cc['ddm']:.0f}%・最大{cc['ddx']:.0f}%")
        same, corr, lose2, both = overlap(T)
        print(f"    重なり：ETHが入った日のうち、SOLも同じ日・同じ向きに入った割合{same:.0f}%・両方入った日の損益の相関{corr:+.2f}・"
              f"両方入った日のうち両方負けた日{lose2:.0f}%")

    # ---------------- XH02 2〜4つの形を重ねる
    taE = ta[ta.coin == "ETH"]
    taN = ta03_820("ETH", X, days)
    taI = ta03_820("ETH", X, days, indep=True)
    v = {"朝＋昼（基準）": ((lambda: C), MANUAL),
         "朝＋昼＋夜（TA03・ETH）": ((lambda: cat(C, taE)), "朝・昼・夜（日本時間0時、夏は23時）の注文"),
         "朝＋昼＋夜（夜も翌朝8時20分に決済）": ((lambda: cat(C, taN)), "朝・昼・夜（日本時間0時、夏は23時）の注文。決済は翌朝8時20分にまとめて"),
         "朝＋昼＋夜（夜は上下別々の注文・翌朝8時20分に決済）": ((lambda: cat(C, taI)),
                                              "朝・昼・夜の注文（夜は上下を別々に置き、翌朝まで残す）。決済は翌朝8時20分にまとめて"),
         "朝（NR4の日だけ）＋昼": ((lambda: cat(nr4["ETH"], pm["ETH"])), MANUAL),
         "朝＋昼＋SOLのVWAP（自動）": ((lambda: cap_day(cat(C, vw["SOL"]), 4)), "朝・昼の注文＋自動売買", "5分足・15分足"),
         "朝＋昼＋夜＋SOLのVWAP（1日4回まで）": ((lambda: cap_day(cat(C, taE, vw["SOL"]), 4)), "朝・昼・夜の注文＋自動売買", "5分足・15分足")}
    item("XH02", "2〜4つの形を重ねる（1日4回まで、早く約定した順）", v, fx, rs=(0.03, 0.05, 0.08))
    print(f"  1日の回数の多い日：朝＋昼＋夜で4回入った日{(pd.Series(cday(cat(C, taE))).value_counts() >= 4).sum()}日")
    mt, mcand = monthly(taE), monthly(C)
    print(f"  夜（TA03・ETH）と朝＋昼の月の損益の相関{mt.corr(mcand):+.2f}")
    yr = pd.concat([mcand, mt], axis=1, keys=["c", "t"]).groupby(lambda d: d.year).sum()
    print("  年ごと（単利、資金に対する%）：" + " ".join(f"{y}年 朝＋昼{a:+.1f}%・夜{b:+.1f}%" for y, (a, b) in yr.iterrows()))
    for nm, T in (("朝＋昼＋夜・すべり片道0.02%", X3.slip(cat(C, taE), 0.0002)), ("夜（TA03・ETH）だけ", taE),
                  ("朝＋昼＋夜（夜も翌朝8時20分に決済）・すべり片道0.02%", X3.slip(cat(C, taN), 0.0002)),
                  ("夜（翌朝8時20分に決済）だけ", taN),
                  ("朝＋昼＋夜（夜は上下別々・翌朝8時20分に決済）・すべり片道0.02%", X3.slip(cat(C, taI), 0.0002)),
                  ("夜（上下別々・翌朝8時20分に決済）だけ", taI)):
        st = XL.strength(T)
        print(f"  {nm}：年{st['a']:+.1f}%・安定度{st['s']:.2f}（前半{st['s1']:.2f}・後半{st['s2']:.2f}） ｜" + cfmt(csum(T, fx, (0.05,))))
    print(f"  夜（翌朝8時20分に決済）と朝＋昼の月の損益の相関{monthly(taN).corr(mcand):+.2f}・上下別々なら{monthly(taI).corr(mcand):+.2f}")
    nI = pd.Series(cday(taI)).value_counts()
    print(f"  夜を上下別々に置くと、上下両方が約定した日{(nI >= 2).sum()}日（夜に入った日{len(nI)}日のうち）・"
          f"朝＋昼＋夜で1日の回数は平均{len(cat(C, taI)) / len(pd.unique(cday(cat(C, taI)))):.1f}回（取引した日あたり）・最大{pd.Series(cday(cat(C, taI))).value_counts().max()}回")
    for nm, T in (("朝＋昼", C), ("朝＋昼＋夜", cat(C, taE)), ("朝＋昼＋夜（夜も翌朝8時20分に決済）", cat(C, taN)),
                  ("朝＋昼＋夜（夜は上下別々・翌朝8時20分に決済）", cat(C, taI))):
        f = sim(T, fx, *FULL, 0.05)
        print(f"  {nm}・量5%：同時に持つ建玉の合計は資金の最大{f['maxlev']:.1f}倍（中央値{f['medlev']:.1f}倍）")

    # ---------------- XH03 今のLINE通知（ETHのR02）との比べ
    print("\n==== XH03 今のLINE通知（ETHのR02）と、候補（ETHの朝＋昼）の月の損益")
    r02e = r02("ETH", X)
    mc_, mr = monthly(C), monthly(r02e)
    both = pd.concat([mc_, mr], axis=1, keys=["c", "r"]).dropna()
    st_sum = (both.c + both.r)
    print(f"  月の損益の相関{both.c.corr(both.r):+.2f}・両方マイナスの月{((both.c < 0) & (both.r < 0)).mean() * 100:.0f}%"
          f"（候補がマイナスの月{(both.c < 0).mean() * 100:.0f}%・R02がマイナスの月{(both.r < 0).mean() * 100:.0f}%）"
          f"・2つを足した月の安定度{st_sum.mean() / st_sum.std() * np.sqrt(12):.2f}（候補{both.c.mean() / both.c.std() * np.sqrt(12):.2f}・"
          f"R02 {both.r.mean() / both.r.std() * np.sqrt(12):.2f}）")
    yr = both.groupby(both.index.year).sum()
    print("  年ごと（量を固定した単利、資金に対する%）：" + " ".join(f"{y}年 候補{a:+.1f}%・R02{b:+.1f}%" for y, (a, b) in yr.iterrows()))

    # ---------------- XK03 日を引き直した複利
    print("\n==== XK03 日を引き直した複利（ETHだけ。1年＝365日を、同じ日が何度出てもよい形で1,000回引き直す）")
    for nm, T in (("朝＋昼", C), ("朝＋昼＋夜", cat(C, taE)), ("朝＋昼＋夜（夜は上下別々・翌朝決済）", cat(C, taI))):
        print(f"  {nm}")
        for (lab, r), o in mc(T, fx).items():
            print(f"  {lab:14s} 量{r * 100:3g}%：1年後の中央値{o['med']:>8,.0f}円（下から1割{o['p10']:>7,.0f}・上から1割{o['p90']:>8,.0f}）"
                  f"・5,000円を下回った{o['loss']:3.0f}%・なくなった{o['ruin']:3.0f}%・10倍{o['reach']:3.0f}%・落ち込み中央値{o['ddm']:.0f}%（10回に1回は{o['dd90']:.0f}%以上）")
    print("  比べ：10,000円から始めた時（1,000円以下で入れ直す。2024年以降の日から。最小ロットの縛りが早く外れる）")
    for nm, T in (("朝＋昼", C), ("朝＋昼＋夜", cat(C, taE)), ("朝＋昼＋夜（夜は上下別々・翌朝決済）", cat(C, taI))):
        for (lab, r), o in mc(T, fx, rs=(0.03, 0.05, 0.08), start=10_000, reset=1_000, late_only=True).items():
            print(f"    {nm:6s} 量{r * 100:g}%：1年後の中央値{o['med']:>8,.0f}円（{o['med'] / 10_000:.1f}倍。下から1割{o['p10']:>7,.0f}）"
                  f"・10,000円を下回った{o['loss']:3.0f}%・なくなった{o['ruin']:3.0f}%・落ち込み中央値{o['ddm']:.0f}%")

    # ---------------- XK04 SOLの大相場を除く・XL02 ネットワークが止まった日を除く
    print("\n==== XK04 SOLの2021年の大相場を除く ／ XL02 SOLのネットワークが止まった日（と前後1日）を除く")
    days_out = pd.DatetimeIndex([])
    for d in OUTAGES:
        days_out = days_out.union(pd.date_range(pd.Timestamp(d) - DAY, pd.Timestamp(d) + DAY, freq="D"))
    sol = {"朝8時20分の形": am["SOL"], "昼12時半の形": pm["SOL"], "朝＋昼": cat(am["SOL"], pm["SOL"]), "TA03": ta[ta.coin == "SOL"],
           "朝（NR4の日だけ）": nr4["SOL"], "XC04（日本時間5時に決済）": xc04[xc04.coin == "SOL"], "VWAPの戻り（XE02）": vw["SOL"]}
    for name, T in sol.items():
        a0, s0 = sub_metrics(T, ("SOL",))
        a1, s1_ = sub_metrics(T, ("SOL",), since=pd.Timestamp("2022-01-01"))
        msk = T.te.dt.normalize().isin(days_out).to_numpy()
        a2, s2_ = sub_metrics(T, ("SOL",), drop_mask=msk)
        print(f"  SOL {name:22s} 全部：年{a0:+5.1f}%・安定度{s0:5.2f} ｜2022年から：{a1:+5.1f}%・{s1_:5.2f} ｜止まった日を除く："
              f"{a2:+5.1f}%・{s2_:5.2f}（除いた取引{msk.sum()}回・その平均{rr(T)[msk].mean() if msk.any() else float('nan'):+.2f}R）")
    return res_a4, res_a5, res_b7


if __name__ == "__main__":
    main(sys.argv[1])
