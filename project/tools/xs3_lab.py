#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジ（計画書 project/research/ethsol_plan.md）第3回：XD（勢い）・XE（逆張り）・XG（実行の確かめ）。

勢い・逆張り（15分足の合図で次の足の始値に入る。日本時間5時までに決済。自動売買が要る）
  XD01 ETHとSOLのどちらかが15分で大きく動き、もう一方がまだ動いていない時に、もう一方を同じ向きに
  XD02 BTCが先に大きく動いた時のETH・SOL　XD03 出来高の急増（SOL向けに倍率と持つ時間を変える）
  XD04 1時間の動きが大きかった後に同じ向き　XD05 強い日の押し目（12時半から指値）　XD06 SOL÷ETHの勢い（強い方を買い・弱い方を売る）
  XE01 急な動きの戻り　XE02 その日のVWAPからの離れ　XE03 1時間足のRSI(2)
  2次を通った形は、3次（前半で選んだ量で、後半に始めた1年の中央値が5,000円を超えるか）まで見る。2次を通った銘柄だけの場合も見る
実行の確かめ（第2回の候補：朝8時20分の形と昼12時半の形、ETH）
  XG03 注文が遅れた時（8時30分・45分・9時、12時45分・13時）と、すべり（片道0.01・0.02・0.05%）
  XG05 1分足で計算し直す（ETHの1分足、2021年〜）　XG06 自動売買で回す時の注意
量・コスト・複利の決まりは第1・2回と同じ（xs1_lab.py・xs2_lab.py）。結果は results.csv（グループ「計画・ETHSOL第3回」）と ethsol_plan.csv。
使い方: python3 project/tools/xs3_lab.py <キャッシュ（第1回と同じものと、ETH_1m_old.csv・ETH_1m.csv）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt2_lab as D2  # noqa: E402
import dt3_lab as D3  # noqa: E402
import dt5_lab as D5  # noqa: E402
import xs1_lab as XL  # noqa: E402
import xs2_lab as X2  # noqa: E402
from registry import drop  # noqa: E402

GROUP = "計画・ETHSOL第3回"
X2.GROUP = GROUP
COINS, nan, D0, SH = XL.COINS, XL.nan, XL.D0, XL.SH
AUTO = "自動売買（15分足の合図の直後に入る）"


# ---------------------------------------------------------------- 部品
def z15(x):
    lr = np.r_[0.0, np.diff(np.log(x["C"]))]
    sd = pd.Series(lr).rolling(672, min_periods=200).std().shift(1).to_numpy()
    return lr, np.nan_to_num(lr / sd)


def sigT(a, x, sig, H, tpk=0.0, slk=0.0):
    win = (x["bod"] < 80) & np.isfinite(x["atr"][x["bd"]])
    A = np.nan_to_num(x["atr"][x["bd"]])
    o = D2.sig_engine(x["O"], x["H"], x["L"], x["C"], np.nan_to_num(sig), A, x["bd"], H, slk, tpk, 0.0, 1e9, win)
    return XL.table(a, x, o, 15, D0, x["atr"])


def mkt(a, x, side, eb_rel, xb_rel, grid="utc", w=1.0):
    """決まった足の始値で入り、xb_rel 本目の始まり（その前の足の終値）で出る。side は日ごとの向き。"""
    if grid == "utc":
        O, C, t0, A = x["F"]["O"], x["F"]["C"], D0, x["atr"]
    else:
        O, C, t0, A = x["S"]["O"], x["S"]["C"], D0 + pd.Timedelta(minutes=5 * SH), x["s"]["atr"]
    n = len(A)
    side = np.nan_to_num(np.asarray(side, float)[:n])
    d = np.flatnonzero((side != 0) & np.isfinite(A))
    eb, xb = d * 288 + eb_rel, d * 288 + xb_rel - 1
    k = xb < len(C)
    d, eb, xb = d[k], eb[k], xb[k]
    T = XL.table(a, x, (d, side[d].astype(int), O[eb], C[xb], eb, xb), 5, t0, A)
    T["w"] = T["w"] * w
    return X2.add_swap(T)


def slip(T, s):
    T = T.copy()
    e = T.e * (1 + T.side * s)
    xp = T.xp * (1 - T.side * s)
    T["gross"] = T.gross + (T.side * (xp - e) - T.side * (T.xp - T.e)) / T.A
    T["e"], T["xp"] = e, xp
    return T


def verdict(pid, res, bk):
    v = res[bk]
    st, st2, per, T = v["st"], v["st2"], v["per"], v["T"]
    p1 = st["a"] > 0 and st["a1"] > 0 and st["a2"] > 0 and st["perday"] <= 4
    coin1 = [a for a in COINS if per[a]["n"] > 0 and per[a]["a"] > 0 and per[a]["a1"] > 0 and per[a]["a2"] > 0]
    p = XL.rand_p(T)
    p2 = p1 and st2["a"] > 0 and p <= 5 and bool(coin1)
    out = "2次合格" if p2 else ("1次合格・2次不合格" if p1 else "1次不合格")
    print(f"  判定：{out}（倍のコスト{st2['a']:+.1f}%・ランダムの上位{p:.0f}%・1次を通る銘柄{'・'.join(coin1) or 'なし'}）")
    return dict(verdict=out, p=p, coin1=coin1)


# ---------------------------------------------------------------- 1分足（ETH）
def load1(cache, x, days):
    """ETHの1分足を、UTCの日の区切り（9時）と、日本時間8時20分の区切りの両方にそろえる。"""
    df = pd.concat([XL.read(cache, f) for f in ("ETH_1m_old.csv", "ETH_1m.csv")])
    df = df[~df.index.duplicated()].sort_index()
    g = pd.date_range(D0, XL.END + pd.Timedelta(days=2), freq="1min", inclusive="left")
    df = df.reindex(g)
    miss = int(df["close"].isna().sum())
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].ffill()
    F = {k: np.ascontiguousarray(df[c].to_numpy()) for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"))}
    m = x["sm"]
    S = {k: np.ascontiguousarray(F[k][1400:1400 + m * 1440]) for k in F}
    return F, S, miss


def am1(a, x, S, delay=0):
    s, m = x["s"], x["sm"]
    ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
    A = s["atr"]
    ok = np.isfinite(ph) & np.isfinite(A)
    out = []
    for up, dn, slu, sld, tpu, tpd in ((ph, nan(m), ph - A, nan(m), ph + 2 * A, nan(m)), (nan(m), pl, nan(m), pl + A, nan(m), pl - 2 * A)):
        o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 1440, np.full(m, delay, np.int64), np.full(m, 1439, np.int64), np.full(m, 1440, np.int64),
                     up, dn, slu, sld, tpu, tpd, nan(m), np.zeros(m, np.int64), ok)
        out.append(X2.add_swap(XL.table(a, x, o, 1, D0 + pd.Timedelta(minutes=1400), A)))
    return pd.concat(out, ignore_index=True)


def pm1(a, x, F):
    nd = x["nd"]
    Hm, Lm = F["H"][:nd * 1440].reshape(nd, 1440), F["L"][:nd * 1440].reshape(nd, 1440)
    hi, lo = Hm[:, :210].max(1), Lm[:, :210].min(1)
    dr = x["sdir"]
    up, dn = np.where(dr > 0, hi, np.nan), np.where(dr < 0, lo, np.nan)
    A = x["atr"]
    o = D2.brk_p(F["O"][:nd * 1440], F["H"][:nd * 1440], F["L"][:nd * 1440], F["C"][:nd * 1440], 1440, np.full(nd, 210, np.int64),
                 np.full(nd, 1399, np.int64), np.full(nd, 1400, np.int64), up, dn, lo, hi, hi + 2 * A, lo - 2 * A, nan(nd),
                 np.zeros(nd, np.int64), np.isfinite(A))
    return X2.add_swap(XL.table(a, x, o, 1, D0, A))


# ---------------------------------------------------------------- 本体
def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    res = {}
    X2.BAR = "15分足"   # XD・XEは15分足の合図（XD06・XGは5分足、XG05の1分足は形ごと）
    # XD01 ETH⇔SOL の先行
    v = {}
    for ld, fl in (("ETH", "SOL"), ("SOL", "ETH")):
        for k in (2.0, 3.0):
            for H in (4, 16):
                def fn(ld=ld, fl=fl, k=k, H=H):
                    lrl, zl = z15(X[ld])
                    _, zf = z15(X[fl])
                    return sigT(fl, X[fl], np.where((np.abs(zl) > k) & (np.abs(zf) < 1.0), np.sign(lrl), 0.0), H)
                v[f"{ld}が{k:g}倍動き{fl}はまだ→{fl}を同じ向きに{H // 4}時間"] = (fn, AUTO)
    res["XD01"] = X2.run("XD01", "ETHとSOLのどちらが先に動くか", v)
    # XD02 BTC の先行
    v = {}
    for k in (2.0, 3.0):
        for H in (4, 16):
            def fn(k=k, H=H):
                lrb, zb = z15(X["BTC"])
                out = []
                for a in COINS:
                    _, za = z15(X[a])
                    out.append(sigT(a, X[a], np.where((np.abs(zb) > k) & (np.abs(za) < 1.0), np.sign(lrb), 0.0), H))
                return pd.concat(out, ignore_index=True)
            v[f"BTCが{k:g}倍動きETH・SOLはまだ→同じ向きに{H // 4}時間"] = (fn, AUTO)
    res["XD02"] = X2.run("XD02", "BTCが先に大きく動いた時", v)
    # XD03 出来高の急増
    def vsig(x, vm):
        nd = x["nd"]
        Hm, Lm = x["H"].reshape(nd, 96), x["L"].reshape(nd, 96)
        hi = np.c_[np.full(nd, np.inf), np.maximum.accumulate(Hm, 1)[:, :-1]].ravel()
        lo = np.c_[np.full(nd, -np.inf), np.minimum.accumulate(Lm, 1)[:, :-1]].ravel()
        vr = x["V"] / pd.Series(x["V"]).rolling(672, min_periods=200).mean().shift(1).to_numpy()
        big = np.nan_to_num(vr) > vm
        return np.where((x["H"] > hi) & big & (x["C"] > x["O"]), 1.0, np.where((x["L"] < lo) & big & (x["C"] < x["O"]), -1.0, 0.0))
    v = {f"出来高{vm:g}倍で高値・安値を更新→{H // 4}時間・利確ATR×1": ((lambda vm=vm, H=H: pd.concat([sigT(a, X[a], vsig(X[a], vm), H, tpk=1.0) for a in COINS],
                                                                                 ignore_index=True)), AUTO)
         for vm in (3.0, 5.0) for H in (4, 16)}
    res["XD03"] = X2.run("XD03", "出来高の急増（TG05をSOL向けに）", v)
    # XD04 1時間の大きな動き
    def h1sig(x, k):
        lr = np.r_[0.0, np.diff(np.log(x["C"]))]
        r1 = pd.Series(lr).rolling(4).sum()
        sd = r1.rolling(2880, min_periods=500).std().shift(1)
        z = np.nan_to_num((r1 / sd).to_numpy())
        return np.where((x["bod"] % 4 == 3) & (np.abs(z) > k), np.sign(r1.to_numpy()), 0.0)
    v = {f"1時間の動きが{k:g}σ超→同じ向きに{H // 4}時間": ((lambda k=k, H=H: pd.concat([sigT(a, X[a], h1sig(X[a], k), H) for a in COINS], ignore_index=True)), AUTO)
         for k in (2.0, 3.0) for H in (4, 16)}
    res["XD04"] = X2.run("XD04", "1時間で大きく動いた後に同じ向き", v)
    # XD05 強い日の押し目（12時半の時点で始値からATR×s 以上動いた日に、ATR×p 戻ったところへ指値。損切りATR×1・利確ATR×1・5時に決済）
    def pull(a, s, p):
        x = X[a]
        nd = x["nd"]
        A = x["atr"]
        c = x["M"]["C"][:, 13]
        strong_up = (c - x["dO"] > s * A) & (x["sdir"] > 0)
        strong_dn = (x["dO"] - c > s * A) & (x["sdir"] < 0)
        dn = np.where(strong_up, c - p * A, np.nan)
        up = np.where(strong_dn, c + p * A, np.nan)
        o = D5.fade_engine(x["O"], x["H"], x["L"], x["C"], np.full(nd, 14, np.int64), np.full(nd, 79, np.int64), np.full(nd, 80, np.int64),
                           up, dn, up + A, dn - A, up - A, dn + A, np.isfinite(A))
        return XL.table(a, x, o, 15, D0, A)
    v = {f"12時半に始値からATR×{s:g}以上・BTCの向き→ATR×{p:g}戻りで指値": ((lambda s=s, p=p: pd.concat([pull(a, s, p) for a in COINS], ignore_index=True)),
                                                                   "昼12時半の注文だけ（指値・損切り・利確）、日本時間5時に決済")
         for s in (0.5, 1.0) for p in (0.3, 0.5)}
    res["XD05"] = X2.run("XD05", "強い日の押し目", v)
    # XD06 SOL÷ETHの勢い
    def pair(t, follow):
        e, s = X["ETH"], X["SOL"]
        if t == "1230":
            ch = np.log(s["F"]["C"][np.arange(s["nd"]) * 288 + 41] / s["dO"]) - np.log(e["F"]["C"][np.arange(e["nd"]) * 288 + 41] / e["dO"])
            sd = np.sign(ch) * (1 if follow else -1)
            return pd.concat([mkt("SOL", s, sd, 42, 280, "utc", 0.5), mkt("ETH", e, -sd, 42, 280, "utc", 0.5)], ignore_index=True)
        ss, es = s["s"], e["s"]
        ch = np.r_[np.nan, np.diff(np.log(ss["dC"]))] - np.r_[np.nan, np.diff(np.log(es["dC"]))]
        prev = np.r_[np.nan, ch[:-1]]
        sd = np.nan_to_num(np.sign(prev)) * (1 if follow else -1)
        return pd.concat([mkt("SOL", s, sd, 0, 288, "820", 0.5), mkt("ETH", e, -sd, 0, 288, "820", 0.5)], ignore_index=True)
    v = {f"{'12時半（9時からの差）' if t == '1230' else '8時20分（前の24時間の差）'}・{'強い方を買う' if fl else '弱い方を買う'}・翌朝8時20分に決済": (
        (lambda t=t, fl=fl: pair(t, fl)), "決まった時刻の成行（買いと売りを1つずつ、各0.5倍）") for t in ("1230", "820") for fl in (True, False)}
    X2.BAR = "5分足"
    res["XD06"] = X2.run("XD06", "SOL÷ETHの勢い", v)
    X2.BAR = "15分足"
    # XE01 急な動きの戻り
    v = {f"15分の動きが{k:g}倍超→逆向きに{H // 4}時間": ((lambda k=k, H=H: pd.concat([sigT(a, X[a], -np.where(np.abs(z15(X[a])[1]) > k, np.sign(z15(X[a])[0]), 0.0), H)
                                                                          for a in COINS], ignore_index=True)), AUTO)
         for k in (2.0, 3.0) for H in (4, 16)}
    res["XE01"] = X2.run("XE01", "急な動きの戻り", v)
    # XE02 VWAPからの離れ
    def vw(a, k, H):
        x = X[a]
        dev = (x["C"] - D3.vwap(x)) / x["atr"][x["bd"]]
        return sigT(a, x, np.where(dev > k, -1.0, np.where(dev < -k, 1.0, 0.0)), H)
    v = {f"VWAPからATR×{k:g}離れたら戻る向きに{H // 4}時間": ((lambda k=k, H=H: pd.concat([vw(a, k, H) for a in COINS], ignore_index=True)), AUTO)
         for k in (0.5, 1.0) for H in (4, 16)}
    res["XE02"] = X2.run("XE02", "その日のVWAPからの離れ", v)
    # XE03 1時間足のRSI(2)
    def rs(a, lo, H):
        x = X[a]
        r = D3.rsi(x["C"][3::4], 2)
        sig = np.zeros(len(x["C"]))
        sig[3::4] = np.where(r < lo, 1.0, np.where(r > 100 - lo, -1.0, 0.0))
        return sigT(a, x, sig, H)
    v = {f"RSI(2)が{lo}以下で買い・{100 - lo}以上で売り→{H // 4}時間": ((lambda lo=lo, H=H: pd.concat([rs(a, lo, H) for a in COINS], ignore_index=True)), AUTO)
         for lo in (10, 5) for H in (4, 16)}
    res["XE03"] = X2.run("XE03", "1時間足のRSI(2)の逆張り", v)
    judged = {pid: verdict(pid, r[0], r[1]) for pid, r in res.items()}
    # 2次を通った形は3次も見る：前半に始めた1年でなくなるのが2割以下の量のうち、前半の中央値が一番大きい量を選び、
    # その量で後半に始めた1年の中央値が5,000円を超え、なくなるのが2割以下なら合格（第1回と同じ決め方）
    for pid, j in judged.items():
        if j["verdict"] != "2次合格":
            continue
        T = res[pid][0][res[pid][1]]["T"]
        for lab, TT in (("ETH＋SOL", T), *((f"{a}だけ", T[T.coin == a]) for a in j["coin1"])):
            print(f"\n==== {pid} 3次：{res[pid][1]}（{lab}）")
            X2.comp_report(lab, TT, fx)
            R = {r: XL.rolling(TT, r, fx) for r in X2.RISKS}
            h1 = {r: XL.summ(R[r], XL.H1S) for r in X2.RISKS}
            h2 = {r: XL.summ(R[r], XL.H2S) for r in X2.RISKS}
            ok = [r for r in X2.RISKS if h1[r]["ruin"] <= 20]
            rsel = max(ok, key=lambda r: h1[r]["med"]) if ok else min(X2.RISKS)
            p3 = h2[rsel]["med"] > XL.JPY0 and h2[rsel]["ruin"] <= 20
            print(f"    → 前半で選んだ量 r={rsel * 100:g}%：後半に始めた1年の中央値{h2[rsel]['med']:,.0f}円・"
                  f"なくなった{h2[rsel]['ruin']:.0f}%。{'3次合格' if p3 else '3次不合格'}")
            if lab == "ETH＋SOL":
                j["verdict"] = "3次合格" if p3 else "2次合格・3次不合格"

    # XG03 遅れとすべり（候補：朝8時20分の形＋昼12時半の形、ETH）
    print("\n==== XG03 注文が遅れた時・すべった時（第2回の候補、ETHだけ）")
    x = X["ETH"]
    base_am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    base_pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    rows = {}

    def am_late(dly, skip):
        s, m = x["s"], x["sm"]
        ph, pl = np.r_[np.nan, s["dH"][:-1]], np.r_[np.nan, s["dL"][:-1]]
        A = s["atr"]
        S = x["S"]
        Hm, Lm = S["H"].reshape(m, 288), S["L"].reshape(m, 288)
        up, dn = ph.copy(), pl.copy()
        if skip and dly:
            up = np.where(Hm[:, :dly].max(1) >= ph, np.nan, ph)
            dn = np.where(Lm[:, :dly].min(1) <= pl, np.nan, pl)
        out = []
        for u, d_, slu, sld, tpu, tpd in ((up, nan(m), ph - A, nan(m), ph + 2 * A, nan(m)), (nan(m), dn, nan(m), pl + A, nan(m), pl - 2 * A)):
            o = D2.brk_p(S["O"], S["H"], S["L"], S["C"], 288, np.full(m, dly, np.int64), np.full(m, 287, np.int64), np.full(m, 288, np.int64),
                         u, d_, slu, sld, tpu, tpd, nan(m), np.zeros(m, np.int64), np.isfinite(ph) & np.isfinite(A))
            out.append(X2.add_swap(XL.table("ETH", x, o, 5, D0 + pd.Timedelta(minutes=5 * SH), A)))
        return pd.concat(out, ignore_index=True)

    def pm_late(dly, skip):
        nd = x["nd"]
        Hm, Lm = x["F"]["H"][:nd * 288].reshape(nd, 288), x["F"]["L"][:nd * 288].reshape(nd, 288)
        hi, lo = Hm[:, :42].max(1), Lm[:, :42].min(1)
        dr = x["sdir"]
        up, dn = np.where(dr > 0, hi, np.nan), np.where(dr < 0, lo, np.nan)
        if skip and dly:
            up = np.where(Hm[:, 42:42 + dly].max(1) >= hi, np.nan, up)
            dn = np.where(Lm[:, 42:42 + dly].min(1) <= lo, np.nan, dn)
        A = x["atr"]
        return X2.day5("ETH", X, up, dn, lo, hi, hi + 2 * A, lo - 2 * A, 42 + dly, 279, 280, np.ones(nd, bool))

    for dly, lab in ((2, "8時30分"), (5, "8時45分"), (8, "9時")):
        for skip in (True, False):
            rows[f"朝の注文が{lab}（{'すでに抜けていたら見送り' if skip else 'すでに抜けていたら成行'}）＋昼12時半"] = pd.concat([am_late(dly, skip), base_pm], ignore_index=True)
    for dly, lab in ((3, "12時45分"), (6, "13時")):
        for skip in (True, False):
            rows[f"朝8時20分＋昼の注文が{lab}（{'すでに抜けていたら見送り' if skip else 'すでに抜けていたら成行'}）"] = pd.concat([base_am, pm_late(dly, skip)], ignore_index=True)
    combo = pd.concat([base_am, base_pm], ignore_index=True)
    rows["基準：朝8時20分＋昼12時半"] = combo
    for s_ in (0.0001, 0.0002, 0.0005):
        rows[f"基準・すべり片道{s_ * 100:g}%"] = slip(combo, s_)
    v = {k: ((lambda T=T: T), "朝・昼の注文だけ") for k, T in rows.items()}
    X2.BAR = "5分足"
    res_g3 = X2.run("XG03", "注文の遅れとすべり（ETHだけ）", v)
    for k in ("基準：朝8時20分＋昼12時半", "基準・すべり片道0.02%", "基準・すべり片道0.05%", "朝の注文が9時（すでに抜けていたら見送り）＋昼12時半"):
        X2.comp_report(k, rows[k], fx)

    # XG05 1分足（ETH）
    print("\n==== XG05 1分足で計算し直す（ETH・2021年〜）")
    F1, S1, miss = load1(cache, x, days)
    print(f"  1分足の抜け：{miss:,}本（前の値で埋めた）")
    am_1, pm_1 = am1("ETH", x, S1), pm1("ETH", x, F1)
    v = {"朝8時20分の形・5分足": ((lambda: base_am), "朝の注文だけ"), "朝8時20分の形・1分足": ((lambda: am_1), "朝の注文だけ", "1分足"),
         "昼12時半の形・5分足": ((lambda: base_pm), "昼の注文だけ"), "昼12時半の形・1分足": ((lambda: pm_1), "昼の注文だけ", "1分足"),
         "朝＋昼・5分足": ((lambda: combo), "朝・昼の注文だけ"),
         "朝＋昼・1分足": ((lambda: pd.concat([am_1, pm_1], ignore_index=True)), "朝・昼の注文だけ", "1分足")}
    X2.run("XG05", "1分足と5分足の比べ（ETHだけ）", v)
    X2.comp_report("朝＋昼・1分足（ETHだけ）", pd.concat([am_1, pm_1], ignore_index=True), fx)
    return res, judged


if __name__ == "__main__":
    main(sys.argv[1])
