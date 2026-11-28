#!/usr/bin/env python3
"""デイトレードの計画書（project/research/daytrade_plan.md）第4回：組み合わせ・機械学習・実行の確認（13件）。

  まず、ここまでの合格形（TA03・TD01・TG05）の最後の形を、前半の安定度で選ぶ（改良の組み合わせと、平日だけの形）。
  TM01 S4案と組み合わせる／TM02 日中の形どうしの組み合わせ（重なり・相関）／TM03 ETHだけ・少額（入金額ごとのロット）／TM04 ほかの6銘柄で確かめる
  TN01 次の1時間の向きの予想（ロジスティック回帰・勾配ブースティング、毎月学び直し、2019年から）／TN02 日中の状態の切り替え（隠れマルコフ）／
  TN04 日中のハースト指数（分散比）で絞る／TN05 日中の合図を選ぶ機械学習（2019年から）
  TP03 足の中の順番（TC07・TA04を5分足で）／TP04 約定の遅れ（1本遅れ・すべり）／TP05 土日（米国株の休み・スプレッドが広い時）を避ける／
  TP06 昼12時半に注文して翌朝8時20分に決済する形（TC07）／TP07 自動売買で回す時の注意（計算なし、計画書に書く）
共通の決まりは第1回（dt1_lab.py）と同じ。TA03 は5分足で計算する。結果は results.csv（グループ「計画・デイトレ第4回」）と daytrade_plan.csv。
使い方: python3 project/tools/dt4_lab.py <キャッシュ（BTC_15m_vol.csv・ETH_15m_vol.csv・BTC_5m.csv・ETH_5m.csv・BTC_15m.csv・ETH_15m.csv・
        USDJPY.csv・ほかの銘柄の _15m.csv）> [項目]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt1_lab as DT  # noqa: E402
import dt2_lab as D2  # noqa: E402
import dt3_lab as D3  # noqa: E402
import more_methods_lab as MM  # noqa: E402
import portfolio_lab as PF  # noqa: E402
import round1_lab as R1  # noqa: E402
import round4_lab as R4  # noqa: E402
import round7_lab as R7  # noqa: E402
import vantage_exit_time as VX  # noqa: E402
from registry import drop, metrics_row, record  # noqa: E402

warnings.filterwarnings("ignore")
GROUP = "計画・デイトレ第4回"
DT.GROUP = GROUP
COINS, DAY, END, COST = DT.COINS, DT.DAY, DT.END, DT.COST
ALTS = ("SOL", "XRP", "BNB", "LTC", "ADA", "DOGE")
FINAL = {}          # 候補ごとの最後の形：{"name", "tl": 関数(mask, delay) → {銘柄: 取引の一覧}}


# ---------------------------------------------------------------- 取引の一覧
def tl_sig(ctx, a, sig, H, tpk=0.0, mask=None, delay=0, X=None):
    x = (ctx["X"] if X is None else X)[a]
    if delay:
        sig = np.r_[np.zeros(delay), sig[:-delay]]
    w = DT.window(x) & DT.day_mask(x, None if mask is None else mask[a])
    A = np.nan_to_num(x["atr"][x["bd"]])
    d, s, e, xp, eb, xb = D2.sig_engine(x["O"], x["H"], x["L"], x["C"], np.nan_to_num(sig), A, x["bd"], H, 0.0, tpk, 0.0, 1e9, w)
    return dict(d=d, s=s, e=e, xp=xp, eb=eb, xb=xb, w=np.ones(len(d)), f=1)


def to_res(ctx, tls, X=None):
    out = {}
    for a, t in tls.items():
        x = (ctx["X"] if X is None else X)[a]
        out[a] = DT.res_trades(x, a, t["d"], t["s"], t["e"], t["xp"], t["w"], t["eb"] // t["f"], t["xb"] // t["f"])
    return out


def keep(tl, k):
    return {kk: (v[k] if isinstance(v, np.ndarray) else v) for kk, v in tl.items()}


def win_of(t):
    return (t["s"] * (t["xp"] - t["e"]) - COST * t["e"]) > 0


def doubled(tl, nd, look, mlt):
    n = np.bincount(t_d := tl["d"], minlength=nd).astype(float)
    w = np.bincount(t_d, weights=win_of(tl).astype(float), minlength=nd)
    m = 1 + (mlt - 1) * R7.lost_last(n, w, look)
    out = dict(tl)
    out["w"] = tl["w"] * m[tl["d"]]
    return out


def td01_sig(x, k=3.0):
    lr, z = DT.zscore(x)
    return np.where(np.abs(np.nan_to_num(z)) > k, np.sign(lr), 0.0)


def tg05_sig(x, vm=3.0):
    nd = x["nd"]
    Hm, Lm = x["H"].reshape(nd, DAY), x["L"].reshape(nd, DAY)
    hi = np.c_[np.full(nd, np.inf), np.maximum.accumulate(Hm, 1)[:, :-1]].ravel()
    lo = np.c_[np.full(nd, -np.inf), np.minimum.accumulate(Lm, 1)[:, :-1]].ravel()
    vr = x["V"] / pd.Series(x["V"]).rolling(672, min_periods=200).mean().shift(1).to_numpy()
    big = np.nan_to_num(vr) > vm
    return np.where((x["H"] > hi) & big & (x["C"] > x["O"]), 1.0, np.where((x["L"] < lo) & big & (x["C"] < x["O"]), -1.0, 0.0))


def ta03_tl(ctx, confirm=False, weekday=False, slip=0.0):
    raw = D3.ta03_raw(ctx)
    nd = len(ctx["idx"])
    wd = ctx["idx"].dayofweek.to_numpy()
    out = {}
    for a in COINS:
        t = dict(raw[a], w=np.ones(len(raw[a]["d"])), f=3)
        k = np.ones(len(t["d"]), bool)
        if confirm:
            o = raw["ETH" if a == "BTC" else "BTC"]
            first = np.full(nd, 10 ** 9)
            side = np.zeros(nd)
            first[o["d"]] = o["eb"] - o["d"] * 288
            side[o["d"]] = o["s"]
            k &= (side[t["d"]] == t["s"]) & (first[t["d"]] <= t["eb"] - t["d"] * 288)
        if weekday:
            k &= wd[t["d"]] < 5
        t = keep(t, k)
        if slip:
            t["e"] = t["e"] * (1 + t["s"] * slip)
            t["xp"] = t["xp"] * (1 - t["s"] * slip)
        out[a] = t
    return out


# ---------------------------------------------------------------- 最後の形を選ぶ
def sec_cand(ctx):
    nd = len(ctx["idx"])
    wd = ctx["idx"].dayofweek.to_numpy()
    wdm = {a: wd < 5 for a in COINS}
    fam = {}
    for conf in (False, True):
        for dbl in (False, True):
            for wk in (False, True):
                def tl(mask=None, delay=0, conf=conf, dbl=dbl, wk=wk, slip=0.0):
                    t = ta03_tl(ctx, confirm=conf, weekday=wk, slip=slip)
                    if mask is not None:
                        t = {a: keep(v, np.asarray(mask[a])[v["d"]]) for a, v in t.items()}
                    return {a: doubled(v, nd, 2, 2.0) if dbl else v for a, v in t.items()}
                fam[f"TA03{'・もう一方の確認' if conf else ''}{'・2日全敗で2倍' if dbl else ''}{'・平日だけ' if wk else ''}" or "TA03"] = tl
    pick(ctx, "TA03", "TA03（5分足）の最後の形：もう一方の銘柄の確認・負けの後に2倍・平日だけの組み合わせ", fam)
    fam = {}
    for tp in (0.0, 1.0):
        for dbl in (False, True):
            for wk in (False, True):
                def tl(mask=None, delay=0, tp=tp, dbl=dbl, wk=wk):
                    m = wdm if wk else None
                    if mask is not None:
                        m = {a: np.asarray(mask[a]) & (True if m is None else m[a]) for a in COINS}
                    t = {a: tl_sig(ctx, a, td01_sig(ctx["X"][a]), 16, tp, m, delay) for a in COINS}
                    return {a: doubled(v, nd, 1, 2.0) if dbl else v for a, v in t.items()}
                fam[f"TD01{'・利確ATR×1' if tp else ''}{'・1日全敗で2倍' if dbl else ''}{'・平日だけ' if wk else ''}"] = tl
    pick(ctx, "TD01", "TD01の最後の形：利確・負けの後に2倍・平日だけの組み合わせ", fam)
    fam = {}
    for tp in (0.0, 1.0):
        for dbl in (False, True):
            for wk in (False, True):
                def tl(mask=None, delay=0, tp=tp, dbl=dbl, wk=wk):
                    m = wdm if wk else None
                    if mask is not None:
                        m = {a: np.asarray(mask[a]) & (True if m is None else m[a]) for a in COINS}
                    t = {a: tl_sig(ctx, a, tg05_sig(ctx["X"][a]), 16, tp, m, delay) for a in COINS}
                    return {a: doubled(v, nd, 1, 2.0) if dbl else v for a, v in t.items()}
                fam[f"TG05{'・利確ATR×1' if tp else ''}{'・1日全敗で2倍' if dbl else ''}{'・平日だけ' if wk else ''}"] = tl
    pick(ctx, "TG05", "TG05の最後の形：利確・負けの後に2倍・平日だけの組み合わせ", fam)


def pick(ctx, pid, title, fam):
    v = {lab: (lambda mask, fn=fn: to_res(ctx, fn(mask))) for lab, fn in fam.items()}
    D2.run(ctx, pid, title, v, key=f"{pid}（最後の形）")
    best = DT.BEST[f"{pid}（最後の形）"]
    FINAL[pid] = dict(name=best, tl=fam[best], r=DT.SUM[f"{pid}（最後の形）"]["r"])
    print(f"    → 最後の形：{best}")


def daily_of(ctx, res, coins=COINS, cm=1.0):
    return DT.total(res, cm, coins, ctx["idx"])


# ---------------------------------------------------------------- TM 組み合わせ
def sec_tm(ctx):
    s4, s4r = ctx["s4"], ctx["s4r"]
    xs = {pid: daily_of(ctx, to_res(ctx, f["tl"]())) for pid, f in FINAL.items()}
    print("\n==== TM02 日中の形どうしの重なり（月の損益の相関）と、3つを同じ量で重ねた形")
    mon = pd.DataFrame({k: v.resample("ME").sum() for k, v in xs.items()})
    mon["S4案"] = s4.resample("ME").sum()
    cm = mon.corr().round(2)
    print("      " + cm.to_string().replace("\n", "\n      "))
    # TD01 と TG05 の取引の重なり：同じ銘柄・同じ向きで、4時間以内に入った取引の割合
    t1, t2 = FINAL["TD01"]["tl"](), FINAL["TG05"]["tl"]()
    ov = []
    for a in COINS:
        a1, a2 = t1[a], t2[a]
        hit = 0
        for eb, s in zip(a2["eb"], a2["s"]):
            j = np.searchsorted(a1["eb"], eb - 16)
            hit += np.any((a1["eb"][j:np.searchsorted(a1["eb"], eb + 16)] >= eb - 16) & (a1["s"][j:np.searchsorted(a1["eb"], eb + 16)] == s))
        ov.append(hit / max(len(a2["eb"]), 1))
    print(f"      TG05の取引のうち、前後4時間以内にTD01が同じ向きに入っている割合：BTC{ov[0] * 100:.0f}%・ETH{ov[1] * 100:.0f}%")
    tot = None
    for k, v in xs.items():
        tot = v if tot is None else tot.add(v, fill_value=0)
    r = R1.stats(tot)
    R1.line("日中の3つ（TA03・TD01・TG05）を同じ量で", r)
    record(グループ=GROUP, 計画ID="TM02", 名前="TM02 日中の3つ（TA03・TD01・TG05の最後の形）を同じ量で重ねる", 銘柄="BTC,ETH", 時間足="15分足・5分足",
           メモ=f"月の相関：TA03とTD01 {cm.loc['TA03', 'TD01']:+.2f}、TA03とTG05 {cm.loc['TA03', 'TG05']:+.2f}、TD01とTG05 {cm.loc['TD01', 'TG05']:+.2f}。"
                f"TG05の取引の{np.mean(ov) * 100:.0f}%は、前後4時間以内にTD01も同じ向きに入っている",
           **{k: v for k, v in r.items() if not k.startswith("_")})
    xs["日中の3つ"] = tot
    SUMM["TM02"] = dict(corr=cm, ov=ov, r=r)
    print("\n==== TM01 S4案と組み合わせる（日中の形を、S4案の半分の振れ幅にそろえる／1回0.5%のまま足す）")
    out = {}
    for k, x in xs.items():
        sm, xm = s4.resample("ME").sum(), x.resample("ME").sum()
        sc = 0.5 * sm.std() / xm.std()
        for lab, w in (("S4案の半分の振れ幅", sc), ("1回0.5%のまま", 1.0)):
            m = R1.stats(s4.add(w * x, fill_value=0))
            R1.line(f"S4案＋{k}（{lab}）", m, f" ｜量{w:.2f}倍・月の相関{sm.corr(xm):+.2f}")
            record(グループ=GROUP, 計画ID="TM01", 名前=f"TM01 値幅ブレイク（S4案）＋{k}（{lab}）×{w:.2f}", 銘柄="BTC,ETH", 時間足="15分足・5分足・日足",
                   メモ=f"月の相関{sm.corr(xm):+.2f}", **{kk: v for kk, v in m.items() if not kk.startswith("_")})
            out[(k, lab)] = m
    yt = pd.DataFrame({"S4案": s4.groupby(s4.index.year).sum(), "S4案＋日中の3つ（半分の振れ幅）":
                       s4.add(0.5 * s4.resample("ME").sum().std() / tot.resample("ME").sum().std() * tot, fill_value=0).groupby(s4.index.year).sum()}).round(1)
    print("      年ごとの損益（%）：\n" + "\n".join("        " + ln for ln in yt.T.to_string().splitlines()))
    SUMM["TM01"] = dict(out=out, years=yt)
    sec_tm03(ctx)
    sec_tm04(ctx)


def sec_tm03(ctx):
    print("\n==== TM03 ETHだけ・少額：入金額ごとに0.01ロットに丸めた成績（1回1%＝BTCの分も回した形、ドル円は日ごと）")
    fx = pd.read_csv(os.path.join(ctx["cache"], "USDJPY.csv"), index_col=0, parse_dates=True)["close"]
    fx = fx[~fx.index.duplicated()].sort_index()
    idx = ctx["idx"]
    fxd = fx.reindex(idx.union(fx.index)).ffill().reindex(idx).bfill().to_numpy()
    x = ctx["X"]["ETH"]
    yrs = (MM.END - MM.START).days / 365.25
    out = {}
    for pid, f in FINAL.items():
        t = f["tl"]()["ETH"]
        A, fr = x["atr"][t["d"]], fxd[t["d"]]
        usd = t["s"] * (t["xp"] - t["e"]) - COST * t["e"]
        for dep in (100_000, 300_000, 1_000_000):
            tgt = t["w"] * dep * 0.01 / (A * fr)
            lots = np.maximum(np.round(tgt / 0.01) * 0.01, 0.01)
            p = pd.Series(np.bincount(t["d"], weights=lots * usd * fr, minlength=len(idx)), index=idx)
            p = MM.clip(p)
            eq = p.cumsum()
            dd = float((eq.cummax().clip(lower=0) - eq).max())
            mon = p.resample("ME").sum()
            st = mon.mean() / mon.std(ddof=1) * np.sqrt(12)
            neg = [int(y) for y, v in p.groupby(p.index.year).sum().items() if v < 0]
            over = np.mean(lots / tgt >= 1.5) * 100
            print(f"  {pid}（{f['name']}）・ETHだけ・入金{dep:,}円：年{p.sum() / yrs:+,.0f}円（{p.sum() / yrs / dep * 100:+.1f}%）・落込{dd:,.0f}円（{dd / dep * 100:.1f}%）"
                  f"・安定度{st:.2f}・負けた年{','.join(map(str, neg)) or 'なし'}・丸めで1.5倍以上{over:.0f}%")
            out[(pid, dep)] = dict(a=p.sum() / yrs, dd=dd, st=st, neg=neg, over=over)
    SUMM["TM03"] = out


def load_alt(cache, a):
    df = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
    df = df[~df.index.duplicated()].sort_index()
    start, end = df.index[0].normalize() + pd.Timedelta(days=1), df.index[-1].normalize()
    full = pd.date_range(start, end, freq="15min", inclusive="left")
    nd = len(full) // DAY
    days = pd.DatetimeIndex(full[::DAY][:nd])
    df = df.reindex(full)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].ffill()
    for c in ("volume", "taker_buy"):
        df[c] = df[c].fillna(0.0)
    x = {k: np.ascontiguousarray(df[c].to_numpy()[:nd * DAY]) for k, c in
         (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("V", "volume"), ("TB", "taker_buy"))}
    M = {k: x[k].reshape(nd, DAY) for k in ("O", "H", "L", "C")}
    dO, dH, dL, dC = M["O"][:, 0], M["H"].max(1), M["L"].min(1), M["C"][:, -1]
    pc = np.r_[np.nan, dC[:-1]]
    tr = np.nanmax(np.vstack([dH - dL, np.abs(dH - pc), np.abs(dL - pc)]), axis=0)
    x.update(M=M, idx=days, nd=nd, dO=dO, dH=dH, dL=dL, dC=dC, prevC=pc, rng=np.r_[np.nan, (dH - dL)[:-1]],
             atr=pd.Series(tr).rolling(14).mean().shift(1).to_numpy(), bd=np.repeat(np.arange(nd), DAY), bod=np.tile(np.arange(DAY), nd),
             roll=np.where(VX.summer(days), 84, 88), wd=days.dayofweek.to_numpy())
    return x


def sec_tm04(ctx):
    print("\n==== TM04 ほかの6銘柄で確かめる（15分足。TA03は15分足なので、BTC・ETHの15分足の数字と比べる）")
    XA = {a: load_alt(ctx["cache"], a) for a in ALTS if os.path.exists(os.path.join(ctx["cache"], f"{a}_15m.csv"))}
    res = {}
    for pid in ("TA03", "TD01", "TG05"):
        per = {}
        for a, x in XA.items():
            if pid == "TA03":
                us = VX.summer(x["idx"])
                s0, xb = np.where(us, 54, 58), np.where(us, 80, 84)
                cols = s0[:, None] + np.arange(2)[None, :]
                hi = np.take_along_axis(x["M"]["H"], cols, 1).max(1)
                lo = np.take_along_axis(x["M"]["L"], cols, 1).min(1)
                r_ = DT.brk(x, a, s0 + 2, xb - 1, xb, hi, lo, lo, hi)
            else:
                sig = td01_sig(x) if pid == "TD01" else tg05_sig(x)
                t = tl_sig(ctx, a, sig, 16, X=XA)
                r_ = DT.res_trades(x, a, t["d"], t["s"], t["e"], t["xp"], t["w"], t["eb"], t["xb"])
            per[a] = pd.Series(r_["g"] - r_["c"] - r_["s"], index=x["idx"])
        cnt = None
        for s in per.values():
            one = pd.Series(1.0, index=s.index)
            cnt = one if cnt is None else cnt.add(one, fill_value=0)
        tot = None
        for s in per.values():
            v = s * (2.0 / cnt.reindex(s.index))
            tot = v if tot is None else tot.add(v, fill_value=0)
        r = R1.stats(MM.clip(tot))
        each = {a: metrics_row(MM.clip(s)) for a, s in per.items()}
        R1.line(f"{pid}・ほかの6銘柄", r, " ｜" + " ".join(f"{a}{m['安定度']:+.2f}" for a, m in each.items()))
        record(グループ=GROUP, 計画ID="TM04", 名前=f"TM04 {pid}をほかの6銘柄で（その日にデータがある銘柄で割って2銘柄分の量に）", 銘柄=",".join(XA),
               時間足="15分足", メモ="・".join(f"{a}だけ安定度{m['安定度']:.2f}・年{m['年平均%']:+.1f}%" for a, m in each.items()),
               **{k: v for k, v in r.items() if not k.startswith("_")})
        res[pid] = dict(r=r, each={a: (m["安定度"], m["年平均%"]) for a, m in each.items()})
    ref = {}
    X = ctx["X"]
    us = ctx["us"]
    s0, xb = np.where(us, 54, 58), np.where(us, 80, 84)
    for a in COINS:
        x = X[a]
        cols = s0[:, None] + np.arange(2)[None, :]
        hi = np.take_along_axis(x["M"]["H"], cols, 1).max(1)
        lo = np.take_along_axis(x["M"]["L"], cols, 1).min(1)
        ref[a] = DT.brk(x, a, s0 + 2, xb - 1, xb, hi, lo, lo, hi)
    rr = R1.stats(daily_of(ctx, ref))
    R1.line("参考：TA03（15分足）・BTCとETH", rr)
    res["TA03（15分足・BTCとETH）"] = dict(r=rr)
    SUMM["TM04"] = res


# ---------------------------------------------------------------- TN 機械学習・状態
def with_2019(fn):
    old = (MM.START, R1.YEARS)
    MM.START = pd.Timestamp("2019-01-01")
    R1.YEARS = (MM.END - MM.START).days / 365.25
    try:
        return fn()
    finally:
        MM.START, R1.YEARS = old


def hourly_features(ctx, a):
    x = ctx["X"][a]
    C, V, TB = x["C"], x["V"], x["TB"]
    n = len(C)
    t = np.arange(4, n - 4, 4)
    lc = np.log(C)
    hr = lc[t - 1] - lc[t - 5]
    sd = pd.Series(np.r_[np.nan, np.diff(lc[3::4])]).rolling(168, min_periods=48).std().shift(1).to_numpy()
    sdh = sd[np.clip(t // 4, 0, len(sd) - 1)]
    f = pd.DataFrame({
        "r1": hr / sdh, "r4": (lc[t - 1] - lc[np.maximum(t - 17, 0)]) / (sdh * 2), "r24": (lc[t - 1] - lc[np.maximum(t - 97, 0)]) / (sdh * np.sqrt(24)),
        "vr": pd.Series(np.r_[np.nan, np.diff(lc[3::4])]).rolling(24).std().to_numpy()[np.clip(t // 4 - 1, 0, None)] / sdh,
        "tb1": pd.Series(TB).rolling(4).sum().to_numpy()[t - 1] / np.maximum(pd.Series(V).rolling(4).sum().to_numpy()[t - 1], 1e-9),
        "tb4": pd.Series(TB).rolling(16).sum().to_numpy()[t - 1] / np.maximum(pd.Series(V).rolling(16).sum().to_numpy()[t - 1], 1e-9),
        "v1": pd.Series(V).rolling(4).sum().to_numpy()[t - 1] / np.maximum(pd.Series(V).rolling(672).mean().to_numpy()[t - 1] * 4, 1e-9),
        "dvw": (C[t - 1] - D3.vwap(x)[t - 1]) / x["atr"][x["bd"][t]],
        "dop": (C[t - 1] - x["dO"][x["bd"][t]]) / x["atr"][x["bd"][t]],
        "hs": np.sin(2 * np.pi * (x["bod"][t] // 4) / 24), "hc": np.cos(2 * np.pi * (x["bod"][t] // 4) / 24),
        "eth": float(a == "ETH")})
    for k in range(6):
        f[f"w{k}"] = (x["wd"][x["bd"][t]] == k).astype(float)
    f["t"] = t
    f["day"] = x["idx"][x["bd"][t]]
    f["y"] = (lc[t + 3] - lc[t - 1] > 0).astype(int)
    f["inwin"] = x["bod"][t] < END
    return f


def sec_tn(ctx):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    print("\n==== TN01 次の1時間の向きの予想（毎月学び直し・2019年から。予想が学んだ期間の上位2割なら買い、下位2割なら売りで1時間）")
    F = {a: hourly_features(ctx, a) for a in COINS}
    allF = pd.concat(F.values(), ignore_index=True)
    feats = [c for c in allF.columns if c not in ("t", "day", "y", "inwin")]
    X_ = allF[feats].to_numpy(float)
    ok = np.isfinite(X_).all(1)
    y = allF["y"].to_numpy()
    mons = pd.date_range("2019-01-01", MM.END, freq="MS")
    models = {"ロジスティック回帰": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)),
              "勾配ブースティング": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05, random_state=0)}
    res_tn = {}
    for mname, make in models.items():
        p = np.full(len(allF), np.nan)
        lo_q = np.full(len(allF), np.nan)
        hi_q = np.full(len(allF), np.nan)
        for i, m0 in enumerate(mons):
            m1 = mons[i + 1] if i + 1 < len(mons) else MM.END + pd.Timedelta(days=1)
            tr = ok & (allF["day"] < m0 - pd.Timedelta(days=1)).to_numpy()
            te = ok & (allF["day"] >= m0).to_numpy() & (allF["day"] < m1).to_numpy()
            if not te.any():
                continue
            mdl = make().fit(X_[tr], y[tr])
            p[te] = mdl.predict_proba(X_[te])[:, 1]
            ptr = mdl.predict_proba(X_[tr][-20000:])[:, 1]
            lo_q[te], hi_q[te] = np.quantile(ptr, 0.2), np.quantile(ptr, 0.8)
        acc = np.nanmean((p[ok & np.isfinite(p)] > 0.5) == y[ok & np.isfinite(p)]) * 100
        allF["sig"] = np.where(p >= hi_q, 1.0, np.where(p <= lo_q, -1.0, 0.0)) * allF["inwin"]
        out = {}
        n0 = 0
        for a in COINS:
            x = ctx["X"][a]
            f = allF.iloc[n0:n0 + len(F[a])]
            n0 += len(F[a])
            pos = np.zeros(len(x["C"]))
            for o in range(4):
                pos[f["t"].to_numpy() + o] = np.nan_to_num(f["sig"].to_numpy())
            out[a] = DT.res_pos(x, a, pos * DT.window(x))
        r = with_2019(lambda: DT.show(ctx, "TN01", f"{mname}・次の1時間（2019年から）", out, memo=f"当たった割合{acc:.1f}%"))
        print(f"      当たった割合（予想0.5で分けた時）：{acc:.1f}%")
        res_tn[mname] = dict(r=r, acc=acc)
    SUMM["TN01"] = res_tn
    sec_tn_filters(ctx)
    sec_tn05(ctx)


def forward_filter(obs, means, covs, trans, start):
    """隠れマルコフの「その時点までの情報だけ」の状態の確率（前向きの計算）。"""
    from scipy.stats import multivariate_normal
    K = len(means)
    em = np.column_stack([multivariate_normal(means[k], covs[k], allow_singular=True).pdf(obs) for k in range(K)])
    alpha = np.zeros((len(obs), K))
    a = start.copy()
    for t in range(len(obs)):
        a = (a @ trans if t else a) * em[t]
        s = a.sum()
        a = a / s if s > 0 else np.full(K, 1 / K)
        alpha[t] = a
    return alpha


def sec_tn_filters(ctx):
    from hmmlearn.hmm import GaussianHMM
    X = ctx["X"]
    print("\n==== TN02 日中の状態の切り替え（隠れマルコフ3状態。前半の1時間足で学び、その時点までの情報で状態を判定）でTD01・TG05を絞る")
    state = {}
    for a in COINS:
        x = X[a]
        lc = np.log(x["C"][3::4])
        r = np.r_[0.0, np.diff(lc)]
        obs = np.column_stack([r * 100, np.abs(r) * 100])
        hours = x["idx"][np.minimum(np.arange(len(lc)) // 24, x["nd"] - 1)]
        tr = np.asarray((hours >= MM.START) & (hours < pd.Timestamp("2023-01-01")))
        m = GaussianHMM(n_components=3, covariance_type="full", n_iter=100, random_state=0).fit(obs[tr])
        order = np.argsort(np.sqrt(m.covars_[:, 0, 0]))
        alpha = forward_filter(obs, m.means_, m.covars_, m.transmat_, m.startprob_)
        st = np.argmax(alpha[:, order], 1)
        state[a] = st
        print(f"      {a}：状態ごとの1時間の値動きの大きさ（σ）" + "・".join(f"{np.sqrt(m.covars_[k, 0, 0]):.2f}%" for k in order))
    out = {}
    for pid in ("TD01", "TG05", "TA03"):
        base = FINAL[pid]["tl"]()
        v = {"基準": lambda mask, base=base: to_res(ctx, base)}
        for s in range(3):
            def fn(mask, s=s, base=base, pid=pid):
                tl = {}
                for a in COINS:
                    t = base[a]
                    hb = (t["eb"] // t["f"]) // 4 - 1
                    tl[a] = keep(t, state[a][np.clip(hb, 0, len(state[a]) - 1)] == s)
                return to_res(ctx, tl)
            v[f"状態{s + 1}（{['静か', '中くらい', '荒い'][s]}）の時だけ"] = fn
        D2.run(ctx, "TN02", f"{pid}を、入る時の状態で絞る", v, key=f"TN02・{pid}")
        out[pid] = DT.BEST[f"TN02・{pid}"]
    print("\n==== TN04 日中のハースト指数の代わりに、直近5日の分散比（1時間÷15分）で、勢いが続きやすい時だけ")
    vr = {}
    for a in COINS:
        x = X[a]
        lr = np.r_[0.0, np.diff(np.log(x["C"]))]
        r4 = pd.Series(lr).rolling(4).sum()
        v1 = pd.Series(lr).rolling(480, min_periods=200).var()
        v4 = r4.rolling(480, min_periods=200).var()
        vr[a] = (v4 / (4 * v1)).shift(1).to_numpy()
    for pid in ("TD01", "TG05", "TA03"):
        base = FINAL[pid]["tl"]()
        v = {"基準": lambda mask, base=base: to_res(ctx, base)}
        for lab, cond in (("分散比が1より上（続きやすい）", lambda z: z > 1), ("分散比が1より下（戻りやすい）", lambda z: z <= 1)):
            def fn(mask, cond=cond, base=base):
                tl = {}
                for a in COINS:
                    t = base[a]
                    b = np.clip(t["eb"] // t["f"], 0, len(vr[a]) - 1)
                    tl[a] = keep(t, cond(np.nan_to_num(vr[a][b], nan=1.0)))
                return to_res(ctx, tl)
            v[lab] = fn
        D2.run(ctx, "TN04", f"{pid}を、直近5日の分散比で絞る", v, key=f"TN04・{pid}")


def sec_tn05(ctx):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = ctx["X"]
    print("\n==== TN05 日中の合図を選ぶ機械学習：TD01・TG05の取引ごとに勝ちやすさを予想し、上位3割1.5倍・下位3割見送り（毎月学び直し・2019年から）")
    rows = []
    for pid in ("TD01", "TG05"):
        base = FINAL[pid]["tl"]()
        for a in COINS:
            x = X[a]
            t = base[a]
            lr, z = DT.zscore(x)
            vr = x["V"] / pd.Series(x["V"]).rolling(672, min_periods=200).mean().shift(1).to_numpy()
            vw = D3.vwap(x)
            sb = t["eb"] - 1
            dd = t["d"]
            nd = x["nd"]
            Hm, Lm = x["H"].reshape(nd, DAY), x["L"].reshape(nd, DAY)
            rng_sofar = (np.maximum.accumulate(Hm, 1) - np.minimum.accumulate(Lm, 1)).ravel()
            wins = win_of(t)
            last5 = pd.Series(wins.astype(float)).shift(1).rolling(5, min_periods=1).mean().to_numpy()
            df = pd.DataFrame(dict(pid=pid, coin=a, d=dd, day=x["idx"][dd], i=np.arange(len(dd)), z=np.abs(np.nan_to_num(z[sb])),
                                   vr=np.nan_to_num(vr[sb]), dvw=t["s"] * (x["C"][sb] - vw[sb]) / x["atr"][dd], rng=rng_sofar[sb] / x["atr"][dd],
                                   hs=np.sin(2 * np.pi * (x["bod"][sb] // 4) / 24), hc=np.cos(2 * np.pi * (x["bod"][sb] // 4) / 24),
                                   q=x["q"][dd].astype(float), long=(t["s"] > 0).astype(float), last5=last5, tg=float(pid == "TG05"),
                                   y=wins.astype(int)))
            rows.append(df)
    F = pd.concat(rows, ignore_index=True)
    feats = ["z", "vr", "dvw", "rng", "hs", "hc", "q", "long", "last5", "tg"]
    Xf = F[feats].to_numpy(float)
    ok = np.isfinite(Xf).all(1)
    y = F["y"].to_numpy()
    size = np.ones(len(F))
    for i, m0 in enumerate(pd.date_range("2019-01-01", MM.END, freq="MS")):
        m1 = m0 + pd.offsets.MonthBegin(1)
        tr = ok & (F["day"] < m0 - pd.Timedelta(days=1)).to_numpy()
        te = ok & (F["day"] >= m0).to_numpy() & (F["day"] < m1).to_numpy()
        if not te.any() or tr.sum() < 300:
            continue
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500)).fit(Xf[tr], y[tr])
        pt = mdl.predict_proba(Xf[tr])[:, 1]
        p = mdl.predict_proba(Xf[te])[:, 1]
        size[te] = np.where(p >= np.quantile(pt, 0.7), 1.5, np.where(p <= np.quantile(pt, 0.3), 0.0, 1.0))
    out_b, out_m = {}, {}
    for pid in ("TD01", "TG05"):
        base = FINAL[pid]["tl"]()
        tb, tm = {}, {}
        for a in COINS:
            sel = ((F["pid"] == pid) & (F["coin"] == a)).to_numpy()
            t = dict(base[a])
            tb[a] = t
            t2 = dict(t)
            t2["w"] = t["w"] * size[sel]
            tm[a] = keep(t2, t2["w"] > 0)
        out_b[pid], out_m[pid] = to_res(ctx, tb), to_res(ctx, tm)
    for pid in ("TD01", "TG05"):
        rb = with_2019(lambda: DT.show(ctx, "TN05", f"参考：{pid}（{FINAL[pid]['name']}、2019年から）", out_b[pid]))
        rm = with_2019(lambda: DT.show(ctx, "TN05", f"{pid}を機械学習で選ぶ（上位3割1.5倍・下位3割見送り、2019年から）", out_m[pid]))
        SUMM.setdefault("TN05", {})[pid] = (rb, rm)


# ---------------------------------------------------------------- TP 実行の確認
def sec_tp(ctx):
    X, X5 = ctx["X"], ctx["X5"]
    nd = len(ctx["idx"])
    print("\n==== TP03 足の中の順番：逆指値で入る TC07（最初の2時間・S1の向き）と TA04（アジア時間のレンジ）を5分足で")
    for name, rb, xbar, filt in (("TC07", 24, 240, True), ("TA04", 84, 240, False)):
        out = {}
        for a in COINS:
            x, x5 = X[a], X5[a]
            Hm, Lm = x5["H"].reshape(nd, 288), x5["L"].reshape(nd, 288)
            hi, lo = Hm[:, :rb].max(1), Lm[:, :rb].min(1)
            up, dn = hi, lo
            if filt:
                up = np.where(x["sdir"] > 0, hi, np.nan)
                dn = np.where(x["sdir"] < 0, lo, np.nan)
            nan = np.full(nd, np.nan)
            d, s, e, xp, eb, xb = D2.brk_p(x5["O"], x5["H"], x5["L"], x5["C"], 288, np.full(nd, rb, np.int64), np.full(nd, xbar - 1, np.int64),
                                           np.full(nd, xbar, np.int64), up, dn, lo, hi, nan, nan, nan, np.zeros(nd, np.int64), np.isfinite(x["atr"]))
            out[a] = DT.res_trades(x, a, d, s, e, xp, np.ones(len(d)), eb // 3, xb // 3)
        DT.show(ctx, "TP03", f"{name}を5分足で（損切りはレンジの反対側・翌5時）", out, memo="5分足で計算し直した確かめ")
    print("\n==== TP04 約定の遅れ：合図の1本後（15分後）に入る（TD01・TG05）、逆指値のすべり（TA03、片道0.01%・0.03%）")
    for pid in ("TD01", "TG05"):
        for dl in (1, 2):
            DT.show(ctx, "TP04", f"{pid}（{FINAL[pid]['name']}）を{dl * 15}分遅れで", to_res(ctx, FINAL[pid]["tl"](delay=dl)))
    for sl in (0.0001, 0.0003):
        nm = FINAL["TA03"]["name"]
        conf, dbl, wk = "確認" in nm, "2倍" in nm, "平日" in nm
        t = ta03_tl(ctx, confirm=conf, weekday=wk, slip=sl)
        if dbl:
            t = {a: doubled(v, nd, 2, 2.0) for a, v in t.items()}
        DT.show(ctx, "TP04", f"TA03（{nm}）・逆指値のすべり片道{sl * 100:.2f}%", to_res(ctx, t))
    print("\n==== TP05 土日を避ける（米国株の休みの日のTA03、スプレッドが広がりやすい土日）")
    wd = ctx["idx"].dayofweek.to_numpy()
    for pid in ("TA03", "TD01", "TG05"):
        base = FINAL[pid]["tl"]()
        for lab, cond in (("平日だけ", lambda d: wd[d] < 5), ("土日だけ", lambda d: wd[d] >= 5)):
            DT.show(ctx, "TP05", f"{pid}（{FINAL[pid]['name']}）・{lab}", to_res(ctx, {a: keep(t, cond(t["d"])) for a, t in base.items()}))
        # 土日のスプレッドが倍（往復0.10%）の場合
        res = to_res(ctx, base)
        for a, t in base.items():
            wk = wd[t["d"]] >= 5
            extra = np.bincount(t["d"][wk], weights=(0.5 * t["w"] * COST * t["e"] / X[a]["atr"][t["d"]])[wk], minlength=nd)
            res[a]["s"] = res[a]["s"] + extra
        DT.show(ctx, "TP05", f"{pid}（{FINAL[pid]['name']}）・土日はスプレッドが倍", res)
    print("\n==== TP06 昼12時半に注文して、翌朝8時20分に決済する形（9〜12時半のレンジのブレイク、損切りは反対側、5分足）")
    for filt in (True, False):
        for xbar, xl in ((240, "翌5時"), (279, "翌朝8時15分")):
            out = {}
            for a in COINS:
                x, x5 = X[a], X5[a]
                Hm, Lm = x5["H"].reshape(nd, 288), x5["L"].reshape(nd, 288)
                hi, lo = Hm[:, :42].max(1), Lm[:, :42].min(1)
                up, dn = hi, lo
                if filt:
                    up = np.where(x["sdir"] > 0, hi, np.nan)
                    dn = np.where(x["sdir"] < 0, lo, np.nan)
                nan = np.full(nd, np.nan)
                d, s, e, xp, eb, xb = D2.brk_p(x5["O"], x5["H"], x5["L"], x5["C"], 288, np.full(nd, 42, np.int64), np.full(nd, xbar - 1, np.int64),
                                               np.full(nd, xbar, np.int64), up, dn, lo, hi, nan, nan, nan, np.zeros(nd, np.int64), np.isfinite(x["atr"]))
                out[a] = DT.res_trades(x, a, d, s, e, xp, np.ones(len(d)), eb // 3, xb // 3)
            r = DT.show(ctx, "TP06", f"12時半に注文：9〜12時半のレンジ・{'S1の向き' if filt else '向きの絞りなし'}・決済{xl}", out, memo="5分足")
            x_ = r["_x"]
            sm, xm = ctx["s4"].resample("ME").sum(), x_.resample("ME").sum()
            mix = R1.stats(ctx["s4"].add(0.5 * sm.std() / xm.std() * x_, fill_value=0))
            print(f"      S4案と月の相関{sm.corr(xm):+.2f}・S4案に足すと{mix['安定度']:.2f}")


SUMM = {}
SECTIONS = {"cand": sec_cand, "tm": sec_tm, "tn": sec_tn, "tp": sec_tp}


def main(cache, only=None):
    names = list(SECTIONS) if not only else ["cand"] + [n for n in only.split(",") if n != "cand"]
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
    print("\n==== 最後の形")
    for pid, f in FINAL.items():
        r = f["r"]
        print(f"  {pid}：{f['name']}：年{r['年平均%']:+.2f}% 落込{r['最大の落ち込み%']:.1f}% 安定度{r['安定度']:.2f}（前半{r['_h1s']:.2f}・後半{r['_h2s']:.2f}）"
              f"・倍のコストで年{r['_r2']['年平均%']:+.2f}%（{r['_r2']['安定度']:.2f}）・年{r['_n']:.0f}回")
    return SUMM


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
