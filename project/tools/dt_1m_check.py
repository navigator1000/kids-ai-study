#!/usr/bin/env python3
"""デイトレの最後の形 TA03（ニューヨークの寄り付き30分のレンジのブレイク・もう一方の銘柄の確認・平日だけ）を、1分足で計算し直す（計画書 TP08）。

5分足では次の3つを5分の区切りで決めていた。1分足なら、どれも本当の順番に近づく。
- 同じ足で上と下の両方に届いたら見送り
- 約定した足で損切りにも届いていたら、損切りが先
- 「もう一方の銘柄が、同じ向きに先に抜けた」（同じ足も先とみなす）
3つ目は、同じ足の中でどちらが先かが分からない。実際に注文を出すと、先に抜けた方は確認がないので入らず、後に抜けた方だけに入る。
そこで「同じ足も先とみなす（元の形）」「同じ足なら両方を半分の量（どちらが先かは半々）」「1本前までに抜けた時だけ」の3通りを並べる。
確認なし・平日だけの形と、すべり（片道0.01%・0.02%）も見る。期間は全期間（2018年〜、前半・後半）と、2024年1月〜。
TD01・TG05は足の始値で入り、決済も足の区切りか利確だけなので、足の中の順番の影響はない。S4案と3つを重ねた形（第4回）も、TA03を1分足に替えて計算し直す。
エンジンは dt2_lab.brk_p で、1日の本数だけ変える。5分足（1日288本）で計算した取引が、dt4_lab の最後の形と一致することも確かめる。
1R＝日足のATR1本分＝資金の0.5%、往復0.05%（0%・0.10%も）。結果は results.csv（グループ「計画・デイトレ・1分足」、計画ID TP08）。
使い方: python3 project/tools/dt_1m_check.py <キャッシュ（BTC_1m_old.csv・BTC_1m.csv・ETHも、BTC_5m.csv・ETH_5m.csv・BTC_15m_vol.csv・ETH_15m_vol.csv と日足）>
1分足の取り方: python3 project/tools/marketdata.py klines_fast BTCUSDT <キャッシュ>/BTC_1m_old.csv 1m 2017-12-01 2024-01-01
              python3 project/tools/marketdata.py klines_fast BTCUSDT <キャッシュ>/BTC_1m.csv 1m 2024-01-01（ETHUSDT も）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dt1_lab as DT  # noqa: E402
import dt2_lab as D2  # noqa: E402
import dt4_lab as D4  # noqa: E402
import dt5_lab as D5  # noqa: E402
import more_methods_lab as MM  # noqa: E402
import round1_lab as R1  # noqa: E402
import round7_lab as R7  # noqa: E402
import vantage_exit_time as VX  # noqa: E402
from registry import SPLIT, drop, metrics_row, record  # noqa: E402

GROUP = "計画・デイトレ・1分足"
FIRST1 = pd.Timestamp("2017-12-01")          # 1分足の始まり
RECENT = pd.Timestamp("2024-01-01")
PERIODS = (("全期間", MM.START), ("2024年〜", RECENT))
COINS = DT.COINS


def load_fine(cache, days, names, P, d0):
    """days[d0] から最後の日までを、1日 P 本の足にそろえる（names のファイルをつなぐ）。抜けた足は前の値で埋め、日ごとの抜けた本数も返す。"""
    X = {}
    for a in COINS:
        df = pd.concat([pd.read_csv(os.path.join(cache, f"{a}_{n}.csv"), index_col=0, parse_dates=True) for n in names])
        df = df[~df.index.duplicated()].sort_index()
        full = pd.date_range(days[d0], days[-1] + pd.Timedelta(days=1), freq=f"{1440 // P}min", inclusive="left")
        df = df.reindex(full)
        miss = df["close"].isna().to_numpy().reshape(-1, P).sum(1)
        for c in ("open", "high", "low", "close"):
            df[c] = df[c].ffill().bfill()
        X[a] = {k: np.ascontiguousarray(df[c].to_numpy()) for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"))}
        X[a]["miss"] = miss
    return X


def raw_trades(ctx, Xf, P, d0):
    """TA03 の取引の一覧（確認・曜日の絞りの前）。dt3_lab.ta03_raw と同じ時刻を、1日 P 本の足で。"""
    sc = P // 288
    m = len(ctx["idx"]) - d0
    us = ctx["us"][d0:]
    s0, xb, rl = np.where(us, 162, 174) * sc, np.where(us, 240, 252) * sc, 6 * sc
    out = {}
    for a in COINS:
        xf = Xf[a]
        cols = s0[:, None] + np.arange(rl)[None, :]
        hi = np.take_along_axis(xf["H"].reshape(m, P), cols, 1).max(1)
        lo = np.take_along_axis(xf["L"].reshape(m, P), cols, 1).min(1)
        nan = np.full(m, np.nan)
        ok = np.isfinite(ctx["X"][a]["atr"][d0:])
        d, s, e, xp, eb, xbb = D2.brk_p(xf["O"], xf["H"], xf["L"], xf["C"], P, (s0 + rl).astype(np.int64), (xb - sc).astype(np.int64),
                                        xb.astype(np.int64), hi, lo, lo, hi, nan, nan, nan, np.zeros(m, np.int64), ok)
        out[a] = dict(d=d + d0, s=s, e=e, xp=xp, eb=eb + d0 * P, xb=xbb + d0 * P)
    return out


def final_form(ctx, raw, P, confirm="same", weekday=True, slip=0.0):
    """dt4_lab.ta03_tl と同じ絞り。confirm="same"：もう一方が同じ足までに同じ向きに抜けた、"half"：同じ足なら半分の量、
    "before"：1本前までに抜けた時だけ、None：確認なし。"""
    nd = len(ctx["idx"])
    wd = ctx["idx"].dayofweek.to_numpy()
    out = {}
    for a in COINS:
        t = dict(raw[a], w=np.ones(len(raw[a]["d"])), f=P // 96)
        k = np.ones(len(t["d"]), bool)
        if confirm:
            o = raw["ETH" if a == "BTC" else "BTC"]
            first, side = np.full(nd, 10 ** 9), np.zeros(nd)
            first[o["d"]] = o["eb"] - o["d"] * P
            side[o["d"]] = o["s"]
            mine, other = t["eb"] - t["d"] * P, first[t["d"]]
            k &= (side[t["d"]] == t["s"]) & ((other < mine) if confirm == "before" else (other <= mine))
            if confirm == "half":
                t["w"] = np.where(other < mine, 1.0, 0.5)
        if weekday:
            k &= wd[t["d"]] < 5
        t = D4.keep(t, k)
        if slip:
            t["e"] = t["e"] * (1 + t["s"] * slip)
            t["xp"] = t["xp"] * (1 - t["s"] * slip)
        out[a] = t
    return out


def cut(x, p0):
    return x[(x.index >= p0) & (x.index <= MM.END)]


def halves(x):
    return metrics_row(x[x.index < SPLIT])["安定度"], metrics_row(x[x.index >= SPLIT])["安定度"]


def evaluate(ctx, tls, p0):
    """p0〜の成績（往復0.05%・0%・0.10%）、取引の数（半分の量は0.5回）、1回の平均、銘柄ごと、S4案に半分の振れ幅で足した時。"""
    res = D4.to_res(ctx, tls)
    xs = {cm: cut(DT.total(res, cm, COINS, ctx["idx"]), p0) for cm in (1.0, 0.0, 2.0)}
    x = xs[1.0]
    yrs = (MM.END - p0).days / 365.25
    k = {a: np.asarray((ctx["idx"][t["d"]] >= p0) & (ctx["idx"][t["d"]] <= MM.END)) for a, t in tls.items()}
    w = np.concatenate([t["w"][k[a]] for a, t in tls.items()])
    ret = np.concatenate([(t["s"] * (t["xp"] - t["e"]) / t["e"])[k[a]] for a, t in tls.items()])
    n = float(w.sum())
    coin = {a: float(cut(pd.Series(res[a]["g"] - res[a]["c"] - res[a]["s"], index=ctx["idx"]), p0).sum() / yrs) for a in COINS}
    s4 = cut(ctx["s4"], p0)
    sm, xm = s4.resample("ME").sum(), x.resample("ME").sum()
    sc = 0.5 * sm.std() / xm.std() if xm.std() > 0 else 0.0
    mixx = s4.add(sc * x, fill_value=0)
    v = dict(r=metrics_row(x, trades_per_year=n / yrs), r0=metrics_row(xs[0.0]), r2=metrics_row(xs[2.0]), n=n / yrs,
             gross=float(np.sum(w * ret) / n * 100) if n else np.nan, wr=float(np.sum(w * (ret - DT.COST > 0)) / n * 100) if n else np.nan,
             coin=coin, corr=float(sm.corr(xm)), mix=metrics_row(mixx), s4=metrics_row(s4), x=x, h=(np.nan, np.nan), mh=(np.nan, np.nan))
    if p0 < SPLIT:
        v["h"], v["mh"] = halves(x), halves(mixx)
    return v


def verdict(v, fam):
    """計画書の1次・2次・3次（全期間だけ）。fam：同じ考え方の形の年平均%。"""
    r = v["r"]
    neg = 0 if r["マイナスの年"] == "なし" else len(str(r["マイナスの年"]).split(","))
    p1 = r["年平均%"] > 0 and float(r["前半の年平均%"] or -1) > 0 and float(r["後半の年平均%"] or -1) > 0 and v["n"] >= 100
    p2 = (p1 and np.mean([f > 0 for f in fam]) >= 0.7 and all(c > 0 for c in v["coin"].values()) and r["安定度"] >= 0.8 and neg <= 2
          and v["r2"]["年平均%"] > 0)
    p3 = p2 and v["corr"] < 0.5 and v["mix"]["安定度"] > v["s4"]["安定度"]
    return "3次合格" if p3 else ("2次合格・3次不合格" if p2 else ("1次合格・2次不合格" if p1 else "1次不合格"))


def show(name, tf, per, v, memo=""):
    r = v["r"]
    hs = f"（前半{v['h'][0]:.2f}・後半{v['h'][1]:.2f}）" if v["h"][0] == v["h"][0] else ""
    ms = f"（前半{v['mh'][0]:.2f}・後半{v['mh'][1]:.2f}）" if v["mh"][0] == v["mh"][0] else ""
    print(f"  {per:5s} {name:40s} 年{r['年平均%']:+6.2f}% 落込{r['最大の落ち込み%']:5.1f}% 安定度{r['安定度']:5.2f}{hs} 年{v['n']:4.0f}回 "
          f"1回{v['gross']:+.3f}% 勝率{v['wr']:.0f}% ｜コストなし{v['r0']['年平均%']:+.1f}%（{v['r0']['安定度']:.2f}）・"
          f"倍{v['r2']['年平均%']:+.1f}%（{v['r2']['安定度']:.2f}）｜" + " ".join(f"{a}{c:+.1f}%" for a, c in v["coin"].items())
          + f" ｜S4案と相関{v['corr']:+.2f}・足すと{v['mix']['安定度']:.2f}{ms}（S4案だけ{v['s4']['安定度']:.2f}）｜負け年{r['マイナスの年']}")
    record(グループ=GROUP, 計画ID="TP08", 名前=f"TP08 {name}・{per}", 銘柄="BTC,ETH", 時間足=tf,
           メモ=(memo + "。" if memo else "") + f"{per}。コストなし年{v['r0']['年平均%']:+.2f}%・安定度{v['r0']['安定度']:.2f}、"
                                               f"往復0.10%で年{v['r2']['年平均%']:+.2f}%・安定度{v['r2']['安定度']:.2f}。1回の平均{v['gross']:+.3f}%・"
                                               f"勝率{v['wr']:.0f}%。" + "・".join(f"{a}だけ年{c:+.1f}%" for a, c in v["coin"].items())
                                               + f"。S4案と月の相関{v['corr']:+.2f}、S4案（同じ期間で安定度{v['s4']['安定度']:.2f}）に半分の振れ幅で足すと"
                                                 f"{v['mix']['安定度']:.2f}",
           **v["r"])


VARIANTS = (("確認なし・毎日", dict(confirm=None, weekday=False), "元のTA03"),
            ("確認なし・平日だけ", dict(confirm=None), ""),
            ("最後の形（同じ足も先とみなす）", dict(), "第4回の最後の形"),
            ("最後の形・同じ足なら半分の量", dict(confirm="half"), "同じ足で抜けた日は、どちらが先かが半々として両方を半分の量"),
            ("最後の形・1本前までに抜けた時だけ", dict(confirm="before"), "同じ足で抜けた日は入らない"),
            ("最後の形・すべり片道0.01%", dict(slip=0.0001), "すべりあり"),
            ("最後の形・すべり片道0.02%", dict(slip=0.0002), "すべりあり"),
            ("同じ足なら半分・すべり片道0.01%", dict(confirm="half", slip=0.0001), "すべりあり"),
            ("確認なし・平日だけ・すべり片道0.01%", dict(confirm=None, slip=0.0001), "すべりあり"),
            ("確認なし・平日だけ・すべり片道0.02%", dict(confirm=None, slip=0.0002), "すべりあり"))


def main(cache):
    print(f"（古い「{GROUP}」の行を {drop(GROUP)} 行消して、計算し直す）")
    X = DT.load(cache)
    idx = X["BTC"]["idx"]
    d1 = int(np.searchsorted(idx, FIRST1))
    X5 = load_fine(cache, idx, ["5m"], 288, 0)
    X1 = load_fine(cache, idx, ["1m_old", "1m"], 1440, d1)
    for a in COINS:
        k = np.asarray(idx[d1:] >= MM.START)
        m5, m1 = X5[a]["miss"][d1:][k], X1[a]["miss"][k]
        print(f"  {a}：2018年1月〜の{int(k.sum())}日で、抜けた足 5分足{int(m5.sum())}本（{int((m5 > 0).sum())}日）・"
              f"1分足{int(m1.sum())}本（{int((m1 > 0).sum())}日）")
    D = R1.prep(cache)
    parts = R7.s1_parts(D, COINS, D["BTC"])
    per, _ = R7.build(parts, R7.size_rules(parts, COINS)["S4案"])
    s4 = R1.total(per)
    ctx = dict(X=X, X5=D2.C5.load5(cache, idx), idx=idx, us=VX.summer(idx), s4=s4, s4r=R1.stats(s4))

    # 同じエンジンを5分足で回すと、dt4_lab の最後の形と同じ取引になるか
    raw5 = raw_trades(ctx, X5, 288, 0)
    ref = D4.ta03_tl(ctx, confirm=True, weekday=True)
    fin5 = final_form(ctx, raw5, 288)
    same = all(np.array_equal(fin5[a][k], ref[a][k]) for a in COINS for k in ("d", "s", "e", "xp", "eb", "xb"))
    print(f"==== TP08 TA03 を1分足で（〜{MM.END:%Y年%m月%d日}）。5分足の取引が dt4_lab の最後の形と一致：{'はい' if same else 'いいえ'}")
    assert same
    raw1 = raw_trades(ctx, X1, 1440, d1)
    out = {}
    for pname, p0 in PERIODS:
        for name, kw, memo in VARIANTS:
            for P, raw, tf in ((288, raw5, "5分足"), (1440, raw1, "1分足")):
                v = evaluate(ctx, final_form(ctx, raw, P, **kw), p0)
                show(f"{tf}・{name}", tf, pname, v, memo)
                out[(pname, tf, name)] = v
    print("\n==== 1次・2次・3次（全期間。同じ考え方の形＝確認ありの6通り／確認なしの4通り）")
    for tf in ("5分足", "1分足"):
        fam = [out[("全期間", tf, n)]["r"]["年平均%"] for n, kw, _ in VARIANTS if kw.get("confirm", "same")]
        fam0 = [out[("全期間", tf, n)]["r"]["年平均%"] for n, kw, _ in VARIANTS if not kw.get("confirm", "same")]
        for n in ("最後の形（同じ足も先とみなす）", "最後の形・同じ足なら半分の量", "最後の形・1本前までに抜けた時だけ", "確認なし・平日だけ"):
            print(f"  {tf}・{n}：{verdict(out[('全期間', tf, n)], fam0 if n.startswith('確認なし') else fam)}")

    # 5分足と1分足で、入った日の違い（全期間・最後の形）
    a5, a1 = final_form(ctx, raw5, 288), final_form(ctx, raw1, 1440)
    for a in COINS:
        k5 = np.asarray(idx[a5[a]["d"]] >= MM.START)
        k1 = np.asarray(idx[a1[a]["d"]] >= MM.START)
        r5 = dict(zip(a5[a]["d"][k5].tolist(), (a5[a]["s"] * (a5[a]["xp"] - a5[a]["e"]) / a5[a]["e"])[k5]))
        r1 = dict(zip(a1[a]["d"][k1].tolist(), (a1[a]["s"] * (a1[a]["xp"] - a1[a]["e"]) / a1[a]["e"])[k1]))
        only5 = set(r5) - set(r1)
        both = sorted(set(r5) & set(r1))
        flip = sum(1 for d in both if np.sign(r5[d]) != np.sign(r1[d]))
        g5 = np.mean([r5[d] for d in only5]) * 100 if only5 else np.nan
        print(f"  {a}：5分足だけで入った日{len(only5)}（その日の平均{g5:+.3f}%）・1分足だけ{len(set(r1) - set(r5))}・両方{len(both)}"
              f"（勝ち負けが入れ替わった日{flip}）")
        sm1 = final_form(ctx, raw1, 1440, confirm="half")[a]
        kk = np.asarray(idx[sm1["d"]] >= MM.START)
        print(f"      1分足で、もう一方と同じ1分の中で抜けた取引：{(sm1['w'][kk] < 1).mean() * 100:.0f}%")

    # 第4回の「S4案＋日中の3つ（半分の振れ幅）」を、TA03だけ1分足に替えて
    print("\n==== 第4回の TM01：S4案＋日中の3つ（TA03・TD01・TG05を同じ量で重ね、S4案の半分の振れ幅に）")
    fin = D5.finals(ctx)
    for lab, ta in (("TA03は5分足（第4回のまま）", fin["TA03"]), ("TA03は1分足・最後の形", final_form(ctx, raw1, 1440)),
                    ("TA03は1分足・同じ足なら半分の量", final_form(ctx, raw1, 1440, confirm="half")),
                    ("TA03は1分足・確認なし・平日だけ", final_form(ctx, raw1, 1440, confirm=None)),
                    ("TA03なし（TD01・TG05だけ）", None)):
        tot = None
        for t in ([ta] if ta is not None else []) + [fin["TD01"], fin["TG05"]]:
            x = DT.total(D4.to_res(ctx, t), 1.0, COINS, idx)
            tot = x if tot is None else tot.add(x, fill_value=0)
        for pname, p0 in PERIODS:
            s4p, tp = cut(s4, p0), cut(tot, p0)
            sc = 0.5 * s4p.resample("ME").sum().std() / tp.resample("ME").sum().std()
            mix = s4p.add(sc * tp, fill_value=0)
            m = metrics_row(mix)
            h = halves(mix) if p0 < SPLIT else (np.nan, np.nan)
            hs = f"（前半{h[0]:.2f}・後半{h[1]:.2f}）" if h[0] == h[0] else ""
            yl = " ".join(f"{y}:{s:+.1f}" for y, s in mix.groupby(mix.index.year).sum().items())
            print(f"  {pname:5s} {lab:28s} 年{m['年平均%']:+6.2f}% 落込{m['最大の落ち込み%']:5.1f}% 安定度{m['安定度']:5.2f}{hs}"
                  f"（S4案だけ{metrics_row(s4p)['安定度']:.2f}）｜{yl}")
            record(グループ=GROUP, 計画ID="TP08", 名前=f"TP08 S4案＋日中の形（{lab}）・{pname}", 銘柄="BTC,ETH", 時間足="1分足・15分足・日足",
                   メモ=f"{pname}。日中の形を同じ量で重ね、S4案の半分の振れ幅（×{sc:.2f}）にして足す", **m)


if __name__ == "__main__":
    main(sys.argv[1])
