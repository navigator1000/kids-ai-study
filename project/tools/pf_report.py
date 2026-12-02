#!/usr/bin/env python3
"""ランキング上位の形の PF（プロフィットファクター）・勝率・平均の勝ち÷平均の負け。

PF ＝ 勝った取引の利益の合計 ÷ 負けた取引の損失の合計（取引ごと、コスト・スワップ込み、量の倍率込み）。
期間は 2018年1月〜2026年11月16日（ランキングと同じ）。どの形も、計算し直した毎日の損益の安定度が
ランキングの値と同じになることを確かめてから PF を出す。

・翌朝まで持つ形：R03・M08・R02（ランキングの上位3つ）、S4案・S1・A01（候補）
  S1の仲間（S1・S4案・R02・R03）と A01 は、1銘柄1日1回の取引なので、銘柄ごとの毎日の損益がそのまま取引の損益。
  M08 は、値幅ブレイク（向きなし）・F02・F08 の3つの部品がそれぞれ1銘柄1日1回なので、部品ごとの毎日の損益を取引とみなす。
・LINE で回している ETHだけの R02（8時20分。8時15分と8時30分ではさむ）：計算どおりの量と、入金5,000円の実際のロット。
・デイトレの最後の形：TA03（1分足・同じ1分に抜けた日は半分の量）・TD01・TG05。
使い方: python3 project/tools/pf_report.py <キャッシュ（BTC_15m.csv・*_15m_vol.csv・*_5m.csv・*_1m_old.csv・*_1m.csv・USDJPY.csv と日足）>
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
import dt_1m_check as C1  # noqa: E402
import more_methods_lab as MM  # noqa: E402
import round1_lab as R1  # noqa: E402
import round2_lab as R2  # noqa: E402
import round4_lab as R4  # noqa: E402
import round7_lab as R7  # noqa: E402
import vantage_eth_lots as VE  # noqa: E402
import vantage_exit_time as VX  # noqa: E402

COINS = ("BTC", "ETH")
YRS = (MM.END - MM.START).days / 365.25


def clip(s):
    return s[(s.index >= MM.START) & (s.index <= MM.END)]


def pf_of(p):
    win, loss = p[p > 0], p[p < 0]
    return win.sum() / -loss.sum()


def pf_row(name, pnl, daily=None, ref=None):
    """pnl：取引ごとの損益（日付つきの Series、どの単位でもよい）。daily：安定度を確かめる毎日の損益。ref：ランキングの安定度。"""
    pnl = pnl[pnl != 0]
    p = pnl.to_numpy(float)
    win, loss = p[p > 0], p[p < 0]
    pf = pf_of(p)
    h1, h2 = pf_of(pnl[pnl.index < R1.SPLIT].to_numpy(float)), pf_of(pnl[pnl.index >= R1.SPLIT].to_numpy(float))
    st = R1.stats(daily)["安定度"] if daily is not None else np.nan
    chk = "" if ref is None else ("（ランキングと一致）" if abs(st - ref) < 0.015 else f"（ランキングは{ref}。違う）")
    print(f"  {name:44s} PF {pf:4.2f}（前半{h1:4.2f}・後半{h2:4.2f}）｜勝率{len(win) / len(p) * 100:3.0f}%｜"
          f"平均の勝ち÷平均の負け {win.mean() / -loss.mean():4.2f}｜年{len(p) / YRS:4.0f}回｜安定度{st:5.2f}{chk}")
    return dict(name=name, pf=pf, pf1=h1, pf2=h2, wr=len(win) / len(p), payoff=win.mean() / -loss.mean(), n=len(p) / YRS, stab=st)


def swing(cache):
    print("==== 翌朝まで持つ形（ランキングの上位3つと候補。取引ごと・コストとスワップ込み）")
    D = R1.prep(cache)
    parts = R7.s1_parts(D, COINS, D["BTC"])
    rules = R7.size_rules(parts, COINS)

    def r02_05(a, p):
        n, w, _ = R7.day_stats(R7.taken(p), a, p["idx"])
        return p["mq"] * np.where(R7.lost_last(n, w, 2), 2.0, np.where(R7.won_last(n, w, 1), 0.5, 1.0))

    def s1_family(fn):
        per, _ = R7.build(parts, fn)
        return pd.concat([clip(per[a]) for a in COINS]), R1.total(per)

    out = []
    out.append(pf_row("1位 R03（2銘柄の負けを合わせて数える）", *s1_family(rules["R03"]), ref=2.27))
    # M08：値幅ブレイク（向きなし・5〜8時は見送る）×静かな日だけ ＋ F02×0.5 ＋ F08×0.5
    pv, _ = R4.vbo_var(D, "oco", True)
    mq = {a: R4.mult(D[a], "静かな日だけ") for a in COINS}
    f02, f08 = R4.comp_oco(D, "F02"), R4.comp_oco(D, "F08")
    daily = R4.tot(pv, mq).add(0.5 * R4.tot(f02), fill_value=0).add(0.5 * R4.tot(f08), fill_value=0)
    tr = [clip(pv[a] * mq[a]) for a in COINS] + [clip(0.5 * f[a]) for f in (f02, f08) for a in COINS]
    out.append(pf_row("2位 M08（向きなし＋静かな日だけ＋F02・F08）", pd.concat(tr), daily, ref=2.23))
    out.append(pf_row("3位 R02（S4案＋勝った翌日は0.5倍）", *s1_family(r02_05), ref=2.23))
    out.append(pf_row("候補 S4案（直近2日が全敗なら翌日2倍）", *s1_family(rules["S4案"]), ref=2.18))
    out.append(pf_row("候補 S1（ETHもBTCの向き＋静かな日だけ）", *s1_family(rules["S1"]), ref=2.06))
    per0, _ = R2.combo(D)
    out.append(pf_row("候補 A01（値幅ブレイクの基本形）", pd.concat([clip(per0[a]) for a in COINS]), R4.tot(per0), ref=1.74))

    print("\n==== LINE で回している ETHだけの R02（8時15分／8時30分の区切り）")
    fx = pd.read_csv(os.path.join(cache, "USDJPY.csv"), index_col=0, parse_dates=True)["close"]
    fx = fx[~fx.index.duplicated()].sort_index()
    for off, lab in ((93, "8時15分"), (94, "8時30分")):
        days, x, T, TM, mult = VE.eth_trades(D, off)
        fxd = fx.reindex(pd.DatetimeIndex(days).normalize().union(fx.index)).ffill().reindex(pd.DatetimeIndex(days).normalize()).bfill().to_numpy()
        m = mult["R02"]
        t = T[T.q & (days[T.d.to_numpy()] >= MM.START) & (days[T.d.to_numpy()] <= MM.END)]
        d = t.d.to_numpy()
        when = pd.DatetimeIndex(days[d])
        ideal = pd.Series(m[d] * t.w.to_numpy() * t.cw.to_numpy() * t.R.to_numpy(), index=when)
        p, *_ = VE.yen(days, x, T, m, 1_000_000, 0.01, fxd)
        out.append(pf_row(f"ETHだけ R02・{lab}・計算どおりの量", ideal, p))
        A, f = x["atr"][d], fxd[d]
        tgt = m[d] * t.cw.to_numpy() * t.w.to_numpy() * 5_000 * 0.01 / (A * f)
        lots = np.maximum(np.round(tgt / 0.01) * 0.01, 0.01)
        p5, *_ = VE.yen(days, x, T, m, 5_000, 0.01, fxd)
        out.append(pf_row(f"ETHだけ R02・{lab}・入金5,000円の実際のロット", pd.Series(lots * t.R.to_numpy() * A * f, index=when), p5))
    return out


def daytrade(cache):
    print("\n==== デイトレの最後の形（取引ごと・コスト込み。スワップの時刻の前に決済）")
    X = DT.load(cache)
    idx = X["BTC"]["idx"]
    ctx = dict(X=X, X5=D2.C5.load5(cache, idx), idx=idx, us=VX.summer(idx))
    d1 = int(np.searchsorted(idx, C1.FIRST1))
    X1 = C1.load_fine(cache, idx, ["1m_old", "1m"], 1440, d1)
    raw1 = C1.raw_trades(ctx, X1, 1440, d1)
    fin = D5.finals(ctx)
    out = []
    for name, tl, ref in (("TA03（1分足・同じ1分なら半分の量）", C1.final_form(ctx, raw1, 1440, confirm="half"), 1.30),
                          ("TD01（1日全敗で2倍）", fin["TD01"], 1.34), ("TG05（利確ATR×1）", fin["TG05"], 1.43)):
        pnl = []
        for a in COINS:
            t = tl[a]
            dd = idx[t["d"]]
            k = np.asarray((dd >= MM.START) & (dd <= MM.END))
            A = X[a]["atr"][t["d"]]
            g = 0.5 * t["w"] * (t["s"] * (t["xp"] - t["e"]) - DT.COST * t["e"]) / A
            pnl.append(pd.Series(g[k], index=dd[k]))
        res = D4.to_res(ctx, tl)
        sw = sum(float(np.sum(res[a]["s"])) for a in COINS)
        r = pf_row(name, pd.concat(pnl), DT.total(res, 1.0, COINS, idx), ref=ref)
        if abs(sw) > 1e-9:
            print(f"      （スワップが {sw:.3f}% あり、上の PF には入っていない）")
        out.append(r)
    return out


if __name__ == "__main__":
    swing(sys.argv[1])
    daytrade(sys.argv[1])
