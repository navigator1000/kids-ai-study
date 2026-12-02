#!/usr/bin/env python3
"""ランキング上位の形と候補の PF（プロフィットファクター）・勝率・平均の勝ち÷平均の負け。

PF ＝ 勝った取引の利益の合計 ÷ 負けた取引の損失の合計（取引ごと、コスト・スワップ込み、量の倍率込み）。
期間は 2018年1月〜2026年11月16日（ランキングと同じ）。どの形も、計算し直した毎日の損益の安定度が
ランキングの値と同じになることを確かめてから PF を出す。

・翌朝まで持つ形：R03・M08・R02（ランキングの上位3つ）と、候補の S4案・S1・S2・国内現物S1・A01
  S1の仲間（S1・S4案・R02・R03・国内現物S1）と A01 は、1銘柄1日1回の取引なので、銘柄ごとの毎日の損益がそのまま取引の損益。
  M08 は値幅ブレイク（向きなし）・F02・F08、S2 は値幅ブレイクと C29 の部品ごとに数える（C29 は持ち続けた区間を1回とする）。
・LINE で回している ETHだけの R02（8時20分。8時15分と8時30分ではさむ）：計算どおりの量と、入金5,000円の実際のロット。
・デイトレの最後の形：TA03（1分足・同じ1分に抜けた日は半分の量）・TD01・TG05。
結果は project/research/pf_top.json にも書く（ランキングのページのデータを作る ranking_data.py が読む）。
使い方: python3 project/tools/pf_report.py <キャッシュ（BTC_15m.csv・*_15m_vol.csv・*_5m.csv・*_1m_old.csv・*_1m.csv・USDJPY.csv と日足）>
"""
import json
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
import round3_lab as R3  # noqa: E402
import round4_lab as R4  # noqa: E402
import round5b_lab as R5B  # noqa: E402
import round7_lab as R7  # noqa: E402
import vantage_eth_lots as VE  # noqa: E402
import vantage_exit_time as VX  # noqa: E402

COINS = ("BTC", "ETH")
YRS = (MM.END - MM.START).days / 365.25
OUT = os.path.join(HERE, "..", "research", "pf_top.json")
# ランキングの行（results.csv のグループと名前）
KEYS = {"R03": "計画・第7回\tR03 2銘柄の負けを合わせて数える",
        "M08": "計画・第4回\tM08 前半で選ぶ：前半の安定度が一番高い形（向きなし・量：静かな日だけ・5〜8時は見送る・F02×0.5・F08×0.5）",
        "R02": "計画・第7回\tR02 S4案＋勝った翌日は0.5倍",
        "S4案": "計画・第6回\tA15 S1：直近2日が全敗なら翌日は2.0倍（実際に取った取引で判定）",
        "S1": "計画・第4回\tM08 S1 ETHはBTCの向き＋静かな日だけ",
        "S2": "計画・第4回\tM08 S2 ETHはBTCの向き＋3段階＋C29×0.25",
        "国内現物S1": "計画・第5回後半\tP05 国内現物：S1の買いだけ（往復0.15%）",
        "A01": "計画・第2回\tA01 A01（基準・確認）",
        "TA03": "計画・デイトレ・1分足\tTP08 1分足・最後の形・同じ足なら半分の量・全期間",
        "TD01": "計画・デイトレ第4回\tTD01 TD01・1日全敗で2倍",
        "TG05": "計画・デイトレ第4回\tTG05 TG05・利確ATR×1"}
LABEL = {"R03": "1位 R03（2銘柄の負けを合わせて数える）", "M08": "2位 M08（向きなし＋静かな日だけ＋F02・F08）",
         "R02": "3位 R02（S4案＋勝った翌日は0.5倍）", "S4案": "候補 S4案（直近2日が全敗なら翌日2倍）",
         "S1": "候補 S1（ETHもBTCの向き＋静かな日だけ）", "S2": "候補 S2（S1＋量を3段階＋C29×0.25）",
         "国内現物S1": "候補 国内現物S1（買いだけ・往復0.15%）", "A01": "候補 A01（値幅ブレイクの基本形）",
         "TA03": "TA03（1分足・同じ1分なら半分の量）", "TD01": "TD01（1日全敗で2倍）", "TG05": "TG05（利確ATR×1）"}
REF = {"R03": 2.27, "M08": 2.23, "R02": 2.23, "S4案": 2.18, "S1": 2.06, "S2": 1.93, "国内現物S1": 1.77, "A01": 1.74,
       "TA03": 1.30, "TD01": 1.34, "TG05": 1.43}


def clip(s):
    return s[(s.index >= MM.START) & (s.index <= MM.END)]


def pf_of(p):
    win, loss = p[p > 0], p[p < 0]
    return float(win.sum() / -loss.sum())


def pf_row(name, pnl, daily=None, ref=None):
    """pnl：取引ごとの損益（日付つきの Series、どの単位でもよい）。daily：安定度を確かめる毎日の損益。ref：ランキングの安定度。"""
    pnl = pnl[pnl != 0]
    p = pnl.to_numpy(float)
    win, loss = p[p > 0], p[p < 0]
    pf = pf_of(p)
    h1, h2 = pf_of(pnl[pnl.index < R1.SPLIT].to_numpy(float)), pf_of(pnl[pnl.index >= R1.SPLIT].to_numpy(float))
    st = R1.stats(daily)["安定度"] if daily is not None else np.nan
    ok = ref is None or abs(st - ref) < 0.015
    chk = "" if ref is None else ("（ランキングと一致）" if ok else f"（ランキングは{ref}。違う）")
    print(f"  {name:44s} PF {pf:4.2f}（前半{h1:4.2f}・後半{h2:4.2f}）｜勝率{len(win) / len(p) * 100:3.0f}%｜"
          f"平均の勝ち÷平均の負け {win.mean() / -loss.mean():4.2f}｜年{len(p) / YRS:4.0f}回｜安定度{st:5.2f}{chk}")
    return dict(pf=round(pf, 2), pf_h1=round(h1, 2), pf_h2=round(h2, 2), wr=round(len(win) / len(p) * 100, 1),
                payoff=round(float(win.mean() / -loss.mean()), 2), n=round(len(p) / YRS, 1), ok=bool(ok))


def swing_series(D):
    """翌朝まで持つ形の、取引ごとの損益と毎日の損益（資金に対する%、1R＝資金の0.5%）。"""
    parts = R7.s1_parts(D, COINS, D["BTC"])
    rules = R7.size_rules(parts, COINS)

    def r02_05(a, p):
        n, w, _ = R7.day_stats(R7.taken(p), a, p["idx"])
        return p["mq"] * np.where(R7.lost_last(n, w, 2), 2.0, np.where(R7.won_last(n, w, 1), 0.5, 1.0))

    def s1_family(fn):
        per, _ = R7.build(parts, fn)
        return pd.concat([clip(per[a]) for a in COINS]), R1.total(per)

    out = {}
    out["R03"] = s1_family(rules["R03"])
    pv, _ = R4.vbo_var(D, "oco", True)
    mq = {a: R4.mult(D[a], "静かな日だけ") for a in COINS}
    f02, f08 = R4.comp_oco(D, "F02"), R4.comp_oco(D, "F08")
    daily = R4.tot(pv, mq).add(0.5 * R4.tot(f02), fill_value=0).add(0.5 * R4.tot(f08), fill_value=0)
    tr = [clip(pv[a] * mq[a]) for a in COINS] + [clip(0.5 * f[a]) for f in (f02, f08) for a in COINS]
    out["M08"] = (pd.concat(tr), daily)
    out["R02"] = s1_family(r02_05)
    out["S4案"] = s1_family(rules["S4案"])
    out["S1"] = s1_family(rules["S1"])
    # S2：値幅ブレイク（ETHはBTCの向き）×3段階 ＋ C29×0.25（C29 は持ち続けた区間を1回の取引とする）
    pv2, _ = R4.vbo_var(D, "btc5", False)
    m3 = {a: R4.mult(D[a], "3段階") for a in COINS}
    daily = R4.tot(pv2, m3).add(0.25 * R4.tot(R4.comp_c29(D)), fill_value=0)
    tr = [clip(pv2[a] * m3[a]) for a in COINS]
    for a in COINS:
        x = D[a]
        lr = np.log(pd.Series(x["dC"])).diff()
        z = (lr.rolling(30).sum() / (lr.rolling(30).std() * np.sqrt(30))).to_numpy()
        _, T = R3.pos_daily(x, a, R3.ls(z > 1.0, z < -1.0, False))
        tr.append(clip(pd.Series(0.25 * 0.5 * T.R.to_numpy(), index=pd.DatetimeIndex(T.day))))
    out["S2"] = (pd.concat(tr), daily)
    with R5B.spec(cost=0.0015, swl=0.0, sws=0.0):
        per, _ = R5B.s1_long(D)
    out["国内現物S1"] = (pd.concat([clip(per[a] * mq[a]) for a in COINS]), R4.tot(per, mq))
    per0, _ = R2.combo(D)
    out["A01"] = (pd.concat([clip(per0[a]) for a in COINS]), R4.tot(per0))
    return out


def main(cache):
    D = R1.prep(cache)
    res = {}
    print("==== 翌朝まで持つ形（ランキングの上位3つと候補。取引ごと・コストとスワップ込み）")
    for k, (trades, daily) in swing_series(D).items():
        res[k] = pf_row(LABEL[k], trades, daily, REF[k])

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
        p, *_ = VE.yen(days, x, T, m, 1_000_000, 0.01, fxd)
        pf_row(f"ETHだけ R02・{lab}・計算どおりの量", pd.Series(m[d] * t.w.to_numpy() * t.cw.to_numpy() * t.R.to_numpy(), index=when), p)
        A, f = x["atr"][d], fxd[d]
        tgt = m[d] * t.cw.to_numpy() * t.w.to_numpy() * 5_000 * 0.01 / (A * f)
        lots = np.maximum(np.round(tgt / 0.01) * 0.01, 0.01)
        p5, *_ = VE.yen(days, x, T, m, 5_000, 0.01, fxd)
        pf_row(f"ETHだけ R02・{lab}・入金5,000円の実際のロット", pd.Series(lots * t.R.to_numpy() * A * f, index=when), p5)

    print("\n==== デイトレの最後の形（取引ごと・コスト込み。スワップの時刻の前に決済）")
    X = DT.load(cache)
    idx = X["BTC"]["idx"]
    ctx = dict(X=X, X5=D2.C5.load5(cache, idx), idx=idx, us=VX.summer(idx))
    d1 = int(np.searchsorted(idx, C1.FIRST1))
    raw1 = C1.raw_trades(ctx, C1.load_fine(cache, idx, ["1m_old", "1m"], 1440, d1), 1440, d1)
    fin = D5.finals(ctx)
    for k, tl in (("TA03", C1.final_form(ctx, raw1, 1440, confirm="half")), ("TD01", fin["TD01"]), ("TG05", fin["TG05"])):
        pnl = []
        for a in COINS:
            t = tl[a]
            dd = idx[t["d"]]
            keep = np.asarray((dd >= MM.START) & (dd <= MM.END))
            g = 0.5 * t["w"] * (t["s"] * (t["xp"] - t["e"]) - DT.COST * t["e"]) / X[a]["atr"][t["d"]]
            pnl.append(pd.Series(g[keep], index=dd[keep]))
        r = D4.to_res(ctx, tl)
        sw = sum(float(np.sum(r[a]["s"])) for a in COINS)
        res[k] = pf_row(LABEL[k], pd.concat(pnl), DT.total(r, 1.0, COINS, idx), REF[k])
        if abs(sw) > 1e-9:
            print(f"      （スワップが {sw:.3f}% あり、上の PF には入っていない）")

    bad = [k for k, v in res.items() if not v["ok"]]
    assert not bad, f"安定度がランキングと合わない：{bad}"
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({KEYS[k]: {kk: vv for kk, vv in v.items() if kk != "ok"} for k, v in res.items()}, f, ensure_ascii=False, indent=1)
    print(f"\n→ {os.path.relpath(OUT)}（{len(res)}行）")


if __name__ == "__main__":
    main(sys.argv[1])
