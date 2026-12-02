#!/usr/bin/env python3
"""ランキング上位3つ（R03・M08・R02）を複利で回した場合。

検証の物差しは単利（1R＝最初の資金の0.5%）。複利は、毎朝その時の資金で量を決め直す形（1R＝その朝の資金の0.5%か1%）。
どの形も1日で建玉が入れ替わる（毎朝決済して注文し直す）ので、毎日の損益（資金に対する%）を日ごとに掛け合わせる。
毎日の損益は pf_report.py と同じ組み立て（安定度がランキングの値と一致することを確かめてある）。
期間は 2018年1月〜2026年11月16日。税金・最小ロットの丸め・すべりは入れていない。
使い方: python3 project/tools/compound_report.py <キャッシュ（BTC_15m.csv・ETH_15m.csv と日足）>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import more_methods_lab as MM  # noqa: E402
import pf_report as PR  # noqa: E402
import round1_lab as R1  # noqa: E402

TOP = ("R03", "M08", "R02")


def run(daily, k, compound):
    r = daily.sort_index().fillna(0) * k / 100          # その日の損益（その朝の資金に対する割合）
    eq = (1 + r).cumprod() if compound else 1 + r.cumsum()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    peak = eq.cummax()
    ye = eq.groupby(eq.index.year).last()
    yr = ye / np.r_[1.0, ye.to_numpy()[:-1]] - 1
    # 落ち込み：複利は山からの下げ（その時の資金に対する%）、単利はランキングと同じく最初の資金に対する%
    dd = ((peak - eq) / peak).max() * 100 if compound else (peak - eq).max() * 100
    return dict(final=float(eq.iloc[-1]), cagr=(float(eq.iloc[-1]) ** (1 / yrs) - 1) * 100, dd=float(dd),
                worst=float(yr.min() * 100), neg=[int(y) for y, v in yr.items() if v < 0], yearly=(yr * 100).round(1), eq=eq)


def main(cache):
    D = R1.prep(cache)
    S = PR.swing_series(D)
    for k in TOP:
        st = R1.stats(S[k][1])["安定度"]
        assert abs(st - PR.REF[k]) < 0.015, (k, st)
    for risk, kk in (("0.5%", 1), ("1%", 2)):
        print(f"\n==== 1回の量：1R＝資金の{risk}（2018年1月〜2026年11月、{(MM.END - MM.START).days / 365.25:.1f}年）")
        for k in TOP:
            daily = S[k][1]
            s, c = run(daily, kk, False), run(daily, kk, True)
            print(f"  {PR.LABEL[k]:40s} 単利：{s['final']:5.2f}倍（年平均{(s['final'] - 1) / ((MM.END - MM.START).days / 365.25) * 100:+5.1f}%）・落ち込み{s['dd']:4.1f}% ｜ "
                  f"複利：{c['final']:5.2f}倍・年{c['cagr']:+5.1f}%・落ち込み{c['dd']:4.1f}%・一番悪い年{c['worst']:+5.1f}%・"
                  f"負けた年{','.join(map(str, c['neg'])) or 'なし'} ｜ 100万円→{c['final'] * 100:,.0f}万円（単利なら{s['final'] * 100:,.0f}万円）")
            print("      複利の年ごと：" + " ".join(f"{y}:{v:+.1f}%" for y, v in c["yearly"].items()))


if __name__ == "__main__":
    main(sys.argv[1])
