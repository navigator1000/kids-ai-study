#!/usr/bin/env python3
"""選ぶ力の健康診断（第231部、2026-12-26）。月に1回、「いまの強さが1年続いて、市場の追い風が無かったら、いくら残るか」を形ごとに出す。計画書 research/shelf_life.md。

使い方（月末か月初めの、引けの後に。1日ぶんの計算に2秒ほど）
  python3 -I -W ignore project/tools/form_d_list.py get <新しい値段の置き場>                                （約1分。その日に一覧を作ったなら、同じ置き場でよい）
  python3 -I -W ignore project/tools/form_check.py <値段の置き場> <夜の式> <昼の式> [<日ごとの記録 csv>]
日ごとの記録（ふだんは research/shelf_life/daily.csv）に、まだ無い日を書き足してから、直前12か月の平均で判定する。
決まり：× が出た形は止める。△ と ○ はそのまま続ける（△ の間は量を増やさない）。確かめた数字は research/shelf_life.md と research/check_rule.md
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1:]
sys.path.insert(0, HERE)
HOME, TOP = os.path.join(HERE, "..", "research", "shelf_life"), 50
BOOK = ARG[3] if len(ARG) > 3 else os.path.join(HOME, "daily.csv")
sys.argv = ["x", ARG[0], ARG[1], ARG[2], "2099-01-01"]
import form_e_list as F                                                  # noqa: E402
sys.argv = ["x", ARG[0], ARG[2], "2099-01-01"]
import form_j_list as J                                                  # noqa: E402
C, pos = F.C, F.pos


def night(rows, z):
    """売る日ごとの、夜の選ぶ力（%）。rows は、一覧を作る日（前の日の夕方）の行"""
    use = sorted({q for i in rows for q in F_DAYS[max(0, WHERE[i] - 2):WHERE[i] + 1]})
    s, at, o = F.scores(use, z), {q: k for k, q in enumerate(use)}, {}
    for i in rows:
        buy, P = C.later[i], F.circle(i + 1)
        sell, v = C.later[buy], s[[at[q] for q in F_DAYS[max(0, WHERE[i] - 2):WHERE[i] + 1]]][:, P]
        k = np.isfinite(v).sum(0)
        v = np.where(k > 0, np.nansum(v, 0) / np.maximum(k, 1), -9)
        ok, g = np.isfinite(C.night[buy, P]), np.nan_to_num(C.night[sell, P])
        t = np.argsort(-v, kind="stable")[:TOP]
        o[str(C.date[sell])] = 100 * (g[t][ok[t]].mean() - g[ok].mean())
    return o


def day(rows, z):
    """売り買いした日ごとの、昼の選ぶ力（寄り→引け、%）。rows は、前の営業日の行"""
    o = {}
    for i in rows:
        j, kind = J.L.circle(i)
        X, k, s = J.L.numbers(i, j)[0].astype(np.float32), np.flatnonzero(kind == 0), C.later[i]
        t = k[np.argsort(-(pos((X @ z["w"])[k]) + pos(J.trees(z, X)[k])), kind="stable")[:TOP]]
        g = J.C.noon[s, j]
        o[str(C.date[s])] = 100 * (np.nanmean(g[t]) - np.nanmean(g[k]))
    return o


F_DAYS = [int(b) for b in C.business]
WHERE = {b: k for k, b in enumerate(F_DAYS)}


def main():
    B = pd.read_csv(BOOK)
    end = B.日.max()
    a = [i for i in F_DAYS if i in C.later and C.later[i] in C.later and str(C.date[C.later[C.later[i]]]) > end]
    b = [i for i in F_DAYS if i in C.later and str(C.date[C.later[i]]) > end]
    if a or b:
        n, d = night(a, np.load(ARG[1])) if a else {}, day(b, np.load(ARG[2])) if b else {}
        new = pd.DataFrame([dict(日=x, 夜=n.get(x, np.nan), 昼=d.get(x, np.nan)) for x in sorted({*n, *d})])
        B = pd.concat([B, new.round(5)], ignore_index=True)
        B.to_csv(BOOK, index=False)
        print(f"書き足した日：{new.日.iloc[0]}〜{new.日.iloc[-1]}（{len(new)}日）")
    g = B[["夜", "昼"]].groupby(B.日.str[:7])
    m = g.mean()[g.size() >= 15]
    q, near = json.load(open(os.path.join(HOME, "forms.json"))), m.tail(12).mean()
    base = q["直近の強さ"]
    print(f"\n選ぶ力の健康診断（{B.日.iloc[-1]} まで。月は {m.index[-12]}〜{m.index[-1]} の12か月）")
    for k in "夜昼":
        print(f"  {k}の株　直前3か月 {m[k].tail(3).mean():.3f}%　直前12か月 {near[k]:.3f}%　（くらべる強さ：2025〜26年 {base[k]:.3f}%、2014〜18年 {m[k]['2014-01':'2018-12'].mean():.3f}%）")
    print("\nこの12か月の強さが1年続いて、市場の追い風が無かった時（元手97.5万円）")
    for nm, f in q["形"].items():
        w = np.array(f["分位"]) + f["夜"] * near.夜 / base["夜"] + f["昼"] * near.昼 / base["昼"] + f["昼の範囲"]
        mid, low = w[len(w) // 2], 100 * np.interp(0, w, np.linspace(0, 1, len(w)))
        mark = "○ そのまま" if mid >= 1e5 and low <= 10 else "△ 続ける（増やさない）" if mid >= 5e4 and low <= 20 else "× 止める"
        print(f"  {mark}　{nm}　{mid / 1e4:.1f}万円、マイナスの年 {low:.0f}%")
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    main()
