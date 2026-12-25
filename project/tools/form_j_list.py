#!/usr/bin/env python3
"""形 J・J5 の「次の営業日の朝に買って、その日の引けで売る銘柄」（昼の株、点数 H）を、何もない所から作る（第181部、2026-12-25）。

必要なもの：research/form_j_start/model_day_<年>.npz（式）。値段は form_d_list.py get で取ったものを使う（引けの後、15時50分ごろより後に取り直す）。36の数字は recount_day.py（数え直しの道具）で作る。
夜の株の一覧は form_d_list.py today のほう（朝9時20分より後）。
使い方
  python3 -I -W ignore project/tools/form_j_list.py <値段の置き場> <式の npz> <次の営業日 2026-12-28> [<何日前から>] [<書き出す csv>]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1:]
sys.path.insert(0, HERE)
sys.argv = ["x", "list"]
from form_d_list import fresh, trees                                            # noqa: E402
sys.argv = ["x", "table", ARG[0], "none", "none"]
import recount_day as L                                                  # noqa: E402
C, FORM = L.C, {"J5": (5, 210_938), "J": (10, 210_938)}                  # 銘柄の数、昼の株に使うお金（円）


def last_same(i, day):
    """最後の営業日 i の行に、次の営業日と同じ曜日の、直前12回の昼の平均を入れる"""
    w = pd.Timestamp(day).weekday()
    r = [q for q in range(i, max(i - 90, 0), -1) if L.week[q] == w][:12]
    x = C.noon[r]
    c = np.isfinite(x).sum(0)
    L.SAME[i] = np.where(c >= 8, np.nansum(x, 0) / np.maximum(c, 1), np.nan)


def main():
    z, back, out = np.load(ARG[1]), int(ARG[3]) if len(ARG) > 3 else 0, []
    end = int(C.business[-1])
    fresh(C, ARG[2])
    last_same(end, ARG[2])
    pos = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    for i in [int(b) for b in C.business[-1 - back:]]:
        j, kind = L.circle(i)
        X = L.numbers(i, j)[0].astype(np.float32)
        k = np.flatnonzero(kind == 0)                                    # 順位に直すのは1〜2000位の全部、選ぶのは501〜2000位
        o = k[np.argsort(-(pos((X @ z["w"])[k]) + pos(trees(z, X)[k])), kind="stable")[:10]]
        s = C.later.get(i)
        for f, (n, put) in FORM.items():
            for r, c in enumerate(j[o[:n]]):
                q, g = int(min(put / n // C.yen[i, c], 99)), C.noon[s, c] if s is not None else np.nan
                pay = C.yen[i, c] * L.OP[s, c] / L.CL[i, c] if s is not None else np.nan
                out.append(dict(形=f, 選んだ日=str(C.date[i]), 売り買いする日=str(C.date[s]) if s is not None else ARG[2], 順位=r + 1, 銘柄=C.code[c], 会社=C.stock[C.code[c]][0][:30], 株数=q, 前の日の終値=round(float(C.yen[i, c]), 1), 昼の成績=round(100 * float(g), 3) if np.isfinite(g) else np.nan, 円=round(float(g * pay * q)) if np.isfinite(g * pay) else np.nan, 範囲の銘柄=len(k)))
    T = pd.DataFrame(out)
    last = T[T.選んだ日 == str(C.date[end])]
    for f, g in last.groupby("形", sort=False):
        print(f"\n形 {f} の昼の株　{g.売り買いする日.iloc[0]} の寄りで買い、同じ日の引けで売る（{g.選んだ日.iloc[0]} の引けまでで選んだ。範囲{g.範囲の銘柄.iloc[0]}銘柄、使うお金 約{(g.株数 * g.前の日の終値).sum():,.0f}円）\n" + g[["順位", "銘柄", "会社", "株数", "前の日の終値"]].to_string(index=False))
    if back:
        print("\n前の日まで（円）\n" + T[T.円.notna()].groupby(["売り買いする日", "形"]).円.sum().unstack().to_string())
    if len(ARG) > 4:
        T.to_csv(ARG[4], index=False)
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    main()
