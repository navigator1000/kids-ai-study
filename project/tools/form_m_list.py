#!/usr/bin/env python3
"""形 D5 の「かんたん版」と「月1回版」の銘柄表を作る（第198・199部、2026-12-25）。月に1回、前の日の引けの後に回す。

必要なもの：research/form_d_start/model_<年>.npz（式。2026年のまま使い続けてよい）と、form_d_list.py get で取った2年ぶんの値段。
使い方
  python3 -I -W ignore project/tools/form_d_list.py get <値段の置き場>                                  （約1分。朝の始値は要らない）
  python3 -I -W ignore project/tools/form_m_list.py <値段の置き場> <式の npz> [<どの日の引けまで使うか YYYY-MM-DD>] [<書き出す csv>]
出てくる表：点数 L の直前20営業日の平均が高い20銘柄。上の5つが「月1回版」の5銘柄、20銘柄ぜんぶが「かんたん版」の登録銘柄。
「配当の月」は、直前の1年に配当の権利が落ちた月。その月の権利付き最終日の晩だけ、その銘柄を休む（第205部、research/ex_night.md）。
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
SIZE, DAYS, ONE = 20, 20, 253_125 / 5                                    # 表の銘柄の数、平均する営業日、1銘柄に使うお金（円）


def months(code, day):
    """直前の1年（370日）に、配当の権利が落ちた日"""
    d = np.load(os.path.join(ARG[0], code + ".npz"))["d"]
    n = int(np.datetime64(str(day)).astype("datetime64[D]").astype(int))
    q = sorted(int(v) for v, y in d if n - 370 < v <= n and y > 0) if len(d) else []
    return "・".join(f"{np.datetime64(v, 'D').astype(object).month}月" for v in q)


def main():
    t0, z = time.time(), np.load(ARG[1])
    sys.argv = ["x", "table", ARG[0], "none", "none"]
    import form_d_list as D
    import recount_learn as L
    C = L.C
    pos = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    day = [int(b) for b in C.business]
    if len(ARG) > 2:
        day = [b for b in day if str(C.date[b]) <= ARG[2]]
    s = np.full((DAYS, len(C.code)), np.nan)
    for r, i in enumerate(day[-DAYS:]):
        j = C.group(i)
        X = L.numbers(i, j)[0].astype(np.float32)
        s[r, j] = (pos(X @ z["w"]) + pos(D.trees(z, X))) / 2
    last = day[-1]
    j = C.group(last)
    v = np.where(np.isfinite(s[:, j]).sum(0) >= 10, np.nanmean(s[:, j], 0), np.nan)
    o = np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:SIZE]
    T = pd.DataFrame([dict(順位=r + 1, 月1回版="◎" if r < 5 else "", 銘柄=C.code[c], 会社=C.stock[C.code[c]][0][:34], 点数の平均=round(float(v[k]), 3), 終値=round(float(C.yen[last, c]), 1), 株数=int(min(ONE // C.yen[last, c], 99)), 配当の月=months(C.code[c], C.date[last])) for r, (k, c) in enumerate(zip(o, j[o]))])
    print(f"{C.date[last]} の引けまでの値段で作った表（範囲{len(j)}銘柄）。次の営業日から使う\n" + T.to_string(index=False))
    if len(ARG) > 3:
        T.to_csv(ARG[3], index=False)
    print(f"{time.time() - t0:.0f}秒")


if __name__ == "__main__":
    main()
