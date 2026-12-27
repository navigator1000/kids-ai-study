#!/usr/bin/env python3
"""第255部：検証で使った Yahoo の始値・終値を、証券会社のページの写し（research/second_source/seen.csv）と照らす。
使い方： python3 -I -W ignore project/tools/th_lab.py <all.npz（検証の本体が使った表）> <一覧の道具の値段の置き場>
分割があった銘柄は、Yahoo の数字（分割の後の値段に直してある）を、その日の値段に戻してから比べる。"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "second_source")
ALL, PX = sys.argv[1:3]
day = lambda s: int(np.datetime64(s, "D").astype(int))
z = np.load(ALL, allow_pickle=True)
days, code = z["days"], {str(c): i for i, c in enumerate(z["code"])}
O, C = z["O"], z["C"]
rows, out = list(csv.DictReader(open(os.path.join(OUT, "seen.csv")))), []
for r in rows:
    d, c, num = day(r["日"]), r["銘柄"], lambda k: float(r[k]) if r[k] else np.nan
    p = np.load(os.path.join(PX, c + ".npz"), allow_pickle=True)
    back = float(np.prod([b for a, b in p["p"] if a > d])) if len(p["p"]) else 1.
    i = int(np.searchsorted(p["t"], d))
    assert p["t"][i] == d, (c, r["日"])
    y = p["v"][:4, i] * back
    q = p["v"][3, :i][np.isfinite(p["v"][3, :i])][-1] * back
    late = r["時刻"] >= "15:30"
    j = int(np.searchsorted(days, d))
    a = [np.nan] * 3
    if c in code and j < len(days) and days[j] == d:
        k = C[:j, code[c]]
        a = [O[j, code[c]] * back, C[j, code[c]] * back, k[np.isfinite(k)][-1] * back]
    out.append([r["順"], c, r["日"], r["時刻"], back, num("始値"), y[0], a[0], num("現在値") if late else np.nan, y[3], a[1], num("前日終値"), q, a[2], num("高値") if late else np.nan, y[1], num("安値") if late else np.nan, y[2]])
A = np.array([x[5:] for x in out], np.float64)
same = lambda u, v: (np.isfinite(u) & np.isfinite(v), np.abs(u - v) < .06)
print("分割を戻した写し：", [(x[1], x[2], round(x[4], 3)) for x in out if x[4] != 1])
for name, u, v in (("始値 × 一覧の道具", 0, 1), ("始値 × 検証の本体", 0, 2), ("終値 × 一覧の道具", 3, 4), ("終値 × 検証の本体", 3, 5), ("前日終値 × 一覧の道具", 6, 7), ("前日終値 × 検証の本体", 6, 8), ("高値 × 一覧の道具", 9, 10), ("安値 × 一覧の道具", 11, 12)):
    ok, eq = same(A[:, u], A[:, v])
    bad = [(out[i][1], out[i][2], out[i][3], A[i, u], round(float(A[i, v]), 2)) for i in np.nonzero(ok & ~eq)[0]]
    print(f"{name}：{(ok & eq).sum()}/{ok.sum()} が同じ（{(ok & eq).sum() / ok.sum():.1%}）", bad)
ok = np.isfinite(A[:, [0, 1, 6, 7]]).all(1)
n1, n2 = A[ok, 0] / A[ok, 6] - 1, A[ok, 1] / A[ok, 7] - 1
print(f"夜の動き（前日終値→始値）{ok.sum()}件：写し {n1.mean():+.4%}、Yahoo {n2.mean():+.4%}、差の平均 {(n2 - n1).mean():+.4%}、いちばん大きい差 {np.abs(n2 - n1).max():.4%}")
ok = np.isfinite(A[:, [0, 1, 3, 4]]).all(1)
n1, n2 = A[ok, 3] / A[ok, 0] - 1, A[ok, 4] / A[ok, 1] - 1
print(f"昼の動き（始値→終値）{ok.sum()}件：写し {n1.mean():+.4%}、Yahoo {n2.mean():+.4%}、差の平均 {(n2 - n1).mean():+.4%}、いちばん大きい差 {np.abs(n2 - n1).max():.4%}")
print("写しのある銘柄：", len({x[1] for x in out}))
with open(os.path.join(OUT, "compare.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("順,銘柄,日,時刻,分割の倍率,始値_写し,始値_道具,始値_本体,終値_写し,終値_道具,終値_本体,前日終値_写し,前日終値_道具,前日終値_本体,高値_写し,高値_道具,安値_写し,安値_道具".split(","))
    for x in out:
        w.writerow([*x[:4], round(x[4], 4), *["" if not np.isfinite(v) else round(float(v), 2) for v in x[5:]]])

# 後から足した確かめ（判定は変えない）：時系列の表（ページの日付は1日早く写っている）と、年初来の高値・安値
load = lambda c: (lambda p: (p["t"], p["v"], p["p"]))(np.load(os.path.join(PX, c + ".npz"), allow_pickle=True))
n = m = 0
for r in csv.DictReader(open(os.path.join(OUT, "series.csv"))):
    t, v, s = load(r["銘柄"])
    i = int(np.searchsorted(t, day(r["本当の日"])))
    got = [float(r[k]) for k in ("始値", "高値", "安値", "終値", "出来高")]
    n, m = n + 1, m + bool(np.allclose(got, v[:, i], atol=.06))
print(f"時系列の表 {n}行のうち、始値・高値・安値・終値・出来高の5つとも同じ：{m}行")
n, m, bad = 0, 0, []
for r in csv.DictReader(open(os.path.join(OUT, "extremes.csv"))):
    t, v, s = load(r["銘柄"])
    k = (t >= day("2026-01-01")) & (t <= day(r["写しの日"]))
    for name, row, f in (("高値", 1, np.nanmax), ("安値", 2, np.nanmin)):
        if not r["年初来" + name]:
            continue
        want, i = float(r["年初来" + name]), int(np.searchsorted(t, day(r[name + "の日"])))
        ok = abs(v[row, i] - want) < .06 and abs(f(v[row, k]) - want) < .06
        n, m = n + 1, m + ok
        if not ok:
            bad.append((r["銘柄"], name, want, float(v[row, i]), float(f(v[row, k]))))
print(f"年初来の高値・安値と、その日付：{m}/{n} が同じ", bad)
