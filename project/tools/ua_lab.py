#!/usr/bin/env python3
"""株数の端数を配り直す（第275部、2026-12-27）。計画書 research/odd_money.md

使い方：python3 -I -W ignore project/tools/ua_lab.py <jpx/all.npz>
全部の取引の一覧（research/audit_n5/trades_*.csv、第256部）の株数を、切り捨てと「余りで1株ずつ足す」の2通りで付け直す。"""
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "odd_money")
os.makedirs(OUT, exist_ok=True)
POT, SPARE = {"夜の株": 253_125., "昼の株": 210_938.}, 70_312.
LIM_T = np.array([100, 200, 500, 700, 1e3, 1500, 2e3, 3e3, 5e3, 7e3, 1e4, 15e3, 2e4, 1e15])
LIM_W = np.array([30, 50, 80, 100, 150, 300, 400, 500, 700, 1e3, 1500, 3e3, 4e3, 5e3])


def fill(put, y):
    """1銘柄ずつ切り捨てた株数 q に、余ったお金の範囲で、端数の大きい銘柄から1株ずつ足す（form_sheet.py でも同じものを使う）"""
    q = np.array([int(min(put / len(y) // p, 99)) if p > 0 else 0 for p in y])
    left = put - float((q * y).sum())
    for j in np.argsort([-(put / len(y) / p % 1) if p > 0 else 0 for p in y], kind="stable"):
        if 0 < y[j] <= left and q[j] < 99:
            q[j] += 1
            left -= y[j]
    return q


def main():
    T = pd.concat([pd.read_csv(f, dtype={"銘柄": str}) for f in sorted(glob.glob(os.path.join(HERE, "../research/audit_n5/trades_*.csv")))])
    T = T[T["種類"].isin(list(POT))].copy()
    T["銘柄"] = T["銘柄"].str.replace(".0", "", regex=False)
    z = np.load(sys.argv[1], allow_pickle=True)
    day, code, C, V = pd.to_datetime(z["days"], unit="D") if np.issubdtype(z["days"].dtype, np.integer) else pd.to_datetime(z["days"]), [str(c) for c in z["code"]], z["C"], z["V"]
    if C.shape[0] != len(day):
        C, V = C.T, V.T
    live = np.flatnonzero((V > 0).sum(1) >= 300)                        # 祝日の行を外す
    day, C = day[live], C[live]
    row, col = {d: i for i, d in enumerate(day.strftime("%Y-%m-%d"))}, {c: i for i, c in enumerate(code)}
    i, j = T["買った日"].map(row).to_numpy(), T["銘柄"].map(col).to_numpy()
    ok = np.isfinite(i.astype(float)) & np.isfinite(j.astype(float))
    print("一覧の取引", len(T), "　値段の表に見つかったもの", int(ok.sum()))
    T, i, j = T[ok].copy(), i[ok].astype(int), j[ok].astype(int)
    now = np.where(T["種類"] == "夜の株", T["買値"], T["売値"]).astype(float)      # 買った日の終値（分割で直していない本当の値段）
    T["前"] = np.round(now * C[i - 1, j] / C[i, j], 1)
    T = T[np.isfinite(T["前"])]
    rows, months = [], {}
    for k in (1., .25):
        U = T.copy()
        U["切り捨て"] = [int(min(k * POT[t] / 5 // y, 99)) for t, y in zip(U["種類"], U["前"])]
        U["足す"] = 0
        for (t, _), g in U.groupby(["種類", "買った日"]):
            U.loc[g.index, "足す"] = 0
        U = U.reset_index(drop=True)
        for (t, _), g in U.groupby(["種類", "買った日"]):
            U.loc[g.index, "足す"] = fill(k * POT[t] * len(g) / 5, g["前"].to_numpy())
        one = U["円"] / U["量"]                                          # 1株あたりの円（配当と費用を入れた後）
        if k == 1:
            same = 100 * (U["切り捨て"] == U["量"]).mean()
        for way in ("切り捨て", "足す"):
            yen = one * U[way]
            m = yen.groupby(U["売った日"].str[:7]).sum()["2019-01":"2026-11"]
            months[(k, way)] = m
            N = U[U["種類"] == "夜の株"]
            lock = (N[way] * (N["前"] + LIM_W[np.searchsorted(LIM_T, N["前"], side="right")])).groupby(N["買った日"]).sum()
            used = {t: 100 * (U[way] * U["前"])[U["種類"] == t].groupby(U["買った日"][U["種類"] == t]).sum().mean() / (k * POT[t]) for t in POT}
            rows.append(dict(量=k, 決め方=way, 一年の円=m.mean() * 12, 手堅さ=m.mean() / m.std(ddof=1) * 12 ** .5, 夜の株で使ったお金=used["夜の株"], 昼の株で使ったお金=used["昼の株"], 余力に収まらない日=100 * (lock > k * (POT["夜の株"] + SPARE)).mean(),
                             押さえられるお金の最大=lock.max()))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    print(R.round(2).to_string(index=False))
    q = R.set_index(["量", "決め方"])
    a, b, c, d = q.loc[(1., "切り捨て")], q.loc[(1., "足す")], q.loc[(.25, "切り捨て")], q.loc[(.25, "足す")]
    L = [("1. 切り捨てで一覧の株数を99%以上再現", same >= 99, f"{same:.2f}%"), ("2. 全量で1年に＋2,500円以上", b.一年の円 - a.一年の円 >= 2500, f"{a.一年の円:,.0f} → {b.一年の円:,.0f}円（{b.一年の円 - a.一年の円:+,.0f}円）"),
         ("3. 4分の1で5%以上", d.一年の円 >= 1.05 * c.一年の円, f"{c.一年の円:,.0f} → {d.一年の円:,.0f}円（{100 * (d.一年の円 / c.一年の円 - 1):+.1f}%）"),
         ("4. 手堅さが0.03を超えて下がらない", b.手堅さ >= a.手堅さ - .03 and d.手堅さ >= c.手堅さ - .03, f"全量 {a.手堅さ:.2f} → {b.手堅さ:.2f}、4分の1 {c.手堅さ:.2f} → {d.手堅さ:.2f}"),
         ("5. 余力に収まらない日が1ポイントを超えて増えない", b.余力に収まらない日 <= a.余力に収まらない日 + 1 and d.余力に収まらない日 <= c.余力に収まらない日 + 1, f"全量 {a.余力に収まらない日:.1f}% → {b.余力に収まらない日:.1f}%、4分の1 {c.余力に収まらない日:.1f}% → {d.余力に収まらない日:.1f}%")]
    pd.DataFrame([dict(線=x, 判定="○" if y else "×", 数字=w) for x, y, w in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x, y, w in L:
        print("○" if y else "×", x, "：", w)


if __name__ == "__main__":
    main()
