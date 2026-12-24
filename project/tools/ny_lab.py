#!/usr/bin/env python3
"""これから1年の見通し：オススメの形（RB2-BE-1）と、S&P500 の押し目買いを0.1ロット足した形（2026-12-24）。記録は research/next_year.md。

144通り（始まりの時刻12組 × 選び直しの月12通り）の月の成績から、1つの通りを選び、続いた3か月のかたまりを4つつないで1年を作る。これを4万回くり返す。
  python3 -I -W ignore project/tools/ny_lab.py <日足> <指数> <a144.npy>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT, A144 = os.path.join(HERE, "..", "research", "next_year"), sys.argv[3]
sys.argv[3] = "x+v"
import ix_lab as I  # noqa: E402

A, N = np.load(A144), 40_000
assert A.shape == (144, 119)
d = I.load("GSPC")
one = float(I.full_hourly("GSPC").c.iloc[-1]) * I.YEN / 975_000
tr = I.trades(d, "B")
tr = tr[d.index[tr[:, 0]].year >= 2017]
V = 100 * I.monthly(d.close.to_numpy(), d.index.to_numpy(), tr, np.full(len(tr), 0.1 * one), swap=0.079, y0=2017, nm=119)
ten = pd.read_csv(os.path.join(HERE, "..", "research", "dip_combo", "ten.csv")).set_index("足す量")      # 第14部の表と同じになるか
st = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(12)      # noqa: E731
for k, v in (("なし", 0 * V), ("いつも0.1ロット", V)):
    assert abs(np.median([st((a + v)[48:]) for a in A]) - ten.loc[k, "二〇二一年から"]) < 0.006, k


def year(v, a, b, rng, k=1.0):
    """[N × 12] の月の成績。a〜b の月から、続いた3か月を4つ"""
    X, i, s = k * (A + v), rng.integers(0, 144, N), rng.integers(a, b - 2, (N, 4))
    return np.concatenate([np.stack([X[i, s[:, j] + q] for q in range(3)], 1) for j in range(4)], 1)


def main():
    os.makedirs(OUT, exist_ok=True)
    R, rng = [], np.random.default_rng(22)
    for era, a in (("2021年から", 48), ("2019年から", 24), ("2017年から", 0)):
        for nm, v in (("オススメの形だけ", 0 * V), ("＋S&P500 の押し目買い 0.1ロット", V)):
            y = year(v, a, 119, rng)
            s, c = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
            dd = (np.maximum.accumulate(c, 1) - c).max(1)
            q = np.quantile(s, [.05, .25, .5, .75, .95])
            w = np.array([[(x + v)[i:i + 12].sum() for i in range(a, 108)] for x in A])      # 本当にあった、続いた12か月
            R.append(dict(もとにした期間=era, 形=nm, マイナスで終わる見込み=round(100 * (s < 0).mean()), 五パーセントより負ける見込み=round(100 * (s < -5).mean()), 悪い方から5パーセント=round(q[0], 1), 悪い方から25パーセント=round(q[1], 1), 真ん中=round(q[2], 1),
                          良い方から25パーセント=round(q[3], 1), 良い方から5パーセント=round(q[4], 1), 途中の落ち込みの真ん中=round(np.median(dd), 1), 途中の落ち込みが10パーセントを超える見込み=round(100 * (dd > 10).mean()),
                          真ん中の円=round(9750 * q[2], -3), 悪い方から5パーセントの円=round(9750 * q[0], -3), 本当にあった12か月のうちマイナス=round(100 * (w < 0).mean()), 本当にあった12か月の最悪=round(w.min(), 1)))
    T = pd.DataFrame(R)
    T.to_csv(os.path.join(OUT, "outlook.csv"), index=False)
    print(T.T.to_string())
    z = year(0 * V, 48, 119, np.random.default_rng(1)).sum(1)              # 確かめ：平均が元の平均の12倍と合うか
    m = np.array([[x[i:i + 3].mean() for i in range(48, 117)] for x in A]).mean() * 12
    print(f"確かめ：作った1年の平均 {z.mean():.2f}%、元の月の平均から {m:.2f}%")
    assert abs(z.mean() - m) < 0.2


if __name__ == "__main__":
    main()
