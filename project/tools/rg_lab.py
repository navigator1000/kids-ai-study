#!/usr/bin/env python3
"""BTC の向き別に見た、オススメの形の成績（第52部、2026-12-24）。計画書 research/regime.md。

使い方：python3 -I -W ignore project/tools/rg_lab.py <a144.npy> <コインベースの時間足（BTC.npy・ETH.npy）> check|run
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "regime")
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
A = np.load(sys.argv[1])[:, 12:]                                         # 144 × 107か月（2018年1月〜2026年11月、%、1R＝1%）
IX = pd.period_range("2018-01", "2026-11", freq="M")
STD = 0                                                                  # 0 番目が何かは check で確かめる


def coin(n):
    a = np.load(os.path.join(sys.argv[2], n + ".npy"))
    t = pd.to_datetime(a[:, 0], unit="s")
    s = pd.Series(a[:, 4], t)
    return s.groupby(s.index.to_period("M")).last()                      # その月の最後の値段（UTC）


def check():
    assert A.shape == (144, 107) and np.isfinite(A).all()
    b = coin("BTC")
    print("BTC の月末", b.index[0], b.index[-1], "　2017年末", r4(b["2017-12"], 0), "　2018年末", r4(b["2018-12"], 0), "　2021年末", r4(b["2021-12"], 0), "　2022年末", r4(b["2022-12"], 0), "　2025年末", r4(b["2025-12"], 0), "　2026年11月末", r4(b["2026-11"], 0), "　いま", r4(b.iloc[-1], 0))
    print("144通りの安定度（2019年から）：真ん中", r4(np.median([np.mean(v) / np.std(v, ddof=1) * 12 ** .5 for v in A[:, 12:]]), 2), "　2021年から", r4(np.median([np.mean(v) / np.std(v, ddof=1) * 12 ** .5 for v in A[:, 36:]]), 2))
    m = b.pct_change().reindex(IX)
    e = [(b[p] / b[p - 1] - 1) for p in IX]
    assert np.allclose(m, e)


def run():
    os.makedirs(OUT, exist_ok=True)
    b, e = coin("BTC"), coin("ETH")
    m, me = b.pct_change().reindex(IX).to_numpy() * 100, e.pct_change().reindex(IX).to_numpy() * 100
    R = []
    for y in range(2018, 2027):
        k = np.asarray(IX.year == y)
        s = A[:, k].sum(1)
        R.append(dict(年=y, BTC=r4(100 * ((1 + m[k] / 100).prod() - 1), 0), ETH=r4(100 * ((1 + me[k] / 100).prod() - 1), 0), 形の真ん中=r4(np.median(s), 1), 悪い方から1割=r4(np.quantile(s, .1), 1), 良い方から1割=r4(np.quantile(s, .9), 1), マイナスの割合=r4(100 * (s < 0).mean(), 0)))
    Y = pd.DataFrame(R)
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    R = []
    for y0, nm in ((0, "2018年から"), (36, "2021年から")):
        for lab, k in (("BTC が+10%以上", m >= 10), ("±10%の間", (m < 10) & (m > -10)), ("BTC が−10%以下", m <= -10)):
            k = k & (np.arange(107) >= y0)
            v = A[:, k]
            R.append(dict(期間=nm, 月の種類=lab, 月の数=int(k.sum()), 形の1か月の平均=r4(v.mean(), 2), プラスの月=r4(100 * (v > 0).mean(), 0), いちばん悪い月=r4(v.mean(0).min(), 1), BTCの平均=r4(m[k].mean(), 1)))
    M = pd.DataFrame(R)
    M.to_csv(os.path.join(OUT, "months.csv"), index=False)
    print(M.to_string(index=False))
    # 続いた12か月
    c = np.cumsum(np.c_[np.zeros(144), A], 1)
    p = b.reindex(pd.period_range("2016-12", "2026-11", freq="M")).to_numpy()
    q = b.reindex(pd.period_range("2017-12", "2026-11", freq="M")).to_numpy()
    w = 100 * (q[12:] / q[:-12] - 1)                                     # 窓 j：j〜j+11 か月目
    s = c[:, 12:] - c[:, :-12]
    R, med = [], {}
    for lab, k in (("BTC が−30%以下", w <= -30), ("−30〜0%", (w > -30) & (w < 0)), ("プラス", w >= 0)):
        v = s[:, k]
        med[lab] = float(np.median(v))
        R.append(dict(見方="同じ12か月", BTCの12か月=lab, 窓の数=int(k.sum()), 形の真ん中=r4(np.median(v), 1), 悪い方から1割=r4(np.quantile(v, .1), 1), 良い方から1割=r4(np.quantile(v, .9), 1), マイナスの割合=r4(100 * (v < 0).mean(), 0)))
    prev = np.array([100 * (q[j] / b.get(IX[j] - 13, np.nan) - 1) if (IX[j] - 13) in b.index else np.nan for j in range(len(w))])     # 窓の始まりの時点で、前の12か月の動き
    for lab, k in (("前の12か月で BTC が−30%以下", prev <= -30), ("前の12か月で−30〜0%", (prev > -30) & (prev < 0)), ("前の12か月でプラス", prev >= 0)):
        v = s[:, k]
        R.append(dict(見方="その後の12か月", BTCの12か月=lab, 窓の数=int(k.sum()), 形の真ん中=r4(np.median(v), 1), 悪い方から1割=r4(np.quantile(v, .1), 1), 良い方から1割=r4(np.quantile(v, .9), 1), マイナスの割合=r4(100 * (v < 0).mean(), 0)))
    W = pd.DataFrame(R)
    W.to_csv(os.path.join(OUT, "windows.csv"), index=False)
    print(W.to_string(index=False))
    now = b.iloc[-1] / b[b.index[-1] - 12] - 1
    print("いま（", b.index[-1], "の途中）の BTC：12か月前の月末から", r4(100 * now, 1), "%　2026年11月末は", r4(100 * (b["2026-11"] / b["2025-11"] - 1), 1), "%")
    x = med["BTC が−30%以下"]
    print("見方1：", "下げ相場でも平均では負けない" if x > 0 else "ほぼ止まる" if x >= -5 else "下げ相場では負ける", r4(x, 2))
    # 見方2：いつでも参考に出す（勧めるかどうかは、見方1が「負ける」の時だけ）
    up = np.array([b.get(IX[j] - 1) >= b.get(IX[j] - 13, np.nan) if (IX[j] - 13) in b.index else True for j in range(107)])
    h = A * np.where(up, 1.0, .5)
    st = lambda V: np.mean(V, 1) / np.std(V, 1, ddof=1) * 12 ** .5       # noqa: E731
    for nm, k in (("2019年から", 12), ("2021年から", 36)):
        a, z = st(A[:, k:]), st(h[:, k:])
        print("BTC が12か月前より下の月は量を半分：", nm, "安定度の真ん中", r4(np.median(a)), "→", r4(np.median(z)), "　良くなった割合", r4(100 * (z > a).mean(), 0), "%　1年の利益", r4(12 * A[:, k:].mean(), 1), "→", r4(12 * h[:, k:].mean(), 1), "%　半分にした月", int((~up[k:]).sum()), "/", len(up[k:]))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[3]]()
