"""いくつかの道具で使う、小さな計算（安定度・t 値・月ごとの足し算）。"""
import numpy as np
import pandas as pd

NM = 95                                                                  # 2019年1月〜2026年11月
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def stab(v):
    s = np.std(v, ddof=1)
    return float(np.mean(v) / s * 12 ** .5) if s > 0 else 0.0


def tval(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5) if len(x) > 2 and x.std(ddof=1) > 0 else 0.0


def months(d, R, n=NM):
    """取引の日と R から、月ごとの損益（1R＝0.5%、%）"""
    d = pd.DatetimeIndex(d)
    m = np.asarray((d.year - 2019) * 12 + d.month - 1)
    b = (m >= 0) & (m < n)
    return np.bincount(m[b], 0.5 * np.asarray(R, float)[b], n)
