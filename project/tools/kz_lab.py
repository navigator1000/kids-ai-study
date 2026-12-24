#!/usr/bin/env python3
"""夜だけの日本株は、約定の値段が数分ずれても残るか（第124部、2026-12-25）。計画書 research/price_gap.md。

使い方
  python3 -I -W ignore project/tools/kz_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> <1時間足の npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kr_lab as R                                                       # noqa: E402
W, K, stab, r4, month, HOLD = R.W, R.K, R.stab, R.r4, R.month, R.HOLD
OUT = os.path.join(HERE, "..", "research", "price_gap")


def prices(d1h):
    """公式の寄り・引けと、9時5分ごろ・15時24分ごろの値段。1時間足のある銘柄だけ"""
    z = np.load(ARG[0])
    none = ~(K.V > 0)
    O, C, D = (z[k].astype(float) for k in "OCD")
    O[~(O > 0) | none | np.load(ARG[2])["err"]], C[~(C > 0) | none] = np.nan, np.nan
    O5, C5 = np.full(C.shape, np.nan), np.full(C.shape, np.nan)
    at, col = {int(d): i for i, d in enumerate(z["days"])}, {str(c): j for j, c in enumerate(K.CODE)}
    for f in os.listdir(d1h):
        h, j = np.load(os.path.join(d1h, f)), col[f[:4]]
        ok = (h["o"] > 0) & (h["t"] % 86400 < 15.45 * 3600)
        dy = h["t"] // 86400
        for d in np.unique(dy[ok]):
            i, k = at.get(int(d)), np.flatnonzero(ok & (dy == d))
            if i is None:
                continue
            if h["t"][k[0]] % 86400 < 10 * 3600:                         # 9時台に値段が付いた日だけ
                O5[i, j] = h["o"][k[0]]
            if h["t"][k[-1]] % 86400 >= 15 * 3600:                       # 15時台に値段が付いた日だけ
                C5[i, j] = h["c"][k[-1]]
    # 公式の値段との食い違いが15%を超える日は、1時間足の誤りとみなして外す
    O5[np.abs(O5 / O - 1) > .15], C5[np.abs(C5 / C - 1) > .15] = np.nan, np.nan
    return O, C, D, O5, C5


def compare(P, group):
    """group(k)：選ぶ範囲。4つの組み合わせの1晩の平均と安定度（2025年1月〜2026年11月）"""
    O, C, D, O5, C5 = P
    use = (W.M >= 192) & (W.M < 215)
    have = np.isfinite(W.N)
    have[1:] &= np.isfinite(O5[1:]) & np.isfinite(C5[:-1]) & np.isfinite(C[:-1])
    have[0] = False
    o = []
    for nb, B in (("公式の引け", C), ("15時24分ごろ", C5)):
        for ns, Q in (("公式の寄り", O), ("9時5分ごろ", O5)):
            N = np.full(C.shape, np.nan)
            N[1:] = (Q[1:] + D[1:]) / B[:-1] - 1
            N[~have] = np.nan                                            # 4つとも値段がそろう晩だけで比べる
            a = []
            for off in range(HOLD):
                r = np.zeros(len(W.DAY))
                for k in K.starts(off):
                    if W.DAY[k] >= np.datetime64("2024-11-20"):
                        j = R.pick(k, group(k), 10, R.PUT / 10)
                        d = np.arange(k + 1, min(k + HOLD, len(W.DAY) - 1) + 1)
                        r[d] = np.nan_to_num(N[np.ix_(d, j)]).mean(1)
                a.append(r)
            o.append(dict(買い=nb, 売り=ns, 一晩の平均=100 * np.mean([v[use].mean() for v in a]), 安定度=np.median([stab(month(v)[192:215]) for v in a])))
    T = pd.DataFrame(o)
    T["残る割合"] = T.一晩の平均 / T.一晩の平均[0]
    return T


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    T = compare(prices(ARG[3]), R.group)
    T.round(4).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print(T.round(3).to_string(index=False))
    q = T.残る割合.iloc[-1]
    print("○" if q >= .5 else "×", "両方ずれても半分以上残る：", r4(100 * q, 0) + "%")


if __name__ == "__main__":
    dict(run=run)[CMD]()
