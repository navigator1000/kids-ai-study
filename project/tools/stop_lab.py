#!/usr/bin/env python3
"""いつやめるか（第48部、2026-12-24）。計画書 research/when_to_stop.md。

使い方：python3 -I -W ignore project/tools/stop_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> <2010〜2016年の1分足> <暗号の15分足> check|run
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BW, CMD = sys.argv[8], sys.argv[9]
sys.argv = sys.argv[:8] + ["x"]
import mx_lab as X                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "when_to_stop")
CAP, N, NM, r4 = X.CAP, 40_000, 36, X.r4
A = X.Y.A                                                                # オススメの形：144通り × 119か月（%、1R＝1%）
FEE = 1.6


def _rows(rate0):
    """オススメの形の取引の一覧。rate0 ならスワップを0にする（部品の中の控えが混ざらないよう、別のプロセスで動かす）"""
    sys.argv = ["x", BW]
    import od_lab as O
    O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
    if rate0:
        O.VS.CUR["rate"] = {k: 0.0 for k in O.VS.CUR["rate"]}
    O.SW.PRECISE["on"] = True
    c = dict(O.V.COST)
    S = {h: O.TL.Session(BW, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), c) for h in (0, 12)}
    T = O.form_rows(S, BW, (0, 12), c, ("遅れなし", 0, 0, "-"))
    T["d"] = pd.to_datetime(T.d)
    return T[T.trade & (T.d >= "2021-01-01")][["d", "h", "coin", "R", "R2", "w"]]


def cost_rb():
    """オススメの形が1か月に払っている費用（資金に対する%、1R＝1%、2021年から）：売買の費用とスワップ"""
    with get_context("fork").Pool(2) as p:
        T, Z = p.map(_rows, [False, True])
    n = 71                                                               # 2021年1月〜2026年11月
    j = T.merge(Z, on=["d", "h", "coin"], suffixes=("", "0"))
    sw = j.R0 - j.R
    assert len(j) > 0.95 * len(T) and sw.min() > -1e-9                   # スワップを0にして、成績が下がる取引はない
    a, b = ((T.R - T.R2) * T.w).sum() / n, (sw * j.w).sum() / n * len(T) / len(j)
    return float(a + b), len(T), float(a), float(b)


def worlds(cost):
    """月ごとの円：{形: (効いている, 効かなくなった)}。どちらも N × 36"""
    rng = np.random.default_rng(48)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, NM // 3))
    m = (s[:, :, None] + np.arange(3)).reshape(N, NM)
    rb = A[i[:, None], m]
    mu = A[:, 48:].mean(1)[i][:, None]
    y = X.Year(X.trades())
    k = rng.integers(0, len(y.g), (N, 3))
    g, n = y.g[k].reshape(N, NM), y.n[k].reshape(N, NM)
    per = y.g.sum() / y.n.sum()                                          # 1回の平均 pips（費用の前）
    a1, a0 = 100 * (g - FEE * n), 100 * (g - (per + FEE) * n)            # 0.1ロットの円
    r1, r0 = rb * CAP / 100, (rb - mu - cost) * CAP / 100
    return {"オススメの形だけ（1R＝1%）": (r1, r0), "仲値の後の売りだけ（0.1ロット）": (a1, a0), "両方（1R＝1%と0.3ロット）": (r1 + 3 * a1, r0 + 3 * a0)}, per


def level(v):
    """月末ごとの、4種類の「悪さ」（%、大きいほど悪い）。N × 36 × 4"""
    c = np.cumsum(v, 1) * 100 / CAP
    z = np.c_[np.zeros(len(v)), c]
    dd = np.maximum.accumulate(z, 1)[:, 1:] - c
    q = [dd]
    for w in (12, 24):
        t = np.full_like(c, -np.inf)
        t[:, w - 1:] = -(c[:, w - 1:] - z[:, :-w][:, :c.shape[1] - w + 1])
        q.append(t)
    q.append(-c)
    return np.stack(q, 2)


KIND = ["1. 落ち込み", "2. 12か月の合計", "3. 24か月の合計", "4. 始めてからの合計"]


def first(L, x):
    """線 x に初めて触れた月（1から。触れなければ 999）"""
    b = L >= x - 1e-12
    return np.where(b.any(1), b.argmax(1) + 1, 999)


def check():
    c, n, a, b = cost_rb()
    print("オススメの形の費用：売買", r4(12 * a, 2), "%/年、スワップ", r4(12 * b, 2), "%/年、合わせて", r4(12 * c, 2), "%/年　取引", n)
    W, per = worlds(c)
    print("仲値の後の売り：1回の平均（費用の前、今の値段）", r4(per, 2), "pips")
    for k, (a, b) in W.items():
        print(k, "1年の平均（円）　効いている", round(a.mean() * 12), "　効かなくなった", round(b.mean() * 12), "　月のばらつき", round(a.std()), round(b.std()))
    # 悪さの計算の数え直し
    v = W["両方（1R＝1%と0.3ロット）"][0][:200]
    L = level(v)
    bad = 0
    for i in range(200):
        eq, top = 0.0, 0.0
        for j in range(NM):
            eq += v[i, j] * 100 / CAP
            top = max(top, eq)
            w = [top - eq, -sum(v[i, j - 11:j + 1]) * 100 / CAP if j >= 11 else -np.inf, -sum(v[i, j - 23:j + 1]) * 100 / CAP if j >= 23 else -np.inf, -eq]
            bad += any(abs(p - q) > 1e-9 for p, q in zip(w, L[i, j]) if np.isfinite(p)) or any(np.isfinite(p) != np.isfinite(q) for p, q in zip(w, L[i, j]))
    print("悪さの数え直し", 200 * NM, "か月、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    c = cost_rb()[0]
    W, _ = worlds(c)
    rows, best = [], {}
    G = np.arange(0, 60.01, .5)
    for k, (a, b) in W.items():
        La, Lb = level(a), level(b)
        R = []
        for j, nm in enumerate(KIND):
            for x in G:
                f = first(La[:, :, j], x)
                if (f <= NM).mean() <= .10:
                    break
            h = first(Lb[:, :, j], x)
            r = dict(持ち方=k, 線の種類=nm, 線パーセント=x, 線の円=round(x * CAP / 100, -2), 間違ってやめる_1年=r4(100 * (f <= 12).mean()), 間違ってやめる_3年=r4(100 * (f <= NM).mean()), 気づける_1年=r4(100 * (h <= 12).mean()), 気づける_2年=r4(100 * (h <= 24).mean()), 気づける_3年=r4(100 * (h <= NM).mean()), p=(h <= NM).mean())
            R.append(r)
        top = max(r["p"] for r in R)
        pick = R[0] if top - R[0]["p"] <= .02 else max(R, key=lambda r: r["p"])
        best[k] = pick
        for r in R:
            rows.append(dict({q: w for q, w in r.items() if q != "p"}, 選んだ="◎" if r is pick else ""))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(D.to_string(index=False))
    for k, p in best.items():
        print("やめる線：", k, "→", p["線の種類"], p["線パーセント"], "%（", p["線の円"], "円）", "" if p["p"] >= .5 else "　※成績だけでは気づけない")
    # 1年・2年負けた時に何が言えるか
    E = []
    for k, (a, b) in W.items():
        for m in (6, 12, 24, 36):
            p, q = (a[:, :m].sum(1) < 0).mean(), (b[:, :m].sum(1) < 0).mean()
            E.append(dict(持ち方=k, 何か月=m, 効いていてもマイナス=r4(100 * p), 効かなくなってマイナス=r4(100 * q), 半々から始めて_効いている見込み=r4(100 * p / (p + q))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "after_loss.csv"), index=False)
    print(E.to_string(index=False))
    # 落ち込みの深さごとの見込み（オススメの形だけ・両方）
    F = []
    for k, (a, b) in W.items():
        da, db = level(a)[:, :, 0].max(1), level(b)[:, :, 0].max(1)
        for x in (3, 5, 8, 10, 12, 15, 20):
            p, q = (da >= x).mean(), (db >= x).mean()
            F.append(dict(持ち方=k, 落ち込みパーセント=x, 効いていても3年で届く=r4(100 * p), 効かなくなると3年で届く=r4(100 * q)))
    F = pd.DataFrame(F)
    F.to_csv(os.path.join(OUT, "depth.csv"), index=False)
    print(F.pivot(index="落ち込みパーセント", columns="持ち方", values="効いていても3年で届く").to_string())
    print(F.pivot(index="落ち込みパーセント", columns="持ち方", values="効かなくなると3年で届く").to_string())
    # 本当の並び：2019年1月〜2026年11月に線を当てる
    v = A[:, 24:] * CAP / 100
    p = best["オススメの形だけ（1R＝1%）"]
    f = first(level(v)[:, :, KIND.index(p["線の種類"])], p["線パーセント"])
    print("本当の並び（144通り、2019年1月から95か月）：途中で線に触れた", r4(100 * (f < 999).mean()), "%　触れた月の真ん中", pd.Period("2019-01", "M") + int(np.median(f[f < 999])) - 1 if (f < 999).any() else "なし")
    T = X.trades()
    t = T[T.d >= "2019"]
    w = np.bincount((t.d.dt.year - 2019) * 12 + t.d.dt.month - 1, 100 * (t.s - FEE), 95)[None]
    p = best["仲値の後の売りだけ（0.1ロット）"]
    print("仲値の後の売り：2019年からの本当の並びで線に触れた月", first(level(w)[:, :, KIND.index(p["線の種類"])], p["線パーセント"]))
    w = np.bincount((T.d.dt.year - 2010) * 12 + T.d.dt.month - 1, 100 * (T.s - FEE), 17 * 12)[None]
    f = int(first(level(w)[:, :, KIND.index(p["線の種類"])], p["線パーセント"])[0])
    print("  2010年からなら", "触れない" if f == 999 else pd.Period("2010-01", "M") + f - 1)


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
