#!/usr/bin/env python3
"""日経平均が大きく動いた日の引けから翌朝まで、逆向きに持つ（第127部、2026-12-25）。計画書 research/big_day.md。

使い方
  python3 -I -W ignore project/tools/lc_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> <銘柄ごとの npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kt_lab as T                                                       # noqa: E402
F, R, W, K, stab, r4, HOLD = T.F, T.R, T.W, T.K, T.stab, T.r4, T.HOLD
OUT = os.path.join(HERE, "..", "research", "big_day")
LINE, HARD, FIFTH = .015, .0005, 135_000


def load(code):
    z = np.load(os.path.join(ARG[3], code + ".npz"))
    o, c, vol = z["v"][0], z["v"][3], z["v"][4]
    k = (o > 0) & (c > 0) & (vol > 0)
    t = z["t"][k].astype("datetime64[D]")
    o, c = o[k], c[k]
    d = np.zeros(len(t))
    for a, b in z["d"]:
        d[t == np.datetime64(int(a), "D")] += b
    q = pd.DataFrame(dict(動き=np.r_[np.nan, c[1:] / c[:-1] - 1], 夜=np.r_[(o[1:] + d[1:]) / c[:-1] - 1, np.nan], 売る日=np.r_[t[1:], t[-1]]), index=t)
    q.loc[q.夜.abs() > .15, "夜"] = np.nan
    return q.dropna()


def book(q, line=LINE, side=0, cost=0.0):
    """売った日ごとの成績。side：-1 なら下がった日だけ、+1 なら上がった日だけ"""
    s = -np.sign(q.動き) * (q.動き.abs() >= line)
    if side:
        s = s * (np.sign(q.動き) == side)
    r = s * q.夜 - cost * (s != 0)
    return pd.Series(r.to_numpy(), q.売る日), s


def month(r):
    m = r.index.to_numpy().astype("datetime64[M]").astype(int) - 39 * 12
    k = (m >= 0) & (m < 216)
    return np.bincount(m[k], r.to_numpy()[k], 216)


def run():
    os.makedirs(OUT, exist_ok=True)
    q = load("1330")
    late = q.売る日.to_numpy() >= np.datetime64("2019-01-01")
    late &= q.売る日.to_numpy() < np.datetime64("2026-12-01")
    r, s = book(q)
    a, b = K.five(month(r)), K.five(month(book(q, cost=HARD)[0]))
    x = r.to_numpy()[late & (s != 0).to_numpy()]
    tt = x.mean() / x.std(ddof=1) * len(x) ** .5
    rng = np.random.default_rng(127)
    n = int((s != 0).sum())
    fk = []
    for _ in range(2000):
        w = np.zeros(len(q))
        w[rng.choice(len(q), n, replace=False)] = rng.choice((-1, 1), n)
        fk.append(stab(month(pd.Series(w * q.夜.to_numpy(), q.売る日))[120:215]))
    f95 = float(np.quantile(fk, .95))
    rows = [dict(形="本命（±1.5%）", 回数=len(x), 一回の平均=100 * x.mean(), t=tt, **a), dict(形="本命、往復0.05%", 回数=len(x), 一回の平均=100 * x.mean() - 100 * HARD, t=np.nan, **b)]
    for nm, qq, kw in (("参考：±1.0%", q, dict(line=.01)), ("参考：±2.0%", q, dict(line=.02)), ("参考：±2.5%", q, dict(line=.025)), ("参考：下がった日だけ買う", q, dict(side=-1)), ("参考：上がった日だけ売る", q, dict(side=1)), ("参考：東証株価指数の投信", load("1306"), {})):
        r2, s2 = book(qq, **kw)
        d2 = qq.売る日.to_numpy()
        y = r2.to_numpy()[(d2 >= np.datetime64("2019-01-01")) & (d2 < np.datetime64("2026-12-01")) & (s2 != 0).to_numpy()]
        rows.append(dict(形=nm, 回数=len(y), 一回の平均=100 * y.mean(), t=y.mean() / y.std(ddof=1) * len(y) ** .5, **K.five(month(r2))))
    A = pd.DataFrame(rows).set_index("形")
    A.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(A.round(2).to_string(), "\nでたらめ95%点", r4(f95))
    R.load()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    H, dr = np.load(ARG[1]), F.draws()
    nz = np.mean([R.series(o)[0] for o in range(HOLD)], 0)
    ncut = float(np.clip(nz[old].mean() / nz[on].mean(), 0, 1))
    N4, N5 = (np.array([W.month(R.series(o, lots=v)[0]) for o in range(HOLD)]) for v in (R.PUT, FIFTH))
    m = month(r)
    cut = float(np.clip(m[19:120].mean() / m[120:215].mean(), 0, 1)) if m[120:215].mean() > 0 else 0.0
    Y = np.tile(m * FIFTH, (HOLD, 1))
    B = pd.DataFrame([dict(形="いまの1位の候補（4等分）", **F.home(H, N4, ncut, dr=dr)), dict(形="＋大きく動いた日の逆向き（5等分）", **F.home(H, N5 + Y, T.red_two(N5, Y, ncut, cut), w=.6, dr=dr))]).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string())
    yr = pd.Series([100 * m[12 * k:12 * k + 12].sum() for k in range(1, 18)], range(2010, 2027)).round(1)
    yr.rename("年の成績（%）").to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（%）", yr.to_dict())
    p, h = A.iloc[0], B.iloc[1]
    G = [("1. ★の決まり", p.二〇一九年から >= 1 and min(p.二一から二三年, p.二四から二六年) >= .5 and p.二〇一九年から > f95, "・".join(r4(v) for v in (p.二〇一九年から, p.二一から二三年, p.二四から二六年)) + f"、でたらめ{r4(f95)}"),
         ("2. 往復0.05%でも0.5以上", b["二〇一九年から"] >= .5, r4(b["二〇一九年から"])), ("3. 2010〜18年でも0.5以上", p.二〇一〇から一八年 >= .5, r4(p.二〇一〇から一八年)), ("4. 1回の平均の t が2.5以上", tt >= 2.5, r4(tt)),
         ("5. 足して2.32以上・窓3.38以上", h.割り引き十二月 >= 2.32 and h.一位の窓 >= 3.38, f"{r4(h.割り引き十二月)}・{r4(h.一位の窓)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
