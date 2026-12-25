#!/usr/bin/env python3
"""年末の節税売りが終わった日に、その年の負け組を買う（第173部、2026-12-25）。計画書 research/year_end_losers.md。

使い方
  python3 -I -W ignore project/tools/po_lab.py run   <kn の npz> <sv の npz> <kw の npz> <pb_lab.py の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pc_lab as C                                                       # noqa: E402
P, M, F, R, W, K, Q, A, HOLD, stab, s3 = C.P, C.M, C.F, C.R, C.W, C.K, C.Q, C.A, C.HOLD, C.stab, C.s3
J = A.J
OUT = os.path.join(HERE, "..", "research", "year_end_losers")
SLOT, N20, TOP, TMAX = 1.75, 20, 2000, .001
T2 = np.datetime64("2019-07-16")


def ready():
    global D, DAYS, POS, YR, UP
    M.ready()
    D = W.DAY.astype("datetime64[D]")
    DAYS = np.flatnonzero((np.nan_to_num(K.V) > 0).sum(1) >= 300)        # 取引のあった日
    POS, YR = {d: q for q, d in enumerate(DAYS)}, D.astype("datetime64[Y]").astype(int) + 1970
    UP = np.load(ARG[2])["up"]
    assert UP.shape == W.TICK.shape


def dates(y):
    """(前の年の大納会, 節税売りの最後の日, 大納会, 大発会から先の日の並び)。番号は表の行"""
    q = [d for d in DAYS if YR[d] == y]
    e = POS[q[-1]]
    old = [d for d in DAYS if YR[d] == y - 1]
    return old[-1] if old else q[0], DAYS[e - (2 if D[q[-1]] >= T2 else 3)], q[-1], DAYS[e + 1:e + 16]


def pick(k0, d, n=N20, tmax=TMAX, put=None):
    """d の引けで買う銘柄（d の前の日までの数字）と、範囲の全部"""
    one = (put or SLOT * R.PUT) / n
    j = np.array(J.order(d)[:TOP])
    a = POS[d]
    p = DAYS[a - 1]
    j = j[(W.TICK[p, j] > 0) & (W.TICK[p, j] <= tmax * (1 + 1e-6)) & (W.YEN[p, j] <= one) & ~UP[d, j]]
    z = J.TR[p, j] / J.TR[k0, j] - 1
    k = np.isfinite(z) & np.isfinite(J.TR[d, j])
    j, z = j[k], z[k]
    o = np.argsort(z, kind="stable")[:n]
    return j[o], z[o], j


def ret(j, a, b):
    return np.clip(np.nan_to_num(J.TR[b, j] / J.TR[a, j] - 1), -.6, 1.5)


def basket(y, sell=0, **k):
    """1年ぶん：成績（費用の後）・範囲の平均・取引の表。sell は大発会から数えた日（−1 は大納会の引け）"""
    k0, d, e, nx = dates(y)
    j, z, U = pick(k0, d, **k)
    b = e if sell < 0 else nx[sell]
    r, c = ret(j, d, b), 2 * W.TICK[d, j]
    n = k.get("n", N20)
    one = SLOT * R.PUT / n
    q = np.maximum(np.floor(one / W.YEN[d, j]), 1)
    T = pd.DataFrame(dict(年=y, 買う日=str(D[d]), 売る日=str(D[b]), 番号=[str(K.CODE[x]) for x in j], 名前=[str(K.NAME[x])[:24] for x in j], その年の成績=100 * z, 値段=W.YEN[d, j], 株数=q, 成績=100 * (r - c), 円=(r - c) * q * W.YEN[d, j]))
    return (r - c).mean(), ret(U, d, b).mean(), T


def table(ys, **k):
    v = [basket(y, **k) for y in ys]
    return np.array([a[0] for a in v]), np.array([a[1] for a in v]), [a[2] for a in v]


def t(v):
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def fakes(n=2000, seed=173):
    """年末でない日（2月〜11月）に同じ決まりを当てた成績（直前1年の成績で選び、3営業日持つ）から、7つの平均を n 組"""
    r = []
    for q in range(POS[np.flatnonzero(D >= np.datetime64("2019-02-01"))[0]], len(DAYS) - 4, 3):
        d = DAYS[q]
        if D[d].astype("datetime64[M]").astype(int) % 12 in (0, 11):
            continue
        j, _, _ = pick(DAYS[q - 245], d)
        r.append((ret(j, d, DAYS[q + 3]) - 2 * W.TICK[d, j]).mean())
    r = np.array(r)
    return np.random.default_rng(seed).choice(r, (n, 7)).mean(1), r


def form_d(T):
    """形 D の夜の株をこの間だけ休み、負け組に入れ替えた時の数字"""
    H, dr, b = np.load(ARG[1]), F.draws(), (4 - SLOT) / 3
    old, R.PUT = R.PUT, SLOT * R.PUT
    o, _ = P.play("main", 10)
    R.PUT = old
    r, tk = o["L 半分ずつ"][0].copy(), o["L 半分ずつ"][1].copy()
    base = Q.month(r)
    x = np.zeros(len(D))
    for y, v in T.items():
        k0, d, e, nx = dates(y)
        a = POS[d]
        for q in range(a + 1, POS[nx[0]] + 2):                           # この間に売るはずだった夜の株は無し
            r[DAYS[q]] = tk[DAYS[q]] = 0
        s = v.株数 * v.値段
        j = [list(K.CODE).index(c) for c in v.番号]
        p = d
        for q in range(a + 1, POS[nx[0]] + 1):                           # 日ごとに円を付ける（12月と1月に正しく分かれるように）
            x[DAYS[q]] += ((ret(j, d, DAYS[q]) - ret(j, d, p)) * s).sum()
            p = DAYS[q]
        x[nx[0]] -= (2 * W.TICK[d, j] * s).sum()
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    y2 = tile(Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=2.0)[0]))
    w = dict(s=0, g=.75 * b, t=.75 * b)
    z = Q.month(x)
    yo, yn = (np.mean([z[(y - 2009) * 12 + 11:(y - 2009) * 12 + 13].sum() for y in ys]) for ys in (range(2009, 2019), range(2019, 2026)))
    c = float(np.clip(yo / yn, 0, .75)) if yn > 0 else 0.0
    return Q.total(H, w, [(tile(base), .748), (y2, .75)], dr), Q.total(H, w, [(tile(Q.month(r)), .748), (y2, .75), (tile(z), c)], dr), c, z


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    E, L = range(2008, 2019), range(2019, 2026)
    rows, full = [], {}
    for nm, k in (("本命（20銘柄・1ティック0.1%まで・大発会の引け）", {}), ("大納会の引けで売る", dict(sell=-1)), ("年明け3日目の引けで売る", dict(sell=2)), ("10銘柄", dict(n=10)), ("1ティック0.5%まで", dict(tmax=.005))):
        for w, ys in (("2008〜18年", E), ("2019〜25年", L)):
            a, u, T = table(ys, **k)
            rows.append(dict(形=nm, 年代=w, 平均=100 * a.mean(), t=t(a), プラスの年=f"{(a > 0).sum()}/{len(a)}", 範囲の平均=100 * u.mean(), 差=100 * (a - u).mean(), 差のt=t(a - u), いちばん悪い年=100 * a.min(), 年ごと="・".join(f"{100 * v:.1f}" for v in a)))
            if not k:
                full[w] = (a, u, T)
    X = pd.DataFrame(rows)
    X.round(2).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(X.round(2).to_string(index=False))
    a, u, T = full["2019〜25年"]
    pd.concat(full["2008〜18年"][2] + T).round(2).to_csv(os.path.join(OUT, "trades.csv"), index=False)
    fk, one = fakes()
    d0, d1, c, z = form_d({int(v.年.iloc[0]): v for v in full["2008〜18年"][2] + T})
    V = [("1. 7回の平均が＋2.9%以上", a.mean() >= .029, f"{100 * a.mean():.2f}%"), ("2. 7回のうち6回以上がプラス", (a > 0).sum() >= 6, f"{(a > 0).sum()}/7"),
         ("3. 範囲の平均との差がプラスで t 2以上", (a - u).mean() > 0 and t(a - u) >= 2, f"{100 * (a - u).mean():.2f}%、t {t(a - u):.1f}"),
         ("4. 年末でない日のくじの95%点より上", a.mean() > np.quantile(fk, .95), f"{100 * a.mean():.2f}% と {100 * np.quantile(fk, .95):.2f}%（くじの1回の平均{100 * one.mean():.2f}%）"),
         ("5. いちばん悪い年でも−5%まで", a.min() >= -.05, f"{100 * a.min():.1f}%"),
         ("6. 形 D に入れて3.13以上・割り引いた1年が0.5万円以上ふえる", round(d1["割り引き十二月"], 2) >= 3.13 and d1["割り引き一年"] - d0["割り引き一年"] >= 5000, f"{s3(d0)} → {s3(d1)}、{d0['割り引き一年']:,.0f}円 → {d1['割り引き一年']:,.0f}円（割り引き{c:.2f}）")]
    pd.DataFrame(V, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print()
    for v in V:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
