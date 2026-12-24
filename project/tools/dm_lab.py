#!/usr/bin/env python3
"""荒れた日の買い指値を10銘柄に広げる（第105部、2026-12-24）。計画書 research/dip_ten.md。

使い方：python3 -I -u -W ignore project/tools/dm_lab.py check|run <暗号> <金> <時間足> <1分足> <12月の1分足を置く場所> <oh_lab.py の run と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, FOUR, DEC, REST = sys.argv[1], sys.argv[2:6], sys.argv[6], sys.argv[7:]
sys.argv = ["x", *FOUR, "x"]
import sc9_lab as D                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "dip_ten")
TWO, ALT = ("BTC", "ETH"), ("XRP", "LTC", "BCH", "ADA", "LINK", "DOT", "DOGE", "SOL")
TEN = TWO + ALT
COST = dict(BTC=.0005, ETH=.0008, **{a: .002 for a in ALT})
DAYC, NFK, DAYS_ = .0004, 8, 65
S, E = D.S, D.E
YEARS = range(10)


def dress(x, t0):
    n = len(x["o"])
    q = pd.date_range(t0, periods=n, freq="min")
    x["nt"] = ((np.arange(n) + 180) // 1440).astype(np.int64)
    x["can"] = x["can"] & ~np.asarray((q.dayofweek == 5) & (q.hour < 2))
    return x


def ready():
    S.COST.update(COST)
    S.RATE.update({a: DAYC * 360 for a in TEN})
    S.SETS.update({"10": TEN, "8": ALT})
    global DX, I0, N
    DX, t0 = {}, E.MN("2026-10-20")
    I0 = E.MN("2026-12-01") - t0
    for a in TEN:
        x = D.C.load(a)
        n = len(x["o"])
        x["mon"] = ((S.START + np.arange(n)).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
        for k in ("v", "b", "ok"):
            x.pop(k)
        D.XS[a] = D.base(dress(x, str(S.START)))
        q = E.klines(a, t0, E.MN("2026-12-24"), os.path.join(DEC, f"dec_{a}.npy"))[:DAYS_ * 1440]
        assert len(q) == DAYS_ * 1440
        y = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
        y["ok"] = np.ones(len(q), bool)
        y = E.make(y)
        y["can"][-305:] = True
        DX[a] = D.base(dress(y, "2026-10-20"))
    N = {}                                                               # その年の1月に売買できる銘柄の数
    for y in range(1, 10):
        i = int((np.datetime64(f"{2017 + y}-01-01T00:00") - np.datetime64(str(S.START)[:16])).astype(int))
        N[y] = {a: bool(D.XS[a]["can"][i + 720:i + 7200].any()) for a in TEN}


def per_year(coins):
    """月ごとの、売買できる銘柄の数（2017年は2018年と同じにしておく）"""
    v = np.ones(119)
    for m in range(119):
        v[m] = max(1, sum(N[max(1, m // 12)][a] for a in coins))
    return v


def past_sd(net, pk):
    v = np.full(10, np.nan)
    for y in range(2, 10):
        b = 12 * y
        ix = next(k for p, e, k in pk if p <= b < e)
        if len(ix):
            g = net[ix, S.M0:b].mean(0)
            v[y] = max(g[-24:].std(ddof=1), g.std(ddof=1))
    return v


def dec_r(pk, h, coins):
    z = 0.0
    for a in coins:
        v = D.oldrun([D.ENT[i] for i in pk[-1][2]], a, x=DX[a], s_min=I0, off=60 * h)
        n = v[:, 4] - S.COST[a] - DAYC * np.maximum(1, np.round((v[:, 3] - v[:, 2]) / 1440))
        z += (n * v[:, 5]).sum() / len(pk[-1][2])
    return z / len(coins)


def one(h):
    TB = D.table(60 * h)
    nt, n2, o = per_year(TEN), per_year(TWO), []
    net = D.C.net_of(TB, TEN)[0] / nt
    for r in range(12):
        y, c, pk = D.walk(TB, "10", 3, r + 1)
        y2 = D.walk(TB, "10", 3, r + 1, 2.0)[0]
        part = {k: D.R.follow_m(D.C.net_of(TB, S.SETS[k])[0], pk) for k in ("8", "BTC・ETH")}
        two = D.walk(TB, "BTC・ETH", 3, r + 1)[0]
        cnt = {k: D.R.follow_m(D.C.net_of(TB, S.SETS[k])[1], pk).sum() for k in ("8", "BTC・ETH")}
        o.append(dict(h=h, r=r, x=y / nt[24:], x2=y2 / nt[24:], a8=part["8"] / nt[24:], a2=part["BTC・ETH"] / nt[24:], r8=part["8"].sum() / cnt["8"], r2=part["BTC・ETH"].sum() / cnt["BTC・ETH"], two=two / n2[24:], n=c / 7.92, v=past_sd(net, pk), d8=dec_r(pk, h, ALT) * .8, d2=dec_r(pk, h, TWO) * .2, pk=[int(i) for i in pk[-1][2]]))
    fk = []
    if CMD == "run":
        for sh in np.random.default_rng(10500 + h).integers(60, 3392 - 60, NFK).tolist():
            fk.append(D.S.stab(D.walk(D.table(60 * h, sh), "10", 3, 1)[0] / nt[24:]))
    return o, fk


def load():
    ready()
    with mp.get_context("fork").Pool(4) as p:
        return p.map(one, range(12), 1)


def check():
    ready()
    print("1月に売買できる銘柄の数", {2017 + y: sum(N[y].values()) for y in N})
    o = one(0)[0]
    z = np.load(os.path.join(REST[0], "dip_home.npz"))["x"]
    d = max(np.abs(q["two"] - z[0, q["r"], 24:] / 2).max() for q in o)
    print("BTC と ETH だけなら第102部と同じか：いちばん大きい違い", d)
    assert d < 1e-9
    # SOL の1つの設定を、1分足から素直に数え直す
    a, j = "SOL", o[0]["pk"][0]
    x, (m, tp, en, g) = D.XS[a], D.ENT[j]
    T = D.tlist(a, j, 24, 119)
    bad = 0
    for t in T.itertuples():
        s = int(t.s)
        L = x["o"][s] * (1 - m * x["u"][s - 1])
        i = next(i for i in range(s, s + 720) if x["l"][i] < L)
        e, end, res = min(L, x["o"][i]) if i > s else L, s + 720 * en, None
        for q in range(i + 1, end):
            if tp and x["h"][q] > e * (1 + tp * x["u"][s - 1]):
                res, k = max(tp * x["u"][s - 1], x["o"][q] / e - 1), q + 1
                break
        if res is None:
            res, k = x["o"][end] / e - 1, end
        res -= .0004 * ((k + 180) // 1440 - (i + 180) // 1440)
        bad += abs(res - t.g) > 1e-9 or i != t.i
    print("SOL の設定", D.sname(D.ENT[j]), len(T), "回を数え直し、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    V = load()
    W, f95 = [q for v in V for q in v[0]], float(np.quantile([x for v in V for x in v[1]], .95))
    stab, r4 = S.stab, D.r4
    sys.argv = ["x", "x", *REST]
    import oh_lab as OH                                                  # noqa: E402
    OH.CMD = "x"
    OH.setup()
    JX, BF, HC = OH.JX, OH.BF, OH.HC
    cut8 = min(1.0, float(np.median([q["r2"] for q in W]) / np.median([q["r8"] for q in W])))
    R, B = [], {}
    JX.yen(True)
    for h in range(12):
        B[h] = JX.Book(h, JX.HOME, rest=True)
    ca = OH.Q._G["G"]["cut"]["a"]
    for q in W:
        x = q["x"]
        c = q["a2"] + q["a8"] - (1 - cut8) * q["a8"].mean()
        a1, Sa = JX.mon(B[q["h"]].trades(q["r"]))[24:], B[q["h"]].past(q["r"])
        y = np.arange(24, 119) // 12
        F = OH.F
        old = a1 / Sa[y] + F["x"][q["h"], q["r"], 24:] / F["v"][q["h"], q["r"]][y]
        new = a1 / Sa[y] + x / q["v"][y]
        st = np.r_[(a1 - (1 - ca) * a1.mean()) / Sa[y] + c / q["v"][y], HC.DEC["a"] / Sa[9] + (q["d2"] + q["d8"]) / q["v"][9]]
        R.append(dict(始まり=q["h"], 月=q["r"] + 1, 一位の窓=stab(x[53:]), 二〇一九年から=stab(x), 二一から二三年=stab(x[24:60]), 二四から二六年=stab(x[60:]), 費用2倍=stab(q["x2"]), 費用2倍の窓=stab(q["x2"][53:]), 割り引き十二月=stab(np.r_[c, q["d2"] + q["d8"]]), 十二月のR=q["d2"] + q["d8"], 八銘柄だけの窓=stab(q["a8"][53:]), 二銘柄だけの窓=stab(q["two"][53:]), 年の約定=q["n"], 八銘柄の1回R=q["r8"], 二銘柄の1回R=q["r2"], 一緒_BTCとETHだけの窓=stab(old[53:]), 一緒_10銘柄の窓=stab(new[53:]), 一緒_10銘柄_2019年から=stab(new), 一緒_10銘柄_割り引き十二月=stab(st)))
    R = pd.DataFrame(R)
    R.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    m = R.median()
    print(m.drop(["始まり", "月"]).round(3).to_string(), "\n1位を超えた割合", r4(100 * (R.一位の窓 > 1.273).mean(), 0), "%　でたらめ", sum(len(v[1]) for v in V), "組の95%点", r4(f95), "　8銘柄の割り引き", r4(cut8, 3))
    w = np.array([q["x"] for q in W])
    print("年ごと（R、真ん中）", {2019 + j: r4(np.median(w[:, 12 * j:12 * j + 12].sum(1))) for j in range(8)}, "　2026年の設定（9時・21時）", [D.sname(D.ENT[i]) for i in W[0]["pk"]])
    L = [("1. 1位と同じ窓の真ん中が1.27を超え、8割以上の組で超える", m.一位の窓 > 1.273 and (R.一位の窓 > 1.273).mean() >= .8, f"{r4(m.一位の窓)}、{r4(100 * (R.一位の窓 > 1.273).mean(), 0)}%"),
         ("2. ★の決まりを真ん中で守る", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめ{r4(f95)}"),
         ("3. 割り引き＋12月が1.0以上", m.割り引き十二月 >= 1, r4(m.割り引き十二月)),
         ("4. 費用2倍でも、1位と同じ窓が1.0以上", m.費用2倍の窓 >= 1, r4(m.費用2倍の窓)),
         ("5. オススメの形と一緒なら、割り引き＋12月が1.21より0.10以上よい", m.一緒_10銘柄_割り引き十二月 >= 1.31, r4(m.一緒_10銘柄_割り引き十二月))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
