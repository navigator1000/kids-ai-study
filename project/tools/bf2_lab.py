#!/usr/bin/env python3
"""入れ忘れた「荒れた日の買い指値」も足して、5つ一緒で数え直す（第83部、2026-12-24）。計画書 research/beat_first2.md。

使い方
  python3 -I -W ignore project/tools/bf2_lab.py dip <暗号> <金> <時間足> <1分足> <作る場所>             形 f の144通り・でたらめ・円
  python3 -I -W ignore project/tools/bf2_lab.py check|run <bf_lab.py の9つの場所> <dip で作った場所>
"""
import itertools
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
NFK = 84                                                                 # 始まりの時刻1つあたりの、でたらめの数


# ---------------------------------------------------------------- 形 f
def dip_one(h):
    TB = D.table(60 * h)
    X, X2, V = np.zeros((12, 119)), np.zeros((12, 119)), np.full((12, 10), np.nan)
    net = D.C.net_of(TB, D.S.SETS[D.MAIN[0]])[0]
    for r in range(12):
        y, _, pk = D.walk(TB, *D.MAIN, r + 1)
        X[r, 24:], X2[r, 24:] = y, D.walk(TB, *D.MAIN, r + 1, 2.0)[0]
        V[r] = past_sd(net, pk)
    F, FV = np.zeros((NFK, 119)), np.full((NFK, 10), np.nan)
    for n, sh in enumerate(np.random.default_rng(8300 + h).integers(60, 3392 - 60, NFK).tolist()):
        T = D.table(60 * h, sh)
        y, _, pk = D.walk(T, *D.MAIN, 1)
        F[n, 24:], FV[n] = y, past_sd(D.C.net_of(T, D.S.SETS[D.MAIN[0]])[0], pk)
    return X, X2, V, F, FV


def past_sd(net, pk):
    """毎年1月に知っている、いま選ばれている設定のぶれ。直前24か月と、2017年9月からの全部の、大きい方（静かな2年の後に量がふくらむのを防ぐ）"""
    v = np.full(10, np.nan)
    for y in range(2, 10):
        b = 12 * y
        ix = next(k for p, e, k in pk if p <= b < e)
        if len(ix):
            g = net[ix, D.S.M0:b].mean(0)
            v[y] = max(g[-24:].std(ddof=1), g.std(ddof=1))
    return v


def dip():
    global D
    out = ARG[4]
    sys.argv = ["x", *ARG[:4], "x"]
    import sc9_lab as D                                                  # noqa: E402
    D.prep()
    os.makedirs(out, exist_ok=True)
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(dip_one, range(12), 1)
    X, X2, V, F, FV = (np.array([q[i] for q in Q]) for i in range(5))
    TB = D.table()
    pk = D.walk(TB, *D.MAIN)[2]
    T = D.allt(pk, D.MAIN[0])
    assert np.abs(D.ser(T) - X[0, 0, 24:]).max() < 1e-9
    n = (T.g - T.c) * T.w
    lot = dict(BTC=.01, ETH=.1)
    yen = np.array([lot[a] * D.M7.LOT[a][1] for a in T.a]) * D.M7.FX * (T.g - T.c).to_numpy()
    mrow = np.bincount(T.m.to_numpy() - 24, yen, 95)
    print("f：9時・21時の1月", D.r4(D.S.stab(X[0, 0, 24:]), 3), "　144通りの真ん中", D.r4(np.median([D.S.stab(x[24:]) for q in X for x in q]), 3), "　1回の平均", D.r4(n.mean(), 4), "R、", len(T), "回　ぶれが数えられない所", int(np.isnan(V[:, :, 2:]).sum()))
    np.savez(os.path.join(out, "dip144.npz"), x=X, x2=X2, v=V, f=F, fv=FV, mean=n.mean(), yen=mrow)


# ---------------------------------------------------------------- 5つ一緒
def load():
    global BF, Z, KEY5
    sys.argv = ["x", *ARG[:9], CMD]
    import bf_lab as BF                                                  # noqa: E402
    BF.CMD = CMD
    Z = dict(np.load(os.path.join(ARG[9], "dip144.npz")))
    KEY5 = "abcdf"
    G = BF.ready()
    G["cut"]["f"] = min(1.0, .157 / float(Z["mean"]))
    return G


DEC = dict(a=-.364, b=1800.0, c=.076, d=.174, f=-3.19)                   # 決まりを固めた後の2026年12月（9時・21時）


def with_dec(X, S, keys, cut):
    """割り引いた後の95か月に、2026年12月を足す"""
    v = BF.blend(X, S, keys, {k: -(1 - cut[k]) * X[k][BF.M0:].mean() for k in keys})
    return np.r_[v, sum(DEC[k] / S[k][9] for k in keys)]


FEES = (.6, .9, 1.2, 1.6, 2.0, 2.5)


def one(h):
    G = BF._G
    P = BF.BL.pair(h)
    K = {a: BF.KC.Coin(a) for a in BF.BL.COINS}
    kd = {a: K[a].one(h) for a in K}
    d1, d2 = sum(q[0][1] for q in kd.values()) / 2, sum(q[0][2] for q in kd.values()) / 2
    b1, b2, T, kb = G["b"]
    c1, c2, Dp = G["c"]
    e1, e2 = G["e"]
    off = 84
    Sb, Sc, Sd = BF.trail(b1, off), BF.trail(c1), BF.trail(d1, 0, int(np.flatnonzero(d1)[0]))
    Se = np.where(np.arange(10) == 2, e1[24:36].std(ddof=1), BF.trail(e1))
    Se[3] = e1[24:36].std(ddof=1)
    fee_b = {q: np.bincount(kb, (T.rs - q) * 100, 204)[:203] for q in FEES}
    o, n = T[T.d < "2017"], T[T.d >= "2017"]
    rows, keep, fee = [], [], []
    for r in range(12):
        a1, a2, Sa = BF.rb(P, r)
        A1, A2 = dict(a=a1, b=b1[off:], c=c1, d=d1, e=e1, f=Z["x"][h, r]), dict(a=a2, b=b2[off:], c=c2, d=d2, e=e2, f=Z["x2"][h, r])
        S = dict(a=Sa, b=Sb, c=Sc, d=Sd, e=Se, f=Z["v"][h, r])
        for q in ("a", "b", "c", "d", "f", "af", "abc", "abf", "abcf", "abcd", "abcdf", "abcdef"):
            rows.append(dict(始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(A1, S, q), BF.blend(A2, S, q))))))
        for nm, cf in (("", G["cut"]["f"]), ("（f は0.5倍）", .5)):
            cut = dict(G["cut"], f=cf)
            for q in ("f", "abcd", "abcf", "abcdf"):
                v = with_dec(A1, S, q, cut)
                rows.append(dict(始まり=h, 月=r + 1, 組=q + " 割り引き＋12月" + nm, **dict(zip(BF.NM_, [BF.stab(v[BF.M1 - BF.M0:]), BF.stab(v), BF.stab(v[24:60]), BF.stab(v[60:]), np.nan]))))
        for q in FEES:                                                   # ドル円の費用を変えた時。割り引きも同じ費用で数え直す
            x = fee_b[q]
            A, Sq = dict(A1, b=x[off:]), dict(S, b=BF.trail(x, off))
            cut = dict(G["cut"], b=float(np.clip((o.s.mean() - q) / (n.s.mean() - q), 0, 1)))
            for w in ("b", "abc", "abcd", "abcdf"):
                v = BF.blend(A, Sq, w)
                fee.append(dict(費用=q, 組=w, 一位の窓=BF.stab(v[BF.M1 - BF.M0:]), 二〇一九年から=BF.stab(v), 割り引き十二月=BF.stab(with_dec(A, Sq, w, cut)), 割り引き倍率=cut["b"]))
        keep.append((h, r, BF.blend(A1, S, KEY5), BF.blend(A1, S, "abcd"), a1, d1, Z["x"][h, r]))
    # でたらめ：f は荒れの印をずらしたもの、ほかは第82部と同じ作り方
    rng, F = np.random.default_rng(8350 + h), []
    Rs = [R for _, R in P.values()]
    sg = {a: K[a].look(h) for a in K}
    s0 = {a: BF.KC.states(*sg[a][0], 20, 2.0)[sg[a][1]] for a in K}
    z0 = {a: int(np.searchsorted(sg[a][1], 60)) for a in K}
    ln = Dp.b - Dp.a
    for w in range(NFK):
        x, past = np.zeros(BF.NM), np.zeros((10, 24))
        for R in Rs:
            for y in range(2, 10):
                j = int(rng.integers(len(BF.BL.ST)))
                x[12 * y:12 * y + 12] += R[j, 12 * y:12 * y + 12]
                g = R[j, max(11, 12 * y - 24):12 * y]
                past[y, -len(g):] += g
        Sa = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
        g = np.bincount(kb, (T.raw.to_numpy() * rng.choice((-1, 1), len(T)) - BF.FEE) * 100, 204)[:203]
        while True:                                                      # 9時の値段は2018年4月から。2018年に1日も当たらず2019年のぶれが出せない時だけ引き直す
            i = rng.integers(0, len(Dp.t) - ln.max() - 1, len(ln))
            c = Dp.months(i, i + ln, Dp.wd[i])
            if (BF.trail(c)[2:] > 0).all():
                break
        while True:                                                      # 2017〜18年の成績が2か月より短く、2019年のぶれが出せない時だけ引き直す
            d = sum(BF.KC.money(s0[a], sg[a][2], sg[a][3], sg[a][4], sg[a][5], K[a].cost, K[a].sw, z0[a], int(rng.uniform(.05, .95) * len(s0[a])))[0][1] for a in K) / 2
            if np.isfinite(BF.trail(d, 0, int(np.flatnonzero(d)[0]))[2:]).all():
                break
        Y = dict(a=x, b=g[off:], c=c, d=d, f=Z["f"][h, w])
        S = dict(a=Sa, b=BF.trail(g, off), c=BF.trail(c), d=BF.trail(d, 0, int(np.flatnonzero(d)[0])), f=Z["fv"][h, w])
        bad = [k for k in KEY5 if not (np.isfinite(Y[k][24:]).all() and np.isfinite(S[k][2:]).all() and (S[k][2:] > 0).all())]
        assert not bad, (h, w, bad, [S[k] for k in bad], [np.flatnonzero(~np.isfinite(Y[k]))[:5] for k in bad])
        F.append([BF.stab(BF.blend(Y, S, q)) for q in ("abcdf", "f")])
    return rows, keep, F, fee


def check():
    G = load()
    assert np.isfinite(Z["x"]).all() and np.isfinite(Z["v"][:, :, 2:]).all() and np.isfinite(Z["fv"][:, :, 2:]).all()
    assert (Z["v"][:, :, 2:] > .05).all() and (Z["fv"][:, :, 2:] > .01).all()
    print("f のぶれ：いちばん小さい", BF.r4(Z["v"][:, :, 2:].min(), 3), "　真ん中", BF.r4(np.median(Z["v"][:, :, 2:]), 3), "　でたらめのいちばん小さい", BF.r4(Z["fv"][:, :, 2:].min(), 3))
    print("割り引き", {k: BF.r4(v) for k, v in sorted(G["cut"].items())}, "　f の2019年からの1回", BF.r4(float(Z["mean"]), 4), "R")
    m = np.genfromtxt(os.path.join(BF.RES, "dip_limit", "months.csv"), delimiter=",", encoding="utf-8")
    m = m[np.isfinite(m).all(1)]
    j = 1 + 3 * 2 + 1                                                    # DIP-BE-3 の列（BTC 3つ・ETH 3つ・BE の2番目）
    e = np.abs(m[:, j] - Z["x"][0, 0, 24:]).max()
    print("f の月の成績（9時・21時、1月）と第9部の表の差の最大", f"{e:.1e}", "　わざと隣の列と比べると", f"{np.abs(m[:, j - 1] - Z['x'][0, 0, 24:]).max():.1e}")
    assert e < 1e-4 and np.abs(m[:, j - 1] - Z["x"][0, 0, 24:]).max() > .01
    q = [BF.stab(x[24:]) for h in Z["x"] for x in h]
    print("f の144通りの真ん中", BF.r4(np.median(q), 3), "（第9部は0.84）")
    assert abs(np.median(q) - .84) < .006
    # 4つ一緒が第82部と同じになるか（1つの時刻だけ）
    rows, keep, F, fee = one(0)
    W = pd.read_csv(os.path.join(BF.OUT, "ways.csv"))
    a = pd.DataFrame(rows).query("組 == 'abcd'").sort_values("月").二〇一九年から.to_numpy()
    b = W[(W.始まり == 0) & (W.組 == "abcd")].sort_values("月").二〇一九年から.to_numpy()
    print("4つ一緒（始まり0）の12通りと第82部の差の最大", f"{np.abs(a - b).max():.1e}")
    assert np.abs(a - b).max() < 1e-3
    x = pd.DataFrame(fee)
    c = x[(x.費用 == 1.6) & (x.組 == "abcd")].二〇一九年から.to_numpy()
    print("費用の表で1.6pips の行と、本筋の差の最大", f"{np.abs(np.sort(c) - np.sort(a)).max():.1e}")
    assert np.abs(np.sort(c) - np.sort(a)).max() < 1e-9
    # 重さをつけた合計を、部品を使わずに数え直す（f の分）
    h, r, v5, v4, *_, f = keep[3]
    S = Z["v"][h, r]
    bad = max(abs(v5[i] - v4[i] - f[24 + i] / S[(24 + i) // 12]) for i in range(95))
    print("5つと4つの差が f ÷ ぶれ と同じか、差の最大", f"{bad:.1e}")
    assert bad < 1e-9


def run():
    G = load()
    OUT = os.path.join(BF.RES, "beat_first2")
    os.makedirs(OUT, exist_ok=True)
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in Q for x in q[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    F = np.array([x for q in Q for x in q[2]])
    assert np.isfinite(F).all() and np.isfinite(W[list(BF.NM_[:4])].to_numpy()).all()
    T = W.groupby("組", sort=False)[list(BF.NM_)].median()
    T["一位を超えた数"] = W.groupby("組").一位の窓.apply(lambda v: int((v > 1.27).sum()))
    T.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print("144通りの真ん中\n", T.round(2).to_string())
    f95 = np.quantile(F, .95, axis=0)
    print("でたらめ", len(F), "組の95%点（abcdf・f）", f95.round(2))
    m, r4 = T.loc["abcdf"], BF.r4
    cut = T.loc["abcdf 割り引き＋12月"].二〇一九年から
    ln = [("1. 1位と同じ物差しで1.27より上", r4(m.一位の窓), m.一位の窓 > 1.27),
          ("2. ★の決まり", f"2019年から{r4(m.二〇一九年から)}・2021〜23年{r4(m.二一から二三年)}・2024〜26年{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめの95%点{r4(f95[0])}", m.二〇一九年から >= 1 and m.二一から二三年 >= .5 and m.二四から二六年 >= .5 and m.費用2倍 >= .5 and m.二〇一九年から > f95[0]),
          ("3. 144通りの8割以上で1.27を超える", int(m.一位を超えた数), m.一位を超えた数 >= 116),
          ("4. 見ていないデータまで割り引き、2026年12月も足して1.0以上", r4(cut, 3), cut >= 1),
          ("5. 4つ一緒より0.1以上高い", f"{r4(m.二〇一九年から)} 対 {r4(T.loc['abcd'].二〇一九年から)}", m.二〇一九年から >= T.loc["abcd"].二〇一九年から + .1)]
    pd.DataFrame([dict(線=a, 数字=b, 判定="○" if c else "×") for a, b, c in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in ln:
        print(q)
    E = pd.DataFrame([x for q in Q for x in q[3]]).groupby(["組", "費用"], sort=False).median().round(3)
    E.to_csv(os.path.join(OUT, "fee.csv"))
    print("ドル円の往復の費用を変えた時\n", E.to_string())
    kp = [x for q in Q for x in q[1]]
    b, c, e = G["b"][0][84:][24:], G["c"][0][24:], G["e"][0][24:]
    C = np.median([np.corrcoef([a[24:], b, c, d[24:], f[24:], e]) for *_, a, d, f in kp], 0)
    C = pd.DataFrame(C, index=list("abcdfe"), columns=list("abcdfe")).round(2)
    C.to_csv(os.path.join(OUT, "corr.csv"))
    print("月ごとの相関\n", C.to_string())
    yr = pd.DataFrame({nm: [np.median([x[i][12 * y:12 * y + 12].sum() / x[i].std(ddof=1) for x in kp]) for y in range(8)] for nm, i in (("5つ一緒", 2), ("4つ一緒", 3))}, index=range(2019, 2027)).round(2)
    yr.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（月のぶれの何倍か）\n", yr.T.to_string())
    # 97.5万円：a は1R＝1%、b 0.3ロット、c 0.3ロット、f は一番小さい量
    u = 100 / BF.CAP
    Dp = G["c"][2]
    u1 = .1 * float(BF.L.full_hourly("GSPC").c.iloc[-1]) * BF.L.YEN / BF.CAP * 100
    cc, bb, ff = 2 * Dp.months(Dp.a, Dp.b, np.ones(len(Dp.a)))[24:] * u1, G["b"][0][84:][24:] * u, Z["yen"] * u
    rng, N = np.random.default_rng(830), 40000
    i, s = rng.integers(0, 144, N), rng.integers(24, 93, (N, 4))         # 2021年1月から、続いた3か月を4つ
    mm = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    A = np.array([2 * x[4][24:] for x in kp])
    R = []
    for lab, g in (("数えたまま", lambda q: 1.0), ("間の値", lambda q: (1 + G["cut"][q]) / 2)):
        low = lambda x, q: x - (1 - g(q)) * x[..., 24:].mean(-1, keepdims=True) if x.ndim > 1 else x - (1 - g(q)) * x[24:].mean()      # noqa: E731
        a_, b_, c_, f_ = low(A, "a"), low(bb, "b"), low(cc, "c"), low(ff, "f")
        base = a_[i[:, None], mm] + 3 * b_[mm] + 3 * c_[mm]
        for nm, y in (("a＋b 0.3＋c 0.3ロット", base), ("さらに f（一番小さい量）", base + f_[mm])):
            z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
            dd = (np.maximum.accumulate(q, 1) - q).max(1)
            R.append(dict(もうけ=lab, 回し方=nm, 一年の真ん中の円=round(np.median(z) * BF.CAP / 100, -2), 悪い方から5パーセントの円=round(np.quantile(z, .05) * BF.CAP / 100, -2), マイナスで終わる=r4(100 * (z < 0).mean(), 0), 落ち込み10パーセント超え=r4(100 * (dd > 10).mean(), 0)))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "year.csv"), index=False)
    print(R.to_string(index=False))


if __name__ == "__main__":
    dict(dip=dip, check=check, run=run)[CMD]()
