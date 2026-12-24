#!/usr/bin/env python3
"""国内の口座を2つ足して、3つの手法を一緒に回す（第91部、2026-12-24）。計画書 research/home_cfd.md。

使い方
  python3 -I -u -W ignore project/tools/hc_lab.py check|run|yen|real <bf_lab.py の9つの場所>      （real は後から足した確かめ：本当に注文できる量で回した時）
  python3 -I -u -W ignore project/tools/hc_lab.py six   <日足> <指数> <a144.npy>          6つの指数の押し目買い（第56部の道具をそのまま使う）
  python3 -I -u -W ignore project/tools/hc_lab.py clock <ck_lab.py の6つの場所>           時刻の総当たり（第55部の道具をそのまま使う）
"""
import glob
import lzma
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "home_cfd")
HOLD, VAN, FEE, NFK = .051, .079, .6, 84                                 # 国内 CFD の持つ費用、Vantage のスワップ、ドル円の往復、でたらめの数（始まりの時刻1つあたり）
DEC = dict(a=-.364, b=1800.0, c=.076)                                    # 2026年12月（第83部の値）
TIMES = (0, 1, 2, 3, 6, 9, 12)                                           # 日本時間9・10・11・12・15・18・21時
SETS = ("a", "b", "c", "ab", "ac", "bc", "abc", "n", "abn")              # n：S&P500 とナスダック100を半分ずつ


def load():
    global BF, L, r4, stab
    sys.argv = ["x", *ARG[:9], "x"]
    import bf_lab as BF                                                  # noqa: E402
    L, r4, stab = BF.L, BF.r4, BF.stab
    os.makedirs(OUT, exist_ok=True)


class Ix:
    """押し目買い B：日本時間 9＋hr 時に売買。1R＝日足の ATR(14)、1R＝0.5%（bf_lab.Dip と同じ形で、指数と時刻を選べる）"""
    def __init__(self, s="GSPC", hr=0):
        d = L.load(s)
        self.t, self.px = L.morning(s, hr)
        tr = L.trades(d, "B")
        m = L.shift(d, tr, self.t)
        z = (m[:, 1] < len(self.t)) & (m[:, 1] > m[:, 0]) & (d.index[tr[:, 0]] >= self.t[0])
        w = (d.close / L.atr(d)).to_numpy()
        self.a, self.b, self.w = m[z, 0], m[z, 1], w[tr[z, 0]]
        self.wd = (d.close / L.atr(d)).reindex(self.t.normalize() - pd.Timedelta(days=1), method="ffill").to_numpy()
        self.mi = np.asarray((self.t.year - 2017) * 12 + self.t.month - 1)
        self.dd = np.r_[0.0, np.diff(self.t.to_numpy()).astype("timedelta64[h]").astype(float) / 24]

    def months(self, a=None, b=None, w=None, mult=1.0, hold=HOLD):
        a, b, w = (self.a, self.b, self.w) if a is None else (a, b, w)
        v = np.zeros(BF.NM)
        for i, j, q in zip(a.tolist(), b.tolist(), w.tolist()):
            g = np.diff(self.px[i:j + 1]) / self.px[i] - hold * self.dd[i + 1:j + 1] / 365
            g[0] -= mult * L.COST
            m = self.mi[i + 1:j + 1]
            z = (m >= 0) & (m < BF.NM)
            np.add.at(v, m[z], q * g[z])
        return v * .5


def old(hold):
    """S&P500 を引けで売買、1990年1月から2026年11月までの月の成績（1R＝0.5%の%）"""
    d = L.load("GSPC")
    tr = L.trades(d, "B")
    tr = tr[d.index[tr[:, 0]].year >= 1990]
    w = (d.close / L.atr(d)).to_numpy()
    return .5 * L.monthly(d.close.to_numpy(), d.index.to_numpy(), tr, w[tr[:, 0]], swap=hold, y0=1990, nm=443)


def six_ratio(hold):
    import d6_lab as D6
    sw, L.SWAP = L.SWAP, hold
    v = {s: D6.one(s)[0][120:] for s in D6.SIX}
    L.SWAP = sw
    a, b = stab(sum(v.values()) / 6), stab((v["GSPC"] + v["NDX"]) / 2)
    return a / b, a, b


def ready():
    global G
    b1, b2, T, k, *_ = BF.leg_b()
    o, n = T[T.d < "2017"], T[T.d >= "2017"]
    G = dict(T=T, k=k, C=Ix(), N=Ix("NDX"), o=o.s.mean(), n=n.s.mean())
    q = sys.argv
    sys.argv = ["x", *ARG[:3], "x"]
    x, y, z = six_ratio(HOLD)
    sys.argv = q
    v = old(HOLD)
    f = stab(v[228:348]) / stab(v[348:])
    G["six"], G["span"] = (x, y, z), (f, stab(v[228:348]), stab(v[348:]))
    G["cut"] = dict(a=.64 / .94, c=float(np.clip(min(x, f), 0, 1)))
    G["cut"]["n"] = G["cut"]["c"]
    return G


def fee_b(q):
    return np.bincount(G["k"], (G["T"].rs - q) * 100, 204)[:203]


def cut_b(q):
    return float(np.clip((G["o"] - q) / (G["n"] - q), 0, 1))


def with_dec(X, S, keys, cut):
    """割り引いた後の95か月に、2026年12月を足す（第83部と同じ）"""
    v = BF.blend(X, S, keys, {k: -(1 - cut[k]) * X[k][BF.M0:].mean() for k in keys})
    return np.r_[v, sum(DEC[k] / S[k][9] for k in keys)]


FEES, HOLDS = (.2, .4, .6, .8, 1.0, 1.2, 1.6), (.039, .051, .079)


def one(h):
    P = BF.BL.pair(h)
    off = 84
    b1, b2 = fee_b(FEE), fee_b(2 * FEE)
    c, c2 = G["C"].months(), G["C"].months(mult=2.0)
    n, n2 = (c + G["N"].months()) / 2, (c2 + G["N"].months(mult=2.0)) / 2
    Sb, Sc, Sn = BF.trail(b1, off), BF.trail(c), BF.trail(n)
    grid = [(q, w, fee_b(q), G["C"].months(hold=w)) for q in FEES for w in HOLDS]
    rows, keep, thr = [], [], []
    for r in range(12):
        a1, a2, Sa = BF.rb(P, r)
        A1, A2 = dict(a=a1, b=b1[off:], c=c, n=n), dict(a=a2, b=b2[off:], c=c2, n=n2)
        S = dict(a=Sa, b=Sb, c=Sc, n=Sn)
        for q in SETS:
            rows.append(dict(始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(A1, S, q), BF.blend(A2, S, q))))))
        cut = dict(G["cut"], b=cut_b(FEE))
        for q in ("ab", "ac", "bc", "abc"):
            v = with_dec(A1, S, q, cut)
            rows.append(dict(始まり=h, 月=r + 1, 組=q + " 割り引き＋12月", **dict(zip(BF.NM_, [stab(v[BF.M1 - BF.M0:]), stab(v), stab(v[24:60]), stab(v[60:]), np.nan]))))
        for q, w, x, y in grid:
            A, Sq = dict(a=a1, b=x[off:], c=y), dict(a=Sa, b=BF.trail(x, off), c=BF.trail(y))
            v = with_dec(A, Sq, "abc", dict(G["cut"], b=cut_b(q)))
            m = BF.blend(A, Sq, "abc")
            thr.append(dict(ドル円の往復=q, 持つ費用=w, 一位の窓=stab(m[BF.M1 - BF.M0:]), 二〇一九年から=stab(m), 割り引き十二月=stab(v)))
        keep.append((h, r, BF.blend(A1, S, "abc"), a1))
    # でたらめ：a は設定を毎年くじで、b は向きをくじで、c は同じ回数・同じ長さで好きな日に
    rng, F = np.random.default_rng(9100 + h), []
    Rs, D, T = [R for _, R in P.values()], G["C"], G["T"]
    ln = D.b - D.a
    for _ in range(NFK):
        x, past = np.zeros(BF.NM), np.zeros((10, 24))
        for R in Rs:
            for y in range(2, 10):
                j = int(rng.integers(len(BF.BL.ST)))
                x[12 * y:12 * y + 12] += R[j, 12 * y:12 * y + 12]
                g = R[j, max(11, 12 * y - 24):12 * y]
                past[y, -len(g):] += g
        Sa = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
        g = np.bincount(G["k"], (T.raw.to_numpy() * rng.choice((-1, 1), len(T)) - FEE) * 100, 204)[:203]
        while True:                                                      # 2018年に1日も当たらず、2019年のぶれが出せない時だけ引き直す
            i = rng.integers(0, len(D.t) - ln.max() - 1, len(ln))
            z = D.months(i, i + ln, D.wd[i])
            if (BF.trail(z)[2:] > 0).all():
                break
        Y, S = dict(a=x, b=g[off:], c=z), dict(a=Sa, b=BF.trail(g, off), c=BF.trail(z))
        F.append(stab(BF.blend(Y, S, "abc")))
    return rows, keep, F, thr


def check():
    load()
    v = old(VAN)
    a = [stab(v[:120]), stab(v[120:228]), stab(v[228:348]), stab(v[348:]), stab(v)]
    W = pd.read_csv(os.path.join(RES, "dip_combo", "old.csv")).iloc[:5]["安定度"].to_numpy()
    print("1990年からの表（年7.9%）", [r4(x) for x in a], "　第14部", W.tolist())
    assert np.abs(np.array(a) - W).max() < .0051
    ready()
    print("割り引き：a", r4(G["cut"]["a"], 3), "　b", r4(cut_b(FEE), 3), "（第83部は0.404）　c は小さい方を使う（数字は run で出す）")
    assert abs(cut_b(FEE) - .404) < .001 and abs(cut_b(1.6) - .187) < .001
    D, c = BF.Dip(), G["C"]
    e = np.abs(D.months(D.a, D.b, D.w) - c.months(hold=VAN)).max()
    print("c：第82部の部品との差の最大", f"{e:.1e}")
    assert e < 1e-12 and abs(L.SWAP - VAN) < 1e-12
    # 生の値段から数え直す（部品を使わない）
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    px = {}
    for f in glob.glob(os.path.join(ARG[1], "h", "USA500IDXUSD_*.bi5")):
        z = np.frombuffer(lzma.decompress(open(f, "rb").read()), dt)
        for q in z[(z["t"] % 86400 == 0) & (z["v"] > 0)]:
            px[pd.Timestamp(f[-11:-4] + "-01") + pd.Timedelta(seconds=int(q["t"]))] = q["o"] / 1000
    tot, chk = 0.0, 0.0
    for i, j, w in zip(c.a, c.b, c.w):
        t0, t1 = c.t[i], c.t[j]
        if t1 >= pd.Timestamp("2026-12-01"):
            continue
        chk += .5 * w * (px[t1] / px[t0] - 1 - .0002 - HOLD * (t1 - t0).total_seconds() / 86400 / 365)
        tot += 1
    s = c.months().sum()
    print("S&P500 の", int(tot), "回を生の値段から：合計", r4(chk, 6), "　月の表の合計", r4(s, 6))
    assert abs(chk - s) < 1e-9
    # Vantage の費用にもどすと、第82部の「3つ一緒」と同じか（始まり0の12通り）
    W = pd.read_csv(os.path.join(RES, "beat_first", "ways.csv"))
    W = W[(W.始まり == 0) & (W.組 == "abc")].sort_values("月")
    P, bad = BF.BL.pair(0), 0.0
    x, y = fee_b(1.6), c.months(hold=VAN)
    for r in range(12):
        a1, _, Sa = BF.rb(P, r)
        m = BF.blend(dict(a=a1, b=x[84:], c=y), dict(a=Sa, b=BF.trail(x, 84), c=BF.trail(y)), "abc")
        bad = max(bad, abs(stab(m) - W.二〇一九年から.iloc[r]), abs(stab(m[BF.M1 - BF.M0:]) - W.一位の窓.iloc[r]))
    print("Vantage の費用にもどすと、第82部の3つ一緒との差の最大（始まり0）", f"{bad:.1e}")
    assert bad < 1e-4
    # わざと1か月ずらすと、合わないことも見る
    m = BF.blend(dict(a=a1, b=np.roll(x, 1)[84:], c=y), dict(a=Sa, b=BF.trail(x, 84), c=BF.trail(y)), "abc")
    assert abs(stab(m) - W.二〇一九年から.iloc[11]) > 1e-3
    q = six_ratio(VAN)
    print("6つの指数と2つの指数（年7.9%）", [r4(z, 3) for z in q[1:]], "（第56部は0.22と0.997）")
    assert abs(q[1] - .22) < .006 and abs(q[2] - .997) < .002


def fixed(v, v2):
    """2017年1月からの並び → 1位の窓・2019年から・2021〜23年・2024〜26年・費用2倍"""
    return BF.five(v[BF.M0:], v2[BF.M0:])


def run():
    load()
    ready()
    c, C = G["C"].months(), G["C"]
    a = fixed(c, C.months(mult=2.0))
    rng, F = np.random.default_rng(91), []
    i0, z = int(np.searchsorted(C.t.to_numpy(), np.datetime64("2019-01-01"))), C.a[C.t[C.a] >= pd.Timestamp("2019-01-01")]
    ln = (C.b - C.a)[-len(z):]
    for _ in range(2000):
        i = rng.integers(i0, len(C.t) - ln.max() - 1, len(ln))
        F.append(stab(C.months(i, i + ln, C.wd[i])[BF.M0:]))
    f1 = float(np.quantile(F, .95))
    v = old(HOLD)
    tm = [stab(Ix(hr=h).months()[BF.M0:]) for h in TIMES]
    print("c だけ（1回0.5%）", dict(zip(BF.NM_, [r4(x, 3) for x in a])), "　でたらめの95%点", r4(f1, 3))
    print("　売買の時刻7通り", dict(zip([9 + h for h in TIMES], [r4(x, 3) for x in tm])))
    H = [dict(持つ費用=w, 二〇一九年から=r4(stab(C.months(hold=w)[BF.M0:]), 3), 一位の窓=r4(stab(C.months(hold=w)[BF.M1:]), 3), 引け_1990年代=r4(stab(old(w)[:120]), 3), 引け_2000から08年=r4(stab(old(w)[120:228]), 3), 引け_2009から18年=r4(stab(old(w)[228:348]), 3),
              引け_2019年から=r4(stab(old(w)[348:]), 3), 引け_1990年から=r4(stab(old(w)), 3), 一年パーセント=r4(12 * C.months(hold=w)[BF.M0:].mean(), 2)) for w in (0.0, .039, .051, .079)]
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "hold.csv"), index=False)
    print(H.to_string(index=False))
    n = (c + G["N"].months()) / 2
    print("2つの指数（半分ずつ）", dict(zip(BF.NM_, [r4(x, 3) for x in fixed(n, (C.months(mult=2.0) + G["N"].months(mult=2.0)) / 2)])))
    print("c の割り引き：6つの指数 ÷ 2つ", [r4(x, 3) for x in G["six"]], "　2009〜18年 ÷ 2019年から", [r4(x, 3) for x in G["span"]], "→", r4(G["cut"]["c"], 3))
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in Q for x in q[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    F3 = np.array([x for q in Q for x in q[2]])
    assert np.isfinite(F3).all() and np.isfinite(W[list(BF.NM_[:4])].to_numpy()).all()
    T = W.groupby("組", sort=False)[list(BF.NM_)].median()
    T["一位を超えた数"] = W.groupby("組").一位の窓.apply(lambda v: int((v > 1.27).sum()))
    T.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print("144通りの真ん中\n", T.round(2).to_string())
    f3 = float(np.quantile(F3, .95))
    # b と c だけ、2010〜2016年
    u, w = fee_b(FEE)[:84], v[240:324]
    y = u / u.std(ddof=1) + w / w.std(ddof=1)
    M = T.loc["abc"]
    k = T.loc["abc 割り引き＋12月"].二〇一九年から
    star = lambda q, f: q[1] >= 1 and q[2] >= .5 and q[3] >= .5 and q[4] >= .5 and q[1] > f      # noqa: E731
    txt = lambda q, f: f"2019年から{r4(q[1])}・2021〜23年{r4(q[2])}・2024〜26年{r4(q[3])}・費用2倍{r4(q[4])}・でたらめの95%点{r4(f)}"      # noqa: E731
    m = M[list(BF.NM_)].tolist()
    ln = [("1. S&P500 だけ：1位と同じ窓で1.27より上", r4(a[0]), a[0] > 1.27),
          ("2. S&P500 だけ：★の決まり", txt(a, f1), star(a, f1)),
          ("3. S&P500 だけ：2009〜18年で0.5以上", r4(stab(v[228:348])), stab(v[228:348]) >= .5),
          ("4. S&P500 だけ：時刻7通りの平均が1.0以上", r4(np.mean(tm), 3), np.mean(tm) >= 1),
          ("5. 3つ一緒：1位と同じ窓で1.27より上、144通りのうち116以上", f"{r4(m[0])}、{int(M.一位を超えた数)}通り", m[0] > 1.27 and M.一位を超えた数 >= 116),
          ("6. 3つ一緒：★の決まり", txt(m, f3), star(m, f3)),
          ("7. 3つ一緒：見ていないデータまで割り引いて12月も足して1.0以上", r4(k, 3), k >= 1),
          ("8. 仲値の後と S&P500 だけ、2010〜2016年で0.5以上", f"{r4(stab(y))}（1つずつは{r4(stab(u))}と{r4(stab(w))}、相関{r4(np.corrcoef(u, w)[0, 1])}）", stab(y) >= .5)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if o else "×") for p, q, o in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for p, q, o in ln:
        print("○" if o else "×", p, "：", q)
    E = pd.DataFrame([x for q in Q for x in q[3]]).groupby(["持つ費用", "ドル円の往復"]).median().round(3)
    E.to_csv(os.path.join(OUT, "fee.csv"))
    print("費用を変えた時（3つ一緒、144通りの真ん中）\n", E.割り引き十二月.unstack(0).to_string(), "\n1位の窓\n", E.一位の窓.unstack(0).to_string())
    kp = [x for q in Q for x in q[1]]
    yr = pd.DataFrame({"3つ一緒": [np.median([x[2][12 * y:12 * y + 12].sum() / x[2].std(ddof=1) for x in kp]) for y in range(8)]}, index=range(2019, 2027)).round(2)
    yr.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（月のぶれの何倍か）", yr["3つ一緒"].to_dict())
    # 1位と同じ月を引いてくらべる（3か月の続きを14個）
    R1 = pd.read_csv(os.path.join(RES, "rank", "months.csv"), index_col=0)[BF.FIRST].to_numpy()
    w = np.stack([x[2][BF.M1 - BF.M0:] for x in kp])
    i, s = rng.integers(0, len(w), 20000), rng.integers(0, 40, (20000, 14))
    t = (s[:, :, None] + np.arange(3)).reshape(20000, 42)
    st = lambda v: v.mean(1) / v.std(1, ddof=1) * 12 ** .5               # noqa: E731
    print("同じ月を引いてくらべた時に、3つ一緒の方が1位より上：", r4(100 * (st(w[i[:, None], t]) > st(R1[t])).mean(), 1), "%")
    # 3つとも見ていない2015年8月〜2016年12月
    q = pd.read_csv(os.path.join(RES, "old_breakout", "trades.csv"))
    d = pd.to_datetime(q["日"])
    j = ((d.dt.year - 2015) * 12 + d.dt.month - 8).to_numpy()
    aa = np.bincount(j[j < 17], q.R.to_numpy()[j < 17], 17)
    X = [aa, fee_b(FEE)[67:84], v[307:324]]
    y = sum(x / x.std(ddof=1) for x in X)
    print("2015年8月〜2016年12月の17か月：3つ一緒", r4(stab(y)), "　1つずつ", [r4(stab(x)) for x in X])


def yen():
    load()
    ready()
    CAP, A = BF.CAP, np.load(ARG[2])                                     # 144通り × 119か月（2017年1月〜）、1R＝1% の%
    lot = lambda s: .1 * float(L.full_hourly(s).c.iloc[-1]) * L.YEN / CAP * 100      # noqa: E731  0.1枚の、資金に対する%（ナスダック100は0.1ロット＝ミニ1枚）
    flat = lambda D, s: 2 * D.months(D.a, D.b, np.ones(len(D.a))) * lot(s)      # noqa: E731
    c, n, b = flat(G["C"], "GSPC"), flat(G["N"], "NDX"), fee_b(FEE)[84:] / CAP * 100
    print("0.1枚の大きさ：S&P500", round(lot("GSPC") * CAP / 100), "円、ナスダック100ミニ0.1枚", round(lot("NDX") * CAP / 1000), "円")
    N, rng = 40000, np.random.default_rng(910)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, 4))
    m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    k = dict(a=G["cut"]["a"], b=cut_b(FEE), c=G["cut"]["c"])
    R = []
    for nm, x in (("見た成績のまま（2021年から）", dict(a=1.0, b=1.0, c=1.0)), ("見ていないデータまで割り引いた時", k)):
        sh = lambda v, f: v - (1 - f) * v[..., 48:119].mean(-1, keepdims=True)      # noqa: E731
        a_, b_, c_, n_ = sh(A, x["a"])[i[:, None], m], sh(b, x["b"])[m], sh(c, x["c"])[m], sh(n, x["c"])[m]
        for lab, y in (("オススメの形だけ（1R＝1%）", a_), ("＋仲値の後 3万通貨", a_ + 3 * b_), ("＋S&P500 0.3枚", a_ + 3 * c_), ("＋仲値の後 3万通貨＋S&P500 0.3枚", a_ + 3 * b_ + 3 * c_), ("＋仲値の後 5万通貨＋S&P500 0.3枚", a_ + 5 * b_ + 3 * c_),
                       ("＋仲値の後 3万通貨＋S&P500 0.2枚＋ナスダック100ミニ0.3枚", a_ + 3 * b_ + 2 * c_ + .3 * n_), ("仲値の後 3万通貨＋S&P500 0.3枚（暗号資産なし）", 3 * b_ + 3 * c_)):
            z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
            dd = (np.maximum.accumulate(q, 1) - q).max(1)
            R.append(dict(数え方=nm, 回し方=lab, 一年の真ん中の円=round(np.median(z) * CAP / 100, -2), 悪い方から5パーセントの円=round(np.quantile(z, .05) * CAP / 100, -2), マイナスで終わる=r4(100 * (z < 0).mean(), 0), 落ち込みの真ん中の円=round(np.median(dd) * CAP / 100, -2)))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "yen.csv"), index=False)
    print(R.to_string(index=False))


def real():
    """後から足した確かめ（判定は変えない）：97.5万円で本当に注文できる量のまま、同じ物差しで見る。144通りの真ん中"""
    load()
    ready()
    CAP, A = BF.CAP, np.load(ARG[2])
    u = .1 * float(L.full_hourly("GSPC").c.iloc[-1]) * L.YEN / CAP * 100
    C, one_ = G["C"], np.ones(len(G["C"].a))
    B = {q: fee_b(q)[84:] / CAP * 100 for q in (FEE, 2 * FEE, 1.0, 1.6)}
    Cc = {(w, m): 2 * C.months(C.a, C.b, one_, mult=m, hold=w) * u for w in (HOLD, VAN) for m in (1.0, 2.0)}
    k, k7 = dict(a=G["cut"]["a"], c=G["cut"]["c"]), .22
    R = []
    WAY = [("a だけ", 1, 0, FEE, 0, HOLD), ("a＋b 3万通貨（国内FX）", 1, 3, FEE, 0, HOLD), ("a＋b 3万通貨（国内FX）＋c 0.3枚（国内CFD）", 1, 3, FEE, 3, HOLD), ("a＋b 3万通貨（国内FX）＋c 0.3ロット（Vantage）", 1, 3, FEE, 3, VAN),
           ("a＋b 5万通貨（国内FX）＋c 0.3枚（国内CFD）", 1, 5, FEE, 3, HOLD), ("a＋b 5万通貨（国内FX）＋c 0.3ロット（Vantage）", 1, 5, FEE, 3, VAN), ("a を半分（1R＝0.5%）＋b 3万通貨（国内FX）＋c 0.3枚（国内CFD）", .5, 3, FEE, 3, HOLD),
           ("a を半分（1R＝0.5%）＋b 3万通貨（国内FX）＋c 0.3ロット（Vantage）", .5, 3, FEE, 3, VAN), ("a＋b 3万通貨（国内FX、1.0pips）＋c 0.3枚（国内CFD）", 1, 3, 1.0, 3, HOLD), ("a＋b 0.3ロット＋c 0.3ロット（全部 Vantage）", 1, 3, 1.6, 3, VAN)]
    for nm, la, lb, fee, lc, w in WAY:
        b, c = B[fee][BF.M0:BF.NM], Cc[w, 1.0][BF.M0:]
        V = la * A[:, BF.M0:] + lb * b + lc * c
        cc = k["c"] if w == HOLD else k7
        D = la * (A[:, BF.M0:] - (1 - k["a"]) * A[:, BF.M0:].mean(1, keepdims=True)) + lb * (b - (1 - cut_b(fee)) * b.mean()) + lc * (c - (1 - cc) * c.mean())
        dec = la * 2 * DEC["a"] + (lb * DEC["b"] + lc * 200) / CAP * 100      # 2026年12月：a は1R＝1%に直す。S&P500 は0.1ロットで+200円
        D = np.c_[D, np.full(len(D), dec)]
        md = lambda X: r4(np.median([stab(x) for x in X]), 2)            # noqa: E731
        R.append(dict(回し方=nm, 一位の窓=md(V[:, 53:]), 一位を超えた数=int(sum(stab(x) > 1.27 for x in V[:, 53:])), 二〇一九年から=md(V), 二一から二三年=md(V[:, 24:60]), 二四から二六年=md(V[:, 60:]), 割り引き十二月=md(D), 一年の円_割り引き=round(12 * np.median(D[:, :95].mean(1)) * CAP / 100, -2)))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "real.csv"), index=False)
    print(R.to_string(index=False))
    E = np.median([stab(x) for x in A[:, BF.M0:]])
    assert abs(E - .94) < .01                                            # a だけは、今までの見込み（0.94）と同じはず


def six():
    sys.argv = ["x", *ARG[:3], "run"]
    import d6_lab as D6
    D6.L.SWAP = HOLD
    D6.OUT = os.path.join(OUT, "six")
    D6.run()


def clock():
    sys.argv = ["x", *ARG[:6], "x"]
    import ck_lab as CK
    CK.SWAP = HOLD / 365 * 1.4
    old_ = {k: v[6] for k, v in CK.OR.MK.items()}
    for k, v in CK.OR.MK.items():
        CK.OR.MK[k] = v[:6] + (v[6] / 2,) + v[7:]
    print("往復の費用の置き換え", old_, "→", {k: v[6] for k, v in CK.OR.MK.items()})
    CK.OUT = os.path.join(OUT, "clock")
    CK.run()


if __name__ == "__main__":
    dict(check=check, run=run, yen=yen, real=real, six=six, clock=clock)[CMD]()
