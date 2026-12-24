#!/usr/bin/env python3
"""国内FXの狭いスプレッドで、仲値を往復で取る（第90部、2026-12-24）。計画書 research/home_fx.md。

使い方：python3 -I -W ignore project/tools/hx_lab.py <mx_lab.py の7つの場所> check|run
　　　　python3 -I -W ignore project/tools/hx_lab.py <同じ7つの場所> more <12銘柄の1時間足> <cache_bw>
　　　　python3 -I -W ignore project/tools/hx_lab.py <同じ7つの場所> others <ユーロなどの時間足> <ドル円の時間足> <暗号> <金> <時間足> <1分足> <レンジ通貨の日足>
"""
import datetime as dt
import itertools
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_A, CMD, REST = sys.argv[:8], sys.argv[8], sys.argv[9:]
sys.argv = _A + ["x"]
import mx_lab as MX                                                      # noqa: E402

AF = MX.AF
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "home_fx")
FEES, FEE, STOP, SLIP, N0 = (0.2, 0.6, 1.0, 1.2, 1.6), 0.6, 30.0, 2.0, 203     # 月は2010年1月から2026年11月まで
FIRST = "MIX-ETH-RB2LSH|見た値"


def stab(v):
    v = np.asarray(v, float)
    return v.mean() / v.std(ddof=1) * 12 ** .5


def tval(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * len(x) ** .5


class Days:
    """ゴトー日の1分足（9時から130分）。o：始値（取引のない分は直前の終値）、h・l：高値・安値（ない分は NaN）、a：その1分の平均"""
    def __init__(self):
        T, W = MX.trades(), 130
        self.T, self.d = T, pd.DatetimeIndex(T.d)
        o, h, l, a = [], [], [], []
        for t in T.d:
            p = os.path.join(MX.OLD if t.year <= 2016 else _A[5], f"USDJPY_{t.date()}.bi5")
            x = np.frombuffer(lzma.decompress(open(p, "rb").read()), AF.G.DT)
            x = x[(x["v"] > 0) & (x["t"] < W * 60)]
            k = x["t"].astype(int) // 60
            q = {n: np.full(W, np.nan) for n in "ohlc"}
            for n in "ohlc":
                q[n][k] = x[n] / 1000
            last = pd.Series(q["c"]).ffill().shift(1).to_numpy()
            m = (q["o"] + q["h"] + q["l"] + q["c"]) / 4
            o.append(np.where(np.isfinite(q["o"]), q["o"], last))
            h.append(q["h"])
            l.append(q["l"])
            a.append(np.where(np.isfinite(m), m, last))
        self.o, self.h, self.l, self.a = (np.array(z) for z in (o, h, l, a))
        self.k = np.asarray((self.d.year - 2010) * 12 + self.d.month - 1)

    def leg(self, s, a, b, stop=True, how="o"):
        """s：+1 買い・−1 売り。a 分に入り b 分に閉じる。pips（費用の前、その時の値段のまま）"""
        px = dict(o=(self.o, self.o), a=(self.a, self.a), w=(self.l, self.h) if s < 0 else (self.h, self.l))[how]      # w：その1分でいちばん不利な値段
        fill = lambda z, i: np.where(np.isfinite(z[:, i]), z[:, i], self.o[:, i])      # noqa: E731
        e, x = fill(px[0], a), fill(px[1], b)
        g = 100 * s * (x - e)
        if not stop:
            return g
        z = 100 * (np.nanmax(self.h[:, a:b], 1) - e) if s < 0 else 100 * (e - np.nanmin(self.l[:, a:b], 1))
        return np.where(z >= STOP, -STOP - SLIP, g)

    def month(self, g, fee):
        ok = np.isfinite(g)
        return np.bincount(self.k[ok], (g[ok] - fee) * 100, 204)[:N0]    # 0.1ロットの円


def five(m, m2=None):
    """月の成績（2010年1月から）→ 1位の窓・2019年から・2021〜23年・2024〜26年・費用2倍・2010〜2016年"""
    return dict(一位の窓=stab(m[161:]), 二〇一九年から=stab(m[108:]), 二一から二三年=stab(m[132:168]), 二四から二六年=stab(m[168:]), 費用2倍=stab(m2[108:]) if m2 is not None else np.nan, 二〇一〇から一六年=stab(m[:84]))


def fakes(D, g, fee, n=2000, seed=90):
    """1回ごとに向きをコインで決める。2019年からと1位の窓の安定度"""
    rng = np.random.default_rng(seed)
    X = np.zeros((len(g), N0))
    ok = np.isfinite(g) & (D.k < N0)
    X[np.flatnonzero(ok), D.k[ok]] = 1
    C = rng.choice((-1.0, 1.0), (n, len(g)))
    M = (C * np.nan_to_num(g) - fee) @ X
    st = lambda v: v.mean(1) / v.std(1, ddof=1) * 12 ** .5               # noqa: E731
    return st(M[:, 108:]), st(M[:, 161:])


def check():
    D = Days()
    print("ゴトー日", len(D.d), D.d[0].date(), "〜", D.d[-1].date(), "　9時・9時54分・10時20分に取引がなかった日", [int((~np.isfinite(D.h[:, i])).sum()) for i in (0, 54, 80)])
    # 第82部の「後の売り」と同じか
    P = []
    for md in (MX.OLD, _A[5]):
        AF.MD = md
        q = [t.date() for t in D.d if (t.year <= 2016) == (md == MX.OLD)]
        p, _ = AF.load(q)
        P.append(p[:, :130])
    P = np.concatenate(P)
    w = np.isfinite(P[:, 54]) & np.isfinite(P[:, 80])
    print("第25部の読み方との差の最大", f"{np.nanmax(np.abs(P[w][:, [54, 80]] - D.o[w][:, [54, 80]])):.1e}")
    assert np.nanmax(np.abs(P[w][:, [54, 80]] - D.o[w][:, [54, 80]])) < 1e-9
    m1, m2 = D.month(D.leg(-1, 54, 80), 1.6), D.month(D.leg(-1, 54, 80), 3.2)
    f = five(m1, m2)
    print("後の売り、1.6pips、いつも同じロット：", {k: r4(v, 3) for k, v in f.items()})
    # 第83部の表は、毎年1月に「直前24か月のぶれ」で量をそろえ直した時の数字。同じことをすると一致するか
    for fee, a1, a2 in ((1.6, 1.897, 1.414), (.6, 2.414, 2.035)):
        v = D.month(D.leg(-1, 54, 80), fee)
        u = np.concatenate([v[12 * y:12 * y + 12] / v[12 * y - 24:12 * y].std(ddof=1) for y in range(9, 17)])
        print("　量を毎年そろえ直すと", fee, "pips：1位の窓", r4(stab(u[53:]), 3), "・2019年から", r4(stab(u), 3), "（第83部の表は", a1, "・", a2, "）")
        assert abs(stab(u[53:]) - a1) < .002 and abs(stab(u) - a2) < .002
    # 部品を使わない数え直し：前の買いを、1日ずつ、生の記録から
    bad = n = hit = 0
    g = D.leg(1, 0, 54)
    for i in range(0, len(D.d), 5):
        t = D.d[i]
        raw = lzma.decompress(open(os.path.join(MX.OLD if t.year <= 2016 else _A[5], f"USDJPY_{t.date()}.bi5"), "rb").read())
        e = x = None
        out = None
        for j in range(0, len(raw), 24):
            s, o, c, lo = (int.from_bytes(raw[j + z:j + z + 4], "big") for z in (0, 4, 8, 12))
            if raw[j + 20:j + 24] == b"\0\0\0\0" or s > 54 * 60:
                continue
            if s == 0:
                e = o
            if s == 54 * 60:
                x = o
            if e and s < 54 * 60 and out is None and lo <= e - 300:
                out = -32.0
        if e is None or x is None:
            continue
        v = out if out is not None else (x - e) / 10
        n += 1
        hit += out is not None
        bad += abs(v - g[i]) > 1e-6
    print("前の買いの数え直し", n, "日（うち損切り", hit, "日）、違い", bad)
    assert bad == 0 and n > 200
    # でたらめの作り：向きを全部そのままにすると、本物と同じになる
    g = D.leg(-1, 54, 80)
    X = five(D.month(g, FEE))["二〇一九年から"]
    a, b = fakes(D, g, FEE, 400)
    print("でたらめの真ん中（費用の分だけマイナス）", r4(np.median(a)), "　95%点", r4(np.quantile(a, .95)), "　本物", r4(X))
    assert -1.5 < np.median(a) < .2


def run():
    os.makedirs(OUT, exist_ok=True)
    D = Days()
    S, B = D.leg(-1, 54, 80), D.leg(1, 0, 54)
    F = {"後の売り": S, "前の買い": B}
    R, Y = [], []
    for nm, g in F.items():
        for fee in FEES:
            R.append(dict(形=nm, 費用=fee, 回数=int(np.isfinite(g).sum()), 一回の平均=r4(np.nanmean(g) - fee), **{k: r4(v, 3) for k, v in five(D.month(g, fee), D.month(g, 2 * fee)).items()}))
    for fee in FEES:
        m, m2 = D.month(S, fee) + D.month(B, fee), D.month(S, 2 * fee) + D.month(B, 2 * fee)
        R.append(dict(形="往復", 費用=fee, 回数=2 * len(S), 一回の平均=r4(np.nanmean(np.r_[S, B]) - fee), **{k: r4(v, 3) for k, v in five(m, m2).items()}))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "fees.csv"), index=False)
    print(R.to_string(index=False))
    for y in range(2010, 2027):
        q = D.d.year == y
        Y.append(dict(年=y, 回数=int(q.sum()), 後の売り_費用の前=r4(np.nanmean(S[q])), 後の売り_費用の後=r4(np.nanmean(S[q]) - FEE), 前の買い_費用の前=r4(np.nanmean(B[q])), 前の買い_費用の後=r4(np.nanmean(B[q]) - FEE)))
    Y = pd.DataFrame(Y)
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    # 注文のずれ
    L = []
    for nm, s, a, b in (("後の売り", -1, 54, 80), ("前の買い", 1, 0, 54)):
        for lab, da, how in (("ちょうど", 0, "o"), ("1分遅れ", 1, "o"), ("2分遅れ", 2, "o"), ("その1分の平均", 0, "a"), ("その1分でいちばん不利な値段", 0, "w")):
            g = D.leg(s, a + da, b + da, how=how)
            L.append(dict(形=nm, ずれ=lab, 一回の平均=r4(np.nanmean(g) - FEE), **{k: r4(v, 3) for k, v in five(D.month(g, FEE), D.month(g, 2 * FEE)).items()}))
    L = pd.DataFrame(L)
    L.to_csv(os.path.join(OUT, "late.csv"), index=False)
    print(L.to_string(index=False))
    # 近い時刻
    E = []
    for a, b in itertools.product((53, 54, 55, 56, 57), (70, 75, 80, 90, 105)):
        E.append(dict(形="後の売り", 入る=f"9時{a}分", 出る=f"{9 + b // 60}時{b % 60:02d}分", 二〇一九年から=r4(five(D.month(D.leg(-1, a, b), FEE))["二〇一九年から"], 3), 二〇一〇から一六年=r4(five(D.month(D.leg(-1, a, b), FEE))["二〇一〇から一六年"], 3)))
    for a, b in itertools.product((0, 5, 10, 15, 30), (50, 52, 53, 54, 55)):
        E.append(dict(形="前の買い", 入る=f"9時{a:02d}分", 出る=f"9時{b}分", 二〇一九年から=r4(five(D.month(D.leg(1, a, b), FEE))["二〇一九年から"], 3), 二〇一〇から一六年=r4(five(D.month(D.leg(1, a, b), FEE))["二〇一〇から一六年"], 3)))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(E.groupby("形")[["二〇一九年から", "二〇一〇から一六年"]].median().to_string())
    # 線
    g_ = lambda nm, fee=FEE: R[(R.形 == nm) & (R.費用 == fee)].iloc[0]   # noqa: E731
    s, b, w = g_("後の売り"), g_("前の買い"), g_("往復")
    fs, fb = fakes(D, S, FEE), fakes(D, B, FEE)
    star = lambda q, f: bool(q.二〇一九年から >= 1 and q.二一から二三年 >= .5 and q.二四から二六年 >= .5 and q.費用2倍 >= .5 and q.二〇一九年から > np.quantile(f, .95))      # noqa: E731
    lt = L[(L.形 == "後の売り") & L.ずれ.isin(["1分遅れ", "2分遅れ", "その1分の平均"])]
    old = B[D.d.year <= 2016]
    txt = lambda q, f: f"2019年から{r4(q.二〇一九年から)}・2021〜23年{r4(q.二一から二三年)}・2024〜26年{r4(q.二四から二六年)}・費用2倍{r4(q.費用2倍)}・でたらめの95%点{r4(np.quantile(f, .95))}"      # noqa: E731
    Z = [("1. 後の売り：1位と同じ物差しで1.27より上", r4(s.一位の窓), s.一位の窓 > 1.27),
         ("2. 後の売り：★の決まり", txt(s, fs[0]), star(s, fs[0])),
         ("3. 後の売り：2010〜2016年で0.5以上", r4(s.二〇一〇から一六年), s.二〇一〇から一六年 >= .5),
         ("4. 後の売り：注文のずれ3つとも1.0以上", "・".join(f"{x.ずれ}{r4(x.二〇一九年から)}" for x in lt.itertuples()), bool((lt.二〇一九年から >= 1).all())),
         ("5. 前の買い：2010〜2016年の費用の前がプラス、t 2以上", f"{r4(old.mean())}pips、t {r4(tval(old))}", old.mean() > 0 and tval(old) >= 2),
         ("6. 前の買い：★の決まり", txt(b, fb[0]) + ("（△の線は○）" if b.二〇一九年から >= .5 and b.費用2倍 >= 0 else "（△にも届かない）"), star(b, fb[0])),
         ("7. 往復：後の売りだけより0.1以上良い", f"2019年から{r4(w.二〇一九年から)} 対 {r4(s.二〇一九年から)}・1位の窓{r4(w.一位の窓)} 対 {r4(s.一位の窓)}", w.二〇一九年から >= s.二〇一九年から + .1 and w.一位の窓 >= s.一位の窓 + .1)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if v else "×") for p, q, v in Z]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in Z:
        print("○" if q[2] else "×", q[0], "：", q[1])
    # 1位と、同じ月を引いてくらべる（3か月の続きを14個）
    M = pd.read_csv(os.path.join(RES, "rank", "months.csv"), index_col=0)[FIRST].to_numpy()
    v = D.month(S, FEE)[161:]
    assert len(v) == len(M)
    rng = np.random.default_rng(90)
    t = (rng.integers(0, 40, (20000, 14))[:, :, None] + np.arange(3)).reshape(20000, 42)
    st = lambda x: x.mean(1) / x.std(1, ddof=1) * 12 ** .5               # noqa: E731
    print("同じ月を引いてくらべた時に、後の売りの方が1位より上：", r4(100 * (st(v[t]) > st(M[t])).mean(), 1), "%　月の動きの相関", r4(np.corrcoef(v, M)[0, 1]))
    # 0.1ロット（1万通貨）の、いちばん深い落ち込み
    for nm, g in F.items():
        q = np.cumsum(np.nan_to_num(g - FEE)[D.d.year >= 2010])
        print(nm, "：2010年からの落ち込みの最大", r4((np.maximum.accumulate(np.r_[0, q]) - np.r_[0, q]).max(), 0), "pips　損切り", int((g == -32).sum()), "回")


def others():
    """B：ほかの為替の形を、国内の費用で。元の道具をそのまま使い、費用だけ置き換える"""
    fx, uj, sc, gold, h1, m1, rng = REST
    PIP = {"EURUSD": .7e-4, "GBPUSD": 1.4e-4, "AUDUSD": .8e-4, "USDJPY": .6e-2}
    sys.argv = ["x", fx, uj, "x", sc, gold, h1, m1]
    import fs_lab as FS
    import fc_lab as FC
    old = {k: v[2] for k, v in FS.MK.items()}
    for k in PIP:
        FS.MK[k] = FS.MK[k][:2] + (PIP[k],) + FS.MK[k][3:]
    FC.PIP.update(PIP)
    print("費用の置き換え", old, "→", PIP)
    for m, nm in ((FC, "clock"), (FS, "fixings")):
        m.OUT = os.path.join(OUT, nm)
        print("=====", nm)
        m.run()
    sys.argv = ["x", fx, uj, rng, "x"]
    import fp_lab as FP
    assert FP.FS is FS and FP.FS.MK["USDJPY"][2] == .6e-2
    FP.OUT = os.path.join(OUT, "popular")
    print("===== popular")
    FP.run()


def more():
    """後から足した表（判定は変えない）：97.5万円の1年。オススメの形と S&P500 の押し目買いは第82部と同じ数え方"""
    sys.argv = _A + REST[:2] + ["x"]
    import bf_lab as BF
    D, CAP, L = Days(), BF.CAP, BF.L
    A = np.load(_A[3])                                                   # 144通り × 119か月（2017年1月〜）、1R＝1% の%
    P, u = BF.Dip(), .1 * float(L.full_hourly("GSPC").c.iloc[-1]) * L.YEN / CAP * 100
    c = 2 * P.months(P.a, P.b, np.ones(len(P.a))) * u * 3                # 0.3ロット
    g = D.leg(-1, 54, 80)
    b = {fee: D.month(g, fee) / CAP * 100 for fee in (.6, 1.6)}          # 0.1ロット（1万通貨）、2010年1月から
    N, rng = 40000, np.random.default_rng(900)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, 4))
    m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)      # 2021年1月〜2026年11月の、続いた3か月を4つ
    so = rng.integers(0, 82, (N, 4))
    mo = np.concatenate([np.stack([so[:, j] + q for q in range(3)], 1) for j in range(4)], 1)    # 静かな年：2010〜2016年
    R = []

    def put(nm, y):
        z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
        dd = (np.maximum.accumulate(q, 1) - q).max(1)
        R.append(dict(回し方=nm, 一年の真ん中の円=round(np.median(z) * CAP / 100, -2), 悪い方から5パーセントの円=round(np.quantile(z, .05) * CAP / 100, -2), マイナスで終わる=r4(100 * (z < 0).mean(), 0), 落ち込みの真ん中の円=round(np.median(dd) * CAP / 100, -2), 落ち込みの悪い方から5パーセントの円=round(np.quantile(dd, .95) * CAP / 100, -2)))

    a_ = A[i[:, None], m]
    put("オススメの形だけ（1R＝1%）", a_)
    for lot in (3, 5, 10):
        put(f"後の売りだけ、国内 {lot}万通貨", lot * b[.6][84 + m])
        put(f"　同じ、静かな年（2010〜2016年）だけから引いた時", lot * b[.6][mo])
    put("後の売りだけ、Vantage 3万通貨（1.6pips）", 3 * b[1.6][84 + m])
    for lot, fee, w in ((3, 1.6, "Vantage 3万通貨"), (3, .6, "国内 3万通貨"), (5, .6, "国内 5万通貨"), (10, .6, "国内 10万通貨")):
        put(f"オススメの形＋後の売り（{w}）", a_ + lot * b[fee][84 + m])
    for lot, fee, w in ((3, 1.6, "Vantage 3万通貨"), (3, .6, "国内 3万通貨"), (5, .6, "国内 5万通貨")):
        put(f"オススメの形＋後の売り（{w}）＋S&P500 0.3ロット", a_ + lot * b[fee][84 + m] + c[m])
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "yen.csv"), index=False)
    print(R.to_string(index=False))
    # 費用がいくつまでなら、1位の1.27より上・★の決まりを通るか
    lim = lambda f: max(x for x in np.arange(0, 6, .1) if f(x))          # noqa: E731
    fv = lambda x: five(D.month(g, x), D.month(g, 2 * x))                # noqa: E731
    print("1位の窓で1.27より上なのは往復", r4(lim(lambda x: fv(x)["一位の窓"] > 1.27), 1), "pips まで　★の決まりは", r4(lim(lambda x: fv(x)["二〇一九年から"] >= 1 and fv(x)["費用2倍"] >= .5), 1), "pips まで　2010〜2016年で0.5以上は", r4(lim(lambda x: fv(x)["二〇一〇から一六年"] >= .5), 1), "pips まで")
    k = D.d.year >= 2010
    q = np.nan_to_num(g - FEE)[k]
    e = np.cumsum(q)
    j = int(np.argmax(np.maximum.accumulate(e) - e))
    z = int(np.argmax(e[:j + 1]))
    print("いちばん深い落ち込み", r4(e[z] - e[j], 0), "pips：", D.d[k][z].date(), "→", D.d[k][j].date(), "　続けて負けた最大", max(len(x) for x in "".join("1" if v < 0 else "0" for v in q).split("0")), "回　勝率", r4(100 * (q > 0).mean(), 0), "%")
    print("必要な証拠金（25倍、161.53円）：3万通貨", round(30000 * 161.53 / 25), "円、5万通貨", round(50000 * 161.53 / 25), "円、10万通貨", round(100000 * 161.53 / 25), "円")


if __name__ == "__main__":
    dict(check=check, run=run, others=others, more=more)[CMD]()
