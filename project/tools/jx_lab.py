#!/usr/bin/env python3
"""オススメの形を、国内の暗号資産レバレッジの費用で数え直す（第93部、2026-12-24）。計画書 research/home_crypto.md。

使い方：python3 -I -u -W ignore project/tools/jx_lab.py check|run|combo|more <ドル円の時間足> <bf_lab.py の9つの場所>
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
CMD, UJ, NINE = sys.argv[1], sys.argv[2], sys.argv[3:12]
sys.argv = ["x", NINE[8], "x"]
import bo_lab as BL                                                      # noqa: E402

r4, stab, COINS, ST, NM, M0, M1 = BL.r4, BL.stab, BL.COINS, BL.ST, BL.NM, BL.M0, 77
OUT = os.path.join(HERE, "..", "research", "home_crypto")
# 費用の組：往復（スプレッド＋すべり）、1日の費用（買い・売り）、朝何時に付くか（None はニューヨークの17時）
VAN = dict(c=dict(BTC=.000535, ETH=.001714), buy=dict(BTC=.2549 / 365, ETH=.3549 / 365), sell=0.0, roll=None)
HOME = dict(c=dict(BTC=.0005, ETH=.0008), buy=dict(BTC=.0004, ETH=.0004), sell=.0004, roll=21)      # 日本時間6時＝世界標準時21時
_USD = {}


def usdjpy():
    """ドル円の1時間足の始値を、15分ごとにまっすぐつないだもの。週末は金曜の終わりのまま"""
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    T, O = [], []
    for f in sorted(glob.glob(os.path.join(UJ, "USDJPY_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), dt)
        a = a[a["v"] > 0]
        T.append(pd.Timestamp(f[-11:-4] + "-01").value // 10**9 + a["t"].astype(np.int64))
        O.append(a["o"] / 1e3)
    return np.concatenate(T), np.concatenate(O)


def yen(on=True):
    """BL.grid を、円に直した15分足に差しかえる（on=False で元のドル建てに戻す）"""
    for a in COINS:
        if a not in _USD:
            BL._G.pop(a, None)
            _USD[a] = BL.grid(a)
        BL._G[a] = _USD[a]
    if not on:
        return
    t, p = usdjpy()
    for a in COINS:
        ix, o, h, l, c = _USD[a]
        s = ix.as_unit("s").asi8
        x = np.interp(np.r_[s, s[-1] + 900], t, p)
        x0, x1 = x[:-1], x[1:]
        O, C = o * x0, c * x1
        BL._G[a] = (ix, O, np.maximum(h * (x0 + x1) / 2, np.maximum(O, C)), np.minimum(l * (x0 + x1) / 2, np.minimum(O, C)), C)


def shut(D):
    """土曜の朝9〜11時（世界標準時の土曜0〜2時）に当たる15分足"""
    t0 = D.t.as_unit("s").asi8[:, None] + 900 * np.arange(96)[None, :]
    w = (t0 // 86400 + 3) % 7                                            # 0が月曜
    return (w == 5) & (t0 % 86400 < 7200)


def fills(D, st, B=None):
    """入った足の番号（入らなければ999）と、入った値段。B：約定しない足"""
    z, g = D.ok(st)
    s = st[2]
    with np.errstate(invalid="ignore"):
        hit = (D.H >= g[:, None]) if s > 0 else (D.L <= g[:, None])
    if B is None:
        return np.where(z & hit.any(1), hit.argmax(1), 999), g
    raw = hit.any(1) & z
    hit &= ~B
    j = np.where(z & hit.any(1), hit.argmax(1), 999)
    e = g.copy()
    for i in np.where(raw & B.any(1))[0]:                                # メンテナンスのある日：明けた足の始値が線を越えていたら、その値段で入る
        k = int(np.where(B[i])[0][-1]) + 1
        if k < 96 and j[i] >= k and s * (D.O[i, k] - g[i]) >= 0:
            j[i], e[i] = k, D.O[i, k]
    return j, e


class Book:
    """始まりが h 時と h+12 時の2つの回。W：費用の組、rest：土曜のメンテナンスを入れるか"""
    def __init__(self, h, W, rest=False, mult=1.0):
        self.W, self.S = W, {}
        for s in (h, h + 12):
            DD = {a: BL.Day(a, s) for a in COINS}
            B = {a: shut(DD[a]) if rest else None for a in COINS}
            if W["roll"] is not None:
                for D in DD.values():
                    D.roll = np.full(len(D.o), ((W["roll"] - s) % 24) * 4)
            self.S[s] = (DD, B, sum(self.table(DD[a], a, B[a]) for a in COINS))

    def day(self, a, s):
        return self.W["buy"][a] if s > 0 else self.W["sell"]

    def table(self, D, a, B):
        """288通りの月の R（選ぶためだけ。1日の費用は毎回1日分）"""
        R = np.zeros((len(ST), NM))
        for j, st in enumerate(ST):
            if B is None:
                z, e = D.ok(st)
                with np.errstate(invalid="ignore"):
                    i = np.where(z & ((D.h >= e) if st[2] > 0 else (D.l <= e)))[0]
            else:
                k, e = fills(D, st, B)
                i = np.where(k < 96)[0]
            r = (st[2] * (D.c[i] - e[i]) - (self.W["c"][a] + self.day(a, st[2])) * e[i]) / D.atr[i] * .25
            R[j] = np.bincount(D.m[i], r, NM)[:NM]
        return R

    def trades(self, r, mult=1.0):
        out = []
        for s, (DD, B, R) in self.S.items():
            for b0, b1, st in BL.picks(R, r):
                if st is None:
                    continue
                for a in COINS:
                    D = DD[a]
                    j, e = fills(D, st, B[a])
                    i = np.where((j < 96) & (D.m >= b0) & (D.m < b1))[0]
                    gross = st[2] * (D.c[i] - e[i]) / D.atr[i]
                    fee = self.W["c"][a] * e[i] / D.atr[i]
                    hold = np.where(j[i] <= D.roll[i], self.day(a, st[2]) * e[i] / D.atr[i], 0)
                    out.append(pd.DataFrame(dict(coin=a, s=s, d=D.d[i], m=D.m[i], i=i, j=j[i], side=st[2], e=e[i], w=e[i] / D.atr[i], gross=gross, fee=fee, hold=hold, net=gross - mult * fee - hold)))
        return pd.concat(out, ignore_index=True)

    def past(self, r):
        """毎年1月に知っている、直前24か月のぶれ（bf_lab.rb と同じ）"""
        p = np.zeros((2, 10, 24)) * np.nan
        for q, (_, _, R) in enumerate(self.S.values()):
            pk = [x for x in BL.picks(R, r) if x[2] is not None]
            for y in range(2, 10):
                b = 12 * y
                on = [x for x in pk if x[0] <= b < x[1]]
                st, e = (on[0][2], b) if on else (pk[0][2], pk[0][0])
                h = R[ST.index(st), max(11, e - 24):e]
                p[q, y, -len(h):] = h
        return np.nanstd(p.sum(0), 1, ddof=1)


def mon(T, col="net"):
    return np.bincount(T.m, T[col] * .25, NM)[:NM]


def five(v, v2=None):
    return [stab(v[M1:]), stab(v[M0:]), stab(v[48:84]), stab(v[84:]), stab(v2[M0:]) if v2 is not None else np.nan]


NM_ = ("一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍")


def recount(K, r, W, rest, n=420, seed=3):
    """部品を使わず、15分足を順に見て数え直す"""
    T = K.trades(r)
    T = T[T.m >= M0]
    key = {(q.coin, q.s, q.i): q for q in T.itertuples()}
    rng, bad, N = np.random.default_rng(seed), 0, 0
    for s, (DD, _, R) in K.S.items():
        pk = BL.picks(R, r)
        L = len(DD["BTC"].o)
        for i in rng.integers(520, L, n):
            for a in COINS:
                D = DD[a]
                st = [q for b0, b1, q in pk if b0 <= D.m[i] < b1][0]
                z, g = D.ok(st)
                sd, pos = st[2], None
                t0 = D.t[i]
                if z[i]:
                    was = False
                    for j in range(96):
                        t = t0 + pd.Timedelta(minutes=15 * j)
                        off = rest and t.weekday() == 5 and t.hour < 2
                        if off:
                            was = True
                            continue
                        if was and sd * (D.O[i, j] - g[i]) >= 0 and any(sd * ((D.H if sd > 0 else D.L)[i, q] - g[i]) >= 0 for q in range(j)):
                            pos = (j, D.O[i, j])
                            break
                        was = False
                        if (D.H[i, j] >= g[i]) if sd > 0 else (D.L[i, j] <= g[i]):
                            pos = (j, g[i])
                            break
                N += 1
                q = key.get((a, s, i))
                if (pos is None) != (q is None):
                    bad += 1
                    continue
                if pos is None:
                    continue
                j, e = pos
                x = sd * (D.C[i, 95] - e) / D.atr[i] - W["c"][a] * e / D.atr[i]
                for k in range(j, 96):
                    t = t0 + pd.Timedelta(minutes=15 * k)
                    ro = (t.hour == 21 and t.minute == 0) if W["roll"] else (lambda u: u.hour == 17 and u.minute == 0)(t.tz_localize("UTC").tz_convert("America/New_York"))
                    if ro:
                        x -= (W["buy"][a] if sd > 0 else W["sell"]) * e / D.atr[i]
                bad += abs(x - q.net) > 1e-9
    return N, bad


def check():
    yen(False)
    K = Book(0, VAN)
    T = K.trades(0)
    T = T[T.m >= M0]
    v = mon(T)
    print("Vantage の費用に戻す：2019年から", r4(stab(v[M0:]), 3), "（第63部は1.487）　取引", len(T), "（1842）　1位の窓", r4(stab(v[M1:])))
    assert abs(stab(v[M0:]) - 1.487) < .0006 and len(T) == 1842
    P = BL.pair(0)
    U = pd.concat([BL.legs(DD, BL.picks(R, 0)) for DD, R in P.values()])
    e = np.abs(BL.months(U) - mon(K.trades(0))).max()
    print("第63部の部品との差の最大", f"{e:.1e}")
    assert e < 1e-12
    usd = {a: BL.grid(a) for a in COINS}
    yen(True)
    t, p = usdjpy()
    j = pd.read_csv(os.path.join(NINE[8], "USDJPY.csv"), index_col=0, parse_dates=True).iloc[:, 0]
    for a in COINS:
        ix, o, *_ = BL.grid(a)
        r = pd.Series(o / usd[a][1], index=ix)
        z = pd.concat([r[r.index.hour == 0].iloc[::4].rename("a").pipe(lambda q: q.set_axis(q.index.normalize())), j.rename("b")], axis=1).dropna()
        m = np.log(z).diff().dropna()
        print(a, "円÷ドルと、Yahoo のドル円（世界標準時0時の値段）の動きの相関", r4(m.a.corr(m.b), 3), "　1日ずらす", r4(m.a.corr(m.b.shift(1)), 3), "　差の真ん中", r4(100 * (z.a / z.b - 1).abs().median(), 3), "%")
        assert m.a.corr(m.b) > .8 > .3 > abs(m.a.corr(m.b.shift(1)))
        _, o, h, l, c = BL.grid(a)
        assert (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all()
    for nm, W, rest in (("Vantage の費用・円建て", VAN, False), ("国内の費用・円建て・メンテナンス込み", HOME, True)):
        K = Book(0, W, rest)
        n, bad = recount(K, 0, W, rest)
        print(nm, "の数え直し", n, "回、違い", bad)
        assert bad == 0
    B = shut(BL.Day("BTC", 0))
    print("メンテナンスの足のある日", int(B.any(1).sum()), "　1日あたり", int(B.sum(1).max()), "本　曜日", set(BL.Day("BTC", 0).t[B.any(1)].weekday))
    assert B.sum(1).max() == 8


def fakes(K, W, n=2000):
    """でたらめ：毎年、その年の設定と同じ回数・同じ向きを、好きな日の始値で入る（費用は同じだけ払う）"""
    T, rng, F = K.trades(0), np.random.default_rng(93), []
    T = T[T.m >= M0]
    pool = {}
    for (s, a), _ in T.groupby(["s", "coin"]):
        D = K.S[s][0][a]
        ok = np.where((D.atr > 0) & (D.m >= M0) & (D.m < NM))[0]
        for sd in (1, -1):
            x = (sd * (D.c - D.o) - (W["c"][a] + K.day(a, sd)) * D.o) / D.atr * .25
            pool[s, a, sd] = (x, D.m, ok)
    G = [((s, a, int(sd)), y, len(g)) for (s, a, sd, y), g in T.assign(y=T.m // 12).groupby(["s", "coin", "side", "y"])]
    yr = {k: {y: o[m[o] // 12 == y] for y in range(2, 10)} for k, (x, m, o) in pool.items()}
    for _ in range(n):
        v = np.zeros(NM)
        for k, y, c in G:
            x, m, _o = pool[k]
            i = rng.choice(yr[k][y], min(c, len(yr[k][y])), replace=False)
            v += np.bincount(m[i], x[i], NM)[:NM]
        F.append(stab(v[M0:]))
    return np.array(F)


def ways(h):
    """始まりの時刻 h の12通り：Vantage（ドル建て）と国内（円建て）"""
    R = []
    A = {}
    for nm, on, W in (("Vantage", False, VAN), ("国内", True, HOME)):
        yen(on)
        A[nm] = Book(h, W)
    for r in range(12):
        q = dict(始まり=h, 月=r + 1)
        for nm, K in A.items():
            v, v2 = mon(K.trades(r)), mon(K.trades(r, 2.0))
            q.update({f"{nm}_{k}": x for k, x in zip(NM_, five(v, v2))})
        R.append(q)
    return R


def cost_one(q):
    b, e, f = q
    yen(True)
    W = dict(c=dict(BTC=b, ETH=e), buy=dict(BTC=f, ETH=f), sell=f, roll=21)
    K = Book(0, W, True)
    v, v2 = mon(K.trades(0)), mon(K.trades(0, 2.0))
    return dict(BTCの往復=100 * b, ETHの往復=100 * e, 一日の費用=100 * f, **dict(zip(NM_, five(v, v2))))


def run():
    os.makedirs(OUT, exist_ok=True)
    rows, KEEP = [], None
    for nm, on, W, rest in (("Vantage・ドル建て（これまで）", False, VAN, False), ("国内の費用・ドル建て", False, HOME, False), ("国内の費用・円建て", True, HOME, False), ("国内の費用・円建て・メンテナンス込み", True, HOME, True)):
        yen(on)
        K = Book(0, W, rest)
        T = K.trades(0)
        v, v2 = mon(T), mon(K.trades(0, 2.0))
        T = T[T.m >= M0]
        rows.append(dict(数え方=nm, **dict(zip(NM_, map(r4, five(v, v2)))), 取引=len(T), 費用の前R=r4(T.gross.mean(), 4), 往復R=r4(T.fee.mean(), 4), 持つ費用R=r4(T.hold.mean(), 4), 一年パーセント=r4(12 * v[M0:].mean())))
        KEEP = (K, T, v, v2)
    M = pd.DataFrame(rows)
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.to_string(index=False))
    K, T, v, v2 = KEEP
    F = fakes(K, HOME)
    s = five(v, v2)
    print("設定", {q: [st for _, _, st in BL.picks(R, 0)][-3:] for q, (_, _, R) in K.S.items()})
    with mp.get_context("fork").Pool(4) as p:
        W = pd.DataFrame([x for q in p.map(ways, range(12), 1) for x in q])
        C = pd.DataFrame(p.map(cost_one, [(b, e, f) for b, e in ((.0002, .0004), (.0005, .0008), (.0005, .0012), (.0008, .0012), (.0008, .00171), (.0012, .0020)) for f in (0.0, .0004)], 1))
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    C.round(3).to_csv(os.path.join(OUT, "cost.csv"), index=False)
    print(C.round(2).to_string(index=False))
    md = W.median(numeric_only=True)
    a, b = W["国内_二〇一九年から"], W["Vantage_二〇一九年から"]
    print("144通りの真ん中：", {k: (r4(md["Vantage_" + k]), r4(md["国内_" + k])) for k in NM_}, "　よくなった数", int((a > b).sum()), "　1位の窓が1.27を超えた数", int((W["Vantage_一位の窓"] > 1.273).sum()), "→", int((W["国内_一位の窓"] > 1.273).sum()))
    z = C[(C.BTCの往復.round(3) == .05) & (C.ETHの往復.round(3) == .12) & (C.一日の費用 > 0)].iloc[0]
    L = [("1. 1位と同じ窓が1.27を超える", s[0] > 1.273, r4(s[0], 3)),
         ("2. ★の決まり", s[1] >= 1 and min(s[2:4]) >= .5 and s[4] >= .5 and s[1] > np.quantile(F, .95), f"2019年から{r4(s[1])}・2021〜23年{r4(s[2])}・2024〜26年{r4(s[3])}・費用2倍{r4(s[4])}・でたらめの95%点{r4(np.quantile(F, .95))}"),
         ("3. 144通りの真ん中が0.10以上よくなり、120通り以上でよくなる", a.median() - b.median() >= .1 and (a > b).sum() >= 120, f"{r4(b.median())} → {r4(a.median())}、{int((a > b).sum())}通り"),
         ("5. ETH の往復が0.12%でも★の決まり", z["二〇一九年から"] >= 1 and min(z["二一から二三年"], z["二四から二六年"], z["費用2倍"]) >= .5, f"2019年から{r4(z['二〇一九年から'])}・{r4(z['二一から二三年'])}・{r4(z['二四から二六年'])}・費用2倍{r4(z['費用2倍'])}・1位の窓{r4(z['一位の窓'])}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in L:
        print("○" if x[1] else "×", x[0], "：", x[2])


_G = {}


def combo_one(h):
    G, BF, HC = _G["G"], _G["BF"], _G["HC"]
    b1, b2 = HC.fee_b(.6), HC.fee_b(1.2)
    c, c2 = G["C"].months(hold=HC.VAN), G["C"].months(mult=2.0, hold=HC.VAN)
    S0 = dict(b=BF.trail(b1, 84), c=BF.trail(c))
    cut = dict(G["cut"], b=HC.cut_b(.6))
    R = []
    for nm, on, W in (("Vantage", False, VAN), ("国内", True, HOME)):
        yen(on)
        K = Book(h, W)
        for r in range(12):
            a1, a2 = mon(K.trades(r)), mon(K.trades(r, 2.0))
            S = dict(S0, a=K.past(r))
            A1, A2 = dict(a=a1, b=b1[84:], c=c), dict(a=a2, b=b2[84:], c=c2)
            for q in ("a", "ab", "ac", "abc"):
                x = HC.with_dec(A1, S, q, cut)
                R.append(dict(口座=nm, 始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(A1, S, q), BF.blend(A2, S, q)))), 割り引き十二月=stab(x)))
    return R


def combo():
    sys.argv = ["x", "run", *NINE]
    import hc_lab as HC
    HC.load()
    _G.update(G=HC.ready(), BF=HC.BF, HC=HC)
    with mp.get_context("fork").Pool(4) as p:
        W = pd.DataFrame([x for q in p.map(combo_one, range(12), 1) for x in q])
    W.round(4).to_csv(os.path.join(OUT, "combo_ways.csv"), index=False)
    T = W.groupby(["組", "口座"], sort=False).median(numeric_only=True).drop(columns=["始まり", "月"])
    T.round(3).to_csv(os.path.join(OUT, "combo.csv"))
    print(T.round(3).to_string())
    a, b = T.loc["abc", "Vantage"], T.loc["abc", "国内"]
    ok = b["一位の窓"] > a["一位の窓"] and b["割り引き十二月"] > a["割り引き十二月"]
    print("○" if ok else "×", "4. 3つ一緒が、1位の窓も「割り引き＋12月」もよくなる ：", r4(a["一位の窓"]), "→", r4(b["一位の窓"]), "、", r4(a["割り引き十二月"], 3), "→", r4(b["割り引き十二月"], 3))


def fx_months(K, T):
    """合図も線もドル建てのまま、売買だけ円建ての板でする時の月の成績"""
    t, p = usdjpy()
    v = np.zeros(NM)
    for (s, a), g in T.groupby(["s", "coin"]):
        D = K.S[s][0][a]
        t0 = D.t.as_unit("s").asi8[g.i.to_numpy()]
        q = np.interp(t0 + 86400, t, p) / np.interp(t0 + 900 * g.j.to_numpy(), t, p)
        x = g.net.to_numpy() + g.side.to_numpy() * (D.c[g.i.to_numpy()] / D.atr[g.i.to_numpy()]) * (q - 1)
        v += np.bincount(g.m, x * .25, NM)[:NM]
    return v


VAR = ("Vantage・ドル建て", "国内・ドル建て", "国内・合図はドル建て、売買は円建て", "国内・円建て", "国内・円建て・メンテナンス込み")


def more_one(h):
    out = {k: [] for k in VAR}
    yen(False)
    A, B = Book(h, VAN), Book(h, HOME)
    yen(True)
    C, D = Book(h, HOME), Book(h, HOME, True)
    for r in range(12):
        T = B.trades(r)
        for k, v in zip(VAR, (mon(A.trades(r)), mon(T), fx_months(B, T), mon(C.trades(r)), mon(D.trades(r)))):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def more():
    """後から足した確かめ（判定は変えない）：値段の建て方とメンテナンスを144通りで・証拠金・円"""
    with mp.get_context("fork").Pool(4) as p:
        Q = p.map(more_one, range(12), 1)
    X = {k: np.concatenate([q[k] for q in Q]) for k in VAR}
    R = [dict(数え方=k, **{n: r4(np.median(z)) for n, z in zip(NM_[:4], np.array([five(v)[:4] for v in X[k]]).T)}, 一年パーセント=r4(np.median(12 * X[k][:, M0:].mean(1))),
              Vantageよりよくなった数=int(sum(stab(v[M0:]) > stab(u[M0:]) for u, v in zip(X[VAR[0]], X[k]))), 一位を超えた数=int(sum(stab(v[M1:]) > 1.273 for v in X[k]))) for k in VAR]
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "price.csv"), index=False)
    print(R.to_string(index=False))
    # 証拠金：1R＝1% の時に、同時に持っている額が資金の何倍になるか
    yen(True)
    K = Book(0, HOME, True)
    T = K.trades(0)
    T = T[T.m >= M0]
    t0 = (T.d.astype("datetime64[s]").astype("int64").to_numpy() // 900) + 4 * T.s.to_numpy()
    o = t0.min()
    n = np.zeros(int(t0.max() - o + 200))
    np.add.at(n, t0 - o + T.j.to_numpy(), .01 * T.w.to_numpy())
    np.add.at(n, t0 - o + 96, -.01 * T.w.to_numpy())
    n = np.cumsum(n)
    print("1R＝1% の時に同時に持つ額（資金の何倍か）：持っている時の真ん中", r4(np.median(n[n > 1e-9])), "、99%点", r4(np.quantile(n, .99)), "、最大", r4(n.max()), "　2倍までの口座で要る証拠金は最大で資金の", r4(50 * n.max(), 0), "%")
    # 円：97.5万円、1年（12か月）の合計。第91部と同じ引き方
    sys.argv = ["x", "run", *NINE]
    import hc_lab as HC
    HC.load()
    G, BF, CAP = HC.ready(), HC.BF, HC.BF.CAP
    u = .1 * float(HC.L.full_hourly("GSPC").c.iloc[-1]) * HC.L.YEN / CAP * 100
    C, b = G["C"], HC.fee_b(.6)[84:] / CAP * 100
    c = 2 * C.months(C.a, C.b, np.ones(len(C.a)), hold=HC.VAN) * u
    N, rng = 40000, np.random.default_rng(930)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, 4))
    m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)
    k = dict(a=G["cut"]["a"], b=HC.cut_b(.6), c=.22)
    Y = []
    for nm, x in (("見た成績のまま", dict(a=1.0, b=1.0, c=1.0)), ("割り引いた時", k)):
        sh = lambda v, f: v - (1 - f) * v[..., 48:119].mean(-1, keepdims=True)      # noqa: E731
        for ac, key in (("Vantage", VAR[0]), ("国内", VAR[4])):
            A = 2 * X[key]
            for la, lb, lc in ((1, 0, 0), (1, 3, 0), (1, 3, 3), (1, 5, 3)):
                y = la * sh(A, x["a"])[i[:, None], m] + lb * sh(b, x["b"])[m] + lc * sh(c, x["c"])[m]
                z, q = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
                dd = (np.maximum.accumulate(q, 1) - q).max(1)
                V = la * A[:, M0:] + lb * b[M0:NM] + lc * c[M0:]
                D = la * (A[:, M0:] - (1 - k["a"]) * A[:, M0:].mean(1, keepdims=True)) + lb * (b[M0:NM] - (1 - k["b"]) * b[M0:NM].mean()) + lc * (c[M0:] - (1 - k["c"]) * c[M0:].mean())
                D = np.c_[D, np.full(len(D), la * 2 * HC.DEC["a"] + (lb * HC.DEC["b"] + lc * 200) / CAP * 100)]
                w = "オススメの形" + (f"＋仲値の後{lb}万通貨" if lb else "") + (f"＋S&P500 {lc / 10}ロット" if lc else "")
                Y.append(dict(数え方=nm, 暗号資産の口座=ac, 回し方=w, 一年の真ん中の円=round(np.median(z) * CAP / 100, -2), 悪い方から5パーセント=round(np.quantile(z, .05) * CAP / 100, -2), マイナスの割合=r4(100 * (z < 0).mean(), 0), 落ち込みの95パーセント点=round(np.quantile(dd, .95) * CAP / 100, -2),
                              一位の窓=r4(np.median([stab(v[53:]) for v in V])), 二〇一九年から=r4(np.median([stab(v) for v in V])), 割り引き十二月=r4(np.median([stab(v) for v in D]))))
    Y = pd.DataFrame(Y)
    Y.to_csv(os.path.join(OUT, "yen.csv"), index=False)
    print(Y.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, combo=combo, more=more)[CMD]()
