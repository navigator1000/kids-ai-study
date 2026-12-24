#!/usr/bin/env python3
"""国内の口座1つで手で回す2つ一緒（オススメの形＋荒れた日の買い指値、第103部、2026-12-24）。計画書 research/crypto_two.md。

使い方：python3 -I -u -W ignore project/tools/tw_lab.py check|run <暗号> <金> <時間足> <1分足> <oh_lab.py の run と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, FOUR, REST = sys.argv[1], sys.argv[2:6], sys.argv[6:]
sys.argv = ["x", *FOUR, "x"]
import sc9_lab as D                                                      # noqa: E402
sys.argv = ["x", "x", *REST]
import oh_lab as OH                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "crypto_two")
CAP, RISK, LEV = 975_000, .01, 2 * .95
ETH1 = 1656.21 * 161.53                                                  # 2026年11月30日の終わりの ETH 1枚の円
LOT = dict(BTC=96_292.0, ETH=.1 * ETH1)
COINS = ("BTC", "ETH")


def ready():
    D.prep()
    D.S.COST.update(OH.COST)
    D.S.RATE.update(BTC=OH.DAYC * 360, ETH=OH.DAYC * 360)
    for a, x in D.XS.items():
        n = len(x["o"])
        x["nt"] = ((np.arange(n) + 180) // 1440).astype(x["nt"].dtype)
        q = pd.date_range(str(D.S.START), periods=n, freq="min")
        x["can"] = x["can"] & ~np.asarray((q.dayofweek == 5) & (q.hour < 2))
    OH.CMD = "run"
    OH.setup()


def lots(N, a):
    """ほしい建玉（円）を最小の量の倍数に丸める"""
    L = LOT[a]
    return np.maximum(1, np.round(N / L)) * L


def f_list(TB, h, r, thr=0.0):
    pk = D.walk(TB, *D.MAIN, r + 1)[2]
    T = D.allt(pk, D.MAIN[0], off=60 * h, thr=thr)
    return T, pk


def need(pk, h):
    """見回りごとの、f の注文を全部置いた時の建玉（1R＝1円あたり）。24時間持つ設定は2回分を数える"""
    n = len(D.XS["BTC"]["o"])
    z = np.zeros(n // 720 + 3)
    for a in COINS:
        x = D.XS[a]
        s, u, g = D.slots(x, 60 * h)
        for b0, e0, ix in pk:
            k = (x["mon"][s] >= b0) & (x["mon"][s] < e0)
            for j in ix:
                m, tp, en, q = D.ENT[int(j)]
                on = k & g[D.GT.index(q)]
                v = x["w"][s[on]] / len(ix)
                np.add.at(z, s[on] // 720, v)
                if en > 1:
                    np.add.at(z, s[on] // 720 + 1, v)
    return z


def month(T, y):
    return np.bincount(T.m.to_numpy(), y, 119)[:119]


def one(h):
    BF, JX, HC, stab, F, G = OH.BF, OH.JX, OH.HC, OH.stab, OH.F, OH.Q._G["G"]
    JX.yen(True)
    B = JX.Book(h, JX.HOME, rest=True)
    TB = D.table(60 * h)
    cut = dict(G["cut"], f=float(F["cut"]))
    rows, keep, fk = [], [], []
    for r in range(12):
        A, A2 = B.trades(r), None
        a1, a2 = JX.mon(A), JX.mon(B.trades(r, 2.0))
        Sa, Sf = B.past(r), F["v"][h, r]
        T, pk = f_list(TB, h, r)
        f1 = month(T, (T.g - T.c) * T.w * T.q)
        assert np.abs(f1 - F["x"][h, r]).max() < 1e-9
        T3, _ = f_list(TB, h, r, .001)
        f3 = month(T3, (T3.g - 2 * T3.c) * T3.w * T3.q)
        S = dict(a=Sa, f=Sf)
        HC.DEC["f"] = float(F["d"][h, r])
        v = BF.blend(dict(a=a1, f=f1), S, "af")
        row = dict(始まり=h, 月=r + 1, **dict(zip(BF.NM_, BF.five(v, BF.blend(dict(a=a2, f=F["x2"][h, r]), S, "af")))), 割り引き十二月=stab(HC.with_dec(dict(a=a1, f=f1), S, "af", cut)), 悪い約定と費用2倍の窓=stab(BF.blend(dict(a=a2, f=f3), S, "af")[53:]))
        # ---- 本当の量（円）
        Rf = CAP * 2 * Sa / 100 / Sf                                     # a のぶれ（1R＝1%の%）と同じになる f の1R（円）
        ya = A.m.to_numpy() // 12
        na = np.concatenate([lots(.5 * RISK * CAP * A.w.to_numpy()[(A.coin == c).to_numpy()], c) for c in COINS])
        ia = np.concatenate([np.flatnonzero((A.coin == c).to_numpy()) for c in COINS])
        Na = np.zeros(len(A))
        Na[ia] = na
        pa = month(A, Na * (A.net / A.w).to_numpy())
        # 上限：a のために4つ分の建玉を空けておく
        wa = {c: pd.Series(D.XS[c]["w"][60 * h:][::720]).ffill().to_numpy() for c in COINS}
        k = min(len(v_) for v_ in wa.values())
        base = 2 * sum(lots(.5 * RISK * CAP * np.nan_to_num(wa[c][:k], nan=1.0), c) for c in COINS)
        z = need(pk, h)
        sl = (T.s.to_numpy() - 60 * h) // 720
        yf = T.m.to_numpy() // 12
        room = np.maximum(LEV * CAP - base[np.minimum(sl, k - 1)], 0)
        sc = np.minimum(1.0, room / np.maximum(Rf[yf] * z[T.s.to_numpy() // 720], 1.0))
        want = Rf[yf] * T.w.to_numpy() * T.q.to_numpy() * sc
        L = np.where(T.a == "BTC", LOT["BTC"], LOT["ETH"])
        Nf = np.where(want >= .5 * L, np.maximum(1, np.round(want / L)) * L, 0.0)
        pf = month(T, Nf * (T.g - T.c).to_numpy())
        on = T.m.to_numpy() >= 24
        y = (pa + pf)[24:]
        dec = CAP * 2 * HC.DEC["a"] / 100 + Rf[9] * float(F["d"][h, r])
        c = (pa[24:] - (1 - cut["a"]) * pa[24:].mean()) + (pf[24:] - (1 - cut["f"]) * pf[24:].mean())
        row |= dict(本当の量の窓=stab(y[53:]), 本当の量_2019年から=stab(y), 本当の量_割り引き十二月=stab(np.r_[c, dec]), fの1R_今年=Rf[9], fの費用=float((Nf * T.c.to_numpy())[on].sum() / 95), 上限で減らした注文=100 * (sc[on] < .999).mean(), 置けなかった注文=100 * (Nf[on] == 0).mean(), aだけの窓=stab(pa[77:]))
        rows.append(row)
        keep.append((pa[24:], pf[24:], c, dec, v))
    rng, Rs = np.random.default_rng(10350 + h), [t for _, _, t in B.S.values()]
    for w in range(OH.NFK):
        x, past = np.zeros(BF.NM), np.zeros((10, 24))
        for t in Rs:
            for y in range(2, 10):
                j = int(rng.integers(len(JX.ST)))
                x[12 * y:12 * y + 12] += t[j, 12 * y:min(12 * y + 12, BF.NM)]
                g = t[j, max(11, 12 * y - 24):12 * y]
                past[y, -len(g):] += g
        s = np.array([np.nan, np.nan] + [past[y][-min(24, 12 * y - 11):].std(ddof=1) for y in range(2, 10)])
        fk.append(stab(BF.blend(dict(a=x, f=F["f"][h, w]), dict(a=s, f=F["fv"][h, w]), "af")))
    return rows, keep, fk


def unseen(sa, sf):
    """見ていない2015年8月〜2017年7月：2026年の設定（朝9時・夜9時、1月）を、国内の費用で。sa・sf：今の重さ"""
    q = pd.read_csv(os.path.join(HERE, "..", "research", "old_breakout", "trades.csv"))
    d = pd.to_datetime(q["日"])
    c = q["銘柄"].map(OH.COST).to_numpy()
    R = ((q.終わりの値 - q.入った値) / q.値幅 - (c + OH.DAYC) * q.入った値 / q.値幅).to_numpy()
    m = ((d.dt.year - 2015) * 12 + d.dt.month - 8).to_numpy()
    z = (m >= 0) & (m < 24)
    a = np.bincount(m[z], R[z] * .25, 24)
    pk = D.walk(D.table(), *D.MAIN)[2][-1][2]
    f, n = np.zeros(24), 0
    for x in COINS:
        v = D.oldrun([D.ENT[i] for i in pk], x)
        t = pd.to_datetime((v[:, 1] + D.E.MN(D.E.OLDF[x])).astype(np.int64) * 60, unit="s")
        k = np.asarray((t.year - 2015) * 12 + t.month - 8)
        ok = (k >= 0) & (k < 24) & ~np.asarray((t.dayofweek == 5) & (t.hour < 2))
        r = (v[:, 4] - OH.COST[x] - OH.DAYC * np.maximum(1, np.round((v[:, 3] - v[:, 2]) / 1440))) * v[:, 5] / len(pk)
        f += np.bincount(k[ok], r[ok], 24)
        n += ok.sum()
    return a, f, a / sa + f / sf, int(z.sum()), int(n), [D.sname(D.ENT[i]) for i in pk]


def crash(row0):
    """朝9時・夜9時の1月の形：1分ごとの建玉と含み損（2020年3月・2021年5月など、いちばん苦しい日）"""
    JX, F = OH.JX, OH.F
    JX.yen(True)
    B = JX.Book(0, JX.HOME, rest=True)
    A, TB = B.trades(0), D.table()
    T, pk = f_list(TB, 0, 0)
    Sa, Sf = B.past(0), F["v"][0, 0]
    Rf = CAP * 2 * Sa / Sf / 100
    n = len(D.XS["BTC"]["o"])
    P, O = np.zeros(n), np.zeros(n)
    t0 = pd.Timestamp(str(D.S.START))
    for t in T[T.m >= 24].itertuples():
        x = D.XS[t.a]
        w = Rf[t.m // 12] * t.w * t.q
        L = LOT[t.a]
        if w < .5 * L:
            continue
        N, i, j = max(1, round(w / L)) * L, int(t.i), int(t.i + t.H)
        e = x["o"][int(t.s)] * (1 - D.ENT[int(t.j)][0] * t.u)
        P[i:j] += N * (x["c"][i:j] / e - 1)
        O[i:j] += N
    for t in A[A.m >= 24].itertuples():
        x, N = D.XS[t.coin], float(lots(np.array([.5 * RISK * CAP * t.w]), t.coin)[0])
        i = int((pd.Timestamp(t.d) + pd.Timedelta(hours=t.s) - t0).total_seconds() // 60) + 15 * int(t.j)
        j = min(i + 1440 - 15 * int(t.j), n)
        if i < 0 or i >= n:
            continue
        P[i:j] += t.side * N * (x["c"][i:j] / x["c"][i] - 1)
        O[i:j] += N
    o = []
    for i in np.argsort(P)[:1]:
        o.append((str(t0 + pd.Timedelta(minutes=int(i), hours=9)), P[i], O[i]))
    ratio = np.where(O > 0, (CAP + P) / np.maximum(O / 2, 1), np.inf)
    i = int(np.argmin(ratio))
    d = pd.Series(P, index=pd.date_range(t0 + pd.Timedelta(hours=9), periods=n, freq="min")).resample("D").min().nsmallest(8)
    return d, (str(t0 + pd.Timedelta(minutes=i, hours=9)), float(ratio[i]), float(O[i]), float(P[i])), float(O.max() / CAP), float(100 * (O > 0).mean())


def check():
    ready()
    rows = one(0)[0]
    q = pd.DataFrame(rows)
    print(q.round(3).T.to_string())


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    BF, stab, r4 = OH.BF, OH.stab, OH.r4
    with mp.get_context("fork").Pool(4) as p:
        V = p.map(one, range(12), 1)
    W = pd.DataFrame([x for v in V for x in v[0]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    m, f95 = W.median(), float(np.quantile([x for v in V for x in v[2]], .95))
    print(m.drop(["始まり", "月"]).round(3).to_string(), "\n1位を超えた割合", r4(100 * (W.一位の窓 > 1.273).mean(), 0), "%、本当の量", r4(100 * (W.本当の量の窓 > 1.273).mean(), 0), "%　でたらめの95%点", r4(f95))
    a, f, u, na, nf, st = unseen(1.0, 1.0)
    Sa, Sf = 1.0, float(np.median(OH.F["v"][:, :, 9]))
    JX = OH.JX
    JX.yen(True)
    Sa = float(JX.Book(0, JX.HOME, rest=True).past(0)[9])
    a, f, u, na, nf, st = unseen(Sa, float(OH.F["v"][0, 0, 9]))
    print("見ていない24か月：a", r4(stab(a)), na, "回　f", r4(stab(f)), nf, "回　2つ一緒", r4(stab(u)), "　2026年の f の設定", st)
    # 1年の円
    rng = np.random.default_rng(103)
    K = [x for v in V for x in v[1]]
    i, s = rng.integers(0, len(K), 20000), rng.integers(24, 93, (20000, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(20000, 12)
    Pa, Pf, C, De = np.stack([x[0] for x in K]), np.stack([x[1] for x in K]), np.stack([x[2] for x in K]), np.array([x[3] for x in K])
    ca, cf = OH.Q._G["G"]["cut"]["a"], float(OH.F["cut"])
    half = lambda v, c: v - (1 - c) * v.mean(1, keepdims=True)           # noqa: E731
    Y = {"見たまま・2つ一緒": Pa + Pf, "割り引き・2つ一緒": half(Pa, ca) + half(Pf, cf), "割り引き・オススメの形だけ": half(Pa, ca), "割り引き・買い指値だけ": half(Pf, cf)}
    o = []
    for n, v in Y.items():
        y = v[i[:, None], t].sum(1)
        dd = [float((np.maximum.accumulate(np.r_[0, np.cumsum(x)]) - np.r_[0, np.cumsum(x)]).max()) for x in v]
        o.append(dict(形=n, 一年の真ん中=round(np.median(y), -2), 悪い5パーセント=round(np.quantile(y, .05), -2), マイナスの見込み=float(100 * (y < 0).mean()), 月末でのいちばん深い落ち込み_真ん中=round(np.median(dd), -2)))
    o = pd.DataFrame(o)
    o.to_csv(os.path.join(OUT, "money.csv"), index=False)
    print(o.to_string(index=False))
    d, w, big, on = crash(None)
    print("含み損がいちばん大きい日（円、朝9時・夜9時の1月の形）\n", d.round(-2).to_string(), "\n維持率がいちばん低い時：", w[0], "維持率", r4(100 * w[1], 0), "%、建玉", round(w[2], -3), "円、含み損", round(w[3], -2), "円　建玉の最大は資金の", r4(big), "倍、建玉がある時間", r4(on, 0), "%")
    d.round(0).to_csv(os.path.join(OUT, "worst_days.csv"), header=["含み損の円"], index_label="日本時間の日")
    y = o.set_index("形").loc["割り引き・2つ一緒"]
    L = [("1. 見ていない24か月で、どちらもプラス、2つ一緒が1.0以上", min(a.sum(), f.sum()) > 0 and stab(u) >= 1, f"{r4(stab(a))}・{r4(stab(f))} → {r4(stab(u))}"),
         ("2. ★の決まりを真ん中で守る", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめ{r4(f95)}"),
         ("3. 本当の量でも1.27を超え、割り引き＋12月が1.0以上", m.本当の量の窓 > 1.273 and m.本当の量_割り引き十二月 >= 1, f"{r4(m.本当の量の窓)}・{r4(m.本当の量_割り引き十二月, 3)}"),
         ("4. 悪い約定と費用2倍でも1.0以上", m.悪い約定と費用2倍の窓 >= 1, r4(m.悪い約定と費用2倍の窓)),
         ("5. 割り引いた1年が8万円以上、マイナスの見込み20%以下", y.一年の真ん中 >= 80_000 and y.マイナスの見込み <= 20, f"{y.一年の真ん中:,.0f}円・{r4(y.マイナスの見込み, 0)}%")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])
    yr = pd.DataFrame({n: [np.median(v[:, 12 * j:12 * j + 12].sum(1)) for j in range(8)] for n, v in (("オススメの形", Pa), ("買い指値", Pf), ("2つ一緒", Pa + Pf))}, index=range(2019, 2027)).round(-2)
    yr.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（円、144通りの真ん中）\n", yr.T.to_string())


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
