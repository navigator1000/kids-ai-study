#!/usr/bin/env python3
"""急落買いを、国内の暗号資産レバレッジの費用で BTC と ETH に当てる（第101部、2026-12-24）。計画書 research/home_crash.md。

使い方：python3 -I -u -W ignore project/tools/rh_lab.py check|run|more <暗号> <金> <時間足> <1分足> <作る場所>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
TMP = sys.argv[6]
sys.argv = ["x", "leg", *sys.argv[2:7]]
import ae_lab as AE                                                      # noqa: E402

AE.imp()
W, S, M8, C, R = AE.W, AE.S, AE.M8, AE.C, AE.R
OUT = os.path.join(HERE, "..", "research", "home_crash")
ACC = {"Vantage": (dict(BTC=.000535, ETH=.001714), "nt", {k: S.RATE[k] / 360 for k in ("BTC", "ETH")}), "国内": (dict(BTC=.0005, ETH=.0008), "nh", dict(BTC=.0004, ETH=.0004))}
DL = {"遅れなし": 0, "5分遅れ": 5}
r4, stab, NM, M0, M1 = S.r4, S.stab, S.NM, S.M0, S.M1                    # 月0＝2017年1月、M1＝24（2019年1月）
NF = 160
CUT = 1.45 / 1.71
X, RSK = {}, {}


def shut(t0, n):
    """土曜の朝9〜11時（日本時間）は注文できない。t0：データの始まり"""
    q = pd.date_range(t0, periods=n, freq="min") + pd.Timedelta(hours=9)
    return (q.dayofweek == 5) & (q.hour >= 9) & (q.hour < 11)


def side(x, t0):
    n = len(x["o"])
    x["nh"] = ((np.arange(n) + 180) // 1440).astype(np.int64)            # 21:00（世界時）＝朝6時をまたいだ回数
    x["cl"] = np.asarray(shut(t0, n))
    x["ln"] = [W.lines(x, h) for h in range(24)]
    rs = []
    for s5, s15 in M8.SHF:
        rs.append([k[d > 0].astype(np.int64) for k, d in (M8.sig(x, tf, lo, s5 if tf == 5 else s15) for tf, lo in W.RS)])
    return rs


def ready():
    global E
    E = W.exits()
    for a in ("BTC", "ETH"):
        X[a] = W.fill(C.load(a), a)
        RSK[a] = side(X[a], str(S.START))


ex = lambda z, b: M8.GRID[E[z, b]]                                       # noqa: E731


def day(x, k, g, e, dl, acc, a, sh=0):
    if sh:
        k = np.sort((k + sh * S.DAY) % len(x["o"]))
    if acc == "国内":
        k = k[~x["cl"][np.minimum(k + 1 + dl, len(x["cl"]) - 1)]]
    i, v, t, q = AE.sim2(k, x["u"], x["can"], g, x["T"], x["o"], x["h"], x["l"], x["c"], x["rr"], np.full(len(k), e[0], np.int64), float(e[1]), float(e[2]), e[3], dl)
    H, n = t - x["T"][i], x[ACC[acc][1]]
    return i, v - (n[np.minimum(i + H, len(n) - 1)] - n[i]) * ACC[acc][2][a], H, q


def table(x, ks, e, dl, acc, a, sh=0):
    v = np.zeros((len(ks) * len(W.GB), 3, NM))
    for j, k in enumerate(ks):
        for n, g in enumerate(W.GB):
            i, r, *_ = day(x, k, g, e, dl, acc, a, sh)
            for c, w in enumerate((r * x["w"][i], x["w"][i], np.ones(len(i)))):
                v[j * len(W.GB) + n, c] = np.bincount(x["mon"][i], weights=w, minlength=NM)
    return v


def tabs(v):
    acc, a, p, z, e = v
    x = X[a]
    y, ks = (x, x["ln"][z]) if p == "線" else (M8.at(x, M8.SHF[z][0]), RSK[a][z])
    return v, {n: table(y, ks, e, d, acc, a) for n, d in DL.items()}


def walk(sel, pay, bs, co, m=1.0):
    net = lambda v, k=1.0: v[:, 0] - k * co * v[:, 1]                    # noqa: E731
    return W.follow(lambda b: net(sel(b)), lambda b: sel(b)[:, 2], lambda b: net(pay(b), m), 3, bs)


def fake(j):
    """国内の費用・遅れなしで、合図を同じ日数だけずらして選び直しからやり直す（BTC と ETH で同じずれ）"""
    h, z, m = j % 12, j % 5, (j * 7) % 12 + 1
    sh = int(np.random.default_rng(10100 + j).integers(30, len(X["BTC"]["o"]) // S.DAY - 30))
    bs, out = R.anchors(m) + [NM], {}
    for a in X:
        x, A, B = X[a], {}, {}
        y = M8.at(x, M8.SHF[z][0])
        for b in bs[:-1]:
            for D, q, ks, e in ((A, y, RSK[a][z], ex(z, b)), (B, x, x["ln"][h] + x["ln"][h + 12], ex(0, b))):
                if e not in D:
                    D[e] = table(q, ks, e, 0, "国内", a, sh)
        f = [walk(lambda b, D=D, q=q: D[ex(q, b)], lambda b, D=D, q=q: D[ex(q, b)], bs, ACC["国内"][0][a])[0] for D, q in ((A, z), (B, 0))]
        out[a] = (f[0] + f[1]) / 2
    return stab(out["BTC"]), stab((out["BTC"] + out["ETH"]) / 2)


def dec_x(a):
    """2026年10月20日〜12月23日の1分足"""
    t0 = M8.MN("2026-10-20")
    f = os.path.join(TMP, f"dec_{a}.npy")
    q = M8.klines(a, t0, M8.MN("2026-12-24"), f)
    x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
    x["ok"], x["v"], x["b"] = np.ones(len(q), bool), np.zeros(len(q)), np.zeros(len(q))
    x = M8.make(x)
    x["a"], x["nt"], x["i0"] = a, W.nights_from(t0, len(q)), M8.MN("2026-12-01") - t0
    return x, side(x, "2026-10-20")


def one_set(x, ks, js, e, dl, acc, a, i0=0):
    """選んだ設定の、i0 分より後の取引。[入った分, 費用の後の値動き, 量, 持った分]"""
    o = []
    for j in js:
        i, g, H, _ = day(x, ks[j // len(W.GB)], W.GB[j % len(W.GB)], e, dl, acc, a)
        z = i >= i0
        o.append(np.c_[i[z], g[z] - ACC[acc][0][a], x["w"][i[z]], H[z]])
    return o


def allways(T, xd, acc, a, n, mult=(1.0, 2.0)):
    """720通りの月の成績（費用1倍・2倍）と、12月の R"""
    A, D, V = np.full((5, 12, 12, len(mult), NM - M1), np.nan), np.full((5, 12, 12), np.nan), np.full((5, 12, 12, 10), np.nan)
    co, (x, rs) = ACC[acc][0][a], xd[a]
    for m in range(1, 13):
        bs, r, l = R.anchors(m) + [NM], [], []
        for z in range(5):
            f = lambda b, z=z: T[acc, a, "RSI", z, ex(z, b)][n]          # noqa: E731
            s = lambda b, z=z: T[acc, a, "RSI", z, ex(z, b)]["遅れなし"]     # noqa: E731
            q = [walk(s, f, bs, co, u) for u in mult]
            y = M8.at(x, M8.SHF[z][0])
            r.append((np.array([v[0] for v in q]), (q[0][1], f), sum((v[:, 1] * v[:, 2]).sum() for v in one_set(y, rs[z], q[0][1][-1], ex(z, bs[-2]), DL[n], acc, a, x["i0"])) / 3))
        for h in range(12):
            g = lambda k, h=h: (lambda b: np.concatenate([T[acc, a, "線", h, ex(0, b)][k], T[acc, a, "線", h + 12, ex(0, b)][k]]))      # noqa: E731
            q = [walk(g("遅れなし"), g(n), bs, co, u) for u in mult]
            l.append((np.array([v[0] for v in q]), (q[0][1], g(n)), sum((v[:, 1] * v[:, 2]).sum() for v in one_set(x, x["ln"][h] + x["ln"][h + 12], q[0][1][-1], ex(0, bs[-2]), DL[n], acc, a, x["i0"])) / 3))
        for z in range(5):
            for h in range(12):
                A[z, h, m - 1], D[z, h, m - 1] = (r[z][0] + l[h][0]) / 2, (r[z][2] + l[h][2]) / 2
                V[z, h, m - 1] = past((r[z][1], l[h][1]), bs, co)
    VOL[acc, a, n] = V.reshape(720, 10)
    return A.reshape(720, len(mult), -1), D.reshape(720)


VOL = {}


def past(P, bs, co):
    """毎年1月に知っている、いまの設定のぶれ（第86部と同じ：直前24か月と、始まりからの全部の、大きい方）"""
    s = np.full(10, np.nan)
    for y in range(2, 10):
        b = 12 * y
        n = max(j for j in range(len(bs) - 1) if bs[j] <= b)
        g = sum((lambda v: v[pk[n], 0, M0:b] - co * v[pk[n], 1, M0:b])(t(bs[n])).mean(0) if len(pk[n]) else np.zeros(b - M0) for pk, t in P) / 2
        s[y] = max(g[-24:].std(ddof=1), g.std(ddof=1))
    return s


def build(acc):
    use = sorted({(q, a, p, z, ex(z if p == "RSI" else 0, b)) for q in acc for a in X for p, zs in (("RSI", range(5)), ("線", range(24))) for z in zs for b in range(M1, NM)}, key=str)
    with mp.get_context("fork").Pool(4) as p:
        return dict(p.map(tabs, use, chunksize=2))


def five(A):
    """真ん中：1位の窓・2019年から・2021〜23年・2024〜26年・費用2倍"""
    s = lambda v: np.array([stab(q) for q in v])                         # noqa: E731
    return s(A[:, 0, 53:]), s(A[:, 0]), s(A[:, 0, 24:60]), s(A[:, 0, 60:]), s(A[:, 1])


def check():
    ready()
    T = build(["Vantage"])
    xd = {a: dec_x(a) for a in X}
    A, D = allways(T, xd, "Vantage", "BTC", "遅れなし")
    B, _ = allways(T, xd, "Vantage", "BTC", "5分遅れ")
    v = [stab(A[0, 0]), np.median([stab(q) for q in A[:, 0]]), np.median([stab(q) for q in B[:, 0]])]
    print("BTC・Vantage：朝9時・夜9時の1月", r4(v[0], 3), "（1.71）　720通りの真ん中", r4(v[1], 3), "（1.232）　5分遅れ", r4(v[2], 3), "（1.048）　1位の窓", r4(np.median([stab(q[53:]) for q in A[:, 0]]), 3), "（1.62）　12月", r4(D[0], 2), "R（第86部は−0.60R、5分遅れ）")
    assert abs(v[0] - 1.71) < .006 and abs(v[1] - 1.232) < .006 and abs(v[2] - 1.048) < .006
    # 国内の費用の1回分を、素直に数え直す
    bad = n = 0
    for a in X:
        x = X[a]
        e, g, k = (240, 0, 3, 1), .004, x["ln"][12][1]
        i, r, H, q = day(x, k, g, e, 0, "国内", a)
        t0 = pd.Timestamp(str(S.START))
        for w in np.random.default_rng(101).permutation(len(i))[:120]:
            en = t0 + pd.Timedelta(minutes=int(i[w])) + pd.Timedelta(hours=9)
            out = en + pd.Timedelta(minutes=int(H[w]))
            assert not (en.dayofweek == 5 and 9 <= en.hour < 11)
            j = int(i[w])
            o0 = x["o"][j]
            tp, res = 3 * x["u"][int(q[w])], None
            for t in range(j, j + 241):
                if t > j and (x["o"][t] / o0 - 1 >= tp or t - j >= 240 or (t % 5 == 0 and x["rr"][t] >= 50)):
                    res = x["o"][t] / o0 - 1
                    break
                if x["h"][t] / o0 - 1 > tp:
                    res = tp
                    break
            six = sum(1 for d in range(3) if en < (en.normalize() + pd.Timedelta(days=d, hours=6)) <= out)
            bad += abs(res - six * .0004 - r[w]) > 1e-12
            n += 1
    print("国内の費用の数え直し", n, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    T = build(list(ACC))
    xd = {a: dec_x(a) for a in X}
    with mp.get_context("fork").Pool(4) as p:
        F = np.array(p.map(fake, range(NF), 4))
    f95 = np.quantile(F, .95, axis=0)
    Q, keep = [], {}
    for acc in ACC:
        for n in DL:
            Y = {a: allways(T, xd, acc, a, n) for a in X}
            Y["BTC と ETH"] = tuple((Y["BTC"][k] + Y["ETH"][k]) / 2 for k in (0, 1))
            for a, (A, D) in Y.items():
                f = five(A)
                cut = np.array([stab(np.r_[v - (1 - CUT) * v.mean(), d]) for v, d in zip(A[:, 0], D)])
                raw = np.array([stab(np.r_[v, d]) for v, d in zip(A[:, 0], D)])
                Q.append(dict(口座=acc, 遅れ=n, 銘柄=a, **dict(zip(("一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍"), (np.median(v) for v in f))), 一位を超えた割合=100 * (f[0] > 1.273).mean(), 十二月のR=np.median(D), 十二月も足した=np.median(raw), 割り引き十二月=np.median(cut), 朝9時1月の一位の窓=f[0][0], 朝9時1月=f[1][0]))
                keep[acc, n, a] = A, D
    Q = pd.DataFrame(Q)
    Q.round(3).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(Q.round(2).to_string(index=False))
    print("でたらめ", NF, "組の95%点（BTC だけ・両方、2019年から）", f95.round(2))
    g = Q.set_index(["口座", "遅れ", "銘柄"])
    m, l, w = g.loc[("国内", "遅れなし", "BTC")], g.loc[("国内", "5分遅れ", "BTC")], g.loc[("国内", "遅れなし", "BTC と ETH")]
    L = [("1. 1位と同じ窓の真ん中が1.27を超え、8割以上の組で超える", m.一位の窓 > 1.273 and m.一位を超えた割合 >= 80, f"{r4(m.一位の窓)}、{r4(m.一位を超えた割合, 0)}%"),
         ("2. ★の決まりを真ん中で守る", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5 and m.二〇一九年から > f95[0], f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}・費用2倍{r4(m.費用2倍)}・でたらめ{r4(f95[0])}"),
         ("3. 5分遅れても1位を超える", l.一位の窓 > 1.273, r4(l.一位の窓)),
         ("4. 割り引き＋12月が1.0以上", m.割り引き十二月 >= 1, r4(m.割り引き十二月)),
         ("5. ETH も足すと、2019年からと割り引き＋12月が両方とも0.10以上よい", min(w.二〇一九年から - m.二〇一九年から, w.割り引き十二月 - m.割り引き十二月) >= .1, f"{r4(m.二〇一九年から)} → {r4(w.二〇一九年から)}、{r4(m.割り引き十二月)} → {r4(w.割り引き十二月)}")]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])
    np.savez_compressed(os.path.join(TMP, "rh_ways.npz"), **{"|".join(k): v[0][:, 0] for k, v in keep.items()}, **{"|".join(k) + "|12": v[1] for k, v in keep.items()}, **{"|".join((k[0], k[2], k[1])) + "|V": v for k, v in VOL.items()})
    Y = pd.DataFrame({f"{k[2]}": [np.median(v[0][:, 0, 12 * j:12 * j + 12].sum(1)) for j in range(8)] for k, v in keep.items() if k[:2] == ("国内", "遅れなし")}, index=range(2019, 2027))
    Y.round(3).to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごと（R、720通りの真ん中）\n", Y.round(2).T.to_string())


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
