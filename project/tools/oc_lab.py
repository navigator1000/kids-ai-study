#!/usr/bin/env python3
"""オススメの形（RB2-BE-1）と同じ注文を、見ていない10銘柄に当てる（第62部、2026-12-24）。計画書 research/other_coins.md。

使い方：python3 -I -W ignore project/tools/oc_lab.py <12時間足の npy> <cache_bw> check|run
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D12, BW, CMD = sys.argv[1:4]
OUT = os.path.join(HERE, "..", "research", "other_coins")
NEW = "XRP BNB DOGE ADA LTC LINK DOT AVAX TRX BCH".split()
COST, SWAP = .001714, .3549 / 365
BTC_COST, BTC_SWAP = .000535, .2549 / 365
M0, NM = 24, 119                                                         # 月は2017年1月から。2019年1月が24番目
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731


def settings(make=False):
    """オススメの形が毎年1月に選んだ設定（年、回、線の高さ、平均、向き、静かな日か）"""
    p = os.path.join(OUT, "settings.csv")
    if make:
        sys.argv = ["x", BW]
        import od_lab as O
        O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
        O.SW.PRECISE["on"] = True
        cost = dict(O.V.COST)
        S = {h: O.TL.Session(BW, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), cost) for h in (0, 12)}
        rows = []
        for h in (0, 12):
            for y0, y1, top in O.C2.years(O.WL.walk(S[h].R, 1)[1]):
                for t in top:
                    k, n, s, v = S[h].ST[t][:4]
                    rows.append(dict(年=y0.year, 回=h, 線=k, 平均=n, 向き=s, 日=v))
        os.makedirs(OUT, exist_ok=True)
        pd.DataFrame(rows).to_csv(p, index=False)
        T = O.form_rows(S, BW, (0, 12), cost, ("遅れなし", 0, 0, "-"))
        return pd.read_csv(p), O.months(T, "R"), T
    return pd.read_csv(p)


def bars(a, h):
    """12時間足2本から、世界標準時の h 時に始まる日足"""
    x = np.load(os.path.join(D12, a + ".npy"))
    t = pd.to_datetime(x[:, 0], unit="s") - pd.Timedelta(hours=h)
    d = pd.DataFrame(x[:, 1:5], columns=["open", "high", "low", "close"]).assign(d=t.normalize())
    g = d.groupby("d")
    q = pd.DataFrame(dict(open=g.open.first(), high=g.high.max(), low=g.low.min(), close=g.close.last(), n=g.open.size()))
    return q[(q.n == 2) & (q.index <= "2026-11-30")].drop(columns="n")


def feats(q):
    o, h, l, c = (q[k].to_numpy() for k in ("open", "high", "low", "close"))
    p = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - p), np.abs(l - p)]), 0)
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    f = dict(o=o, h=h, l=l, c=c, atr=atr, rng=np.r_[np.nan, (h - l)[:-1]], rel=atr / o, d=q.index, y=q.index.year.to_numpy(), m=np.asarray((q.index.year - 2017) * 12 + q.index.month - 1))
    f["med"] = pd.Series(f["rel"]).rolling(365, min_periods=120).median().to_numpy()
    f["ma"] = {n: pd.Series(c).rolling(n).mean().shift(1).to_numpy() for n in (3, 5, 10, 20, 50, 100, 200)}
    return f


def hits(f, k, n, s, v):
    with np.errstate(invalid="ignore"):
        ok = (f["atr"] > 0) & (f["rng"] > 0) & np.isfinite(f["med"])
        if n:
            ok &= s * (f["o"] - f["ma"][n]) > 1e-9 * f["o"]                # ちょうど同じ値段の時は、丸めの誤差で入らないようにする
        if v == "静か":
            ok &= f["rel"] <= f["med"]
        elif v == "荒い":
            ok &= f["rel"] > f["med"]
        g = f["o"] + s * k * f["rng"]
        return ok & ((f["h"] >= g) if s > 0 else (f["l"] <= g)), g


def rows(a, P, F, cost=COST, swap=SWAP):
    """1つの銘柄の取引。gross：費用の前、net：費用とスワップの後（どちらも R）"""
    out = []
    for q in P.itertuples():
        f = F[a, q.回]
        hit, g = hits(f, q.線, q.平均, q.向き, q.日)
        i = np.where(hit & (f["y"] == q.年))[0]
        A = f["atr"][i]
        gross = q.向き * (f["c"][i] - g[i]) / A
        fee = cost * g[i] / A
        out.append(pd.DataFrame(dict(coin=a, d=f["d"][i], 回=q.回, 向き=q.向き, m=f["m"][i], gross=gross, net=gross - fee - (swap * g[i] / A if q.向き > 0 else 0), net2=gross - 2 * fee - (swap * g[i] / A if q.向き > 0 else 0))))
    return pd.concat(out, ignore_index=True)


def monthly(T, col):
    return np.bincount(T.m.to_numpy(), T[col].to_numpy() * .25, NM)[:NM]                 # 1回0.5%、2つの回で半分ずつ


def stab(v):
    return float(v.mean() / v.std(ddof=1) * 12 ** .5)


def tval(v):
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def load(coins):
    return {(a, h): feats(bars(a, h)) for a in coins for h in (0, 12)}


def first(F, a):
    """数え始められる月（ATR の真ん中が出てから次の月）"""
    f = F[a, 12]
    return max(int(f["m"][np.isfinite(f["med"])][0]) + 1, M0)


def check():
    P, ref, T0 = settings(True)
    print(P.to_string(index=False))
    F = load(["BTC", "ETH"] + NEW)
    T = pd.concat([rows("BTC", P, F, BTC_COST, BTC_SWAP), rows("ETH", P, F)])
    v = monthly(T, "net")[M0:]
    print("BTC と ETH に当てた時：安定度", r4(stab(v), 3), "　今までの道具", r4(stab(ref), 3), "　月ごとの相関", r4(np.corrcoef(v, ref)[0, 1], 5), "　取引", len(T), "と", int((T0.trade if "trade" in T0 else T0.R != 0).sum()))
    assert np.corrcoef(v, ref)[0, 1] > .998
    bad = n = 0
    for a in ("XRP", "AVAX", "TRX"):
        X = rows(a, P, F)
        for h in (0, 12):
            q = bars(a, h)
            o, hi, lo, c = (q[k].to_numpy() for k in ("open", "high", "low", "close"))
            tr = [np.nan] + [max(hi[i], c[i - 1]) - min(lo[i], c[i - 1]) for i in range(1, len(o))]
            tr[0] = hi[0] - lo[0]
            rel = [np.nan] * len(o)
            for i in range(14, len(o)):
                rel[i] = np.mean(tr[i - 14:i]) / o[i]
            got = []
            for i in range(14, len(o)):
                w = P[(P.年 == q.index[i].year) & (P.回 == h)]
                if not len(w):
                    continue
                w = w.iloc[0]
                past = [x for x in rel[max(0, i - 364):i + 1] if np.isfinite(x)]
                if len(past) < 120 or hi[i - 1] <= lo[i - 1]:
                    continue
                if w.平均 and not w.向き * (o[i] - np.mean(c[i - int(w.平均):i])) > 1e-9 * o[i]:
                    continue
                if (w.日 == "静か" and rel[i] > np.median(past)) or (w.日 == "荒い" and rel[i] <= np.median(past)):
                    continue
                g = o[i] + w.向き * w.線 * (hi[i - 1] - lo[i - 1])
                if (hi[i] >= g) if w.向き > 0 else (lo[i] <= g):
                    got.append(w.向き * (c[i] - g) / (rel[i] * o[i]))
            have = X[X.回 == h].gross.to_numpy()
            n += len(got)
            bad += len(got) != len(have) or np.abs(np.array(got) - have).max() > 1e-9
    print("1日ずつの数え直し", n, "回、違い", bad)
    assert bad == 0
    print("数え始めの月", {a: f"{2017 + first(F, a) // 12}-{first(F, a) % 12 + 1:02d}" for a in NEW})


def run():
    P, rng = settings(), np.random.default_rng(62)
    F = load(["BTC", "ETH"] + NEW)
    f0 = {a: first(F, a) for a in NEW}
    X = {a: rows(a, P, F) for a in NEW}
    X = {a: x[x.m >= f0[a]] for a, x in X.items()}
    B = pd.concat([rows("BTC", P, F, BTC_COST, BTC_SWAP), rows("ETH", P, F)])
    B = B[B.m >= M0]
    act = np.array([sum(f0[a] <= m for a in NEW) for m in range(NM)], float)
    ten = lambda c: (sum(monthly(X[a], c) for a in NEW) / np.maximum(act, 1))[M0:]      # noqa: E731
    g, v, v2 = ten("gross"), ten("net"), ten("net2")
    b, bg = monthly(B, "net")[M0:] / 2, monthly(B, "gross")[M0:] / 2
    # でたらめ：同じ銘柄・同じ回・同じ年の好きな日に、始値で入って24時間
    fake = np.zeros((1000, NM))
    for a in NEW:
        for q in P.itertuples():
            f = F[a, q.回]
            n = int(((X[a].回 == q.回) & (X[a].d.dt.year == q.年)).sum())
            z = np.where((f["y"] == q.年) & (f["m"] >= f0[a]) & np.isfinite(f["med"]))[0]
            if not n or not len(z):
                continue
            i = z[np.argsort(rng.random((1000, len(z))), 1)[:, :n]]
            u = q.向き * (f["c"][i] - f["o"][i]) / f["atr"][i] * .25
            np.add.at(fake, (np.repeat(np.arange(1000), n), f["m"][i].ravel()), u.ravel())
    fm = (fake / np.maximum(act, 1))[:, M0:].mean(1)
    A = pd.concat(X.values())
    late = A.m >= 84
    l = [tval(g) >= 2 and g.mean() > np.quantile(fm, .95), A[late].gross.mean() > 0 and tval(g[60:]) >= 1]
    pr = []
    for p, q in itertools.combinations(NEW, 2):
        s = max(f0[p], f0[q])
        w = (monthly(X[p], "net") + monthly(X[q], "net"))[s:]
        pr.append(dict(組=f"{p}・{q}", 安定度=stab(w), 二〇二一年から=stab((monthly(X[p], "net") + monthly(X[q], "net"))[max(s, 48):]), 二〇二四年から=stab((monthly(X[p], "net") + monthly(X[q], "net"))[84:])))
    pr = pd.DataFrame(pr)
    l.append(pr.安定度.median() >= .5)
    R = dict(取引=len(A), 費用の前の1回R=r4(A.gross.mean(), 3), t=r4(tval(g)), でたらめの真ん中と95点=f"{np.median(fm):.3f}・{np.quantile(fm, .95):.3f}", 本物の月平均=r4(g.mean(), 3), 二〇二四年からの1回R=r4(A[late].gross.mean(), 3), 二〇二四年からのt=r4(tval(g[60:])), 組の真ん中=r4(pr.安定度.median()), 組の幅=f"{pr.安定度.quantile(.1):.2f}〜{pr.安定度.quantile(.9):.2f}", 組の真ん中_2021年から=r4(pr.二〇二一年から.median()), 組の真ん中_2024年から=r4(pr.二〇二四年から.median()), BTCとETH=r4(stab(b)), BTCとETH_2021年から=r4(stab(b[24:])), BTCとETH_2024年から=r4(stab(b[60:])), 十銘柄の平均の安定度=r4(stab(v)), 費用2倍=r4(stab(v2)), 線="".join("○" if q else "×" for q in l))
    for k, x in R.items():
        print("　", k, x)
    pd.DataFrame([R]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    pr.round(3).to_csv(os.path.join(OUT, "pairs.csv"), index=False)
    Y = []
    for y in range(2019, 2027):
        i = slice(12 * (y - 2019), 12 * (y - 2018))
        z, w = A[A.d.dt.year == y], B[B.d.dt.year == y]
        Y.append(dict(年=y, 設定_朝=" ".join(map(str, P[(P.年 == y) & (P.回 == 0)].iloc[0, 2:])), 設定_夜=" ".join(map(str, P[(P.年 == y) & (P.回 == 12)].iloc[0, 2:])), 十銘柄の回数=len(z), 費用の前R=r4(z.gross.mean(), 3), 費用の後R=r4(z.net.mean(), 3), プラスの銘柄=f"{int((z.groupby('coin').net.sum() > 0).sum())}/{z.coin.nunique()}", BTCとETHの回数=len(w), BTCとETH_費用の前R=r4(w.gross.mean(), 3), BTCとETH_費用の後R=r4(w.net.mean(), 3), 十銘柄の月の和=r4(v[i].sum()), BTCとETHの月の和=r4(b[i].sum())))
    Y = pd.DataFrame(Y)
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    E = []
    for a in NEW:
        w, u = monthly(X[a], "net")[f0[a]:], monthly(X[a], "gross")[f0[a]:]
        E.append(dict(銘柄=a, 始まり=f"{2017 + f0[a] // 12}-{f0[a] % 12 + 1:02d}", 回数=len(X[a]), 費用の前R=r4(X[a].gross.mean(), 3), t=r4(tval(u)), 費用の後R=r4(X[a].net.mean(), 3), 安定度=r4(stab(w)), 二〇二四年から=r4(stab(monthly(X[a], "net")[84:])), BTCとETHとの相関=r4(np.corrcoef(w, b[f0[a] - M0:])[0, 1])))
    for a in ("BTC", "ETH"):
        z = B[B.coin == a]
        w, u = monthly(z, "net")[M0:], monthly(z, "gross")[M0:]
        E.append(dict(銘柄=a + "（見つけた銘柄）", 始まり="2019-01", 回数=len(z), 費用の前R=r4(z.gross.mean(), 3), t=r4(tval(u)), 費用の後R=r4(z.net.mean(), 3), 安定度=r4(stab(w)), 二〇二四年から=r4(stab(w[60:])), BTCとETHとの相関=""))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "coins.csv"), index=False)
    print(E.to_string(index=False))
    # BTC も ETH も入らなかった回だけ
    key = set(zip(B.d, B.回))
    in_ = np.array([(d, h) in key for d, h in zip(A.d, A.回)])
    H = []
    for nm, z in (("BTC か ETH も入った回", A[in_]), ("BTC も ETH も入らなかった回", A[~in_])):
        for y0, y1 in ((2019, 2026), (2019, 2020), (2021, 2023), (2024, 2026)):
            u = z[(z.d.dt.year >= y0) & (z.d.dt.year <= y1)]
            w = np.bincount(u.m, u.gross, NM)[12 * (y0 - 2017):12 * (y1 - 2016)][:95]
            H.append(dict(回=nm, 年=f"{y0}〜{y1}", 回数=len(u), 費用の前R=r4(u.gross.mean(), 3), 月ごとのt=r4(tval(w)), 費用の後R=r4(u.net.mean(), 3)))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "alone.csv"), index=False)
    print(H.to_string(index=False))


def more():
    """後から足した確かめ（判定は変えない）：費用をそろえた比べ、費用の前の比べ、10銘柄が自分の成績で選び直した時"""
    P = settings()
    F = load(["BTC", "ETH"] + NEW)
    f0 = {a: first(F, a) for a in NEW}
    X = {a: rows(a, P, F) for a in NEW}
    Y = {a: rows(a, P, F, BTC_COST, BTC_SWAP) for a in NEW}              # BTC と同じ費用で回せたとしたら
    B, E = rows("BTC", P, F, BTC_COST, BTC_SWAP), rows("ETH", P, F)
    out = []

    def line(nm, f, ref):
        v = {}
        for t0, tx in ((24, "2019年から"), (48, "2021年から"), (84, "2024年から")):
            q = [stab(f(p, q)[max(f0[p], f0[q], t0):]) for p, q in itertools.combinations(NEW, 2)]
            r = stab(ref[t0:])
            v.update({f"45組の真ん中_{tx}": r4(np.median(q)), f"BTCとETH_{tx}": r4(r), f"BTCとETHより上の組_{tx}": int((np.array(q) > r).sum())})
        out.append(dict(比べ方=nm, **v))
    line("費用の前", lambda p, q: monthly(X[p], "gross") + monthly(X[q], "gross"), monthly(B, "gross") + monthly(E, "gross"))
    line("費用の後（片方は BTC、もう片方は ETH と同じ費用）", lambda p, q: (monthly(X[p], "net") + monthly(Y[q], "net") + monthly(Y[p], "net") + monthly(X[q], "net")) / 2, monthly(B, "net") + monthly(E, "net"))
    line("費用の後（どちらも ETH と同じ費用）", lambda p, q: monthly(X[p], "net") + monthly(X[q], "net"), monthly(rows("BTC", P, F), "net") + monthly(E, "net"))
    # 自分の成績で毎年選び直した時
    ST = [(k, n, s, v) for k in (.3, .4, .5, .6, .7, .8, 1.0, 1.2) for n in (0, 3, 5, 10, 20, 50) for s in (1, -1) for v in ("なし", "静か", "荒い")]

    def grid(a, cost=COST, swap=SWAP):
        R = np.zeros((2, len(ST), NM))
        for i, h in enumerate((0, 12)):
            f = F[a, h]
            for j, (k, n, s, v) in enumerate(ST):
                hit, g = hits(f, k, n, s, v)
                q = np.where(hit)[0]
                r = (s * (f["c"][q] - g[q]) - cost * g[q] - (swap * g[q] if s > 0 else 0)) / f["atr"][q] * .25
                z = (f["m"][q] >= 0) & (f["m"][q] < NM)
                R[i, j] = np.bincount(f["m"][q][z], r[z], NM)
        return R

    def walk(R, m0):
        """毎年1月、数え始めてから12か月以上あれば、それまでの安定度で1つ選ぶ（入った月が6割以上・平均プラスだけ）"""
        v = np.full(NM, np.nan)
        for b in range(24, NM, 12):
            if b - m0 < 12:
                continue
            w = np.zeros(NM)
            for i in range(2):
                tr = R[i][:, m0:b]
                sd = tr.std(1)
                sc = np.where((sd > 0) & ((tr != 0).mean(1) >= .6) & (tr.mean(1) > 0), tr.mean(1) / np.where(sd > 0, sd, 1), -np.inf)
                if np.isfinite(sc.max()):
                    w += R[i][np.argmax(sc)]
            v[b:b + 12] = w[b:b + 12]
        return v
    G = {a: grid(a) for a in NEW + ["ETH"]}
    G["BTC"] = grid("BTC", BTC_COST, BTC_SWAP)
    st0 = {a: int(F[a, 12]["m"][np.isfinite(F[a, 12]["med"])][0]) + 1 for a in G}
    fin = lambda v, t: stab(v[t:][np.isfinite(v[t:])])                   # noqa: E731
    W = {(p, q): walk(G[p] + G[q], max(st0[p], st0[q])) for p, q in itertools.combinations(NEW, 2)}
    w0 = walk(G["BTC"] + G["ETH"], max(st0["BTC"], st0["ETH"]))
    v = {}
    for t0, tx in ((24, "2019年から"), (48, "2021年から"), (84, "2024年から")):
        q = np.array([fin(w, t0) for w in W.values()])
        v.update({f"45組の真ん中_{tx}": r4(np.median(q)), f"BTCとETH_{tx}": r4(fin(w0, t0)), f"BTCとETHより上の組_{tx}": int((q > fin(w0, t0)).sum())})
    out.append(dict(比べ方="それぞれの組が、自分の成績で毎年選び直す（費用は ETH と同じ、BTC だけ BTC の費用）", **v))
    D = pd.DataFrame(out)
    D.to_csv(os.path.join(OUT, "more.csv"), index=False)
    print(D.T.to_string(header=False))


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
