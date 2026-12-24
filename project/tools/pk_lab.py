#!/usr/bin/env python3
"""オススメの形の「毎年1月の選び直し」は要るのか（第81部、2026-12-24）。計画書 research/repick.md。

使い方：python3 -I -W ignore project/tools/pk_lab.py <12銘柄の1時間足> <12時間足> <cache_bw> check|run|more
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, D12, BW, CMD = sys.argv[1:5]
sys.argv = ["x", D1, D12, BW, "x"]
import ew_lab as EW                                                      # noqa: E402
BL, OC = EW.BL, EW.OC

OUT = os.path.join(HERE, "..", "research", "repick")
r4, stab, NM, M0, ST = BL.r4, BL.stab, BL.NM, BL.M0, BL.ST
FIX = ((.6, 20, 1, "なし"), (.6, 20, -1, "なし"))
for _a in OC.NEW:
    BL.COST[_a], BL.SW[_a] = BL.COST["ETH"], BL.SW["ETH"]


def day(a, s):
    """1時間足から作る、世界標準時の s 時に始まる24時間の足（BL.Day と同じ中身のうち、設定選びに要るものだけ）"""
    ix, o, h, l, c = EW.hourly(a)
    z = np.flatnonzero(ix.hour == s)[0]
    n = (len(ix) - z) // 24
    cut = lambda x: x[z:z + n * 24].reshape(n, 24)                       # noqa: E731
    D = BL.Day.__new__(BL.Day)
    D.d = ix[z:z + n * 24:24].normalize()
    D.o, D.h, D.l, D.c = cut(o)[:, 0], cut(h).max(1), cut(l).min(1), cut(c)[:, -1]
    p = np.r_[np.nan, D.c[:-1]]
    tr = np.nanmax(np.vstack([D.h - D.l, np.abs(D.h - p), np.abs(D.l - p)]), 0)
    D.atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    D.rng = np.r_[np.nan, (D.h - D.l)[:-1]]
    D.rel = D.atr / D.o
    D.med = pd.Series(D.rel).rolling(365, min_periods=120).median().to_numpy()
    D.ma = {n_: pd.Series(D.c).rolling(n_).mean().shift(1).to_numpy() for n_ in (3, 5, 10, 20, 50)}
    D.m = np.asarray((D.d.year - 2017) * 12 + D.d.month - 1)
    keep = D.m < NM
    for k in ("d", "o", "h", "l", "c", "atr", "rng", "rel", "med", "m"):
        setattr(D, k, getattr(D, k)[keep])
    D.ma = {k: v[keep] for k, v in D.ma.items()}
    return D


def first(D):
    """上場から3か月たった、最初の月"""
    return int(D.m[0]) + 3


def coins10(s):
    """10銘柄の、288通りの月の成績。[設定, 月]の合計と、月ごとの銘柄の数"""
    S, n = np.zeros((len(ST), NM)), np.zeros(NM)
    for a in OC.NEW:
        D = day(a, s)
        R = BL.grid_r(D, a)
        f = max(first(D), 0)
        S[:, f:] += R[:, f:]
        n[f:] += 1
    return S, n


def two_way(DD):
    """D 定番：0.6倍、20日平均の上なら買い・下なら売り"""
    return pd.concat([BL.legs(DD, [(M0, NM, st)]) for st in FIX], ignore_index=True)


def one(h):
    P = BL.pair(h)
    X = {s: coins10(s) for s in P}
    pool = {}
    for s, (DD, R) in P.items():
        S, n = X[s]
        a = S / np.maximum(n, 1)
        pool[s] = {"元": R, "A": a, "B": (S + R) / (n + 2)}
    out, pc, now = [], [], []
    v = sum(R.mean(0) for _, R in P.values())
    out.append(dict(始まり=h, 選び直し=0, 選び方="C", 安定度=stab(v[M0:]), 二二年から=stab(v[60:]), 年=24 * v[M0:].mean()))
    T = pd.concat([two_way(DD) for DD, _ in P.values()])
    v = BL.months(T)
    out.append(dict(始まり=h, 選び直し=0, 選び方="D", 安定度=stab(v[M0:]), 二二年から=stab(v[60:]), 年=24 * v[M0:].mean()))
    for r in range(12):
        for w in ("元", "A", "B"):
            pk = {s: BL.picks(pool[s][w], r) for s in P}
            T = pd.concat([BL.legs(DD, pk[s]) for s, (DD, _) in P.items()], ignore_index=True)
            v = BL.months(T)
            m0 = max(M0, max(p[0][0] for p in pk.values()))
            out.append(dict(始まり=h, 選び直し=r + 1, 選び方=w, 安定度=stab(v[m0:]), 二二年から=stab(v[60:]), 年=24 * v[m0:].mean()))
            for s, (_, R) in P.items():
                for b0, b1, st in pk[s]:
                    if st is None or b0 < M0 or b1 - b0 < 6:
                        continue
                    x = R[:, b0:b1].sum(1)
                    j = ST.index(st)
                    pc.append(dict(選び方=w, 月=b0, 上から=100 * (np.sum(x > x[j]) + .5 * np.sum(x == x[j]) - .5) / (len(x) - 1), 選んだ=x[j], 真ん中=float(np.median(x))))
    if h == 0:
        for s in P:
            for w in ("元", "A", "B"):
                R = pool[s][w][:, 11:NM]
                sd = R.std(1)
                sc = np.where((sd > 0) & ((R != 0).mean(1) >= .6) & (R.mean(1) > 0), R.mean(1) / np.where(sd > 0, sd, 1), -np.inf)
                k = np.argsort(-sc)[:3]
                now += [dict(回=f"日本時間{(s + 9) % 24}時", 選び方=w, 順=i + 1, 線=ST[j][0], 平均=ST[j][1], 向き="買い" if ST[j][2] > 0 else "売り", 日=ST[j][3], 安定度=r4(sc[j] * 12 ** .5)) for i, j in enumerate(k)]
    return out, pc, now


def check():
    # 1. 今の形を作り直す
    P = BL.pair(0)
    T = pd.concat([BL.legs(DD, BL.picks(R, 0)) for DD, R in P.values()])
    print("今の形（9時と21時・1月）：安定度", r4(stab(BL.months(T)[M0:]), 3), "（1.487前後）")
    # 2. 1時間足から作った BTC の24時間足と設定の成績が、15分足から作ったものと同じか
    for a in ("BTC", "ETH"):
        for s in (0, 12, 5):
            D, Q = day(a, s), BL.Day(a, s)
            i = pd.Index(D.d).get_indexer(Q.d)
            z = i >= 0
            e = np.abs(D.o[i[z]] / Q.o[z] - 1)
            R, W = BL.grid_r(D, a), BL.grid_r(Q, a)
            c = np.corrcoef(R[:, 12:].sum(1), W[:, 12:].sum(1))[0, 1]
            print(a, s, "時：始値の差の最大", r4(100 * np.nanmax(e), 3), "%　288通りの合計の相関", r4(c, 4), "　月ごとの差の最大", r4(np.abs(R[:, 14:] - W[:, 14:]).max(), 4))
            assert c > .99
    # 3. 10銘柄の成績の数え直し（12時間足から作る第62部の部品と比べる）
    F = OC.load(OC.NEW)
    bad = n = far = 0
    rng = np.random.default_rng(81)
    for a in OC.NEW:
        x = np.load(os.path.join(D1, a + ".npy"))[:, 0]                  # 取引所が止まって1時間足が抜けた月と、その次の月（平均に残るため）は比べない
        t = pd.to_datetime(x[np.flatnonzero(np.diff(x) > 3600)], unit="s")
        gap = set((t.year - 2017) * 12 + t.month - 1) | {NM - 1}         # 最後の日は、12時から始まる足が半分しかない
        use = np.array([m not in gap and m - 1 not in gap for m in range(NM)])
        for s in (0, 12):
            D = day(a, s)
            R = BL.grid_r(D, a)
            f = F[a, s]
            for j in rng.choice(len(ST), 40, replace=False):
                k, nn, sd, v = ST[j]
                hit, g = OC.hits(f, k, nn, sd, v)
                i = np.where(hit & (f["m"] >= first(D)) & (f["m"] < NM))[0]
                r = (sd * (f["c"][i] - g[i]) - BL.COST[a] * g[i] - (BL.SW[a] * g[i] if sd > 0 else 0)) / f["atr"][i] * .25
                w = np.bincount(f["m"][i], r, NM)[:NM]
                e = np.abs(w - R[j]) * (np.arange(NM) >= first(D))
                n += 1
                bad += (e * use * (np.arange(NM) >= first(D) + (2 if v == "なし" else 11))).max() > 1e-6      # 数え始めの日（値動きの真ん中が出る120日目）が、上場した日の扱いで1日ずれる。静か・荒いの境目は1年分の真ん中なので1年後から
                far += e.sum()
    print("10銘柄の設定ごとの成績の数え直し", n, "通り、違い", bad, "　取引所が止まった月も入れた、ずれの合計", r4(far / n, 3), "R（1通りあたり、9年分）")
    assert bad == 0
    # 4. 先を見ていないか：ある月より後の成績を変えても、その月までの選びは同じ
    R = P[0][1].copy()
    p1 = BL.picks(R, 0)
    R[:, 72:] = rng.normal(size=R[:, 72:].shape)
    p2 = BL.picks(R, 0)
    assert [x for x in p1 if x[0] <= 72] == [x for x in p2 if x[0] <= 72] and [x for x in p1 if x[0] > 72] != [x for x in p2 if x[0] > 72]
    print("後の成績を変えても、2023年1月までの選びは同じ")
    # 5. 上から何%か、の数え方
    x = np.arange(288.0)
    print("一番良い設定なら", 100 * (np.sum(x > x[287]) + .5 - .5) / 287, "%、一番悪い設定なら", 100 * (np.sum(x > x[0]) + .5 - .5) / 287, "%")


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(4) as pool:
        Q = pool.map(one, range(12), 1)
    W, C = pd.DataFrame([x for q in Q for x in q[0]]), pd.DataFrame([x for q in Q for x in q[1]])
    W.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    K = ["始まり", "選び直し"]
    B = W[W.選び方 == "元"].set_index(K)
    R = []
    for w in ("元", "A", "B", "C", "D"):
        q = W[W.選び方 == w]
        d = dict(選び方=w, 通り=len(q), 安定度=r4(q.安定度.median()), 二二年から=r4(q.二二年から.median()), 年=r4(q.年.median(), 1), 一番低い=r4(q.安定度.min()), 一番高い=r4(q.安定度.max()))
        if w in "AB":
            z = q.set_index(K).loc[B.index]
            d["元より上"] = int((z.安定度 > B.安定度).sum())
            d["元より上_2022"] = int((z.二二年から > B.二二年から).sum())
        if w in ("元", "A", "B"):
            c = C[C.選び方 == w]
            d["次の年は上から何%"] = r4(c.上から.median(), 1)
            d["上半分だった割合"] = r4(100 * (c.上から < 50).mean(), 0)
            d["選んだ設定の年"] = r4(2 * c.選んだ.mean(), 2)
            d["288通りの真ん中の年"] = r4(2 * c.真ん中.mean(), 2)
        R.append(d)
    R = pd.DataFrame(R).fillna("")
    R.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(R.to_string(index=False))
    q = {w: W[W.選び方 == w] for w in ("元", "A", "B", "C", "D")}
    g = {w: (q[w].安定度.median(), q[w].二二年から.median()) for w in q}
    d = {w: (g["元"][0] - g[w][0], g["元"][1] - g[w][1]) for w in q}
    a = "要る" if min(d["C"] + d["D"]) >= .1 else "選び直さないほうがよい" if max(d["C"]) <= -.1 or max(d["D"]) <= -.1 else "はっきりしない"
    b = [w for w in "AB" if max(d[w]) <= -.1 and (q[w].set_index(K).loc[B.index].安定度 > B.安定度).sum() >= 100]
    print("1. 選び直しは", a, "　2. 選び方を変える候補", b or "なし", "　3. 選ぶ力", "あり" if C[C.選び方 == "元"].上から.median() <= 30 else "はっきりしない")
    Y = C.assign(年=2017 + C.月 // 12).pivot_table(index="年", columns="選び方", values="上から", aggfunc="median").round(0)
    Y.to_csv(os.path.join(OUT, "rank_by_year.csv"))
    print("選んだ設定が、次の12か月に上から何%だったか（始まりの年ごと）\n", Y.T.to_string())
    N = pd.DataFrame([x for q in Q for x in q[2]])
    N.to_csv(os.path.join(OUT, "next2027.csv"), index=False)
    print("2026年11月までで選んだ、2027年の設定（上位3つ）\n", N.to_string(index=False))


def near(h):
    """D の近い形（線の高さ6 × 平均の日数4、上なら買い・下なら売り）と、D の中身。10銘柄にも当てる"""
    P = BL.pair(h)
    G, X = [], {s: coins10(s) for s in P}
    for k in (.4, .5, .6, .7, .8, 1.0):
        for n in (5, 10, 20, 50):
            pk = [(k, n, 1, "なし"), (k, n, -1, "なし")]
            T = pd.concat([BL.legs(DD, [(M0, NM, st)]) for DD, _ in P.values() for st in pk], ignore_index=True)
            v = BL.months(T)
            j = [ST.index(st) for st in pk]
            w = sum((S[j].sum(0) / np.maximum(c, 1)) for S, c in X.values())
            d = dict(始まり=h, 線=k, 平均=n, 安定度=stab(v[M0:]), 二二年から=stab(v[60:]), 十銘柄=stab(w[M0:]), 十銘柄_2022=stab(w[60:]))
            if (k, n) == (.6, 20):
                y = [24 * v[m:m + 12].mean() for m in range(M0, NM, 12)]
                d.update(回数=len(T) / 7.92, 買い=stab(BL.months(T[T.side > 0])[M0:]), 売り=stab(BL.months(T[T.side < 0])[M0:]), 二一から二三=stab(v[48:84]), 二四から二六=stab(v[84:]), 年=y)
            G.append(d)
    return G


def more():
    """後から足した確かめ（判定は変えない）：D の近い形と、見ていない10銘柄での D"""
    with mp.Pool(4) as pool:
        Q = pd.DataFrame([x for q in pool.map(near, range(12), 1) for x in q])
    T = Q.groupby(["線", "平均"])[["安定度", "二二年から", "十銘柄", "十銘柄_2022"]].median().round(2).reset_index()
    T.to_csv(os.path.join(OUT, "near.csv"), index=False)
    print("D の近い形24通り（始まりの時刻12通りの真ん中）\n", T.pivot(index="線", columns="平均", values="安定度").to_string(), "\n2022年から\n", T.pivot(index="線", columns="平均", values="二二年から").to_string(), "\n見ていない10銘柄（費用は ETH と同じ）\n", T.pivot(index="線", columns="平均", values="十銘柄").to_string())
    print("24通りの真ん中", T.安定度.median(), T.二二年から.median(), "　10銘柄", T.十銘柄.median(), T.十銘柄_2022.median())
    D = Q[(Q.線 == .6) & (Q.平均 == 20)]
    print("D の中身（真ん中）：1年の回数", r4(D.回数.median(), 0), "　買いだけ", r4(D.買い.median()), "　売りだけ", r4(D.売り.median()), "　2021〜23年", r4(D.二一から二三.median()), "　2024〜26年", r4(D.二四から二六.median()), "　10銘柄", r4(D.十銘柄.median()), r4(D.十銘柄_2022.median()))
    print("年ごと（1R＝1%、%）", dict(zip(range(2019, 2027), np.median(np.array(D.年.tolist()), 0).round(1))))


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
