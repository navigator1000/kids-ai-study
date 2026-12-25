#!/usr/bin/env python3
"""形 A の守りと、数え直しに渡す数字（第154部、2026-12-25）。計画書 research/form_a_start.md。

使い方
  python3 -I -W ignore project/tools/op_lab.py export <kn の npz> <sv の npz> <kw の npz> <書き出す npz>
  python3 -I -W ignore project/tools/op_lab.py guard <書き出した npz> <sv の npz> <kr_lab.py run が書き出した月の円の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "form_a_start")
JA = dict(b="ドル円の仲値の後の売り", e="ユーロドルの2時間の売り", n="夜だけの日本株", y="権利日の前の高配当株", g="金", t="暗号資産のトレンド")
YEN, PUT = 161.53, 168_750
FEE = dict(b=.006 * 30_000 * 74 / 12, e=.00007 * 10_000 * YEN * 250 / 12)
CUT_N, CUT_Y = .748, .75


def export():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "look", *ARG[:3]]
    import ok_lab as A
    J, W, K, Q = A.J, A.W, A.K, A.Q
    A.load()
    bk = []
    r, _ = A.leg(3, 0, one=PUT / 9, times=2.0, book=bk)
    r0, _ = A.leg(3, 0, one=PUT / 9, times=0.0)
    y, y0 = Q.month(r), Q.month(r0)
    np.savez_compressed(ARG[3], yen=y, cost=y0 - y, month=np.array([m for m, *_ in bk]), code=np.array([[str(K.CODE[i]) for i in j] for *_, j in bk]))
    rows = []
    for m, b, j in bk:
        e = min(J.EV[m], len(W.DAY) - 1)
        for i in j:
            one = float(np.clip(np.floor(PUT / 9 / J.T.Y[b, i]), 1, 99))
            rows.append(dict(権利の月=str(np.datetime64("2009-01") + m), 買った日=str(W.DAY[b]), 売った日=str(W.DAY[e]) if J.EV[m] < len(W.DAY) else "（まだ持っている）", 番号=K.CODE[i], 会社=K.NAME[i], 買った値段=round(float(J.T.Y[b, i]), 1), 株数=int(one),
                             一年前の配当の利回り=round(100 * float(J.DIV[m - 12][i] / J.T.C[b, i]), 2), 配当込みの上がり=round(100 * float(J.TR[e, i] / J.TR[b, i] - 1), 2), 二千銘柄の平均=round(100 * J.avg(b, e), 2)))
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(OUT, "trades.csv"), index=False)
    print("取引の一覧", len(B), "行　", B.買った日.min(), "〜", B.買った日.max())
    # いま（データの最後の日）の値段で、次の権利付き最終日（12月28日）に買う候補
    d = len(W.DAY) - 1
    m = 218                                                              # 2027年3月
    P = np.asarray(J.order(d)[:2000], int)
    P = P[J.MEM[m - 12][P] & J.T.CANBUY[d, P] & (J.T.Y[d, P] <= PUT / 9)]
    P = P[np.isfinite(J.T.C[J.EV[m - 12] - 20:J.EV[m - 12] + 1, P]).sum(0) >= 10]
    s = J.DIV[m - 12][P] / J.T.C[d, P]
    j = P[np.argsort(-s, kind="stable")[:8]]
    two = lambda i, q: float(J.DIV[q][i]) if q in J.DIV else np.nan      # noqa: E731
    N = pd.DataFrame([dict(番号=K.CODE[i], 会社=K.NAME[i], 終値=round(float(J.T.Y[d, i]), 1), 株数=int(np.clip(np.floor(PUT / 9 / J.T.Y[d, i]), 1, 99)), 二〇二六年三月の配当=round(two(i, m - 12), 2), 二〇二五年三月の配当=round(two(i, m - 24), 2), 利回り=round(100 * two(i, m - 12) / float(J.T.C[d, i]), 2)) for i in j])
    N.to_csv(os.path.join(OUT, "next_picks.csv"), index=False)
    print("次に買う候補（", str(W.DAY[d]), "の終値で。候補の数", len(P), "）\n" + N.to_string(index=False))
    H = B[B.売った日 == "（まだ持っている）"]
    print("この形を回していたら、いま持っている銘柄\n" + H.drop(columns=["売った日"]).to_string(index=False))


def fall(v):
    q = np.cumsum(v, 1)
    return np.maximum.accumulate(np.maximum(q, 0), 1) - q


def line(good, step):
    top, x = fall(good).max(1), step
    while (top >= x - 1e-9).mean() > .10:
        x += step
    return x


hit = lambda v, x, m: 100 * float((fall(v)[:, :m].max(1) >= x - 1e-9).mean())   # noqa: E731


def guard():
    os.makedirs(OUT, exist_ok=True)
    Z, H, N = (np.load(a) for a in ARG[:3])
    i, j = np.arange(120) % 24, np.arange(120) % 20
    c5 = dict(zip("besgt", H["cut"]))
    cut = dict(b=c5["b"], e=c5["e"], n=CUT_N, y=CUT_Y, g=c5["g"], t=c5["t"])
    V = {k: a * H[k][i][:, 108:] for k, a in dict(b=1, e=1, g=.75, t=.75).items()}      # 2019年1月〜2026年11月、120通り
    V["n"], V["y"] = N["yen"][j][:, 120:215], np.tile(Z["yen"][120:215], (120, 1))
    mean = {k: v.mean(1, keepdims=True) for k, v in V.items()}
    dead = dict(b=-FEE["b"], e=-FEE["e"], g=0.0, t=0.0, n=-N["tick"][:, 120:215].mean(), y=-Z["cost"][120:215].mean())
    G = {k: v - (1 - cut[k]) * mean[k] for k, v in V.items()}
    B = {k: v - mean[k] + dead[k] for k, v in V.items()}
    rng = np.random.default_rng(131)                                     # 第131部と同じくじ
    a, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    P = {(k, d): (B if d else G)[k][a[:, None], tt] for k in V for d in (0, 1)}
    tot = lambda bad: sum(P[k, int(k in bad)] for k in V)                # noqa: E731
    R = []
    for nm, bad in (("6つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in JA), ("日本株の2つが同時に効かない", "ny"), ("国内FX の2つが同時に効かない", "be"), ("現物の4つが同時に効かない", "nygt"), ("6つとも効かない", "benygt")):
        y = tot(bad)[:, :12].sum(1)
        R.append(dict(世界=nm, 記号=bad, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
    R = pd.DataFrame(R)
    R.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    print(R.round(0).to_string(index=False), "\n効かない時の1年の費用（円）", {JA[k]: round(12 * v) for k, v in dead.items() if v})
    L = []
    for nm, good, bad, st in (("全体（6つの合計）", tot(""), tot("benygt"), 1000), *((JA[k], P[k, 0], P[k, 1], 500) for k in "beny")):
        x = line(good, st)
        L.append(dict(線=nm, 円=x, 間違ってやめる3年=hit(good, x, 36), 気づける1年=hit(bad, x, 12), 気づける2年=hit(bad, x, 24), 気づける3年=hit(bad, x, 36)))
    L = pd.DataFrame(L).set_index("線")
    L.round(1).to_csv(os.path.join(OUT, "stops.csv"))
    print(L.round(1).to_string())
    X = sum(V.values())
    deep, x = fall(X).max(1), L.円.iloc[0]
    full = sum(a_ * H[k][i] for k, a_ in dict(b=1, e=1, g=.75, t=.75).items())[:, 41:] + N["yen"][j][:, 53:215] + np.tile(Z["yen"][53:215], (120, 1))      # 2013年6月から
    y12 = lambda z: np.array([[v[q:q + 12].sum() for q in range(z.shape[1] - 11)] for v in z])      # noqa: E731
    print("本当の並び（2019年から）で全体の線に触れる組", round(100 * float((deep >= x).mean()), 1), "%　いちばん深い月末の落ち込みの真ん中", round(np.median(deep)), "　2013年6月からの、12か月のいちばん悪い合計", round(np.median(y12(full).min(1))), "　いまの、いちばん高い所からの下がり", round(np.median(fall(full)[:, -1])))
    n12, z12 = y12(N["yen"][:, 19:215]), y12(Z["yen"][None, 53:215])
    f = lambda k: 12 * float(np.median(mean[k])) * cut[k]                # noqa: E731
    bad8 = dict(夜だけの日本株=float(np.median(n12.min(1))), 権利日の前の高配当株=-.5 * PUT, 金=-.15 * PUT, 暗号資産のトレンド=0.0, ドル円=f("b"), ユーロドル=f("e"))
    print("2008年のような年の1年の合計（円）", {k: round(v) for k, v in bad8.items()}, "合計", round(sum(bad8.values())), "　高配当株の、いちばん悪い12か月（2013年6月から）", round(float(z12.min())))
    yr = pd.DataFrame(dict(年=range(2014, 2027), 円=[np.median(full[:, 12 * (y - 2014) + 7:12 * (y - 2014) + 19].sum(1)) for y in range(2014, 2027)]))
    yr.round(-2).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print("年ごとの円（割り引きなし、2026年は11月まで）", dict(zip(yr.年, yr.円.round(-2).astype(int))))
    one, ny = R[R.記号.str.len() == 1], R[R.記号 == "ny"].iloc[0]
    G_ = [("2. どれか1つが効かなくなっても、1年の真ん中がプラスで、マイナスが20%以下", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん高いマイナス{one.一年のマイナス.max():.0f}%"),
          ("3. 日本株の2つが同時に効かなくなっても、1年の真ん中がプラス", ny.一年の真ん中 > 0, f"{ny.一年の真ん中:,.0f}円、マイナス{ny.一年のマイナス:.0f}%"),
          ("4. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", L.気づける2年.iloc[0] >= 70, f"線{x:,.0f}円、{L.気づける2年.iloc[0]:.0f}%"),
          ("5. 本当の並びで、全体の線に触れる組が10%以下", (deep >= x).mean() <= .10, f"{100 * (deep >= x).mean():.1f}%")]
    pd.DataFrame(G_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G_:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(export=export, guard=guard)[CMD]()
