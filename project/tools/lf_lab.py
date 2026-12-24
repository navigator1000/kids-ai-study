#!/usr/bin/env python3
"""荒れた日の買い指値を毎時に分けて置く形の、確かめ（第108部の続き、2026-12-24）。計画書 research/split_hours.md の「本物かどうかの確かめ」。

使い方：python3 -I -u -W ignore project/tools/lf_lab.py prep|run <暗号> <金> <時間足> <1分足> <rh_lab.py の作った場所（12月の1分足）> <作る場所>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, FOUR, RH, BOX = sys.argv[1], sys.argv[2:6], sys.argv[6], sys.argv[7]
sys.argv = ["x", *FOUR, "x"]
import sc9_lab as D                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "split_hours")
COST, DAYC, NF = dict(BTC=.0005, ETH=.0008), .0004, 96
TWO = ("BTC", "ETH")
KS = {"分けない": [0], "3組（2時間おき）": [10, 0, 2], "4組（3時間おき）": [0, 3, 6, 9], "6組（2時間おき）": [0, 2, 4, 6, 8, 10], "12組（毎時）": list(range(12))}
stab = lambda x: D.S.stab(x)                                             # noqa: E731
r4 = lambda x, n=2: f"{float(x):.{n}f}"                                  # noqa: E731


def ready():
    D.prep()
    D.S.COST.update(COST)
    D.S.RATE.update(BTC=DAYC * 360, ETH=DAYC * 360)
    for x in D.XS.values():
        n = len(x["o"])
        x["nt"] = ((np.arange(n) + 180) // 1440).astype(x["nt"].dtype)
        q = pd.date_range(str(D.S.START), periods=n, freq="min")
        x["can"] = x["can"] & ~np.asarray((q.dayofweek == 5) & (q.hour < 2))


def fake(k):
    """でたらめ1回：荒れの印と値幅を、どの時刻も同じ日数だけずらす。12の時刻 × 95か月"""
    sh = int(np.random.default_rng(10800 + k).integers(60, 3392 - 60))
    return np.stack([D.walk(D.table(60 * h, sh), *D.MAIN, 1)[0] for h in range(12)])


def real(h):
    """本物：12の月。BTC だけ・ETH だけの分、5分・15分遅れ、約定を0.1%きびしく、費用2倍、Vantage の費用、見ていない2015〜17年"""
    TB = D.table(60 * h)
    late, hard = {m: D.table(60 * h, 0, m) for m in (5, 15)}, D.table(60 * h, 0, 0, .001)
    o = dict(x=[], BTC=[], ETH=[], d5=[], d15=[], hard=[], hard2=[])
    n = []
    for r in range(12):
        y, c, pk = D.walk(TB, *D.MAIN, r + 1)
        o["x"].append(y)
        for a in TWO:
            net = D.C.net_of(TB, (a,))[0] / 2
            o[a].append(D.R.follow_m(net, pk))
        for k, T in (("d5", late[5]), ("d15", late[15]), ("hard", hard)):
            o[k].append(D.walk(TB, *D.MAIN, r + 1, 1.0, T)[0])
        o["hard2"].append(D.walk(TB, *D.MAIN, r + 1, 2.0, hard)[0])
        n.append(c / 7.92)
        if r == 0:
            top = pk[-1][2]
    U, cnt = np.zeros((2, 24)), 0
    for j, x in enumerate(TWO):
        v = D.oldrun([D.ENT[i] for i in top], x, off=60 * h)
        t = pd.to_datetime((v[:, 1] + D.E.MN(D.E.OLDF[x])).astype(np.int64) * 60, unit="s")
        k = np.asarray((t.year - 2015) * 12 + t.month - 8)
        ok = (k >= 0) & (k < 24) & ~np.asarray((t.dayofweek == 5) & (t.hour < 2))
        g = (v[:, 4] - COST[x] - DAYC * np.maximum(1, np.round((v[:, 3] - v[:, 2]) / 1440))) * v[:, 5] / len(top)
        U[j] = np.bincount(k[ok], g[ok], 24)
        cnt += int(ok.sum())
    return {k: np.stack(v) for k, v in o.items()}, n, U, cnt, [D.sname(D.ENT[i]) for i in top]


def prep():
    ready()
    os.makedirs(BOX, exist_ok=True)
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(real, range(12), 1)
        print("本物まで", flush=True)
        F = np.stack(p.map(fake, range(NF), 2))
    np.savez_compressed(os.path.join(BOX, "ladder.npz"), F=F, n=np.array([q[1] for q in R]), U=np.array([q[2] for q in R]), cnt=np.array([q[3] for q in R]), **{k: np.stack([q[0][k] for q in R]) for k in R[0][0]})
    pd.DataFrame({f"{(9 + h) % 24}時・{(21 + h) % 24}時": q[4] for h, q in enumerate(R)}).T.to_csv(os.path.join(BOX, "top2026.csv"))
    print("書いた", F.shape)


def run():
    z = np.load(os.path.join(BOX, "ladder.npz"))
    rows = []
    for nm, hs in KS.items():
        sets = sorted({tuple(sorted((h + b) % 12 for h in hs)) for b in range(12)})
        for lab, x in (("見たまま", z["x"]), ("5分遅れ", z["d5"]), ("15分遅れ", z["d15"]), ("指値を0.1%抜けた時だけ約定", z["hard"]), ("同じ＋費用2倍", z["hard2"]), ("BTC だけ", z["BTC"]), ("ETH だけ", z["ETH"])):
            v = np.array([[stab(x[list(s), r].mean(0)[53:]), stab(x[list(s), r].mean(0))] for s in sets for r in range(12)])
            rows.append(dict(分け方=nm, 見方=lab, 一位の窓=np.median(v[:, 0]), 二〇一九年から=np.median(v[:, 1]), 一位を超えた割合=100 * (v[:, 0] > 1.273).mean()))
        f = np.array([[stab(q[list(s)].mean(0)), stab(q[list(s)].mean(0)[53:])] for q in z["F"] for s in sets])
        a = np.array([[stab(z["x"][list(s), r].mean(0)), stab(z["x"][list(s), r].mean(0)[53:])] for s in sets for r in range(12)])
        m = np.median(a, 0)
        rows.append(dict(分け方=nm, 見方="でたらめ（真ん中）", 一位の窓=np.median(f[:, 1]), 二〇一九年から=np.median(f[:, 0]), 一位を超えた割合=100 * (f[:, 1] > 1.273).mean()))
        rows.append(dict(分け方=nm, 見方="でたらめの95%点", 一位の窓=np.quantile(f[:, 1], .95), 二〇一九年から=np.quantile(f[:, 0], .95), 一位を超えた割合=np.nan))
        rows.append(dict(分け方=nm, 見方="本物以上だったでたらめ（%）", 一位の窓=100 * (f[:, 1] >= m[1]).mean(), 二〇一九年から=100 * (f[:, 0] >= m[0]).mean(), 一位を超えた割合=np.nan))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "ladder_checks.csv"), index=False)
    print(T.pivot(index="見方", columns="分け方", values="二〇一九年から").reindex(T.見方.unique())[list(KS)].round(2).to_string(), "\n↑2019年から　↓1位と同じ窓\n", T.pivot(index="見方", columns="分け方", values="一位の窓").reindex(T.見方.unique())[list(KS)].round(2).to_string())
    u = z["U"].sum(1)
    print("見ていない2015年8月〜2017年7月：時刻ごと", [r4(stab(v)) for v in u], "　12組を平均", r4(stab(u.mean(0))), "　BTC", r4(stab(z["U"][:, 0].mean(0))), "ETH", r4(stab(z["U"][:, 1].mean(0))) if z["U"][:, 1].any() else "なし", "約定", z["cnt"].sum(), "回（1つの時刻", r4(z["cnt"].mean(), 0), "回）")
    x = np.median(z["x"].mean(0), 0)
    y = z["x"].mean(0)
    print("12組：年ごとの R", {2019 + j: r4(np.median(y[:, 12 * j:12 * j + 12].sum(1))) for j in range(8)}, "　2021年を除く", r4(np.median([stab(np.r_[q[:24], q[36:]]) for q in y])), "　2022年から", r4(np.median([stab(q[36:]) for q in y])), "　約定", r4(z["n"].sum(0).mean() / 12, 0), "回/年（1組あたり）", len(x))


if __name__ == "__main__":
    dict(prep=prep, run=run)[CMD]()
