#!/usr/bin/env python3
"""株価指数の下に、朝9時・夜9時の買い指値を置く形（オススメの形の裏返し、第18部、2026-12-24）。計画書 research/index_limit.md。

使い方（<時間足> は im_lab.py と同じ場所、<a144.npy> は ob_lab.py run が作る）
  python3 -I -W ignore project/tools/il_lab.py <時間足> check         道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/il_lab.py <時間足> run <a144.npy>   本番
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import im_lab as IM  # noqa: E402
import vb_lab as VB  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "index_limit")
ST = [(k, n, v) for k in VB.KS_ for n in VB.NS for v in VB.VOLS]
SYM, SWAP, FILL = {"NAS100": 0.0002, "SP500": 0.0002, "JPN225": 0.0004}, 0.079, 0.0002
PAIR = ("NAS100", "SP500")
NIGHT = np.array([1, 1, 1, 1, 3, 0, 0])                # 足の日付の曜日（月〜日）ごとの晩の数。Vantage の指数は金曜に3日分
NM, W0 = 119, 24                                       # 月の番号は2017年1月が0。売買は2019年1月（24）〜2026年11月（118）
r4, stab = IM.r4, IM.stab


def daily(H, h):
    """h 時（UTC）から24時間ずつの足。取引のあった時間が6時間に満たない日は数えない。next＝次の営業日の始値"""
    hr = H.t.to_numpy() // 3600
    g = H.assign(hr=hr).groupby((hr - h) // 24).agg(open=("o", "first"), high=("h", "max"), low=("l", "min"), close=("c", "last"), n=("hr", "size"))
    g = g[g.n >= 6].drop(columns="n")
    g.index = pd.to_datetime(g.index.to_numpy() * 86400, unit="s")
    return g


def feats(H, h):
    d = daily(H, h)
    f = VB.feats(d)
    f["wd"] = d.index.dayofweek.to_numpy()
    f["can"] = f["wd"] < 5                             # 日曜の夜の足（月曜の朝に開いてから）は値幅や平均には使うが、その回には入らない
    o = np.where(f["can"], f["o"], np.nan)
    f["next"] = np.r_[pd.Series(o).bfill().to_numpy()[1:], np.nan]      # 次の営業日の同じ時刻。金曜の回は月曜
    return f


def table(f, cost, sh=0, swap=SWAP, ks=None):
    """設定ごとの毎日の R [144 × 日]。sh≠0 は、入る日をずらして始値で買うでたらめ"""
    o, l, atr, rng, nx = (f[k] for k in ("o", "l", "atr", "rng", "next"))
    nt, R = NIGHT[f["wd"]], np.zeros((len(ST), len(o)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, (k, n, v) in enumerate(ST):
            if ks is not None and i not in ks:
                continue
            ok = (atr > 0) & (rng > 0) & np.isfinite(nx) & f["can"]
            if n:
                ok &= o > f["ma"][n]
            if v != "なし":
                ok &= (f["atrp"] <= f["med"]) if v == "静か" else (f["atrp"] > f["med"])
            e = o - k * rng
            hit = ok & (l <= e * (1 - FILL))
            if sh:
                hit, e = np.roll(hit, sh) & (atr > 0) & np.isfinite(nx) & f["can"], o
            R[i] = np.where(hit, (nx - e - cost * e - swap / 365 * nt * e) / atr, 0.0)
    return np.nan_to_num(R)


def monthly(f, R):
    m = np.asarray((f["idx"].year - 2017) * 12 + f["idx"].month - 1)
    b = (m >= 0) & (m < NM)
    M = np.zeros((len(R), NM))
    np.add.at(M.T, m[b], 0.5 * R[:, b].T)
    return M


def walk(R, X, m):
    """毎年 m 月に、2017年1月からその前の月までの成績で1つ選び直す（最初は2019年1月）"""
    bs, x, pk = [W0] + [b for b in range(W0 + m - 1, NM, 12) if b > W0], np.zeros(NM - W0), []
    for i, b in enumerate(bs):
        e, tr = bs[i + 1] if i + 1 < len(bs) else NM, R[:, :b]
        sc = VB.WL.stab_rows(tr)
        sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
        t = int(np.argmax(sc))
        pk.append((b, t if np.isfinite(sc[t]) else None))
        if np.isfinite(sc[t]):
            x[b - W0:e - W0] = X[t, b:e]
    return x, pk


def slow(H, h, st, cost):
    """部品を使わない数え直し：1時間足から1日ずつ組み立てて数える。返すのは {日付: R}"""
    k, n, v = st
    D = {}
    for t, o, hi, lo, c in zip(H.t, H.o, H.h, H.l, H.c):
        D.setdefault((int(t) // 3600 - h) // 24, []).append((o, hi, lo, c))
    S = [(d, b[0][0], max(q[1] for q in b), min(q[2] for q in b), b[-1][3]) for d, b in sorted(D.items()) if len(b) >= 6]
    out, tr, pr = {}, [], []
    for i, (d, o, hi, lo, c) in enumerate(S):
        if i >= 14 and i + 1 < len(S):
            atr, rng = sum(tr[-14:]) / 14, S[i - 1][2] - S[i - 1][3]
            pr.append(atr / o)
            ok = rng > 0 and (not n or (i >= n and o > sum(q[4] for q in S[i - n:i]) / n))
            w = pr[-365:]
            med = float(np.median(w)) if len(w) >= 120 else None
            if v != "なし":
                ok = ok and med is not None and ((pr[-1] <= med) if v == "静か" else (pr[-1] > med))
            e = o - k * rng
            j = next((q for q in range(i + 1, len(S)) if (S[q][0] + 3) % 7 < 5), None)
            if ok and lo <= e * (1 - FILL) and (d + 3) % 7 < 5 and j is not None:
                nt = {4: 3, 5: 0, 6: 0}.get((d + 3) % 7, 1)          # 1970-01-01 は木曜
                out[d] = (S[j][1] - e - cost * e - SWAP / 365 * nt * e) / atr
        tr.append(hi - lo if i == 0 else max(hi - lo, abs(hi - S[i - 1][4]), abs(lo - S[i - 1][4])))
    return out


def check():
    for nm in SYM:
        H = IM.hours(IM.MK[nm][0])
        for h in (0, 12):
            f = feats(H, h)
            print(nm, f"{(h + 9) % 24}時の足", len(f["o"]), "本、曜日ごと", {int(k): int(v) for k, v in zip(*np.unique(f["wd"], return_counts=True))}, f"　前の日の値幅の真ん中 {100 * np.nanmedian(f['rng'] / f['o']):.2f}%")
            js, same, tot = (0, 25, 62, 100, 143), 0, 0
            T = table(f, SYM[nm], ks=js)
            for j in js:
                b, a = slow(H, h, ST[j], SYM[nm]), {int(d.value // 86400 // 10**9): r for d, r in zip(f["idx"], T[j]) if r != 0}
                b = {d: r for d, r in b.items() if r != 0}
                tot += len(b)
                same += sum(d in a and abs(a[d] - r) < 1e-9 for d, r in b.items()) if len(a) == len(b) else -10**6
            w = slow(H, h, (0.55, 0, "なし"), SYM[nm])                # わざと違う深さ
            print("   5つの設定の取引", tot, "回、数え直しと同じ", same, "回", "OK" if same == tot > 300 else "ちがう", "　わざと深さを変えると違う回", abs(len(w) - int((T[25 if ST[25][0] == 0.4 else 0] != 0).sum())))
            assert same == tot > 300
        T = table(feats(H, 0), SYM[nm])
        y = (T != 0).sum(axis=1) / 9.9
        print("   1年の約定の回数（144通りの下・真ん中・上）", r4(y.min(), 0), r4(np.median(y), 0), r4(y.max(), 0))
    X = np.random.default_rng(5).normal(size=(144, NM))               # 選び直しは先の月を見ない
    a, p = walk(X, X, 1)
    Y = X.copy()
    Y[:, 60:] = np.random.default_rng(6).normal(size=(144, NM - 60))
    b, q = walk(Y, Y, 1)
    print("先の月を書き替えても、それより前の選び方と成績は同じ", (a[:60 - W0] == b[:60 - W0]).all() and [k for k in p if k[0] <= 60] == [k for k in q if k[0] <= 60])
    assert (a[:60 - W0] == b[:60 - W0]).all() and [k for k in p if k[0] <= 60] == [k for k in q if k[0] <= 60]


def fake(s):
    return stab(sum(walk(q, q, 1)[0] for q in (sum(monthly(FF[nm][h], table(FF[nm][h], SYM[nm], sh=s)) for nm in PAIR) for h in (0, 12))))


def run():
    os.makedirs(OUT, exist_ok=True)
    A = np.load(sys.argv[3])[:, W0:]
    assert A.shape == (144, NM - W0)
    F = {nm: {h: feats(IM.hours(IM.MK[nm][0]), h) for h in (range(24) if nm in PAIR else (0, 12))} for nm in SYM}
    one = {nm: {h: monthly(f, table(f, SYM[nm])) for h, f in F[nm].items()} for nm in SYM}
    M = {h: one["NAS100"][h] + one["SP500"][h] for h in range(24)}
    M2 = {h: sum(monthly(F[nm][h], table(F[nm][h], 2 * SYM[nm])) for nm in PAIR) for h in range(24)}
    X, X2 = {}, {}
    for h in range(12):
        for m in range(1, 13):
            X[h, m], X2[h, m] = (sum(walk(M[g], Q[g], m)[0] for g in (h, h + 12)) for Q in (M, M2))
    x, x2 = X[0, 1], X2[0, 1]
    n = min(len(F[nm][h]["o"]) for nm in PAIR for h in (0, 12))
    global FF
    FF = F
    with get_context("fork").Pool(4) as p:
        fk = np.array(p.map(fake, np.linspace(30, n - 30, 1000).astype(int).tolist(), chunksize=25))
    v, p95 = np.array([stab(q) for q in X.values()]), float(np.quantile(fk, .95))
    base, mix = np.array([stab(a) for a in A]), np.array([stab(a + q) for a, q in zip(A, X.values())])
    s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
    L1, L2 = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p95, np.median(v) >= .8
    L3, L4 = s[0] >= .5 and s[3] >= 0 and np.median(v) >= .5, np.median(mix) - np.median(base) >= .1
    rows = [dict(線=1, 内容="9時と21時・1月：2019年から／2021〜23年／2024〜26年／費用2倍／でたらめの95%点", 数字="／".join(f"{q:.2f}" for q in s + [p95]), 判定="○" if L1 else "×"),
            dict(線=2, 内容="144通りの真ん中（0.8以上）", 数字=f"{np.median(v):.2f}", 判定="○" if L2 else "×"),
            dict(線=3, 内容="△の線", 数字=f"{s[0]:.2f}・{s[3]:.2f}・{np.median(v):.2f}", 判定="○" if L3 else "×"),
            dict(線=4, 内容="オススメの形に足した時の見込み", 数字=f"{np.median(base):.3f} → {np.median(mix):.3f}（上がった通り {int((mix > base).sum())}/144）", 判定="○" if L4 else "×")]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False), "\n答え：", "★（仮）" if L1 and L2 else "△" if L3 else "×")
    w = np.array([stab(q[24:]) for q in X.values()])
    print(f"でたらめの真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= s[0]).sum())}/1000　144通り：下から10% {np.quantile(v, .1):.2f}、上から10% {np.quantile(v, .9):.2f}、2021年から {np.median(w):.2f}"
          f"　1年 {12 * x.mean():+.2f}%（9時と21時）{np.median([12 * q.mean() for q in X.values()]):+.2f}%（144通り）　月の相関 {np.median([np.corrcoef(a, q)[0, 1] for a, q in zip(A, X.values())]):.2f}")
    np.save(os.path.join(os.path.dirname(sys.argv[3]), "il144.npy"), np.array(list(X.values())))
    pk = {h: walk(M[h], M[h], 1)[1] for h in (0, 12)}
    name = lambda t: "休み" if t is None else "k={:g}・{}{}".format(ST[t][0], f"{ST[t][1]}日平均の上" if ST[t][1] else "平均なし", "" if ST[t][2] == "なし" else "・" + ST[t][2])      # noqa: E731
    P = [dict(始まり=f"{(h + 9) % 24}時", 年=2017 + b // 12, 設定=name(t), その年の損益=r4(M[h][t, b:b + 12].sum(), 2) if t is not None else 0) for h in (0, 12) for b, t in pk[h]]
    pd.DataFrame(P).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print(pd.DataFrame(P).to_string(index=False))
    each, tr = [], []
    for nm in SYM:                                     # 選んだ設定を、指数ごとに当てる
        z = np.zeros(NM - W0)
        for h in (0, 12):
            T = table(F[nm][h], SYM[nm])
            for i, (b, t) in enumerate(pk[h]):
                e = pk[h][i + 1][0] if i + 1 < len(pk[h]) else NM
                if t is not None:
                    z[b - W0:e - W0] += one[nm][h][t, b:e]
                    f = F[nm][h]
                    mo = np.asarray((f["idx"].year - 2017) * 12 + f["idx"].month - 1)
                    for j in np.flatnonzero((T[t] != 0) & (mo >= b) & (mo < e)):
                        en = f["o"][j] - ST[t][0] * f["rng"][j]
                        tr.append(dict(指数=nm, 始まり=f"{(h + 9) % 24}時", 日付=str(f["idx"][j].date()), 指値=r4(en), 閉じた値段=r4(f["next"][j]), 値動きパーセント=r4(100 * (f["next"][j] / en - 1), 4), R=r4(T[t][j], 4)))
        q = pd.DataFrame([k for k in tr if k["指数"] == nm])
        d = q.groupby("日付").R.sum()
        each.append(dict(指数=nm, 回数=len(q), 一回パーセント=r4(q["値動きパーセント"].mean() - 100 * SYM[nm], 3), 一回のR=r4(q.R.mean(), 4), t値=r4(d.mean() / d.std(ddof=1) * np.sqrt(len(d))), 勝率=r4(100 * (q.R > 0).mean(), 1), 安定度=r4(stab(z)), 前の期間=r4(stab(z[24:60])), 後の期間=r4(stab(z[60:])),
                         一年パーセント=r4(12 * z.mean()), 一番の負けのR=r4(q.R.min())))
    pd.DataFrame(each).to_csv(os.path.join(OUT, "each.csv"), index=False)
    pd.DataFrame(tr).to_csv(os.path.join(OUT, "trades.csv"), index=False)
    print(pd.DataFrame(each).to_string(index=False))
    yr = [dict(年=2019 + i, 九時と21時=r4(x[12 * i:12 * i + 12].sum()), 真ん中144通り=r4(np.median([q[12 * i:12 * i + 12].sum() for q in X.values()]))) for i in range(8)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).to_string(index=False))
    sets = []
    for nm, ns in (("2つの指数", PAIR), ("NAS100", ("NAS100",)), ("SP500", ("SP500",)), ("JPN225", ("JPN225",))):      # 選び方の運が入らない見方：全部の設定を同じ量で
        Z = sum(one[q][0] + one[q][12] for q in ns)
        Z0 = sum(monthly(F[q][h], table(F[q][h], 0.0, swap=0.0)) for q in ns for h in (0, 12))
        w = np.array([stab(z[W0:]) for z in Z])
        y = Z.mean(axis=0)
        sets.append(dict(組=nm, プラス=int((w > 0).sum()), 安定度の真ん中=r4(np.median(w)), いちばん上=r4(w.max()), 平均して回した安定度=r4(stab(y[W0:])), うち2021から23=r4(stab(y[48:84])), うち2024から26=r4(stab(y[84:])), 平均して回した1年=r4(12 * y[W0:].mean()), 見ていない2017から18=r4(stab(y[:W0])), 費用とスワップ0での安定度=r4(stab(Z0.mean(axis=0)[W0:]))))
    for lab, idx in [(f"k={k:g}", [i for i, q in enumerate(ST) if q[0] == k]) for k in VB.KS_] + [("平均なし" if not n else f"{n}日平均の上", [i for i, q in enumerate(ST) if q[1] == n]) for n in VB.NS] + [("荒れの条件" + v_, [i for i, q in enumerate(ST) if q[2] == v_]) for v_ in VB.VOLS]:
        y = (M[0] + M[12])[idx].mean(axis=0)
        sets.append(dict(組="2つの指数・" + lab, 平均して回した安定度=r4(stab(y[W0:])), うち2021から23=r4(stab(y[48:84])), うち2024から26=r4(stab(y[84:])), 平均して回した1年=r4(12 * y[W0:].mean()), 見ていない2017から18=r4(stab(y[:W0]))))
    pd.DataFrame(sets).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(pd.DataFrame(sets).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
