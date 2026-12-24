#!/usr/bin/env python3
"""オススメの形の決まり（値幅ブレイク・1日2回・24時間で決済・288通りから毎年1月に選び直す）を、金にそのまま当てる（第16部、2026-12-24）。

計画書 research/gold_breakout.md。使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所、<a144.npy> は ob_lab.py run が作る）
  python3 -I -W ignore project/tools/ob_gold.py <暗号> <金> <時間足> <1分足> check <cache_bw>   道具の確かめ（金の成績は出さない）
  python3 -I -W ignore project/tools/ob_gold.py <暗号> <金> <時間足> <1分足> run   <a144.npy>   本番
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[5], sys.argv[6]
import sc6_lab as G  # noqa: E402
import vb_lab as VB  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "gold_breakout")
ST = [(k, n, s, v) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in VB.VOLS]
COST, SWAP = 0.0002, 0.079
NIGHT = np.array([1, 1, 3, 1, 1, 0, 0])                # 足の日付の曜日（月〜日）ごとの晩の数。水曜だけ3日分
NM, W0 = 95, 12                                        # 月の番号は2019年1月が0。売買は2020年1月（12）〜2026年11月（94）
r4 = lambda x, n=2: round(float(x), n)                 # noqa: E731


def gold():
    """1時間足（取引のあった時間だけ）。2019〜24年は Dukascopy、2025・2026年は1分足から"""
    H = [G.hours()] + [G.as_dk(a)[1] for a in ("XAU25", "XAU26")]
    H = pd.concat([H[0][H[0].hr < H[1].hr.iloc[0]], H[1][H[1].hr < H[2].hr.iloc[0]], H[2]], ignore_index=True)
    H = H[H.hr < int(np.datetime64("2026-12-01T00", "h").astype(np.int64))]
    assert H.hr.is_monotonic_increasing and H.hr.is_unique
    return H


def daily(H, h):
    d = (H.hr - h) // 24
    g = H.groupby(d).agg(open=("o", "first"), high=("h", "max"), low=("l", "min"), close=("c", "last"), n=("hr", "size"))
    g = g[g.n >= 6].drop(columns="n")
    g.index = pd.to_datetime(g.index.to_numpy() * 86400, unit="s")
    return g


def table(f, cost, swap=SWAP, night=NIGHT, sh=0):
    """設定ごとの毎日の R [288 × 日]。sh≠0 は、入る日をずらして始値で入るでたらめ"""
    o, h, l, c, atr, rng = (f[k] for k in ("o", "h", "l", "c", "atr", "rng"))
    nt, R = night[f["idx"].dayofweek.to_numpy()], np.zeros((len(ST), len(o)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, (k, n, s, v) in enumerate(ST):
            ok = (atr > 0) & (rng > 0)
            if n:
                ok &= s * (o - f["ma"][n]) > 0
            if v != "なし":
                ok &= (f["atrp"] <= f["med"]) if v == "静か" else (f["atrp"] > f["med"])
            e = o + s * k * rng
            hit = ok & ((h >= e) if s > 0 else (l <= e))
            if sh:
                hit, e = np.roll(hit, sh) & (atr > 0), o
            R[i] = np.where(hit, (s * (c - e) - cost * e - (swap / 365 * nt * e if s > 0 else 0.0)) / atr, 0.0)
    return np.nan_to_num(R)


def monthly(f, R):
    m = np.asarray((f["idx"].year - 2019) * 12 + f["idx"].month - 1)
    b = (m >= 0) & (m < NM)
    M = np.zeros((len(R), NM))
    np.add.at(M.T, m[b], 0.5 * R[:, b].T)
    return M


def stab(x):
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if x.std(ddof=1) > 0 else 0.0


def walk(R, X, m):
    """毎年 m 月に、2019年1月からその前の月までの成績で1つ選び直す（最初は2020年1月）"""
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


def check():
    f = VB.feats(VB.load(ARG, "BTC"))                  # 同じ計算を BTC で、今までの部品（vb_lab.rday）と比べる
    R, w = table(f, 0.001, 0.30, np.ones(7)), 0.0
    for i, st in enumerate(ST):
        r, _ = VB.rday(f, st, 0.001)
        z = np.isfinite(f["med"])
        w = max(w, float(np.abs(np.where(z, R[i], 0) - r).max()))
    print("BTC の日足で288通りを、今までの部品と比べた時のいちばん大きい差：", w)
    assert w < 1e-9
    H = gold()
    g = np.diff(H.hr)
    print("金の時間足", len(H), "本", np.datetime64(int(H.hr.iloc[0]), "h"), "〜", np.datetime64(int(H.hr.iloc[-1]), "h"), "　5日以上の抜け", int((g > 120).sum()), "　年ごとの本数", pd.Series(H.hr.to_numpy() // 24).pipe(lambda x: pd.to_datetime(x * 86400, unit="s").dt.year.value_counts().sort_index().to_dict()))
    for h in (0, 12):
        d = daily(H, h)
        print(f"{(h + 9) % 24}時の足", len(d), "本、曜日ごと", d.index.dayofweek.value_counts().sort_index().to_dict(), "　1日の値動きの真ん中", f"{100 * ((d.high - d.low) / d.open).median():.2f}%")
    j = H.c.pct_change().abs()
    print("となりの時間足との差が2%を超えた所", [(str(np.datetime64(int(H.hr[i]), "h")), r4(100 * j[i], 1)) for i in np.flatnonzero(j > 0.02)])


def run():
    os.makedirs(OUT, exist_ok=True)
    H, A = gold(), np.load(ARG)[:, 36:]
    F = {h: VB.feats(daily(H, h)) for h in range(24)}
    M, M2 = ({h: monthly(f, table(f, c)) for h, f in F.items()} for c in (COST, 2 * COST))
    X, X2 = {}, {}
    for h in range(12):
        for m in range(1, 13):
            X[h, m], X2[h, m] = (sum(walk(M[g], Q[g], m)[0] for g in (h, h + 12)) for Q in (M, M2))
    x, x2 = X[0, 1], X2[0, 1]
    n = min(len(F[h]["o"]) for h in (0, 12))
    fk = np.array([stab(sum(walk(q, q, 1)[0] for q in (monthly(F[h], table(F[h], COST, sh=int(s))) for h in (0, 12)))) for s in np.linspace(30, n - 30, 200).astype(int)])
    v, p95 = np.array([stab(q) for q in X.values()]), float(np.quantile(fk, .95))
    base, mix = np.array([stab(a) for a in A]), np.array([stab(a + q) for a, q in zip(A, X.values())])
    star = stab(x) >= 1 and stab(x[12:48]) >= .5 and stab(x[48:]) >= .5 and stab(x2) >= .5 and stab(x) > p95
    rows = [dict(線=1, 内容="9時と21時・1月：2020年から／2021〜23年／2024〜26年／費用2倍／でたらめの95%点", 数字="／".join(f"{q:.2f}" for q in (stab(x), stab(x[12:48]), stab(x[48:]), stab(x2), p95)), 判定="○" if star else "×"),
            dict(線=2, 内容="144通りの真ん中（2020年から）", 数字=f"{np.median(v):.2f}", 判定="○" if np.median(v) >= .5 else "×"),
            dict(線=3, 内容="オススメの形に足した時の見込み（2020年からの83か月）", 数字=f"{np.median(base):.3f} → {np.median(mix):.3f}（上がった通り {int((mix > base).sum())}/144）", 判定="○" if np.median(mix) - np.median(base) >= .1 else "×")]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"でたらめの真ん中 {np.median(fk):.2f}　144通り：下から10% {np.quantile(v, .1):.2f}、上から10% {np.quantile(v, .9):.2f}　1年 {np.median([q.mean() * 12 for q in X.values()]):+.1f}%（1R＝1%）　月の損益の相関 {np.median([np.corrcoef(a, q)[0, 1] for a, q in zip(A, X.values())]):.2f}")
    yr = [dict(年=2020 + i, 九時と21時=r4(x[12 * i:12 * i + 12].sum(), 1), 真ん中144通り=r4(np.median([q[12 * i:12 * i + 12].sum() for q in X.values()]), 1)) for i in range(7)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).to_string(index=False))
    name = lambda t: "休み" if t is None else "{}・k={:g}・{}{}".format("買い" if ST[t][2] > 0 else "売り", ST[t][0], f"{ST[t][1]}日平均" if ST[t][1] else "平均なし", "" if ST[t][3] == "なし" else "・" + ST[t][3])      # noqa: E731
    pk = [dict(始まり=f"{(h + 9) % 24}時", 年=2019 + b // 12, 設定=name(t), その年の損益=r4(M[h][t, b:b + 12].sum(), 1) if t is not None else 0) for h in (0, 12) for b, t in walk(M[h], M[h], 1)[1]]
    pd.DataFrame(pk).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print(pd.DataFrame(pk).to_string(index=False))
    sets = []
    for nm, s in (("買い", 1), ("売り", -1)):           # 選び方の運が入らない見方：全部の設定を同じ量で
        i = [t for t, st in enumerate(ST) if st[2] == s]
        w = np.array([stab(M[0][t] + M[12][t]) for t in i])
        y = sum(M[h][i].mean(axis=0) for h in (0, 12))
        sets.append(dict(向き=nm, 設定=len(i), プラス=int((w > 0).sum()), 安定度の真ん中=r4(np.median(w)), いちばん上=r4(w.max()), 平均して回した安定度=r4(stab(y)), 平均して回した1年=r4(12 * y.mean(), 1), 費用0とスワップ0での安定度=r4(stab(sum(monthly(F[h], table(F[h], 0.0, 0.0))[i].mean(axis=0) for h in (0, 12))))))
    pd.DataFrame(sets).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(pd.DataFrame(sets).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
