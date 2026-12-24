#!/usr/bin/env python3
"""株価指数の「日中の勢い」に乗り、引けまでに決済する形（第17部、2026-12-24）。計画書 research/intraday_index.md。

使い方（<時間足> は Dukascopy の月ごとの時間足 <銘柄>_<年-月>.bi5 の場所、<a144.npy> は ob_lab.py run が作る）
  python3 -I -W ignore project/tools/im_lab.py <時間足> check         道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/im_lab.py <時間足> run <a144.npy>   本番
"""
import glob
import itertools
import lzma
import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "intraday_index")
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
MK = {"NAS100": ("USATECHIDXUSD", "America/New_York", range(10, 16), 16, 0.0002), "SP500": ("USA500IDXUSD", "America/New_York", range(10, 16), 16, 0.0002),
      "JPN225": ("JPNIDXJPY", "Asia/Tokyo", range(10, 15), 15, 0.0004)}
GR = {"アメリカの2つ": ("NAS100", "SP500"), "日経225": ("JPN225",)}
SWAP, NM = 0.079, 95                                   # 月の番号は2019年1月が0、2026年11月が94
r4 = lambda x, n=2: round(float(x), n)                 # noqa: E731


def hours(sym):
    L = []
    for f in sorted(glob.glob(os.path.join(sys.argv[1], sym + "_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT)
        a, t0 = a[a["v"] > 0], int(np.datetime64(f[-11:-4] + "-01", "s").astype(np.int64))
        L.append(pd.DataFrame({"t": t0 + a["t"].astype(np.int64), **{k: a[k] / 1000 for k in "ohlc"}}))
    H = pd.concat(L, ignore_index=True)
    assert H.t.is_monotonic_increasing and H.t.is_unique and (H.t % 3600 == 0).all()
    return H


def sessions(nm, H=None):
    """1行＝1つの営業日。P[h]＝その町の h 時ちょうどの値段（h 時の足の始値）、X＝引けの値段、P0＝前の日の引け、atr＝引けから引けまでの値幅の14日平均（前の日まで）"""
    sym, tz, hs, cl, _ = MK[nm]
    H = hours(sym) if H is None else H
    tt, oo = H.t.to_numpy(), H.o.to_numpy()
    z = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(tz)
    h, day = z.dt.hour.to_numpy(), z.dt.tz_localize(None).dt.normalize()
    sd = day.where(h < cl, day + pd.Timedelta(days=1))                       # 引けから次の引けまでを1日にする
    wd = sd.dt.dayofweek.to_numpy()
    sd = sd + pd.to_timedelta(np.where(wd == 5, 2, np.where(wd == 6, 1, 0)), unit="D")      # 土日の足は月曜に入れる
    in_ = (h >= hs[0] - 1) & (h < cl) & (day.to_numpy() == sd.to_numpy())    # 日中の足
    H = H.assign(h=h, sd=sd.to_numpy(), day=day.to_numpy())
    I = H[in_]
    op = np.sort(I.sd.unique())                                              # 日中に取引のあった日。休みの日に付いた足は、次の営業日に入れる
    at = H[(H.h == cl) & (H.day.dt.dayofweek < 5)].set_index("day").o        # 引けちょうどの値段
    H = H[H.sd <= op[-1]]
    H = H.assign(sd=op[np.searchsorted(op, H.sd.to_numpy())])
    P = I.pivot(index="sd", columns="h", values="o")
    last = I.groupby("sd").c.last()
    D = pd.DataFrame({"X": at.reindex(P.index)}).fillna({"X": last})
    half = P[cl - 1].isna() if cl - 1 in P else True
    D.loc[half, "X"] = last[half]                                            # 半日で閉まる日は、最後の値段で閉じる
    D["hi"], D["lo"] = H.groupby("sd").hp.max().reindex(P.index), H.groupby("sd").l.min().reindex(P.index)
    D["P0"] = D.X.shift(1)
    tr = np.maximum(D.hi, D.P0) - np.minimum(D.lo, D.P0)
    D["atr"] = tr.rolling(14).mean().shift(1)
    q = P.index.to_numpy().astype("datetime64[s]").astype(np.int64) + 86400   # 日本時間の翌朝9時（その町の日付の翌日 0時 UTC）。閉まっていれば、次に開いた時
    j = np.searchsorted(tt, q)
    D["nine"], D["wait"] = np.where(j < len(tt), oo[np.minimum(j, len(tt) - 1)], np.nan), (tt[np.minimum(j, len(tt) - 1)] - q) / 3600
    for k in hs:
        D[k] = P[k] if k in P else np.nan
    return D


def load(nm):
    H = hours(MK[nm][0])
    return sessions(nm, H.rename(columns={"h": "hp"}))


def signals(D, nm, k=1.0, n=14, first=0):
    """営業日ごとに、最初に合図が出た時刻の番号（なければ −1）と向き。線の表も返す"""
    hs = list(MK[nm][2])
    M = D[hs].to_numpy() / D.P0.to_numpy()[:, None] - 1
    U = pd.DataFrame(np.abs(M)).rolling(n, min_periods=max(5, n * 2 // 3)).mean().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        S = np.where(M > k * U, 1, np.where(M < -k * U, -1, 0))
    S[:, :first] = 0
    S[~(D.atr > 0).to_numpy()] = 0
    i = np.where((S != 0).any(axis=1), (S != 0).argmax(axis=1), -1)
    return i, np.where(i >= 0, S[np.arange(len(S)), i], 0), S


def trades(D, nm, k=1.0, n=14, first=0, out="引け", cost=None, side=0):
    """営業日ごとの R（取引のない日は0）と、値動き（%）"""
    hs, cost = list(MK[nm][2]), MK[nm][4] if cost is None else cost
    i, s, S = signals(D, nm, k, n, first)
    if side:
        s = np.where(s == side, s, 0)
    P, X = D[hs].to_numpy(), D.X.to_numpy().copy()
    e = P[np.arange(len(P)), np.maximum(i, 0)]
    if out == "内側":                                  # 1時間ごとに見て、線の内側（か反対側）に戻っていたら降りる
        back = (S != s[:, None]) & np.isfinite(P) & (np.arange(len(hs)) > i[:, None])
        j = np.where(back.any(axis=1), back.argmax(axis=1), -1)
        X = np.where(j >= 0, P[np.arange(len(P)), np.maximum(j, 0)], X)
    sw = 0.0
    if out == "翌朝9時":
        X = np.where(np.isfinite(D.nine), D.nine, np.nan)
        sw = SWAP / 365 * np.where(D.index.dayofweek == 4, 3, 1) * (s > 0)
    ok = (s != 0) & np.isfinite(e) & np.isfinite(X)
    g = np.where(ok, s * (X / e - 1) - cost - sw, 0.0)
    return np.where(ok, g * e / D.atr.to_numpy(), 0.0), np.where(ok, 100 * g, np.nan), i, np.where(ok, s, 0)


def monthly(D, R, lo=0, n=NM):
    m = np.asarray((D.index.year - 2019) * 12 + D.index.month - 1) - lo
    b = (m >= 0) & (m < n)
    return np.bincount(m[b], weights=0.5 * R[b], minlength=n)


def stab(x):
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if x.std(ddof=1) > 0 else 0.0


def slow(nm, H, k, n):
    """部品を使わない数え直し：営業日ごとに、時刻を1つずつ引いて数える"""
    from datetime import datetime, timedelta, timezone
    from zoneinfo import ZoneInfo
    _, tz, hs, cl, cost = MK[nm]
    z = ZoneInfo(tz)
    B = {int(t): (o, hp, lo, c) for t, o, hp, lo, c in zip(H.t, H.o, H.hp, H.l, H.c)}
    d, end, hist, out, prev, trs = datetime(2016, 12, 1), datetime(2026, 12, 1), {h: [] for h in hs}, {}, None, []
    T = sorted(B)
    p = 0
    while d < end:
        if d.weekday() < 5:
            at = {h: int(datetime(d.year, d.month, d.day, h, tzinfo=z).timestamp()) for h in list(range(hs[0] - 1, cl + 1))}
            if any(at[h] in B for h in range(hs[0] - 1, cl)):
                full = at[cl - 1] in B
                X = B[at[cl]][0] if full and at[cl] in B else B[max(at[h] for h in range(hs[0] - 1, cl) if at[h] in B)][3]
                hi = lo = None
                while p < len(T) and T[p] < at[cl]:
                    hi, lo = (B[T[p]][1] if hi is None else max(hi, B[T[p]][1])), (B[T[p]][2] if lo is None else min(lo, B[T[p]][2]))
                    p += 1
                if prev is not None:
                    atr = sum(trs[-14:]) / 14 if len(trs) >= 14 else None
                    for h in hs:
                        if at[h] in B:
                            m = B[at[h]][0] / prev - 1
                            w = [v for v in hist[h][-n:] if v is not None]
                            if d.strftime("%Y-%m-%d") not in out and atr and len(hist[h]) >= max(5, n * 2 // 3) and len(w) >= max(5, n * 2 // 3) and abs(m) > k * sum(w) / len(w):
                                s, e = (1 if m > 0 else -1), B[at[h]][0]
                                out[d.strftime("%Y-%m-%d")] = (h, s, (s * (X / e - 1) - cost) * e / atr)
                    for h in hs:
                        hist[h].append(abs(B[at[h]][0] / prev - 1) if at[h] in B else None)
                    trs.append(max(hi, prev) - min(lo, prev))
                else:
                    for h in hs:
                        hist[h].append(None)
                prev = X
        d += timedelta(days=1)
    return out


def check():
    for nm in MK:
        H = hours(MK[nm][0]).rename(columns={"h": "hp"})
        D = sessions(nm, H)
        hs = list(MK[nm][2])
        print(f"{nm}：営業日 {len(D)}、{D.index[0].date()}〜{D.index[-1].date()}　判断の時刻がすべてある日 {int(D[hs].notna().all(axis=1).sum())}　引けの値段がない日 {int(D.X.isna().sum())}　翌朝9時に閉まっていて待つ日 {int((D.wait > 0).sum())}（いちばん長くて {D.wait.max():.0f} 時間）、値段がない日 {int(D.nine.isna().sum())}"
              f"　ATR の真ん中 {100 * (D.atr / D.P0).median():.2f}%　土日の行 {int((D.index.dayofweek > 4).sum())}")
        for k, n in ((1.0, 14), (1.5, 30)):
            R, _, i, s = trades(D, nm, k, n)
            a = {str(d.date()): (hs[q], int(w), r) for d, q, w, r in zip(D.index, i, s, R) if w}
            b = slow(nm, H, k, n)
            same = [d for d in a if d in b and a[d][:2] == b[d][:2] and abs(a[d][2] - b[d][2]) < 1e-9]
            print(f"   {k:g}倍・{n}日：道具 {len(a)} 回、数え直し {len(b)} 回、日付・時刻・向き・R が同じ {len(same)} 回", "OK" if len(a) == len(b) == len(same) else "ちがう " + str([(d, a.get(d), b.get(d)) for d in sorted(set(a) ^ set(b) | {d for d in a if d not in same})][:3]))
            assert len(a) == len(b) == len(same) > 500
        w = slow(nm, H, 1.05, 14)                      # わざと線を変えると、違いが見つかるか
        a = {str(d.date()) for d, q in zip(D.index, trades(D, nm)[3]) if q}
        print("   わざと線を1.05倍にした数え直しと、日付がちがう取引", len(a ^ set(w)))
        assert len(a ^ set(w)) > 20
        i, s = trades(D, nm)[2:]
        y = D.index.year
        print("   本筋の回数（買い／売り）", {int(q): (int(((s > 0) & (y == q)).sum()), int(((s < 0) & (y == q)).sum())) for q in range(2017, 2027)}, "　時刻ごと", {hs[q]: int(((i == q) & (s != 0)).sum()) for q in range(len(hs))})
        P, X = D[hs].to_numpy(), D.X.to_numpy()
        v = (np.abs(X / P[np.arange(len(P)), np.maximum(i, 0)] - 1) * P[np.arange(len(P)), np.maximum(i, 0)] / D.atr.to_numpy())[s != 0]      # 向きは見ない
        sd = float(np.sqrt(np.nanmean(v**2)))
        nt = int(((s != 0) & (y >= 2019)).sum()) / (NM / 12)
        c = float((MK[nm][4] * D.P0 / D.atr)[s != 0].mean())
        print(f"   1回の動きの散らばり {sd:.3f}R、年 {nt:.0f} 回、費用 {c:.4f}R。安定度1.0に要る1回の平均は、費用の後で {sd / np.sqrt(nt):+.4f}R")


def fakes(DD, n=2000):
    rng, x = np.random.default_rng(17), np.zeros((n, NM))
    q = [(D, nm, trades(D, nm)) for nm, D in DD.items()]
    T = min(len(D) for D, _, _ in q)
    for j, sh in enumerate(rng.integers(20, T - 20, n)):
        for D, nm, (_, _, i, s) in q:
            i2, s2 = np.roll(i, sh), np.roll(s, sh)
            P = D[list(MK[nm][2])].to_numpy()
            e = P[np.arange(len(P)), np.maximum(i2, 0)]
            with np.errstate(invalid="ignore"):
                r = (s2 * (D.X.to_numpy() / e - 1) - MK[nm][4]) * e / D.atr.to_numpy()
            x[j] += monthly(D, np.where((s2 != 0) & np.isfinite(r), r, 0.0))
    return np.array([stab(v) for v in x])


def run():
    os.makedirs(OUT, exist_ok=True)
    A = np.load(sys.argv[3])[:, 24:]                   # オススメの形の144通り、2019年1月から（1R＝1%、%）
    assert A.shape == (144, NM)
    D = {nm: load(nm) for nm in MK}
    lines, main, var, years, extra = [], [], [], [], []
    for g, ns in GR.items():
        f = lambda **k: sum(monthly(D[nm], trades(D[nm], nm, **{**k, **({"cost": k["cost"] * MK[nm][4]} if "cost" in k else {})})[0]) for nm in ns)      # noqa: B023,E731
        x, x2, x3 = f(), f(cost=2), f(cost=3)
        fk = fakes({nm: D[nm] for nm in ns})
        p = float(np.quantile(fk, .975))
        V = [(k, n, h, o, f(k=k, n=n, first=h, out=o)) for k, n, h, o in itertools.product((.75, 1, 1.25, 1.5), (10, 14, 20, 30), (0, 1, 2), ("引け", "内側"))]
        v = np.array([stab(q[4]) for q in V])
        var += [dict(組=g, 何倍=k, 日数=n, 最初の時刻=list(MK[ns[0]][2])[h], 出口=o, 安定度=r4(stab(q)), 一年パーセント=r4(12 * q.mean(), 2)) for k, n, h, o, q in V]
        b, mx = np.array([stab(a) for a in A]), np.array([stab(a + x) for a in A])
        mv = np.array([np.median([stab(a + q[4]) for a in A]) for q in V])
        s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
        star, tri = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p, s[0] >= .5 and s[3] >= 0
        lines += [dict(組=g, 線=1, 内容="2019年から／2021〜23年／2024〜26年／費用2倍／でたらめの97.5%点", 数字="／".join(f"{q:.2f}" for q in s + [p]), 判定="○" if star else "×"),
                  dict(組=g, 線=2, 内容="2019年から0.5以上・費用2倍で0以上", 数字=f"{s[0]:.2f}・{s[3]:.2f}", 判定="○" if tri else "×"),
                  dict(組=g, 線=3, 内容="少しずつ変えた96通りの真ん中", 数字=f"{np.median(v):.2f}（プラスは {int((v > 0).sum())}/96）", 判定="○" if np.median(v) >= .5 else "×"),
                  dict(組=g, 線=4, 内容="オススメの形に足した時の見込み", 数字=f"{np.median(b):.3f} → {np.median(mx):.3f}（上がった通り {int((mx > b).sum())}/144、96通りの真ん中では {np.median(mv):.3f}）", 判定="○" if np.median(mx) - np.median(b) >= .1 else "×")]
        print(g, f"　でたらめの真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= s[0]).sum())}/2000　費用3倍 {stab(x3):.2f}　1年 {12 * x.mean():+.2f}%（1回0.5%）　月の相関 {np.median([np.corrcoef(a, x)[0, 1] for a in A]):.2f}")
        for nm in ns + ((g,) if len(ns) > 1 else ()):
            for lab, lo, hi, kw in (("2017年から", "2017", "2026-11-30", {}), ("2017〜18年", "2017", "2018-12-31", {}), ("2019年から", "2019", "2026-11-30", {}), ("2021年から", "2021", "2026-11-30", {}), ("論文の後（2024年5月から）", "2024-05-01", "2026-11-30", {}),
                                    ("2019年から・買いだけ", "2019", "2026-11-30", dict(side=1)), ("2019年から・売りだけ", "2019", "2026-11-30", dict(side=-1)),
                                    ("2019年から・線の内側に戻ったら降りる", "2019", "2026-11-30", dict(out="内側")), ("2019年から・翌朝9時に閉じる", "2019", "2026-11-30", dict(out="翌朝9時")), ("2019年から・費用0", "2019", "2026-11-30", dict(cost=0.0))):
                ks, days, R, G, mo = [nm] if nm in MK else ns, None, [], [], 0
                for q in ks:
                    r, pc, _, sd = trades(D[q], q, **kw)
                    b_ = (D[q].index >= lo) & (D[q].index <= hi)
                    R.append(pd.Series(r[b_][sd[b_] != 0], index=D[q].index[b_][sd[b_] != 0]))
                    G.append(pc[b_][sd[b_] != 0])
                    y0 = (int(lo[:4]) - 2019) * 12 + (int(lo[5:7]) - 1 if len(lo) > 4 else 0)
                    y1 = (int(hi[:4]) - 2019) * 12 + int(hi[5:7])
                    mo = mo + monthly(D[q], r, y0, y1 - y0)
                R, G = pd.concat(R), np.concatenate(G)
                dd = R.groupby(level=0).sum()
                main.append(dict(組=nm, 期間と形=lab, 回数=len(R), 一回パーセント=r4(G.mean(), 4), 一回のR=r4(R.mean(), 4), 日ごとのt値=r4(dd.mean() / dd.std(ddof=1) * np.sqrt(len(dd))), 勝率=r4(100 * (R > 0).mean(), 1), 安定度=r4(stab(mo)), 一年パーセント=r4(12 * mo.mean(), 2), 一番の負けのR=r4(R.min())))
        for y in range(2017, 2027):
            q = sum(monthly(D[nm], trades(D[nm], nm)[0], (y - 2019) * 12, 12) for nm in ns)
            years.append(dict(組=g, 年=y, 損益パーセント=r4(q.sum(), 2), 回数=sum(int(((trades(D[nm], nm)[3] != 0) & (D[nm].index.year == y)).sum()) for nm in ns)))
        for nm in ns:
            _, pc, i, sd = trades(D[nm], nm)
            for j, h in enumerate(MK[nm][2]):
                w = (i == j) & (sd != 0) & (D[nm].index.year >= 2019)
                extra.append(dict(銘柄=nm, 入る時刻=h, 回数=int(w.sum()), 一回パーセント=r4(np.nanmean(pc[w]), 4)))
    for nm, L in (("lines", lines), ("main", main), ("variants", var), ("years", years), ("hours", extra)):
        pd.DataFrame(L).to_csv(os.path.join(OUT, nm + ".csv"), index=False)
        if nm != "variants":
            print(pd.DataFrame(L).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[2]]()
