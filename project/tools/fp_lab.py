#!/usr/bin/env python3
"""FX でよく言われる3つの手法（第35部、2026-12-24）。計画書 research/fx_popular.md。

使い方：python3 -I -W ignore project/tools/fp_lab.py <ユーロ・ポンド・豪ドルの時間足> <ドル円の時間足> <レンジ通貨の日足> check|run
"""
import glob
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.argv = sys.argv[:3] + [sys.argv[4] if len(sys.argv) > 4 else "x"] + ["."] * 4 + sys.argv[3:4]
import fs_lab as FS                                                      # noqa: E402

DAY, CMD = sys.argv[8], sys.argv[3]
OUT = os.path.join(HERE, "..", "research", "fx_popular")
stab, tval, r4, NM, SETS = FS.stab, FS.tval, FS.r4, 95, 2000
RANGE = {"AUDNZD": 3.0e-4, "EURGBP": 1.8e-4, "AUDCAD": 2.5e-4, "NZDCAD": 3.0e-4, "USDCAD": 1.8e-4}
SWAP = 0.015 / 365


def months(d, R, n=NM):
    d = pd.DatetimeIndex(d)
    m = np.asarray((d.year - 2019) * 12 + d.month - 1)
    b = (m >= 0) & (m < n)
    return np.bincount(m[b], 0.5 * np.asarray(R, float)[b], n)


# ---------------------------------------------------------------- 時間足を、ロンドンの1日ごとの並びに
def grid(H):
    """日 × 24時間の始値・高値・安値（ロンドン時間）と、前の日までの ATR"""
    P = FS.table(H, "Europe/London")
    loc = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None)
    k, h = P.index.get_indexer(loc.dt.normalize()), loc.dt.hour.to_numpy()
    b = k >= 0
    G = {}
    for q in "ohl":
        a = np.full((len(P), 24), np.nan)
        a[k[b], h[b]] = H[q].to_numpy()[b]
        G[q] = a
    return P.index, G, P.atr.to_numpy()


def walk(G, i, j, e, s, sl, end):
    """i 日目の j 時の足の中で e に入った後。次の足から見て、sl に触れたらそこ（窓なら始値）、end 時の始値で閉じる"""
    for k in range(j + 1, end):
        o, h, l = G["o"][i, k], G["h"][i, k], G["l"][i, k]
        if not np.isfinite(o):
            continue
        if s > 0 and l <= sl:
            return min(o, sl)
        if s < 0 and h >= sl:
            return max(o, sl)
    x = G["o"][i, end]
    return x


def london(D, G, atr, a=7, z=11, end=17):
    """1. ロンドンの朝のブレイク。取引ごとに（日、本物の値動き、逆向きに入った時の値動き、量、入った値段）"""
    T = []
    for i in range(len(D)):
        hi, lo = G["h"][i, :a], G["l"][i, :a]
        if not np.isfinite(atr[i]) or np.isfinite(hi).sum() < a - 1 or not np.isfinite(G["o"][i, end]):
            continue
        H, L = np.nanmax(hi), np.nanmin(lo)
        for j in range(a, z):
            o, h, l = G["o"][i, j], G["h"][i, j], G["l"][i, j]
            if not np.isfinite(o):
                continue
            up, dn = h >= H, l <= L
            if not (up or dn):
                continue
            s = 1 if up else -1
            if up and dn:                                                # どちらが先か分からない：悪い方
                e = max(o, H) if o - L > H - o else min(o, L)
                s = 1 if o - L > H - o else -1
                x = L if s > 0 else H
                T.append((D[i], s * (x / e - 1), -(H - L) / e, e / atr[i], e))
                break
            e = max(o, H) if s > 0 else min(o, L)
            w = H - L
            x = walk(G, i, j, e, s, e - s * w if (s > 0 and o > H) or (s < 0 and o < L) else (L if s > 0 else H), end)
            y = walk(G, i, j, e, -s, e + s * w, end)
            T.append((D[i], s * (x / e - 1), -s * (y / e - 1), e / atr[i], e))
            break
    return pd.DataFrame(T, columns=["d", "g", "f", "w", "e"])


# ---------------------------------------------------------------- 2. 月曜の窓
def gaps(H, k=0.2, wait=2, hold=24):
    P = FS.table(H, "Europe/London")
    t, o, h, l, c = (H[q].to_numpy() for q in ("t", "o", "h", "l", "c"))
    T = []
    for i in np.flatnonzero(np.diff(t) >= 40 * 3600) + 1:
        F, d = c[i - 1], pd.Timestamp(int(t[i - 1]), unit="s").normalize()
        q = P.index.searchsorted(d)
        if q >= len(P) or i + wait + hold >= len(t):
            continue
        A, gap = P.atr.iloc[min(q, len(P) - 1)], o[i] - F
        if not A > 0 or abs(gap) < k * A:
            continue
        j = i + wait
        e, s = o[j], -np.sign(gap)
        if s * (F - e) <= 0:                                             # もう埋まっている
            continue
        R = []
        for v, tp in ((s, abs(F - e)), (-s, abs(F - e))):
            x = o[j + hold]
            for m in range(j, j + hold):
                if (l[m] <= e - abs(gap)) if v > 0 else (h[m] >= e + abs(gap)):
                    x = min(o[m], e - abs(gap)) if v > 0 else max(o[m], e + abs(gap))
                    break
                if (h[m] >= e + tp) if v > 0 else (l[m] <= e - tp):
                    x = e + v * tp
                    break
            R.append(v * (x / e - 1))
        T.append((pd.Timestamp(int(t[j]), unit="s"), R[0], R[1], e / A, e))
    return pd.DataFrame(T, columns=["d", "g", "f", "w", "e"])


# ---------------------------------------------------------------- 3. レンジ通貨
def days(n):
    L = []
    for f in sorted(glob.glob(os.path.join(DAY, n + "_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), FS.DT)
        a = a[a["v"] > 0]
        L.append(pd.DataFrame({q: a[q] / 1e5 for q in "ohlc"}, index=pd.Timestamp(f[-8:-4] + "-01-01") + pd.to_timedelta(a["t"].astype(np.int64), unit="s")))
    # その年の日足のファイルはまだないので、2026年は時間足から同じ区切り（UTC の0時）で作る
    for f in sorted(glob.glob(os.path.join(DAY, "..", "h2", n + "_2026-*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), FS.DT)
        a = a[a["v"] > 0]
        t = pd.Timestamp(f[-11:-4] + "-01") + pd.to_timedelta(a["t"].astype(np.int64), unit="s")
        h = pd.DataFrame({q: a[q] / 1e5 for q in "ohlc"}, index=t)
        L.append(h.groupby(h.index.normalize()).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")))
    d = pd.concat(L)
    assert d.index.is_monotonic_increasing and d.index.is_unique
    d = d[(d.index.dayofweek < 5) & (d.index < "2026-12-01")]
    p = d.c.shift()
    d["atr"] = (np.maximum(d.h, p) - np.minimum(d.l, p)).rolling(14).mean()
    return d


def band(d, n=20, k=2.0, mx=10):
    c, o, atr = d.c.to_numpy(), d.o.to_numpy(), d.atr.to_numpy()
    m, s = d.c.rolling(n).mean().to_numpy(), d.c.rolling(n).std(ddof=0).to_numpy()
    T, free, dt = [], 0, d.index
    for i in range(max(n, 15), len(d) - 1):
        if i < free or not s[i] > 0 or abs(c[i] - m[i]) < k * s[i]:
            continue
        v, e = -np.sign(c[i] - m[i]), o[i + 1]
        j = i + 1
        while j < len(d) - 1 and j - i < mx and v * (c[j] - m[j]) < 0:
            j += 1
        x = min(j + 1, len(d) - 1)
        nights = (dt[x] - dt[i + 1]).days
        T.append((dt[x], v * (o[x] / e - 1) - SWAP * nights, i + 1, x - i - 1, v, e / atr[i], e, dt[i + 1]))
        free = x
    return pd.DataFrame(T, columns=["d", "g", "i", "n", "s", "w", "e", "in"])


# ---------------------------------------------------------------- まとめ
def month(T, C, mult=1.0, col="g"):
    return sum(months(t.d, (t[col] - mult * C[k] / t.e) * t.w) for k, t in T.items()) / len(T)


def check():
    H = {k: FS.raw(k) for k in FS.MK}
    D, G, A = grid(H["GBPUSD"])
    T = london(D, G, A)
    print("ロンドンの朝：ポンドドル", len(T), "回　入った日の割合", r4(100 * len(T) / len(D), 1), "%")
    # 部品を使わない数え直し（ポンドドル、11日おき）
    P = pd.DataFrame({"t": pd.to_datetime(H["GBPUSD"].t, unit="s", utc=True).dt.tz_convert("Europe/London"), **{q: H["GBPUSD"][q] for q in "ohl"}}).set_index("t")
    bad = n = 0
    for z in T.iloc[::11].itertuples():
        x = P.loc[str(z.d.date())]
        r = x[x.index.hour < 7]
        hi, lo = r.h.max(), r.l.min()
        pos = 0
        for b in x[(x.index.hour >= 7) & (x.index.hour < 17)].itertuples():
            if pos == 0:
                if b.Index.hour >= 11:
                    break
                up, dn = b.h >= hi, b.l <= lo
                if up and dn:
                    side = 1 if b.o - lo > hi - b.o else -1
                    e = max(b.o, hi) if side > 0 else min(b.o, lo)
                    g = side * ((lo if side > 0 else hi) / e - 1)
                    pos = 9
                    break
                if up or dn:
                    pos = 1 if up else -1
                    e = max(b.o, hi) if up else min(b.o, lo)
                    st = (e - (hi - lo) if b.o > hi else lo) if up else (e + (hi - lo) if b.o < lo else hi)
                    g = None
            elif (b.l <= st) if pos > 0 else (b.h >= st):
                g = pos * ((min(b.o, st) if pos > 0 else max(b.o, st)) / e - 1)
                break
        if pos in (1, -1) and g is None:
            g = pos * (x[x.index.hour == 17].o.iloc[0] / e - 1)
        n += 1
        bad += abs(g - z.g) > 1e-12
    print("数え直し", n, "回、違い", bad)
    assert bad == 0
    for k in FS.MK:
        q = gaps(H[k])
        print("月曜の窓：", k, len(q), "回、入った時刻（UTC）", q.d.dt.hour.value_counts().to_dict())
    if glob.glob(os.path.join(DAY, "*.bi5")):
        for k in RANGE:
            d = days(k)
            q = band(d)
            print("レンジ通貨：", k, len(d), "日", d.index[0].date(), d.index[-1].date(), "　値段", r4(d.c.min(), 4), "〜", r4(d.c.max(), 4), "　1日の最大の動き", r4(100 * d.c.pct_change().abs().max(), 1), "%　回数", len(q), "　持つ日の平均", r4(q.n.mean(), 1))


def judge(nm, T, C, near, fakes, old, rows):
    v, v2 = month(T, C), month(T, C, 2)
    s = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
    p95, med = float(np.quantile(fakes, .95)), float(np.median(near))
    A = pd.concat([pd.DataFrame({"d": t["d"], "b": 100 * t.g, "n": 100 * (t.g - C[k] / t.e)}) for k, t in T.items()])
    new, o = A[A.d >= "2019-01-01"], A[(A.d >= old[0]) & (A.d < "2019-01-01")]
    l = [s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p95, med >= .5, o.n.mean() > 0]
    ans = "★（仮）" if all(l) else "△" if s[0] >= .5 and s[3] >= 0 and l[1] and l[2] else "×"
    rows.append(dict(形=nm, 回数=len(new), 費用の前パーセント=r4(new.b.mean(), 4), 費用の前のt値=r4(tval(new.b)), 費用の後パーセント=r4(new.n.mean(), 4), 費用の後のt値=r4(tval(new.n)), 勝率=r4(100 * (new.n > 0).mean(), 1), 二〇一九年から=r4(s[0]), 二〇二一から二三年=r4(s[1]), 二〇二四から二六年=r4(s[2]), 費用2倍=r4(s[3]),
                     でたらめの95点=r4(p95), 近い形の真ん中=r4(med), 近い形のいちばん上=r4(max(near)), 前の期間パーセント=r4(o.n.mean(), 4), 前の期間のt値=r4(tval(o.n)), 前の期間の回数=len(o), 線="".join("○" if x else "×" for x in l), 答え=ans))


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, rows, N = np.random.default_rng(35), [], []
    H = {k: FS.raw(k) for k in FS.MK}
    C1, C2 = {k: FS.MK[k][2] for k in ("GBPUSD", "EURUSD")}, {k: 2 * v[2] for k, v in FS.MK.items()}
    GR = {k: grid(H[k]) for k in C1}

    def coin(T, C):
        """向きをコインで決めた時"""
        z = np.zeros(NM)
        for k, t in T.items():
            u = np.where(rng.random(len(t)) < 0.5, t.g, t.f)
            z += months(t.d, (u - C[k] / t.e) * t.w) / len(T)
        return stab(z)
    T = {k: london(*GR[k]) for k in C1}
    near = []
    for a in (6, 7, 8):
        for z in (10, 11, 12):
            for e in (15, 17, 20):
                near.append(stab(month({k: london(*GR[k], a, z, e) for k in C1}, C1)))
                N.append(dict(形="1. ロンドンの朝のブレイク", 一つめ=f"{a}時まで", 二つめ=f"{z}時まで待つ", 三つめ=f"{e}時に閉じる", 安定度=r4(near[-1])))
    judge("1. ロンドンの朝のブレイク", T, C1, near, [coin(T, C1) for _ in range(SETS)], ("2017-01-01",), rows)
    T = {k: gaps(H[k]) for k in FS.MK}
    near = []
    for g in (0.1, 0.2, 0.3):
        for w in (1, 2, 3):
            for h in (12, 24, 48):
                near.append(stab(month({k: gaps(H[k], g, w, h) for k in FS.MK}, C2)))
                N.append(dict(形="2. 月曜の窓埋め", 一つめ=f"窓が{g}倍以上", 二つめ=f"{w}時間後", 三つめ=f"{h}時間まで", 安定度=r4(near[-1])))
    judge("2. 月曜の窓埋め", T, C2, near, [coin(T, C2) for _ in range(SETS)], ("2017-01-01",), rows)
    DD = {k: days(k) for k in RANGE}
    T = {k: band(d) for k, d in DD.items()}
    near = []
    for n in (10, 20, 30):
        for q in (1.5, 2.0, 2.5):
            for m in (5, 10, 20):
                near.append(stab(month({k: band(d, n, q, m) for k, d in DD.items()}, RANGE)))
                N.append(dict(形="3. レンジ通貨の逆張り", 一つめ=f"{n}日平均", 二つめ=f"{q}倍", 三つめ=f"{m}日まで", 安定度=r4(near[-1])))
    F = []
    pre = {}
    for k, t in T.items():
        d = DD[k]
        y = d.index.year.to_numpy()
        pre[k] = (t[t["in"] >= "2019-01-01"], {q: np.flatnonzero(y == q) for q in np.unique(y)}, d.o.to_numpy(), d.atr.shift().to_numpy(), d.index)
    for _ in range(SETS):
        z = np.zeros(NM)
        for k, (t, Y, o, atr, ix) in pre.items():
            i = np.array([Y[q][rng.integers(len(Y[q]))] for q in t["in"].dt.year])
            i = np.minimum(i, len(o) - 1 - t.n.to_numpy())
            x = i + t.n.to_numpy()
            g = t.s.to_numpy() * (o[x] / o[i] - 1) - SWAP * (ix[x] - ix[i]).days.to_numpy()
            z += months(ix[x], (g - RANGE[k] / o[i]) * o[i] / atr[i]) / len(pre)
        F.append(stab(z))
    judge("3. レンジ通貨の逆張り", T, RANGE, near, F, ("2007-01-01",), rows)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(N).to_csv(os.path.join(OUT, "near.csv"), index=False)
    print(R.T.to_string(header=False))
    E = []
    for k, t in T.items():
        q = 100 * (t.g - RANGE[k] / t.e)
        for a, b in ((2007, 2018), (2019, 2026)):
            w = t.d.dt.year.between(a, b)
            E.append(dict(通貨=k, 年=f"{a}〜{b}", 回数=int(w.sum()), 費用の後パーセント=r4(q[w].mean(), 3), t値=r4(tval(q[w])), 一番の負け=r4(q[w].min(), 2)))
    pd.DataFrame(E).to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(pd.DataFrame(E).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
