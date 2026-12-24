#!/usr/bin/env python3
"""寄り付き1時間のブレイク（第50部、2026-12-24）。計画書 research/open_range.md。

使い方：python3 -I -W ignore project/tools/or_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> check|run   （2〜5つ目は、金の時間足を読むため。ob_gold.py と同じ場所）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
IX, REST, OLDG, CMD = sys.argv[1], sys.argv[2:6], sys.argv[6], sys.argv[7]
sys.argv = [sys.argv[0], "x", "x", "x"] + REST
import fs_lab as FS                                                      # noqa: E402

GOLD = FS.gold()
sys.argv = [sys.argv[0], OLDG]
import im_lab as M                                                       # noqa: E402

_old = M.hours("XAUUSD")
GOLD = pd.concat([_old[_old.t < GOLD.t.iloc[0]], GOLD], ignore_index=True)
sys.argv = [sys.argv[0], IX]

OUT = os.path.join(HERE, "..", "research", "open_range")
r4, stab, tval, months, SETS = FS.r4, FS.stab, FS.tval, FS.months, 2000
# 名前: (値段, 町, 区切りの始まり, 終わり, 待つ終わり, 閉じる, 費用)
MK = {"金": (None, "Europe/London", 0, 7, 11, 17, .0002), "ドイツ40": ("DEUIDXEUR", "Europe/Berlin", 9, 10, 13, 17, .0002), "英国100": ("GBRIDXGBP", "Europe/London", 8, 9, 12, 16, .0002), "日経225": ("JPNIDXJPY", "Asia/Tokyo", 9, 10, 13, 15, .0004),
      "香港50": ("HKGIDXHKD", "Asia/Hong_Kong", 9, 10, 13, 16, .0004), "ナスダック100": ("USATECHIDXUSD", "America/New_York", 9, 10, 13, 16, .0002), "S&P500": ("USA500IDXUSD", "America/New_York", 9, 10, 13, 16, .0002)}
B6 = [k for k in MK if k != "金"]


def grid(nm):
    H = GOLD if MK[nm][0] is None else M.hours(MK[nm][0])
    H = H[H.t < int(np.datetime64("2026-12-01", "s").astype(np.int64))].reset_index(drop=True)
    P = FS.table(H, MK[nm][1])
    loc = pd.to_datetime(H.t, unit="s", utc=True).dt.tz_convert(MK[nm][1]).dt.tz_localize(None)
    k, h = P.index.get_indexer(loc.dt.normalize()), loc.dt.hour.to_numpy()
    b, G = k >= 0, {}
    for q in "ohl":
        G[q] = np.full((len(P), 24), np.nan)
        G[q][k[b], h[b]] = H[q].to_numpy()[b]
    return P.index, G, P.atr.to_numpy()


def walk(G, i, j, s, sl, end):
    for k in range(j + 1, end):
        o, h, l = G["o"][i, k], G["h"][i, k], G["l"][i, k]
        if not np.isfinite(o):
            continue
        if s > 0 and l <= sl:
            return min(o, sl)
        if s < 0 and h >= sl:
            return max(o, sl)
    return G["o"][i, end]


def trades(X, a, b, z, end):
    """日・本物の値動き・逆向きの値動き・量・向き"""
    D, G, atr = X
    T = []
    for i in range(len(D)):
        hi, lo = G["h"][i, a:b], G["l"][i, a:b]
        if not atr[i] > 0 or np.isfinite(hi).sum() < b - a - (b - a > 3) or not np.isfinite(G["o"][i, end]):
            continue
        H, L = np.nanmax(hi), np.nanmin(lo)
        for j in range(b, z):
            o, h, l = G["o"][i, j], G["h"][i, j], G["l"][i, j]
            if not np.isfinite(o) or not (h >= H or l <= L):
                continue
            up, dn = h >= H, l <= L
            if up and dn:                                                # 両方に触れた足：先は分からないので、損切りになったと数える
                s = 1 if H - o <= o - L else -1
                e, x = (max(o, H), L) if s > 0 else (min(o, L), H)
                y = e - s * (x - e)                                      # 逆向きなら、同じ幅の利益でなく同じ幅の損切り
                T.append((D[i], s * (x / e - 1), -abs(y / e - 1), e / atr[i], s))
                break
            s = 1 if up else -1
            e, w = (max(o, H) if s > 0 else min(o, L)), H - L
            x, y = walk(G, i, j, s, e - s * w, end), walk(G, i, j, -s, e + s * w, end)
            T.append((D[i], s * (x / e - 1), -s * (y / e - 1), e / atr[i], s))
            break
    return pd.DataFrame(T, columns=["d", "g", "f", "w", "s"])


def month(T, c, col="g"):
    return months(pd.DatetimeIndex(T.d), (T[col] - c) * T.w)


def check():
    for nm in MK:
        X = grid(nm)
        D, G, atr = X
        T = trades(X, *MK[nm][2:6])
        n = pd.Series(np.isfinite(G["o"][:, MK[nm][2]]), D).groupby(D.year).sum()
        # 部品を使わない数え直し
        a, b, z, end = MK[nm][2:6]
        bad, k, R = 0, 0, T.set_index("d")
        for i in range(0, len(D), 13):
            if D[i] not in R.index:
                continue
            k += 1
            H, L = max(v for v in G["h"][i, a:b] if v == v), min(v for v in G["l"][i, a:b] if v == v)
            pos = None
            for j in range(b, end):
                o, h, l = (G[q][i, j] for q in "ohl")
                if o != o:
                    continue
                if pos is None:
                    if j >= z:
                        break
                    if h >= H and l <= L:
                        s = 1 if H - o <= o - L else -1
                        pos = (s, max(o, H) if s > 0 else min(o, L), L if s > 0 else H, True)
                        break
                    if h >= H or l <= L:
                        s = 1 if h >= H else -1
                        e = max(o, H) if s > 0 else min(o, L)
                        pos = (s, e, e - s * (H - L), False)
                    continue
                s, e, sl, _ = pos
                if (s > 0 and l <= sl) or (s < 0 and h >= sl):
                    pos = (s, e, min(o, sl) if s > 0 else max(o, sl), True)
                    break
            s, e, sl, done = pos
            x = sl if done else G["o"][i, end]
            bad += abs(s * (x / e - 1) - R.g[D[i]]) > 1e-12
        print(nm, D[0].date(), D[-1].date(), "　寄り付きの足がある日", dict(n), "　取引", len(T), "　両方向の割合（買い）", r4(100 * (T.s > 0).mean(), 1), "%　数え直し", k, "回、違い", bad)
        assert bad == 0


def near(nm, X):
    a, b, z, e = MK[nm][2:6]
    long_ = b - a > 1
    R = []
    for q in ((b - 1, b, b + 1) if long_ else (b, b + 1, b + 2)):
        for w in (z - 1, z, z + 1):
            for x in (e - 1, e):
                R.append((q, max(w, q + 1), x))
    return a, R


def run():
    os.makedirs(OUT, exist_ok=True)
    rng, X = np.random.default_rng(50), {k: grid(k) for k in MK}
    T = {k: trades(X[k], *MK[k][2:6]) for k in MK}
    N = {}
    for k in MK:
        a, R = near(k, X[k])
        N[k] = [month(trades(X[k], a, *q), MK[k][6]) for q in R]
    days = pd.date_range("2016-12-01", "2026-12-01")
    rows = []
    for nm, L in (("A. 金", ["金"]), ("B. 6つの指数", B6)):
        v = sum(month(T[k], MK[k][6]) for k in L) / len(L)
        v2 = sum(month(T[k], 2 * MK[k][6]) for k in L) / len(L)
        s4 = [stab(v), stab(v[24:60]), stab(v[60:]), stab(v2)]
        F = []
        for _ in range(SETS):
            coin = rng.random(len(days)) < .5
            F.append(stab(sum(months(pd.DatetimeIndex(T[k].d), (np.where(coin[days.get_indexer(T[k].d)], T[k].g, T[k].f) - MK[k][6]) * T[k].w) for k in L)))
        p95 = float(np.quantile(F, .95))
        md = [stab(sum(N[k][i] for k in L) / len(L)) for i in range(18)]
        g = pd.concat([pd.Series((T[k].g - MK[k][6]).to_numpy(), pd.DatetimeIndex(T[k].d)) for k in L])
        r = pd.concat([pd.Series(T[k].g.to_numpy(), pd.DatetimeIndex(T[k].d)) for k in L])
        o, n = 100 * g[g.index < "2019"], 100 * g[g.index >= "2019"]
        dd = n.groupby(level=0).mean()
        l = [s4[0] >= 1 and min(s4[1:]) >= .5 and s4[0] > p95, np.median(md) >= .5, o.mean() > 0]
        rows.append(dict(形=nm, 回数=len(n), 費用の前パーセント=r4(100 * r[r.index >= "2019"].mean(), 4), 費用の後パーセント=r4(n.mean(), 4), 日ごとのt値=r4(tval(dd)), 勝率=r4(100 * (n > 0).mean(), 1), 安定度=r4(s4[0]), 二〇二一から二三年=r4(s4[1]), 二〇二四から二六年=r4(s4[2]), 費用2倍=r4(s4[3]), でたらめの95点=r4(p95), 近い形の真ん中=r4(np.median(md)),
                         近い形の幅=f"{min(md):.2f}〜{max(md):.2f}", 前の期間パーセント=r4(o.mean(), 4), 線="".join("○" if q else "×" for q in l), 答え="★（仮）" if all(l) else "△" if s4[0] >= .5 and s4[3] >= 0 and l[1] and l[2] else "×"))
    E = []
    for k in MK:
        v = month(T[k], MK[k][6])
        y = T[k][T[k].d >= "2019"]
        q = 100 * (y.g - MK[k][6])
        E.append(dict(市場=k, 回数=len(y), 費用の前パーセント=r4(100 * y.g.mean(), 4), 費用の後パーセント=r4(q.mean(), 4), t値=r4(tval(q)), 勝率=r4(100 * (q > 0).mean(), 1), 安定度=r4(stab(v)), 二〇二一から二三年=r4(stab(v[24:60])), 二〇二四から二六年=r4(stab(v[60:])), 近い形の真ん中=r4(np.median([stab(w) for w in N[k]])), 買いだけ=r4(q[y.s > 0].mean(), 3), 売りだけ=r4(q[y.s < 0].mean(), 3)))
    D, E = pd.DataFrame(rows), pd.DataFrame(E)
    D.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    E.to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(D.T.to_string(header=False))
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
