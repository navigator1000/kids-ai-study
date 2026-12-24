#!/usr/bin/env python3
"""朝9時に買い、夜9時に閉じるだけの形（株価指数と金、第20部、2026-12-24）。計画書 research/day_night.md。

使い方（最初の4つは ob_gold.py と同じ場所、<指数の時間足> は im_lab.py と同じ場所）
  python3 -I -W ignore project/tools/dn_lab.py <暗号> <金> <時間足> <1分足> check|run <指数の時間足> [<a144.npy>]
"""
import glob
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ob_gold as OG  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "day_night")
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
SYM = {"NAS100": "USATECHIDXUSD", "SP500": "USA500IDXUSD", "JPN225": "JPNIDXJPY", "金": None}
COST = {"NAS100": 0.0002, "SP500": 0.0002, "JPN225": 0.0004, "金": 0.0002}
NIGHT = {False: np.array([1, 1, 1, 1, 3]), True: np.array([1, 1, 3, 1, 1])}      # 夜9時に入った曜日ごとの晩の数（指数は金曜3日分、金は水曜3日分）
SWAP, NM = 0.079, 95                                   # 月の番号は2019年1月が0、2026年11月が94
r4 = OG.r4


def hours(nm):
    if nm == "金":
        return OG.gold()[["hr", "o", "h", "l", "c"]].reset_index(drop=True)
    L = []
    for f in sorted(glob.glob(os.path.join(OG.ARG, SYM[nm] + "_*.bi5"))):
        a, t0 = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT), int(np.datetime64(f[-11:-4] + "-01", "h").astype(np.int64))
        a = a[a["v"] > 0]
        L.append(pd.DataFrame({"hr": t0 + a["t"].astype(np.int64) // 3600, **{k: a[k] / 1000 for k in "ohlc"}}))
    H = pd.concat(L, ignore_index=True)
    return H[H.hr < int(np.datetime64("2026-12-01T00", "h").astype(np.int64))].reset_index(drop=True)


def days(H):
    """1行＝1つの平日（日付は日本時間の朝9時の日）。P[x]＝その日の日本時間 x 時の値段、dn＝前の日足が下げたか、atr＝値幅の14日平均（前の日まで）"""
    et = pd.to_datetime(H.hr * 3600, unit="s", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    lab = (et + pd.Timedelta(hours=7)).dt.normalize()                        # ニューヨークの17時で区切る日足
    g = H.assign(lab=lab.to_numpy()).groupby("lab").agg(hi=("h", "max"), lo=("l", "min"), c=("c", "last"), n=("hr", "size"))
    g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
    pc = g.c.shift(1)
    g["atr"] = (np.maximum(g.hi, pc) - np.minimum(g.lo, pc)).rolling(14).mean().shift(1)
    g["dn"] = np.where(pc.shift(1).notna(), pc < pc.shift(1), np.nan)
    at = pd.Series(H.o.to_numpy(), index=H.hr.to_numpy())
    b = (g.index.to_numpy().astype("datetime64[h]")).astype(np.int64)        # その日の UTC 0時＝日本時間の9時
    P = pd.DataFrame({x: at.reindex(b + x - 9).to_numpy() for x in range(7, 34)}, index=g.index)
    g = g.join(P)
    g = g[g[9].notna()]
    g["next9"] = g[9].shift(-1)
    g["m"] = (g.index.year - 2019) * 12 + g.index.month - 1
    return g


def ret(D, a, b, cost, nm=None):
    """日ごとの R。a 時に買い b 時に閉じる（b＝"next9" は次の平日の朝9時まで。スワップも引く）"""
    x = D[b] / D[a] - 1
    if b == "next9":
        x = x - SWAP / 365 * NIGHT[nm == "金"][D.index.dayofweek.to_numpy()]
    return (x - cost) / (D.atr / D[9])


def month(D, r):
    ok = r.notna() & (D.m >= 0) & (D.m < NM)
    return np.bincount(D.m[ok], r[ok], NM)


def stab(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(12) if x.std() > 0 else 0.0


tval = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(len(x))      # noqa: E731


def check():
    for nm in SYM:
        H = hours(nm)
        D = days(H)
        r = ret(D, 9, 21, COST[nm])
        Q = {}                                          # 部品を使わない数え直し
        for k, o, h, l, c in zip(H.hr, H.o, H.h, H.l, H.c):
            t = pd.Timestamp(int(k) * 3600, unit="s", tz="UTC").tz_convert("America/New_York")
            d = (t.tz_localize(None) + pd.Timedelta(hours=7)).date()
            Q.setdefault(d, []).append((int(k), o, h, l, c))
        L = [(d, max(q[2] for q in v), min(q[3] for q in v), v[-1][4], {q[0]: q[1] for q in v}) for d, v in sorted(Q.items()) if len(v) >= 6 and d.weekday() < 5]
        n = same = dn = 0
        for i in range(15, len(L)):
            d, _, _, _, P = L[i]
            k = (d - pd.Timestamp("1970-01-01").date()).days * 24
            if k not in P or k + 12 not in P:
                continue
            tr = [max(L[j][1], L[j - 1][3]) - min(L[j][2], L[j - 1][3]) for j in range(i - 14, i)]
            v = (P[k + 12] / P[k] - 1 - COST[nm]) / (sum(tr) / 14 / P[k])
            n, a = n + 1, r.get(pd.Timestamp(d))
            same += a is not None and abs(a - v) < 1e-9
            dn += bool(D.dn[pd.Timestamp(d)]) == (L[i - 1][3] < L[i - 2][3])
        m = int(r.notna().sum())
        print(nm, H.hr.size, "本、平日", len(D), "日（", str(D.index[0].date()), "〜", str(D.index[-1].date()), "）数え直し", n, "日、同じ", same, "日、前の日の上げ下げも同じ", dn, "日", "OK" if n == same == dn == m > 1800 else "ちがう", "　夜9時の値段がない日", int(D[21].isna().sum()))
        assert n == same == dn == m > 1800
        w = ret(D, 9, 22, COST[nm])
        assert (abs(w - r) > 1e-9).sum() > 1500          # わざと1時間ずらすと、ほとんどの日が変わる


def line(nm, x, x2, t, rest):
    s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
    print(f"{nm}：{len(t)}回、1回 {t.mean():+.4f}R（t {tval(t):.2f}）　2019年から {s[0]:.2f}、2021〜23年 {s[1]:.2f}、2024〜26年 {s[2]:.2f}、費用2倍 {s[3]:.2f}　{rest}")
    return s


def run():
    os.makedirs(OUT, exist_ok=True)
    D = {nm: days(hours(nm)) for nm in SYM}
    D = {nm: d[(d.m >= 0) & (d.m < NM)] for nm, d in D.items()}
    rng, res = np.random.default_rng(20), []
    pair = ("NAS100", "SP500")

    def S(a, b, mult=1):
        return [ret(D[nm], a, b, mult * COST[nm]).where(D[nm].dn == 1) for nm in pair]

    x, x2 = (sum(month(D[nm], 0.5 * r) for nm, r in zip(pair, S(9, 21, k))) for k in (1, 2))
    al = [ret(D[nm], 9, 21, COST[nm]) for nm in pair]
    Z = pd.concat(al, axis=1).dropna()
    both = pd.concat([D[nm].dn for nm in pair], axis=1).reindex(Z.index)
    zz, mm, cnt = Z.to_numpy(), D["SP500"].m.reindex(Z.index).to_numpy().astype(int), [both.iloc[:, j].to_numpy() == 1 for j in (0, 1)]
    fk = []
    ix = [np.flatnonzero(mm == i) for i in range(NM)]
    for _ in range(2000):                               # 同じ月の平日から、同じ数だけ
        v = np.zeros(NM)
        for i in range(NM):
            for j in (0, 1):
                v[i] += 0.5 * zz[rng.choice(ix[i], int(cnt[j][ix[i]].sum()), replace=False), j].sum()
        fk.append(stab(v))
    fk = np.array(fk)
    g25 = [stab(sum(month(D[nm], 0.5 * r) for nm, r in zip(pair, S(a, b)))) for a in range(7, 12) for b in range(19, 24)]
    t = pd.concat(S(9, 21)).dropna()
    s = line("指数の形（S）", x, x2, t, f"でたらめの95%点 {np.quantile(fk, .95):.2f}（本物以上 {int((fk >= stab(x)).sum())}/2000）　25通りの真ん中 {np.median(g25):.2f}（{min(g25):.2f}〜{max(g25):.2f}）")
    res.append(("指数の形（S）", s, s[0] > np.quantile(fk, .95), np.median(g25), x))
    d = D["金"]
    y, y2 = month(d, ret(d, 9, 21, COST["金"])), month(d, ret(d, 9, 21, 2 * COST["金"]))
    df = (ret(d, 9, 21, 0) - (d.next9 / d[21] - 1) / (d.atr / d[9])).dropna()
    h25 = [stab(month(d, ret(d, a, b, COST["金"]))) for a in range(7, 12) for b in range(19, 24)]
    s = line("金の形（G）", y, y2, ret(d, 9, 21, COST["金"]).dropna(), f"朝→夜と夜→朝の差 {df.mean():+.4f}R（t {tval(df):.2f}）　25通りの真ん中 {np.median(h25):.2f}（{min(h25):.2f}〜{max(h25):.2f}）")
    res.append(("金の形（G）", s, tval(df) >= 2, np.median(h25), y))
    rows = []
    for nm, s, l2, md, _ in res:
        l1, l3 = s[0] >= 1 and min(s[1:]) >= .5, md >= .8
        rows.append(dict(形=nm, 二〇一九年から=r4(s[0]), 二〇二一から二三年=r4(s[1]), 二〇二四から二六年=r4(s[2]), 費用2倍=r4(s[3]), 線1="○" if l1 else "×", 線2="○" if l2 else "×", 真ん中25通り=r4(md), 線3="○" if l3 else "×",
                         答え="線4へ" if l1 and l2 and l3 else "△" if s[0] >= .5 and s[3] >= 0 and l2 and md >= .5 else "×"))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    R = []
    for nm in SYM:
        d = D[nm]
        for lab, a, b in (("朝9時→夜9時", 9, 21), ("夜9時→翌朝9時", 21, "next9")):
            for cn, ok in (("毎日", d.dn >= 0), ("下げた翌日", d.dn == 1), ("上げた翌日", d.dn == 0)):
                r, z = ret(d, a, b, COST[nm], nm).where(ok), (d[b] / d[a] - 1).where(ok).dropna()
                v = month(d, r)
                R.append(dict(市場=nm, 時間=lab, 条件=cn, 回数=len(z), 費用の前パーセント=r4(100 * z.mean(), 3), t値=r4(tval(z)), 安定度=r4(stab(v)), 前の期間=r4(stab(v[24:60])), 後の期間=r4(stab(v[60:])), 一年のR=r4(12 * v.mean(), 1), いちばん悪い回のR=r4(r.min(), 1)))
    pd.DataFrame(R).to_csv(os.path.join(OUT, "map.csv"), index=False)
    print(pd.DataFrame(R).to_string(index=False))
    W = []
    for nm in SYM:                                      # 1時間ごとの平均の動き（%の100分の1＝bp）
        d = D[nm]
        W.append(dict(市場=nm, **{f"{x % 24}時": r4(1e4 * (d[x + 1] / d[x] - 1).mean(), 1) for x in range(7, 33)}))
    pd.DataFrame(W).to_csv(os.path.join(OUT, "hours.csv"), index=False)
    print(pd.DataFrame(W).set_index("市場").T.to_string())
    yr = [dict(年=2019 + i, 指数の形=r4(x[12 * i:12 * i + 12].sum(), 1), 金の形=r4(y[12 * i:12 * i + 12].sum(), 1)) for i in range(8)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).to_string(index=False))
    if len(sys.argv) > 7:
        A = np.load(sys.argv[7])[:, 24:]
        base = np.median([OG.stab(a) for a in A])
        for nm, v in (("指数の形（S）", x), ("金の形（G）", y)):
            for k in (0.25, 0.5):
                print(f"オススメの形（1R＝1%）に{nm}を1回{k}%で足すと：{base:.3f} → {np.median([OG.stab(a + k * v) for a in A]):.3f}、月の相関 {np.median([np.corrcoef(a, v)[0, 1] for a in A]):.2f}")


if __name__ == "__main__":
    dict(check=check, run=run)[OG.CMD]()
