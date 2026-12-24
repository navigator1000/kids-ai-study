#!/usr/bin/env python3
"""日経225を夜だけ持つ形と、日本の株の言い伝え（第94部、2026-12-24）。計画書 research/nikkei_night.md。

使い方：python3 -I -u -W ignore project/tools/nw_lab.py check|run <2016年11月までの指数の時間足> <指数の時間足> <Yahoo の日足 yd2>
"""
import glob
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CMD, OLD, NEW, YD2 = sys.argv[1:5]
OUT = os.path.join(HERE, "..", "research", "nikkei_night")
FEE, HOLD = .0002, .015
r4 = lambda x, n=2: round(float(x) + 0.0, n)                             # noqa: E731
stab = lambda v: float(np.mean(v) / np.std(v, ddof=1) * 12 ** .5)        # noqa: E731
tval = lambda v: float(np.mean(v) / np.std(v, ddof=1) * len(v) ** .5)    # noqa: E731


def daily():
    j = json.load(open(os.path.join(YD2, "N225.json")))["chart"]["result"][0]
    q = j["indicators"]["quote"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("Asia/Tokyo").normalize().tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=t).dropna()
    return d[(~d.index.duplicated()) & (d.index < "2026-12-01")]


def hourly():
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R = []
    for d in (OLD, NEW):
        for f in sorted(glob.glob(os.path.join(d, "JPNIDXJPY_*.bi5"))):
            b = open(f, "rb").read()
            if not b:
                continue
            a = np.frombuffer(lzma.decompress(b), dt)
            a = a[a["v"] > 0]
            R.append(pd.Series(a["o"] / 1e3, index=pd.Timestamp(f[-11:-4] + "-01") + pd.to_timedelta(a["t"].astype(np.int64), unit="s")))
    x = pd.concat(R).sort_index()
    x = x[~x.index.duplicated()]
    x.index = x.index + pd.Timedelta(hours=9)                            # 日本時間
    return x


def at(x, d, h):
    """日本時間 h 時の始値。無ければ2時間後まで待つ"""
    y = x.reindex(d + pd.Timedelta(hours=h)).to_numpy()
    for k in (1, 2):
        z = x.reindex(d + pd.Timedelta(hours=h + k)).to_numpy()
        y = np.where(np.isfinite(y), y, z)
    return y


def table(h=16):
    d, x = daily(), hourly()
    p = d.close.shift(1)
    tr = np.maximum(d.high - d.low, np.maximum((d.high - p).abs(), (d.low - p).abs()))
    w = (d.close / tr.rolling(14).mean()).shift(1)                       # 前の日までの ATR
    T = pd.DataFrame(dict(m9=at(x, d.index, 9), m16=at(x, d.index, h), w=w.to_numpy()), index=d.index).loc["2013-06":]
    T["n9"] = T.m9.shift(-1)
    T["days"] = np.r_[np.diff(T.index.to_numpy()).astype("timedelta64[D]").astype(float), np.nan]
    T["night"], T["day"] = T.n9 / T.m16 - 1, T.m16 / T.m9 - 1
    T["mi"] = (T.index.year - 2013) * 12 + T.index.month - 1
    return T, d


def months(T, r, n=167):
    b = np.isfinite(r) & np.isfinite(T.w.to_numpy())
    return np.bincount(T.mi.to_numpy()[b], (.5 * r * T.w.to_numpy())[b] * 1.0, n)[5:n]       # 2013年6月〜2026年11月（162か月）


Z19, Z21, Z24, Z23 = 67, 91, 127, 120                                    # 162か月の中の、2019年1月・2021年1月・2024年1月・2023年6月


def five(v, v2):
    return [stab(v[Z23:]), stab(v[Z19:]), stab(v[Z21:Z24]), stab(v[Z24:]), stab(v2[Z19:]), stab(v[:Z19])]


def forms(T, mult=1.0):
    ny = T.night.to_numpy() - mult * FEE - HOLD * (T.days.to_numpy() * 24 - 7) / 24 / 365
    dy = T.day.to_numpy() - mult * FEE - HOLD * 7 / 24 / 365
    al = (1 + T.night.to_numpy()) * 1 - 1 + T.day.to_numpy() - HOLD * T.days.to_numpy() / 365
    return ny, dy, al


def right_days(d):
    """3月と9月の権利付き最終日：2019年7月16日からは月末の最後の営業日の2営業日前、それまでは3営業日前"""
    ix, out = d.index, []
    for y in range(1965, 2027):
        for m in (3, 9):
            q = np.where((ix.year == y) & (ix.month == m))[0]
            if len(q):
                k = q[-1] - (2 if pd.Timestamp(y, m, 1) >= pd.Timestamp("2019-07-16") else 3)
                if k >= 10:
                    out.append(k)
    return np.array(out)


def lore(d):
    ix, c = d.index, d.close.to_numpy()
    R = {}
    k = right_days(d)
    R["権利取り"] = [(i - 10, i, 1) for i in k]
    s = []
    for (y, m), g in pd.Series(np.arange(len(ix)), index=ix).groupby([ix.year, ix.month]):
        f = [pd.Timestamp(y, m, q) for q in range(8, 15) if pd.Timestamp(y, m, q).weekday() == 4][0]      # 第2金曜
        tu, we = f - pd.Timedelta(days=3), f - pd.Timedelta(days=2)
        if tu in ix and we in ix:
            s.append((ix.get_loc(tu), ix.get_loc(we), -1))
    R["魔の水曜日"] = s
    e = [np.where(ix.year == y)[0][-1] for y in range(1965, 2026)]
    R["掉尾の一振"] = [(i - 5, i, 1) for i in e]
    R["大発会のご祝儀"] = [(i, i + 1, 1) for i in e if i + 1 < len(ix)]
    z = []
    for y in range(1965, 2027):
        a, b = np.where(ix >= f"{y}-02-03")[0], np.where(ix >= f"{y}-03-21")[0]
        if len(a) and len(b):
            z.append((a[0], b[0], -1))
    R["節分天井・彼岸底"] = z
    return {k: (np.array(v)[:, 0], np.array([s * (c[b] / c[a] - 1) for a, b, s in v])) for k, v in R.items()}


def check():
    T, d = table()
    n = T[["m9", "m16", "n9"]].notna().mean()
    print("値段のある割合", n.round(3).to_dict(), "　日", len(T))
    z = pd.concat([np.log(T.m16).diff().rename("a"), np.log(d.close).diff().rename("b")], axis=1).loc["2013-06":].dropna()
    print("16時から16時の動きと、Yahoo の終値の動きの相関", r4(z.a.corr(z.b), 3), "　1日ずらす", r4(z.a.corr(z.b.shift(1)), 3))
    U = table(15)[0].m16.loc[:"2024-11-04"]                               # 東証の終わりは2024年11月4日まで15時
    u = pd.concat([np.log(U).diff().rename("a"), np.log(d.close).diff().rename("b")], axis=1).loc["2013-06":"2024-11-04"].dropna()
    print("　15時から15時なら（2024年11月4日まで）", r4(u.a.corr(u.b), 3))
    assert z.a.corr(z.b) > .95 > .3 > abs(z.a.corr(z.b.shift(1))) and u.a.corr(u.b) > .98
    k = {str(d.index[i].date()) for i in right_days(d)}
    want = {"2024-03-27", "2018-09-25", "2025-09-26", "2020-03-27"}
    print("権利付き最終日", sorted(k)[-6:], want <= k)
    assert want <= k
    L = lore(d)
    q = [str(d.index[i].date()) for i in L["魔の水曜日"][0]]
    print("SQ の週の火曜", q[-3:], "2024-03-05" in q, "　数", {a: len(b[1]) for a, b in L.items()})
    assert "2024-03-05" in q
    x, bad = hourly(), 0
    for i in range(0, len(T) - 1, 7):                                    # 部品を使わずに数え直す
        a, b = T.index[i], T.index[i + 1]
        g = lambda t: next((x[t + pd.Timedelta(hours=j)] for j in range(3) if t + pd.Timedelta(hours=j) in x.index), np.nan)      # noqa: E731
        w = g(b + pd.Timedelta(hours=9)) / g(a + pd.Timedelta(hours=16)) - 1
        v = T.night.iloc[i]
        bad += (np.isfinite(w) != np.isfinite(v)) or (np.isfinite(w) and abs(w - v) > 1e-12)
    print("夜の動きの数え直しの違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    T, d = table()
    f1, f2 = forms(T), forms(T, 2.0)
    R, V = [], {}
    for nm, a, b in zip(("夜だけ（16時→翌朝9時）", "昼だけ（9時→16時）", "ずっと持つ"), f1, f2):
        v, v2 = months(T, a), months(T, b)
        V[nm] = v
        R.append(dict(形=nm, **dict(zip(("一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍", "二〇一三から一八年"), map(r4, five(v, v2)))), 一年パーセント=r4(12 * v[Z19:].mean())))
    for h in (15, 17):
        U, _ = table(h)
        u = forms(U)[0]
        v = months(U, u)
        R.append(dict(形=f"夜だけ（{h}時→翌朝9時）", **dict(zip(("一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍", "二〇一三から一八年"), map(r4, five(v, months(U, forms(U, 2.0)[0]))))), 一年パーセント=r4(12 * v[Z19:].mean())))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "night.csv"), index=False)
    print(R.to_string(index=False))
    g = T.dropna()
    for nm, a, b in (("2013年6月〜2018年", "2013", "2018"), ("2019〜2026年", "2019", "2026")):
        q = g.loc[a:b]
        print(nm, "　費用の前の1日：夜", r4(100 * q.night.mean(), 4), "%（t", r4(tval(q.night)), "）　昼", r4(100 * q.day.mean(), 4), "%（t", r4(tval(q.day)), "）　", len(q), "日")
    # でたらめ：毎日、夜の動きの向きをくじで決める
    rng = np.random.default_rng(94)
    x = f1[0]
    c = T.night.to_numpy() - x
    F = [stab(months(T, np.where(rng.random(len(T)) < .5, 1, -1) * T.night.to_numpy() - c)[Z19:]) for _ in range(2000)]
    p = float(np.quantile(F, .95))
    A = five(months(T, f1[0]), months(T, f2[0]))
    al = stab(V["ずっと持つ"][Z19:])
    L = [("A1. ★の決まり", A[1] >= 1 and min(A[2:5]) >= .5 and A[1] > p, f"2019年から{r4(A[1])}・{r4(A[2])}・{r4(A[3])}・費用2倍{r4(A[4])}・でたらめの95%点{r4(p)}"),
         ("A2. 2013年6月〜2018年でも0.5以上", A[5] >= .5, r4(A[5])),
         ("A3. ずっと持つ形より0.2以上よい", A[1] - al >= .2, f"{r4(A[1])}と{r4(al)}"),
         ("A4. 1位と同じ窓で1.27を超える", A[0] > 1.273, r4(A[0]))]
    Q = []
    for nm, (i, r) in lore(d).items():
        y = d.index[i].year
        for e, z in (("1965〜1989年", y < 1990), ("1990〜2012年", (y >= 1990) & (y < 2013)), ("2012年まで", y < 2013), ("2013年から", y >= 2013)):
            q = r[z] - FEE
            Q.append(dict(言い伝え=nm, 期間=e, 回数=len(q), 一回の平均=r4(100 * q.mean(), 3), t=r4(tval(q)), 勝率=r4(100 * (q > 0).mean(), 0)))
        o, n = r[y < 2013] - FEE, r[y >= 2013] - FEE
        L.append((f"B. {nm}", tval(o) >= 2 and n.mean() > 0 and tval(n) >= 1, f"2012年まで1回{r4(100 * o.mean())}%（t {r4(tval(o))}、{len(o)}回）、2013年から1回{r4(100 * n.mean())}%（t {r4(tval(n))}、{len(n)}回）"))
    Q = pd.DataFrame(Q)
    Q.to_csv(os.path.join(OUT, "lore.csv"), index=False)
    print(Q.to_string(index=False))
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for a in L:
        print("○" if a[1] else "×", a[0], "：", a[2])
    # ふだんの日とくらべる：同じ長さだけ持った時の平均
    c = d.close
    for nm, k, s in (("10日", 10, 1), ("1日", 1, 1), ("5日", 5, 1)):
        q = (c.shift(-k) / c - 1).dropna()
        print("ふだん", nm, "持った時の平均", r4(100 * q[:"2012"].mean(), 3), "%（2012年まで）、", r4(100 * q["2013":].mean(), 3), "%（2013年から）")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
