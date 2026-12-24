#!/usr/bin/env python3
"""S&P500 が下げすぎた時に、BTC と ETH を買う（第23部、2026-12-24）。計画書 research/cross_dip.md。

使い方（<日足> は ix_lab.py と同じ場所、<暗号の日足> は BTC.csv・ETH.csv のある場所＝日本時間9時で区切った日足）
  python3 -I -W ignore project/tools/xd_lab.py <日足> <暗号の日足> check|run [<a144.npy>]
"""
import csv
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "cross_dip")
YD, CD = sys.argv[1], sys.argv[2]
COST, SWAP, NM = {"BTC": 0.000535, "ETH": 0.001714}, {"BTC": 0.25, "ETH": 0.35}, 95
r4 = lambda x, n=2: round(float(x), n)                 # noqa: E731


def stab(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(12) if x.std() > 0 else 0.0


def tval(v):
    v = np.asarray(v, float)
    return v.mean() / v.std(ddof=1) * np.sqrt(len(v))


def spx():
    j = json.load(open(os.path.join(YD, "GSPC.json")))["chart"]["result"][0]
    t = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
    s = pd.Series(j["indicators"]["quote"][0]["close"], index=t).dropna()
    return s[~s.index.duplicated()].loc["2014-01-01":"2026-11-30"]


def coin(a):
    d = pd.read_csv(os.path.join(CD, a + ".csv"), parse_dates=["t"]).set_index("t")
    pc = d.close.shift(1)
    d["atr"] = (np.maximum(d.high, pc) - np.minimum(d.low, pc)).rolling(14).mean().shift(1)
    return d.loc[:"2026-12-01"]


def rsi(c, n=2):
    d = np.diff(c, prepend=np.nan)
    u, w = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    a, b, out = np.nan, np.nan, np.full(len(c), np.nan)
    for i in range(1, len(c)):
        if i == n:
            a, b = u[1:n + 1].mean(), w[1:n + 1].mean()
        elif i > n:
            a, b = (a * (n - 1) + u[i]) / n, (b * (n - 1) + w[i]) / n
        if i >= n:
            out[i] = 100.0 if b == 0 else 100 - 100 / (1 + a / b)
    return out


def deals(s, lo=10, ma=5):
    """[(買う朝, 売る朝)]。合図の出た終値の、次の暦日の UTC 0時（日本時間9時）"""
    c, r, m, out, a = s.to_numpy(), rsi(s.to_numpy()), s.rolling(ma).mean().to_numpy(), [], None
    for i in range(len(c)):
        if a is None and r[i] < lo:
            a = i
        elif a is not None and c[i] > m[i]:
            out.append((s.index[a] + pd.Timedelta(days=1), s.index[i] + pd.Timedelta(days=1)))
            a = None
    return out


def legs(D, T, cost, swap):
    """1回ごとの表。i・j＝買う足と売る足の番号"""
    ix, o, atr, R = D.index, D.open.to_numpy(), D.atr.to_numpy(), []
    for a, b in T:
        if a in ix and b in ix and np.isfinite(atr[ix.get_loc(a)]):
            i, j = ix.get_loc(a), ix.get_loc(b)
            g = o[j] / o[i] - 1 - cost - swap / 365 * (b - a).days
            R.append((a, b, i, j, g, g * o[i] / atr[i]))
    return pd.DataFrame(R, columns=["a", "b", "i", "j", "g", "R"])


def month(D, L, cost, swap):
    """持っている間の毎日の値動きを、その月に付ける（2019年1月から）"""
    o, atr, m, x = D.open.to_numpy(), D.atr.to_numpy(), ((D.index.year - 2019) * 12 + D.index.month - 1).to_numpy(), np.zeros(NM)
    for i, j in zip(L.i, L.j):
        k = np.arange(i, j)
        z = ((o[k + 1] - o[k]) / o[i] - swap / 365) * o[i] / atr[i]
        z[0] -= cost * o[i] / atr[i]
        ok = (m[k] >= 0) & (m[k] < NM)
        np.add.at(x, m[k][ok], z[ok])
    return x


def both(C, T, mult=1.0):
    return sum(0.5 * month(C[a], legs(C[a], T, mult * COST[a], SWAP[a]), mult * COST[a], SWAP[a]) for a in C)


def check():
    s, C = spx(), {a: coin(a) for a in COST}
    T = deals(s)
    for a in C:                                        # 部品を使わない数え直し
        P = {r["t"]: (float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])) for r in csv.DictReader(open(os.path.join(CD, a + ".csv")))}
        days = sorted(P)
        c, au, ad, hold, res = list(s), 0.0, 0.0, None, {}
        D = [str(d.date()) for d in s.index]
        nx = lambda d: str((pd.Timestamp(d) + pd.Timedelta(days=1)).date())      # noqa: E731
        for i in range(1, len(c)):
            g, l = max(c[i] - c[i - 1], 0), max(c[i - 1] - c[i], 0)
            au, ad = (au + g / 2, ad + l / 2) if i <= 2 else ((au + g) / 2, (ad + l) / 2)
            v = 100 if ad == 0 else 100 * au / (au + ad)
            if hold is None and i >= 2 and v < 10:
                hold = nx(D[i])
            elif hold and i >= 4 and c[i] > sum(c[i - 4:i + 1]) / 5:
                e = nx(D[i])
                if hold in P and e in P:
                    k = days.index(hold)
                    if k >= 15:
                        tr = [max(P[days[q]][1], P[days[q - 1]][3]) - min(P[days[q]][2], P[days[q - 1]][3]) for q in range(k - 14, k)]
                        p, n = P[hold][0], (pd.Timestamp(e) - pd.Timestamp(hold)).days
                        res[hold] = (P[e][0] / p - 1 - COST[a] - SWAP[a] / 365 * n) * p / (sum(tr) / 14)
                hold = None
        L = legs(C[a], T, COST[a], SWAP[a])
        n = sum(abs(res.get(str(q.a.date()), 9e9) - q.R) < 1e-9 for q in L.itertuples())
        x, z = month(C[a], L, COST[a], SWAP[a]), L[L.a >= "2019-01-01"]
        print(a, "日足", len(C[a]), "本（", C[a].index[0].date(), "〜", C[a].index[-1].date(), "）取引", len(L), "回（2019年から", len(z), "回）、数え直し", len(res), "回、同じ", n, "回", "OK" if n == len(L) == len(res) > 100 else "ちがう",
              f"　月に分けた合計との差 {abs(x.sum() - z.R.sum()):.1e}　抜けた日 {int((np.diff(C[a].index.to_numpy()).astype('timedelta64[D]').astype(int) != 1).sum())}")
        assert n == len(L) == len(res) > 100 and abs(x.sum() - z.R.sum()) < 1.5
    print("曜日ごとの買う日（月〜日）", np.bincount([a.dayofweek for a, _ in T], minlength=7).tolist(), "　わざと線を12にすると回数", len(T), "→", len(deals(s, lo=12)))


def run():
    os.makedirs(OUT, exist_ok=True)
    s, C = spx(), {a: coin(a) for a in COST}
    T = deals(s)
    x, x2, rng = both(C, T), both(C, T, 2.0), np.random.default_rng(23)
    v = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
    N = [(b - a).days for a, b in T if a >= pd.Timestamp("2019-01-01")]
    day = pd.date_range("2019-01-01", "2026-11-10")
    fk = np.array([stab(both(C, [(day[i], day[i] + pd.Timedelta(days=n)) for i, n in zip(rng.integers(0, len(day), len(N)), N)])) for _ in range(2000)])
    near = pd.DataFrame([[stab(both(C, deals(s, lo, ma))) for ma in (3, 5, 10)] for lo in (5, 10, 15)], index=["RSI 5", "RSI 10", "RSI 15"], columns=["3日平均", "5日平均", "10日平均"])
    L = {a: legs(C[a], T, COST[a], SWAP[a]) for a in C}
    old = pd.concat([l[(l.a < "2019-01-01")] for l in L.values()])
    og = old.groupby("a").g.mean()                      # 同じ日の BTC と ETH は1回に数える
    A = np.load(sys.argv[4])[:, 24:]
    b0, b1 = np.median([stab(a) for a in A]), np.median([stab(a + 0.5 * x) for a in A])
    md, p95 = float(np.median(near.to_numpy())), float(np.quantile(fk, .95))
    l1, l2, l3, l4 = v[0] >= 1 and min(v[1:]) >= .5 and v[0] > p95, md >= .8, og.mean() > 0 and tval(og) >= 1.5, b1 - b0 >= .1
    mid = v[0] >= .5 and v[3] >= 0 and md >= .5 and og.mean() > 0
    R = [dict(線=1, 内容="2019年から／2021〜23年／2024〜26年／費用2倍／でたらめの95%点", 数字="／".join(f"{q:.2f}" for q in v + [p95]), 判定="○" if l1 else "×"),
         dict(線=2, 内容="9通りの真ん中（下〜上）", 数字=f"{md:.2f}（{near.to_numpy().min():.2f}〜{near.to_numpy().max():.2f}）", 判定="○" if l2 else "×"),
         dict(線=3, 内容="2015〜2018年の1回の平均と t 値", 数字=f"{100 * og.mean():+.2f}%・{tval(og):.2f}（{len(og)}回）", 判定="○" if l3 else "×"),
         dict(線=4, 内容="オススメの形に足した時の見込み", 数字=f"{b0:.3f} → {b1:.3f}（月の相関 {np.median([np.corrcoef(a, x)[0, 1] for a in A]):.2f}）", 判定="○" if l4 else "×")]
    pd.DataFrame(R).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    near.round(2).to_csv(os.path.join(OUT, "near.csv"))
    print(pd.DataFrame(R).to_string(index=False), "\\n答え：", "★（仮）" if l1 and l2 and l3 else "△" if mid else "×", f"　でたらめの真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= v[0]).sum())}/2000")
    print(near.round(2).to_string())
    Q = []
    for a, l in L.items():
        for nm, z in (("2015〜18年", l[l.a < "2019-01-01"]), ("2019年から", l[l.a >= "2019-01-01"]), ("2019〜20年", l[(l.a >= "2019-01-01") & (l.a < "2021-01-01")]), ("2021〜23年", l[(l.a >= "2021-01-01") & (l.a < "2024-01-01")]), ("2024〜26年", l[l.a >= "2024-01-01"])):
            Q.append(dict(銘柄=a, 期間=nm, 回数=len(z), 一回パーセント=r4(100 * z.g.mean()), t値=r4(tval(z.g)), 勝率=r4(100 * (z.g > 0).mean(), 1), 平均の日数=r4((z.b - z.a).dt.days.mean(), 1), 一番の負けパーセント=r4(100 * z.g.min(), 1), 一回のR=r4(z.R.mean(), 3)))
        w = month(C[a], l, COST[a], SWAP[a])
        print(a, f"だけ（1R）：2019年から {stab(w):.2f}、2021〜23年 {stab(w[24:60]):.2f}、2024〜26年 {stab(w[60:]):.2f}")
    pd.DataFrame(Q).to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(pd.DataFrame(Q).to_string(index=False))
    yr = [dict(年=2019 + i, R=r4(x[12 * i:12 * i + 12].sum())) for i in range(8)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).T.to_string(header=False))
    pd.concat([l.assign(銘柄=a) for a, l in L.items()]).drop(columns=["i", "j"]).round(5).to_csv(os.path.join(OUT, "trades.csv"), index=False)


if __name__ == "__main__":
    dict(check=check, run=run)[sys.argv[3]]()
