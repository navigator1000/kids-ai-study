#!/usr/bin/env python3
"""第10部（RL-BTC-3）の取引を、計画書（research/wild_all.md）の決まりだけから書いた別の計算で数え直す。検証の道具（sc10_lab.py）の関数は1つも使わない。

使い方：python3 -I project/tools/sc10_recount.py <暗号の1分足> <値幅の測り方>
  same    道具と同じ測り方（1分ごとに、直近5分の値幅を240分ならす）
  simple  5分足48本の値幅の、ふつうの平均
  chart   ふつうのチャートの ATR(48)（5分足、ワイルダー式）
年ごとの設定は research/wild_all/picks.csv、比べる相手は research/wild_all/trades.csv（sc10_lab.py の more が書く）。
"""
import os
import re
import sys

import numpy as np
import pandas as pd

SRC, MODE = sys.argv[1], sys.argv[2]
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "wild_all")
X, m = np.load(os.path.join(SRC, "BTCUSDT.npy"), mmap_mode="r"), np.load(os.path.join(SRC, "BTCUSDT_meta.npz"))
ix = pd.to_datetime(int(m["t0"]) * 60, unit="s") + pd.to_timedelta(np.arange(len(X)), unit="min")
d = pd.DataFrame(np.array(X[:, :4]), index=ix, columns=list("ohlc")); d["ok"] = m["ok"]
d = d["2018-06-01":"2026-11-30 23:59"]
def bars(df, rule, off="0min"):
    return df.resample(rule, offset=off, label="left", closed="left").agg(dict(o="first", h="max", l="min", c="last"))
def tr(b):
    p = b.c.shift(1); return pd.concat([b.h - b.l, (b.h - p).abs(), (b.l - p).abs()], axis=1).max(axis=1)
def rsi(c, n=14):
    x = c.diff(); u, w = x.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(), (-x.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean(); return 100 * u / (u + w)
B5, B15 = bars(d, "5min"), bars(d, "15min"); R5, R15 = rsi(B5.c), rsi(B15.c)
end5, end15 = B5.index + pd.Timedelta("5min"), B15.index + pd.Timedelta("15min")     # 足が確定する時刻＝次の1分の始まり
r5 = pd.Series(R5.to_numpy(), index=end5).reindex(d.index)                            # 5分ごとの始まりにだけ値がある
if MODE == "chart":                                                                    # ふつうのチャートの ATR(48)（ワイルダー式）÷ 終値。直前に確定した5分足のもの
    u = pd.Series((tr(B5).ewm(alpha=1 / 48, adjust=False).mean() / B5.c).to_numpy(), index=end5).reindex(d.index).ffill()
elif MODE == "simple":                                                                 # 5分足48本の単純平均
    u = pd.Series((tr(B5).rolling(48).mean() / B5.c).to_numpy(), index=end5).reindex(d.index).ffill()
else:                                                                                  # 1分ごとに、直近5分の値幅を240分ならす
    pc = d.c.shift(5); a = pd.concat([d.h.rolling(5).max(), pc], axis=1).max(axis=1) - pd.concat([d.l.rolling(5).min(), pc], axis=1).min(axis=1)
    u = (a.rolling(240).mean() / d.c).shift(1)                                         # 分 t の始まりまでに分かる値
U, O, H, L, C, RR, OK = u.to_numpy(), d.o.to_numpy(), d.h.to_numpy(), d.l.to_numpy(), d.c.to_numpy(), r5.to_numpy(), d.ok.to_numpy()
pos = lambda ts: d.index.get_indexer(ts)
sig = {}
for tf, r, e in ((5, R5, end5), (15, R15, end15)):
    for lo in (15, 20, 25):
        q = (r <= lo) & (r.shift(1) > lo); k = pos(e[q.to_numpy()]); sig[f"{tf}分足の RSI が{lo}以下"] = k[k >= 0]
Datr = {}
for h, nm in ((0, "9時"), (12, "21時")):
    D = bars(d, "1440min", f"{h*60}min"); at = tr(D).rolling(14).mean().shift(1); Datr[h] = at
    for kk in (0.2, 0.35, 0.5, 0.7, 1.0, 1.4):
        out = []
        for ts, o, w in zip(D.index, D.o, at):
            i = d.index.get_indexer([ts])[0]
            if i < 0 or not w > 0: continue
            hit = np.flatnonzero(L[i:i + 1440] <= o - kk * w)
            if len(hit): out.append(i + hit[0] + 1)                                    # 触れた1分の次の始値で買う
        sig[f"{nm}の始値から ATR の{kk:g}倍下"] = np.array(out)
P = pd.read_csv(os.path.join(RES, "picks.csv"), encoding="utf-8-sig"); rows = []
at0 = Datr[0].reindex(d.index, method="ffill").to_numpy()
for y, p, s, e in zip(P["年"], P["引き金"], P["設定"], P["出口"]):
    nm, g = s.split("・値幅"); g = float(g[:-3]) / 100
    HM = int(re.search(r"最長(\d+)分", e)[1]); sl = re.search(r"損切り(\d+)倍", e); tp = re.search(r"利確(\d+)倍", e); rx = "RSI50" in e
    sl, tp = (float(sl[1]) if sl else 0), (float(tp[1]) if tp else 0)
    a, b = d.index.get_indexer([pd.Timestamp(y, 1, 1)])[0], d.index.get_indexer([pd.Timestamp(y + 1, 1, 1)])[0]; b = len(d) if b < 0 else b; free = 0
    for i in np.sort(sig[nm]):
        if i < a or i >= b or i < free or not U[i] >= g or i + 300 >= len(d): continue
        E, w, r = O[i], U[i], None
        for t in range(i, i + HM + 1):
            if t > i:
                x = O[t] / E - 1
                if t - i >= HM or (sl and x <= -sl * w) or (tp and x >= tp * w) or (rx and RR[t] >= 50): r, z = x, t; break
            if sl and L[t] / E - 1 <= -sl * w: r, z = -sl * w, t + 1; break
            if tp and H[t] / E - 1 > tp * w: r, z = tp * w, t + 1; break
        free = z; rows.append((s, d.index[i], r, z - i, E / at0[i], p, bool(OK[max(i - 240, 0):i + 1].all())))
Q = pd.DataFrame(rows, columns=["name", "t", "r", "H", "w", "p", "ok"])
T = pd.read_csv(os.path.join(RES, "trades.csv"), encoding="utf-8-sig", parse_dates=["入った時刻_UTC"]).rename(columns={"設定": "name", "入った時刻_UTC": "t", "持った分": "H", "量": "w"}); T["g"] = T["値動きパーセント"] / 100
J = T.merge(Q, on=["name", "t"], how="outer", suffixes=("", "2"), indicator=True); b = J[J._merge == "both"]
print(MODE, "道具", len(T), "別の計算", len(Q), "同じ設定・同じ分に入った", len(b), "道具だけ", int((J._merge == "left_only").sum()), "別の計算だけ", int((J._merge == "right_only").sum()))
sw = (b.r - b.g) / (0.25 / 360); print("値動きの差がスワップの日数と合う", int((np.abs(sw - sw.round()) < 2e-4).sum()), "/", len(b), "日数", sw.round().value_counts().to_dict(), "持った分が同じ", int((b.H == b.H2).sum()), "量の差の最大", f"{np.abs(b.w / b.w2 - 1).max():.4f}")
print(J[J._merge != "both"][["name", "t", "_merge", "ok"]].head(5).to_string())
Q["m"] = (Q.t.dt.year - 2019) * 12 + Q.t.dt.month - 1
hold = lambda q: q.r - 0.000535 - 0.25 / 360 * ((q.t + pd.to_timedelta(q.H, unit="min") - pd.Timedelta("22h")).dt.normalize() - (q.t - pd.Timedelta("22h")).dt.normalize()).dt.days
Q["net"] = hold(Q); x = np.bincount(Q.m, Q.net * Q.w / 6, 95); st = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5
print("安定度", round(st(x), 2), "前半", round(st(x[24:60]), 2), "後半", round(st(x[60:]), 2), "RSI だけ", round(st(np.bincount(Q.m[Q.p == "RSI"], (Q.net * Q.w)[Q.p == "RSI"], 95)), 2), "線だけ", round(st(np.bincount(Q.m[Q.p == "線"], (Q.net * Q.w)[Q.p == "線"], 95)), 2), "1回の平均", f"{100 * Q.net.mean():+.2f}%")
