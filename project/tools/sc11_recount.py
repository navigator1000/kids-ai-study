#!/usr/bin/env python3
"""第11部・第13部（株価指数の5分足の急落買い）の取引の数え直し。計画書の決まりだけから、道具の部品を使わずに別に書いた。

使い方：python3 -I project/tools/sc11_recount.py <指数> <1分足を取る日の一覧> <trades.csv> [銘柄 荒れの線 往復の費用]
後ろの3つを省くとナスダック100（USATECHIDXUSD 0.0025 0.0002）。S&P500 は USA500IDXUSD 0.0016 0.0002、日経225は JPNIDXJPY 0.0030 0.0004
"""
import csv
import datetime as dt
import glob
import lzma
import os
import struct
import sys

IDX, LIST, TR = sys.argv[1:4]
SYM, LINE, FEE = (sys.argv[4], float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else ("USATECHIDXUSD", 0.0025, 0.0002)


def read(f):
    b = lzma.decompress(open(f, "rb").read())
    for k in range(0, len(b), 24):
        t, o, c, low, h, v = struct.unpack(">IIIIIf", b[k:k + 24])
        if v > 0:
            yield t, o / 1000, h / 1000, low / 1000, c / 1000


# 日足の ATR（14日、前の日まで）。時間足から、UTC の日で。日曜は金曜に入れる
day = {}
for f in sorted(glob.glob(f"{IDX}/h/{SYM}_*.bi5")):
    y, m = map(int, f[-11:-4].split("-"))
    for t, o, h, low, c in read(f):
        d = (dt.datetime(y, m, 1) + dt.timedelta(seconds=t)).date()
        d = d - dt.timedelta(days=2) if d.weekday() == 6 else d
        q = day.setdefault(d, [h, low, c, 0])
        q[0], q[1], q[2], q[3] = max(q[0], h), min(q[1], low), c, q[3] + 1
ds = [d for d in sorted(day) if day[d][3] >= 6]
tr = [None] + [max(day[b][0], day[a][2]) - min(day[b][1], day[a][2]) for a, b in zip(ds, ds[1:])]
atr = {ds[i]: sum(tr[i - 14:i]) / 14 for i in range(15, len(ds))}

days = sorted(dt.date.fromisoformat(os.path.basename(q.split("\t")[1])[-15:-5]) for q in open(LIST) if q.strip())
open_days = {}                                          # 値段のある日だけをつなげる（土曜など値段のない日は飛ばす）
allh = sorted({(dt.datetime(*map(int, f[-11:-4].split("-")), 1) + dt.timedelta(seconds=t)).date() for f in glob.glob(f"{IDX}/h/{SYM}_*.bi5") for t, *_ in read(f)})
pos = {d: i for i, d in enumerate(allh)}
runs = []
for d in days:
    if d not in pos:
        continue
    if runs and pos[d] == pos[runs[-1][-1]] + 1:
        runs[-1].append(d)
    else:
        runs.append([d])

E0 = dt.date(1970, 1, 1)
out = []
for run in runs:
    T, O, H, L, C, K = [], [], [], [], [], []
    for d in run:
        for t, o, h, low, c in read(f"{IDX}/m/{SYM}_{d}.bi5"):
            m = (d - E0).days * 1440 + t // 60
            if T and 1 < m - T[-1] <= 15:                # 短い抜けは前の終値で埋める
                p = C[-1]
                for z in range(T[-1] + 1, m):
                    T.append(z), O.append(p), H.append(p), L.append(p), C.append(p), K.append(False)
            T.append(m), O.append(o), H.append(h), L.append(low), C.append(c), K.append(True)
    n = len(T)
    # 5分間の値幅と、その240分の平均 ÷ 値段
    u, s, buf = [0.0] * n, 0.0, []
    for i in range(n):
        x = max(max(H[i - 4:i + 1]), C[i - 5]) - min(min(L[i - 4:i + 1]), C[i - 5]) if i >= 5 else None
        buf.append(x)
        if x is not None:
            s += x
        if i >= 245:
            s -= buf[i - 240]
            u[i] = s / 240 / C[i]
    # 時計の5分ごとの終値の RSI(14)
    up, dn, nb = 0.0, 0.0, 0
    r, prev, sig = [None] * n, None, []                  # r[i]：分 i の始まりまでに確定した RSI
    last, below = None, False
    for i in range(n):
        r[i] = last
        if i + 1 == n or T[i + 1] // 5 != T[i] // 5:
            if prev is not None:
                x = C[i] - prev
                nb += 1
                if nb <= 14:                             # 最初の14本はただの平均、そのあとはワイルダー式
                    up, dn = up + max(x, 0) / 14, dn + max(-x, 0) / 14
                else:
                    up, dn = up + (max(x, 0) - up) / 14, dn + (max(-x, 0) - dn) / 14
                last = 100 * up / (up + dn) if up + dn > 0 and nb >= 14 else 50.0
                if last < 25 and not below:
                    sig.append(i)
                below = last < 25
            prev = C[i]
    free = 0
    for k in sig:
        i = k + 1
        d = E0 + dt.timedelta(days=T[i] // 1440) if i < n else None
        d = d - dt.timedelta(days=2) if d and d.weekday() == 6 else d
        if d not in atr:                                 # 祝日などで日足がない日は入らない
            continue
        if i < 500 or i < free or i + 61 >= n or u[k] < LINE or not (K[i] and K[k]) or T[i + 60] - T[k] != 61:
            continue
        e, t = O[i], i
        while True:
            a = O[t] / e - 1
            if t > i and (T[t] - T[i] >= 240 or a >= 3 * u[k] or (T[t] % 5 == 0 and r[t] >= 50)):
                g, x = a, T[t]
                break
            if H[t] / e - 1 > 3 * u[k]:
                g, x, t = 3 * u[k], T[t] + 1, t + 1
                break
            if t + 1 >= n or T[t + 1] - T[t] > 1:
                g, x, t = C[t] / e - 1, T[t] + 1, t + 1
                break
            t += 1
        free = t
        out.append((dt.datetime(1970, 1, 1) + dt.timedelta(minutes=T[i]), 100 * g, 100 * u[k], e / atr[d], x - T[i]))
A = [(dt.datetime.fromisoformat(q["入った時_UTC"]), float(q["値動きパーセント"]), float(q["値幅パーセント"]), float(q["量"]), int(float(q["持った分"]))) for q in csv.DictReader(open(TR))]
B = {q[0]: q for q in out}
both = [(a, B[a[0]]) for a in A if a[0] in B]
print("道具", len(A), "回　数え直し", len(out), "回　両方", len(both), "回　値動き・値幅・量・持った分が同じ", sum(abs(a[1] - b[1]) < 2e-4 and abs(a[2] - b[2]) < 2e-4 and abs(a[3] - b[3]) < 2e-3 and a[4] == b[4] for a, b in both), "回")
R = [(b[1] / 100 - FEE) * b[3] for b in out]
print("数え直しの1回の平均", round(sum(b[1] for b in out) / len(out) - 100 * FEE, 3), "%　", round(sum(R) / len(R), 4), "R")
