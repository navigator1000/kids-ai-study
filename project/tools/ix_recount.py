#!/usr/bin/env python3
"""株価指数の押し目買い B の数え直し（第12部）。ix_lab.py とは別に書いた、部品を使わない版。

使い方：python3 -I project/tools/ix_recount.py <日足> <指数> [スワップ]   （置き場所は ix_lab.py と同じ）
"""
import datetime as dt
import glob
import json
import lzma
import math
import struct
import sys
from zoneinfo import ZoneInfo

YD, IDX = sys.argv[1], sys.argv[2]
SWAP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.065      # 買いのスワップ（年）。Vantage の画面の値は 0.079
NY, U = ZoneInfo("America/New_York"), dt.timezone.utc
PAIR = (("GSPC", "USA500IDXUSD"), ("NDX", "USATECHIDXUSD"))


def daily(s):
    j = json.load(open(f"{YD}/{s}.json"))["chart"]["result"][0]
    q, o = j["indicators"]["quote"][0], {}
    for t, h, low, c in zip(j["timestamp"], q["high"], q["low"], q["close"]):
        if c:
            o[dt.datetime.fromtimestamp(t, NY).date()] = (h, low, c)
    return sorted((d, *v) for d, v in o.items() if d <= dt.date(2026, 11, 30))


def hourly(sym):
    o = {}
    for f in sorted(glob.glob(f"{IDX}/h/{sym}_*.bi5")):
        y, m = map(int, f[-11:-4].split("-"))
        b, t0 = lzma.decompress(open(f, "rb").read()), dt.datetime(y, m, 1, tzinfo=U)
        for k in range(0, len(b), 24):
            t, op, _, _, _, v = struct.unpack(">IIIIIf", b[k:k + 24])
            if v > 0:
                o[t0 + dt.timedelta(seconds=t)] = op / 1000
    return o


def morning(P, d, hr):
    """印の日のあと、最初の平日の hr 時（UTC）"""
    t = dt.datetime(d.year, d.month, d.day, hr, tzinfo=U) + dt.timedelta(days=1)
    for _ in range(12):
        if t.weekday() < 5 and t in P:
            return t
        t += dt.timedelta(days=1)


def run(hr, lo=10):
    M, n = [0.0] * 95, 0
    for s, sym in PAIR:
        P, up, dn, pc, cs, tr, hold, T = HH[sym], 0.0, 0.0, None, [], [], None, []
        for d, h, low, c in DD[s]:
            if pc is not None:
                x = c - pc
                up, dn = (up + max(x, 0)) / 2, (dn + max(-x, 0)) / 2
                tr.append(max(h, pc) - min(low, pc))
            cs.append(c)
            pc = c
            if len(cs) < 210:
                continue
            r = 100 * up / (up + dn) if up + dn else 50
            if hold and c > sum(cs[-5:]) / 5:
                T.append((hold[0], morning(P, d, hr), hold[1]))
                hold = None
            if not hold and r < lo and d >= dt.date(2018, 12, 31):
                a = morning(P, d, hr)
                hold = (a, c / (sum(tr[-14:]) / 14)) if a else None
        for a, b, w in T:
            if not b or b <= a:
                continue
            e = last = P[a]
            t, fee = a, 0.0002
            while t < b:
                q = t + dt.timedelta(days=1)
                while q not in P or q.weekday() > 4:
                    q += dt.timedelta(days=1)
                k = (q.year - 2019) * 12 + q.month - 1
                if k < 95:
                    M[k] += w * ((P[q] - last) / e - SWAP * (q - t).days / 365 - fee) / 2
                last, t, fee = P[q], q, 0.0
            n += 1

    def st(v):
        m = sum(v) / len(v)
        return round(m / math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) * math.sqrt(12), 3)
    return n, st(M), st(M[24:60]), st(M[60:]), round(6 * sum(M) / 95, 3)


DD, HH = {s: daily(s) for s, _ in PAIR}, {y: hourly(y) for _, y in PAIR}
print("数え直し（B・朝9時）[回数, 2019年から, 21〜23年, 24〜26年, 1年%]", run(0))
print("わざと買う線を12にすると", run(0, 12))
print("入る時刻（日本時間）ごとの安定度", {f"{(h + 9) % 24}時": run(h)[1] for h in (0, 1, 2, 3, 6, 9, 12, 14)})
