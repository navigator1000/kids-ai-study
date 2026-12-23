#!/usr/bin/env python3
"""第15部の「今の設定」の取引を、部品を使わず、コインベースの1分足から別に数え直す（計画書 research/old_breakout.md の決まりだけから書いた）。

使い方：python3 -I -W ignore project/tools/ob_recount.py <古い1分足 cbold> <trades.csv>
"""
import glob
import os
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

RULE = {"9時": (0, 1.0, 3), "21時": (12, 0.8, 5)}                 # 回 → 始まり（UTC）、線の高さ k、平均の日数
COST = {"BTC": 0.000535, "ETH": 0.001714}
RATE = {"BTC": 0.25, "ETH": 0.35}                                 # 買いのスワップ（年、360日割り）
FIRST = {"BTC": "2015-08-03", "ETH": "2016-07-01"}
NIGHTS = [1, 1, 1, 1, 3, 0, 0]                                    # サーバーの0時を迎える日（月〜日）ごとの晩の数
NY, UTC = ZoneInfo("America/New_York"), timezone.utc


def minute(day, h=0):
    return int((datetime.fromisoformat(day).replace(tzinfo=UTC) - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds() // 60) + 60 * h


def rolls(t0):
    """t0 から24時間の間に来るニューヨークの17時（分）と、その晩の数"""
    out, d = [], datetime.fromtimestamp(60 * t0, UTC).date() - timedelta(days=1)
    for i in range(3):
        x = datetime(d.year, d.month, d.day, 17, tzinfo=NY) + timedelta(days=i)
        x = datetime(x.year, x.month, x.day, 17, tzinfo=NY)
        m = int(x.timestamp() // 60)
        if t0 < m <= t0 + 1440:
            out.append((m, NIGHTS[x.weekday()]))
    return out


def main():
    import csv
    old = {(r["回"], r["銘柄"], r["日"]): r for r in csv.DictReader(open(sys.argv[2], encoding="utf-8"))}
    got, slip = {}, []
    for a in ("BTC", "ETH"):
        q = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(sys.argv[1], f"{a}_20*.npy")))])
        t, lo, hi, op, cl = q[:, 0].astype(np.int64), q[:, 1].copy(), q[:, 2].copy(), q[:, 3], q[:, 4]
        for i in range(1, len(t)):                                # 飛んだ値段（前と後から2割以上はずれた高値・安値）を直す
            if lo[i] < 0.8 * min(cl[i - 1], cl[i]):
                lo[i] = min(op[i], cl[i])
            if hi[i] > 1.25 * max(cl[i - 1], cl[i]):
                hi[i] = max(op[i], cl[i])
        for nm, (h, k, n) in RULE.items():
            d0 = minute(str(datetime.fromtimestamp(60 * int(t[0]), UTC).date()), h) - (1440 if h else 0)
            days = []
            while d0 + 1440 <= minute("2017-08-02", h):
                i, j = np.searchsorted(t, d0), np.searchsorted(t, d0 + 1440)
                if j > i:
                    days.append((d0, i, j, op[i], hi[i:j].max(), lo[i:j].min(), cl[j - 1]))
                d0 += 1440
            for z in range(14, len(days)):
                d, i, j, o, _, _, c = days[z]
                day = str(datetime.fromtimestamp(60 * (d - 60 * h), UTC).date())
                if day < max(FIRST[a], "2015-08-01") or day >= "2017-08-01":
                    continue
                tr = [max(x[4], days[y - 1][6] if y else x[4]) - min(x[5], days[y - 1][6] if y else x[5]) for y, x in ((y, days[y]) for y in range(z - 14, z))]
                atr, rng, avg = sum(tr) / 14, days[z - 1][4] - days[z - 1][5], sum(days[z - 1 - y][6] for y in range(n)) / n
                if not (o > avg and rng > 0 and atr > 0):
                    continue
                e = o + k * rng
                m = np.flatnonzero(hi[i:j] >= e)
                if not len(m):
                    continue
                at = int(t[i + m[0]])
                sw = sum(w for r, w in rolls(d) if at < r) * RATE[a] / 360 * e
                got[nm, a, day] = (c - e - COST[a] * e - sw) / atr
                slip.append((max(op[i + m[0]], e) / e - 1, e / atr))
    A, B = set(old), set(got)
    print("道具", len(A), "回　数え直し", len(B), "回　両方にある", len(A & B), "　道具だけ", sorted(A - B)[:5], "　数え直しだけ", sorted(B - A)[:5])
    v = np.array([got[x] - float(old[x]["R"]) for x in sorted(A & B)])
    r = np.array([got[x] for x in sorted(B)])
    print(f"R のちがい：いちばん大きい {np.abs(v).max():.4f}、0.001より大きい {int((np.abs(v) > 1e-3).sum())} 回、合計の差 {v.sum():+.3f}R（合計 {r.sum():+.2f}R）")
    s = np.array(slip)
    print(f"線をまたいだ1分の始値で約定した時の不利：平均 {100 * s[:, 0].mean():.3f}%、1回 {float((s[:, 0] * s[:, 1]).mean()):.4f}R（1回の平均 {r.mean():+.4f}R）")


if __name__ == "__main__":
    main()
