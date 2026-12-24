#!/usr/bin/env python3
"""決まりを固めた後の成績：2026年12月に、株価指数の形（FOMC の前・急落買い）を回していたら（2026-12-24、research/all_together.md の後から足した表）。

使い方：python3 -I -W ignore project/tools/dec_lab.py <Yahoo の先物の5分足 ESF_5m.json・NQF_5m.json の場所>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "all_together")
MK = {"S&P500": ("ESF", 118901, 0.0016), "ナスダック100": ("NQF", 438281, 0.0025)}      # 0.1ロットの円（2026年11月末）と荒れの線
COST, SWAP = 0.0002, 0.079 / 365


def main():
    rows = []
    for nm, (f, px, gate) in MK.items():
        j = json.load(open(os.path.join(sys.argv[1], f + "_5m.json")))
        z = j["indicators"]["quote"][0]
        K = pd.DataFrame(dict(t=np.array(j["timestamp"]) // 60, o=z["open"], h=z["high"], l=z["low"], c=z["close"])).dropna()
        K = K[K.t % 5 == 0].reset_index(drop=True)
        o = dict(zip(K.t.tolist(), K.o.tolist()))
        at = lambda s: int(pd.Timestamp(s, tz="America/New_York").timestamp()) // 60      # noqa: E731
        g = o[at("2026-12-09 13:00")] / o[at("2026-12-08 14:00")] - 1 - COST - SWAP
        rows.append(dict(形="FOMC の前の買い", 物=nm, 入った時="2026-12-09 04:00", 費用の後パーセント=round(100 * g, 3), 円=round(g * px)))
        p, x = K.c.shift(), K.c.diff()
        u = ((np.fmax(K.h, p) - np.fmin(K.l, p)).rolling(48).mean() / K.c).to_numpy()
        up, dn = (v.ewm(alpha=1 / 14, adjust=False).mean() for v in (x.clip(lower=0), -x.clip(upper=0)))
        r = (100 * up / (up + dn)).to_numpy()
        free = 0
        for k in np.flatnonzero((r < 25) & (np.r_[99.0, r[:-1]] >= 25) & (u >= gate) & (np.arange(len(K)) > 120)):
            i = m = k + 1
            if i < free or i + 12 >= len(K):
                continue
            while K.h[m] / K.o[i] - 1 <= 3 * u[k] and r[m] < 50 and m - i < 47 and K.t[m + 1] - K.t[m] <= 15:
                m += 1
            g = (3 * u[k] if K.h[m] / K.o[i] - 1 > 3 * u[k] else K.c[m] / K.o[i] - 1) - COST
            free = m + 1
            t = pd.Timestamp(int(K.t[i]) * 60, unit="s") + pd.Timedelta(hours=9)
            if t >= pd.Timestamp("2026-12-01"):
                rows.append(dict(形="急落買い", 物=nm, 入った時=str(t)[:16], 費用の後パーセント=round(100 * g, 3), 円=round(g * px)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "december.csv"), index=False)
    print(D.to_string(index=False))


if __name__ == "__main__":
    main()
