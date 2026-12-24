#!/usr/bin/env python3
"""第25部（仲値の後に売る形）を、af_lab.py と gt_lab.py の部品を使わずに数え直す。計画書 research/after_fix.md の決まりだけから書いた。

使い方：python3 -I -W ignore project/tools/af_recount.py <1分足の置き場> [<費用 pips>]
"""
import calendar
import lzma
import os
import statistics as st
import struct
import sys
from datetime import date, timedelta

import holidays

HOL = holidays.country_holidays("JP", years=range(2016, 2028))


def open_day(d):
    return d.weekday() < 5 and d not in HOL and not (d.month == 12 and d.day == 31) and not (d.month == 1 and d.day <= 3)


def days():
    out = []
    for y in range(2017, 2027):
        for m in range(1, 13):
            last = calendar.monthrange(y, m)[1]
            for k in range(5, 31, 5):
                if k <= last:
                    d = date(y, m, k)
                    while not open_day(d):
                        d -= timedelta(days=1)
                    out.append(d)
    return sorted({d for d in out if date(2017, 1, 1) <= d <= date(2026, 11, 30)})


def price(rows, minute):
    """その分の最初の値段。取引がなければ、直前にあった分の最後の値段"""
    best = None
    for t, o, c in rows:
        if t == 60 * minute:
            return o / 1000
        if t < 60 * minute:
            best = c / 1000
    return best


def main():
    cost = float(sys.argv[2]) if len(sys.argv) > 2 else 1.6
    T, seen = [], []
    for d in days():
        raw = lzma.decompress(open(os.path.join(sys.argv[1], f"USDJPY_{d.isoformat()}.bi5"), "rb").read())
        rows = [(t, o, c) for t, o, c, lo, hi, v in struct.iter_unpack(">5If", raw) if v > 0]
        a, b = price(rows, 55), price(rows, 80)
        (T if d < date(2026, 3, 30) else seen).append((d, a, 100 * (a - b)))

    def months(c, y0, m0, y1, m1):
        x = {}
        y, m = y0, m0
        while (y, m) <= (y1, m1):
            x[y, m] = 0.0
            y, m = (y, m + 1) if m < 12 else (y + 1, 1)
        for d, a, p in T:
            if (d.year, d.month) in x:
                x[d.year, d.month] += (p - c) / a
        v = list(x.values())
        return st.mean(v) / st.stdev(v) * 12 ** 0.5
    g = [p for _, _, p in T]
    print(f"見ていない日 {len(T)}回：費用の前 {st.mean(g):+.2f}pips（t {st.mean(g) / st.stdev(g) * len(g) ** .5:.2f}）、費用の後 {st.mean(g) - cost:+.2f}pips、勝率 {100 * sum(p > cost for p in g) / len(g):.1f}%、いちばん悪い回 {min(g) - cost:.1f}pips")
    print(f"安定度 2019年から {months(cost, 2019, 1, 2026, 3):.2f}、2021〜23年 {months(cost, 2021, 1, 2023, 12):.2f}、2024〜26年3月 {months(cost, 2024, 1, 2026, 3):.2f}、費用2倍 {months(2 * cost, 2019, 1, 2026, 3):.2f}")
    print(f"思いついた時に見た日 {len(seen)}回：費用の後 {st.mean(p for _, _, p in seen) - cost:+.2f}pips")


if __name__ == "__main__":
    main()
