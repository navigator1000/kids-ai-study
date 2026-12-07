#!/usr/bin/env python3
"""FOMC（米国の金利を決める会合）の声明の日の一覧と、ETHの候補（朝＋昼＋夜）を休む「8時20分の区切り」を出す部品。

決まり（YC02。2026-12-07に本人が採用）：声明の日（米国の日付）の日本時間8時20分から翌朝8時20分までの24時間は、
朝・昼・夜の注文を出さない。声明は米国東部時間14時（日本時間で翌日の3時、米国の冬時間は4時）なので、この24時間の中に入る。
前の日から持っている建玉は、いつもどおり声明の日の8時20分に決済する。今のLINE通知（R02）には使わない。

日付はFRBの会合の予定から作った（https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm）。
2027年は2026-11-12の発表で変わった（https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm）：
10月26〜27日は方針の話し合いだけで金利の決定がないので入れない。12月7〜8日の会合は11月16〜17日に移った。
予定は1つ前の会合で確定するので、変わったらここを直す。予定外の会合（緊急の利下げなど）は入らない。
2021〜2026年11月は y3_lab.FOMC と同じ（challenge_notify.py の replay で、検証の取引と一致することを確かめている）。
challenge_notify.py から読むので、重い検証の部品は読み込まない。

使い方: python3 project/tools/fomc_dates.py [年]   休む区切りを日本時間で並べる
"""
import sys

import pandas as pd

FOMC = """2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09
2027-01-27 2027-03-17 2027-04-28 2027-06-09 2027-07-28 2027-09-15 2027-11-17
2028-01-26""".split()

CUT = pd.Timedelta(hours=23, minutes=20)          # 日本時間8時20分＝UTC23時20分
JST = pd.Timedelta(hours=9)
WD = "月火水木金土日"


def cycle_start(t):
    """時刻 t（UTC）を含む、8時20分の区切りの始まり（UTC23時20分）。"""
    t = pd.Timestamp(t)
    return (t - CUT).floor("D") + CUT


def statement(day):
    """声明の時刻（UTC）：米国東部時間14時。"""
    t = pd.Timestamp(f"{pd.Timestamp(day):%Y-%m-%d} 14:00").tz_localize("America/New_York")
    return t.tz_convert("UTC").tz_localize(None)


REST = {cycle_start(statement(d)): statement(d) for d in FOMC}     # 休む区切りの始まり → 声明の時刻（UTC）
LAST = pd.Timestamp(FOMC[-1])


def rest(t):
    """時刻 t（UTC）を含む8時20分の区切りが、FOMCで休む区切りなら声明の時刻（UTC）。違えば None。"""
    return REST.get(cycle_start(t))


def jst_text(t):
    """UTCの時刻を「12/10(木) 4:00」の形（日本時間）に。"""
    j = pd.Timestamp(t) + JST
    return f"{j.month}/{j.day}({WD[j.dayofweek]}) {j.hour}:{j.minute:02d}"


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else None
    for d in FOMC:
        st = statement(d)
        s = cycle_start(st)
        if year and not d.startswith(year):
            continue
        print(f"{d}（米国）：休むのは日本時間 {jst_text(s)}〜{jst_text(s + pd.Timedelta(days=1))}・声明は日本時間 {jst_text(st)}")


if __name__ == "__main__":
    main()
