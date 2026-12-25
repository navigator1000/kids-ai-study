#!/usr/bin/env python3
"""週に1枚の注文表（第234部、2026-12-26）。週の最後の営業日の引けの後〜月曜の朝7時に1回だけ動かすと、次の週の注文が全部のった紙が1枚できる。計画書 research/week_sheet.md。

使い方
  1. 株の値段     python3 -I -W ignore project/tools/form_d_list.py  get  <値段の置き場>
  2. 暗号資産     python3 -I -W ignore project/tools/form_sheet.py   coin <coin.npz>
  3. 紙を作る     python3 -I -W ignore project/tools/form_sheet.py   week <値段の置き場> <夜の式> <昼の式> <coin.npz> <次の営業日 2026-12-28> <N5・N・D> <書き出す md> [<倍率。4分の1なら 0.25>]
  確かめ用        python3 -I -W ignore project/tools/form_sheet.py   year <値段の置き場> <夜の式> <昼の式> <年> <N5・N・D> <書き出す csv>
"""
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
FORM = {"N5": ((5, 253_125), (5, 210_938), 70_312), "N": ((10, 295_312), (10, 210_938), 56_250), "D": ((10, 295_312), None, 126_562)}   # 夜の株、昼の株、残りの3つの1つぶん
STOP = {"N5": 6.9, "N": 7.2, "D": 6.5}                                   # 月末の落ち込みで、全体をやめる線（万円）
DAYS, FX = {5: 2, 10: 3}, (30_000, 10_000)                               # 点数を平均する営業日、ドル円とユーロドルの通貨の数
LINES = (5, 10, 20, 30, 60, 90, 150, 250, 360)
JP, DAY1 = holidays.Japan(years=range(2009, 2031)), dt.timedelta(days=1)
WEEK = "月火水木金土日"


# ---------------------------------------------------------------- 暦
def opened(d):
    return d.weekday() < 5 and d not in JP and (d.month, d.day) not in ((12, 31), (1, 1), (1, 2), (1, 3))


def before(d, n=0):
    """d か、その前のいちばん近い営業日から、さらに n 営業日前"""
    while not opened(d):
        d -= DAY1
    for _ in range(n):
        d -= DAY1
        while not opened(d):
            d -= DAY1
    return d


def gotobi(y, m):
    return sorted({before(dt.date(y, m, k)) for k in (5, 10, 15, 20, 25, 30) if (m, k) != (2, 30)})


def record(y, m):
    """月末が権利確定日の会社の、権利付き最終日（引けまでに買えば配当がもらえる日）"""
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return before(dt.date(y + m // 12, m % 12 + 1, 1) - DAY1, 2)


def euro(d):
    """ユーロドルを売る時刻と買い戻す時刻（日本時間）。ロンドンの11時と13時"""
    return tuple(dt.datetime(d.year, d.month, d.day, h, tzinfo=ZoneInfo("Europe/London")).astimezone(ZoneInfo("Asia/Tokyo")).strftime("%H:%M") for h in (11, 13))


# ---------------------------------------------------------------- 暗号資産
def coin():
    out = {}
    for c in ("BTC", "ETH"):
        r = subprocess.run(["curl", "-s", "-m", "30", "-A", "Mozilla/5.0", f"https://data-api.binance.vision/api/v3/klines?symbol={c}USDT&interval=1d&limit=1000"], capture_output=True).stdout
        k = [q for q in json.loads(r) if q[6] < time.time() * 1000]      # 終わった日だけ。日本時間の朝9時に区切られる
        out[c], out[c + "_t"] = np.array([float(q[4]) for q in k]), np.array([q[6] // 1000 + 1 for q in k])
    np.savez(ARG[0], **out)
    print({c: (len(out[c]), out[c][-1]) for c in ("BTC", "ETH")}, "最後の値段の時刻", dt.datetime.fromtimestamp(int(out["BTC_t"][-1]), ZoneInfo("Asia/Tokyo")))


def want(x):
    """日ごとの、枠の何割を持つか（9本の線の平均 × 値動きの大きさでそろえた量）。第110部の決まり"""
    line, out = {n: None for n in LINES}, np.zeros(len(x))
    logs = np.r_[np.nan, np.diff(np.log(x))]
    for i, c in enumerate(x):
        for n in LINES:
            if i + 1 < n:
                continue
            w = x[i + 1 - n:i + 1]
            top, mid = w.max(), (w.max() + w.min()) / 2
            if line[n] is not None:
                line[n] = max(line[n], mid)
                if c < line[n]:
                    line[n] = None
            if line[n] is None and c >= top and c > mid:
                line[n] = mid
        if i >= 90:
            out[i] = sum(v is not None for v in line.values()) / 9 * min(1., .25 / (logs[i - 89:i + 1].std(ddof=1) * math.sqrt(365)))
    return out


# ---------------------------------------------------------------- 株
def load():
    global E, J, C, D
    a = list(ARG)
    sys.argv = ["x", a[0], a[1], a[2], "none"]
    import form_e_list as E                                              # noqa: E402
    sys.argv = ["x", a[0], a[2], "none"]
    import form_j_list as J                                              # noqa: E402
    C, D = E.C, J.L


def shares(put, price):
    return int(min(put // price, 99)) if price > 0 else 0


def nights(last, form, k=1.):
    n, put = FORM[form][0]
    use = [int(b) for b in C.business if b <= last][-DAYS[n]:]
    P, s = E.circle(last + 1), E.scores(use, ZN)
    v = s[:, P]
    c = np.isfinite(v).sum(0)
    v = np.where(c > 0, np.nansum(v, 0) / np.maximum(c, 1), np.nan)
    o = P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:2 * n]]
    return [("夜の株" if r < n else "控え", C.code[j], shares(k * put / n, C.yen[last, j]), C.yen[last, j]) for r, j in enumerate(o)]


def noons(last, form, k=1.):
    if not FORM[form][1]:
        return []
    n, put = FORM[form][1]
    j, kind = D.circle(last)
    X, q = D.numbers(last, j)[0].astype(np.float32), np.flatnonzero(kind == 0)
    o = q[np.argsort(-(E.pos((X @ ZD["w"])[q]) + E.pos(E.trees(ZD, X)[q])), kind="stable")[:n]]
    return [("昼の株", C.code[c], shares(k * put / n, C.yen[last, c]), C.yen[last, c]) for c in j[o]]


def payers(last, day, box):
    """権利付き最終日 day に買う高配当株3つ（権利の月は3か月先）。last の引けまでの値段で選ぶ"""
    old = C.where.get(int(np.datetime64(record(day.year - 1, day.month + 3)).astype(int)))
    if old is None:
        return []
    size = np.where(np.isfinite(C.turn[last - 59:last + 1]).sum(0) >= 50, C.money[last - 59:last + 1].sum(0), 0)
    top, out, ex = np.argsort(-size, kind="stable")[:2000], [], int(C.day[old + 1])
    for j in top:
        d = C.stock[C.code[j]][3]
        pay = d[d[:, 0].astype(int) == ex, 1].sum() if len(d) else 0.
        if size[j] > 0 and 0 < pay <= .1 * np.nan_to_num(D.CL[old, j]) and np.isfinite(D.CL[last, j]) and C.yen[last, j] <= box / 9 and np.isfinite(D.CL[old - 20:old + 1, j]).sum() >= 10:
            out.append((pay / D.CL[last, j], C.code[j], shares(box / 9, C.yen[last, j]), C.yen[last, j]))
    return [("高配当株", c, q, y) for _, c, q, y in sorted(out, key=lambda r: -r[0])[:3]]


def name(c):
    return C.stock[c][0][:26]


def days(first):
    """first から、その週の最後の営業日まで（株を売り買いする日）"""
    return [d for d in (first + i * DAY1 for i in range(7 - first.weekday())) if opened(d)]


def money_days(last, first):
    """為替を売り買いする日：値段の最後の日の次の日から、first の週の金曜日まで。株の休みの日も平日なら入れ、12月25日と1月1日だけ外す"""
    return [d for d in (last + i * DAY1 for i in range(1, (first - last).days + 5 - first.weekday())) if d.weekday() < 5 and (d.month, d.day) not in ((12, 25), (1, 1))]


def week():
    global ZN, ZD
    load()
    ZN, ZD = np.load(ARG[1]), np.load(ARG[2])
    first, form, out, k = dt.date.fromisoformat(ARG[4]), ARG[5], ARG[6], float(ARG[7]) if len(ARG) > 7 else 1.
    last, u, box = int(C.business[-1]), days(first), k * FORM[form][2]
    E.fresh(C, first)
    J.last_same(last, ARG[4])
    z = np.load(ARG[3])
    A, B, L = nights(last, form, k), noons(last, form, k), []
    usd, eur = (int(k * v // 1000 * 1000) for v in FX)
    rest = [d for d in u if d == record(d.year, d.month)]
    add = L.append
    add(f"# 今週の注文表　{u[0]}（{WEEK[u[0].weekday()]}）〜{u[-1]}（{WEEK[u[-1].weekday()]}）")
    add(f"形 {form} 週末版、元手{97.5 * k:.1f}万円。株の値段は{C.date[last]}の終値まで。")
    add("\n## 夜の株（毎日：引けの値段で買い、翌朝の寄りの値段で売る）\n\n| 番号 | 会社 | 株数 | 目安の値段 | 配当の月 |\n|---|---|---|---|---|")
    for t, c, q, y in A:
        if t == "夜の株":
            add(f"| {c} | {name(c)} | {q or '休み'} | {y:,.0f}円 | {E.months(c, C.date[last]) or 'なし'} |")
    add("\n控え（買えない銘柄が出た時だけ、上から）：" + "、".join(f"{c}×{q}" for t, c, q, y in A if t == "控え"))
    if form != "N5" and rest:
        add(f"\n{rest[0]} の引けだけは、「配当の月」に{rest[0].month}月がある銘柄を買わない。")
    if B:
        add("\n## 昼の株（毎日：12時30分の値段で買い、その日の引けの値段で売る）\n\n| 番号 | 会社 | 株数 | 目安の値段 |\n|---|---|---|---|")
        for _, c, q, y in B:
            add(f"| {c} | {name(c)} | {q or '休み'} | {y:,.0f}円 |")
    add(f"\n## 為替\n\n| 日 | ドル円 {usd:,}通貨 | ユーロドル {eur:,}通貨 |\n|---|---|---|")
    for d in money_days(C.date[last].astype(object), first):
        g, (a, b) = d in gotobi(d.year, d.month), euro(d)
        add(f"| {d.month}/{d.day}（{WEEK[d.weekday()]}） | {'**9:54 売り → 10:20 買い戻し**' if g else '—'} | {a} 売り → {b} 買い戻し |")
    add("\nドル円は、売ったらすぐ30銭上に損切りの注文を置く。")
    if rest:
        d = rest[0]
        add(f"\n## 月に1回の株（{d.month}/{d.day} の引け）\n\n| 買う（{(d.month + 2) % 12 + 1}月の配当） | 会社 | 株数 | 目安の値段 |\n|---|---|---|---|")
        G = payers(last, d, box)
        for _, c, q, y in G:
            add(f"| {c} | {name(c)} | {q} | {y:,.0f}円 |")
        add("\n3か月前に買った3銘柄は、同じ引けで売る（はじめの3か月は買うだけ）。" + "".join(f"{c} は昼の株にもあるので、この日は引けで{b - q}株だけ売り、{q}株を残せば同じこと。" for _, c, q, _ in G for _, e, b, _ in B if c == e and b > q))
    add(f"\n## 金と暗号資産（週末に1回だけ）\n\n- 金：{box:,.0f}円ぶんを持ったまま。")
    for c in ("BTC", "ETH"):
        w = want(z[c])[-1]
        add(f"- {c}：**{w * box / 2:,.0f}円ぶん**にする（枠{box / 2:,.0f}円の{100 * w:.0f}%）。いま持っている額との差が{box / 20:,.0f}円より小さければ、そのまま。" + ("0円なら全部売る。" if w == 0 else ""))
    add(f"\n## やめる目印\n\n月末の合計が、いちばん良かった月末より{STOP[form] * k:.1f}万円下がったら、全部止める。")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), f"\n\n（{len(''.join(L)):,}字、{sum(x.count(chr(10)) + 1 for x in L)}行、{time.time() - T0:.0f}秒）")


def year():
    """その年の、どの週も「前の週の最後の営業日の引け」までの値段だけで紙を作り、1つの表に書く"""
    global ZN, ZD
    load()
    ZN, ZD = np.load(ARG[1]), np.load(ARG[2])
    Y, form, rows, box = int(ARG[3]), ARG[4], [], FORM[ARG[4]][2]
    bz = [int(b) for b in C.business]
    at = {b: C.date[b].astype(object) for b in bz}
    for a, b in zip(bz[:-1], bz[1:]):
        if not dt.date(Y - 1, 9, 20) < at[b] <= dt.date(Y, 12, 31) or at[a].isocalendar()[:2] == at[b].isocalendar()[:2]:
            continue                                                     # b＝週のはじめの営業日、a＝その前の営業日。前の年の秋は、高配当株の表だけを作る
        u = days(at[b])
        for d in money_days(at[a], at[b]) if at[b].year == Y else []:
            rows += [(a, d, "ドル円", "", FX[0], 0.)] if d in gotobi(d.year, d.month) else []
            rows.append((a, d, "ユーロドル", "", FX[1], 0.))
        for d in u:
            rows += [(a, d, *r) for r in payers(a, d, box)] if d == record(d.year, d.month) else []
        rows += [(a, u[0], *r) for r in nights(a, form) + noons(a, form)] if at[b].year == Y else []
    T = pd.DataFrame(rows, columns=["値段の最後の日", "日", "種類", "銘柄", "量", "目安の値段"])
    T["値段の最後の日"] = [str(C.date[i]) for i in T.値段の最後の日]
    T.to_csv(ARG[5], index=False)
    print(len(T), "行", T[T.種類 == "夜の株"].日.nunique(), "週", f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(coin=coin, week=week, year=year)[CMD]()
