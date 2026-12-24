#!/usr/bin/env python3
"""国内だけの形を、ほかの道具を1つも読み込まずに、生の値段から数え直す（第114部、2026-12-24）。計画書 research/recount_home.md。

使い方：python3 -I -W ignore project/tools/recount_home.py <ドル円の1分足 2010〜2016年> <同 2017年から> <ユーロドルの1時間足 2007〜2016年> <同 2016年12月から>
        <Yahoo の日足の場所（SPY・GLD・BTCD・USDJPYX.json）> <ドル円の1時間足 2009年12月から> <同 2016年12月から> <暗号資産の1時間足 バイナンス> <同 コインベース> <出力の場所> [比べる元の npz]

値段の形：bi5 は Dukascopy の足（時刻・始値・終値・安値・高値・出来高、4バイトずつ）を LZMA で縮めたもの。npy は1時間足（バイナンスは[時刻, 始, 高, 安, 終]、コインベースは[時刻, 安, 高, 始, 終]）。
"""
import datetime as dt
import glob
import json
import lzma
import math
import os
import struct
import sys
from zoneinfo import ZoneInfo

import holidays
import numpy as np

M1A, M1B, EA, EB, YD, HA, HB, BN, CB, OUT = sys.argv[1:11]
OLD = sys.argv[11] if len(sys.argv) > 11 else None
LDN, UTC, NY = (ZoneInfo(z) for z in ("Europe/London", "UTC", "America/New_York"))
MONTHS = [(y, m) for y in range(2010, 2027) for m in range(1, 13)][:-1]  # 2010年1月〜2026年11月
MI = {k: i for i, k in enumerate(MONTHS)}
PIP_EUR, BOX = 161.53, 225_000
KEEP = dict(ドル円=.404, ユーロドル=.994, SP500=.54, 金=.66, トレンド=.5)
DEC_FX = dict(ドル円=5400.0, ユーロドル=5347.0)                          # 2026年12月（24日の朝まで）は第99部の数字を使う


def candles(path):
    raw = open(path, "rb").read()
    raw = lzma.decompress(raw) if raw[:1] == b"\x5d" else raw
    return [(t, o, h, lo, c) for t, o, c, lo, h, v in struct.iter_unpack(">IIIIIf", raw) if v > 0]


def stability(v):
    n = len(v)
    m = sum(v) / n
    return m / math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) * math.sqrt(12)


def yahoo(name, field):
    j = json.load(open(os.path.join(YD, name + ".json")))["chart"]["result"][0]
    z = ZoneInfo(j["meta"].get("exchangeTimezoneName", "UTC"))
    q = j["indicators"]["adjclose"][0]["adjclose"] if field == "adj" else j["indicators"]["quote"][0]["close"]
    return {dt.datetime.fromtimestamp(t, z).date(): v for t, v in zip(j["timestamp"], q) if v}


# ------------------------------------------------------------------ ドル円：仲値の後の売り
def after_fix():
    jp, days = holidays.Japan(years=range(2009, 2028)), set()
    for y, m in MONTHS:
        for k in (5, 10, 15, 20, 25, 30):
            if (m, k) == (2, 30):
                continue
            d = dt.date(y, m, k)
            while d.weekday() > 4 or d in jp or (d.month, d.day) in ((12, 31), (1, 1), (1, 2), (1, 3)):
                d -= dt.timedelta(days=1)
            if d >= dt.date(2010, 1, 1):
                days.add(d)
    out = []
    for d in sorted(days):
        c = candles(os.path.join(M1A if d.year < 2017 else M1B, f"USDJPY_{d}.bi5"))
        px = {t: o for t, o, *_ in c}

        def at(s):
            return px[s] if s in px else [cl for t, o, h, lo, cl in c if t < s][-1]
        a, b = at(3240) / 1000, at(4800) / 1000                          # 世界標準時 0:54・1:20
        top = max((h for t, o, h, lo, cl in c if 3240 <= t < 4800), default=0) / 1000
        hit = 100 * (top - a) >= 30 - 1e-9
        p = (-32.0 if hit else 100 * (a - b)) - .6
        out.append((d, "9:54", a, a + .32 if hit else b, round(p, 3), p * 300, "損切り" if hit else ""))
    return out


# ------------------------------------------------------------------ ユーロドル：ロンドン11時から13時の売り
def euro():
    px = {}
    for f in sorted(glob.glob(os.path.join(EA, "EURUSD_*.bi5")) + glob.glob(os.path.join(EB, "EURUSD_*.bi5"))):
        t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=UTC).timestamp())
        for t, o, h, lo, c in candles(f):
            px[t0 + t] = o / 1e5
    out, d = [], dt.date(2010, 1, 1)
    while d <= dt.date(2026, 11, 30):
        a, b = (px.get(int(dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).timestamp())) for h in (11, 13))
        if d.weekday() < 5 and a and b:
            p = 1e4 * (a - b) - .7
            s = dt.datetime(d.year, d.month, d.day, 11, tzinfo=LDN).astimezone(ZoneInfo("Asia/Tokyo"))
            out.append((d, s.strftime("%H:%M"), a, b, round(p, 3), p * PIP_EUR, ""))
        d += dt.timedelta(days=1)
    return out


# ------------------------------------------------------------------ S&P500・金：持つだけ
def month_fx():
    """月末のドル円：Dukascopy の1時間足があればその月の最後の終値、無ければ Yahoo の次の月の最初の値"""
    s, y = {}, yahoo("USDJPYX", "close")
    k = sorted(y)
    drop = {k[i] for i in range(1, len(k) - 1) if abs(math.log(y[k[i]] / y[k[i - 1]])) > .03 and abs(math.log(y[k[i]] / y[k[i + 1]])) > .03 and (y[k[i]] - y[k[i - 1]]) * (y[k[i]] - y[k[i + 1]]) > 0}
    for d in reversed([d for d in k if d not in drop]):
        q = (d.year, d.month - 1) if d.month > 1 else (d.year - 1, 12)
        s[q] = y[d]                                                      # いちばん早い日の値が残る
    s[k[-1].year, k[-1].month] = y[k[-1]]
    for f in glob.glob(os.path.join(HA, "*.bi5")) + glob.glob(os.path.join(HB, "*.bi5")):
        c = candles(f)
        if len(c) > 400:
            s[int(f[-11:-7]), int(f[-6:-4])] = c[-1][4] / 1000
    return s


def hold(name, fx):
    last = {}
    for d, v in sorted(yahoo(name, "adj").items()):
        last[d.year, d.month] = v
    k = sorted(q for q in last if q in fx)
    return {b: last[b] * fx[b] / (last[a] * fx[a]) - 1 for a, b in zip(k, k[1:])}


# ------------------------------------------------------------------ BTC・ETH：現物トレンド
def closes(folder, coin, hour):
    v = np.load(os.path.join(folder, coin + ".npy"))
    p = {int(r[0]) + 3600: float(r[4]) for r in v}
    a, b = min(p), max(p)
    out, last = [], None
    for t in range(a, b + 1, 3600):
        last = p.get(t, last)
        if t // 3600 % 24 == hour:
            out.append((dt.datetime.fromtimestamp(t, UTC).replace(tzinfo=None), last))
    return out


def trend(bars):
    """[(時刻, 終値)] → [(時刻, その日の損益（箱に対する割合）, 直した後の量)]"""
    x = [c for _, c in bars]
    logs = [None] + [math.log(b / a) for a, b in zip(x, x[1:])]
    line = {n: None for n in (5, 10, 20, 30, 60, 90, 150, 250, 360)}     # None は買っていない
    have, out = 0.0, []
    for i, (t, c) in enumerate(bars):
        gain = have * (c / x[i - 1] - 1) if i else 0.0
        have += gain
        for n in line:
            if i + 1 < n:
                continue
            w = x[i + 1 - n:i + 1]
            top, mid = max(w), (max(w) + min(w)) / 2
            if line[n] is not None:
                line[n] = max(line[n], mid)
                if c < line[n]:
                    line[n] = None
            if line[n] is None and c >= top and c > mid:
                line[n] = mid
        want = 0.0
        if i >= 90:
            w = logs[i - 89:i + 1]
            m = sum(w) / 90
            sd = math.sqrt(sum((q - m) ** 2 for q in w) / 89 * 365)
            want = sum(v is not None for v in line.values()) / 9 * min(1.0, .25 / sd)
        fee = 0.0
        if abs(want - have) > .10 or (want == 0 and have > 0):
            fee, have = abs(want - have) * .00075, want
        out.append((t, gain - fee, have, fee > 0))
    return out


def by_month(rows):
    m = {}
    for t, g, *_ in rows:
        q = t - dt.timedelta(seconds=1)                                  # 0時の値はその前の日のもの
        m[q.year, q.month] = m.get((q.year, q.month), 0.0) + g
    return m


def main():
    os.makedirs(OUT, exist_ok=True)
    fix, eur, fx = after_fix(), euro(), month_fx()
    L = {k: [0.0] * len(MONTHS) for k in KEEP}
    for k, rows in (("ドル円", fix), ("ユーロドル", eur)):
        for r in rows:
            L[k][MI[r[0].year, r[0].month]] += r[5]
    dec = dict(DEC_FX)
    for k, nm in (("SP500", "SPY"), ("金", "GLD")):
        g = hold(nm, fx)
        L[k] = [BOX * g[q] for q in MONTHS]
        dec[k] = BOX * g[2026, 12]
    b = sorted(yahoo("BTCD", "close").items())
    old = by_month(trend([(dt.datetime(d.year, d.month, d.day) + dt.timedelta(days=1), v) for d, v in b]))
    res = {}
    for lab, box in (("バイナンス", BN), ("コインベース", CB)):
        T = []
        for h in range(24):
            z = {a: trend(closes(box, a, h)) for a in ("BTC", "ETH")}
            m = {a: by_month(z[a]) for a in z}
            T.append([0.0 if q < (2015, 10) else BOX * old[q] if q < (2018, 1) else BOX * (m["BTC"][q] + m["ETH"][q]) / 2 for q in MONTHS])
            if h == 0:
                if lab == "コインベース":
                    dec["トレンド"] = BOX * (m["BTC"].get((2026, 12), 0) + m["ETH"].get((2026, 12), 0)) / 2
                else:
                    with open(os.path.join(OUT, "spot_trades.csv"), "w", encoding="utf-8") as f:
                        f.write("銘柄,日本時間,直した後の量（箱の何割か）\n")
                        for a in z:
                            for t, g, v, act in z[a]:
                                if act and t.year >= 2018:
                                    f.write(f"{a},{t + dt.timedelta(hours=9):%Y-%m-%d %H:%M},{v:.4f}\n")
        res[lab] = T
    y0, w0 = MI[2019, 1], MI[2023, 6]
    S = {}
    for lab, T in res.items():
        A, hard = [], []
        for v in T:
            legs = dict(L, トレンド=v)
            tot = [sum(legs[k][i] for k in legs) for i in range(len(MONTHS))]
            A.append((stability(tot[w0:]), stability(tot[y0:]), stability(tot)))
            cut = [0.0] * (len(MONTHS) - y0)
            for k, x in legs.items():
                mean = sum(x[y0:]) / len(cut)
                for i in range(len(cut)):
                    cut[i] += x[y0 + i] - (1 - KEEP[k]) * mean
            hard.append(stability(cut + [sum(dec.values())]))
        S[lab] = [float(np.median(q)) for q in zip(*A)] + [float(np.median(hard))]
    print("取引の回数：ドル円", len(fix), "（損切り", sum(r[6] != "" for r in fix), "回）ユーロドル", len(eur))
    print("安定度　1位と同じ窓・2019年から・2010年から・割り引き＋12月")
    for lab, s in S.items():
        print("　", lab, [round(q, 4) for q in s])
    tr = np.median(np.array(res["バイナンス"]), 0)
    with open(os.path.join(OUT, "months.csv"), "w", encoding="utf-8") as f:
        f.write("月,ドル円3万通貨,ユーロドル1万通貨,S&P500（22.5万円）,金（22.5万円）,現物トレンド（22.5万円、24通りの真ん中）\n")
        for i, (y, m) in enumerate(MONTHS):
            f.write(f"{y}-{m:02d}," + ",".join(f"{v:.0f}" for v in (L["ドル円"][i], L["ユーロドル"][i], L["SP500"][i], L["金"][i], tr[i])) + "\n")
    with open(os.path.join(OUT, "fx_trades.csv"), "w", encoding="utf-8") as f:
        f.write("手法,日付,入る時刻（日本時間）,売った値,買い戻した値,費用の後のpips,損益の円,メモ\n")
        for nm, rows in (("仲値の後の売り", fix), ("ユーロドルの2時間の売り", eur)):
            for d, t, a, bb, p, y, memo in rows:
                f.write(f"{nm},{d},{t},{a:.5f},{bb:.5f},{p:.2f},{y:.0f},{memo}\n")
    if OLD:
        Z = np.load(OLD)
        print("元の回数：ドル円", int(Z["nb"]), "ユーロドル", int(Z["ne"]))
        for k, key in (("ドル円", "b"), ("ユーロドル", "e"), ("SP500", "s"), ("金", "g")):
            d = np.abs(np.array(L[k]) - Z[key][0])
            print("　", k, "いちばん違う月", MONTHS[int(d.argmax())], f"{d.max():.6f}円（月のぶれの{100 * d.max() / Z[key][0].std(ddof=1):.4f}%）")
        d = np.abs(np.array(res["バイナンス"]) - Z["t"])
        print("　 トレンド いちばん違う月", MONTHS[int(d.max(0).argmax())], f"{d.max():.6f}円（月のぶれの{100 * d.max() / Z['t'][:, 69:].std(ddof=1):.4f}%）")
        print("　 元の安定度", [round(float(q), 4) for q in Z["st"]], "　12月", {k: round(v) for k, v in dec.items()})


if __name__ == "__main__":
    main()
