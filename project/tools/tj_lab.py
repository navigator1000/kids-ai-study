"""第257部：為替の2つの柱を手で押す時刻は、何分までずれてよいか（計画書 research/press_time.md）。

使い方：python3 -I -W ignore project/tools/tj_lab.py <ドル円の1分足> <ユーロドルの1分足（くじの600日）> <同（手元の1日おき）> <ユーロドルの1時間足>
売買日は research/audit_n5/trades_<年>.csv から読む。値段は Dukascopy の足（bi5）。
"""
import csv
import datetime as dt
import glob
import lzma
import os
import struct
import sys
from zoneinfo import ZoneInfo

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AUD = os.path.join(HERE, "..", "research", "audit_n5")
OUT = os.path.join(HERE, "..", "research", "press_time")
LDN, UTC, NY = (ZoneInfo(z) for z in ("Europe/London", "UTC", "America/New_York"))
YEAR_USD, YEAR_EUR = 5958 * .404 * 12, 3046 * .994 * 12                 # 割り引いた1年の円（形 N5 夕方版の量）


def minutes(path, unit):
    """1日の1,440分の始値・高値。取引のない分は、その前の終値でうめる"""
    raw = open(path, "rb").read()
    raw = lzma.decompress(raw) if raw[:1] == b"\x5d" else raw
    o, h = np.full(1440, np.nan), np.full(1440, np.nan)
    last, at = np.nan, 0
    for t, a, c, lo, hi, v in struct.iter_unpack(">IIIIIf", raw):
        if v <= 0:
            continue
        k = t // 60
        o[at:k], h[at:k] = last, last
        o[k], h[k], last, at = a / unit, hi / unit, c / unit, k + 1
    o[at:], h[at:] = last, last
    return o, h


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        csv.writer(f).writerows(rows)


def trades(kind):
    out = []
    for y in range(2019, 2027):
        for r in csv.DictReader(open(os.path.join(AUD, f"trades_{y}.csv"))):
            if r["種類"] == kind:
                out.append((dt.date.fromisoformat(r["買った日"] if r["買った日"] <= r["売った日"] else r["売った日"]), float(r["円"])))
    return out


def se(x):
    return x.std(ddof=1) / len(x) ** .5


# ------------------------------------------------------------------ ドル円
def dollar(folder):
    days = [d for d, _ in trades("ドル円")]
    P = []
    for d in days:
        o, h = minutes(os.path.join(folder, f"USDJPY_{d}.bi5"), 1000.)
        P.append((o[30:180], h[30:180]))                                 # 世界標準時 0:30〜3:00 ＝ 日本の9:30〜12:00
    O, H = np.array([p[0] for p in P]), np.array([p[1] for p in P])
    yr = np.array([d.year for d in days])

    def net(s, b):
        """s・b は 9:30 からの分"""
        a = O[:, s]
        top = H[:, s:b].max(1)
        return np.where(100 * (top - a) >= 30 - 1e-9, -32., 100 * (a - O[:, b])) - .6
    J = lambda h, m: 60 * h + m - 570
    base = net(J(9, 54), J(10, 20))
    yen = sum(y for _, y in trades("ドル円"))
    print(f"ドル円 {len(days)}回　公式 {base.mean():+.3f}pips（t {base.mean()/se(base):.1f}）　一覧の円との差 {300*base.sum()-yen:+.0f}円")
    new = yr >= 2025
    rows = [["売る時刻", "買い戻し10:20の平均pips", "公式との差", "差の誤差", "2025年から"]]
    for m in range(J(9, 45), J(10, 16)):
        x = net(m, J(10, 20))
        rows.append([f"{(m+570)//60}:{(m+570)%60:02d}", round(x.mean(), 3), round((x - base).mean(), 3), round(se(x - base), 3) if m != J(9, 54) else 0, round(x[new].mean(), 3)])
    write("dollar_sale.csv", rows)
    for r in rows[1:]:
        print("  売り", *r)
    rows = [["買い戻す時刻", "売り9:54の平均pips", "公式との差", "差の誤差", "2025年から"]]
    for m in list(range(J(10, 5), J(10, 46))) + [J(11, 0), J(11, 30), J(11, 59)]:
        x = net(J(9, 54), m)
        rows.append([f"{(m+570)//60}:{(m+570)%60:02d}", round(x.mean(), 3), round((x - base).mean(), 3), round(se(x - base), 3) if m != J(10, 20) else 0, round(x[new].mean(), 3)])
    write("dollar_back.csv", rows)
    for r in rows[1:]:
        print("  買い戻し", *r)
    W = {"決めた幅（9:50〜54、10:15〜30）": (range(J(9, 50), J(9, 55)), range(J(10, 15), J(10, 31))),
         "狭い幅（9:53〜54、10:20〜24）": (range(J(9, 53), J(9, 55)), range(J(10, 20), J(10, 25))),
         "広い幅（9:45〜54、10:10〜45）": (range(J(9, 45), J(9, 55)), range(J(10, 10), J(10, 46)))}
    rows, keep = [["押し方", "平均pips", "公式の何%", "差の誤差", "2025年からの何%"]], {}
    for k, (S, B) in W.items():
        x = np.mean([net(s, b) for s in S for b in B], 0)
        keep[k] = x.mean() / base.mean()
        rows.append([k, round(x.mean(), 3), round(100 * keep[k], 1), round(se(x - base), 3), round(100 * x[new].mean() / base[new].mean(), 1)])
        print("  ", *rows[-1])
    write("dollar_window.csv", rows)
    return keep


# ------------------------------------------------------------------ ユーロドル
def euro(fa, fb, hourly):
    T = trades("ユーロドル")
    X = np.array([y for _, y in T]) / 161.53                              # 公式の成績（pips、費用の後）。全部の日
    every = [d for d, _ in T]
    base = X.mean()
    print(f"ユーロドル 公式 {len(T)}回　{base:+.3f}pips（t {base/se(X):.1f}）")
    A, D = [], []
    for g, f in enumerate((fa, fb)):
        for p in sorted(glob.glob(os.path.join(f, "EURUSD_*.bi5"))):
            d = dt.date.fromisoformat(p[-14:-4])
            if d in set(every):
                D.append((d, g, p))
    days = {d: x for d, x in zip(every, X)}
    keep, G, dd = [], [], []
    for d, g, p in sorted(D):
        o, _ = minutes(p, 1e5)
        z = dt.datetime(d.year, d.month, d.day, 10, tzinfo=LDN).astimezone(UTC)
        k = z.hour * 60
        v = o[k:k + 330]                                                 # ロンドン10:00〜15:30
        if len(v) < 330 or np.isnan(v).any():
            continue
        if abs(1e4 * (v[60] - v[180]) - .7 - days[d]) > .15:
            print("  1時間足と合わない日", d, round(1e4 * (v[60] - v[180]) - .7, 2), round(days[d], 2))
        keep.append(v)
        G.append(g)
        dd.append(d)
    P, G = 1e4 * np.array(keep), np.array(G)
    cut = min(d for d, g in zip(dd, G) if g == 1)
    n = [sum(d < cut for d in every), sum(d >= cut for d in every)]
    w = np.where(G == 0, n[0] / (G == 0).sum(), n[1] / (G == 1).sum())
    w = w / w.sum()

    def mean(x):
        m = (w * x).sum()
        return m, ((w * (x - m)) ** 2).sum() ** .5
    print(f"  1分足 {len(P)}日（くじ {(G==0).sum()}・1日おき {(G==1).sum()}）　この日だけの公式 {mean(P[:,60]-P[:,180]-.7)[0]:+.3f}pips")
    L = lambda h, m: 60 * (h - 10) + m
    lab = lambda m: f"{10+m//60}:{m%60:02d}"
    # 1分ごとの道（10:00＝0、下げがプラス）
    path = [["ロンドンの時刻", "10:00からの下げpips", "誤差", "2025年3月から"]]
    for m in range(0, 330, 5):
        a, s = mean(P[:, 0] - P[:, m])
        path.append([lab(m), round(a, 3), round(s, 3), round((P[G == 1][:, 0] - P[G == 1][:, m]).mean(), 3)])
    write("euro_path.csv", path)
    print("  道（10:00から、下げがプラス）", " ".join(f"{r[0]}={r[1]:+.2f}" for r in path[1::3]))
    rows, worst = [["ずらす方", "分", "公式との差pips", "差の誤差", "平均pips（費用の後）", "公式の何%"]], 9
    for who, c in (("売り", 60), ("買い戻し", 180)):
        for k in list(range(-30, 31)):
            x = P[:, c + k] - P[:, c] if who == "売り" else P[:, c] - P[:, c + k]
            a, s = mean(x)
            rows.append([who, k, round(a, 3), round(s, 3), round(base + a, 3), round(100 * (base + a) / base, 1)])
            if abs(k) <= 10:
                worst = min(worst, base + a)
    write("euro_shift.csv", rows)
    for r in rows[1:]:
        if r[1] % 5 == 0 or abs(r[1]) <= 3:
            print("  ", *r)
    out, R = [["幅（前後）", "公式との差pips", "差の誤差", "平均pips（費用の後）", "公式の何%", "くじの600日だけ", "1日おきの日だけ"]], {}
    for q in (3, 5, 10, 15, 20, 30):
        x = P[:, 60 - q:61 + q].mean(1) - P[:, 60] + P[:, 180] - P[:, 180 - q:181 + q].mean(1)
        a, s = mean(x)
        R[q] = (base + a) / base
        out.append([q, round(a, 3), round(s, 3), round(base + a, 3), round(100 * R[q], 1), round(x[G == 0].mean(), 3), round(x[G == 1].mean(), 3)])
        print("   前後", *out[-1])
    write("euro_window.csv", out)
    late = [["売った時刻（ロンドン）", "13:00までの平均pips（費用の後）", "誤差"]]
    for m in range(60, 180, 10):
        a, s = mean(P[:, m] - P[:, 180] - .7 - (P[:, 60] - P[:, 180] - .7))
        late.append([lab(m), round(base + a, 3), round(s, 3)])
    write("euro_late_sale.csv", late)
    print("  売り遅れ", " ".join(f"{r[0]}={r[1]:+.2f}" for r in late[1:]))
    # 1時間足（全部の日）
    px = {}
    for f in sorted(glob.glob(os.path.join(hourly, "EURUSD_*.bi5"))):
        t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=UTC).timestamp())
        raw = open(f, "rb").read()
        raw = lzma.decompress(raw) if raw[:1] == b"\x5d" else raw
        for t, a, c, lo, hi, v in struct.iter_unpack(">IIIIIf", raw):
            if v > 0:
                px[t0 + t] = 1e4 * a / 1e5
    at = lambda d, h: px.get(int(dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).timestamp()), np.nan)
    Q = np.array([[at(d, h) for h in range(8, 19)] for d in every])
    rows = [["ロンドンの時刻", "その1時間の下げpips", "t", "2025年から"]]
    nw = np.array([d.year >= 2025 for d in every])
    for j in range(10):
        x = Q[:, j] - Q[:, j + 1]
        ok = ~np.isnan(x)
        rows.append([f"{8+j}〜{9+j}時", round(x[ok].mean(), 3), round(x[ok].mean() / se(x[ok]), 1), round(x[ok & nw].mean(), 3)])
        print("  1時間足", *rows[-1])
    write("euro_hours.csv", rows)
    # 米国だけ夏時間の週：米国の朝の発表（ニューヨーク8:30）が、買い戻し（ロンドン13:00）の前に来る
    off = lambda d, z: dt.datetime(d.year, d.month, d.day, 12, tzinfo=z).utcoffset()
    odd = np.array([off(d, LDN) - off(d, NY) != dt.timedelta(hours=5) for d in every])
    x, y = Q[:, 4] - Q[:, 5], Q[:, 3] - Q[:, 5]                             # 12〜13時、11〜13時
    rows = [["週", "日数", "11〜13時の平均", "ばらつき", "12〜13時の平均", "ばらつき", "いちばん悪い日"]]
    for k, m in (("ふつうの週", ~odd), ("米国だけ夏時間の週", odd)):
        rows.append([k, int(m.sum()), *(round(float(f(v[m])), 3) for v, f in ((y, np.nanmean), (y, np.nanstd), (x, np.nanmean), (x, np.nanstd), (y, np.nanmin)))])
        print("  ", *rows[-1])
    write("euro_odd_weeks.csv", rows)
    return R, worst


def spread(fa, fb, ask):
    """後から足した確かめ：13時ちょうどの低さは、売り気配と買い気配の開きが広がっただけではないか"""
    T = {d for d, _ in trades("ユーロドル")}
    P, Q, G, D = [], [], [], []
    for g, f in enumerate((fa, fb)):
        for p in sorted(glob.glob(os.path.join(ask, "EURUSD_*.bi5"))):
            q, d = os.path.join(f, os.path.basename(p)), dt.date.fromisoformat(p[-14:-4])
            if not os.path.exists(q) or d not in T:
                continue
            k = dt.datetime(d.year, d.month, d.day, 10, tzinfo=LDN).astimezone(UTC).hour * 60
            b, a = (minutes(x, 1e5)[0][k:k + 330] for x in (q, p))
            if len(b) == 330 and np.isfinite(b).all() and np.isfinite(a).all():
                P.append(1e4 * b), Q.append(1e4 * a), G.append(g), D.append(d)
    P, Q, G = np.array(P), np.array(Q), np.array(G)
    S, M = Q - P, (P + Q) / 2
    m = lambda h, n: 60 * (h - 10) + n                                   # noqa: E731
    rows = [["ロンドンの時刻", "開きの平均pips", "真ん中の値", "上の5%"]]
    for h, n in [(10, 55), (10, 59), (11, 0), (11, 1), (11, 5), (12, 45), (12, 50), (12, 55), (12, 57), (12, 58), (12, 59), (13, 0), (13, 1), (13, 2), (13, 3), (13, 5), (13, 10), (13, 15), (13, 30), (13, 31)]:
        x = S[:, m(h, n)]
        rows.append([f"{h}:{n:02d}", round(x.mean(), 3), round(float(np.median(x)), 3), round(float(np.percentile(x, 95)), 3)])
        print("  開き", *rows[-1])
    write("euro_spread.csv", rows)
    bid, mid = P[:, m(11, 0)] - P[:, m(13, 0)], M[:, m(11, 0)] - M[:, m(13, 0)]
    print(f"{len(P)}日（くじ {(G==0).sum()}・1日おき {(G==1).sum()}）　11時→13時の下げ：買い気配 {bid.mean():+.3f}　真ん中 {mid.mean():+.3f}　差 {(mid-bid).mean():+.4f}（誤差 {se(mid-bid):.4f}）pips")
    rows = [["ロンドンの時刻", "13時との差（買い気配）", "誤差", "13時との差（真ん中の値段）", "誤差"]]
    for k in (-30, -15, -10, -5, -3, -1, 1, 2, 3, 5, 10, 15, 30):
        a, b = P[:, 180 + k] - P[:, 180], M[:, 180 + k] - M[:, 180]
        rows.append([f"{13 + (k // 60)}:{k % 60:02d}", round(a.mean(), 3), round(se(a), 3), round(b.mean(), 3), round(se(b), 3)])
        print("  道", *rows[-1])
    write("euro_mid_path.csv", rows)
    x = bid.mean() - mid.mean()
    print("○ いまの数字のまま" if x < .1 else "× 公式の成績から引いて数え直す", f"：買い気配で見える下げが、真ん中の値段より {x:+.3f}pips 大きい（線 0.1pips）")


if __name__ == "__main__" and sys.argv[1] == "spread":
    spread(*sys.argv[2:5])
elif __name__ == "__main__":
    U = dollar(sys.argv[1])
    E, worst = euro(*sys.argv[2:5])
    u, e = U["決めた幅（9:50〜54、10:15〜30）"], E[10]
    cut = (1 - u) * YEAR_USD + (1 - e) * YEAR_EUR
    line = [["線", "数字", "判定"], ["1 ユーロドル 前後10分", f"{100*e:.1f}%", "○" if e >= .8 else "×"], ["2 ドル円 9:50〜54・10:15〜30", f"{100*u:.1f}%", "○" if u >= .8 else "×"],
            ["3 1年の減り", f"{cut:.0f}円", "○" if cut <= 12000 else "×"], ["4 どの1分でもプラス（いちばん低い所）", f"{worst:+.3f}pips", "○" if worst > 0 else "×"]]
    write("lines.csv", line)
    for r in line:
        print(*r)
