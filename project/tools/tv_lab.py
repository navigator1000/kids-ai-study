#!/usr/bin/env python3
"""大きな発表の夜・日に、株の注文を休むべきか（第270部、2026-12-27）。計画書 research/event_nights.md。

使い方：python3 -I -W ignore project/tools/tv_lab.py check <ドル円の1時間足> [<もっと前の1時間足>]    日付の確かめ（成績は出さない）
        python3 -I -W ignore project/tools/tv_lab.py run <all.npz（営業日の表に使う）>
"""
import datetime as dt
import glob
import lzma
import os
import struct
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "event_nights")
A0, A1, B1 = "2014-02-01", "2019-01-01", "2026-12-01"
CPI_OLD = """2014-02-20 2014-03-18 2014-04-15 2014-05-15 2014-06-17 2014-07-22 2014-08-19 2014-09-17 2014-10-22 2014-11-20 2014-12-17
2015-01-16 2015-02-26 2015-03-24 2015-04-17 2015-05-22 2015-06-18 2015-07-17 2015-08-19 2015-09-16 2015-10-15 2015-11-17 2015-12-15
2016-01-20 2016-02-19 2016-03-16 2016-04-14 2016-05-17 2016-06-16 2016-07-15 2016-08-16 2016-09-16 2016-10-18 2016-11-17 2016-12-15""".split()
FOMC_OLD = "2014-03-19 2014-04-30 2014-06-18 2014-07-30 2014-09-17 2014-10-29 2014-12-17 2015-01-28 2015-03-18 2015-04-29 2015-06-17 2015-07-29".split()
BOJ = """2014-02-18 2014-03-11 2014-04-08 2014-04-30 2014-05-21 2014-06-13 2014-07-15 2014-08-08 2014-09-04 2014-10-07 2014-10-31 2014-11-19 2014-12-19
2015-01-21 2015-02-18 2015-03-17 2015-04-08 2015-04-30 2015-05-22 2015-06-19 2015-07-15 2015-08-07 2015-09-15 2015-10-07 2015-10-30 2015-11-19 2015-12-18
2016-01-29 2016-03-15 2016-04-28 2016-06-16 2016-07-29 2016-09-21 2016-11-01 2016-12-20
2017-01-31 2017-03-16 2017-04-27 2017-06-16 2017-07-20 2017-09-21 2017-10-31 2017-12-21
2018-01-23 2018-03-09 2018-04-27 2018-06-15 2018-07-31 2018-09-19 2018-10-31 2018-12-20
2019-01-23 2019-03-15 2019-04-25 2019-06-20 2019-07-30 2019-09-19 2019-10-31 2019-12-19
2020-01-21 2020-03-16 2020-04-27 2020-06-16 2020-07-15 2020-09-17 2020-10-29 2020-12-18
2021-01-21 2021-03-19 2021-04-27 2021-06-18 2021-07-16 2021-09-22 2021-10-28 2021-12-17
2022-01-18 2022-03-18 2022-04-28 2022-06-17 2022-07-21 2022-09-22 2022-10-28 2022-12-20
2023-01-18 2023-03-10 2023-04-28 2023-06-16 2023-07-28 2023-09-22 2023-10-31 2023-12-19
2024-01-23 2024-03-19 2024-04-26 2024-06-14 2024-07-31 2024-09-20 2024-10-31 2024-12-19
2025-01-24 2025-03-19 2025-05-01 2025-06-17 2025-07-31 2025-09-19 2025-10-30 2025-12-19
2026-01-23 2026-03-19 2026-04-28 2026-06-16 2026-07-31 2026-09-18 2026-10-30""".split()


def events():
    """発表の日（米国の3つは米国の日付、日銀は日本の日付）"""
    keep = list(sys.argv)
    sys.argv = ["x", "x", "x", "x"]
    import ev_lab as E
    import ff_lab as F
    ev = E.events()
    nfp, cpi = E.nfp("2014-02", "2026-11"), [str(x.date()) for x in ev["CPI"]] + list(F.CPI17) + CPI_OLD
    sys.argv = keep
    f = [str(x.date()) for x in ev["FOMC"]] + FOMC_OLD
    day = lambda v: sorted({str(pd.Timestamp(x).date()) for x in v if A0 <= str(pd.Timestamp(x).date()) < B1})      # noqa: E731
    return {"FOMC": day(f), "雇用統計": day(nfp), "CPI": day(cpi), "日銀": day(BOJ)}


def check():
    E, t, g = events(), [], []
    for d in ARG:
        for f in sorted(glob.glob(os.path.join(d, "USDJPY_*.bi5"))):
            t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=dt.timezone.utc).timestamp())
            raw = open(f, "rb").read()
            raw = lzma.decompress(raw) if raw[:1] == b"\x5d" else raw
            for s, a, c, lo, hi, v in struct.iter_unpack(">IIIIIf", raw):
                if v > 0:
                    t.append(t0 + s)
                    g.append((hi - lo) / a)
    R = pd.Series(g, index=pd.to_datetime(t, unit="s", utc=True)).sort_index()
    every = {x for v in E.values() for x in v}
    for nm, tz, hours in (("FOMC", "America/New_York", (14,)), ("雇用統計", "America/New_York", (8,)), ("CPI", "America/New_York", (8,)), ("日銀", "Asia/Tokyo", (11, 12, 13, 14))):
        x = R.copy()
        x.index = x.index.tz_convert(tz)
        x = x[x.index.hour.isin(hours)]
        x = x.groupby(x.index.strftime("%Y-%m-%d")).max()
        hit, no = 0, []
        for d in E[nm]:
            a = pd.Timestamp(d)
            near = [str((a + pd.Timedelta(days=k)).date()) for k in range(-14, 15)]
            z = x[x.index.isin([n for n in near if n not in every])]
            ok = d in x.index and x[d] > 1.3 * z.median()
            hit += ok
            if not ok:
                no.append(d + (f"({x[d] / z.median():.2f})" if d in x.index and len(z) else "(足なし)"))
        print(nm, len(E[nm]), "回、1.3倍より大きい日", hit, "　そうでない日", " ".join(no))


def st(x):
    """月ごとの安定度。x は日付つきの1晩（1日）ごとのもうけ"""
    m = x.groupby(x.index.str[:7]).sum()
    return m.mean() / m.std(ddof=1) * 12 ** .5


def tval(v):
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def look(name, x, hit, start, every, rng):
    """x：1晩ごとのもうけ（日付つき）、hit：発表に当たる行、start：曜日を合わせるための買う日、every：どれかの発表に当たる行"""
    out = {}
    for nm, a, b in (("2019〜26年", A1, B1), ("2014〜18年", A0, A1)):
        k = (x.index >= a) & (x.index < b)
        v, h, s, free = x[k], hit[k], start[k], ~every[k]
        key = np.array([str(d)[:4] + str(pd.Timestamp(str(d)).dayofweek) for d in s])
        pool = {q: v.to_numpy()[(key == q) & free] for q in set(key[h])}
        pool = {q: (p if len(p) else v.to_numpy()[free]) for q, p in pool.items()}
        draw = np.array([np.mean([pool[q][rng.integers(len(pool[q]))] for q in key[h]]) for _ in range(2000)])
        e, o = v[h], v[free]
        out[nm] = dict(もの=name, 期間=nm, 回数=int(h.sum()), 平均=100 * e.mean(), t=tval(e), ほかの平均=100 * o.mean(), くじの下5=100 * np.quantile(draw, .05), くじの真ん中=100 * np.median(draw),
                       下からの位置=100 * np.mean(draw < e.mean()), 勝ちの割合=100 * (e > 0).mean(), ゆれの倍率=e.std(ddof=1) / o.std(ddof=1), いちばん悪い=100 * e.min(), 合計=100 * e.sum(),
                       安定度=st(v), 休んだ時の安定度=st(v.where(~h, 0.)))
    n, p = out["2019〜26年"], out["2014〜18年"]
    low = n["平均"] < n["くじの下5"] and p["平均"] < p["くじの真ん中"]
    up = min(n["休んだ時の安定度"] - n["安定度"], p["休んだ時の安定度"] - p["安定度"]) >= .10
    return list(out.values()), bool(low or up)


def run():
    os.makedirs(OUT, exist_ok=True)
    E, rng = events(), np.random.default_rng(270)
    Z = np.load(ARG[0])
    days = Z["days"].astype("datetime64[D]").astype(str)[(Z["V"] > 0).sum(1) >= 300]       # 2017〜18年は祝日にも行があるので、売買のある日だけにする
    num = {d: i for i, d in enumerate(days)}
    N = pd.read_csv(os.path.join(RES, "mistakes", "night.csv")).set_index("日")["夜の株のもうけ"].dropna()
    H = pd.read_csv(os.path.join(RES, "mistakes", "noon.csv")).set_index("日")["昼の株のもうけ"].dropna()
    N, H = N[N.index < B1], H[H.index < B1]
    buy = np.array([days[num[d] - 1] for d in N.index])                   # その夜の買う日（1つ前の営業日）
    over = {nm: np.array([any(b <= x < s for x in v) for b, s in zip(buy, N.index)]) for nm, v in E.items() if nm != "日銀"}
    every = np.any(list(over.values()), 0)
    rows, rest = [], {}
    for nm, h in over.items():
        r, rest[nm] = look("夜の株・" + nm, N, h, buy, every, rng)
        rows += r
    boj = np.isin(H.index, E["日銀"])
    r, rest["日銀"] = look("昼の株・日銀", H, boj, np.array(H.index), boj, rng)
    rows += r
    r, _ = look("夜の株・日銀の日の夜（参考）", N, np.isin(buy, E["日銀"]), buy, every | np.isin(buy, E["日銀"]), rng)
    rows += r
    for nm, h in over.items():                                            # 参考：発表の次の日の昼の株
        after = {s for s, q in zip(N.index, h) if q}
        r, _ = look(f"昼の株・{nm}の次の日（参考）", H, np.isin(H.index, list(after)), np.array(H.index), np.isin(H.index, list(after)), rng)
        rows += r
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(T.round(3).to_string(index=False))
    n = N[N.index >= A1]
    w = n.nsmallest(20)
    tag = lambda d: "・".join(nm for nm, h in over.items() if h[list(N.index).index(d)]) or "なし"          # noqa: E731
    W = pd.DataFrame(dict(売る日=w.index, 買う日=[buy[list(N.index).index(d)] for d in w.index], もうけ=100 * w.to_numpy(), またいだ発表=[tag(d) for d in w.index]))
    W.round(3).to_csv(os.path.join(OUT, "worst.csv"), index=False)
    print(W.round(2).to_string(index=False))
    bad, share = int((W.またいだ発表 != "なし").sum()), every[N.index >= A1].mean()
    m = {k: T[(T.もの == k) & (T.期間 == "2019〜26年")].iloc[0] for k in T.もの}
    us = [m["夜の株・" + k] for k in over]
    U = [("1. 3つの発表の夜とも、0.05%引いてもプラス", all(u.平均 - .05 > 0 for u in us), "・".join(f"{u.もの[4:]} {u.平均:+.3f}%" for u in us)),
         ("2. 夜の株に「休む理由がある」発表がない", not any(rest[k] for k in over), "、".join(f"{k} {'ある' if rest[k] else 'ない'}" for k in over)),
         ("3. 発表の夜のゆれは、ほかの夜の1.5倍まで", all(u.ゆれの倍率 <= 1.5 for u in us), "・".join(f"{u.ゆれの倍率:.2f}" for u in us)),
         ("4. 日銀の日の昼の株がプラスで、休む理由がない", bool(m["昼の株・日銀"].平均 > 0 and not rest["日銀"]), f"{m['昼の株・日銀'].平均:+.3f}%（休む理由 {'ある' if rest['日銀'] else 'ない'}）"),
         ("5. いちばん悪い20晩のうち、発表の夜は5晩まで", bad <= 5, f"{bad}晩（発表の夜は全部の{100 * share:.0f}%）")]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U:
        print("○" if u[1] else "×", u[0], "：", u[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
