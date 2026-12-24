#!/usr/bin/env python3
"""オススメの形（RB2-BE-1）を、米国の大きな発表の日に休むべきか（第29部、2026-12-24）。計画書 research/event_days.md。

使い方：python3 -I -W ignore project/tools/ev_lab.py <ドル円の時間足> check        日付の確かめ（成績は出さない）
        python3 -I -W ignore project/tools/ev_lab.py <cache_bw> run              本番
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "event_days")
r4 = lambda x, n=3: round(float(x) + 0.0, n)                             # noqa: E731
D0, D1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-12-01")
CPI0 = """2019-01-11 2019-02-13 2019-03-12 2019-04-10 2019-05-10 2019-06-12 2019-07-11 2019-08-13 2019-09-12 2019-10-10 2019-11-13 2019-12-11
2020-01-14 2020-02-13 2020-03-11 2020-04-10 2020-05-12 2020-06-10 2020-07-14 2020-08-12 2020-09-11 2020-10-13 2020-11-12 2020-12-10""".split()
FOMC0 = "2015-09-17 2015-10-28 2015-12-16 2016-01-27 2016-03-16 2016-04-27 2016-06-15 2016-07-27 2016-09-21 2016-11-02 2016-12-14 2017-02-01 2017-03-15 2017-05-03 2017-06-14 2017-07-26".split()


def nfp(a="2015-08", b="2026-11"):
    """12日を含む週（日〜土）の後の、3回目の金曜。1月は3日までなら1週あと、7月4日の休みは前の日"""
    out = []
    for p in pd.period_range(a, b, freq="M"):
        w = (p - 1).to_timestamp() + pd.Timedelta(days=11)
        d = w + pd.Timedelta(days=(5 - w.dayofweek) % 7) + pd.Timedelta(days=20)
        if d.month == 1 and d.day <= 3:
            d += pd.Timedelta(days=7)
        if d.month == 7 and d.day in (3, 4):
            d = pd.Timestamp(d.year, 7, 2 if d.day == 3 else 3)
        out.append(d)
    fix = {"2025-10-03": None, "2025-11-07": "2025-11-20", "2025-12-05": "2025-12-16", "2026-02-06": "2026-02-11"}      # 政府閉鎖でずれた回
    return [pd.Timestamp(fix.get(str(d.date()), d)) for d in out if fix.get(str(d.date()), d) is not None]


def events():
    sys.argv = [sys.argv[0], "x", "x", "x"]
    import ff_lab as FF
    src = open(os.path.join(HERE, "y3_lab.py"), encoding="utf-8").read()
    cpi = re.search(r'CPI = """(.*?)"""', src, re.S).group(1).split()
    f = [pd.Timestamp(x) for x in FOMC0] + [x for x in FF.fomc() if x > pd.Timestamp("2017-07-26")]
    return {"FOMC": sorted(set(f)), "雇用統計": nfp(), "CPI": [pd.Timestamp(x) for x in CPI0 + cpi if x < "2026-12-01"]}


def tval(v):
    return v.mean() / v.std(ddof=1) * np.sqrt(len(v))


def check():
    p = CACHE
    E = events()
    import glob
    import lzma
    import gt_lab as G
    t, v = [], []
    for f in sorted(glob.glob(os.path.join(p, "USDJPY_*.bi5"))):
        a = np.frombuffer(lzma.decompress(open(f, "rb").read()), G.DT)
        a = a[a["v"] > 0]
        t.append(pd.Timestamp(f[-11:-4] + "-01") + pd.to_timedelta(a["t"].astype(np.int64), unit="s"))
        v.append((a["h"].astype(float) - a["l"]) / a["o"])
    R = pd.Series(np.concatenate(v), index=pd.DatetimeIndex(np.concatenate(t)).tz_localize("UTC").tz_convert("America/New_York"))
    for nm, hh in (("FOMC", 14), ("雇用統計", 8), ("CPI", 8)):
        S = R[R.index.hour == hh]
        S.index = S.index.tz_localize(None).normalize()
        hit, no = 0, []
        L = [d for d in E[nm] if D0 <= d < D1]
        for d in L:
            z = S[(S.index >= d - pd.Timedelta(days=12)) & (S.index <= d + pd.Timedelta(days=12))]
            z = z[~z.index.isin([x for v in E.values() for x in v])]
            ok = d in S.index and S[d] > 1.3 * z.median()
            hit += ok
            if not ok:
                no.append(str(d.date()))
        print(nm, len(L), "回、発表の時間の足がふだんの1.3倍より大きい日", hit, "　そうでない日", " ".join(no))


def run():
    E = events()
    sys.argv = ["x", CACHE]
    import od_lab as O
    os.makedirs(OUT, exist_ok=True)
    O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
    O.SW.PRECISE["on"] = True
    cost = dict(O.V.COST)
    S = {h: O.TL.Session(CACHE, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), cost) for h in (0, 12)}
    T = O.form_rows(S, CACHE, (0, 12), cost, ("遅れなし", 0, 0, "-"))
    x = O.months(T, "R")
    st = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                   # noqa: E731
    print("2019年からの安定度", r4(st(x)), "（前の数字 1.475）、取引", int(T.trade.sum()))
    assert abs(st(x) - 1.475) < 0.001
    T = T[T.trade].reset_index(drop=True)
    old = pd.read_csv(os.path.join(HERE, "..", "research", "old_breakout", "trades.csv"), parse_dates=["日"])
    rng, rows = np.random.default_rng(29), []
    day = T.d.dt.normalize()
    byday = {d: g.R.to_numpy() for d, g in T.groupby(day)}
    alld = pd.date_range(D0, D1 - pd.Timedelta(days=1))
    used = {d for v in E.values() for d in v}
    for nm in ("FOMC", "雇用統計", "CPI"):
        L = [d for d in E[nm] if D0 <= d < D1]
        k = day.isin(L)
        a, b = T.R[k], T.R[~day.isin(list(used))]
        pool = {d: [q for q in alld[(alld.year == d.year) & (alld.dayofweek == d.dayofweek)] if q not in used] for d in L}
        M = []
        for _ in range(2000):
            v = [byday[q] for q in (pool[d][rng.integers(len(pool[d]))] for d in L) if q in byday]
            M.append(np.concatenate(v).mean())
        lo, md, up = np.quantile(M, [.05, .5, .95])
        h1, h2 = T.d < "2023-01-01", T.d >= "2023-01-01"
        both = T.R[k & h1].mean() < b[h1].mean() and T.R[k & h2].mean() < b[h2].mean()
        o = old[old["日"].isin(E[nm])].R
        rest = a.mean() < lo and both
        x0 = O.months(T.assign(R=T.R.where(~k, 0.0)), "R")
        rows.append(dict(発表=nm, 日数=len(L), 取引=int(k.sum()), 一回の平均R=r4(a.mean()), t値=r4(tval(a), 2), 勝率=r4(100 * (a > 0).mean(), 1), 一番の負けR=r4(a.min(), 2), ほかの日の平均R=r4(b.mean()), でたらめの真ん中=r4(md), 下から5パーセント=r4(lo), 上から5パーセント=r4(up),
                         下からの位置=r4(100 * np.mean(np.array(M) < a.mean()), 1), 二〇二二年まで=r4(T.R[k & h1].mean()), 二〇二三年から=r4(T.R[k & h2].mean()), 見ていない年の回数=len(o), 見ていない年の平均R=r4(o.mean()) if len(o) else "",
                         休んだ時の安定度=r4(st(x0), 2), 休んだ時の合計パーセント=r4(x0.sum(), 1), 答え="休む候補" if rest else "休む理由はない"))
        print({k_: v_ for k_, v_ in rows[-1].items()})
    print("休まない時の安定度", r4(st(x), 2), "合計", r4(x.sum(), 1), "%　ほかの日", len(b), "回")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "main.csv"), index=False)


if __name__ == "__main__":
    CACHE, cmd = sys.argv[1], sys.argv[2]
    dict(check=check, run=run)[cmd]()
