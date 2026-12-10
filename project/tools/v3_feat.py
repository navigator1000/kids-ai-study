#!/usr/bin/env python3
"""第3の網羅探し・新しいデータ（VC）。explore3.md の「VC」。

使い方: python3 -I project/tools/v3_feat.py <研究のキャッシュ> <ALFREDのCSVのフォルダ>

VC01 予想の値動きと実際の値動きの差（VRP＝DVOL−30日の実現ボラ）の向き：
     毎日UTC0時の値を過去1年の順位にし、上下2割で次の1日（または7日）買い・売り。ETH・BTCそれぞれ（ETHはETHのDVOL）。
VC03 米国のお金の量（FRBの資産−財務省の口座−リバースレポ）：木曜（米国）に出る水曜の値を、金曜UTC0時から使う。
     4週・13週の増減がプラスの週だけBTC・ETHを1週間買う。いつも買う形と比べる（買いのスワップ年30%を引く）。
VC04 資金調達の時刻（UTC0・8・16時）のまわりの動き：前の回の資金調達率が過去30日の上位2割・下位2割の時に、
     時刻の前1時間・後1時間・後4時間の値動きの平均を見る。
コストは往復 ETH・BTC 0.05%。前半（〜2023年）・後半（2024年〜2026年11月）。
"""
import os
import sys

import numpy as np
import pandas as pd

D0, D1, D2 = pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-01")
COST = 0.0005


def read(cache, name):
    df = pd.read_csv(os.path.join(cache, name))
    tcol = "t" if "t" in df.columns else "time"
    df[tcol] = pd.to_datetime(df[tcol])
    return df.set_index(tcol).sort_index()


def sr_of(x):
    x = x.dropna()
    m = x.groupby(x.index.to_period("M")).sum()
    return m.mean() / m.std() * np.sqrt(12) if len(m) > 3 and m.std() > 0 else np.nan


def show(name, pnl):
    f, b = pnl[(pnl.index >= D0) & (pnl.index < D1)], pnl[(pnl.index >= D1) & (pnl.index < D2)]
    print(f"  {name:<44} 前半 {f.sum() / max(1, (D1 - D0).days) * 365 * 100:+6.1f}%/年 安定度{sr_of(f):+.2f}（{(f != 0).sum()}回）"
          f"｜後半 {b.sum() / max(1, (D2 - D1).days) * 365 * 100:+6.1f}%/年 安定度{sr_of(b):+.2f}（{(b != 0).sum()}回）")


def rank365(s):
    return s.rolling(365, min_periods=180).apply(lambda x: (x[:-1] < x[-1]).mean() if len(x) > 1 else np.nan, raw=True)


def vc01(cache):
    print("\n== VC01 予想の値動き−実際の値動き（VRP）の順位で、次の1日・7日")
    for a in ("ETH", "BTC"):
        h1 = read(cache, f"{a}_1h.csv")["close"]
        h5 = read(cache, f"{a}_5m.csv")["close"]
        c1 = pd.concat([h1, h5.resample("1h").last()]).sort_index()
        c1 = c1[~c1.index.duplicated(keep="last")]
        dv = read(cache, f"{a}_dvol_1h.csv")["close"]
        rv = np.log(c1).diff().rolling(24 * 30, min_periods=24 * 20).std() * np.sqrt(24 * 365) * 100
        day = pd.date_range("2021-04-01", "2026-11-30", freq="D")
        dvd = dv.reindex(day, method="ffill")                         # UTC0時に見えている値（その時刻の1時間足の始まり）
        rvd = rv.shift(1).reindex(day, method="ffill")
        vrp = dvd - rvd
        feats = {"VRP": rank365(vrp), "DVOLの水準": rank365(dvd), "DVOLの7日の変化": rank365(dvd - dvd.shift(7))}
        px = c1.shift(1).reindex(day, method="ffill")                 # UTC0時の値段（前の足の終値）
        for H in (1, 7):
            fwd = np.log(px.shift(-H) / px)
            for fname, rk in feats.items():
                q = pd.cut(rk, [0, .2, .4, .6, .8, 1.0], labels=False, include_lowest=True)
                fr = [fwd[(q == k) & (fwd.index < D1)].mean() * 100 for k in range(5)]
                bk = [fwd[(q == k) & (fwd.index >= D1)].mean() * 100 for k in range(5)]
                print(f"  {a} {fname}→次の{H}日（%）低→高  前半 " + " ".join(f"{v:+.2f}" for v in fr) + "｜後半 " + " ".join(f"{v:+.2f}" for v in bk))
        for fname, rk in feats.items():
            for sgn in (1, -1):
                pos = np.where(rk >= 0.8, sgn, np.where(rk <= 0.2, -sgn, 0))
                r1 = np.log(px.shift(-1) / px)
                pnl = pd.Series(pos * r1 - (pos != 0) * COST, index=day).fillna(0)
                pnl = pnl - (pos > 0) * 0.30 / 365
                show(f"{a} {fname}の上2割で{'買い' if sgn > 0 else '売り'}・下2割で逆（1日）", pnl)


def vc03(cache, adir):
    print("\n== VC03 米国のお金の量（FRBの資産−財務省の口座−リバースレポ）の増減で、BTC・ETHを1週間買う")
    rd = lambda n: pd.read_csv(os.path.join(adir, f"{n}.csv"), parse_dates=["observation_date"], index_col="observation_date").iloc[:, 0]  # noqa: E731
    walcl, tga, rrp = rd("WALCL"), rd("WTREGEN"), rd("RRPONTSYD")
    wed = walcl.index
    net = walcl - tga.reindex(wed, method="ffill") - rrp.reindex(wed, method="ffill") * 1000
    avail = pd.Series(net.values, index=wed + pd.Timedelta(days=2))   # 水曜の値は木曜の夕方（米国）に出る→金曜UTC0時から使う
    for a in ("BTC", "ETH"):
        c = read(cache, f"{a}.csv")["close"] if os.path.exists(os.path.join(cache, f"{a}.csv")) else None
        if c is None:
            continue
        fri = pd.date_range("2021-01-01", "2026-11-27", freq="W-FRI")
        px = c.reindex(fri, method="ffill")
        fwd = np.log(px.shift(-1) / px)
        nv = avail.reindex(fri, method="ffill")
        bh = (fwd - 0.30 / 365 * 7).fillna(0)
        show(f"{a} いつも買う（比べる物差し）", bh)
        for L in (4, 13):
            up = (nv - nv.shift(L)) > 0
            pnl = (fwd - 0.30 / 365 * 7 - COST).where(up, 0).fillna(0)
            show(f"{a} お金の量が{L}週で増えた週だけ買う", pnl)
            dn = (fwd.where(~up, 0) * -1 - COST * (~up)).fillna(0)
            show(f"{a} {L}週で増えたら買い・減ったら売り", pnl + dn)


def vc04(cache):
    print("\n== VC04 資金調達の時刻（UTC0・8・16時）のまわりの値動き（%）。前の回の率の30日の順位で分ける")
    for a in ("BTC", "ETH"):
        fr = read(cache, f"{a}_funding.csv")["rate"]
        c5 = read(cache, f"{a}_5m.csv")["close"]
        T = fr.index[(fr.index >= D0) & (fr.index < D2)]
        prev = fr.shift(1)                                           # 前の回（8時間前）に払った率＝その時刻の前にわかっている
        rk = prev.rolling(90, min_periods=60).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
        px = c5.reindex(T.union(T - pd.Timedelta(hours=1)).union(T + pd.Timedelta(hours=1)).union(T + pd.Timedelta(hours=4)), method="ffill")
        pre = np.log(px.reindex(T).values / px.reindex(T - pd.Timedelta(hours=1)).values) * 100
        post1 = np.log(px.reindex(T + pd.Timedelta(hours=1)).values / px.reindex(T).values) * 100
        post4 = np.log(px.reindex(T + pd.Timedelta(hours=4)).values / px.reindex(T).values) * 100
        df = pd.DataFrame(dict(pre=pre, post1=post1, post4=post4, rk=rk.reindex(T).values, f=(T < D1)), index=T)
        for grp, m in (("上位2割", df.rk >= 0.8), ("下位2割", df.rk <= 0.2), ("全部", df.rk.notna())):
            x = df[m]
            print(f"  {a} {grp:<5} 前1時間 前半{x[x.f].pre.mean():+.3f} 後半{x[~x.f].pre.mean():+.3f}｜後1時間 前半{x[x.f].post1.mean():+.3f} 後半{x[~x.f].post1.mean():+.3f}"
                  f"｜後4時間 前半{x[x.f].post4.mean():+.3f} 後半{x[~x.f].post4.mean():+.3f}（{len(x)}回）")


if __name__ == "__main__":
    cache, adir = sys.argv[1], sys.argv[2]
    vc01(cache)
    vc03(cache, adir)
    vc04(cache)
