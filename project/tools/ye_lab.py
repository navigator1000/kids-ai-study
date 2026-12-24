#!/usr/bin/env python3
"""年末年始（12月24日〜1月3日）もオススメの形（RB2-BE-1）を回してよいか（第24部、2026-12-24）。計画書 research/year_end.md。

使い方：python3 -I -W ignore project/tools/ye_lab.py <cache_bw>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import od_lab as O  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "year_end")
r4 = lambda x, n=3: round(float(x), n)                 # noqa: E731


def holiday(d):
    return ((d.dt.month == 12) & (d.dt.day >= 24)) | ((d.dt.month == 1) & (d.dt.day <= 3))


def tval(v):
    return v.mean() / v.std(ddof=1) * np.sqrt(len(v))


def main():
    os.makedirs(OUT, exist_ok=True)
    cache = sys.argv[1]
    O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
    O.SW.PRECISE["on"] = True
    cost = dict(O.V.COST)
    S = {h: O.TL.Session(cache, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), cost) for h in (0, 12)}
    T = O.form_rows(S, cache, (0, 12), cost, ("遅れなし", 0, 0, "-"))
    st = O.V.stab(O.months(T, "R")) if hasattr(O.V, "stab") else np.nan
    x = O.months(T, "R")
    print("2019年からの安定度", r4(x.mean() / x.std(ddof=1) * 12 ** .5), st, "（前の数字 1.475）、取引", int(T.trade.sum()))
    T = T[T.trade].reset_index(drop=True)
    T["一回の費用R"] = T.R - T.R2                      # 費用1倍ぶんの R
    T["休み"] = holiday(T.d)
    old = pd.read_csv(os.path.join(HERE, "..", "research", "old_breakout", "trades.csv"), parse_dates=["日"])
    old["休み"] = holiday(old["日"])
    rows = []
    for nm, z in (("年末年始", T[T["休み"]]), ("ほかの日", T[~T["休み"]])):
        rows.append(dict(期間="2019〜2026年", 組=nm, 回数=len(z), 一回の平均R=r4(z.R.mean()), t値=r4(tval(z.R), 2), 勝率=r4(100 * (z.R > 0).mean(), 1), 一番の負けR=r4(z.R.min(), 2), 費用3倍=r4((z.R - 2 * z["一回の費用R"]).mean()), 費用5倍=r4((z.R - 4 * z["一回の費用R"]).mean())))
    for nm, z in (("年末年始", old[old["休み"]]), ("ほかの日", old[~old["休み"]])):
        rows.append(dict(期間="2015〜2017年", 組=nm, 回数=len(z), 一回の平均R=r4(z.R.mean()), t値=r4(tval(z.R), 2), 勝率=r4(100 * (z.R > 0).mean(), 1), 一番の負けR=r4(z.R.min(), 2)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    # でたらめ：年末年始の代わりに、年ごとに11日間をでたらめに選ぶ
    H = T[T["休み"]]
    H = H.assign(冬=np.where(H.d.dt.month == 12, H.d.dt.year, H.d.dt.year - 1))
    Y = [dict(冬=f"{y}〜{y + 1}年", 回数=len(z), 合計パーセント=r4((z.R * 0.5).sum(), 2)) for y, z in H.groupby("冬")]
    pd.DataFrame(Y).to_csv(os.path.join(OUT, "winters.csv"), index=False)
    print(pd.DataFrame(Y).T.to_string(header=False))
    rng, day = np.random.default_rng(24), (T.d - pd.Timestamp("2019-01-01")).dt.days.to_numpy()
    R, N, base = T.R.to_numpy(), 2000, (O.D1 - O.D0).days
    M, K = [], []
    for _ in range(N):
        k = np.zeros(len(T), bool)
        for y in range(8):
            a = int(rng.integers(365 * y, min(365 * (y + 1), base) - 11))
            k |= (day >= a) & (day < a + 11)
        M.append(R[k].mean()); K.append(k.sum())
    M, me = np.array(M), H.R.mean()
    lo, up = np.quantile(M, [.05, .95])
    print(f"でたらめ2,000組：真ん中 {np.median(M):+.3f}R、下から5% {lo:+.3f}R、上から5% {up:+.3f}R（平均{np.mean(K):.0f}回）。年末年始 {me:+.3f}R は下から {100 * (M < me).mean():.0f}% の所 → ", "休む" if me < lo else "休む理由はない")
    pd.DataFrame([dict(年末年始=r4(me), でたらめの真ん中=r4(np.median(M)), 下から5パーセント=r4(lo), 上から5パーセント=r4(up), 下からの位置パーセント=r4(100 * (M < me).mean(), 1), 答え="休む" if me < lo else "休む理由はない")]).to_csv(os.path.join(OUT, "random.csv"), index=False)
    x0 = O.months(T.assign(R=T.R.where(~T["休み"], 0.0)), "R")
    print(f"休んだ時の安定度 {x0.mean() / x0.std(ddof=1) * 12 ** .5:.2f}（休まない {x.mean() / x.std(ddof=1) * 12 ** .5:.2f}）、合計 {x0.sum():.1f}%（休まない {x.sum():.1f}%）")


if __name__ == "__main__":
    main()
