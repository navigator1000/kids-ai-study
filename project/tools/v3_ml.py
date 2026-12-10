#!/usr/bin/env python3
"""第3の網羅探し・たくさんの銘柄をまとめて学ぶ機械学習（VB-ML）。explore3.md の「VB-ML」。

使い方: python3 -I project/tools/v3_ml.py <キャッシュ（v3）> <出力のフォルダ> [上位N=40]

・特徴は v3_univ.py と同じ（1時間足が閉じた時点まで）。銘柄の中のボラの順位も足す。
・当てる値は、次の1時間の始値から24時間後の始値までの値動き（日足のATRで割ったR、±3Rで切る）。
・年ごとに学び直す（その年の前の年末の2日前までのデータで学ぶ）。2022〜2026年を予想する。
・毎日UTC0時（日本9時）に、上位Nの銘柄の予想を並べ、上位1割を買い・下位1割を売り、24時間持つ。
  コストは往復 BTC・ETH 0.05%、ほか0.10%。買いのスワップ（年30%）も引く。
・ETH・SOLだけの向き：予想の大きさが学んだ期間の上位3割の時だけ、その向きに24時間。
"""
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_univ as VU  # noqa: E402

FEATS = ["s1", "s4", "s24", "brk24", "brk72", "brk168", "comp", "vs", "tbz", "iz", "bs1", "z24", "z168", "streak", "xs1", "xs24", "hod", "dow",
         "atrp", "xvol"]


def main(cache, out, N=40):
    t0 = time.time()
    F, _, names = VU.build(cache, N, K=0)
    df = pd.DataFrame({k: v for k, v in F.items()})
    df["xvol"] = df.groupby("t")["atrp"].rank(pct=True)
    df["yr"] = df["f24"] / df["atrp"]                   # 損益は切らない値で数える
    df["y"] = np.clip(df["yr"], -3, 3)
    df["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(df["day"], unit="D")
    df["swapR"] = 0.30 / 365 / df["atrp"]
    eth, sol = names.index("ETH"), names.index("SOL")
    print(f"表 {len(df):,}行（{time.time() - t0:.0f}秒）", flush=True)
    res, dirr, preds = [], [], []
    for Y in range(2022, 2027):
        cut = pd.Timestamp(f"{Y}-01-01")
        tr = df[(df.date < cut - pd.Timedelta(days=2)) & df.y.notna()]
        if len(tr) > 1_500_000:
            tr = tr.sample(1_500_000, random_state=Y)
        te = df[(df.date >= cut) & (df.date < pd.Timestamp(f"{Y + 1}-01-01")) & (df.date < pd.Timestamp("2026-12-01"))]
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=2000, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, random_state=Y)
        m.fit(tr[FEATS], tr["y"])
        p_tr = m.predict(tr[FEATS])
        thr = np.quantile(np.abs(p_tr), 0.7)
        te = te.assign(p=m.predict(te[FEATS]))
        ic = te.groupby("t").apply(lambda g: g["p"].corr(g["y"], method="spearman") if len(g) > 10 else np.nan).mean()
        d0 = te[te.hod == 0].copy()
        d0["rk"] = d0.groupby("t")["p"].rank(pct=True)
        net = d0["yr"] - d0["cost"]
        L = d0[d0.rk > 0.9].assign(r=lambda x: x["yr"] - x["cost"] - x["swapR"]).groupby("date")["r"].mean()
        S = d0[d0.rk <= 0.1].assign(r=lambda x: -x["yr"] - x["cost"]).groupby("date")["r"].mean()
        EW = d0.assign(r=net - d0["swapR"]).groupby("date")["r"].mean()
        LS = (L + S) / 2
        for nm, s in (("上位1割を買う", L), ("下位1割を売る", S), ("買いと売り（半分ずつ）", LS), ("全部を同じ重さで買う", EW)):
            mo = s.groupby(s.index.to_period("M")).sum()
            res.append(dict(year=Y, form=nm, meanR=s.mean(), yearR=s.sum(), sr=mo.mean() / mo.std() * np.sqrt(12) if mo.std() > 0 else np.nan, days=len(s)))
        btc = names.index("BTC")
        keep = d0[d0.coin.isin([eth, sol, btc])][["date", "coin", "p", "yr", "cost", "swapR"]].assign(thr=thr, year=Y)
        keep["coin"] = keep["coin"].map({eth: "ETH", sol: "SOL", btc: "BTC"})
        preds.append(keep)
        for coin, cname in ((eth, "ETH"), (sol, "SOL")):
            x = d0[(d0.coin == coin) & (np.abs(d0.p) >= thr)]
            r = np.sign(x.p) * x.yr - x.cost - (x.p > 0) * x.swapR
            dirr.append(dict(year=Y, coin=cname, n=len(r), meanR=r.mean() if len(r) else np.nan, yearR=r.sum()))
        print(f"{Y}：学び {len(tr):,}行・予想と結果の順位の相関（時刻ごとの平均）{ic:+.3f}（{time.time() - t0:.0f}秒）", flush=True)
    R = pd.DataFrame(res)
    DR = pd.DataFrame(dirr)
    R.to_csv(os.path.join(out, "ml_xs.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(out, "ml_pred.csv"), index=False)
    DR.to_csv(os.path.join(out, "ml_dir.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R.pivot(index="form", columns="year", values="yearR").round(1).to_string())
    print(R.pivot(index="form", columns="year", values="sr").round(2).to_string())
    print(DR.pivot(index="coin", columns="year", values="yearR").round(1).to_string())
    print(DR.pivot(index="coin", columns="year", values="n").to_string())



def check(out, n_perm=2000, seed=5):
    """ETH・SOL・BTC の向きの予想の確かめ：線の位置・買いだけ／売りだけ・でたらめな向きとの比べ・12個との関係。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from v3_breadth import pf12_monthly
    P = pd.read_csv(os.path.join(out, "ml_pred.csv"), parse_dates=["date"])
    rng = np.random.default_rng(seed)
    pm = pf12_monthly()
    rows = []
    for coin, g in P.groupby("coin"):
        for q in (0.0, 0.5, 0.7, 0.8, 0.9):
            # 線は「学びの期間の |予想| の q 点」。0.7 は保存した thr。ほかは年ごとの予想そのものの分布で代わりに決める（学びの期間に近い）
            if q == 0.7:
                x = g[np.abs(g.p) >= g.thr]
            elif q == 0.0:
                x = g
            else:
                x = g[np.abs(g.p) >= g.groupby("year")["p"].transform(lambda v: np.quantile(np.abs(v), q))]
            for side in ("両方", "買いだけ", "売りだけ"):
                y = x if side == "両方" else x[x.p > 0] if side == "買いだけ" else x[x.p < 0]
                r = np.sign(y.p) * y.yr - y.cost - (y.p > 0) * y.swapR
                yr = r.groupby(y.year).sum()
                mo = r.groupby(y.date.dt.to_period("M")).sum()
                f, b = mo[mo.index.year <= 2023], mo[mo.index.year >= 2024]
                # でたらめな向き（同じ日に、同じ買い・売りの数で向きを混ぜる）
                sg = np.sign(y.p.values)
                tot = []
                for _ in range(n_perm):
                    ss = rng.permutation(sg) if side == "両方" else sg
                    if side != "両方":
                        ss = sg * rng.choice([-1, 1], len(sg))
                    tot.append(np.sum(ss * y.yr.values - y.cost.values - (ss > 0) * y.swapR.values))
                tot = np.array(tot)
                row = dict(coin=coin, q=q, side=side, n=len(r), 年R=" ".join(f"{v:+.1f}" for v in yr.values),
                           合計R=r.sum(), でたらめの上位5パーセント=np.quantile(tot, 0.95), p値=(tot >= r.sum()).mean(),
                           前半安定=f.mean() / f.std() * np.sqrt(12) if f.std() > 0 else np.nan,
                           後半安定=b.mean() / b.std() * np.sqrt(12) if b.std() > 0 else np.nan)
                if q == 0.7 and side == "両方":
                    j = pd.concat([pm, mo * 0.5], axis=1, keys=["pf12", "new"]).dropna()
                    a12 = j["pf12"].mean() / j["pf12"].std() * np.sqrt(12)
                    ad = j["pf12"] + j["new"]
                    row.update(相関=j["pf12"].corr(j["new"]), 十二個=a12, 足すと=ad.mean() / ad.std() * np.sqrt(12))
                rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "ml_check.csv"), index=False)
    from registry import metrics_row, record
    for coin in ("ETH", "SOL"):
        g = P[(P.coin == coin) & (np.abs(P.p) >= P.thr)]
        r = (np.sign(g.p) * g.yr - g.cost - (g.p > 0) * g.swapR) * 0.5          # 1R＝資金の0.5%
        daily = r.groupby(g.date).sum().reindex(pd.date_range("2022-01-01", "2026-11-30"), fill_value=0.0)
        m = metrics_row(daily, float(len(g) / ((daily.index[-1] - daily.index[0]).days / 365.25)))
        t = T[(T.coin == coin) & (T.q == 0.7) & (T.side == "両方")].iloc[0]
        record(グループ="第3の網羅探し", 計画ID="VB-ML", 名前=f"40銘柄まとめての機械学習で{coin}の次の24時間の向きを予想（予想が大きい3割の日だけ、UTC0時に入る）",
               銘柄=coin, 時間足="1時間足（1日1回）", 期間=m["期間"], コストの前提=f"Vantage CFD（{coin}往復{'0.05' if coin == 'ETH' else '0.10'}%）・買いのスワップ年30%",
               **{k: v for k, v in m.items() if k != "期間"},
               メモ=(f"年ごとに学び直し（2022〜2026は学びに使っていない年）。年ごとのR {t['年R']}。でたらめな向きと比べた p={t['p値']:.2f}。"
                    f"安定度 2022〜2023 {t['前半安定']:.2f}・2024〜2026 {t['後半安定']:.2f}。12個との月の相関{t['相関']:+.2f}（足すと安定度{t['十二個']:.2f}→{t['足すと']:.2f}）"))
        print(coin, m)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))

if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(sys.argv[2])
    else:
        main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 40)
