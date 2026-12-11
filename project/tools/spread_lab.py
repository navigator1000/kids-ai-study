#!/usr/bin/env python3
"""Vantage で見た実際のスプレッドで、12個と毎年選び直す形がどうなるかを確かめる（結果は project/research/spread_check.md・spread_check/）。
スプレッドは本人が Vantage のアプリで見た値（2026-12-11）：ETH 買1453.11・売1450.65（2.46ドル）、SOL 買58.37・売57.83（0.54ドル）。
往復のコスト＝スプレッド÷真ん中の値段（ETH 0.169%・SOL 0.929%）。これまでの想定は BTC・ETH 0.05%、SOL 0.10%。BTC は見ていないので、
想定のまま（0.05%）と、ETH と同じ割合（0.169%）の2通りにする。
使い方: python3 -I project/tools/spread_lab.py <キャッシュ> pf12   12個（固定した12個・選び直す12個の作り方）をスプレッドを変えて計算
        python3 -I project/tools/spread_lab.py <キャッシュ> wf     毎年選び直す形を、実際のスプレッドで総当たりからやり直す
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "spread_check")
SNAP = {"ETH": (1453.11, 1450.65), "SOL": (58.37, 57.83)}
REAL = {k: (a - b) / ((a + b) / 2) for k, (a, b) in SNAP.items()}
OLD = {"BTC": 0.0005, "ETH": 0.0005, "SOL": 0.0010}


def _pf(R):
    R = np.asarray(R, float)
    return float(R[R > 0].sum() / -R[R < 0].sum()) if (R < 0).any() else np.nan


def pf12(cache):
    import pf12_wf_lab as PW
    os.makedirs(OUT, exist_ok=True)
    t = pd.read_csv(os.path.join(RES, "pf12_run_trades.csv"))
    pr = t["入った値段"] / t["ATR"]
    mon = pd.to_datetime(t["決済の時刻（日本時間）"]).dt.to_period("M")
    yrs = (pd.Timestamp("2026-11-25") - pd.Timestamp("2021-01-01")).days / 365.25
    with open(os.path.join(PW.work(cache), "trades.pkl"), "rb") as f:
        h = pickle.load(f)["trades"]
    h = h[h.run == 0]
    rows = []
    for eth in (0.0005, 0.001, 0.0015, REAL["ETH"]):
        for sol in (0.001, 0.002, 0.003, 0.005, REAL["SOL"]):
            c = t["銘柄"].map({"ETH": eth, "SOL": sol})
            R = t["R（コスト・スワップ込み）"] - (c - t["銘柄"].map(OLD)) * pr
            m = R.groupby(mon).sum() * 0.5
            mult = h.coin.map({"ETH": eth / OLD["ETH"], "SOL": sol / OLD["SOL"]})
            hh = h.assign(R=h.R - (mult - 1) * (h.R - h.R2))
            s = PW.summ(PW.monthly(hh), hh)
            rows.append({"ETHの往復%": round(eth * 100, 3), "SOLの往復%": round(sol * 100, 3),
                         "固定した12個のPF": _pf(R), "固定した12個の年のR": R.sum() / yrs, "固定した12個の安定度": PW.stab(m),
                         "ETHだけのPF": _pf(R[t["銘柄"] == "ETH"]), "SOLだけのPF": _pf(R[t["銘柄"] == "SOL"]),
                         "選び直す12個の作り方のPF": s["PF"], "選び直す12個の作り方の年のR": s["年のR"], "選び直す12個の作り方の安定度": s["安定度"]})
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "pf12_spread.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D.round(2).to_string())
    # 番号ごと（実際のスプレッド）
    c = t["銘柄"].map(REAL)
    t["R実際"] = t["R（コスト・スワップ込み）"] - (c - t["銘柄"].map(OLD)) * pr
    E = t.groupby(["番号", "銘柄"]).agg(回数=("R実際", "size"), 想定のPF=("R（コスト・スワップ込み）", _pf), 実際のPF=("R実際", _pf),
                                        一回のスプレッドのR=("ATR", lambda a: float((c[a.index] * pr[a.index]).mean()))).reset_index()
    E.to_csv(os.path.join(OUT, "pf12_each.csv"), index=False)
    print(E.round(3).to_string())


def wf(cache):
    import chart_lab as CL
    import wf_lab as WL
    os.makedirs(OUT, exist_ok=True)
    base = WL.OUT
    scen = {"想定（BTC・ETH 0.05%、SOL 0.10%）": None,
            "実際（ETH 0.169%・SOL 0.929%、BTCは想定のまま0.05%）": dict(BTC=0.0005, **REAL),
            "実際（ETH・SOL・BTCとも、ETHと同じ割合0.169%のBTC）": dict(BTC=REAL["ETH"], **REAL)}
    coinsets = {"3銘柄": ("BTC", "ETH", "SOL"), "BTCとETH": ("BTC", "ETH"), "BTCだけ": ("BTC",), "ETHだけ": ("ETH",)}
    rows, picks = [], []
    for i, (nm, cost) in enumerate(scen.items()):
        if cost is None:
            WL.OUT = base
        else:
            WL.OUT = os.path.join(base, f"spread{i}")
            CL.COST.update(cost)
            WL.grid("1", "0")
        G, M = WL.load("grid")
        for cs, coins in coinsets.items():
            if cost is not None and cs == "BTCだけ" and i == 2 and False:
                continue
            k = G["sym"].isin(coins).to_numpy()
            g = WL.basket(G[k], M[k])
            z = g.index.get_level_values(1)
            R = g.values[z == 0]
            keys = g.index.get_level_values(0)[z == 0]
            x, pk = WL.walk(R, 10)
            r = WL._row(x)
            m = pd.Series(x, pd.period_range("2019-01", periods=len(x), freq="M"))
            w = m[m.index >= pd.Period("2023-06", "M")]
            rows.append(dict(スプレッド=nm, 銘柄=cs, **r, 安定度_2023年6月から=float(w.mean() / w.std(ddof=1) * np.sqrt(12))))
            for b, top in pk.items():
                for t_ in top:
                    picks.append(dict(スプレッド=nm, 銘柄=cs, 年=2017 + b // 12, 設定=keys[t_]))
        CL.COST.update(OLD)
    WL.OUT = base
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf_spread.csv"), index=False)
    P = pd.DataFrame(picks)
    P["足"] = P["設定"].str.split("|").str[0]
    P.to_csv(os.path.join(OUT, "wf_spread_picks.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D.round(2).to_string())
    print(P[P["年"] >= 2021].groupby(["スプレッド", "銘柄"])["足"].value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    {"pf12": pf12, "wf": wf}[sys.argv[2]](sys.argv[1])
