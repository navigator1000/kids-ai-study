"""本人が Vantage のアプリで見た買値と売値（research/spread_obs.csv）から、往復のコストを出す。

往復のコスト＝（買値−売値）÷真ん中の値段。銘柄ごとに、見た回数ぶんの平均をとる。
スクリーンショットをもらったら spread_obs.csv に1銘柄1行で足し、ランキングを計算し直す（README の「手法ランキング」）。
python3 -I project/tools/spread_obs.py    # 見た値の一覧と、銘柄ごとの平均を出す
"""
import os

import pandas as pd

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "spread_obs.csv")
COINS = ("BTC", "ETH", "SOL")


def table():
    d = pd.read_csv(PATH, dtype={"時刻（日本時間）": str})
    d["差（ドル）"] = d["買値"] - d["売値"]
    d["往復コスト%"] = 100 * d["差（ドル）"] / ((d["買値"] + d["売値"]) / 2)
    return d


def observed(coins=COINS):
    """銘柄ごとの往復コスト（割合。0.0017＝0.17%）。BNB など、ランキングに使わない銘柄は coins で指定する。"""
    g = table().groupby("銘柄")["往復コスト%"].mean()
    return {a: float(g[a]) / 100 for a in coins}


def describe():
    d = table()
    g = d.groupby("銘柄")["往復コスト%"].agg(["mean", "count"])
    parts = [f"{a} {g.loc[a, 'mean']:.3f}%（{int(g.loc[a, 'count'])}回）" for a in COINS]
    return "・".join(parts) + "。Vantage のアプリで見た買値と売値の差の平均（往復）"


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(table().round(4).to_string(index=False))
    print(describe())
    d = table()
    d["曜日"] = pd.to_datetime(d["日付"]).dt.dayofweek.map(lambda x: "土日" if x >= 5 else "平日")
    print(d.groupby(["銘柄", "曜日"])[["差（ドル）", "往復コスト%"]].agg(["mean", "min", "max", "count"]).round(4).to_string())
