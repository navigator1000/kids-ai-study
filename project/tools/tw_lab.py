#!/usr/bin/env python3
"""金の柱は、どの商品で買うか（第271部、2026-12-27）。計画書 research/gold_which.md。

使い方：python3 -I -W ignore project/tools/tw_lab.py get <値段の置き場>
        python3 -I -W ignore project/tools/tw_lab.py run <値段の置き場>
"""
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "gold_which")
CMD, DIR = sys.argv[1:3]
FEE = {"1326": 0.40, "1328": 0.176, "1540": 0.44, "1672": 0.39, "314A": 0.22, "425A": 0.1775}      # 信託報酬（%、税込みの年率。手引きに書く前に公式の数字を確かめる）
BASE = ("GLD", "JPY=X")


def get():
    os.makedirs(DIR, exist_ok=True)
    for c in [k + ".T" for k in FEE] + list(BASE):
        u = f"https://query1.finance.yahoo.com/v8/finance/chart/{c}?period1=1420070400&period2=1798700000&interval=1d&events=div,splits"
        r = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        try:
            j = json.load(urllib.request.urlopen(r, timeout=30))["chart"]["result"][0]
            json.dump(j, open(os.path.join(DIR, c.replace("=", "_") + ".json"), "w"))
            print(c, len(j.get("timestamp", [])))
        except Exception as e:                                           # noqa: BLE001
            print(c, "取れない", e)


def load(c, tz):
    j = json.load(open(os.path.join(DIR, c.replace("=", "_") + ".json")))
    q = j["indicators"]["quote"][0]
    d = pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(tz).strftime("%Y-%m-%d")
    x = pd.DataFrame(dict(o=q["open"], c=q["close"], v=q["volume"]), index=d).dropna(subset=["o", "c"])
    return x[~x.index.duplicated(keep="last")]


def run():
    os.makedirs(OUT, exist_ok=True)
    G, J = load("GLD", "America/New_York").c, load("JPY=X", "Europe/London")
    tse = load("1326.T", "Asia/Tokyo").index
    # 東証の日 t の朝：t より前の、いちばん新しい米国の引け。ドル円は、その日の始まりの値段（Yahoo の日足はロンドン0時＝日本時間9時ごろから）
    fair = pd.Series(index=tse, dtype=float)
    gi, ji = np.array(G.index), np.array(J.index)
    for t in tse:
        a, b = np.searchsorted(gi, t) - 1, np.searchsorted(ji, t)
        if a >= 0 and b < len(ji) and ji[b] == t:
            fair[t] = G.iloc[a] * J.o.iloc[b]
    fair = fair.dropna()
    rows, P, C = [], {}, {}
    for c in FEE:
        f = os.path.join(DIR, c + ".T.json")
        if not os.path.exists(f):
            continue
        x = load(c + ".T", "Asia/Tokyo")
        x = x[x.v > 0]
        if len(x) < 100:                                                 # 1672 は、Yahoo に18日ぶんしかない
            print(c, "値段が", len(x), "日ぶんしかないので外す")
            continue
        r = (x.o / fair).dropna()
        j = json.load(open(f))                                           # 1328 は2026年10月末の50分割の前が、分割前の値段のまま入っている
        for e in (j.get("events", {}).get("splits") or {}).values():
            n = e["numerator"] / e["denominator"]
            r = r.where(r < 5 * r.iloc[-5:].median(), r / n)
        r = r[(r / r.rolling(5, min_periods=1).median() - 1).abs() < .15]  # 1日だけの値段のまちがいを外す
        w = 250 if len(r) > 400 else 60
        mid = r.rolling(w, min_periods=40).median().shift(1)
        p = (r / mid - 1).dropna()
        P[c], C[c] = p, r
        y = p[p.index >= "2025-12-26"]
        z = p[p.index >= "2019-01-01"]
        yr = r[r.index >= "2025-12-26"]
        rows.append(dict(商品=c, 日数=len(z), 信託報酬=FEE[c], 一口の値段=float(x.c.iloc[-1]), 終わりの日=x.index[-1], 十二か月で1_5パーセントの中=100 * (y.abs() <= .015).mean(), 十二か月のいちばん高い=100 * y.max(),
                         十二か月のいちばん低い=100 * y.min(), 二〇一九年から3パーセント超の日=100 * (z > .03).mean(), 二〇一九年からのいちばん高い=100 * z.max(), いま=100 * p.iloc[-1],
                         ゆっくりしたずれ1年=100 * (yr.iloc[-20:].median() / yr.iloc[:20].median() - 1) if len(yr) > 200 else np.nan, 売買代金の中央値_万円=float((x.c * x.v).iloc[-60:].median() / 1e4)))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    pd.DataFrame(P).round(5).to_csv(os.path.join(OUT, "premium.csv"))
    print(T.round(2).to_string(index=False))
    ok = T[T.一口の値段 <= 23000].copy()
    ok["k"] = ok.十二か月で1_5パーセントの中.round(1)
    pick = ok.sort_values(["k", "信託報酬"], ascending=[False, True]).iloc[0]
    p, r = P["1540"], C["1540"]
    z = p[(p > .03) & (p.index >= "2019-01-01")]
    later = []
    for d in z.index:
        i = r.index.get_loc(d)
        if i + 60 < len(r):
            later.append(dict(日=d, 割高=100 * p[d], その後60日=100 * (r.iloc[i + 60] / r.iloc[i] - 1)))
    Z = pd.DataFrame(later)
    if len(Z):
        Z.round(3).to_csv(os.path.join(OUT, "rich_1540.csv"), index=False)
        print("1540 が3%超の割高だった日", len(z), "、60日後まで追える日", len(Z), "、その後の取り損ね", Z.その後60日.mean().round(2), "%、年ごと", Z.groupby(Z.日.str[:4]).その後60日.agg(["size", "mean"]).round(2).to_dict("index"))
    m = Z.その後60日.mean() if len(Z) else np.nan
    U = [(f"1. すすめる商品（{pick.商品}）が、12か月の95%以上の日で±1.5%の中", bool(pick.十二か月で1_5パーセントの中 >= 95), f"{pick.十二か月で1_5パーセントの中:.1f}%"),
         ("2. 1540 を3%超の割高で買うと、60日で平均2%以上取り損ねる", bool(m <= -2), f"{m:+.2f}%（{len(Z)}日）"),
         ("3. いま、すすめる商品が±1.0%の中", bool(abs(pick.いま) <= 1), f"{pick.いま:+.2f}%")]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U:
        print("○" if u[1] else "×", u[0], "：", u[2])


if __name__ == "__main__":
    dict(get=get, run=run)[CMD]()
