#!/usr/bin/env python3
"""先に書き残した一覧の答え合わせ（2026-12-27、結果が出る前に作った）。一覧の銘柄だけの値段を取り、本体の道具を使わない足し算と引き算だけで円を出す。

使い方
  python3 -I -W ignore project/tools/paper_check.py get <値段の置き場>          約1分。いつ回してもよい（まだ来ていない日は「まだ」と出る）
  python3 -I -W ignore project/tools/paper_check.py run <値段の置き場>          数秒
数え方（結果を見る前に決めた）
  夜の株：買う日の終値で買い、次の営業日の始値で売る。権利が落ちた配当は税引き前で足す。朝に寄らなかった銘柄は、その後の最初の始値で売る
  昼の株：12時30分の後の最初の値段（5分足の始値）で買い、その日の終値で売る。形 J は寄りで買い、引けで売る。値段が付かなかった銘柄は0円
  ドル円は9時54分に売って10時20分に買い戻す（3万通貨、費用0.6pips、逆に30pips 動いたら損切り）。ユーロドルはロンドンの11時に売って13時に買い戻す（1万通貨、費用0.7pips）。どちらも1分足の始値
  不動産投信も夜の株と同じ数え方。比べる元は TOPIX の投信（1306）の同じ時間の動き
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "research")
CMD, DIR = sys.argv[1], sys.argv[2]
OUT = os.path.join(R, "paper")
WEEK = ["2026-12-28", "2026-12-29", "2026-12-30"]                       # 12月25日の夜の一覧を週末版として使う日


def lists():
    """一覧をぜんぶ1つの表にする：試し・種類（夜・昼・朝から・投信）・買う日・銘柄・株数"""
    o = []
    a = pd.read_csv(os.path.join(R, "form_d_start", "live_list.csv"), dtype=str)
    o += [("形 " + r.形, "夜", r.買う日, r.銘柄, r.株数) for r in a.itertuples() if r.順位 <= "99"]
    a = pd.read_csv(os.path.join(R, "form_j_start", "list_1228.csv"), dtype=str)
    o += [("形 " + r.形, "朝から", r.売り買いする日, r.銘柄, r.株数) for r in a.itertuples()]
    a = pd.read_csv(os.path.join(R, "form_e_start", "list_2026-12-28.csv"), dtype=str)
    for r in a.itertuples():
        if r.種類 == "昼の株":
            o.append((f"形 {r.形}", "昼", r.買う日, r.銘柄, r.株数))
            o += [(f"形 {r.形} 週末版", "昼", d, r.銘柄, r.株数) for d in WEEK]
        elif r.種類 == "夜の株":
            ten = r.形 == "N・D"
            o.append((f"形 {r.形} 夕方版", "夜", r.買う日, r.銘柄, r.株数))
            o += [(f"形 {r.形} 週末版", "夜", d, r.銘柄, r.株数) for d in WEEK if not (ten and d == "2026-12-28" and r.銘柄 == "2938")]
    a = pd.read_csv(os.path.join(R, "form_r_start", "list_2026-12-25.csv"), dtype=str)
    o += [("形 R（投信2つ）", "夜", r.買う日, r.銘柄, r.口数) for r in a.itertuples() if r.順位 in "12"]
    a = pd.read_csv(os.path.join(R, "watch_list", "list_2026-12-28.csv"), dtype=str)
    for r in a[a.月1回版 == "◎"].itertuples():
        o += [("月1回版", "夜", d, r.銘柄, r.株数) for d in WEEK if not (d == "2026-12-28" and "12月" in str(r.配当の月))]
    T = pd.DataFrame(o, columns="試し 種類 買う日 銘柄 株数".split())
    return T.assign(株数=T.株数.astype(float))


def fetch(a):
    name, sym, q = a
    for w in (0, 2, 6, 15):
        time.sleep(w)
        r = subprocess.run(["curl", "-s", "--compressed", "-m", "30", "-A", "Mozilla/5.0", f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?{q}"], capture_output=True).stdout
        try:
            x = json.loads(r)["chart"]["result"][0]
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        with open(os.path.join(DIR, name + ".json"), "w") as f:
            json.dump(x, f)
        return 1
    return 0


def read(name):
    p = os.path.join(DIR, name + ".json")
    if not os.path.exists(p):
        return None, {}
    x = json.load(open(p))
    if "timestamp" not in x:
        return None, {}
    q = x["indicators"]["quote"][0]
    t = pd.to_datetime(np.array(x["timestamp"]) + 32400, unit="s")       # 日本時間
    v = pd.DataFrame({k: np.array([np.nan if z is None else z for z in q[k]], float) for k in ("open", "close", "volume")}, index=t)
    return v, x


def main():
    T = lists()
    code = sorted(set(T.銘柄)) + ["1306"]
    if CMD == "get":
        os.makedirs(DIR, exist_ok=True)
        job = [(f"d_{c}", c + ".T", "range=3mo&interval=1d&events=div%2Csplit") for c in code] + [(f"m_{c}", c + ".T", "range=1mo&interval=5m") for c in sorted(set(T[T.種類 == "昼"].銘柄)) + ["1306"]]
        job += [("usdjpy", "JPY=X", "range=7d&interval=1m"), ("eurusd", "EURUSD=X", "range=7d&interval=1m")]
        with ThreadPoolExecutor(6) as p:
            print(f"取れた {sum(p.map(fetch, job))}／{len(job)}")
        return
    D, M, V = {}, {}, {}
    for c in code:
        v, x = read("d_" + c)
        if v is None:
            continue
        v.index = v.index.strftime("%Y-%m-%d")
        v = v[~v.index.duplicated(keep="last")]
        v.loc[~(v.volume > 0), ["open", "close"]] = np.nan
        D[c] = v
        ev = x.get("events", {})
        V[c] = {str(pd.to_datetime(int(z["date"]) + 32400, unit="s"))[:10]: z["amount"] for z in ev.get("dividends", {}).values()}
        if ev.get("splits"):
            print("分割があった銘柄（手で確かめる）", c, ev["splits"])
        m, _ = read("m_" + c)
        if m is not None:
            m = m[(m.index.strftime("%H:%M") >= "12:30") & (m.volume > 0) & m.open.notna()]
            M[c] = m.groupby(m.index.strftime("%Y-%m-%d")).open.first()

    def one(kind, day, c):
        """1株の買った値段・売った値段・足す配当"""
        d = D.get(c)
        if d is None or day not in d.index:
            return np.nan, np.nan, 0.
        if kind == "夜":
            later = d.loc[day:].iloc[1:]
            sell = later.open.dropna()
            return d.at[day, "close"], (sell.iloc[0] if len(sell) else np.nan), sum(a for k, a in V[c].items() if len(sell) and day < k <= sell.index[0])
        return (M.get(c, pd.Series(dtype=float)).get(day, np.nan) if kind == "昼" else d.at[day, "open"]), d.at[day, "close"], 0.

    P = pd.DataFrame([one(r.種類, r.買う日, r.銘柄) for r in T.itertuples()], columns="買値 売値 配当".split())
    T = pd.concat([T, P], axis=1)
    T["円"] = T.株数 * (T.売値 - T.買値 + T.配当)
    T["成績"] = 100 * ((T.売値 + T.配当) / T.買値 - 1)
    top = {(k, d): one(k, d, "1306") for k, d in {(r.種類, r.買う日) for r in T.itertuples()}}
    T["TOPIX"] = [100 * ((b + e) / a - 1) for a, b, e in (top[(r.種類, r.買う日)] for r in T.itertuples())]
    os.makedirs(OUT, exist_ok=True)
    T.round(3).to_csv(os.path.join(OUT, "stocks.csv"), index=False)
    g = T.groupby(["買う日", "試し", "種類"], sort=True)
    S = g.agg(銘柄の数=("銘柄", "size"), 値段がある=("円", "count"), 円=("円", lambda x: x.sum(min_count=1)), 使ったお金=("買値", lambda x: (x * T.loc[x.index, "株数"]).sum(min_count=1)), 平均=("成績", "mean"), TOPIX=("TOPIX", "first")).reset_index()
    fx = []
    jp, eu = read("usdjpy")[0], read("eurusd")[0]
    for day in ("2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"):
        for nm, m, a, b, n, cost, yen, stop in (("ドル円（3万通貨）", jp, "09:54", "10:20", 30_000, .006, 1., .30), ("ユーロドル（1万通貨）", eu, "20:00", "22:00", 10_000, .00007, None, np.inf)):
            if m is None or (nm[0] == "ド" and day != "2026-12-30"):
                continue
            w = m.loc[f"{day} {a}":f"{day} {b}"].open.dropna()
            done = len(w) and w.index[-1].strftime("%H:%M") >= b and w.index[0].strftime("%H:%M") <= a[:4] + "9"
            if not done:
                fx.append(dict(買う日=day, 試し=nm, 種類="為替", 銘柄の数=1, 値段がある=0))
                continue
            hit = w[w - w.iloc[0] >= stop]
            out = hit.iloc[0] if len(hit) else w.iloc[-1]
            rate = yen or jp.open.dropna().asof(pd.Timestamp(f"{day} {b}"))
            fx.append(dict(買う日=day, 試し=nm, 種類="為替", 銘柄の数=1, 値段がある=1, 円=n * (w.iloc[0] - out - cost) * rate, 平均=100 * (1 - out / w.iloc[0])))
    S = pd.concat([S, pd.DataFrame(fx)], ignore_index=True)
    S.round(3).to_csv(os.path.join(OUT, "days.csv"), index=False)
    print(S.assign(円=S.円.round(), 使ったお金=S.使ったお金.round()).round(3).to_string(index=False))


main()
