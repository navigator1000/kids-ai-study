#!/usr/bin/env python3
"""形 D・D5 の「きょう買う銘柄」を、何もない所から作る（第165部の後、2026-12-25）。大きな途中のファイルは要らない。

必要なもの：research/form_d_start/model_<年>.npz（式）と codes.txt（銘柄の番号）。値段は Yahoo の日足を2年ぶん取り直す。31の数字は recount_mix.py・recount_learn.py（数え直しの道具）で作る。
使い方
  python3 -I -W ignore project/tools/form_d_list.py get    <値段の置き場> [<取る年数>]              朝9時20分より後に回す（始値が要る）
  python3 -I -W ignore project/tools/form_d_list.py today  <値段の置き場> <式の npz> [<何日前から>] [<書き出す csv>]
  python3 -I -W ignore project/tools/form_d_list.py export <pe_lab.py model が書いた joblib> <式の npz>   年に1回、式を新しくした時だけ
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
DATA = os.path.join(HERE, "..", "research", "form_d_start")
FORM = dict(D=(10, 295_312), D5=(5, 253_125))                            # 銘柄の数、夜の株に使うお金（円）


def one(a):
    code, d, years = a
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}.T?range={years}y&interval=1d&events=div%2Csplit"
    for w in (0, 2, 6, 15):
        time.sleep(w)
        r = subprocess.run(["curl", "-s", "--compressed", "-m", "30", "-A", "Mozilla/5.0", url], capture_output=True).stdout
        try:
            x = json.loads(r)["chart"]
        except ValueError:
            continue
        if not x["result"]:
            return 0
        x = x["result"][0]
        if "timestamp" not in x:
            return 0
        q, m, e, D = x["indicators"]["quote"][0], x["meta"], x.get("events", {}), lambda s: (int(s) + 32400) // 86400
        v = np.array([[np.nan if z is None else z for z in q[k]] for k in ("open", "high", "low", "close", "volume")], np.float64)
        div = np.array([[D(z["date"]), z["amount"]] for z in e.get("dividends", {}).values()], np.float64).reshape(-1, 2)
        spl = np.array([[D(z["date"]), z["numerator"] / z["denominator"]] for z in e.get("splits", {}).values()], np.float64).reshape(-1, 2)
        if v.shape[1] and np.isnan(v[3, -1]) and v[4, -1] > 0 and m.get("regularMarketPrice") and D(m.get("regularMarketTime", 0)) == D(x["timestamp"][-1]):
            v[3, -1] = m["regularMarketPrice"]                           # 夜中から朝は、最後の日の終値だけが空で返ってくる（第234部で気づいた）。同じ返事にある「最後に付いた値段」で埋める
        np.savez(os.path.join(d, code + ".npz"), t=np.array([D(z) for z in x["timestamp"]], np.int32), v=v, d=div, p=spl, kind=m.get("instrumentType", ""), name=m.get("longName") or m.get("shortName") or "")
        return 1
    return 0


def fresh(C, day, k=-1):
    """値段の表 C の最後の営業日が、買う日 day の1つ前の営業日か、値段の付いた銘柄が前の日の9割以上あるかを確かめる。ちがえば、古い一覧を出さずに止める"""
    import datetime as dt
    import holidays
    last, n, m = str(C.date[C.business[k]]), *(int((C.money[C.business[q]] > 0).sum()) for q in (k, k - 1))
    jp, d = holidays.Japan(years=range(2008, 2040)), dt.date.fromisoformat(str(day)[:10]) - dt.timedelta(days=1)
    while d.weekday() > 4 or d in jp or (d.month, d.day) in ((12, 31), (1, 1), (1, 2), (1, 3)):
        d -= dt.timedelta(days=1)
    if last != str(d) or n < .9 * m:
        raise SystemExit(f"\n×× 値段がそろっていないので止めた。値段の最後の日は{last}（{n}銘柄。その前の日は{m}銘柄）、{day}に買う一覧に要るのは{d}の終値。値段を取り直してから、もう一度")


def get():
    from concurrent.futures import ThreadPoolExecutor
    t0, d = time.time(), ARG[0]
    os.makedirs(d, exist_ok=True)
    u = open(os.path.join(DATA, "codes.txt")).read().split()
    with ThreadPoolExecutor(8) as p:
        n = sum(p.map(one, [(c, d, ARG[1] if len(ARG) > 1 else "2") for c in u]))
    print("取れた銘柄", n, "／", len(u), f"　{time.time() - t0:.0f}秒")


def export():
    import joblib
    q = joblib.load(ARG[0])
    m, T = q["tree"], []
    for g in m._predictors:
        a, k = g[0].nodes, len(T)
        T += [(int(r["feature_idx"]), float(r["num_threshold"]), k + int(r["left"]), k + int(r["right"]), float(r["value"]), bool(r["is_leaf"])) for r in a]
    f, thr, lt, rt, val, leaf = map(np.array, zip(*T))
    root = np.cumsum([0] + [len(g[0].nodes) for g in m._predictors])[:-1]
    np.savez_compressed(ARG[1], w=q["w"], base=float(np.ravel(m._baseline_prediction)[0]), root=root, feature=f, threshold=thr, left=lt, right=rt, value=val, leaf=leaf)
    X = np.random.default_rng(0).normal(size=(2000, len(q["w"]))).astype(np.float32)
    print("木", len(root), "　書き出した式と元の式の、いちばん大きい違い", float(np.abs(trees(np.load(ARG[1]), X) - m.predict(X)).max()))


def trees(z, X):
    f, thr, lt, rt, val, leaf = (z[k] for k in ("feature", "threshold", "left", "right", "value", "leaf"))
    X, r, s = X.astype(float), np.arange(len(X)), np.full(len(X), float(z["base"]))
    for a in z["root"]:
        k = np.full(len(X), a)
        while not leaf[k].all():
            k = np.where(leaf[k], k, np.where(X[r, f[k]] <= thr[k], lt[k], rt[k]))
        s += val[k]
    return s


def today():
    import pandas as pd
    t0, z = time.time(), np.load(ARG[1])
    back, out = int(ARG[2]) if len(ARG) > 2 else 0, []
    sys.argv = ["x", "table", ARG[0], "none", "none"]
    import recount_learn as L
    C = L.C
    fresh(C, C.date[C.business[-1]], -2)
    pos = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    for i in [int(b) for b in C.business[-1 - back:]]:
        j = C.group(i)
        X = L.numbers(i, j)[0].astype(np.float32)
        o = np.argsort(-(pos(X @ z["w"]) + pos(trees(z, X))), kind="stable")[:10]
        for f, (n, put) in FORM.items():
            for r, c in enumerate(j[o[:n]]):
                g = C.night[C.later[i], c] if i in C.later else np.nan
                q = int(min(put / n // C.yen[i - 1, c], 99))
                out.append(dict(形=f, 買う日=str(C.date[i]), 順位=r + 1, 銘柄=C.code[c], 会社=C.stock[C.code[c]][0][:30], 株数=q, 前の日の終値=round(float(C.yen[i - 1, c]), 1), 今朝の窓=round(100 * float(C.night[i, c]), 2), 夜の成績=round(100 * float(g), 3) if np.isfinite(g) else np.nan,
                                円=round(float(g * C.held[i, c] * q)) if np.isfinite(g * C.held[i, c]) else np.nan, 範囲の銘柄=len(j)))
    T = pd.DataFrame(out)
    last = T[T.買う日 == T.買う日.max()]
    for f, g in last.groupby("形"):
        print(f"\n形 {f}　{g.買う日.iloc[0]} に買う（範囲{g.範囲の銘柄.iloc[0]}銘柄、使うお金 約{(g.株数 * g.前の日の終値).sum():,.0f}円）\n" + g[["順位", "銘柄", "会社", "株数", "前の日の終値", "今朝の窓"]].to_string(index=False))
    if back:
        print("\n前の晩まで（円）\n" + T[T.円.notna()].groupby(["買う日", "形"]).円.sum().unstack().to_string())
    if len(ARG) > 3:
        T.to_csv(ARG[3], index=False)
    print(f"{time.time() - t0:.0f}秒")


if __name__ == "__main__":
    dict(get=get, today=today, export=export)[CMD]()
