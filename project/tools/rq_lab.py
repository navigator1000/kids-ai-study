#!/usr/bin/env python3
"""日本株だけで学んだ夜の式（点数 L）と昼の式（点数 H）を、米国と欧州の株へ作り直さずに当てる（第233部、2026-12-26）。計画書 research/world_night.md。

使い方
  python3 -I -W ignore project/tools/rq_lab.py lists <pytickersymbols の indices_data.py> <置き場>
  python3 -I -W ignore project/tools/rq_lab.py get   <置き場>                                   Yahoo の日足（2008年〜）
  python3 -I -W ignore project/tools/rq_lab.py score <置き場> <夜の式 joblib> <昼の式 joblib> <組>    組＝small / large / europe
  python3 -I -W ignore project/tools/rq_lab.py run   <置き場>
"""
import ast
import contextlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import types

os.environ["OMP_NUM_THREADS"] = "1"                                   # 木の計算が、分かれた処理の中で待ち合って止まるのを防ぐ
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "world_night")
NAME = dict(small="米国の小型", large="米国の大型", europe="欧州")
EURO = ("DAX", "MDAX", "SDAX", "TecDAX", "FTSE 100", "CAC_40", "AEX", "BEL 20", "IBEX 35", "OMX Stockholm 30", "OMX Helsinki 25", "Switzerland 20")
MONEY = dict(L=.0117, ST=.09, SW=1.03)                                   # ユーロに直すおおよその率（売買代金の順位を付けるためだけ）


def lists():
    t = ast.parse(open(ARG[0], encoding="utf-8").read())                 # 実行せずに、表だけを読む
    v = next(ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign) and n.targets[0].id == "INDICES")
    us = lambda k: sorted({c["symbol"].replace(".", "-") for c in v[k]["companies"] if c.get("symbol")})      # noqa: E731
    eu = sorted({c["symbol"] if "." in c["symbol"] else c["symbol"] + ".DE" for k in EURO for c in v[k]["companies"] if c.get("symbol")})
    out = dict(small=us("S&P 600"), large=us("S&P 500"), europe=eu)
    out["small"] = [c for c in out["small"] if c not in set(out["large"])]
    os.makedirs(ARG[1], exist_ok=True)
    json.dump(out, open(os.path.join(ARG[1], "groups.json"), "w"))
    print({k: len(x) for k, x in out.items()})


def one(a):
    code, d = a
    p = os.path.join(d, code + ".npz")
    if os.path.exists(p):
        return 1
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}?period1=1199145600&period2=1798156800&interval=1d&events=div%2Csplit"
    for w in (0, 2, 6, 15):
        time.sleep(w)
        r = subprocess.run(["curl", "-s", "--compressed", "-m", "40", "-A", "Mozilla/5.0", url], capture_output=True).stdout
        try:
            x = json.loads(r)["chart"]
        except ValueError:
            continue
        if not x["result"] or "timestamp" not in x["result"][0]:
            return 0
        x = x["result"][0]
        q, m, e, D = x["indicators"]["quote"][0], x["meta"], x.get("events", {}), lambda s: (int(s) + int(m.get("gmtoffset", 0))) // 86400
        v = np.array([[np.nan if z is None else z for z in q[k]] for k in ("open", "high", "low", "close", "volume")], np.float64)
        div = np.array([[D(z["date"]), z["amount"]] for z in e.get("dividends", {}).values()], np.float64).reshape(-1, 2)
        spl = np.array([[D(z["date"]), z["numerator"] / z["denominator"]] for z in e.get("splits", {}).values()], np.float64).reshape(-1, 2)
        np.savez(p, t=np.array([D(z) for z in x["timestamp"]], np.int32), v=v, d=div, p=spl, name=m.get("longName") or m.get("shortName") or "")
        return 1
    return 0


def get():
    from concurrent.futures import ThreadPoolExecutor
    q, d = json.load(open(os.path.join(ARG[0], "groups.json"))), os.path.join(ARG[0], "d")
    os.makedirs(d, exist_ok=True)
    u = sorted({c for v in q.values() for c in v})
    with ThreadPoolExecutor(8) as p:
        n = sum(p.map(one, [(c, d) for c in u]))
    print("取れた銘柄", n, "／", len(u), f"　{time.time() - T0:.0f}秒")


def world(key):
    """recount_mix.py と同じ名前の表を、ほかの国の値段で作る。計算の式（平均・ばらつき・順位・17の数字）は recount_mix.py の字句をそのまま使う"""
    q, C = json.load(open(os.path.join(ARG[0], "groups.json")))[key], types.ModuleType("recount_mix")
    stock = {}
    for c in q:
        f = os.path.join(ARG[0], "d", c + ".npz")
        if os.path.exists(f):
            z = np.load(f)
            if len(z["t"]) > 300:
                _, k = np.unique(z["t"], return_index=True)
                stock[c] = (str(z["name"]), z["t"][k], z["v"][:, k], z["d"], z["p"])
    many = pd.Series(np.concatenate([s[1] for s in stock.values()])).value_counts()
    day = np.sort(many.index[many > .2 * many.max()].to_numpy())
    where, code = pd.Series(np.arange(len(day)), index=day), list(stock)
    shape = (len(day), len(code))
    night, noon, turn, yen, tick = (np.full(shape, np.nan) for _ in range(5))
    for j, c in enumerate(code):
        _, t, v, div, split = stock[c]
        keep = np.isin(t, day)
        i, rate = where[t[keep]].to_numpy(), MONEY.get(c.split(".")[-1] if "." in c else "", 1.)
        fac = np.ones(len(t))
        for d, r in split:
            fac[t < d] *= r
        o, k, n = np.full(len(day), np.nan), np.full(len(day), np.nan), np.zeros(len(day))
        o[i], k[i], n[i] = v[0][keep], v[3][keep], np.nan_to_num(v[4][keep])
        o, k = np.where((o > 0) & (n > 0), o, np.nan), np.where((k > 0) & (n > 0), k, np.nan)
        turn[i, j] = (v[3] * v[4])[keep] * rate * 150                    # 円くらいの大きさにそろえる（順位には関係ない）
        yen[i, j] = (v[3] * fac)[keep] * rate
        tick[:, j] = .01 / yen[:, j] if key != "europe" else .001        # 欧州の呼び値は手元にないので、みな同じと置く
        x = k / o - 1
        noon[:, j] = np.where(np.abs(x) <= .3, x, np.nan)
        pay = np.zeros(len(day))
        for d, a in div:
            if int(d) in where.index:
                pay[where[int(d)]] += a
        r = np.full(len(day), np.nan)
        r[1:] = (o[1:] + pay[1:]) / k[:-1] - 1                           # きのうの引けで買い、けさの寄りで売る（続いた2日だけ）
        night[:, j] = np.where((np.abs(r) <= .5) & (np.nan_to_num(pay) <= .1 * np.nan_to_num(np.r_[np.nan, k[:-1]])), r, np.nan)
    money = np.nan_to_num(turn)
    business = np.flatnonzero((money > 0).sum(1) >= .5 * np.maximum.accumulate((money > 0).sum(1)))
    C.__dict__.update(np=np, stock=stock, code=code, shape=shape, day=day, where=where, date=day.astype("datetime64[D]"), night=night, noon=noon, turn=turn, yen=yen, tick=tick, money=money,
                      both=(1 + night) * (1 + noon) - 1, business=business, later={int(a): int(b) for a, b in zip(business[:-1], business[1:])})
    src = ast.parse(open(os.path.join(HERE, "recount_mix.py"), encoding="utf-8").read())
    fn = [n for n in src.body if isinstance(n, ast.FunctionDef) and n.name in ("mean", "spread", "order", "sheet")]
    exec(compile(ast.Module(fn, []), "recount_mix.py", "exec"), C.__dict__)
    sys.modules["recount_mix"] = C
    return C


def rank(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)


def day_score(i):
    """i の朝までで作る夜の点数と、i の引けまでで作る昼の点数"""
    enough = (np.isfinite(C.night[i - 240:i]).sum(0) >= 200) & (np.isfinite(C.noon[i - 240:i]).sum(0) >= 200)
    a, b = np.full(len(C.code), np.nan), np.full(len(C.code), np.nan)
    j = np.flatnonzero(enough & np.isfinite(C.night[i]) & np.isfinite(C.tick[i - 1]))
    if len(j) >= 100:
        X = LN.numbers(i, j)[0].astype(np.float32)
        a[j] = (rank(X @ ML["w"]) + rank(ML["tree"].predict(X))) / 2
    j = np.flatnonzero(enough & np.isfinite(C.both[i]) & (C.money[i] > 0))
    if len(j) >= 100:
        X = DY.numbers(i, j)[0].astype(np.float32)
        b[j] = (rank(X @ MH["w"]) + rank(MH["tree"].predict(X))) / 2
    return i, a, b


def some(v):
    return [day_score(i) for i in v]


def score():
    global C, LN, DY, ML, MH
    import joblib
    C = world(ARG[3])
    print(NAME[ARG[3]], C.shape, C.date[0], C.date[-1], f"{time.time() - T0:.0f}秒", flush=True)
    argv = sys.argv
    with contextlib.redirect_stdout(io.StringIO()):
        sys.argv = ["x", "table", "none", "none", "none"]
        import recount_learn as LN
        sys.argv = ["x", "table", "none", "none", "none"]
        import recount_day as DY
    sys.argv = argv
    ML, MH = joblib.load(ARG[1]), joblib.load(ARG[2])
    use = [int(i) for i in C.business if i >= 300][-int(os.environ.get("LAST", 10**6)):]
    with mp.get_context("fork").Pool(4) as p:
        R = [r for q in p.map(some, [use[a::64] for a in range(64)], chunksize=1) for r in q]
    A, B = np.full(C.shape, np.nan, np.float32), np.full(C.shape, np.nan, np.float32)
    for i, a, b in R:
        A[i], B[i] = a, b
    np.savez(os.path.join(ARG[0], f"score_{ARG[3]}.npz"), L=A, H=B, night=C.night.astype(np.float32), noon=C.noon.astype(np.float32), date=C.date.astype(str), business=C.business, code=np.array(C.code))
    print(f"書いた {time.time() - T0:.0f}秒")


def t_value(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def run():
    os.makedirs(OUT, exist_ok=True)
    rows, years, line = [], [], {"夜": {}, "昼": {}}
    for key, nm in NAME.items():
        z = np.load(os.path.join(ARG[0], f"score_{key}.npz"))
        N, X, day, bz = z["night"], z["noon"], z["date"], z["business"]
        s3 = pd.DataFrame(z["L"][bz]).rolling(3, min_periods=1).mean().to_numpy()
        H = z["H"][bz]
        o = []
        for a in range(3, len(bz) - 1):
            d, e = bz[a], bz[a + 1]                                      # d の引けで買い、e の寄りで売る。点数は a−1 まで
            v = s3[a - 1]
            j = np.flatnonzero(np.isfinite(v) & np.isfinite(N[e]) & (e == d + 1))
            h = H[a - 1]
            k = np.flatnonzero(np.isfinite(h) & np.isfinite(X[d]))
            r = [day[d]] + [np.nan] * 6
            if len(j) >= 200:
                p = j[np.argsort(-v[j], kind="stable")]
                r[1:5] = N[e, p[:50]].mean() - N[e, j].mean(), N[e, p[:10]].mean() - N[e, j].mean(), np.nanmean(X[e, p[:50]]) - np.nanmean(X[e, j]), N[e, j].mean()
            if len(k) >= 200:
                p = k[np.argsort(-h[k], kind="stable")]
                r[5:7] = X[d, p[:50]].mean() - X[d, k].mean(), X[d, p[:10]].mean() - X[d, k].mean()
            o.append(r)
        F = pd.DataFrame(o, columns=["日", "夜50", "夜10", "夜50の次の昼", "夜の範囲", "昼50", "昼10"]).dropna(how="all", subset=["夜50", "昼50"])
        F[F.columns[1:]] *= 100
        F.round(5).to_csv(os.path.join(OUT, f"daily_{key}.csv"), index=False)
        for w, a, b in (("2010〜18年", "2010-01-01", "2019-01-01"), ("2019年1月〜2026年11月", "2019-01-01", "2026-12-01"), ("2024〜26年", "2024-01-01", "2026-12-01")):
            G = F[(F.日 >= a) & (F.日 < b)]
            rows.append(dict(組=nm, 期間=w, 日=len(G), **{f"{c}": G[c].mean() for c in F.columns[1:]}, **{f"t {c}": t_value(G[c]) for c in F.columns[1:]}))
            if w.startswith("2019"):
                line["夜"][nm], line["昼"][nm] = t_value(G.夜50), t_value(G.昼50)
        y = F.groupby(F.日.str[:4])[["夜50", "昼50"]].mean()
        years.append(y.rename(columns=lambda c: f"{nm} {c}"))
    R, Y = pd.DataFrame(rows), pd.concat(years, axis=1)
    R.round(4).to_csv(os.path.join(OUT, "groups.csv"), index=False)
    Y.round(4).to_csv(os.path.join(OUT, "years.csv"))
    print(R.round(3).T.to_string())
    print(Y.round(3).to_string())
    n, d = list(line["夜"].values()), list(line["昼"].values())
    print("○" if sum(v >= 3 for v in n) >= 2 and min(n) > 0 else "×", "線1 夜の t", {k: round(v, 1) for k, v in line["夜"].items()})
    print("○" if sum(v >= 2 for v in d) >= 2 else "×", "線2 昼の t", {k: round(v, 1) for k, v in line["昼"].items()})


if __name__ == "__main__":
    dict(lists=lists, get=get, score=score, run=run)[CMD]()
