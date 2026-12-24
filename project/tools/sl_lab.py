#!/usr/bin/env python3
"""オススメの形の逆指値は、刺さる瞬間にいくら滑るか（第69部、2026-12-24）。計画書 research/slip.md。

使い方：python3 -W ignore project/tools/sl_lab.py <cache_bw> <1秒足の置き場> get|check|run
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BW, DST, CMD = sys.argv[1:4]
sys.argv = ["x", BW, "x"]
import bo_lab as BL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "slip")
SEC, N = "https://data-api.binance.vision/api/v3/klines", 1000
LATE = (0, 1, 2, 3, 5, 10, 30, 60)
r4, stab, M0, NM = BL.r4, BL.stab, BL.M0, BL.NM


def trades():
    P = BL.pair(0)
    T = pd.concat([BL.legs(DD, BL.picks(R, 0)) for DD, R in P.values()], ignore_index=True)
    T = T[T.m >= M0].reset_index(drop=True)
    T["t0"] = [int(((d + pd.Timedelta(hours=int(s))) - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)) + 900 * int(j) for d, s, j in zip(T.d, T.s, T.ein)]
    T["atr"] = [P[s][0][a].atr[i] for a, s, i in zip(T.coin, T.s, T.i)]
    return T


def second(ses, sym, t0):
    import requests
    for i in range(7):
        try:
            r = ses.get(SEC, params=dict(symbol=sym, interval="1s", startTime=t0 * 1000, limit=N), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if r.status_code in (418, 429):
                time.sleep(float(r.headers.get("Retry-After", 10)) + 1)
                continue
            r.raise_for_status()
            a = np.array([[float(q) for q in k[:6]] for k in r.json()])
            break
        except requests.RequestException:
            if i == 6:
                raise
            time.sleep(2 ** i)
    x = np.full((N, 5), np.nan)
    if len(a):
        j = ((a[:, 0] - t0 * 1000) // 1000).astype(int)
        q = (j >= 0) & (j < N)
        x[j[q]] = a[q, 1:]
        c = np.nan
        for k in range(N):                                               # 取引のない秒は、前の終値のまま
            if np.isnan(x[k, 0]):
                x[k] = [c, c, c, c, 0]
            c = x[k, 3]
    return x


def get():
    import requests
    os.makedirs(DST, exist_ok=True)
    T, t1 = trades(), time.time()
    ses = requests.Session()
    ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))
    p = os.path.join(DST, "sec.npz")
    have = dict(zip(*[np.load(p)[k] for k in ("k", "x")])) if os.path.exists(p) else {}
    todo = [(a, t) for a, t in zip(T.coin, T.t0) if f"{a}{t}" not in have]
    with ThreadPoolExecutor(8) as ex:
        for n, ((a, t), x) in enumerate(zip(todo, ex.map(lambda q: second(ses, q[0] + "USDT", q[1]), todo))):
            have[f"{a}{t}"] = x
            if n % 400 == 399:
                print(n + 1, "/", len(todo), f"{time.time() - t1:.0f}秒", flush=True)
    k = sorted(have)
    np.savez(p, k=np.array(k), x=np.stack([have[q] for q in k]))
    print("1秒足", len(k), "か所", f"{time.time() - t1:.0f}秒")


def load():
    T = trades()
    z = np.load(os.path.join(DST, "sec.npz"))
    X = dict(zip(z["k"].tolist(), z["x"]))
    J, S = np.full(len(T), -1), np.full((len(T), len(LATE)), np.nan)
    pre = np.full(len(T), np.nan)
    for n, q in enumerate(T.itertuples()):
        x = X[f"{q.coin}{q.t0}"]
        with np.errstate(invalid="ignore"):
            hit = (x[:900, 1] >= q.e) if q.side > 0 else (x[:900, 2] <= q.e)
        if not hit.any():
            continue
        j = int(hit.argmax())
        J[n] = j
        for w, k in enumerate(LATE):
            if j + k < N:
                S[n, w] = 100 * q.side * (x[j + k, 3] / q.e - 1)
        pre[n] = 100 * q.side * (x[j, 0] / q.e - 1)
    T["j"], T["open_gap"] = J, pre
    for w, k in enumerate(LATE):
        T[f"s{k}"] = S[:, w]
    return T, X


def check():
    T, X = load()
    print("取引", len(T), "（1842）　触れた秒が見つかった", int((T.j >= 0).sum()), "　見つからない", int((T.j < 0).sum()))
    assert (T.j >= 0).mean() > .995
    # 1秒足から作った15分足が、今まで使ってきた15分足と同じか
    P = BL.pair(0)
    d = []
    for q in T.sample(400, random_state=69).itertuples():
        x, D = X[f"{q.coin}{q.t0}"][:900], P[q.s][0][q.coin]
        d.append([np.nanmax(x[:, 1]) / D.H[q.i, q.ein] - 1, np.nanmin(x[:, 2]) / D.L[q.i, q.ein] - 1, x[-1, 3] / D.C[q.i, q.ein] - 1])
    d = np.abs(np.array(d))
    print("15分足との違い（高値・安値・終値の最大）", d.max(0), "　ちがう回", int((d.max(1) > 1e-9).sum()), "/ 400")
    # 素直な数え直し
    bad = 0
    for q in T.sample(300, random_state=1).itertuples():
        x = X[f"{q.coin}{q.t0}"]
        for j in range(900):
            if (x[j][1] >= q.e) if q.side > 0 else (x[j][2] <= q.e):
                break
        bad += j != q.j or abs((x[j + 1][3] - q.e) / q.e * 100 * q.side - q.s1) > 1e-9
    print("触れた秒と1秒後の滑りの数え直し 300回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    T, _ = load()
    T = T[T.j >= 0].copy()
    A = []
    for a in ("BTC", "ETH", "両方"):
        z = T if a == "両方" else T[T.coin == a]
        for k in LATE:
            s = z[f"s{k}"].dropna()
            A.append(dict(銘柄=a, 秒=k, 回数=len(s), 平均=r4(s.mean(), 4), 真ん中=r4(s.median(), 4), 上から5パーセント=r4(s.quantile(.95), 3), いちばん悪い=r4(s.max(), 2), 不利だった割合=r4(100 * (s > 0).mean(), 0), 一回のR=r4((s / 100 * z.e[s.index] / z.atr[s.index]).mean(), 4)))
    A = pd.DataFrame(A)
    A.to_csv(os.path.join(OUT, "slip.csv"), index=False)
    print(A.to_string(index=False))
    base = np.bincount(T.m, T.net * .25, NM)[:NM]
    M = [dict(入る値段="線ちょうど", 二〇一九年から=stab(base[M0:]), 二〇二一年から=stab(base[48:]), 二〇二四年から=stab(base[84:]), 一年=24 * base[M0:].mean())]
    for k in LATE:
        net = T.net - (T[f"s{k}"].fillna(0) / 100 * T.e / T.atr)
        v = np.bincount(T.m, net * .25, NM)[:NM]
        M.append(dict(入る値段=f"{k}秒後", 二〇一九年から=stab(v[M0:]), 二〇二一年から=stab(v[48:]), 二〇二四年から=stab(v[84:]), 一年=24 * v[M0:].mean()))
    for f in (.02, .05):
        net = T.net - f / 100 * T.e / T.atr
        v = np.bincount(T.m, net * .25, NM)[:NM]
        M.append(dict(入る値段=f"いつも片道{f}%滑る（今までの仮置き）", 二〇一九年から=stab(v[M0:]), 二〇二一年から=stab(v[48:]), 二〇二四年から=stab(v[84:]), 一年=24 * v[M0:].mean()))
    M = pd.DataFrame(M)
    M.round(3).to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.round(2).to_string(index=False))
    s1 = {a: T[T.coin == a].s1.mean() for a in ("BTC", "ETH")}
    b0 = M.二〇一九年から[0]
    l = [max(s1.values()) <= .05, M.二〇一九年から[2] >= .9 * b0, M[M.入る値段 == "5秒後"].二〇一九年から.iloc[0] >= .8 * b0]
    print("線", "".join("○" if x else "×" for x in l), {k: r4(v, 4) for k, v in s1.items()})
    T["年"] = T.d.dt.year
    print("年ごとの1秒後の滑りの平均（%）\n", T.pivot_table(index="年", columns="coin", values="s1").round(4).to_string())
    T["刺さるまで"] = pd.cut(T.ein / 4, [-1, .01, 1, 4, 12, 24], labels=["始まりの15分", "1時間以内", "4時間以内", "12時間以内", "それより後"])
    H = T.groupby(["刺さるまで", "coin"], observed=True).s1.agg(["size", "mean", lambda x: x.quantile(.95)]).round(4)
    print("いつ刺さったか\n", H.to_string())
    H.to_csv(os.path.join(OUT, "when.csv"))
    w = T.sort_values("s1", ascending=False).head(12)[["coin", "d", "s", "ein", "e", "s0", "s1", "s5", "s60", "gross"]].copy()
    w["日本時間"] = [str(pd.Timestamp(t + j, unit="s") + pd.Timedelta(hours=9))[:19] for t, j in zip(T.t0[w.index], T.j[w.index])]
    print("いちばん滑った12回\n", w.round(3).to_string(index=False))
    w.round(4).to_csv(os.path.join(OUT, "worst.csv"), index=False)
    n = T.s1.gt(.1).mean() * 100
    print("0.1%より滑った割合", r4(n, 1), "%　0.2%より", r4(T.s1.gt(.2).mean() * 100, 1), "%　1年の回数", r4(len(T) / 7.917, 0))


if __name__ == "__main__":
    dict(get=get, check=check, run=run)[CMD]()
