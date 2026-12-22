#!/usr/bin/env python3
"""荒れた時の行きすぎの戻りを、見ていない11銘柄で確かめる（2026-12-22、計画書 research/scalping2.md）。

使い方（<先> は sc_data.py で1分足を保存した場所。11銘柄も sc_data.py で取っておく）
  python3 -I -W ignore project/tools/sc2_lab.py <先> check     素朴な計算と合うか
  python3 -I -W ignore project/tools/sc2_lab.py <先> run       銘柄ごと・全部まとめ・合格の線・近い設定（coins.csv・pool.csv・grid.csv・stress.csv）
  python3 -I -W ignore project/tools/sc2_lab.py <先> cb        コインベースの値段で入って出た時（cb.csv）
"""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc_lab as S  # noqa: E402
import numba as nb  # noqa: E402
import pandas as pd  # noqa: E402

DST = sys.argv[1]
OUT = os.path.join(HERE, "..", "research", "scalping2")
NEW = ("XRP", "BNB", "DOGE", "ADA", "LTC", "LINK", "DOT", "AVAX", "TRX", "BCH", "SOL")
ALL = ("BTC", "ETH") + NEW
COSTX = S.COST["ETH"]
WILD = 3 * COSTX                         # 0.514%
MAIN = dict(tf=5, n=14, lo=20, wild=WILD, H=60)
T0 = int(S.START.astype(np.int64))
I19 = int(np.datetime64("2019-01-01T00:00", "m").astype(np.int64)) - T0


def load(a):
    """1分足を 2017-08-18 からの並びにそろえる。上場前は入らない印にし、上場して30日後から使う"""
    X = np.load(os.path.join(DST, a + "USDT.npy"), mmap_mode="r")
    m = np.load(os.path.join(DST, a + "USDT_meta.npz"))
    n = 3392 * S.DAY
    s = T0 - int(m["t0"])
    x = {}
    p = max(-s, 0)
    for j, k in ((0, "o"), (1, "h"), (2, "l"), (3, "c"), (4, "v"), (6, "b")):
        q = np.asarray(X[max(s, 0):max(s, 0) + n - p, j])
        x[k] = np.r_[np.full(p, 0.0 if k in "vb" else q[0]), q]
    ok = np.asarray(m["ok"][max(s, 0):max(s, 0) + n - p])
    x["ok"] = np.r_[np.zeros(p, bool), ok]
    assert len(x["o"]) == n == len(x["ok"]), (a, len(x["o"]), n)
    atr = S.days_atr(x)[4]
    x["w"] = x["o"] / np.repeat(np.where(atr > 0, atr, np.nan), S.DAY)
    pc = S.lag(x["c"], 5)
    tr5 = np.fmax(S.rmax(x["h"], 5), pc) - np.fmin(S.rmin(x["l"], 5), pc)
    x["u"] = np.nan_to_num(S.rmean(tr5, 240) / x["c"])
    can = np.zeros(n, bool)
    can[1:] = x["ok"][1:] & x["ok"][:-1]
    can[:max(p + 30 * S.DAY, S.WARM)] = False
    can[n - 305:] = False
    x["can"] = can & np.isfinite(x["w"])
    return x


def signal(x, tf, n, lo):
    """合図の1分の番号と向き（買い1・売り-1）"""
    r = S.rsi(S.bars(x, tf)["c"], n)
    k, d = S.first(S.sign3(r < lo, r > 100 - lo))
    return (k + 1) * tf - 1, d


@nb.njit(cache=True)
def nb_trades(idx, dr, u, wild, can, H, delay):
    keep = np.zeros(len(idx), np.bool_)
    free = 0
    for j in range(len(idx)):
        i = idx[j] + 1 + delay
        if i < free or i >= len(can) or not can[i] or u[idx[j]] < wild:
            continue
        keep[j] = True
        free = i + H
    return keep


def trades(x, tf, n, lo, wild, H, delay=0):
    k, d = signal(x, tf, n, lo)
    q = nb_trades(k, d, x["u"], wild, x["can"], H, delay)
    i = k[q] + 1 + delay
    d = d[q].astype(float)
    return i, d, d * (x["o"][i + H] / x["o"][i] - 1), x["w"][i]


def tday(day, r):
    """日ごとにまとめた t 値（平均が0より上か）"""
    if len(r) < 20:
        return np.nan
    e = r - r.mean()
    q = np.unique(day, return_inverse=True)[1]
    s = np.bincount(q, weights=e)
    return float(r.mean() / (np.sqrt((s ** 2).sum()) / len(r)))


def per(i, a, b):
    y = (S.START + i).astype("datetime64[Y]").astype(int) + 1970
    return (y >= a) & (y <= b)


GRID = [(tf, n, lo, w, H) for tf in (1, 5, 15) for n in (7, 14, 21) for lo in (15, 20, 25, 30) for w in (0.003, WILD, 0.007, 0.01) for H in (15, 30, 60, 120, 240)]


def one(a):
    x = load(a)
    out = {}
    cache = {}
    for tf, n, lo, w, H in GRID:
        if (tf, n, lo) not in cache:
            cache[tf, n, lo] = signal(x, tf, n, lo)
        k, d = cache[tf, n, lo]
        q = nb_trades(k, d, x["u"], w, x["can"], H, 0)
        i = k[q] + 1
        g = i >= I19
        i, d = i[g], d[q][g].astype(float)
        out[tf, n, lo, w, H] = i // S.DAY, d * (x["o"][i + H] / x["o"][i] - 1)
    M = MAIN
    main = trades(x, M["tf"], M["n"], M["lo"], M["wild"], M["H"])
    dl = {t: trades(x, M["tf"], M["n"], M["lo"], M["wild"], M["H"], t) for t in (1, 2, 5)}
    return a, out, main, dl, int(np.flatnonzero(x["can"])[0]), float((x["u"][max(I19, 0):] >= WILD).mean())


def row(name, i, r, cost=COSTX):
    g = i >= I19
    i, r = i[g], r[g]
    net = r - cost
    f = [r4(100 * net[per(i, *p)].mean()) if per(i, *p).sum() else "" for p in ((2019, 2020), (2021, 2023), (2024, 2026))]
    return dict(銘柄=name, 取引回数=len(i), 年の回数=r4(len(i) / (95 / 12), 0), 一回の平均_費用の前=r4(100 * r.mean()), 一回の平均_費用の後=r4(100 * net.mean()), t値_費用の後=r4(tday(i // S.DAY, net), 2),
                勝率_費用の後=r4(100 * (net > 0).mean(), 1), 年2019から20=f[0], 年2021から23=f[1], 年2024から26=f[2], 一番の負けパーセント=r4(100 * net.min(), 2), 一番の勝ちパーセント=r4(100 * net.max(), 2))


r4 = S.r4


def run():
    t0 = time.time()
    with get_context("fork").Pool(3) as p:
        R = {q[0]: q[1:] for q in p.imap_unordered(one, ALL)}
    print(f"計算 {time.time() - t0:.0f}秒", flush=True)
    S.OUT = OUT
    rows = []
    for a in ALL:
        i, d, r, w = R[a][1]
        q = row(a, i, r)
        q.update(買いの平均_費用の後=r4(100 * (r - COSTX)[(d > 0) & (i >= I19)].mean()), 売りの平均_費用の後=r4(100 * (r - COSTX)[(d < 0) & (i >= I19)].mean()), 買いの割合=r4(100 * (d[i >= I19] > 0).mean(), 1),
                 始まり=str((S.START + R[a][3]).astype("datetime64[D]")), 荒れた時間の割合=r4(100 * R[a][4], 1))
        rows.append(q)
    S.writer("coins.csv", rows)
    pool = []
    for nm, cs in (("見ていない11銘柄", NEW), ("BTC と ETH", ("BTC", "ETH"))):
        i, r, d = (np.concatenate([R[a][1][j] for a in cs]) for j in (0, 2, 1))
        q = row(nm, i, r)
        q.update(買いの平均_費用の後=r4(100 * (r - COSTX)[(d > 0) & (i >= I19)].mean()), 売りの平均_費用の後=r4(100 * (r - COSTX)[(d < 0) & (i >= I19)].mean()), 日の数=len(np.unique(i[i >= I19] // S.DAY)))
        pool.append(q)
    S.writer("pool.csv", pool)
    y = []
    for nm, cs in [("見ていない11銘柄", NEW)] + [(a, (a,)) for a in ("BTC", "ETH")]:
        for yr in range(2018, 2027):
            i, r = (np.concatenate([R[a][1][j] for a in cs]) for j in (0, 2))
            q = per(i, yr, yr)
            y.append(dict(銘柄=nm, 年=yr, 取引回数=int(q.sum()), 一回の平均_費用の後=r4(100 * (r[q] - COSTX).mean()) if q.any() else "", 合計パーセント=r4(100 * (r[q] - COSTX).sum(), 1) if q.any() else 0))
    S.writer("years.csv", y)
    P = pool[0]
    pos = sum(q["一回の平均_費用の後"] > 0 for q in rows if q["銘柄"] in NEW)
    c = (P["一回の平均_費用の後"] > 0 and P["t値_費用の後"] >= 2, pos >= 8, P["年2021から23"] > 0 and P["年2024から26"] > 0)
    print("合格の線：1", c[0], P["一回の平均_費用の後"], "t", P["t値_費用の後"], "／2", c[1], f"{pos}/11", "／3", c[2], P["年2021から23"], P["年2024から26"])
    g = []
    for nm, cs in (("見ていない11銘柄", NEW), ("ETH", ("ETH",)), ("BTC", ("BTC",))):
        for key in GRID:
            dd, r = np.concatenate([R[a][0][key][0] for a in cs]), np.concatenate([R[a][0][key][1] for a in cs])
            net = r - COSTX
            g.append(dict(銘柄=nm, 足=key[0], 本数=key[1], 線=key[2], 荒れの線パーセント=r4(100 * key[3], 3), 持つ分=key[4], 取引回数=len(r), 一回の平均_費用の前=r4(100 * r.mean()) if len(r) else "",
                          一回の平均_費用の後=r4(100 * net.mean()) if len(r) else "", t値_費用の後=r4(tday(dd, net), 2)))
    S.writer("grid.csv", g)
    st = []
    for nm, cs in (("見ていない11銘柄", NEW), ("ETH", ("ETH",)), ("BTC", ("BTC",))):
        i, r = (np.concatenate([R[a][1][j] for a in cs]) for j in (0, 2))
        for m in (1, 2, 3, 5):
            q = row(nm, i, r, m * COSTX)
            st.append(dict(銘柄=nm, 条件=f"費用{m}倍（{100 * m * COSTX:.2f}%）", 一回の平均_費用の後=q["一回の平均_費用の後"], t値=q["t値_費用の後"], 年2021から23=q["年2021から23"], 年2024から26=q["年2024から26"]))
        for t in (1, 2, 5):
            i, r = (np.concatenate([R[a][2][t][j] for a in cs]) for j in (0, 2))
            q = row(nm, i, r)
            st.append(dict(銘柄=nm, 条件=f"{t}分遅れ", 一回の平均_費用の後=q["一回の平均_費用の後"], t値=q["t値_費用の後"], 年2021から23=q["年2021から23"], 年2024から26=q["年2024から26"]))
    S.writer("stress.csv", st)
    np.savez(os.path.join(DST, "reb.npz"), **{f"{a}_{nm}": R[a][1][j] for a in ALL for j, nm in enumerate(("i", "d", "r", "w"))})


def check():
    """5分足の RSI・荒れの線・取引を、1つずつ素朴に計算して合わせる"""
    rng = np.random.default_rng(3)
    bad = tot = 0
    worst = 0.0
    for a in ("ETH", "SOL", "DOGE"):
        x = load(a)
        i, d, r, _ = trades(x, **{k: MAIN[k] for k in ("tf", "n", "lo", "wild", "H")})
        o, h, l, c = x["o"], x["h"], x["l"], x["c"]
        E = {t: (s, q) for t, s, q in zip(i.tolist(), d.tolist(), r.tolist())}
        s0 = int(i[len(i) // 2]) // S.DAY * S.DAY - 5 * S.DAY       # 取引が集まっている所の15日を1分ずつ
        c5 = [c[t + 4] for t in range(0, s0 + 15 * S.DAY, 5)]
        up = sum(max(c5[j] - c5[j - 1], 0) for j in range(1, 15)) / 14
        dn = sum(max(c5[j - 1] - c5[j], 0) for j in range(1, 15)) / 14
        R = {}
        for j in range(15, len(c5)):
            up, dn = (up * 13 + max(c5[j] - c5[j - 1], 0)) / 14, (dn * 13 + max(c5[j - 1] - c5[j], 0)) / 14
            R[j] = 100 * up / (up + dn) if up + dn > 0 else 50.0
        F, free = {}, max([t + 60 for t in E if t < s0] or [0])
        for j in range(s0 // 5, len(c5)):
            z = 1 if R[j] < 20 else (-1 if R[j] > 80 else 0)
            z1 = 1 if R[j - 1] < 20 else (-1 if R[j - 1] > 80 else 0)
            t = j * 5 + 4
            if z == 0 or z == z1 or t + 1 < free or not (x["ok"][t] and x["ok"][t + 1]):
                continue
            u = np.mean([max(h[q - 4:q + 1].max(), c[q - 5]) - min(l[q - 4:q + 1].min(), c[q - 5]) for q in range(t - 239, t + 1)]) / c[t]
            if u >= 3 * COSTX:
                F[t + 1] = z, z * (o[t + 61] / o[t + 1] - 1)
                free = t + 61
        G = {t: q for t, q in E.items() if s0 <= t < s0 + 15 * S.DAY}
        F = {t: q for t, q in F.items() if t < s0 + 15 * S.DAY}
        bad += len(set(F) ^ set(G)) + sum(F[t][0] != G[t][0] for t in set(F) & set(G))
        worst = max([worst] + [abs(F[t][1] - G[t][1]) for t in set(F) & set(G)])
        tot += len(F)
        print(a, "15日の窓で", len(F), "回", flush=True)
    r = rng.normal(0.1, 1, 400)
    dd = rng.integers(0, 60, 400)
    e = r - r.mean()
    t1 = r.mean() / (sum(e[dd == q].sum() ** 2 for q in set(dd.tolist())) ** 0.5 / 400)
    print(f"取引：{tot}回で不一致{bad}、値動きの差は最大{worst:.1e}　／　t 値の差 {abs(t1 - tday(dd, r)):.1e}")


def cb():
    """入る分と出る分の始値を、コインベースの1分足に替える"""
    import requests
    z = np.load(os.path.join(DST, "reb.npz"))
    p = os.path.join(DST, "cb_reb.npz")
    got = dict(np.load(p, allow_pickle=True)["d"].item()) if os.path.exists(p) else {}
    ses = requests.Session()

    def get(job):
        a, i = job
        t = T0 + i
        f = [str(np.datetime64(int(q), "m")) + ":00Z" for q in (t, t + 61)]
        for k in range(6):
            try:
                r = ses.get(f"https://api.exchange.coinbase.com/products/{a}-USD/candles", params=dict(granularity=60, start=f[0], end=f[1]), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 429:
                    time.sleep(1 + k)
                    continue
                if r.status_code == 404:
                    return job, None
                r.raise_for_status()
                c = {int(q[0]) // 60: float(q[3]) for q in r.json()}
                time.sleep(0.35)
                return job, (c.get(t), c.get(t + 60))
            except requests.RequestException:
                time.sleep(1 + k)
        return job, None

    jobs = [(a, int(i)) for a in ("ETH", "BTC") for i in z[a + "_i"] if i >= I19 and (a, int(i)) not in got]
    with ThreadPoolExecutor(3) as ex:
        for job, v in ex.map(get, jobs):
            got[job] = v
    np.savez(p, d=np.array(got, dtype=object))
    S.OUT = OUT
    rows = []
    for a in ("ETH", "BTC"):
        i, d, r = (z[f"{a}_{q}"] for q in "idr")
        g = np.array([got.get((a, int(t))) is not None and None not in got[(a, int(t))] for t in i])
        i, d, r = i[g], d[g], r[g]
        q = d * np.array([got[(a, int(t))][1] / got[(a, int(t))][0] - 1 for t in i])
        rows.append(dict(銘柄=a, 比べた取引=len(i), 値段のない取引=int((~g & (z[a + "_i"] >= I19)).sum()), バイナンスの平均_費用の前=r4(100 * r.mean()), コインベースの平均_費用の前=r4(100 * q.mean()), 残った割合=r4(100 * q.mean() / r.mean(), 1),
                         コインベースの平均_費用の後=r4(100 * (q - COSTX).mean()), t値=r4(tday(i // S.DAY, q - COSTX), 2), 前半_2021から23=r4(100 * (q - COSTX)[per(i, 2021, 2023)].mean()), 後半_2024から26=r4(100 * (q - COSTX)[per(i, 2024, 2026)].mean())))
    S.writer("cb.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    {"check": check, "run": run, "cb": cb}[sys.argv[2]]()
