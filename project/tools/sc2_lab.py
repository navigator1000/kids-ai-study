#!/usr/bin/env python3
"""荒れた時の行きすぎの戻りを、見ていない11銘柄で確かめる（2026-12-22、計画書 research/scalping2.md）。

使い方（<先> は sc_data.py で1分足を保存した場所。11銘柄も sc_data.py で取っておく）
  python3 -I -W ignore project/tools/sc2_lab.py <先> check     素朴な計算と合うか
  python3 -I -W ignore project/tools/sc2_lab.py <先> run       銘柄ごと・全部まとめ・合格の線・近い設定（coins.csv・pool.csv・grid.csv・stress.csv）
  python3 -I -W ignore project/tools/sc2_lab.py <先> cb        コインベースの値段で入って出た時（cb.csv）
  python3 -I -W ignore project/tools/sc2_lab.py <先> wf        第3部：BTC と ETH で毎年選び直す（wf.csv・wf_picks.csv・wf_months.csv・wf_fakes.csv）
  python3 -I -W ignore project/tools/sc2_lab.py <先> check3    第3部の月ごとの損益と選び直しを、pandas の別の書き方と比べる
  python3 -I -W ignore project/tools/sc2_lab.py <先> extra     後から足した数え：ETH と BTC に合図がない日だけ・少ない日への偏り・時刻・重なり（other_days.csv・days.csv・hours.csv・overlap.csv）
  python3 -I -W ignore project/tools/sc2_lab.py <先> size      第3部：損切り・量・資金・今のオススメとの組み合わせ（stop.csv・size.csv・combo.csv・trades.csv）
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


# ---------------------------------------------------------------- 第3部：BTC と ETH で毎年選び直す
TWO = ("BTC", "ETH")
WG = [(tf, lo, g, H, side) for tf in (5, 15) for lo in (15, 20, 25) for g in (0.003, 0.004, 0.005, 0.006, 0.007, 0.0085, 0.01) for H in (30, 60, 120, 240) for side in ("両方", "買いだけ")]
MIN10 = 10


def prep():
    X = {}
    for a in TWO:
        x = X[a] = load(a)
        n = len(x["o"])
        x["nt"] = S.nights(n)
        x["mon"] = ((S.START + np.arange(n)).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
        x["sig"] = {(tf, lo): signal(x, tf, 14, lo) for tf in (5, 15) for lo in (15, 20, 25)}
    return X


def months(x, a, key, delay=0, shift=0):
    """1つの設定の月ごとの [費用の前のR（スワップは引く）, 量, 回数]"""
    tf, lo, g, H, side = key
    k, d = x["sig"][tf, lo]
    if side == "買いだけ":
        k, d = k[d > 0], d[d > 0]
    if shift:
        k = (k + shift * S.DAY) % len(x["o"])
        o = np.argsort(k, kind="stable")
        k, d = k[o], d[o]
    q = nb_trades(k, d, x["u"], g, x["can"], H, delay)
    i = k[q] + 1 + delay
    d = d[q].astype(float)
    r = d * (x["o"][i + H] / x["o"][i] - 1) - (d > 0) * (x["nt"][i + H] - x["nt"][i]) * S.RATE[a] / 360
    m, w = x["mon"][i], x["w"][i]
    return np.stack([np.bincount(m, weights=v, minlength=S.NM) for v in (r * w, w, np.ones(len(i)))])


def table(X, delay=0, shift=0):
    return {a: np.stack([months(X[a], a, key, delay, shift) for key in WG]) for a in TWO}


def net_of(T, coins, mult=1.0):
    return sum(T[a][:, 0] - mult * S.COST[a] * T[a][:, 1] for a in coins), sum(T[a][:, 2] for a in coins)


def wtask(sh):
    T = table(XG, 0, sh)
    out = []
    for sn, coins in S.SETS.items():
        net, cnt = net_of(T, coins)
        for K in S.KS:
            out.append(S.stab(S.follow(net, S.pick(net, cnt, K, {"g": np.arange(len(WG))})["g"])))
    return out


XG = {}


def wf():
    t0 = time.time()
    S.MINCNT, S.OUT = MIN10, OUT
    XG.update(prep())
    T = {dl: table(XG, dl) for dl in (0, 1, 2, 5)}
    rng = np.random.default_rng(20261222)
    with get_context("fork").Pool(4) as p:
        F = np.array(p.map(wtask, rng.integers(60, 3392 - 60, 200).tolist()))
    print(f"でたらめ200回まで {time.time() - t0:.0f}秒", flush=True)
    rows, picks, mon = [], [], []
    j = 0
    for sn, coins in S.SETS.items():
        net, cnt = net_of(T[0], coins)
        for K in S.KS:
            pk = S.pick(net, cnt, K, {"g": np.arange(len(WG))})["g"]
            x = S.follow(net, pk)
            a, b, c = S.halves(x)
            m = {q: S.stab(S.follow(net_of(T[0], coins, q)[0], pk)) for q in (2, 3, 5)}
            dl = {t: S.stab(S.follow(net_of(T[t], coins)[0], pk)) for t in (1, 2, 5)}
            f95 = float(np.quantile(F[:, j], 0.95))
            ok = a >= 1 and b >= 0.5 and c >= 0.5 and m[2] >= 0.5 and a > f95
            g0, un = S.follow(sum(T[0][q][:, 0] for q in coins), pk), S.follow(sum(T[0][q][:, 1] for q in coins), pk)
            rows.append(dict(形=f"REB-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}", 銘柄=sn, 選ぶ数=K, 判定="仮の★" if ok else ("△" if a >= 0.5 and m[2] >= 0 else "×"), 安定度_2019年から=r4(a), 前半_2021から23=r4(b), 後半_2024から26=r4(c),
                             費用2倍=r4(m[2]), 費用3倍=r4(m[3]), 費用5倍=r4(m[5]), 一分遅れ=r4(dl[1]), 二分遅れ=r4(dl[2]), 五分遅れ=r4(dl[5]), ニセの95点=r4(f95), ニセが本物以上=int((F[:, j] >= a).sum()),
                             年の増え方パーセント=r4(x.mean() * 6, 2), 最大の落ち込みパーセント=r4(S.maxdd(x), 2), 年の取引回数=r4(S.follow(cnt, pk).sum() / (95 / 12), 0), 一回の動き_費用の前パーセント=r4(100 * g0.sum() / un.sum()),
                             プラスの年=sum(x[y * 12:y * 12 + 12].sum() > 0 for y in range(8)), 休んだ年=sum(len(ix) == 0 for _, ix in pk)))
            mon.append(dict(形=rows[-1]["形"], **{f"{2019 + i // 12}-{i % 12 + 1:02d}": r4(v) for i, v in enumerate(x)}))
            for b0, ix in pk:
                for n, i in enumerate(ix.tolist()):
                    tf, lo, g, H, side = WG[i]
                    if K <= 3:
                        picks.append(dict(形=rows[-1]["形"], 年=2017 + b0 // 12, 順位=n + 1, 設定=f"{tf}分足・{lo}/{100 - lo}・荒れ{100 * g:g}%・{H}分・{side}", その年のR=r4(net[i, b0:min(b0 + 12, S.NM)].sum(), 2), その年の回数=int(cnt[i, b0:min(b0 + 12, S.NM)].sum())))
            j += 1
    S.writer("wf.csv", rows)
    S.writer("wf_picks.csv", picks)
    S.writer("wf_months.csv", mon)
    S.writer("wf_fakes.csv", [dict(回=i + 1, **{r["形"]: r4(v) for r, v in zip(rows, f)}) for i, f in enumerate(F)])
    print(pd.DataFrame(rows).to_string(index=False))


def check3():
    """設定ごとの月の損益（スワップ・量こみ）と、選び直しの9行を、別の書き方で数え直す"""
    from zoneinfo import ZoneInfo
    S.MINCNT = MIN10
    X = prep()
    rng = np.random.default_rng(11)
    worst = [0.0, 0.0]
    broke = np.inf
    ntr = 0
    for a in TWO:
        x = X[a]
        t = pd.DatetimeIndex(S.START + np.arange(len(x["o"])))
        f = pd.DataFrame({k: x[k] for k in "ohlc"}, index=t)
        pc = f.c.shift(5)
        tr = np.fmax(f.h.rolling(5).max(), pc) - np.fmin(f.l.rolling(5).min(), pc)
        u = (tr.rolling(240).mean() / f.c).to_numpy()
        dd = f.resample("1D").agg({"o": "first", "h": "max", "l": "min", "c": "last"})
        dtr = np.fmax(dd.h, dd.c.shift()) - np.fmin(dd.l, dd.c.shift())
        atr = dtr.rolling(14).mean().shift()
        for z in rng.choice(len(WG), 6, replace=False):
            tf, lo, g, H, side = WG[z]
            c = f.c.resample(f"{tf}min").last()
            e = c.diff()
            up, dn = e.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-e).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
            r = 100 * up / (up + dn)
            sg = (r < lo).astype(int) - (r > 100 - lo).astype(int)
            hit = sg[(sg != 0) & (sg != sg.shift())]
            R = {}
            free = t[0]
            for b, d in hit.items():
                t0 = b + pd.Timedelta(minutes=tf)
                i = int((t0 - t[0]) / pd.Timedelta(minutes=1))
                if (side == "買いだけ" and d < 0) or t0 < free or i >= len(t) - 305 or i < S.WARM or not (x["ok"][i] and x["ok"][i - 1]) or i < int(np.flatnonzero(x["can"])[0]) or not u[i - 1] >= g:
                    continue
                t1 = t0 + pd.Timedelta(minutes=H)
                free = t1
                m = d * (f.o.iat[i + H] / f.o.iat[i] - 1)
                if d > 0:
                    n0, n1 = t0.tz_localize("UTC").tz_convert(ZoneInfo("America/New_York")), t1.tz_localize("UTC").tz_convert(ZoneInfo("America/New_York"))
                    cut = n0.normalize() + pd.Timedelta(hours=17)
                    if n0 < cut <= n1:
                        m -= (3 if cut.dayofweek == 4 else (0 if cut.dayofweek > 4 else 1)) * S.RATE[a] / 360
                w = f.o.iat[i] / atr.iat[i // S.DAY]
                k = (t0.year - 2017) * 12 + t0.month - 1
                q = R.setdefault(k, [0.0, 0.0, 0])
                q[0] += m * w
                q[1] += w
                q[2] += 1
                ntr += 1
            A = months(x, a, WG[z])
            B = np.zeros_like(A)
            for k, q in R.items():
                B[:, k] = q
            assert np.isfinite(A).all() and np.isfinite(B).all() and len(R) > 3
            Z = months(x, a, (tf, lo, g, 60 if H != 60 else 120, side))     # わざと違う設定。差が出なければ、この確かめ自体が働いていない
            broke = min(broke, float(np.abs(Z - B)[0].max()))
            worst[0] = max(worst[0], float(np.abs(A - B)[:2].max()))
            worst[1] = max(worst[1], float(np.abs(A - B)[2].max()))
    T = table(X)
    W = pd.read_csv(os.path.join(OUT, "wf.csv")).set_index("形")
    gap = 0.0
    for sn, coins in S.SETS.items():
        net, cnt = net_of(T, coins)
        for K in S.KS:
            v = []
            for y in range(2019, 2027):
                n = (y - 2017) * 12
                can = []
                for j in range(len(WG)):
                    h = net[j][S.M0:n]
                    if cnt[j][S.M0:n].sum() / (len(h) / 12) >= 10 and h.mean() > 0:
                        can.append((-h.mean() / h.std(ddof=1), j))
                top = [j for _, j in sorted(can)[:K]]
                for mm in range(n, min(n + 12, net.shape[1])):
                    v.append(np.mean([net[j][mm] for j in top]) if top else 0.0)
            v = np.array(v)
            nm = f"REB-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}"
            gap = max(gap, abs(v.mean() / v.std(ddof=1) * 12 ** 0.5 - W.loc[nm, "安定度_2019年から"]))
    print(f"月ごとの損益：12通り・{ntr}回の取引で差は最大{worst[0]:.1e}、回数の差は最大{worst[1]:.0f}（持つ時間をわざと変えると、差は小さい所でも{broke:.2f}R）　／　選び直し9行の安定度の差は最大{gap:.1e}")


@nb.njit(cache=True)
def nb_stop(o, h, l, i, d, H, sl):
    """sl（割合、0＝なし）の損切りつきの値動きと、途中のいちばん悪い所"""
    r, w = np.zeros(len(i)), np.zeros(len(i))
    for j in range(len(i)):
        t, s = i[j], d[j]
        e = o[t]
        r[j] = s * (o[t + H] / e - 1)
        for q in range(t, t + H):
            b = s * ((l[q] if s > 0 else h[q]) / e - 1)
            if b < w[j]:
                w[j] = b
            if sl > 0:
                g = s * (o[q] / e - 1)
                if q > t and g <= -sl:
                    r[j] = g
                    w[j] = min(w[j], g)
                    break
                if b <= -sl:
                    r[j] = -sl
                    break
    return r, w


def size():
    S.OUT = OUT
    X = prep()
    TR = {}
    for a in TWO:
        x = X[a]
        i, d, r, w = trades(x, **{k: MAIN[k] for k in ("tf", "n", "lo", "wild", "H")})
        g = i >= I19
        TR[a] = i[g], d[g], r[g] - (d[g] > 0) * (x["nt"][i[g] + 60] - x["nt"][i[g]]) * S.RATE[a] / 360
    st = []
    for side in ("両方", "買いだけ"):
        for sl in (0, 0.02, 0.03, 0.05, 0.08, 0.10):
            for sn, coins in S.SETS.items():
                v = []
                for a in coins:
                    i, d, r = TR[a]
                    q = d > 0 if side == "買いだけ" else np.ones(len(d), bool)
                    y, m = nb_stop(X[a]["o"], X[a]["h"], X[a]["l"], i[q], d[q], 60, sl)
                    v.append(np.stack([i[q], y - S.COST[a], m]))
                v = np.concatenate(v, 1)
                st.append(dict(銘柄=sn, 向き=side, 損切り=f"{100 * sl:g}%" if sl else "なし", 取引回数=v.shape[1], 一回の平均=r4(100 * v[1].mean()), t値=r4(tday((v[0] // S.DAY).astype(int), v[1]), 2), 合計パーセント=r4(100 * v[1].sum(), 1),
                               勝率=r4(100 * (v[1] > 0).mean(), 1), 一番の負け=r4(100 * v[1].min(), 2), 途中の一番悪い所=r4(100 * v[2].min(), 2)))
    S.writer("stop.csv", st)
    tr = []
    for a in TWO:
        for i, d, r in zip(*TR[a]):
            t = S.START + int(i) + 9 * 60
            tr.append(dict(銘柄=a, 入った時_日本時間=str(t).replace("T", " "), 向き="買い" if d > 0 else "売り", 値段=r4(X[a]["o"][int(i)], 2), 直近4時間の5分の値幅パーセント=r4(100 * X[a]["u"][int(i) - 1], 3), 値動きパーセント_費用の後=r4(100 * (r - S.COST[a]), 3)))
    tr.sort(key=lambda q: q["入った時_日本時間"])
    S.writer("trades.csv", tr)
    sz = []
    for side in ("両方", "買いだけ"):
        for sn, coins in S.SETS.items():
            v = np.concatenate([np.stack([TR[a][0][q], TR[a][2][q], np.full(q.sum(), S.COST[a])]) for a in coins for q in [TR[a][1] > 0 if side == "買いだけ" else np.ones(len(TR[a][1]), bool)]], 1)
            v = v[:, np.argsort(v[0], kind="stable")]
            yr = (S.START + v[0].astype(np.int64)).astype("datetime64[Y]").astype(int) + 1970
            for mult in (1, 3):
                r = v[1] - mult * v[2]
                for m in (0.25, 0.5, 1.0, 2.0):
                    e = np.r_[1.0, np.cumprod(np.maximum(1 + m * r, 0))]
                    dd = float((1 - e / np.maximum.accumulate(e)).max())
                    mo = np.bincount(((S.START + v[0].astype(np.int64)).astype("datetime64[M]").astype(int) - 588), weights=m * r, minlength=95)
                    sz.append(dict(銘柄=sn, 向き=side, 費用=f"{mult}倍", 量_資金の何倍=m, 一年の増え方_複利=r4(100 * (e[-1] ** (12 / 95) - 1), 1), 最大の落ち込み=r4(100 * dd, 1), 一番悪い1回=r4(100 * m * r.min(), 1), 一番悪い月=r4(100 * mo.min(), 1), プラスの年=sum(r[yr == y].sum() > 0 for y in range(2019, 2027)),
                                   年2023から26の増え方=r4(100 * (np.prod(1 + m * r[yr >= 2023]) ** (12 / 47) - 1), 1), 安定度=r4(S.stab(mo), 2)))
    S.writer("size.csv", sz)
    import csv
    q = list(csv.reader(open(os.path.join(HERE, "..", "research", "start_time", "months.csv"), encoding="utf-8")))
    j = q[0].index("RB2-BE-1｜9時と21時")
    rb = {k[0][:7]: float(k[j]) for k in q[1:] if k[j] != ""}
    lab = [f"{2019 + i // 12}-{i % 12 + 1:02d}" for i in range(95)]
    A = np.array([rb[k] for k in lab])
    wm = {k["形"]: np.array([float(k[t]) for t in lab]) for k in csv.DictReader(open(os.path.join(OUT, "wf_months.csv"), encoding="utf-8"))}
    co = []
    for k, B in wm.items():
        z = A / A.std(ddof=1) + B / B.std(ddof=1)
        c = S.halves(z)
        co.append(dict(形=k, 相関=r4(np.corrcoef(A, B)[0, 1]), RB2BE1だけ=r4(S.stab(A)), この形だけ=r4(S.stab(B)), 半分ずつ=r4(c[0]), 半分ずつ_2021から23=r4(c[1]), 半分ずつ_2024から26=r4(c[2])))
    S.writer("combo.csv", co)
    for f in ("stop", "size", "combo"):
        print(pd.read_csv(os.path.join(OUT, f + ".csv")).to_string(index=False))


def extra():
    """後から足した数え：少ない日に頼っていないか、何時に出るか、BTC と ETH が重なるか"""
    S.OUT = OUT
    z = np.load(os.path.join(DST, "reb.npz"))
    rows, hrs, ov = [], [], []
    for nm, cs in (("BTC と ETH", TWO), ("ETH", ("ETH",)), ("BTC", ("BTC",)), ("見ていない11銘柄", NEW)):
        i, d, r = (np.concatenate([z[f"{a}_{q}"] for a in cs]) for q in "idr")
        c = np.concatenate([np.full(len(z[a + "_i"]), S.COST.get(a, COSTX)) for a in cs])
        g = i >= I19
        i, d, r = i[g], d[g], (r - c)[g]
        day = i // S.DAY
        u, q = np.unique(day, return_inverse=True)
        t = np.bincount(q, weights=r)
        o = np.argsort(-t)
        for n in (0, 5, 10, 20):
            k = ~np.isin(day, u[o[:n]])
            rows.append(dict(銘柄=nm, 除いた日=f"利益の大きい{n}日を除く" if n else "全部", 取引回数=int(k.sum()), 一回の平均_費用の後=r4(100 * r[k].mean()), t値=r4(tday(day[k], r[k]), 2), 合計パーセント=r4(100 * r[k].sum(), 1),
                             全部の利益に対する割合=r4(100 * r[k].sum() / r.sum(), 1), 除いた日の例="・".join(str((S.START + int(e) * S.DAY).astype("datetime64[D]")) for e in u[o[:n]][:5])))
        h = ((i % S.DAY) // 60 + 9) % 24
        for b in range(0, 24, 3):
            k = (h >= b) & (h < b + 3)
            hrs.append(dict(銘柄=nm, 日本時間=f"{b}〜{b + 3}時", 取引回数=int(k.sum()), 割合=r4(100 * k.mean(), 1), 一回の平均_費用の後=r4(100 * r[k].mean()) if k.any() else ""))
    bi, ei = (z[a + "_i"][z[a + "_i"] >= I19] for a in TWO)
    ov.append(dict(BTCの取引=len(bi), ETHの取引=len(ei), BTCのうちETHと60分以内に重なる割合=r4(100 * np.mean([(np.abs(ei - t) < 60).any() for t in bi]), 1), ETHのうちBTCと重なる割合=r4(100 * np.mean([(np.abs(bi - t) < 60).any() for t in ei]), 1)))
    seen = np.unique(np.concatenate([z[a + "_i"] // S.DAY for a in TWO]))
    near = np.unique(np.concatenate([seen - 1, seen, seen + 1]))
    sp = []
    for nm, keep in (("全部の日", lambda q: np.ones(len(q), bool)), ("ETH か BTC に合図が出た日", lambda q: np.isin(q, seen)), ("ETH にも BTC にも合図がない日", lambda q: ~np.isin(q, seen)), ("合図の前の日・次の日も除いた日", lambda q: ~np.isin(q, near))):
        i, r = (np.concatenate([z[f"{a}_{q}"] for a in NEW]) for q in "ir")
        who = np.concatenate([np.full(len(z[a + "_i"]), a) for a in NEW])
        g = (i >= I19) & keep(i // S.DAY)
        i, r, who = i[g], r[g] - COSTX, who[g]
        f = [r4(100 * r[per(i, *q)].mean()) for q in ((2019, 2020), (2021, 2023), (2024, 2026))]
        sp.append(dict(日の分け方=nm, 取引回数=len(i), 日の数=len(np.unique(i // S.DAY)), 一回の平均_費用の後=r4(100 * r.mean()), t値=r4(tday(i // S.DAY, r), 2), プラスの銘柄=f"{sum(r[who == a].mean() > 0 for a in NEW)}/11", 年2019から20=f[0], 年2021から23=f[1], 年2024から26=f[2]))
    S.writer("other_days.csv", sp)
    print(pd.DataFrame(sp).to_string(index=False))
    S.writer("days.csv", rows)
    S.writer("hours.csv", hrs)
    S.writer("overlap.csv", ov)
    for q in (rows, hrs, ov):
        print(pd.DataFrame(q).to_string(index=False))


if __name__ == "__main__":
    {"check": check, "run": run, "cb": cb, "wf": wf, "check3": check3, "size": size, "extra": extra}[sys.argv[2]]()
