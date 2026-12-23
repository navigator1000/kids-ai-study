#!/usr/bin/env python3
"""荒れた時の逆張り（REB）の出口を選び直す（2026-12-23、計画書 research/reb_exit.md）。

使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> coins   13銘柄で300通りの出口を並べ、見終わった金にも当てる（coins.csv・gold_seen.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（金の2019〜2024年の成績は出さない）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> wf      確かめ2：BTC と ETH で毎年選び直す（wf.csv・exit_picks.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> asklist 金の買値の1分足を取る日の一覧（<1分足>/list_ask.txt。成績は出さない）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> run     確かめ1：金の2019〜2024年
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> three   確かめ3：3つの市場で一緒に（wf と run の後）

出口は (持つ時間の上限, 損切り, 利確, RSI が50に戻ったら出るか)。損切り・利確は、合図の時の「5分間の値幅」の平均の何倍か（0＝なし）。
"""
import itertools
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc7_lab as M7  # noqa: E402
import numba as nb  # noqa: E402

G, R, S, L, DAY = M7.G, M7.R, M7.S, M7.L, M7.DAY
C = R.C
OUT = os.path.join(HERE, "..", "research", "reb_exit")
GRID = list(itertools.product((30, 60, 90, 120, 240), (0, 5, 8, 12, 16, 20), (0, 3, 5, 8, 12), (0, 1)))
OLD, NEW = (60, 0, 0, 0), (240, 0, 3, 1)
N11 = C.NEW                                                  # BTC と ETH を除く11銘柄
ENT = [(tf, lo, g, side) for tf in (5, 15) for lo in (15, 20, 25) for g in (0.003, 0.004, 0.005, 0.006, 0.007, 0.0085, 0.01) for side in ("両方", "買いだけ")]
WFN = os.path.join(sys.argv[1], "reb2_wf.npz")
GON = os.path.join(sys.argv[2] if len(sys.argv) > 2 else ".", "reb2_gold.npz")
r4 = S.r4


def xname(e):
    H, sl, tp, rx = e
    return f"最長{H}分" + (f"・損切り{sl}倍" if sl else "") + (f"・利確{tp}倍" if tp else "") + ("・RSI50で出る" if rx else "")


# ---------------------------------------------------------------- 1回ずつの取引
@nb.njit(cache=True)
def sim(k, d, u, can, gate, T, o, h, l, c, rr, H, sl, tp, rx, dl, over):
    """k の1分が終わって合図が確定 → k+1+dl の始値で入る。T：実際の時刻（分）。1分より長く空く所（市場が閉まる所）では、その前の終値で出る。
    rr[t]：分 t の始まりまでに確定していた5分足の RSI。over＝1 なら、前の取引が開いていても入る（でたらめな入り用）。戻り値は 入った分・値動き・出た時刻・合図の分"""
    n, free, m = len(o), 0, 0
    I, V, X, K = np.empty(len(k), np.int64), np.empty(len(k)), np.empty(len(k), np.int64), np.empty(len(k), np.int64)
    for j in range(len(k)):
        q = k[j]
        i = q + 1 + dl
        if (not over and i < free) or i + 61 >= n or not can[q + 1] or u[q] < gate or T[i] - T[q] != 1 + dl:
            continue
        s, e, w = d[j], o[i], u[q]
        r, t = 0.0, i
        while True:
            a = s * (o[t] / e - 1)
            if t > i:
                if T[t] - T[i] >= H or (sl > 0 and a <= -sl * w) or (tp > 0 and a >= tp * w) or (rx == 1 and T[t] % 5 == 0 and ((s > 0 and rr[t] >= 50) or (s < 0 and rr[t] <= 50))):
                    r = a
                    x = T[t]
                    break
            lo = s * ((l[t] if s > 0 else h[t]) / e - 1)
            hi = s * ((h[t] if s > 0 else l[t]) / e - 1)
            if sl > 0 and lo <= -sl * w:                      # 同じ1分で両方に届いたら、損切りが先とみなす
                r = -sl * w
                t += 1
                x = T[t - 1] + 1
                break
            if tp > 0 and hi > tp * w:                        # 指値の利確。届いただけでは約定とみなさない
                r = tp * w
                t += 1
                x = T[t - 1] + 1
                break
            if t + 1 >= n or T[t + 1] - T[t] > 1:
                r = s * (c[t] / e - 1)
                t += 1
                x = T[t - 1] + 1
                break
            t += 1
        free = t
        I[m], V[m], X[m], K[m] = i, r, x, q
        m += 1
    return I[:m], V[:m], X[:m], K[:m]


def rsi_at(T, c):
    """分ごとの、始まりまでに確定していた5分足（時計の5分）の RSI(14)"""
    b = T // 5
    last = np.flatnonzero(np.r_[b[1:] != b[:-1], True])
    r = S.rsi(c[last], 14)
    q = np.searchsorted(last, np.arange(len(b)), "left") - 1
    return np.where(q >= 0, r[np.maximum(q, 0)], np.nan)


def go(x, k, d, gate, e, dl=0, over=0):
    return sim(k, d, x["u"], x["can"], gate, x["T"], x["o"], x["h"], x["l"], x["c"], x["rr"], *e, dl, over)


# ---------------------------------------------------------------- 暗号資産
def coin(a):
    x = C.load(a)
    x["T"] = np.arange(len(x["o"]), dtype=np.int64)
    x["rr"] = rsi_at(x["T"], x["c"])
    k, d = C.signal(x, 5, 14, 20)
    x["k"], x["d"] = k, d.astype(np.int64)
    return x


def scan(a):
    """300通りの出口。[出口の番号, 入った分, 値動き, 量, 値幅, 持った分]"""
    x, out = coin(a), []
    for j, e in enumerate(GRID):
        i, g, t, q = go(x, x["k"], x["d"], C.WILD, e)
        out.append(np.c_[np.full(len(i), j), i, g, x["w"][i], x["u"][q], t - i])
    return a, np.concatenate(out)


def summary(z, cost, names=None):
    """z：[出口, 日, 値動き, 量, 年の印, 持った分, 銘柄]"""
    rows = []
    for j, e in enumerate(GRID):
        q = z[z[:, 0] == j]
        n = q[:, 2] - cost
        m, t = G.tday(100 * n, q[:, 1])
        mr, tr = G.tday(n * q[:, 3], q[:, 1])
        r = dict(出口=xname(e), 回数=len(q), 一回の平均パーセント=r4(m), t値=r4(t, 2), 一回のR=r4(mr), Rのt値=r4(tr, 2), 前の年=r4(100 * n[q[:, 4] == 0].mean()), 後の年=r4(100 * n[q[:, 4] == 1].mean()), 勝率=r4(100 * (n > 0).mean(), 1),
                 平均で持った分=r4(q[:, 5].mean(), 0), 一番の負けパーセント=r4(100 * n.min(), 2))
        if names:
            r["プラスの銘柄"] = sum(n[q[:, 6] == c].mean() > 0 for c in range(len(names)))
        rows.append(r)
    return rows


def goldX(seen=True):
    """金の並び（第6部と同じ、荒れた日だけの1分足）。seen：見終わっている2025〜26年"""
    out = []
    if seen:
        for a, t0 in (("XAU25", "2025-02-01"), ("XAU26", "2026-02-01")):
            M, H, *_ = G.as_dk(a)
            d, _ = G.pick_days(H)
            q = np.isin(M["t"] // DAY, d)
            out += [(x, int(np.datetime64(t0, "m").astype(np.int64))) for x in (G.prep(x, G.daily_atr(H)) for x in G.chunks({k: v[q] for k, v in M.items()}, H, d))]
    else:
        out = [(x, int(np.datetime64("2019-01-01", "m").astype(np.int64))) for x in G.load()[2]]
    for x, _ in out:
        x["T"] = x["t"].astype(np.int64)
        x["rr"] = rsi_at(x["T"], x["c"])
    return out


def gold(X, e=NEW, gate=None, dl=0, awake=False):
    """金の取引の一覧"""
    rows = []
    for z, (x, t0) in enumerate(X):
        k, d = x["k"], x["d"].astype(np.int64)
        if awake:
            h = M7.hand(x["t"][k])
            k, d = k[h], d[h]
        i, g, t, q = go(x, k, d, G.U0 if gate is None else gate, e, dl)
        b = x["t"][i] >= t0
        rows.append(pd.DataFrame(dict(t=x["t"][i], side=np.sign(d[np.searchsorted(k, q)]), g=g, w=x["w"][i], u=x["u"][q], H=t - x["t"][i], z=z, i=i))[b])
    return pd.concat(rows, ignore_index=True)


def coins():
    S.OUT, t0 = OUT, time.time()
    with get_context("fork").Pool(4) as p:
        A = dict(p.imap_unordered(scan, C.ALL))
    z = []
    for c, a in enumerate(C.ALL):
        v = A[a][A[a][:, 1] >= C.I19]
        z.append(np.c_[v[:, 0], v[:, 1] // DAY, v[:, 2], v[:, 3], v[:, 1] >= C.I19 + 1096 * DAY, v[:, 5], np.full(len(v), c)])
    rows = summary(np.concatenate(z), C.COSTX, C.ALL)
    S.writer("coins.csv", rows)
    D = pd.DataFrame(rows)
    print("13銘柄", round(time.time() - t0), "秒。t 値の高い順"); print(D.sort_values("Rのt値", ascending=False).head(8).to_string())
    assert xname(NEW) == D.sort_values("Rのt値", ascending=False).iloc[0]["出口"]
    X, z = goldX(), []
    for j, e in enumerate(GRID):
        T = gold(X, e)
        z.append(np.c_[np.full(len(T), j), T.t // DAY, T.g, T.w, T.t >= int(np.datetime64("2026-01-01", "m").astype(np.int64)), T.H])
    g = summary(np.concatenate(z), G.COST)
    S.writer("gold_seen.csv", g)
    E = pd.DataFrame(g)
    print("見終わった金"); print(E.iloc[[GRID.index(e) for e in (OLD, (60, 0, 3, 0), (120, 0, 3, 1), (240, 0, 0, 1), (240, 0, 3, 0), NEW, (240, 0, 5, 1), (240, 8, 3, 1), (240, 12, 3, 1))]].to_string())
    q = np.array([e[1] == 0 for e in GRID])
    print("300通りの良さの並びの相関（13銘柄と金）", round(float(D["一回のR"].corr(E["一回のR"], method="spearman")), 2), "損切りなしの50通り", round(float(D["一回のR"][q].corr(E["一回のR"][q], method="spearman")), 2))


# ---------------------------------------------------------------- 確かめ2：毎年選び直す
XW = {}


def table(e, sh=0, dl=0):
    """84通りの入り方の、月ごとの [費用の前のR（スワップは引く）, 量, 回数]"""
    out = {}
    for a, x in XW.items():
        v = np.zeros((len(ENT), 3, S.NM))
        for j, (tf, lo, g, side) in enumerate(ENT):
            k, d = x["sig"][tf, lo]
            if side == "買いだけ":
                k, d = k[d > 0], d[d > 0]
            if sh:
                k = (k + sh * DAY) % len(x["o"])
                o = np.argsort(k, kind="stable")
                k, d = k[o], d[o]
            i, r, t, q = go(x, k, d.astype(np.int64), g, e, dl)
            s = d[np.searchsorted(k, q)]
            r = r - (s > 0) * (x["nt"][np.minimum(t, len(x["nt"]) - 1)] - x["nt"][i]) * S.RATE[a] / 360
            for n, w in enumerate((r * x["w"][i], x["w"][i], np.ones(len(i)))):
                v[j, n] = np.bincount(x["mon"][i], weights=w, minlength=S.NM)
        out[a] = v
    return out


def walk(TB, ey, sn, K, mult=1.0, TS=None):
    """ey：年ごとの出口。その年に選んだ出口で過去を数え直して、入り方の上位 K 個を選ぶ。TS：成績を数える側（遅れなど）だけを替える時"""
    x, cnt, pk = np.zeros(S.NM - S.M1), 0, []
    for y, b in enumerate(range(S.M1, S.NM, 12)):
        net, n = C.net_of(TB[ey[y]], S.SETS[sn])
        tr = net[:, S.M0:b]
        sc = np.where((n[:, S.M0:b].sum(1) / ((b - S.M0) / 12) >= C.MIN10) & (tr.mean(1) > 0), S.st_rows(tr), -np.inf)
        k = np.argsort(-sc, kind="stable")[:K]
        k = k[np.isfinite(sc[k])]
        e = min(b + 12, S.NM)
        if len(k):
            x[b - S.M1:e - S.M1] = C.net_of((TS or TB)[ey[y]], S.SETS[sn], mult)[0][k, b:e].mean(0)
            cnt += n[k, b:e].sum(1).mean()
        pk.append(k)
    return x, cnt, pk


FORMS = [(sn, K) for sn in S.SETS for K in S.KS]
EY = []


def wtask(sh):
    TB = {e: table(e, sh) for e in set(EY)}
    return np.array([walk(TB, EY, sn, K)[0] for sn, K in FORMS])


def exit_years():
    """毎年1月に、11銘柄のその前までの成績だけで選んだ出口"""
    with get_context("fork").Pool(4) as p:
        A = dict(p.imap_unordered(scan, N11))
    Z = np.concatenate(list(A.values()))
    out, rows = [], []
    for y in range(8):
        b = int((np.datetime64(f"{2019 + y}-01-01", "m") - S.START).astype(int))
        z = Z[Z[:, 1] + 240 < b]
        t = np.array([G.tday((q[:, 2] - C.COSTX) * q[:, 3], q[:, 1] // DAY)[1] for q in (z[z[:, 0] == j] for j in range(len(GRID)))])
        j = int(np.argmax(t))
        out.append(GRID[j])
        rows.append(dict(年=2019 + y, 選んだ出口=xname(GRID[j]), Rのt値=r4(t[j], 2), 六十分で出る形のt値=r4(t[GRID.index(OLD)], 2), 本筋の形のt値=r4(t[GRID.index(NEW)], 2), 本筋の形の順位=int((t > t[GRID.index(NEW)]).sum()) + 1, 使った取引=int((z[:, 0] == j).sum())))
    return out, rows


def wprep():
    for a, x in C.prep().items():
        x["T"] = np.arange(len(x["o"]), dtype=np.int64)
        x["rr"] = rsi_at(x["T"], x["c"])
        XW[a] = x


def wf():
    S.OUT, t0 = OUT, time.time()
    ey, rows = exit_years()
    S.writer("exit_picks.csv", rows)
    print(pd.DataFrame(rows).to_string(), flush=True)
    EY[:] = ey
    wprep()
    use = set(ey) | {NEW, OLD}
    TB = {e: table(e) for e in use}
    T5 = {e: table(e, dl=5) for e in use}
    with get_context("fork").Pool(4) as p:
        F = np.array(p.map(wtask, np.random.default_rng(20261222).integers(60, 3392 - 60, 200).tolist()))
    print("でたらめ200回まで", round(time.time() - t0), "秒", flush=True)
    rows, keep, picks = [], {}, []
    for j, (sn, K) in enumerate(FORMS):
        x, cnt, pk = walk(TB, ey, sn, K)
        a, b, c = R.three(x)
        m = {q: S.stab(walk(TB, ey, sn, K, q)[0]) for q in (2.0, 3.0)}
        f95 = float(np.quantile([S.stab(q) for q in F[:, j]], 0.95))
        ok = a >= 1 and b >= 0.5 and c >= 0.5 and m[2.0] >= 0.5 and a > f95
        nm = {"BTC": "BTC", "ETH": "ETH", "BTC・ETH": "BE"}[sn]
        keep[f"x{j}"] = x
        rows.append(dict(形=f"REB2-{nm}-{K}", 判定="★（仮）" if ok else ("△" if a >= 0.5 and m[2.0] >= 0 else "×"), 安定度_2019年から=r4(a, 2), 前半_2021から23=r4(b, 2), 後半_2024から26=r4(c, 2), 費用2倍=r4(m[2.0], 2), 費用3倍=r4(m[3.0], 2), 五分遅れ=r4(S.stab(walk(TB, ey, sn, K, TS=T5)[0]), 2),
                         ニセの95点=r4(f95, 2), ニセが本物以上=int(sum(S.stab(q) >= a for q in F[:, j])), 一年パーセント=r4(6 * x.mean(), 2), 落ち込みパーセント=r4(0.5 * R.maxdd(x), 2), 年の回数=r4(cnt / (95 / 12), 0),
                         出口をずっと本筋の形=r4(S.stab(walk(TB, [NEW] * 8, sn, K)[0]), 2), 出口をずっと60分=r4(S.stab(walk(TB, [OLD] * 8, sn, K)[0]), 2)))
        if K == 1:
            picks += [dict(形=rows[-1]["形"], 年=2019 + y, 入り方="・".join(f"{ENT[i][0]}分足 {ENT[i][1]}/{100 - ENT[i][1]} 荒れ{100 * ENT[i][2]:g}% {ENT[i][3]}" for i in k)) for y, k in enumerate(pk)]
    S.writer("wf.csv", rows)
    S.writer("wf_picks.csv", picks)
    j = FORMS.index(R.MAIN)
    np.savez(WFN, F=F[:, j], x2=walk(TB, ey, *R.MAIN, 2.0)[0], x3=walk(TB, ey, *R.MAIN, 3.0)[0], d5=walk(TB, ey, *R.MAIN, TS=T5)[0], x=keep[f"x{j}"], x_be3=keep[f"x{FORMS.index(('BTC・ETH', 3))}"], x_be10=keep[f"x{FORMS.index(('BTC・ETH', 10))}"])
    print(pd.DataFrame(rows).to_string())


# ---------------------------------------------------------------- 確かめ1：金
def pool(X, e=NEW, gate=None):
    """荒れた時に入れる分すべての、買いと売りの結果 [時刻, 買いの値動き, 売りの値動き, 量]"""
    out = []
    for x, t0 in X:
        i = np.flatnonzero(x["can"] & (np.r_[0, x["u"][:-1]] >= (G.U0 if gate is None else gate)) & (x["t"] >= t0))
        i = i[i + 61 < len(x["t"])]
        if not len(i):
            continue
        v = [go(x, i - 1, np.full(len(i), s, np.int64), 0.0, e, 0, 1) for s in (1, -1)]
        assert (v[0][0] == i).all() and (v[1][0] == i).all()
        out.append(np.c_[x["t"][i], v[0][1], v[1][1], x["w"][i]])
    return np.concatenate(out)


def asklist():
    """本番と60分の形で、入った日と出た日（成績は見ない）"""
    X = goldX(False)
    T = pd.concat([gold(X, e)[["t", "H"]] for e in (NEW, OLD)])
    q = np.unique(np.r_[T.t // DAY, (T.t + T.H) // DAY])
    os.makedirs(os.path.join(G.DKM, "ask"), exist_ok=True)
    with open(os.path.join(G.DKM, "list_ask.txt"), "w") as f:
        for s in (str(np.datetime64(int(v), "D")) for v in q):
            f.write(f"XAUUSD/{s[:4]}/{int(s[5:7]) - 1:02d}/{s[8:]}/ASK_candles_min_1.bi5\t{os.path.join(G.DKM, 'ask', s)}.bi5\n")
    print("買値を取る日", len(q))


def quoted(X, T, e, A):
    """本当の売値（ask）と買値（bid）で動かした1回の損益と、入る時の差。A：ask の1分足の辞書 {時刻: (o, h, l, c)}"""
    H, sl, tp, rx = e
    v, sp = np.full(len(T), np.nan), np.full(len(T), np.nan)
    for n, r in enumerate(T.itertuples()):
        x = X[r.z][0]
        a0 = A.get(int(r.t))
        if a0 is None:
            continue
        s, i = r.side, r.i
        ent = a0[0] if s > 0 else x["o"][i]
        sp[n] = a0[0] / x["o"][i] - 1
        t, last = i, a0
        while True:
            q = A.get(int(x["t"][t]))                          # 出る側：買いは bid、売りは ask。ask の足がない分は、前の差で補う
            if q is None:
                gap = last[3] - x["c"][t - 1] if t > i else a0[0] - x["o"][i]
                q = tuple(x[k][t] + gap for k in "ohlc")
            last = q
            o, h, l, c = (x[k][t] for k in "ohlc") if s > 0 else q
            g = s * (o / ent - 1)
            if t > i and (x["t"][t] - x["t"][i] >= H or (tp > 0 and g >= tp * r.u) or (rx and x["t"][t] % 5 == 0 and ((s > 0 and x["rr"][t] >= 50) or (s < 0 and x["rr"][t] <= 50)))):
                v[n] = g
                break
            if tp > 0 and s * ((h if s > 0 else l) / ent - 1) > tp * r.u:
                v[n] = tp * r.u
                break
            if t + 1 >= len(x["t"]) or x["t"][t + 1] - x["t"][t] > 1:
                v[n] = s * (c / ent - 1)
                break
            t += 1
    return v, sp


def run():
    S.OUT = OUT
    X, XS = goldX(False), goldX()
    T, T0, B, B0 = gold(X), gold(X, OLD), gold(XS), gold(XS, OLD)
    y = T.t.to_numpy().astype("datetime64[m]").astype("datetime64[Y]").astype(int) + 1970
    s, s2, s0 = G.summ(T), G.summ(T, 2 * G.COST), G.summ(T0)
    m = lambda z: float(((z.g - G.COST) * z.w).mean())          # noqa: E731
    P = pool(X)
    rng, Z, sd = np.random.default_rng(20261223), [], T.side.to_numpy()
    for _ in range(4000):
        i = rng.integers(0, len(P), len(T))
        Z.append(((np.where(sd > 0, P[i, 1], P[i, 2]) - G.COST) * P[i, 3]).mean())
    Z = np.array(Z)
    a, b = T[y <= 2021], T[y >= 2022]
    ln = [("1. 費用を引いた1回の平均がプラスで、日ごとの t が2以上", f"{s['一回のR']:+.4f}R（{s['費用を引いた後パーセント']:+.3f}%）、t {s['t値']}", s["一回のR"] > 0 and s["t値"] >= 2), ("2. 費用2倍でもプラス", f"{s2['一回のR']:+.4f}R", s2["一回のR"] > 0),
          ("3. 2019〜21年と2022〜24年がどちらもプラス", f"{m(a):+.4f}R（{len(a)}回）・{m(b):+.4f}R（{len(b)}回）", m(a) > 0 and m(b) > 0), ("4. 荒れた時のでたらめな入り4,000回の95%より上", f"上から{100 * (Z >= m(T)).mean():.1f}%（95%点 {np.quantile(Z, 0.95):+.4f}R）", m(T) > np.quantile(Z, 0.95)),
          ("5. 60分で出る形より1回の平均が高い", f"{s0['一回のR']:+.4f}R → {s['一回のR']:+.4f}R", s["一回のR"] > s0["一回のR"])]
    S.writer("lines.csv", [dict(合格の線=q, 結果=v, 判定="○" if g else "×") for q, v, g in ln])
    for q in ln:
        print(q)
    al = pd.concat([T, B], ignore_index=True)
    rows = [dict(期間="2019〜2024年（見ていない年）", **s), dict(期間="　同じ年を60分で出る形で", **s0)] + [dict(期間=f"{v}年", **G.summ(T[y == v])) for v in range(2019, 2025) if (y == v).sum()]
    rows += [dict(期間="買いだけ", **G.summ(T[T.side > 0])), dict(期間="売りだけ", **G.summ(T[T.side < 0])), dict(期間="見終わった2025〜26年", **G.summ(B)), dict(期間="2019〜2026年の全部", **G.summ(al))]
    S.writer("main.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print("平均で持った分", round(T.H.mean()), "　一番の負け", round(100 * (T.g.min() - G.COST), 2), "%　市場が閉まって出た回", int(((T.t + T.H) % 60 == 0).sum()))
    # ランキングの物差し（金だけ）
    keep = np.setdiff1d(np.arange(95), (72, 84))
    F = gfakes(X, XS, T, B)
    f95 = float(np.quantile([S.stab(q[keep]) for q in F], 0.95))
    rows = []
    for n, tr, c in (("REB2（本筋）", al, 1), ("REB2・費用2倍", al, 2), ("REB2・費用3倍", al, 3), ("60分で出る形", pd.concat([T0, B0]), 1), ("60分で出る形・費用2倍", pd.concat([T0, B0]), 2)):
        v = G.monthly(tr, c * G.COST)
        k = lambda i0, i1: r4(S.stab(v[keep[(keep >= i0) & (keep < i1)]]), 2)      # noqa: E731
        rows.append(dict(形=n, 二〇一九年から=k(0, 95), 二〇一九から二四年=k(0, 72), 二〇二一から二三年=k(24, 60), 二〇二四から二六年=k(60, 95), 一年パーセント=r4(6 * v[keep].mean(), 2), 落ち込みパーセント=r4(0.5 * R.maxdd(v[keep]), 2), 取引のない月の割合=r4(100 * (v[keep] == 0).mean(), 0), 年の回数=r4(len(tr) / (len(keep) / 12), 1)))
    r = rows[0]
    star = all(q[2] for q in ln) and r["二〇一九年から"] >= 1 and r["二〇二一から二三年"] >= 0.5 and r["二〇二四から二六年"] >= 0.5 and rows[1]["二〇一九年から"] >= 0.5 and r["二〇一九年から"] > f95
    S.writer("rank.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print("でたらめ200組の95%点", round(f95, 2), "　確かめ1", "合格" if all(q[2] for q in ln) else "不合格", "　金だけの判定", "★（仮）" if star else "★ではない")
    # 参考
    rows = []
    for n, kw in [("本筋と同じ", {})] + [(xname(e), dict(e=e)) for e in (OLD, (60, 0, 3, 0), (120, 0, 3, 1), (240, 0, 0, 1), (240, 0, 3, 0), (240, 0, 5, 1), (240, 8, 3, 1), (240, 12, 3, 1), (240, 16, 3, 1))] + [(f"入るのが{v}分遅れ", dict(dl=v)) for v in (1, 3, 5, 10)] + [("荒れの線0.15%", dict(gate=0.0015)), ("荒れの線0.20%", dict(gate=0.002)), ("手で回す（0〜7時は見送り、5分遅れ）", dict(dl=5, awake=True))]:
        q, q2 = gold(X, **kw), gold(XS, **kw)
        z, z2 = G.summ(q), G.summ(q2)
        rows.append(dict(変えた所=n, **{f"{k}_{t}": v[c] for t, v in (("19から24年", z), ("25から26年", z2)) for k, c in (("回数", "回数"), ("一回パーセント", "費用を引いた後パーセント"), ("t", "パーセントのt値"), ("勝率", "勝率"))}, 一番の負け_19から24年=r4(100 * (q.g.min() - G.COST), 2)))
    S.writer("near.csv", rows)
    print(pd.DataFrame(rows).to_string())
    p = os.path.join(G.DKM, "ask")
    if os.path.isdir(p) and any(q.endswith(".bi5") for q in os.listdir(p)):
        A = {}
        for d in np.unique(np.r_[T.t // DAY, (T.t + T.H) // DAY, T0.t // DAY, (T0.t + T0.H) // DAY]).tolist():
            f = os.path.join(p, str(np.datetime64(int(d), "D")) + ".bi5")
            if os.path.exists(f):
                q = G.bi5(f)
                A.update(zip((int(d) * DAY + q["t"] // 60).tolist(), zip(*[(q[k] / 1000.0).tolist() for k in "ohlc"])))
        rows = []
        for n, q, e in (("REB2（本筋）", T, NEW), ("60分で出る形", T0, OLD)):
            v, sp = quoted(X, q, e, A)
            b = np.isfinite(v)
            yy = q.t.to_numpy().astype("datetime64[m]").astype("datetime64[Y]").astype(int) + 1970
            for t, h in [("2019〜2024年", b)] + [(f"{c}年", b & (yy == c)) for c in range(2019, 2025)]:
                if h.sum():
                    mr, tr = G.tday((v * q.w.to_numpy())[h], q.t.to_numpy()[h] // DAY)
                    rows.append(dict(形=n, 期間=t, 回数=int(h.sum()), 一回パーセント=r4(100 * v[h].mean()), 一回のR=r4(mr), t値=r4(tr, 2), 入る時の差パーセント=r4(100 * sp[h].mean()), 差の上から5パーセント=r4(100 * np.quantile(sp[h], 0.95))))
        S.writer("quotes.csv", rows)
        print(pd.DataFrame(rows).to_string())
    np.savez(GON, T=T[["t", "side", "g", "w", "u", "H"]].to_numpy(), B=B[["t", "side", "g", "w", "u", "H"]].to_numpy(), F=F, D5=pd.concat([gold(X, dl=5), gold(XS, dl=5)])[["t", "side", "g", "w", "u", "H"]].to_numpy(), HA=pd.concat([gold(X, dl=5, awake=True), gold(XS, dl=5, awake=True)])[["t", "side", "g", "w", "u", "H"]].to_numpy())
    T.assign(時刻=T.t.to_numpy().astype("datetime64[m]").astype(str)).rename(columns=dict(side="向き", g="値動き", w="量", u="値幅", H="持った分"))[["時刻", "向き", "値動き", "量", "値幅", "持った分"]].round(6).to_csv(os.path.join(OUT, "trades_gold.csv"), index=False)


def gfakes(X, XS, T, B, n=200, seed=20261224):
    """本物と同じ回数・同じ向きの数だけ、荒れた時のでたらめな分に入った月の損益（出口は同じ）"""
    rng, F, cut = np.random.default_rng(seed), np.zeros((n, 95)), int(np.datetime64("2026-01-01", "m").astype(np.int64))
    PS = pool(XS)
    for p, q in ((pool(X) if X else None, T), (PS[PS[:, 0] < cut], B[B.t < cut]), (PS[PS[:, 0] >= cut], B[B.t >= cut])):
        if p is None or not len(q):
            continue
        m, sd = M7.mon(p[:, 0]), q.side.to_numpy()
        for j in range(n):
            i = rng.integers(0, len(p), len(q))
            F[j] += np.bincount(m[i], (np.where(sd > 0, p[i, 1], p[i, 2]) - G.COST) * p[i, 3], 95)[:95]
    return F


# ---------------------------------------------------------------- 確かめ3：3つ一緒に
def three():
    S.OUT = OUT
    w, z = np.load(WFN), np.load(GON)
    fr = lambda a: pd.DataFrame(a, columns=["t", "side", "g", "w", "u", "H"])      # noqa: E731
    AU = pd.concat([fr(z["T"]), fr(z["B"])], ignore_index=True)
    c, g = w["x"], G.monthly(AU)
    y, y2 = c + g, w["x2"] + G.monthly(AU, 2 * G.COST)
    f = np.array([S.stab(a + b) for a, b in zip(w["F"], z["F"])])
    q95, s, s0 = float(np.quantile(f, 0.95)), R.three(y), S.stab(c)
    ln = [("1. 2019年からの安定度1.0以上", f"{s[0]:.3f}", s[0] >= 1), ("2. 2021〜23年と2024〜26年がどちらも0.5以上", f"{s[1]:.2f}・{s[2]:.2f}", s[1] >= 0.5 and s[2] >= 0.5), ("3. 費用2倍で0.5以上", f"{S.stab(y2):.2f}", S.stab(y2) >= 0.5),
          ("4. でたらめな入り200組の95%点より上", f"95%点 {q95:.2f}、本物以上は{int((f >= s[0]).sum())}組", s[0] > q95), ("5. BTC・ETH だけより0.10以上高い", f"{s0:.3f} → {s[0]:.3f}（{s[0] - s0:+.3f}）", s[0] - s0 >= 0.10)]
    S.writer("three_lines.csv", [dict(合格の線=a, 結果=b, 判定="○" if q else "×") for a, b, q in ln])
    for q in ln:
        print(q)
    print("全部で", "★（仮）" if all(q[2] for q in ln) else "不合格")
    rows = [M7.row("BTC・ETH だけ", c), M7.row("金だけ", g), M7.row("3つ一緒（本筋）", y), M7.row("3つ一緒・費用2倍", y2), M7.row("3つ一緒・費用3倍", w["x3"] + G.monthly(AU, 3 * G.COST)), M7.row("3つ一緒・5分遅れ", w["d5"] + G.monthly(fr(z["D5"]))), M7.row("金だけ・手で回す", G.monthly(fr(z["HA"]))),
            M7.row("3つ一緒・BTC・ETH が上位3個", w["x_be3"] + g), M7.row("3つ一緒・BTC・ETH が上位10個", w["x_be10"] + g)]
    S.writer("three_table.csv", rows)
    print(pd.DataFrame(rows).to_string())
    E = AU.assign(a="金", c=G.COST)
    v, lot = M7.yen(E, M7.fit_lots)
    rows = [dict(期間=n, **M7.money(E, v, i0)) for n, i0 in (("2019年から", 0), ("2023年から", 48), ("2025年から", 72))]
    S.writer("yen_gold.csv", rows)
    print("金だけ、0.01ロット（1オンス）ずつ。今の値段", M7.gold_price(), "ドル")
    print(pd.DataFrame(rows).to_string())
    D = R.Data()
    k = {m: np.zeros(95) for m in range(1, 13)}
    rows = []
    for n, x in (("オススメの形だけ", k), ("＋BTC・ETH の逆張り", {m: R.LAM * c for m in k}), ("＋金の逆張り", {m: R.LAM * g for m in k}), ("＋3つの逆張り", {m: R.LAM * y for m in k})):
        o, a = R.outlook(D, x), R.three(D.A[0, 1] + x[1])
        rows.append(dict(回し方=n, 見込みの安定度=r4(o[0], 3), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 落ち込みパーセント=r4(o[4], 1), 二〇二三から二六年の一年=r4(o[5], 1), 九時と21時の安定度=r4(a[0], 2)))
    S.writer("three_with_rb2.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print("月ごとの相関（BTC・ETH と金）", round(float(np.corrcoef(c, g)[0, 1]), 3), "　RB2-BE-1 と金", round(float(np.corrcoef(D.A[0, 1], g)[0, 1]), 3))
    np.savetxt(os.path.join(OUT, "three_months.csv"), np.c_[np.arange(95), c, g, y], fmt=("%d", "%.5f", "%.5f", "%.5f"), delimiter=",", header="2019年1月からの月,BTC・ETH,金,3つ", comments="", encoding="utf-8")


# ---------------------------------------------------------------- 確かめ
def naive(t, s, u, e, bars, rsi5):
    """別の書き方：時刻つきの表を1分ずつ。bars：時刻→(o,h,l,c)、rsi5：5分足の終わりの時刻→RSI。戻り値は値動きと持った分"""
    H, sl, tp, rx = e
    p = bars[t][0]
    n = 0
    while True:
        o, h, l, c = bars[t + n]
        mv = s * (o - p) / p
        if n > 0:
            if n >= H or (sl and mv <= -sl * u) or (tp and mv >= tp * u):
                return mv, n
            if rx and (t + n) % 5 == 0:
                q = rsi5.get(t + n)
                if q is not None and (q - 50) * s >= 0:
                    return mv, n
        bad, good = (l, h) if s > 0 else (h, l)
        if sl and s * (bad - p) / p <= -sl * u:
            return -sl * u, n + 1
        if tp and s * (good - p) / p > tp * u:
            return tp * u, n + 1
        if t + n + 1 not in bars:
            return s * (c - p) / p, n + 1
        n += 1


def check():
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    rng = np.random.default_rng(8)
    for a in ("ETH", "DOGE"):
        x = coin(a)
        i, g, t, q = go(x, x["k"], x["d"], C.WILD, OLD)
        j, d, r, w = C.trades(x, 5, 14, 20, C.WILD, 60)
        print(bad(len(i) == len(j) and (i == j).all() and np.abs(g - r).max() < 1e-13), a, "60分で出る形が第2部の道具と同じ", len(i), "回")
        rs = pd.Series(x["c"][4::5])
        up, dn = rs.diff().clip(lower=0), (-rs.diff()).clip(lower=0)
        U, V = up.to_numpy().copy(), dn.to_numpy().copy()
        U[14], V[14] = up[1:15].mean(), dn[1:15].mean()                 # ワイルダー式の RSI を pandas の書き方で
        au, ad = (pd.Series(v[14:]).ewm(alpha=1 / 14, adjust=False).mean() for v in (U, V))
        rsi5 = dict(zip(((np.arange(14, len(rs)) + 1) * 5).tolist(), (100 * au / (au + ad)).tolist()))
        for e in (NEW, (240, 8, 5, 1), (90, 5, 0, 0), (120, 0, 8, 1)):
            i, g, t, q = go(x, x["k"], x["d"], C.WILD, e)
            sd = dict(zip(x["k"].tolist(), x["d"].tolist()))
            pk = rng.choice(len(i), 60, replace=False)
            er = 0.0
            for m in pk:
                b = {y: (x["o"][y], x["h"][y], x["l"][y], x["c"][y]) for y in range(i[m], i[m] + 242)}
                v, n = naive(int(i[m]), sd[int(q[m])], x["u"][q[m]], e, b, rsi5)
                er = max(er, abs(v - g[m]), abs(n - (t[m] - i[m])))
            print(bad(er < 1e-10 and np.isfinite(g).all()), a, xname(e), "が、別に書いた計算と同じ（60回）", f"{er:.0e}", "平均で持った分", round(float((t - i).mean()), 1))
        y = dict(x, rr=np.r_[x["rr"][5:], np.full(5, np.nan)])             # わざと、まだ確定していない足の RSI で出る
        g2 = go(y, x["k"], x["d"], C.WILD, NEW)[1]
        g1 = go(x, x["k"], x["d"], C.WILD, NEW)[1]
        print(bad(len(g1) != len(g2) or np.abs(g1 - g2).max() > 1e-4), a, "わざと先の RSI を使うと違う値になる", round(100 * g1.mean(), 3), round(100 * g2.mean(), 3))
    X = goldX()
    T, B = gold(X, OLD), pd.concat([(lambda q: q[q.t >= t0])(G.trades([x])) for x, t0 in X], ignore_index=True)      # どちらも売値（bid）の足で
    print(bad(len(T) == len(B) and (T.t.to_numpy() == B.t.to_numpy()).all() and np.abs(T.g.to_numpy() - B.g.to_numpy()).max() < 1e-12), "金の60分で出る形が第6部の道具と同じ", len(T), "回")
    T, er = gold(X), 0.0
    for r in T.itertuples():
        x = X[r.z][0]
        k = np.arange(r.i, min(r.i + 242, len(x["t"])))
        b = {int(x["t"][y]): (x["o"][y], x["h"][y], x["l"][y], x["c"][y]) for y in k}
        rs = {int(x["t"][y]): x["rr"][y] for y in k if x["t"][y] % 5 == 0 and np.isfinite(x["rr"][y])}
        v, n = naive(int(r.t), r.side, r.u, NEW, b, rs)
        er = max(er, abs(v - r.g), abs(n - r.H))
    print(bad(er < 1e-10), "金の本筋の形が、別に書いた計算と同じ", len(T), "回", f"{er:.0e}", "　次の取引と重ならない", bad(((T.t + T.H).to_numpy()[:-1] <= T.t.to_numpy()[1:]).all()))
    P = pool(X)
    x, t0 = X[len(X) // 2]
    print(bad(np.isfinite(P).all() and abs(P[:, 1].mean() + P[:, 2].mean()) < 2e-3), "金のでたらめな入り：荒れた分", len(P), "　買いの平均", f"{100 * P[:, 1].mean():+.3f}%", "売りの平均", f"{100 * P[:, 2].mean():+.3f}%")
    wprep()
    D = R.Data()
    for key in ((5, 20, 0.005, "両方"), (15, 25, 0.004, "買いだけ")):
        for H in (60, 240):
            v = table((H, 0, 0, 0))
            u = max(np.abs(v[a][ENT.index(key)] - D.T["d0"][a][C.WG.index((*key[:3], H, key[3]))]).max() for a in R.COINS)
            print(bad(u < 1e-9), "選び直しの月の表が第3部と同じ", key, f"{H}分", f"{u:.0e}")
    # 選び直しを、月ごとに1つずつ書く別の計算で
    ey = [NEW, OLD] * 4
    TB = {e: table(e) for e in set(ey)}
    x, cnt, pk = walk(TB, ey, "BTC・ETH", 1)
    er = 0.0
    for y in range(8):
        best, who = -np.inf, None
        for j in range(len(ENT)):
            v = [sum(TB[ey[y]][a][j, 0, m] - S.COST[a] * TB[ey[y]][a][j, 1, m] for a in R.COINS) for m in range(8, 24 + 12 * y)]
            n = sum(TB[ey[y]][a][j, 2, m] for a in R.COINS for m in range(8, 24 + 12 * y))
            sc = np.mean(v) / np.std(v, ddof=1) * 12 ** 0.5 if np.mean(v) > 0 and n / (len(v) / 12) >= 10 else -np.inf
            if sc > best:
                best, who = sc, j
        for m in range(24 + 12 * y, min(36 + 12 * y, S.NM)):
            v = 0.0 if who is None else sum(TB[ey[y]][a][who, 0, m] - S.COST[a] * TB[ey[y]][a][who, 1, m] for a in R.COINS)
            er = max(er, abs(v - x[m - 24]))
    print(bad(er < 1e-9), "選び直しが、別に書いた計算と同じ", f"{er:.0e}")


if __name__ == "__main__":
    {"coins": coins, "check": check, "wf": wf, "asklist": asklist, "run": run, "three": three}[sys.argv[5]]()
