#!/usr/bin/env python3
"""荒れた時の逆張り（REB）の出口を選び直す（2026-12-23、計画書 research/reb_exit.md）。

使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> coins   13銘柄で300通りの出口を並べ、見終わった金にも当てる（coins.csv・gold_seen.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（金の2019〜2024年の成績は出さない）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> wf      確かめ2：BTC と ETH で毎年選び直す（wf.csv・exit_picks.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> shift   足の区切り5通り × 選び直しの月12通りの60通りで数え直す（shift.csv・shift_all.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> deep    残った形を細かく見る（deep_*.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> cbget   コインベースの2015〜2017年の1分足を取る（<暗号>/../cbold）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> old     確かめ4：2015〜2017年の BTC と ETH（old_*.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> cbpath  BTC の2つの形の、入りから出るまでの値段をコインベースに替える（cbpath.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> use     BTC の使い方：手で回す時の遅れ・決まった1つの設定・荒れている時間（use_*.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> mix     オススメの形（RB2-BE-1）に BTC の2つの形を足す（mix.csv・use_mae.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> chart   ふつうのチャートの ATR と RSI だけで、同じ合図になるか（use_chart.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> dec     2026年12月（データの終わりの後）の BTC を取り、2026年の設定の合図を並べる（dec_*.csv。後から足した確かめ）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> decrb   同じ12月のオススメの形（RB2-BE-1）。11月の約定の日がこれまでの道具と同じかも見る（dec_rb2.csv）
  python3 -I -W ignore project/tools/sc8_lab.py <暗号> <金> <時間足> <1分足> filt    下げが続く時を避ける決まりがあるか（filt.csv。後から足した確かめ）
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
            r = r - (s > 0) * (x["nt"][np.minimum(i + t - x["T"][i], len(x["nt"]) - 1)] - x["nt"][i]) * S.RATE[a] / 360      # 出た時刻は T の数え方なので、分の番号に戻す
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


# ---------------------------------------------------------------- 後から足した確かめ：足の区切りと、選び直しの月を変える
SHF = [(0, 0), (1, 3), (2, 6), (3, 9), (4, 12)]              # 足の区切りを何分ずらすか（5分足, 15分足）


def at(x, s5):
    """5分足の区切りを s5 分ずらした時の、時刻の数え方と RSI"""
    T = np.arange(len(x["o"]), dtype=np.int64) + 5 - s5
    return dict(x, T=T, rr=rsi_at(T, x["c"]))


def sig(x, tf, lo, s):
    k, d = C.signal({q: x[q][s:] for q in "ohlcvb"}, tf, 14, lo)
    return k + s, d


def scan_s(v):
    z, a = v
    x = at(C.load(a), SHF[z][0])
    k, d = sig(x, 5, 20, SHF[z][0])
    out = []
    for j, e in enumerate(GRID):
        i, g, t, _ = go(x, k, d.astype(np.int64), C.WILD, e)
        out.append(np.c_[np.full(len(i), j), i, (g - C.COSTX) * x["w"][i]])
    return z, np.concatenate(out)


def t_until(v, day, B):
    """日ごとにまとめた t 値を、区切りの日 B の前までの取引だけで（まとめて数える）。G.tday と同じ式"""
    u, q = np.unique(day, return_inverse=True)
    D, N = np.bincount(q, v), np.bincount(q).astype(float)
    c = [np.r_[0.0, np.cumsum(w)][np.searchsorted(u, B, "left")] for w in (D, N, D * D, D * N, N * N)]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = c[0] / c[1]
        return c[0] / np.sqrt(c[2] - 2 * m * c[3] + m * m * c[4])


def stask(v):
    z, e = v
    for a, x in XW.items():
        x.update(T=x["Ts"][z], rr=x["rs"][z], sig=x["ss"][z])
    return (z, e), table(e)


def shift():
    S.OUT, t0 = OUT, time.time()
    B = np.array([int((np.datetime64("2017-01", "M") + m).astype("datetime64[D]").astype(int) - S.START.astype("datetime64[D]").astype(int)) for m in range(S.NM + 1)])
    with get_context("fork").Pool(4) as p:
        A = p.map(scan_s, [(z, a) for z in range(5) for a in N11], chunksize=1)
    pick = {}                                                 # (区切り, 月) → その月までの成績で選んだ出口
    for z in range(5):
        q = np.concatenate([v for y, v in A if y == z])
        t = np.array([t_until(w[:, 2], w[:, 1].astype(np.int64) // DAY, B - 1) for w in (q[q[:, 0] == j] for j in range(len(GRID)))])
        for m in range(S.M1, S.NM):
            pick[z, m] = GRID[int(np.argmax(t[:, m]))]
    print("出口を選ぶまで", round(time.time() - t0), "秒", flush=True)
    wprep()
    for a, x in XW.items():
        q = [at(x, s5) for s5, _ in SHF]
        x["Ts"], x["rs"] = [v["T"] for v in q], [v["rr"] for v in q]
        x["ss"] = [{(tf, lo): sig(x, tf, lo, s5 if tf == 5 else s15) for tf in (5, 15) for lo in (15, 20, 25)} for s5, s15 in SHF]
    use = sorted({(z, pick[z, m]) for z in range(5) for m in range(S.M1, S.NM)} | {(z, e) for z in range(5) for e in (NEW, OLD)})
    with get_context("fork").Pool(4) as p:
        TB = dict(p.map(stask, use, chunksize=1))
    print("月の表", len(use), "枚まで", round(time.time() - t0), "秒", flush=True)
    al, rows = [], []
    for sn, K in FORMS:
        nm = f"REB2-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}"
        for z in range(5):
            for m in range(1, 13):
                x, x2, xn, xo = (np.zeros(S.NM - S.M1) for _ in range(4))
                bs = R.anchors(m) + [S.NM]
                for b, e in zip(bs[:-1], bs[1:]):
                    for y, ex, mu in ((x, pick[z, b], 1.0), (x2, pick[z, b], 2.0), (xn, NEW, 1.0), (xo, OLD, 1.0)):
                        net, n = C.net_of(TB[z, ex], S.SETS[sn])
                        tr = net[:, S.M0:b]
                        sc = np.where((n[:, S.M0:b].sum(1) / ((b - S.M0) / 12) >= C.MIN10) & (tr.mean(1) > 0), S.st_rows(tr), -np.inf)
                        k = np.argsort(-sc, kind="stable")[:K]
                        k = k[np.isfinite(sc[k])]
                        if len(k):
                            y[b - S.M1:e - S.M1] = C.net_of(TB[z, ex], S.SETS[sn], mu)[0][k, b:e].mean(0)
                a = R.three(x)
                al.append(dict(形=nm, 区切り=f"{SHF[z][0]}分・{SHF[z][1]}分", 選び直しの月=m, 安定度_2019年から=r4(a[0], 3), 前半_2021から23=r4(a[1], 3), 後半_2024から26=r4(a[2], 3), 費用2倍=r4(S.stab(x2), 3), 一年パーセント=r4(6 * x.mean(), 3), 落ち込みパーセント=r4(0.5 * R.maxdd(x), 3), 出口をずっと本筋の形=r4(S.stab(xn), 3), 出口をずっと60分=r4(S.stab(xo), 3)))
        q = pd.DataFrame(al[-60:])
        g = lambda c, p=0.5: r4(float(q[c].quantile(p)), 2)      # noqa: E731
        ok = (q["安定度_2019年から"] >= 1) & (q["前半_2021から23"] >= 0.5) & (q["後半_2024から26"] >= 0.5) & (q["費用2倍"] >= 0.5)
        rows.append(dict(形=nm, 元の数え方=q.iloc[0]["安定度_2019年から"], 見込み_60通りの真ん中=g("安定度_2019年から"), 下から1割=g("安定度_2019年から", 0.1), 上から1割=g("安定度_2019年から", 0.9), 前半の真ん中=g("前半_2021から23"), 後半の真ん中=g("後半_2024から26"), 費用2倍の真ん中=g("費用2倍"), ニセ以外の線を全部越えた数=int(ok.sum()), 一年パーセント=g("一年パーセント"), 落ち込みパーセント=g("落ち込みパーセント"),
                         出口をずっと本筋の形=g("出口をずっと本筋の形"), 出口をずっと60分=g("出口をずっと60分"), 本筋の出口が60分より良い数=int((q["出口をずっと本筋の形"] > q["出口をずっと60分"]).sum())))
    S.writer("shift_all.csv", al)
    S.writer("shift.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print(round(time.time() - t0), "秒")


DEEP = [("BTC", 3), ("BTC", 10), ("BTC・ETH", 10), ("BTC・ETH", 1)]


def tlist(a, j, e, b0, b1, dl=0, awake=False):
    """入り方 j・出口 e の、月 b0〜b1 の取引の一覧（スワップは引く）"""
    x, (tf, lo, g, side) = XW[a], ENT[j]
    k, d = x["sig"][tf, lo]
    q = (d > 0) | (side == "両方")
    if awake:
        q = q & M7.hand(x["T"][k] + int(S.START.astype("datetime64[m]").astype(np.int64)))
    k, d = k[q], d[q]
    i, v, t, c = go(x, k, d.astype(np.int64), g, e, dl)
    s = d[np.searchsorted(k, c)]
    v = v - (s > 0) * (x["nt"][np.minimum(i + t - x["T"][i], len(x["nt"]) - 1)] - x["nt"][i]) * S.RATE[a] / 360
    m = x["mon"][i]
    w = (m >= b0) & (m < b1)
    return pd.DataFrame(dict(a=a, j=j, i=i, side=s, g=v, w=x["w"][i], u=x["u"][c], H=t - x["T"][i], m=m, c=S.COST[a]))[w]


def deep():
    S.OUT, t0 = OUT, time.time()
    ey, _ = exit_years()
    wprep()
    TB = {e: table(e) for e in set(ey)}
    EY[:] = ey
    with get_context("fork").Pool(4) as p:                     # でたらめで、9つの形のどれかが★の線（費用2倍を除く）を越える割合
        F = np.array(p.map(wtask, np.random.default_rng(20261225).integers(60, 3392 - 60, 400).tolist()))
    st = np.array([[R.three(x) for x in f] for f in F])
    ok = (st[:, :, 0] >= 1) & (st[:, :, 1] >= 0.5) & (st[:, :, 2] >= 0.5)
    print("でたらめ400回で、9つの形のどれかが3本の線を越えた回数", int(ok.any(1).sum()), "　2つ以上", int((ok.sum(1) >= 2).sum()), "　9つの中の最高の95%点", round(float(np.quantile(st[:, :, 0].max(1), 0.95)), 2), round(time.time() - t0), "秒", flush=True)
    R1, YR, CO = [], [], []
    for sn, K in DEEP:
        nm = f"REB2-{ {'BTC': 'BTC', 'BTC・ETH': 'BE'}[sn]}-{K}"
        x, _, pk = walk(TB, ey, sn, K)
        def ser(dl=0, awake=False, mu=1.0, cut=0):              # noqa: E306
            y, L_ = np.zeros(95), []
            for n, ks in enumerate(pk):
                b = S.M1 + 12 * n
                for j in ks:
                    T = pd.concat([tlist(a, int(j), ey[n], b, min(b + 12, S.NM), dl, awake) for a in S.SETS[sn]])
                    L_.append(T.assign(q=1 / len(ks)))
            T = pd.concat(L_)
            T["r"] = (T.g - mu * T.c) * T.w * T.q
            return np.bincount(T.m.to_numpy() - S.M1, T.r, 95), T
        y, T = ser()
        assert np.abs(y - x).max() < 1e-9
        n = 100 * (T.g - T.c)
        day = T.i // DAY
        D = T.r.groupby(day.to_numpy()).sum().sort_values(ascending=False)
        ev = T.groupby(["a", (T.i // 60).to_numpy()]).r.sum()       # 同じ1時間の合図は1回とみなす
        R1.append(dict(形=nm, 安定度=r4(S.stab(x), 2), 一回の平均パーセント_費用の前=r4(100 * T.g.mean(), 2), 費用の後=r4(n.mean(), 2), 勝率=r4(100 * (n > 0).mean(), 0), 一番の負けパーセント=r4(n.min(), 1), 平均で持った分=r4(T.H.mean(), 0), 合図の出た日=len(D), 別々の合図=len(ev), 年に別々の合図=r4(len(ev) / 7.92, 1),
                       利益の合計R=r4(T.r.sum(), 2), 上位5日の割合=r4(100 * D.iloc[:5].sum() / D.sum(), 0), 上位10日の割合=r4(100 * D.iloc[:10].sum() / D.sum(), 0), 上位5日を除いた安定度=r4(S.stab(np.bincount(T.m[~day.isin(D.index[:5])].to_numpy() - S.M1, T.r[~day.isin(D.index[:5])], 95)), 2),
                       買いのR=r4(T.r[T.side > 0].sum(), 2), 売りのR=r4(T.r[T.side < 0].sum(), 2), プラスの月=int((x > 0).sum()), マイナスの月=int((x < 0).sum()), 取引のない月=int((x == 0).sum())))
        YR.append(dict(形=nm, **{f"{2019 + y}年": r4(0.5 * x[12 * y:12 * y + 12].sum(), 2) for y in range(8)}))
        z = {f"費用{m}倍": S.stab(ser(mu=m)[0]) for m in (1, 2, 3, 5, 10)}
        z |= {f"{d}分遅れ": S.stab(ser(dl=d)[0]) for d in (1, 2, 3, 5, 10)}
        h = ser(dl=5, awake=True)[0]
        z |= {"手で回す（0〜7時は見送り、5分遅れ）": S.stab(h), "手で回す・前半": S.stab(h[24:60]), "手で回す・後半": S.stab(h[60:]), "手で回す・一年パーセント": 6 * h.mean(), "手で回す・費用3倍": S.stab(ser(dl=5, awake=True, mu=3)[0])}
        CO.append(dict(形=nm, **{k: r4(v, 2) for k, v in z.items()}))
    for f, q in (("deep_main.csv", R1), ("deep_years.csv", YR), ("deep_costs.csv", CO)):
        S.writer(f, q)
        print(pd.DataFrame(q).T.to_string(header=False))
    pk = {f"{sn}・上位{K}個": walk(TB, ey, sn, K)[2][-1] for sn, K in DEEP}
    S.writer("deep_2026.csv", [dict(形=k, 順位=n + 1, 入り方="{}分足 {}/{} 荒れ{:g}% {}".format(ENT[j][0], ENT[j][1], 100 - ENT[j][1], 100 * ENT[j][2], ENT[j][3]), 出口=xname(ey[-1])) for k, v in pk.items() for n, j in enumerate(v)])
    print(round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 確かめ4：2015〜2017年の BTC と ETH（コインベース）
CBD = os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "cbold")
MN = lambda d: int(np.datetime64(d, "m").astype(np.int64))      # noqa: E731
OLDF = {"BTC": "2015-07-20", "ETH": "2016-05-18"}


def cbget():
    import requests
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(CBD, exist_ok=True)
    ses = requests.Session()

    def get(job):
        a, t = job
        for k in range(8):
            try:
                r = ses.get(f"https://api.exchange.coinbase.com/products/{a}-USD/candles", params=dict(granularity=60, start=str(np.datetime64(t, "m")) + ":00Z", end=str(np.datetime64(t + 299, "m")) + ":00Z"), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 200:
                    time.sleep(0.3)
                    return [(int(q[0]) // 60, *map(float, q[1:6])) for q in r.json() if t <= int(q[0]) // 60 < t + 300]
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1 + k)
        raise RuntimeError(f"取れない {a} {np.datetime64(t, 'm')}")

    for a, d in OLDF.items():
        for y0, y1 in ((d, "2016-07-01"), ("2016-07-01", "2017-01-01"), ("2017-01-01", "2017-05-01"), ("2017-05-01", "2017-08-18")):
            p = os.path.join(CBD, f"{a}_{y0}.npy")
            if os.path.exists(p):
                continue
            with ThreadPoolExecutor(4) as ex:
                v = [q for g in ex.map(get, [(a, t) for t in range(MN(y0), MN(y1), 300)]) for q in g if q[0] < MN(y1)]
            np.save(p, np.array(sorted(set(v))))              # 時刻・安値・高値・始値・終値・出来高
            print(a, y0, len(v), "/", MN(y1) - MN(y0), flush=True)


def cbpath():
    """合図は Binance のまま、入りから出るまでの4時間の値段だけをコインベースに替える"""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    S.OUT = OUT
    ey, _ = exit_years()
    wprep()
    TB = {e: table(e) for e in set(ey)}
    x, need, PK = XW["BTC"], set(), {K: walk(TB, ey, "BTC", K)[2] for K in (3, 10)}
    for n, ks in enumerate(PK[10]):
        for j in set(ks) | set(PK[3][n]):
            tf, lo, g, side = ENT[j]
            k, d = x["sig"][tf, lo]
            k = k[((d > 0) | (side == "両方")) & (k + 1 < len(x["o"])) & (x["u"][k] >= g)] + 1
            need |= set(k[x["can"][k] & (x["mon"][k] >= S.M1 + 12 * n) & (x["mon"][k] < S.M1 + 12 * n + 12)].tolist())
    p = os.path.join(CBD, "path_BTC.npz")
    got = dict(np.load(p, allow_pickle=True)["d"].item()) if os.path.exists(p) else {}
    ses, t00 = requests.Session(), int(S.START.astype("datetime64[m]").astype(np.int64))

    def get(i):
        t = t00 + i
        for k in range(8):
            try:
                r = ses.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", params=dict(granularity=60, start=str(np.datetime64(t, "m")) + ":00Z", end=str(np.datetime64(t + 260, "m")) + ":00Z"), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 200:
                    time.sleep(0.3)
                    return i, sorted((int(q[0]) // 60 - t00, float(q[3]), float(q[2]), float(q[1]), float(q[4])) for q in r.json())
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1 + k)
        return i, []

    job = sorted(need - set(got))
    print("取る窓", len(job), "/", len(need), flush=True)
    with ThreadPoolExecutor(4) as ex:
        got.update(ex.map(get, job))
    np.savez(p, d=np.array(got, dtype=object))
    y, ok = {q: x[q].copy() for q in "ohlc"}, x["can"].copy()
    lost, df = 0, []
    for i in sorted(need):
        v = got[i]
        if len(v) < 200 or v[0][0] != i:                       # 入る分の値段がない、または穴が多い
            ok[i] = False
            lost += 1
            continue
        df.append(v[0][1] / x["o"][i] - 1)
        w = np.full((261, 4), np.nan)
        for q in v:
            if i <= q[0] <= i + 260:
                w[q[0] - i] = q[1:]
        c = pd.Series(w[:, 3]).ffill().to_numpy()
        for m, q in enumerate("ohlc"):
            y[q][i:i + 261] = np.where(np.isfinite(w[:, 0]), w[:, m], c)
    print("使えない窓", lost, "　入る時の値段の差（コインベース÷Binance−1）の平均", f"{100 * np.mean(df):+.3f}%", "　ばらつき", f"{100 * np.std(df):.3f}%")
    rows = []
    for K, pk in PK.items():
        for n, dl in (("", 0), ("・3分遅れ", 3)):
            out = {}
            for nm, z in (("Binance", dict(x, can=ok)), ("コインベース", dict(x, can=ok, **y))):
                XW["BTC"] = z
                T = pd.concat([tlist("BTC", int(j), ey[q], S.M1 + 12 * q, min(S.M1 + 12 * q + 12, S.NM), dl).assign(q=1 / len(ks)) for q, ks in enumerate(pk) for j in ks], ignore_index=True)
                v = np.bincount(T.m.to_numpy() - S.M1, (T.g - T.c) * T.w * T.q, 95)
                out[nm] = (T, v)
            XW["BTC"] = x
            (a, u), (b, v) = out["Binance"], out["コインベース"]
            rows.append(dict(形=f"BTC・上位{K}個{n}", 取引=len(b), Binanceの平均パーセント=r4(100 * (a.g - a.c).mean(), 3), コインベースの平均パーセント=r4(100 * (b.g - b.c).mean(), 3), Binanceの安定度=r4(S.stab(u), 2), コインベースの安定度=r4(S.stab(v), 2), 前半=r4(S.stab(v[24:60]), 2), 後半=r4(S.stab(v[60:]), 2), 費用2倍=r4(S.stab(v - np.bincount(b.m.to_numpy() - S.M1, b.c * b.w * b.q, 95)), 2), プラスの年=int(sum(v[12 * q:12 * q + 12].sum() > 0 for q in range(8)))))
    S.writer("cbpath.csv", rows)
    print(pd.DataFrame(rows).T.to_string(header=False))


def use():
    S.OUT = OUT
    ey, _ = exit_years()
    wprep()
    TB, x, rows = {e: table(e) for e in set(ey)}, XW["BTC"], []
    for K in (3, 10):
        pk = walk(TB, ey, "BTC", K)[2]
        for aw in (False, True):
            for dl in (0, 1, 2, 3, 5):
                T = pd.concat([tlist("BTC", int(j), ey[q], S.M1 + 12 * q, min(S.M1 + 12 * q + 12, S.NM), dl, aw).assign(q=1 / len(ks)) for q, ks in enumerate(pk) for j in ks], ignore_index=True)
                v = np.bincount(T.m.to_numpy() - S.M1, (T.g - T.c) * T.w * T.q, 95)
                T["t"] = T.i + int(S.START.astype("datetime64[m]").astype(np.int64))
                y = (0.01 * M7.LOT["BTC"][1] * M7.FX * (T.g - T.c)).to_numpy()
                a, b = M7.money(T, y, 0), M7.money(T, y, 48)
                rows.append(dict(形=f"BTC・上位{K}個", 時間帯="日本時間7〜24時だけ" if aw else "一日中", 入るまでの分=dl, 安定度=r4(S.stab(v), 2), 前半=r4(S.stab(v[24:60]), 2), 後半=r4(S.stab(v[60:]), 2), 一回パーセント=r4(100 * (T.g - T.c).mean(), 2), 勝率=r4(100 * (T.g > T.c).mean(), 0), 年の回数=a["年の回数"], 一年の円_2019年から=a["一年の円"], 一年の円_2023年から=b["一年の円"], 落ち込みの円=a["いちばん大きい落ち込みの円"]))
    S.writer("use_delay.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows = []                                                 # 事故よけの損切り（値幅の何倍に置くか）。設定の選び方は同じ
    for K in (3, 10):
        pk = walk(TB, ey, "BTC", K)[2]
        for sl in (0, 5, 8, 12, 16, 20):
            T = pd.concat([tlist("BTC", int(j), (ey[q][0], sl or ey[q][1], *ey[q][2:]), S.M1 + 12 * q, min(S.M1 + 12 * q + 12, S.NM)).assign(q=1 / len(ks)) for q, ks in enumerate(pk) for j in ks], ignore_index=True)
            v = np.bincount(T.m.to_numpy() - S.M1, (T.g - T.c) * T.w * T.q, 95)
            rows.append(dict(形=f"BTC・上位{K}個", 損切り=f"値幅の{sl}倍" if sl else "置かない", 安定度=r4(S.stab(v), 2), 前半=r4(S.stab(v[24:60]), 2), 後半=r4(S.stab(v[60:]), 2), 一回パーセント=r4(100 * (T.g - T.c).mean(), 2), 一番の負けパーセント=r4(100 * (T.g - T.c).min(), 1), 損切りになった割合=r4(100 * (T.g <= -sl * T.u + 1e-3).mean(), 1) if sl else 0, 損切りまでの距離の真ん中パーセント=r4(100 * sl * T.u.median(), 1)))
    S.writer("use_stop.csv", rows)
    print(pd.DataFrame(rows).to_string())
    B, z, rows = table(NEW), oldx("BTC"), []
    z["sig"] = {(tf, lo): C.signal(z, tf, 14, lo) for tf in (5, 15) for lo in (15, 20, 25)}
    net, cnt = C.net_of(B, ("BTC",))
    n2 = C.net_of(B, ("BTC",), 2.0)[0]
    for j, e in enumerate(ENT):
        q = oldt(z, [e], NEW)
        f = (q[:, 2] - S.COST["BTC"]) * q[:, 3]
        v = net[j, S.M1:]
        rows.append(dict(設定="{}分足 {}/{} 荒れ{:g}% {}".format(e[0], e[1], 100 - e[1], 100 * e[2], e[3]), 安定度_2019年から=r4(S.stab(v), 2), 前半_2021から23=r4(S.stab(v[24:60]), 2), 後半_2024から26=r4(S.stab(v[60:]), 2), 費用2倍=r4(S.stab(n2[j, S.M1:]), 2), 年の回数=r4(cnt[j, S.M1:].sum() / (95 / 12), 1), 一年パーセント=r4(6 * v.mean(), 2),
                         回数_2015から17年=len(q), 一回のR_2015から17年=r4(f.mean(), 3) if len(q) else "", t_2015から17年=r4(G.tday(f, q[:, 1].astype(np.int64) // DAY)[1], 2) if len(q) > 2 else ""))
    S.writer("use_fixed.csv", rows)
    D = pd.DataFrame(rows)
    k = D["安定度_2019年から"]
    print("決まった1つの設定で回した時：84通りのうち、2019年からプラス", int((k > 0).sum()), "　1.0以上", int((k >= 1).sum()), "　★の線（ニセ以外）を全部越える", int(((k >= 1) & (D["前半_2021から23"] >= 0.5) & (D["後半_2024から26"] >= 0.5) & (D["費用2倍"] >= 0.5)).sum()), "　真ん中", round(float(k.median()), 2), "　2015〜17年もプラス", int(sum(isinstance(q, float) and q > 0 for q in D["一回のR_2015から17年"])))
    print(D.sort_values("安定度_2019年から", ascending=False).head(12).to_string())
    hr, yy = x["u"][59::60], (S.START + np.arange(len(x["u"]))[59::60]).astype("datetime64[Y]").astype(int) + 1970
    rows = []
    for y in range(2018, 2027):
        h = hr[yy == y]
        rows.append(dict(年=y, **{f"荒れ{100 * g:g}%以上の時間の割合": r4(100 * (h >= g).mean(), 1) for g in (0.003, 0.004, 0.005, 0.006)}, 荒れ0_4パーセント以上になった日=int(len(np.unique(np.flatnonzero(h >= 0.004) // 24)))))
    S.writer("use_wild.csv", rows)
    print(pd.DataFrame(rows).to_string())


def allt(pk, ey, dl=0, awake=False):
    """BTC の、毎年選んだ設定の取引を全部（q＝その年の1つ分の重み）"""
    return pd.concat([tlist("BTC", int(j), ey[q], S.M1 + 12 * q, min(S.M1 + 12 * q + 12, S.NM), dl, awake).assign(q=1 / len(ks)) for q, ks in enumerate(pk) for j in ks], ignore_index=True)


def mix():
    """足す量 1＝BTC の1回が、オススメの形の1回と同じ大きさ（資金の0.5%）。上位3個なら1つの設定はその3分の1"""
    S.OUT = OUT
    ey, _ = exit_years()
    wprep()
    TB, D, rows, mae = {e: table(e) for e in set(ey)}, R.Data(), [], []
    PK = {K: walk(TB, ey, "BTC", K)[2] for K in (3, 10)}
    AP = [R.a_path(D, XW, h)[:2] for h in range(12)]
    A0 = [R.dd24(R.curve(*p)) for p in AP]
    for n, K, dl, aw in (("オススメの形だけ", 3, 0, False), ("＋BTC・上位3個", 3, 0, False), ("＋BTC・上位10個", 10, 0, False), ("＋BTC・上位3個（2分以内・7〜24時だけ）", 3, 2, True), ("＋BTC・上位10個（2分以内・7〜24時だけ）", 10, 2, True)):
        T = allt(PK[K], ey, dl, aw)
        x = np.bincount(T.m.to_numpy() - S.M1, (T.g - T.c) * T.w * T.q, 95)
        x2 = x - np.bincount(T.m.to_numpy() - S.M1, T.c * T.w * T.q, 95)
        tr = np.c_[np.zeros(len(T)), T.i, T.H, T.side, T.g, T.w * T.q]
        for q in ((0,) if n[0] != "＋" else (1, 2, 4)):
            lam = R.LAM * q
            o = R.outlook(D, {m: lam * x for m in range(1, 13)})
            st = np.array([R.stab(v + lam * x) - R.stab(v) for v in D.A.values()])
            B = R.b_path(tr, XW, lam)
            z = [R.dd24(R.curve(a + B[0], b + B[1])) for a, b in AP] if q else A0
            rows.append(dict(回し方=n, 足す量=q, 見込みの安定度=r4(o[0], 2), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 二〇二三から二六年の一年=r4(o[5], 1), 落ち込み_閉じた取引=r4(o[4], 1), 落ち込み_含み損も入れて=r4(np.median([v[0] for v in z]), 1), いちばん悪い24時間=r4(np.median([v[1] for v in z]), 1),
                             九時21時の安定度=r4(R.stab(D.A[0, 1] + lam * x), 2), 九時21時の落ち込み_含み損も=r4(z[0][0], 1), 費用2倍の安定度=r4(float(np.median([R.stab(v + lam * x2) for v in D.A2.values()])), 2), 一四四通りで上がった数=int((st > 0).sum())))
    S.writer("mix.csv", rows)
    print(pd.DataFrame(rows).to_string())
    x = XW["BTC"]
    Y = 0.01 * M7.LOT["BTC"][1] * M7.FX
    for K, pk in PK.items():                                   # 0.01ロットずつ入れた時の含み損（その分のいちばん悪い値段で）
        T = allt(pk, ey)
        a = int(T.i.min())
        n = int((T.i + T.H).max()) + 1 - a
        op, re, wo = np.zeros(n), np.zeros(n), []
        for q in T.itertuples():
            i, j = int(q.i), int(q.i + q.H)
            v = q.side * ((x["l"] if q.side > 0 else x["h"])[i:j] / x["o"][i] - 1) - q.c
            wo.append(v.min())
            op[i - a:j - a] += v * Y
            re[j - a:] += (q.g - q.c) * Y
        i23 = int((np.datetime64("2023-01-01", "m") - S.START).astype(int)) - a
        f = lambda o, r: int(round(float((np.maximum.accumulate(np.r_[0.0, r])[1:] - r - o).max()), -2))      # noqa: E731
        mae.append(dict(形=f"BTC・上位{K}個（1つの設定に0.01ロット）", 一回の含み損の最大パーセント=r4(100 * min(wo), 1), まとめた含み損の最大の円=int(round(op.min(), -2)), 含み損も入れた落ち込みの円=f(op, re), 二〇二三年からの落ち込みの円=f(op[i23:], re[i23:] - re[i23 - 1])))
    S.writer("use_mae.csv", mae)
    print(pd.DataFrame(mae).to_string())


def chart():
    """2026年の BTC の上位3個の設定で、荒れの測り方だけを5分足の ATR に替える（成績の比べ用。同じ期間で選んだ設定なので、見込みではない）"""
    S.OUT = OUT
    wprep()
    x, rows = XW["BTC"], []
    b, u0 = S.bars(x, 5), x["u"].copy()
    top = [(5, 25, 0.004, "買いだけ"), (15, 15, 0.004, "両方"), (15, 15, 0.003, "両方")]
    pc = np.r_[np.nan, b["c"][:-1]]
    tr = np.fmax(b["h"], pc) - np.fmin(b["l"], pc)
    wild = lambda n: pd.Series(np.nan_to_num(tr)).ewm(alpha=1 / n, adjust=False).mean().to_numpy()      # noqa: E731
    A = None
    for n, a in (("この道具の測り方", None), ("5分足の ATR(48)・単純平均", S.rmean(tr, 48)), ("5分足の ATR(48)・ふつうの設定（ワイルダー式）", wild(48)), ("5分足の ATR(14)・ふつうの設定（ワイルダー式）", wild(14))):
        x["u"] = u0 if a is None else np.r_[np.zeros(4), np.repeat(np.nan_to_num(a / b["c"]), 5)][:len(u0)]
        T = pd.concat([tlist("BTC", ENT.index(e), NEW, S.M1, S.NM) for e in top], ignore_index=True)
        A = T if A is None else A
        rows.append(dict(荒れの測り方=n, 取引=len(T), 同じ合図=len(set(zip(A.j, A.i)) & set(zip(T.j, T.i))), 一回パーセント=r4(100 * (T.g - T.c).mean(), 2), 勝率=r4(100 * (T.g > T.c).mean(), 0), 安定度=r4(S.stab(np.bincount(T.m.to_numpy() - S.M1, (T.g - T.c) * T.w / 3, 95)), 2)))
    x["u"] = u0
    S.writer("use_chart.csv", rows)
    print(pd.DataFrame(rows).to_string())


def make(x):
    """1分足（ohlcv と ok）に、量・値幅・入れる印を付ける。C.load と同じ式"""
    atr = S.days_atr(x)[4]
    x["w"] = x["o"] / np.repeat(np.where(atr > 0, atr, np.nan), DAY)
    pc = S.lag(x["c"], 5)
    x["u"] = np.nan_to_num(S.rmean(np.fmax(S.rmax(x["h"], 5), pc) - np.fmin(S.rmin(x["l"], 5), pc), 240) / x["c"])
    can = np.zeros(len(x["o"]), bool)
    can[1:] = x["ok"][1:] & x["ok"][:-1]
    can[:S.WARM] = False
    can[-305:] = False
    x["can"] = can & np.isfinite(x["w"])
    x["T"] = np.arange(len(x["o"]), dtype=np.int64)
    x["rr"] = rsi_at(x["T"], x["c"])
    return x


def oldx(a):
    q = np.concatenate([np.load(os.path.join(CBD, f)) for f in sorted(os.listdir(CBD)) if f.startswith(a + "_") and f.endswith(".npy")])
    t0, t1 = MN(OLDF[a]), MN("2017-08-18")
    i = q[:, 0].astype(np.int64) - t0
    assert (np.diff(i) > 0).all() and i[0] >= 0 and i[-1] < t1 - t0
    v = np.full((t1 - t0, 4), np.nan)
    v[i] = q[:, [3, 2, 1, 4]]
    ok = np.isfinite(v[:, 0])
    c = pd.Series(v[:, 3]).ffill().bfill().to_numpy()
    x = {k: np.where(ok, v[:, j], c) for j, k in enumerate("ohlc")}
    x["ok"], x["v"] = ok, np.zeros(len(c))
    x["b"] = x["v"]
    y = make(x)
    y["y"] = (np.datetime64(t0, "m") + np.arange(t1 - t0)).astype("datetime64[Y]").astype(int) + 1970
    return y


def oldt(x, ents, e, dl=0, sh=0):
    """入り方の並び ents を同じ量ずつ。sh：合図の日をずらす"""
    out, n = [], len(x["o"])
    for j, (tf, lo, g, side) in enumerate(ents):
        k, d = x["sig"][tf, lo]
        if side == "買いだけ":
            k, d = k[d > 0], d[d > 0]
        if sh:
            k = (k + sh * DAY) % n
            o = np.argsort(k, kind="stable")
            k, d = k[o], d[o]
        i, v, t, q = go(x, k, d.astype(np.int64), g, e, dl)
        out.append(np.c_[np.full(len(i), j), i, v, x["w"][i], d[np.searchsorted(k, q)], t - i])
    return np.concatenate(out)


def old():
    S.OUT = OUT
    P = pd.read_csv(os.path.join(OUT, "deep_2026.csv"), encoding="utf-8-sig")
    rd = lambda n: [(int(a[:-2]), int(b.split("/")[0]), round(float(c[2:-1]) / 100, 6), d) for a, b, c, d in (q.split(" ") for q in P[P["形"] == n]["入り方"])]      # noqa: E731
    rows, res = [], {}
    for a, sets in (("BTC", (("上位10個（本筋）", rd("BTC・上位10個"), NEW), ("上位3個", rd("BTC・上位3個"), NEW), ("元の入り方", [(5, 20, 0.005, "両方")], NEW), ("元の入り方・60分で出る", [(5, 20, 0.005, "両方")], OLD), ("上位10個・60分で出る", rd("BTC・上位10個"), OLD))),
                    ("ETH", (("上位10個", rd("BTC・ETH・上位10個"), NEW), ("元の入り方", [(5, 20, 0.005, "両方")], NEW), ("元の入り方・60分で出る", [(5, 20, 0.005, "両方")], OLD)))):
        x = oldx(a)
        x["sig"] = {(tf, lo): C.signal(x, tf, 14, lo) for tf in (5, 15) for lo in (15, 20, 25)}
        co = S.COST[a]
        nd = len(x["o"]) // DAY
        print(a, "取引のあった分の割合", {int(y): round(float(x["ok"][x["y"] == y].mean()), 3) for y in np.unique(x["y"])}, "　荒れ0.4%以上の時間の割合", {int(y): round(float((x["u"][x["y"] == y] >= 0.004).mean()), 3) for y in np.unique(x["y"])})
        for n, ents, e in sets:
            z = oldt(x, ents, e)
            f = lambda q, m=1.0: (q[:, 2] - m * co) * q[:, 3]       # noqa: E731
            m, t = G.tday(f(z), z[:, 1].astype(np.int64) // DAY)
            F = np.array([f(oldt(x, ents, e, 0, s)).mean() for s in range(30, nd - 30)])
            z1, z5 = oldt(x, ents, e, 1), oldt(x, ents, e, 5)
            yy = x["y"][z[:, 1].astype(np.int64)]
            net = 100 * (z[:, 2] - co)
            res[a, n] = dict(m=m, t=t, m3=f(z, 3).mean(), m1=f(z1).mean(), q=float(np.quantile(F, 0.95)), up=float((F >= m).mean()))
            rows.append(dict(銘柄=a, 形=n, 取引=len(z), 合図の出た日=len(np.unique(z[:, 1].astype(np.int64) // DAY)), 一回パーセント_費用の後=r4(net.mean(), 3), 一回のR=r4(m), Rのt値=r4(t, 2), 費用3倍のR=r4(res[a, n]["m3"]), 一分遅れのR=r4(res[a, n]["m1"]), 五分遅れのR=r4(f(z5).mean()), でたらめの95点=r4(res[a, n]["q"]), でたらめが本物以上の割合=r4(100 * res[a, n]["up"], 1),
                             **{f"{y}年のR": r4(f(z)[yy == y].mean()) if (yy == y).any() else "" for y in (2015, 2016, 2017)}, 買いのR=r4(f(z)[z[:, 4] > 0].mean()), 売りのR=r4(f(z)[z[:, 4] < 0].mean()) if (z[:, 4] < 0).any() else "", 勝率=r4(100 * (net > 0).mean(), 0), 一番の負けパーセント=r4(net.min(), 1), 平均で持った分=r4(z[:, 5].mean(), 0)))
    S.writer("old_main.csv", rows)
    print(pd.DataFrame(rows).T.to_string(header=False))
    r = res["BTC", "上位10個（本筋）"]
    ln = [("1. 費用を引いた1回の平均がプラスで、日ごとの t が2以上", f"{r['m']:+.4f}R、t {r['t']:.2f}", r["m"] > 0 and r["t"] >= 2), ("2. 費用3倍でもプラス", f"{r['m3']:+.4f}R", r["m3"] > 0), ("3. 1分遅れて入っても平均の半分以上が残る", f"{r['m1']:+.4f}R（{100 * r['m1'] / r['m']:.0f}%）", r["m"] > 0 and r["m1"] >= r["m"] / 2),
          ("4. 合図の日をずらしたでたらめな入りの95%より上", f"95%点 {r['q']:+.4f}R、本物以上は{100 * r['up']:.1f}%", r["m"] > r["q"])]
    S.writer("old_lines.csv", [dict(合格の線=a, 結果=b, 判定="○" if q else "×") for a, b, q in ln])
    for q in ln:
        print(q)


def dec():
    """2026年12月1日〜22日。設定は2026年1月に選んだもの"""
    S.OUT, t0, t1 = OUT, MN("2026-11-01"), MN("2026-12-23")
    q = klines("BTC", t0, t1, os.path.join(CBD, "dec_BTC.npy"))
    x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
    x["ok"], x["v"], x["b"] = np.ones(len(q), bool), np.zeros(len(q)), np.zeros(len(q))
    x = make(x)
    x["sig"] = {(tf, lo): C.signal(x, tf, 14, lo) for tf in (5, 15) for lo in (15, 20, 25)}
    XW.clear()
    wprep()
    ey, _ = exit_years()
    TB = {e: table(e) for e in set(ey)}
    rows, li, p0 = [], [], x["o"][30 * DAY]
    for K in (3, 10):
        h, _, pk = walk(TB, ey, "BTC", K)
        ents = [ENT[j] for j in pk[-1]]
        z = oldt(x, ents, ey[-1])
        z = z[z[:, 1] >= 30 * DAY]                            # 12月だけ
        co = S.COST["BTC"]
        n, g = (z[:, 2] - co), ((z[:, 2] - co) * z[:, 3] / K).sum()
        hh = np.r_[h, g]
        rows.append(dict(形=f"BTC・上位{K}個", 取引=len(z), 勝ち=int((n > 0).sum()), 合計パーセント=r4(100 * n.sum(), 1), 一回の平均パーセント=r4(100 * n.mean(), 2), 十二月のR=r4(g, 2), 過去95か月でこれより悪い月=int((h < g).sum()), 過去のいちばん悪い月のR=r4(h.min(), 2), 円_1つの設定に0_01ロット=int(round(0.01 * M7.FX * (n * x["o"][z[:, 1].astype(int)]).sum(), -2)),
                         安定度_11月まで=r4(S.stab(h), 2), 安定度_12月も入れて=r4(S.stab(hh), 2), 後半_11月まで=r4(S.stab(h[60:]), 2), 後半_12月も入れて=r4(S.stab(hh[60:]), 2), 二〇二六年のR_11月まで=r4(h[84:].sum(), 2)))
        if K == 3:
            for v in z[np.argsort(z[:, 1])]:
                i = int(v[1])
                li.append(dict(設定=" ".join(map(str, ("{}分足 {}/{} 荒れ{:g}% {}".format(ents[int(v[0])][0], ents[int(v[0])][1], 100 - ents[int(v[0])][1], 100 * ents[int(v[0])][2], ents[int(v[0])][3]),))), 入った時刻_日本時間=str(np.datetime64(t0 + i + 540, "m")).replace("T", " "), 向き="買い" if v[4] > 0 else "売り", 入った値段=round(x["o"][i]), 費用の後パーセント=r4(100 * (v[2] - co), 2), 持った分=int(v[5]), 途中の含み損パーセント=r4(100 * min(v[4] * ((x["l"] if v[4] > 0 else x["h"])[i:i + int(v[5])] / x["o"][i] - 1)), 1)))
    S.writer("dec_main.csv", rows)
    S.writer("dec_trades.csv", li)
    print(pd.DataFrame(rows).T.to_string(header=False))
    print(pd.DataFrame(li).to_string())
    c = x["c"][30 * DAY:]
    print("BTC 12月1日の始値", round(p0), "いちばん安い所", round(x["l"][30 * DAY:].min()), "12月22日の終わり", round(c[-1]))


def klines(a, t0, t1, f):
    """Binance の公開の1分足（時刻・始値・高値・安値・終値）。1分も抜けていないことを確かめる"""
    import requests
    from concurrent.futures import ThreadPoolExecutor

    def get(t):
        for k in range(6):
            q = requests.get("https://data-api.binance.vision/api/v3/klines", params=dict(symbol=a + "USDT", interval="1m", startTime=t * 60000, endTime=(t + 999) * 60000, limit=1000), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            if q.status_code == 200:
                return [(int(v[0]) // 60000, *map(float, v[1:5])) for v in q.json()]
            time.sleep(1 + k)
        raise RuntimeError(q.status_code)

    if not os.path.exists(f):
        with ThreadPoolExecutor(4) as ex:
            np.save(f, np.array([q for v in ex.map(get, range(t0, t1, 1000)) for q in v]))
    q = np.load(f)
    q = q[(q[:, 0] >= t0) & (q[:, 0] < t1)]
    assert (q[:, 0] == np.arange(t0, t1)).all()
    return q


def decrb():
    """2026年の設定：朝9時 k=1.0・3日平均、夜21時 k=0.8・5日平均、買いだけ。始値が平均より上なら、始値＋k×前の24時間の値幅に逆指値、24時間後に決済"""
    S.OUT, t0, D, rows = OUT, MN("2026-10-20"), R.Data(), []
    for a in R.COINS:
        X = klines(a, t0, MN("2026-12-23"), os.path.join(CBD, f"dec_{a}_1020.npy"))
        for nm, h, off, k, n in (("朝9時", 0, 0, 1.0, 3), ("夜21時", 12, 720, 0.8, 5)):
            m = (len(X) - off) // DAY
            b = X[off:off + m * DAY].reshape(m, DAY, 5)
            o, hi, lo, c = b[:, 0, 1], b[:, :, 2].max(1), b[:, :, 3].min(1), b[:, -1, 4]
            pc = np.r_[np.nan, c[:-1]]
            atr = pd.Series(np.fmax(hi, pc) - np.fmin(lo, pc)).rolling(14).mean().shift(1).to_numpy()
            ma, got = pd.Series(c).rolling(n).mean().shift(1).to_numpy(), []
            for d in range(16, m):
                e = o[d] + k * (hi[d - 1] - lo[d - 1])
                if o[d] > ma[d] and hi[d] >= e:
                    i = int(np.flatnonzero(b[d, :, 2] >= e)[0])
                    e = max(e, b[d, i, 1])
                    got.append((str(np.datetime64(t0 + off + d * DAY + 540, "m"))[:10], (c[d] / e - 1 - S.COST[a] - S.RATE[a] / 360) * e / atr[d], 100 * (c[d] / e - 1)))
            q = D.atr[h]
            old_ = [str(np.datetime64(int(v) + 540, "m"))[:10] for v in q[(q[:, 0] == R.COINS.index(a)) & (q[:, 1] >= t0 + off + 16 * DAY)][:, 1]]
            z = [v for v in got if v[0] >= "2026-12-01"]
            rows.append(dict(時刻=nm, 銘柄=a, 十一月の約定の日がこれまでと同じ=[v[0] for v in got if v[0] < "2026-12-01"] == old_, 十二月の約定=len(z), 日="・".join(v[0][5:] for v in z), R="・".join(f"{v[1]:+.2f}" for v in z), 合計R=r4(sum(v[1] for v in z), 2)))
    S.writer("dec_rb2.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print("合計", round(sum(q["合計R"] for q in rows), 2), "R。1R＝1%（1回0.5%ずつ）なら資金の", round(0.5 * sum(q["合計R"] for q in rows), 2), "%")


def fcoin(a):
    x = coin(a)
    i, g, t, q = go(x, x["k"], x["d"], C.WILD, NEW)
    s = x["d"][np.searchsorted(x["k"], q)]
    ma = np.repeat(pd.Series(x["c"][DAY - 1::DAY]).rolling(5).mean().shift(1).to_numpy(), DAY)[:len(x["c"])]
    return pd.DataFrame(dict(a=a, i=i, s=s, n=g - C.COSTX, R=(g - C.COSTX) * x["w"][i], up=x["c"][q] > ma[q]))[i >= C.I19]


def filt():
    """元の入り方（5分足20/80・荒れ0.5%）と本筋の出口。5日平均（前の日までの終値）より上か下かで分ける"""
    S.OUT = OUT
    with get_context("fork").Pool(4) as p:
        T = pd.concat(p.map(fcoin, C.ALL), ignore_index=True)
    rows, cut = [], C.I19 + 1096 * DAY
    for a, z in (("11銘柄", T[~T.a.isin(R.COINS)]), ("ETH", T[T.a == "ETH"]), ("BTC", T[T.a == "BTC"])):
        for pn, w in (("2019〜21年", z.i < cut), ("2022〜26年", z.i >= cut)):
            for nm, q in (("買い全部", z.s > 0), ("　5日平均より上の時", (z.s > 0) & z.up), ("　5日平均より下の時", (z.s > 0) & ~z.up), ("売り全部", z.s < 0)):
                v = z[w & q]
                m, t = G.tday(v.R, v.i // DAY)
                rows.append(dict(銘柄=a, 期間=pn, 分け方=nm, 回数=len(v), 一回パーセント=r4(100 * v.n.mean(), 2), 一回のR=r4(m, 3), t値=r4(t, 2), 勝率=r4(100 * (v.n > 0).mean(), 0)))
    S.writer("filt.csv", rows)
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
    q = C.load("BTC")                                         # 量・値幅・入れる印を付ける道具が、これまでと同じか（2018〜2019年の700日）
    y = make({k: q[k][150 * DAY:850 * DAY].copy() for k in ("o", "h", "l", "c", "ok")})
    s_ = slice(20 * DAY, 699 * DAY)
    v = [np.nanmax(np.abs(y[k][s_] / q[k][150 * DAY:850 * DAY][s_] - 1)) for k in ("w", "u")]
    print(bad(max(v) < 1e-9 and (y["can"][s_] == q["can"][150 * DAY:850 * DAY][s_]).all() and np.isfinite(y["w"][s_]).all()), "1分足に量と値幅を付ける道具が、これまでと同じ", f"{max(v):.0e}")
    x = coin("ADA")                                           # 足の区切りをずらさない時は元と同じ、ずらすと違う
    k, d = sig(x, 5, 20, 0)
    y = at(x, 0)
    e0, e1 = go(x, x["k"], x["d"], C.WILD, NEW), go(y, k, d.astype(np.int64), C.WILD, NEW)
    k2, d2 = sig(x, 5, 20, 2)
    r2 = S.rsi(x["c"][2:][4::5], 14)
    print(bad(len(e0[0]) == len(e1[0]) and np.abs(e0[1] - e1[1]).max() < 1e-12 and ((k2 + 1) % 5 == 2).all() and ((r2[(k2 - 6) // 5] < 20) == (d2 > 0)).all()), "足の区切りをずらす道具", len(k), len(k2))
    w = scan_s((0, "ADA"))[1]
    w = w[w[:, 0] == GRID.index(NEW)]
    dy = w[:, 1].astype(np.int64) // DAY
    cut = np.array([800, 1500, 3000])
    u = t_until(w[:, 2], dy, cut)
    print(bad(np.abs(u - [G.tday(w[dy < c, 2], dy[dy < c])[1] for c in cut]).max() < 1e-9), "まとめて数えた t 値が、1つずつ数えた値と同じ", np.round(u, 2))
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
    b_ = dict(XW)                                             # 時刻の数え方を5分ずらしても、月の表が同じ（スワップを数える時刻）
    u = table(NEW)
    for a in XW:
        XW[a] = at(XW[a], 0)
    print(bad(all((XW[a]["T"][0] == 5) and np.array_equal(u[a], v) for a, v in table(NEW).items())), "足の区切りをずらす時の月の表が、ずらさない時と同じ")
    XW.update(b_)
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
    {"coins": coins, "check": check, "wf": wf, "shift": shift, "deep": deep, "cbget": cbget, "old": old, "cbpath": cbpath, "use": use, "mix": mix, "chart": chart, "dec": dec, "decrb": decrb, "filt": filt, "asklist": asklist, "run": run, "three": three}[sys.argv[5]]()
