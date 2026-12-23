#!/usr/bin/env python3
"""荒れた時だけに絞って、26なかま全部の入り方を長めの出口で数え直す（スキャルピング第10部、2026-12-23、計画書 research/wild_all.md）。

使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> coins   BTC・ETH を除く11銘柄で、なかまごとの向きと出口を見る（coins_*.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> buys    同じ11銘柄で、買いだけにした時・線まで落ちたら買う形・始まりの時刻を比べる（buy_*.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（BTC・ETH の成績は出さない。check2 は本番の部品）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> run     本番：BTC と ETH（main.csv・lines.csv・years.csv・picks.csv・variants.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> fair    後から足した確かめ：4つの形を、同じ720通りで比べる（fair.csv・fair_pairs.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> more    後から足した確かめ：取引の中身・費用と遅れ・昔の BTC と ETH・12月・円・オススメの形との組み合わせ（more_*.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> use     後から足した確かめ：第8部の形・RSI の買いだけ・買いだけ＋線を、回した時の数字で並べる（use.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> stop    後から足した確かめ：本番の形に、事故よけの損切りを置いた時（stop.csv）
  python3 -I -W ignore project/tools/sc10_lab.py <暗号> <金> <時間足> <1分足> path    後から足した確かめ：入りから出るまでの値段をコインベースに替える（path.csv）

合図は第1部（sc_lab.py）の26なかま。線に触れて入るなかまも含めて、合図が確定した次の1分の始値で入る（線ちょうどの約定は使わない）。
荒れの線・損切り・利確の単位は、合図の時の「5分間の値幅」の直近4時間の平均（値段に対する割合）。損切りは、その0.2倍だけ余分にすべるとみなす。
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc8_lab as M8  # noqa: E402
import numba as nb  # noqa: E402

R, S, C, DAY = M8.R, M8.S, M8.C, M8.DAY
r4 = S.r4
OUT = os.path.join(HERE, "..", "research", "wild_all")
TMP = os.path.join(sys.argv[1], "wild")
EX = ((60, 0, 0, 0), (240, 0, 0, 0), (720, 0, 0, 0), (1440, 0, 0, 0), (240, 0, 3, 1), (1440, 0, 8, 0), (1440, 5, 0, 0), (1440, 5, 10, 0))    # 最長（分）・損切り・利確・RSI50で出る
EXN = ("60分", "4時間", "12時間", "24時間", "利確3倍・RSI50・4時間", "利確8倍・24時間", "損切り5倍・24時間", "損切り5倍・利確10倍・24時間")
G11, G2 = (0.005, 0.007, 0.01, 0.015), (0.003, 0.004, 0.005, 0.007)      # 荒れの線：11銘柄用・BTC と ETH 用
SLIP = 0.2
FL, SD = ("そのまま", "逆の向き"), ("両方", "買いだけ")
MAXT = 1440
FAMS = list(S.FAMS)


# ---------------------------------------------------------------- 1分ごとの「入ったらどうなるか」の表
@nb.njit(cache=True)
def tab(Q, dl, o, h, l, u, rr, nt, rate, EX, slip):
    """Q の1分で合図が確定 → Q+1+dl の始値で入る。戻り値 [買い・売り, 出口, 行] の値動き（スワップは引く、費用は引かない）と持った分"""
    M, ne = len(Q), len(EX)
    V, D = np.empty((2, ne, M), np.float32), np.empty((2, ne, M), np.int16)
    for j in range(M):
        i, w = Q[j] + 1 + dl, u[Q[j]]
        e = o[i]
        for z in range(2):
            s = 1.0 if z == 0 else -1.0
            for x in range(ne):
                H, sl, tp, rx = EX[x]
                if sl == 0 and tp == 0 and rx == 0:
                    t = i + H
                    r = s * (o[t] / e - 1)
                else:
                    t = i
                    while True:
                        a = s * (o[t] / e - 1)
                        if t > i:
                            if sl > 0 and a <= -sl * w:
                                r = a - slip * w
                                break
                            if t - i >= H or (tp > 0 and a >= tp * w) or (rx == 1 and t % 5 == 0 and ((s > 0 and rr[t] >= 50) or (s < 0 and rr[t] <= 50))):
                                r = a
                                break
                        if sl > 0 and s * ((l[t] if s > 0 else h[t]) / e - 1) <= -sl * w:      # 同じ1分で両方に届いたら損切りが先
                            r = -(sl + slip) * w
                            t += 1
                            break
                        if tp > 0 and s * ((h[t] if s > 0 else l[t]) / e - 1) > tp * w:         # 触れただけでは約定とみなさない
                            r = tp * w
                            t += 1
                            break
                        t += 1
                if s > 0:
                    r -= (nt[t] - nt[i]) * rate / 360
                V[z, x, j], D[z, x, j] = r, t - i
    return V, D


@nb.njit(cache=True)
def play(J, d, g, V, D, ent, w, mon, ng, out):
    """1つの合図の、向き2 × 両方か買いだけ × 荒れの線 × 出口。J：表の行、g：荒れの線をいくつ越えているか。out[向き, 側, 線, 出口, （R・量・回数・値動き）, 月]"""
    ne = V.shape[1]
    for f in range(2):
        for b in range(2):
            for q in range(ng):
                for x in range(ne):
                    free = 0
                    for n in range(len(J)):
                        if g[n] <= q:
                            continue
                        s = d[n] if f == 0 else -d[n]
                        if b == 1 and s < 0:
                            continue
                        j = J[n]
                        i = ent[j]
                        if i < free:
                            continue
                        z = 0 if s > 0 else 1
                        m, r = mon[i], V[z, x, j]
                        out[f, b, q, x, 0, m] += r * w[i]
                        out[f, b, q, x, 1, m] += w[i]
                        out[f, b, q, x, 2, m] += 1
                        out[f, b, q, x, 3, m] += r
                        free = i + D[z, x, j]


def load(a, gates, dl=0):
    """銘柄を読み、荒れの線を越えた分だけの表を作る"""
    x = C.load(a)
    n = len(x["o"])
    x["T"] = np.arange(n, dtype=np.int64)
    x["rr"] = M8.rsi_at(x["T"], x["c"])
    x["nt"] = S.nights(n)
    x["mon"] = ((S.START + np.arange(n)).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
    x["a"] = a
    return build(x, gates, dl)


def build(x, gates, dl=0):
    n = len(x["o"])
    ok = np.zeros(n, bool)
    ok[:-1] = (x["u"][:-1] >= gates[0]) & x["can"][1:]
    ok[n - MAXT - 10:] = False
    Q = np.flatnonzero(ok)
    x["gates"], x["Q"], x["ent"] = gates, Q, Q + 1 + dl
    x["pos"] = np.full(n, -1, np.int64)
    x["pos"][Q] = np.arange(len(Q))
    x["V"], x["D"] = tab(Q, dl, x["o"], x["h"], x["l"], x["u"], x["rr"], x["nt"], S.RATE.get(x["a"], S.RATE["ETH"]), np.array(EX, np.int64), SLIP)
    return x


def sigs(fam, tf, x, y, t0=S.START):
    """(名前, 合図が確定した分, 向き)。線に触れるなかまは、触れた1分が合図（S.signals がその分を返す）"""
    for name, k, d, _ in S.signals(fam, tf, x, y, t0):
        yield name, k, d.astype(np.int64)


def count(x, k, d, sh=0):
    """1つの合図の全部の設定の月ごとの成績"""
    n, ng = len(x["o"]), len(x["gates"])
    out = np.zeros((2, 2, ng, len(EX), 4, S.NM))
    if sh:
        k = (k + sh * DAY) % n
        o = np.argsort(k, kind="stable")
        k, d = k[o], d[o]
    j = x["pos"][k]
    q = j >= 0
    k, d, j = k[q], d[q], j[q]
    g = np.searchsorted(np.array(x["gates"]), x["u"][k], "right")
    play(j, d, g, x["V"], x["D"], x["ent"], x["w"], x["mon"], ng, out)
    return out


def allsig(x, y):
    names, out = [], []
    for fam, tf in S.TASKS:
        for nm, k, d in sigs(fam, tf, x, y):
            names.append((fam, tf, nm))
            out.append(count(x, k, d).astype(np.float32))
    return names, np.stack(out)


# ---------------------------------------------------------------- 11銘柄で見る
def ctask(a):
    t = time.time()
    x = load(a, G11)
    names, V = allsig(x, C.load("BTC"))
    np.save(os.path.join(TMP, f"c_{a}.npy"), V)
    print(a, "荒れた分", len(x["Q"]), "合図", len(names), round(time.time() - t), "秒", flush=True)
    return names


def coins():
    os.makedirs(TMP, exist_ok=True)
    todo = [a for a in C.NEW if not os.path.exists(os.path.join(TMP, f"c_{a}.npy"))]
    if todo:
        with get_context("fork").Pool(4) as p:
            names = p.map(ctask, todo, chunksize=1)[0]
        pd.DataFrame(names, columns=["なかま", "足", "名前"]).to_csv(os.path.join(TMP, "names.csv"), index=False)
    N = pd.read_csv(os.path.join(TMP, "names.csv"))
    V = sum(np.load(os.path.join(TMP, f"c_{a}.npy")).astype(float) for a in C.NEW)
    net = V[..., 0, :] - C.COSTX * V[..., 1, :]                      # [合図, 向き, 側, 線, 出口, 月]
    raw, cnt = V[..., 3, S.M1:].sum(-1), V[..., 2, S.M1:].sum(-1)
    st = np.stack([S.st_rows(net[..., a:b]) for a, b in ((S.M1, S.NM), (S.M1, S.M1 + 48), (S.M1 + 48, S.NM))])        # 全部・2019〜22・2023〜26
    np.savez(os.path.join(TMP, "coins_sum.npz"), st=st, raw=raw, cnt=cnt)
    rows = []
    for f in FAMS:
        ix = np.flatnonzero(N["なかま"] == f)
        for z in range(2):
            s = st[:, ix, z]
            q = cnt[ix, z] >= 100
            m = raw[ix, z] / np.maximum(cnt[ix, z], 1) - C.COSTX
            a, b, c = (s[j][q] for j in range(3))
            rows.append(dict(なかま=S.FAMS[f], 向き=FL[z], 設定=int(q.sum()), プラスの割合=r4(100 * (a > 0).mean(), 0), 両方の時期でプラス=r4(100 * ((b > 0) & (c > 0)).mean(), 0), 安定度の真ん中=r4(np.median(a), 2), 真ん中_2019から22=r4(np.median(b), 2), 真ん中_2023から26=r4(np.median(c), 2),
                             上の1割=r4(np.quantile(a, 0.9), 2), 一回の平均の真ん中パーセント=r4(100 * np.median(m[q]), 3), 回数の真ん中=int(np.median(cnt[ix, z][q]))))
    T = pd.DataFrame(rows).sort_values("安定度の真ん中", ascending=False)
    S.OUT = OUT
    S.writer("coins_fam.csv", T.to_dict("records"))
    print(T.to_string(index=False))


# ---------------------------------------------------------------- 荒れた日の買い：引き金は RSI と、始値から下の線
RS = [(tf, lo) for tf in (5, 15) for lo in (15, 20, 25)]
KL = (0.2, 0.35, 0.5, 0.7, 1.0, 1.4)                                     # 始値から、日足 ATR(14) の何倍下に線を引くか
GB = (0.003, 0.004, 0.005, 0.006, 0.007, 0.0085, 0.01)                   # BTC と ETH の荒れの線（第3部・第8部と同じ7つ）
NEW = M8.NEW                                                             # 最長4時間・利確3倍・RSI が50に戻ったら出る
BS = list(range(S.M1, S.NM, 12)) + [S.NM]                                # 毎年1月
FALL = [(n, m) for n in (15, 30, 60, 120) for m in (3, 4, 5, 6, 8)]


def lines(x, h):
    """UTC h 時から始まる1日ごとに、始値−k×（その前の14日の ATR）を初めて下に抜けた分。k ごとの並び"""
    do, _, _, _, atr = S.days_atr(x, h * 60)
    st, out = h * 60 + np.arange(len(do)) * DAY, []
    for k in KL:
        q, d, _ = S.nb_lines(x["o"], x["h"], x["l"], st, do + 1e12, do - k * atr)
        out.append(q[d < 0].astype(np.int64))
    return out


def falls(x, n, m):
    """5分足の終わりで、直近 n 分の下げが値幅の m 倍を越えた最初の分"""
    t = np.arange(4, len(x["o"]), 5)
    t = t[t >= n]
    q = (x["c"][t] / x["c"][t - n] - 1 <= -m * x["u"][t]) & (x["u"][t] > 0)
    return t[q & ~np.r_[False, q[:-1]]]


def play1(x, k, d, g, e, dl=0, sh=0):
    """合図の並び（k 分・向き d）を、荒れの線 g・出口 e で1回ずつ。（入った分・値動き（スワップは引く）・持った分・向き・合図の分）"""
    if sh:
        k = (k + sh * DAY) % len(x["o"])
        o = np.argsort(k, kind="stable")
        k, d = k[o], d[o]
    i, v, t, q = M8.go(x, k, d, g, e, dl)
    H, s = t - x["T"][i], d[np.searchsorted(k, q)]
    return i, v - (s > 0) * (x["nt"][np.minimum(i + H, len(x["nt"]) - 1)] - x["nt"][i]) * S.RATE.get(x["a"], S.RATE["ETH"]) / 360, H, s, q


def table(x, ks, gates, e, dl=0, sh=0):
    """買いの合図の並び ks × 荒れの線の、月ごとの [R, 量, 回数]"""
    v = np.zeros((len(ks) * len(gates), 3, S.NM))
    for j, k in enumerate(ks):
        for n, g in enumerate(gates):
            i, r, *_ = play1(x, k, np.ones(len(k), np.int64), g, e, dl, sh)
            for c, w in enumerate((r * x["w"][i], x["w"][i], np.ones(len(i)))):
                v[j * len(gates) + n, c] = np.bincount(x["mon"][i], weights=w, minlength=S.NM)
    return v


def follow(net, cnt, pay, K, bs, f=None):
    """選び直しの月 bs ごとに、それまでの成績（net）で上位 K 個を選び、次の選び直しまで pay を数える。f＝データの始まりの月（それから12か月は休む）"""
    x, pk, c = np.full(S.NM - S.M1, 0.0 if f is None else np.nan), [], 0.0
    f = S.M0 if f is None else max(f, S.M0)
    for b, e in zip(bs[:-1], bs[1:]):
        if b - f < 12:
            pk.append(np.array([], int))
            continue
        n, m, p = (q(b) if callable(q) else q for q in (net, cnt, pay))
        tr = n[:, f:b]
        sc = np.where((m[:, f:b].sum(1) / ((b - f) / 12) >= C.MIN10) & (tr.mean(1) > 0), S.st_rows(tr), -np.inf)
        k = np.argsort(-sc, kind="stable")[:K]
        k = k[np.isfinite(sc[k])]
        x[b - S.M1:e - S.M1] = p[k, b:e].mean(0) if len(k) else 0.0
        c += m[k, b:e].sum(1).mean() if len(k) else 0.0
        pk.append(k)
    return x, pk, c


def fill(x, a):
    n = len(x["o"])
    x["T"] = np.arange(n, dtype=np.int64)
    x["rr"], x["nt"], x["a"] = M8.rsi_at(x["T"], x["c"]), S.nights(n), a
    x["mon"] = ((S.START + np.arange(n)).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
    return x


def btask(a):
    x = fill(C.load(a), a)
    sg = {q: C.signal(x, q[0], 14, q[1]) for q in RS}
    out = {"買い": table(x, [k[d > 0] for k, d in sg.values()], G11, NEW), "売り": None}
    v = np.zeros((len(RS) * len(G11), 3, S.NM))
    w = np.zeros_like(v)
    for j, (k, d) in enumerate(sg.values()):                      # 両方の向き（1つの設定で同時に持つのは1つ）と、売りだけ
        for n, g in enumerate(G11):
            for z, (kk, dd) in ((v, (k, d)), (w, (k[d < 0], d[d < 0]))):
                i, r, *_ = play1(x, kk, dd.astype(np.int64), g, NEW)
                for c, q in enumerate((r * x["w"][i], x["w"][i], np.ones(len(i)))):
                    z[j * len(G11) + n, c] = np.bincount(x["mon"][i], weights=q, minlength=S.NM)
    out["両方"], out["売り"] = v, w
    out["急落"] = table(x, [falls(x, *q) for q in FALL], G11, NEW)
    out["線"] = np.stack([table(x, lines(x, h), G11, NEW) for h in range(24)])
    t = np.arange(4, len(x["o"]) - 1500, 5)                       # 値動きの大きさと、そのあと4時間
    t = t[(t > 60000) & x["can"][t + 1] & (x["u"][t] >= 0.007)]
    mv = [(t // DAY, x["u"][t], *((x["c"][t] / x["c"][t - n] - 1) / x["u"][t] for n in (15, 30, 60, 240)), x["o"][t + 241] / x["o"][t + 1] - 1)]
    return a, out, np.array(mv[0])


def stn(q):
    q = q[~np.isnan(q)]
    return S.stab(q) if len(q) > 11 else np.nan


def forms(A, h=(0, 12), K=3, mult=1.0):
    """11銘柄の、形ごとの毎年1月の選び直し。{形: {銘柄: 月ごとの成績}}"""
    out = {}
    for a, z in A.items():
        L = np.concatenate([z["線"][q] for q in h])
        f = int(np.flatnonzero(z["両方"][:, 2].sum(0) > 0)[0])
        net = lambda v, m=1.0: v[:, 0] - m * C.COSTX * v[:, 1]           # noqa: E731
        g = lambda *v: follow(net(np.concatenate(v)), np.concatenate(v)[:, 2], net(np.concatenate(v), mult), K, BS, f)[0]      # noqa: E731
        q = {"RSI（両方か買いだけ、第8部の形）": g(z["両方"], z["買い"]), "RSI（買いだけ）": g(z["買い"]), "RSI（売りだけ）": g(z["売り"]), "線まで落ちたら買い": g(L), "短い時間の急落で買い": g(z["急落"])}
        q["第8部の形＋線"] = (q["RSI（両方か買いだけ、第8部の形）"] + q["線まで落ちたら買い"]) / 2
        q["RSI（買いだけ）＋線"] = (q["RSI（買いだけ）"] + q["線まで落ちたら買い"]) / 2
        for n, v in q.items():
            out.setdefault(n, {})[a] = v
    return out


def buyget():
    p = os.path.join(TMP, "buys.npz")
    if not os.path.exists(p):
        os.makedirs(TMP, exist_ok=True)
        with get_context("fork").Pool(4) as q:
            R_ = q.map(btask, C.NEW, chunksize=1)
        np.savez(p, **{f"{a}|{k}": v for a, o, _ in R_ for k, v in o.items()}, **{f"{a}|動き": m for a, _, m in R_})
    z = dict(np.load(p))
    return {a: {k: z[f"{a}|{k}"] for k in ("買い", "売り", "両方", "急落", "線")} for a in C.NEW}, np.concatenate([z[f"{a}|動き"] for a in C.NEW], 1)


def buys():
    S.OUT, t0 = OUT, time.time()
    A, M = buyget()
    print("数え終わり", round(time.time() - t0), "秒", flush=True)
    rows = []
    for j, n in enumerate((15, 30, 60, 240)):
        for lo, hi in ((-99, -8), (-8, -6), (-6, -4), (-4, -2), (-2, 2), (2, 4), (4, 6), (6, 8), (8, 99)):
            q = (M[2 + j] > lo) & (M[2 + j] <= hi)
            m, t = M8.G.tday(M[6][q], M[0][q])
            rows.append(dict(直近の分=n, 動きは値幅の何倍="8倍以上の下げ" if lo == -99 else "8倍以上の上げ" if hi == 99 else f"{lo}〜{hi}", 五分足の数=int(q.sum()), そのあと4時間パーセント=r4(100 * m, 2), t値=r4(t, 1)))
    S.writer("buy_move.csv", rows)
    print(pd.DataFrame(rows).pivot(index="直近の分", columns="動きは値幅の何倍", values="そのあと4時間パーセント").to_string())
    rows = []
    for nm, (p, q) in {"2018年": (12, 24), "2019〜20年": (24, 48), "2021〜22年": (48, 72), "2023〜24年": (72, 96), "2025〜26年": (96, S.NM)}.items():
        p, q = p + S.M1 - 24, min(q + S.M1 - 24, S.NM)
        d = {"期間": nm}
        for k in ("買い", "売り"):
            v = sum(z[k] for z in A.values())
            s = S.st_rows((v[:, 0] - C.COSTX * v[:, 1])[:, p:q])
            d |= {f"{k}_プラスの設定": int((s > 0).sum()), f"{k}_安定度の真ん中": r4(float(np.median(s)), 2)}
        rows.append(d | {"設定の数": len(s)})
    S.writer("buy_side.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows = []
    for K in (3, 10):
        F, F2 = forms(A, K=K), forms(A, K=K, mult=2.0)
        for n, z in F.items():
            s = [stn(v) for v in z.values()]
            rows.append(dict(形=n, 上位=K, 十一銘柄の平均=r4(np.mean(s), 2), 一番低い銘柄=r4(min(s), 2), 前半_2021から23=r4(np.nanmean([stn(v[24:60]) for v in z.values()]), 2), 後半_2024から26=r4(np.mean([stn(v[60:]) for v in z.values()]), 2), 費用2倍=r4(np.mean([stn(v) for v in F2[n].values()]), 2), 十一銘柄を一緒に=r4(stn(np.nanmean(np.stack(list(z.values())), 0)), 2)))
    S.writer("buy_form.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows, ok, n = [], 0, 0
    for h in range(12):
        F, F2 = forms(A, (h, h + 12)), forms(A, (h, h + 12), mult=2.0)
        z, z2, L = F["RSI（買いだけ）＋線"], F2["RSI（買いだけ）＋線"], F["線まで落ちたら買い"]
        s = [stn(v) for v in z.values()]
        for a in z:
            n += 1
            ok += stn(z[a]) >= 1 and not stn(z[a][24:60]) < 0.5 and stn(z[a][60:]) >= 0.5 and stn(z2[a]) >= 0.5
        rows.append(dict(始まり=f"{(h + 9) % 24}時と{(h + 21) % 24}時", 線だけ=r4(np.mean([stn(v) for v in L.values()]), 2), RSIと半々=r4(np.mean(s), 2), 半々の一番低い銘柄=r4(min(s), 2)))
    S.writer("buy_start.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print(f"線1〜3を全部通った割合 {ok}/{n}", round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 本番（BTC と ETH）
X2 = {}
FORM = [(p, sn, K) for p in ("両輪", "RSI", "線") for sn in S.SETS for K in S.KS]
MAIN = ("両輪", "BTC", 3)
EY = []


def fname(p, sn, K):
    return f"{ {'両輪': 'RL', 'RSI': 'RBUY', '線': 'LBUY'}[p]}-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}"


def prep():
    for a in S.COINS:
        x = X2[a] = fill(C.load(a), a)
        x["rs"] = [k[d > 0].astype(np.int64) for k, d in (C.signal(x, tf, 14, lo) for tf, lo in RS)]
        x["ln"] = [lines(x, h) for h in range(24)]


def tabs(es, sh=0, dl=0, h=(0, 12)):
    """{(引き金, 出口): {銘柄: 表}}"""
    return {(p, e): {a: table(x, x["rs"] if p == "RSI" else [k for q in h for k in x["ln"][q]], GB, e, dl, sh) for a, x in X2.items()} for e in set(es) for p in ("RSI", "線")}


def ser(TB, p, sn, K, mult=1.0, TS=None, ey=None, bs=BS):
    """形の月ごとの成績。ey：選び直しの月 → 出口。TS：成績を数える側だけ替える時"""
    if p == "両輪":
        a, b = (ser(TB, q, sn, K, mult, TS, ey, bs) for q in ("RSI", "線"))
        return (a[0] + b[0]) / 2, (a[1], b[1]), a[2] + b[2]
    ey = ey or (lambda b: EY[(b - S.M1) // 12])
    f = lambda T, m: lambda b: C.net_of(T[p, ey(b)], S.SETS[sn], m)[0]                    # noqa: E731
    return follow(f(TB, 1.0), lambda b: C.net_of(TB[p, ey(b)], S.SETS[sn])[1], f(TS or TB, mult), K, bs)


def ftask(sh):
    TB = tabs(EY, sh)
    return np.array([ser(TB, *q)[0] for q in FORM])


def exits():
    """足の区切り5通り × 選び直しの月ごとの、11銘柄の過去だけで選んだ出口（第8部の shift と同じ）"""
    p = os.path.join(TMP, "exits.npy")
    if not os.path.exists(p):
        B = np.array([int((np.datetime64("2017-01", "M") + m).astype("datetime64[D]").astype(int) - S.START.astype("datetime64[D]").astype(int)) for m in range(S.NM + 1)])
        with get_context("fork").Pool(4) as q:
            A = q.map(M8.scan_s, [(z, a) for z in range(5) for a in C.NEW], chunksize=1)
        out = np.zeros((5, S.NM), int)
        for z in range(5):
            v = np.concatenate([w for y, w in A if y == z])
            t = np.array([M8.t_until(w[:, 2], w[:, 1].astype(np.int64) // DAY, B - 1) for w in (v[v[:, 0] == j] for j in range(len(M8.GRID)))])
            out[z, S.M1:] = [int(np.argmax(t[:, m])) for m in range(S.M1, S.NM)]
        np.save(p, out)
    return np.load(p)


def vtask(v):
    """線5のための表。("RSI", 区切り, 出口) か ("線", 始まりの時, 出口)。BTC だけ"""
    p, z, e = v
    x = X2["BTC"]
    if p == "線":
        return v, table(x, x["ln"][z], GB, e)
    s5, s15 = M8.SHF[z]
    y = M8.at(x, s5)
    return v, table(y, [k[d > 0].astype(np.int64) for k, d in (M8.sig(x, tf, lo, s5 if tf == 5 else s15) for tf, lo in RS)], GB, e)


def variants():
    """BTC・上位3個：足の区切り5通り × 始まりの時刻12組 × 選び直しの月12通り"""
    E = exits()
    ex = lambda z, b: M8.GRID[E[z, b]]                                                    # noqa: E731
    use = sorted({("RSI", z, ex(z, b)) for z in range(5) for b in range(S.M1, S.NM)} | {("線", h, ex(0, b)) for h in range(24) for b in range(S.M1, S.NM)}, key=str)
    with get_context("fork").Pool(4) as p:
        T = dict(p.map(vtask, use, chunksize=4))
    co, out = S.COST["BTC"], []
    net = lambda v, m=1.0: v[:, 0] - m * co * v[:, 1]                                     # noqa: E731
    for m in range(1, 13):
        bs = R.anchors(m) + [S.NM]
        a = [[follow(lambda b, z=z: net(T["RSI", z, ex(z, b)]), lambda b, z=z: T["RSI", z, ex(z, b)][:, 2], lambda b, z=z, u=u: net(T["RSI", z, ex(z, b)], u), 3, bs)[0] for u in (1.0, 2.0)] for z in range(5)]
        cat = lambda b, h: np.concatenate([T["線", h, ex(0, b)], T["線", h + 12, ex(0, b)]])      # noqa: E731
        c = [[follow(lambda b, h=h: net(cat(b, h)), lambda b, h=h: cat(b, h)[:, 2], lambda b, h=h, u=u: net(cat(b, h), u), 3, bs)[0] for u in (1.0, 2.0)] for h in range(12)]
        out += [dict(区切り=f"{M8.SHF[z][0]}分・{M8.SHF[z][1]}分", 始まり=f"{(h + 9) % 24}時と{(h + 21) % 24}時", 選び直しの月=m, 安定度_2019年から=r4(w[0], 3), 前半_2021から23=r4(w[1], 3), 後半_2024から26=r4(w[2], 3), 費用2倍=r4(S.stab((a[z][1] + c[h][1]) / 2), 3), 一年パーセント=r4(3 * (a[z][0] + c[h][0]).mean(), 3), RSIだけ=r4(S.stab(a[z][0]), 3), 線だけ=r4(S.stab(c[h][0]), 3)) for z in range(5) for h in range(12) for w in [R.three((a[z][0] + c[h][0]) / 2)]]
    return pd.DataFrame(out)


def meta(B):
    """決まり選びも過去だけ：毎年1月に、5つの形から、11銘柄のそれまでの選び直しの成績の平均が一番高い形を選ぶ（2019年は記録がないので第8部の形）。B：{形: BTC の月ごとの成績}"""
    F = forms(buyget()[0])
    x, out = np.zeros(S.NM - S.M1), []
    for y, b in enumerate(range(0, S.NM - S.M1, 12)):
        q = {n: np.nanmean([stn(v[:b]) for v in F[n].values()]) if b else 0.0 for n in B}
        n = max(q, key=q.get) if b else list(B)[0]
        x[b:b + 12] = B[n][b:b + 12]
        out.append(dict(年=2019 + y, 選んだ形=n, **{f"それまでの安定度_{k}": r4(v, 2) if b else "" for k, v in q.items()}))
    return x, out


def nights_from(t0, n):
    """t0（分）から数えた、1分ごとの、その分までに過ぎた晩の合計（S.nights と同じ数え方）"""
    v = np.zeros(n)
    d0 = np.datetime64(int(t0), "m")
    for d in pd.date_range(pd.Timestamp(d0).normalize(), periods=n // DAY + 2, freq="D"):
        t = pd.Timestamp(d.strftime("%Y-%m-%d ") + "17:00").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        j = int((np.datetime64(t, "m") - d0).astype(int))
        if 0 <= j < n:
            v[j] += S.FRI3[d.dayofweek]
    return np.cumsum(v)


def decx(a):
    """2026年10月20日〜12月22日の1分足（公開の値段）。成績に使うのは12月だけ"""
    t0 = M8.MN("2026-10-20")
    q = M8.klines(a, t0, M8.MN("2026-12-23"), os.path.join(M8.CBD, f"dec_{a}_1020.npy"))
    x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
    x["ok"], x["v"], x["b"] = np.ones(len(q), bool), np.zeros(len(q)), np.zeros(len(q))
    x = M8.make(x)
    x["a"], x["nt"], x["t0"], x["i0"] = a, nights_from(t0, len(q)), t0, M8.MN("2026-12-01") - t0
    return x


def oldx(a):
    x = M8.oldx(a)
    x["a"], x["nt"] = a, nights_from(M8.MN(M8.OLDF[a]), len(x["o"]))
    return x


def trades(x, pk, e, dl=0, sh=0):
    """選んだ設定（RSI の番号の並び、線の番号の並び）の取引。q＝1つ分の重み（両輪の中で合計1）"""
    out = []
    rs = [k[d > 0].astype(np.int64) for k, d in (C.signal(x, tf, 14, lo) for tf, lo in RS)] if "rs" not in x else x["rs"]
    ln = [k for h in (0, 12) for k in (x["ln"][h] if "ln" in x else lines(x, h))]
    for p, ks, js in (("RSI", rs, pk[0]), ("線", ln, pk[1])):
        for j in js:
            k, g = ks[j // len(GB)], GB[j % len(GB)]
            i, v, H, _, q = play1(x, k, np.ones(len(k), np.int64), g, e, dl, sh)
            out.append(pd.DataFrame(dict(a=x["a"], p=p, j=j, i=i, g=v, H=H, w=x["w"][i], u=x["u"][q], q=0.5 / len(js), c=S.COST[x["a"]])))
    return pd.concat(out, ignore_index=True)


def sname(p, j):
    n, g = divmod(int(j), len(GB))
    if p == "RSI":
        return f"{RS[n][0]}分足の RSI が{RS[n][1]}以下・値幅{100 * GB[g]:g}%以上"
    return f"{'9時' if n < len(KL) else '21時'}の始値から ATR の{KL[n % len(KL)]:g}倍下・値幅{100 * GB[g]:g}%以上"


def run():
    S.OUT, t0 = OUT, time.time()
    EY[:] = [M8.GRID[j] for j in exits()[0, S.M1::12]]
    print("年ごとの出口", [M8.xname(e) for e in EY], round(time.time() - t0), "秒", flush=True)
    prep()
    TB, T5 = tabs(EY), tabs(EY, dl=5)
    with get_context("fork").Pool(4) as p:
        F = np.array(p.map(ftask, np.random.default_rng(20261223).integers(60, 3392 - 60, 200).tolist()))
    print("でたらめ200回まで", round(time.time() - t0), "秒", flush=True)
    rows, keep = [], {}
    for j, q in enumerate(FORM):
        x, pk, cnt = ser(TB, *q)
        a, b, c = R.three(x)
        m = {k: S.stab(ser(TB, *q, k)[0]) for k in (2.0, 3.0)}
        f95 = float(np.quantile([S.stab(v) for v in F[:, j]], 0.95))
        ok = a >= 1 and b >= 0.5 and c >= 0.5 and m[2.0] >= 0.5 and a > f95
        keep[q] = x, pk
        rows.append(dict(形=fname(*q), 判定="★の線の上" if ok else ("△" if a >= 0.5 and m[2.0] >= 0 else "×"), 安定度_2019年から=r4(a, 2), 前半_2021から23=r4(b, 2), 後半_2024から26=r4(c, 2), 費用2倍=r4(m[2.0], 2), 費用3倍=r4(m[3.0], 2), 五分遅れ=r4(S.stab(ser(TB, *q, TS=T5)[0]), 2), ニセの95点=r4(f95, 2), ニセが本物以上=int(sum(S.stab(v) >= a for v in F[:, j])), 一年パーセント=r4(6 * x.mean(), 2), 落ち込みパーセント=r4(0.5 * R.maxdd(x), 2), 年の回数=r4(cnt / (95 / 12), 0)))
    S.writer("main.csv", rows)
    print(pd.DataFrame(rows).to_string(), flush=True)
    x, pk = keep[MAIN]
    r = rows[FORM.index(MAIN)]
    V = variants()
    V.to_csv(os.path.join(OUT, "variants.csv"), index=False, encoding="utf-8-sig")
    med = float(V["安定度_2019年から"].median())
    print("720通りまで", round(time.time() - t0), "秒", flush=True)
    top = (pk[0][-1], pk[1][-1])
    o = trades(oldx("BTC"), top, EY[-1])
    day = o.i.to_numpy() // DAY
    v1, v3 = ((o.g - k * o.c) * o.w for k in (1, 3))
    m1, t1 = M8.G.tday(v1.to_numpy(), day)
    d = trades(D_ := decx("BTC"), top, EY[-1])
    d = d[d.i >= D_["i0"]]
    dr = float(((d.g - d.c) * d.w * d.q).sum())
    s12 = S.stab(np.r_[x, dr])
    M8.wprep()
    BT = {e: M8.table(e) for e in set(EY)}
    reb = M8.walk(BT, EY, "BTC", 3)[0]
    B = {"RSI（両方か買いだけ、第8部の形）": reb, "RSI（買いだけ）": keep["RSI", "BTC", 3][0], "線まで落ちたら買い": keep["線", "BTC", 3][0]}
    B["第8部の形＋線"] = (reb + B["線まで落ちたら買い"]) / 2
    B["RSI（買いだけ）＋線"] = x
    xm, how = meta(B)
    ln = [("1. 2019年からの安定度が1.0以上", r4(r["安定度_2019年から"], 2), r["安定度_2019年から"] >= 1), ("2. 2021〜23年と2024〜26年がどちらも0.5以上", f"{r['前半_2021から23']}・{r['後半_2024から26']}", min(r["前半_2021から23"], r["後半_2024から26"]) >= 0.5), ("3. 費用2倍で0.5以上", r["費用2倍"], r["費用2倍"] >= 0.5),
          ("4. でたらめ200回の95%点より上", f"{r['ニセの95点']}（本物以上は{r['ニセが本物以上']}回）", r["安定度_2019年から"] > r["ニセの95点"]), ("5. 720通りの真ん中が1.0以上", r4(med, 2), med >= 1), ("6. 2015年7月〜2017年8月の BTC で、1回の平均がプラス・t 値2以上・費用3倍でもプラス", f"{m1:+.3f}R・t {t1:.2f}・費用3倍 {v3.mean():+.3f}R（{len(o)}回）", m1 > 0 and t1 >= 2 and v3.mean() > 0),
          ("7. 入るのが5分遅れても0.5以上", r["五分遅れ"], r["五分遅れ"] >= 0.5), ("8. 2026年12月1〜22日を足しても1.0以上", f"{s12:.2f}（12月は{dr:+.2f}R、{len(d)}回）", s12 >= 1), ("9. 決まり選びも毎年1月に11銘柄の過去だけで行って1.0以上", r4(S.stab(xm), 2), S.stab(xm) >= 1)]
    S.writer("lines.csv", [dict(合格の線=a, 結果=b, 判定="○" if c else "×") for a, b, c in ln])
    for q in ln:
        print("○" if q[2] else "×", *q[:2])
    S.writer("years.csv", [dict(形=n, 安定度=r4(S.stab(v), 2), **{f"{2019 + y}年": r4(0.5 * v[12 * y:12 * y + 12].sum(), 4) for y in range(8)}) for n, v in (B | {"決まり選びも過去だけ": xm}).items()])
    S.writer("meta.csv", how)
    S.writer("picks.csv", [dict(年=2019 + y, 引き金=p, 順位=n + 1, 設定=sname(p, j), 出口=M8.xname(EY[y])) for p, k in zip(("RSI", "線"), pk) for y, js in enumerate(k) for n, j in enumerate(js)])
    np.savez(os.path.join(TMP, "main.npz"), x=x, reb=reb, xm=xm, F=F[:, FORM.index(MAIN)], dec=dr, rbuy=B["RSI（買いだけ）"], lbuy=B["線まで落ちたら買い"])
    for f in ("years.csv", "meta.csv"):
        print(pd.read_csv(os.path.join(OUT, f), encoding="utf-8-sig").to_string())
    print(round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 後から足した確かめ（判定は変えない）
def vtask2(v):
    """BTC の表。(引き金, 区切りか始まりの時, 出口, 遅れ)。両方＝第8部の入り方84通り"""
    p, z, e, dl = v
    x = X2["BTC"]
    if p == "線":
        return v, table(x, x["ln"][z], GB, e, dl)
    s5, s15 = M8.SHF[z]
    y = M8.at(x, s5)
    sg = [M8.sig(y, tf, lo, s5 if tf == 5 else s15) for tf, lo in RS]
    b = table(y, [k[d > 0].astype(np.int64) for k, d in sg], GB, e, dl)
    if p == "RSI":
        return v, b
    w = np.zeros((len(RS) * len(GB), 3, S.NM))
    for j, (k, d) in enumerate(sg):
        for n, g in enumerate(GB):
            i, q, *_ = play1(y, k, d.astype(np.int64), g, e, dl)
            for c, u in enumerate((q * y["w"][i], y["w"][i], np.ones(len(i)))):
                w[j * len(GB) + n, c] = np.bincount(y["mon"][i], weights=u, minlength=S.NM)
    return v, np.concatenate([w, b])


def fair():
    S.OUT, t0 = OUT, time.time()
    prep()
    E = exits()
    ex = lambda z, b: M8.GRID[E[z, b]]                                                    # noqa: E731
    use = [(p, z, e, dl) for dl in (0, 5) for p, z, e in sorted({(p, z, ex(z, b)) for p in ("RSI", "両方") for z in range(5) for b in range(S.M1, S.NM)} | {("線", h, ex(0, b)) for h in range(24) for b in range(S.M1, S.NM)}, key=str)]
    with get_context("fork").Pool(4) as p:
        T = dict(p.map(vtask2, use, chunksize=4))
    print("表", len(use), "枚まで", round(time.time() - t0), "秒", flush=True)
    co = S.COST["BTC"]
    net = lambda v, m=1.0: v[:, 0] - m * co * v[:, 1]                                     # noqa: E731
    KIND = (("費用1倍", 1.0, 0), ("費用2倍", 2.0, 0), ("費用5倍", 5.0, 0), ("5分遅れ", 1.0, 5))
    D = {}
    for K in (3, 10):
        for m in range(1, 13):
            bs = R.anchors(m) + [S.NM]
            for p, zs in (("RSI", range(5)), ("両方", range(5)), ("線", range(12))):
                for z in zs:
                    q = 0 if p == "線" else z
                    f = (lambda b, dl=0, z=z: np.concatenate([T["線", z, ex(0, b), dl], T["線", z + 12, ex(0, b), dl]])) if p == "線" else (lambda b, dl=0, z=z, p=p: T[p, z, ex(z, b), dl])
                    for nm, u, dl in KIND:
                        D[p, K, m, z, nm] = follow(lambda b: net(f(b)), lambda b: f(b)[:, 2], lambda b: net(f(b, dl), u), K, bs)[0]
    names = {"第8部の形（売りもやる）": lambda *a: D["両方", a[0], a[1], a[2], a[4]], "RSI の買いだけ": lambda *a: D["RSI", a[0], a[1], a[2], a[4]], "線だけ": lambda *a: D["線", a[0], a[1], a[3], a[4]], "RSI の買いだけ＋線": lambda *a: (D["RSI", a[0], a[1], a[2], a[4]] + D["線", a[0], a[1], a[3], a[4]]) / 2}
    rows, P, V = [], [], {}
    for K in (3, 10):
        for n, f in names.items():
            for nm, *_ in KIND:
                V[K, n, nm] = np.array([R.three(f(K, m, z, h, nm)) for z in range(5) for h in range(12) for m in range(1, 13)])
            a = V[K, n, "費用1倍"]
            rows.append(dict(形=n, 上位=K, 真ん中=r4(np.median(a[:, 0]), 2), 下から1割=r4(np.quantile(a[:, 0], 0.1), 2), 上から1割=r4(np.quantile(a[:, 0], 0.9), 2), 前半の真ん中=r4(np.median(a[:, 1]), 2), 後半の真ん中=r4(np.median(a[:, 2]), 2), 費用2倍=r4(np.median(V[K, n, "費用2倍"][:, 0]), 2), 費用5倍=r4(np.median(V[K, n, "費用5倍"][:, 0]), 2), 五分遅れ=r4(np.median(V[K, n, "5分遅れ"][:, 0]), 2), 一より上の割合=r4(100 * (a[:, 0] >= 1).mean(), 0), 朝9時夜9時の組の真ん中=r4(np.median(a[:, 0].reshape(5, 12, 12)[:, 0]), 2)))
        for n in list(names)[1:]:
            for nm in ("費用1倍", "5分遅れ"):
                d = V[K, n, nm][:, 0] - V[K, "第8部の形（売りもやる）", nm][:, 0]
                P.append(dict(比べる形=n, 上位=K, 条件=nm, 第8部の形より上=int((d > 0).sum()), 全部=len(d), 差の真ん中=r4(np.median(d), 2)))
    S.writer("fair.csv", rows)
    S.writer("fair_pairs.csv", P)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(P).to_string())
    print(round(time.time() - t0), "秒")


def ready():
    """本番と同じ選び直しをして、(月ごとの成績, 年ごとの設定) を返す"""
    EY[:] = [M8.GRID[j] for j in exits()[0, S.M1::12]]
    prep()
    TB = tabs(EY)
    return TB, {q: ser(TB, *q)[:2] for q in FORM}


def years(pk, a="BTC", dl=0, awake=False, sh=0):
    """本番の形の、2019年から2026年11月までの取引の一覧"""
    out = []
    for y in range(8):
        t = trades(X2[a], (pk[0][y], pk[1][y]), EY[y], dl, sh)
        m = X2[a]["mon"][t.i]
        out.append(t[(m >= BS[y]) & (m < BS[y + 1])])
    t = pd.concat(out, ignore_index=True)
    t["m"] = X2[a]["mon"][t.i] - S.M1
    return t[M8.M7.hand(t.i.to_numpy() + int(S.START.astype(np.int64)))].reset_index(drop=True) if awake else t


def mon(t, mult=1.0):
    return np.bincount(t.m, (t.g - mult * t.c) * t.w * t.q, 95)


def more():
    S.OUT, t0 = OUT, time.time()
    TB, F = ready()
    x, pk = F[MAIN]
    T = years(pk)
    say = lambda a, b: print(a, b, flush=True)                                            # noqa: E731
    say("本番の月の表と、取引の一覧の合計の差", float(np.abs(mon(T) - x).max()))
    Y = 0.01 * M8.M7.LOT["BTC"][1] * M8.M7.FX
    n = 100 * (T.g - T.c)
    lo = np.array([X2["BTC"]["l"][i:i + max(H, 1)].min() / X2["BTC"]["o"][i] - 1 for i, H in zip(T.i, T.H)])
    r_ = (T.g - T.c) * T.w * T.q
    day = T.i // DAY
    D = r_.groupby(day.to_numpy()).sum().sort_values(ascending=False)
    top = lambda k: S.stab(np.bincount(T.m[~day.isin(D.index[:k])], r_[~day.isin(D.index[:k])], 95))      # noqa: E731
    z = np.zeros(len(X2["BTC"]["o"]) + 1)
    np.add.at(z, T.i, 1)
    np.add.at(z, T.i + T.H, -1)
    y = np.bincount(T.m // 12, (T.g - T.c) * Y, 8)
    rows = [("取引（6つの設定の合計）", len(T)), ("別々の合図（同じ1時間は1回）", len(np.unique(T.i // 60))), ("合図の出た日", len(D)), ("RSI の取引・線の取引", f"{(T.p == 'RSI').sum()}・{(T.p == '線').sum()}"), ("勝率", f"{100 * (n > 0).mean():.0f}%"), ("1回の平均（費用の前・後）", f"{100 * T.g.mean():+.2f}%・{n.mean():+.2f}%"), ("RSI の1回の平均・線の1回の平均", f"{n[T.p == 'RSI'].mean():+.2f}%・{n[T.p == '線'].mean():+.2f}%"), ("一番の負け", f"{n.min():.1f}%"), ("途中の含み損の一番大きい所", f"{100 * lo.min():.1f}%"), ("平均で持った分", round(float(T.H.mean()))),
            ("プラスの月・マイナスの月・取引のない月", f"{(x > 0).sum()}・{(x < 0).sum()}・{(x == 0).sum()}"), ("上位5日が利益に占める割合", f"{100 * D.iloc[:5].sum() / D.sum():.0f}%"), ("上位5日を除いた安定度", r4(top(5), 2)), ("上位10日を除いた安定度", r4(top(10), 2)), ("同時に持った数の最大", int(np.cumsum(z).max())), ("0.01ロットずつの円（1年、2019年から）", int(round(y.sum() / 95 * 12, -2))), ("0.01ロットずつの円（1年、2023年から）", int(round(y[4:].sum() / 47 * 12, -2))), ("一番悪い月の円", int(round(np.bincount(T.m, (T.g - T.c) * Y, 95).min(), -2)))]
    S.writer("more_main.csv", [dict(項目=a, 値=b) for a, b in rows])
    S.writer("trades.csv", [dict(設定=sname(u.p, u.j), 引き金=u.p, 入った時刻_UTC=str(S.START + int(u.i)).replace("T", " "), 入った値段=float(X2["BTC"]["o"][u.i]), 値動きパーセント=r4(100 * u.g, 5), 持った分=int(u.H), 量=r4(u.w, 5)) for u in T.sort_values(["i", "p", "j"]).itertuples()])
    print(pd.DataFrame(rows).to_string(header=False, index=False))
    rows = [dict(条件="元のまま", 安定度=S.stab(x), 前半=S.stab(x[24:60]), 後半=S.stab(x[60:]), 一年パーセント=6 * x.mean())]
    for nm, k in [(f"費用{m}倍", dict(mult=m)) for m in (2, 3, 5, 10)] + [(f"{d}分遅れ", dict(dl=d)) for d in (1, 3, 5, 10, 15, 30, 60)] + [("手で回す（0〜7時は見送り・5分遅れ）", dict(dl=5, awake=True)), ("手で回す・費用3倍", dict(dl=5, awake=True, mult=3)), ("5分遅れ・費用5倍", dict(dl=5, mult=5))]:
        v = mon(years(pk, dl=k.get("dl", 0), awake=k.get("awake", False)), k.get("mult", 1.0))
        rows.append(dict(条件=nm, 安定度=S.stab(v), 前半=S.stab(v[24:60]), 後半=S.stab(v[60:]), 一年パーセント=6 * v.mean()))
    rows = [{k: (r4(v, 2) if isinstance(v, float) else v) for k, v in q.items()} for q in rows]
    S.writer("more_cost.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows = []
    for a in S.COINS:                                                                     # 昔の値段：2026年の設定（BTC で選んだもの）
        xo = oldx(a)
        nd = len(xo["o"]) // DAY
        o = trades(xo, (pk[0][-1], pk[1][-1]), EY[-1])
        o["yr"] = (np.datetime64(M8.MN(M8.OLDF[a]), "m") + o.i.to_numpy()).astype("datetime64[Y]").astype(int) + 1970
        sh = {p: [] for p in ("両輪", "RSI", "線")}
        for q in range(30, nd - 30, 2):
            u = trades(xo, (pk[0][-1], pk[1][-1]), EY[-1], sh=q)
            v = (u.g - u.c) * u.w
            sh["両輪"].append(v.mean())
            for p in ("RSI", "線"):
                sh[p].append(v[u.p == p].mean())
        for p in ("両輪", "RSI", "線"):
            u = o if p == "両輪" else o[o.p == p]
            v = ((u.g - u.c) * u.w).to_numpy()
            m, t = M8.G.tday(v, u.i.to_numpy() // DAY)
            f = np.array(sh[p])
            rows.append(dict(銘柄=a, 引き金=p, 取引=len(u), 合図の出た日=len(np.unique(u.i // DAY)), 一回パーセント=r4(100 * (u.g - u.c).mean(), 2), 一回のR=r4(m, 3), t値=r4(t, 2), 費用3倍のR=r4(((u.g - 3 * u.c) * u.w).mean(), 3), でたらめの95点=r4(float(np.quantile(f, 0.95)), 3), でたらめが本物以上の割合=r4(100 * float((f >= m).mean()), 1), 勝率=r4(100 * ((u.g - u.c) > 0).mean(), 0), **{f"{q}年": r4(100 * (u.g - u.c)[u.yr == q].mean(), 2) if (u.yr == q).any() else "" for q in (2015, 2016, 2017)}))
    S.writer("more_old.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows, li = [], []                                                                     # 2026年12月1〜22日
    for q in (("両輪", "BTC", 3), ("両輪", "BTC", 10), ("RSI", "BTC", 3), ("線", "BTC", 3), ("両輪", "BTC・ETH", 3), ("両輪", "BTC・ETH", 10)):
        h, k = F[q]
        k = k if q[0] == "両輪" else ((k, [[]] * 8) if q[0] == "RSI" else ([[]] * 8, k))
        tot, cnt, win, yen = 0.0, 0, 0, 0.0
        for a in S.SETS[q[1]]:
            xd = decx(a)
            js = tuple(np.array(v[-1], int) for v in k)
            t = pd.concat([trades(xd, (js[0], js[1][:0]), EY[-1]) if len(js[0]) else pd.DataFrame(), trades(xd, (js[0][:0], js[1]), EY[-1]) if len(js[1]) else pd.DataFrame()])
            t = t[t.i >= xd["i0"]]
            v = (t.g - t.c) * t.w * t.q * (1 if q[0] == "両輪" else 2)
            tot, cnt, win, yen = tot + v.sum(), cnt + len(t), win + int((t.g > t.c).sum()), yen + float(((t.g - t.c) * xd["o"][t.i.to_numpy()]).sum()) * (0.01 if a == "BTC" else 0.1) * M8.M7.FX
            if q == MAIN:
                li = [dict(設定=sname(u.p, u.j), 入った時刻_日本時間=str(np.datetime64(xd["t0"] + int(u.i) + 540, "m")).replace("T", " "), 入った値段=round(xd["o"][int(u.i)]), 費用の後パーセント=r4(100 * (u.g - u.c), 2), 持った分=int(u.H)) for u in t.sort_values("i").itertuples()]
        rows.append(dict(形=fname(*q), 取引=cnt, 勝ち=win, 十二月のR=r4(tot, 2), 円=int(round(yen, -2)), 十一月まで=r4(S.stab(h), 2), 十二月も足して=r4(S.stab(np.r_[h, tot]), 2), 過去のいちばん悪い月のR=r4(h.min(), 2)))
    S.writer("more_dec.csv", rows)
    S.writer("more_dec_trades.csv", li)
    print(pd.DataFrame(rows).to_string())
    print(pd.DataFrame(li).to_string())
    print(round(time.time() - t0), "秒")
    DA, rows = R.Data(), []                                                               # オススメの形（RB2-BE-1）との組み合わせ
    AP = [R.a_path(DA, X2, h)[:2] for h in range(12)]
    A0 = [R.dd24(R.curve(*p)) for p in AP]
    B8 = np.load(os.path.join(TMP, "main.npz"))["reb"]
    for nm, q in (("オススメの形だけ", None), ("＋第8部の形（REB2-BTC-3）", "reb"), ("＋RL-BTC-3", ("両輪", "BTC", 3)), ("＋RL-BTC-10", ("両輪", "BTC", 10)), ("＋RBUY-BTC-3（RSI の買いだけ）", ("RSI", "BTC", 3)), ("＋LBUY-BTC-3（線だけ）", ("線", "BTC", 3))):
        v = np.zeros(95) if q is None else (B8 if q == "reb" else F[q][0])
        t = years(F[q][1]) if q and q != "reb" and q[0] == "両輪" else None
        for k in ((0,) if q is None else (1, 2, 4)):
            lam = R.LAM * k
            o = R.outlook(DA, {m: lam * v for m in range(1, 13)})
            up = int(sum(R.stab(a + lam * v) > R.stab(a) for a in DA.A.values()))
            d = A0
            if t is not None:
                b = R.b_path(np.c_[np.zeros(len(t)), t.i, t.H, np.ones(len(t)), t.g, t.w * t.q], X2, lam)
                d = [R.dd24(R.curve(a + b[0], c + b[1])) for a, c in AP]
            rows.append(dict(回し方=nm, 足す量=k, 見込みの安定度=r4(o[0], 2), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 二〇二三から二六年の一年=r4(o[5], 1), 落ち込み_閉じた取引=r4(o[4], 1), 落ち込み_含み損も=r4(np.median([w[0] for w in d]), 1) if t is not None or q is None else "", いちばん悪い24時間=r4(np.median([w[1] for w in d]), 1) if t is not None or q is None else "", 一四四通りで上がった数=up, 月の相関=r4(np.median([np.corrcoef(a, v)[0, 1] for a in DA.A.values()]), 2) if q else ""))
    S.writer("more_mix.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print(round(time.time() - t0), "秒")


def ddyen(t, x, Y):
    """含み損も入れた、いちばん大きい落ち込み（円）。Y：1回ごとの大きさ（円）"""
    o, co = x["o"][t.i.to_numpy()], S.COST["BTC"]
    op, re = np.zeros(len(x["o"])), np.zeros(len(x["o"]) + 1)
    for i, H, s, g, e, y in zip(t.i, t.H, t.side, t.g, o, np.broadcast_to(Y, len(t))):
        R.nb_open(op, x["c"], int(i), int(i + H), int(s), e, y / e, co * e)
        re[i + H] += y * (g - co)
    E = np.r_[0.0, R.curve(op, re)]
    return int(round((np.maximum.accumulate(E) - E).max(), -2))


def use():
    """BTC・上位3個。第8部の形は売りもやる"""
    S.OUT = OUT
    TB, F = ready()
    x, Y = X2["BTC"], 0.01 * M8.M7.LOT["BTC"][1] * M8.M7.FX
    M8.wprep()
    BT = {e: M8.table(e) for e in set(EY)}
    p8 = M8.walk(BT, EY, "BTC", 3)[2]

    def get(n, dl=0, awake=False):
        if n == "第8部の形（売りもやる）":
            t = M8.allt(p8, EY, dl, awake)
            return t.assign(m=t.m - S.M1)
        k = F[("RSI", "BTC", 3)][1] if n == "RSI の買いだけ" else F[MAIN][1]
        if n == "RSI の買いだけ":
            t = years((k, [np.array([], int)] * 8), dl=dl, awake=awake)
            return t.assign(q=2 * t.q, side=1)
        return years(k, dl=dl, awake=awake).assign(side=1)
    xd, rows = decx("BTC"), []
    nw = pd.read_csv(os.path.join(HERE, "..", "research", "reb_exit", "dec_main.csv"), encoding="utf-8-sig")
    for n, m in (("第8部の形（売りもやる）", 3), ("RSI の買いだけ", 3), ("RSI の買いだけ＋線", 6)):
        t = get(n)
        dc = dict(十二月の円=int(nw["円_1つの設定に0_01ロット"][0]), 十二月の含み損も入れた落ち込みの円="")       # 第8部の形の12月は、第8部で数えた値
        if n != "第8部の形（売りもやる）":
            k = [np.array(v[-1], int) for v in F[MAIN][1]]
            u = trades(xd, (k[0], k[1]), EY[-1])
            u = u[(u.i >= xd["i0"]) & ((u.p == "RSI") | (m == 6))].assign(side=1)
            y1 = 0.01 * xd["o"][u.i.to_numpy()] * M8.M7.FX
            dc = dict(十二月の円=int(round(((u.g - u.c) * y1).sum(), -2)), 十二月の含み損も入れた落ち込みの円=ddyen(u, xd, y1))
        v, g = mon(t), 100 * (t.g - t.c)
        far = np.array([(s * ((x["l"] if s > 0 else x["h"])[i:i + max(H, 1)] / x["o"][i] - 1)).min() for i, H, s in zip(t.i, t.H, t.side)])
        y = np.bincount(t.m, (t.g - t.c) * Y, 95)
        st = {k: S.stab(mon(get(n, **a), u)) for k, a, u in (("五分遅れ", dict(dl=5), 1), ("手で回す", dict(dl=5, awake=True), 1), ("手で回す_費用3倍", dict(dl=5, awake=True), 3), ("手で回す_費用5倍", dict(dl=5, awake=True), 5))}
        rows.append(dict(形=n, 設定の数=m, 安定度=r4(S.stab(v), 2), **{k: r4(q, 2) for k, q in st.items()}, 一年の取引=r4(len(t) / 7.92, 0), 一年の別々の合図=r4(len(np.unique(t.i // 60)) / 7.92, 0), 勝率=r4(100 * (g > 0).mean(), 0), 一回の平均パーセント=r4(g.mean(), 2), 一番の負けパーセント=r4(g.min(), 1), 含み損の最大パーセント=r4(100 * far.min(), 1), 持つ分の平均=r4(t.H.mean(), 0),
                         一年の円_2019年から=int(round(y.sum() / 95 * 12, -2)), 一年の円_2023年から=int(round(y[48:].sum() / 47 * 12, -2)), 一番悪い月の円=int(round(y.min(), -2)), 含み損も入れた落ち込みの円=ddyen(t, x, Y), **dc, 同時に持つ最大の円=int(round(m * Y, -3)), **{f"{2019 + q}年の円": int(round(y[12 * q:12 * q + 12].sum(), -2)) for q in range(8)}))
        assert n != "RSI の買いだけ" or np.allclose(v, F["RSI", "BTC", 3][0])
        assert n != "RSI の買いだけ＋線" or np.allclose(v, F[MAIN][0])
    S.writer("use.csv", rows)
    print(pd.DataFrame(rows).T.to_string(header=False))


def stop():
    """事故よけの損切り（値幅の何倍に置くか）。設定の選び方は同じ。12月は2026年の設定のまま"""
    S.OUT = OUT
    TB, F = ready()
    pk, base, xd, rows = F[MAIN][1], list(EY), decx("BTC"), []
    for sl in (0, 5, 8, 12, 16, 20, 30):
        EY[:] = [(e[0], sl or e[1], *e[2:]) for e in base]
        t = years(pk)
        v, g = mon(t), 100 * (t.g - t.c)
        u = trades(xd, (np.array(pk[0][-1], int), np.array(pk[1][-1], int)), EY[-1])
        u = u[u.i >= xd["i0"]]
        d = float(((u.g - u.c) * u.w * u.q).sum())
        rows.append(dict(損切り=f"値幅の{sl}倍" if sl else "置かない", 安定度=r4(S.stab(v), 2), 前半=r4(S.stab(v[24:60]), 2), 後半=r4(S.stab(v[60:]), 2), 一回パーセント=r4(g.mean(), 2), 一番の負けパーセント=r4(g.min(), 1), 損切りになった割合=r4(100 * (np.abs(t.g + sl * t.u) < 0.002).mean(), 1) if sl else 0.0, 損切りまでの距離の真ん中パーセント=r4(100 * sl * t.u.median(), 1),
                         十二月のR=r4(d, 2), 十二月の円=int(round(((u.g - u.c) * 0.01 * xd["o"][u.i.to_numpy()] * M8.M7.FX).sum(), -2)), 十二月も入れた=r4(S.stab(np.r_[v, d]), 2)))
    EY[:] = base
    S.writer("stop.csv", rows)
    print(pd.DataFrame(rows).to_string())


def path():
    """合図は Binance のまま、入りから出るまでの値段だけをコインベースに替える（BTC・上位3個）"""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    S.OUT = OUT
    TB, F = ready()
    x, t00 = X2["BTC"], int(S.START.astype(np.int64))
    pk = F[MAIN][1]
    need = sorted({int(i) + d for dl in (0,) for i in years(pk, dl=dl).i for d in (0,)})
    f = os.path.join(M8.CBD, "path_BTC.npz")
    got = dict(np.load(f, allow_pickle=True)["d"].item()) if os.path.exists(f) else {}
    ses = requests.Session()

    def get(i):
        for k in range(8):
            try:
                q = ses.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", params=dict(granularity=60, start=str(np.datetime64(t00 + i, "m")) + ":00Z", end=str(np.datetime64(t00 + i + 260, "m")) + ":00Z"), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if q.status_code == 200:
                    time.sleep(0.3)
                    return i, sorted((int(v[0]) // 60 - t00, float(v[3]), float(v[2]), float(v[1]), float(v[4])) for v in q.json())
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1 + k)
        return i, []

    job = [i for i in need if i not in got]
    print("取る窓", len(job), "/", len(need), flush=True)
    with ThreadPoolExecutor(4) as ex:
        got.update(ex.map(get, job))
    np.savez(f, d=np.array(got, dtype=object))
    y, bad, df = {q: x[q].copy() for q in "ohlc"}, set(), []
    for i in need:
        v = got[i]
        if len(v) < 200 or v[0][0] != i:
            bad.add(i)
            continue
        df.append(v[0][1] / x["o"][i] - 1)
        w = np.full((261, 4), np.nan)
        for q in v:
            if i <= q[0] <= i + 260:
                w[q[0] - i] = q[1:]
        c = pd.Series(w[:, 3]).ffill().to_numpy()
        for m, q in enumerate("ohlc"):
            y[q][i:i + 261] = np.where(np.isfinite(w[:, 0]), w[:, m], c)
    print("使えない窓", len(bad), "　入る時の値段の差の平均", f"{100 * np.mean(df):+.3f}%", "　ばらつき", f"{100 * np.std(df):.3f}%")
    ok = x["can"].copy()
    ok[sorted(bad)] = False
    rows = []
    for nm, z in (("Binance", dict(x, can=ok)), ("コインベース", dict(x, can=ok, **y))):
        X2["BTC"] = z
        t = years(pk)
        v = mon(t)
        rows.append(dict(値段=nm, 取引=len(t), 一回の平均パーセント=r4(100 * (t.g - t.c).mean(), 3), 安定度=r4(S.stab(v), 2), 前半=r4(S.stab(v[24:60]), 2), 後半=r4(S.stab(v[60:]), 2), 費用2倍=r4(S.stab(mon(t, 2.0)), 2), プラスの年=int(sum(v[12 * q:12 * q + 12].sum() > 0 for q in range(8)))))
    S.writer("path.csv", rows)
    print(pd.DataFrame(rows).to_string())


# ---------------------------------------------------------------- 道具の確かめ
def slow(x, k, s, w, e, dl=0):
    """1回の取引を1分ずつ素朴にたどる。（値動き、持った分）"""
    H, sl, tp, rx = e
    i = k + 1 + dl
    p = x["o"][i]
    up = p * (1 + tp * w) if s > 0 else p * (1 - tp * w)
    dn = p * (1 - sl * w) if s > 0 else p * (1 + sl * w)
    for t in range(i, i + H + 1):
        o = x["o"][t]
        if t > i:
            if sl and ((s > 0 and o <= dn) or (s < 0 and o >= dn)):
                g = s * (o / p - 1) - SLIP * w
                break
            if t == i + H or (tp and ((s > 0 and o >= up) or (s < 0 and o <= up))):
                g = s * (o / p - 1)
                break
            if rx and t % 5 == 0:
                q = S.rsi(x["c"][:t][4::5][-3000:], 14)[-1]
                if (s > 0 and q >= 50) or (s < 0 and q <= 50):
                    g = s * (o / p - 1)
                    break
        if sl and ((s > 0 and x["l"][t] <= dn) or (s < 0 and x["h"][t] >= dn)):
            g, t = -(sl + SLIP) * w, t + 1
            break
        if tp and ((s > 0 and x["h"][t] > up) or (s < 0 and x["l"][t] < up)):
            g, t = tp * w, t + 1
            break
    if s > 0:
        g -= sum(x["nt"][j] - x["nt"][j - 1] for j in range(i + 1, t + 1)) * S.RATE.get(x["a"], S.RATE["ETH"]) / 360
    return g, t - i


def check():
    rng = np.random.default_rng(20261223)
    bad = 0

    def say(ok, t):
        nonlocal bad
        bad += not ok
        print("OK" if ok else "NG", t, flush=True)

    x, y = load("LTC", G11), C.load("BTC")
    # 1. 表：素朴な計算と同じか（8つの出口 × 買いと売り）
    J = rng.choice(len(x["Q"]), 60, replace=False)
    e1 = max(abs(slow(x, int(x["Q"][j]), s, x["u"][x["Q"][j]], e)[0] - x["V"][z, n, j]) for j in J for n, e in enumerate(EX) for z, s in ((0, 1), (1, -1)))
    e2 = sum(slow(x, int(x["Q"][j]), s, x["u"][x["Q"][j]], e)[1] != x["D"][z, n, j] for j in J[:30] for n, e in enumerate(EX) for z, s in ((0, 1), (1, -1)))
    e3 = max(abs(slow(x, int(x["Q"][j]), s, x["u"][x["Q"][j]] * 1.1, e)[0] - x["V"][z, n, j]) for j in J[:20] for n, e in enumerate(EX) for z, s in ((0, 1), (1, -1)))
    say(np.isfinite(e1) and e1 < 1e-6 and e2 == 0, f"表と素朴な計算の差 {e1:.1e}・持った分の違い {e2}")
    say(e3 > 1e-4, f"わざと値幅を1割まちがえると差が出る {e3:.1e}")
    # 2. 第8部の道具（sc8_lab.sim）と同じか（損切りのない2つの出口）
    k = np.sort(x["Q"][rng.choice(len(x["Q"]), 3000, replace=False)])
    d = rng.choice([-1, 1], len(k))
    for n in (4, 5):
        i, r, t, q = M8.go(x, k, d, x["gates"][0], EX[n], 0, 1)
        j = x["pos"][q]
        z = (d[np.searchsorted(k, q)] < 0).astype(int)
        v = x["V"][z, n, j] + (z == 0) * (x["nt"][i + x["D"][z, n, j]] - x["nt"][i]) * S.RATE["ETH"] / 360
        say(len(i) > 2900 and np.abs(v - r).max() < 1e-6, f"第8部の道具と同じ値（{EXN[n]}、{len(i)}回）")
    # 3. 数え方：1つの設定を1回ずつ素朴に数えて合うか
    n_ok = m_ = 0
    pick = [("RSI", 5), ("BREAK", 15), ("PDHL", 1), ("CLOCK", 1), ("SPIKE", 5), ("HILO", 1)]
    for fam, tf in pick:
        L = list(sigs(fam, tf, x, y))
        nm, k, d = L[rng.integers(len(L))]
        T = count(x, k, d)
        for _ in range(12):
            f, b, g, n = rng.integers(2), rng.integers(2), rng.integers(4), rng.integers(len(EX))
            free, A = 0, np.zeros((4, S.NM))
            for a, s in zip(k, d if f == 0 else -d):
                j = x["pos"][a]
                if j < 0 or x["u"][a] < x["gates"][g] or (b and s < 0) or a + 1 < free:
                    continue
                v, w = float(x["V"][int(s < 0), n, j]), x["w"][a + 1]
                A[:, x["mon"][a + 1]] += (v * w, w, 1, v)
                free = a + 1 + int(x["D"][int(s < 0), n, j])
            m_ += 1
            n_ok += np.allclose(A, T[f, b, g, n], atol=1e-6) and A[2].sum() > 0
    say(n_ok >= m_ - 6, f"数え方が素朴な計算と同じ {n_ok}/{m_}（0回の設定は数えない）")
    # 4. 先の値段を見ていないか：ある時点より後の高値を1.02倍・安値を0.98倍・終値をずらしても、その前の合図と荒れの線は変わらない
    c0 = 2600 * DAY + 617
    X2, Y2 = ({q: (v.copy() if isinstance(v, np.ndarray) else v) for q, v in C.load(a).items()} for a in ("LTC", "BTC"))
    for z in (X2, Y2):
        f = np.exp(np.cumsum(rng.normal(0, 0.002, len(z["o"]) - c0)))
        for q, m in (("o", 1), ("h", 1.02), ("l", 0.98), ("c", 1)):
            z[q][c0:] = z[q][c0:] * f * m
        z["v"][c0:] *= rng.uniform(0.3, 3, len(z["v"]) - c0)
        z["b"][c0:] *= rng.uniform(0.3, 1, len(z["v"]) - c0)
    df = diff = late = 0
    for fam, tf in S.TASKS:
        if tf == 1 and fam not in S.B_FAMS + ("CLOCK", "SPIKE", "BREAK", "RSI", "LEAD"):
            continue
        for (nm, k, d), (_, k2, d2) in zip(sigs(fam, tf, x, y), sigs(fam, tf, X2, Y2)):
            a, b = k < c0, k2 < c0
            df += 1
            diff += not (np.array_equal(k[a], k2[b]) and np.array_equal(d[a], d2[b]))
            late += not np.array_equal(k[~a], k2[~b])
    say(diff == 0 and late > df * 0.7, f"先の値段を替えても、前の合図は同じ（{df}個中ちがい {diff}、後ろは {late}個で変わる）")
    pc = S.lag(X2["c"], 5)
    u2 = np.nan_to_num(S.rmean(np.fmax(S.rmax(X2["h"], 5), pc) - np.fmin(S.rmin(X2["l"], 5), pc), 240) / X2["c"])
    say(np.allclose(u2[:c0], x["u"][:c0], rtol=1e-6) and not np.allclose(u2[c0:c0 + 500], x["u"][c0:c0 + 500], rtol=1e-3), "先の値段を替えても、前の荒れ具合は同じ")
    # 5. 線に触れるなかま：合図の1分の中で本当に線へ触れているか（前の日の高値・安値）
    (nm, k, d), *_ = list(sigs("PDHL", 1, x, y))
    day = k // DAY
    H = x["h"].reshape(-1, DAY).max(1)
    Lo = x["l"].reshape(-1, DAY).min(1)
    hit = lambda j: np.where(d > 0, x["h"][k + j] > H[day - 1], x["l"][k + j] < Lo[day - 1])        # noqa: E731
    say(hit(0).all() and not (hit(-1) & (k % DAY > 0)).any() and len(k) > 1000, f"触れた1分が合図になっている（{nm}、{len(k)}回）")
    say(not hit(1).all(), f"わざと1分ずらすと、触れていない分が混ざる（{int((~hit(1)).sum())}回）")
    print("NG", bad, "個" if bad else "個（全部 OK）")


def check2():
    """本番の部品（線・選び直し・取引の一覧・12月と昔のデータ）。BTC・ETH の成績は出さない"""
    rng, bad = np.random.default_rng(20261224), 0

    def say(ok, t):
        nonlocal bad
        bad += not ok
        print("OK" if ok else "NG", t, flush=True)

    prep()
    x = X2["BTC"]
    # 1. 線：1日ずつ素朴に引いて、初めて抜けた分が合うか
    n = hit = 0
    for h in (0, 12, 7):
        L = x["ln"][h]
        for d in rng.integers(20, 3380, 60):
            a = h * 60 + d * DAY
            o = x["o"][a]
            H, Lo, Cl = (np.array([f(x[k][a - j * DAY:a - j * DAY + DAY]) for j in range(15, 0, -1)]) for k, f in (("h", np.max), ("l", np.min), ("c", lambda v: v[-1])))
            atr = np.mean(np.maximum(H[1:], Cl[:-1]) - np.minimum(Lo[1:], Cl[:-1]))
            for j, k in enumerate(KL):
                w = np.flatnonzero(x["l"][a:a + DAY] < o - k * atr)
                got = L[j][(L[j] >= a) & (L[j] < a + DAY)]
                n += 1
                hit += len(w) > 0
                if not (len(w) == len(got) == 0 or (len(got) == 1 and got[0] == a + w[0])):
                    say(False, f"線が合わない {h} {d} {k}")
    say(hit > 150, f"線に触れた分が素朴な計算と同じ（{n}本、触れたのは{hit}本）")
    # 2. 表：第8部の表の「買いだけ」と同じか。選び直し：第8部の選び直しと同じか
    M8.wprep()
    T8 = M8.table(NEW)
    j8 = [j for j, q in enumerate(M8.ENT) if q[3] == "買いだけ"]
    T = tabs([NEW])
    for a in S.COINS:
        say(np.allclose(T["RSI", NEW][a], T8[a][j8], atol=1e-9) and T8[a][j8].sum() != 0, f"RSI の買いだけの表が第8部と同じ（{a}）")
    for sn, K in (("BTC", 3), ("BTC・ETH", 10)):
        a = M8.walk({NEW: T8}, [NEW] * 8, sn, K, 2.0)
        N, m = C.net_of(T8, S.SETS[sn])
        b = follow(N, m, C.net_of(T8, S.SETS[sn], 2.0)[0], K, BS)
        say(np.allclose(a[0], b[0]) and all(np.array_equal(p, q) for p, q in zip(a[2], b[1])) and np.abs(a[0]).sum() > 0, f"選び直しが第8部と同じ（{sn}・上位{K}個・費用2倍）")
    # 3. 取引の一覧と月の表が合うか（どの年も同じ設定で）
    pk = (rng.choice(len(RS) * len(GB), 3, replace=False), rng.choice(2 * len(KL) * len(GB), 3, replace=False))
    t = trades(x, pk, NEW)
    m = np.bincount(x["mon"][t.i], (t.g - t.c) * t.w * t.q, S.NM)
    f = lambda p, k: (T[p, NEW]["BTC"][k, 0] - S.COST["BTC"] * T[p, NEW]["BTC"][k, 1]).mean(0) / 2        # noqa: E731
    say(np.allclose(m, f("RSI", pk[0]) + f("線", pk[1])) and len(t) > 50, f"取引の一覧の合計が月の表と同じ（{len(t)}回）")
    # 4. でたらめ：0日ずらしは元と同じ、ずらすと変わる
    a, b = tabs([NEW], 0)["線", NEW]["BTC"], tabs([NEW], 500)["線", NEW]["BTC"]
    say(np.array_equal(a, T["線", NEW]["BTC"]) and not np.allclose(a, b), "日をずらすと成績が変わり、0日なら同じ")
    # 5. スワップの晩の数え方と、12月用の短いデータ：11月10〜28日の取引が、長いデータと同じか
    say(np.array_equal(nights_from(int(S.START.astype(np.int64)), len(x["nt"])), x["nt"]), "晩の数え方が第1部と同じ")
    for a in S.COINS:
        y, z = decx(a), X2[a]
        o = y["t0"] - int(S.START.astype(np.int64))
        al = (np.arange(len(RS) * len(GB)), np.arange(2 * len(KL) * len(GB)))
        p, q = (v[(v.i >= lo) & (v.i < lo + 18 * DAY)].reset_index(drop=True) for v, lo in ((trades(y, al, NEW), 21 * DAY), (trades(z, al, NEW), o + 21 * DAY)))
        same = len(p) == len(q) and (p.j == q.j).all() and (p.i + o == q.i).all()
        say(same and np.abs(p.g - q.g).max() < 1e-6 and np.abs(p.w / q.w - 1).max() < 1e-6 and len(p) > 50, f"12月用のデータで数えた11月の取引が、長いデータと同じ（{a}、{len(p)}回と{len(q)}回）")
    # 6. 5分遅れ：入る分が5分後ろになっているか
    k = x["rs"][1]
    a, b = play1(x, k, np.ones(len(k), np.int64), 0.003, NEW), play1(x, k, np.ones(len(k), np.int64), 0.003, NEW, 5)
    say((a[0] - a[4] == 1).all() and (b[0] - b[4] == 6).all(), "合図の次の分に入り、5分遅れなら6分後に入る")
    print("NG", bad, "個" if bad else "個（全部 OK）")


if __name__ == "__main__":
    dict(coins=coins, buys=buys, check=check, check2=check2, run=run, fair=fair, more=more, use=use, stop=stop, path=path)[sys.argv[5]]()
