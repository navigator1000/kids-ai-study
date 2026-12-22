#!/usr/bin/env python3
"""荒れた時の逆張り（REB）を、オススメの RB2-BE-1 と一緒に回す形の確かめ（2026-12-22、計画書 research/reb_combo.md）。

使い方（<先> は sc_data.py の1分足の場所、<cache_bw> は15分足の場所）
  python3 -I -W ignore project/tools/rc_lab.py <先> <cache_bw> prep    2つの手法の月ごとの損益・でたらめ・取引の一覧を作る（<先>/rc_*.npz、4つに分けて同時に）
  python3 -I -W ignore project/tools/rc_lab.py <先> <cache_bw> check   A だけ・B だけの数字が今までの検証と合うか、1分ごとの資金が素朴な計算と合うか
  python3 -I -W ignore project/tools/rc_lab.py <先> <cache_bw> run     合格の線と、参考の表（research/reb_combo/*.csv）
  python3 -I -W ignore project/tools/rc_lab.py <先> <cache_bw> extra   後から足した確かめ（判定は変えない）

数字の単位：月の損益は、1R＝資金の1%の時の%（もうけを足さずに数えた値）。A の1回の取引は0.5R、B も同じ0.5R（量の倍率 LAM で変える）。
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import st_lab as T1  # noqa: E402  （A：始まりの時刻の検証の道具。中で sw_lab → two_lab → s1_lab を読む）
import sc2_lab as C  # noqa: E402  （B：荒れた時の逆張り。sys.argv[1] の1分足を使う）
import numba as nb  # noqa: E402

S = C.S
DST, CACHE = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "reb_combo")
A_NPZ, B_NPZ, NZ_NPZ = (os.path.join(DST, f"rc_{q}.npz") for q in ("a", "b", "null"))
COINS = ("BTC", "ETH")
LAM = 0.5                                   # B の1回の量（R）。A の1回と同じ
M0Y, NM = 24, S.NM                          # 2019年1月、2026年11月の次
FORMS = [(sn, K) for sn in S.SETS for K in S.KS]
FNAME = {(sn, K): f"REB-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}" for sn, K in FORMS}
MAIN = ("BTC・ETH", 1)
r4 = S.r4


# ---------------------------------------------------------------- A：オススメの形
def a_setup(null=False):
    T1.VS.CUR.update(T1.VS.VARIANTS["仕様どおり"])
    T1.SW.PRECISE["on"] = True
    if null:                                # でたらめな入りは、前の検証（sw_lab）と同じ数え方
        T1.TL.bars, T1.TL.load, T1.L.base = A_BARS, T1.SW.load_sw, T1.SW.base_sw
    else:
        T1.TL.bars, T1.TL.load, T1.L.base = T1.bars_fast, T1.load_hr, T1.base_hr


A_BARS = T1.TL.bars


def a_task(job):
    """始まりの時刻 h（UTC）1つ分。設定ごとの月の損益と、1月に選び直した時の取引の一覧"""
    kind, h = job
    coins, cost = T1.TL.SETS["BTCとETH"], dict(T1.V.COST)
    ST = T1.P.family("RB", len(coins))
    a_setup(kind == "null")
    if kind == "null":
        return job, T1.TL.Session(CACHE, coins, h, ST, cost, null=True).NZ
    s = T1.TL.Session(CACHE, coins, h, ST, cost)
    L, rows = T1.L, []
    for b, e, top in T1.choose(s.R, 1, T1.anchors(1)):
        for t in top:
            st = ST[t]
            for a, lst in L.setting_parts(s.F, coins, st, cost, s.DR, s.cal).items():
                f = s.F[a]
                for R, hit, wt in lst:
                    q = np.flatnonzero(np.asarray(hit) & (f["mi"] >= b) & (f["mi"] < e))
                    rows.append(np.c_[np.full(len(q), COINS.index(a)), ((f["idx"][q] - pd.Timestamp("1970-01-01")) / pd.Timedelta(minutes=1)).to_numpy() + 60 * h,
                                      np.full(len(q), st[2]), (f["o"] + st[2] * st[0] * f["rng"])[q], np.asarray(f["atr"])[q], R[q] * wt])
    return job, (s.R, s.R2, np.concatenate(rows))


# ---------------------------------------------------------------- B：荒れた時の逆張り
def anchors(m):
    return [M0Y] + [b for b in range(M0Y + m - 1, NM, 12) if b > M0Y]


def pick_m(net, cnt, K, m):
    """S.pick と同じ選び方を、毎年 m 月に行う（2019年1月は必ず選ぶ）"""
    out, bs = [], anchors(m)
    for i, b in enumerate(bs):
        tr = net[:, S.M0:b]
        sc = np.where((cnt[:, S.M0:b].sum(1) / ((b - S.M0) / 12) >= C.MIN10) & (tr.mean(1) > 0), S.st_rows(tr), -np.inf)
        k = np.argsort(-sc, kind="stable")[:K]
        out.append((b, bs[i + 1] if i + 1 < len(bs) else NM, k[np.isfinite(sc[k])]))
    return out


def follow_m(net, pk):
    x = np.zeros(NM - M0Y)
    for b, e, ix in pk:
        if len(ix):
            x[b - M0Y:e - M0Y] = net[ix, b:e].mean(0)
    return x


XG = {}


def b_task(sh):
    """合図の日を sh 日ずらした時の、9つの形の月の損益（R）"""
    T = C.table(XG, 0, sh)
    return np.array([follow_m(net, pick_m(net, cnt, K, 1)) for (sn, K) in FORMS for net, cnt in (C.net_of(T, S.SETS[sn]),)])


def awake(X):
    """日本時間0〜7時に出た合図を除いたもの"""
    Y = {}
    for a, x in X.items():
        y = Y[a] = dict(x)
        y["sig"] = {}
        for k, (i, d) in x["sig"].items():
            g = ((i % S.DAY) // 60 + 9) % 24 >= 7
            y["sig"][k] = (i[g], d[g])
    return Y


def b_trades(x, a, key):
    """1つの設定の取引：入った1分・持つ時間・向き・値動き（スワップを引く、費用の前）・量"""
    tf, lo, g, H, side = key
    k, d = x["sig"][tf, lo]
    if side == "買いだけ":
        k, d = k[d > 0], d[d > 0]
    q = C.nb_trades(k, d, x["u"], g, x["can"], H, 0)
    i = k[q] + 1
    d = d[q].astype(float)
    r = d * (x["o"][i + H] / x["o"][i] - 1) - (d > 0) * (x["nt"][i + H] - x["nt"][i]) * S.RATE[a] / 360
    return i, np.full(len(i), H), d, r, x["w"][i], x["mon"][i]


FIXED = (5, 20, C.WILD, 60, "両方")


def prep():
    t0 = time.time()
    S.MINCNT = C.MIN10
    with get_context("fork").Pool(4) as p:
        got = dict(p.imap_unordered(a_task, [("null", 0), ("null", 12)] + [("real", h) for h in range(24)]))
    np.savez(A_NPZ, **{f"R{h}": got["real", h][0] for h in range(24)}, **{f"R2_{h}": got["real", h][1] for h in range(24)}, **{f"T{h}": got["real", h][2] for h in range(24)})
    print(f"A の24の時刻まで {time.time() - t0:.0f}秒", flush=True)
    XG.update(C.prep())
    d = {}
    for nm, X, dl in [("d0", XG, 0), ("d1", XG, 1), ("d2", XG, 2), ("d5", XG, 5), ("hand", awake(XG), 5)]:
        for a, v in C.table(X, dl).items():
            d[f"{nm}_{a}"] = v
    for a in COINS:                         # 固定した決まり（第2部）
        d[f"fix_{a}"] = C.months(XG[a], a, FIXED)
    T = {a: d[f"d0_{a}"] for a in COINS}
    for (sn, K) in (MAIN, ("BTC・ETH", 3)):
        net, cnt = C.net_of(T, S.SETS[sn])
        rows = []
        for b, e, ix in pick_m(net, cnt, K, 1):
            for j in ix:
                for a in S.SETS[sn]:
                    i, H, s, r, w, mo = b_trades(XG[a], a, C.WG[j])
                    g = (mo >= b) & (mo < e)
                    rows.append(np.c_[np.full(g.sum(), COINS.index(a)), i[g], H[g], s[g], r[g], w[g] / len(ix)])
        d[f"trades{K}"] = np.concatenate(rows)
    np.savez(B_NPZ, **d)
    rng = np.random.default_rng(20261222)   # sc2_lab.wf と同じ種
    with get_context("fork").Pool(4) as p:
        BF = np.array(p.map(b_task, rng.integers(60, 3392 - 60, 200).tolist()))
    rng, AF = np.random.default_rng(20261223), []
    n = got["null", 0].shape[1]
    for _ in range(200):                    # A のでたらめ：設定ごとに4本のずらしから1本をくじで選び、同じ手順で選び直す
        AF.append(sum(T1.WL.walk(got["null", h][rng.integers(0, 4, n), np.arange(n)], 1)[0] for h in (0, 12)) / 2)
    np.savez(NZ_NPZ, A=np.array(AF), B=BF)
    print(f"おわり {time.time() - t0:.0f}秒", flush=True)


class Data:
    def __init__(self):
        a, b, z = np.load(A_NPZ), np.load(B_NPZ), np.load(NZ_NPZ)
        self.A, self.A2 = {}, {}            # (組, 月) → 月の損益（1R＝1%の時の%）
        for h in range(12):
            for m in range(1, 13):
                x, x2 = 0, 0
                for g in (h, h + 12):
                    pk = T1.choose(a[f"R{g}"], 1, T1.anchors(m))
                    x, x2 = x + T1.series(a[f"R{g}"], pk), x2 + T1.series(a[f"R2_{g}"], pk)
                self.A[h, m], self.A2[h, m] = x, x2      # 元の値は1R＝0.5%で、2回の平均。平均の分と2倍で打ち消し合う
        self.T = {nm: {c: b[f"{nm}_{c}"] for c in COINS} for nm in ("d0", "d1", "d2", "d5", "hand")}
        self.fix = {c: b[f"fix_{c}"] for c in COINS}
        self.btr = {1: b["trades1"], 3: b["trades3"]}
        self.atr = {g: a[f"T{g}"] for g in range(24)}
        self.AF, self.BF = 2 * z["A"], z["B"]
        self.pk = {}

    def b(self, form=MAIN, m=1, nm="d0", mult=1.0):
        """B の月の損益（1回＝1R の時の R）。選び直しは、手で回す形だけその条件で、ほかは費用1倍・遅れなしの成績で"""
        sn, K = form
        base = nm if nm == "hand" else "d0"
        key = (form, m, base)
        if key not in self.pk:
            net, cnt = C.net_of(self.T[base], S.SETS[sn])
            self.pk[key] = pick_m(net, cnt, K, m)
        return follow_m(C.net_of(self.T[nm], S.SETS[sn], mult)[0], self.pk[key])

    def bfix(self, mult=1.0):
        return sum(self.fix[c][0] - mult * S.COST[c] * self.fix[c][1] for c in COINS)[M0Y:]


stab = S.stab


def three(x):
    return stab(x), stab(x[24:60]), stab(x[60:])


def maxdd(x):
    c = np.r_[0.0, np.cumsum(x)]
    return float((np.maximum.accumulate(c) - c).max())


def outlook(D, fb):
    """144通りの真ん中：安定度・2021〜23・2024〜26・1年・落ち込み・2023〜26年の1年。fb(m) は B の月の損益（足す量をかけた後）"""
    v = []
    for (h, m), x in D.A.items():
        y = x + fb[m]
        v.append((*three(y), 12 * y.mean(), maxdd(y), 12 * y[48:].mean()))
    return np.median(np.array(v), axis=0)


# ---------------------------------------------------------------- 1分ごとの資金（含み損も入れる）
@nb.njit(cache=True)
def nb_first(hi, lo, i0, i1, e, s):
    for t in range(i0, min(i1, len(hi))):
        if (s > 0 and hi[t] >= e) or (s < 0 and lo[t] <= e):
            return t
    return -1


@nb.njit(cache=True)
def nb_open(op, c, i0, i1, s, e, q, fee):
    for t in range(i0, min(i1, len(op))):
        op[t] += q * (s * (c[t] - e) - fee)


def a_path(D, X, h):
    """A の12時間はなれた2回の、1分ごとの含み損益と、決済した分（1R＝1%の時の%）"""
    n = len(X["BTC"]["c"])
    op, re, miss = np.zeros(n), np.zeros(n + 1), 0
    for g in (h, h + 12):
        for k, t, s, e, atr, R in D.atr[g]:
            a = COINS[int(k)]
            i0 = int(t) - C.T0
            i = nb_first(X[a]["h"], X[a]["l"], i0, i0 + S.DAY, e, s)
            if i < 0:                       # 15分足とのわずかな違いで1分足が届かない時は、始まりから持っていたとみなす
                i, miss = i0, miss + 1
            nb_open(op, X[a]["c"], i, i0 + S.DAY, s, e, 0.5 / atr, S.COST[a] * e)
            re[min(i0 + S.DAY, n)] += 0.5 * R
    return op, re[:n + 1], miss


def b_path(tr, X, lam):
    n = len(X["BTC"]["c"])
    op, re = np.zeros(n), np.zeros(n + 1)
    for k, i, H, s, r, w in tr:
        a, i = COINS[int(k)], int(i)
        e = X[a]["o"][i]
        nb_open(op, X[a]["c"], i, i + int(H), s, e, lam * w / e, S.COST[a] * e)
        re[i + int(H)] += lam * w * (r - S.COST[a])
    return op, re


def curve(op, re):
    return np.cumsum(re)[:len(op)] + op


def dd24(E):
    E = E[C.I19:]
    d = E[S.DAY:] - E[:-S.DAY]
    return float((np.maximum.accumulate(E) - E).max()), float(d.min()), int(d.argmin()) + C.I19


# ---------------------------------------------------------------- 複利（注文を出す時の資金で量を決める）
@nb.njit(cache=True)
def nb_equity(j, u, r):
    E = np.empty(len(u) + 1)
    E[0] = 1.0
    for k in range(len(u)):
        E[k + 1] = E[k] + E[j[k] + 1] * r * u[k]
    return E


def events(D, h, lam):
    """(入った時刻, 閉じた時刻, 損益R)。A は回ごとにまとめる"""
    ev = []
    for g in (h, h + 12):
        t = D.atr[g]
        u, q = np.unique(t[:, 1], return_inverse=True)
        ev.append(np.c_[u - C.T0, u - C.T0 + S.DAY, np.bincount(q, weights=0.5 * t[:, 5])])
    if lam:
        b = D.btr[1]
        fee = np.array([S.COST[c] for c in COINS])[b[:, 0].astype(int)]
        ev.append(np.c_[b[:, 1], b[:, 1] + b[:, 2], lam * b[:, 5] * (b[:, 4] - fee)])
    ev = np.concatenate(ev)
    return ev[np.lexsort((ev[:, 0], ev[:, 1]))]


def compound(ev, r):
    j = np.searchsorted(ev[:, 1], ev[:, 0], side="right") - 1
    E = nb_equity(j, ev[:, 2], r)
    yrs = ((pd.Timestamp("2026-12-01") - pd.Timestamp("2019-01-01")).days) / 365.25
    return 100 * (E[-1] ** (1 / yrs) - 1), 100 * float((1 - E / np.maximum.accumulate(E)).max())


G_ = {}


def risk_task(h):
    """1R の目安（risk_size.md と同じ決まり。3年の道10,000本）"""
    import rs_lab as RS
    D, n, d0, K = G_["D"], 3392, C.I19 // S.DAY, []
    bt, fee = D.btr[1], np.array([S.COST[q] for q in COINS])
    ua = sum(np.bincount(((D.atr[g][:, 1] - 60 * g - C.T0) // S.DAY).astype(int), weights=0.5 * D.atr[g][:, 5], minlength=n)[:n] for g in (h, h + 12))
    ub = np.bincount((bt[:, 1] // S.DAY).astype(int), weights=bt[:, 5] * (bt[:, 4] - fee[bt[:, 0].astype(int)]), minlength=n)[:n]
    idx = RS.boot_index(n - d0)
    for lam in (0.0, 0.5, 1.0):
        for r in (0.005, 0.01, 0.02):
            g, d = compound(events(D, h, lam), r)
            z = RS.boot((ua + lam * ub)[d0:], idx, r)["3年で落ち込み30%超の割合"]
            K.append({"時刻": f"{T1.jst(h)}時と{T1.jst(h + 12)}時", "Bの量": lam, "一R": f"{100 * r:g}%", "一年の増え方_複利": r4(g, 2), "いちばん大きい落ち込み": r4(d, 2), "三年で30パーセント超": r4(z, 2),
                      "目安": "○" if d <= 15 and z < 1 else ("△" if d <= 25 and z < 5 else "×")})
    return K


def check():
    D = Data()
    ok = lambda c, t: (print(("OK  " if c else "NG  ") + t, flush=True), c)[1]  # noqa: E731
    W = pd.read_csv(os.path.join(RES, "start_time", "months.csv"))
    good, bad = [], []
    for h in range(12):
        nm = f"RB2-BE-1｜{T1.jst(h)}時と{T1.jst(h + 12)}時"
        v = W[nm].to_numpy()
        assert np.isfinite(v).all() and len(v) == 95
        good.append(np.abs(D.A[h, 1] / 2 - v).max())
        bad.append(np.abs(D.A[(h + 1) % 12, 1] / 2 - v).max())
    ok(max(good) < 1e-3 and min(bad) > 0.1, f"A の月の損益が時刻12組とも前の検証と同じ（差は最大{max(good):.1e}、わざと隣の時刻と比べると{min(bad):.2f}以上）")
    G = pd.read_csv(os.path.join(RES, "start_time", "grid.csv"))
    f0 = {m: np.zeros(95) for m in range(1, 13)}
    o = outlook(D, f0)
    ok(abs(o[0] - G["安定度_2019年から"].median()) < 2e-3 and abs(o[3] / 2 - G["年"].median()) < 2e-3 and abs(o[4] / 2 - G["いちばん大きい落ち込み"].median()) < 2e-3,
       f"A だけの144通りの真ん中：安定度{o[0]:.4f}・1年{o[3] / 2:.3f}%・落ち込み{o[4] / 2:.3f}%（前の検証 {G['安定度_2019年から'].median():.4f}・{G['年'].median():.3f}・{G['いちばん大きい落ち込み'].median():.3f}）")
    x2 = [stab(v) for v in D.A2.values()]
    ok(abs(np.median(x2) - G["コスト2倍"].median()) < 2e-3, f"A の費用2倍の真ん中 {np.median(x2):.4f}（前 {G['コスト2倍'].median():.4f}）")
    M = pd.read_csv(os.path.join(RES, "scalping2", "wf_months.csv")).set_index("形")
    w = pd.read_csv(os.path.join(RES, "scalping2", "wf.csv")).set_index("形")
    e1 = max(np.abs(D.b(f) - M.loc[FNAME[f]].to_numpy(float)).max() for f in FORMS)
    e2 = max(abs(stab(D.b(f, 1, "d0", 2)) - w.loc[FNAME[f], "費用2倍"]) + abs(stab(D.b(f, 1, "d0", 3)) - w.loc[FNAME[f], "費用3倍"]) + abs(stab(D.b(f, 1, "d5")) - w.loc[FNAME[f], "五分遅れ"]) for f in FORMS)
    ok(e1 < 1e-3 and e2 < 3e-3, f"B の9つの形が前の検証と同じ（月の損益の差は最大{e1:.1e}、費用2倍・3倍・5分遅れの安定度の差は合わせて最大{e2:.1e}）")
    # 選び直しの月を変えた時：区切りが A と同じか、月ごとに1つずつ素朴に選んでも同じか（4月・7月・12月）
    net, cnt = C.net_of(D.T["d0"], S.SETS["BTC・ETH"])
    e0, e9 = 0.0, 9.0
    for m in (4, 7, 12):
        v = np.zeros(95)
        for t in range(24, 119):
            b0 = max([24] + [q for q in range(24, t + 1) if q % 12 == m - 1])
            best, top = None, 0.0
            for j in range(len(net)):
                h = net[j, S.M0:b0]
                if cnt[j, S.M0:b0].sum() * 12 / (b0 - S.M0) >= C.MIN10 and h.mean() > 0 and h.mean() / h.std(ddof=1) > top:
                    best, top = j, h.mean() / h.std(ddof=1)
            v[t - 24] = net[best, t] if best is not None else 0.0
        e0, e9 = max(e0, np.abs(v - D.b(MAIN, m)).max()), min(e9, np.abs(v - D.b(MAIN, m % 12 + 1)).max())
    ok(all(list(T1.anchors(m)) == anchors(m) for m in range(1, 13)) and e0 < 1e-9 and e9 > 1e-3, f"B の選び直しを4月・7月・12月にした時も、素朴に選んだ結果と同じ（差は最大{e0:.1e}、わざと次の月の選び直しと比べると{e9:.2f}以上）。区切りの月は A と同じ")
    F = pd.read_csv(os.path.join(RES, "scalping2", "wf_fakes.csv"))
    e3 = max(np.abs(np.array([stab(v) for v in D.BF[:, j]]) - F[FNAME[f]].to_numpy()).max() for j, f in enumerate(FORMS))
    ok(e3 < 1e-3, f"B のでたらめ200回が前の検証と同じ（差は最大{e3:.1e}）")
    old = pd.read_csv(os.path.join(RES, "scalping2", "combo.csv")).set_index("形")
    x, y = D.A[0, 1], D.b()
    half = stab(x / x.std(ddof=1) + y / y.std(ddof=1))
    ok(abs(half - old.loc["REB-BE-1", "半分ずつ"]) < 2e-3, f"前回の参考「半分ずつ」も同じ {half:.4f}（前 {old.loc['REB-BE-1', '半分ずつ']}）")
    # 取引の一覧から月の損益を作り直す
    X = {a: C.load(a) for a in COINS}
    mon = lambda i: ((S.START + i.astype(np.int64)).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12) - M0Y  # noqa: E731
    e4 = 0.0
    for h in range(12):
        z = sum(np.bincount(mon(D.atr[g][:, 1] - C.T0 - 60 * g), weights=0.5 * D.atr[g][:, 5], minlength=95)[:95] for g in (h, h + 12))
        e4 = max(e4, float(np.abs(z - D.A[h, 1]).max()))
    b = D.btr[1]
    z = np.bincount(mon(b[:, 1]), weights=b[:, 5] * (b[:, 4] - np.array([S.COST[c] for c in COINS])[b[:, 0].astype(int)]), minlength=95)[:95]
    e5 = float(np.abs(z - D.b()).max())
    ok(e4 < 1e-6 and e5 < 1e-6, f"取引の一覧を足し直した月の損益も同じ（A の差{e4:.1e}、B の差{e5:.1e}。A {sum(len(D.atr[g]) for g in (0, 12))}回・B {len(b)}回）")
    # 1分ごとの資金：終わりの値＝取引の合計、くじで選んだ時刻で素朴な計算と同じ
    op, re, miss = a_path(D, X, 0)
    bo, br = b_path(b, X, LAM)
    tot = sum(0.5 * D.atr[g][:, 5].sum() for g in (0, 12))
    rng, worst, seen = np.random.default_rng(5), 0.0, 0
    E = curve(op + bo, re + br)
    bi = b[:, 1].astype(int)
    for t in np.r_[rng.integers(C.I19, len(op) - 2 * S.DAY, 150), bi[rng.integers(0, len(bi), 60)] + 20].tolist():
        v = 0.0
        for g in (0, 12):
            for k, t0, s, e, atr, R in D.atr[g]:
                i0 = int(t0) - C.T0
                if i0 + S.DAY <= t:
                    v += 0.5 * R
                elif i0 <= t:
                    a = COINS[int(k)]
                    q = X[a]["h"][i0:i0 + S.DAY] >= e if s > 0 else X[a]["l"][i0:i0 + S.DAY] <= e
                    j = i0 + (int(np.flatnonzero(q)[0]) if q.any() else 0)
                    if j <= t:
                        v += 0.5 * (s * (X[a]["c"][t] - e) - S.COST[a] * e) / atr
                        seen += 1
        for k, i, H, s, r, wt in b:
            a = COINS[int(k)]
            if i + H <= t:
                v += LAM * wt * (r - S.COST[a])
            elif i <= t:
                v += LAM * wt * (s * (X[a]["c"][t] / X[a]["o"][int(i)] - 1) - S.COST[a])
                seen += 1
        worst = max(worst, abs(v - E[t]))
    ok(abs(re.sum() - tot) < 1e-6 and worst < 1e-6 and seen > 60, f"1分ごとの資金：210の時刻で素朴な計算との差は最大{worst:.1e}（そのうち持っている取引{seen}件）。1分足で線に届かなかった取引は{miss}件")
    K = pd.read_csv(os.path.join(RES, "start_time", "risk12.csv"))
    K = K[K.形 == "RB2-BE-1"]
    e6 = 0.0
    for h in range(12):
        ev = events(D, h, 0)
        for r in (0.005, 0.01, 0.02):
            q = K[(K.時刻 == f"{T1.jst(h)}時と{T1.jst(h + 12)}時") & (K.一R == f"{100 * r:g}%")].iloc[0]
            g, d = compound(ev, r)
            e6 = max(e6, abs(g - q.一年の増え方_複利), abs(d - q.いちばん大きい落ち込み))
    ok(e6 < 2e-3, f"A だけの複利の表（時刻12組×1R 3通り）が前の検証と同じ（差は最大{e6:.1e}ポイント）")


def run():
    t0 = time.time()
    S.OUT = OUT
    D = Data()
    X = {a: C.load(a) for a in COINS}
    zero = {m: np.zeros(95) for m in range(1, 13)}
    B = lambda form=MAIN, nm="d0", mult=1.0, lam=LAM: {m: lam * D.b(form, m, nm, mult) for m in range(1, 13)}  # noqa: E731
    OA = outlook(D, zero)
    OB = outlook(D, B())
    x, y = D.A[0, 1], LAM * D.b()
    c = x + y
    now = three(c)
    c2 = stab(D.A2[0, 1] + LAM * D.b(mult=2))
    j = FORMS.index(MAIN)
    f_both = np.array([stab(D.AF[i] + LAM * D.BF[i, j]) for i in range(200)])
    f_b = np.array([stab(x + LAM * D.BF[i, j]) for i in range(200)])
    q95 = lambda v: float(np.quantile(v, 0.95))  # noqa: E731
    O3, O5 = outlook(D, B(mult=3)), outlook(D, B(nm="d5"))
    bo, br = b_path(D.btr[1], X, LAM)
    W = []
    for h in range(12):
        op, re, _ = a_path(D, X, h)
        a_, b_ = dd24(curve(op, re)), dd24(curve(op + bo, re + br))
        W.append((*a_[:2], *b_[:2]))
        if h == 0:
            EA, EC = curve(op, re), curve(op + bo, re + br)
    W = np.array(W)
    w = np.median(W, axis=0)
    L = []
    add = lambda n, t, v, line, good: L.append(dict(番号=n, 線=t, 数字=v, 合格の線=line, 判定="○" if good else "×"))  # noqa: E731
    star = now[0] >= 1 and now[1] >= 0.5 and now[2] >= 0.5 and c2 >= 0.5 and now[0] > q95(f_both)
    add(1, "★の線（9時と21時）", f"2019年から{now[0]:.2f}・2021〜23年{now[1]:.2f}・2024〜26年{now[2]:.2f}・費用2倍{c2:.2f}・でたらめの95%点{q95(f_both):.2f}", "1.0・0.5・0.5・0.5・95%点より上", star)
    add(2, "見込みの上乗せ", f"{OA[0]:.3f} → {OB[0]:.3f}（{OB[0] - OA[0]:+.3f}）", "+0.10以上", OB[0] - OA[0] >= 0.10)
    add(3, "B が本物か", f"{now[0]:.3f}、でたらめの95%点{q95(f_b):.3f}、本物以上は200回のうち{int((f_b >= now[0]).sum())}回", "95%点より上", now[0] > q95(f_b))
    add(4, "どちらの期間でも（見込み）", f"2021〜23年 {OA[1]:.3f} → {OB[1]:.3f}、2024〜26年 {OA[2]:.3f} → {OB[2]:.3f}", "どちらも A だけ以上", OB[1] >= OA[1] and OB[2] >= OA[2])
    add(5, "B の費用3倍（見込み）", f"{OA[0]:.3f} → {O3[0]:.3f}", "A だけ以上", O3[0] >= OA[0])
    add(6, "B が5分遅れ（見込み）", f"{OA[0]:.3f} → {O5[0]:.3f}", "A だけ以上", O5[0] >= OA[0])
    add(7, "落ち込み（含み損も入れる、時刻12組の真ん中）", f"いちばん大きい落ち込み {w[0]:.2f}% → {w[2]:.2f}%（{w[2] / w[0]:.2f}倍）、いちばん悪い24時間 {w[1]:.2f}% → {w[3]:.2f}%（{w[3] / w[1]:.2f}倍）", "どちらも1.25倍以内", w[2] <= 1.25 * w[0] and w[3] >= 1.25 * w[1])
    S.writer("lines.csv", L)
    for q in L:
        print(q["番号"], q["判定"], q["線"], "｜", q["数字"], "｜線：", q["合格の線"])
    print("全部で", "合格（仮）" if all(q["判定"] == "○" for q in L) else "不合格", flush=True)

    # 参考：形・量・費用・遅れ
    cor = lambda f: float(np.corrcoef(x, D.b(f))[0, 1])  # noqa: E731
    row = lambda nm, o, **k: dict(足すもの=nm, **k, 見込み=r4(o[0], 3), 上乗せ=r4(o[0] - OA[0], 3), 見込み_2021から23=r4(o[1], 3), 見込み_2024から26=r4(o[2], 3), 一年パーセント=r4(o[3], 2), 落ち込みパーセント=r4(o[4], 2), 一年_2023から26=r4(o[5], 2), 一年の円_97万5千円=int(round(o[3] * 9750)))  # noqa: E731
    R = [row("なし（A だけ）", OA)]
    for f in FORMS:
        for lam in (0.25, 0.5, 1.0, 2.0):
            R.append(row(FNAME[f], outlook(D, B(f, lam=lam)), 量=lam, 相関=r4(cor(f), 3)))
    for lam in (0.25, 0.5, 1.0, 2.0):
        R.append(row("固定した決まり", outlook(D, {m: lam * D.bfix() for m in range(1, 13)}), 量=lam, 相関=r4(np.corrcoef(x, D.bfix())[0, 1], 3)))
    keys = list(dict.fromkeys(k for q in R[::-1] for k in q))
    S.writer("forms.csv", [{k: q.get(k, "") for k in keys} for q in R])
    H = []
    for t, k in [("費用1倍・遅れなし", {}), ("費用2倍", dict(mult=2)), ("費用3倍", dict(mult=3)), ("費用5倍", dict(mult=5)), ("1分遅れ", dict(nm="d1")), ("2分遅れ", dict(nm="d2")), ("5分遅れ", dict(nm="d5")),
                 ("5分遅れ・費用3倍", dict(nm="d5", mult=3)), ("手で回す（0〜7時は見送り・5分遅れ）", dict(nm="hand")), ("手で回す・費用2倍", dict(nm="hand", mult=2)), ("手で回す・費用3倍", dict(nm="hand", mult=3))]:
        H.append(row(t, outlook(D, B(**k)), B_1年パーセント=r4(np.median([12 * v.mean() for v in B(**k).values()]), 2), B_2023から26=r4(np.median([12 * v[48:].mean() for v in B(**k).values()]), 2), B_2024から26の安定度=r4(np.median([stab(v[60:]) for v in B(**k).values()]), 2)))
    S.writer("stress.csv", H)
    pd.set_option("display.width", 330, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    print(pd.DataFrame(H).to_string(index=False))
    P = pd.DataFrame(R)
    print(P[(P.量 == 0.5) | P.量.isna()].to_string(index=False))
    print(P[(P.足すもの == "REB-BE-1") | (P.足すもの == "固定した決まり")].to_string(index=False), flush=True)

    # 参考：複利の目安（○△×）、A の量を増やした時との比べ
    G_["D"] = D
    with get_context("fork").Pool(4) as p:
        K = [q for v in p.map(risk_task, range(12), chunksize=1) for q in v]
    fee, bt = np.array([S.COST[q] for q in COINS]), D.btr[1]
    S.writer("risk.csv", K)
    G = pd.DataFrame(K).groupby(["一R", "Bの量"])
    print(G[["一年の増え方_複利", "いちばん大きい落ち込み", "三年で30パーセント超"]].median().round(2).join(G.目安.value_counts().unstack(fill_value=0)).to_string())
    f = OB[3] / OA[3]
    ntr = len(bt) / (95 / 12)
    print(f"A の量を{f:.3f}倍にすると1年の見込みは同じ{OB[3]:.2f}%。落ち込みの見込みは A を増やすと{OA[4] * f:.2f}%、B を足すと{OB[4]:.2f}%。B の上乗せは1年{(OB[3] - OA[3]) * 9750:.0f}円、合図は年{ntr:.0f}回で1回あたり{(OB[3] - OA[3]) * 9750 / ntr:.0f}円")

    # 参考：A と B が重なった時、いちばん悪い24時間
    a0 = np.concatenate([np.c_[D.atr[g], np.full(len(D.atr[g]), g)] for g in (0, 12)])
    ent = a0[:, 1] - C.T0
    V = []
    for k, i, Hh, s, r, wt in bt:
        same = (a0[:, 0] == k) & (ent <= i) & (ent + S.DAY > i)
        # 線に届いた後か
        held = [q for q in a0[same] if 0 <= nb_first(X[COINS[int(k)]]["h"], X[COINS[int(k)]]["l"], int(q[1]) - C.T0, int(i) + 1, q[3], q[2])]
        V.append(("同じ向きを持っている" if any(q[2] == s for q in held) else "逆向きを持っている" if held else "何も持っていない", LAM * wt * (r - fee[int(k)])))
    V = pd.DataFrame(V, columns=["A の状態", "損益"])
    O = V.groupby("A の状態").損益.agg(["size", "mean", "sum", "min"]).reset_index()
    O.columns = ["Aの状態", "Bの回数", "1回の平均_資金パーセント", "合計_資金パーセント", "いちばん悪い1回"]
    S.writer("overlap.csv", O.round(4).to_dict("records"))
    print(O.round(3).to_string(index=False))
    d = EC[S.DAY:] - EC[:-S.DAY]
    d = d[C.I19:]
    U = []
    for _ in range(8):
        t = int(d.argmin())
        i = t + C.I19
        U.append(dict(始まり_日本時間=str((S.START + i + 540).astype("datetime64[h]")), 一緒に回した時=r4(d[t], 2), うちA=r4(EA[i + S.DAY] - EA[i], 2), うちB=r4(d[t] - (EA[i + S.DAY] - EA[i]), 2)))
        d[max(0, t - 2 * S.DAY):t + 2 * S.DAY] = 0
    S.writer("worst.csv", U)
    print(pd.DataFrame(U).to_string(index=False))
    S.writer("months.csv", [{"月": f"{2019 + i // 12}-{i % 12 + 1:02d}", "Aだけ": r4(x[i]), "Bだけ": r4(y[i]), "一緒": r4(c[i])} for i in range(95)])
    S.writer("fakes.csv", [dict(回=i + 1, 両方でたらめ=r4(f_both[i]), Bだけでたらめ=r4(f_b[i])) for i in range(200)])
    yr = lambda v: [r4(v[12 * i:12 * i + 12].sum(), 2) for i in range(8)]  # noqa: E731
    S.writer("years.csv", [{"年": 2019 + i, "Aだけ": p, "Bだけ": q, "一緒": s} for i, (p, q, s) in enumerate(zip(yr(x), yr(y), yr(c)))])
    print(f"おわり {time.time() - t0:.0f}秒")


def extra():
    """後から足した確かめ（判定は変えない）：年と日への偏り、費用の限界、注文できる量、直近の年、含み損まで入れた落ち込み"""
    S.OUT = OUT
    D = Data()
    X = {a: C.load(a) for a in COINS}
    x, y = D.A[0, 1], LAM * D.b()
    zero = {m: np.zeros(95) for m in range(1, 13)}
    B = lambda nm="d0", mult=1.0: {m: LAM * D.b(MAIN, m, nm, mult) for m in range(1, 13)}  # noqa: E731
    b = D.btr[1]
    k, i, w = b[:, 0].astype(int), b[:, 1].astype(int), b[:, 5]
    pl = LAM * w * (b[:, 4] - np.array([S.COST[c] for c in COINS])[k])
    jst = (S.START + i + 540)
    yr, day = jst.astype("datetime64[Y]").astype(int) + 1970, jst.astype("datetime64[D]")
    hr = ((i % S.DAY) // 60 + 9) % 24
    out = []
    say = lambda t, v: (out.append(dict(項目=t, 数字=v)), print(t, "｜", v, flush=True))  # noqa: E731
    # 年ごと
    G = pd.DataFrame(dict(年=yr, 日=day, 損益=pl)).groupby("年").agg(回数=("損益", "size"), 日数=("日", "nunique"), 合計=("損益", "sum"))
    S.writer("b_years.csv", [{"年": int(a), "Bの回数": int(q.回数), "合図の日": int(q.日数), "合計_資金パーセント": r4(q.合計, 2), "円_97万5千円": int(round(q.合計 * 9750))} for a, q in G.iterrows()])
    print(G.round(2).to_string())
    dd = pd.Series(pl).groupby(day).sum().sort_values(ascending=False)
    say("B の利益のうち、いちばん良かった5日の分", f"{dd[:5].sum():.2f}%（合計{pl.sum():.2f}%の{100 * dd[:5].sum() / pl.sum():.0f}%、合図の日は{len(dd)}日）")
    late = yr >= 2023
    say("B の2023年1月〜2026年11月の合計（1月の選び直し）", f"{pl[late].sum():.2f}%＝97.5万円で{pl[late].sum() * 9750:.0f}円、{late.sum()}回、{len(np.unique(day[late]))}日")
    say("日本時間0〜7時の合図の割合", f"{100 * (hr < 7).mean():.0f}%（{int((hr < 7).sum())}回）")
    # 144通りのうち、足して安定度が上がった数
    up = lambda f, a, e: sum(stab((v + f[m])[a:e]) > stab(v[a:e]) for (h, m), v in D.A.items())  # noqa: E731
    say("144通りのうち、足して安定度が上がった数", "・".join(f"{t}{up(B(), a, e)}" for t, a, e in [("2019年から", 0, 95), ("2021〜23年", 24, 60), ("2024〜26年", 60, 95), ("2023〜26年", 48, 95)]))
    say("手で回す形で上がった数", "・".join(f"{t}{up(B('hand'), a, e)}" for t, a, e in [("2019年から", 0, 95), ("2021〜23年", 24, 60), ("2024〜26年", 60, 95), ("2023〜26年", 48, 95)]))
    # 直近の年は、でたらめと差があるか
    j = FORMS.index(MAIN)
    for t, a, e in [("2019〜22年", 0, 48), ("2023〜26年", 48, 95)]:
        f = LAM * D.BF[:, j, a:e].sum(1)
        say(f"B の合計、{t}", f"本物{y[a:e].sum():+.2f}%、でたらめの真ん中{np.median(f):+.2f}%・95%点{np.quantile(f, .95):+.2f}%、本物以上は200回のうち{int((f >= y[a:e].sum()).sum())}回")
    # 上乗せが消える費用の倍率
    base = outlook(D, zero)
    ms = np.arange(1, 8.01, 0.25)
    o = np.array([outlook(D, B(mult=m)) for m in ms])
    zero_at = lambda v: next((f"{ms[q]:g}倍" for q in range(len(ms)) if v[q] < 0), "8倍でも消えない")  # noqa: E731
    yb = np.array([np.median([12 * v[48:].mean() for v in B(mult=m).values()]) for m in ms])
    say("B の費用を広げて、見込みの上乗せがなくなる所", f"安定度は{zero_at(o[:, 0] - base[0])}、2023〜26年の B の利益は{zero_at(yb)}（今の費用は BTC {100 * S.COST['BTC']:.3f}%・ETH {100 * S.COST['ETH']:.3f}%）")
    # 97.5万円で注文できる量（1R＝1%、今の値段）
    fx = float(pd.read_csv(os.path.join(CACHE, "USDJPY.csv")).iloc[-1, -1])
    for q, a in enumerate(COINS):
        px = float(X[a]["c"][-1])
        lot = LAM * w[k == q] / 100 * 975000 / (px * fx)      # w は 1R÷値幅%。その時の値幅の大きさ（%）で、今の値段なら何枚か
        lots = np.quantile(lot, [.1, .5, .9])
        say(f"{a} の B の量（97.5万円・1R＝1%・今の値段）", f"真ん中{lots[1]:.4f}枚（下から1割{lots[0]:.4f}・上から1割{lots[2]:.4f}）。0.01枚に届かない回{100 * (lot < 0.01).mean():.0f}%、0.005枚に届かない回{100 * (lot < 0.005).mean():.0f}%（ドル円{fx:.1f}、値段{px:.0f}ドル）")
        T = np.concatenate([D.atr[g][D.atr[g][:, 0] == q] for g in (0, 12)])
        la = LAM / 100 * 975000 / (T[:, 4] / T[:, 3] * px * fx)
        say(f"{a} の A の量（同じ条件）", f"真ん中{np.median(la):.4f}枚。0.01枚に届かない回{100 * (la < 0.01).mean():.0f}%")
    # A だけの、含み損まで入れた落ち込み（1R＝1%、もうけを足さない数え方）
    bo, br = b_path(b, X, LAM)
    W = []
    for h in range(12):
        op, re, _ = a_path(D, X, h)
        p, q = dd24(curve(op, re)), dd24(curve(op + bo, re + br))
        W.append({"時刻": f"{T1.jst(h)}時と{T1.jst(h + 12)}時", "Aだけ_落ち込み": r4(p[0], 2), "Aだけ_最悪の24時間": r4(p[1], 2), "一緒_落ち込み": r4(q[0], 2), "一緒_最悪の24時間": r4(q[1], 2), "Aだけ_月ごとの落ち込み": r4(maxdd(D.A[h, 1]), 2)})
    S.writer("intraday.csv", W)
    print(pd.DataFrame(W).to_string(index=False))
    H = {t: three(x + LAM * D.b(MAIN, 1, nm)) for t, nm in [("合図の1分後", "d0"), ("手で回す形", "hand")]}
    say("9時と21時・1月の選び直しで、2019年から／2021〜23年／2024〜26年", "、".join(f"{t} {v[0]:.2f}／{v[1]:.2f}／{v[2]:.2f}" for t, v in {"A だけ": three(x), **H}.items()))
    S.writer("extra.csv", out)


if __name__ == "__main__":
    {"prep": prep, "check": check, "run": run, "extra": extra}[sys.argv[3]]()
