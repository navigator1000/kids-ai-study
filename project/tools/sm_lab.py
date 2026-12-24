#!/usr/bin/env python3
"""SMC（FVG・オーダーブロック・流動性の狩り）を13の市場で数える（第58部、2026-12-24）。計画書 research/smc.md。

使い方：python3 -I -W ignore project/tools/sm_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|run
"""
import itertools
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[11]
sys.argv = sys.argv[:11] + ["x"]
import ll_lab as LL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "smc")
r4, stab, TG = LL.r4, LL.stab, LL.TG
NM, WAIT, HOLD = 119, 24, 48                                             # 2017年1月〜2026年11月
FORMS = list(itertools.product("ABC", (1, 4), ("端", "真ん中"), ("利確2倍", "利確なし"), ("平均の向きだけ", "両方")))
NAME = {"A": "FVG", "B": "オーダーブロック", "C": "流動性の狩り"}
MAIN = ("A", 1, "真ん中", "利確2倍", "平均の向きだけ")


class Bars:
    def __init__(self, nm, k, H=None):
        H = LL.hourly(nm) if H is None else H
        H = H[(H.t >= 1483228800 - 86400 * 60) & (H.t < 1796083200)].reset_index(drop=True)          # 〜2026-12-01
        if nm not in ("BTC", "ETH"):                                     # 休みの間に入っている、動かない足を除く
            H = H[(H.h > H.l)].reset_index(drop=True)
        if k > 1:
            H = H.assign(b=H.t // (3600 * k)).groupby("b").agg(t=("t", "min"), o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index()
            H["t"] = H.b * 3600 * k
        self.t, self.k = H.t.to_numpy(np.int64), k
        self.o, self.h, self.l, self.c = (H[q].to_numpy(float) for q in "ohlc")
        p = np.r_[np.nan, self.c[:-1]]
        self.atr = pd.Series(np.fmax(self.h, p) - np.fmin(self.l, p)).rolling(14).mean().to_numpy()
        self.ma = pd.Series(self.c).rolling(200).mean().to_numpy()
        d = pd.to_datetime(self.t, unit="s")
        self.m = np.asarray((d.year - 2017) * 12 + d.month - 1)


def find(b, pat):
    """合図：足の番号、向き、端・真ん中の値段、損切り。端が NaN なら次の足の始値で入る"""
    n, out = len(b.c), []
    ok = np.r_[False, False, (b.t[2:] - b.t[:-2]) == 2 * 3600 * b.k]
    for d in (1, -1):
        h, l, o, c = (b.h, b.l, b.o, b.c) if d > 0 else (-b.l, -b.h, -b.o, -b.c)
        if pat == "A":
            top = np.r_[np.nan, np.nan, h[:-2]]
            i = np.where(ok & (l - top >= .25 * b.atr) & (l > top))[0]
            e, mid, s = l[i], (l[i] + top[i]) / 2, l[i - 2]
        elif pat == "B":
            hh = pd.Series(h).rolling(20).max().shift(1).to_numpy()
            up = c > hh
            i = np.where(up & ~np.r_[False, up[:-1]])[0]
            last = pd.Series(np.where(c < o, np.arange(n), np.nan)).ffill().shift(1).to_numpy()[i]   # 一番新しい陰線
            z = np.isfinite(last) & (i - last <= 10)
            i, q = i[z], last[z].astype(int)
            e, s = o[q], l[q]
            mid = (e + s) / 2
            z = e < c[i]                                                 # もう値がブロックの中にある時は使わない
            i, e, s, mid = i[z], e[z], s[z], mid[z]
        else:
            lo = pd.Series(l).rolling(20).min().shift(1).to_numpy()
            i = np.where((l < lo) & (c > lo))[0]
            s, mid = l[i], (c[i] + l[i]) / 2
            e = np.full(len(i), np.nan)
        out.append(np.stack([i, np.full(len(i), d), e * d, mid * d, s * d, c[i] * d], 1))
    q = np.concatenate(out)
    q = q[(q[:, 0] >= 200) & (q[:, 0] < n - WAIT - HOLD - 2)]
    return q[np.argsort(q[:, 0], kind="stable")]


def sim(b, q, entry, tp, trend, cost, swap, fx, shift=0, detail=False):
    """月ごとの R（費用の前、費用・スワップの後、費用2倍）と回数。shift：でたらめ用に、合図の足をずらす"""
    i, d, near, mid, st, ref = q.T
    i = i.astype(int)
    if trend == "平均の向きだけ":
        z = (b.c[i] - b.ma[i]) * d > 0
        i, d, near, mid, st, ref = i[z], d[z], near[z], mid[z], st[z], ref[z]
    if shift:
        lo, hi = 200, len(b.c) - WAIT - HOLD - 2
        j = lo + (i - lo + shift) % (hi - lo)
        k = b.atr[j] / b.atr[i]
        near, mid, st = (b.c[j] + (x - ref) * k for x in (near, mid, st))
        w = np.argsort(j, kind="stable")
        i, d, near, mid, st = j[w], d[w], near[w], mid[w], st[w]
    e = near if entry == "端" else mid
    mkt = ~np.isfinite(e)
    e = np.where(mkt, b.o[i + 1], e)
    risk = (e - st) * d
    c = cost if fx else cost * e
    z = risk >= 10 * c
    i, d, e, st, risk, mkt = i[z], d[z], e[z], st[z], risk[z], mkt[z]
    c = c if fx else c[z]
    if not len(i):
        return np.zeros((3, NM)), 0
    W = i[:, None] + 1 + np.arange(WAIT + HOLD)
    lo = np.where(d[:, None] > 0, b.l[W], -b.h[W])
    hi = np.where(d[:, None] > 0, b.h[W], -b.l[W])
    op = b.o[W] * d[:, None]
    E, S = e * d, st * d
    hit = lo[:, :WAIT] <= E[:, None]
    fb = np.where(mkt, 0, np.where(hit.any(1), hit.argmax(1), -1))
    f = fb >= 0
    px0 = np.where(mkt, E, np.minimum(E, op[np.arange(len(i)), np.maximum(fb, 0)]))      # 窓で飛びこえた時は、その足の始値で入る
    K = np.arange(WAIT + HOLD)[None]
    live = (K >= fb[:, None]) & (K < fb[:, None] + HOLD)
    s = live & (lo <= S[:, None])
    T = E + 2 * risk
    g = live & (hi >= T[:, None]) & ((K > fb[:, None]) | mkt[:, None]) if tp == "利確2倍" else np.zeros_like(s)
    big = WAIT + HOLD + 9
    si, gi = np.where(s.any(1), s.argmax(1), big), np.where(g.any(1), g.argmax(1), big)
    x = np.minimum(np.minimum(si, gi), fb + HOLD - 1)
    x = np.maximum(x, 0)
    a = np.arange(len(i))
    out = np.where(si <= x, np.where((x > fb), np.minimum(S, op[a, x]), S), np.where(gi <= x, np.where(x > fb, np.maximum(T, op[a, x]), T), b.c[W[a, x]] * d))
    gross = (out - px0) / risk
    hold = (b.t[W[a, x]] - b.t[W[a, np.maximum(fb, 0)]]) / 86400 + b.k / 24
    fee = c / risk
    sw = np.where(d > 0, swap * hold / 365 * e / risk, 0)
    busy, keep = -1, np.zeros(len(i), bool)
    end = np.where(f, i + 1 + x, i + WAIT)
    for n_ in range(len(i)):
        if i[n_] >= busy:
            busy = end[n_]
            keep[n_] = f[n_]
    m = b.m[W[a, np.maximum(fb, 0)]]
    z = keep & (m >= 0) & (m < NM)
    v = np.stack([np.bincount(m[z], w[z], NM) for w in (gross, gross - fee - sw, gross - 2 * fee - sw)])
    if detail:
        return v, int(z.sum()), pd.DataFrame(dict(i=i, d=d, e=e, st=st, f=f, fb=fb, x=x, gross=gross, net=gross - fee - sw, fee=fee, keep=keep, hold=hold, m=m))
    return v, int(z.sum())


def market(a):
    """1つの市場の48通り。shift が None なら本物"""
    nm, seeds = a
    cost, swap, _ = TG[nm]
    fx = nm in LL.FXN
    B = {k: Bars(nm, k) for k in (1, 4)}
    Q = {(p, k): find(B[k], p) for p in "ABC" for k in (1, 4)}
    R = []
    for sd in seeds:
        o = []
        for p, k, en, tp, tr in FORMS:
            sh = 0 if sd is None else int(np.random.default_rng([58, sd, k]).random() * (len(B[k].c) - 1200)) + 500
            v, n = sim(B[k], Q[p, k], en, tp, tr, cost, swap, fx, sh)
            o.append(np.r_[v.ravel(), n])
        R.append(o)
    return nm, np.array(R)


def plain(b, s, tp, cost, swap, fx, entry):
    """1つの合図を、足を1本ずつ見て数える（確かめ用）"""
    i, d, near, mid, st = int(s[0]), s[1], s[2], s[3], s[4]
    e = near if entry == "端" else mid
    mk = not np.isfinite(e)
    if mk:
        e = b.o[i + 1]
    risk = (e - st) * d
    c = cost if fx else cost * e
    if risk < 10 * c:
        return None
    pos, T = None, e + 2 * risk * d
    for j in range(i + 1, i + 1 + WAIT + HOLD):
        fresh = False
        if pos is None:
            if j > i + WAIT:
                return "取り消し", i + WAIT
            if mk or (b.l[j] <= e if d > 0 else b.h[j] >= e):
                px = e if mk else (min(e, b.o[j]) if d > 0 else max(e, b.o[j]))
                pos, fresh = j, not mk
            else:
                continue
        if (b.l[j] <= st) if d > 0 else (b.h[j] >= st):
            q = st if j == pos else (min(st, b.o[j]) if d > 0 else max(st, b.o[j]))
        elif tp == "利確2倍" and not fresh and ((b.h[j] >= T) if d > 0 else (b.l[j] <= T)):
            q = T if j == pos else (max(T, b.o[j]) if d > 0 else min(T, b.o[j]))
        elif j == pos + HOLD - 1:
            q = b.c[j]
        else:
            continue
        g = (q - px) * d / risk
        days = (b.t[j] - b.t[pos]) / 86400 + b.k / 24
        return g - c / risk - (swap * days / 365 * e / risk if d > 0 else 0), j


def check():
    rng, bad, n, wrong = np.random.default_rng(1), 0, 0, 0
    for nm in ("BTC", "金", "ナスダック100", "ドル円"):
        cost, swap, _ = TG[nm]
        fx = nm in LL.FXN
        for k in (1, 4):
            b = Bars(nm, k)
            t = []
            for p in "ABC":
                q = find(b, p)
                t.append(f"{NAME[p]} {len(q)}")
                for en in ("端", "真ん中"):
                    for tp in ("利確2倍", "利確なし"):
                        v, c, D = sim(b, q, en, tp, "両方", cost, swap, fx, detail=True)
                        # 1本ずつ見て数え直す。見送り（注文中・保有中）も含めて、最初の400個の合図を順に
                        busy, tot, got = -1, 0.0, []
                        for s in q[:400]:
                            if s[0] < busy:
                                continue
                            r = plain(b, s, tp, cost, swap, fx, en)
                            if r is None:
                                continue
                            busy = r[1]
                            if r[0] != "取り消し":
                                got.append(r[0])
                        have = D[D.keep & (D.i <= q[399, 0])].net.to_numpy()
                        n += len(got)
                        bad += len(got) != len(have) or (len(got) and np.abs(np.array(got) - have).max() > 1e-9)
                        wrong += len(got) == len(have) and len(got) and np.abs(np.array(got) - (have + .01)).max() < 1e-9
            # 先の値段をのぞいていないか：ある足より後を変えても、その足までの合図は変わらない
            w = len(b.c) // 2
            H = pd.DataFrame(dict(t=b.t, o=b.o, h=b.h, l=b.l, c=b.c))
            H.loc[w + 1:, ["o", "h", "l", "c"]] *= 1.2
            b2 = Bars.__new__(Bars)
            b2.__dict__.update(b.__dict__)
            b2.o, b2.h, b2.l, b2.c = (H[x].to_numpy() for x in "ohlc")
            for p in "ABC":
                x, y = find(b, p), find(b2, p)
                x, y = x[x[:, 0] <= w], y[y[:, 0] <= w]
                assert x.shape == y.shape and np.array_equal(np.nan_to_num(x), np.nan_to_num(y)), (nm, k, p)
            print(nm, f"{k}時間足", len(b.c), "本　合図", "・".join(t), "　一番長いすき間", int(np.diff(b.t).max() / 3600), "時間")
    print("1本ずつの数え直し", n, "回、違い", bad, "　わざとずらした時に一致した数", wrong)
    assert bad == 0 and wrong == 0


def fake_main(a):
    nm, seeds = a
    cost, swap, _ = TG[nm]
    b = Bars(nm, 1)
    q = find(b, "A")
    f = MAIN
    return nm, np.array([sim(b, q, f[2], f[3], f[4], cost, swap, nm in LL.FXN, int(np.random.default_rng([580, s]).random() * (len(b.c) - 1200)) + 500)[0][1] for s in seeds])


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(4) as pool:
        real = dict(pool.map(market, [(nm, [None]) for nm in TG], 1))
        fk = dict(pool.map(fake_main, [(nm, range(200)) for nm in TG], 1))
        fake = dict(pool.map(market, [(nm, range(100)) for nm in TG], 1))
    V = np.stack([real[nm][0] for nm in TG])                             # 市場 × 48 × (3×119+1)
    N = V[:, :, -1]
    V = V[:, :, :-1].reshape(len(TG), 48, 3, NM)
    st = lambda x: np.nan_to_num(x.mean(-1) / np.where(x.std(-1, ddof=1) > 0, x.std(-1, ddof=1), np.nan) * 12 ** .5)     # noqa: E731
    # 1. 本筋
    im = FORMS.index(MAIN)
    p = V[:, im].mean(0)
    P = np.stack([fk[nm] for nm in TG]).mean(0)
    f95 = float(np.quantile(st(P[:, 24:]), .95))
    a = [st(p[1][24:]), st(p[1][48:84]), st(p[1][84:]), st(p[2][24:])]
    ans = "★（仮）" if a[0] >= 1 and min(a[1:]) >= .5 and a[0] > f95 else "△" if a[0] >= .5 and a[3] >= 0 else "×"
    print("本筋", dict(回数=int(N[:, im].sum()), 安定度=r4(a[0]), 二一から二三=r4(a[1]), 二四から二六=r4(a[2]), 費用2倍=r4(a[3]), 費用の前=r4(st(p[0][24:])), でたらめの95点=r4(f95), でたらめの真ん中=r4(np.median(st(P[:, 24:]))), 答え=ans))
    # 2. 総当たり
    s1, s2 = st(V[:, :, 1, :48]), st(V[:, :, 1, 48:])
    F = np.stack([fake[nm] for nm in TG])[:, :, :, :-1].reshape(len(TG), 100, 48, 3, NM)[:, :, :, 1]
    f1, f2 = st(F[..., :48]), st(F[..., 48:])
    pick = s1 >= 1
    hit, fh = int((pick & (s2 >= 1)).sum()), ((f1 >= 1) & (f2 >= 1)).sum((0, 2))
    l = [bool(pick.any()) and np.median(s2[pick]) >= .5, hit > np.quantile(fh, .95)]
    R = dict(数えた形=s1.size, 前半で1以上=int(pick.sum()), でたらめの真ん中=int(np.median((f1 >= 1).sum((0, 2)))), その後の真ん中=r4(np.median(s2[pick])) if pick.any() else "", 両方で1以上=hit, 両方のでたらめの95点=int(np.quantile(fh, .95)), 線="".join("○" if x else "×" for x in l))
    print("総当たり", R)
    pd.DataFrame([{"本筋の安定度": r4(a[0]), "本筋の答え": ans, **R}]).to_csv(os.path.join(OUT, "main.csv"), index=False)
    # 形ごと（13の市場の合計）
    rows = []
    for j, (pt, k, en, tp, tr) in enumerate(FORMS):
        q, n = V[:, j].mean(0), N[:, j].sum()
        g, t = V[:, j, 0].sum() / n, V[:, j].mean(0)[0]
        rows.append(dict(形=NAME[pt], 足=f"{k}時間", 入り方=en, 出方=tp, 向き=tr, 回数=int(n), 費用の前の1回=r4(g, 3), 費用の前のt=r4(t.mean() / t.std(ddof=1) * NM ** .5), 費用の後の1回=r4(V[:, j, 1].sum() / n, 3), 安定度_費用の前=r4(st(q[0][24:])), 安定度=r4(st(q[1][24:])), プラスの市場=int((V[:, j, 1].sum(-1) > 0).sum())))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(D.sort_values("安定度", ascending=False).to_string(index=False))
    G = []
    for pt in "ABC":
        for k in (1, 4):
            z = [j for j, f in enumerate(FORMS) if f[0] == pt and f[1] == k]
            fg = np.stack([fake[nm] for nm in TG])[:, :, z, :-1].reshape(len(TG), 100, len(z), 3, NM)
            fn = np.stack([fake[nm] for nm in TG])[:, :, z, -1]
            ff = fg[:, :, :, 0].sum((0, 2, 3)) / fn.sum((0, 2))
            G.append(dict(形=NAME[pt], 足=f"{k}時間", 費用の前の1回_8通りの平均=r4(V[:, z, 0].sum() / N[:, z].sum(), 4), でたらめの真ん中=r4(np.median(ff), 4), でたらめの95点=r4(np.quantile(ff, .95), 4), 費用の後の1回=r4(V[:, z, 1].sum() / N[:, z].sum(), 4), 一番良い形の安定度=r4(max(st(V[:, j].mean(0)[1][24:]) for j in z))))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "patterns.csv"), index=False)
    print(G.to_string(index=False))
    E = []
    for m, nm in enumerate(TG):
        q = V[m, im]
        E.append(dict(市場=nm, 本筋の回数=int(N[m, im]), 費用の前の1回=r4(q[0].sum() / max(N[m, im], 1), 3), 費用の後の1回=r4(q[1].sum() / max(N[m, im], 1), 3), 本筋の安定度=r4(st(q[1][24:])), 前半で1以上の形=int(pick[m].sum()), そのうち後半も1以上=int((pick[m] & (s2[m] >= 1)).sum()), 後半の真ん中=r4(np.median(s2[m][pick[m]])) if pick[m].any() else ""))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "markets.csv"), index=False)
    print(E.to_string(index=False))
    o = np.argsort(-s1.ravel())[:15]
    T = pd.DataFrame([dict(市場=list(TG)[i // 48], 形=NAME[FORMS[i % 48][0]], 足=FORMS[i % 48][1], 入り方=FORMS[i % 48][2], 出方=FORMS[i % 48][3], 向き=FORMS[i % 48][4], 回数=int(N.ravel()[i]), 前半=r4(s1.ravel()[i]), 後半=r4(s2.ravel()[i])) for i in o])
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
