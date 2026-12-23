#!/usr/bin/env python3
"""荒れた日に、下へ買いの指値を置いておく形（2026-12-23、計画書 research/dip_limit.md）。

使い方（引数は sc8_lab.py と同じ並び。<時間足>・<1分足> は使わない）
  python3 -I -W ignore project/tools/sc9_lab.py <暗号> <金> <時間足> <1分足> coins   BTC・ETH を除いた11銘柄での成績（coins.csv）
  python3 -I -W ignore project/tools/sc9_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（BTC・ETH の成績は出さない）
  python3 -I -W ignore project/tools/sc9_lab.py <暗号> <金> <時間足> <1分足> run     本番：BTC・ETH で毎年選び直す、でたらめ200回、144通り、2015〜2017年
  python3 -I -W ignore project/tools/sc9_lab.py <暗号> <金> <時間足> <1分足> more    参考の表（年ごと・円・約定のきびしさ・遅れ・12月・オススメの形と一緒に）

設定は (m, 利確, 閉じる, 荒れの線)。m と利確は、見回りの時の「5分間の値幅」の平均（直近4時間）の何倍か。閉じる＝何回あとの見回りで閉じるか。
荒れの線は、値段の何%以上（a）か、その銘柄のふだん（前の30日の真ん中）の何倍以上（r）か。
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
import sc8_lab as E  # noqa: E402
import numba as nb  # noqa: E402

S, C, R, G, M7, DAY = E.S, E.C, E.R, E.G, E.M7, E.DAY
OUT = os.path.join(HERE, "..", "research", "dip_limit")
r4 = S.r4
W = 720                                                       # 12時間ごと。ずらし0なら日本時間の朝9時と夜9時
MS, TPS, ENS = (4, 6, 8, 10, 12, 16, 20), (0, 3, 5, 8), (1, 2)
GT = (("a", 0.002), ("a", 0.003), ("a", 0.004), ("a", 0.005), ("a", 0.007), ("r", 1.5), ("r", 2.0), ("r", 3.0))
CELL = list(itertools.product(MS, TPS, ENS))
ENT = [(*c, g) for c in CELL for g in GT]
FORMS = [(sn, K) for sn in S.SETS for K in S.KS]
MAIN = ("BTC・ETH", 3)
XS = {}


def sname(e):
    m, tp, en, (k, v) = e
    return f"{m}倍下・" + (f"利確{tp}倍" if tp else "利確なし") + f"・{12 * en}時間後まで・" + (f"荒れ{100 * v:g}%以上" if k == "a" else f"ふだんの{v:g}倍以上")


def fname(sn, K):
    return f"DIP-{ {'BTC': 'BTC', 'ETH': 'ETH', 'BTC・ETH': 'BE'}[sn]}-{K}"


@nb.njit(cache=True)
def cells(o, h, l, s0, us, dl, thr, m, tp, en):
    """見回りの分 s0（us＝その時の値幅）に、値段の m×us だけ下へ買い指値。dl：置くのが何分遅れるか、thr：指値よりさらに何割下まで来たら約定とみなすか。
    戻り値は、約定した分（しなければ-1）・閉じた分・値動き"""
    n = len(s0)
    T, X, V = np.full(n, -1, np.int64), np.zeros(n, np.int64), np.full(n, np.nan)
    for j in range(n):
        s = s0[j]
        z = s + W * en
        if z >= len(o) or not us[j] > 0:
            continue
        a = s + dl
        L = o[a] * (1 - m * us[j])
        for t in range(a, s + W):
            if l[t] < L * (1 - thr):
                e = L if t == a else min(L, o[t])
                r, x = o[z] / e - 1, z
                if tp > 0:
                    for q in range(t + 1, z):                 # 約定した1分の中の順番は分からないので、利確は次の分から
                        if h[q] > e * (1 + tp * us[j]):
                            r, x = max(tp * us[j], o[q] / e - 1), q + 1
                            break
                T[j], X[j], V[j] = t, x, r
                break
    return T, X, V


def base(x):
    """荒れの測り方に使う、日ごとの値幅の平均と、その前の30日の真ん中"""
    n = len(x["o"]) // DAY
    d = x["u"][:n * DAY].reshape(n, DAY).mean(1)
    d = np.where(d > 0, d, np.nan)
    x["ub"] = np.repeat(pd.Series(d).rolling(30, min_periods=20).median().shift(1).to_numpy(), DAY)
    return x


def slots(x, off, sh=0):
    """見回りの分・その時の値幅・荒れの印（8通り）。sh：荒れと値幅だけを sh 日ずらす（でたらめ用）"""
    s = np.arange(off if off else W, len(x["o"]) - 2 * W - 1, W)
    s = s[x["can"][s]]
    k = s - 1
    if sh:
        k = (k + sh * DAY) % len(x["o"])
    u = x["u"][k].copy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.nan_to_num(u / x["ub"][np.minimum(k + 1, len(x["ub"]) - 1)])
    return s, u, [(u >= v) if t == "a" else (rel >= v) & (u >= 0.0015) for t, v in GT]


def table(off=0, sh=0, dl=0, thr=0.0):
    """448通りの設定の、月ごとの [費用の前のR（スワップは引く）, 量, 回数]"""
    out = {}
    for a, x in XS.items():
        s, u, g = slots(x, off, sh)
        v = np.zeros((len(ENT), 3, S.NM))
        any_ = np.any(g, axis=0)
        s, u, g = s[any_], u[any_], [q[any_] for q in g]
        for c, (m, tp, en) in enumerate(CELL):
            T, X, r = cells(x["o"], x["h"], x["l"], s, u, dl, thr, m, tp, en)
            f = T >= 0
            r = np.where(f, r - (x["nt"][np.minimum(X, len(x["nt"]) - 1)] - x["nt"][np.maximum(T, 0)]) * S.RATE[a] / 360, 0.0)
            w = x["w"][s]
            for j, q in enumerate(g):
                k = f & q
                for n, y in enumerate((r[k] * w[k], w[k], np.ones(k.sum()))):
                    v[c * len(GT) + j, n] = np.bincount(x["mon"][s[k]], weights=y, minlength=S.NM)
        out[a] = v
    return out


def walk(TB, sn, K, m=1, mult=1.0, TS=None):
    """毎年 m 月に、その前までの成績で上位 K 個（年10回以上・プラス）。TS：成績を数える側だけを替える時"""
    net, cnt = C.net_of(TB, S.SETS[sn])
    pk = R.pick_m(net, cnt, K, m)
    y = R.follow_m(C.net_of(TS or TB, S.SETS[sn], mult)[0], pk)
    n = sum(cnt[ix, b:e].sum(1).mean() for b, e, ix in pk if len(ix))
    return y, n, pk


def prep():
    for a, x in C.prep().items():
        XS[a] = base(x)


def ftask(sh):
    TB = table(0, sh)
    return np.array([[walk(TB, sn, K, 1, c)[0] for c in (1.0, 2.0)] for sn, K in FORMS])      # 形 × 費用（1倍・2倍）× 月


def otask(h):
    TB = table(60 * h)
    return [[walk(TB, sn, K, m)[0] for sn, K in FORMS] for m in range(1, 13)], [[walk(TB, sn, K, m, 2.0)[0] for sn, K in FORMS] for m in range(1, 13)]


def ctask(a):
    x, out = base(C.load(a)), []
    s, u, g = slots(x, 0)
    b = s >= C.I19
    s, u, g = s[b], u[b], [q[b] for q in g]
    for c, (m, tp, en) in enumerate(CELL):
        T, X, r = cells(x["o"], x["h"], x["l"], s, u, 0, 0.0, m, tp, en)
        for j, q in enumerate(g):
            k = (T >= 0) & q
            out.append(np.c_[np.full(k.sum(), c * len(GT) + j), s[k], r[k], x["w"][s[k]]])
    return a, np.concatenate(out)


def coins():
    S.OUT = OUT
    with get_context("fork").Pool(4) as p:
        A = dict(p.imap_unordered(ctask, C.NEW))
    Z = np.concatenate(list(A.values()))
    Z = Z[np.argsort(Z[:, 0], kind="stable")]
    cut, rows = np.searchsorted(Z[:, 0], np.arange(len(ENT) + 1)), []
    for j, e in enumerate(ENT):
        z = Z[cut[j]:cut[j + 1]]
        n = z[:, 2] - C.COSTX
        v, d, b = n * z[:, 3], z[:, 1] // DAY, z[:, 1] < C.I19 + 1096 * DAY
        t = lambda q: r4(G.tday(v[q], d[q])[1], 2) if q.sum() > 9 else ""      # noqa: E731
        rows.append(dict(設定=sname(e), 回数=len(z), 一回パーセント=r4(100 * n.mean(), 2), 一回のR=r4(v.mean(), 3), t値=t(b | ~b), t値_2019から21年=t(b), t値_2022から26年=t(~b), 勝率=r4(100 * (n > 0).mean(), 0), 一番の負けパーセント=r4(100 * n.min(), 1), プラスの銘柄=sum((A[a][A[a][:, 0] == j][:, 2] - C.COSTX).mean() > 0 for a in A if (A[a][:, 0] == j).any())))
    S.writer("coins.csv", rows)
    D = pd.DataFrame(rows)
    q = pd.to_numeric(D["t値"], errors="coerce")
    print("448通りのうちプラス", int((D["一回のR"] > 0).sum()), "　t 値2以上", int((q >= 2).sum()), "　t 値の真ん中", round(float(q.median()), 2), "　後半の t 値の真ん中", round(float(pd.to_numeric(D["t値_2022から26年"], errors="coerce").median()), 2))
    print(D.iloc[[ENT.index((m, 5, 2, ("a", 0.005))) for m in MS]].to_string())


# ---------------------------------------------------------------- 確かめ
def naive(x, s, m, tp, en, dl=0, thr=0.0):
    """別の書き方：1回の見回りを、その時までの1分足だけから"""
    h, l, c, o = x["h"], x["l"], x["c"], x["o"]
    u = np.mean([max(h[q - 4:q + 1].max(), c[q - 5]) - min(l[q - 4:q + 1].min(), c[q - 5]) for q in range(s - 240, s)]) / c[s - 1]
    L = o[s + dl] * (1 - m * u)
    fill = [t for t in range(s + dl, s + W) if l[t] < L * (1 - thr)]
    if not fill:
        return u, None
    t = fill[0]
    e = L if t == s + dl else min(L, o[t])
    z = s + W * en
    for q in range(t + 1, z):
        if tp and h[q] > e * (1 + tp * u):
            return u, max(tp * u, o[q] / e - 1)
    return u, o[z] / e - 1


def check():
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    rng, x = np.random.default_rng(9), base(C.load("LINK"))
    s, u, g = slots(x, 0)
    k = np.flatnonzero(g[3])
    er, n, f = 0.0, 0, 0
    for c in ((4, 0, 1), (8, 5, 2), (12, 3, 2)):
        for dl, thr in ((0, 0.0), (15, 0.002)):
            T, X, r = cells(x["o"], x["h"], x["l"], s, u, dl, thr, *c)
            for j in rng.choice(k, 60, replace=False):
                uu, v = naive(x, int(s[j]), *c, dl, thr)
                er = max(er, abs(uu / u[j] - 1), 0.0 if v is None and T[j] < 0 else (abs(v - r[j]) if v is not None and T[j] >= 0 else 9.0))
                n, f = n + 1, f + (v is not None)
    print(bad(er < 1e-9 and f > 50), f"別に書いた計算と同じ（LINK、{n}回のうち約定{f}回）", f"{er:.0e}")
    y = {q: v.copy() for q, v in x.items()}                    # 見回りより後の値段を壊しても、値幅と荒れの印は変わらない（先を見ていない）
    j = int(k[len(k) // 2])
    y["h"][s[j]:] *= 1.02
    y["l"][s[j]:] *= 0.98
    pc = S.lag(y["c"], 5)
    y["u"] = np.nan_to_num(S.rmean(np.fmax(S.rmax(y["h"], 5), pc) - np.fmin(S.rmin(y["l"], 5), pc), 240) / y["c"])
    s2, u2, g2 = slots(base(y), 0)
    print(bad(s2[j] == s[j] and abs(u2[j] / u[j] - 1) < 1e-12 and all(a[j] == b[j] for a, b in zip(g, g2)) and abs(u2[j + 1] / u[j + 1] - 1) > 1e-3), "見回りの時の判断は、その後の値段を変えても同じ")
    jst = lambda t0, s: set((((t0 + s) // 60 + 9) % 24).tolist()) | {(t0 + int(s[0])) % 60 and 99}     # noqa: E731
    ts = int(S.START.astype("datetime64[m]").astype(np.int64))
    hs = [jst(ts, s)] + [jst(E.MN(E.OLDF[a]), slots(base(E.oldx(a)), 0)[0]) for a in R.COINS] + [jst(ts, slots(x, 60)[0])]
    print(bad(all(q == {9, 21, 0} for q in hs[:3]) and hs[3] == {10, 22, 0}), "見回りは日本時間の9時と21時（2015〜2017年の値段でも）。60分ずらすと10時と22時")
    # 月の表：BTC・ETH の代わりに LTC と LINK を入れて、1つずつ足した時と同じか
    old = dict(XS)
    XS.clear()
    for a, b in (("BTC", "LTC"), ("ETH", "LINK")):
        v = base(C.load(b))
        v["nt"] = S.nights(len(v["o"]))
        v["mon"] = ((S.START + np.arange(len(v["o"]))).astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
        XS[a] = v
    TB = table()
    er = 0.0
    for a in XS:
        v = XS[a]
        s, u, g = slots(v, 0)
        for e in ((6, 5, 2, ("a", 0.005)), (10, 0, 1, ("r", 2.0)), (20, 3, 2, ("a", 0.004))):
            T, X, r = cells(v["o"], v["h"], v["l"], s, u, 0, 0.0, *e[:3])
            m = np.zeros((3, S.NM))
            for q in np.flatnonzero((T >= 0) & g[GT.index(e[3])]):
                w = v["w"][s[q]]
                m[:, v["mon"][s[q]]] += (r[q] - (v["nt"][X[q]] - v["nt"][T[q]]) * S.RATE[a] / 360) * w, w, 1
            er = max(er, np.abs(m - TB[a][ENT.index(e)]).max())
    print(bad(er < 1e-9), "月の表が、1つずつ足した時と同じ", f"{er:.0e}")
    a, b = walk(TB, "BTC・ETH", 3), None
    net = sum(TB[q][:, 0] - S.COST[q] * TB[q][:, 1] for q in XS)
    cnt = sum(TB[q][:, 2] for q in XS)
    b = np.zeros(95)
    for y in range(8):
        e = 24 + 12 * y
        sc = [net[i, 8:e].mean() / net[i, 8:e].std(ddof=1) * 12 ** 0.5 if net[i, 8:e].mean() > 0 and cnt[i, 8:e].sum() / ((e - 8) / 12) >= 10 else -9 for i in range(len(ENT))]
        top = [i for i in sorted(range(len(ENT)), key=lambda i: (-sc[i], i))[:3] if sc[i] > -9]
        if top:
            b[12 * y:min(12 * y + 12, 95)] = np.mean([net[i, e:min(e + 12, S.NM)] for i in top], axis=0)
    print(bad(np.abs(a[0] - b).max() < 1e-9), "毎年の選び直しが、別に書いた計算と同じ", f"{np.abs(a[0] - b).max():.0e}")
    t2 = table(0, 100)
    print(bad(any(np.abs(t2[q] - TB[q]).max() > 0.01 for q in XS)), "荒れの日をずらすと、違う成績になる")
    XS.clear()
    XS.update(old)


# ---------------------------------------------------------------- 本番
def oldrun(ents, a, dl=0, thr=0.0, x=None, s_min=0):
    x = base(E.oldx(a)) if x is None else x
    s, u, g = slots(x, 0)
    out = []
    for n, (m, tp, en, q) in enumerate(ents):
        T, X, r = cells(x["o"], x["h"], x["l"], s, u, dl, thr, m, tp, en)
        k = (T >= 0) & g[GT.index(q)] & (s >= s_min)
        out.append(np.c_[np.full(k.sum(), n), s[k], T[k], X[k], r[k], x["w"][s[k]]])
    return np.concatenate(out)


def run():
    S.OUT, t0 = OUT, time.time()
    prep()
    TB = table()
    with get_context("fork").Pool(4) as p:
        F = np.array(p.map(ftask, np.random.default_rng(20261226).integers(60, 3392 - 60, 200).tolist()))
        print("でたらめ200回まで", round(time.time() - t0), "秒", flush=True)
        Q = p.map(otask, range(12), chunksize=1)
    rows, picks, al, mon = [], [], [], []
    for j, (sn, K) in enumerate(FORMS):
        x, cnt, pk = walk(TB, sn, K)
        a, b, c = R.three(x)
        x2 = walk(TB, sn, K, 1, 2.0)[0]
        f95 = float(np.quantile([S.stab(q) for q in F[:, j, 0]], 0.95))
        V = np.array([[*R.three(Q[h][0][m][j]), S.stab(Q[h][1][m][j]), 6 * Q[h][0][m][j].mean(), 0.5 * R.maxdd(Q[h][0][m][j])] for h in range(12) for m in range(12)])
        ok = (V[:, 0] >= 1) & (V[:, 1] >= 0.5) & (V[:, 2] >= 0.5) & (V[:, 3] >= 0.5)
        rows.append(dict(形=fname(sn, K), 安定度_2019年から=r4(a, 2), 前半_2021から23=r4(b, 2), 後半_2024から26=r4(c, 2), 費用2倍=r4(S.stab(x2), 2), 費用3倍=r4(S.stab(walk(TB, sn, K, 1, 3.0)[0]), 2), ニセの95点=r4(f95, 2), ニセが本物以上=int(sum(S.stab(q) >= a for q in F[:, j, 0])), ニセで1から3の線を越えた数=int(sum(R.three(q[0])[0] >= 1 and min(R.three(q[0])[1:]) >= 0.5 and S.stab(q[1]) >= 0.5 for q in F[:, j])), 一年パーセント=r4(6 * x.mean(), 2), 落ち込みパーセント=r4(0.5 * R.maxdd(x), 2), 年の回数=r4(cnt / (95 / 12), 0),
                         一四四通りの真ん中=r4(np.median(V[:, 0]), 2), 前半の真ん中=r4(np.median(V[:, 1]), 2), 後半の真ん中=r4(np.median(V[:, 2]), 2), 費用2倍の真ん中=r4(np.median(V[:, 3]), 2), 一年の真ん中=r4(np.median(V[:, 4]), 2), 落ち込みの真ん中=r4(np.median(V[:, 5]), 2), ニセ以外の線を全部越えた数=int(ok.sum()), いちばん低い=r4(V[:, 0].min(), 2)))
        mon.append(x)
        for (b0, e0, ix), y in zip(pk, range(2019, 2027)):
            if K <= 3:
                picks += [dict(形=rows[-1]["形"], 年=y, 順位=n + 1, 設定=sname(ENT[i])) for n, i in enumerate(ix)]
        for h in range(12):
            al += [dict(形=rows[-1]["形"], 時刻=f"{(9 + h) % 24}時・{(21 + h) % 24}時", 選び直しの月=m + 1, 安定度=r4(V[12 * h + m, 0], 3), 前半=r4(V[12 * h + m, 1], 3), 後半=r4(V[12 * h + m, 2], 3), 費用2倍=r4(V[12 * h + m, 3], 3)) for m in range(12)]
    S.writer("forms.csv", rows)
    S.writer("picks.csv", picks)
    S.writer("shift_all.csv", al)
    np.savetxt(os.path.join(OUT, "months.csv"), np.c_[np.arange(95), np.array(mon).T], fmt=["%d"] + ["%.5f"] * 9, delimiter=",", header="2019年1月からの月," + ",".join(fname(*q) for q in FORMS), comments="", encoding="utf-8")
    print(pd.DataFrame(rows).T.to_string(header=False), flush=True)
    top = [ENT[i] for i in walk(TB, *MAIN)[2][-1][2]]
    print("2026年の本筋の設定", [sname(e) for e in top])
    z, res = {a: oldrun(top, a) for a in R.COINS}, []
    for a in R.COINS:                                          # スワップは、どの取引も最低1泊として多めに引く
        z[a][:, 4] -= S.RATE[a] / 360 * np.maximum(1, np.round((z[a][:, 3] - z[a][:, 2]) / DAY))
    al = np.concatenate([np.c_[z[a], np.full(len(z[a]), S.COST[a]), np.full(len(z[a]), n), z[a][:, 1] // DAY + E.MN(E.OLDF[a]) // DAY] for n, a in enumerate(R.COINS)])
    for nm, q in (("BTC と ETH", al[:, 0] >= 0), ("BTC", al[:, 7] == 0), ("ETH", al[:, 7] == 1)):
        v = al[q]
        f = lambda c: (v[:, 4] - c * v[:, 6]) * v[:, 5]        # noqa: E731
        m, t = G.tday(f(1), v[:, 8])
        res.append(dict(銘柄=nm, 取引=len(v), 日=len(np.unique(v[:, 8])), 一回パーセント=r4(100 * (v[:, 4] - v[:, 6]).mean(), 2), 一回のR=r4(m, 3), t値=r4(t, 2), 費用3倍のR=r4(f(3).mean(), 3), 勝率=r4(100 * (v[:, 4] > v[:, 6]).mean(), 0), 一番の負けパーセント=r4(100 * (v[:, 4] - v[:, 6]).min(), 1)))
    S.writer("old.csv", res)
    print(pd.DataFrame(res).to_string())
    r, o = rows[FORMS.index(MAIN)], res[0]
    ln = [("1. 2019年からの安定度1.0以上", f"{r['安定度_2019年から']}", r["安定度_2019年から"] >= 1), ("2. 2021〜23年と2024〜26年がどちらも0.5以上", f"{r['前半_2021から23']}・{r['後半_2024から26']}", min(r["前半_2021から23"], r["後半_2024から26"]) >= 0.5), ("3. 費用2倍で0.5以上", f"{r['費用2倍']}", r["費用2倍"] >= 0.5),
          ("4. でたらめな日200回の95%点より上", f"95%点 {r['ニセの95点']}、本物以上は{r['ニセが本物以上']}回", r["安定度_2019年から"] > r["ニセの95点"]), ("5. 見回りの時刻12組 × 選び直しの月12通りの真ん中が0.8以上", f"{r['一四四通りの真ん中']}", r["一四四通りの真ん中"] >= 0.8), ("6. 2015〜2017年でも平均がプラスで t 値2以上、費用3倍でもプラス", f"{o['一回のR']:+}R、t {o['t値']}、費用3倍 {o['費用3倍のR']:+}R", o["一回のR"] > 0 and o["t値"] >= 2 and o["費用3倍のR"] > 0)]
    S.writer("lines.csv", [dict(合格の線=a, 結果=b, 判定="○" if q else "×") for a, b, q in ln])
    for q in ln:
        print(q)
    print("本筋は", "★（仮）" if all(q[2] for q in ln) else "不合格", round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 参考
def tlist(a, j, b0, b1, off=0, dl=0, thr=0.0, now=False):
    x, (m, tp, en, q) = XS[a], ENT[j]
    m = 0 if now else m                                       # now：下がるのを待たず、見回りの時の値段で買う
    s, u, g = slots(x, off)
    T, X, r = cells(x["o"], x["h"], x["l"], s, u, dl, thr, m, tp, en)
    k = (T >= 0) & g[GT.index(q)] & (x["mon"][s] >= b0) & (x["mon"][s] < b1)
    r = r - (x["nt"][np.minimum(X, len(x["nt"]) - 1)] - x["nt"][np.maximum(T, 0)]) * S.RATE[a] / 360
    return pd.DataFrame(dict(a=a, j=j, s=s[k], i=T[k], H=X[k] - T[k], g=r[k], w=x["w"][s[k]], u=u[k], m=x["mon"][s[k]], c=S.COST[a], side=1.0))


def allt(pk, sn, **kw):
    return pd.concat([tlist(a, int(j), b, e, **kw).assign(q=1 / len(ix)) for b, e, ix in pk for j in ix for a in S.SETS[sn]], ignore_index=True)


def ser(T, mult=1.0):
    return np.bincount(T.m.to_numpy() - S.M1, (T.g - mult * T.c) * T.w * T.q, 95)


def more():
    S.OUT = OUT
    prep()
    TB, D = table(), R.Data()
    PK = {f: walk(TB, *f)[2] for f in (MAIN, ("BTC", 3), ("ETH", 3))}
    rows, yr, sp = [], [], []
    px = {a: M7.LOT[a][1] for a in R.COINS}
    for f, pk in PK.items():
        T = allt(pk, f[0])
        x = ser(T)
        assert np.abs(x - walk(TB, *f)[0]).max() < 1e-9
        n, day = 100 * (T.g - T.c), T.i // DAY
        d = ((T.g - T.c) * T.w * T.q).groupby(day.to_numpy()).sum().sort_values(ascending=False)
        cut = ~day.isin(d.index[:5]).to_numpy()
        mae = [100 * (XS[r.a]["l"][int(r.i) + 1:int(r.i + r.H) + 1].min() / (XS[r.a]["o"][int(r.s)] * (1 - ENT[int(r.j)][0] * r.u)) - 1) if r.H > 1 else 0.0 for r in T.itertuples()]
        rows.append(dict(形=fname(*f), 安定度=r4(S.stab(x), 2), 取引=len(T), 年の回数_全部の設定で=r4(len(T) / 7.92, 0), 約定した日=len(d), 一回パーセント=r4(n.mean(), 2), 勝率=r4(100 * (n > 0).mean(), 0), 一番の負けパーセント=r4(n.min(), 1), 途中の含み損の最大パーセント=r4(min(mae), 1), 平均で持った時間=r4(T.H.mean() / 60, 1), 上位5日の割合=r4(100 * d.iloc[:5].sum() / d.sum(), 0), 上位5日を除いた安定度=r4(S.stab(np.bincount(T.m[cut].to_numpy() - S.M1, ((T.g - T.c) * T.w * T.q)[cut], 95)), 2)))
        yr.append(dict(形=fname(*f), **{f"{2019 + y}年": r4(0.5 * x[12 * y:12 * y + 12].sum(), 2) for y in range(8)}))
        z = {f"費用{m}倍": S.stab(ser(T, m)) for m in (3, 5, 10)}
        z |= {f"置くのが{d_}分遅れ": S.stab(ser(allt(pk, f[0], dl=d_))) for d_ in (5, 15, 30, 60)}
        z |= {f"指値より{100 * t:g}%下まで来ないと約定しない": S.stab(ser(allt(pk, f[0], thr=t))) for t in (0.001, 0.002, 0.005)}
        z["同じ日に、下がるのを待たず成行で買う"] = S.stab(ser(allt(pk, f[0], now=True)))
        sp.append(dict(形=fname(*f), **{k: r4(v, 2) for k, v in z.items()}))
    S.writer("more_main.csv", rows)
    S.writer("more_years.csv", yr)
    S.writer("more_stress.csv", sp)
    for q in (rows, yr, sp):
        print(pd.DataFrame(q).T.to_string(header=False))
    rows = []                                                  # 円（1つの設定に0.01ロット。ETH は 0.1枚）
    lot = dict(BTC=0.01, ETH=0.1)
    for f, pk in PK.items():
        T = allt(pk, f[0])
        T["t"] = T.i + int(S.START.astype("datetime64[m]").astype(np.int64))
        v = np.array([lot[a] * px[a] for a in T.a]) * M7.FX * (T.g - T.c).to_numpy()
        for nm, i0 in (("2019年から", 0), ("2023年から", 48)):
            rows.append(dict(形=fname(*f), 期間=nm, **M7.money(T, v, i0)))
    S.writer("more_yen.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows, AP = [], [R.a_path(D, XS, h)[:2] for h in range(12)]
    for f, pk in PK.items():                                   # オススメの形と一緒に（量は sc8 の mix と同じ数え方）
        T = allt(pk, f[0])
        x = ser(T)
        e = np.array([XS[a]["o"][int(s)] for a, s in zip(T.a, T.s)])
        for q in (0, 1, 2, 4):
            if q == 0 and rows:
                continue
            lam = R.LAM * q
            o = R.outlook(D, {m: lam * x for m in range(1, 13)})
            z = []
            for a, b in AP:
                op, re = a.copy(), b.copy()
                for r, e0 in zip(T.itertuples(), e):
                    i, j = int(r.i), int(r.i + r.H)
                    L = min(e0 * (1 - ENT[int(r.j)][0] * r.u), XS[r.a]["o"][i]) if i > r.s else e0 * (1 - ENT[int(r.j)][0] * r.u)
                    R.nb_open(op, XS[r.a]["c"], i, j, 1.0, L, lam * r.w * r.q / L, r.c * L)
                    re[min(j, len(re) - 1)] += lam * r.w * r.q * (r.g - r.c)
                z.append(R.dd24(R.curve(op, re)))
            rows.append(dict(回し方="オススメの形だけ" if q == 0 else f"＋{fname(*f)}", 足す量=q, 見込みの安定度=r4(o[0], 2), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 落ち込み_含み損も入れて=r4(np.median([v[0] for v in z]), 1), いちばん悪い24時間=r4(np.median([v[1] for v in z]), 1)))
    S.writer("more_mix.csv", rows)
    print(pd.DataFrame(rows).to_string())
    rows, t0 = [], E.MN("2026-10-20")                         # 2026年12月（検証のデータの後）
    for f, pk in PK.items():
        ents, tot = [ENT[i] for i in pk[-1][2]], 0.0
        for a in S.SETS[f[0]]:
            q = E.klines(a, t0, E.MN("2026-12-23"), os.path.join(E.CBD, f"dec_{a}_1020.npy"))
            x = {k: q[:, j + 1].copy() for j, k in enumerate("ohlc")}
            x["ok"] = np.ones(len(q), bool)
            x = base(E.make(x))
            x["can"][-305:] = True
            z = oldrun(ents, a, x=x, s_min=E.MN("2026-12-01") - t0)
            n = z[:, 4] - S.COST[a] - S.RATE[a] / 360 * np.maximum(1, np.round((z[:, 3] - z[:, 2]) / DAY))
            tot += (n * z[:, 5]).sum() / len(ents)
            rows.append(dict(形=fname(*f), 銘柄=a, 約定=len(z), 勝ち=int((n > 0).sum()), 合計パーセント=r4(100 * n.sum(), 1), 日="・".join(str(np.datetime64(int(t0 + v + 540), "m"))[5:16].replace("T", " ") for v in np.unique(z[:, 2])), R=r4((n * z[:, 5]).sum() / len(ents), 2)))
        h = walk(TB, *f)[0]
        rows.append(dict(形=fname(*f), 銘柄="合計", R=r4(tot, 2), 過去95か月でこれより悪い月=int((h < tot).sum()), 過去のいちばん悪い月=r4(h.min(), 2), 安定度_12月も入れて=r4(S.stab(np.r_[h, tot]), 2)))
    S.writer("more_dec.csv", rows)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    {"coins": coins, "check": check, "run": run, "more": more}[sys.argv[5]]()
