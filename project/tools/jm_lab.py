#!/usr/bin/env python3
"""急に動いた後は、戻るのか続くのか：13の市場の地図（第64部、2026-12-24）。計画書 research/jump_map.md。

使い方：python3 -I -W ignore project/tools/jm_lab.py <指数の時間足> <暗号> <金> <時間足> <1分足> <2018年11月までの金の時間足> <ユーロなどの時間足> <ドル円の時間足> <コインベース> <Yahoo> check|run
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

OUT = os.path.join(HERE, "..", "research", "jump_map")
r4, TG = LL.r4, LL.TG
NM = 119                                                                 # 2017年1月〜2026年11月
HS, MS, LS = (1, 2, 4, 8, 24), (.5, .75, 1.0, 1.5), (4, 8, 24, 48)
WAYS = ("急落を買う", "急落を売る", "急騰を売る", "急騰を買う")
FORMS = list(itertools.product(HS, MS, LS))
KNOWN = ("BTC", "S&P500", "ナスダック100")


class Mk:
    def __init__(self, nm):
        H = LL.hourly(nm)
        H = H[(H.t >= 1483228800 - 86400 * 40) & (H.t < 1796083200)]
        if nm not in ("BTC", "ETH"):
            H = H[H.h > H.l]
        H = H.reset_index(drop=True)
        self.nm, self.t = nm, H.t.to_numpy(np.int64)
        self.o, self.c = H.o.to_numpy(float), H.c.to_numpy(float)
        d = pd.to_datetime(H.t, unit="s").dt.normalize()
        g = H.assign(d=d).groupby("d").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("t", "size"))
        if nm not in ("BTC", "ETH"):
            g = g[(g.n >= 6) & (g.index.dayofweek < 5)]
        p = g.c.shift()
        a = (np.maximum(g.h, p) - np.minimum(g.l, p)).rolling(14).mean()
        a.index = a.index + pd.Timedelta(days=1)                         # 次の日から使える
        ix = pd.DatetimeIndex(d)
        self.atr = a.reindex(a.index.union(ix.unique())).ffill().reindex(ix).to_numpy()
        self.m = np.asarray((ix.year - 2017) * 12 + ix.month - 1)
        self.mv = {}
        n = len(self.t)
        for h in HS:
            v = np.full(n, np.nan)
            v[h:] = self.c[h:] - self.c[:-h]
            gap = np.full(n, 10 ** 9)
            gap[h:] = self.t[h:] - self.t[:-h]
            v[gap > ((h + 2) * 3600 if h < 24 else 100 * 3600)] = np.nan
            self.mv[h] = v / self.atr
        cost, self.sw, _ = TG[nm]
        self.fee = (cost if nm in LL.FXN else cost * self.o) / self.atr
        z = self.m >= 0
        self.i0 = int(np.argmax(z))

    def sig(self, h, m, down):
        v = self.mv[h]
        with np.errstate(invalid="ignore"):
            return np.where((v <= -m) if down else (v >= m))[0]

    def take(self, s, L):
        """合図の足の次の足の始値で入り、L 本後の始値で閉じる。持っている間の合図は見送る"""
        out, busy, n = [], -1, len(self.t)
        for i in s.tolist():
            e = i + 1
            if e >= busy and e >= self.i0 and e + L < n:
                out.append(e)
                busy = e + L
        return np.array(out, int)

    def months(self, e, L):
        """月ごとの成績：買い・売りの、費用の前（買いの向き）、費用の後"""
        g = (self.o[e + L] - self.o[e]) / self.atr[e]
        w = self.sw * (self.t[e + L] - self.t[e]) / 86400 / 365 * self.o[e] / self.atr[e]
        f, m = self.fee[e], self.m[e]
        ok = np.isfinite(g) & (m < NM)
        b = lambda x: np.bincount(m[ok], x[ok], NM)                      # noqa: E731
        return b(g), b(g - f - w), b(-g - f), int(ok.sum()), b(g - 2 * f - w), b(-g - 2 * f)


def market(a):
    """市場ごと：種 × 形80 × 落ちた・上がった → 成績。種 None は本物"""
    nm, seeds = a
    M = Mk(nm)
    lo, hi = M.i0, len(M.t) - 60
    out = []
    for sd in seeds:
        rng = None if sd is None else np.random.default_rng([64, sd])
        k = 0 if sd is None else int(rng.random() * (hi - lo - 2000)) + 1000
        R = np.zeros((80, 2, 5, NM), np.float32)
        N = np.zeros((80, 2), int)
        for j, (h, m, L) in enumerate(FORMS):
            for q, down in enumerate((True, False)):
                s = M.sig(h, m, down)
                s = s[(s >= lo - 1) & (s < hi)]
                if sd is not None:
                    s = np.sort(lo + (s - lo + k) % (hi - lo))
                v = M.months(M.take(s, L), L)
                R[j, q] = np.stack([v[0], v[1], v[2], v[4], v[5]])
                N[j, q] = v[3]
        out.append((R, N))
    return nm, np.stack([x[0] for x in out]), np.stack([x[1] for x in out])


def stab(x):
    s = x.std(-1, ddof=1)
    return np.where(s > 0, x.mean(-1) / np.where(s > 0, s, 1) * 12 ** .5, 0)


def check():
    rng, bad, n = np.random.default_rng(1), 0, 0
    for nm in TG:
        M = Mk(nm)
        z = {h: r4(100 * np.nanmean(np.abs(M.mv[h][M.i0:]) >= 1), 2) for h in HS}
        print(nm, len(M.t), "本　ATR のない足", int(np.isnan(M.atr[M.i0:]).sum()), "　動きが ATR 1つ分以上の足の割合（%）", z)
        for _ in range(25):
            h, m, L = FORMS[rng.integers(80)]
            down = bool(rng.integers(2))
            e = M.take(M.sig(h, m, down), L)
            busy, got = -1, []
            for i in range(M.i0 - 1, len(M.t) - L - 1):
                if i + 1 < busy or i < h or not np.isfinite(M.atr[i]):
                    continue
                if M.t[i] - M.t[i - h] > ((h + 2) * 3600 if h < 24 else 360000):
                    continue
                v = (M.c[i] - M.c[i - h]) / M.atr[i]
                if (v <= -m) if down else (v >= m):
                    got.append(i + 1)
                    busy = i + 1 + L
            got = [x for x in got if x >= M.i0]
            n += len(got)
            bad += list(e) != got
            g = M.months(e, L)
            c, sw, _ = TG[nm]
            net = sum((M.o[x + L] - M.o[x]) / M.atr[x] - (c if nm in LL.FXN else c * M.o[x]) / M.atr[x] - sw * (M.t[x + L] - M.t[x]) / 86400 / 365 * M.o[x] / M.atr[x] for x in got if M.m[x] < NM)
            bad += abs(net - g[1].sum()) > 1e-6
        # 先をのぞいていないか：ATR は前の日までで作る
        k = len(M.t) // 2
        d = pd.Timestamp(M.t[k], unit="s").normalize()
        assert np.isfinite(M.atr[k]) and d > pd.Timestamp("2017-01-01")
    print("数え直し", n, "回、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    with mp.Pool(4) as p:
        J = [(nm, [None]) for nm in TG] + [(nm, range(a, a + 25)) for nm in TG for a in range(0, 100, 25)]
        res = p.map(market, J, 1)
    real = {nm: (R[0], N[0]) for nm, R, N in res[:13]}
    fk = {nm: np.concatenate([R for n_, R, _ in res[13:] if n_ == nm]) for nm in TG}
    fn = {nm: np.concatenate([N for n_, _, N in res[13:] if n_ == nm]) for nm in TG}
    # 4つの向き：急落を買う・急落を売る・急騰を売る・急騰を買う
    four = lambda R: np.stack([R[..., 0, 1, :], R[..., 0, 2, :], R[..., 1, 2, :], R[..., 1, 1, :]], -2)      # noqa: E731
    two = lambda N: np.stack([N[..., 0], N[..., 0], N[..., 1], N[..., 1]], -1)      # noqa: E731
    V = np.stack([four(real[nm][0]) for nm in TG]).astype(float)         # 市場 × 80 × 4 × 月
    N = np.stack([two(real[nm][1]) for nm in TG])
    F = np.stack([four(fk[nm]) for nm in TG])                            # 市場 × 100 × 80 × 4 × 月
    s1, s2 = np.where(N >= 20, stab(V[..., :48]), 0), stab(V[..., 48:])
    f1, f2 = stab(F[..., :48]), stab(F[..., 48:])
    f1 = np.where(np.stack([two(fn[nm]) for nm in TG]) >= 20, f1, 0)
    names, new = list(TG), np.array([nm not in KNOWN for nm in TG])
    rows, res_l = [], {}
    for tx, k in (("13の市場", np.ones(13, bool)), ("知らなかった10の市場", new)):
        pick = s1[k] >= 1
        hit = int((pick & (s2[k] >= 1)).sum())
        fp = (f1[k] >= 1).sum((0, 2, 3))
        fh = ((f1[k] >= 1) & (f2[k] >= 1)).sum((0, 2, 3))
        l = [bool(pick.any()) and np.median(s2[k][pick]) >= .5, hit > np.quantile(fh, .95)]
        res_l[tx] = l
        rows.append(dict(範囲=tx, 形=pick.size, 前半で1以上=int(pick.sum()), でたらめの真ん中=int(np.median(fp)), でたらめの95点=int(np.quantile(fp, .95)), その後の真ん中=r4(np.median(s2[k][pick])), 両方で1以上=hit, 両方のでたらめの真ん中=int(np.median(fh)), 両方のでたらめの95点=int(np.quantile(fh, .95)), 線="".join("○" if x else "×" for x in l)))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(D.T.to_string(header=False))
    E = []
    for i, nm in enumerate(names):
        for w in range(4):
            p = s1[i, :, w] >= 1
            E.append(dict(市場=nm, 向き=WAYS[w], 前半で1以上=int(p.sum()), その後の真ん中=r4(np.median(s2[i, :, w][p])) if p.any() else "", 両方で1以上=int((p & (s2[i, :, w] >= 1)).sum()), 全部の真ん中_前半=r4(np.median(s1[i, :, w])), 全部の真ん中_後半=r4(np.median(s2[i, :, w]))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "ways.csv"), index=False)
    print(E.to_string(index=False))
    # 地図：費用の前の1回の平均（買いの向き）
    G = []
    for i, nm in enumerate(names):
        R, n = real[nm]
        for q, tx in enumerate(("急落の後", "急騰の後")):
            z = R[:, q, 0].sum(-1).sum() / n[:, q].sum()
            f = fk[nm][:, :, q, 0].sum((-1, 1)) / fn[nm][:, :, q].sum(1)
            a, b = (R[:, q, 0][:, u].sum() for u in (slice(0, 48), slice(48, 119)))
            G.append(dict(市場=nm, いつ=tx, 値動きの平均R=r4(z, 3), でたらめの5点=r4(np.quantile(f, .05), 3), でたらめの95点=r4(np.quantile(f, .95), 3), 二〇二〇年まで="上がる" if a > 0 else "下がる", 二〇二一年から="上がる" if b > 0 else "下がる", 判定="上がる" if z > np.quantile(f, .95) else "下がる" if z < np.quantile(f, .05) else "はっきりしない"))
    G = pd.DataFrame(G)
    G.to_csv(os.path.join(OUT, "map.csv"), index=False)
    print(G.to_string(index=False))
    o = np.argsort(-s1.ravel())[:20]
    T = []
    for x in o:
        i, j, w = np.unravel_index(x, s1.shape)
        v2 = real[names[i]][0][j, (0, 0, 1, 1)[w], (3, 4, 4, 3)[w], 48:].astype(float)
        T.append(dict(市場=names[i], 向き=WAYS[w], 直近=f"{FORMS[j][0]}本", 大きさ=FORMS[j][1], 持つ=f"{FORMS[j][2]}本", 回数=int(N[i, j, w]), 前半=r4(s1[i, j, w]), 後半=r4(s2[i, j, w]), 後半_費用2倍=r4(stab(v2))))
    T = pd.DataFrame(T)
    T.to_csv(os.path.join(OUT, "top.csv"), index=False)
    print(T.to_string(index=False))
    if all(res_l["知らなかった10の市場"]):
        for i, nm in enumerate(names):
            p = s1[i] >= 1
            if new[i] and p.sum() >= 5 and np.median(s2[i][p]) >= .5:
                j, w = np.unravel_index(np.argmax(s1[i]), s1[i].shape)
                print("候補", nm, WAYS[w], FORMS[j], r4(s1[i, j, w]), r4(s2[i, j, w]))


def more():
    """後から足した確かめ（判定は変えない）：BTC の急落の後の4時間。落ち方と、その時の荒れ具合で分ける"""
    out = []
    for nm in ("BTC", "ETH"):
        M = Mk(nm)
        H = LL.hourly(nm)
        H = H[(H.t >= 1483228800 - 86400 * 40) & (H.t < 1796083200)].reset_index(drop=True)
        w = ((H.h - H.l) / H.c).rolling(4).mean().to_numpy() * 100       # 直近4時間の、1時間足の値幅の平均（%）
        assert len(w) == len(M.t) and np.allclose(H.o, M.o)
        for h in (1, 4, 24):
            for m in (.5, 1.0):
                for wt, lo, hi in (("全部", 0, 99), ("静か（値幅1.5%未満）", 0, 1.5), ("荒い（1.5〜3%）", 1.5, 3), ("とても荒い（3%以上）", 3, 99)):
                    s = M.sig(h, m, True)
                    s = s[(w[s] >= lo) & (w[s] < hi)]
                    e = M.take(s, 4)
                    g = (M.o[e + 4] / M.o[e] - 1) * 100
                    q = dict(銘柄=nm, 直近=f"{h}時間", 落ちた大きさ=f"ATRの{m}倍", その時=wt, 回数=len(e), その後4時間=r4(g.mean()) if len(e) else "", t=r4(g.mean() / g.std(ddof=1) * len(g) ** .5) if len(e) > 2 else "")
                    for tx, z in (("2020年まで", M.m[e] < 48), ("2021年から", M.m[e] >= 48)):
                        q[tx] = f"{int(z.sum())}回 {g[z].mean():+.2f}%" if z.any() else "0回"
                    out.append(q)
    D = pd.DataFrame(out)
    D.to_csv(os.path.join(OUT, "wild.csv"), index=False)
    print(D.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
