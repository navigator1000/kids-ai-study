#!/usr/bin/env python3
"""市場全体が動く日を、注文の前に見分けられるか（第65部、2026-12-24）。計画書 research/before_order.md。

使い方：python3 -I -W ignore project/tools/fo_lab.py <12銘柄の1時間足> <12時間足> <cache_bw> check|dev|test
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
D1, D12, BW, CMD = sys.argv[1:5]
sys.argv = ["x", D12, BW, "x"]
import oc_lab as OC                                                      # noqa: E402
sys.argv = ["x", BW, "x"]
import bo_lab as BL                                                      # noqa: E402

OUT = os.path.join(HERE, "..", "research", "before_order")
ALL = ["BTC", "ETH"] + OC.NEW
NAMES = {1: "BTC も ETH も5日平均の側", 2: "12銘柄の3分の2が5日平均の側", 3: "銘柄どうしのそろい具合が高い", 4: "直前の24時間に大きく動いていない", 5: "前の回で両方が同じ向きに抜けている", 6: "逆指値までが ATR の0.8倍以上", 7: "BTC の7日の動きと同じ向き", 8: "平日"}
r4 = OC.r4
IX = pd.date_range("2017-08-18", "2026-11-30 23:00", freq="h")


def load():
    G = {}
    for a in ALL:
        x = np.load(os.path.join(D1, a + ".npy"))
        d = pd.DataFrame(x[:, 1:5], index=pd.to_datetime(x[:, 0], unit="s"), columns=list("ohlc"))
        c = d.c.reindex(IX).ffill()
        G[a] = {k: d[k].reindex(IX).fillna(c.shift() if d.index[0] <= IX[0] else c.shift().where(c.shift().notna())).to_numpy() for k in "ohl"}
        G[a]["c"] = c.to_numpy()
    return G


class Win:
    """世界標準時の s 時に始まる24時間ごとの表。手がかりは、始まりの時刻までの値段と、始値だけで作る"""
    def __init__(self, G, s):
        n = (len(IX) - s) // 24
        self.t = IX[s:s + n * 24:24]
        self.d, self.s, self.n = self.t.normalize(), s, n
        self.A = {}
        for a in ALL:
            cut = {k: G[a][k][s:s + n * 24].reshape(n, 24) for k in "ohlc"}
            bad = np.isnan(cut["o"]).any(1) | np.isnan(cut["c"]).any(1)
            v = dict(o=np.where(bad, np.nan, cut["o"][:, 0]), h=np.where(bad, np.nan, cut["h"].max(1)), l=np.where(bad, np.nan, cut["l"].min(1)), c=np.where(bad, np.nan, cut["c"][:, -1]))
            v["h12"], v["l12"] = cut["h"][:, :12].max(1), cut["l"][:, :12].min(1)
            p = np.r_[np.nan, v["c"][:-1]]
            with np.errstate(all="ignore"):
                tr = np.nanmax(np.vstack([v["h"] - v["l"], np.abs(v["h"] - p), np.abs(v["l"] - p)]), 0)
            v["atr"] = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
            v["rng"] = np.r_[np.nan, (v["h"] - v["l"])[:-1]]
            v["ma5"] = pd.Series(v["c"]).rolling(5).mean().shift(1).to_numpy()
            self.A[a] = v
        z = np.stack([np.where(np.isfinite(self.A[a]["ma5"]) & np.isfinite(self.A[a]["o"]), np.sign(self.A[a]["o"] - self.A[a]["ma5"]), np.nan) for a in ALL])
        self.side1 = np.where(z[0] == z[1], z[0], 0)                     # BTC と ETH がそろっている向き
        k = np.isfinite(z).sum(0)
        up = (z > 0).sum(0) / np.maximum(k, 1)
        self.side2 = np.where(up >= 2 / 3, 1, np.where(up <= 1 / 3, -1, 0))
        r = np.stack([np.diff(np.log(G[a]["c"]), prepend=np.nan) for a in ALL])
        co = np.full(n, np.nan)
        for i in range(n):
            e = s + 24 * i
            if e < 241:
                continue
            x = r[:, e - 240:e]
            x = x[np.isfinite(x).all(1)]
            q = np.corrcoef(x)
            co[i] = (np.nansum(q) - len(x)) / (len(x) * (len(x) - 1))
        self.co = co
        self.g3 = co > pd.Series(co).rolling(365, min_periods=120).median().to_numpy()
        mv = [np.abs(self.A[a]["o"] - np.r_[np.nan, self.A[a]["o"][:-1]]) / self.A[a]["atr"] for a in ("BTC", "ETH")]
        with np.errstate(invalid="ignore"):
            self.g4 = (mv[0] < 1) & (mv[1] < 1)
        o = self.A["BTC"]["o"]
        self.side7 = np.sign(o - np.r_[np.full(7, np.nan), o[:-7]])
        self.g8 = np.asarray((self.t + pd.Timedelta(hours=9)).dayofweek < 5)


def good(W, P, side, k, prev):
    """手がかり1〜5・7・8 の良い側（日ごと）と、6（銘柄ごとの線の遠さ）。side・k は日ごとの設定、prev は前の回が抜けた向き"""
    with np.errstate(invalid="ignore"):
        g = {1: W.side1 == side, 2: W.side2 == side, 3: W.g3, 4: W.g4, 5: prev == side, 7: W.side7 == side, 8: W.g8}
        far = {a: k * W.A[a]["rng"] / W.A[a]["atr"] >= .8 for a in ALL}
    return g, far


def prev_side(F, W, V, pk):
    """前の回（12時間前に始まった V の回）で、BTC と ETH の両方が始めの12時間に抜けた向き。F は日足の材料、pk は前の回の日ごとの設定"""
    n = W.n
    j = np.arange(n) if W.s >= 12 else np.arange(n) - 1                  # 前の回の番号
    out = np.zeros(n)
    hit = []
    for a in ("BTC", "ETH"):
        z = np.zeros(V.n)
        for st in {q for q in pk if q is not None}:
            ok = np.array([q == st for q in pk])
            h, g = OC.hits(dict(F[a]), *st)
            v = V.A[a]
            with np.errstate(invalid="ignore"):
                q = (v["h12"] >= g) if st[2] > 0 else (v["l12"] <= g)
            z[ok & h & q] = st[2]
        hit.append(z)
    b = np.where(hit[0] == hit[1], hit[0], 0)
    m = (j >= 0) & (j < V.n)
    out[m] = b[j[m]]
    return out


def daily(W, a):
    v = W.A[a]
    q = pd.DataFrame(dict(open=v["o"], high=v["h"], low=v["l"], close=v["c"]), index=W.d)
    return q


def base():
    """第1段の材料：10銘柄の取引と、手がかりごとの良い側"""
    G, P = load(), OC.settings()
    W = {h: Win(G, h) for h in (0, 12)}
    F = {}
    for h in (0, 12):
        for a in ALL:
            q = daily(W[h], a)
            F[a, h] = OC.feats(q[q.open.notna()])
            if a in ("BTC", "ETH"):
                assert len(F[a, h]["o"]) == W[h].n
    st = {h: [None] * W[h].n for h in (0, 12)}
    for h in (0, 12):
        t = {q.年: (q.線, q.平均, q.向き, q.日) for q in P[P.回 == h].itertuples()}
        st[h] = [t.get(y) for y in W[h].d.year]
    gs = {}
    for h in (0, 12):
        o = 12 - h
        pv = prev_side({a: F[a, o] for a in ("BTC", "ETH")}, W[h], W[o], st[o])
        side = np.array([q[2] if q else 0 for q in st[h]])
        k = np.array([q[0] if q else np.nan for q in st[h]])
        gs[h] = good(W[h], P, side, k, pv)
    return G, P, W, F, st, gs


def trades(P, F, gs, W):
    f0 = {a: OC.first(F, a) for a in OC.NEW}
    T = pd.concat([x[x.m >= f0[a]] for a in OC.NEW for x in [OC.rows(a, P, F)]], ignore_index=True)
    pos = {h: pd.Series(np.arange(W[h].n), index=W[h].d) for h in (0, 12)}
    T["i"] = [pos[h][d] for d, h in zip(T.d, T.回)]
    for f in NAMES:
        T[f"g{f}"] = [bool(gs[h][1][a][i]) if f == 6 else bool(gs[h][0][f][i]) for a, h, i in zip(T.coin, T.回, T.i)]
    return T


def check():
    G, P, W, F, st, gs = base()
    T = trades(P, F, gs, W)
    F2 = OC.load(["BTC", "ETH"] + OC.NEW)
    f0 = {a: OC.first(F2, a) for a in OC.NEW}
    T2 = pd.concat([x[x.m >= f0[a]] for a in OC.NEW for x in [OC.rows(a, P, F2)]], ignore_index=True)
    a, b = (x.set_index(["coin", "d", "回"]).gross for x in (T, T2))
    j = a.index.intersection(b.index)
    print("1時間足から作った取引", len(T), "　第62部（12時間足）", len(T2), "　同じ取引", len(j), "　成績の差の最大", r4((a[j] - b[j]).abs().max(), 4), "　差が0.001を超える数", int(((a[j] - b[j]).abs() > .001).sum()))
    assert len(j) > .995 * len(T2)
    # 手がかりを、素直な書き方で数え直す。注文の後の値段は、全部でたらめに変えておく
    rng, bad, n = np.random.default_rng(3), {f: 0 for f in NAMES}, 0
    for _ in range(120):
        h = int(rng.choice([0, 12]))
        i = int(rng.integers(600, W[h].n))
        e = h + 24 * i
        g2 = {a: {k: G[a][k].copy() for k in "ohlc"} for a in ALL}
        for a in ALL:
            op = g2[a]["o"][e]
            for k in "ohlc":
                g2[a][k][e:] = np.nan if np.isnan(op) else op * rng.uniform(.5, 1.5, len(IX) - e)
            g2[a]["o"][e] = op
        day = lambda a, j: (g2[a]["o"][e - 24 * j], g2[a]["h"][e - 24 * j:e - 24 * j + 24].max(), g2[a]["l"][e - 24 * j:e - 24 * j + 24].min(), g2[a]["c"][e - 24 * j + 23])      # noqa: E731,B023
        k, nn, sd, v = st[h][i]

        def atr(a, j0=0):
            x = []
            for j in range(1, 15):
                o, hi, lo, c = day(a, j + j0)
                p = day(a, j + 1 + j0)[3]
                x.append(max(hi, p) - min(lo, p))
            return float(np.mean(x))
        live = [a for a in ALL if np.isfinite(g2[a]["o"][e - 24 * 5]) and np.isfinite(g2[a]["c"][e - 24 * 5])]
        sg = {a: np.sign(g2[a]["o"][e] - np.mean([day(a, j)[3] for j in range(1, 6)])) for a in live}
        up = sum(x > 0 for x in sg.values()) / len(sg)
        want = {1: sg["BTC"] == sg["ETH"] == sd, 2: (up >= 2 / 3) if sd > 0 else (up <= 1 / 3)}
        cs = [np.diff(np.log(g2[a]["c"][e - 241:e])) for a in ALL if np.isfinite(g2[a]["c"][e - 241:e]).all()]
        q = [np.corrcoef(cs[x], cs[y])[0, 1] for x in range(len(cs)) for y in range(x)]
        assert abs(np.mean(q) - W[h].co[i]) < 1e-9
        want[3] = np.mean(q) > np.median(W[h].co[max(0, i - 364):i + 1][np.isfinite(W[h].co[max(0, i - 364):i + 1])])
        want[4] = all(abs(g2[a]["o"][e] - g2[a]["o"][e - 24]) / atr(a) < 1 for a in ("BTC", "ETH"))
        want[7] = np.sign(g2["BTC"]["o"][e] - g2["BTC"]["o"][e - 168]) == sd
        want[8] = (IX[e] + pd.Timedelta(hours=9)).strftime("%a") not in ("Sat", "Sun")
        # 5：前の回
        o2 = 12 - h
        e2 = e - 12
        i2 = (e2 - o2) // 24
        s2 = st[o2][i2]
        both = []
        for a in ("BTC", "ETH"):
            f = F[a, o2]
            med = f["med"][i2]
            op = g2[a]["o"][e2]
            hs = [g2[a]["h"][e2 - 24 * j:e2 - 24 * j + 24].max() for j in range(0, 16)]
            ls = [g2[a]["l"][e2 - 24 * j:e2 - 24 * j + 24].min() for j in range(0, 16)]
            c2 = [g2[a]["c"][e2 - 24 * j + 23] for j in range(0, 16)]
            at = np.mean([max(hs[j], c2[j + 1]) - min(ls[j], c2[j + 1]) for j in range(1, 15)])
            ok = True
            if s2[1]:
                ma = np.mean([g2[a]["c"][e2 - 24 * j + 23] for j in range(1, s2[1] + 1)])
                ok &= s2[2] * (op - ma) > 1e-9 * op
            if s2[3] == "静か":
                ok &= at / op <= med
            g = op + s2[2] * s2[0] * (hs[1] - ls[1])
            x = g2[a]["h"][e2:e].max() >= g if s2[2] > 0 else g2[a]["l"][e2:e].min() <= g
            both.append(ok and x)
        want[5] = all(both) and s2[2] == sd
        for f, w in want.items():
            bad[f] += bool(w) != bool(gs[h][0][f][i])
        for a in live:
            o, hi, lo, c = day(a, 1)
            if np.isfinite(g2[a]["o"][e - 24 * 16]):
                bad[6] += (k * (hi - lo) / atr(a) >= .8) != bool(gs[h][1][a][i])
        n += 1
    print("手がかりの数え直し", n, "回ずつ（注文の後の値段は、でたらめに変えた）、違い", bad)
    assert not any(bad.values())
    for f in NAMES:
        z = T[f"g{f}"]
        print(f, NAMES[f], "　良い側の取引", int(z.sum()), "悪い側", int((~z).sum()))


def split(T, f):
    z = T.groupby(["d", "回", f"g{f}"]).gross.mean().reset_index()
    a, b = z[z[f"g{f}"]].gross, z[~z[f"g{f}"]].gross
    if len(a) < 5 or len(b) < 5:
        return np.nan, np.nan
    return a.mean() - b.mean(), (a.mean() - b.mean()) / (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** .5


def dev():
    os.makedirs(OUT, exist_ok=True)
    G, P, W, F, st, gs = base()
    T = trades(P, F, gs, W)
    y = T.d.dt.year
    rows = []
    for f, nm in NAMES.items():
        z = T[f"g{f}"]
        d, t = split(T, f)
        d1, t1 = split(T[y <= 2022], f)
        d2, t2 = split(T[y >= 2023], f)
        rows.append(dict(番号=f, 手がかり=nm, 良い側の回数=int(z.sum()), 良い側R=r4(T[z].gross.mean(), 3), 悪い側の回数=int((~z).sum()), 悪い側R=r4(T[~z].gross.mean(), 3), 日ごとの差=r4(d, 3), t=r4(t), 二〇二二年まで=f"{d1:+.3f}（t {t1:.1f}）", 二〇二三年から=f"{d2:+.3f}（t {t2:.1f}）", 残った="○" if d1 > 0 and d2 > 0 and t >= 3 else "×"))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "dev.csv"), index=False)
    print("10銘柄の取引", len(T), "　費用の前の平均", r4(T.gross.mean(), 3))
    print(D.to_string(index=False))


def test():
    """第2段：残った手がかりだけ"""
    D = pd.read_csv(os.path.join(OUT, "dev.csv"))
    keep = [int(x) for x in D[D.残った == "○"].番号]
    if not keep:
        print("残った手がかりがないので、第2段はしない")
        return
    G = load()
    WW = {s: Win(G, s) for s in range(24)}
    FF = {(a, s): OC.feats(daily(WW[s], a)) for a in ("BTC", "ETH") for s in range(24)}
    out, first = [], {}
    for h in range(12):
        PP = BL.pair(h)
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in PP.items()}
            m0 = max(BL.M0, max(p[0][0] for p in pk.values()))
            q = dict(始まり=h, 選び直し=r + 1)
            Ts = []
            for s, (DD, _) in PP.items():
                T = BL.legs(DD, pk[s], "元")
                W, o = WW[s], (s + 12) % 24
                m = np.asarray((W.d.year - 2017) * 12 + W.d.month - 1)
                mo = np.asarray((WW[o].d.year - 2017) * 12 + WW[o].d.month - 1)
                pick = lambda M, p: [next((x for b0, b1, x in p if b0 <= u < b1), None) for u in M]      # noqa: E731
                sts = pick(m, pk[s])
                pv = prev_side({a: FF[a, o] for a in ("BTC", "ETH")}, W, WW[o], pick(mo, pk[o]))
                side = np.array([x[2] if x else 0 for x in sts])
                k = np.array([x[0] if x else np.nan for x in sts])
                g, far = good(W, None, side, k, pv)
                for f in keep:
                    T[f"g{f}"] = [bool(far[a][i]) if f == 6 else bool(g[f][i]) for a, i in zip(T.coin, T.i)]
                Ts.append(T)
            T = pd.concat(Ts)
            T = T[T.m >= BL.M0]
            for nm, z in [("元", T)] + [(f"{f}", T[T[f"g{f}"]]) for f in keep]:
                v = BL.months(z)
                q.update({nm: BL.stab(v[m0:]), nm + "_2021": BL.stab(v[48:]), nm + "_年": 24 * v[m0:].mean(), nm + "_回": len(z)})
            if h == 0 and r == 0:
                first = T
            out.append(q)
    O = pd.DataFrame(out)
    O.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = O.median(numeric_only=True)
    rng = np.random.default_rng(65)
    M = [dict(形="元の形", 真ん中=r4(md["元"]), 二〇二一年から=r4(md["元_2021"]), 一年パーセント=r4(md["元_年"], 1), 取引=int(md["元_回"]))]
    for f in keep:
        nm = str(f)
        z = first[f"g{f}"].to_numpy()
        key = first.groupby(["d", "s"], sort=False).ngroup().to_numpy()
        sh = 1 - z.mean()
        w0 = (first.net * .25).to_numpy()
        fk = []
        for _ in range(1000):
            off = rng.random(key.max() + 1) < sh
            v = np.bincount(first.m, w0 * ~off[key], BL.NM)[BL.M0:]
            fk.append(BL.stab(v))
        real = BL.stab(BL.months(first[z])[BL.M0:])
        up = int((O[nm] > O["元"]).sum())
        l = [md[nm] - md["元"] >= .1 and up >= 100, md[nm + "_2021"] > md["元_2021"], md[nm + "_年"] >= .9 * md["元_年"], real > np.quantile(fk, .95)]
        M.append(dict(形=NAMES[f], 真ん中=r4(md[nm]), 二〇二一年から=r4(md[nm + "_2021"]), 一年パーセント=r4(md[nm + "_年"], 1), 取引=int(md[nm + "_回"]), 上がった通り=up, 九時21時の1月=r4(real), くじの真ん中と95点=f"{np.median(fk):.2f}・{np.quantile(fk, .95):.2f}", 線="".join("○" if x else "×" for x in l)))
    M = pd.DataFrame(M)
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(M.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, dev=dev, test=test)[CMD]()
