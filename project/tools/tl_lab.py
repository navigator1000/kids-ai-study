#!/usr/bin/env python3
"""2027年3月1日に株価の刻みが変わっても、夜の株・昼の株は残るか（第259部、2026-12-27）。計画書 research/tick_2027.md。

使い方
  python3 -I -W ignore project/tools/tl_lab.py round <値段の置き場> <丸めた値段の置き場>                         当時の株価を、表C の刻みに丸める
  python3 -I -W ignore project/tools/tl_lab.py score <値段の置き場> <夜の式> <昼の式> <最初の日> <最後の日> <書く npz>   点数と成績を貯める（式は npz か joblib）
  python3 -I -W ignore project/tools/tl_lab.py judge <昔の npz> <いまの npz> <丸めた npz>                         線1〜5と参考の表
"""
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"                                   # 木の計算が、分かれた処理の中で待ち合って止まるのを防ぐ
import numpy as np                                                       # noqa: E402
import pandas as pd                                                      # noqa: E402

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "tick_2027")
NEW_C = [(100, .1), (500, .5), (1000, 1), (2000, 2), (5000, 5)]          # 表C（5,000円までしか分からないので、その上はいまのまま）
E9 = 1 + 1e-6


def rounding():
    """始値・高値・安値・終値を、当時の値段に戻してから表C の刻みに丸める。順番（安値≦始値・終値≦高値）は丸めても変わらない"""
    src, dst = ARG
    os.makedirs(dst, exist_ok=True)
    n = moved = 0
    for f in sorted(os.listdir(src)):
        z = dict(np.load(os.path.join(src, f)))
        fac = np.ones(len(z["t"]))
        for d, r in z["p"]:
            fac[z["t"] < d] *= r
        v = z["v"].copy()
        for a in range(4):
            p = np.round(v[a] * fac, 2)
            w = np.full(len(p), np.nan)
            for top, s in reversed(NEW_C):
                w[p <= top] = s
            q = np.where(np.isfinite(w), np.round(p / w) * w, p)
            if a == 3:
                k = (p > 1000) & (p <= 3000)
                n, moved = n + k.sum(), moved + (np.abs(q - p) > .01)[k].sum()
            v[a] = q / fac
        z["v"] = v
        np.savez(os.path.join(dst, f), **z)
    print(f"丸めた。1,000〜3,000円の終値 {n:,} 本のうち、値段が動いたもの {100 * moved / n:.1f}%　{time.time() - T0:.0f}秒")


def line(e):
    """e−1 行目の引けまでの売買代金の順位。501〜2000位の銘柄（recount_mix.group・form_e_list.circle と同じ決まり）"""
    enough = (np.isfinite(C.night[e - 240:e]).sum(0) >= 200) & (np.isfinite(C.noon[e - 240:e]).sum(0) >= 200)
    v = C.turn[e - 60:e]
    k = np.isfinite(v).sum(0)
    size = np.where(enough & (k >= 50), np.nansum(v, 0) / np.maximum(k, 1), -1)
    t = np.nan_to_num(C.tick[e - 1])
    return np.array([j for j in np.argsort(-size, kind="stable")[:4500] if size[j] > 0 and 0 < t[j] <= .01][500:2000], int)


def rough(e):
    """いま刻みが粗い組：同じ順位の中で、刻みが値段の0.1%を超え0.2%以下（本番の範囲から外している銘柄）"""
    j = line(e)
    t = C.tick[e - 1, j]
    return j[(t > .001 * E9) & (t <= .002 * E9) & (np.nan_to_num(C.yen[e - 1, j], nan=1e9) <= 16_875)]


def predict(m, X):
    return m["tree"].predict(X) if "tree" in m else Y.E.trees(m, X)


def marks(days):
    out, pos = [], Y.E.pos
    for i in days:
        o = [i]
        j2 = rough(i)
        for j in (C.group(i), j2[np.isfinite(C.night[i, j2])]):
            if len(j) < 50:
                o.append(None)
                continue
            X = Y.L.numbers(i, j)[0].astype(np.float32)
            o.append((j, (pos(X @ ZN["w"]) + pos(predict(ZN, X))) / 2))
        q, kind = Y.D.circle(i)
        X = Y.D.numbers(i, q)[0].astype(np.float32)
        a, b = X @ ZD["w"], predict(ZD, X)
        for k in (np.flatnonzero(kind == 0), np.flatnonzero(np.isin(q, rough(i + 1)))):
            o.append((q[k], (pos(a[k]) + pos(b[k])) / 2) if len(k) >= 50 else None)
        out.append(o)
    return out


def load(p):
    if p.endswith(".joblib"):
        import joblib
        return joblib.load(p)
    return dict(np.load(p))


def after(e):
    """e の引けで買い、次に寄った日の寄りで売る（10行たっても寄らなければ0）"""
    g = C.night[e + 1].copy()
    for x in range(e + 2, min(e + 11, len(C.day))):
        m = ~np.isfinite(g)
        g[m] = C.night[x][m]
    return np.where(np.isfinite(g), g, 0.0)


def score():
    global Y, C, ZN, ZD
    import multiprocessing as mp
    d, zn, zd, first, last, out = ARG
    sys.argv = ["x", "run", d, "none", "none"]
    import sy_lab as Y                                                   # noqa: E402
    start = "2000-01-01" if first < "2009" else "2009-06-01"
    Y.ready(200, start)
    C, ZN, ZD = Y.C, load(zn), load(zd)
    print(f"用意 {time.time() - T0:.0f}秒", C.shape, flush=True)
    bz = [int(b) for b in C.business]
    lo, hi = int(np.searchsorted(C.date[bz], np.datetime64(first))) - 4, int(np.searchsorted(C.date[bz], np.datetime64(last), side="right"))
    use = bz[max(lo, 0):hi]
    with mp.get_context("fork").Pool(4) as p:
        R = {o[0]: o[1:] for q in p.map(marks, [use[k::16] for k in range(16)], chunksize=1) for o in q}
    print(f"点数 {time.time() - T0:.0f}秒", flush=True)
    n = len(use)
    S = {k: np.full((n, len(C.code)), np.nan, np.float32) for k in ("夜内", "夜粗", "昼内", "昼粗")}
    for k, i in enumerate(use):
        for a, b in zip(S, R[i]):
            if b is not None:
                S[a][k, b[0]] = b[1]
    N, X, P, W, day = np.full((n, len(C.code)), np.nan, np.float32), np.full((n, len(C.code)), np.nan, np.float32), np.zeros((n, len(C.code)), np.int8), np.full((n, len(C.code)), np.nan, np.float32), [""] * n
    for k in range(3, n):
        i, e = use[k], C.later.get(use[k])                               # i：計算した日の夕方、e：買う日
        if e is None or e + 1 >= len(C.day) or C.later.get(e) is None or not (np.datetime64(first) <= C.date[e] <= np.datetime64(last)):
            continue
        day[k] = str(C.date[e])
        N[k], X[k], W[k] = after(e), C.noon[e], C.yen[i]
        opened = np.isfinite(C.night[e])                                 # 朝に寄らなかった銘柄は買わない
        a, b = Y.E.circle(i + 1), rough(i + 1)
        P[k, a[opened[a]]] = 1
        P[k, b[opened[b]]] = 2
    np.savez(out, day=np.array(day), code=np.array(C.code), N=N, X=X, P=P, W=W, **S)
    print(f"書いた {out}　{time.time() - T0:.0f}秒")


def two(a):
    """直前2営業日の点数の平均（1日しか無ければその日）"""
    b = np.vstack([np.full(a.shape[1], np.nan), a[:-1]])
    c = np.isfinite(a).astype(int) + np.isfinite(b)
    return np.where(c > 0, (np.nan_to_num(a) + np.nan_to_num(b)) / np.maximum(c, 1), np.nan)


def power(z, r, s, pool, top, w=None):
    """1日ごとの選ぶ力（％）。r：成績、s：点数、pool：その日の組（行ごとの真偽の表）、top：銘柄の数か割合"""
    o, m, g = [], [], []
    for k in range(len(r)):
        if not z["day"][k]:
            continue
        j = np.flatnonzero(pool[k] & np.isfinite(r[k]))
        if len(j) < 30:
            continue
        v = np.where(np.isfinite(s[k, j]), s[k, j], -9)
        n = max(5, int(round(top * len(j)))) if top < 1 else top
        q = j[np.argsort(-v, kind="stable")[:n]]
        o.append(100 * (r[k, q].mean() - r[k, j].mean()))
        m.append(z["day"][k])
        g.append(len(j))
    return pd.Series(o, index=m, dtype=float), np.median(g) if g else 0


def t_(v):
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def judge():
    os.makedirs(OUT, exist_ok=True)
    old, now, rnd = (np.load(p) for p in ARG)
    old, now, rnd = ({k: z[k] for k in z.files} for z in (old, now, rnd))
    rows = []

    def add(name, z, r, s, pool, top):
        v, g = power(z, z[r], s, pool, top)
        rows.append(dict(確かめ=name, 日=len(v), 組の銘柄=int(g), 選ぶ力=v.mean(), t=t_(v), プラスの年=f"{(v.groupby(v.index.str[:4]).mean() > 0).sum()}/{v.index.str[:4].nunique()}"))
        return v
    U, B = [], {"1,000〜2,000円": (1000, 2000), "2,000〜3,000円": (2000.01, 3000)}
    K = {}
    for era, z in (("2002〜2007年", old), ("2019〜2026年", now)):
        sn, sd = two(z["夜内"]), z["昼内"]
        for nm, (a, b) in B.items():
            w = (z["W"] >= a) & (z["W"] <= b)
            K[era, "夜", nm] = add(f"{era} 夜 {nm} 上位2割", z, "N", sn, w & (z["P"] == 1), .2)
            K[era, "昼", nm] = add(f"{era} 昼 {nm} 上位2割", z, "X", sd, w & np.isfinite(sd), .2)
    a, b = B
    for n, (leg, tmin) in enumerate((("夜", 3), ("昼", 2)), 1):
        hi, lo = K["2002〜2007年", leg, b], K["2002〜2007年", leg, a]
        U.append((f"{n}. 5円刻みの時代の2,000〜3,000円の株で、{leg}の選ぶ力が t {tmin}以上、1円刻みの株の半分以上", hi.mean() > 0 and t_(hi) >= tmin and hi.mean() >= .5 * lo.mean(),
                  f"{hi.mean():+.3f}%（t {t_(hi):.1f}）、1,000〜2,000円は {lo.mean():+.3f}%（t {t_(lo):.1f}）、比 {hi.mean() / lo.mean():.2f}"))
    G = {}
    for leg, r in (("夜", "N"), ("昼", "X")):
        for nm, tag in (("いまの範囲", "内"), ("刻みが粗い株", "粗")):
            s = two(now[leg + tag]) if leg == "夜" else now[leg + tag]
            pool = now["P"] == (1 if tag == "内" else 2) if leg == "夜" else np.isfinite(s)
            for top in (5, 10, 50, .2):
                G[leg, tag, top] = add(f"2019〜2026年 {leg} {nm} 上位{top if top >= 1 else '2割'}", now, r, s, pool, top)
    for n, (leg, tmin) in enumerate((("夜", 3), ("昼", 2)), 3):
        x, y = G[leg, "粗", 10], G[leg, "内", 10]
        U.append((f"{n}. いま刻みが粗い株だけの中で、{leg}の上位10銘柄の選ぶ力が t {tmin}以上、いまの範囲の半分以上", x.mean() > 0 and t_(x) >= tmin and x.mean() >= .5 * y.mean(),
                  f"{x.mean():+.3f}%（t {t_(x):.1f}）、いまの範囲 {y.mean():+.3f}%（t {t_(y):.1f}）、比 {x.mean() / y.mean():.2f}"))
    assert np.array_equal(now["code"], rnd["code"]) and np.array_equal(now["day"], rnd["day"])
    ok, txt, H = True, [], {}
    for leg, r in (("夜", "N"), ("昼", "X")):
        s0, s1 = (two(z[leg + "内"]) if leg == "夜" else z[leg + "内"] for z in (now, rnd))
        p1 = rnd["P"] == 1 if leg == "夜" else np.isfinite(s1)
        for top in (5, 10):
            x = add(f"2019〜2026年 {leg} 表C に丸めて選び、本当の値段で数える 上位{top}", now, r, s1, p1, top)
            H[leg, top] = x
            q = add(f"2019〜2026年 {leg} 表C に丸めて選び、丸めた値段で数える 上位{top}", rnd, r, s1, p1, top)
            H[leg, top, "丸"] = q
        x, y = H[leg, 10], G[leg, "内", 10]
        ok &= x.mean() >= .8 * y.mean()
        same = []
        p0 = now["P"] == 1 if leg == "夜" else np.isfinite(s0)
        for k in range(len(s0)):
            if now["day"][k]:
                c0, c1 = (np.argsort(-np.where(p[k] & np.isfinite(s[k]), s[k], -9), kind="stable")[:10] for p, s in ((p0, s0), (p1, s1)))
                same.append(len(np.intersect1d(c0, c1)))
        txt.append(f"{leg} {x.mean():+.3f}%（丸めない時 {y.mean():+.3f}%、比 {x.mean() / y.mean():.2f}、同じ銘柄は10のうち平均{np.mean(same):.1f}）")
    U.append(("5. 値段を表C に丸めて選び直しても、上位10銘柄の選ぶ力が夜も昼も80%以上", ok, "、".join(txt)))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "power.csv"), index=False)
    print(T.round(3).to_string(index=False))
    Q = pd.DataFrame({f"{e} {l} {n}": v.groupby(v.index.str[:4]).mean() for (e, l, n), v in K.items()})
    Q.round(4).to_csv(os.path.join(OUT, "bands_by_year.csv"))
    Q = pd.DataFrame({f"{l} {'いまの範囲' if t == '内' else '刻みが粗い株'} 上位{n if n >= 1 else '2割'}": v.groupby(v.index.str[:4]).mean() for (l, t, n), v in G.items() if n in (10, .2)})
    Q.round(4).to_csv(os.path.join(OUT, "rough_by_year.csv"))
    print(Q.round(3).to_string())
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in U:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(round=rounding, score=score, judge=judge)[CMD]()
