#!/usr/bin/env python3
"""上場したばかりの株を、夜だけ持つ（第145部、2026-12-25）。計画書 research/new_list.md。

使い方
  python3 -I -W ignore project/tools/nz_lab.py look|run <kn の npz> <sv の npz> <kw の npz> <銘柄ごとの npz の置き場> <英字付きコードの npz の置き場>
    look：2018年までの数字だけ（探す段階）、run：2019年からの確かめ
"""
import collections
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import ns_lab as Q                                                       # noqa: E402
F, W, K, stab, r4, HOLD = Q.F, Q.W, Q.K, Q.stab, Q.r4, Q.HOLD
OUT = os.path.join(HERE, "..", "research", "new_list")
POT, SLOT, VOL, CAP = 450_000, 3, 100_000, .84
FROM, TO = (1, 2), (5, 10, 20, 40, 60, 120)
D0 = lambda s: int(np.datetime64(s).astype("datetime64[D]").astype(int))   # noqa: E731


def stock(path):
    q = np.load(path)
    if str(q["kind"]) != "EQUITY" or re.search(r"REIT|Investment Corp", str(q["name"])):
        return None
    t, v, f = q["t"].astype(int), q["v"], np.ones(len(q["t"]))
    if not len(t) or t[0] < D0("2008-07-01"):
        return None
    for d, r in q["p"]:
        f[t < d] *= r
    o, h, cl = (np.round(v[i] * f, 2) for i in (0, 1, 3))
    vol = v[4] / f
    ok = np.isfinite(o) & np.isfinite(cl) & (o > 0) & (cl > 0) & (vol > 0)
    t, o, cl, vol, f, adjo, adjc = t[ok], o[ok], cl[ok], vol[ok], f[ok], v[0][ok], v[3][ok]
    if len(t) < 2:
        return None
    pc = np.r_[o[0], cl[:-1]]                                            # 上場日の制限は、最初の値段から
    pc[1:][f[1:] != f[:-1]] = np.nan
    w = W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(pc, nan=1), side="right")]
    tk = W.TICK_W[np.searchsorted(W.TICK_T, cl, side="left")].astype(float)
    up, dn = cl >= pc + w - .6, cl <= pc - w + .6
    lock = np.r_[False, (up | dn)[:-1]]
    err = ~lock & ((o > pc + w + 1.5 * tk) | (o < pc - w - 1.5 * tk))
    err[0] = False
    night = np.r_[adjo[1:] / adjc[:-1] - 1, np.nan]                      # i 日目の引けで買い、次に値段が付いた日の寄りで売る
    bad = np.r_[err[1:], True] | (np.abs(night) > .5)
    night[bad] = np.nan
    day = adjc / adjo - 1
    return dict(t=t, y=cl, tk=tk, vol=vol, up=up, night=night, day=np.where(np.abs(day) > .6, np.nan, day), out=np.r_[t[1:], t[-1] + 1], age=np.arange(1, len(t) + 1), first=int(t[0]))


def load(last=None):
    """last（日付の番号）より前に終わる夜だけを残す"""
    L = {}
    for d in ARG[3:5]:
        for f in sorted(os.listdir(d)):
            if not f.endswith(".npz") or (f[:4].isdigit() and int(f[:4]) in K.REIT):
                continue
            s = stock(os.path.join(d, f))
            if s and (last is None or s["first"] < last):
                L[f[:-4]] = s
    n = collections.Counter(s["first"] for s in L.values())
    L = {c: s for c, s in L.items() if n[s["first"]] < 10}
    if last:
        for s in L.values():
            s["night"][s["out"] >= last] = np.nan
            s["day"][s["t"] >= last] = np.nan
    return L


def table(L):
    """銘柄×日を1つの表に（上場から250日目まで）"""
    P = [pd.DataFrame(dict(code=c, t=s["t"], out=s["out"], age=s["age"], y=s["y"], tk=s["tk"], vol=s["vol"], up=s["up"], night=s["night"], day=s["day"]))[:250] for c, s in L.items()]
    return pd.concat(P, ignore_index=True)


def play(T, a, b, times=0.0, book=None):
    """上場が新しい順に100株ずつ、45万円まで、最大3つ。売る日ごとの円"""
    X = T[(T.age >= a) & (T.age <= b) & ~T.up & (T.vol >= VOL) & np.isfinite(T.night) & (T.y * 100 <= POT)].sort_values(["t", "age", "vol"], ascending=[True, True, False])
    r = collections.defaultdict(float)
    for t, g in X.groupby("t", sort=True):
        left, n = POT, 0
        for y, z, o, tk, c, age in zip(g.y, g.night, g.out, g.tk, g.code, g.age):
            if n < SLOT and y * 100 <= left:
                r[o] += 100 * (y * z - times * tk)
                left, n = left - y * 100, n + 1
                if book is not None:
                    book.append((t, o, c, age, y, z, tk))
    return pd.Series(r).sort_index()


def monthly(r):
    m = r.index.to_numpy().astype("datetime64[D]").astype("datetime64[M]").astype(int) - (2009 - 1970) * 12
    k = (m >= 0) & (m < 216)
    return np.bincount(m[k], r.to_numpy()[k], 216)


def tval(v):
    v = np.asarray(v)[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5) if len(v) > 2 else np.nan


AGE = [1, 2, 3, 6, 11, 21, 41, 61, 121, 251]


def ages(T):
    X = T[(T.vol >= VOL) & ~T.up & np.isfinite(T.night)]
    g = X.groupby(pd.cut(X.age, AGE, right=False), observed=True)
    A = pd.DataFrame(dict(銘柄と夜の数=g.size(), 夜の平均=100 * g.night.mean(), 夜のt=g.night.apply(tval), 夜の真ん中=100 * g.night.median(), ばらつき=100 * g.night.std(), 昼の平均=100 * g.day.mean(), 一ティック=g.apply(lambda q: 100 * (q.tk / q.y).mean()), 値段の真ん中=g.y.median(), 出来高の真ん中=g.vol.median(), 千五百円以下=g.y.apply(lambda q: 100 * (q <= 1500).mean())))
    A.index = [f"{int(i.left)}〜{int(i.right) - 1}日目" for i in A.index]
    return A


def grid(T, a, b):
    rows = []
    for x in FROM:
        for y in TO:
            m0, m1 = monthly(play(T, x, y))[a:b], monthly(play(T, x, y, 1.0))[a:b]
            rows.append(dict(買い始め=x, 買い終わり=y, 安定度_費用なし=stab(m0), 安定度_1ティック=stab(m1), 一年の円_1ティック=m1.mean() * 12))
    return pd.DataFrame(rows)


def look():
    os.makedirs(OUT, exist_ok=True)
    last = D0("2019-01-01")
    L = load(last)
    T = table(L)
    n = collections.Counter(int(str(np.datetime64(s["first"], "D"))[:4]) for s in L.values())
    print("上場した銘柄の数（年ごと）", dict(sorted(n.items())))
    A = ages(T[T.t >= D0("2010-01-01")])
    A.round(3).to_csv(os.path.join(OUT, "ages_2010_2018.csv"), index_label="上場から")
    print(A.round(2).to_string())
    B = grid(T, 12, 120)
    B.round(3).to_csv(os.path.join(OUT, "grid_2010_2018.csv"), index=False)
    print(B.round(2).to_string(index=False))
    b = B.loc[B.安定度_1ティック.idxmax()]
    m = monthly(play(T, int(b.買い始め), int(b.買い終わり), 1.0))
    print("選んだ形：", int(b.買い始め), "日目の引けから", int(b.買い終わり), "日目の引けまで。年ごとの円", [int(round(m[12 * y:12 * y + 12].sum(), -2)) for y in range(1, 10)])


def run():
    os.makedirs(OUT, exist_ok=True)
    L = load()
    T = table(L)
    B = pd.read_csv(os.path.join(OUT, "grid_2010_2018.csv"))
    b = B.loc[B.安定度_1ティック.idxmax()]
    a0, b0 = int(b.買い始め), int(b.買い終わり)
    n = collections.Counter(int(str(np.datetime64(s["first"], "D"))[:4]) for s in L.values())
    print("上場した銘柄の数（年ごと）", dict(sorted(n.items())), "\n決めた形：", a0, "日目の引けから", b0, "日目の引けまで")
    S19, E = D0("2019-01-01"), D0("2026-12-01")
    A = ages(T[(T.t >= S19) & (T.t < E)])
    A.round(3).to_csv(os.path.join(OUT, "ages_2019.csv"), index_label="上場から")
    print(A.round(2).to_string())
    bk = []
    m0, m1, m2 = (monthly(play(T, a0, b0, f, bk if f == 0 else None)) for f in (0.0, 1.0, 2.0))
    U = pd.DataFrame(bk, columns=["t", "out", "code", "age", "y", "z", "tk"])
    U["net"] = U.z - U.tk / U.y
    new, one = U[(U.out >= S19) & (U.out < E)], lambda q: q.groupby("t").net.mean()   # noqa: E731
    s = {f: (stab(m[120:215]), stab(m[144:180]), stab(m[180:215]), stab(m[173:215]), stab(m[12:120])) for f, m in ((0, m0), (1, m1), (2, m2))}
    print(pd.DataFrame(s, index=["2019年から", "2021〜23年", "2024〜26年", "1位と同じ窓", "2010〜18年"]).rename(columns={0: "費用なし", 1: "1ティック", 2: "2ティック"}).round(2).T.to_string())
    Y = pd.DataFrame(dict(年=range(2010, 2027), 一ティックの後の円=[m1[12 * y:12 * y + 12].sum() for y in range(1, 18)], 売買の数=[int(((U.out >= D0(f"{y}-01-01")) & (U.out < D0(f"{y + 1}-01-01"))).sum()) for y in range(2010, 2027)])).round({"一ティックの後の円": -1})
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.T.to_string(header=False))
    al = new[new.code.str.contains("[A-Z]")]
    print("2019年から：売買", len(new), "　1つの平均（費用の前）", f"{100 * new.z.mean():.3f}%", "　1ティックの後", f"{100 * new.net.mean():.3f}%", "　使ったお金の真ん中", f"{(new.y * 100).groupby(new.t).sum().median():,.0f}円", "　英字付きのコード", len(al), f"{100 * al.net.mean():.3f}%")
    H, dr = np.load(ARG[1]), F.draws()
    cut = min(float(np.clip(m1[12:120].mean() / m1[120:215].mean(), 0, 1)) if m1[120:215].mean() > 0 else 0.0, CAP)
    half = dict(s=.5, g=.5, t=0.0)
    G2 = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    for nm, m in (("FX の2つ＋S&P500・金＋上場したばかりの株45万円（1ティックの後）", m1), ("同じ、2ティックの後", m2)):
        G2.append(dict(形=nm, **Q.total(H, half, [(np.tile(m, (HOLD, 1)), cut)], dr)))
    V = pd.DataFrame(G2).set_index("形")
    V.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き", r4(cut), "\n" + V.round(2).T.to_string())
    v, t1 = V.iloc[1], tval(one(new))
    U.tail(60).assign(買う日=lambda q: q.t.to_numpy().astype("datetime64[D]").astype(str)).round(4)[["買う日", "code", "age", "y", "z"]].to_csv(os.path.join(OUT, "picks.csv"), index=False)
    G = [("1. 1ティックの後、2019年から1.0以上・21〜23年と24〜26年0.5以上・窓1.0以上", s[1][0] >= 1 and min(s[1][1:3]) >= .5 and s[1][3] >= 1, "・".join(r4(q) for q in s[1][:4])), ("2. 2ティックでも0.5以上", s[2][0] >= .5, r4(s[2][0])), ("3. 1晩の平均の t が3以上", t1 >= 3, r4(t1)),
         ("4. いまの1位を超える：1.887以上・窓2.88以上", v["割り引き十二月"] >= 1.887 and v["一位の窓"] >= 2.88, f"{r4(v['割り引き十二月'])}・{r4(v['一位の窓'])}"),
         ("5. 第118部の候補を超える：2.32以上・窓3.38以上", v["割り引き十二月"] >= 2.32 and round(v["一位の窓"], 2) >= 3.38, f"{r4(v['割り引き十二月'])}・{r4(v['一位の窓'])}"), ("6. 英字付きの新しいコードだけでも、1ティックの後がプラス", al.net.mean() > 0, f"{100 * al.net.mean():.3f}%（{len(al)}回）")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(look=look, run=run)[CMD]()
