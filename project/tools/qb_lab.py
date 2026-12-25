#!/usr/bin/env python3
"""夜の株の点数に「今日の日中の動き」を足す（点数 U）。昼休みの値段までで選び直すと、夜の柱は強くなるか（第184部、2026-12-25）。計画書 research/lunch_score.md。

使い方（<置き場> は pb_lab.py と同じ。新しい途中のファイルは <U の置き場> に書く）
  python3 -I -W ignore project/tools/qb_lab.py data  <kn の npz> <sv の npz> <kw の npz> <置き場> <U の置き場> <銘柄ごとの日足の場所>
  python3 -I -W ignore project/tools/qb_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <U の置き場> <年,年,…>
  python3 -I -W ignore project/tools/qb_lab.py early <kn の npz> <sv の npz> <kw の npz> <置き場> <U の置き場>
    2014〜18年だけ：引けまで知っていた時の上限を、いまの点数 L と比べる
  python3 -I -W ignore project/tools/qb_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場> <U の置き場> <1時間足（高値・安値つき）の場所>
    2025年1月〜2026年11月：11時30分・13時までの値段で選んだ時
  python3 -I -W ignore project/tools/qb_lab.py more  <run と同じ>
    後から足した確かめ（判定は変えない）：上限の伸びは、どの時刻の値段から来ているか。引けの板寄せで押し下げられた株は夜にいくら戻るか
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import ps_lab as S                                                       # noqa: E402
P, M, W, K, Q, R, F, stab, s3 = S.P, S.M, S.W, S.K, S.Q, S.R, S.F, S.stab, S.s3
ML, UD, OUT = ARG[3], ARG[4], os.path.join(HERE, "..", "research", "lunch_score")
NAMES = ["寄りからの動き", "寄りからの動き÷ばらつき", "きょう1日の動き", "値幅の中の位置", "値幅の広がり", "商いの増え", "高値からの下げ", "安値からの上げ"]
at = lambda f: os.path.join(ML, f)                                       # noqa: E731
up = lambda f: os.path.join(UD, f)                                       # noqa: E731


def lag1(Z):
    return np.vstack([np.full((1, Z.shape[1]), np.nan), Z[:-1]])


def base():
    """その日の前の日までで決まる、割る数（昼のばらつき60日・値幅の平均20日・売買代金の平均60日）"""
    T, J = M.N.shape
    r = lambda Z, n: pd.DataFrame(Z).rolling(n, min_periods=int(n * .7))      # noqa: E731
    O, H, L, C = (np.load(up("ohlc.npy"), mmap_mode="r")[q] for q in range(4))
    return lag1(r(M.X, 60).std().to_numpy()), lag1(r((H - L) / C, 20).mean().to_numpy()), lag1(r(np.nan_to_num(K.V), 60).mean().to_numpy())


def eight(gap, o, h, l_, p, v, sdx, rr, v60):
    """8つの数字。o・h・l_・p・v は、きょうの始値と、選ぶ時刻までの高値・安値・最後の値段・売買代金"""
    x = p / o - 1
    return [x, x / sdx, (1 + gap) * (1 + x) - 1, (p - l_) / np.where(h > l_, h - l_, np.nan), (h - l_) / p / rr, np.log(np.maximum(v, 1) / np.maximum(v60, 1)), p / h - 1, p / l_ - 1]


def norm(i, FE):
    """日ごとに、範囲の中の順位を平均0・ばらつき1に直す"""
    G, st = np.empty((len(i), len(FE)), np.float32), np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for q, c in enumerate(FE):
        for a, b in zip(st, np.r_[st[1:], len(i)]):
            G[a:b, q] = M.z(c[a:b])
    return G


def data():
    M.ready()
    os.makedirs(UD, exist_ok=True)
    T, J = M.N.shape
    A, dn = np.full((4, T, J), np.nan, np.float32), W.DAY.astype("datetime64[D]").astype(int)[:T]
    for c, code in enumerate(K.CODE):
        z = np.load(os.path.join(ARG[5], f"{code}.npz"))
        t = z["t"] if z["t"].max() < 1e6 else (z["t"] + 32400) // 86400
        q = np.minimum(np.searchsorted(dn, t), T - 1)
        k = (dn[q] == t) & (z["v"][4] > 0)
        A[:, q[k], c] = z["v"][:4, k]
    np.save(up("ohlc.npy"), A)
    z = np.load(at("tab_main.npz"))
    i, j = z["i"], z["j"]
    b = [v[i, j] for v in base()]
    np.save(up("day.npy"), norm(i, eight(M.N[i, j], *(A[q, i, j] for q in range(4)), np.nan_to_num(K.V)[i, j], *b)))
    print("行", len(i))


def learn():
    """点数 L と同じ学び方（足し算の式と木の集まり）を、31＋8の数字で。前の年までの行だけを使う"""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X, G = np.load(at("tab_main.npz")), np.load(at("tab_main_X.npy"), mmap_mode="r"), np.load(up("day.npy"), mmap_mode="r")
    i, s, y, yr = z["i"], z["s"], z["y"], np.load(at("days.npz"))["year"]
    for Y in map(int, ARG[5].split(",")):
        n, e = int(np.searchsorted(yr[s], Y)), np.flatnonzero(yr[i] == Y)
        T, U = (np.concatenate([np.asarray(X[g]), np.asarray(G[g])], 1) for g in (slice(0, n), e))
        v = y[:n]
        k, B, st = np.isfinite(v), [], np.r_[0, np.flatnonzero(np.diff(i[:n])) + 1]
        for a, b in zip(st, np.r_[st[1:], n]):
            f = k[a:b]
            if f.sum() >= 100:
                t = T[a:b][f].astype(float)
                B.append(np.linalg.solve(t.T @ t + 5 * np.eye(t.shape[1]), t.T @ v[a:b][f]))
        w = np.mean(B, 0)
        m = HistGradientBoostingRegressor(**P.TREE).fit(T[k], v[k])
        np.savez(up(f"score_{Y}.npz"), e=e, lin=U @ w, tree=m.predict(U), tw=w / np.std(B, 0) * len(B) ** .5)
        joblib.dump(dict(w=w, tree=m), up(f"model_{Y}.joblib"))
        print(Y, "学んだ行", int(k.sum()), flush=True)


def play(i, s, j, V, n, put):
    """V の大きい n 銘柄を引けで買い、次の寄りで売る。日ごとの円・1ティックの円、晩ごとの平均（同じ円ずつ）"""
    r, t, m, st = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), [], np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        c = j[a:b][np.argsort(-V[a:b], kind="stable")[:n]]
        g = W.N[s[a], c]
        y = np.minimum(np.floor(put / n / W.YEN[i[a] - 1, c]), 99) * R.LAST[i[a], c]
        r[s[a]], t[s[a]] = (np.nan_to_num(g) * y).sum(), (np.where(np.isfinite(g), W.TICK[i[a], c], 0) * y).sum()
        m.append(np.nan_to_num(g).mean())
    return r, t, np.array(m)


def both(i, lin, tree):
    st, o = np.r_[0, np.flatnonzero(np.diff(i)) + 1], np.empty(len(i))
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        o[a:b] = P.pos(lin[a:b]) + P.pos(tree[a:b])
    return o


def corr(i, v, y):
    st = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    return np.array([np.corrcoef(P.pos(v[a:b]), P.pos(np.nan_to_num(y[a:b])))[0, 1] for a, b in zip(st, np.r_[st[1:], len(i)])])


tval = lambda d: d.mean() / max(d.std(ddof=1), 1e-12) * len(d) ** .5      # noqa: E731


def early():
    os.makedirs(OUT, exist_ok=True)
    M.ready("2019-01-01")
    z, E, U = np.load(at("tab_main.npz")), [np.load(at(f"early_{Y}.npz")) for Y in range(2014, 2019)], [np.load(up(f"score_{Y}.npz")) for Y in range(2014, 2019)]
    e = np.concatenate([q["e"] for q in E])
    f = np.concatenate([q["e"] for q in U])
    keep = np.isin(e, f)
    e = e[keep]
    assert (e == f).all()
    k = z["s"][e] < len(M.DAY)
    k[k] = M.DAY[z["s"][e][k]] < np.datetime64("2019-01-01")
    i, s, j, y = (z[q][e][k] for q in ("i", "s", "j", "y"))
    V = {"いまの L": both(i, *(np.concatenate([q[c] for q in E])[keep][k] for c in ("lin", "tree"))), "引けまで知る U（上限）": both(i, *(np.concatenate([q[c] for q in U])[k] for c in ("lin", "tree")))}
    rows, m0, c0 = [], {}, corr(i, V["いまの L"], y)
    for nm, v in V.items():
        ic = corr(i, v, y)
        for n, a in S.NIGHT.items():
            r, t, m = play(i, s, j, v, n, a * R.PUT)
            w, u = Q.month(r)[60:120], Q.month(t)[60:120]
            d = m - m0.setdefault(n, m)
            rows.append(dict(点数=nm, 銘柄=n, 順位の相関=ic.mean(), 相関の差のt=tval(ic - c0), 安定度=stab(w), 一ティック不利=stab(w - u), 一晩=100 * m.mean(), 差=100 * d.mean(), 差のt=tval(d), 一年の万円=w.mean() * 12 / 1e4))
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "early.csv"), index=False)
    print(X.round(3).to_string(index=False))
    tw = np.load(up("score_2018.npz"))["tw"][-8:]
    pd.DataFrame(dict(数字=NAMES, 足し算の式での重みのt=tw)).round(1).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    print(dict(zip(NAMES, tw.round(1).tolist())))


def until(i, j, hour):
    """hour 時より前に始まった1時間足だけで作る、8つの数字（12＝11時30分まで、13＝13時まで）"""
    T, J = M.N.shape
    A, dn, lo = np.full((5, T, J), np.nan), M.DAY.astype("datetime64[D]").astype(int), int(i.min())
    for c in np.unique(j):
        f = os.path.join(ARG[5], f"{K.CODE[c]}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f)
        k = np.isfinite(h["o"]) & np.isfinite(h["c"]) & (h["o"] > 0) & (h["t"] % 86400 < hour * 3600)
        t, o, g, l_, p, v = (h[q][k] for q in ("t", "o", "h", "l", "c", "v"))
        if not len(t):
            continue
        d, a = np.unique(t // 86400, return_index=True)
        b, q = np.r_[a[1:], len(t)] - 1, np.minimum(np.searchsorted(dn, d), T - 1)
        u = dn[q] == d
        for r, x in enumerate((o[a], np.maximum.reduceat(np.maximum(g, o), a), np.minimum.reduceat(np.minimum(l_, o), a), p[b], np.add.reduceat(np.nan_to_num(v) * p, a))):
            A[r, q[u], c] = x[u]
    A[:, :lo] = np.nan
    b = [v[i, j] for v in base()]
    return norm(i, eight(M.N[i, j], *(A[q, i, j] for q in range(5)), *b)), np.isfinite(A[3, i, j]).mean()


def recent():
    """2025年1月〜2026年11月に売る行と、いまの点数 L、好きな時刻までの点数 U を作る式"""
    import joblib
    z, X, G, yr = np.load(at("tab_main.npz")), np.load(at("tab_main_X.npy"), mmap_mode="r"), np.load(up("day.npy"), mmap_mode="r"), np.load(at("days.npz"))["year"]
    e = np.flatnonzero((W.M[z["s"]] >= 192) & (W.M[z["s"]] < 215))      # 売る日が2025年1月〜2026年11月
    i, s, j, y = (z[q][e] for q in ("i", "s", "j", "y"))
    L = {Y: np.load(at(f"score_{Y}.npz")) for Y in range(2024, 2027)}
    row = {Y: np.flatnonzero(yr[z["i"]] == Y) for Y in L}
    lin, tree = np.empty(len(e)), np.empty(len(e))
    for Y in L:
        k = yr[i] == Y
        q = np.searchsorted(row[Y], e[k])
        lin[k], tree[k] = L[Y]["main_lin"][q], L[Y]["main_tree"][q]
    D = np.asarray(X[e])

    def score(hour):
        g, ok = (np.asarray(G[e]), 1.) if hour is None else until(i, j, hour)
        a, b = np.empty(len(e)), np.empty(len(e))
        for Y in (2025, 2026):                                           # 2024年末の晩（売る日は2025年）には、2025年の式を使う
            m, k = joblib.load(up(f"model_{Y}.joblib")), np.maximum(yr[i], 2025) == Y
            u = np.concatenate([D[k], g[k]], 1).astype(np.float32)
            a[k], b[k] = u @ m["w"], m["tree"].predict(u)
        return both(i, a, b), ok
    return i, s, j, y, both(i, lin, tree), score


def more():
    M.ready()
    i, s, j, y, L, score = recent()
    c0, m0, o = corr(i, L, y), {}, []
    for nm, hour in (("いまの L", 0), ("11時30分", 12), ("13時", 13), ("14時", 14), ("15時", 15), ("15時24分", 15.45), ("引け", None)):
        v = L if hour == 0 else score(hour)[0]
        ic = corr(i, v, y)
        for n in (2, 3, 5, 10):
            r, t, m = play(i, s, j, v, n, (1.75 if n == 10 else 1.5) * R.PUT)
            w, u = Q.month(r)[192:215], Q.month(t)[192:215]
            d = m - m0.setdefault(n, m)
            o.append(dict(どの時刻までの値段か=nm, 銘柄=n, 順位の相関=ic.mean(), 相関の差のt=tval(ic - c0), 一晩=100 * m.mean(), 差=100 * d.mean(), 差のt=tval(d), 安定度=stab(w), 一ティック不利=stab(w - u)))
    X = pd.DataFrame(o)
    X.round(4).to_csv(os.path.join(OUT, "clock.csv"), index=False)
    print(X.round(3).to_string(index=False))
    A, C, dn = np.full(M.N.shape, np.nan), np.load(up("ohlc.npy"), mmap_mode="r")[3], M.DAY.astype("datetime64[D]").astype(int)
    for c in np.unique(j):
        f = os.path.join(ARG[5], f"{K.CODE[c]}.npz")
        if os.path.exists(f):
            h = np.load(f)
            t = h["t"]
            k = np.isfinite(h["c"]) & (h["c"] > 0) & (t % 86400 >= 15 * 3600) & (t % 86400 < 15.45 * 3600)
            q = np.minimum(np.searchsorted(dn, t[k] // 86400), len(dn) - 1)
            u = dn[q] == t[k] // 86400
            A[q[u], c] = h["c"][k][u]
    g, d = W.N[s, j], C[i, j] / A[i, j] - 1                              # 夜の動き、引けの値段 ÷ 15時24分ごろの最後の値段 − 1
    top, st = np.zeros(len(i), bool), np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        top[a:b][np.argsort(-L[a:b], kind="stable")[:50]] = True
    ok, o = np.isfinite(g) & np.isfinite(d) & (np.abs(d) < .15), []
    for nm, m in (("範囲の全部", ok), ("L の上位50", ok & top)):
        for a, b in zip((-1, -.01, -.005, -.003, -.001, 1e-9, .001, .003, .005, .01), (-.01, -.005, -.003, -.001, 1e-9, .001, .003, .005, .01, 1)):
            k = m & (d > a) & (d <= b)
            x = pd.Series(g[k]).groupby(i[k]).mean()
            o.append(dict(組=nm, 引けのずれ=f"{100 * max(a, -.15):.1f}〜{100 * min(b, .15):.1f}%", 件数=int(k.sum()), 割合=100 * k.sum() / m.sum(), 引けから翌朝=100 * g[k].mean(), 日ごとのt=x.mean() / x.std() * len(x) ** .5, 十五時二四分から翌朝=100 * ((1 + g[k]) * (1 + d[k]) - 1).mean()))
    X = pd.DataFrame(o)
    X.round(4).to_csv(os.path.join(OUT, "auction.csv"), index=False)
    print(X.round(3).to_string(index=False))


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    i, s, j, y, L, score = recent()
    V = {"いまの L": L}
    for nm, hour in (("U11（11時30分まで）", 12), ("U13（13時まで）", 13), ("引けまで知る U（上限）", None)):
        V[nm], ok = score(hour)
        print(nm, "値段のそろった割合", round(ok, 4), "　L との順位の相関", round(np.corrcoef(V[nm], L)[0, 1], 3), flush=True)
    day, rows, m0, c0, KEEP = s[np.r_[0, np.flatnonzero(np.diff(i)) + 1]], [], {}, corr(i, V["いまの L"], y), {}
    h1 = W.M[day] < 204
    for nm, v in V.items():
        ic = corr(i, v, y)
        for n, a in S.NIGHT.items():
            r, t, m = play(i, s, j, v, n, a * R.PUT)
            KEEP[nm, n] = r, t
            w, u = Q.month(r)[192:215], Q.month(t)[192:215]
            d = m - m0.setdefault(n, m)
            rows.append(dict(点数=nm, 銘柄=n, 順位の相関=ic.mean(), 相関の差のt=tval(ic - c0), 一晩=100 * m.mean(), 差=100 * d.mean(), 差のt=tval(d), 差_2025年=100 * d[h1].mean(), 差_2026年=100 * d[~h1].mean(), 安定度=stab(w), 一ティック不利=stab(w - u), 一年の万円=w.mean() * 12 / 1e4, 晩=len(m)))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "recent.csv"), index=False)
    print(T.round(3).to_string(index=False))
    S.H, S.dr = np.load(ARG[1]), F.draws()
    o, late = [], np.isin(W.M, range(192, 215))
    for n, a in S.NIGHT.items():
        S.total(n, a, 0.)                                                # いまの L の夜の株を用意させる
        old = S.total.N[n, a]
        for nm in V:
            r, t = (Q.month(np.where(late, x, 0)) for x in KEEP[nm, n])
            S.total.N[n, a] = tuple(np.where(np.isin(np.arange(216), range(192, 215)), x, w) for x, w in zip((r, t), old))
            for d in (1.25, 0.):
                q = S.total(n, a, d)
                for cs in ("ふつう", "約定が不利", "夜が効かない"):
                    o.append(dict(形={(10, 1.25): "形 J", (5, 1.25): "形 J5", (10, 0.): "形 D", (5, 0.): "形 D5"}[n, d], 二〇二五年からの点数=nm, 場合=cs, **q[cs]))
        S.total.N[n, a] = old
    O = pd.DataFrame(o)
    O.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(O.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    x, g = T.set_index(["点数", "銘柄"]), O.set_index(["形", "二〇二五年からの点数", "場合"])
    Z = []
    for nm in list(V)[1:3]:
        a, b = x.loc[(nm, 10)], x.loc[(nm, 5)]
        jn, dn, jb = g.loc[("形 J", nm, "ふつう")], g.loc[("形 D", nm, "ふつう")], g.loc[("形 J", nm, "約定が不利")]
        lb = g.loc[("形 J", "いまの L", "約定が不利")]["割り引き十二月"]
        for ln, good, tx in (("1. 順位の相関の差の t が3以上", a["相関の差のt"] >= 3, f"{c0.mean():.3f} → {a['順位の相関']:.3f}（t {a['相関の差のt']:.1f}）"),
                             ("2. 10銘柄の1晩の平均の差が＋0.03%以上、t が1.65以上", a["差"] >= .03 and a["差のt"] >= 1.65, f"＋{a['差']:.3f}%（t {a['差のt']:.2f}）"),
                             ("3. 2025年も2026年もプラス、5銘柄でもプラス", min(a["差_2025年"], a["差_2026年"], b["差"]) > 0, f"{a['差_2025年']:.3f}・{a['差_2026年']:.3f}・5銘柄 {b['差']:.3f}%"),
                             ("4. 形 J 3.37・4.84・4.80以上、形 D 3.13・4.22・4.55以上", all(round(q[c], 2) >= w for q, u in ((jn, (3.37, 4.84, 4.80)), (dn, (3.13, 4.22, 4.55))) for c, w in zip(("割り引き十二月", "一位の窓", "二〇一九年から"), u)), f"形 J {s3(jn)}、形 D {s3(dn)}"),
                             ("5. 約定が不利でも、形 J がいまより下がらない", jb["割り引き十二月"] >= lb, f"{lb:.2f} → {jb['割り引き十二月']:.2f}")):
            Z.append(dict(点数=nm, 線=ln, 通ったか=bool(good), 数字=tx))
            print("○" if good else "×", nm, ln, "：", tx)
    pd.DataFrame(Z).to_csv(os.path.join(OUT, "lines.csv"), index=False)


if __name__ == "__main__":
    dict(data=data, learn=learn, early=early, run=run, more=more)[CMD]()
