#!/usr/bin/env python3
"""夜の株の点数 L に、17の新しい数字と「学び直しの平均」を足すと良くなるか（第176部、2026-12-25）。計画書 research/score_more.md。

2014〜18年だけで比べる。2019年からの成績は開けない。
使い方（<置き場> は pb_lab.py と同じ。early_2014〜2018.npz が要る）
  python3 -I -W ignore project/tools/pu_lab.py feat  <kn の npz> <sv の npz> <kw の npz> <置き場> <銘柄ごとの日足の場所>
  python3 -I -W ignore project/tools/pu_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> w1|n4|w4 <年,年,…>
  python3 -I -W ignore project/tools/pu_lab.py look  <kn の npz> <sv の npz> <kw の npz> <置き場>
    w1：48の数字・木1つ、n4：31の数字・木4つの平均、w4：48の数字・木4つの平均
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pb_lab as P                                                       # noqa: E402
M, W, K, Q, R, stab = P.M, P.W, P.K, P.Q, P.R, P.stab
ML, OUT, YS = ARG[3], os.path.join(HERE, "..", "research", "score_more"), range(2014, 2019)


def at(f):
    return os.path.join(ML, f)


def feat():
    M.ready()
    T, Cn = M.N.shape
    N, X, V = M.N.astype(np.float32), M.X.astype(np.float32), np.nan_to_num(K.V).astype(np.float32)
    H, L, O, C = (np.full((T, Cn), np.nan, np.float32) for _ in range(4))
    dn = W.DAY.astype("datetime64[D]").astype(int)
    for c, code in enumerate(K.CODE):
        z = np.load(os.path.join(ARG[4], f"{code}.npz"))
        q = np.searchsorted(dn, z["t"]) if z["t"].max() < 1e6 else np.searchsorted(dn, (z["t"] + 32400) // 86400)
        k = (q < T) & (z["v"][4] > 0)
        O[q[k], c], H[q[k], c], L[q[k], c], C[q[k], c] = (z["v"][r, k] for r in range(4))
    roll = lambda Z, n, m=None: pd.DataFrame(Z).rolling(n, min_periods=m or int(n * .7))      # noqa: E731
    f32 = lambda Z: Z.to_numpy(np.float32)                               # noqa: E731
    CC, v60 = ((1 + N) * (1 + X) - 1).astype(np.float32), f32(roll(V, 60, 30).mean())
    big = np.vstack([np.zeros((1, Cn), bool), v60[:-1] > 2e7])
    mean = lambda Z: np.nanmean(np.where(big, np.clip(Z, -.2, .2), np.nan), 1).astype(np.float32)      # noqa: E731
    mN, mC = mean(N), mean(CC)

    def beta(Z, m, n=120):
        s = pd.Series(m).rolling(n, min_periods=80)
        a = f32(pd.DataFrame(np.where(np.isfinite(Z), Z * m[:, None], np.nan)).rolling(n, min_periods=80).mean())
        return np.clip((a - f32(roll(Z, n, 80).mean()) * s.mean().to_numpy()[:, None]) / s.var().to_numpy()[:, None], -1, 4).astype(np.float32)
    bN = beta(N, mN)
    res = CC - beta(CC, mC) * mC[:, None]
    yr = M.DAY.astype("datetime64[Y]").astype(int) + 1970
    pN, pX = (np.full((T, Cn), np.nan, np.float32) for _ in range(2))
    for Y in range(2010, 2027):                                          # 仲間＝前の年までの480日で、市場を抜いた動きがいちばん似ていた15銘柄
        a = int(np.searchsorted(yr, Y))
        q = np.clip(res[max(a - 480, 0):a], -.15, .15)
        u = np.flatnonzero(np.isfinite(q).sum(0) >= min(300, int(.7 * len(q))))
        Z = np.nan_to_num(q[:, u])
        Z = (Z - Z.mean(0)) / np.maximum(Z.std(0), 1e-6)
        G = Z.T @ Z / len(Z)
        np.fill_diagonal(G, -9)
        best, d = u[np.argpartition(-G, 15, axis=1)[:, :15]], np.flatnonzero(yr == Y)
        pN[np.ix_(d, u)], pX[np.ix_(d, u)] = np.nanmean(N[d][:, best], 2), np.nanmean(X[d][:, best], 2)
    wd = (M.DAY.astype(int) + 3) % 7
    buy, same = np.r_[wd[0], wd[:-1]], np.full((T, Cn), np.nan, np.float32)
    for w in range(5):
        r, d = np.flatnonzero(buy == w), np.flatnonzero(wd == w)
        m, q = f32(pd.DataFrame(N[r]).rolling(12, min_periods=8).mean()), np.searchsorted(r, d, side="right") - 1
        same[d[q >= 0]] = m[q[q >= 0]]
    lag = lambda Z, n: np.vstack([np.full((n, Cn), np.nan, np.float32), Z[:-n]])      # noqa: E731
    mx6 = f32(roll(V / np.maximum(lag(v60, 1), 1), 6, 3).max())
    clv, rr = ((C - L) / np.where(H > L, H - L, np.nan)).astype(np.float32), (H - L) / C
    now = dict(窓と市場の差=N - bN * mN[:, None], 窓と仲間の差=N - pN, 仲間の窓=pN, 市場から読んだ窓=bN * mN[:, None], 同じ曜日の夜の平均=same, 去年の同じ頃の商い=lag(mx6, 241), 前の四半期の商い=lag(mx6, 59))
    old = dict(昼と仲間の差=X - pX, 仲間の昼=pX, 夜のベータ=bN, 自分だけのぶれ=f32(roll(res, 120, 80).std()), 前の日の終値の位置=clv, 終値の位置5日=f32(roll(clv, 5, 3).mean()), 上ひげ20日=f32(roll((H - np.maximum(O, C)) / C, 20, 14).mean()),
               下ひげ20日=f32(roll((np.minimum(O, C) - L) / C, 20, 14).mean()), 前の日の値幅の広がり=rr / f32(roll(rr, 20, 14).mean()), 夜の最大20日=f32(roll(N, 20, 14).max()))
    q = np.load(at("tab_main.npz"))
    i, j = q["i"], q["j"]
    F, (_, st) = np.empty((len(i), len(now) + len(old)), np.float32), np.unique(i, return_index=True)
    for n, (k, Z) in enumerate([*now.items(), *old.items()]):
        v = Z[i, j] if k in now else Z[i - 1, j]
        for a, b in zip(st, np.r_[st[1:], len(i)]):
            F[a:b, n] = M.z(v[a:b])
    np.save(at("tab_main_new.npy"), F)
    open(at("new_names.txt"), "w").write("\n".join([*now, *old]))


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    z, X, F = np.load(at("tab_main.npz")), np.load(at("tab_main_X.npy"), mmap_mode="r"), np.load(at("tab_main_new.npy"), mmap_mode="r")
    i, s, y, yr, wide = z["i"], z["s"], z["y"], np.load(at("days.npz"))["year"], ARG[4][0] == "w"
    for Y in map(int, ARG[5].split(",")):
        n, e = int(np.searchsorted(yr[s], Y)), np.flatnonzero(yr[i] == Y)
        T, U = ((np.concatenate([np.asarray(X[g]), np.asarray(F[g])], 1) if wide else np.asarray(X[g])) for g in (slice(0, n), e))
        v, (d, inv) = y[:n], np.unique(i[:n], return_inverse=True)
        k, o = np.isfinite(v), {}
        if ARG[4] == "w1":
            B, st = [], np.r_[0, np.flatnonzero(np.diff(i[:n])) + 1]
            for a, b in zip(st, np.r_[st[1:], n]):
                f = k[a:b]
                if f.sum() >= 100:
                    t = T[a:b][f].astype(float)
                    B.append(np.linalg.solve(t.T @ t + 5 * np.eye(t.shape[1]), t.T @ v[a:b][f]))
            o = dict(lin=U @ np.mean(B, 0), tw=np.mean(B, 0) / np.std(B, 0) * len(B) ** .5, tree=HistGradientBoostingRegressor(**P.TREE).fit(T[k], v[k]).predict(U))
        else:                                                            # 日を7割ずつ引いて、4つの木の平均
            q = []
            for r in range(4):
                m = k & (np.random.default_rng(1000 * Y + r).random(len(d)) < .7)[inv]
                q.append(HistGradientBoostingRegressor(**{**P.TREE, "random_state": r}).fit(T[m], v[m]).predict(U))
            o = dict(tree=np.mean(q, 0))
        np.savez(at(f"var_{ARG[4]}_{Y}.npz"), e=e, **o)
        print(ARG[4], Y, flush=True)


def look():
    os.makedirs(OUT, exist_ok=True)
    M.ready("2019-01-01")
    D, z, E = len(M.DAY), np.load(at("tab_main.npz")), [np.load(at(f"early_{Y}.npz")) for Y in YS]
    G = lambda k, f: np.concatenate([np.load(at(f"var_{k}_{Y}.npz"))[f] for Y in YS])      # noqa: E731
    e = np.concatenate([q["e"] for q in E])
    i, s, j = z["i"][e], z["s"][e], z["j"][e]
    k = M.DAY[s] < np.datetime64("2019-01-01")
    V = dict(l31=np.concatenate([q["lin"] for q in E]), t31=np.concatenate([q["tree"] for q in E]), t31x4=G("n4", "tree"), l48=G("w1", "lin"), t48=G("w1", "tree"), t48x4=G("w4", "tree"))
    i, s, j, y = i[k], s[k], j[k], z["y"][e][k]
    g, yen, last, ok, tk = np.nan_to_num(W.N[s, j]), W.YEN[i - 1, j], R.LAST[i, j], np.isfinite(W.N[s, j]), W.TICK[i, j]
    _, st = np.unique(i, return_index=True)
    en, p = np.r_[st[1:], len(i)], {a: np.empty(len(i)) for a in V}
    for q, v in V.items():
        v = v[k]
        for a, b in zip(st, en):
            p[q][a:b] = P.pos(v[a:b])
    form = {"いまの L（足し算31＋木31）": p["l31"] + p["t31"], "足し算31＋木31を4つ平均": p["l31"] + p["t31x4"], "足し算48＋木48": p["l48"] + p["t48"], "足し算48＋木48を4つ平均": p["l48"] + p["t48x4"], "木31だけ": p["t31"], "木48だけ": p["t48"], "足し算31だけ": p["l31"], "足し算48だけ": p["l48"]}
    rows, day = [], {}
    for nm, x in form.items():
        ic = np.array([np.corrcoef(P.pos(x[a:b]), P.pos(np.nan_to_num(y[a:b])))[0, 1] for a, b in zip(st, en)])
        o2 = dict(点数=nm, 順位の相関=ic.mean())
        for n, sl in ((10, 1.75), (5, 1.5)):
            r, t, m = np.zeros(D), np.zeros(D), []
            for a, b in zip(st, en):
                o = a + np.argsort(-x[a:b], kind="stable")[:n]
                h = np.minimum(np.floor(sl * R.PUT / n / yen[o]), 99) * last[o] * ok[o]
                r[s[a]], t[s[a]] = (g[o] * h).sum(), (tk[o] * h).sum()
                m.append(g[o].mean())
            w, u, m = Q.month(r)[60:120], Q.month(t)[60:120], np.array(m)
            day[nm, n] = m
            d = m - day["いまの L（足し算31＋木31）", n]
            o2.update({f"安定度{n}": stab(w), f"一ティック不利{n}": stab(w - u), f"一晩{n}": 100 * m.mean(), f"いまとの差{n}": 100 * d.mean(), f"差のt{n}": d.mean() / max(d.std(), 1e-12) * len(d) ** .5})
        rows.append(o2)
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "variants.csv"), index=False)
    print(X.round(3).to_string(index=False))
    names, tw = open(at("new_names.txt")).read().split("\n"), np.load(at("var_w1_2018.npz"))["tw"][31:]
    T = pd.DataFrame(dict(数字=names, 足し算の式での重みのt=tw))
    T.round(2).to_csv(os.path.join(OUT, "weights.csv"), index=False)
    print(T.round(1).to_string(index=False))


if __name__ == "__main__":
    dict(feat=feat, learn=learn, look=look)[CMD]()
