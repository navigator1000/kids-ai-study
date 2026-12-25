#!/usr/bin/env python3
"""数え落とし（翌朝に寄らなかった晩の損）と、先の数字の混ざり込みを疑う（第230部、2026-12-25）。計画書 research/leak_test.md。

使い方（11個の引数は sj_lab.py と同じ）
  python3 -I -W ignore project/tools/rm_lab.py late|lag <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
  python3 -I -W ignore project/tools/rm_lab.py cut   <銘柄ごとの npz の置き場> <weights.json> <その日> <次の営業日> <書く場所>   その日までの値段だけの数字と、先まで渡した数字を1日ぶん作る
  python3 -I -W ignore project/tools/rm_lab.py match <cut が書いた場所> <kn の npz> <点数の表の置き場>                          くらべる
"""
import contextlib
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "leak_test")
FAR = 20                                                                 # これだけ待っても寄らなければ、半分になったとみなす


def cut():
    """1つの日について「その日までの値段だけ」と「先の400日まで」の、夜31・昼36の数字を作る。値段の読み込みだけを差しかえ、計算は数え直しの道具（recount_learn・recount_day）のまま"""
    src, weights, day, after, out = ARG
    D0, real = int(np.datetime64(day).astype("datetime64[D]").astype(int)), np.load
    if os.environ.get("RM_MODE") is None:                                # 2通りを、別々のプロセスで作る（読み込みの時に計算が走る道具なので）
        import subprocess
        for m in ("cut", "all"):
            subprocess.run([sys.executable, "-I", "-W", "ignore", os.path.abspath(__file__), *sys.argv[1:]], env=dict(os.environ, RM_MODE=m), check=True, stdout=subprocess.DEVNULL)
        return
    mode = os.environ["RM_MODE"]
    last = D0 if mode == "cut" else D0 + 400

    def load(f, *a, **k):
        if not str(f).startswith(src):
            return real(f, *a, **k)
        z = real(f, *a, **k)
        t, v, d, p = z["t"], z["v"], z["d"].reshape(-1, 2), z["p"].reshape(-1, 2)
        q = (t >= D0 - 1100) & (t <= last)
        v = v[:, q].astype(float)
        if mode == "cut":
            f_ = float(np.prod(p[p[:, 0] > D0][:, 1]))                   # 後の分割で書き直された分を、当時の値段と株数に戻す
            v[:4], v[4] = v[:4] * f_, v[4] / f_
            d, p = d[d[:, 0] <= D0] * np.array([1., f_]), p[p[:, 0] <= D0]
        return dict(name=z["name"], kind=z["kind"], t=t[q], v=v, d=d, p=p)
    np.load = load
    sys.argv = ["x", "table", src, weights, "none"]
    import recount_learn as N_
    sys.argv = ["x", "table", src, weights, "none"]                      # recount_learn が書きかえるので、もう一度入れる
    import recount_day as D_
    np.load = real
    C, i = N_.C, int(np.flatnonzero(N_.C.date == np.datetime64(day))[0])
    if os.environ.get("RM_ROUND"):                                       # 後から足した確かめ：同点の並びが端数で入れ替わるのを、9桁で丸めて消す
        plain = C.order
        C.order = lambda v: plain(np.round(v, 9))
    w = pd.Timestamp(after).weekday()                                    # 次の営業日と同じ曜日の、直前12回の昼の平均（form_j_list.last_same と同じ。どちらの場合も同じ式で入れる）
    x = C.noon[[q for q in range(i, max(i - 90, 0), -1) if D_.week[q] == w][:12]]
    c = np.isfinite(x).sum(0)
    D_.SAME[i] = np.where(c >= 8, np.nansum(x, 0) / np.maximum(c, 1), np.nan)
    code, j, (h, kind) = np.array(C.code), C.group(i), D_.circle(i)
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"{day}_{mode}.npz"), night=code[j], N=N_.numbers(i, j)[0], day=code[h], kind=kind, H=D_.numbers(i, h)[0], rows=len(C.date), last=str(C.date[-1]))


def match():
    import glob
    import joblib
    os.makedirs(OUT, exist_ok=True)
    out, a, ml = ARG
    pos = lambda v: np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)      # noqa: E731
    z, rows = np.load(a), []
    dn, code = z["days"].astype("datetime64[D]"), np.array([str(c) for c in z["code"]])
    TN, TH = np.load(os.path.join(ml, "tab_main.npz")), np.load(os.path.join(ml, "day", "tab.npz"))
    XN, XH = np.load(os.path.join(ml, "tab_main_X.npy"), mmap_mode="r"), np.load(os.path.join(ml, "day", "tab_X.npy"), mmap_mode="r")
    iN, iH = TN["i"], TH["i"]
    for f in sorted(glob.glob(os.path.join(out, "*_cut.npz"))):
        day = os.path.basename(f)[:10]
        p, q, i = np.load(f), np.load(f.replace("_cut", "_all")), int(np.searchsorted(dn, np.datetime64(day)))
        assert dn[i] == np.datetime64(day) and str(p["last"]) == day, (day, str(p["last"]))
        r = dict(日=day, 先まで渡した最後の日=str(q["last"]))
        for nm, k, x, idx, T, X, sub in (("夜", "night", "N", iN, TN, XN, ""), ("昼", "day", "H", iH, TH, XH, "day")):
            same = len(p[k]) == len(q[k]) and bool((p[k] == q[k]).all())
            r[nm + "の銘柄"], r[nm + "の範囲が同じ"], r[nm + "のいちばん大きい違い"] = len(p[k]), same, float(np.abs(p[x] - q[x]).max()) if same else np.nan
            m = joblib.load(os.path.join(ml, sub, f"model_{day[:4]}.joblib"))
            on = p["kind"] == 0 if nm == "昼" else np.ones(len(p[k]), bool)
            top = lambda c, U: list(c[np.argsort(-(pos(U.astype(float) @ m["w"]) + pos(m["tree"].predict(U.astype(np.float32)))), kind="stable")[:10]])      # noqa: E731
            e = np.flatnonzero(idx == i)
            if nm == "昼":
                e = e[T["g"][e] == 0]
            B, U = code[T["j"][e]], np.asarray(X[e])
            both, ia, ib = np.intersect1d(p[k][on], B, return_indices=True)
            u, v = p[x][on][ia], U[ib]
            cor = np.array([np.corrcoef(u[:, c], v[:, c])[0, 1] if u[:, c].std() > 0 and v[:, c].std() > 0 else np.nan for c in range(u.shape[1])])
            r[nm + "：本体と同じ銘柄の割合"] = 200 * len(both) / (on.sum() + len(B))
            r[nm + "：数字の相関の真ん中"], r[nm + "：いちばん低い相関"] = np.nanmedian(cor), np.nanmin(cor)
            r[nm + "：上位10が本体と同じ数"] = len(set(top(p[k][on], p[x][on])) & set(top(B, U)))
        rows.append(r)
    T = pd.DataFrame(rows)
    T.round(9).to_csv(os.path.join(OUT, "cut_round.csv" if os.environ.get("RM_ROUND") else "cut.csv"), index=False)
    print(T.round(6).T.to_string())
    ok = all(T[n + "の範囲が同じ"].all() and T[n + "のいちばん大きい違い"].max() <= 1e-6 for n in "夜昼")
    s = {n: 10 * T[n + "：上位10が本体と同じ数"].mean() for n in "夜昼"}
    print("○" if ok else "×", "4. その日までの値段だけでも、範囲と67の数字が同じ：", len(T), "日、いちばん大きい違い", max(T[n + "のいちばん大きい違い"].max() for n in "夜昼"))
    print("○" if min(s.values()) >= 95 else "×", "5. 本体の上位10銘柄と95%以上同じ：", s)


if CMD in ("late", "lag"):
    sys.argv = ["x", "none", *ARG]
    import sj_lab as J
    V, M, W, S, L, C, D, Z, E, R = J.V, J.M, J.W, J.S, J.L, J.C, J.D, J.Z, J.E, J.R
    V.DAYS[4], V.WIDE[4], V.FORM["形 D4"] = 2, 1.5, (4, False)


    def night(k, A):
        """rd_lab.night と同じ。銘柄の数を名前（n4・n5・n10）から読む（元は10でなければ5と決めているので、4銘柄の形で使えない）"""
        a, u, n = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), int(k[1:])
        for d, e, p in A:
            if len(p):
                y = R.LAST[d, p] * np.minimum(np.floor(V.WIDE[n] * R.PUT / n / W.YEN[d - 1, p]), 99)
                g = np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[next(iter(L.KEY))])]).mean()
                a[e], u[e] = (np.nan_to_num(W.N[e, p]) * y).sum(), g * y.sum()
        return J.Q.month(a), J.Q.month(u)
    V.N.night = night


def honest(hard=False):
    """買った次の営業日に寄らなければ、次に寄る日まで持ち続けた成績の表と、待った営業日の数。買えなかった晩は欠け"""
    a, z, q = np.load(ARG[0]), np.load(ARG[2]), np.load(os.path.join(ARG[10], "hl.npz"))
    O, C_, P = (a[k].astype(np.float64) for k in "OCD")
    none = ~(W.K.V > 0)
    O[~(O > 0) | z["err"] | none], C_[~(C_ > 0) | none] = np.nan, np.nan
    P[1:][P[1:] > .1 * C_[:-1]] = 0.
    pay, flat, up = np.cumsum(np.nan_to_num(P), 0), np.abs(q["H"] / q["L"] - 1) < 1e-6, z["up"]
    G, wait, seen = np.full(O.shape, np.nan), np.zeros(O.shape, np.int8), set()
    for d in range(int(np.searchsorted(M.DAY, np.datetime64("2018-12-01"))), len(M.DAY)):
        e = int(M.NEXT[d])
        if e >= len(M.DAY) or e in seen:
            continue
        seen.add(e)
        c, m, k, was = np.flatnonzero(np.isfinite(C_[d]) & ~up[d]), e, 0, d
        while len(c) and k < FAR and m < len(M.DAY):
            sold = np.isfinite(O[m, c])
            if hard:
                y = W.YEN[was, c]
                low = W.YEN[m, c] <= y - W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(y, nan=1), side="right")] + .6
                sold &= ~(low & flat[m, c] & (np.abs(W.YEN[m, c] / y / (C_[m, c] / C_[was, c]) - 1) < 1e-3))
            g = c[sold]
            v = (O[m, g] + pay[m, g] - pay[d, g]) / C_[d, g] - 1
            v[((k > 0) & (v > W.K.LIMIT)) | (v > .5)] = np.nan
            G[e, g], wait[e, g] = v, k
            c, was, m, k = c[~sold], m, int(M.NEXT[m]), k + 1
        if k >= FAR:
            G[e, c], wait[e, c] = -.5, FAR
        else:
            wait[e, c] = -1                                              # データの終わりまで寄らない（最後の20日だけ）
    return G, wait


def picks():
    """数え直す形の、（形、版、夜の一覧、昼の表を週末版にするか）"""
    LN, score, r0, rest, o = next(iter(L.KEY)), L.ranks("main"), J.lastrow(0), J.X_.resting(), []
    for nm, (n, _) in V.FORM.items():
        a, b, _ = V.lists(LN, score, n)
        w = J.lists(LN, score, n, r0)
        if n == 10:
            w = [(d, e, p[~rest[e, p]]) for d, e, p in w]
        o += [(nm, "夕方版", b, False), (nm, "週末版", w, True)] + ([(nm, "朝の計算", a, False)] if n != 4 else [])
    m = Z.lists()
    return o + [("形 D5", "月1回版", m["m1"], False), ("形 D5", "かんたん版", m["z"], False)], r0


def late():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, X0 = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), C.daytable()
    keep, (A, r0) = (D.T["lin"].copy(), D.T["tree"].copy()), picks()
    code, name = np.array([str(c) for c in np.load(ARG[0])["code"]]), np.load(ARG[0])["name"]
    old, rows, ev = W.N, [], []
    G = {"元の数え方": (old, None), "直した数え方": honest(), "きびしい数え方": honest(True)}
    for lab, (N2, wait) in G.items():
        W.N = N2
        for nm, how, X, week in A:
            if week:
                C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
            else:
                D.T["lin"], D.T["tree"] = keep
            n = V.FORM[nm][0]
            y, _ = L.yen(X, n, V.WIDE[n] * R.PUT)
            rows.append({"形": f"{nm} {how}" if "回版" not in how and "かんたん" not in how else how, "数え方": lab, **{k: v for k, v in C.form(nm, X, H, H1, dr).items() if k != "形"}, "夜の株の1年": 12 * y[J.LATE].mean()})
            if wait is None:
                continue
            for d, e, p in X:
                a, b = np.nan_to_num(old[e, p]), np.nan_to_num(N2[e, p])
                for c, u, v in zip(p, a, b):
                    if abs(u - v) > 1e-9:
                        ev.append((f"{nm} {how}", lab, str(M.DAY[d])[:10], code[c], str(name[c])[:24], 100 * u, 100 * v, int(wait[e, c]), (v - u) * R.LAST[d, c] * min(np.floor(V.WIDE[n] * R.PUT / n / W.YEN[d - 1, c]), 99)))
    W.N = old
    T, F = pd.DataFrame(rows), pd.DataFrame(ev, columns=["形", "数え方", "買った日", "銘柄", "会社", "元の成績", "直した成績", "待った日", "円の差"])
    T.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    F.round(3).to_csv(os.path.join(OUT, "events.csv"), index=False)
    print(T.sort_values(["形", "数え方"], kind="stable").round(2).to_string(index=False))
    print(F.groupby(["形", "数え方"]).agg(件数=("銘柄", "size"), 円の合計=("円の差", "sum"), いちばん悪い=("直した成績", "min"), 長く待った=("待った日", "max")).round(1).to_string())
    print(F[(F.形 == "形 N 夕方版")].drop_duplicates(["数え方", "買った日", "銘柄"]).sort_values(["数え方", "買った日"]).round(2).to_string(index=False))
    g, ok = T.set_index(["形", "数え方"]), {}
    new = [f"形 {k} {h}" for h in ("夕方版", "週末版") for k in ("N5", "N", "D", "D4")]
    a, b, c = (g.loc[[(k, lab) for k in new]] for lab in G)
    ok[1], ok[2] = b["使ってよい"].all(), (a["厳しい"].to_numpy() - b["厳しい"].to_numpy()).max() <= .10
    ok[3] = g.loc[[(k, "きびしい数え方") for k in new if "D4" not in k], "使ってよい"].all()
    print("○" if ok[1] else "×", "1. 直した数字でも「使ってよい」", b["使ってよい"].tolist())
    print("○" if ok[2] else "×", "2. 厳しい計算の下がりが0.10まで", np.round(a["厳しい"].to_numpy() - b["厳しい"].to_numpy(), 3))
    print("○" if ok[3] else "×", "3. きびしい数え方でも「使ってよい」（N5・N・D）", c["使ってよい"].tolist(), np.round(a["厳しい"].to_numpy() - c["厳しい"].to_numpy(), 3))


def lag():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    LN, score, X0, G = next(iter(L.KEY)), L.ranks("main"), C.daytable(), honest()[0]
    lo, back, rows = int(np.searchsorted(M.DAY, np.datetime64("2019-02-01"))), {}, []
    for d in range(len(M.DAY) - 1, -1, -1):
        back[int(M.NEXT[d])] = d                                         # その日の前の営業日（同じ行き先なら、いちばん早い行）

    def move(i, k):
        while k > 0 and i < len(M.DAY):
            i, k = int(M.NEXT[i]), k - 1
        while k < 0:
            i, k = back[i], k + 1
        return i
    for nm, s, Y in (("夜の株（点数 L）", score, G), ("昼の株（点数 H、寄り→引け）", X0, M.X)):
        for k in range(-5, 11):
            v = []
            for d in range(lo, len(M.DAY)):
                P = M.pool(d, *M.POOLS[LN])
                q = s[d, P]
                e = move(d, k + 1)
                if np.isfinite(q).sum() < 200 or e >= len(M.DAY) - 1:
                    continue
                y = np.nan_to_num(Y[e, P])
                v.append(y[np.argsort(-np.nan_to_num(q, nan=-9), kind="stable")[:50]].mean() - y.mean())
            v = 100 * np.array(v)
            rows.append(dict(柱=nm, ずらした営業日=k, 選ぶ力=v.mean(), t=J.tv(v), 日=len(v)))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "lag.csv"), index=False)
    print(T.pivot(index="ずらした営業日", columns="柱", values=["選ぶ力", "t"]).round(3).to_string())
    for nm, g in T.groupby("柱"):
        g = g.set_index("ずらした営業日").選ぶ力
        r = g[0] / g[[1, 2, 3]].mean()
        print("○" if r <= 1.5 else "×", "6.", nm, f"選んだ日 {g[0]:.3f}%、次の3日の平均 {g[[1, 2, 3]].mean():.3f}%（{r:.2f}倍）")


if __name__ == "__main__":
    globals()[CMD]()
