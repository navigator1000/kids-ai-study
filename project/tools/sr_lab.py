#!/usr/bin/env python3
"""2014〜18年だけで学んだ式を、2010〜13年に当てる（第244部、2026-12-26）。計画書 research/back_in_time.md。

使い方（引数は sj_lab.py と同じ11個と、途中のファイルを書く場所）
  python3 -I -W ignore project/tools/sr_lab.py learn <11個> <置き場>      2014〜18年で学び、2010〜13年に点数を付ける
  python3 -I -W ignore project/tools/sr_lab.py run   <11個> <置き場>      成績と線
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT, BACK = os.path.join(HERE, "..", "research", "back_in_time"), ARG[11]
ML = ARG[3]
FORM = {"形 N5": (5, 5), "形 N": (10, 10), "形 D": (10, 0)}
OLD, FIRST = range(2010, 2014), "2010-09-01"


def ridge(X, y, i):
    B, st = [], np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
    for a, b in zip(st[:-1], st[1:]):
        if b - a >= 100:
            t = X[a:b].astype(float)
            B.append(np.linalg.solve(t.T @ t + 5 * np.eye(t.shape[1]), t.T @ y[a:b]))
    return np.mean(B, 0)


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    tree = dict(early_stopping=False, random_state=0, max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50.)      # pb_lab.TREE と同じ
    yr = np.load(ARG[0])["days"].astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
    os.makedirs(os.path.join(BACK, "day"), exist_ok=True)
    for lab, tab, x, to in (("夜の株", os.path.join(ML, "tab_main.npz"), os.path.join(ML, "tab_main_X.npy"), "early_{}.npz"), ("昼の株", os.path.join(ML, "day", "tab.npz"), os.path.join(ML, "day", "tab_X.npy"), "day/score_{}.npz")):
        z, X = np.load(tab), np.load(x, mmap_mode="r")
        i, s, y = z["i"], z["s"], z["y"]
        k = (yr[i] >= 2014) & (yr[s] <= 2018) & np.isfinite(y)
        if "g" in z.files:
            k &= z["g"] != 1                                             # 2001〜3000位は学ぶ時に使わない（pq_lab.learn と同じ）
        k = np.flatnonzero(k)
        T = np.asarray(X[k])
        w, m = ridge(T, y[k], i[k]), HistGradientBoostingRegressor(**tree).fit(T, y[k])
        for Y in OLD:
            e = np.flatnonzero(yr[s if "g" in z.files else i] == Y)
            U = np.asarray(X[e])
            np.savez(os.path.join(BACK, to.format(Y)), e=e, lin=U @ w, tree=m.predict(U))
            print(lab, Y, "学んだ行", len(k), "点数を付けた行", len(e), flush=True)
    f = os.path.join(BACK, "day", "tab.npz")
    if not os.path.exists(f):
        os.symlink(os.path.join(ML, "day", "tab.npz"), f)


def run():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "none", *ARG[:11]]
    import rj_lab as J                                                   # noqa: E402
    M, W, L, S, Q, D, V, R = J.M, J.W, J.L, J.S, J.Q, J.D, J.V, J.R
    M.ready()
    z, score = np.load(os.path.join(ML, "tab_main.npz")), np.full(M.N.shape, np.nan)
    I_, J_ = z["i"], z["j"]
    for Y in OLD:
        q = np.load(os.path.join(BACK, f"early_{Y}.npz"))
        i, j, lin, tree = I_[q["e"]], J_[q["e"]], q["lin"], q["tree"]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(lin[a:b]) + L.P.pos(tree[a:b])) / 2
    D.DIR = os.path.join(BACK, "day")
    with J.quiet():
        D.load(OLD)
    LN, day, end = next(iter(L.KEY)), M.DAY, np.datetime64("2014-01-01")
    H, m, h = np.load(ARG[1]), slice(20, 60), slice(8, 48)                 # 2010年9月〜2013年12月（2009年1月＝0、国内だけの形の表は2010年1月＝0）
    stab = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                 # noqa: E731
    tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5               # noqa: E731
    wait = np.zeros(1, int)

    def nights(A, n):
        """日ごとの円と1ティックの円。寄らなかった銘柄は、次に寄った日の値段で売る"""
        r, t = np.zeros(len(day)), np.zeros(len(day))
        for d, e, p in A:
            y = R.LAST[d, p] * np.minimum(np.floor(J.WIDE(n) * R.PUT / n / W.YEN[d - 1, p]), 99)
            for c, v in zip(p, y):
                f = next((x for x in range(e, min(e + 11, len(day))) if np.isfinite(W.N[x, c])), None)
                if f is not None and v > 0:
                    wait[0] += f > e
                    r[f] += W.N[f, c] * v
                    t[f] += W.TICK[d, c] * v
        return r, t

    X = {n: [a for a in V.lists(LN, score, n, first=FIRST)[1] if a[1] < len(day) and day[a[1]] < end] for n in (5, 10)}
    night = {n: nights(X[n], n) for n in X}
    print("翌朝に寄らず、次に寄った日に売った回数", int(wait[0]))
    noon, rows = {}, []
    for n in (5, 10):
        r, c, a, u, _ = D.play(0, n, R.PUT)
        r, c = (np.where((day >= np.datetime64(FIRST)) & (day < end), v, 0) for v in (r, c))
        noon[n] = (r, c)
        k = (day >= np.datetime64(FIRST)) & (day < end) & np.isfinite(a - u)
        p, y = 100 * V.power(LN, X[n]), day[[e for _, e, q in X[n] if len(q)]].astype("datetime64[Y]").astype(int) + 1970
        rows.append(dict(柱="夜の株", 銘柄=n, 回数=len(p), 選ぶ力=p.mean(), t=tv(p), **{f"{Y}年": p[y == Y].mean() for Y in OLD}))
        g, y = 100 * (a - u)[k], day[k].astype("datetime64[Y]").astype(int) + 1970
        rows.append(dict(柱="昼の株（寄り→引け）", 銘柄=n, 回数=int(k.sum()), 選ぶ力=g.mean(), t=tv(g), **{f"{Y}年": g[y == Y].mean() for Y in OLD}))
    P = pd.DataFrame(rows)
    P.round(4).to_csv(os.path.join(OUT, "power.csv"), index=False)
    print(P.round(3).to_string(index=False))
    rows, keep = [], {}
    for nm, (n, d) in FORM.items():
        b = (4 - J.WIDE(n) - (J.DAY if d else 0)) / 3
        for lab, bad in (("ふつう", 0), ("1ティック不利", 1)):
            y = Q.month(night[n][0] - bad * night[n][1]) + (J.DAY * Q.month(noon[d][0] - bad * noon[d][1]) if d else 0) + np.ravel(S.yields(b, 4. if bad else 2.))
            A = np.array([H["b"][i][h] + H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m] for i in range(24)])
            c = np.cumsum(np.c_[np.zeros(24), A], 1)
            low = (np.maximum.accumulate(c, 1) - c).max(1)
            q = np.median(A, 0)
            rows.append(dict(形=nm, 約定=lab, 手堅さ=np.median([stab(v) for v in A]), 一年=np.median(A.mean(1)) * 12, 一番悪い月=np.median(A.min(1)), 月末の一番深い落ち込み=low.max(), 落ち込みの真ん中=np.median(low), マイナスの月=int((q < 0).sum()), 二〇一一年三月=q[6], **{f"{Y}年": q[a:b].sum() for Y, a, b in ((2010, 0, 4), (2011, 4, 16), (2012, 16, 28), (2013, 28, 40))}))
            keep[nm, bad] = q
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.set_index(["形", "約定"]).round(2).T.to_string())
    pd.DataFrame({nm: v for (nm, bad), v in keep.items() if not bad}, index=pd.period_range("2010-09", "2013-12", freq="M")).round(0).to_csv(os.path.join(OUT, "months.csv"))
    part = pd.DataFrame({"夜の株5": Q.month(night[5][0])[m], "夜の株10": Q.month(night[10][0])[m], "昼の株5": J.DAY * Q.month(noon[5][0])[m], "昼の株10": J.DAY * Q.month(noon[10][0])[m], "ドル円": np.median(H["b"][:, h], 0), "ユーロドル": np.median(H["e"][:, h], 0), "金（1口）": .75 * np.median(H["g"][:, h], 0), "高配当株（1口）": np.ravel(S.yields(1., 2.))[m]})
    print("柱ごとの、1年の円・手堅さ・いちばん悪い月\n" + pd.DataFrame({k: dict(一年=12 * v.mean(), 手堅さ=stab(v), 悪い月=v.min(), 二〇一一年三月=v.iloc[6]) for k, v in part.items()}).round(2).to_string())
    part.round(0).to_csv(os.path.join(OUT, "parts.csv"), index=False)
    both = night[5][0] + J.DAY * noon[5][0]
    o = np.argsort(both)[:8]
    print("形 N5 の日本株2本の、いちばん悪い日：", "、".join(f"{day[k]} {both[k]:,.0f}円（夜 {night[5][0][k]:,.0f}・昼 {J.DAY * noon[5][0][k]:,.0f}）" for k in o))
    k = (day >= np.datetime64("2011-03-11")) & (day <= np.datetime64("2011-03-31"))
    E = pd.DataFrame({"日": day[k], "夜の株5": night[5][0][k], "昼の株5": J.DAY * noon[5][0][k], "夜の株10": night[10][0][k], "昼の株10": J.DAY * noon[10][0][k]})
    E.round(0).to_csv(os.path.join(OUT, "quake.csv"), index=False)
    print(E.round(0).to_string(index=False))
    k = (day > np.datetime64("2011-03-11")) & (day <= np.datetime64("2011-03-18"))
    a, w = T[(T.形 == "形 N5") & (T.約定 == "ふつう")].iloc[0], T[(T.形 == "形 N5") & (T.約定 == "1ティック不利")].iloc[0]
    n5, d5 = (P[(P.銘柄 == 5) & P.柱.str.startswith(c)].iloc[0] for c in ("夜", "昼"))
    U = [("1. 夜の株の選ぶ力がプラスで t が3以上", n5.選ぶ力 > 0 and n5.t >= 3, f"1晩 {n5.選ぶ力:.3f}%、t {n5.t:.1f}"),
         ("2. 昼の株の選ぶ力がプラスで t が2以上", d5.選ぶ力 > 0 and d5.t >= 2, f"1日 {d5.選ぶ力:.3f}%、t {d5.t:.1f}"),
         ("3. 形 N5 夕方版の手堅さが2.43以上・約定不利で1.887以上", a.手堅さ >= 2.43 and w.手堅さ >= 1.887, f"{a.手堅さ:.2f}・{w.手堅さ:.2f}"),
         ("4. 月末の落ち込みが6.0万円に届かない（24通りの時刻のどれでも）", a.月末の一番深い落ち込み < 60000, f"いちばん深くて {a.月末の一番深い落ち込み / 1e4:.1f}万円、真ん中 {a.落ち込みの真ん中 / 1e4:.1f}万円"),
         ("5. 震災の週の日本株2本の損が10万円以内", both[k].sum() >= -100000, f"{both[k].sum() / 1e4:+.1f}万円")]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in U:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(learn=learn, run=run)[CMD]()
