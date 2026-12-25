#!/usr/bin/env python3
"""形 D・D5 の守りと、別の学び方の道具（LightGBM）での確かめ（第165部、2026-12-25）。計画書 research/form_d_start.md。

使い方（<置き場> は pb_lab.py と同じ）
  python3 -I -W ignore project/tools/pf_lab.py month  <kn の npz> <sv の npz> <kw の npz> <置き場> <書き出す npz>
  python3 -I -W ignore project/tools/pf_lab.py lgb    <kn の npz> <sv の npz> <kw の npz> <置き場> <lightgbm の場所> <年,年,…>
  python3 -I -W ignore project/tools/pf_lab.py second <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/pf_lab.py guard  <month が書いた npz> <sv の npz> <D または D5>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "form_d_start")
FORM = dict(D=(10, 1.75), D5=(5, 1.5))                                   # 銘柄の数、夜の株の口（1口＝16万8,750円）
COL = "L 半分ずつ"
KEYS = ("yen", "tick", "y2", "y4", "y0")


def legs(P):
    """形ごとの、夜の株の円・1ティックの円と、高配当株の円（往復2・4・0ティック）"""
    import pc_lab as C
    o = {}
    for f, (n, a) in FORM.items():
        m0, tk = C.nights([COL], n, a * P.R.PUT)[COL]
        o.update({f"{f}_yen": m0, f"{f}_tick": tk})
        o.update({f"{f}_y{int(t)}": P.Q.month(P.A.leg(3, 0, one=(4 - a) / 3 * P.R.PUT / 9, times=t)[0]) for t in (2.0, 4.0, 0.0)})
    return o


def lab():
    sys.argv = ["x", "none", *ARG[:4]]
    import pc_lab
    pc_lab.M.ready()
    return pc_lab.P


def month():
    np.savez_compressed(ARG[4], **legs(lab()))


def lgb():
    """pb_lab.py learn と同じ表・同じ行・同じ設定で、決定木の道具だけを替える"""
    sys.path.insert(0, ARG[4])
    import lightgbm as g
    z, X = np.load(os.path.join(ARG[3], "tab_main.npz")), np.load(os.path.join(ARG[3], "tab_main_X.npy"), mmap_mode="r")
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    for Y in map(int, ARG[5].split(",")):
        n = int(np.searchsorted(yr[z["s"]], Y))
        k = np.flatnonzero(np.isfinite(z["y"][:n]))
        m = g.LGBMRegressor(max_depth=5, num_leaves=31, n_estimators=200, learning_rate=.05, min_child_samples=2000, min_child_weight=0, reg_lambda=50., random_state=0, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True)
        m.fit(np.asarray(X[:n])[k], z["y"][:n][k])
        old = dict(np.load(os.path.join(ARG[3], f"score_{Y}.npz")))
        t = m.predict(np.asarray(X[np.flatnonzero(yr[z["i"]] == Y)]))
        print(Y, "元の決定木との相関", round(float(np.corrcoef(t, old["main_tree"])[0, 1]), 4), flush=True)
        old["main_tree"] = t
        os.makedirs(os.path.join(ARG[3], "lgb"), exist_ok=True)
        np.savez(os.path.join(ARG[3], "lgb", f"score_{Y}.npz"), **old)


def second():
    P = lab()
    A0 = legs(P)
    for f in ("tab_main.npz", "tab_main_X.npy", "days.npz"):
        p = os.path.join(ARG[3], "lgb", f)
        if not os.path.exists(p):
            os.symlink(os.path.join(ARG[3], f), p)
    P.ARG[3] = os.path.join(ARG[3], "lgb")
    A1 = legs(P)
    H, dr, rows = np.load(ARG[1]), P.F.draws(), []
    tile = lambda v: np.tile(v, (P.HOLD, 1))                             # noqa: E731
    for nm, L in (("元の道具（sklearn）", A0), ("別の道具（LightGBM）", A1)):
        for f, (n, a) in FORM.items():
            b, m, t = (4 - a) / 3, L[f"{f}_yen"], L[f"{f}_tick"]
            for w, v, c, y in (("ふつう", m, .748, "y2"), ("約定が不利", m - t, .597, "y4")):
                q = P.Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), c), (tile(L[f"{f}_{y}"]), .75)], dr)
                rows.append(dict(道具=nm, 形=f, 場合=w, 夜の株だけ=P.stab(v[120:215]), **q))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "second.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    q = T[(T.道具 != rows[0]["道具"]) & (T.形 == "D") & (T.場合 == "ふつう")].iloc[0]
    print("○" if q.夜の株だけ >= 3.7 and q.割り引き十二月 >= 2.85 else "×", f"2. 別の道具でも、夜の株だけ3.7以上・割り引き＋12月2.85以上 ： {q.夜の株だけ:.2f}・{q.割り引き十二月:.2f}")


def guard():
    sys.argv = ["x", "none", "a", "b", "c"]
    import op_lab as G
    f = ARG[2]
    Z, H, (_, a), YEN = np.load(ARG[0]), np.load(ARG[1]), FORM[f], 168_750
    b = (4 - a) / 3
    W, N, JA = dict(b=1, e=1, g=.75 * b, t=.75 * b), {k: Z[f"{f}_{k}"] for k in KEYS}, {**G.JA, "n": "夜だけの日本株（点数 L）"}
    i, j = np.arange(120) % 24, np.arange(120)
    c5 = dict(zip("besgt", H["cut"]))
    cut = dict(b=c5["b"], e=c5["e"], n=G.CUT_N, y=G.CUT_Y, g=c5["g"], t=c5["t"])
    V = {k: v * H[k][i][:, 108:] for k, v in W.items()}
    V["n"], V["y"] = np.tile(N["yen"][120:215], (120, 1)), np.tile(N["y2"][120:215], (120, 1))
    mean = {k: v.mean(1, keepdims=True) for k, v in V.items()}
    dead = dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0.0, t=0.0, n=-N["tick"][120:215].mean(), y=-(N["y0"] - N["y2"])[120:215].mean())
    good, bad = {k: v - (1 - cut[k]) * mean[k] for k, v in V.items()}, {k: v - mean[k] + dead[k] for k, v in V.items()}
    rng = np.random.default_rng(131)                                     # 第131・154・161部と同じくじ
    p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    Q = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in V for d in (0, 1)}
    tot = lambda x: sum(Q[k, int(k in x)] for k in V)                    # noqa: E731
    R = []
    for nm, x in (("6つとも効いている（割り引き）", ""), *((f"{JA[k]}だけ効かない", k) for k in JA), ("日本株の2つが同時に効かない", "ny"), ("国内FX の2つが同時に効かない", "be"), ("全部効かない", "benygt")):
        y = tot(x)[:, :12].sum(1)
        R.append(dict(世界=nm, 記号=x, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
    R = pd.DataFrame(R)
    R.round(1).to_csv(os.path.join(OUT, f"worlds_{f}.csv"), index=False)
    print(f"形 {f}\n" + R.round(1).to_string(index=False))
    L = []
    for nm, g, d, st in (("全体（6つの合計）", tot(""), tot("benygt"), 1000), *((JA[k], Q[k, 0], Q[k, 1], 500) for k in "beny")):
        x = G.line(g, st)
        L.append(dict(線=nm, 円=x, 間違ってやめる3年=G.hit(g, x, 36), 気づける1年=G.hit(d, x, 12), 気づける2年=G.hit(d, x, 24), 気づける3年=G.hit(d, x, 36)))
    L = pd.DataFrame(L)
    L.round(1).to_csv(os.path.join(OUT, f"stops_{f}.csv"), index=False)
    print(L.round(1).to_string(index=False))
    deep, x = G.fall(sum(V.values())).max(1), L.円[0]
    f1 = lambda k: 12 * float(np.median(mean[k])) * cut[k]               # noqa: E731
    r12 = np.convolve(N["yen"][120:215], np.ones(12), "valid")
    b8 = dict(夜だけの日本株=float(r12.min()), 高配当株=-.5 * b * YEN, 金=-.15 * b * YEN, 暗号資産のトレンド=0.0, ドル円=f1("b"), ユーロドル=f1("e"))
    print("2008年のような年の1年の合計（円。夜の株は2019年からのいちばん悪い12か月）", {k: round(v) for k, v in b8.items()}, "合計", round(sum(b8.values())))
    y = {q: float(np.median(sum(V.values())[:, 12 * (q - 2019):12 * (q - 2018)].sum(1))) for q in range(2019, 2027)}
    pd.DataFrame(dict(年=list(y), 円=list(y.values()))).round(-2).to_csv(os.path.join(OUT, f"years_{f}.csv"), index=False)
    print("年ごとの円（割り引きなし、2026年は11月まで）", {k: round(v, -2) for k, v in y.items()})
    one = R[R.記号.str.len() == 1]
    T = [("3. どれか1つが効かなくなっても、1年の真ん中がプラスで、マイナスが20%以下", bool((one.一年の真ん中 > 0).all() and one.一年のマイナス.max() <= 20), f"いちばん低い真ん中{one.一年の真ん中.min():,.0f}円、いちばん多いマイナス{one.一年のマイナス.max():.1f}%"),
         ("4. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", L.気づける2年[0] >= 70, f"線{x:,.0f}円、{L.気づける2年[0]:.0f}%"),
         ("5. 本当の並びで、全体の線に触れる組が10%以下", (deep >= x).mean() <= .10, f"{100 * (deep >= x).mean():.1f}%（いちばん深い月末の落ち込みの真ん中{np.median(deep):,.0f}円）")]
    pd.DataFrame(T, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, f"lines_{f}.csv"), index=False)
    for v in T:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dict(month=month, lgb=lgb, second=second, guard=guard)[CMD]()
