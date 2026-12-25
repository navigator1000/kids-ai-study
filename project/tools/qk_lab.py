#!/usr/bin/env python3
"""点数の式を学び直さなかったら（第197部、2026-12-25）。計画書 research/old_model.md。

使い方（<置き場> は pz_lab.py と同じ。model_<年>.joblib が、置き場・置き場/day・置き場/wk に毎年ぶんあること）
  python3 -I -W ignore project/tools/qk_lab.py make <置き場> <新しい置き場の親> <old1|old2|fix>              古い式で点数を付け直す
  python3 -I -W ignore project/tools/qk_lab.py run  <kn の npz> <sv の npz> <kw の npz> <使う置き場> <1時間足（501〜2000位）> <名前>
  python3 -I -W ignore project/tools/qk_lab.py judge
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "old_model")
RULE = dict(old1=lambda Y: Y - 1, old2=lambda Y: Y - 2, fix=lambda Y: 2019)     # model_Y は Y の前の年までで学んだ式
JA = dict(now="いまの決まり（毎年学び直す）", old1="1年忘れ", old2="2年忘れ", fix="ずっと同じ（2018年まで）")


def make():
    import joblib
    src, dst, f = os.path.abspath(ARG[0]), os.path.join(ARG[1], ARG[2]), RULE[ARG[2]]
    for sub in ("", "day", "wk"):
        a, b = os.path.join(src, sub), os.path.join(dst, sub)
        os.makedirs(b, exist_ok=True)
        for n in os.listdir(a):
            y = n.split("_")[-1][:4]
            new = n.startswith(("score_20", "score5_20")) and int(y) >= 2019
            if not new and n not in ("day", "wk") and not os.path.lexists(os.path.join(b, n)):
                os.symlink(os.path.realpath(os.path.join(a, n)), os.path.join(b, n))
    yr = np.load(os.path.join(src, "days.npz"))["year"]
    t, X = np.load(os.path.join(src, "tab_main.npz")), np.load(os.path.join(src, "tab_main_X.npy"), mmap_mode="r")
    U, E = (np.load(os.path.join(src, p), mmap_mode="r") for p in ("day/tab_X.npy", "wk/E.npy"))
    for Y in range(2019, 2027):
        q = joblib.load(os.path.join(src, f"model_{f(Y)}.joblib"))
        e = np.flatnonzero(yr[t["i"]] == Y)
        x = np.asarray(X[e])
        o = dict(main_lin=x @ q["w"], main_tree=q["tree"].predict(x), w=q["w"])
        if f(Y) == Y:
            d = np.load(os.path.join(src, f"score_{Y}.npz"))
            print(Y, "同じ年の式なら、保存した点数と同じか", float(np.abs(o["main_tree"] - d["main_tree"]).max()), float(np.abs(o["main_lin"] - d["main_lin"]).max()))
        np.savez(os.path.join(dst, f"score_{Y}.npz"), **o)
        e = np.load(os.path.join(src, "day", f"score_{Y}.npz"))["e"]
        x, q = np.asarray(U[e]), joblib.load(os.path.join(src, "day", f"model_{f(Y)}.joblib"))
        np.savez(os.path.join(dst, "day", f"score_{Y}.npz"), e=e, lin=x @ q["w"], tree=q["tree"].predict(x), w=q["w"])
        k = np.load(os.path.join(src, "wk", f"score5_{Y}.npz"))["e"]
        assert np.array_equal(e, k)
        np.savez(os.path.join(dst, "wk", f"score5_{Y}.npz"), e=e, tree=joblib.load(os.path.join(src, "wk", f"model_{f(Y)}.joblib")).predict(np.hstack([x, np.asarray(E[e])])))
        print(Y, "年に使った式", f(Y), flush=True)


def run():
    name = ARG[5]
    sys.argv = ["x", "run", *ARG[:5]]
    import qh_lab as L_                                                  # noqa: E402
    G, S, D, Q, R, Z, stab = L_.G, L_.S, L_.D, L_.Q, L_.R, L_.Z, L_.stab
    H = np.load(ARG[1])
    i = np.arange(120) % 24
    D.load(range(2019, 2027))
    H1 = G.bars(ARG[4])[0]
    P = {}
    for n in (10, 5):
        n0, _ = D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R.PUT)["L 半分ずつ"]
        P[f"n{n}"] = n0 / S.NIGHT[n], .748
        P[f"d{n}"] = G.swap(H1, n)[2], .75
    P["y"] = np.ravel(S.yields(1., 2.)), .75
    Z.ready()
    P["h"] = Z.cases(Z.table(range(2014, 2027)), 2 * R.PUT)["ふつう"] / 2, .75
    c5, dec = dict(zip(Q.FIVE, H["cut"])), dict(zip(Q.FIVE, H["dec"]))
    w = {5: (4 - 1.5 - G.DAY) / 3, 10: (4 - 1.75 - G.DAY) / 3}
    FORM = {"形 D5": dict(g=.625, t=.625, y=2.5 / 3, n5=1.5), "形 D": dict(g=.5625, t=.5625, y=.75, n10=1.75),
            "形 N5": dict(g=.75 * w[5], t=.75 * w[5], y=w[5], n5=1.5, d5=G.DAY), "形 N": dict(g=.75 * w[10], t=.75 * w[10], y=w[10], n10=1.75, d10=G.DAY), "形 T": dict(g=.75, t=.75, h=2)}
    rows = []
    for nm, q in FORM.items():
        x, y, e = 0., 0., 0.
        for k, a in {**dict(b=1, e=1), **q}.items():
            v, c, z = (H[k][i][:, 108:], c5[k], dec[k]) if k in Q.FIVE else (P[k][0][None, 120:215], P[k][1], P[k][0][215])
            x, y, e = x + a * v, y + a * (v - (1 - c) * v.mean(1, keepdims=True)), e + a * z
        rows.append(dict(使い方=JA[name], 形=nm, 割り引き十二月=np.median([stab(np.r_[v, e]) for v in y]), 一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 一年=12 * float(np.median(y.mean(1)))))
    T = pd.DataFrame(rows)
    A = pd.DataFrame([dict(使い方=JA[name], 柱=k, 安定度=stab(P[k][0][120:215]), 直近2年の安定度=stab(P[k][0][192:215]), 一年=12 * P[k][0][120:215].mean(), 直近2年の一年=12 * P[k][0][192:215].mean()) for k in ("n5", "n10", "d5", "d10", "h")])
    os.makedirs(OUT, exist_ok=True)
    T.round(4).to_csv(os.path.join(OUT, f"forms_{name}.csv"), index=False)
    A.round(4).to_csv(os.path.join(OUT, f"legs_{name}.csv"), index=False)
    print(T.round(2).to_string(index=False)); print(A.round(2).to_string(index=False))      # noqa: E702


def judge():
    T, A = (pd.concat([pd.read_csv(os.path.join(OUT, f"{p}_{k}.csv")) for k in JA]) for p in ("forms", "legs"))
    t, a = T.set_index(["使い方", "形"]).割り引き十二月, A.set_index(["使い方", "柱"])
    now, V = t[JA["now"]], []
    for k, r, nm in (("old1", .95, "1. 1年忘れでも95%以上"), ("fix", .80, "2. ずっと同じでも80%以上")):
        for f in ("形 D5", "形 N5", "形 T"):
            V.append(dict(線=f"{nm}：{f}", 通ったか=bool(t[JA[k], f] >= r * now[f]), 数字=f"{t[JA[k], f]:.2f}（いま{now[f]:.2f}、線{r * now[f]:.2f}）"))
    x = a.loc[(JA["fix"], "n5")].直近2年の安定度
    V.append(dict(線="3. ずっと同じでも、夜の株5銘柄の直近2年の安定度が2.0以上", 通ったか=bool(x >= 2), 数字=f"{x:.2f}（いま{a.loc[(JA['now'], 'n5')].直近2年の安定度:.2f}）"))
    V = pd.DataFrame(V)
    V.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(T.pivot(index="形", columns="使い方", values="割り引き十二月")[list(JA.values())].round(2).to_string())
    print(A.pivot(index="柱", columns="使い方", values="安定度")[list(JA.values())].round(2).to_string())
    print(A.pivot(index="柱", columns="使い方", values="直近2年の安定度")[list(JA.values())].round(2).to_string())
    for _, v in V.iterrows():
        print("○" if v.通ったか else "×", v.線, "：", v.数字)


if __name__ == "__main__":
    dict(make=make, run=run, judge=judge)[CMD]()
