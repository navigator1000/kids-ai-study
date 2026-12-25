#!/usr/bin/env python3
"""形 D の毎日の一覧（きょうの引けで買う銘柄）を作る（第165部、2026-12-25）。計画書 research/form_d_start.md。

使い方（<置き場> は pb_lab.py と同じ。<直近> は銘柄ごとの直近5日の日足 json の場所）
  python3 -I -W ignore project/tools/pe_lab.py build <kn の npz> <sv の npz> <kw の npz> <直近> <新しい kn の npz> <新しい kw の npz>
      直近の日足（今日の始値まで）を、保存してある値段の後ろに足す
  python3 -I -W ignore project/tools/pe_lab.py model <kn の npz> <sv の npz> <kw の npz> <置き場> <年>
      その年に使う式を、前の年の12月までの行だけで学んで保存する（pb_lab.py learn と同じ）
  python3 -I -W ignore project/tools/pe_lab.py today <新しい kn の npz> <sv の npz> <新しい kw の npz> <置き場> <年> [<一覧を書く csv>] [<何日前から>]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
FORM = {"D": (10, 295_312), "D5": (5, 253_125)}


def build():
    sys.argv = ["x", "none", *ARG[:3]]
    import kw_lab as W
    z, lim = np.load(ARG[0]), np.load(ARG[2])
    days, code = z["days"], [str(c) for c in z["code"]]
    J = {f[:-5]: json.load(open(os.path.join(ARG[3], f))) for f in os.listdir(ARG[3])}
    one = lambda c: {(t + 32400) // 86400: tuple(np.nan if J[c]["q"][k][i] is None else J[c]["q"][k][i] for k in ("open", "close", "volume")) for i, t in enumerate(J[c]["t"])}      # noqa: E731
    new = np.array([d for d in sorted(one("1306")) if d > days[-1]], days.dtype)
    T, n = len(days), len(new)
    A = {k: np.concatenate([z[k], np.full((n, len(code)), 0 if k == "D" else np.nan, z[k].dtype)]) for k in "OCVD"}
    U, E, tick, yen = (np.concatenate([lim[k], np.full((n, len(code)), 0 if lim[k].dtype == bool else np.nan, lim[k].dtype)]) for k in ("up", "err", "tick", "yen"))
    e = one("1306")
    etf = np.concatenate([z["etf"], np.array([e[d][:2] for d in new], z["etf"].dtype)])
    bad, got, old = [], 0, A["C"].astype(float)
    for j, c in enumerate(code):
        if c not in J:
            continue
        x = one(c)
        k = [(T - 3 + a, d) for a, d in enumerate(days[-3:]) if d in x and x[d][1] > 0 and old[T - 3 + a, j] > 0]
        if any(abs(x[d][1] / old[i, j] - 1) > .005 for i, d in k) or J[c]["e"].get("splits"):
            bad.append(c)                                                # 分割などで、保存してある値段と基準が違う
            continue
        got += 1
        for a, d in enumerate(new):
            if d in x and x[d][2] and x[d][2] > 0 and x[d][0] and x[d][1]:
                A["O"][T + a, j], A["C"][T + a, j] = x[d][0], x[d][1]
                A["V"][T + a, j] = x[d][1] * x[d][2]
        for v in J[c]["e"].get("dividends", {}).values():
            q = np.flatnonzero(new == (v["date"] + 32400) // 86400)
            if len(q):
                A["D"][T + q[0], j] = v["amount"]
    C = A["C"].astype(float)
    for i in range(T, T + n):
        pc, cl, o = C[i - 1], C[i], A["O"][i].astype(float)
        w = W.LIM_W[np.searchsorted(W.LIM_T, np.nan_to_num(pc, nan=1), side="right")]
        tk = W.TICK_W[np.searchsorted(W.TICK_T, np.nan_to_num(cl, nan=1), side="left")]
        U[i], tick[i], yen[i] = cl >= pc + w - .6, tk / cl, cl
        E[i] = (o > pc + w + 1.5 * tk) | (o < pc - w - 1.5 * tk)
    np.savez(ARG[4], days=np.concatenate([days, new]), etf=etf, code=z["code"], name=z["name"], **A)
    np.savez(ARG[5], up=U, err=E, tick=tick, yen=yen)
    print("足した日", [str(np.datetime64(int(d), "D")) for d in new], "　銘柄", got, "　基準が違うので外した銘柄", bad)


def model():
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    sys.argv = ["x", "none", *ARG[:4]]
    import pb_lab as P
    z, Y = np.load(os.path.join(ARG[3], "tab_main.npz")), int(ARG[4])
    X = np.load(os.path.join(ARG[3], "tab_main_X.npy"), mmap_mode="r")
    yr = np.load(os.path.join(ARG[3], "days.npz"))["year"]
    n = int(np.searchsorted(yr[z["s"]], Y))
    k = np.isfinite(z["y"][:n])
    m = HistGradientBoostingRegressor(**P.TREE).fit(np.asarray(X[:n])[k], z["y"][:n][k])
    old = np.load(os.path.join(ARG[3], f"score_{Y}.npz"))
    e = np.flatnonzero(yr[z["i"]] == Y)
    print("保存した点数とのいちばん大きい違い", float(np.abs(m.predict(np.asarray(X[e])) - old["main_tree"]).max()))
    joblib.dump(dict(w=old["w"], tree=m), os.path.join(ARG[3], f"model_{Y}.joblib"))


def today():
    import joblib
    sys.argv = ["x", "none", *ARG[:4]]
    import pb_lab as P
    M, W, K, R = P.M, P.W, P.K, P.R
    M.ready()
    P.more()
    q = joblib.load(os.path.join(ARG[3], f"model_{ARG[4]}.joblib"))
    last, back, out = len(M.DAY) - 1, int(ARG[6]) if len(ARG) > 6 else 0, []
    for i in range(last - back, last + 1):
        J = M.pool(i, *M.MAIN)
        X = P.sheet(i, J)
        a, b = X @ q["w"], q["tree"].predict(X)
        o = np.argsort(-(P.pos(a) + P.pos(b)), kind="stable")[:10]
        for f, (n, put) in FORM.items():
            for r, c in enumerate(J[o[:n]]):
                sh = int(min(np.floor(put / n / W.YEN[i - 1, c]), 99))
                g = W.N[i + 1, c] if i < last else np.nan
                out.append(dict(形=f, 買う日=str(M.DAY[i]), 順位=r + 1, 銘柄=str(K.CODE[c]), 会社=str(K.NAME[c])[:28], 株数=sh, 前の日の終値=round(float(W.YEN[i - 1, c]), 1), 今朝の窓=round(100 * float(M.N[i, c]), 2), 買った値段=round(float(R.LAST[i, c]), 1) if i < last else np.nan,
                                夜の成績=round(100 * float(g), 3) if np.isfinite(g) else np.nan, 円=round(float(g * R.LAST[i, c] * sh)) if np.isfinite(g) else np.nan, 範囲の銘柄=len(J), 範囲の平均=round(100 * float(np.nan_to_num(W.N[i + 1, J]).mean()), 3) if i < last else np.nan))
    T = pd.DataFrame(out)
    for (f, d), g in T.groupby(["形", "買う日"]):
        print(f"\n形 {f}　{d} の引けで買う（範囲{g.範囲の銘柄.iloc[0]}銘柄、使うお金 約{(g.株数 * g.前の日の終値).sum():,.0f}円）" + (f"　→ 結果 {g.円.sum():+,.0f}円（10銘柄の平均{g.夜の成績.mean():+.3f}%、範囲の平均{g.範囲の平均.iloc[0]:+.3f}%）" if g.円.notna().any() else "　→ まだ結果は出ていない"))
        print(g.drop(columns=["形", "買う日", "範囲の銘柄", "範囲の平均"]).to_string(index=False))
    if len(ARG) > 5 and ARG[5] != "-":
        T.to_csv(ARG[5], index=False)


if __name__ == "__main__":
    dict(build=build, model=model, today=today)[CMD]()
