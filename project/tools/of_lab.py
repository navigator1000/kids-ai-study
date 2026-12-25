#!/usr/bin/env python3
"""夜だけの日本株を、弱い曜日・月の中の弱い時期だけ休む（第147部、2026-12-25）。計画書 research/night_week.md。

使い方
  python3 -I -W ignore project/tools/of_lab.py look|run <kn の npz> <sv の npz> <kw の npz> <S&P500 の日足の json> <指数の日足の json の置き場>
    look：2018年までの数字だけ。後ろの2つは nx_lab を読み込むためだけに使う
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import nx_lab as X                                                       # noqa: E402
A, F, W, K, G9, stab, r4, month = X.A, X.F, X.W, X.K, X.G9, X.stab, X.r4, X.month
OUT = os.path.join(HERE, "..", "research", "night_week")


def masks():
    """休む晩（売る日の番号でそろえる）。買う日の曜日・月の何営業日目か・次の営業日までの日数"""
    d = W.DAY.astype("datetime64[D]")
    buy = np.r_[d[0], d[:-1]]
    wd = (buy.astype(int) + 3) % 7                                       # 0＝月曜
    mo = buy.astype("datetime64[M]").astype(int)
    n = np.zeros(len(buy), int)
    for i in range(1, len(buy)):
        n[i] = n[i - 1] + 1 if mo[i] == mo[i - 1] else 1
    gap = np.r_[1, (d[1:] - d[:-1]).astype(int)]
    M = {"休まない": np.zeros(len(d), bool), **{f"{q}曜に買う晩を休む": wd == i for i, q in enumerate("月火水木金")}}
    for a, b, q in ((1, 5, "月の1〜5営業日目"), (6, 10, "月の6〜10営業日目"), (11, 15, "月の11〜15営業日目"), (16, 99, "月の16営業日目より後")):
        M[f"{q}に買う晩を休む"] = (n >= a) & (n <= b)
    M["次の営業日まで3日以上空く晩を休む"] = gap >= 3
    return M


def table(L, M, a, b, times=0):
    """形ごとの、a〜b 月の安定度（20通りの真ん中）と、休む晩・買う晩の平均"""
    k = (W.M >= a) & (W.M < b)
    base = np.mean([r - times * t for r, _, t, *_ in L], 0)
    rows = []
    for nm, m in M.items():
        s = np.median([stab(month((r - times * t) * ~m)[a:b]) for r, _, t, *_ in L])
        u, e = base[k & m], base[k & ~m]
        rows.append(dict(形=nm, 安定度=s, 休む晩の数_一年=(k & m).sum() / (b - a) * 12, 休む晩の平均円=u.mean() if len(u) else np.nan, 買う晩の平均円=e.mean(), 休む晩のt=X.tval(u) if len(u) else np.nan))
    return pd.DataFrame(rows).set_index("形")


def ready():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    W.DEEP = 3000
    return X.legs(A.BASE, np.zeros_like(W.N)), masks()


def look():
    L, M = ready()
    T = table(L, M, 19, 120)
    T.round(3).to_csv(os.path.join(OUT, "look_2010_2018.csv"))
    print(T.round(2).to_string())
    nm = T.安定度.idxmax()
    keep = T.安定度[nm] >= T.安定度["休まない"] + .1 and nm != "休まない"
    json.dump(dict(form=nm if keep else "休まない"), open(os.path.join(OUT, "pick.json"), "w"), ensure_ascii=False)
    print("選んだ形：", nm if keep else f"休まない（いちばん良い「{nm}」でも、差が0.1に届かない）")


def run():
    L, M = ready()
    nm = json.load(open(os.path.join(OUT, "pick.json")))["form"]
    m, no = M[nm], M["休まない"]
    H, dr = np.load(ARG[1]), F.draws()
    old, on = (W.M >= 19) & (W.M < 120), (W.M >= 120) & (W.M < 215)
    T = table(L, M, 120, 215)
    T["窓"] = table(L, M, 173, 215).安定度
    T["1ティック不利"] = table(L, M, 120, 215, 1).安定度
    T.round(3).to_csv(os.path.join(OUT, "from_2019.csv"))
    print(T.round(2).to_string())
    res, O = {}, [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    for a, k in (("土台（毎晩買う）", no), (nm, m)):
        for c in (0, 1):
            Z = [(r - c * t) * ~k for r, _, t, *_ in L]
            u = np.mean(Z, 0)
            cut = min(float(np.clip(u[old].sum() / old.sum() / (u[on].sum() / on.sum()), 0, 1)), X.CAP[c])
            res[a, c] = F.home(H, np.array([month(z) for z in Z]), cut, .75, dr)
            O.append(dict(形=a + ("" if c == 0 else "、1ティック不利"), 割り引き=cut, **res[a, c]))
    O = pd.DataFrame(O).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).T.to_string())
    gr = []
    for g, f in G9.GROUPS.items():
        if g[0] not in "ABC":
            continue
        S = X.legs(f, np.zeros_like(W.N))
        q = {"休まない": no, nm: m}
        a, b = table(S, q, 120, 215).安定度, table(S, q, 19, 120).安定度
        gr.append(dict(範囲=g, 毎晩_一九年から=a["休まない"], 休む_一九年から=a[nm], 毎晩_一八年まで=b["休まない"], 休む_一八年まで=b[nm]))
    gr = pd.DataFrame(gr).set_index("範囲")
    gr.round(3).to_csv(os.path.join(OUT, "groups.csv"))
    print(gr.round(2).to_string())
    better = int((gr.休む_一九年から > gr.毎晩_一九年から).sum())
    rng = np.random.default_rng(147)
    d = np.flatnonzero(on)
    n = int(m[d].sum())
    fake = []
    for _ in range(1000):
        k = np.zeros(len(m), bool)
        k[rng.choice(d, n, replace=False)] = True
        fake.append(np.median([stab(month(r * ~k)[120:215]) for r, *_ in L[::4]]))
    p95, real, base = float(np.quantile(fake, .95)), T.安定度[nm], T.安定度["休まない"]
    a, b = res[nm, 0], res[nm, 1]
    G = [("1. 2019年からで＋0.1以上・窓でも下がらない", real >= base + .1 and T.窓[nm] >= T.窓["休まない"], f"{r4(real)}・{r4(T.窓[nm])}（毎晩 {r4(base)}・{r4(T.窓['休まない'])}）"),
         ("2. いまの1位に足して、2.32以上・窓3.38以上", a["割り引き十二月"] >= 2.32 and round(a["一位の窓"], 2) >= 3.38, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}"),
         ("3. 1ティック不利でも、土台（1.89・3.07）以上", round(b["割り引き十二月"], 2) >= 1.89 and round(b["一位の窓"], 2) >= 3.07, f"{r4(b['割り引き十二月'])}・{r4(b['一位の窓'])}"),
         ("4. 見ていない3つの範囲のうち2つ以上で上がる", better >= 2, f"{better}つ"), ("5. にせ物1,000通りの95%より高い", real > p95, f"{r4(real)}（95% {r4(p95)}）")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(look=look, run=run)[CMD]()
