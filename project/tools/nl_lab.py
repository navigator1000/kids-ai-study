#!/usr/bin/env python3
"""100株の注文は、寄りと引けの値段をどれだけ動かすか（第138部、2026-12-25）。計画書 research/auction_size.md。

使い方
  python3 -I -W ignore project/tools/nl_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz> <1分足の json の置き場> <銘柄ごとの npz の置き場>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "steady", *ARG[:3]]
import nj_lab as J                                                       # noqa: E402
sys.argv = ["x", "run", *ARG[:3]]
import nc_lab as S9                                                      # noqa: E402
F, R, W, K, r4, month, HOLD = J.F, J.R, J.W, J.K, J.r4, J.month, J.HOLD
OUT = os.path.join(HERE, "..", "research", "auction_size")
MINE, PART = 100, 10                                                     # 自分の株数。全体の1/PARTになったら、まるまる1段動かすと見る


def measure():
    rows = []
    for f in sorted(os.listdir(ARG[3])):
        c = f[:-5]
        q = json.load(open(os.path.join(ARG[3], f)))
        ts = np.array(q["t"]) + 32400
        one = np.unique(ts, return_index=True)[1]
        z = np.load(os.path.join(ARG[4], c + ".npz"))
        day = {int(a): (b, p) for a, b, p in zip(z["t"], z["v"][4], z["v"][3])}
        for k in np.unique(ts // 86400):
            i = [a for a in one if ts[a] // 86400 == k and q["o"][a] is not None and ts[a] % 86400 < 15.45 * 3600]
            if len(i) < 5 or int(k) not in day:
                continue
            v = [q["v"][a] or 0 for a in i]
            tot = 0
            for n, w in enumerate(v):                                    # 「その日のそこまでの合計」が1分に丸ごと入る誤りを直す（第118部と同じ）
                tot = w if n >= 10 and w >= .98 * tot else tot + w
            vol, px = day[int(k)]
            if v[0] <= 0 or tot > vol:
                continue
            tick = float(W.TICK_W[np.searchsorted(W.TICK_T, px, side="left")])
            p = np.array([q["c"][a] for a in i], float)
            s = np.abs(np.diff(p))
            s = s[s > .01] / tick
            step = float(np.median(s)) if len(s) else 1.0
            shut = vol - tot
            rows.append(dict(銘柄=c, 日=str(np.datetime64(int(k), "D")), 値段=px, ティックの割合=100 * tick / px, 一日の出来高=vol, 寄りから5分=v[0], 引け=shut, 一段のティック=step,
                             寄りの費用=step * min(1, MINE / v[0] * PART), 引けの費用=step * (min(1, MINE / shut * PART) if shut > 0 else 1)))
    return pd.DataFrame(rows)


def run():
    os.makedirs(OUT, exist_ok=True)
    T = measure()
    T.round(3).to_csv(os.path.join(OUT, "days.csv"), index=False)
    g = T.groupby("銘柄").agg(日数=("日", "size"), 値段=("値段", "median"), 一日の出来高=("一日の出来高", "median"), 寄りから5分=("寄りから5分", "median"), 引け=("引け", "median"), 一段のティック=("一段のティック", "median"), 寄りの費用=("寄りの費用", "mean"), 引けの費用=("引けの費用", "mean"))
    g.round(2).to_csv(os.path.join(OUT, "stocks.csv"))
    print(g.round(2).to_string())
    a, b, c0 = 100 * (T.引け >= 5 * MINE).mean(), 100 * (T.寄りから5分 >= 5 * MINE).mean(), 100 * (T.引け <= 0).mean()
    cost = T.寄りの費用.mean() + T.引けの費用.mean()
    print("銘柄×日", len(T), "　引けの出来高の真ん中", T.引け.median(), "下から1割", T.引け.quantile(.1), "　寄りから5分の真ん中", T.寄りから5分.median(), "下から1割", T.寄りから5分.quantile(.1), "　1段の真ん中（ティック）", T.一段のティック.median(),
          "\n1晩の費用（ティック）：寄り", r4(T.寄りの費用.mean(), 3), "＋引け", r4(T.引けの費用.mean(), 3), "＝", r4(cost, 3), "　値段に対して", r4(((T.寄りの費用 + T.引けの費用) * T.ティックの割合).mean(), 3) + "%")
    S9.load()
    S9.use("e")
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    A = [dict(形="いまの1位（国内だけの形）", 費用=0, **F.home(H, dr=dr))]
    take = {}
    for nm, q in J.FORMS.items():
        Z = [J.unit(o, q["n"], q["cap"]) for o in range(HOLD)]
        m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
        for lab, f in (("費用なし", 0), ("測った費用", cost), ("測った費用の2倍", 2 * cost)):
            u = m - f * tk
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)) if u[on].mean() > 0 else 0.0, dict(V1=.88, V2=.93)[nm[:2]])
            Y = np.array([month(r - f * t) for r, t, *_ in Z])
            take[nm[:2], lab] = a_ = J.total(H, q, Y, cut, dr)
            A.append(dict(形=f"{nm[:2]}e、{lab}", 費用=f, 夜だけの二〇一九年から=pd.DataFrame([K.five(v) for v in Y]).median().二〇一九年から, 一年の夜の円=Y[:, 120:215].mean() * 12, **a_))
    B = pd.DataFrame(A).set_index("形")
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(B.round(2).T.to_string())
    x, y = take["V2", "測った費用"], take["V2", "測った費用の2倍"]
    G = [("1. 引けの出来高が500株以上の日が80%以上", a >= 80, f"{r4(a, 1)}%"), ("2. 寄りから5分の出来高が500株以上の日が80%以上", b >= 80, f"{r4(b, 1)}%"), ("3. 引けに1株も約定しなかった日が5%以下", c0 <= 5, f"{r4(c0, 1)}%"),
         ("4. 測った費用を払っても、2.32以上・窓3.38以上", x["割り引き十二月"] >= 2.32 and round(x["一位の窓"], 2) >= 3.38, f"{r4(x['割り引き十二月'])}・{r4(x['一位の窓'])}"),
         ("5. 費用が2倍でも、1.887以上・窓2.88以上", y["割り引き十二月"] >= 1.887 and y["一位の窓"] >= 2.88, f"{r4(y['割り引き十二月'])}・{r4(y['一位の窓'])}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g_ in G:
        print("○" if g_[1] else "×", g_[0], "：", g_[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
