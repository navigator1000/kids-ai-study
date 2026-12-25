#!/usr/bin/env python3
"""2026年に夜の株の選ぶ力が弱く見えた理由と、健康診断のものさしを「仲間との差」に替えるか（第241部、2026-12-26）。計画書 research/why_2026.md。

使い方（引数は sj_lab.py と同じ11個）
  python3 -I -W ignore project/tools/sp_lab.py series <11個>     日ごとの、範囲の平均との差・仲間との差・買う銘柄の上がり（2014〜26年）
  python3 -I -W ignore project/tools/sp_lab.py run    <11個>     線1〜3と、年ごとの表
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "why_2026")
sys.argv = ["x", "none", *ARG]
import rn_lab as B                                                       # noqa: E402
V, M, W, L, LN = B.V, B.M, B.W, B.L, B.LN
NEED = 3                                                                 # 仲間が3銘柄に満たない組は数えない


def series():
    """仲間＝夜の値動きの大きさ・昼の値動きの大きさ・売買代金の順位を、それぞれ5つに分けて、3つとも同じ組の銘柄（上位50は除く）"""
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    z, score = np.load(os.path.join(ARG[3], "tab_main.npz")), L.ranks("main")
    for Y in range(2014, 2018):
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j = z["i"][q["e"]], z["j"][q["e"]]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(q["lin"][a:b]) + L.P.pos(q["tree"][a:b])) / 2
    mean = {k: pd.DataFrame(score).rolling(k, min_periods=1).mean().to_numpy() for k in (2, 3)}
    sway = [pd.DataFrame(v).rolling(60, min_periods=40).std().to_numpy() for v in (M.N, M.X)]
    five = lambda v: np.minimum((v * 5).astype(int), 4)                  # noqa: E731
    o = []
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2014-02-01"))), len(M.DAY)):
        e = int(M.NEXT[i])
        if e >= len(M.DAY) or len(M.pool(i, *M.POOLS[LN])) < 200:
            continue
        P = V.pool0(i, *M.POOLS[LN])
        v = mean[3][i - 1, P]
        if np.isfinite(v).sum() < 200:
            continue
        r = np.where(np.isfinite(M.N[i, P]), 100 * np.nan_to_num(W.N[e, P]), np.nan)
        order = np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")
        top, rk = np.isin(np.arange(len(P)), order[:50]), np.arange(len(P)) / len(P)      # P は売買代金の大きい順
        a, b = (pd.Series(s[i - 1, P]).rank(pct=True).fillna(.5).to_numpy() for s in sway)
        g = pd.DataFrame(dict(c=five(a) * 25 + five(b) * 5 + five(rk), r=r, t=top)).dropna()
        k = g[g.t].join(g[~g.t].groupby("c").r.agg(["mean", "count"]), on="c")
        k = k[k["count"] >= NEED]
        five2 = np.argsort(-np.nan_to_num(mean[2][i - 1, P], nan=-9), kind="stable")[:5]
        o.append(dict(日=str(M.DAY[e])[:10], 範囲=np.nanmean(r), 上位50=np.nanmean(r[top]), 上位10=np.nanmean(r[order[:10]]), 上位5=np.nanmean(r[five2]), 差=np.nanmean(r[top]) - np.nanmean(r),
                      仲間との差=(k.r - k["mean"]).mean(), 仲間のいる数=len(k), 代金の大きい株=np.nanmean(r[rk <= .2]) - np.nanmean(r[rk >= .8]), 揺れの大きい株=np.nanmean(r[a >= .8]) - np.nanmean(r[a <= .2])))
    F = pd.DataFrame(o)
    F.round(5).to_csv(os.path.join(OUT, "daily.csv"), index=False)
    print(len(F), "日ぶんを書いた。いまの記録（daily.csv の夜）との一番大きい違い",
          np.abs(F.set_index("日").差 - pd.read_csv(os.path.join(HERE, "..", "research", "shelf_life", "daily.csv")).set_index("日").夜).max())


def run():
    F = pd.read_csv(os.path.join(OUT, "daily.csv"))
    y = F.drop(columns="日").groupby(F.日.str[:4]).mean()
    y.round(4).to_csv(os.path.join(OUT, "years.csv"))
    print(y.round(3).T.to_string())
    m = F.drop(columns="日").groupby(pd.PeriodIndex(F.日, freq="M")).mean()
    V_, base = [], json.load(open(os.path.join(HERE, "..", "research", "shelf_life", "forms.json")))
    # 1. 当たり
    P = pd.read_csv(os.path.join(HERE, "..", "research", "check_rule", "picks.csv"))
    P = P.drop(columns="日").groupby(pd.PeriodIndex(P.日, freq="M")).mean()
    nxt = P[["夜5", "夜10"]].mean(axis=1).rolling(3).mean().shift(-3)
    c = {}
    for k in ("差", "仲間との差"):
        for w in (6, 12, 24):
            q = pd.DataFrame(dict(x=m[k].rolling(w).mean(), y=nxt)).loc["2015-01":"2026-08"].dropna()
            c[k, w] = q.x.corr(q.y)
    print("次の3か月との相関", {f"{a} {b}か月": round(v, 3) for (a, b), v in c.items()})
    V_.append(("1. 次の3か月との相関が、いまより0.03以上高い", c["仲間との差", 12] >= c["差", 12] + .03, f"{c['差', 12]:.3f} → {c['仲間との差', 12]:.3f}"))
    # 2. 静かさ
    late = F[F.日 >= "2019-01-01"]
    s = {k: late[k].std() / late[k].mean() for k in ("差", "仲間との差")}
    V_.append(("2. 日のばらつき÷平均が、いまより10%以上小さい", s["仲間との差"] <= .9 * s["差"], f"{s['差']:.1f} → {s['仲間との差']:.1f}"))
    # 3. 判定（第231部と同じ式。くらべる強さは2025年1月〜2026年11月の平均）
    now = (F.日 >= "2025-01-01") & (F.日 < "2026-12-01")
    day = pd.read_csv(os.path.join(HERE, "..", "research", "shelf_life", "daily.csv"))
    d = day.groupby(pd.PeriodIndex(day.日, freq="M")).昼.mean()

    def judge(f, n, h):
        w = np.array(f["分位"]) + f["夜"] * n + f["昼"] * h + f["昼の範囲"]
        mid, low = w[len(w) // 2], 100 * np.interp(0, w, np.linspace(0, 1, len(w)))
        return "○" if mid >= 1e5 and low <= 10 else "△" if mid >= 5e4 and low <= 20 else "×"
    main_, rows, rng = [k for k in base["形"] if k in ("形 N5 夕方版", "形 N 夕方版", "形 D 夕方版")], [], np.random.default_rng(241)
    for k in ("差", "仲間との差"):
        rn, rd = F.loc[now, k].mean(), base["直近の強さ"]["昼"]
        n12, d12 = m[k].rolling(12).mean() / rn, d.rolling(12).mean() / rd
        for nm in main_:
            mark = pd.Series({t: judge(base["形"][nm], n12[t], d12[t]) for t in pd.period_range("2019-12", "2026-11", freq="M")})
            # 夜も昼も急にゼロ：直近12か月の後ろに、平均だけゼロにした月（2019年からの月を3か月ずつつなぐ）を足していく
            a, b = (m[k] / rn).loc["2019-01":"2026-11"].to_numpy(), (d / rd).loc["2019-01":"2026-11"].to_numpy()
            wait = []
            for _ in range(1000):
                t = np.concatenate([(rng.integers(0, 95) + np.arange(3)) % 95 for _ in range(12)])
                x, z = np.r_[a[-12:], (a - a.mean())[t]], np.r_[b[-12:], (b - b.mean())[t]]
                wait.append(next((q for q in range(1, 37) if judge(base["形"][nm], x[q:q + 12].mean(), z[q:q + 12].mean()) == "×"), 37))
            rows.append(dict(ものさし=k, 形=nm, **{q: int((mark == q).sum()) for q in "○△×"}, いま=mark.iloc[-1], 気づくまでの月=np.median(wait)))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "check.csv"), index=False)
    print(T.to_string(index=False))
    q = T[T.ものさし == "仲間との差"]
    V_.append(("3. 84回の月末で×が出ない・止まった時に12か月以内で気づく", (q["×"] == 0).all() and (q.気づくまでの月 <= 12).all(), "×の数 " + "・".join(map(str, q["×"])) + "、気づくまで " + "・".join(f"{v:g}か月" for v in q.気づくまでの月)))
    pd.DataFrame(V_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V_:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(series=series, run=run)[CMD]()
