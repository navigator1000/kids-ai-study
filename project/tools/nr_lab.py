#!/usr/bin/env python3
"""株数が多く集まる銘柄だけで、100株の注文を回す（第139部、2026-12-25）。計画書 research/enough_volume.md。

使い方
  python3 -I -W ignore project/tools/nr_lab.py list <kn の npz> <sv の npz> <kw の npz>     ：くじで引いた90銘柄のコード
  python3 -I -W ignore project/tools/nr_lab.py run <kn の npz> <sv の npz> <kw の npz> <1分足の json の置き場> <銘柄ごとの npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import nl_lab as L                                                       # noqa: E402
J, S9, F, R, W, K, r4, month, HOLD = L.J, L.S9, L.F, L.R, L.W, L.K, L.r4, L.month, L.HOLD
OUT = os.path.join(HERE, "..", "research", "enough_volume")
N, CAP, LOTS, LIM = 3, 1500, 100, .3
FORM = J.FORMS["V2 3銘柄×100株＋S&P500・金"]


def pool(k):
    P = R.group(k)
    return P[W.YEN[k - 1, P] <= CAP]


def shares(k):
    """直前60日の、1日平均の株数"""
    return K.back(k, "V", 60, 50) / W.YEN[k - 1]


def draw():
    S9.load()
    k = max(K.starts(0))
    print(" ".join(sorted(str(K.CODE[j]) for j in np.random.default_rng(139).choice(pool(k), 90, replace=False))))


def fit(x, y):
    """費用 ＝ exp(a + b x)。合計が合う当てはめ（ポアソン型）"""
    b = np.array([np.log(y.mean()), 0.0])
    X = np.c_[np.ones(len(x)), x - x.mean()]
    for _ in range(50):
        m = np.exp(X @ b)
        b = b + np.linalg.solve(X.T @ (X * m[:, None]), X.T @ (y - m))
    return b[0] - b[1] * x.mean(), b[1]


def unit(off, pick, cost, group, times=1.0, book=None):
    """100株ずつ。費用の前の円、費用の円、選んだ3銘柄と範囲の平均の差"""
    D = len(W.DAY)
    r, c, d_ = np.zeros(D), np.zeros(D), np.zeros(D)
    for k in K.starts(off):
        P = group(k)
        if len(P) < N:
            continue
        j = pick(k, P)
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
        z, y = W.N[np.ix_(d, j)], R.LAST[np.ix_(d - 1, j)] * LOTS
        r[d] = (np.nan_to_num(z) * y).sum(1)
        c[d] = (np.where(np.isfinite(z), W.TK[np.ix_(d, j)] * y, 0) * cost(k)[j]).sum(1) * times
        d_[d] = np.nan_to_num(z).mean(1) - np.nan_to_num(W.N[np.ix_(d, P)]).mean(1)
        if book is not None:
            book.append((k, j))
    return r, c, d_


def tval(d):
    return d.mean() / d.std(ddof=1) * len(d) ** .5


def run():
    os.makedirs(OUT, exist_ok=True)
    T = L.measure()
    S9.load()
    T["費用"] = T.寄りの費用 + T.引けの費用
    g = T.groupby("銘柄").agg(日数=("日", "size"), 値段=("値段", "median"), 寄りから5分=("寄りから5分", "median"), 引け=("引け", "median"), 一段のティック=("一段のティック", "median"), 費用=("費用", "mean"))
    k = max(K.starts(0))
    at = {str(c): i for i, c in enumerate(K.CODE)}
    g["一日平均の株数"] = [shares(k)[at[c]] for c in g.index]
    g = g[(g.日数 >= 3) & np.isfinite(g.一日平均の株数)]
    a, b = fit(np.log(g.一日平均の株数.to_numpy()), g.費用.to_numpy())
    g["式で読んだ費用"] = np.exp(a + b * np.log(g.一日平均の株数))
    g = g.sort_values("一日平均の株数")
    g.round(3).to_csv(os.path.join(OUT, "cost.csv"))
    q = pd.qcut(g.一日平均の株数, 6)
    H6 = g.groupby(q, observed=True).agg(銘柄の数=("費用", "size"), 株数の真ん中=("一日平均の株数", "median"), 寄りから5分=("寄りから5分", "median"), 引け=("引け", "median"), 一段=("一段のティック", "mean"), 費用=("費用", "mean"), 式=("式で読んだ費用", "mean"))
    H6.round(3).to_csv(os.path.join(OUT, "cost_groups.csv"))
    edge = float(np.exp((np.log(LIM) - a) / b))
    print("銘柄", len(g), "　銘柄×日", int(g.日数.sum()), f"　式：費用 = exp({a:.3f} {b:+.3f} × log 株数)　0.3ティックになる株数：1日 {edge:,.0f}株　log どうしの相関 {np.corrcoef(np.log(g.一日平均の株数), np.log(g.費用.clip(lower=.005)))[0, 1]:.2f}")
    print(H6.round(2).to_string())
    memo = {}

    def cost(k):
        if k not in memo:
            v = np.exp(a + b * np.log(np.maximum(np.nan_to_num(shares(k), nan=1.0), 1.0)))
            memo[k] = np.minimum(v, 6.0)
        return memo[k]

    def w1(k):
        P = pool(k)
        return P[cost(k)[P] <= LIM]

    def by_e(k, P):
        return P[np.argsort(-S9.score(k, P, "e"), kind="stable")[:N]]

    def by_net(k, P):
        m = K.back(k, "N", 240, 192)[P]
        s = np.sqrt(np.maximum(K.back(k, "Q", 240, 192)[P] - m * m, 1e-12))
        return P[np.argsort(-(m - cost(k)[P] * W.TICK[k - 1, P]) / s, kind="stable")[:N]]

    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    A, one, G, yrs = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))], [], [], {}
    for nm, grp, pk in (("V2e（第137部）", pool, by_e), ("W1 費用0.3ティック以下だけ", w1, by_e), ("W2 費用を引いてから選ぶ", pool, by_net)):
        bk = []
        Z = [unit(o, pk, cost, grp, book=bk) for o in range(HOLD)]
        m, c = (np.mean([v[i] for v in Z], 0) for i in range(2))
        t0, t1 = (tval(np.concatenate([Z[0][2][w]])) for w in (old, on))
        res = {}
        for f in (0, 1, 2):
            u = m - f * c
            cut = min(float(np.clip(u[old].mean() / u[on].mean(), 0, 1)) if u[on].mean() > 0 else 0.0, .84)     # 第137部の V2e の割り引き（0.84）より甘くしない
            Y = np.array([month(r - f * x) for r, x, _ in Z])
            res[f] = J.total(H, FORM, Y, cut, dr)
            five = pd.DataFrame([K.five(v) for v in Y]).median()
            A.append(dict(形=f"{nm}、" + ("費用なし", "式の費用", "式の費用の2倍")[f], 割り引き=cut, **res[f]))
            if f == 1:
                p1 = five
                yrs[nm] = [np.median([v[12 * q_:12 * q_ + 12].sum() for v in Y]) for q_ in range(1, 18)]
                dead = J.total(H, FORM, np.array([month(r) for r, *_ in Z]), 1, dr, -c[on].sum() / 95)
                A.append(dict(形=f"{nm}、夜が効かず費用だけ払う", **dead))
        x, y = res[1], res[2]
        used = np.concatenate([W.YEN[k_ - 1, j] for k_, j in bk]) * LOTS
        tick = np.concatenate([cost(k_)[j] for k_, j in bk if W.M[k_] >= 120])
        size = [len(grp(k_)) for k_ in K.starts(0)]
        one.append(dict(形=nm, 範囲の銘柄の数_少ない時=min(size), 範囲の銘柄の数_今=size[-1], 使うお金=np.median(used) * N, 一晩の費用_ティック=tick.mean(), 一年の費用の円=c[on].sum() / 95 * 12, 一年の円_費用の後=p1.一年の平均 / 100, 窓=p1.一位の窓, 二〇一九年から=p1.二〇一九年から, 二〇一〇から一八年=p1.二〇一〇から一八年, 差のt_一八年まで=t0, 差のt_一九年から=t1, いちばん悪い晩=min(np.median([v[0] for v in Z], 0))))
        if nm[0] == "W":
            G += [(nm[:2], "1. 式の費用を払って、2.32以上・窓3.38以上・2019年から3.02以上", x["割り引き十二月"] >= 2.32 and round(x["一位の窓"], 2) >= 3.38 and x["二〇一九年から"] >= 3.02, f"{r4(x['割り引き十二月'])}・{r4(x['一位の窓'])}・{r4(x['二〇一九年から'])}"),
                  (nm[:2], "2. 費用が2倍でも、1.887以上・窓2.88以上", y["割り引き十二月"] >= 1.887 and y["一位の窓"] >= 2.88, f"{r4(y['割り引き十二月'])}・{r4(y['一位の窓'])}"),
                  (nm[:2], "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", x["悪い5パーセント"] >= 19_800 and x["マイナスの見込み"] <= 2.75, f"{x['悪い5パーセント']:,.0f}円・{r4(x['マイナスの見込み'], 1)}%"),
                  (nm[:2], "4. 夜が効かず費用だけ払っても、真ん中がプラス・マイナス30%以下", dead["割り引き一年"] > 0 and dead["マイナスの見込み"] <= 30, f"{dead['割り引き一年']:,.0f}円・{r4(dead['マイナスの見込み'], 1)}%"),
                  (nm[:2], "5. 費用を払った後の夜の日本株だけで、両方の期間が1.0以上", min(p1.二〇一〇から一八年, p1.二〇一九年から) >= 1, f"2010〜18年 {r4(p1.二〇一〇から一八年)}・2019年から {r4(p1.二〇一九年から)}"),
                  (nm[:2], "6. 選び方の差の t が、両方の期間で3以上", min(t0, t1) >= 3, f"2010〜18年 {r4(t0)}・2019年から {r4(t1)}")]
            pd.DataFrame([dict(日=str(W.DAY[k_]), 銘柄="・".join(f"{K.CODE[x_]} {K.NAME[x_]}（{W.YEN[k_ - 1, x_]:,.0f}円、費用{cost(k_)[x_]:.2f}ティック）" for x_ in j)) for k_, j in sorted(bk, key=lambda v: v[0])[-40:]]).to_csv(os.path.join(OUT, f"picks_{nm[:2]}.csv"), index=False)
    U, B = pd.DataFrame(one).set_index("形"), pd.DataFrame(A).set_index("形")
    U.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    B.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(U.round(2).T.to_string())
    print(B.round(2).to_string())
    Q = pd.DataFrame(yrs, index=range(2010, 2027)).round(-2)
    Q.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごとの円（夜の日本株だけ、式の費用の後）\n" + Q.astype(int).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g_ in G:
        print("○" if g_[2] else "×", g_[0], g_[1], "：", g_[3])


if __name__ == "__main__":
    dict(list=draw, run=run)[CMD]()
