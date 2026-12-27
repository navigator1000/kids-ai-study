#!/usr/bin/env python3
"""昼の株を12時30分でなく朝の寄りで買い、注文を1日2回にまとめる版（第266部、2026-12-27）。計画書 research/two_times.md。

使い方：python3 -I -W ignore project/tools/tt_lab.py run <su_lab.py touch と同じ11個> <ru_lab.py prep の npz>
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
OUT = os.path.join(HERE, "..", "research", "two_times")
sys.argv = ["x", "none", *ARG]
import su_lab as SU                                                      # noqa: E402
SU.OUT = OUT
LATE, NOW = slice(120, 215), slice(192, 215)
FORM = {"形 N5": (5, 5), "形 N": (10, 10), "形 V6": (5, 5), "形 N30": (10, 5)}
NEW = [("形 N", "夕方版"), ("形 V6", "夕方版"), ("形 N5", "週末版")]          # 線1で新しく見る3つ
quiet = lambda: contextlib.redirect_stdout(io.StringIO())                # noqa: E731


def run():
    os.makedirs(OUT, exist_ok=True)
    import json
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = SU.tools()
    import op_lab as G                                                   # noqa: E402
    with quiet():
        J.D.load(range(2019, 2027))
    H, H1, dr, LN, r0, K_ = J.base()
    M, W, D, S, BOX, DAY = J.M, J.W, J.D, J.S, SU.BOX, SU.DAY
    spare = json.load(open(os.path.join(HERE, "..", "research", "s_kabu_rules", "spare.json")))
    line = pd.read_csv(os.path.join(HERE, "..", "research", "after_line", "official.csv")).set_index("形")["全量の線"] * 1e4
    row = lambda x: np.tile(x, (144, 1))                                 # noqa: E731
    skill = lambda x, u, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean())      # noqa: E731
    f = np.load(ARG[0])
    O, C = (np.where((f[k] > 0) & np.isfinite(f[k]), f[k], np.nan) for k in "OC")
    draw, rows, both, over = [], [], [], []
    for seed in (131, 238, 7):                                           # 第239・245部と同じくじ
        g = np.random.default_rng(seed)
        draw.append((g.integers(0, 144, 40000), (g.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)))

    def stops(w, T, x):
        """癖が残っているのに3年で線に当たる道と、効かなくなった時に2年で線に当たる道"""
        a, b = (sum(q * red(T[k][0], h(T[k])) for k, q in w.items()) for h in (lambda z: z[2] * z[0].mean(1, keepdims=True), lambda z: z[3]))
        return 100 * max((G.fall(a[p[:, None], t]).max(1) >= x - 1e-9).mean() for p, t in draw), 100 * min((G.fall(b[p[:, None], t])[:, :24].max(1) >= x).mean() for p, t in draw)

    def picks(m):
        """（昼の日, 選んだ m 銘柄の行）"""
        T = D.T
        for x, y in zip(T["st"], T["en"]):
            k = x + np.flatnonzero(T["g"][x:y] == 0)
            if len(k) >= 5 * m:
                yield T["s"][x], k[np.argsort(-(J.L.P.pos(T["lin"][k]) + J.L.P.pos(T["tree"][k])), kind="stable")[:m]]

    def compare(N_):
        """2024年からの、夜5銘柄と昼5銘柄の日ごとの円と％（12時30分に買う・寄りで買う）"""
        T, y = D.T, np.zeros(len(M.DAY))
        for d, e, p, q, _ in N_[5]:
            y[e] = (np.nan_to_num(W.N[e, p]) * R.LAST[d, p] * q).sum()
        for s, o in picks(5):
            if M.DAY[s] < np.datetime64("2024-01-01"):
                continue
            j = T["j"][o]
            h = np.where(np.abs(H1[s, j] / O[s, j] - 1) <= .3, H1[s, j], np.nan)
            am, pm = np.nan_to_num(h / O[s, j] - 1), C[s, j] / h - 1
            w = np.minimum(np.floor(DAY * BOX / 5 / T["yen"][o]), 99) * T["px"][o]
            late = T["x"][o] - ((1 + am) * (1 + np.nan_to_num(pm)) - 1)   # ストップ安で引けて、次の朝に売る分
            z = np.where(np.isfinite(pm), pm + np.where(T["dn"][o], late, 0), 0)
            both.append(dict(日=M.DAY[s], 寄りの円=(w * T["x"][o]).sum(), 昼の円=(w * (1 + am) * z).sum(), 寄りの率=100 * T["x"][o].mean(), 昼の率=100 * z.mean(), 夜の円=y[s], 値段あり=int(np.isfinite(pm).sum())))

    def overlap(ed, N_):
        for n, m in ((5, 5), (10, 10), (10, 5)):
            sold, bought, T = {e: set(p) for _, e, p, *_ in N_[n]}, {d: set(p) for d, _, p, *_ in N_[n]}, D.T
            q = [(s, set(T["j"][o])) for s, o in picks(m)]
            over.append(dict(版=ed, 夜=n, 昼=m, 日数=len(q), けさ売る銘柄と重なる日=sum(bool(z & sold.get(s, set())) for s, z in q), きょう買う銘柄と重なる日=sum(bool(z & bought.get(s, set())) for s, z in q)))

    def pool():
        """範囲ぜんぶの、寄り→引けの1日の平均（2019年1月から）"""
        T, a = D.T, []
        for x, y in zip(T["st"], T["en"]):
            k = x + np.flatnonzero(T["g"][x:y] == 0)
            a.append((M.DAY[T["s"][x]], T["x"][k].mean()))
        return pd.Series(dict(a))

    for ed, A, dd in SU.editions(J, H1, r0, K_):
        noons, use = {}, {}
        for m in (5, 10):
            S.NIGHT.setdefault(m, DAY)
            with quiet():
                x0, c0, x, c = (DAY * np.asarray(z) for z in J.E.G.swap(H1, m))
            noons["いま", m], noons["1日2回", m] = (x, x - c, c, DAY), (x0, x0 - c0, c0, DAY)
            use["いま", m], use["1日2回", m] = dd[m][1], SU.noon(J, m, np.full_like(H1, np.nan))[1]
        N_ = {n: SU.night(J, a, n) for n, a in A.items()}
        overlap(ed, N_)
        if ed == "夕方版":
            compare(N_)
            P = pool()
            P.to_csv(os.path.join(OUT, "pool.csv"))
        h, k2 = ("v", "d") if ed == "夕方版" else ("w", "h")
        for nm, (n, m) in FORM.items():
            wide = SU.WIDE(n)
            x, u = J.pair(n, A[n])
            s, _, sp = (dict(y=0., g=0., t=0.), None, U.Y6 * BOX) if nm == "形 V6" else SU.split(nm, spare[nm], SU.WAYS[2])
            for way in ("いま", "1日2回"):
                a, t, cut, left = SU.leg(J, N_[n], n, sp, DAY * BOX, use[way, m])
                T, B, M2, D2, z = dict(L), dict(BAD), dict(MU), dict(day), noons[way, m]
                T[h] = (row(a[LATE] / wide), a[215] / wide, .748, -t[LATE].mean() / wide)
                B[h] = (row((a - t)[LATE] / wide), (a - t)[215] / wide, .597)
                M2[h], D2[k2] = skill(x, u, .748) / wide * left, z
                T[k2], B[k2] = (row(z[0][LATE]), z[0][215], .75, -z[2][LATE].mean()), (row(z[1][LATE]), z[1][215], .75)
                w = {**({"a": .5} if nm == "形 V6" else {}), "b": 1, "e": 1, h: wide, k2: 1, **{k: q / BOX for k, q in s.items() if q > 0}}
                r = U.table({nm: w}, T, B, M2, D2, v, R, red, stab, {h: n, k2: m}).iloc[0]
                x_ = float(line.get(f"{nm} {ed}", np.nan))
                miss, see = stops(w, T, x_) if np.isfinite(x_) else (np.nan, np.nan)
                rows.append(dict(形=nm, 版=ed, 買い方=way, **{k: r[k] for k in SU.SHOW}, 昼の1か月=z[0][LATE].mean(), 昼の直近2年の1か月=z[0][NOW].mean(), やめる線=x_, 三年で間違って当たる=miss, 二年で気づける=see, 注文を減らす日=cut))
        print(ed, "済み", flush=True)
    F = pd.DataFrame(rows)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    pd.DataFrame(over).to_csv(os.path.join(OUT, "overlap.csv"), index=False)
    B_ = pd.DataFrame(both)
    B_.round(4).to_csv(os.path.join(OUT, "days.csv"), index=False)
    Q_ = F.copy()
    yen = [k for k in F.columns if "：1年" in k or "悪い5%" in k or k == "やめる線"]
    Q_[yen] /= 1e4
    print(Q_.assign(名=Q_.形 + Q_.版 + Q_.買い方).set_index("名").drop(columns=["形", "版", "買い方"]).T.round(2).to_string())
    print(pd.DataFrame(over).to_string(index=False))
    print("範囲ぜんぶの寄り→引け（1日、%）", {k: round(100 * P[P.index.astype(str) >= k].mean(), 4) for k in ("2019", "2024", "2025")})
    diff = B_.寄りの率 - B_.昼の率
    tv = diff.mean() / diff.std(ddof=1) * len(diff) ** .5
    B_["年"], B_["月"] = B_.日.astype(str).str[:4], B_.日.astype(str).str[:7]
    y = B_.groupby("年")[["寄りの円", "昼の円", "夜の円", "寄りの率", "昼の率"]].agg({"寄りの円": "sum", "昼の円": "sum", "夜の円": "sum", "寄りの率": "mean", "昼の率": "mean"})
    print(y.round(3).to_string())
    m = B_.groupby("月")[["寄りの円", "昼の円", "夜の円"]].sum()
    worst = {k: ((m[k] + m.夜の円).min(), (m[k] + m.夜の円).idxmin(), (B_[k] + B_.夜の円).min(), str(B_.日[(B_[k] + B_.夜の円).idxmin()])[:10], (m[k] + m.夜の円).std(ddof=1)) for k in ("寄りの円", "昼の円")}
    pd.DataFrame(worst, index=["いちばん悪い月の円", "その月", "いちばん悪い日の円", "その日", "月のゆれ"]).T.to_csv(os.path.join(OUT, "worst.csv"))
    print("寄り−12時30分の差：1日", round(diff.mean(), 4), "%、t", round(tv, 2), "、件数", len(diff), worst)
    X = F.set_index(["形", "版", "買い方"])
    a = X.xs("1日2回", level="買い方")
    b = X.xs("いま", level="買い方")
    good = lambda r: r["厳しい"] >= 2.43 and r["約定が不利"] >= 1.887 and r["事故"] >= 1.887 and r["夜が止まる：1年"] > 0 and r["夜が止まる：マイナス"] <= 20 and r["追い風なし：マイナス"] <= 10 and r["追い風なし：1年"] >= 1e5      # noqa: E731
    four = [("形 N5", "夕方版"), *NEW]
    gap = {k: (a.loc[k, "これから：1年"] - b.loc[k, "これから：1年"]) / 1e4 for k in four}
    wm = worst["寄りの円"][0] / worst["昼の円"][0]
    st = {k: (a.loc[k, "三年で間違って当たる"], b.loc[k, "三年で間違って当たる"]) for k in four}
    U_ = [("1. 新しく見る3つが「使ってよい」", all(good(a.loc[k]) for k in NEW), "、".join(f"{k[0]}{k[1]} {a.loc[k, '厳しい']:.2f}・追い風なし{a.loc[k, '追い風なし：1年']/1e4:.1f}万円（{a.loc[k, '追い風なし：マイナス']:.1f}%）" for k in NEW)),
          ("2. これからの1年の減りが1.0万円まで", all(g >= -1 for g in gap.values()), "、".join(f"{k[0]}{k[1]} {g:+.2f}万円" for k, g in gap.items())),
          ("3. 昼の5銘柄が、はっきり悪くない（t が −2 より上）", tv > -2, f"差{diff.mean():+.4f}%、t {tv:.2f}"),
          ("4. いちばん悪い月が1.5倍より深くない", wm <= 1.5, f"{wm:.2f}倍（{worst['寄りの円'][0]:,.0f}円と{worst['昼の円'][0]:,.0f}円）"),
          ("5. やめる線をそのまま使える", all(p - q <= 2 and p <= 8 for p, q in st.values()), "、".join(f"{k[0]}{k[1]} {p:.1f}%（いま{q:.1f}%）" for k, (p, q) in st.items()))]
    pd.DataFrame(U_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U_:
        print("○" if u[1] else "×", u[0], "：", u[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
