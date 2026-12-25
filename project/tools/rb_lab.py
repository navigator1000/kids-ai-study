#!/usr/bin/env python3
"""柱の健康診断：選んだ上位の銘柄が、範囲の平均をいまも上回っているか。円の成績より早く「効かなくなった」に気づく見張り（第214部、2026-12-25）。計画書 research/leg_watch.md。

使い方（<置き場> は pz_lab.py と同じ。<仕事場> は途中の数字を書く場所）
  python3 -I -W ignore project/tools/rb_lab.py series night|day|hold|reit early|all <仕事場> <qw_lab.py と同じ7つ>   日ごとの「上位 − 範囲の平均」。early は2018年まで
  python3 -I -W ignore project/tools/rb_lab.py look  <仕事場>                                                      2014〜18年の、ふつうの強さと線
  python3 -I -W ignore project/tools/rb_lab.py judge <仕事場> <qw_lab.py と同じ7つ>                                  2019年からと、通す線
  python3 -I -W ignore project/tools/rb_lab.py split <仕事場> <同じ7つ>                                              もうけの内訳（追い風・選ぶ力・費用）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "leg_watch")
NAME = dict(night="夜の株（点数 L、上位50 − 範囲の平均）", day="昼の株（点数 H、上位50 − 範囲の平均）", hold="8日持つ学ぶ株（点数 S、上位50 − 範囲の平均）", reit="夜の不動産投信（点数 M、上位5 − 範囲の平均）")
TOP = dict(night=50, day=50, hold=50, reit=5)
CUT, BACK = 1 / 3, 2 / 3                                                 # ふつうの強さの3分の1で黄色、3分の2で始め直し


def night(end):
    import ql_lab as L
    M, W, P = L.M, L.W, L.P
    M.ready(end)
    z, yr = np.load(os.path.join(L.ARG[3], "tab_main.npz")), np.load(os.path.join(L.ARG[3], "days.npz"))["year"]
    out = []
    for Y in range(2014, 2019 if end else 2027):
        if Y < 2019:
            q = np.load(os.path.join(L.ARG[3], f"early_{Y}.npz"))
            e, lin, tree = q["e"], q["lin"], q["tree"]
        else:
            q, e = np.load(os.path.join(L.ARG[3], f"score_{Y}.npz")), np.flatnonzero(yr[z["i"]] == Y)
            lin, tree = q["main_lin"], q["main_tree"]
        i, s, j = z["i"][e], z["s"][e], z["j"][e]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            if s[a] >= M.END or b - a < 200:
                continue
            g = np.nan_to_num(W.N[s[a], j[a:b]])
            o = np.argsort(-(P.pos(lin[a:b]) + P.pos(tree[a:b])), kind="stable")[:TOP["night"]]
            out.append((s[a], g[o].mean(), g.mean()))
    return M.DAY, out


def day(end):
    import pq_lab as D
    M, P = D.M, D.P
    D.load(range(2014, 2019 if end else 2027))
    T, out = D.T, []
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == 0)
        if len(k) >= 200 and T["s"][a] < M.END:
            o = k[np.argsort(-(P.pos(T["lin"][k]) + P.pos(T["tree"][k])), kind="stable")[:TOP["day"]]]
            out.append((T["s"][a], T["x"][o].mean(), T["x"][k].mean()))
    return M.DAY, out


def hold(end):
    import pz_lab as Z
    Z.lab()
    Z.ready(end)
    B, h = Z.table(range(2014, 2019 if end else 2027)), Z.HOLD8
    sx, sn = (np.vstack([np.zeros((1, q.shape[1])), np.cumsum(np.log1p(np.clip(q, -.9, 5)), 0, dtype=float)]) for q in (Z.X, Z.HN))
    ds, out = sorted(B), []
    for q, d in enumerate(ds):
        if q + h >= len(ds) or ds[q + h] >= Z.M.END:                     # 引けで買い、8営業日後の寄りで売る
            continue
        e, j = ds[q + h], B[d][0]
        g = np.expm1(sx[e, j] - sx[d + 1, j] + sn[e + 1, j] - sn[d + 1, j])
        out.append((e, g[:TOP["hold"]].mean(), g.mean()))
    return Z.M.DAY, out


def reit(end):
    import qw_lab as V
    M = V.M
    M.ready(end)
    out = []
    for e, d in sorted(V.nights()[1].items()):
        if e < M.END and len(d["g"]) >= 12 and M.DAY[e] >= np.datetime64("2014-01-01"):
            g = np.nan_to_num(d["g"])
            out.append((e, g[:TOP["reit"]].mean(), g.mean()))
    return M.DAY, out


def series(leg, mode, work, arg):
    sys.argv = ["x", "none", *arg] if leg == "day" else ["x", "none", *arg[:6]] if leg == "night" else ["x", *arg] if leg == "reit" else ["x", "none", *arg[:4]]
    D, out = globals()[leg]("2019-01-01" if mode == "early" else None)
    v = np.array(out, float)
    np.savez(os.path.join(work, f"watch_{leg}_{mode}.npz"), day=D[v[:, 0].astype(int)].astype("datetime64[D]").astype(int), top=v[:, 1], pool=v[:, 2])
    print(NAME[leg], mode, len(v), "日", D[int(v[0, 0])], "〜", D[int(v[-1, 0])])


def months(work, leg, mode):
    z = np.load(os.path.join(work, f"watch_{leg}_{mode}.npz"))
    d = z["day"].astype("datetime64[D]")
    v = pd.Series(100 * (z["top"] - z["pool"]), index=pd.PeriodIndex(d.astype(str), freq="D").asfreq("M"))
    return v, v.groupby(level=0).mean(), v.groupby(level=0).size()


def look(work):
    rows = []
    for leg in NAME:
        v, m, n = months(work, leg, "early")
        rows.append(dict(柱=NAME[leg], 日=len(v), ふつうの強さ=v.mean(), 月ごとのばらつき=m.std(ddof=1), ひと月のt=m.mean() / m.std(ddof=1), 一番弱い月=m.min(), 一番弱い3か月=m.rolling(3).mean().min(), 黄色の線=CUT * v.mean(), 黄色の月=int((m < CUT * v.mean()).sum()), 月の数=len(m), 年ごと="・".join(f"{x:.2f}" for x in v.groupby(v.index.year).mean())))
    T = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    T.round(4).to_csv(os.path.join(OUT, "early.csv"), index=False)
    print(T.round(3).T.to_string())


KM = dict(night=2, day=3, hold=12, reit=6)                               # 平均する月数（2014〜18年の数字で決めた）


def gate(m, leg, base):
    """月ごとの強さから、次の月に動かすか（1）止めるか（0）。決まりは計画書の1・2"""
    k = m.rolling(KM[leg]).mean().to_numpy()
    on, out = True, []
    for x in k:
        if np.isfinite(x):
            on = x >= BACK * base if not on else x >= CUT * base
        out.append(on)
    return np.array(out), k


def judge(work, *arg):
    sys.argv = ["x", "none", *arg]
    import qz_lab as Z
    Z.M.ready()
    H, dr, stab = np.load(arg[1]), Z.F.draws(), Z.V.stab
    B = Z.shelf()
    per = pd.period_range("2009-01", periods=216, freq="M")
    rows, ON, X = [], {}, {}
    for leg in NAME:
        base = months(work, leg, "early")[0].mean()
        v, m, _ = months(work, leg, "all")
        on, k = gate(m, leg, base)
        X[leg], y = (v, m, base), v.index.year
        ON[leg] = pd.Series(np.r_[True, on[:-1]], index=m.index).reindex(per, fill_value=True).to_numpy()      # 月末に決めて、次の月から
        r = slice(m.index.get_loc(pd.Period("2025-01")), m.index.get_loc(pd.Period("2026-11")) + 1)
        n = m.index.get_loc(pd.Period("2026-11"))
        low = (k[:n + 1] < CUT * base) & (m.index[:n + 1] >= pd.Period("2019-01"))
        late, now = m.iloc[r].mean(), k[n]
        rows.append(dict(柱=NAME[leg], ふつう=base, **{str(q): v[y == q].mean() for q in range(2019, 2027)}, 直近K月=now, 直近23か月=late, 直近23か月のt=m.iloc[r].mean() / m.iloc[r].std(ddof=1) * 23 ** .5, ふつうの何割=late / base, 線を下回った月末=int(low.sum()), いつ="・".join(str(q) for q in m.index[:n + 1][low]),
                         診断="× 止める所" if now < CUT * base else "○ 元気" if now >= BACK * base and late >= BACK * base else "△ 弱っている"))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "health.csv"), index=False)
    print(T.round(3).T.to_string())
    pd.DataFrame({NAME[g]: X[g][1] for g in NAME}).round(4).to_csv(os.path.join(OUT, "months.csv"), index_label="月")
    # 効かなくなった時に、何か月で気づくか（夜の株）。見張りと、円の線
    v, m, base = X["night"]
    m = m[(m.index >= pd.Period("2018-11")) & (m.index <= pd.Period("2026-11"))]
    mu, x = m[2:].mean(), m.to_numpy()
    W, Y = [], []
    yen = np.mean([B[f"m{k}"][0] for k in Z.KTH], 0)[120:215]
    dead = yen - yen.mean()
    for s in range(2, len(x) - 24):
        z = np.r_[x[:s], x[s:] - mu]
        W.append(next((h + 1 for h in range(24) if z[s + h - 1:s + h + 1].mean() < CUT * base), 99))
        c = np.r_[0, np.cumsum(dead[s - 2:s - 2 + 24])]
        Y.append(next((h for h in range(1, 25) if np.maximum.accumulate(c)[h] - c[h] > 37_500), 99))
    W, Y = np.array(W), np.array(Y)
    print("見張り：気づくまでの月の真ん中", np.median(W), "3か月以内", (W <= 3).mean().round(3), "6か月以内", (W <= 6).mean().round(3), "／円の線：真ん中", np.median(Y), "6か月以内", (Y <= 6).mean().round(3), "2年以内", (Y <= 24).mean().round(3), "組", len(W))
    pd.DataFrame(dict(始まり=[str(q) for q in m.index[2:len(x) - 24]], 見張り=W, 円の線=Y)).to_csv(os.path.join(OUT, "notice.csv"), index=False)
    # 本当の並びに当てる
    tile, same = (lambda q: np.tile(q, (Z.S.HOLD, 1))), Z.same
    USE = {"形 N5R": (same(.25, 0), ("n5", "d5"), 0), "月1回版R": (same(.5), ("m1",), .5), "形 TR1": (same(.5), ("h",), 0)}
    LEG = dict(n5="night", n10="night", m1="night", d5="day", d10="day", h="hold")
    F = []
    for f, (q, ks, y) in USE.items():
        for use in (False, True):
            on = lambda g: ON[g] if use else 1                           # noqa: E731, B023
            p = [(tile(B["r"][0] * on("reit")), B["r"][2])] + ([(tile(Z.S.yields(y, 2.)), .75)] if y else []) + [(tile(B[k][0] * on(LEG[k])), B[k][2]) for k in ks]
            F.append(dict(形=f, 見張り="あり" if use else "なし", **Z.I.total(H, {"s": 0, **q}, p, dr)))
    F = pd.DataFrame(F)
    F.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(F.round(2).to_string(index=False))
    a, b = F[F.見張り == "あり"].set_index("形"), F[F.見張り == "なし"].set_index("形")
    d = pd.DataFrame({k: a[k] - b[k] for k in ("窓", "二〇一九年から")})
    n = T.set_index("柱").loc[NAME["night"]]
    L = [("1. 夜の株で、まちがって止めない（0回）", n.線を下回った月末 == 0, f"{n.線を下回った月末}回"),
         ("2. 効かなくなったら、3か月以内に80%以上・6か月以内に95%以上止まる", (W <= 3).mean() >= .8 and (W <= 6).mean() >= .95, f"{100 * (W <= 3).mean():.0f}%・{100 * (W <= 6).mean():.0f}%"),
         ("3. 気づくまでの真ん中が、円の線の3分の1以下", np.median(W) <= np.median(Y) / 3, f"{np.median(W):.0f}か月 対 {np.median(Y):.0f}か月（99は2年以内に気づかない）"),
         ("4. 本当の並びで止めても、窓と2019年からが0.05を超えて下がらない", bool((d >= -.05).all().all()), "、".join(f"{k} {b.窓[k]:.2f}→{a.窓[k]:.2f}・{b.二〇一九年から[k]:.2f}→{a.二〇一九年から[k]:.2f}" for k in d.index))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])
    print("止めていた月の数（2019年1月〜2026年11月）", {NAME[g][:8]: int((~ON[g][120:215]).sum()) for g in NAME})


def split(work, *arg):
    """後から足した確かめ：柱のもうけを「範囲ぜんぶの上がり（追い風）」と「選ぶ力」と「費用」に分ける"""
    sys.argv = ["x", "none", *arg]
    import qz_lab as Z
    M, W, B = Z.M, Z.W, []
    M.ready()
    A = Z.lists()
    for nm, k in (("月1回版の夜の株（5銘柄）", "m1"), ("かんたん版の夜の株（5銘柄）", "z")):
        for d, e, p in A[k]:
            if len(p):
                u = np.nan_to_num(W.N[e, M.pool(d, *M.POOLS[Z.X.LN])]).mean()
                B.append((nm, e, u, np.nan_to_num(W.N[e, p]).mean() - u, 0.))
    for e, d in Z.V.nights()[1].items():
        k = np.flatnonzero(d["u"] > 0)
        if len(k) >= 12:
            g, c = np.nan_to_num(d["g"]), d["c"][k] / np.maximum(d["y"][k], 1)
            for n in (1, 2):
                B.append((f"夜の不動産投信（{n}銘柄）", e, g.mean(), g[k[:n]].mean() - g.mean(), c[:n].mean()))
    D = Z.E.D
    D.load(range(2019, 2027))
    T = D.T
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == 0)
        if len(k) >= 200:
            o = k[np.argsort(-(D.P.pos(T["lin"][k]) + D.P.pos(T["tree"][k])), kind="stable")]
            B.append(("昼の株（5銘柄、始値から終値）", T["s"][a], T["x"][k].mean(), T["x"][o[:5]].mean() - T["x"][k].mean(), 0.))
    z = Z.E.Z
    z.ready()
    q, h = z.table(range(2019, 2027)), z.HOLD8
    sx, sn = (np.vstack([np.zeros((1, v.shape[1])), np.cumsum(np.log1p(np.clip(v, -.9, 5)), 0, dtype=float)]) for v in (z.X, z.HN))
    ds = sorted(q)
    for r, d in enumerate(ds[:-h]):
        e, j = ds[r + h], q[d][0]
        g = np.expm1(sx[e, j] - sx[d + 1, j] + sn[e + 1, j] - sn[d + 1, j])
        B.append(("8日持つ学ぶ株（2銘柄、8日で）", e, g.mean(), g[:2].mean() - g.mean(), q[d][2][:2].mean() * 2))
    B = pd.DataFrame(B, columns=["柱", "日", "追い風", "選ぶ力", "費用"])
    B["年"] = M.DAY[B.日].astype("datetime64[Y]").astype(int) + 1970
    B = B[(B.日 < np.searchsorted(M.DAY, np.datetime64("2026-12-01"))) & (B.年 >= 2010)]
    tv = lambda v: v.mean() / v.std(ddof=1) * len(v) ** .5               # noqa: E731
    R = []
    for nm, x in B.groupby("柱", sort=False):
        for lab, k in (("2010〜18年", x.年 <= 2018), ("2019〜22年", (x.年 >= 2019) & (x.年 <= 2022)), ("2023〜24年", (x.年 >= 2023) & (x.年 <= 2024)), ("2025年1月〜26年11月", x.年 >= 2025)):
            v = x[k]
            if len(v):
                R.append(dict(柱=nm, 時期=lab, 回数=len(v), 追い風=100 * v.追い風.mean(), 選ぶ力=100 * v.選ぶ力.mean(), 費用=100 * v.費用.mean(), 手取り=100 * (v.追い風 + v.選ぶ力 - v.費用).mean(), 追い風のt=tv(v.追い風), 選ぶ力のt=tv(v.選ぶ力), 選ぶ力の割合=v.選ぶ力.mean() / (v.追い風 + v.選ぶ力).mean()))
    R = pd.DataFrame(R)
    R.round(4).to_csv(os.path.join(OUT, "split.csv"), index=False)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    c, *a = sys.argv[1:]
    if c == "series":
        series(a[0], a[1], a[2], a[3:])
    else:
        globals()[c](*a)
