#!/usr/bin/env python3
"""グロース250の投信（2516）を、昼だけ空売りする（第156部、2026-12-25）。計画書 research/growth_day.md。

使い方
  python3 -I -W ignore project/tools/ot_lab.py run <kn の npz> <sv の npz> <kw の npz> <銘柄ごとの npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "look", *ARG[:3]]
import ok_lab as A                                                       # noqa: E402
J, F, R, W, K, Q, stab, r4, HOLD, tval = A.J, A.F, A.R, A.W, A.K, A.Q, A.stab, A.r4, A.HOLD, A.tval
OUT = os.path.join(HERE, "..", "research", "growth_day")
POT, FEE, HARD, SLOPE, PLUS = 125_000, .00011, .0005, .88, .00015


def proxy():
    """小さくて荒い株の、昼の成績（売買代金1〜1500位のうち、直前240日の値動きが大きい上位20%、売買代金の重み）"""
    vol = pd.DataFrame(J.TR).pct_change().rolling(240, min_periods=120).std().to_numpy()
    s = np.full(len(W.DAY), np.nan)
    for k in range(400, len(W.DAY), 20):
        P = J.order(k)[:1500]
        v = vol[k - 1, P]
        P = P[np.isfinite(v) & (v >= np.nanquantile(v, .8))]
        w = np.nan_to_num(K.back(k, "V", 60, 50)[P])
        w = np.minimum(w, np.quantile(w, .95))
        for i in range(k, min(k + 20, len(W.DAY))):
            x = J.T.X[i, P]
            ok = np.isfinite(x)
            s[i] = (x[ok] * w[ok]).sum() / w[ok].sum()
    return s


def run():
    os.makedirs(OUT, exist_ok=True)
    A.load()
    day = W.DAY.astype("datetime64[D]")
    z = np.load(os.path.join(ARG[3], "2516.npz"))
    i = pd.Index(z["t"].astype("datetime64[D]")).get_indexer(day)
    v = np.where(i >= 0, z["v"][:, i], np.nan)
    ok = (v[4] > 0) & (v[0] > 0) & (v[3] > 0) & (day >= np.datetime64("2018-02-01"))
    real = np.where(ok, v[3] / v[0] - 1, np.nan)
    px = np.where(ok, v[0], np.nan)
    pr = proxy()
    make = SLOPE * pr + PLUS
    x = np.where(day < np.datetime64("2018-02-01"), make, real)          # 2018年1月までは代わりの数字
    M = W.M

    def money(fee):
        """1日の円：寄りで POT 円ぶん（10口単位）を売る。代わりの数字の時期は、端数なし"""
        y = np.where(np.isfinite(px), np.floor(POT / px / 10) * 10 * px, POT)
        return np.nan_to_num(-(x + fee) * y)
    r, h = -(np.nan_to_num(x) + FEE * np.isfinite(x)), -(np.nan_to_num(x) + HARD * np.isfinite(x))
    rows = []
    for nm, a, b in (("2010〜2017年（代わりの数字、未確認）", 19, 108), ("2018〜2021年（見た）", 109, 156), ("2022年1月〜2026年11月（未確認）", 156, 215), ("2019年から", 120, 215), ("1位と同じ窓", 173, 215)):
        w = (M >= a) & (M < b) & np.isfinite(x)
        rows.append(dict(時期=nm, 日数=int(w.sum()), 一日の平均=100 * r[w].mean(), t=tval(r[w]), 月の安定度=stab(Q.month(r)[a:b]), 厳しい費用の安定度=stab(Q.month(h)[a:b]), 一年の成績=1200 * Q.month(r)[a:b].mean(), いちばん悪い日=100 * r[w].min()))
    T = pd.DataFrame(rows).set_index("時期")
    T.round(3).to_csv(os.path.join(OUT, "alone.csv"))
    print(T.round(3).to_string())
    c = np.isfinite(real) & np.isfinite(pr) & (M >= 156)
    print("2022年からの、2516 と代わりの数字の相関", r4(np.corrcoef(real[c], pr[c])[0, 1]), "　昼の平均：2516", r4(100 * real[c].mean(), 3), "%、代わりの数字から作った数字", r4(100 * make[c].mean(), 3), "%")
    y0, y1 = Q.month(money(FEE)), Q.month(money(HARD))
    print("年ごとの円（12.5万円ぶん）", {y: int(round(y0[12 * (y - 2009):12 * (y - 2009) + 12].sum(), -2)) for y in range(2011, 2027)})
    pd.DataFrame(dict(年=range(2011, 2027), 円=[round(y0[12 * (y - 2009):12 * (y - 2009) + 12].sum(), -2) for y in range(2011, 2027)])).to_csv(os.path.join(OUT, "years.csv"), index=False)
    cut = lambda v: min(float(np.clip(v[19:120].mean() / v[120:215].mean(), 0, 1)) if v[120:215].mean() > 0 else 0.0, .75)      # noqa: E731
    H, dr = np.load(ARG[1]), F.draws()
    Z = [R.series(o, lots=R.PUT) for o in range(HOLD)]
    N0, N1 = (np.array([Q.month(a) for a, *_ in Z]), .748), (np.array([Q.month(a - b) for a, b, *_ in Z]), .597)
    Y = {t: (np.tile(Q.month(A.leg(3, 0, one=R.PUT / 9, times=t)[0]), (HOLD, 1)), .75) for t in (2.0, 4.0)}
    G0, G1 = (np.tile(y0, (HOLD, 1)), cut(y0)), (np.tile(y1, (HOLD, 1)), cut(y1))
    noS = dict(s=0, g=.75, t=.75)
    L = [("形 A", [N0, Y[2.0]]), ("形 A ＋ 昼の売り", [N0, Y[2.0], G0]), ("形 A ＋ 昼の売り（1日0.05%の費用）", [N0, Y[2.0], G1]), ("形 A（夜1ティック・高配当4ティック不利）", [N1, Y[4.0]]), ("形 A（同じ不利）＋ 昼の売り（1日0.05%）", [N1, Y[4.0], G1])]
    O = pd.DataFrame([dict(形=nm, **Q.total(H, noS, p, dr)) for nm, p in L]).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print("割り引き", r4(G0[1]), r4(G1[1]), "\n" + O.round(2).to_string())
    n = N0[0].mean(0)
    print("月の相関（2019年から）：夜の株", r4(np.corrcoef(y0[120:215], n[120:215])[0, 1]), "・高配当", r4(np.corrcoef(y0[120:215], Y[2.0][0][0][120:215])[0, 1]), "　12月（23日まで）の円", r4(y0[215], 0), "　いちばん悪い日の円", r4(money(FEE)[M >= 109].min(), 0))
    a, b = T.loc["2022年1月〜2026年11月（未確認）"], T.loc["2010〜2017年（代わりの数字、未確認）"]
    p, q, base = O.loc["形 A ＋ 昼の売り"], O.loc["形 A ＋ 昼の売り（1日0.05%の費用）"], O.loc["形 A"]
    s3 = lambda v: "・".join(r4(v[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))      # noqa: E731
    worst = money(FEE)[M >= 109].min()
    G = [("1. 2022年からの t が1.65以上、月の安定度0.5以上", a.一日の平均 > 0 and a.t >= 1.65 and a.月の安定度 >= .5, f"{r4(a.一日の平均, 3)}%・t {r4(a.t)}・安定度 {r4(a.月の安定度)}"),
         ("2. 代わりの数字の2010〜2017年でも、安定度0.5以上", b.月の安定度 >= .5, f"{r4(b.月の安定度)}（1日 {r4(b.一日の平均, 3)}%・t {r4(b.t)}）"),
         ("3. 足して2.53以上・窓3.38以上・2019年から3.65以上", p["割り引き十二月"] >= 2.53 and round(p["一位の窓"], 2) >= 3.38 and round(p["二〇一九年から"], 2) >= 3.65, s3(p)),
         ("4. 1日0.05%の費用でも、2.43を下回らない", q["割り引き十二月"] >= 2.43, s3(q)),
         ("5. いちばん深い月末の落ち込みが形 A より浅く、いちばん悪い日が1.95万円以内", p["一番深い月末"] <= base["一番深い月末"] and worst >= -19_500, f"{p['一番深い月末']:,.0f}円（形 A {base['一番深い月末']:,.0f}円）、最悪の日 {worst:,.0f}円")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(run=run)[CMD]()
