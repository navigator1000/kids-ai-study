#!/usr/bin/env python3
"""前の日の終値より1%以上安く寄った時だけ買う「寄り付き限定の指値」（点数 H の上位8銘柄を100株ずつ、信用取引の口座）。その日の引けで売る（第188部、2026-12-25）。計画書 research/open_limit.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qe_lab.py early <kn の npz> <sv の npz> <kw の npz> <置き場>   2014〜18年の下調べ
  python3 -I -W ignore project/tools/qe_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場>   2019年からを1回だけ開ける
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pz_lab as Z                                                       # noqa: E402
Z.lab()
S, D, P, M, W, K, Q, F, R, stab, s3 = Z.S, Z.D, Z.P, Z.M, Z.W, Z.K, Z.Q, Z.F, Z.R, Z.stab, Z.s3
OUT = os.path.join(HERE, "..", "research", "open_limit")
N0, X0, CAP, RATE = 8, .01, 150_000, 1e-4                                # 注文の本数、前の終値からの下げ、1注文の上限（円）、1日の金利
LEFT = 275_000                                                           # 97.5万円 − 国内FX 30万円 − 信用の保証金40万円
OLD, ON = slice(60, 120), slice(120, 215)                                # 2014〜18年、2019年1月〜2026年11月（2009年1月＝0）
FA, FB = 7.581, -.704                                                    # 第139部：100株の注文が動かす分（往復のティック ＝ exp(a + b log 1日平均の株数)、6まで）
tval = lambda v: float(np.mean(v) / np.std(v, ddof=1) * len(v) ** .5)      # noqa: E731
G = {}


def prep(years):
    """D.T に years を読み、窓・自分の注文が動かす費用・権利落ちの日を付ける"""
    D.load(years)
    T = D.T
    i, s, j = T["i"], T["s"], T["j"]
    sh = pd.DataFrame(K.V / np.where(W.YEN > 0, W.YEN, np.nan)).rolling(60, min_periods=30).mean().to_numpy()
    G["gap"] = M.N[s, j]
    G["own"] = np.minimum(np.exp(FA + FB * np.log(np.maximum(np.nan_to_num(sh[i, j], nan=1), 1))), 6.) * T["tick"] + RATE
    G["exd"] = np.abs(T["px"] / np.where(T["yen"] > 0, T["yen"], np.nan) - 1 - G["gap"]) > 5e-4
    y = T["yen"]
    G["unit"] = np.where(y <= 3000, 1, np.where(y <= 5000, 5, 10))


def book(x=X0, groups=(0,), cap=CAP):
    """日ごとの (売買の日, 点数の高い順の候補, 約定したか, 約定の円, 費用を引いた成績, 1ティック, 注文の円)"""
    T, out = D.T, []
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(np.isin(T["g"][a:b], groups))
        if len(k) < 100:
            continue
        k = k[np.argsort(-(P.pos(T["lin"][k]) + P.pos(T["tree"][k])), kind="stable")]
        k = k[(T["yen"][k] * 100 <= cap) & ~G["exd"][k]]
        q = np.floor(cap / (T["yen"][k] * 100)) * 100
        lim = np.floor(T["yen"][k] * (1 - x) / G["unit"][k]) * G["unit"][k]
        hit = T["ok"][k] & np.isfinite(G["gap"][k]) & (T["px"][k] < lim - 1e-6)      # 指値ちょうどは、買えなかったとみなす
        out.append((T["s"][a], k, hit, q * T["px"][k] * hit, T["x"][k] - G["own"][k], T["tick"][k], q * T["yen"][k]))
    return out


def sim(B, n=N0, rng=None):
    """日ごとの円・1ティックの円・約定の数・注文の円"""
    r = np.zeros((4, len(M.DAY)))
    for s, k, hit, y, g, t, o in B:
        w = slice(None, n) if rng is None else rng.permutation(len(k))[:n]
        r[:, s] = (y[w] * g[w]).sum(), (y[w] * t[w]).sum(), hit[w].sum(), o[w].sum()
    return r


def fills(B, n=N0):
    return pd.DataFrame([dict(s=s, k=k[q], 円=y[q], 純=g[q], ティック=t[q]) for s, k, hit, y, g, t, _ in B for q in np.flatnonzero(hit[:n])])


def line(nm, r, on):
    v, c, use = Q.month(r[0])[on], Q.month(r[1])[on], r[3] > 0
    return dict(形=nm, 約定=r[2][use].mean(), 注文の円=r[3][use].mean(), 一年の円=12 * v.mean(), 安定度=stab(v), 一ティック不利=stab(v - c), 悪い日=r[0].min(), 悪い月=v.min(), 負けた月=int((v < 0).sum()))


def early():
    """2014〜18年だけ：注文の本数と深さ、ほかの柱と合わせた2016〜18年の安定度"""
    os.makedirs(OUT, exist_ok=True)
    prep(range(2014, 2019))
    T1 = []
    for x in (.005, .01, .015, .02):
        B = book(x)
        T1 += [dict(下げ=100 * x, **line(f"{n}本", sim(B, n), OLD)) for n in (6, 8, 10)]
    T1 = pd.DataFrame(T1)
    T1.round(3).to_csv(os.path.join(OUT, "early_grid.csv"), index=False)
    print(T1.round(2).to_string(index=False))
    m = {b: Q.month(sim(book())[0] - b * sim(book())[1]) for b in (0, 1)}
    H, h, w, rows, zero = np.load(ARG[1]), slice(72, 108), slice(84, 120), [], np.zeros(216)
    n_ = {(n, p): S.early(n, p) for n, p in ((10, 1.75 * R.PUT), (10, LEFT), (5, LEFT))}
    x_ = {n: [Q.month(v) for v in D.play(0, n, R.PUT)[:2]] for n in (10,)}
    Z.ready("2019-01-01")
    end = int(np.searchsorted(Z.day, np.datetime64("2019-01-01")))
    TB = Z.table(range(2014, 2019))
    t_ = {p: [Q.month(v) for v in Z.leg(TB, p, end=end)] for p in (2 * R.PUT, LEFT)}
    for nm, night, day, learn, b, lim in (("形 D", (10, 1.75 * R.PUT), 0, None, .75, 0), ("形 J", (10, 1.75 * R.PUT), 1.25, None, 1 / 3, 0), ("形 X（夜の株10銘柄＋寄指）", (10, LEFT), 0, None, 0, 1), ("形 X5（夜の株5銘柄＋寄指）", (5, LEFT), 0, None, 0, 1), ("形 T", None, 0, 2 * R.PUT, 1, 0), ("形 Y（学ぶ株＋寄指）", None, 0, LEFT, 0, 1)):
        q = {}
        for bad in (0, 1):
            y = zero + lim * m[bad] + (n_[night][0] - bad * n_[night][1] if night else 0) + day * (x_[10][0] - bad * x_[10][1]) + (t_[learn][0] - (1 + bad) * t_[learn][1] if learn else 0)
            if b and not learn:
                y = y + S.yields(b, 4. if bad else 2.)
            q[bad] = np.median([stab(H["b"][z][h] + H["e"][z][h] + .75 * b * (H["g"][z][h] + H["t"][z][h]) + y[w]) for z in range(24)])
        rows.append(dict(形=nm, ふつう=q[0], 一ティック不利=q[1]))
    T2 = pd.DataFrame(rows)
    T2.round(3).to_csv(os.path.join(OUT, "early_mix.csv"), index=False)
    print("\n2016〜18年の全体の安定度\n" + T2.round(2).to_string(index=False))
    n0 = n_[10, LEFT][0]
    print("月の相関（2014〜18年）：夜の株と寄指", round(np.corrcoef(n0[OLD], m[0][OLD])[0, 1], 2), "　学ぶ株と寄指", round(np.corrcoef(t_[LEFT][0][OLD], m[0][OLD])[0, 1], 2))


def run():
    os.makedirs(OUT, exist_ok=True)
    prep(range(2014, 2019))
    b0 = sim(book())
    old = Q.month(b0[0])[OLD].mean(), Q.month(b0[0] - b0[1])[OLD].mean()
    prep(range(2019, 2027))
    B = book()
    r = sim(B)
    v, c = Q.month(r[0]), Q.month(r[1])
    f = fills(B)
    f["年"] = M.DAY[f.s].astype("datetime64[Y]").astype(int) + 1970
    f = f[M.DAY[f.s] < np.datetime64("2026-12-01")]
    # 同じ朝に、同じ決まりで買えた範囲の全部との差
    al = {s: g[hit].mean() for s, k, hit, y, g, t, _ in B if hit.any()}
    d = f.groupby("s").純.mean()
    d = d - pd.Series(al).reindex(d.index)
    rng = np.random.default_rng(188)
    luck = [stab(Q.month(sim(B, rng=rng)[0])[ON]) for _ in range(200)]
    one = dict(二〇一九年から=stab(v[ON]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 一ティック不利=stab((v - c)[ON]), くじの上位5パーセント=np.quantile(luck, .95), くじの真ん中=np.median(luck), 差のt=tval(d), 差=100 * d.mean(),
               約定=len(f), 一回の平均=100 * f.純.mean(), 一回の真ん中=100 * f.純.median(), 勝ち=100 * (f.純 > 0).mean(), 一年の円=12 * v[ON].mean(), 悪い日=r[0].min(), 悪い月=v[ON].min(), 負けた月=int((v[ON] < 0).sum()), 注文の円=r[3][r[3] > 0].mean(), 注文の円の最大=r[3].max(), 一番悪い一回=100 * f.純.min(), 一番良い一回=100 * f.純.max(), 二〇一四から一八年の1年の円=12 * old[0])
    Y = f.groupby("年").agg(約定=("純", "size"), 一回の平均=("純", lambda q: 100 * q.mean()), 勝ち=("純", lambda q: 100 * (q > 0).mean()))
    Y["円"] = [v[12 * (y - 2009):min(12 * (y - 2008), 215)].sum() for y in Y.index]
    print(pd.Series(one).round(3).to_string(), "\n", Y.round(2).to_string())
    near = pd.DataFrame([dict(下げ=100 * x, **line(f"{n}本", sim(book(x), n), ON)) for n, x in ((8, .01), (6, .01), (10, .01), (8, .005), (8, .015), (8, .02))])
    oth = []
    for g, nm in ((1, "2001〜3000位"), (2, "1〜500位"), (3, "1ティック0.1〜0.2%")):
        q = book(groups=(g,))
        w, e = sim(q), fills(q)
        e = e[M.DAY[e.s] < np.datetime64("2026-12-01")]
        dd = e.groupby("s").純.mean()
        oth.append(dict(範囲=nm, 約定=len(e), 一回の平均=100 * e.純.mean(), 日のt=tval(dd), 安定度=stab(Q.month(w[0])[ON]), 一年の円=12 * Q.month(w[0])[ON].mean()))
    oth = pd.DataFrame(oth)
    bad = np.argsort(r[0])[:10]
    worst = pd.DataFrame(dict(日=M.DAY[bad].astype(str), 円=r[0][bad], 約定=r[2][bad]))
    eq = np.cumsum(r[0])
    one["日ごとの一番深い落ち込み"] = (np.maximum.accumulate(np.maximum(eq, 0)) - eq).max()
    one["五日の最悪"] = np.convolve(r[0], np.ones(5), "valid").min()
    for nm, q in (("alone", pd.Series(one).to_frame("数字")), ("years", Y), ("near", near), ("others", oth), ("worst", worst)):
        q.round(4).to_csv(os.path.join(OUT, nm + ".csv"))
    print(near.round(2).to_string(index=False), "\n", oth.round(3).to_string(index=False), "\n", worst.round(0).to_string(index=False))
    f.assign(売買の日=M.DAY[f.s], 銘柄=K.CODE[D.T["j"][f.k.to_numpy(int)]], 前の終値=D.T["yen"][f.k.to_numpy(int)], 寄りの値段=D.T["px"][f.k.to_numpy(int)], 引けまでの成績=100 * D.T["x"][f.k.to_numpy(int)]).drop(columns=["s", "k"]).round(4).to_csv(os.path.join(OUT, "trades.csv.gz"), index=False)
    # 全体
    H, dr, tile = np.load(ARG[1]), F.draws(), (lambda u: np.tile(u, (Z.HOLD, 1)))
    new = v[ON].mean(), (v - c)[ON].mean()
    cut = [float(np.clip(o / n, 0, .75)) if n > 0 else .75 for o, n in zip(old, new)]
    nt = {n: D.CC_.nights(["L 半分ずつ"], n, LEFT)["L 半分ずつ"] for n in (10, 5)}
    Z.ready()
    ty, tc = (Q.month(u) for u in Z.leg(Z.table(range(2014, 2027)), LEFT))
    off = lambda u, w: u - u[ON].mean() - w[ON].mean()                   # noqa: E731
    dead = Q.month(-np.bincount(f.s, f.円 * G["own"][f.k.to_numpy(int)], len(M.DAY)))
    dead = v - v[ON].mean() + dead[ON].mean()
    zero, rows = np.zeros(216), []
    rg = np.random.default_rng(189)
    hurt = tile(v).copy()                                                # 毎年1回、買えた1銘柄がその日に半分になる
    mo = W.M[f.s.to_numpy(int)]
    for z in range(Z.HOLD):
        for y in range(2019, 2027):
            q = rg.choice(np.flatnonzero(f.年.to_numpy() == y))
            hurt[z, mo[q]] += f.円.iloc[q] * (-.5 - f.純.iloc[q])
    sets = {"形 X": [nt[10], (.748, .597)], "形 X5": [nt[5], (.748, .597)], "形 Y": [(ty - tc, tc), (.75, .75)]}
    for nm, ((a, ac), (ca, cb)) in sets.items():
        for cs, parts in {"ふつう": [(tile(v), cut[0]), (tile(a), ca)], "どの約定も1ティック不利": [(tile(v - c), cut[1]), (tile(a - ac), cb)], "寄指が効かない": [(tile(dead), 1.), (tile(a), ca)], "もう1つの株が効かない": [(tile(v), cut[0]), (tile(off(a, ac)), 1.)], "両方効かない": [(tile(dead), 1.), (tile(off(a, ac)), 1.)], "毎年1回、買えた1銘柄が半分": [(hurt, cut[0]), (tile(a), ca)], "寄指を入れない（保証金を寝かせる）": [(tile(zero), 1.), (tile(a), ca)]}.items():
            rows.append(dict(形=nm, 場合=cs, **Q.total(H, dict(s=0, g=0, t=0), parts, dr)))
    A = pd.DataFrame(rows)
    A.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print("割り引き", [round(x, 3) for x in cut], "　寄指と夜の株の月の相関", round(np.corrcoef(v[ON], nt[10][0][ON])[0, 1], 2), "　学ぶ株とは", round(np.corrcoef(v[ON], (ty - tc)[ON])[0, 1], 2))
    print(A.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    q = A.set_index(["形", "場合"])
    r2 = lambda u: round(float(u), 2)                                    # noqa: E731
    L = [("1. 寄指だけで★の決まり（2019年から1.0以上・2つの時期0.5以上・1ティック不利0.5以上・くじの上位5%より上）", one["二〇一九年から"] >= 1 and min(one["二一から二三年"], one["二四から二六年"], one["一ティック不利"]) >= .5 and one["二〇一九年から"] > one["くじの上位5パーセント"], "・".join(f"{one[x]:.2f}" for x in ("二〇一九年から", "二一から二三年", "二四から二六年", "一ティック不利", "くじの上位5パーセント"))),
         ("2. 同じ朝に同じ決まりで買えた範囲の平均との差の t が3以上", one["差のt"] >= 3, f"{one['差のt']:.2f}（差{one['差']:.3f}%）"),
         ("3. 8年のうち7年以上プラス", int((Y.円 > 0).sum()) >= 7, f"{int((Y.円 > 0).sum())}年"),
         ("4. ほかの3つの範囲のうち2つ以上で、費用の後の平均がプラス・日の t が2以上", int(((oth.一回の平均 > 0) & (oth.日のt >= 2)).sum()) >= 2, "・".join(f"{a:.2f}%（t {b:.1f}）" for a, b in zip(oth.一回の平均, oth.日のt))),
         ("5. 本数と深さを隣にずらした4通りとも、安定度1.0以上", bool((near.安定度[1:5] >= 1).all()), "・".join(f"{x:.2f}" for x in near.安定度[1:5])),
         ("8. いちばん悪い1日が −14万6,250円（資金の15%）より小さい", one["悪い日"] > -146_250, f"{one['悪い日']:,.0f}円")]
    for nm, w0, w1 in (("形 X", (3.52, 5.01, 4.87), 2.53), ("形 X5", (3.53, 4.58, 4.88), 2.53), ("形 Y", (2.46, 3.17, 3.57), 2.23)):
        o, b, x1, x2, h = (q.loc[(nm, x)] for x in ("ふつう", "どの約定も1ティック不利", "寄指が効かない", "もう1つの株が効かない", "毎年1回、買えた1銘柄が半分"))
        L += [(f"6. {nm}：{w0[0]}・{w0[1]}・{w0[2]}以上", o["割り引き十二月"] >= w0[0] and r2(o["一位の窓"]) >= w0[1] and r2(o["二〇一九年から"]) >= w0[2], s3(o)),
              (f"7. {nm}：どの約定も1ティック不利で{w1}以上", b["割り引き十二月"] >= w1, s3(b)),
              (f"9. {nm}：寄指かもう1つの株が効かなくなっても、真ん中がプラス・マイナスの年20%以下", min(x1["割り引き一年"], x2["割り引き一年"]) > 0 and max(x1["マイナスの見込み"], x2["マイナスの見込み"]) <= 20, f"寄指 {x1['割り引き一年']:,.0f}円・{x1['マイナスの見込み']:.1f}%、もう1つ {x2['割り引き一年']:,.0f}円・{x2['マイナスの見込み']:.1f}%"),
              (f"10. {nm}：毎年1回、買えた1銘柄がその日に半分になっても{2.34 if nm != '形 Y' else 1.79}以上", h["割り引き十二月"] >= (2.34 if nm != "形 Y" else 1.79), s3(h))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in L:
        print("○" if u[1] else "×", u[0], "：", u[2])


if __name__ == "__main__":
    dict(early=early, run=run)[CMD]()
