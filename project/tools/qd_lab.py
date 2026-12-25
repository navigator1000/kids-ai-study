#!/usr/bin/env python3
"""昼だけの日本株を、寄りでなく「後場の始まり（12時30分）」に買い、その日の引けで売る（第186部、2026-12-25）。計画書 research/afternoon_day.md。

使い方（<置き場> は pq_lab.py と同じ。1時間足は、高値・安値つきで取ったもの）
  python3 -I -W ignore project/tools/qd_lab.py run <kn の npz> <sv の npz> <kw の npz> <置き場> <前に見た銘柄の1時間足> <まだ見ていない銘柄の1時間足>
  python3 -I -W ignore project/tools/qd_lab.py ways|guard <kn の npz> <sv の npz> <kw の npz> <置き場> <前に見た銘柄の1時間足>   （第187部、形 N の守り）
  python3 -I -W ignore project/tools/qd_lab.py again <同じ引数> <recount_noon.py が書いた npz>   （第190部：夜も昼も数え直した形 N の全体）
  python3 -I -W ignore project/tools/qd_lab.py room <同じ引数>   （後から足した確かめ：買付余力がストップ高の値段で数えられる時の、小さくした量）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:4]]
import ps_lab as S                                                       # noqa: E402
D, P, M, W, K, Q, F, R, stab, s3 = S.D, S.P, S.M, S.W, S.K, S.Q, S.F, S.R, S.stab, S.s3
OUT, DAY = os.path.join(HERE, "..", "research", "afternoon_day"), 1.25
FIRST = np.datetime64("2024-12-27")                                      # 1時間足がある最初の日の次
tval = lambda v: float(np.mean(v) / np.std(v, ddof=1) * len(v) ** .5)      # noqa: E731


def bars(d):
    """銘柄ごとの、12時30分の値段（12時台の足の最初の値段）"""
    dn, H = M.DAY.astype("datetime64[D]").astype(int), np.full(M.N.shape, np.nan)
    have = np.zeros(M.N.shape[1], bool)
    for c, code in enumerate(K.CODE):
        f = os.path.join(d, f"{code}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f)
        have[c] = True
        t = h["t"]
        k = (h["o"] > 0) & (t % 86400 >= 12 * 3600) & (t % 86400 < 13 * 3600)
        q = np.minimum(np.searchsorted(dn, t[k] // 86400), len(dn) - 1)
        u = dn[q] == t[k] // 86400
        H[q[u], c] = h["o"][k][u]
    return H, have


def days(H, use, lo, hi=None):
    """日ごとに (売買の日, 銘柄, 行の番号, 点数 H, 今朝の窓, 朝の成績, 午後の成績)。use：使う行"""
    T, a = D.T, np.load(ARG[0])
    O, C = (np.where((a[k] > 0) & (K.V > 0), a[k], np.nan) for k in "OC")
    for x, y in zip(T["st"], T["en"]):
        s = T["s"][x]
        if M.DAY[s] < lo or (hi and M.DAY[s] >= hi):
            continue
        k = x + np.flatnonzero(use[x:y])
        if len(k) < 60:
            continue
        j = T["j"][k]
        h = np.where(np.abs(H[s, j] / O[s, j] - 1) <= .3, H[s, j], np.nan)
        am, pm = h / O[s, j] - 1, C[s, j] / h - 1
        yield s, j, k, P.pos(T["lin"][k]) + P.pos(T["tree"][k]), M.N[s, j], am, pm


def pick(score, n):
    return np.argsort(-score, kind="stable")[:n]


def scores(h, gap):
    return {"H": h, "H と窓": M.z(h) - M.z(gap)}


def part(H, use, lo, hi=None, ns=(10, 30)):
    """銘柄を同じ円ずつ持った時の、日ごとの平均（朝・午後・全部）"""
    o, base = {}, {"朝": [], "午後": []}
    for s, j, k, h, gap, am, pm in days(H, use, lo, hi):
        ok = np.isfinite(am) & np.isfinite(pm) & np.isfinite(gap)
        if ok.sum() < 60:
            continue
        base["朝"].append(am[ok].mean())
        base["午後"].append(pm[ok].mean())
        for nm, v in scores(h[ok], gap[ok]).items():
            for n in ns:
                q = pick(v, n)
                o.setdefault((nm, n), []).append((am[ok][q].mean(), pm[ok][q].mean(), ((1 + am[ok][q]) * (1 + pm[ok][q]) - 1).mean()))
    return {k: np.array(v) for k, v in o.items()}, {k: np.array(v) for k, v in base.items()}


def table(name, r, base):
    rows = []
    for (nm, n), v in r.items():
        am, pm, al = v.T
        rows.append(dict(確かめ=name, 点数=nm, 銘柄=n, 日=len(v), 朝=100 * am.mean(), 朝のt=tval(am), 午後=100 * pm.mean(), 午後のt=tval(pm), 全部=100 * al.mean(), 全部のt=tval(al), ばらつきの比=pm.std() / al.std(), 範囲の朝=100 * base["朝"].mean(), 範囲の午後=100 * base["午後"].mean(), 午後の差=100 * (pm - base["午後"]).mean(), 午後の差のt=tval(pm - base["午後"]), 朝の差=100 * (am - base["朝"]).mean()))
    return rows


def leg(H, n, way):
    """形 J の昼の株1口（16万8,750円）を、2024年12月27日から12時30分に買った時の、日ごとの円と1ティックの円。12時30分の値段がない銘柄は、買えずに枠を空ける"""
    r, c, w = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), np.zeros(len(M.DAY))
    T = D.T
    for s, j, k, h, gap, am, pm in days(H, T["g"] == 0, FIRST):
        v = h if way == "H" else M.z(h) - M.z(np.nan_to_num(gap))
        o = pick(v, n)
        y = np.minimum(np.floor(R.PUT / n / T["yen"][k[o]]), 99) * T["px"][k[o]] * (1 + np.nan_to_num(am[o]))
        late = T["x"][k[o]] - ((1 + np.nan_to_num(am[o])) * (1 + np.nan_to_num(pm[o])) - 1)      # ストップ安で引けて次の朝に売る分
        g = np.where(np.isfinite(pm[o]), pm[o] + np.where(T["dn"][k[o]], late, 0), 0)
        r[s], c[s], w[s] = (y * g).sum(), (y * T["tick"][k[o]] * np.isfinite(pm[o])).sum(), np.isfinite(pm[o]).mean()
    return r, c, w[w > 0].mean()


def run():
    os.makedirs(OUT, exist_ok=True)
    D.load(range(2019, 2027))
    H, have = bars(ARG[4])
    H2, new = bars(ARG[5])
    T, rows = D.T, []
    print("前に見た銘柄", int(have.sum()), "　まだ見ていない銘柄", int(new.sum()))
    seen = part(H, T["g"] == 0, FIRST, np.datetime64("2026-01-01"))
    rows += table("（下調べに使った）501〜2000位、2025年", *seen)
    a, ab = part(H2, (T["g"] > 0) & (T["g"] < 9) & new[T["j"]], FIRST)
    rows += table("まだ見ていない銘柄、2025〜26年", a, ab)
    b, bb = part(H, T["g"] == 0, np.datetime64("2026-01-01"), ns=(5, 10, 30))
    rows += table("501〜2000位、2026年", b, bb)
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "parts.csv"), index=False)
    print(X.round(3).to_string(index=False))
    d1, d2 = a["H と窓", 30][:, 1] - a["H", 30][:, 1], b["H と窓", 10][:, 1] - b["H", 10][:, 1]
    am, pm, al = a["H", 30].T
    L = [("1. まだ見ていない銘柄でも午後に集まる（30銘柄：午後の t 2以上・朝は午後の半分より小さい・ばらつきの比0.7以下）", tval(pm) >= 2 and am.mean() < .5 * pm.mean() and pm.std() / al.std() <= .7, f"午後{100 * pm.mean():.3f}%（t {tval(pm):.1f}）・朝{100 * am.mean():.3f}%・比{pm.std() / al.std():.2f}"),
         ("2. 今朝の窓を足すと良くなる（見ていない銘柄30で差の t 1.65以上、501〜2000位の2026年10銘柄でも差がプラス）", tval(d1) >= 1.65 and d2.mean() > 0, f"差{100 * d1.mean():.3f}%（t {tval(d1):.1f}）・差{100 * d2.mean():.3f}%（t {tval(d2):.1f}）")]
    way = "H と窓" if L[1][1] else "H"
    B, dr, tile, out = np.load(ARG[1]), F.draws(), (lambda v: np.tile(v, (S.HOLD, 1))), []
    z30 = np.concatenate([a["H", 30], part(H, T["g"] == 0, FIRST)[0]["H", 30]])
    share, ratio = min(.8, z30[:, 1].mean() / z30[:, 2].mean()), float(np.std(z30[:, 1]) / np.std(z30[:, 2]))
    late = np.arange(216) >= 192                                         # 2025年1月から
    for n in (5, 10):
        n0, nt = D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R.PUT)["L 半分ずつ"]
        m = np.load(os.path.join(D.DIR, f"month_{n}.npz"))
        x0, c0 = m["yen"] / S.NIGHT[n], m["tick"] / S.NIGHT[n]           # 1口ぶん（寄りで買う、いまの形）
        for w in ("H", "H と窓"):
            r, c, cover = leg(H, n, w)
            r, c = Q.month(r), Q.month(c)
            x1, c1 = np.where(late, r, x0), np.where(late, c, c0)        # 2025年からだけを、12時30分買いに替える
            rg = np.random.default_rng(186)
            on = np.arange(120, 192)
            u = x0[on]
            x2 = np.tile(x1, (S.HOLD, 1))                                # 2019〜24年も、測った割合で午後だけに直した見積もり
            x2[:, on] = share * u.mean() + ratio ** 2 * (u - u.mean()) + u.std(ddof=1) * ratio * (1 - ratio ** 2) ** .5 * rg.standard_normal((S.HOLD, len(on)))
            b_ = (4 - S.NIGHT[n] - DAY) / 3
            for nm, v, k_ in (("いまの形（寄りで買う）", tile(x0), c0), ("2025年からだけ12時30分", tile(x1), c1), ("2019〜24年も見積もりで", x2, c1)):
                if w != "H" and nm.startswith("いま"):
                    continue
                for cs, low in (("ふつう", 0), ("約定が不利", 1)):
                    q = Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(n0 - low * nt), .597 if low else .748), (DAY * (v - low * k_), .75), (tile(S.yields(b_, 4. if low else 2.)), .75)], dr)
                    on2 = slice(192, 215)
                    out.append(dict(形={5: "形 J5", 10: "形 J"}[n], 点数=w, 数え方=nm, 場合=cs, そろった割合=cover, 二五年からの昼の安定度=stab(np.median(v, 0)[on2]), 二五年からの昼の1年の円=12 * DAY * np.median(v, 0)[on2].mean(), **q))
    O = pd.DataFrame(out)
    O.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print("午後に残る割合", round(z30[:, 1].mean() / z30[:, 2].mean(), 3), "→ 使う割合", round(share, 3), "　ばらつきの比", round(ratio, 3))
    print(O.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))
    g = O.set_index(["形", "点数", "数え方", "場合"])
    j, jb, je = (g.loc[("形 J", way, k, cs)] for k, cs in (("2025年からだけ12時30分", "ふつう"), ("2025年からだけ12時30分", "約定が不利"), ("2019〜24年も見積もりで", "ふつう")))
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    L += [(f"3. 形 J：2025年からだけ替えても（点数は {way}）、3.37・4.84・4.80以上、約定が不利でも2.39以上", r2(j["割り引き十二月"]) >= 3.37 and r2(j["一位の窓"]) >= 4.84 and r2(j["二〇一九年から"]) >= 4.80 and r2(jb["割り引き十二月"]) >= 2.39, f"{s3(j)}、不利{jb['割り引き十二月']:.2f}"),
          ("4. 形 J：2019〜24年も見積もりで替えると、3.47以上・窓4.84以上・2019年から4.80以上", r2(je["割り引き十二月"]) >= 3.47 and r2(je["一位の窓"]) >= 4.84 and r2(je["二〇一九年から"]) >= 4.80, s3(je))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in L:
        print("○" if v[1] else "×", v[0], "：", v[2])


NOTE = os.path.join(HERE, "..", "research", "form_n_start")


def missed(H, n):
    """昼の株を引けで売れず、いつも翌朝の寄りで売った時の、月の円（1口）。2024年までは寄りで、2025年からは12時30分で買う"""
    T, a, r = D.T, np.load(ARG[0]), np.zeros(len(M.DAY))
    O, C = (np.where((a[k] > 0) & (K.V > 0), a[k], np.nan) for k in "OC")
    for x, y in zip(T["st"], T["en"]):
        k = x + np.flatnonzero(T["g"][x:y] == 0)
        if len(k) < 5 * n:
            continue
        s, o = T["s"][x], k[pick(P.pos(T["lin"][k]) + P.pos(T["tree"][k]), n)]
        j, e = T["j"][o], M.NEXT[s]
        if e >= len(M.DAY):
            continue
        day, w = C[s, j] / O[s, j] - 1, np.minimum(np.floor(R.PUT / n / T["yen"][o]), 99) * T["px"][o]
        if M.DAY[s] >= np.datetime64("2025-01-01"):
            h = np.where(np.abs(H[s, j] / O[s, j] - 1) <= .3, H[s, j], np.nan)
            day, w = C[s, j] / h - 1, w * np.nan_to_num(h / O[s, j])
        night = np.where(np.isfinite(M.N[e, j]), M.N[e, j], O[e, j] / C[s, j] - 1)
        r[s] = (w * ((1 + np.nan_to_num(day)) * (1 + np.nan_to_num(night)) - 1)).sum()
    return Q.month(r)


def swap(H, n):
    """控えめな数え方の、昼の株1口の月の円と1ティックの円（いま D.T に入っている点数で）"""
    late = np.arange(216) >= 192
    old, new = D.play(0, n, R.PUT * S.NIGHT[n]), leg(H, n, "H")
    x0, c0 = (Q.month(v) / S.NIGHT[n] for v in old[:2])
    r, c = Q.month(new[0]), Q.month(new[1])
    return x0, c0, np.where(late, r, x0), np.where(late, c, c0)


def ways():
    """線1・2・4"""
    sys.argv = ["x", "run", *ARG[:4]]
    import pv_lab as V                                                   # 学び直した点数の置き場の名前だけを使う
    os.makedirs(NOTE, exist_ok=True)
    M.ready()
    H, _ = bars(ARG[4])
    B, dr, rows, L = np.load(ARG[1]), F.draws(), [], []
    home, tile = D.DIR, (lambda v: np.tile(v, (S.HOLD, 1)))
    N0 = {n: D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R.PUT)["L 半分ずつ"] for n in (10, 5)}

    def tot(n, x, c, low=0):
        b_ = (4 - S.NIGHT[n] - DAY) / 3
        return Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(N0[n][0] - low * N0[n][1]), .597 if low else .748), (tile(DAY * (x - low * c)), .75), (tile(S.yields(b_, 4. if low else 2.)), .75)], dr)
    for w in ("元", "乱数1", "乱数2", "別の道具"):
        D.DIR = os.path.join(ARG[3], V.WAYS[w])
        D.load(range(2019, 2027))
        for n in (10, 5):
            x0, c0, x1, c1 = swap(H, n)
            j, q, z = tot(n, x0, c0), tot(n, x1, c1), tot(n, x1, c1, 1)
            rows.append(dict(形={5: "形 N5", 10: "形 N"}[n], 学び方=w, 形Jの厳しい=j["割り引き十二月"], 厳しい=q["割り引き十二月"], 窓=q["一位の窓"], 二〇一九年から=q["二〇一九年から"], 約定が不利=z["割り引き十二月"], 二五年の安定度=stab(x1[192:204]), 二六年の安定度=stab(x1[204:215]), 二五年の円=DAY * x1[192:204].sum(), 二六年の円=DAY * x1[204:215].sum(), 寄りで買った二五年の円=DAY * x0[192:204].sum(), 寄りで買った二六年の円=DAY * x0[204:215].sum()))
            if w == "元":
                m = missed(H, n)
                e = tot(n, m, c1)
                rows[-1].update(売りそびれの厳しい=e["割り引き十二月"], 売りそびれの窓=e["一位の窓"], 売りそびれの一九年から=e["二〇一九年から"], 売りそびれだけの安定度=stab(m[120:215]))
            print(rows[-1], flush=True)
    D.DIR = home
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(NOTE, "ways.csv"), index=False)
    print(X.round(2).to_string(index=False))
    for nm, g in X.groupby("形", sort=False):
        g = g.set_index("学び方")
        a, o, line = g.drop("元"), g.loc["元"], 3.25 if nm == "形 N" else 3.14
        L += [(nm, f"1. ほかの学び方3通りとも{line}以上、うち2通り以上で同じ学び方の形 J 以上", bool((a.厳しい >= line).all() and (a.厳しい >= a.形Jの厳しい).sum() >= 2), "・".join(f"{x:.2f}（形 J {y:.2f}）" for x, y in zip(a.厳しい, a.形Jの厳しい))),
              (nm, f"2. いつも売りそびれて翌朝の寄りで売っても{3.13 if nm == '形 N' else 3.02}以上", bool(o.売りそびれの厳しい >= (3.13 if nm == "形 N" else 3.02)), f"{o.売りそびれの厳しい:.2f}・{o.売りそびれの窓:.2f}・{o.売りそびれの一九年から:.2f}"),
              (nm, "4. 2025年も2026年も、昼の株だけの安定度が1.0以上", bool(min(o.二五年の安定度, o.二六年の安定度) >= 1), f"{o.二五年の安定度:.2f}・{o.二六年の安定度:.2f}")]
    pd.DataFrame(L, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(NOTE, "lines_ways.csv"), index=False)
    for v in L:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


def guard():
    """線3・5。形 J の守りの道具（py_lab.py）に、12時30分買いの昼の株を渡す"""
    sys.argv = ["x", "guard", *ARG[:4]]
    import py_lab as Y
    os.makedirs(NOTE, exist_ok=True)
    M.ready()
    H, _ = bars(ARG[4])
    D.load(range(2019, 2027))
    kept = {n: swap(H, n)[2:] for n in (5, 10)}
    Y.OUT, Y.NAME, Y.V.month, play = NOTE, {5: "形 N5", 10: "形 N"}, (lambda way, n: kept[n]), D.play
    O = np.load(ARG[0])["O"]

    def play2(key, n, put, *a):
        q = list(play(key, n, put, *a))
        B = q[4].copy()
        s, j = B[:, 0].astype(int), B[:, 2].astype(int)
        k = M.DAY[s] >= np.datetime64("2025-01-01")
        up = np.where(k, H[s, j] / O[s, j], 1.0)
        up = np.where(np.abs(up - 1) <= .3, up, np.nan)
        B[:, 5] = np.where(np.isfinite(up), (1 + B[:, 5]) / up - 1, 0)
        B[:, 4] = np.where(np.isfinite(up), B[:, 4] * up, 0)
        q[4] = B
        return q
    D.play = play2
    Y.crash()
    Y.guard()


def room():
    """買付余力をストップ高の値段で数える会社では、同じ現金で注文できる量が減る。前の日の終値に対するストップ高の幅を実際の銘柄で測り、量を減らした時の全体を数える"""
    M.ready()
    H, _ = bars(ARG[4])
    D.load(range(2019, 2027))
    B, dr, tile, rows = np.load(ARG[1]), F.draws(), (lambda v: np.tile(v, (S.HOLD, 1))), []
    lim = lambda y: 1 + W.LIM_W[np.searchsorted(W.LIM_T, y, side="right")] / y      # noqa: E731
    for n in (10, 5):
        t = pd.read_csv(os.path.join(D.DIR, f"trades_{n}.csv"))
        t = t[(t.売買の日 >= "2019-01-01") & (t.寄りの値段 > 0)]
        u = pd.read_csv(os.path.join(ARG[3], f"learn_trades_{n}.csv"))
        u = u[u.売った日 >= "2019-01-01"]
        print({10: "形 N", 5: "形 N5"}[n], "ストップ高まで買えるだけの余力（値段の何倍か）：昼の株の平均", round(float(lim(t.寄りの値段.to_numpy()).mean()), 3), "夜の株の平均", round(float(lim(u.終値.to_numpy()).mean()), 3), "　1日の合計で見た95%点", round(float(np.quantile(u.assign(y=u.終値 * u.株数 * lim(u.終値.to_numpy()), z=u.終値 * u.株数).groupby("買った日")[["y", "z"]].sum().eval("y / z"), .95)), 3))
        b_ = (4 - S.NIGHT[n] - DAY) / 3
        for k in (1., .8, .7, .5, .25):
            n0, nt = D.CC_.nights(["L 半分ずつ"], n, k * S.NIGHT[n] * R.PUT)["L 半分ずつ"]
            old = R.PUT
            R.PUT = k * old                                              # 昼の1口も同じ割合で小さくする（株数の切り捨てもやり直す）
            x0, c0, x1, c1 = swap(H, n)
            R.PUT = old
            for low in (0, 1):
                q = Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(n0 - low * nt), .597 if low else .748), (tile(DAY * (x1 - low * c1)), .75), (tile(S.yields(b_, 4. if low else 2.)), .75)], dr)
                rows.append(dict(形={5: "形 N5", 10: "形 N"}[n], 株の量=k, 場合="約定が不利" if low else "ふつう", **q))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(NOTE, "room.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


def again():
    """夜の株は第165部、昼の株は第178部（2024年まで）と第190部（2025年から12時30分買い）の数え直しで、形 N の全体を数える"""
    sys.argv = ["x", "whole", *ARG[:4]]
    import py_lab as Y
    out = os.path.join(HERE, "..", "research", "recount_n")
    os.makedirs(out, exist_ok=True)
    M.ready()
    z, B, dr, tile, rows = np.load(ARG[5], allow_pickle=True), np.load(ARG[1]), F.draws(), (lambda v: np.tile(v, (S.HOLD, 1))), []
    for n in (10, 5):
        b_ = Y.split(n)[1]
        (n0, nt), (x, c) = Y.nights("数え直し", n), Y.V.month("数え直し", n)
        v = DAY * x
        v[192:215] = z[f"作り直した一覧{n}"].astype(float)
        for nm, u, k in (("形 J（寄りで買う）", DAY * x, 2.), ("形 N（2025年からだけ12時30分）", v, 2.)):
            rows.append(dict(形=nm + ("" if n == 10 else "、5銘柄"), 夜だけの安定度=stab(n0[120:215]), 昼だけの安定度=stab(u[120:215]), **Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(n0), .748), (tile(u), .75), (tile(S.yields(b_, k)), .75)], dr)))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(out, "totals.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


if __name__ == "__main__":
    dict(run=run, ways=ways, guard=guard, room=room, again=again)[CMD]()
