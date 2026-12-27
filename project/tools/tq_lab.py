#!/usr/bin/env python3
"""SBI の S株の決まりが変わった時の、形 N5 夕方版（第263部、2026-12-27）。計画書 research/s_kabu_change.md。

使い方：python3 -I -W ignore project/tools/tq_lab.py run <su_lab.py touch と同じ11個> <ru_lab.py prep の npz>
"""
import contextlib
import gc
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "s_kabu_change")
sys.argv = ["x", "none", *ARG]
import su_lab as SU                                                      # noqa: E402
SU.OUT = OUT
LATE, NOW, REAL = slice(120, 215), slice(192, 215), slice(180, 215)      # 2019年1月〜2026年11月、2025年1月〜、2024年1月〜（12時30分の値段がある）
FEE = (.0003, .0005, .0010, .0020)
BOX = 168_750.
R_SOON = 12.2e4                                                          # 形 R の、これからの1年（第210部）


def run():
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = SU.tools()
    M, W, Q, D = J.M, J.W, J.Q, J.D
    row, T_ = (lambda x: np.tile(x, (144, 1))), len(M.DAY)               # noqa: E731
    a = np.load(ARG[0])
    O, C = a["O"], a["C"]
    good = np.isfinite(O) & np.isfinite(C) & (O > 0) & (C > 0)
    oc = np.where(good, C / np.where(good, O, 1), np.nan)                # 引け ÷ 寄り
    H1 = J.E.G.bars(ARG[4])[0]
    ho = np.where(good & (np.abs(H1 / np.where(good, O, 1) - 1) <= .3), H1 / np.where(good, O, 1), np.nan)      # 12時30分 ÷ 寄り
    LN, score, z0 = next(iter(J.L.KEY)), J.L.ranks("main"), np.load(os.path.join(ARG[3], "tab_main.npz"))
    for Y in range(2014, 2018):                                          # 2014〜17年の点数 L は、その年より前だけで学んだ式（to_lab.py と同じ）
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j = z0["i"][q["e"]], z0["j"][q["e"]]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for x, y in zip(st[:-1], st[1:]):
            score[i[x], j[x:y]] = (J.L.P.pos(q["lin"][x:y]) + J.L.P.pos(q["tree"][x:y])) / 2
    Y19 = np.datetime64("2019-01-01")
    A = [a_ for a_ in J.K.lists(LN, score, 5, None, first="2014-02-01") if not M.DAY[a_[0]] < Y19 <= M.DAY[a_[1]]]      # 年をまたぐ2018年12月28日の晩は、本体の数え方に入っていないので外す

    def nights(entry, exit_):
        """夜の一覧を、entry（引け・昼・寄り）で買い、次の営業日の exit_（寄り・昼・引け）で売った時の、1口あたりの月の円・範囲に置いた円・置いたお金と、日ごとの％"""
        y, u, put, pc = np.zeros(T_), np.zeros(T_), np.zeros(T_), {}
        for d, e, p in A:
            if not len(p):
                continue
            P = M.pool(d, *M.POOLS[LN])

            def ret(q):
                g = 1 + W.N[e, q]
                g = g * (1 if entry == "引け" else np.nan_to_num(oc[d, q] / (ho[d, q] if entry == "昼" else 1), nan=1.))
                return g * (1 if exit_ == "寄り" else np.nan_to_num(ho[e, q] if exit_ == "昼" else oc[e, q], nan=1.)) - 1
            m = R.PUT * 1.5
            w = R.LAST[d, p] * np.minimum(np.floor(m / 5 / W.YEN[d - 1, p]), 99) / 1.5
            r = ret(p)
            y[e], put[e] = (np.nan_to_num(r) * w).sum(), w[np.isfinite(r)].sum()
            u[e] = np.nan_to_num(ret(P)).mean() * w.sum()
            pc[e] = np.nan_to_num(r).mean()
        return Q.month(y), Q.month(u), Q.month(put), pd.Series(pc)

    def noons(entry, exit_, years):
        """昼の一覧を、entry で買い exit_ で売った時の、1口あたり（昼の株は1.25口）の月の円・置いたお金と、日ごとの％"""
        M.FE = D.T = None                                                 # 前の表を先に捨てる（メモリが足りなくなるため）
        gc.collect()
        with contextlib.redirect_stdout(io.StringIO()):
            D.load(years)
        b, y, put, pc = D.play(0, 5, 1.5 * R.PUT)[4], np.zeros(T_), np.zeros(T_), {}
        for s in np.unique(b[:, 0]).astype(int):
            g = b[b[:, 0] == s]
            j, w, e = g[:, 2].astype(int), g[:, 3] * g[:, 4] / 1.5 * SU.DAY, int(M.NEXT[s])
            if e >= T_ and exit_ != "引け":
                continue
            r = {("寄り", "引け"): lambda: oc[s, j], ("寄り", "翌寄り"): lambda: oc[s, j] * (1 + W.N[e, j]), ("引け", "翌引け"): lambda: (1 + W.N[e, j]) * oc[e, j]}[entry, exit_]() - 1
            y[s], put[s] = (np.nan_to_num(r) * w).sum(), w.sum()
            pc[s] = np.nan_to_num(r).mean()
        return Q.month(y), Q.month(put), pd.Series(pc)

    base, pool, put, d0 = nights("引け", "寄り")
    print("夜の株：この道具と本体の、1口・1か月の円の差（いちばん大きい月）", round(float(np.abs(base[LATE] - L["v"][0][0]).max()), 1))
    tick = base[LATE] - BAD["v"][0][0]
    cut = lambda x, share, cost: (share * (x + cost)[LATE].mean() - cost[LATE].mean()) / x[LATE].mean()      # noqa: E731  費用は割り引かない
    zero = np.zeros(216)

    def leg(x, u, t, cost, dead):
        """（柱、約定が不利の柱、選ぶ力）。x：費用を引いた月の円、cost：費用の円（216か月）"""
        k = np.r_[np.zeros(120), t, 0][:216]
        good_, bad_ = (row(x[LATE]), x[215], cut(x, .748, cost), dead), (row((x - k)[LATE]), x[215] - BAD_T, cut(x - k, .597, cost))
        s = x + cost - u
        return good_, bad_, min(.748 * s[LATE].mean(), s[NOW].mean()) - cost[LATE].mean()
    BAD_T = L["v"][1] - BAD["v"][1]
    small = dict(b=1, e=1, y=70_312.5 / BOX, g=70_312.5 / BOX)
    N5, rows, info = dict(small, v=1.5, d=1), [], []
    dput = noons("寄り", "引け", range(2019, 2027))

    def put_in(name, what, nl=None, dl=None, w=N5):
        """nl：夜の柱（leg の戻り）、dl：昼の柱（月の円、費用の円）。形を数えて1行に"""
        L2, B2, M2, D2 = dict(L), dict(BAD), dict(MU), dict(day)
        if nl:
            L2["v"], B2["v"], M2["v"] = nl
        if dl:
            x, c, k = dl
            L2["d"], B2["d"] = (row(x[LATE]), x[215], cut(x, .75, c), -(k + c)[LATE].mean()), (row((x - k)[LATE]), (x - k)[215], cut(x - k, .75, c))
        t = U.table({name: w}, L2, B2, M2, D2, v, R, red, stab).iloc[0]
        ok = t["厳しい"] >= 2.43 and t["約定が不利"] >= 1.887 and t["夜が止まる：1年"] > 0 and t["夜が止まる：マイナス"] <= 20 and t["追い風なし：マイナス"] <= 10
        mid = t["厳しい"] >= 1.887 and t["約定が不利"] >= 1.5 and t["夜が止まる：1年"] > 0
        rows.append(dict(場合=name, 変わること=what, 見分け="使ってよい" if ok else "量を減らして様子を見る" if mid else "使わない", **{k: t[k] for k in SU.SHOW}))
        return rows[-1]
    x_d, k_d = np.r_[np.zeros(120), L["d"][0][0], L["d"][1]], np.r_[np.zeros(120), L["d"][0][0] - BAD["d"][0][0], L["d"][1] - BAD["d"][1]]
    put_in("0", "変わらない")
    for f in FEE:                                                        # A：手数料
        cn, cd = f * put, f * dput[1]
        put_in(f"A {100*f:.2f}%", "手数料がつく", leg(base - cn, pool, tick, cn, -(np.mean(tick) + cn[LATE].mean())), (x_d - cd, cd, k_d))

    def patch(entry, exit_):
        """12時30分の値段が要る売り買い：2024年からは本当の数字、その前は比で作る"""
        x, u, p_, d1 = nights(entry, exit_)
        k = [e for e in d0.index if np.datetime64("2024-01-01") <= M.DAY[e] < np.datetime64("2026-12-01")]
        r1, r2 = d1[k].mean() / d0[k].mean(), d1[k].std() / d0[k].std()
        pre = slice(120, 180)
        g = lambda z: r1 * z[pre].mean() + r2 * (z[pre] - z[pre].mean())  # noqa: E731
        su, s0 = (x - u)[REAL].mean() / (base - pool)[REAL].mean(), (base - pool)
        x, u = x.copy(), u.copy()
        x[pre] = g(base)
        u[pre] = x[pre] - su * s0[pre]
        info.append(dict(買う=entry, 売る=exit_, 日数=len(k), 元の1晩=100 * d0[k].mean(), 変えた1晩=100 * d1[k].mean(), 平均の比=r1, ぶれの比=r2, 選ぶ力の比=su))
        return x, u
    for nm, what, en, ex, w in (("B", "引けの約定がなくなる（昼の株はやめる）", "昼", "寄り", dict(small, v=1.5)), ("C", "朝の寄りの約定がなくなる", "引け", "昼", N5)):
        x, u = patch(en, ex)
        put_in(nm, what, leg(x, u, tick, zero, -np.mean(tick)), None, w)
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    x0, c0 = (SU.DAY * Q.month(z) / 1.5 for z in D.play(0, 5, 1.5 * R.PUT)[:2])
    put_in("E", "12時30分の約定がなくなる（昼の株は朝の寄りで買う）", None, (x0, zero, c0))
    old = lambda s: 100 * s[[e for e in s.index if M.DAY[e] < np.datetime64("2019-01-01")]].mean()      # noqa: E731
    new = lambda s: 100 * s[[e for e in s.index if np.datetime64("2019-01-01") <= M.DAY[e] < np.datetime64("2026-12-01")]].mean()      # noqa: E731
    one = []
    for nm, what, (en, ex), (hen, hex_) in (("F", "1日1回、朝の寄りだけ", ("寄り", "寄り"), ("寄り", "翌寄り")), ("G", "1日1回、引けだけ", ("引け", "引け"), ("引け", "翌引け"))):
        nx, nu, _, nd = nights(en, ex)
        hx, hp, hd = noons(hen, hex_, range(2014, 2027))
        use = "夜の一覧" if old(nd) >= old(hd) else "昼の一覧"
        one.append(dict(場合=nm, 夜の一覧_2014から18年=old(nd), 昼の一覧_2014から18年=old(hd), 選んだ=use, 夜の一覧_2019から26年=new(nd), 昼の一覧_2019から26年=new(hd)))
        x = nx if use == "夜の一覧" else hx / SU.DAY
        put_in(nm, what + f"（{use}）", leg(x, nu, tick, zero, -np.mean(tick)), None, dict(small, v=1.5))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    del rows[:]                                                          # 後から足した参考（判定は変えない）：昼の株だけやめて続ける
    for f in (0., *FEE):
        cn = f * put
        put_in(f"夜だけ {100*f:.2f}%", "手数料がつく（昼の株はやめる）", leg(base - cn, pool, tick, cn, -(np.mean(tick) + cn[LATE].mean())), None, dict(small, v=1.5))
    more = pd.DataFrame(rows)
    more.round(3).to_csv(os.path.join(OUT, "extra.csv"), index=False)
    more[[k for k in more.columns if "1年" in k or "悪い5%" in k]] /= 1e4
    print("参考（後から足した。判定には使わない）")
    print(more.round(2).drop(columns="変わること").set_index("場合").T.to_string())
    pd.DataFrame(info).round(3).to_csv(os.path.join(OUT, "ratio.csv"), index=False)
    pd.DataFrame(one).round(4).to_csv(os.path.join(OUT, "once.csv"), index=False)
    P = T.copy()
    P[[k for k in P.columns if "1年" in k or "悪い5%" in k]] /= 1e4
    print(pd.DataFrame(info).round(3).to_string(index=False))
    print(pd.DataFrame(one).round(4).to_string(index=False))
    print(P.round(2).drop(columns="変わること").set_index("場合").T.to_string())
    A_ = T[T.場合.str.startswith("A") | (T.場合 == "0")]
    fee = np.interp(-R_SOON, -A_["これから：1年"], [0, *FEE], right=np.nan)
    s = T.set_index("場合")
    U_ = [("1. A：往復0.05%の手数料がついても使ってよい", s.見分け["A 0.05%"] == "使ってよい", f"厳しい{s.厳しい['A 0.05%']:.2f}、これから{s['これから：1年']['A 0.05%']/1e4:.1f}万円"),
          *((f"{i}. {k}：{s.変わること[k]}", s.見分け[k] == "使ってよい", f"厳しい{s.厳しい[k]:.2f}、約定が不利{s.約定が不利[k]:.2f}、これから{s['これから：1年'][k]/1e4:.1f}万円、{s.見分け[k]}") for i, k in ((2, "B"), (3, "C"), (4, "E"))),
          ("5. F・G：1日1回だけでも、量を減らして様子を見る形が残る", all(s.見分け[k] != "使わない" for k in "FG"), "、".join(f"{k}：厳しい{s.厳しい[k]:.2f}・{s.見分け[k]}" for k in "FG"))]
    pd.DataFrame(U_, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U_:
        print("○" if u[1] else "×", u[0], "：", u[2])
    print("これからの1年が形 R（12.2万円）と同じになる往復の手数料：", f"{100*fee:.3f}%" if np.isfinite(fee) else "0.20%でもまだ上")


if __name__ == "__main__":
    dict(run=run)[CMD]()
