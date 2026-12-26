#!/usr/bin/env python3
"""Vantage を半分の大きさで残し、形 N5 と組み合わせる（形 V6・V6D、第235部、2026-12-26）。計画書 research/half_vantage.md。
証券口座を1つ足すだけの形 V7・V7S と、始める順番の表（第236部）。計画書 research/one_account.md。
始めてからの数か月：想定内の範囲と、量の増やし方（第238部）。計画書 research/first_months.md。
やめる線の作り直し（第239部）。計画書 research/stop_cliff.md。

使い方
  python3 -I -W ignore project/tools/ru_lab.py prep <書き出す npz> <te_lab.py と同じ引数>        オススメの形を、本当の枚数（0.01きざみ）で数えた月の円
  python3 -I -W ignore project/tools/ru_lab.py run|guard|one|less|early|stops|early2 <sj_lab.py と同じ11個> <prep の npz>      第235部の線1〜8／やめる線と Vantage に置くお金／第236部／V6 から Vantage の柱を外した時／第238部／第239部／第238部を新しい線で
  python3 -I -W ignore project/tools/ru_lab.py months <同じ12個>      ランキングのページの線と年ごとの表（月ごとの円、割り引きなし）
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
OUT = os.path.join(HERE, "..", "research", "half_vantage")
USD, HALF = 161.53, 2437.5                                               # 円/ドル、半分の大きさで1回・1銘柄が ATR 1つ動いた時の円
CASE = dict(いま=dict(BTC=49_213., ETH=1_561.), 十万ドル=dict(BTC=100_000., ETH=3_200.))
POOL = .000103 * 245 / 12                                                # 昼の範囲ぜんぶの平均（12時30分→引け、1か月ぶん。第231部）
Y6, YD = (53.75 - 25.3125 - 21.09375) / 16.875, (53.75 - 25.3125) / 16.875
VAN = dict(a=.5, c=1 / 3, b=1, e=1)
FORM = {"形 V5 夕方版（確かめ）": dict(a=1, c=1, b=1, e=1, m=1.5, s=1),
        "形 N5 夕方版": dict(b=1, e=1, v=1.5, d=1, y=1.25 / 3, g=1.25 / 3, t=1.25 / 3),
        "形 N5 週末版": dict(b=1, e=1, w=1.5, h=1, y=1.25 / 3, g=1.25 / 3, t=1.25 / 3),
        "形 V6 夕方版": dict(**VAN, v=1.5, d=1, y=Y6), "形 V6 週末版": dict(**VAN, w=1.5, h=1, y=Y6),
        "形 V6D 夕方版": dict(**VAN, v=1.5, y=YD), "形 V6D 週末版": dict(**VAN, w=1.5, y=YD)}
Y7, YS = (73.75 - 25.3125 - 21.09375) / 2 / 16.875, (83.75 - 25.3125 - 21.09375) / 2 / 16.875
ONE = {"形 V6 夕方版": FORM["形 V6 夕方版"], "第195部の V2（確かめ）": dict(a=1, c=1, B=1, E=1, n=1.5, y=(60 / 16.875 - 1.5) / 2, g=(60 / 16.875 - 1.5) / 2),
       "形 V7 夕方版": dict(a=.5, c=1 / 3, B=1, E=1, v=1.5, d=1, y=Y7, g=Y7), "形 V7 週末版": dict(a=.5, c=1 / 3, B=1, E=1, w=1.5, h=1, y=Y7, g=Y7),
       "形 V7S 夕方版": dict(a=.5, c=1 / 3, v=1.5, d=1, y=YS, g=YS), "形 V7S 週末版": dict(a=.5, c=1 / 3, w=1.5, h=1, y=YS, g=YS),
       "いまのまま（オススメの形だけ）": dict(a=1), "形 N5 夕方版": FORM["形 N5 夕方版"]}
JA = dict(B="ドル円（RAW ECN）", E="ユーロドル（RAW ECN）", n="夜の株（元の形）", a="オススメの形", c="S&P500 の押し目買い", b="ドル円", e="ユーロドル", v="夜の株（夕方版）", w="夜の株（週末版）", m="夜の株10銘柄", d="昼の株（夕方版）", h="昼の株（週末版）", s="昼の株（14.7万円）", y="高配当株", g="金", t="暗号資産")


def prep():
    out = ARG[0]
    sys.argv = ["x", "run", *ARG[1:]]
    import fg_lab as FG                                                  # noqa: E402
    FG.data()
    JX = FG.Q.JX
    JX.yen(False)
    v, n = {k: np.zeros((144, 119)) for k in ("半分", *CASE)}, []
    for h in range(12):
        B = JX.Book(h, JX.VAN)
        for r in range(12):
            T = B.trades(r)
            v["半分"][12 * h + r] = np.bincount(T.m, T.net * HALF, 119)[:119]
            for k, p in CASE.items():
                lot = .01 * T.coin.map(p).to_numpy() * USD               # 0.01枚の円
                q = np.maximum(np.round(HALF * T.w / lot), 1)
                v[k][12 * h + r] = np.bincount(T.m, T.net * q * lot / T.w, 119)[:119]
                if h == 9 and r == 0:
                    n.append(pd.DataFrame(dict(値段=k, coin=T.coin, 枚数=q / 100, 大きさ=q * lot / T.w / HALF))[T.m >= 24])
    print(pd.concat(n).groupby(["値段", "coin"]).agg(["mean", "min", "max"]).round(3).to_string())
    np.savez(out, **{f"v{i}": x for i, x in enumerate(v.values())})


def legs():
    """柱（144通り×95か月の円、12月の円、割り引き、効かない時の平均）、約定が不利の柱、選ぶ力の円、昼の株、本当の枚数のオススメの形"""
    os.makedirs(OUT, exist_ok=True)
    sys.argv = ["x", "none", *ARG[:11]]
    import sj_lab as K                                                   # noqa: E402
    V, T4, M, W, R, E, S, Q, C, D, N = K.V, K.T4, K.M, K.W, K.R, K.E, K.S, K.Q, K.C, K.D, K.V.N
    M.ready()
    sys.argv = ["x", "none", *ARG[:5], ARG[7]]
    import qj_lab as J                                                   # noqa: E402
    sys.argv = ["x", "none", *ARG[:8]]
    import rf_lab as F                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        L, BAD = J.legs()
        D.load(range(2019, 2027))
    H, H1, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], next(iter(V.L.KEY))
    row, red, stab, LATE, NOW = (lambda v: np.tile(v, (144, 1))), J.red, J.stab, slice(120, 215), slice(192, 215)      # noqa: E731
    i, c5, dec = np.array([h + 12 * (r % 2) for h in range(12) for r in range(12)]), dict(zip(Q.FIVE, H["cut"])), dict(zip(Q.FIVE, H["dec"]))
    for k in "gt":
        L[k] = (.75 * H[k][i][:, 108:], .75 * dec[k], float(c5[k]), 0.)
    score, r0 = V.L.ranks("main"), K.lastrow(0)
    skill = lambda v, u, c, cut: min(cut * (v - u)[LATE].mean(), (v - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    MU = {}
    for k, n, wide, A in (("v", 5, 1.5, V.lists(LN, score, 5)[1]), ("w", 5, 1.5, K.lists(LN, score, 5, r0)), ("m", 10, 1.5, V.lists(LN, score, 10)[1])):
        a, t = (x / wide for x in V.L.yen(A, n, wide * R.PUT))
        L[k], BAD[k] = (row(a[LATE]), a[215], .748, -t[LATE].mean()), (row((a - t)[LATE]), (a - t)[215], .597)
        N.SIZE[f"n{n}"] = wide
        x, u = N.night(f"n{n}", A)
        MU[k] = skill(x, u, 0 * x, .748) / wide
    x, c = F.noon()
    day = {"s": (x, x - c, c, F.SHARE)}
    X0 = C.daytable()
    for k in "dh":
        if k == "h":
            C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        q = T4.legs(5, 1.5, H1)["d"]
        day[k] = (q[0], q[1], q[4], T4.DAY)
    for k, (x, z, c, _) in day.items():
        L[k], BAD[k] = (row(x[LATE]), x[215], .75, -c[LATE].mean()), (row(z[LATE]), z[215], .75)
    (yx, yu), yc = N.dividend(), np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    MU["y"] = skill(yx, yu, yc, .75)
    P = np.load(ARG[11])
    v = [P[f"v{q}"][:, 24:] * 2 for q in range(3)]                       # 半分の大きさの円なので、1口（a＝1）あたりに直す
    print("prep の「半分」は、もとのオススメの形のちょうど半分か：いちばん大きい違い", round(float(np.abs(v[0] - L["a"][0]).max()), 6), "円")
    return L, BAD, MU, day, v, R, red, stab


def table(FORM, L, BAD, MU, day, v, R, red, stab, many=None):
    """形ごとに、手堅さ・守り・1年の円を数える。many：事故の試験で使う銘柄の数（夜の株と昼の株。なければ5、m は10）"""
    many = {**dict.fromkeys("nvwdhs", 5), "m": 10, **(many or {})}
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)
    mean = lambda k: L[k][0].mean(1, keepdims=True)                      # noqa: E731
    cutd = lambda k: red(L[k][0], L[k][2] * mean(k))                     # noqa: E731
    soon = lambda k: red(L[k][0], np.minimum(L[k][2] * mean(k), L[k][0][:, -23:].mean(1, keepdims=True)))      # noqa: E731

    def strict(w, T):
        y = sum(q * red(T[k][0], T[k][2] * T[k][0].mean(1, keepdims=True)) for k, q in w.items())
        d = sum(q * np.broadcast_to(T[k][1], (144,)) for k, q in w.items())
        return float(np.median([stab(np.r_[a, b]) for a, b in zip(y, d)]))

    def crash(w):
        """夜の株は毎年2銘柄、昼の株は毎年1銘柄が、1日で半分になる"""
        T, rg = dict(L), np.random.default_rng(212)
        for k, times, one in (*((k, 2, R.PUT / many[k]) for k in "nvwm"), *((k, 1, z[3] * R.PUT / many[k]) for k, z in day.items())):
            if k in w:
                y = L[k][0].copy()
                for h in range(144):
                    for Y in range(8):
                        for z in rg.integers(0, 11 if Y == 7 else 12, times):
                            y[h, 12 * Y + z] -= .5 * one
                T[k] = (y, *L[k][1:])
        return strict(w, T)

    def year(y):
        a = y[ri[:, None], mi].sum(1)
        return np.median(a), np.quantile(a, .05), 100 * (a < 0).mean()

    def none(k):
        """市場の追い風が消えて、選ぶ力だけが残った柱"""
        if k in "acbgtB":
            return red(L[k][0], 0 * mean(k))
        if k in MU:
            return red(L[k][0], 0 * mean(k) + MU[k])
        return soon(k) - (POOL * day[k][3] * R.PUT if k in day else 0.)
    rows = []
    for nm, w in FORM.items():
        t = sum(q * L[k][0] for k, q in w.items())
        h, o2 = next((k for k in w if k in "vwmn"), "a"), next((k for k in w if k in "dhs"), "y" if "y" in w else "a")
        dead = {ks: year(sum(q * (red(L[k][0], L[k][3]) if k in ks else cutd(k)) for k, q in w.items())) for ks in (h, o2, h + o2, "a", "b", "e", "a" + h, "be") if all(z in w for z in ks)}
        r = dict(形=nm, 厳しい=strict(w, L), 窓=np.median([stab(y[53:]) for y in t]), 二〇一九年から=np.median([stab(y) for y in t]), 約定が不利=strict(w, {**L, **BAD}), 事故=crash(w),
                 月末の落ち込み=np.median((np.maximum.accumulate(np.maximum(np.cumsum(t, 1), 0), 1) - np.cumsum(t, 1)).max(1)))
        for q, lab in ((1, "本当の枚数：いま"), (2, "本当の枚数：十万ドル")):
            r[lab] = strict(w, {**L, "a": (v[q], *L["a"][1:])}) if "a" in w else np.nan
        if "a" in w:                                                     # いまの値段の本当の枚数で数えた、1の3つの数字と追い風なし
            u = {**{k: L[k][0] for k in w}, "a": v[1]}
            z = sum(q * u[k] for k, q in w.items())
            r["本当の枚数：窓"], r["本当の枚数：二〇一九年から"] = np.median([stab(y[53:]) for y in z]), np.median([stab(y) for y in z])
            _, _, r["本当の枚数：追い風なしのマイナス"] = year(sum(q * (red(v[1], 0 * mean(k)) if k == "a" else none(k)) for k, q in w.items()))
        for tag, y in (("割り引き", year(sum(q * cutd(k) for k, q in w.items()))), ("これから", year(sum(q * soon(k) for k, q in w.items()))), ("追い風なし", year(sum(q * none(k) for k, q in w.items()))), *(("＋".join(JA[k] for k in ks) + "が止まる", y) for ks, y in dead.items())):
            r[tag + "：1年"], r[tag + "：悪い5%"], r[tag + "：マイナス"] = y
        r["夜が止まる：1年"], r["夜が止まる：マイナス"], r["2つが止まる：1年"] = dead[h][0], dead[h][2], dead[h + o2][0]
        rows.append(r)
    return pd.DataFrame(rows).set_index("形")


def one():
    """第236部：証券口座を1つ足すだけの形"""
    global OUT
    L, *rest = legs()
    import rf_lab as F, sj_lab as K                                      # noqa: E401, E402
    MU, R = rest[1], rest[4]
    N, W, LATE, NOW = K.V.N, K.W, slice(120, 215), slice(192, 215)
    N.SIZE["n5"] = 1.5
    P = F.E.D.CC_.P if hasattr(F.E.D.CC_, "P") else __import__("pb_lab")
    x, u = N.night("n5", [(d, e, p) for d, e, p, *_ in P.play("main", 5)[0]["L 半分ずつ"][2]])
    MU["n"] = min(.748 * (x - u)[LATE].mean(), (x - u)[NOW].mean()) / 1.5
    OUT = os.path.join(HERE, "..", "research", "one_account")
    os.makedirs(OUT, exist_ok=True)
    T = table(ONE, L, *rest)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    show = ["厳しい", "窓", "二〇一九年から", "約定が不利", "事故", "月末の落ち込み", "本当の枚数：いま", "本当の枚数：窓", "本当の枚数：二〇一九年から", "本当の枚数：十万ドル", *(f"{a}：{b}" for a in ("割り引き", "これから", "追い風なし") for b in ("1年", "悪い5%", "マイナス")), "本当の枚数：追い風なしのマイナス", "夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]
    print(T[show].T.round(2).to_string())
    done = []
    for nm in T.index[2:6]:
        b = T.loc[nm]
        s3 = lambda p, q, r: f"{p:.2f}・{q:.2f}・{r:.2f}"                # noqa: E731
        real = (b["本当の枚数：いま"], b["本当の枚数：窓"], b["本当の枚数：二〇一九年から"])
        done += [(nm, "1. 手堅さ 2.43・3.82・3.52以上", b.厳しい >= 2.43 and b.窓 >= 3.82 and b.二〇一九年から >= 3.52, s3(b.厳しい, b.窓, b.二〇一九年から)),
                 (nm, "2. 約定がいつも不利で1.887以上", b.約定が不利 >= 1.887, f"{b.約定が不利:.2f}"),
                 (nm, "3. 夜の株が止まった1年：真ん中プラス・マイナス20%以下", b["夜が止まる：1年"] > 0 and b["夜が止まる：マイナス"] <= 20, f"{b['夜が止まる：1年'] / 1e4:.1f}万円・{b['夜が止まる：マイナス']:.1f}%"),
                 (nm, "4. 夜の株と昼の株が止まった1年：真ん中プラス", b["2つが止まる：1年"] > 0, f"{b['2つが止まる：1年'] / 1e4:.1f}万円"),
                 (nm, "5. 追い風なしの1年：10万円以上・マイナス10%以下", b["追い風なし：1年"] >= 1e5 and b["追い風なし：マイナス"] <= 10, f"{b['追い風なし：1年'] / 1e4:.1f}万円・{b['追い風なし：マイナス']:.1f}%"),
                 (nm, "6. 大きな事故でも1.887以上", b.事故 >= 1.887, f"{b.事故:.2f}"),
                 (nm, "7. 割り引いた1年が21.4万円以上", b["割り引き：1年"] >= 214_000, f"{b['割り引き：1年'] / 1e4:.1f}万円（悪い5% {b['割り引き：悪い5%'] / 1e4:+.1f}万円）"),
                 (nm, "8. 本当の枚数でも1と5を保つ", real[0] >= 2.43 and real[1] >= 3.82 and real[2] >= 3.52 and b["本当の枚数：追い風なしのマイナス"] <= 10, f"{s3(*real)}、追い風なしのマイナス{b['本当の枚数：追い風なしのマイナス']:.1f}%")]
    pd.DataFrame(done, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for y in done:
        print("○" if y[2] else "×", y[0], y[1], "：", y[3])


def quiet(w, L, MU, day, R):
    """市場の追い風が消えて、選ぶ力だけが残った時の、柱ごとの月の平均（table() の none と同じ決まり）"""
    out = {}
    for k in w:
        m = L[k][0].mean(1, keepdims=True)
        if k in "acbgtB":
            out[k] = 0 * m
        elif k in MU:
            out[k] = 0 * m + MU[k]
        else:
            out[k] = np.minimum(L[k][2] * m, L[k][0][:, -23:].mean(1, keepdims=True)) - (POOL * day[k][3] * R.PUT if k in day else 0.)
    return out


def stops():
    """第239部：10%の人だけが触れる深さ × 1.05 を切り上げて、やめる線を作り直す"""
    L, BAD, MU, day, v, R, red, stab = legs()
    import op_lab as G                                                   # noqa: E402
    out, rows, Y5, Y0 = os.path.join(HERE, "..", "research", "stop_cliff"), [], (4 - 1.5 - 1.25) / 3, (4 - 1.5) / 3
    os.makedirs(out, exist_ok=True)
    F3 = lambda h, *k: dict(b=1, e=1, **dict.fromkeys("ygt", h), **dict(k))                                      # noqa: E731
    W = {"形 N5 夕方版": F3(Y5, ("v", 1.5), ("d", 1)), "形 D5 夕方版": F3(Y0, ("v", 1.5)), "形 D 夕方版": F3(.75, ("m", 1.75)), "形 V6 夕方版": FORM["形 V6 夕方版"],
         "形 V6 夕方版（押し目買いなし）": {k: q for k, q in FORM["形 V6 夕方版"].items() if k != "c"},
         "形 N5 週末版": F3(Y5, ("w", 1.5), ("h", 1)), "形 D5 週末版": F3(Y0, ("w", 1.5)), "形 V6 週末版": FORM["形 V6 週末版"]}
    draw = []
    for seed in (131, 238, 7):
        g = np.random.default_rng(seed)
        draw.append((g.integers(0, 144, 40000), (g.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)))
    cut, off = {k: red(q[0], q[2] * q[0].mean(1, keepdims=True)) for k, q in L.items()}, {k: red(q[0], q[3]) for k, q in L.items()}
    seen = {}
    for nm, w in W.items():
        for lab, u, st in (("全体", w, 5000), *((JA[k], {k: q}, 2500) for k, q in w.items())):
            if lab != "全体" and (lab, round(u[next(iter(u))], 3)) in seen:
                continue
            seen[(lab, round(u[next(iter(u))], 3))] = 1
            top = [G.fall(sum(q * cut[k] for k, q in u.items())[p[:, None], t]).max(1) for p, t in draw]
            x = np.ceil(1.05 * max(np.quantile(q, .9) for q in top) / st - 1e-9) * st
            bad = [G.fall(sum(q * off[k] for k, q in u.items())[p[:, None], t]) for p, t in draw]
            real = G.fall(sum(q * L[k][0] for k, q in u.items())).max(1)
            rows.append(dict(形=nm if lab == "全体" else "柱", 線=lab, 口=np.nan if lab == "全体" else next(iter(u.values())), 一割の深さ=max(np.quantile(q, .9) for q in top), 新しい線=x, 間違ってやめる3年=100 * max((q >= x - 1e-9).mean() for q in top),
                             量が5パーセント大きい時=100 * max((1.05 * q >= x - 1e-9).mean() for q in top), 気づける1年=100 * min((b[:, :12].max(1) >= x).mean() for b in bad), 気づける2年=100 * min((b[:, :24].max(1) >= x).mean() for b in bad), 本当の並びで触れる組=100 * (real >= x).mean()))
    T = pd.DataFrame(rows)
    T.round(1).to_csv(os.path.join(out, "stops.csv"), index=False)
    print(T.round(1).to_string(index=False))
    A = T[T.線 == "全体"]
    for lab, ok, x in (("a. 3年に間違ってやめる割合が8%以下", (A.間違ってやめる3年 <= 8).all(), A.間違ってやめる3年.max()), ("b. 全部が効かない時、2年で95%以上気づける", (A.気づける2年 >= 95).all(), A.気づける2年.min()), ("c. 本当の並びで触れる組が10%以下", (A.本当の並びで触れる組 <= 10).all(), A.本当の並びで触れる組.max())):
        print("○" if ok else "×", lab, "：いちばん悪い形で", round(x, 1), "%")


def early():
    """第238部：始めてからの数か月の想定内の範囲、量の増やし方6つ、結果から分かること"""
    global OUT
    L, BAD, MU, day, v, R, red, stab = legs()
    OUT = os.path.join(HERE, "..", "research", "first_months")
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(238)
    p, s = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    new2 = CMD == "early2"                                               # early2：第239部で作り直した線で数え直す
    WORLD, STOP, MON = ("見込みどおり", "半分", "追い風なし", "全部止まった"), {"形 N5 夕方版": 60_000, "形 V6 夕方版": 75_000, "形 N5 週末版": 75_000} if new2 else {"形 N5 夕方版": 53_000, "形 V6 夕方版": 69_000, "形 N5 週末版": 69_000}, (1, 2, 3, 6, 12)
    look, plan, know = [], [], []

    for nm, stop in STOP.items():
        w, new, old = FORM[nm], {}, {}
        cut = {k: L[k][2] * L[k][0].mean(1, keepdims=True) for k in w}
        mean = dict(zip(WORLD, (cut, {k: .5 * m for k, m in cut.items()}, quiet(w, L, MU, day, R), {k: L[k][3] for k in w})))
        for g in WORLD:
            m = mean[g]
            x = {k: q * red(L[k][0], m[k])[p[:, None], tt] for k, q in w.items()}
            old[g] = sum((x[k] for k in w if k in "ac"), np.zeros((40000, 36)))       # Vantage は、はじめから同じ量
            new[g] = sum(x[k] for k in w if k not in "ac")
            c = np.cumsum(old[g] + new[g], 1)
            look += [dict(形=nm, 世界=g, 月=n, 真ん中=np.median(c[:, n - 1]), 悪い5パーセント=np.quantile(c[:, n - 1], .05), 悪い1パーセント=np.quantile(c[:, n - 1], .01), マイナスの割合=100 * (c[:, n - 1] < 0).mean()) for n in MON]
        for lab in "ABCDEF":
            for g in WORLD:
                a, b, k = new[g], old[g], np.full(40000, 1. if lab == "A" else .25)
                tot, top, on, base = np.zeros(40000), np.zeros(40000), np.ones(40000, bool), np.zeros(40000)
                for n in range(36):
                    if n == 1 and lab == "B" or n == 3 and lab == "C":
                        k[:] = 1
                    if lab == "D" and n and n % 3 == 0:                  # 4分の1の人は、直前の3か月ごとに見直す（合計がプラスになったら全量）
                        k[(k < 1) & (tot > 0)] = 1
                    if lab == "E" and n in (3, 6):
                        k[:] = .5 if n == 3 else 1
                    if lab == "F" and n == 12:
                        on &= tot > 0
                        k[:] = 1
                    tot += on * (k * a[:, n] + b[:, n])
                    hit = tot - top < -stop * (1 if b.any() else k)      # やめる線は量に合わせて縮める。形 V6 は Vantage の量が変わらないので、線もそのまま
                    on &= ~hit
                    up = tot > top
                    top[up] = tot[up]
                plan.append(dict(形=nm, 案=lab, 世界=g, 三年の真ん中=np.median(tot), 三年の平均=tot.mean(), 悪い5パーセント=np.quantile(tot, .05), 途中で止めた割合=100 * (~on).mean()))
        pri = dict(zip(WORLD, (.5, .2, .2, .1)))
        for n in (3, 6, 12):
            win = {g: ((old[g] + new[g])[:, :n].sum(1) > 0).mean() for g in WORLD}
            up, dn = sum(pri[g] * win[g] for g in WORLD), sum(pri[g] * (1 - win[g]) for g in WORLD)
            know.append(dict(形=nm, 月=n, プラスになる割合=100 * up, プラスの後で全部止まった割合=100 * pri[WORLD[3]] * win[WORLD[3]] / up, マイナスの後で全部止まった割合=100 * pri[WORLD[3]] * (1 - win[WORLD[3]]) / dn, マイナスの後で見込みどおりの割合=100 * pri[WORLD[0]] * (1 - win[WORLD[0]]) / dn))
    look, plan, know = pd.DataFrame(look), pd.DataFrame(plan), pd.DataFrame(know)
    for T, f in ((look, "look"), (plan, "plan"), (know, "know")):
        T.round(1).to_csv(os.path.join(OUT, f + "2" * new2 + ".csv"), index=False)
    print(look.round(1).to_string(index=False))
    for nm in STOP:
        print(nm)
        print(plan[plan.形 == nm].pivot(index="案", columns="世界", values=["三年の真ん中", "悪い5パーセント", "途中で止めた割合"]).round(1).to_string())
        a = plan[(plan.形 == nm) & (plan.世界 == WORLD[0])].set_index("案").三年の真ん中
        d = plan[(plan.形 == nm) & (plan.世界 == WORLD[3])].set_index("案").悪い5パーセント
        ok = [q for q in a.index if a[q] >= .88 * a["A"]]
        print("88%以上残る案", {q: round(100 * a[q] / a["A"], 1) for q in a.index}, "→ 選ばれた案", max(ok, key=lambda q: d[q]))
    print(know.round(1).to_string(index=False))


early2 = early


def less():
    """後から足した確かめ（判定は変えない）：形 V6 から、S&P500 の押し目買い・Vantage の柱を外した時"""
    out = {}
    for nm in ("形 V6 夕方版", "形 V6 週末版"):
        out[nm] = FORM[nm]
        for lab, off in (("押し目買いなし", "c"), ("Vantage の柱なし（83.75万円）", "ac")):
            out[f"{nm}：{lab}"] = {k: q for k, q in FORM[nm].items() if k not in off}
    T = table(out, *legs())
    T.round(3).to_csv(os.path.join(OUT, "less.csv"))
    show = ["厳しい", "窓", "二〇一九年から", "約定が不利", "事故", "月末の落ち込み", *(f"{a}：{b}" for a in ("割り引き", "これから", "追い風なし") for b in ("1年", "悪い5%", "マイナス")), "夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]
    print(T[show].T.round(2).to_string())


def months():
    """ランキングのページに載せる、月ごと・年ごとの円（割り引きなし、始まりの時刻と月を変えた144通りの真ん中）"""
    L, *_ = legs()
    H, i = np.load(ARG[1]), np.array([h + 12 * (r % 2) for h in range(12) for r in range(12)])
    X = {nm: sum(q * L[k][0] for k, q in FORM[nm].items()) for nm in ("形 N5 夕方版", "形 V6 夕方版")}
    X["国内だけの形"] = sum(H[k][i][:, 108:] for k in "besgt")            # 1つ22.5万円の箱が3つと、為替の2つ（第113部）
    X["いまのまま（オススメの形だけ）"] = L["a"][0]
    ym = pd.period_range("2019-01", "2026-11", freq="M")
    M = pd.concat([pd.DataFrame(dict(形=nm, 月=ym.astype(str), 円=np.median(x, 0), 累計=np.median(np.cumsum(x, 1), 0))) for nm, x in X.items()])
    Y = pd.DataFrame({nm: [np.median(x[:, ym.year == y].sum(1)) for y in range(2019, 2027)] for nm, x in X.items()}, index=pd.Index(range(2019, 2027), name="年"))
    out = os.path.join(HERE, "..", "research", "rank")
    M.round(0).to_csv(os.path.join(out, "form_months.csv"), index=False)
    Y.round(0).to_csv(os.path.join(out, "form_years.csv"))
    print((Y / 1e4).round(1).T.to_string())
    print({nm: (round(12 * float(np.median(x.mean(1))) / 1e4, 1), "いちばん悪い月", M[M.形 == nm].sort_values("円").iloc[0][["月", "円"]].tolist()) for nm, x in X.items()})


def run():
    T = table(FORM, *legs())
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.dropna(axis=1, how="all").T.dropna(how="all").round(2).to_string())
    done = []
    for nm in T.index[3:]:
        b, a = T.loc[nm], T.loc["形 N5 " + nm.split()[-1]]
        s3 = f"{b.厳しい:.2f}・{b.窓:.2f}・{b.二〇一九年から:.2f}"
        done += [(nm, "1. 手堅さ 3.00・4.59・3.91以上", b.厳しい >= 3 and b.窓 >= 4.59 and b.二〇一九年から >= 3.91, s3),
                 (nm, "2. 約定がいつも不利で2.10以上", b.約定が不利 >= 2.1, f"{b.約定が不利:.2f}"),
                 (nm, "3. 夜の株が止まった1年：真ん中プラス・マイナス15%以下", b["夜が止まる：1年"] > 0 and b["夜が止まる：マイナス"] <= 15, f"{b['夜が止まる：1年'] / 1e4:.1f}万円・{b['夜が止まる：マイナス']:.1f}%"),
                 (nm, "4. 日本株の2つが止まった1年：真ん中プラス", b["2つが止まる：1年"] > 0, f"{b['2つが止まる：1年'] / 1e4:.1f}万円"),
                 (nm, "5. 追い風なしの1年：10万円以上・マイナス10%以下", b["追い風なし：1年"] >= 1e5 and b["追い風なし：マイナス"] <= 10, f"{b['追い風なし：1年'] / 1e4:.1f}万円・{b['追い風なし：マイナス']:.1f}%"),
                 (nm, "6. 大きな事故でも2.20以上", b.事故 >= 2.2, f"{b.事故:.2f}"),
                 (nm, "7. 割り引いた1年が、同じ版の形 N5 より少なくない", b["割り引き：1年"] >= a["割り引き：1年"], f"{b['割り引き：1年'] / 1e4:.1f}万円（形 N5 は{a['割り引き：1年'] / 1e4:.1f}万円）"),
                 (nm, "8. 本当の枚数で下がりが0.10以内、10万ドルでも2.43以上", b["本当の枚数：いま"] >= b.厳しい - .1 and b["本当の枚数：十万ドル"] >= 2.43, f"{b.厳しい:.2f}→{b['本当の枚数：いま']:.2f}、10万ドルなら{b['本当の枚数：十万ドル']:.2f}")]
    pd.DataFrame(done, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for y in done:
        print("○" if y[2] else "×", y[0], y[1], "：", y[3])


def guard():
    """やめる線（qj_lab.guard と同じ決まり）、Vantage に置くお金、年ごとの円、申告が要る年の割合"""
    L, BAD, MU, day, v, R, red, stab = legs()
    import op_lab as G                                                   # noqa: E402
    rng = np.random.default_rng(131)
    p, s = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 12))
    tt, O, Y = (s[:, :, None] + np.arange(3)).reshape(40000, 36), [], []
    for nm in ("形 V6 夕方版", "形 V6 週末版"):
        w = FORM[nm]
        U = {k: q * (v[1] if k == "a" else L[k][0]) for k, q in w.items()}              # オススメの形は、いまの値段の本当の枚数
        good = {k: red(x, L[k][2] * x.mean(1, keepdims=True))[p[:, None], tt] for k, x in U.items()}
        bad = {k: red(x, w[k] * L[k][3])[p[:, None], tt] for k, x in U.items()}
        real = G.fall(sum(U.values())).max(1)
        for lab, g, d, st in (("全体", sum(good.values()), sum(bad.values()), 1000), *((JA[k], good[k], bad[k], 500) for k in w)):
            x = G.line(g, st)
            O.append(dict(形=nm, 線=lab, 円=x, 間違ってやめる3年=G.hit(g, x, 36), 気づける1年=G.hit(d, x, 12), 気づける2年=G.hit(d, x, 24), 本当の並びで線に触れる組=100 * (real >= x).mean() if lab == "全体" else np.nan))
        t = sum(U.values())
        Y += [dict(形=nm, 年=y, 真ん中=np.median(t[:, 12 * (y - 2019):12 * (y - 2018)].sum(1)), 本番の時刻=t[0, 12 * (y - 2019):12 * (y - 2018)].sum()) for y in range(2019, 2027)]
        m = sum(good[k][:, :12].sum(1) for k in "abce")
        print(nm, f"為替と Vantage のもうけが1年で20万円を超える割合 {100 * (m > 200_000).mean():.1f}%（真ん中 {np.median(m):,.0f}円）")
    O, Y = pd.DataFrame(O), pd.DataFrame(Y).round(dict(真ん中=-2, 本番の時刻=-2))
    O.round(1).to_csv(os.path.join(OUT, "stops.csv"), index=False)
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(O.round(1).to_string(index=False))
    print(Y.pivot(index="年", columns="形").to_string())
    box = []
    for lab, a in (("ちょうど半分", v[0]), ("いまの値段の本当の枚数", v[1]), ("BTC 10万ドルの本当の枚数", v[2])):
        x = .5 * a + L["c"][0] / 3
        low = np.array([[np.cumsum(y[s:s + 12]).min() for s in range(84)] for y in x])
        q = np.cumsum((.5 * red(a, L["a"][2] * a.mean(1, keepdims=True)) + red(L["c"][0], L["c"][2] * L["c"][0].mean(1, keepdims=True)) / 3)[p[:, None], tt[:, :12]], 1).min(1)
        box.append(dict(枚数=lab, 本番の時刻で一番減った時=low[0].min(), 百四十四通りで一番減った時=low.min(), 下から1パーセント=np.quantile(low, .01), 割り引いた時の悪い1パーセント=np.quantile(q, .01), 十三万七千五百円を超えた組=100 * (low.min(1) <= -137_500).mean()))
    box = pd.DataFrame(box)
    box.round(0).to_csv(os.path.join(OUT, "deposit.csv"), index=False)
    print(box.round(0).T.to_string())


if __name__ == "__main__":
    globals()[CMD]()
