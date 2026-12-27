#!/usr/bin/env python3
"""SBI 証券の S株の決まり（買い注文は、ストップ高の値段でお金が押さえられる）に、いまの本命の形を合わせる（第245部、2026-12-26）。計画書 research/s_kabu_rules.md。

使い方（引数は sj_lab.py と同じ11個。run はそのうしろに ru_lab.py prep の npz）
  python3 -I -W ignore project/tools/su_lab.py need <11個>          要る余力を測る（もうけは見ない）
  python3 -I -W ignore project/tools/su_lab.py run  <11個> <npz>    余力の作り方ごとに、形の強さと守りを数える
  python3 -I -W ignore project/tools/su_lab.py low  <11個>          口座のお金が減った時に、夜の株の注文がどれだけ小さくなるか（夕方版だけ）
  python3 -I -W ignore project/tools/su_lab.py page <11個> <npz>    直した割り方の、手取り・年ごとの円・始めてからの数か月（案内の文書とページに載せる数字）
  python3 -I -W ignore project/tools/su_lab.py touch <11個> <npz>   直した割り方の形 N5 夕方版で、為替の片方を外した時と、4分の1の大きさ（端数の株数と1,000通貨の切り捨てまで）で始める時
  python3 -I -W ignore project/tools/su_lab.py pay  <11個>          高配当株を、権利付き最終日の次の営業日の引けで買った時（売ったお金を待つ）の、もとの決まりとの差
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "s_kabu_rules")
FORM = {"形 N5": (5, 5), "形 N30": (10, 5), "形 N": (10, 10), "形 D5": (5, 0), "形 D4": (4, 0), "形 D": (10, 0)}      # 夜の銘柄、昼の銘柄
BOX, STEP = 168_750., 5_000
WIDE = lambda n: 1.5 if n <= 5 else 1.75                                 # noqa: E731
DAY = 1.25
os.makedirs(OUT, exist_ok=True)


def tools():
    sys.argv = ["x", "none", *ARG[:11]]
    import rj_lab as J                                                   # noqa: E402
    return J


def top(W, P):
    """その日のストップ高の値段（基準は前の日の終値）"""
    return P + W.LIM_W[np.searchsorted(W.LIM_T, P, side="right")]


def night(J, A, n):
    """買う日ごとの、夜の株の注文：（買う日, 売る日, 銘柄, 株数, 1株で押さえられるお金）"""
    o = []
    for d, e, p in A:
        P = J.W.YEN[d - 1, p]
        o.append((d, e, p, np.minimum(np.floor(WIDE(n) * BOX / n / P), 99), top(J.W, P)))
    return o


def noon(J, m, H1):
    """日ごとの、昼の株の注文で押さえられるお金と、12時30分に本当に使うお金（12時30分の値段がない年は、寄りの値段）"""
    T, W, a = J.D.T, J.W, np.load(ARG[0])
    O, hold, use = a["O"], np.full(len(J.M.DAY), np.nan), np.zeros(len(J.M.DAY))
    for x, y in zip(T["st"], T["en"]):
        k = x + np.flatnonzero(T["g"][x:y] == 0)
        if len(k) < 5 * m:
            continue
        s, v = T["s"][x], J.L.P.pos(T["lin"][k]) + J.L.P.pos(T["tree"][k])
        o = k[np.argsort(-v, kind="stable")[:m]]
        q, j = np.minimum(np.floor(DAY * BOX / m / T["yen"][o]), 99), T["j"][o]
        r = H1[s, j] / O[s, j]
        r = np.where(np.abs(r - 1) <= .3, r, 1.)
        hold[s], use[s] = (q * top(W, T["yen"][o])).sum(), (q * T["px"][o] * r).sum()
    return hold, use


def editions(J, H1, r0, K_):
    """版ごとに、夜の一覧と昼の注文を作る"""
    LN, score, X0 = next(iter(J.L.KEY)), J.L.ranks("main"), J.C.daytable()
    for ed, r in (("夕方版", None), ("週末版", r0)):
        if r is not None:
            J.C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
        A = {n: J.K.lists(LN, score, n, r, rest=K_ if r is not None and n == 10 else None) for n in (4, 5, 10)}
        yield ed, A, {m: noon(J, m, H1) for m in (5, 10)}


def need():
    J = tools()
    H, H1, dr, LN, r0, K_ = J.base()
    rows, keep = [], {}
    for ed, A, dd in editions(J, H1, r0, K_):
        N_ = {n: night(J, a, n) for n, a in A.items()}
        for nm, (n, m) in FORM.items():
            h, bn, bd = [], WIDE(n) * BOX, DAY * BOX if m else 0.
            for d, e, p, q, lim in N_[n]:
                h.append((d, np.floor(q * lim).sum(), (q * lim).sum() / max((q * J.W.YEN[d - 1, p]).sum(), 1), bd - dd[m][1][d] if m else 0., dd[m][0][d] if m else 0.))
            h = np.array(h)
            lack = h[:, 1] - bn - h[:, 3]                                 # この日に足りないお金
            keep[nm, ed] = pd.DataFrame(dict(日=J.M.DAY[h[:, 0].astype(int)], 押さえられるお金=h[:, 1], 足りないお金=lack, 昼の注文=h[:, 4]))
            rows.append(dict(形=nm, 版=ed, 日数=len(h), 値段の何倍か=h[:, 2].mean(), 真ん中=np.median(lack), 九五=np.quantile(lack, .95), 九九=np.quantile(lack, .99), いちばん多い日=lack.max()))
    T = pd.DataFrame(rows)
    T["要る余力"] = [np.ceil(v / STEP) * STEP for v in T.九九]
    X = T.groupby("形")["要る余力"].max()
    T["形の余力"] = T.形.map(X)
    T["足りない日"] = [100 * (keep[r.形, r.版].足りないお金 > r.形の余力).mean() for r in T.itertuples()]
    T["朝7時に昼の注文が足りる日"] = [100 * (np.nan_to_num(keep[r.形, r.版].昼の注文) <= DAY * BOX + r.形の余力).mean() if FORM[r.形][1] else np.nan for r in T.itertuples()]
    T.round(3).to_csv(os.path.join(OUT, "need.csv"), index=False)
    json.dump({k: float(v) for k, v in X.items()}, open(os.path.join(OUT, "spare.json"), "w"), ensure_ascii=False, indent=1)
    print(T.round(2).to_string(index=False))


def shrink(q, lim, cash):
    """余力に収まるまで、下の順位から株数を減らす"""
    q = q.copy()
    for j in range(len(q) - 1, -1, -1):
        over = np.floor(q * lim).sum() - cash
        if over <= 0:
            break
        q[j] = max(0, q[j] - np.ceil(over / lim[j]))
    return q


def leg(J, N_, n, spare, bd, use):
    """余力が spare の時の、夜の株の月の円・1ティックの円・減らした日の割合・残った量"""
    M, W, R, Q = J.M, J.W, J.R, J.Q
    y, t, cutday, left = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), 0, []
    for d, e, p, q, lim in N_:
        k = shrink(q, lim, WIDE(n) * BOX + (bd - use[d] if bd else 0.) + spare) if len(q) else q
        cutday += int((k < q).any())
        left.append((k * lim).sum() / max((q * lim).sum(), 1))
        g, v = W.N[e, p], R.LAST[d, p] * k
        y[e], t[e] = (np.nan_to_num(g) * v).sum(), (np.where(np.isfinite(g), W.TICK[d, p], 0) * v).sum()
    return Q.month(y), Q.month(t), 100 * cutday / len(N_), float(np.mean(left))


def split(nm, X, way):
    """小さい柱（高配当株・金・暗号資産）の口と、国内FX の大きさ、余力。箱の合計は元と同じ"""
    n, m = FORM[nm]
    b = (4 - WIDE(n) - (DAY if m else 0)) / 3 * BOX
    if way == "元の割り方（余力は口座の外）":
        return dict(y=b, g=b, t=b), (1, 1), X
    if way == "何もしない":
        return dict(y=b, g=b, t=b), (1, 1), 0.
    if way == "本線：暗号資産をやめる":
        if 0 <= b - X < 15_000:                                          # 形 N5：差が1万円だけなので、箱をまるごと余力にする
            return dict(y=b, g=b, t=0.), (1, 1), b
        return dict(y=b + (b - X) / 2, g=b + (b - X) / 2, t=0.), (1, 1), X
    if way == "3つを同じだけ減らす":
        return dict(y=b - X / 3, g=b - X / 3, t=b - X / 3), (1, 1), X
    k = (X - 50_000) / 3                                                 # 国内FX を小さくして5万円を回す
    return dict(y=b - k, g=b - k, t=b - k), (1, .5), X


WAYS = ["元の割り方（余力は口座の外）", "何もしない", "本線：暗号資産をやめる", "3つを同じだけ減らす", "国内FX を小さく"]
SHOW = ["厳しい", "窓", "二〇一九年から", "約定が不利", "事故", "割り引き：1年", "割り引き：悪い5%", "これから：1年", "これから：悪い5%", "追い風なし：1年", "追い風なし：マイナス", "夜が止まる：1年", "夜が止まる：マイナス", "2つが止まる：1年"]


def run():
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = tools()
    import op_lab as G                                                   # noqa: E402
    with contextlib.redirect_stdout(io.StringIO()):
        J.D.load(range(2019, 2027))
    H, H1, dr, LN, r0, K_ = J.base()
    spare = json.load(open(os.path.join(OUT, "spare.json")))
    row, LATE, NOW = (lambda x: np.tile(x, (144, 1))), slice(120, 215), slice(192, 215)      # noqa: E731
    skill = lambda x, u, cut: min(cut * (x - u)[LATE].mean(), (x - u)[NOW].mean())      # noqa: E731
    line = pd.read_csv(os.path.join(OUT, "..", "stop_cliff", "official.csv")).set_index("形")["全体"]
    draw, rows, V = [], [], []
    for seed in (131, 238, 7):                                           # 第239部と同じくじ
        g = np.random.default_rng(seed)
        draw.append((g.integers(0, 144, 40000), (g.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)))

    def stops(w, T, x):
        """やめる線 x で、間違ってやめる3年の割合と、効かなくなった時に2年で気づける割合"""
        a, b = (sum(q * red(T[k][0], f(T[k])) for k, q in w.items()) for f in (lambda z: z[2] * z[0].mean(1, keepdims=True), lambda z: z[3]))
        return 100 * max((G.fall(a[p[:, None], t]).max(1) >= x - 1e-9).mean() for p, t in draw), 100 * min((G.fall(b[p[:, None], t])[:, :24].max(1) >= x).mean() for p, t in draw)

    for ed, A, dd in editions(J, H1, r0, K_):
        noons = {}
        for m in (5, 10):
            x, c = J.noon(m, H1)
            noons[m] = (x, x - c, c, DAY)
        N_ = {n: night(J, a, n) for n, a in A.items()}
        h, k2 = ("v", "d") if ed == "夕方版" else ("w", "h")
        for nm, (n, m) in [*FORM.items(), ("形 V6", (5, 5))]:
            X = spare.get(nm, spare["形 N5"])
            wide, bd, use = WIDE(n), DAY * BOX if m else 0., dd[m][1] if m else None
            x, u = J.pair(n, A[n])
            for way in WAYS:
                if nm == "形 V6":
                    y = {"元の割り方（余力は口座の外）": U.Y6 * BOX, "何もしない": U.Y6 * BOX, "本線：暗号資産をやめる": 0., "3つを同じだけ減らす": None, "国内FX を小さく": U.Y6 * BOX - (X - 50_000)}[way]
                    if y is None:
                        continue
                    s, fx, sp = dict(y=y, g=0., t=0.), (1, .5) if way == "国内FX を小さく" else (1, 1), {"何もしない": 0., "本線：暗号資産をやめる": U.Y6 * BOX}.get(way, X)
                else:
                    s, fx, sp = split(nm, X, way)
                a, t, cut, left = leg(J, N_[n], n, sp, bd, use)
                T, B, M2 = dict(L), dict(BAD), dict(MU)
                T[h] = (row(a[LATE] / wide), a[215] / wide, .748, -t[LATE].mean() / wide)
                B[h] = (row((a - t)[LATE] / wide), (a - t)[215] / wide, .597)
                M2[h] = skill(x, u, .748) / wide * left
                D2 = dict(day)
                if m:
                    z = noons[m]
                    D2[k2] = z
                    T[k2], B[k2] = (row(z[0][LATE]), z[0][215], .75, -z[2][LATE].mean()), (row(z[1][LATE]), z[1][215], .75)
                w = {**({"a": .5} if nm == "形 V6" else {}), "b": fx[0], "e": fx[1], h: wide, **({k2: 1} if m else {}), **{k: q / BOX for k, q in s.items() if q > 0}}
                r = U.table({nm: w}, T, B, M2, D2, v, R, red, stab, {h: n, k2: m or 5}).iloc[0]
                name = f"{nm}{'・D4' if nm == '形 D5' else ''} {ed}".replace("形 D4 ", "形 D5・D4 ") + ("（押し目買いなし）" if nm == "形 V6" else "")
                stop = float(line[name]) * 1e4 if name in line.index else (65_000. if ed == "夕方版" else np.nan)      # 形 N30 は第242部
                miss, see = stops(w, T, stop) if np.isfinite(stop) else (np.nan, np.nan)
                way_ = "本線：高配当株をやめる" if nm == "形 V6" and way.startswith("本線") else way
                rows.append(dict(形=nm, 版=ed, 余力の作り方=way_, 余力=sp, 注文を減らす日=cut, 残る量=100 * left, 高配当株=s["y"], 金=s["g"], 暗号資産=s["t"], **{k: r[k] for k in SHOW}, やめる線=stop, 間違ってやめる=miss, 二年で気づける=see))
        print(ed, "済み", flush=True)
    F = pd.DataFrame(rows)
    F.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    for (nm, ed), g in F.groupby(["形", "版"], sort=False):
        o, b = g[g.余力の作り方 == WAYS[0]].iloc[0], g[g.余力の作り方.str.startswith("本線")].iloc[0]
        ok = [b.厳しい >= 2.43 and b.約定が不利 >= 1.887 and b["夜が止まる：1年"] > 0 and b["夜が止まる：マイナス"] <= 20 and b["追い風なし：マイナス"] <= 10 and b.事故 >= 1.887,
              b["追い風なし：1年"] >= 1e5, b["2つが止まる：1年"] > 0, b["割り引き：1年"] >= .9 * o["割り引き：1年"], b.間違ってやめる <= 8 and b.二年で気づける >= 95 if np.isfinite(b.やめる線) else None]
        V.append(dict(形=nm, 版=ed, 線1=ok[0], 線2=ok[1], 線3=ok[2], 線4=ok[3], 線5=ok[4], 通った数=sum(bool(q) for q in ok), 元の追い風なし=o["追い風なし：1年"] / 1e4, 本線の追い風なし=b["追い風なし：1年"] / 1e4))
    pd.DataFrame(V).round(2).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    yen = [k for k in F.columns if "：1年" in k or "悪い5%" in k or k in ("余力", "高配当株", "金", "暗号資産", "やめる線")]
    P = F.copy()
    P[yen] = P[yen] / 1e4
    for (nm, ed), g in P.groupby(["形", "版"], sort=False):
        print("\n==", nm, ed, "\n" + g.drop(columns=["形", "版"]).set_index("余力の作り方").T.round(2).to_string())
    print(pd.DataFrame(V).round(2).to_string(index=False))


def low():
    """本線の割り方で始めて、口座のお金が減った時の、夜の株の注文（夕方版）"""
    J = tools()
    H, H1, dr, LN, r0, K_ = J.base()
    spare, rows = json.load(open(os.path.join(OUT, "spare.json"))), []
    ed, A, dd = next(iter(editions(J, H1, r0, K_)))
    for nm, (n, m) in FORM.items():
        N_ = night(J, A[n], n)
        sp = split(nm, spare[nm], WAYS[2])[2]
        for down in (0, 30_000, 60_000, 90_000, 120_000):
            y, _, cut, left = leg(J, N_, n, sp - down, DAY * BOX if m else 0., dd[m][1] if m else None)
            rows.append(dict(形=nm, 始めの余力=sp, 口座の減り=down, 注文を減らす日=cut, 残る量=100 * left, 夜の株の1年=y[120:215].mean() * 12))
    T = pd.DataFrame(rows)
    T.round(2).to_csv(os.path.join(OUT, "low.csv"), index=False)
    print(T.round(1).to_string(index=False))


def pay():
    """高配当株：3銘柄を売った引けでは、同じお金で次の3銘柄を買えない。買いを1営業日遅らせた時の月の円（1口、往復2ティック）"""
    J = tools()
    J.M.ready()
    A, W, Q, one, rows = J.D.A, J.W, J.Q, BOX / 9, []
    F, D = A.J, len(W.DAY)
    for late in (0, 1):
        r, tr = np.zeros(D), []
        for m in range(48, 219):
            if m - 3 not in F.EV or m - 12 not in F.MEM:
                continue
            P, b = F.cand(m, 3, one, (0, 2000))
            if len(P) < 3:
                continue
            j, e = P[np.argsort(-F.score(m, 3, P, {}, "y"), kind="stable")[:3]], min(F.EV[m], D - 1)
            b0 = b + late
            if e <= b0:
                continue
            d = np.arange(b0 + 1, e + 1)
            x = np.nan_to_num(np.diff(np.vstack([np.ones(3), F.TR[d][:, j] / F.TR[b0, j]]), axis=0))
            y = np.floor(one / F.T.Y[b, j]).clip(1, 99) * F.T.Y[b, j]
            r[d] += x @ y
            r[b0 + 1] -= 2 * (np.nan_to_num(W.TICK[b, j]) * y).sum()
            tr.append((m, (x @ y).sum()))
        v = np.ravel(Q.month(r))
        if not late:
            print("もとの柱と同じか：いちばん大きい違い", round(float(np.abs(v - np.ravel(Q.month(A.leg(3, 0, one=one, times=2.0)[0]))).max()), 6), "円")
        rows.append(dict(買う日="権利付き最終日" if not late else "次の営業日", **{f"{a}〜{b_}年の1年": v[(a - 2009) * 12:(b_ - 2009) * 12 + (12 if b_ < 2026 else 11)].mean() * 12 for a, b_ in ((2014, 2018), (2019, 2023), (2024, 2026), (2019, 2026))},
                         安定度=v[120:215].mean() / v[120:215].std(ddof=1) * 12 ** .5))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "pay.csv"), index=False)
    print(T.round(2).to_string(index=False))


def page():
    """直した割り方（第245部）の数字を、案内の文書とページに載せる形で数える。くじは第195・238部と同じ"""
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    sys.argv = ["x", "evening", *ARG]
    import qo_lab as TAX                                                 # noqa: E402
    T4, H1 = sys.modules["sj_lab"].T4, sys.modules["sj_lab"].E.G.bars(ARG[4])[0]
    J = tools()                                                          # 昼の10銘柄（形 N）は、いつもの読み込みでは数えていない
    with contextlib.redirect_stdout(io.StringIO()):
        J.D.load(range(2019, 2027))                                      # legs() が週末版の表に替えたままなので、夕方版に戻す
    q = J.noon(10, H1)
    row = lambda x: np.tile(x, (144, 1))                                 # noqa: E731
    L["D"], BAD["D"] = (row(q[0][120:215]), q[0][215], .75, -q[1][120:215].mean()), (row((q[0] - q[1])[120:215]), (q[0] - q[1])[215], .75)
    day["D"] = (q[0], q[0] - q[1], q[1], DAY)
    fx, V = dict(b=1, e=1), dict(a=.5)
    s = lambda **k: {a: b * 1e4 / BOX for a, b in k.items()}             # noqa: E731
    x = {k: json.load(open(os.path.join(OUT, "spare.json")))[k] / 1e4 for k in ("形 N5", "形 N")}
    ys = (83.75 - 25.3125 - 21.09375 - x["形 N5"]) / 2                   # 形 V7S：高配当株と金から3万円ずつ余力へ
    FM = {"形 N5 夕方版": dict(**fx, v=1.5, d=1, **s(y=7.03125, g=7.03125)), "形 N 夕方版": dict(**fx, m=1.75, D=1, **s(y=5.1875, g=5.1875)), "形 N30 夕方版": dict(**fx, m=1.75, d=1, **s(y=4.9375, g=4.9375)),
          "形 V6 夕方版": dict(**V, **fx, v=1.5, d=1), "形 V7S 夕方版": dict(**V, v=1.5, d=1, **s(y=ys, g=ys)), "形 N5 週末版": dict(**fx, w=1.5, h=1, **s(y=7.03125, g=7.03125)), "形 V6 週末版": dict(**V, **fx, w=1.5, h=1),
          "形 D 夕方版（余力は外から）": dict(**fx, m=1.75, y=.75, g=.75, t=.75), "いまのまま（オススメの形だけ）": dict(a=1)}
    T = U.table(FM, L, BAD, MU, day, v, R, red, stab, {"m": 10, "D": 10})
    T.round(3).to_csv(os.path.join(OUT, "page_forms.csv"))
    c = [k for k in SHOW if k in T.columns]
    P = T[c].copy()
    P[[k for k in c if "：1年" in k or "悪い5%" in k]] /= 1e4
    print(P.round(2).T.to_string())
    kind, rng = dict(fx="beBE", st="vwmdDhsn", hold="yg", comp="act"), np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi, rows, mean = (st[:, :, None] + np.arange(3)).reshape(40000, 12), [], lambda k: L[k][0].mean(1, keepdims=True)
    for case in ("割り引いた1年", "これからの1年"):
        X = {k: red(L[k][0], L[k][2] * mean(k) if case[0] == "割" else np.minimum(L[k][2] * mean(k), L[k][0][:, -23:].mean(1, keepdims=True))) for k in L}
        for nm, w in FM.items():
            G_ = {g: sum((a * X[k][ri[:, None], mi].sum(1) for k, a in w.items() if k in ks), np.zeros(40000)) for g, ks in kind.items()}
            t = TAX.take(G_, .20)
            rows.append(dict(数え方=case, 形=nm, 税の前=np.median(sum(G_.values())), 手取り=np.median(t), 手取りの悪い5=np.quantile(t, .05), 申告が要る年=100 * ((np.maximum(G_["fx"], 0) + np.maximum(G_["comp"], 0)) > 200_000).mean()))
    Z = pd.DataFrame(rows)
    Z.round(1).to_csv(os.path.join(OUT, "page_tax.csv"), index=False)
    print(Z.assign(**{k: Z[k] / 1e4 for k in ("税の前", "手取り", "手取りの悪い5")}).round(1).to_string(index=False))
    ym = pd.period_range("2019-01", "2026-11", freq="M")
    S = {nm: sum(a * L[k][0] for k, a in FM[nm].items()) for nm in ("形 N5 夕方版", "形 N 夕方版", "形 V6 夕方版")}
    M_ = pd.concat([pd.DataFrame(dict(形=nm, 月=ym.astype(str), 円=np.median(z, 0), 累計=np.median(np.cumsum(z, 1), 0))) for nm, z in S.items()])
    Y = pd.DataFrame({nm: [np.median(z[:, ym.year == y].sum(1)) for y in range(2019, 2027)] for nm, z in S.items()}, index=pd.Index(range(2019, 2027), name="年"))
    M_.round(0).to_csv(os.path.join(OUT, "page_months.csv"), index=False)
    Y.round(0).to_csv(os.path.join(OUT, "page_years.csv"))
    print((Y / 1e4).round(1).T.to_string())
    rng = np.random.default_rng(238)
    p, tt = rng.integers(0, 144, 40000), (rng.integers(0, 93, (40000, 12))[:, :, None] + np.arange(3)).reshape(40000, 36)
    look = []
    for nm in ("形 N5 夕方版", "形 V6 夕方版"):
        for g in ("見込みどおり", "全部止まった"):
            c = np.cumsum(sum(a * red(L[k][0], L[k][2] * mean(k) if g[0] == "見" else L[k][3])[p[:, None], tt] for k, a in FM[nm].items()), 1)
            look += [dict(形=nm, 世界=g, 月=n, 真ん中=np.median(c[:, n - 1]), 悪い5パーセント=np.quantile(c[:, n - 1], .05), マイナスの割合=100 * (c[:, n - 1] < 0).mean()) for n in (1, 3, 6, 12)]
    K = pd.DataFrame(look)
    K.round(1).to_csv(os.path.join(OUT, "page_first.csv"), index=False)
    print(K.round(1).to_string(index=False))


def touch():
    """後から足した整理：直した割り方の形 N5 夕方版で、為替の片方を外した時と、4分の1の大きさで回した時"""
    sys.argv = ["x", "none", *ARG]
    import ru_lab as U                                                   # noqa: E402
    U.OUT = OUT
    L, BAD, MU, day, v, R, red, stab = U.legs()
    J = tools()
    with contextlib.redirect_stdout(io.StringIO()):
        J.D.load(range(2019, 2027))                                      # legs() が週末版の表に替えたままなので、夕方版に戻す
    H1 = J.E.G.bars(ARG[4])[0]
    row, LATE, NOW = (lambda x: np.tile(x, (144, 1))), slice(120, 215), slice(192, 215)      # noqa: E731
    small = dict(v=1.5, d=1, y=70_312.5 / BOX, g=70_312.5 / BOX)
    FM = {"そのまま": dict(b=1, e=1, **small), "ドル円なし": dict(e=1, **small), "ユーロドルなし": dict(b=1, **small)}
    T = U.table(FM, L, BAD, MU, day, v, R, red, stab)
    one, f, yields0 = R.PUT, .25, J.S.yields                             # 4分の1：株数の端数は切り捨て、ドル円7,000・ユーロドル2,000通貨
    A = J.K.lists(next(iter(J.L.KEY)), J.L.ranks("main"), 5, None)
    R.PUT = f * one
    J.S.yields = lambda b, t: yields0(b * f, t) / f
    a, t = (x / 1.5 / f for x in J.L.yen(A, 5, 1.5 * R.PUT))
    x, u = (z / 1.5 / f for z in J.pair(5, A))
    q = [z / f for z in J.noon(5, H1)]
    r = small["y"]
    R.PUT = one                                                          # yields() は中で R.PUT をかけるので、大きさを二重に小さくしない
    y0, y2, y4 = (np.ravel(J.S.yields(r, k)) / r for k in (0., 2., 4.))
    J.S.yields = yields0
    L2, B2, M2, D2 = dict(L), dict(BAD), dict(MU), dict(day)
    L2["v"], B2["v"] = (row(a[LATE]), a[215], .748, -t[LATE].mean()), (row((a - t)[LATE]), (a - t)[215], .597)
    M2["v"] = min(.748 * (x - u)[LATE].mean(), (x - u)[NOW].mean())
    D2["d"] = (q[0], q[0] - q[1], q[1], DAY)
    L2["d"], B2["d"] = (row(q[0][LATE]), q[0][215], .75, -q[1][LATE].mean()), (row((q[0] - q[1])[LATE]), (q[0] - q[1])[215], .75)
    L2["y"], B2["y"] = (row(y2[LATE]), y2[215], .75, -(y0 - y2)[LATE].mean()), (row(y4[LATE]), y4[215], .75)
    K = U.table({"4分の1": dict(b=7_000 / 7_500, e=2_000 / 2_500, **small)}, L2, B2, M2, D2, v, R, red, stab)
    yen = [k for k in K.columns if "：1年" in k or "悪い5%" in k] + ["月末の落ち込み"]
    K[yen] = K[yen] * f                                                  # 本当の大きさ（24.4万円で回した円）に戻す
    T = pd.concat([T, K])
    c = ["月末の落ち込み"] + [k for k in SHOW if k in T.columns]
    T[c].round(3).to_csv(os.path.join(OUT, "page_touch.csv"))
    P = T[c].copy()
    P[[k for k in c if k in yen]] /= 1e4
    print(P.round(3).T.to_string())
    print("4分の1の柱（1口あたり、円/月）：夜", round(a[LATE].mean()), "もと", round(L["v"][0].mean()), "　昼", round(q[0][LATE].mean()), "もと", round(L["d"][0].mean()), "　高配当", round(y2[LATE].mean()), "もと", round(L["y"][0].mean()))


if __name__ == "__main__":
    dict(need=need, run=run, low=low, pay=pay, page=page, touch=touch)[CMD]()
