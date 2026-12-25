#!/usr/bin/env python3
"""夕方版（形 N・N5・D・D5）の守りの試験と数え直し（第220部、2026-12-25）。計画書 research/evening_guard.md。

使い方（引数は rd_lab.py と同じ8つ。guard は、9つ目に LightGBM で学んだ点数の置き場、10個目に form_e_list.py が書いた一覧）
  python3 -I -W ignore project/tools/se_lab.py guard <8つ> <lgb の置き場> <一覧 csv> <数え直しの表の置き場>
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
OUT = os.path.join(HERE, "..", "research", "evening_guard")
sys.argv = ["x", "none", *ARG[:8]]
import sd_lab as V                                                       # noqa: E402
import op_lab as G                                                       # noqa: E402
T4, N, Z, M, W, R, E, S, Q, I, L = V.T4, V.N, V.Z, V.M, V.W, V.R, V.E, V.S, V.Q, V.I, V.L
stab, LATE, DAY = V.stab, V.LATE, T4.DAY


def once(f):
    """同じ日の範囲を何度も作り直さないための覚え書き（答えは同じ）"""
    kept = {}

    def g(i, rank, tick):
        k = (i, tuple(rank), tuple(tick))
        if k not in kept:
            kept[k] = f(i, rank, tick)
        return kept[k]
    return g


M.pool, V.pool0 = once(M.pool), once(V.pool0)
JA = dict(n="夜の株", d="昼の株", y="高配当株", b="ドル円", e="ユーロドル", g="金", t="暗号資産のトレンド")


def lgb():
    """LightGBM で学んだ夜の点数 L（2019年から）"""
    keep, out = L.ARG[3], np.full(M.N.shape, np.nan, np.float32)
    z, yr = np.load(os.path.join(ARG[8], "tab_main.npz")), np.load(os.path.join(ARG[8], "days.npz"))["year"]
    for Y in range(2019, 2027):
        q, e = np.load(os.path.join(ARG[8], f"score_{Y}.npz")), np.flatnonzero(yr[z["i"]] == Y)
        i, j = z["i"][e], z["j"][e]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            out[i[a], j[a:b]] = (L.P.pos(q["main_lin"][a:b]) + L.P.pos(q["main_tree"][a:b])) / 2
    L.ARG[3] = keep
    return out


def raw(n):
    """数え直しの点数（recount_learn.py、第165部）だけから作った夕方版の、（買った日、銘柄）と、月の円・1ティックの円"""
    z = np.load(os.path.join(ARG[10], "re_tab.npz"))
    i, s, j, yen, held, g, tk, date, code = (z[k] for k in ("i", "s", "j", "yen", "held", "g", "tick", "date", "code"))
    mo = pd.to_datetime(date).to_numpy().astype("datetime64[M]").astype(int) - (2009 - 1970) * 12
    sc = np.full((len(date), len(code)), np.nan, np.float32)
    cut_all = {}
    for Y in range(2019, 2027):
        q = np.load(os.path.join(ARG[10], f"re_{Y}.npz"))
        e, l, t = q["e"], q["lin"], q["tree"]
        c = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
        for a, b in zip(c[:-1], c[1:]):
            sc[i[e[a]], j[e[a:b]]] = (L.P.pos(l[a:b]) + L.P.pos(t[a:b])) / 2
            cut_all[int(i[e[a]])] = e[a:b]
    days = sorted(cut_all)
    sl = pd.DataFrame(sc[days]).rolling(V.DAYS[n], min_periods=1).mean().to_numpy()
    r, c, picks = np.zeros(216), np.zeros(216), set()
    for k in range(1, len(days)):
        e = cut_all[days[k]]
        v = sl[k - 1, j[e]]
        if np.isfinite(v).sum() < n:
            continue
        o = e[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:n]]
        w = np.minimum(np.floor(V.WIDE[n] * R.PUT / n / yen[o]), 99) * held[o]
        r[mo[s[o[0]]]] += (w * g[o]).sum()
        c[mo[s[o[0]]]] += (w * tk[o]).sum()
        picks |= {(date[days[k]], code[x]) for x in j[o]}
    return picks, r, c


def guard():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    tile, home = (lambda v: np.tile(v, (S.HOLD, 1))), E.D.DIR             # noqa: E731
    codes = np.array([str(c) for c in np.load(ARG[0])["code"]])
    score, other = L.ranks("main"), lgb()
    noon = {n: T4.legs(n, V.WIDE[n], H1)["d"] for n in (5, 10)}
    E.D.DIR = os.path.join(ARG[3], "day_lgb")
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    noon2 = {n: T4.legs(n, V.WIDE[n], H1)["d"] for n in (5, 10)}
    E.D.DIR = home
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    A, B, C2, D2 = {}, {}, {}, {}
    for n in (5, 10):
        A[n], B[n], _ = V.lists(LN, score, n)
        C2[n], D2[n], _ = V.lists(LN, other, n)

    def total(nm, X, d=None, crash=False, low=False):
        n, day = V.FORM[nm]
        b = (4 - V.WIDE[n] - (DAY if day else 0)) / 3
        a, t = L.yen(X, n, V.WIDE[n] * R.PUT)
        d = noon[n] if d is None else d[n]
        x, y = tile(a - t if low else a).copy(), tile(d[1] if low else d[0]).copy()
        if crash:
            rg = np.random.default_rng(212)
            for v, times, one in ((x, 2, V.WIDE[n] * R.PUT / n), *(((y, 1, DAY * R.PUT / n),) if day else ())):
                for h in range(S.HOLD):
                    for Y in range(10, 18):
                        for q in rg.integers(0, 11 if Y == 17 else 12, times):
                            v[h, 12 * Y + q] -= .5 * one
        p = [(x, .597 if low else .748), (tile(np.ravel(S.yields(b, 4. if low else 2.))), .75)]
        if day:
            p.append((y, .75))
        return I.total(H, {"s": 0, **Z.same(b)}, p, dr)
    rows, V_, stops = [], [], []
    E_ = pd.read_csv(ARG[9], dtype={"銘柄": str})
    RAW = {n: raw(n) for n in (5, 10)}
    for nm, (n, day) in V.FORM.items():
        k = "厳しい"
        o, e = total(nm, A[n]), total(nm, B[n])
        r = dict(形=nm + " 夕方版", 元の厳しい=o[k], **e)
        # 1. ほかの道具
        q = [(total(nm, C2[n])[k], total(nm, D2[n])[k])]
        if day:
            q.append((total(nm, C2[n], noon2)[k], total(nm, D2[n], noon2)[k]))
        r["ほかの道具（元の形 → 夕方版）"] = "、".join(f"{x:.2f} → {y:.2f}" for x, y in q)
        floor = 3.25 if day else 3.02
        V_.append((nm, f"1. LightGBM で学んでも{floor}以上、同じ学び方の元の形から0.15を超えて下がらない", all(y >= floor and y >= x - .15 for x, y in q), r["ほかの道具（元の形 → 夕方版）"]))
        # 2. 数え直し
        picks, x, c = RAW[n]
        mine = {(str(M.DAY[d])[:10], codes[j]) for d, _, p in B[n] for j in p}
        a, t = L.yen(B[n], n, V.WIDE[n] * R.PUT)
        first = min(d for d, _ in picks)
        mine = {v for v in mine if v[0] >= first}
        same = 100 * len(mine & picks) / max(len(mine), 1)
        r.update(数え直しの同じ銘柄=same, 夜の安定度=stab(a[LATE]), 数え直しの夜の安定度=stab(x[LATE]), 数え直しの一ティック不利=stab((x - c)[LATE]), 夜の一ティック不利=stab((a - t)[LATE]), 夜の一年=12 * a[LATE].mean(), 数え直しの一年=12 * x[LATE].mean())
        dif = max(abs(r["夜の安定度"] - r["数え直しの夜の安定度"]), abs(r["夜の一ティック不利"] - r["数え直しの一ティック不利"]))
        V_.append((nm, "2. 生の値段からの数え直しで、同じ銘柄97%以上・安定度の差0.1以下", same >= 97 and dif <= .1, f"{same:.1f}%、安定度{r['夜の安定度']:.2f}と{r['数え直しの夜の安定度']:.2f}、1ティック不利で{r['夜の一ティック不利']:.2f}と{r['数え直しの一ティック不利']:.2f}"))
        # 3. 事故
        r.update(元の事故=total(nm, A[n], crash=True)[k], 事故=total(nm, B[n], crash=True)[k], 約定が不利=total(nm, B[n], low=True)[k])
        V_.append((nm, "3. 大きな事故で、元の形の同じ試験から0.05を超えて下がらない", r["事故"] >= r["元の事故"] - .05, f"{r['元の事故']:.2f} → {r['事故']:.2f}"))
        # 4. 柱が止まった1年
        b = (4 - V.WIDE[n] - (DAY if day else 0)) / 3
        U = {"n": (a, a - t, .748, .597, t, None)}
        if day:
            U["d"] = noon[n]
        ks = [*U, "y", "b", "e", "g", "t"]
        w = {q: T4.world(H, U, b, q) for q in (*ks, "nd" if day else "ny", "be")}
        one = {q: w[q] for q in ks}
        low = min(one, key=lambda q: one[q][0])
        both = w["nd" if day else "ny"]
        r.update({f"{JA[q]}が止まった1年": f"{v[0] / 1e4:.1f}万円・{v[1]:.1f}%" for q, v in one.items()}, **{("夜と昼" if day else "夜と高配当株") + "が止まった1年": f"{both[0] / 1e4:.1f}万円・{both[1]:.1f}%", "為替の2つが止まった1年": f"{w['be'][0] / 1e4:.1f}万円・{w['be'][1]:.1f}%"})
        V_.append((nm, "4. どれか1つが止まっても真ん中プラス・マイナスの年20%以下、日本株の2つが止まっても真ん中プラス", all(v[0] > 0 and v[1] <= 20 for v in one.values()) and both[0] > 0, f"いちばん低いのは{JA[low]}が止まった年で{one[low][0] / 1e4:.1f}万円・{one[low][1]:.1f}%、2つとも止まると{both[0] / 1e4:.1f}万円・{both[1]:.1f}%"))
        # 5. 平均の日数
        keep, z = dict(V.DAYS), []
        for d in (1, 2, 3, 4, 5):
            V.DAYS[n] = d
            z.append(total(nm, V.lists(LN, score, n)[1])[k])
        V.DAYS.update(keep)
        r["平均1〜5日"] = "・".join(f"{v:.2f}" for v in z)
        V_.append((nm, "5. 平均を1〜5日のどれにしても、元の形から0.15を超えて下がらない", min(z) >= o[k] - .15, f"元の形{o[k]:.2f}、夕方版は{r['平均1〜5日']}"))
        # 6. 毎日の道具
        F = E_[(E_.種類 == "夜の株") & (E_.形 == {10: "N・D", 5: "N5・D5"}[n])]
        tool = {(d, c) for d, c in zip(F.買う日, F.銘柄)}
        last = str(M.DAY[B[n][-1][0]])[:10]
        tool = {v for v in tool if v[0] <= last}
        lo = min(v[0] for v in tool)
        back = {v for v in mine if v[0] >= lo}
        s6 = 100 * len(tool & back) / max(len(back), 1)
        V_.append((nm, "6. 毎日の道具が、後から数えた一覧と95%以上同じ", s6 >= 95, f"{lo}〜{last}の{len({v[0] for v in back})}日、{s6:.1f}%"))
        # 7. やめる線
        i, c5, deep = np.arange(120) % 24, dict(zip(Q.FIVE, H["cut"])), None
        P_ = {q: v * H[q][i][:, 108:] for q, v in Z.same(b).items()}
        cut, off = {q: float(c5[q]) for q in "begt"}, dict(b=-G.FEE["b"], e=-G.FEE["e"], g=0., t=0.)
        for q, v in U.items():
            P_[q], cut[q], off[q] = np.tile(v[0][LATE], (120, 1)), v[2], -v[4][LATE].mean()
        P_["y"], cut["y"], off["y"] = np.tile(np.ravel(S.yields(b, 2.))[LATE], (120, 1)), .75, -np.ravel(S.yields(b, 0.) - S.yields(b, 2.))[LATE].mean()
        rng = np.random.default_rng(131)
        p, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 12))
        tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
        good = {q: (v - (1 - cut[q]) * v.mean(1, keepdims=True))[p[:, None], tt] for q, v in P_.items()}
        bad = {q: (v - v.mean(1, keepdims=True) + off[q])[p[:, None], tt] for q, v in P_.items()}
        for lab, g, d, st in (("全体", sum(good.values()), sum(bad.values()), 1000), *((JA[q], good[q], bad[q], 500) for q in P_ if q in "ndybe")):
            v = G.line(g, st)
            stops.append(dict(形=nm + " 夕方版", 線=lab, 円=v, 間違ってやめる3年=G.hit(g, v, 36), 気づける1年=G.hit(d, v, 12), 気づける2年=G.hit(d, v, 24), 気づける3年=G.hit(d, v, 36)))
        whole = stops[-1 - sum(q in "ndybe" for q in P_)]
        deep = G.fall(sum(P_.values())).max(1)
        r.update(やめる線=whole["円"], 本当の並びの一番深い落ち込み=np.median(deep), 本当の並びで線に触れる組=100 * (deep >= whole["円"]).mean())
        V_.append((nm, "7. 全部が止まったら2年で70%以上気づける・本当の並びで線に触れる組10%以下", whole["気づける2年"] >= 70 and r["本当の並びで線に触れる組"] <= 10, f"線{whole['円']:,.0f}円、{whole['気づける2年']:.0f}%、{r['本当の並びで線に触れる組']:.1f}%"))
        # 記録：日ごと
        put = V.WIDE[n] * R.PUT / n
        dd = np.zeros(len(M.DAY))
        for d, ex, pk in B[n]:
            y0 = np.nan_to_num(W.YEN[d - 1, pk], nan=np.inf)
            dd[ex] += (np.minimum(np.floor(put / y0), 99) * np.nan_to_num(W.YEN[d, pk]) * np.nan_to_num(W.N[ex, pk])).sum()
        if day:
            T_ = E.D.play(0, n, DAY * R.PUT)[4]
            dd += np.bincount(T_[:, 0].astype(int), T_[:, 3] * T_[:, 4] * np.nan_to_num(T_[:, 5]), len(M.DAY))
        q = dd[(W.M >= 120) & (W.M < 215)]
        eq = np.cumsum(q)
        r.update(日本株の一番悪い日=q.min(), 日ごとの一番深い落ち込み=(np.maximum.accumulate(np.maximum(eq, 0)) - eq).max(), 日本株の合計=q.sum())
        rows.append(r)
        print(nm, "済み", flush=True)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.round(2).T.to_string())
    X = pd.DataFrame(stops)
    X.round(1).to_csv(os.path.join(OUT, "stops.csv"), index=False)
    print(X.round(1).to_string(index=False))
    pd.DataFrame(V_, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V_:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


def rebuy():
    """後から足した確かめ：朝に売った銘柄を、同じ日の引けで買い直せない会社なら、次の順位の銘柄で埋める"""
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
    H, H1, dr, LN = np.load(ARG[1]), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    tile, score, rows, X = (lambda v: np.tile(v, (S.HOLD, 1))), L.ranks("main"), [], {}      # noqa: E731
    noon = {n: T4.legs(n, V.WIDE[n], H1)["d"] for n in (5, 10)}
    for n in (5, 10):
        sl, held, out = pd.DataFrame(score).rolling(V.DAYS[n], min_periods=1).mean().to_numpy(), np.array([], int), []
        for i in range(int(np.searchsorted(M.DAY, np.datetime64("2019-01-01"))), len(M.DAY)):
            if M.NEXT[i] >= len(M.DAY) or len(M.pool(i, *M.POOLS[LN])) < 50:
                continue
            C = V.pool0(i, *M.POOLS[LN])
            C = C[~np.isin(C, held)]
            p = C[np.argsort(-np.nan_to_num(sl[i - 1, C], nan=-9), kind="stable")[:n]]
            p = p[np.isfinite(M.N[i, p])]
            out.append((i, int(M.NEXT[i]), p))
            held = p
        X[n] = out
    for nm, (n, day) in V.FORM.items():
        b = (4 - V.WIDE[n] - (DAY if day else 0)) / 3
        for lab, P in (("夕方版", V.lists(LN, score, n)[1]), ("朝に売った銘柄は買わない", X[n])):
            a, t = L.yen(P, n, V.WIDE[n] * R.PUT)
            r = {}
            for low in (0, 1):
                q = [(tile(a - low * t), .597 if low else .748), (tile(np.ravel(S.yields(b, 4. if low else 2.))), .75)]
                if day:
                    q.append((tile(noon[n][low]), .75))
                r[low] = I.total(H, {"s": 0, **Z.same(b)}, q, dr)
            rows.append(dict(形=nm + " 夕方版", 数え方=lab, **r[0], 約定が不利=r[1]["厳しい"], 夜の一年=12 * a[LATE].mean(), 夜の安定度=stab(a[LATE])))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "rebuy.csv"), index=False)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    globals()[CMD]()
