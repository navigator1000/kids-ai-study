#!/usr/bin/env python3
"""銘柄の表を週に1回作り直す（週1回版・週1回かんたん版、第218部、2026-12-25）。計画書 research/week_list.md。

使い方（引数は rd_lab.py と同じ8つ）
  python3 -I -W ignore project/tools/sa_lab.py run    <8つ>     2019年からと、線1〜6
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
OUT = os.path.join(HERE, "..", "research", "week_list")
sys.argv = ["x", "none", *ARG]
import rd_lab as N                                                       # noqa: E402
Z, M, W, K, R, E, S, L, Q, I = N.Z, N.M, N.W, N.Z.V.K if hasattr(N.Z.V, "K") else N.Z.L.K, N.R, N.E, N.S, N.L, N.Q, N.Z.I
SIZE, DAYS, w5 = 10, 5, 2.5 / 3
LATE, NOW = slice(120, 215), slice(192, 215)
tv = lambda v: float(v.mean() / v.std(ddof=1) * len(v) ** .5)            # noqa: E731


def mean(score, days=DAYS):
    return pd.DataFrame(score).rolling(days, min_periods=max(1, days // 2)).mean().to_numpy()


def weeks(key, sl, how, shift=0, first="2019-01-01", gap=None, size=SIZE, n=5):
    """買う日 → （買う日、売る日、銘柄）。表は、週（月曜はじまり。shift 日ずらす）の最初の営業日に、前の営業日までの点数で作り直す"""
    gap = M.N if gap is None else gap
    wk = (M.DAY.astype("datetime64[D]").astype(int) + 3 - shift) // 7
    out, mem, last = [], None, None
    for i in range(int(np.searchsorted(M.DAY, np.datetime64(first))), len(M.DAY)):
        B = M.pool(i, *M.POOLS[key])
        if len(B) < 50 or M.NEXT[i] >= len(M.DAY):
            continue
        if wk[i] != last or mem is None:
            v = sl[i - 1, B]
            if np.isfinite(v).sum() < size:
                continue
            mem, last = B[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:size]], wk[i]
        q = mem[np.isin(mem, B)] if how == "窓" else mem[:n][np.isin(mem[:n], B)]
        if how == "窓":
            q = q[np.argsort(-np.nan_to_num(gap[i, q], nan=-9), kind="stable")]
        out.append((i, int(M.NEXT[i]), q[:n]))
    return out


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, stab, PUT = np.load(ARG[1]), Z.F.draws(), Z.V.stab, Z.PUT
    LN, rest = next(iter(L.KEY)), Z.X.resting()
    off = lambda A: [(d, e, p[~rest[e, p]]) for d, e, p in A]            # noqa: E731
    score = L.ranks("main")
    s5, old = mean(score), Z.lists()
    tile, c5, i = (lambda v: np.tile(v, (S.HOLD, 1))), dict(zip(Q.FIVE, H["cut"])), np.arange(120) % 24      # noqa: E731
    y2, y4 = tile(np.ravel(S.yields(w5, 2.))), tile(np.ravel(S.yields(w5, 4.)))
    yx, yu = N.dividend()
    yc = np.ravel(S.yields(1., 0.) - S.yields(1., 2.))
    skill = lambda v, u, c, cut: min(cut * (v - u)[LATE].mean(), (v - u)[NOW].mean()) - c[LATE].mean()      # noqa: E731
    zero, tl = (lambda v: v - v.mean(1, keepdims=True)), (lambda v: np.tile(v[LATE], (120, 1)))      # noqa: E731
    q = Z.same(w5)
    base = zero(q["b"] * H["b"][i][:, 108:]) + E.shift(q["e"] * H["e"][i][:, 108:], float(c5["e"]), True) + zero(q["g"] * H["g"][i][:, 108:]) + zero(q["t"] * H["t"][i][:, 108:])
    with contextlib.redirect_stdout(io.StringIO()):
        E.D.load(range(2019, 2027))
        P = E.D.CC_.P if hasattr(E.D.CC_, "P") else __import__("pb_lab")
        A5 = [(d, e, p) for d, e, p, *_ in P.play("main", 5)[0]["L 半分ずつ"][2]]
    rows, keep = [], {}

    def form(nm, A, full=True):
        a, t = L.yen(A, 5, PUT)
        o = I.total(H, {"s": 0, **q}, [(tile(a), .748), (y2, .75)], dr)
        r = dict(形=nm, **o)
        if full:
            x, u = N.night("n5", A)
            flat = base + zero(tl(x)) + skill(x, u, 0 * x, .748) + zero(tl(w5 * (yx - yc))) + w5 * skill(yx, yu, yc, .75)
            soft = base + E.shift(tl(a), .748, True) + E.shift(tl(w5 * (yx - yc)), .75, True)
            z, s = (v[dr[0][:, None], dr[1]].sum(1) for v in (flat, soft))
            r.update(約定が不利=I.total(H, {"s": 0, **q}, [(tile(a - t), .597), (y4, .75)], dr)["厳しい"], 夜の一年=12 * a[LATE].mean(), 夜の安定度=stab(a[LATE]), 夜の一ティック不利=stab((a - t)[LATE]), 夜の直近23か月の一年=12 * a[NOW].mean(), 選ぶ力の一年=12 * (x - u)[LATE].mean(), 直近の選ぶ力の一年=12 * (x - u)[NOW].mean(), 十二月=a[215],
                     **{"疑った1年": np.median(s), "疑った：悪い5%": np.quantile(s, .05), "疑った：マイナス": 100 * (s < 0).mean(), "追い風なし1年": np.median(z), "追い風なし：悪い5%": np.quantile(z, .05), "追い風なし：マイナス": 100 * (z < 0).mean()},
                     年ごと="・".join(f"{a[120 + 12 * k:min(132 + 12 * k, 215)].sum() / 1e4:.1f}" for k in range(8)))
        rows.append(r)
        keep[nm] = a
        return r
    B = {"月1回版": form("月1回版", old["m1"]), "かんたん版": form("かんたん版", old["z"])}
    form("形 D5（毎日1,500銘柄）", A5)
    NEW = {"月1回版": ("週1回版", "順"), "かんたん版": ("週1回かんたん版", "窓")}
    F = {b: form(nm, off(weeks(LN, s5, how))) for b, (nm, how) in NEW.items()}
    SH = {b: [form(f"{nm}（始まりを{k}日ずらす）", off(weeks(LN, s5, how, k)), False)["厳しい"] for k in (1, 2, 3, 4)] for b, (nm, how) in NEW.items()}
    T = pd.DataFrame(rows)
    T.round(4).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(T.dropna().round(2).T.to_string())
    print(T[T.夜の一年.isna()][["形", "厳しい", "窓", "二〇一九年から"]].round(2).to_string(index=False))
    # 見ていない3つの範囲
    U = []
    for nm, key in list(L.KEY.items())[1:]:
        s = L.ranks(key)
        w, m = mean(s), pd.DataFrame(s).rolling(20, min_periods=10).mean().to_numpy()
        g = lambda A: L.yen(A, 5, PUT)[0][121:215]                       # noqa: E731
        v = {"月1回版": (g(L.pick(nm, m, 20, 5, how="順", first="2019-02-01")), g(weeks(nm, w, "順", first="2019-02-01"))), "かんたん版": (g(L.pick(nm, m, 20, 5, first="2019-02-01")), g(weeks(nm, w, "窓", first="2019-02-01")))}
        U.append(dict(範囲=nm, **{f"{k}{t}": f(x) for k, (a, b) in v.items() for t, f, x in (("（月1回）安定度", stab, a), ("（週1回）安定度", stab, b), ("（月1回）一年", lambda z: 12 * z.mean(), a), ("（週1回）一年", lambda z: 12 * z.mean(), b))}))
    U = pd.DataFrame(U)
    U.round(3).to_csv(os.path.join(OUT, "ranges.csv"), index=False)
    print(U.round(2).T.to_string())
    # 10時の前日比で並べる（記録だけ）
    X, a = np.load(ARG[5]), np.load(ARG[0])
    O = np.where((a["O"] > 0) & (L.K.V > 0), a["O"], np.nan).astype(float)
    now = X["c"] / O * (1 + M.N) - 1
    now = np.where(np.abs(now) < .3, now, np.nan)
    both, G = np.where(np.isfinite(now), M.N, np.nan), []
    for (d, e, p), (_, _, v) in zip(weeks(LN, s5, "窓", first="2025-01-06", gap=both), weeks(LN, s5, "窓", first="2025-01-06", gap=now)):
        if np.isfinite(both[d, p]).all() and np.isfinite(now[d, v]).all() and len(p) == 5:
            G.append((np.nan_to_num(W.N[e, p]).mean(), np.nan_to_num(W.N[e, v]).mean(), np.isin(v, p).mean()))
    G = np.array(G)
    print("10時の前日比：晩", len(G), "始値で並べた1晩", round(100 * G[:, 0].mean(), 3), "10時の前日比で並べた1晩", round(100 * G[:, 1].mean(), 3), "同じ銘柄の割合", round(G[:, 2].mean(), 3))
    V = []
    s3 = lambda v: "・".join(f"{v[k]:.2f}" for k in ("厳しい", "窓", "二〇一九年から"))      # noqa: E731
    for b, (nm, _) in NEW.items():
        o, n, d = B[b], F[b], (keep[nm] - keep[b])[LATE]
        c = [U[f"{b}（週1回）安定度"][k] >= U[f"{b}（月1回）安定度"][k] for k in range(3)]
        low = min([n["厳しい"], *SH[b]])
        V += [(nm, "1. 夜の株の1年が1.08倍以上・差の t 1.0以上", n["夜の一年"] >= 1.08 * o["夜の一年"] and tv(d) >= 1, f"{o['夜の一年'] / 1e4:.1f}万円 → {n['夜の一年'] / 1e4:.1f}万円、差の t {tv(d):.1f}"),
              (nm, "2. 全体の手堅さが0.05を超えて下がらない", all(n[k] >= o[k] - .05 for k in ("厳しい", "窓", "二〇一九年から")), f"{s3(o)} → {s3(n)}"),
              (nm, "3. 約定がいつも不利", n["約定が不利"] >= o["約定が不利"] - .05, f"{o['約定が不利']:.2f} → {n['約定が不利']:.2f}"),
              (nm, "4. 追い風なしの1年が10万円以上・マイナスの年10%以下", n["追い風なし1年"] >= 1e5 and n["追い風なし：マイナス"] <= 10, f"{o['追い風なし1年'] / 1e4:.1f}万円・{o['追い風なし：マイナス']:.1f}% → {n['追い風なし1年'] / 1e4:.1f}万円・{n['追い風なし：マイナス']:.1f}%"),
              (nm, "5. 週の始まりを5通りにしても、最低2.94以上", low >= 2.94, "・".join(f"{v:.2f}" for v in [n["厳しい"], *SH[b]])),
              (nm, "6. 見ていない3つの範囲のうち2つ以上で、月1回以上", sum(c) >= 2, "、".join(f"{r.範囲} {r[f'{b}（月1回）安定度']:.2f} → {r[f'{b}（週1回）安定度']:.2f}" for _, r in U.iterrows()))]
    pd.DataFrame(V, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for v in V:
        print("○" if v[2] else "×", v[0], v[1], "：", v[3])


if __name__ == "__main__":
    globals()[CMD]()
