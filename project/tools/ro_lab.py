#!/usr/bin/env python3
"""健康診断の「△なら量を半分」は得か損か（第232部、2026-12-26）。計画書 research/check_rule.md。

使い方（引数は sj_lab.py と同じ11個）
  python3 -I -W ignore project/tools/ro_lab.py series <11個>     日ごとの、上位5・10・50銘柄 − 範囲（2014〜26年）を research/check_rule/picks.csv に書く
  python3 -I -W ignore project/tools/ro_lab.py run    <11個>     線1・線2
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "check_rule")
sys.argv = ["x", "none", *ARG]
import rn_lab as B                                                       # noqa: E402
V, M, W, L, C, D, Z, R, Q, S, J, LN = B.V, B.M, B.W, B.L, B.C, B.D, B.Z, B.R, B.Q, B.S, B.J, B.LN
KEEP = {}


def series():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    score, z = L.ranks("main"), np.load(os.path.join(ARG[3], "tab_main.npz"))
    for Y in range(2014, 2018):
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j = z["i"][q["e"]], z["j"][q["e"]]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(q["lin"][a:b]) + L.P.pos(q["tree"][a:b])) / 2
    mean = {k: pd.DataFrame(score).rolling(k, min_periods=1).mean().to_numpy() for k in (2, 3)}
    F = {f"夜{n}": {} for n in (5, 10, 50)} | {f"昼{n}": {} for n in (5, 10, 50)}
    for i in range(int(np.searchsorted(M.DAY, np.datetime64("2014-02-01"))), len(M.DAY)):
        e = int(M.NEXT[i])
        if e >= len(M.DAY) or len(M.pool(i, *M.POOLS[LN])) < 200:
            continue
        P, ok = V.pool0(i, *M.POOLS[LN]), np.isfinite(M.N[i])
        u = np.nan_to_num(W.N[e, P[ok[P]]]).mean()
        for n, k in ((5, 2), (10, 3), (50, 3)):
            v = mean[k][i - 1, P]
            if np.isfinite(v).sum() >= 200:
                p = P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:n]]
                p = p[ok[p]]
                F[f"夜{n}"][e] = 100 * (np.nan_to_num(W.N[e, p]).mean() - u) if len(p) else np.nan
    with B.quiet():
        D.load(range(2014, 2027))
    T = D.T
    for a, b in zip(T["st"], T["en"]):
        k = a + np.flatnonzero(T["g"][a:b] == 0)
        if len(k) >= 200:
            o = k[np.argsort(-(L.P.pos(T["lin"][k]) + L.P.pos(T["tree"][k])), kind="stable")]
            for n in (5, 10, 50):
                F[f"昼{n}"][int(T["s"][a])] = 100 * (T["x"][o[:n]].mean() - T["x"][k].mean())
    F = pd.DataFrame({k: pd.Series(v) for k, v in F.items()}).sort_index()
    F.insert(0, "日", [str(M.DAY[e])[:10] for e in F.index])
    F = F[F.日 >= "2014-02-01"]
    F.round(5).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print(len(F), "日ぶんを書いた")


def tell(m):
    """線1：直前12か月の50銘柄 と 次の3か月の買う銘柄"""
    o, good = [], []
    for k in "夜昼":
        x = m[f"{k}50"].rolling(12).mean()
        y = m[[f"{k}5", f"{k}10"]].mean(axis=1).rolling(3).mean().shift(-3)
        q = pd.DataFrame({"x": x, "y": y}).loc["2015-01":"2026-08"].dropna()
        r = q.x.corr(q.y)
        null = np.array([np.corrcoef(np.roll(q.x, s), q.y)[0, 1] for s in range(24, len(q) - 23)])
        lo, hi = q.y[q.x <= q.x.median()].mean(), q.y[q.x > q.x.median()].mean()
        o.append(dict(柱=k, 月=len(q), 相関=r, ずらした組の95点=np.quantile(null, .95), 組の数=len(null), 傾き=np.polyfit(q.x, q.y, 1)[0], 弱い時の次の3か月=lo, 強い時の次の3か月=hi))
        good.append((r > 0, r > np.quantile(null, .95)))
        for w in (6, 24, 36):                                            # 参考：窓の長さ
            v = pd.DataFrame({"x": m[f"{k}50"].rolling(w).mean(), "y": y}).loc["2015-01":"2026-08"].dropna()
            o[-1][f"参考{w}か月"] = v.x.corr(v.y)
        v = pd.DataFrame({"x": m[[f"{k}5", f"{k}10"]].mean(axis=1).rolling(12).mean(), "y": y}).loc["2015-01":"2026-08"].dropna()
        o[-1]["参考 買う銘柄どうし"] = v.x.corr(v.y)
    return pd.DataFrame(o), all(a for a, _ in good) and any(b for _, b in good)


def grab(nm, X, H, H1):
    """rn_lab.form の中の、くじを引く前の月の表（120通り×95か月）を取り出す（1行に1か月だけのくじを渡す）"""
    z, n, d, t = B.form(nm, X, H, H1, (np.repeat(np.arange(120), 95), np.tile(np.arange(95), 120)[:, None]))
    return dict(A=z.reshape(120, 95), n=n, d=d, t=t)


def sim(F, h, rec, start, die, rng, n=20000, T=36):
    """3年ぶんのくじ。F＝月の表と選ぶ力、h＝月ごとの50銘柄の数字（夜・昼、95か月）"""
    A, sn, sd, t = F["A"], F["n"], F["d"], F["t"]
    v = rng.integers(0, 120, n)
    c = np.concatenate([(rng.integers(0, 95, (n, 1)) + np.arange(3)) % 95 for _ in range(T // 3)], 1)
    fall = np.stack([(1 - .038) ** (np.arange(T) / 12), (1 - .066) ** (np.arange(T) / 12)])
    p = 1 - (1 - die) ** (1 / 12)
    live = np.stack([np.cumsum(rng.random((n, T)) < p, 1) == 0 for _ in range(2)])
    k = fall[:, None, :] * live                                          # 夜・昼の、直近の強さに対する倍率
    pay = A[v[:, None], c] + sn * k[0] + sd * k[1] + t
    z0 = h - h.mean(0)
    now = np.stack([z0[c][:, :, q] + rec[q] * k[q] for q in range(2)])
    seen = np.concatenate([np.broadcast_to(start.T[:, None, :], (2, n, 12)), now], 2)
    roll = np.cumsum(np.concatenate([np.zeros((2, n, 1)), seen], 2), 2)
    m12 = (roll[:, :, 12:] - roll[:, :, :-12]) / 12                       # 0 番目＝始める前の月末
    s = sn * m12[0] / rec[0] + sd * m12[1] / rec[1] + t
    base = KEEP["year"]
    grid = np.linspace(-2e4, 4e4, 3001)
    ver = np.array([str(B.judge(np.median(base + 12 * g), 100 * (base + 12 * g < 0).mean())) for g in grid])
    ok, bad = grid[np.flatnonzero(ver != "○").max() + 1], grid[np.flatnonzero(ver == "×").max() + 1]
    use = s[:, :T]
    dead = np.cumsum(use < bad, 1) > 0
    size = {"何もしない": np.ones_like(use), "×だけ止める": np.where(dead, 0., 1.), "いまの決まり": np.where(dead, 0., np.where(use < ok, .5, 1.))}
    out = {}
    for nm, q in size.items():
        w = pay * q
        cum = np.cumsum(np.concatenate([np.zeros((n, 1)), w], 1), 1)
        out[nm] = dict(平均=w.sum(1).mean(), 悪い5=np.quantile(w.sum(1), .05), 真ん中=np.median(w.sum(1)), マイナス=100 * (w.sum(1) < 0).mean(), 落ち込み=np.quantile((np.maximum.accumulate(cum, 1) - cum).max(1), .95), 量=q.mean(), 止めた=100 * dead[:, -1].mean())
    return out


def run():
    F = pd.read_csv(os.path.join(OUT, "picks.csv"))
    m = F.drop(columns="日").groupby(pd.PeriodIndex(F.日, freq="M")).mean()
    print(F.drop(columns="日").groupby(F.日.str[:4]).mean().round(3).to_string())
    t, one = tell(m)
    t.round(4).to_csv(os.path.join(OUT, "tell.csv"), index=False)
    print(t.round(3).T.to_string())
    print("○" if one else "×", "線1")
    M.ready()
    with B.quiet():
        D.load(range(2019, 2027))
    H, H1, score, r0, rest, dr = np.load(ARG[1]), B.G.bars(ARG[4])[0], L.ranks("main"), J.lastrow(0), J.X_.resting(), Z.F.draws()
    now = (F.日 >= "2025-01-01") & (F.日 < "2026-12-01")
    rec, h = F.loc[now, ["夜50", "昼50"]].mean().to_numpy(), m[["夜50", "昼50"]].loc["2019-01":"2026-11"].to_numpy()
    start, rows, two = m[["夜50", "昼50"]].iloc[-12:].to_numpy(), [], []
    X = {nm + " 夕方版": (nm, V.lists(LN, score, V.FORM[nm][0])[1]) for nm in ("形 D", "形 D5", "形 D4", "形 N5", "形 N")}
    X["形 D 週末版"] = ("形 D", [(d, e, p[~rest[e, p]]) for d, e, p in J.lists(LN, score, 10, r0)])
    for nm, (f, x) in X.items():
        KEEP["year"] = B.form(f, x, H, H1, dr)[0]
        G = grab(f, x, H, H1)
        for die in (.1, 0., .25):
            r = sim(G, h, rec, start, die, np.random.default_rng(232))
            for k, v in r.items():
                rows.append(dict(形=nm, 効かなくなる確率=die, 決まり=k, **v))
            a, b = r["×だけ止める"], r["いまの決まり"]
            if die == .1:
                gain, cost = b["悪い5"] - a["悪い5"], a["平均"] - b["平均"]
                print(f"{nm}：悪い5%がよくなる額 {gain / 1e4:.2f}万円、平均の減る額 {cost / 1e4:.2f}万円")
                two.append(gain >= cost) if nm in ("形 D 夕方版", "形 D5 夕方版") else None
    T = pd.DataFrame(rows)
    T.round(2).to_csv(os.path.join(OUT, "rules.csv"), index=False)
    for k in ("平均", "悪い5", "真ん中", "落ち込み"):
        T[k] = (T[k] / 1e4).round(1)
    print(T.round(2).to_string(index=False))
    print("○" if all(two) else "×", "線2")


if __name__ == "__main__":
    globals()[CMD]()
