#!/usr/bin/env python3
"""いつやめるか（第48部、2026-12-24）。計画書 research/when_to_stop.md。

使い方：python3 -I -W ignore project/tools/stop_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> <2010〜2016年の1分足> <暗号の15分足> check|run|restart_check|restart   （後の2つは第51部、計画書 research/restart.md）
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BW, CMD = sys.argv[8], sys.argv[9]
sys.argv = sys.argv[:8] + ["x"]
import mx_lab as X                                                       # noqa: E402

OUT = os.path.join(HERE, "..", "research", "when_to_stop")
CAP, N, NM, r4 = X.CAP, 40_000, 36, X.r4
A = X.Y.A                                                                # オススメの形：144通り × 119か月（%、1R＝1%）
FEE = 1.6


def _rows(rate0):
    """オススメの形の取引の一覧。rate0 ならスワップを0にする（部品の中の控えが混ざらないよう、別のプロセスで動かす）"""
    sys.argv = ["x", BW]
    import od_lab as O
    O.VS.CUR.update(O.VS.VARIANTS["仕様どおり"])
    if rate0:
        O.VS.CUR["rate"] = {k: 0.0 for k in O.VS.CUR["rate"]}
    O.SW.PRECISE["on"] = True
    c = dict(O.V.COST)
    S = {h: O.TL.Session(BW, O.TL.SETS["BTCとETH"], h, O.P.family("RB", 2), c) for h in (0, 12)}
    T = O.form_rows(S, BW, (0, 12), c, ("遅れなし", 0, 0, "-"))
    T["d"] = pd.to_datetime(T.d)
    return T[T.trade & (T.d >= "2021-01-01")][["d", "h", "coin", "R", "R2", "w"]]


def cost_rb():
    """オススメの形が1か月に払っている費用（資金に対する%、1R＝1%、2021年から）：売買の費用とスワップ"""
    with get_context("fork").Pool(2) as p:
        T, Z = p.map(_rows, [False, True])
    n = 71                                                               # 2021年1月〜2026年11月
    j = T.merge(Z, on=["d", "h", "coin"], suffixes=("", "0"))
    sw = j.R0 - j.R
    assert len(j) > 0.95 * len(T) and sw.min() > -1e-9                   # スワップを0にして、成績が下がる取引はない
    a, b = ((T.R - T.R2) * T.w).sum() / n, (sw * j.w).sum() / n * len(T) / len(j)
    return float(a + b), len(T), float(a), float(b)


def worlds(cost):
    """月ごとの円：{形: (効いている, 効かなくなった)}。どちらも N × 36"""
    rng = np.random.default_rng(48)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, NM // 3))
    m = (s[:, :, None] + np.arange(3)).reshape(N, NM)
    rb = A[i[:, None], m]
    mu = A[:, 48:].mean(1)[i][:, None]
    y = X.Year(X.trades())
    k = rng.integers(0, len(y.g), (N, 3))
    g, n = y.g[k].reshape(N, NM), y.n[k].reshape(N, NM)
    per = y.g.sum() / y.n.sum()                                          # 1回の平均 pips（費用の前）
    a1, a0 = 100 * (g - FEE * n), 100 * (g - (per + FEE) * n)            # 0.1ロットの円
    r1, r0 = rb * CAP / 100, (rb - mu - cost) * CAP / 100
    return {"オススメの形だけ（1R＝1%）": (r1, r0), "仲値の後の売りだけ（0.1ロット）": (a1, a0), "両方（1R＝1%と0.3ロット）": (r1 + 3 * a1, r0 + 3 * a0)}, per


def level(v):
    """月末ごとの、4種類の「悪さ」（%、大きいほど悪い）。N × 36 × 4"""
    c = np.cumsum(v, 1) * 100 / CAP
    z = np.c_[np.zeros(len(v)), c]
    dd = np.maximum.accumulate(z, 1)[:, 1:] - c
    q = [dd]
    for w in (12, 24):
        t = np.full_like(c, -np.inf)
        t[:, w - 1:] = -(c[:, w - 1:] - z[:, :-w][:, :c.shape[1] - w + 1])
        q.append(t)
    q.append(-c)
    return np.stack(q, 2)


KIND = ["1. 落ち込み", "2. 12か月の合計", "3. 24か月の合計", "4. 始めてからの合計"]


def first(L, x):
    """線 x に初めて触れた月（1から。触れなければ 999）"""
    b = L >= x - 1e-12
    return np.where(b.any(1), b.argmax(1) + 1, 999)


def check():
    c, n, a, b = cost_rb()
    print("オススメの形の費用：売買", r4(12 * a, 2), "%/年、スワップ", r4(12 * b, 2), "%/年、合わせて", r4(12 * c, 2), "%/年　取引", n)
    W, per = worlds(c)
    print("仲値の後の売り：1回の平均（費用の前、今の値段）", r4(per, 2), "pips")
    for k, (a, b) in W.items():
        print(k, "1年の平均（円）　効いている", round(a.mean() * 12), "　効かなくなった", round(b.mean() * 12), "　月のばらつき", round(a.std()), round(b.std()))
    # 悪さの計算の数え直し
    v = W["両方（1R＝1%と0.3ロット）"][0][:200]
    L = level(v)
    bad = 0
    for i in range(200):
        eq, top = 0.0, 0.0
        for j in range(NM):
            eq += v[i, j] * 100 / CAP
            top = max(top, eq)
            w = [top - eq, -sum(v[i, j - 11:j + 1]) * 100 / CAP if j >= 11 else -np.inf, -sum(v[i, j - 23:j + 1]) * 100 / CAP if j >= 23 else -np.inf, -eq]
            bad += any(abs(p - q) > 1e-9 for p, q in zip(w, L[i, j]) if np.isfinite(p)) or any(np.isfinite(p) != np.isfinite(q) for p, q in zip(w, L[i, j]))
    print("悪さの数え直し", 200 * NM, "か月、違い", bad)
    assert bad == 0


def run():
    os.makedirs(OUT, exist_ok=True)
    c = cost_rb()[0]
    W, _ = worlds(c)
    rows, best = [], {}
    G = np.arange(0, 60.01, .5)
    for k, (a, b) in W.items():
        La, Lb = level(a), level(b)
        R = []
        for j, nm in enumerate(KIND):
            for x in G:
                f = first(La[:, :, j], x)
                if (f <= NM).mean() <= .10:
                    break
            h = first(Lb[:, :, j], x)
            r = dict(持ち方=k, 線の種類=nm, 線パーセント=x, 線の円=round(x * CAP / 100, -2), 間違ってやめる_1年=r4(100 * (f <= 12).mean()), 間違ってやめる_3年=r4(100 * (f <= NM).mean()), 気づける_1年=r4(100 * (h <= 12).mean()), 気づける_2年=r4(100 * (h <= 24).mean()), 気づける_3年=r4(100 * (h <= NM).mean()), p=(h <= NM).mean())
            R.append(r)
        top = max(r["p"] for r in R)
        pick = R[0] if top - R[0]["p"] <= .02 else max(R, key=lambda r: r["p"])
        best[k] = pick
        for r in R:
            rows.append(dict({q: w for q, w in r.items() if q != "p"}, 選んだ="◎" if r is pick else ""))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(D.to_string(index=False))
    for k, p in best.items():
        print("やめる線：", k, "→", p["線の種類"], p["線パーセント"], "%（", p["線の円"], "円）", "" if p["p"] >= .5 else "　※成績だけでは気づけない")
    # 1年・2年負けた時に何が言えるか
    E = []
    for k, (a, b) in W.items():
        for m in (6, 12, 24, 36):
            p, q = (a[:, :m].sum(1) < 0).mean(), (b[:, :m].sum(1) < 0).mean()
            E.append(dict(持ち方=k, 何か月=m, 効いていてもマイナス=r4(100 * p), 効かなくなってマイナス=r4(100 * q), 半々から始めて_効いている見込み=r4(100 * p / (p + q))))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "after_loss.csv"), index=False)
    print(E.to_string(index=False))
    # 落ち込みの深さごとの見込み（オススメの形だけ・両方）
    F = []
    for k, (a, b) in W.items():
        da, db = level(a)[:, :, 0].max(1), level(b)[:, :, 0].max(1)
        for x in (3, 5, 8, 10, 12, 15, 20):
            p, q = (da >= x).mean(), (db >= x).mean()
            F.append(dict(持ち方=k, 落ち込みパーセント=x, 効いていても3年で届く=r4(100 * p), 効かなくなると3年で届く=r4(100 * q)))
    F = pd.DataFrame(F)
    F.to_csv(os.path.join(OUT, "depth.csv"), index=False)
    print(F.pivot(index="落ち込みパーセント", columns="持ち方", values="効いていても3年で届く").to_string())
    print(F.pivot(index="落ち込みパーセント", columns="持ち方", values="効かなくなると3年で届く").to_string())
    # 本当の並び：2019年1月〜2026年11月に線を当てる
    v = A[:, 24:] * CAP / 100
    p = best["オススメの形だけ（1R＝1%）"]
    f = first(level(v)[:, :, KIND.index(p["線の種類"])], p["線パーセント"])
    print("本当の並び（144通り、2019年1月から95か月）：途中で線に触れた", r4(100 * (f < 999).mean()), "%　触れた月の真ん中", pd.Period("2019-01", "M") + int(np.median(f[f < 999])) - 1 if (f < 999).any() else "なし")
    T = X.trades()
    t = T[T.d >= "2019"]
    w = np.bincount((t.d.dt.year - 2019) * 12 + t.d.dt.month - 1, 100 * (t.s - FEE), 95)[None]
    p = best["仲値の後の売りだけ（0.1ロット）"]
    print("仲値の後の売り：2019年からの本当の並びで線に触れた月", first(level(w)[:, :, KIND.index(p["線の種類"])], p["線パーセント"]))
    w = np.bincount((T.d.dt.year - 2010) * 12 + T.d.dt.month - 1, 100 * (T.s - FEE), 17 * 12)[None]
    f = int(first(level(w)[:, :, KIND.index(p["線の種類"])], p["線パーセント"])[0])
    print("  2010年からなら", "触れない" if f == 999 else pd.Period("2010-01", "M") + f - 1)


# ---------------------------------------------------------------- 第51部：やめた後の始め直し
LINE = {"オススメの形だけ（1R＝1%）": 15.5, "仲値の後の売りだけ（0.1ロット）": 2.0, "両方（1R＝1%と0.3ロット）": 14.5}
RULE = ["0. 止めない", "1. 止めて、二度と始めない", "2. 6か月の合計がプラスで再開", "3. 12か月の合計がプラスで再開", "4. 線の半分だけ戻ったら再開", "5. 3＋線の半分で量も半分"]


def play(v, x, rule):
    """毎月の円（N × 月）に決まりを当てる。返すのは、本当に受け取った円と、量（0・0.5・1）"""
    n, m = v.shape
    q = v * 100 / CAP                                                    # 記録の損益（%、いつも元の量）
    eq, top, on, off, mark = np.zeros(n), np.zeros(n), np.ones(n, bool), np.zeros(n, int), np.zeros(n)
    half = np.zeros(n, bool)
    size = np.zeros((n, m))
    for j in range(m):
        size[:, j] = np.where(on, np.where(half, .5, 1.0), 0.0)
        eq = eq + q[:, j]
        if rule == 0:
            continue
        top = np.where(on, np.maximum(top, eq), top)
        dd = top - eq
        hit = on & (dd >= x - 1e-12)
        was_off = ~on
        off = np.where(was_off, off + 1, off)
        if rule == 1:
            back = np.zeros(n, bool)
        elif rule in (2, 3, 5):
            w = 6 if rule == 2 else 12
            back = q[:, max(0, j - w + 1):j + 1].sum(1) > 0
        else:
            back = eq >= mark + x / 2 - 1e-12
        back = back & was_off & (off >= 3)
        on = (on & ~hit) | back
        off, mark = np.where(hit, 0, off), np.where(hit, eq, mark)
        top = np.where(back, eq, top)
        if rule == 5:
            half = np.where(back, False, half | (dd >= x / 2 - 1e-12)) & ~(dd <= 1e-12)
    return v * size, size


def four(m=72):
    """4つの世界の毎月の円。{持ち方: {世界: N × 72}}"""
    cost = cost_rb()[0]
    rng = np.random.default_rng(51)
    i, s = rng.integers(0, 144, N), rng.integers(48, 117, (N, m // 3))
    k = (s[:, :, None] + np.arange(3)).reshape(N, m)
    rb = A[i[:, None], k]
    mu = A[:, 48:].mean(1)[i][:, None]
    y = X.Year(X.trades())
    z = rng.integers(0, len(y.g), (N, m // 12))
    g, n = y.g[z].reshape(N, m), y.n[z].reshape(N, m)
    per = y.g.sum() / y.n.sum()
    t = np.arange(m)[None]
    b0 = rng.integers(0, m, N)[:, None]
    c0 = rng.integers(0, m - 24, N)[:, None]
    dead = {"A. ずっと効いている": np.zeros((N, m), bool), "B. 途中から効かなくなる": t >= b0, "C. 2年だけ効かなくなる": (t >= c0) & (t < c0 + 24), "D. はじめから効いていない": np.ones((N, m), bool)}
    out = {q: {} for q in LINE}
    for w, d in dead.items():
        r = (rb - d * (mu + cost)) * CAP / 100
        a = 100 * (g - (d * per + FEE) * n)
        for q, v in zip(LINE, (r, a, r + 3 * a)):
            out[q][w] = v
    return out


def restart_check():
    W = four()
    for k in W:
        print(k, {w: round(v.mean() * 12) for w, v in W[k].items()}, "円/年（止めない時の平均）")
    # 部品を使わない数え直し
    bad = tot = 0
    for k in W:
        x = LINE[k]
        for w, V in W[k].items():
            v = V[:60]
            for r in range(6):
                got, size = play(v, x, r)
                for i in range(len(v)):
                    eq = top = 0.0
                    state, rest, mark, hf = "on", 0, 0.0, False
                    h = []
                    for j in range(v.shape[1]):
                        sz = 0.0 if state == "off" else .5 if hf else 1.0
                        tot += 1
                        bad += abs(size[i, j] - sz) > 1e-12
                        p = v[i, j] * 100 / CAP
                        h.append(p)
                        eq += p
                        if r == 0:
                            continue
                        if state == "on":
                            top = max(top, eq)
                            if top - eq >= x - 1e-12:
                                state, rest, mark = "off", 0, eq
                                hf = False
                            elif r == 5:
                                hf = (hf or top - eq >= x / 2 - 1e-12) and top - eq > 1e-12
                        else:
                            rest += 1
                            ok = dict(enumerate([None, False, sum(h[-6:]) > 0, sum(h[-12:]) > 0, eq >= mark + x / 2 - 1e-12, sum(h[-12:]) > 0]))[r]
                            if ok and rest >= 3:
                                state, top, hf = "on", eq, False
    print("決まりの数え直し", tot, "か月、違い", bad)
    assert bad == 0


def restart():
    W, rows = four(), []
    for k in W:
        S = {}
        for r, nm in enumerate(RULE):
            a = {}
            for w, v in W[k].items():
                y, size = play(v, LINE[k], r)
                a[w] = y.sum(1)
                S[r, w] = (y.sum(1).mean(), size.mean())
            e = {w: v.mean() for w, v in a.items()}
            rows.append(dict(持ち方=k, 決まり=nm, **{w: round(q, -2) for w, q in e.items()}, 四つの平均=round(np.mean(list(e.values())), -2), Aで残る割合=r4(100 * e["A. ずっと効いている"] / S[0, "A. ずっと効いている"][0], 1), Aで取引していた月=r4(100 * S[r, "A. ずっと効いている"][1], 1), Dで取引していた月=r4(100 * S[r, "D. はじめから効いていない"][1], 1),
                             Dの悪い方から5パーセント=round(np.quantile(a["D. はじめから効いていない"], .05), -2), m=np.mean(list(e.values())), keep=r == 0 or e["A. ずっと効いている"] >= .9 * S[0, "A. ずっと効いている"][0]))
        z = [q for q in rows if q["持ち方"] == k]
        top = max(q["m"] for q in z if q["keep"])
        for q in z:
            q["選んだ"] = ""
        next(q for q in z if q["keep"] and top - q["m"] <= .01 * CAP)["選んだ"] = "◎"
    D = pd.DataFrame(rows).drop(columns=["m", "keep"])
    D.to_csv(os.path.join(OUT, "restart.csv"), index=False)
    for k in W:
        print(k, "線", LINE[k], "%（6年の合計、円）")
        print(D[D.持ち方 == k].drop(columns="持ち方").to_string(index=False))
    # 本当の並び
    v = A[:, 24:] * CAP / 100
    T = X.trades()
    w = np.bincount((T.d.dt.year - 2010) * 12 + T.d.dt.month - 1, 100 * (T.s - FEE), 17 * 12)[None, :203]
    E = []
    for r, nm in enumerate(RULE):
        a, sa = play(v, 15.5, r)
        b, sb = play(w, 2.0, r)
        c, sc = play(v + 3 * w[:, 108:], 14.5, r)
        E.append(dict(決まり=nm, オススメ_2019年からの合計=round(a.sum(1).mean(), -2), 取引していた月=r4(100 * sa.mean(), 1), 仲値の後_2010年からの合計=round(b.sum(), -2), 取引していた月2=r4(100 * sb.mean(), 1), 両方_2019年からの合計=round(c.sum(1).mean(), -2), 取引していた月3=r4(100 * sc.mean(), 1)))
    E = pd.DataFrame(E)
    E.to_csv(os.path.join(OUT, "restart_real.csv"), index=False)
    print(E.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, restart_check=restart_check, restart=restart)[CMD]()
