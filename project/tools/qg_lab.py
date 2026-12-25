#!/usr/bin/env python3
"""形 N の「12時30分の値段」は本当に買える値段か（第192部、2026-12-25）。記録 research/noon_price.md。

使い方（<置き場> は pq_lab.py と同じ）
  python3 -I -W ignore project/tools/qg_lab.py run <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <1時間足（ほかの銘柄）>
  python3 -I -W ignore project/tools/qg_lab.py minute <1分足の json の置き場> <日足の npz の置き場> <1時間足> <1時間足>
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "noon_price")
same = lambda a, b: np.abs(a / b - 1) < 1e-6                              # noqa: E731


def prices(d):
    """銘柄×日：前場の最後の値段・12時30分・13時・株数"""
    dn = M.DAY.astype("datetime64[D]").astype(int)
    F = {k: np.full(M.N.shape, np.nan) for k in ("前場の最後", "12時30分", "13時", "株数")}
    for c, code in enumerate(K.CODE):
        f = os.path.join(d, f"{code}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f)
        t, s = h["t"], h["t"] % 86400
        q = np.minimum(np.searchsorted(dn, t // 86400), len(dn) - 1)
        u = (dn[q] == t // 86400) & (h["o"] > 0)
        k = u & (s >= 9 * 3600) & (s < 12 * 3600)
        F["前場の最後"][q[k], c] = h["c"][k]                              # 時刻の順に上書きするので、前場の最後が残る
        k = u & (s >= 12 * 3600) & (s < 13 * 3600)
        for a, b in (("12時30分", "o"), ("13時", "c"), ("株数", "v")):
            F[a][q[k], c] = h[b][k]
    return F


def parts(name, F, use, lo, hi, ns):
    a = np.load(ARG[0])
    O, C = (np.where((a[k] > 0) & (K.V > 0), a[k], np.nan).astype(float) for k in "OC")
    acc = {}
    for s, j, k, h, gap, am, pm in G.days(np.where(np.abs(F["12時30分"] / O - 1) <= .3, F["12時30分"], np.nan), use, np.datetime64(lo), np.datetime64(hi)):
        m, o, c, e = F["前場の最後"][s, j], F["12時30分"][s, j], F["13時"][s, j], C[s, j]
        ok = np.isfinite(m) & np.isfinite(pm) & (np.abs(o / m - 1) < .1)
        if ok.sum() < 60:
            continue
        for n in ns:
            q = np.flatnonzero(ok)[G.pick(h[ok], n)] if n else np.flatnonzero(ok)
            acc.setdefault(n, []).append([np.mean(y[q] / x[q] - 1) for x, y in ((m, o), (o, c), (c, e), (o, e), (m, e))] + [same(o[q], m[q]).mean()])
    out = []
    for n, v in acc.items():
        v = np.array(v)
        w = {k: x for nm, i in (("前場の最後→12時30分", 0), ("12時30分→13時", 1), ("13時→引け", 2), ("12時30分→引け", 3), ("前場の最後→引け", 4)) for k, x in ((nm, 100 * v[:, i].mean()), (nm + "のt", G.tval(v[:, i])))}
        out.append(dict(範囲=name, 上位=n or "ぜんぶ", 日=len(v), **w, 前場の最後と同じ値段=v[:, 5].mean()))
    return out


def run():
    os.makedirs(OUT, exist_ok=True)
    D.load(range(2019, 2027))
    F1, F2, T = prices(ARG[4]), prices(ARG[5]), D.T
    new = np.isfinite(F2["12時30分"]).any(0)
    R = parts("501〜2000位、2025年", F1, T["g"] == 0, "2024-12-27", "2026-01-01", (0, 5, 10, 30)) + parts("501〜2000位、2026年", F1, T["g"] == 0, "2026-01-01", "2027-01-01", (0, 5, 10, 30)) + parts("ほかの約1,500銘柄、2025〜26年", F2, (T["g"] > 0) & (T["g"] < 9) & new[T["j"]], "2024-12-27", "2027-01-01", (0, 10, 30))
    R = pd.DataFrame(R)
    R.round(4).to_csv(os.path.join(OUT, "parts.csv"), index=False)
    print(R.round(3).to_string(index=False))
    B, dr, tile, out = np.load(ARG[1]), F_.draws(), (lambda v: np.tile(v, (S.HOLD, 1))), []
    for n in (10, 5):
        n0, _ = D.CC_.nights(["L 半分ずつ"], n, S.NIGHT[n] * R_.PUT)["L 半分ずつ"]
        b_ = (4 - S.NIGHT[n] - G.DAY) / 3
        for w in ("12時30分", "13時", "前場の最後"):
            x0, c0, x1, c1 = G.swap(F1[w], n)
            on = slice(192, 215)
            q = Q.total(B, dict(s=0, g=.75 * b_, t=.75 * b_), [(tile(n0), .748), (tile(G.DAY * x1), .75), (tile(S.yields(b_, 2.)), .75)], dr)
            out.append(dict(形={5: "形 N5", 10: "形 N"}[n], 二五年から買う値段=w, 昼だけの安定度=G.stab(x1[on]), 昼だけの1年の円=12 * G.DAY * x1[on].mean(), **q))
    X = pd.DataFrame(out)
    X.round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(X.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


def minute():
    """1分足で：12時30分の足に板寄せの約定が入っているか、1時間足の値段と同じか、値段が何分で戻るか"""
    os.makedirs(OUT, exist_ok=True)
    wait, have, share, R, hit, near9 = [1, 2, 5, 10, 20, 30, 60], {k: [] for k in (751, 752, 753, 760, 750)}, {k: [] for k in (751, 752, 753, 760, 750)}, [], [], []
    for f in sorted(glob.glob(os.path.join(ARG[0], "*.json"))):
        c = os.path.basename(f)[:-5]
        try:
            r = json.load(open(f))["chart"]["result"][0]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        d1 = os.path.join(ARG[1], f"{c}.npz")
        if not r.get("timestamp") or not os.path.exists(d1):
            continue
        z = np.load(d1, allow_pickle=True)
        traded = z["v"][4] > 0
        day1 = {int(t): (o, e, p) for t, o, e, p in zip(z["t"][traded][1:], z["v"][0][traded][1:], z["v"][3][traded][1:], z["v"][3][traded][:-1])}
        hour = {}
        for b in ARG[2:4]:
            if os.path.exists(os.path.join(b, f"{c}.npz")):
                h = np.load(os.path.join(b, f"{c}.npz"))
                k = (h["t"] % 86400 >= 43200) & (h["t"] % 86400 < 46800)
                hour = dict(zip((h["t"][k] // 86400).tolist(), h["o"][k].tolist()))
                break
        t, q = np.array(r["timestamp"]) + 9 * 3600, r["indicators"]["quote"][0]
        o, x, v = (np.array([np.nan if a is None else a for a in q[k]], float) for k in ("open", "close", "volume"))
        k = np.isfinite(o) & np.isfinite(x)
        t, o, x, v = t[k], o[k], x[k], np.nan_to_num(v[k])
        for d in np.unique(t // 86400):
            k = t // 86400 == d
            m, oo, xx, vv = (t[k] % 86400) // 60, o[k], x[k], v[k]
            if len(m) < 5 or int(d) not in day1:
                continue
            O, C, P = day1[int(d)]
            for q_ in have:
                i = np.flatnonzero(m == q_)
                have[q_].append(len(i) > 0)
                share[q_].append(vv[i[0]] / vv.sum() if len(i) and vv.sum() > 0 else 0)
            if m[0] == 540:
                near9.append((len(m) > 100, bool(same(oo[0], O)), bool(same(oo[0], P))))
            i, a = np.flatnonzero(m == 750), np.flatnonzero(m < 720)
            if not len(i) or not len(a):
                continue
            p = oo[i[0]]
            if int(d) in hour:
                hit.append(bool(same(hour[int(d)], p)))
            R.append([p / xx[a[-1]] - 1] + [xx[np.flatnonzero(m < 750 + w)[-1]] / p - 1 for w in wait] + [C / p - 1])
    A = pd.DataFrame(dict(時刻=[f"{k // 60}:{k % 60:02d}" for k in have], 足のある割合=[np.mean(v) for v in have.values()], 株数の割合=[np.mean(v) for v in share.values()])).sort_values("時刻")
    A.round(4).to_csv(os.path.join(OUT, "minutes.csv"), index=False)
    print(A.round(4).to_string(index=False))
    e = np.array(near9)
    print("1時間足の12時30分の値段＝1分足の12時30分の始値：", round(np.mean(hit), 4), f"（{len(hit):,}件）")
    print("朝9時ちょうどの1分足の始値＝公式の始値：足が100本より多い銘柄", round(e[e[:, 0], 1].mean(), 3), "　ほか", round(e[~e[:, 0], 1].mean(), 3), "　違った時に、前の日の終値の写しだった割合", round(e[~e[:, 1], 2].mean(), 3))
    P_ = pd.DataFrame(R, columns=["開き"] + [f"{w}分後" for w in wait] + ["引け"])
    P_ = P_[P_.開き.abs() < .05]
    g = P_.groupby(pd.cut(100 * P_.開き, [-5, -.5, -.2, -.05, .05, .2, .5, 5]), observed=True)
    Y = (100 * g.mean()).assign(件=g.size())
    Y.index = Y.index.astype(str)
    Y.round(4).to_csv(os.path.join(OUT, "path.csv"), index_label="前場の最後から12時30分（%）")
    print(Y.round(3).to_string())


if __name__ == "__main__":
    if CMD == "run":
        sys.argv = ["x", "run", *ARG]
        import qd_lab as G                                               # noqa: E402
        D, M, K, Q, F_, R_, S = G.D, G.M, G.K, G.Q, G.F, G.R, G.S
    dict(run=run, minute=minute)[CMD]()
