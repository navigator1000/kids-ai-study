#!/usr/bin/env python3
"""登録した30銘柄のうち、その日の昼すぎまでに下げている10銘柄を、引けで買う（第135部、2026-12-25）。計画書 research/today_dip.md。

使い方
  python3 -I -W ignore project/tools/nq_lab.py list <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>        1時間足が要る銘柄の番号だけを出す
  python3 -I -W ignore project/tools/nq_lab.py run <同じ3つ> <1時間足の npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import nc_lab as S9                                                      # noqa: E402
A, F, R, W, K, stab, r4, month, HOLD = S9.A, S9.F, S9.R, S9.W, S9.K, S9.stab, S9.r4, S9.month, S9.HOLD
OUT = os.path.join(HERE, "..", "research", "today_dip")
POOL, BUY, TOP = 30, 10, R.PUT / 10


def tval(v):
    v = v[np.isfinite(v)]
    return float(v.mean() / v.std(ddof=1) * len(v) ** .5)


def pool(k, kind):
    P = A.BASE(k)
    P = P[W.YEN[k - 1, P] <= TOP]
    return P[np.argsort(-S9.score(k, P, kind), kind="stable")[:POOL]]


def codes():
    S9.load()
    u = {str(K.CODE[j]) for o in range(HOLD) for k in K.starts(o) if W.DAY[k] >= np.datetime64("2024-11-20") for c in "ae" for j in pool(k, c)}
    print(" ".join(sorted(u)))


def book(sig, N, kind="a", how="low", first=None):
    """sig[d]：d 日目の引けで買う時の合図。20通りの平均の、日ごと（売る日）の「選んだ10」「30の平均」「いまの形の10」"""
    D = len(W.DAY)
    a, b, c, n = (np.zeros(D) for _ in range(4))
    for off in range(HOLD):
        for k in K.starts(off):
            if first is not None and W.DAY[k] < first:
                continue
            J = pool(k, kind)
            if len(J) < POOL:
                continue
            d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
            z, s = N[np.ix_(d, J)], sig[np.ix_(d - 1, J)]
            ok = np.isfinite(z) & np.isfinite(s)
            q = np.where(ok, s if how == "low" else -s, np.inf)
            w = np.zeros(z.shape)
            np.put_along_axis(w, np.argsort(q, axis=1, kind="stable")[:, :BUY], 1, 1)
            w *= ok
            v = np.where(ok, z, 0)
            a[d] += (v * w).sum(1) / np.maximum(w.sum(1), 1)
            b[d] += v.sum(1) / np.maximum(ok.sum(1), 1)
            c[d] += v[:, :BUY].sum(1) / np.maximum(ok[:, :BUY].sum(1), 1)
            n[d] += ok.sum(1) >= BUY
    m = np.maximum(n, 1)
    return a / m, b / m, c / m, n


def hourly(d1h, C):
    """13時ごろの値段（12時台までの最後の終値）と、その日の最初の値段"""
    P13, P9 = np.full(C.shape, np.nan), np.full(C.shape, np.nan)
    at, col = {int(d.astype(int)): i for i, d in enumerate(W.DAY)}, {str(c): j for j, c in enumerate(K.CODE)}
    for f in os.listdir(d1h):
        h, j = np.load(os.path.join(d1h, f)), col[f[:4]]
        s, dy = h["t"] % 86400, h["t"] // 86400
        ok = (h["c"] > 0) & (s < 13 * 3600)
        for d in np.unique(dy[ok]):
            i, k = at.get(int(d)), np.flatnonzero(ok & (dy == d))
            if i is not None:
                P13[i, j], P9[i, j] = h["c"][k[-1]], h["o"][k[0]]
    P13[np.abs(P13 / C - 1) > .25] = np.nan                              # 1時間足の誤り（分割の直し忘れなど）
    return P13, P9


def run():
    os.makedirs(OUT, exist_ok=True)
    S9.load()
    z = np.load(ARG[0])
    none = ~(K.V > 0)
    O, C, D = (z[k].astype(float) for k in "OCD")
    O[~(O > 0) | none | np.load(ARG[2])["err"]], C[~(C > 0) | none] = np.nan, np.nan
    PC = np.vstack([np.full((1, C.shape[1]), np.nan), pd.DataFrame(C).ffill(limit=10).to_numpy()[:-1]])
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    rows = []
    for nm, sig, kind, how in (("段階1：終値までの前日比で下げた10（点数 a）", C / PC - 1, "a", "low"), ("参考：寄りからの動きで下げた10", C / O - 1, "a", "low"), ("参考：上げた10", C / PC - 1, "a", "high"), ("参考：点数 e の30銘柄で、下げた10", C / PC - 1, "e", "low")):
        a, b, c, n = book(sig, W.N, kind, how)
        rows.append(dict(形=nm, 選んだ10=100 * a[on].mean(), 三十の平均=100 * b[on].mean(), いまの10=100 * c[on].mean(), 差のt_二〇一九年から=tval((a - b)[on]), 差のt_二〇一八年まで=tval((a - b)[old]), 安定度=stab(month(a)[120:215]), いまの10の安定度=stab(month(c)[120:215])))
    T1 = pd.DataFrame(rows).set_index("形")
    T1.round(4).to_csv(os.path.join(OUT, "stage1.csv"))
    print("段階1（日足、2019年から）\n" + T1.round(3).T.to_string())
    P13, P9 = hourly(ARG[3], C)
    O0, C0, D0, O5, C5 = A.G4.prices(ARG[3])
    late = np.full(C.shape, np.nan)
    late[1:] = (O5[1:] + D0[1:]) / C5[:-1] - 1
    late[~np.isfinite(W.N)] = np.nan
    use = (W.M >= 192) & (W.M < 215)
    rows, keep = [], {}
    f0 = np.datetime64("2024-11-20")
    for nm, sig, N, kind, how in (("13時の前日比で下げた10（本番）", P13 / PC - 1, W.N, "a", "low"), ("同じ、約定が数分ずれた時", P13 / PC - 1, late, "a", "low"), ("参考：13時、寄りからの動きで下げた10", P13 / P9 - 1, W.N, "a", "low"), ("参考：13時の前日比で上げた10", P13 / PC - 1, W.N, "a", "high"), ("参考：点数 e の30銘柄、13時の前日比で下げた10", P13 / PC - 1, W.N, "e", "low")):
        a, b, c, n = keep[nm] = book(sig, N, kind, how, f0)
        rows.append(dict(形=nm, 選んだ10=100 * a[use].mean(), 三十の平均=100 * b[use].mean(), いまの10=100 * c[use].mean(), 差のt=tval((a - b)[use]), 安定度=stab(month(np.where(use, a, 0))[192:215]), いまの10の安定度=stab(month(np.where(use, c, 0))[192:215])))
    T2 = pd.DataFrame(rows).set_index("形")
    T2.round(4).to_csv(os.path.join(OUT, "stage2.csv"))
    print("段階2（1時間足、2025年1月〜2026年11月）\n" + T2.round(3).T.to_string())
    p, q, l = T1.iloc[0], T2.iloc[0], T2.iloc[1]                         # noqa: E741
    G = [("1. 段階1：差の t が、2019年から・2018年までの両方で5以上", p.差のt_二〇一九年から >= 5 and p.差のt_二〇一八年まで >= 5, f"{r4(p.差のt_二〇一九年から)}・{r4(p.差のt_二〇一八年まで)}"),
         ("2. 段階2：13時の前日比で選んだ差がプラスで、t が3以上", q.差のt >= 3, f"{r4(q.選んだ10 - q.三十の平均, 3)}%、t {r4(q.差のt)}"),
         ("3. 段階2：1晩の平均が、いまの形の1.25倍以上", q.選んだ10 >= 1.25 * q.いまの10, f"{r4(q.選んだ10, 3)}%（いまの形{r4(q.いまの10, 3)}%）"),
         ("4. 段階2：数分ずれても、いまの形より高い", l.選んだ10 > l.いまの10, f"{r4(l.選んだ10, 3)}%（いまの形{r4(l.いまの10, 3)}%）"),
         ("5. 段階2：23か月の安定度が、いまの形より高い", q.安定度 > q.いまの10の安定度, f"{r4(q.安定度)}（いまの形{r4(q.いまの10の安定度)}）")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(list=codes, run=run)[CMD]()
