#!/usr/bin/env python3
"""引けの値段で買えない時の代わりに、後場の始まり（12時30分）で買う（第166部、2026-12-25）。計画書 research/noon_buy.md。

使い方
  python3 -I -W ignore project/tools/pg_lab.py <kn の npz> <sv の npz> <kw の npz> <pb_lab の取引の一覧がある場所> <pf_lab.py month の npz> <1時間足の場所> <1分足の場所…>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARG = sys.argv[1:]
sys.argv = ["x", "none", *ARG[:3], "none"]
import pc_lab as C                                                       # noqa: E402
Q, F, HOLD, stab = C.Q, C.F, C.HOLD, C.stab
OUT = os.path.join(HERE, "..", "research", "noon_buy")
z = np.load(ARG[0])
DN, CODE = z["days"].astype(int), {str(c): j for j, c in enumerate(z["code"])}
DATE = DN.astype("datetime64[D]").astype(str)


def noon(code):
    """日ごとの、12時台の足の最初の値段（なければ、後場でいちばん早い値段）"""
    f = os.path.join(ARG[5], code + ".npz")
    if not os.path.exists(f):
        return {}
    h = np.load(f)
    s = h["t"] % 86400
    k = (h["o"] > 0) & (s >= 12 * 3600) & (s < 15.4 * 3600)
    d, a = np.unique(h["t"][k] // 86400, return_index=True)
    return dict(zip(d.tolist(), h["o"][k][a].tolist()))


def nights():
    T = pd.concat([pd.read_csv(os.path.join(ARG[3], f"learn_trades_{n}.csv"), dtype={"銘柄": str}).assign(形=f) for n, f in ((10, "D"), (5, "D5"))])
    T = T[(T.売った日 >= "2025-01") & (T.売った日 < "2026-12")].reset_index(drop=True)
    pos = {d: i for i, d in enumerate(DATE)}
    i, s, j = T.買った日.map(pos).to_numpy(), T.売った日.map(pos).to_numpy(), T.銘柄.map(CODE).to_numpy()
    P = {c: noon(c) for c in T.銘柄.unique()}
    a = np.array([P[c].get(int(DN[x]), np.nan) for c, x in zip(T.銘柄, i)])
    b = np.array([P[c].get(int(DN[x]), np.nan) for c, x in zip(T.銘柄, s)])
    cl = z["C"][i, j].astype(float)
    a[np.abs(a / cl - 1) > .3] = np.nan
    T["昼"], T["昼から引け"] = (1 + T.夜の成績) * cl / a - 1, cl / a - 1
    T["昼から昼"] = (b + z["D"][s, j]) / a - 1
    T.loc[T.昼から昼.abs() > .5, "昼から昼"] = np.nan
    T["円"] = T.終値 * T.株数
    return T


def minute(T):
    """1分足のある日で、12時台の足の最初の値段と、本物の12時30分の足の始値を比べる"""
    out = []
    for d in ARG[6:]:
        for f in os.listdir(d):
            if not f.endswith(".json") or f[:-5] not in CODE:
                continue
            r = (json.load(open(os.path.join(d, f)))["chart"]["result"] or [{}])[0]
            if "timestamp" not in r:
                continue
            t = np.array(r["timestamp"]) + 32400
            o = np.array([np.nan if v is None else v for v in r["indicators"]["quote"][0]["open"]], float)
            v = np.array([0 if q is None else q for q in r["indicators"]["quote"][0]["volume"]], float)
            h = noon(f[:-5])
            for x in np.unique(t // 86400):
                k = np.flatnonzero((t // 86400 == x) & (t % 86400 >= 12.5 * 3600) & (t % 86400 < 12.6 * 3600) & (o > 0))
                if len(k) and int(x) in h:
                    out.append((f[:-5], int(x), (t[k[0]] % 86400) // 60 - 750, o[k[0]], h[int(x)], v[k[0]]))
    M = pd.DataFrame(out, columns=["銘柄", "日", "12時30分から何分後", "一分足", "一時間足", "株数"]).drop_duplicates(["銘柄", "日"])
    return M


def main():
    os.makedirs(OUT, exist_ok=True)
    T = nights()
    M = minute(T)
    H, dr, Z = np.load(ARG[1]), F.draws(), np.load(ARG[4])
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    w = 100 * (M.一時間足 / M.一分足 - 1)
    first = M["12時30分から何分後"] == 0
    print("1分足とのくらべ：銘柄×日", len(M), "　12時30分ちょうどの足がある", int(first.sum()), f"　差の平均 {w[first].mean():+.4f}%　差の大きさの真ん中 {w[first].abs().median():.4f}%　0.1%以内 {100 * (w[first].abs() <= .1).mean():.0f}%")
    rows, V = [], []
    for f, n, b in (("D", 10, 2.25 / 3), ("D5", 5, 2.5 / 3)):
        t = T[(T.形 == f) & T.夜の成績.notna()]
        k = t.昼.notna()
        g = t[k]
        day = lambda c: (g[c] * g.円).groupby(g.売った日).sum() / g.円.groupby(g.売った日).sum()      # noqa: E731
        a, c = day("夜の成績"), day("昼")
        keep = (g.昼 * g.円).sum() / (g.夜の成績 * g.円).sum()
        wide = c.std() / a.std()
        nn = g[g.昼から昼.notna()]
        m, tk, mu = Z[f"{f}_yen"], Z[f"{f}_tick"], Z[f"{f}_yen"][120:215].mean()
        res = {}
        for nm, kp, wd in (("引けで買う（形のまま）", 1.0, 1.0), ("12時30分で買う", keep, wide)):
            v = kp * mu + wd * (m - mu)
            for w2, x, cut, y in (("ふつう", v, .748, f"{f}_y2"), ("約定が不利", v - tk, .597, f"{f}_y4")):
                res[nm, w2] = q = Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(x), cut), (tile(Z[y]), .75)], dr)
                rows.append(dict(形=f, 買い方=nm, 場合=w2, 残る割合=100 * kp, ぶれの比=wd, 夜の株だけ=stab(x[120:215]), **q))
        q, d = res["12時30分で買う", "ふつう"], res["12時30分で買う", "約定が不利"]
        tv = c.mean() / c.std() * len(c) ** .5
        print(f"\n形 {f}：値段のそろった割合 {100 * k.mean():.0f}%　1晩の平均　引けで買う {100 * (g.夜の成績 * g.円).sum() / g.円.sum():.3f}%　12時30分で買う {100 * (g.昼 * g.円).sum() / g.円.sum():.3f}%　（12時30分→引け {100 * (g.昼から引け * g.円).sum() / g.円.sum():+.3f}%）　参考：12時30分→翌日の12時30分 {100 * (nn.昼から昼 * nn.円).sum() / nn.円.sum():+.3f}%")
        L = [("1. 1晩の平均が70%以上残る", keep >= .7, f"{100 * keep:.0f}%"), ("2. t が2以上", tv >= 2, f"{tv:.1f}"), ("3. 割り引き＋12月1.887以上", q["割り引き十二月"] >= 1.887, C.s3(q)), ("4. 約定が不利でも1.787以上", d["割り引き十二月"] >= 1.787, C.s3(d)),
             ("5. 12時30分の足との差が平均±0.05%以内", abs(w[first].mean()) <= .05, f"{w[first].mean():+.4f}%")]
        for v in L:
            print("○" if v[1] else "×", v[0], "：", v[2])
            V.append(dict(形=f, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "noon.csv"), index=False)
    pd.DataFrame(V).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(R.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
