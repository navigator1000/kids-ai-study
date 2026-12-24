#!/usr/bin/env python3
"""夜だけの日本株の、手間を減らす（第119部、2026-12-25）。計画書 research/small_night_few.md。

使い方
  python3 -I -W ignore project/tools/ks_lab.py run <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
  python3 -I -W ignore project/tools/ks_lab.py noon <同じ3つ> <1時間足の npz の置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import kr_lab as R                                                       # noqa: E402
W, K, stab, r4, month, red, FIVE, HOLD, PUT = R.W, R.K, R.stab, R.r4, R.month, R.red, R.FIVE, R.HOLD, R.PUT
OUT = os.path.join(HERE, "..", "research", "small_night_few")


def draws():
    rng = np.random.default_rng(118)
    ii, s = rng.integers(0, 120, 40000), rng.integers(0, 93, (40000, 4))
    return ii, (s[:, :, None] + np.arange(3)).reshape(40000, 12)


def home(H, n=None, cut=1.0, w=.75, dr=None):
    """いまの1位に、夜の日本株（n：20通り×216か月の円）を足した時の数字。n がなければ、いまの1位"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    w = 1 if n is None else w
    n = np.zeros((120, 216)) if n is None else n[j]
    ww = dict(b=1, e=1, s=w, g=w, t=w)
    L = {k: v * H[k][i][:, 108:] for k, v in ww.items()}
    x = sum(L.values()) + n[:, 120:215]
    y = sum(red(v, c5[k]) for k, v in L.items()) + red(n[:, 120:215], cut)
    dd = sum(ww[k] * dec[k] for k in ww) + n[:, 215]
    ii, tt = dr or draws()
    a = y[ii[:, None], tt].sum(1)
    return dict(一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]),
                割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 割り引き一年=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの見込み=100 * (a < 0).mean())


def leg(n):
    """n 銘柄の時の、割合の数字・割り引き・選び方の差の t・円の月"""
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    Z = [R.series(o, n=n) for o in range(HOLD)]
    m, tk = (np.mean([v[i] for v in Z], 0) for i in range(2))
    d = (Z[0][0] - Z[0][2])[on]
    Y = [R.series(o, n=n, lots=PUT) for o in range(HOLD)]
    f = lambda q: pd.DataFrame([K.five(month(r - q * t)) for r, t, _ in Z]).median()   # noqa: E731
    return dict(f0=f(0), f1=f(1), t=d.mean() / d.std(ddof=1) * len(d) ** .5, night=100 * m[on].mean(),
                cut={q: float(np.clip((m - q * tk)[old].mean() / (m - q * tk)[on].mean(), 0, 1)) for q in (0, 1)},
                yen={q: np.array([month(r - q * t) for r, t, _ in Y]) for q in (0, 1)}, day=np.median([v[0] for v in Y], 0))


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    H, dr = np.load(ARG[1]), draws()
    o, G, one = [dict(形="いまの1位（国内だけの形）", **home(H, dr=dr))], [], []
    for n in (10, 5, 3):
        q = leg(n)
        one.append(dict(銘柄の数=n, **{f"費用ゼロ_{k}": v for k, v in q["f0"].items()}, **{f"1ティック_{k}": v for k, v in q["f1"].items()}, 選び方のt=q["t"], 一晩の平均=q["night"], 割り引き=q["cut"][0], いちばん悪い晩の円=q["day"].min()))
        A, B = home(H, q["yen"][0], q["cut"][0], dr=dr), home(H, q["yen"][1], q["cut"][1], dr=dr)
        o += [dict(形=f"＋{n}銘柄", **A), dict(形=f"＋{n}銘柄（毎晩1ティック不利）", **B)]
        if n == 10:
            C = home(H, q["yen"][0] / 2, q["cut"][0], dr=dr)
            o.append(dict(形="備えA：10銘柄、毎晩の量が半分", **C))
            G.append(("備えA", "いまの1位に足して1.787以上・窓2.88以上", C["割り引き十二月"] >= 1.787 and C["一位の窓"] >= 2.88, f"{r4(C['割り引き十二月'])}・{r4(C['一位の窓'])}"))
            continue
        G += [(f"{n}銘柄", "1. 1.887以上・窓2.88以上・2019年から3.02以上", A["割り引き十二月"] >= 1.887 and A["一位の窓"] >= 2.88 and A["二〇一九年から"] >= 3.02, f"{r4(A['割り引き十二月'])}・{r4(A['一位の窓'])}・{r4(A['二〇一九年から'])}"),
              (f"{n}銘柄", "2. 1ティック不利でも1.787以上", B["割り引き十二月"] >= 1.787, r4(B["割り引き十二月"])),
              (f"{n}銘柄", "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", A["悪い5パーセント"] >= 19_800 and A["マイナスの見込み"] <= 2.75, f"{A['悪い5パーセント']:,.0f}円・{r4(A['マイナスの見込み'], 1)}%"),
              (f"{n}銘柄", "4. 選び方の差の t が3以上", q["t"] >= 3, r4(q["t"]))]
    T, U = pd.DataFrame(o).set_index("形"), pd.DataFrame(one).set_index("銘柄の数")
    T.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    U.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(T.round(2).T.to_string())
    print(U.round(2).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


def noon():
    """備えB：後場の始まり（12時30分）で買う。1時間足の12時台の最初の値段（なければ、後場でいちばん早い値段）"""
    os.makedirs(OUT, exist_ok=True)
    R.load()
    z = np.load(ARG[0])
    none = ~(K.V > 0)
    O, C, D = (z[k].astype(float) for k in "OCD")
    O[~(O > 0) | none | np.load(ARG[2])["err"]], C[~(C > 0) | none] = np.nan, np.nan
    P, gap = np.full(C.shape, np.nan), []
    at = {int(d): i for i, d in enumerate(z["days"])}
    col = {str(c): j for j, c in enumerate(K.CODE)}
    for f in os.listdir(ARG[3]):
        h, j = np.load(os.path.join(ARG[3], f)), col[f[:4]]
        dy, hr = h["t"] // 86400, h["t"] % 86400 / 3600
        ok = h["o"] > 0
        for d in np.unique(dy[ok]):
            i = at.get(int(d))
            if i is None:
                continue
            k = np.flatnonzero(ok & (dy == d))
            a = k[hr[k] >= 12]
            if len(a) and hr[a[0]] < 15.4:
                P[i, j] = h["o"][a[0]]
            b = k[hr[k] < 15.4]
            if len(b) and np.isfinite(C[i, j]) and np.isfinite(O[i, j]):
                gap.append((h["o"][b[0]] / O[i, j] - 1, h["c"][b[-1]] / C[i, j] - 1))
    g = np.abs(np.array(gap))
    print("1時間足と日足の違い（0.5%より大きい日の割合、%）：寄り", r4(100 * (g[:, 0] > .005).mean(), 1), "　引け", r4(100 * (g[:, 1] > .005).mean(), 1), "　日数", len(g))
    B = np.full(C.shape, np.nan)
    B[1:] = (O[1:] + D[1:]) / P[:-1] - 1
    B[np.abs(B) > .5] = np.nan
    use = (W.M >= 192) & (W.M < 215)                                     # 2025年1月〜2026年11月
    o = []
    for n in (10, 5, 3):
        a, b, miss = [], [], 0
        for off in range(HOLD):
            r, s = np.zeros(len(W.DAY)), np.zeros(len(W.DAY))
            for k in K.starts(off):
                if W.DAY[k] < np.datetime64("2024-11-20"):
                    continue
                j = R.pick(k, R.group(k), n, PUT / n)
                d = np.arange(k + 1, min(k + HOLD, len(W.DAY) - 1) + 1)
                r[d], s[d] = np.nan_to_num(W.N[np.ix_(d, j)]).mean(1), np.nan_to_num(B[np.ix_(d, j)]).mean(1)
                miss += int((np.isnan(B[np.ix_(d, j)]) & np.isfinite(W.N[np.ix_(d, j)]) & use[d][:, None]).sum())
            a.append(r)
            b.append(s)
        ma, mb = np.array([month(v) for v in a])[:, 192:215], np.array([month(v) for v in b])[:, 192:215]
        o.append(dict(銘柄の数=n, 引けで買う_一晩=100 * np.mean([v[use].mean() for v in a]), 十二時半で買う_一晩=100 * np.mean([v[use].mean() for v in b]), 引けで買う_安定度=np.median([stab(v) for v in ma]), 十二時半で買う_安定度=np.median([stab(v) for v in mb]), 十二時半の値段がない晩=miss))
    T = pd.DataFrame(o).set_index("銘柄の数")
    T["残る割合"] = T.十二時半で買う_一晩 / T.引けで買う_一晩
    T.round(4).to_csv(os.path.join(OUT, "noon.csv"))
    print(T.round(3).T.to_string())
    print("○" if T.残る割合[10] >= .7 else "×", "備えB：7割以上残る ：", r4(100 * T.残る割合[10], 0) + "%")


if __name__ == "__main__":
    dict(run=run, noon=noon)[CMD]()
