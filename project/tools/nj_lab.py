#!/usr/bin/env python3
"""100株のふつうの注文だけで、夜の日本株を回す（第136部、2026-12-25）。計画書 research/unit_night.md。

使い方
  python3 -I -W ignore project/tools/nj_lab.py run|steady <kn_lab.py の build の npz> <sv_lab.py の prep の npz> <kw_lab.py の build の npz>
steady は第137部（点数 e。計画書 research/unit_steady.md）
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:3]]
import ks_lab as F                                                       # noqa: E402
R, W, K, stab, r4, month, red, FIVE, HOLD = F.R, F.W, F.K, F.stab, F.r4, F.month, F.red, F.FIVE, F.HOLD
OUT = os.path.join(HERE, "..", "research", "unit_night")
FORMS = {"V1 夜の日本株5銘柄×100株": dict(n=5, cap=1350, s=0.0, g=0.0, t=0.0), "V2 3銘柄×100株＋S&P500・金": dict(n=3, cap=1500, s=.5, g=.5, t=0.0)}


def unit(off, n, cap, group=None, book=None):
    """100株ずつ。円の成績、1ティックの円、選んだ銘柄と値段の範囲の平均の差（割合）、使ったお金"""
    D = len(W.DAY)
    r, t, d_, used = np.zeros(D), np.zeros(D), np.zeros(D), []
    for k in K.starts(off):
        P = (group or R.group)(k)
        P = P[W.YEN[k - 1, P] <= cap]
        if len(P) < n:
            continue
        j = R.pick(k, P, n)
        if book is not None:
            book.append((k, j))
        d = np.arange(k + 1, min(k + HOLD, D - 1) + 1)
        z, y = W.N[np.ix_(d, j)], R.LAST[np.ix_(d - 1, j)] * 100
        r[d], t[d] = (np.nan_to_num(z) * y).sum(1), np.where(np.isfinite(z), W.TK[np.ix_(d, j)] * y, 0).sum(1)
        d_[d] = np.nan_to_num(z).mean(1) - np.nan_to_num(W.N[np.ix_(d, P)]).mean(1)
        used.append((W.YEN[k - 1, j] * 100).sum())
    return r, t, d_, used


def total(H, q, n, cut, dr, dead=None):
    """ks_lab.home と同じ数え方で、現物の割り方だけを替える。dead：夜の日本株の1か月の平均をこの円にする"""
    i, j = np.arange(120) % 24, np.arange(120) % HOLD
    c5, dec = dict(zip(FIVE, H["cut"])), dict(zip(FIVE, H["dec"]))
    ww = dict(b=1, e=1, s=q["s"], g=q["g"], t=q["t"])
    L = {k: v * H[k][i][:, 108:] for k, v in ww.items() if v}
    m = n[j]
    x = sum(L.values()) + m[:, 120:215]
    y = sum(red(v, c5[k]) for k, v in L.items())
    y = y + (red(m[:, 120:215], cut) if dead is None else m[:, 120:215] - m[:, 120:215].mean(1, keepdims=True) + dead)
    dd = sum(ww[k] * dec[k] for k in ww) + m[:, 215]
    a = y[dr[0][:, None], dr[1]].sum(1)
    f = np.maximum.accumulate(np.maximum(np.cumsum(x, 1), 0), 1) - np.cumsum(x, 1)
    return dict(一位の窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 二一から二三年=np.median([stab(v[24:60]) for v in x]), 二四から二六年=np.median([stab(v[60:]) for v in x]),
                割り引き十二月=np.median([stab(np.r_[v, e]) for v, e in zip(y, dd)]), 割り引き一年=np.median(a), 悪い5パーセント=np.quantile(a, .05), マイナスの見込み=100 * (a < 0).mean(), 一番深い月末=np.median(f.max(1)))


def run():
    os.makedirs(OUT, exist_ok=True)
    R.load()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    A = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))]
    G, one = [], []
    for nm, q in FORMS.items():
        Z = [unit(o, q["n"], q["cap"]) for o in range(HOLD)]
        m, tk, df = (np.mean([v[i] for v in Z], 0) for i in range(3))
        d1 = Z[0][2][on]
        t = d1.mean() / d1.std(ddof=1) * len(d1) ** .5
        cut = {f: float(np.clip((m - f * tk)[old].mean() / (m - f * tk)[on].mean(), 0, 1)) if (m - f * tk)[on].mean() > 0 else 0.0 for f in (0, 1)}
        Y = {f: np.array([month(r - f * t_) for r, t_, *_ in Z]) for f in (0, 1)}
        a, b = total(H, q, Y[0], cut[0], dr), total(H, q, Y[1], cut[1], dr)
        c, e = total(H, q, Y[0], 1, dr, 0.0), total(H, q, Y[0], 1, dr, -tk[on].sum() / 95)
        A += [dict(形=nm, **a), dict(形=nm + "、1ティック不利", **b), dict(形=nm + "、夜が効かない", **c), dict(形=nm + "、夜が効かず1ティックも払う", **e)]
        p, p1 = (pd.DataFrame([K.five(v) for v in Y[f]]).median() for f in (0, 1))
        cnt = [int((W.YEN[k - 1, R.group(k)] <= q["cap"]).sum()) for k in K.starts(0)]
        used = np.median(np.concatenate([v[3] for v in Z]))
        one.append(dict(形=nm, 範囲の銘柄の数_少ない時=min(cnt), 範囲の銘柄の数_今=cnt[-1], 使うお金=used, 一年の円=p.一年の平均 / 100, 一位の窓=p.一位の窓, 二〇一九年から=p.二〇一九年から, 二〇一〇から一八年=p.二〇一〇から一八年, 一ティック不利=p1.二〇一九年から, 選び方のt=t, 割り引き=cut[0], いちばん悪い晩=min(np.median([v[0] for v in Z], 0))))
        G += [(nm[:2], "1. 1.887以上・窓2.88以上・2019年から3.02以上", a["割り引き十二月"] >= 1.887 and a["一位の窓"] >= 2.88 and a["二〇一九年から"] >= 3.02, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}・{r4(a['二〇一九年から'])}"),
              (nm[:2], "2. 1ティック不利でも1.787以上", b["割り引き十二月"] >= 1.787, r4(b["割り引き十二月"])),
              (nm[:2], "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", a["悪い5パーセント"] >= 19_800 and a["マイナスの見込み"] <= 2.75, f"{a['悪い5パーセント']:,.0f}円・{r4(a['マイナスの見込み'], 1)}%"),
              (nm[:2], "4. 夜が効かなくなっても、真ん中がプラス・マイナス30%以下", c["割り引き一年"] > 0 and c["マイナスの見込み"] <= 30, f"{c['割り引き一年']:,.0f}円・{r4(c['マイナスの見込み'], 1)}%"),
              (nm[:2], "5. 選び方の差の t が3以上", t >= 3, r4(t))]
    T, U = pd.DataFrame(A).set_index("形"), pd.DataFrame(one).set_index("形")
    T.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    U.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(U.round(2).T.to_string())
    print(T.round(2).to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


def steady():
    """第137部：点数 e（夜の平均 ÷ ばらつき）で選ぶ"""
    sys.argv = ["x", "run", *ARG[:3]]
    import nc_lab as S9
    assert S9.W is W and S9.R is R
    out = os.path.join(HERE, "..", "research", "unit_steady")
    os.makedirs(out, exist_ok=True)
    S9.load()
    H, dr = np.load(ARG[1]), F.draws()
    on, old = (W.M >= 120) & (W.M < 215), (W.M >= 19) & (W.M < 120)
    base = {"V1": .88, "V2": .93}                                        # 第136部（点数 a）の割り引き。これより甘くしない
    A, one, G, yrs = [dict(形="いまの1位（国内だけの形）", **F.home(H, dr=dr))], [], [], {}
    for nm0, q in FORMS.items():
        nm = nm0.replace(nm0[:2], nm0[:2] + "e", 1)
        S9.use("e")
        bk = []
        Z = [unit(o, q["n"], q["cap"], book=bk) for o in range(HOLD)]
        m, tk, df = (np.mean([v[i] for v in Z], 0) for i in range(3))
        d1 = Z[0][2][on]
        t = d1.mean() / d1.std(ddof=1) * len(d1) ** .5
        own = {f: float(np.clip((m - f * tk)[old].mean() / (m - f * tk)[on].mean(), 0, 1)) if (m - f * tk)[on].mean() > 0 else 0.0 for f in (0, .3, 1)}
        cut = {f: min(v, base[nm0[:2]]) for f, v in own.items()}
        Y = {f: np.array([month(r - f * t_) for r, t_, *_ in Z]) for f in (0, .3, 1)}
        a, b3, b = (total(H, q, Y[f], cut[f], dr) for f in (0, .3, 1))
        c = total(H, q, Y[0], 1, dr, 0.0)
        A += [dict(形=nm, **a), dict(形=nm + "、0.3ティック不利", **b3), dict(形=nm + "、1ティック不利", **b), dict(形=nm + "、夜が効かない", **c)]
        p, p1 = (pd.DataFrame([K.five(v) for v in Y[f]]).median() for f in (0, 1))
        U = [unit(o, q["n"], q["cap"], group=S9.A.group(S9.A.DEEP)) for o in range(HOLD)]
        u0, u1 = (pd.DataFrame([K.five(month(r - f * t_)) for r, t_, *_ in U]).median() for f in (0, 1))
        big = np.concatenate([K.back(k, "V", 60, 50)[j] for k, j in bk if W.M[k] >= 120])
        put = np.median(np.concatenate([v[3] for v in Z])) / q["n"]
        yrs[nm] = [np.median([v[12 * k:12 * k + 12].sum() for v in Y[0]]) for k in range(1, 18)]
        one.append(dict(形=nm, 使うお金=put * q["n"], 一年の円=p.一年の平均 / 100, 一位の窓=p.一位の窓, 二〇一九年から=p.二〇一九年から, 二〇一〇から一八年=p.二〇一〇から一八年, 一ティック不利=p1.二〇一九年から, 選び方のt=t, 割り引き=own[0], いちばん悪い晩=min(np.median([v[0] for v in Z], 0)),
                        見ていない範囲=u0.二〇一九年から, 見ていない範囲_一ティック不利=u1.二〇一九年から, 売買代金の真ん中=np.median(big), 売買代金の下から一割=np.quantile(big, .1), 注文の何倍=np.median(big) / put))
        G += [(nm[:3], "1. 1.887以上・窓2.88以上・2019年から3.02以上", a["割り引き十二月"] >= 1.887 and a["一位の窓"] >= 2.88 and a["二〇一九年から"] >= 3.02, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}・{r4(a['二〇一九年から'])}"),
              (nm[:3], "2. 1ティック不利でも1.787以上", b["割り引き十二月"] >= 1.787, r4(b["割り引き十二月"])),
              (nm[:3], "3. 悪い5%が＋2.0万円以上・マイナス2.7%以下", a["悪い5パーセント"] >= 19_800 and a["マイナスの見込み"] <= 2.75, f"{a['悪い5パーセント']:,.0f}円・{r4(a['マイナスの見込み'], 1)}%"),
              (nm[:3], "4. 夜が効かなくなっても、真ん中がプラス・マイナス30%以下", c["割り引き一年"] > 0 and c["マイナスの見込み"] <= 30, f"{c['割り引き一年']:,.0f}円・{r4(c['マイナスの見込み'], 1)}%"),
              (nm[:3], "5. 見ていない2001〜3000位でも、1ティック不利で1.0以上", u1.二〇一九年から >= 1, f"{r4(u1.二〇一九年から)}（費用ゼロは{r4(u0.二〇一九年から)}）"),
              (nm[:3], "6. 売買代金の真ん中が、注文の200倍以上", np.median(big) / put >= 200, f"{np.median(big) / put:,.0f}倍（下から1割は{np.quantile(big, .1) / put:,.0f}倍）"),
              (nm[:3], "7. いまの1位の候補を超える：2.32以上・窓3.38以上", a["割り引き十二月"] >= 2.32 and round(a["一位の窓"], 2) >= 3.38, f"{r4(a['割り引き十二月'])}・{r4(a['一位の窓'])}")]
        pd.DataFrame([dict(日=str(W.DAY[k]), 銘柄="・".join(f"{K.CODE[x]} {K.NAME[x]}（{W.YEN[k - 1, x]:,.0f}円）" for x in j)) for k, j in sorted(bk, key=lambda v: v[0])[-40:]]).to_csv(os.path.join(out, f"picks_{nm[:3]}.csv"), index=False)
    T, U = pd.DataFrame(A).set_index("形"), pd.DataFrame(one).set_index("形")
    T.round(3).to_csv(os.path.join(out, "with_home.csv"))
    U.round(3).to_csv(os.path.join(out, "forms.csv"))
    print(U.round(2).T.to_string())
    print(T.round(2).to_string())
    Q = pd.DataFrame(yrs, index=range(2010, 2027)).round(-2)
    Q.to_csv(os.path.join(out, "years.csv"), index_label="年")
    print("年ごとの円（夜の日本株だけ）\n" + Q.astype(int).T.to_string())
    pd.DataFrame(G, columns=["形", "線", "通ったか", "数字"]).to_csv(os.path.join(out, "lines.csv"), index=False)
    for g in G:
        print("○" if g[2] else "×", g[0], g[1], "：", g[3])


if __name__ == "__main__":
    dict(run=run, steady=steady)[CMD]()
