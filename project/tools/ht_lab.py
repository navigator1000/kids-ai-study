#!/usr/bin/env python3
"""3等分の S&P500 と金にも、同じトレンドの決まりを当てる（第112部、2026-12-24）。計画書 research/hold_trend.md。

使い方：python3 -I -u -W ignore project/tools/ht_lab.py check|run <spare_lab.py と同じ引数>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import spare_lab as C                                                    # noqa: E402

J, T, stab, r4 = C.J, C.T, C.stab, C.r4
OUT = os.path.join(HERE, "..", "research", "hold_trend")
FEE = .0005


def timed(nm, adj=True):
    """日足の終値に、9本のまとめを当てた毎日の損益（箱に対する割合、費用を引いた後）と、ただ持った時の毎日の増減"""
    s = J.yahoo(nm, adj)
    x = s.to_numpy()
    r = np.r_[0.0, x[1:] / x[:-1] - 1]
    sig = np.mean([T.one(x, n) for n in T.LEN], 0)
    sd = pd.Series(np.r_[np.nan, np.diff(np.log(x))]).rolling(90).std().to_numpy() * 252 ** .5
    tgt = np.where(np.isfinite(sd), sig * np.minimum(1.0, T.VOL / np.where(sd > 0, sd, np.nan)), 0.0)
    out, fee, act = T.trade(np.nan_to_num(tgt), r, FEE, T.BAND)
    return pd.DataFrame(dict(out=out - fee, r=r, act=act, tgt=tgt), s.index)


def monthly(d, col):
    """毎日の割合を月ごとに掛け合わせる"""
    g = (1 + d[col]).groupby(d.index.to_period("M")).prod() - 1
    return g.iloc[1:]


def yen(m, w, fx):
    """ドルの月の割合 → 円。持っている分（w：月の平均の量）だけ、ドル円の増減を足す"""
    f = fx.pct_change()
    j = pd.concat([m.rename("m"), w.rename("w"), f.rename("f")], axis=1).dropna()
    return (1 + j.m) * (1 + j.w * j.f) - 1


def deep(x):
    u = np.cumsum(np.asarray(x))
    return 100 * (np.maximum.accumulate(np.r_[0, u])[1:] - u).max()


def parts():
    f = J.fx()[0]
    out = {}
    for k, nm in (("s", "SPY"), ("g", "GLD")):
        d = timed(nm)
        w = d.tgt.shift(1).groupby(d.index.to_period("M")).mean()
        out[k] = yen(monthly(d, "out"), w, f)
        out[k + "_act"] = d.act["2005":].sum() / ((d.index[-1] - pd.Timestamp("2005-01-01")).days / 365.25)
    X = J.yen()
    out["S"], out["G"] = X["S&P500（配当込み）"], X["金（GLD）"]
    return out


def check():
    p = parts()
    z, d = C.series()
    x = (z["s"] + z["g"] + z["t"]) / 3
    print("持つだけの3等分", r4(np.median([stab(v[53:]) for v in x])), r4(np.median([stab(v) for v in x])))
    print("1年に売買する日数：S&P500", r4(p["s_act"], 0), "金", r4(p["g_act"], 0), "　トレンドの始まり", p["s"].index[0], p["g"].index[0])


def run():
    os.makedirs(OUT, exist_ok=True)
    p = parts()
    z, dz = C.series()
    keep = {}
    end = lambda v: v[v.index <= "2026-11"]                              # noqa: E731
    mix = {"持つだけ": (1.0, 0.0), "半分ずつ": (.5, .5), "全部トレンド": (0.0, 1.0)}
    rows = []
    for nm, (a, b) in mix.items():
        s = (a * p["S"] + b * p["s"]).dropna()
        g = (a * p["G"] + b * p["g"]).dropna()
        j = pd.concat([s.rename("s"), g.rename("g")], axis=1).dropna()
        old = end(j.sum(axis=1) / 3)["2004-12":]
        c = {}
        for k, v in (("s", s), ("g", g)):
            full, n19 = end(v), J.cut_months(v, "2019-01", "2026-11")
            c[k] = min(1.0, stab(full) / stab(n19))
        S, G = (np.tile(J.cut_months(v, "2019-01", "2026-11").to_numpy(), (24, 1)) for v in (s, g))
        x = (S + G + z["t"]) / 3
        red = lambda v, q: v - (1 - q) * v.mean(1, keepdims=True)        # noqa: E731
        y = (red(S, c["s"]) + red(G, c["g"]) + red(z["t"], C.CUT["t"])) / 3
        dd = (float(s.loc["2026-12"]) + float(g.loc["2026-12"]) + dz["t"]) / 3
        w = [stab(v[53:]) for v in x]
        rows.append(dict(形=nm, 二〇〇四年から=stab(old), 二〇〇四年からの落ち込み=deep(old), 二〇〇八年=100 * old["2008-01":"2008-12"].sum(), 一位の窓=np.median(w), 一位を超えた割合=100 * (np.array(w) > 1.273).mean(), 二〇一九年から=np.median([stab(v) for v in x]), 割り引き十二月=np.median([stab(np.r_[v, dd]) for v in y]), 二〇一九年からの落ち込み=np.median([deep(v) for v in x]), 一年の平均=100 * x.mean() * 12, 割り引き_S=c["s"], 割り引き_金=c["g"], S単独_全部の期間=stab(end(s)), 金単独_全部の期間=stab(end(g))))
        keep[nm] = old.groupby(old.index.year).sum()
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "forms.csv"))
    print(R.round(2).T.to_string())
    Y = (100 * pd.DataFrame(keep)).round(1)
    Y.to_csv(os.path.join(OUT, "years2004.csv"))
    print("暗号資産を0とみなした年ごと（%）\n" + Y.T.to_string())
    d = timed("GSPC_all", False)
    d = d["1928-01-01":"2026-11-30"]
    h, t = monthly(d, "r"), monthly(d, "out")
    L = pd.DataFrame({"持つだけ": h, "トレンド": t})
    q = {k: dict(安定度=stab(v), 落ち込み=100 * (1 - ((1 + v).cumprod() / (1 + v).cumprod().cummax()).min()), 年の増え方=100 * ((1 + v).prod() ** (12 / len(v)) - 1), 一九二八から五九=stab(v[:"1959-12"]), 六〇から九九=stab(v["1960-01":"1999-12"]), 二〇〇〇年から=stab(v["2000-01":])) for k, v in L.items()}
    q = pd.DataFrame(q)
    q.round(3).to_csv(os.path.join(OUT, "sp1928.csv"))
    print("^GSPC 1928年から（ドル、配当なし、現金の利息なし）\n" + q.round(2).to_string())
    b = R.loc[["半分ずつ", "全部トレンド"]].二〇〇四年から.idxmax()
    m = R.loc[b]
    G = [("1. 2004年からの安定度が、持つだけより0.10以上よい", m.二〇〇四年から - R.二〇〇四年から["持つだけ"] >= .1, f"{r4(R.二〇〇四年から['持つだけ'])} → {r4(m.二〇〇四年から)}"),
         ("2. 同じ期間の落ち込みが15%以内", m.二〇〇四年からの落ち込み <= 15, f"{r4(R.二〇〇四年からの落ち込み['持つだけ'], 1)} → {r4(m.二〇〇四年からの落ち込み, 1)}%"),
         ("3. 1位と同じ窓が1.27を超え、8割以上で超える", m.一位の窓 > 1.273 and m.一位を超えた割合 >= 80, f"{r4(m.一位の窓)}・{r4(m.一位を超えた割合, 0)}%"),
         ("4. 割り引き＋12月が1.10以上", m.割り引き十二月 >= 1.1, r4(m.割り引き十二月)),
         ("5. S&P500 を1928年から見て、安定度が持つだけを上回り、落ち込みが半分以下", q.loc["安定度", "トレンド"] > q.loc["安定度", "持つだけ"] and q.loc["落ち込み", "トレンド"] <= q.loc["落ち込み", "持つだけ"] / 2, f"{r4(q.loc['安定度', '持つだけ'])} → {r4(q.loc['安定度', 'トレンド'])}、{r4(q.loc['落ち込み', '持つだけ'], 0)} → {r4(q.loc['落ち込み', 'トレンド'], 0)}%")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print("主役：", b)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
