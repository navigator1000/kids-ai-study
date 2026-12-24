#!/usr/bin/env python3
"""国内FX の口座1つだけの2つ一緒（第109部、2026-12-24）。計画書 research/fx_two.md。

使い方：python3 -I -u -W ignore project/tools/fx2_lab.py check|run <te_lab.py と同じ引数>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "fx_two")
CMD = sys.argv[1]
import fg_lab as FG                                                      # noqa: E402

YEN, r4 = 161.53, FG.r4
FEE = dict(b=.6, e=.7)                                                   # 往復の pips
PIP = dict(b=100.0, e=YEN)                                               # 1万通貨の1pips が何円か
MARGIN = dict(b=68_000, e=86_000)                                        # 1万通貨に入る直前に要る残高（証拠金と、その間に1%動いた時の損）


def stab(x):
    x = np.asarray(x, float)
    assert np.isfinite(x).all() and len(x) > 2
    return x.mean() / x.std(ddof=1) * 12 ** .5


def days():
    """日ごとの円（1万通貨、費用を引いた後）と、その日に取引したか。2010年から"""
    D = FG.data()[5]
    return D.b / 3, D.e


def months(s):
    return s.dropna().groupby(s.dropna().index.to_period("M")).sum().reindex(pd.period_range("2010-01", "2026-11", freq="M"), fill_value=0.0)


def with_fee(s, k, fee):
    return s - (fee - FEE[k]) * PIP[k]


def check():
    b, e = days()
    z = np.load(os.environ.get("LEGS", "")) if os.environ.get("LEGS") else None
    mb, me = months(b), months(e)
    if z is not None:
        d = max(np.abs(mb["2017-01":].to_numpy() * 3 - z["b"]).max(), np.abs(me["2017-01":].to_numpy() - z["e"]).max())
        print("2017年からの月ごとの円が第99部と同じか：いちばん大きい違い", round(d, 6), "円")
        assert d < 1e-6
    n = lambda s, a: int(s.dropna()[a:].shape[0])                        # noqa: E731
    print("取引の数 2017年から：仲値", n(b, "2017-01-01"), "ユーロドル", n(e, "2017-01-01"), "　2010〜2016年：", n(b, "2010") - n(b, "2017-01-01"), n(e, "2010") - n(e, "2017-01-01"), "　2019年から：", n(b, "2019-01-01"), n(e, "2019-01-01"))


def worlds(mb, me, kb, ke, qb, qe, N=40000, L=12, dead=(), seed=109):
    """2010年からの月を3か月ずつつないだ L か月。qb・qe：平均の割り引き。dead：効かなくなった手法（平均が費用の分だけのマイナス）"""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, len(mb) - 2, (N, L // 3))
    t = (s[:, :, None] + np.arange(3)).reshape(N, L)
    out = 0.0
    for k, v, z, q in (("b", mb.to_numpy() * kb, kb, qb), ("e", me.to_numpy() * ke, ke, qe)):
        n = CNT[k]
        out = out + (v[t] - v.mean() - n * FEE[k] * PIP[k] * z if k in dead else v[t] - (1 - q) * v.mean())
    return out


def hold(b, e, kb, ke, cap):
    """どの営業日に始めても、1年のあいだ続けられたか（入る直前に要る残高を下回らない）と、1年後の円"""
    D = pd.concat([b.rename("b"), e.rename("e")], axis=1).sort_index()
    x, y = D.b.to_numpy() * kb, D.e.to_numpy() * ke
    vb, ve = np.nan_to_num(x), np.nan_to_num(y)
    q = np.r_[0.0, np.cumsum(vb + ve)]
    lo = np.minimum(np.where(np.isfinite(x), q[:-1] - MARGIN["b"] * kb, np.inf), np.where(np.isfinite(y), q[:-1] + vb - MARGIN["e"] * ke, np.inf))
    last = np.searchsorted(D.index, D.index + pd.DateOffset(years=1))
    n = int((D.index + pd.DateOffset(years=1) <= D.index[-1]).sum())
    ok = np.array([cap + lo[i:last[i]].min() - q[i] >= 0 for i in range(n)])
    return ok, np.array([q[last[i]] - q[i] for i in range(n)])


def run():
    global CNT
    os.makedirs(OUT, exist_ok=True)
    b, e = days()
    mb, me = months(b), months(e)
    CNT = dict(b=b.notna().sum() / 203, e=e.notna().sum() / 203)
    cut = dict(b=FG.HC.cut_b(.6), e=.994)
    rows = []
    for nm, kb, ke in (("ドル円3万＋ユーロドル2万", 3, 2), ("1万ずつ", 1, 1), ("ドル円3万だけ", 3, 0), ("ユーロドル2万だけ", 0, 2)):
        for lab, fb, fe in (("置き値（0.6・0.7pips）", .6, .7), ("どちらも1.0pips", 1.0, 1.0), ("費用2倍（1.2・1.4pips）", 1.2, 1.4)):
            m = months(with_fee(b, "b", fb)) * kb + months(with_fee(e, "e", fe)) * ke
            y = m.groupby(m.index.year).sum()
            c = m.cumsum()
            rows.append(dict(量=nm, 費用=lab, 全部17年=stab(m), 二〇一〇から一六年=stab(m[:"2016-12"]), 二〇一九年から=stab(m["2019-01":]), 一位と同じ窓=stab(m["2023-06":]), 一年の平均円=round(m.mean() * 12, -2), マイナスの年=int((y < 0).sum()), 一番悪い年=round(y.min(), -2), 月末の一番深い落ち込み=round((c.cummax().clip(lower=0) - c).max(), -2)))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(R.round(2).to_string())
    Y = pd.DataFrame({"ドル円3万": mb * 3, "ユーロドル2万": me * 2})
    Y["合計"] = Y.sum(axis=1)
    y = Y.groupby(Y.index.year).sum().round(-2)
    y.to_csv(os.path.join(OUT, "years.csv"))
    print(y.T.to_string())
    print("2つの月ごとの連れ動き", r4(np.corrcoef(mb, me)[0, 1]), "　1か月の取引", {k: r4(v, 1) for k, v in CNT.items()}, "　割り引き", {k: r4(v, 3) for k, v in cut.items()})
    # でたらめ：毎回、売りと買いをくじで
    rng = np.random.default_rng(1090)
    bd, ed = b.dropna(), e.dropna()
    gb, ge = bd + FEE["b"] * PIP["b"], ed + FEE["e"] * PIP["e"]
    mi = {k: pd.Index(pd.period_range("2010-01", "2026-11", freq="M")).get_indexer(v.index.to_period("M")) for k, v in (("b", bd), ("e", ed))}
    f = []
    for _ in range(1000):
        x = np.bincount(mi["b"], 3 * (gb.to_numpy() * rng.choice((-1, 1), len(gb)) - FEE["b"] * PIP["b"]), 203) + np.bincount(mi["e"], 2 * (ge.to_numpy() * rng.choice((-1, 1), len(ge)) - FEE["e"] * PIP["e"]), 203)
        f.append(stab(x))
    f95 = float(np.quantile(f, .95))
    W = []
    for nm, dead, qb, qe in (("見たまま", (), 1.0, 1.0), ("割り引き", (), cut["b"], cut["e"]), ("ドル円が効かない（ユーロドルは割り引き）", ("b",), cut["b"], cut["e"]), ("ユーロドルが効かない（ドル円は割り引き）", ("e",), cut["b"], cut["e"]), ("どちらも効かない", ("b", "e"), 1.0, 1.0)):
        for lab, kb, ke in (("3万＋2万", 3, 2), ("1万ずつ", 1, 1)):
            v = worlds(mb, me, kb, ke, qb, qe, dead=dead).sum(1)
            W.append(dict(世界=nm, 量=lab, 真ん中=round(np.median(v), -2), 悪い5パーセント=round(np.quantile(v, .05), -2), マイナスの見込み=100 * (v < 0).mean()))
    W = pd.DataFrame(W)
    W.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    print(W.round(1).to_string())
    H = []
    for lab, kb, ke, cap in (("1万ずつ、30万円", 1, 1, 300_000), ("1万ずつ、20万円", 1, 1, 200_000), ("3万＋2万、97.5万円", 3, 2, 975_000), ("3万＋2万、50万円", 3, 2, 500_000)):
        ok, z = hold(b, e, kb, ke, cap)
        H.append(dict(量=lab, 続けられた=100 * ok.mean(), 一年でマイナス=100 * (z < 0).mean(), 真ん中=round(np.median(z), -2), 一番悪い一年=round(z.min(), -2), 始めた日の数=len(z)))
    H = pd.DataFrame(H)
    H.round(2).to_csv(os.path.join(OUT, "start_any_day.csv"), index=False)
    print(H.round(1).to_string())
    # やめる線（月末だけ、割り引いた世界の3年で、まちがってやめる割合が10%以下になる一番浅い額）
    U = FG.U
    L3 = {}
    for lab, kb, ke, step in (("3万＋2万", 3, 2, 1000), ("1万ずつ", 1, 1, 1000)):
        g = worlds(mb, me, kb, ke, cut["b"], cut["e"], L=36)
        d = worlds(mb, me, kb, ke, 1, 1, L=36, dead=("b", "e"))
        x = U.line(g, step)
        L3[lab] = dict(やめる線=x, 効かなくなって2年で気づく=100 * U.hit(d, x, 24), 三年で気づく=100 * U.hit(d, x, 36))
    L3 = pd.DataFrame(L3).T
    L3.round(1).to_csv(os.path.join(OUT, "stop.csv"))
    print(L3.round(1).to_string())
    m, one, wide = R.iloc[0], H.iloc[0], R.iloc[1]
    q = W[(W.量 == "3万＋2万")].set_index("世界").真ん中
    G = [("1. 17年全部で1.0以上、2010〜2016年だけでも0.5以上", m.全部17年 >= 1 and m.二〇一〇から一六年 >= .5, f"{r4(m.全部17年)}・{r4(m.二〇一〇から一六年)}"),
         ("2. マイナスの年が4つまで", m.マイナスの年 <= 4, f"{m.マイナスの年}"),
         ("3. どちらも往復1.0pips でも、17年で0.7以上", wide.全部17年 >= .7, r4(wide.全部17年)),
         ("4. 30万円で1万通貨ずつ：99%以上続けられ、1年のマイナスが20%以下", one.続けられた >= 99 and one.一年でマイナス <= 20, f"{r4(one.続けられた, 1)}%・{r4(one.一年でマイナス, 1)}%"),
         ("5. 片方が効かなくなっても、1年の真ん中がプラス", min(q.iloc[2], q.iloc[3]) > 0, f"ドル円が止まる{q.iloc[2]:,.0f}円・ユーロドルが止まる{q.iloc[3]:,.0f}円"),
         ("6. でたらめ1,000回の95%点より上", m.全部17年 > f95, f"{r4(m.全部17年)} 対 {r4(f95)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
