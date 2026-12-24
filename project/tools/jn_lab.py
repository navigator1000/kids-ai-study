#!/usr/bin/env python3
"""海外業者も暗号資産の借り入れも使わない「国内だけの形」（第113部、2026-12-24）。計画書 research/home_only.md。

使い方：python3 -I -u -W ignore project/tools/jn_lab.py check|run|more <spare_lab.py と同じ7つ> <te_lab.py と同じ引数>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "home_only")
CMD, SP, TE = sys.argv[1], sys.argv[2:9], sys.argv[9:]
sys.argv = ["x", "x"] + SP
import spare_lab as C                                                    # noqa: E402
sys.argv = ["x", "x"] + TE
import fx2_lab as F                                                      # noqa: E402

J, T, stab, r4 = C.J, C.T, C.stab, C.r4
CAP, SPOT, KB, KE = 975_000, 675_000, 3, 1
CUT = dict(b=.404, e=.994, s=.54, g=.66, t=.5)
DEC = dict(b=5400.0, e=5347.0)
NAME = dict(b="ドル円", e="ユーロドル", s="S&P500", g="金", t="現物トレンド")
IDX = pd.period_range("2010-01", "2026-11", freq="M")
ALT = None


def spot(mult=1.0):
    """現物3つの月ごとの割合、2010年1月から203か月（s・g は1行を24行に、t は24通り）。t は2015年10月〜2017年12月が BTC だけ（Yahoo の日足）、その前は0"""
    X = J.yen()
    s, g = (X[k].reindex(IDX).to_numpy() for k in ("S&P500（配当込み）", "金（GLD）"))
    q = json.load(open(os.path.join(SP[0], "BTCD.json")))["chart"]["result"][0]
    b = pd.Series(q["indicators"]["quote"][0]["close"], pd.to_datetime(q["timestamp"], unit="s").normalize() + pd.Timedelta(days=1), dtype=float).dropna()
    z = T.sleeve(b[~b.index.duplicated()], mult)
    old = np.nan_to_num(T.mon(z.out - z.fee, "2010-01", "2017-12"))
    old[:69] = 0.0                                                       # 2015年9月まで現金
    t = []
    for h in range(24):
        p = T.book(h, mult)[0]
        t.append(np.r_[old, (T.mon(p["BTC"], "2018-01") + T.mon(p["ETH"], "2018-01")) / 2])
    return dict(s=np.tile(s, (24, 1)), g=np.tile(g, (24, 1)), t=np.array(t))


def legs(mult=1.0):
    """5つの中身の月ごとの円（24×203）"""
    b, e = F.days()
    mb = F.months(F.with_fee(b, "b", .6 * mult)).to_numpy() * KB
    me = F.months(F.with_fee(e, "e", .7 * mult)).to_numpy() * KE
    z = spot(mult)
    out = dict(b=np.tile(mb, (24, 1)), e=np.tile(me, (24, 1)))
    out.update({k: SPOT / 3 * v for k, v in z.items()})
    for v in out.values():
        assert v.shape == (24, 203) and np.isfinite(v).all()
    return out


def shrink(L, cut):
    """2019年からの月の平均を、割り引きの分だけ下げる"""
    return {k: v[:, 108:] - (1 - cut[k]) * v[:, 108:].mean(1, keepdims=True) for k, v in L.items()}


def others():
    """トレンドの決まりを BTC・ETH 以外の銘柄に。24通りの真ん中と、等分"""
    nm = sorted(f[:-4] for f in os.listdir(T.H1) if f.endswith(".npy") and f[:-4] not in T.TWO)
    A = []
    for h in range(0, 24, 3):
        m = []
        for a in nm:
            c = T.bars(a, h)
            if (c <= 0).any() or len(c) < 200:
                raise ValueError(a)
            z = T.sleeve(c)
            v = T.mon((z.out - z.fee).iloc[91:], "2019-01")              # ぶれを測る90日が過ぎてから
            m.append(v)
        A.append(m)
    return nm, np.array(A)


def check():
    L = legs()
    fx = L["b"][0] + L["e"][0]
    x = sum(L[k] for k in "sgt")
    print("国内FX の2つだけ：17年", r4(stab(fx)), "1位と同じ窓", r4(stab(fx[161:])), "　3等分だけ：1位と同じ窓", r4(np.median([stab(v[161:]) for v in x])), "2019年から", r4(np.median([stab(v[108:]) for v in x])))
    print("月の数", len(IDX), "窓の始まり", IDX[161], "2019年の始まり", IDX[108], "　BTC だけの始まり", IDX[69])
    assert abs(stab(fx) - 1.90) < .006 and abs(stab(fx[161:]) - 2.38) < .006


def run():
    os.makedirs(OUT, exist_ok=True)
    nm, A = others()
    ok = np.isfinite(A)
    eq = np.where(ok, A, 0).sum(1) / np.maximum(ok.sum(1), 1)
    per = pd.DataFrame({a: dict(安定度=np.median([stab(A[h, i][ok[h, i]]) for h in range(8)]), 一位の窓=np.median([stab(A[h, i, 53:]) for h in range(8)]) if ok[:, i, 53:].all() else np.nan, 月の数=int(ok[0, i].sum())) for i, a in enumerate(nm)}).T
    per.round(2).to_csv(os.path.join(OUT, "other_coins.csv"))
    e19 = float(np.median([stab(v) for v in eq]))
    print("BTC・ETH 以外の銘柄にトレンドの決まりを当てると（2019年から、8つの区切りの真ん中）\n" + per.round(2).T.to_string())
    print("等分：2019年から", r4(e19), "1位と同じ窓", r4(np.median([stab(v[53:]) for v in eq])), "年ごと（%）", {2019 + j: r4(100 * np.median(eq[:, 12 * j:12 * j + 12].sum(1)), 1) for j in range(8)})
    cut = dict(CUT, t=.5 if e19 >= .5 else .3)
    print("トレンドの割り引き", cut["t"])
    L, L2 = legs(), legs(2.0)
    X = sum(L.values())
    dspot = C.series()[1]
    D = dict(DEC, **{k: SPOT / 3 * dspot[k] for k in "sgt"})
    R = shrink(L, cut)
    Y = sum(R.values())
    hard = np.array([stab(np.r_[v, sum(D.values())]) for v in Y])
    med = lambda f, V: float(np.median([f(v) for v in V]))               # noqa: E731
    w = np.array([stab(v[161:]) for v in X])
    c2 = sum(L2.values())
    fall = lambda v: (np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max()  # noqa: E731
    one = dict(一位の窓=np.median(w), 一位を超えた割合=100 * (w > 1.273).mean(), 二〇一九年から=med(lambda v: stab(v[108:]), X), 二一から二三年=med(lambda v: stab(v[132:168]), X), 二四から二六年=med(lambda v: stab(v[168:]), X), 費用2倍=med(lambda v: stab(v[108:]), c2), 割り引き十二月=float(np.median(hard)), 二〇一〇年から=med(stab, X), 一年の平均円_2019から=X[:, 108:].mean() * 12, 一番深い月末円_2010から=med(fall, X))
    yr = pd.DataFrame({k: np.median(v, 0) for k, v in L.items()}, IDX)
    yr = yr.rename(columns=NAME)
    yr["合計"] = np.median(X, 0)
    yr = yr.groupby(yr.index.year).sum().round(-2)
    yr.to_csv(os.path.join(OUT, "years.csv"))
    print({k: r4(v) if abs(v) < 1000 else f"{v:,.0f}" for k, v in one.items()})
    print("年ごとの円\n" + yr.T.to_string())
    print("月の連れ動き：FX の2つと現物の3つ", r4(np.corrcoef(L["b"][0] + L["e"][0], np.median(sum(L[k] for k in "sgt"), 0))[0, 1]))
    rng = np.random.default_rng(113)
    N = 40000
    i, s = rng.integers(0, 24, N), rng.integers(0, 93, (N, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(N, 12)
    pick = lambda V: V[i[:, None], t].sum(1)                             # noqa: E731
    W = []

    def add(nm, v):
        W.append(dict(世界=nm, 真ん中=np.median(v), 悪い5パーセント=np.quantile(v, .05), マイナスの見込み=100 * (v < 0).mean()))
    add("見たまま", pick(X[:, 108:]))
    add("割り引き", pick(Y))
    add("割り引き、ユーロドルは2023年6月からの弱い強さ（0.381）", pick(sum(shrink(L, dict(cut, e=.381)).values())))
    n = dict(b=F.days()[0].notna().sum() / 203, e=F.days()[1].notna().sum() / 203)
    for k in "besgt":
        z = L[k][:, 108:]
        lost = n[k] * F.FEE[k] * F.PIP[k] * dict(b=KB, e=KE)[k] if k in "be" else 0.0
        add(f"{NAME[k]}が効かない（ほかは割り引き）", pick(Y - R[k] + z - z.mean(1, keepdims=True) - lost))
    W = pd.DataFrame(W)
    W.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    print(W.round(1).to_string())
    # でたらめ：FX は向きをくじで、トレンドは日程をずらす。S&P500 と金はそのまま
    bd, ed = (v.dropna()["2019-01-01":] for v in F.days())
    gb, ge = bd + F.FEE["b"] * F.PIP["b"], ed + F.FEE["e"] * F.PIP["e"]
    mi = {k: IDX[108:].get_indexer(v.index.to_period("M")) for k, v in (("b", bd), ("e", ed))}
    fk = []
    for h in range(0, 24, 2):
        z = T.book(h)[1]
        Q = {a: z[a]["2018-08-20":] for a in T.TWO}
        m = min(len(v) for v in Q.values())
        for sh in rng.integers(60, m - 60, 80):
            v = 0.0
            for a in T.TWO:
                q = Q[a].iloc[-m:]
                o, f, _ = T.trade(np.nan_to_num(np.roll(q.tgt.to_numpy(), sh)), q.r.to_numpy(), T.COST, T.BAND)
                v = v + T.mon(pd.Series(o - f, q.index)) / 2 * SPOT / 3
            v = v + L["s"][0, 108:] + L["g"][0, 108:]
            v = v + np.bincount(mi["b"], KB * (gb.to_numpy() * rng.choice((-1, 1), len(gb)) - F.FEE["b"] * F.PIP["b"]), 95)
            v = v + np.bincount(mi["e"], KE * (ge.to_numpy() * rng.choice((-1, 1), len(ge)) - F.FEE["e"] * F.PIP["e"]), 95)
            fk.append(stab(v))
    f95 = float(np.quantile(fk, .95))
    print("でたらめ", len(fk), "組：真ん中", r4(np.median(fk)), "95%点", r4(f95), "　S&P500 と金だけをその額で持つと", r4(stab(L["s"][0, 108:] + L["g"][0, 108:])))
    pd.DataFrame([one]).round(3).to_csv(os.path.join(OUT, "main.csv"), index=False)
    neg = int((yr.合計 < 0).sum())
    d, dead = W.iloc[1], W.iloc[3:]
    G = [("1. 1位と同じ窓が1.27を超え、8割以上で超える", one["一位の窓"] > 1.273 and one["一位を超えた割合"] >= 80, f"{r4(one['一位の窓'])}・{r4(one['一位を超えた割合'], 0)}%"),
         ("2. 2019年から1.0以上、前半・後半・費用2倍が0.5以上", one["二〇一九年から"] >= 1 and min(one["二一から二三年"], one["二四から二六年"], one["費用2倍"]) >= .5, "・".join(r4(one[k]) for k in ("二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍"))),
         ("3. 割り引き＋12月が1.27以上", one["割り引き十二月"] >= 1.273, r4(one["割り引き十二月"])),
         ("4. 2010年から1.0以上、マイナスの年が2つまで", one["二〇一〇年から"] >= 1 and neg <= 2, f"{r4(one['二〇一〇年から'])}・{neg}"),
         ("5. 割り引いた1年：マイナス10%以下、悪い5%が−5万円より上", d.マイナスの見込み <= 10 and d.悪い5パーセント > -50000, f"{r4(d.マイナスの見込み, 1)}%・{d.悪い5パーセント:,.0f}円"),
         ("6. どれか1つが効かなくなっても、1年の真ん中がプラス", dead.真ん中.min() > 0, f"いちばん低いのは{dead.loc[dead.真ん中.idxmin(), '世界']}で{dead.真ん中.min():,.0f}円"),
         ("7. でたらめの95%点より上", one["二〇一九年から"] > f95, f"{r4(one['二〇一九年から'])} 対 {r4(f95)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


def more():
    """後から足した確かめ：中身を減らした形、割り引きをもっと厳しくした時、2008年のような年"""
    os.makedirs(OUT, exist_ok=True)
    L, L2 = legs(), legs(2.0)
    ds = C.series()[1]
    D = dict(DEC, **{k: SPOT / 3 * ds[k] for k in "sgt"})
    med = lambda V: float(np.median([stab(v) for v in V]))               # noqa: E731

    def strict(cut, w):
        R = shrink(L, cut)
        return med(np.c_[sum(w[k] * R[k] for k in R), np.full(24, sum(w[k] * D[k] for k in D))])
    rows = []
    for nm, w in (("国内だけの形", (1, 1, 1, 1, 1)), ("トレンド抜き（S&P500 と金を33.75万円ずつ）", (1, 1, 1.5, 1.5, 0)), ("FX の2つだけ", (1, 1, 0, 0, 0)), ("ドル円も1万通貨", (1 / 3, 1, 1, 1, 1)),
                  ("合計50万円（FX 1万通貨ずつ・現物20万円）", (1 / 3, 1, 20 / 67.5, 20 / 67.5, 20 / 67.5))):
        w = dict(zip("besgt", w))
        X = sum(w[k] * L[k] for k in L)
        y = pd.Series(np.median(X, 0), IDX)
        fall = np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in X])
        rows.append(dict(形=nm, 一位の窓=med(X[:, 161:]), 二〇一九年から=med(X[:, 108:]), 費用2倍=med(sum(w[k] * L2[k] for k in L2)[:, 108:]), 割り引き十二月=strict(CUT, w), 二〇一〇年から=med(X),
                         マイナスの年=int((y.groupby(y.index.year).sum() < 0).sum()), 一年の平均円=X[:, 108:].mean() * 12, 一番深い月末円=fall))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "simple.csv"))
    print(R.round(2).to_string())
    one = dict.fromkeys("besgt", 1)
    H = pd.Series({n: strict(dict(CUT, **c), one) for n, c in {"元": {}, "ユーロドル0.381": dict(e=.381), "ドル円0.27（往復1.27pips）": dict(b=.27), "両方": dict(e=.381, b=.27),
                                                               "トレンド0.3も": dict(e=.381, b=.27, t=.3), "金0.4も": dict(e=.381, b=.27, t=.3, g=.4)}.items()}, name="割り引き十二月")
    H.round(3).to_csv(os.path.join(OUT, "harder.csv"), index_label="変えた所")
    print(H.round(2).to_dict())
    fx = sum(CUT[k] * L[k][0, 108:].mean() * 12 for k in "be")
    bad = SPOT / 3 * (C.BAD["s"] + C.BAD["g"] + C.BAD["t"])
    pd.DataFrame([dict(現物の増減=bad, FXのもうけ_割り引き=fx, 合計=bad + fx)]).round(-2).to_csv(os.path.join(OUT, "like2008.csv"), index=False)
    print("2008年のような年", round(bad), round(fx), round(bad + fx))


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
