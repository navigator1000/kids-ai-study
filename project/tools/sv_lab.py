#!/usr/bin/env python3
"""「国内だけの形」に国内の暗号資産レバレッジの2つを足した7つ一緒（第115部、2026-12-25）。計画書 research/seven.md。

使い方
  python3 -I -u -W ignore project/tools/sv_lab.py prep <作る npz> <jn_lab.py と同じ引数>          国内だけの形の5つの中身（費用1倍・2倍）と、でたらめ
  python3 -I -u -W ignore project/tools/sv_lab.py check|run <prep の npz> <tw_lab.py と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "seven")
CMD, NPZ, REST = sys.argv[1], sys.argv[2], sys.argv[3:]
CAP, SPOT, BOX = 975_000, 675_000, 300_000                               # SPOT：今の形の現物、BOX：暗号資産の口座
NOW = dict(割り引き十二月=1.787, 一位の窓=2.88, 二〇一九年から=3.022)     # いまの1位（第113部）
FIVE, NF = "besgt", 40
AFW = {"7つ一緒（暗号資産30万円・現物37.5万円）": (1, 1, 375 / 675, 375 / 675, 375 / 675, 1, 1), "いまの1位（国内だけの形）": (1, 1, 1, 1, 1, 0, 0),
       "オススメの形だけ足す": (1, 1, 375 / 675, 375 / 675, 375 / 675, 1, 0), "荒れた日の買い指値だけ足す": (1, 1, 375 / 675, 375 / 675, 375 / 675, 0, 1),
       "7つ一緒から現物トレンドを抜く（S&P500 と金を18.75万円ずつ）": (1, 1, 1.5 * 375 / 675, 1.5 * 375 / 675, 0, 1, 1)}


def prep():
    sys.argv = ["x", "x", *REST]
    import jn_lab as Q                                                   # noqa: E402
    L, L2 = Q.legs(), Q.legs(2.0)
    d = Q.C.series()[1]
    D = dict(Q.DEC, **{k: SPOT / 3 * d[k] for k in "sgt"})
    # でたらめ：FX は向きをくじで、トレンドは日程をずらす（第113部と同じ作り方）。FX と現物を別々に取っておく
    F, T, C = Q.F, Q.T, Q.C
    rng = np.random.default_rng(115)
    bd, ed = (v.dropna()["2019-01-01":] for v in F.days())
    gb, ge = bd + F.FEE["b"] * F.PIP["b"], ed + F.FEE["e"] * F.PIP["e"]
    mi = {k: Q.IDX[108:].get_indexer(v.index.to_period("M")) for k, v in (("b", bd), ("e", ed))}
    fx, tr = [], []
    for h in range(12):
        z = T.book(h)[1]
        P = {a: z[a]["2018-08-20":] for a in T.TWO}
        m = min(len(v) for v in P.values())
        for sh in rng.integers(60, m - 60, NF):
            v = 0.0
            for a in T.TWO:
                q = P[a].iloc[-m:]
                o, f, _ = T.trade(np.nan_to_num(np.roll(q.tgt.to_numpy(), sh)), q.r.to_numpy(), T.COST, T.BAND)
                v = v + T.mon(pd.Series(o - f, q.index)) / 2 * SPOT / 3
            tr.append(v)
            fx.append(np.bincount(mi["b"], Q.KB * (gb.to_numpy() * rng.choice((-1, 1), len(gb)) - F.FEE["b"] * F.PIP["b"]), 95)
                      + np.bincount(mi["e"], Q.KE * (ge.to_numpy() * rng.choice((-1, 1), len(ge)) - F.FEE["e"] * F.PIP["e"]), 95))
    np.savez_compressed(NPZ, **L, **{k + "2": v for k, v in L2.items()}, dec=[D[k] for k in FIVE], cut=[Q.CUT[k] for k in FIVE], fx=np.array(fx), tr=np.array(tr), c08=[C.BAD[k] for k in "sgt"])
    print("できた：", NPZ, {k: v.shape for k, v in L.items()}, "12月", {k: round(v) for k, v in D.items()})


def ready():
    global T, OH, stab, r4, Z
    sys.argv = ["x", "x", *REST]
    import tw_lab as T                                                   # noqa: E402
    OH, Z = T.OH, dict(np.load(NPZ))
    T.ready()
    stab, r4 = OH.stab, OH.r4


def crypto(h, unit, box, fakes=0):
    """a と f の月の円（12通り×95か月）。unit：1R＝1%とみなす資金、box：口座に入れるお金"""
    T.CAP, T.LEV, OH.NFK = unit, 2 * .95 * box / unit, 0
    rows, keep, _ = T.one(h)
    JX, F = OH.JX, OH.F
    B = JX.Book(h, JX.HOME, rest=True)
    y = np.arange(24, 119) // 12
    out = []
    for r in range(12):
        pa, pf, _, dec, _ = keep[r]
        da = unit * 2 * OH.HC.DEC["a"] / 100
        Rf = unit * 2 * B.past(r) / 100 / F["v"][h, r]
        ca = unit * 2 * (JX.mon(B.trades(r)) - JX.mon(B.trades(r, 2.0)))[24:] / 100
        cf = ((F["x"] - F["x2"])[h, r] * Rf[np.arange(119) // 12])[24:]
        out.append(dict(a=pa, f=pf, a2=pa - ca, f2=pf - cf, da=da, df=dec - da, 減=rows[r]["上限で減らした注文"], 無=rows[r]["置けなかった注文"], 窓=rows[r]["本当の量の窓"], 割=rows[r]["本当の量_割り引き十二月"]))
    fk, rng, Rs = [], np.random.default_rng(1150 + h), [t for _, _, t in B.S.values()]
    for w in range(fakes):
        x, past = np.zeros(119), np.zeros((10, 24))
        for t in Rs:
            for k in range(2, 10):
                j = int(rng.integers(len(JX.ST)))
                x[12 * k:12 * k + 12] += t[j, 12 * k:min(12 * k + 12, 119)]
                g = t[j, max(11, 12 * k - 24):12 * k]
                past[k, -len(g):] += g
        s = np.array([np.nan, np.nan] + [past[k][-min(24, 12 * k - 11):].std(ddof=1) for k in range(2, 10)])
        fk.append(unit * 2 / 100 * (x + F["f"][h, w] * (s / F["fv"][h, w])[np.arange(119) // 12])[24:])
    return out, np.array(fk)


def job(h):
    return crypto(h, CAP / 2, BOX, NF)


def check():
    ready()
    # 国内だけの形に戻るか
    X = sum(Z[k] for k in FIVE)
    S = sum(red(Z[k][:, 108:], c) for k, c in zip(FIVE, Z["cut"]))
    got = [np.median([stab(v[161:]) for v in X]), np.median([stab(v[108:]) for v in X]), np.median([stab(np.r_[v, Z["dec"].sum()]) for v in S])]
    print("国内だけの形：", [r4(v, 3) for v in got], "（2.88・3.022・1.787）")
    assert abs(got[0] - 2.88) < .006 and abs(got[1] - 3.022) < .001 and abs(got[2] - 1.787) < .001
    w = pd.read_csv(os.path.join(HERE, "..", "research", "crypto_two", "ways.csv")).query("始まり==0")
    o = crypto(0, CAP, CAP)[0]
    d = max(np.abs([q["窓"] for q in o] - w["本当の量の窓"]).max(), np.abs([q["割"] for q in o] - w["本当の量_割り引き十二月"]).max())
    print("第103部の本当の量（朝9時・夜9時の12通り）との違い", r4(d, 5))
    assert d < 1e-4


red = lambda v, q: v - (1 - q) * v.mean(-1, keepdims=True)               # noqa: E731


def run():
    os.makedirs(OUT, exist_ok=True)
    ready()
    with mp.get_context("fork").Pool(4) as p:
        V = p.map(job, range(12), 1)
    K = [q for v in V for q in v[0]]
    i24 = np.array([h + 12 * (r % 2) for h in range(12) for r in range(12)])
    A = {k: np.stack([q[k] for q in K]) for k in ("a", "f", "a2", "f2")}
    L1 = [Z[k][i24][:, 108:] for k in FIVE] + [A["a"], A["f"]]
    L2 = [Z[k + "2"][i24][:, 108:] for k in FIVE] + [A["a2"], A["f2"]]
    cut = [*Z["cut"], OH.Q._G["G"]["cut"]["a"], float(OH.F["cut"])]
    dec = [np.full(144, v) for v in Z["dec"]] + [np.array([q["da"] for q in K]), np.array([q["df"] for q in K])]
    print("割り引き", [r4(v, 3) for v in cut], "12月の円", [round(np.median(v)) for v in dec], "　上限で減らした注文", r4(np.median([q["減"] for q in K]), 1), "%　置けなかった", r4(np.median([q["無"] for q in K]), 1), "%")
    med = lambda V_: float(np.median([stab(v) for v in V_]))             # noqa: E731
    mix = lambda w, L: sum(a * b for a, b in zip(w, L))                  # noqa: E731

    def strict(w, c=cut):
        return np.array([stab(np.r_[v, d]) for v, d in zip(mix(w, [red(x, q) for x, q in zip(L1, c)]), mix(w, dec))])
    rng = np.random.default_rng(115)
    i, s = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(40000, 12)
    rows = []
    for nm, w in AFW.items():
        x, x2, y = mix(w, L1), mix(w, L2), mix(w, [red(v, q) for v, q in zip(L1, cut)])
        u, u0, st = y[i[:, None], t].sum(1), x[i[:, None], t].sum(1), strict(w)
        fall = np.median([(np.maximum.accumulate(np.r_[0, np.cumsum(v)])[1:] - np.cumsum(v)).max() for v in x])
        rows.append(dict(形=nm, 一位の窓=med(x[:, 53:]), 二〇一九年から=med(x), 二一から二三年=med(x[:, 24:60]), 二四から二六年=med(x[:, 60:]), 費用2倍=med(x2), 割り引き十二月=np.median(st), 一位を超えた割合=100 * (st > NOW["割り引き十二月"]).mean(),
                         指値も半分=np.median(strict(w, cut[:-1] + [.5])), 見たまま一年=np.median(u0), 割り引き一年=np.median(u), 悪い5パーセント=np.quantile(u, .05), マイナスの見込み=100 * (u < 0).mean(), 一番深い月末=fall))
    R = pd.DataFrame(rows).set_index("形")
    R.round(3).to_csv(os.path.join(OUT, "sets.csv"))
    print(R.round(2).T.to_string())
    w = AFW["7つ一緒（暗号資産30万円・現物37.5万円）"]
    names = ("ドル円", "ユーロドル", "S&P500", "金", "現物トレンド", "オススメの形", "荒れた日の買い指値")
    J = pd.DataFrame({n: np.median(a * x, 0) for n, a, x in zip(names, w, L1)}, pd.period_range("2019-01", "2026-11", freq="M"))
    J["合計"] = np.median(mix(w, L1), 0)
    yr = J.groupby(J.index.year).sum().round(-2)
    yr.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print("年ごとの円\n" + yr.T.to_string())
    c = np.corrcoef([np.median(mix(w[:5], L1[:5]), 0), np.median(A["a"], 0), np.median(A["f"], 0), np.median(L1[4], 0)])
    print("月の連れ動き：国内だけの形とオススメの形", r4(c[0, 1]), "・買い指値", r4(c[0, 2]), "、現物トレンドとオススメの形", r4(c[3, 1]))
    fk = np.concatenate([v[1] for v in V])
    fake = [stab(a + b + 375 / 675 * (v + Z["s"][0, 108:] + Z["g"][0, 108:])) for a, b, v in zip(Z["fx"], fk, Z["tr"])]
    f95 = float(np.quantile(fake, .95))
    m, n = R.iloc[0], R.iloc[1]
    print("でたらめ", len(fake), "組の95%点", r4(f95), "　2008年のような年（円）", round(sum(q * 125_000 for q in Z["c08"])))
    G = [("1. 割り引き＋12月が1.89以上で、8割以上が1.787を超える", m.割り引き十二月 >= 1.887 and m.一位を超えた割合 >= 80, f"{r4(m.割り引き十二月)}・{r4(m.一位を超えた割合, 0)}%"),
         ("2. 1位と同じ窓が2.88を超える", m.一位の窓 > n.一位の窓, f"{r4(m.一位の窓)} 対 {r4(n.一位の窓)}"),
         ("3. 2019年からが3.02を超え、前半・後半・費用2倍が2.0以上", m.二〇一九年から > n.二〇一九年から and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= 2, "・".join(str(r4(m[k])) for k in ("二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍"))),
         ("4. 割り引いた1年：真ん中13.8万円以上、悪い5%が＋2.0万円以上、マイナス2.7%以下", m.割り引き一年 >= 138_000 and m.悪い5パーセント >= 19_800 and m.マイナスの見込み <= 2.75, f"{m.割り引き一年:,.0f}円・{m.悪い5パーセント:,.0f}円・{r4(m.マイナスの見込み, 1)}%"),
         ("5. 買い指値にも0.5の割り引きをかけても1.787を超える", m.指値も半分 > 1.787, r4(m.指値も半分, 3)),
         ("6. でたらめの95%点より上", m.二〇一九年から > f95, f"{r4(m.二〇一九年から)} 対 {r4(f95)}")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(prep=prep, check=check, run=run)[CMD]()
