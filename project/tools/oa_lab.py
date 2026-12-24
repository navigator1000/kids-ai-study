#!/usr/bin/env python3
"""4つ一緒を、Vantage の口座だけで回せるか（第100部、2026-12-24）。計画書 research/one_account.md。

使い方：python3 -I -u -W ignore project/tools/oa_lab.py check|run <te_lab.py と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import fg_lab as F                                                       # noqa: E402

T, U, Q, EU, HC, r4 = F.T, F.U, F.Q, F.EU, F.HC, F.r4
OUT = os.path.join(HERE, "..", "research", "one_account")
COST = {"国内FX": (.7, .6), "RAW ECN・滑りなし": (.72, 1.27), "RAW ECN・滑り0.4込み": (1.12, 1.67), "スタンダード口座": (1.4, 1.6),
        "ドル円だけ国内FX、ユーロドルは RAW ECN": (1.12, .6), "ユーロドルだけ国内FX、ドル円は RAW ECN": (.7, 1.67)}
MAIN = "RAW ECN・滑り0.4込み"
_legs, _cut_b, _fee_b, _DEC_B = Q.legs, HC.cut_b, HC.fee_b, HC.DEC["b"]


def cost(qe, qb):
    """e と b の費用を、qu_lab・hc_lab の部品へ差し込む"""
    T.put(F.NEW, qe)
    HC.fee_b = lambda q: _fee_b(q * qb / .6)                             # qu_lab は 0.6（本番）と 1.2（費用2倍）を頼む
    HC.cut_b = lambda q: _cut_b(q * qb / .6)
    HC.DEC["b"] = min(_DEC_B, 1810 + (1.6 - qb) * 400)


def table(nm):
    cost(*COST[nm])
    with mp.get_context("fork").Pool(4) as p:
        O = p.map(one, range(12), 1)
    W = pd.DataFrame([x for q in O for x in q])
    t = W.groupby("組", sort=False).median(numeric_only=True).drop(columns=["始まり", "月"])
    t["一位を超えた数"] = W.groupby("組").一位の窓.apply(lambda v: int((v > 1.273).sum()))
    return t.reset_index().assign(費用=nm)


def one(h):
    """qu_lab の one から、でたらめを除いたもの"""
    G, BF = Q._G["G"], Q._G["BF"]
    A1, A2, S0 = Q.legs()
    cut = dict(G["cut"], b=HC.cut_b(.6))
    Q.JX.yen(False)
    K = Q.JX.Book(h, Q.JX.VAN)
    rows = []
    for r in range(12):
        a1, a2 = Q.JX.mon(K.trades(r)), Q.JX.mon(K.trades(r, 2.0))
        S = dict(S0, a=K.past(r))
        X1, X2 = dict(A1, a=a1), dict(A2, a=a2)
        for q in ("abc", "ace", "abe", "abce"):
            rows.append(dict(始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(X1, S, q), BF.blend(X2, S, q)))), 割り引き十二月=Q.stab(HC.with_dec(X1, S, q, cut))))
    return rows


def money(nm):
    """97.5万円の本当の量で、割り引いた1年（世界ごと）"""
    qe, qb = COST[nm]
    cost(qe, qb)
    A, ca, V, co, cut, D = F.data()
    # data は e を 0.7 で作り直すので、ここでもう一度この費用にする
    cost(qe, qb)
    P, z, f = Q._G["P"], Q._G["z"], Q._G["c"]
    x = pd.Series(P.at.reindex(EU.DAYS.tz_localize("Europe/London").tz_convert("UTC").as_unit("s").asi8 + 11 * 3600).to_numpy()).ffill().to_numpy()
    ok = np.isfinite(z)
    m = lambda v: np.bincount(EU.MI[ok], v[ok], EU.N0)[120:239]          # noqa: E731
    y, y0 = (z - f) * x * 1e4 * U.YEN, z * x * 1e4 * U.YEN
    b, b0 = 3 * _fee_b(qb)[84:203], 3 * _fee_b(0.0)[84:203]
    V.update(e=m(y), b=b)
    co.update(e=(m(y0) - m(y))[48:].mean(), b=(b0 - b)[48:].mean())
    cut = dict(cut, b=_cut_b(qb), e=Q._G["G"]["cut"]["e"])
    W = U.worlds(A["Vantage"], ca["Vantage"], V, co, cut)
    R = []
    for lab, dead, out in (("4つとも効いている", "", ""), *((f"{F.JA[k]}だけ効かない", k, "") for k in F.KEYS), ("仲値の後の売りを外す", "", "b"), ("ユーロドルを外す", "", "e"), ("国内FX の2つを外す", "", "be")):
        R.append(dict(費用=nm, 世界=lab, **F.year(sum(W[k][int(k in dead)] for k in F.KEYS if k not in out))))
    R[0].update(割り引き_b=cut["b"], 割り引き_e=cut["e"], 見たまま_一年の平均=float((V["b"] + V["e"] + V["c"])[48:119].mean() * 12 + A["Vantage"][:, 48:119].mean() * 12))
    return R


def check():
    t = table("国内FX").set_index("組")
    print(t.round(3).to_string())
    assert abs(t.loc["abce"].割り引き十二月 - 1.558) < .002 and abs(t.loc["abce"].一位の窓 - 3.034) < .002
    R = money("国内FX")
    print(R[0], "（第99部は12.2万円・−2.5万円・9%）")
    assert abs(R[0]["一年の真ん中"] - 121_800) < 1500 and abs(R[0]["一年のマイナス"] - 8.8) < .5
    # ドル円の費用だけを変えた時の1年：60回×差×300円
    a, b = (3 * _fee_b(q)[84:203][48:].sum() for q in (.6, 1.67))
    n = int(((Q._G["G"]["T"].d >= "2021-01-01") & (Q._G["G"]["T"].d < "2026-12-01")).sum())
    print("ドル円の費用の差（2021年から）", round(a - b), "円、回数", n, "× 1.07pips × 300円 ＝", round(n * 1.07 * 300))
    assert abs((a - b) - n * 1.07 * 300) < 1


def run():
    os.makedirs(OUT, exist_ok=True)
    R, M = [], []
    for nm in COST:
        R.append(table(nm))
        M += money(nm)
    R, M = pd.concat(R)[["費用", "組", "一位の窓", "二〇一九年から", "二一から二三年", "二四から二六年", "費用2倍", "割り引き十二月", "一位を超えた数"]], pd.DataFrame(M)
    R.round(3).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    M.round(2).to_csv(os.path.join(OUT, "money.csv"), index=False)
    print(R.round(2).to_string(index=False))
    print(M.round(2).fillna("").to_string(index=False))
    m = R[(R.費用 == MAIN) & (R.組 == "abce")].iloc[0]
    z = M[M.費用 == MAIN].set_index("世界")
    dead = z.loc[[i for i in z.index if i.endswith("効かない")]].一年の真ん中
    L = [("1. 144通り全部で1位を超え、★の決まりも守る", m.一位を超えた数 == 144 and m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5, f"{int(m.一位を超えた数)}通り、1位の窓{r4(m.一位の窓)}・2019年から{r4(m.二〇一九年から)}・費用2倍{r4(m.費用2倍)}（でたらめの95%点は第98部で0.42）"),
         ("2. 割り引き＋12月が1.0以上", m.割り引き十二月 >= 1, r4(m.割り引き十二月)),
         ("3. 割り引いた1年がマイナスになる割合が20%以下", z.loc["4つとも効いている"].一年のマイナス <= 20, f"{r4(z.loc['4つとも効いている'].一年のマイナス, 1)}%（真ん中{r4(z.loc['4つとも効いている'].一年の真ん中 / 1e4, 1)}万円）"),
         ("4. どれか1つが効かなくなっても、1年の真ん中がプラス", bool((dead > 0).all()), "・".join(f"{r4(v / 1e4, 1)}万円" for v in dead))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
