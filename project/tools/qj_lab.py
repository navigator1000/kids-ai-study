#!/usr/bin/env python3
"""いまの Vantage を使い続けて、証券口座を足す形（第195・196部、2026-12-25）。計画書 research/keep_vantage.md。

使い方
  python3 -I -W ignore project/tools/qj_lab.py prep <書き出す npz> <te_lab.py と同じ引数>      Vantage のオススメの形（費用1倍・2倍）と押し目買いの月の円
  python3 -I -W ignore project/tools/qj_lab.py run|guard <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足（501〜2000位）> <prep の npz>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT, ALL = os.path.join(HERE, "..", "research", "keep_vantage"), 97.5 / 16.875
RAW = dict(b=1.67, e=1.12)                                               # Vantage の RAW ECN、滑り0.4pips 込み
FORM = {"V1（Vantage＋証券）": dict(a=1, c=1, n=1.5, y=(70 / 16.875 - 1.5) / 2, g=(70 / 16.875 - 1.5) / 2),
        "V2（Vantage で為替も＋証券）": dict(a=1, c=1, B=1, E=1, n=1.5, y=(60 / 16.875 - 1.5) / 2, g=(60 / 16.875 - 1.5) / 2),
        "V3（Vantage＋国内FX＋証券）": dict(a=1, c=1, b=1, e=1, n=1.5, y=40 / 16.875 - 1.5)}
JA = dict(a="オススメの形", c="S&P500 の押し目買い", b="ドル円", e="ユーロドル", B="ドル円", E="ユーロドル", n="夜の株", y="高配当株", g="金")


def prep():
    out = ARG[0]
    sys.argv = ["x", "run", *ARG[1:]]
    import fg_lab as FG                                                  # noqa: E402
    A, ca, V, cost, cut, _ = FG.data()
    JX, k = FG.Q.JX, 2 * 975_000 / 100
    JX.yen(False)
    v1, v2 = np.zeros((144, 119)), np.zeros((144, 119))
    for h in range(12):
        B = JX.Book(h, JX.VAN)
        for r in range(12):
            v1[12 * h + r], v2[12 * h + r] = JX.mon(B.trades(r)) * k, JX.mon(B.trades(r, 2.0)) * k
    d = np.abs(v1[:, 24:] - A["Vantage"][:, 24:]).max()
    print("第99部のオススメの形との違い", d, "円　費用（1か月）", round(float(np.mean(ca["Vantage"]))), round(float(cost["c"])))
    assert d < 1e-6
    np.savez(out, van=v1, van2=v2, ca=ca["Vantage"], c=V["c"], cost_c=cost["c"], cut_a=cut["a"], cut_c=cut["c"], dec_a=k * FG.HC.DEC["a"], dec_c=600.)


def legs():
    """柱：（144通り×95か月の円、12月の円、割り引き、効かない時の平均）と、約定が不利の時の柱"""
    global S, D, Q, R, stab
    sys.argv = ["x", "x", *ARG[:5]]
    import qh_lab as E                                                   # noqa: E402
    S, D, Q, R, stab = E.S, E.D, E.Q, E.R, E.stab
    os.makedirs(OUT, exist_ok=True)
    H, P = np.load(ARG[1]), np.load(ARG[5])
    i = np.array([h + 12 * (r % 2) for h in range(12) for r in range(12)])
    c5, dec = dict(zip(Q.FIVE, H["cut"])), dict(zip(Q.FIVE, H["dec"]))
    row = lambda v: np.tile(v, (144, 1))                                 # noqa: E731
    D.load(range(2019, 2027))
    n0, nt = D.CC_.nights(["L 半分ずつ"], 5, 1.5 * R.PUT)["L 半分ずつ"]
    y = {t: row(S.yields(1., t)) for t in (0., 2., 4.)}
    fx = {k: H[k][i][:, 108:] for k in "be"}
    fee = {k: (H[k] - H[k + "2"])[i][:, 108:] for k in "be"}             # 国内FX の費用（0.6pips・0.7pips）
    up = dict(b=RAW["b"] / .6 - 1, e=RAW["e"] / .7 - 1)
    ncost = nt[120:215].mean()
    L = dict(a=(P["van"][:, 24:], float(P["dec_a"]), float(P["cut_a"]), -float(np.mean(P["ca"]))), c=(row(P["c"][24:]), float(P["dec_c"]), float(P["cut_c"]), -float(P["cost_c"])),
             b=(fx["b"], dec["b"], c5["b"], -fee["b"].mean()), e=(fx["e"], dec["e"], c5["e"], -fee["e"].mean()),
             B=(fx["b"] - up["b"] * fee["b"], 3 * min(1800, 1810 + (1.6 - RAW["b"]) * 400), .17, -(1 + up["b"]) * fee["b"].mean()),
             E=(fx["e"] - up["e"] * fee["e"], dec["e"] - (RAW["e"] - .7) * 161.53 * 17, .994, -(1 + up["e"]) * fee["e"].mean()),
             n=(row(n0[120:215]) / 1.5, n0[215] / 1.5, .748, -ncost / 1.5), y=(y[2.][:, 120:215], y[2.][:, 215], .75, -(y[0.] - y[2.])[:, 120:215].mean()), g=(.75 * H["g"][i][:, 108:], .75 * dec["g"], c5["g"], 0.))
    BAD = dict(a=(P["van2"][:, 24:], float(P["dec_a"]), float(P["cut_a"])), n=(row((n0 - nt)[120:215]) / 1.5, (n0 - nt)[215] / 1.5, .597), y=(y[4.][:, 120:215], y[4.][:, 215], .75))
    return L, BAD


red = lambda v, m: v - v.mean(1, keepdims=True) + m                      # noqa: E731


def run():
    L, BAD = legs()
    rng = np.random.default_rng(195)
    ri, st = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 4))
    mi = (st[:, :, None] + np.arange(3)).reshape(40000, 12)

    def strict(w, T):
        v = sum(q * red(T[k][0], T[k][2] * T[k][0].mean(1, keepdims=True)) for k, q in w.items())
        d = sum(q * np.broadcast_to(T[k][1], (144,)) for k, q in w.items())
        return float(np.median([stab(np.r_[a, b]) for a, b in zip(v, d)]))

    def year(v):
        a = v[ri[:, None], mi].sum(1)
        return dict(一年=np.median(a), 悪い5=np.quantile(a, .05), マイナス=100 * (a < 0).mean())
    soon = lambda k: red(L[k][0], np.minimum(L[k][2] * L[k][0].mean(1, keepdims=True), L[k][0][:, -23:].mean(1, keepdims=True)))   # noqa: E731
    cutd = lambda k: red(L[k][0], L[k][2] * L[k][0].mean(1, keepdims=True))   # noqa: E731
    rows, lines = [], []
    table = [dict(柱=JA[k] + ("（RAW ECN）" if k in "BE" else ""), 二〇一九年から=12 * v[0].mean(), 割り引き=12 * v[2] * v[0].mean(), 直近2年=12 * v[0][:, -23:].mean(), 十二月=float(np.mean(v[1])), 安定度=np.median([stab(q) for q in v[0]])) for k, v in L.items()]
    print(pd.DataFrame(table).round(2).to_string(index=False))
    pd.DataFrame(table).round(2).to_csv(os.path.join(OUT, "legs.csv"), index=False)
    r2 = lambda v: round(float(v), 2)                                    # noqa: E731
    for nm, w in FORM.items():
        x = sum(q * L[k][0] for k, q in w.items())
        dd = np.median((np.maximum.accumulate(np.maximum(np.cumsum(x, 1), 0), 1) - np.cumsum(x, 1)).max(1))
        o = dict(厳しい=strict(w, L), 窓=np.median([stab(v[53:]) for v in x]), 二〇一九年から=np.median([stab(v) for v in x]), 約定が不利=strict(w, {**L, **BAD}), 月末の落ち込み=dd)
        o.update(year(sum(q * cutd(k) for k, q in w.items())))
        s = year(sum(q * soon(k) for k, q in w.items()))
        dead = {k: year(sum(q * (red(L[z][0], L[z][3]) if z == k else cutd(z)) for z, q in w.items())) for k in w}
        rows += [dict(形=nm, 場合="ふつう", **o), dict(形=nm, 場合="これから", **s)] + [dict(形=nm, 場合=JA[k] + "が効かない", **v) for k, v in dead.items()]
        e = {k: v for k, v in dead.items() if k != "n"}
        V = [("1. 1.887以上・窓2.88以上・2019年から3.02以上", o["厳しい"] >= 1.887 and r2(o["窓"]) >= 2.88 and r2(o["二〇一九年から"]) >= 3.02, f"{o['厳しい']:.2f}・{o['窓']:.2f}・{o['二〇一九年から']:.2f}"),
             ("2. 約定が不利でも1.5以上", o["約定が不利"] >= 1.5, f"{o['約定が不利']:.2f}"),
             ("3. 夜の株が止まっても真ん中がプラス・マイナスの年20%以下", dead["n"]["一年"] > 0 and dead["n"]["マイナス"] <= 20, f"{dead['n']['一年']:,.0f}円・{dead['n']['マイナス']:.1f}%"),
             ("4. ほかの柱のどれか1つが止まっても真ん中がプラス・マイナスの年10%以下", all(v["一年"] > 0 and v["マイナス"] <= 10 for v in e.values()), "、".join(f"{JA[k]} {v['一年'] / 1e4:.1f}万円・{v['マイナス']:.1f}%" for k, v in e.items())),
             ("5. 直近2年のままで、1年13.7万円以上・悪い5%が−1.0万円以上・マイナスの年6.7%以下", s["一年"] >= 137_000 and s["悪い5"] >= -10_000 and s["マイナス"] <= 6.7, f"{s['一年']:,.0f}円・{s['悪い5']:,.0f}円・{s['マイナス']:.1f}%")]
        print(f"\n{nm}　割り引いた1年 {o['一年']:,.0f}円、悪い5% {o['悪い5']:,.0f}円、マイナスの年 {o['マイナス']:.2f}%")
        for v in V:
            print("○" if v[1] else "×", v[0], "：", v[2])
            lines.append(dict(形=nm, 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
    pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    pd.DataFrame(lines).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    # 後から足した確かめ（判定は変えない）：第99部の1年（12.2万円・−2.5万円・8.8%）に近いか、Vantage に置くお金で足りるか
    w = dict(a=1, c=1, b=1, e=1)
    m21 = (rng.integers(24, 93, (40000, 4))[:, :, None] + np.arange(3)).reshape(40000, 12)
    c21 = sum(red(L[k][0], L[k][0].mean(1, keepdims=True) - (1 - L[k][2]) * L[k][0][:, 24:].mean(1, keepdims=True)) for k in w)
    a = c21[ri[:, None], m21].sum(1)
    print("\n確かめ：4つ一緒の1年（2021年からの月で組み直し）", round(float(np.median(a))), round(float(np.quantile(a, .05))), round(100 * float((a < 0).mean()), 1))
    box = []
    for nm, ks, money in (("V1・V3 の Vantage 27.5万円", "ac", 275_000), ("V2 の Vantage 37.5万円", "acBE", 375_000), ("国内FX 30万円（V3）", "be", 300_000)):
        x = sum(L[k][0] for k in ks)
        y1 = np.array([[(np.cumsum(v[s:s + 12])).min() for s in range(84)] for v in x])                      # どの月に始めても、その後12か月でいちばん減った額（月末）
        q = np.cumsum(sum(cutd(k) for k in ks)[ri[:, None], mi], 1).min(1)
        z = np.cumsum(sum(red(L[k][0], L[k][3]) for k in ks)[ri[:, None], mi], 1).min(1)
        box.append(dict(口座=nm, 置くお金=money, 見たままで一番減った時=y1.min(), 見たままの下から5パーセント=np.quantile(y1, .05), 割り引いた時の悪い1パーセント=np.quantile(q, .01), 全部が効かない時の悪い1パーセント=np.quantile(z, .01)))
    print(pd.DataFrame(box).round(0).to_string(index=False))
    pd.DataFrame(box).round(0).to_csv(os.path.join(OUT, "deposit.csv"), index=False)


def guard():
    """形 V3 の守り（第196部）"""
    L, _ = legs()
    import op_lab as G                                                   # noqa: E402
    w = FORM["V3（Vantage＋国内FX＋証券）"]
    V = {k: q * L[k][0] for k, q in w.items()}
    mean = {k: v.mean(1, keepdims=True) for k, v in V.items()}
    good, bad = {k: red(v, L[k][2] * mean[k]) for k, v in V.items()}, {k: red(v, w[k] * L[k][3]) for k, v in V.items()}
    rng = np.random.default_rng(131)                                     # ほかの形の守りと同じくじ
    p, s = rng.integers(0, 144, 40000), rng.integers(0, 93, (40000, 12))
    tt = (s[:, :, None] + np.arange(3)).reshape(40000, 36)
    P = {(k, d): (bad if d else good)[k][p[:, None], tt] for k in V for d in (0, 1)}
    tot = lambda x: sum(P[k, int(k in x)] for k in V)                    # noqa: E731
    W = []
    for nm, x in (("全部効いている（割り引き）", ""), *((JA[k] + "だけ効かない", k) for k in w), ("国内FX の2つが同時に効かない", "be"), ("日本株の2つが同時に効かない", "ny"), ("オススメの形と夜の株が同時に効かない", "an"), ("全部効かない", "acbeny")):
        y = tot(x)[:, :12].sum(1)
        W.append(dict(世界=nm, 記号=x, 一年の真ん中=np.median(y), 一年の悪い5パーセント=np.quantile(y, .05), 一年のマイナス=100 * (y < 0).mean()))
    W = pd.DataFrame(W)
    W.round(1).to_csv(os.path.join(OUT, "worlds_V3.csv"), index=False)
    print(W.round(1).to_string(index=False))
    T = []
    for nm, g, d, st in (("全体", tot(""), tot("acbeny"), 1000), *((JA[k], P[k, 0], P[k, 1], 500) for k in w)):
        x = G.line(g, st)
        T.append(dict(線=nm, 円=x, 間違ってやめる3年=G.hit(g, x, 36), 気づける1年=G.hit(d, x, 12), 気づける2年=G.hit(d, x, 24), 気づける3年=G.hit(d, x, 36)))
    T = pd.DataFrame(T)
    T.round(1).to_csv(os.path.join(OUT, "stops_V3.csv"), index=False)
    print(T.round(1).to_string(index=False))
    X, x = sum(V.values()), T.円[0]
    deep = G.fall(X).max(1)
    r12 = lambda v: min(float(np.convolve(q, np.ones(12), "valid").min()) for q in v)   # noqa: E731
    b8 = {"夜の株": r12(V["n"][:1]), "高配当株": -.5 * w["y"] * R.PUT, "オススメの形（本番の形）": r12(V["a"][:1]), "オススメの形（144通りのいちばん悪い年）": r12(V["a"]), "S&P500 の押し目買い": r12(V["c"][:1]), "ドル円": 12 * float(np.median(good["b"].mean(1))), "ユーロドル": 12 * float(np.median(good["e"].mean(1)))}
    tot8 = sum(v for k, v in b8.items() if "144" not in k)
    print("2008年のような年", {k: round(v) for k, v in b8.items()}, "合計（本番の形）", round(tot8), "　オススメの形を144通りのいちばん悪い年にすると", round(tot8 - b8["オススメの形（本番の形）"] + b8["オススメの形（144通りのいちばん悪い年）"]))
    y = {q: (float(np.median(X[:, 12 * (q - 2019):12 * (q - 2018)].sum(1))), float(X[0, 12 * (q - 2019):12 * (q - 2018)].sum())) for q in range(2019, 2027)}
    pd.DataFrame([dict(年=k, 真ん中=v[0], 本番の形=v[1]) for k, v in y.items()]).round(-2).to_csv(os.path.join(OUT, "years_V3.csv"), index=False)
    print("年ごとの円（割り引きなし、2026年は11月まで）：144通りの真ん中／本番の形", {k: (round(a, -2), round(b, -2)) for k, (a, b) in y.items()})
    t = W.set_index("記号")
    two = t.loc[["be", "ny", "an"]].一年の真ん中
    E = [("1. どの2つが同時に効かなくなっても、1年の真ん中がプラス", bool((two > 0).all()), "・".join(f"{v / 1e4:.1f}万円" for v in two)),
         ("2. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", T.気づける2年[0] >= 70, f"線{x:,.0f}円、{T.気づける2年[0]:.0f}%"),
         ("3. 本当の並びで、全体の線に触れる組が10%以下", (deep >= x).mean() <= .10, f"{100 * (deep >= x).mean():.1f}%（いちばん深い月末の落ち込みの真ん中{np.median(deep):,.0f}円、本番の形{deep[0]:,.0f}円）"),
         ("4. 2008年のような年でも、−10万円より悪くならない", tot8 >= -100_000, f"{tot8:,.0f}円")]
    pd.DataFrame(E, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines_V3.csv"), index=False)
    for v in E:
        print("○" if v[1] else "×", v[0], "：", v[2])


if __name__ == "__main__":
    dict(prep=prep, run=run, guard=guard)[CMD]()
