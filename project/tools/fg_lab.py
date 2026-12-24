#!/usr/bin/env python3
"""4つ一緒の、量・やめる線・口座のお金を決め直す（第99部、2026-12-24）。計画書 research/four_start.md。

使い方：python3 -I -u -W ignore project/tools/fg_lab.py check|run <te_lab.py と同じ引数>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[1]
import te_lab as T                                                       # noqa: E402
import gu_lab as U                                                       # noqa: E402

Q, EU, HC, r4 = T.Q, T.EU, T.HC, T.r4
OUT = os.path.join(HERE, "..", "research", "four_start")
KEYS, JA, YEN = U.KEYS, dict(U.JA, e="ユーロドルの2時間の売り"), U.YEN
OLD, NEW = "今の形（9〜13時）", "短い形（11〜13時）"
WEAK, NEED_B, NEED_E = .381, 204_000, 86_000


def data(form=NEW):
    """gu_lab の data を、この形の e で"""
    Q.setup = lambda: T.put(form)
    A, ca, V, cost, cut, D = U.data()
    a, b = T.FORMS[form]
    P, z, f = Q._G["P"], Q._G["z"], Q._G["c"]
    x = np.nan_to_num(P.at.reindex(EU.DAYS.tz_localize("Europe/London").tz_convert("UTC").as_unit("s").asi8 + a * 3600).to_numpy(), nan=np.nan)
    ok = np.isfinite(z)
    x = np.where(np.isfinite(x), x, pd.Series(x).ffill().to_numpy())     # 夏時間の切り替わりの日曜は z も空
    y, y0 = (z - f) * x * 1e4 * YEN, z * x * 1e4 * YEN
    m = lambda v: np.bincount(EU.MI[ok], v[ok], EU.N0)[120:239]          # noqa: E731
    V["e"], cost["e"] = m(y), (m(y0) - m(y))[48:].mean()
    D = pd.concat([D.b.dropna(), pd.Series(y[ok], EU.DAYS[ok]).rename("e")], axis=1).sort_index()
    return A, ca, V, cost, cut, D[(D.index >= "2010-01-01") & (D.index < "2026-12-01")]


def size(V, cost, cut, k, weak=False):
    """e を k 万通貨に"""
    return dict(V, e=k * V["e"]), dict(cost, e=k * cost["e"]), dict(cut, e=WEAK if weak else cut["e"])


def deposit(D, cut, k):
    """どの営業日に始めても1年続けるのに要るお金（b の直前に20.4万円、e の直前に1万通貨あたり8.6万円）"""
    b, e = D.b.to_numpy(), k * D.e.to_numpy()
    mb, me, days, out = np.nanmean(b), np.nanmean(e), D.index, {}
    last = np.searchsorted(days, days + pd.DateOffset(years=1))
    n = int((days + pd.DateOffset(years=1) <= days[-1]).sum())
    for nm, (kb, ke) in dict(見たまま=(1.0, 1.0), 割り引き=(cut["b"], cut["e"])).items():
        vb, ve = np.nan_to_num(b - (1 - kb) * mb), np.nan_to_num(e - (1 - ke) * me)
        q = np.r_[0.0, np.cumsum(vb + ve)][:-1]
        x, y = np.where(np.isfinite(b), q - NEED_B, np.inf), np.where(np.isfinite(e), q + vb - k * NEED_E, np.inf)
        lo = np.minimum(x, y)
        out[nm] = np.array([q[i] - lo[i:last[i]].min() for i in range(n)])
    return out, days[:n]


def year(v):
    y = v[:, :12].sum(1)
    return dict(一年の真ん中=round(np.median(y), -2), 一年の悪い5パーセント=round(np.quantile(y, .05), -2), 一年のマイナス=float(100 * (y < 0).mean()))


def check():
    A, ca, V, cost, cut, D = data(OLD)
    cut = dict(cut, e=.642)
    W = U.worlds(A["Vantage"], ca["Vantage"], V, cost, cut)
    t = sum(W[k][0] for k in KEYS)
    y = year(t)
    print("4時間の形：", y, "　全体の線", U.line(t, 1000), "　ユーロドルの線", U.line(W["e"][0], 500), "（第96部は11.2万円・−5.7万円・14%、14.9万円・9.7万円）")
    assert abs(y["一年の真ん中"] - 112_000) < 1500 and abs(U.line(t, 1000) - 149_000) < 1500 and abs(U.line(W["e"][0], 500) - 97_000) < 1000
    O, d = deposit(D, cut, 1)
    print("口座：30万円で続けられた割合（見たまま）", r4(100 * (O["見たまま"] <= 300_000).mean()), "%（第96部は99.8%）")
    A, ca, V, cost, cut, D = data(NEW)
    O, d = deposit(D, cut, 2)
    for i in (0, 777, 2345, len(d) - 1):
        end, bal, req = d[i] + pd.DateOffset(years=1), 0.0, 0.0
        for q, r in D.iloc[i:].iterrows():
            if q >= end:
                break
            if np.isfinite(r.b):
                req = max(req, NEED_B - bal)
                bal += r.b
            if np.isfinite(r.e):
                req = max(req, 2 * NEED_E - bal)
                bal += 2 * r.e
        print("口座のお金の数え直し", d[i].date(), round(req), round(O["見たまま"][i]))
        assert abs(req - O["見たまま"][i]) < 1e-6
    print("2時間の形、1万通貨の1年の費用", round(12 * cost["e"]), "円　割り引き", {k: r4(v, 3) for k, v in cut.items()})


def run():
    os.makedirs(OUT, exist_ok=True)
    A, ca, V0, cost0, cut0, D = data(NEW)
    R, L, Z, take = [], [], [], {}
    for k in (1, 2):
        V, cost, cut = size(V0, cost0, cut0, k)
        g1, g2, g3, g4, g6 = [], [], [], [], []
        for ac in A:
            W = U.worlds(A[ac], ca[ac], V, cost, cut)
            tot = lambda dead: sum(W[q][int(q in dead)] for q in KEYS)   # noqa: E731
            for nm, dead in (("4つとも効いている（割り引き）", ""), *((f"{JA[q]}だけ効かない", q) for q in KEYS), ("国内FX の2つが同時に効かない", "be"), ("4つとも効かない", "abce")):
                y = year(tot(dead))
                R.append(dict(ユーロドル=f"{k}万通貨", a_の口座=ac, 世界=nm, **y))
                if len(dead) == 1:
                    g1.append(y["一年の真ん中"] > 0)
                    g2.append(y["一年のマイナス"])
            Vw, cw, uw = size(V0, cost0, cut0, k, True)
            y = year(sum(U.worlds(A[ac], ca[ac], Vw, cw, uw)[q][0] for q in KEYS))
            R.append(dict(ユーロドル=f"{k}万通貨", a_の口座=ac, 世界="ユーロドルが2023年6月からの強さしかない", **y))
            g6.append(y["一年のマイナス"])
            for nm, good, bad, st in (("全体", tot(""), tot("abce"), 1000), *((JA[q], W[q][0], W[q][1], 500) for q in KEYS)):
                x = U.line(good, st)
                h = [100 * U.hit(bad, x, m) for m in (12, 24, 36)]
                L.append(dict(ユーロドル=f"{k}万通貨", a_の口座=ac, 線=nm, 円=x, 間違ってやめる3年=100 * U.hit(good, x, 36), 気づける1年=h[0], 気づける2年=h[1], 気づける3年=h[2]))
                if nm == "全体":
                    g3.append(h[1])
                if nm == JA["e"]:
                    g4.append(h[2])
        O, d = deposit(D, cut, k)
        g5 = [100 * (v <= 300_000).mean() for v in O.values()]
        q95 = [int(np.ceil(np.quantile(v, .95) / 1000) * 1000) for v in O.values()]
        take[k] = dict(g1=g1, g2=g2, g3=g3, g4=g4, g5=g5, g6=g6, q95=q95, worst=[int(v.max()) for v in O.values()], day=str(d[int(np.argmax(O["割り引き"]))].date()))
    R, L = pd.DataFrame(R), pd.DataFrame(L)
    R.round(1).to_csv(os.path.join(OUT, "worlds.csv"), index=False)
    L.round(1).to_csv(os.path.join(OUT, "stops.csv"), index=False)
    print(R.round(1).to_string(index=False))
    print(L.round(1).to_string(index=False))
    for k, g in take.items():
        z = [("1. どれか1つが効かなくなっても、1年の真ん中がプラス", all(g["g1"]), f"8通りのうち{sum(g['g1'])}通り"),
             ("2. その時、1年でマイナスになる割合が40%以下", max(g["g2"]) <= 40, f"いちばん高いのは{r4(max(g['g2']), 1)}%"),
             ("3. 全体の線：全部が効かなくなった時、2年で気づける割合が70%以上", min(g["g3"]) >= 70, "・".join(f"{r4(x, 0)}%" for x in g["g3"])),
             ("4. ユーロドルの線：3年で気づける割合が50%以上", min(g["g4"]) >= 50, "・".join(f"{r4(x, 0)}%" for x in g["g4"])),
             ("5. 国内FX に30万円で、1年続けられた割合が95%以上", min(g["g5"]) >= 95, f"見たまま{r4(g['g5'][0], 1)}%・割り引き{r4(g['g5'][1], 1)}%（95%に要るのは{g['q95'][0]:,}円・{g['q95'][1]:,}円、いちばん悪い日 {g['day']} は{g['worst'][1]:,}円）")]
        if k == 2:
            z.append(("6. 弱い強さしかない時、1万通貨よりマイナスの割合が増えない", all(y <= x + 1e-9 for x, y in zip(take[1]["g6"], g["g6"])), "・".join(f"{r4(x, 1)}% → {r4(y, 1)}%" for x, y in zip(take[1]["g6"], g["g6"]))))
        for q in z:
            Z.append(dict(ユーロドル=f"{k}万通貨", 線=q[0], 通ったか=q[1], 数字=q[2]))
            print(f"{k}万通貨", "○" if q[1] else "×", q[0], "：", q[2])
    Z = pd.DataFrame(Z)
    Z.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    k = 2 if Z[Z.ユーロドル == "2万通貨"].通ったか.all() else 1
    print("→ ユーロドルは", k, "万通貨")
    # 本当の並びに線を当てる
    V, cost, cut = size(V0, cost0, cut0, k)
    X = L[L.ユーロドル == f"{k}万通貨"].set_index(["a_の口座", "線"]).円
    P = []
    for ac in A:
        f = U.fall(A[ac][:, 24:] + sum(V[q][24:119] for q in "bce"))
        P.append(dict(線=f"全体（a は{ac}）", 期間="2019-01〜", 額=X[ac, "全体"], 触れた割合=100 * (f >= X[ac, "全体"] - 1e-9).any(1).mean(), いちばん深い=np.median(f.max(1))))
    e = np.bincount((D.index.year - 2010) * 12 + D.index.month - 1, k * D.e.fillna(0), 204)[:203][None]
    f = U.fall(e)[0]
    x = X["Vantage", JA["e"]]
    on = np.where(f >= x - 1e-9)[0]
    P.append(dict(線=JA["e"], 期間="2010-01〜", 額=x, 触れた割合=100.0 * bool(len(on)), いちばん深い=f.max(), 触れた月=str(pd.Period("2010-01", "M") + int(on[0])) if len(on) else ""))
    P = pd.DataFrame(P)
    P.round(0).to_csv(os.path.join(OUT, "real_path.csv"), index=False)
    print(P.round(0).fillna("").to_string(index=False))
    # 年末年始
    P0 = T._S["P0"]
    g0 = T.old_leg(P0, 11, 13)[0]
    s = pd.concat([pd.Series(g0, T.D0), pd.Series(Q._G["z"], EU.DAYS)]).dropna() * 1e4
    md = s.index.month * 100 + s.index.day
    ye = (md >= 1224) | (md <= 102)
    for nm, v in (("12月24日〜1月2日", s[ye]), ("それ以外", s[~ye])):
        print("年末年始", nm, len(v), "回、平均", r4(v.mean()), "bp、t", r4(v.mean() / v.std() * len(v) ** .5), "、勝ち", r4(100 * (v > 0).mean(), 1), "%")
    pd.DataFrame([dict(期間=nm, 回数=len(v), 平均bp=v.mean(), t=v.mean() / v.std() * len(v) ** .5) for nm, v in (("12月24日〜1月2日", s[ye]), ("それ以外", s[~ye]))]).round(3).to_csv(os.path.join(OUT, "year_end.csv"), index=False)


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
