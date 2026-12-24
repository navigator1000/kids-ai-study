#!/usr/bin/env python3
"""ユーロドルの朝の売りを2時間に縮める（第98部、2026-12-24）。計画書 research/euro_two.md。

使い方：python3 -I -u -W ignore project/tools/te_lab.py check|run|real <2003〜2006年のユーロドルの時間足> <qu_lab.py の <2026年12月…> から後ろの引数>
"""
import datetime as dt
import glob
import lzma
import multiprocessing as mp
import os
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, H03 = sys.argv[1], sys.argv[2]
sys.argv = ["x", CMD, *sys.argv[3:]]
import qu_lab as Q                                                       # noqa: E402

EU, HC, JX, r4, stab = Q.EU, Q.HC, Q.JX, Q.r4, Q.stab
FS, FC = EU.FS, EU.FC
OUT = os.path.join(HERE, "..", "research", "euro_two")
LDN = ZoneInfo("Europe/London")
D0 = pd.date_range("2003-05-01", "2006-12-31")
M0 = np.asarray((D0.year - 2003) * 12 + D0.month - 5)                    # 2003年5月から44か月
FORMS = {"今の形（9〜13時）": (9, 13), "短い形（11〜13時）": (11, 13)}
_raw, _form = FS.raw, EU.form
HRS = [9, 13]
EU.form = lambda P, a=None, b=None, **k: _form(P, *(HRS if a is None else (a, b)), **k)


def early():
    """2003年5月〜2006年12月だけの部品"""
    a, f = FS.MK["EURUSD"], FS.raw
    FS.MK["EURUSD"] = (H03,) + a[1:]
    H = _raw("EURUSD")
    FS.MK["EURUSD"] = a
    FS.raw = lambda nm: H
    P = FC.Pair("EURUSD")
    FS.raw = f
    return P, H


def old_leg(P, a, b, fee=.7):
    """2003〜2006年の、1回ごとの値動き（売り、費用の前）・費用の後の R・月の成績"""
    g, w, c = P.leg("Europe/London", a, b, D0)
    R = (-g - c * fee / .7) * w
    ok = np.isfinite(R)
    return -g, R, np.bincount(M0[ok], .5 * R[ok], 44)


def december(a, b, w, fee):
    q = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    R = []
    for f in sorted(glob.glob(os.path.join(Q.DECD, "EURUSD_*.bi5"))):
        d = dt.date.fromisoformat(f[-14:-4])
        x = np.frombuffer(lzma.decompress(open(f, "rb").read()), q)
        x = x[x["v"] > 0]
        p = []
        for h in (a, b):
            s = dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).astimezone(dt.timezone.utc).hour * 3600
            i = np.searchsorted(x["t"], s)
            p.append(x["o"][i] / 1e5 if i < len(x) and x["t"][i] < s + 300 else np.nan)
        R.append(dict(日=d, 売り=p[0], 買い戻し=p[1], pips=1e4 * (p[0] - p[1]) - fee, R=((1 - p[1] / p[0]) - fee * 1e-4 / p[0]) * w))
    return pd.DataFrame(R)


_S = {}


def put(form, fee=.7):
    """qu_lab の部品の e を、この形に替える"""
    if "G" not in _S:
        HRS[:] = [9, 13]
        _S["G"] = _set()
        _S["P0"] = early()[0]
    G, P = _S["G"], Q._G["P"]
    a, b = FORMS[form]
    HRS[:] = [a, b]
    z, c, w, v = _form(P, a, b, fee=fee / .7)
    v2 = _form(P, a, b, fee=2 * fee / .7)[3]
    n = (EU.DAYS >= "2016-12-01") & np.isfinite(z)
    o = (EU.DAYS < "2016-12-01") & np.isfinite(z)
    R = (z - c) * w
    past = np.r_[old_leg(_S["P0"], a, b, fee)[1], R[o]]
    D = december(a, b, w[np.isfinite(w)][-1], fee)
    G["cut"]["e"] = float(np.clip(np.nanmean(past) / np.nanmean(R[n]), 0, 1))
    HC.DEC["e"] = .5 * D.R.sum()
    Q._G.update(e=v, e2=v2, D=D, z=z, c=c, w=w)
    return G


_set = Q.setup


def check():
    P, H = early()
    t = pd.to_datetime(H.t, unit="s")
    print("2003〜2006年", len(H), "本", t.iloc[0], "〜", t.iloc[-1], "　ファイル", len(glob.glob(os.path.join(H03, "*.bi5"))))
    at, bad, n = dict(zip(H.t.tolist(), H.o.tolist())), 0, 0
    for a, b in FORMS.values():
        g = P.leg("Europe/London", a, b, D0)[0]
        for i in range(0, len(D0), 3):
            q = D0[i].to_pydatetime()
            e = [at.get(int(q.replace(hour=h, tzinfo=LDN).timestamp())) for h in (a, b)]
            want = np.nan if None in e or q.weekday() > 4 else e[1] / e[0] - 1
            n += 1
            bad += (np.isfinite(want) != np.isfinite(g[i])) or (np.isfinite(want) and abs(want - g[i]) > 1e-12)
    print("値段の数え直し", n, "日、違い", bad, "　値段のある平日", int(np.isfinite(g).sum()), "/", int((D0.dayofweek < 5).sum()))
    assert bad == 0 and np.isfinite(g).sum() > 900
    put("今の形（9〜13時）")
    H1 = Q._G["P"]
    i = int(np.argmax(H1.t >= int(pd.Timestamp("2007-01-01").value // 10**9)))
    print("つなぎ目：2006年の最後", r4(H.c.iloc[-1], 4), "、2007年の最初", r4(H1.o[i], 4))
    assert abs(H1.o[i] / H.c.iloc[-1] - 1) < .01
    v = Q._G["e"]
    print("今の形：2007〜2016年", r4(stab(v[:119])), "・2019年から", r4(stab(v[144:])), "（第92部は0.75・0.83）")
    assert abs(stab(v[:119]) - .75) < .006
    put("短い形（11〜13時）")
    v = Q._G["e"]
    print("短い形：2007〜2016年", r4(stab(v[:119])), "・1位の窓", r4(stab(v[197:])), "（第92部は0.85・0.37）　12月", len(Q._G["D"]), "日、合計", r4(Q._G["D"].pips.sum(), 1), "pips")
    assert abs(stab(v[:119]) - .85) < .006 and abs(stab(v[197:]) - .37) < .006


def table(form, fee):
    put(form, fee)
    with mp.get_context("fork").Pool(4) as p:
        O = p.map(Q.one, range(12), 1)
    W = pd.DataFrame([x for q in O for x in q[0]])
    T = W.groupby(["口座", "組"], sort=False).median(numeric_only=True).drop(columns=["始まり", "月"])
    T["一位を超えた数"] = W.groupby(["口座", "組"]).一位の窓.apply(lambda v: int((v > 1.273).sum()))
    return T, float(np.quantile([x for q in O for x in q[1]], .95))


def run():
    os.makedirs(OUT, exist_ok=True)
    P, _ = early()
    E, R = {}, []
    for nm, (a, b) in FORMS.items():
        g, r, m = old_leg(P, a, b)
        g = g[np.isfinite(g)]
        put(nm)
        v = Q._G["e"]
        al = np.r_[m, v[:119]]
        z = Q._G["z"]
        z1 = z[(EU.DAYS < "2016-12-01") & np.isfinite(z)]
        E[nm] = dict(回数=len(g), 平均bp=1e4 * g.mean(), t=g.mean() / g.std(ddof=1) * len(g) ** .5, 二〇〇三から六年=stab(m), 二〇〇三から一六年=stab(al), 二〇〇七から一六年=stab(v[:119]), 二〇一九年から=stab(v[144:]), 一位の窓=stab(v[197:]), 割り引き=Q._G["G"]["cut"]["e"], 二〇〇七から一六年の平均bp=1e4 * z1.mean())
    E = pd.DataFrame(E).T
    E.round(4).to_csv(os.path.join(OUT, "alone.csv"))
    print(E.round(3).to_string())
    old_, new = "今の形（9〜13時）", "短い形（11〜13時）"
    T = {}
    for nm in FORMS:
        T[nm, .7], f = table(nm, .7)
        R.append(T[nm, .7].assign(形=nm, 往復=.7, でたらめ=f))
        T[nm, "f"] = f
    T[new, 1.0], f = table(new, 1.0)
    R.append(T[new, 1.0].assign(形=new, 往復=1.0, でたらめ=f))
    R = pd.concat(R).reset_index()
    R.round(4).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(R[R.組.isin(["abc", "abe", "abce", "be", "bce"])].round(3).to_string(index=False))
    e, q, w = E.loc[new], T[new, .7], T[old_, .7]
    ac = ("Vantage", "国内")
    get = lambda t, k, c: t.loc[(k, "abce"), c]                          # noqa: E731
    star = all(get(q, k, "二〇一九年から") >= 1 and min(get(q, k, "二一から二三年"), get(q, k, "二四から二六年"), get(q, k, "費用2倍")) >= .5 and get(q, k, "二〇一九年から") > T[new, "f"] and get(q, k, "一位を超えた数") == 144 for k in ac)
    L = [("1. 2003〜2006年の費用の前の平均がプラスで、t が1.5以上", e.t >= 1.5, f"{r4(e.平均bp)}ベーシスポイント、t {r4(e.t)}（{int(e.回数)}回）"),
         ("2. 2003〜2006年の費用の後の安定度が0.5以上", e.二〇〇三から六年 >= .5, f"{r4(e.二〇〇三から六年)}"),
         ("3. 2003〜2016年で、今の形より0.10以上よい", e.二〇〇三から一六年 - E.loc[old_].二〇〇三から一六年 >= .1, f"{r4(E.loc[old_].二〇〇三から一六年)} → {r4(e.二〇〇三から一六年)}"),
         ("4. 4つ一緒の割り引き＋12月が下がらず、144通り全部で1位を超え、★の決まりも守る", star and all(get(q, k, "割り引き十二月") >= get(w, k, "割り引き十二月") for k in ac), "　".join(f"{k} {r4(get(w, k, '割り引き十二月'), 3)} → {r4(get(q, k, '割り引き十二月'), 3)}（1位の窓{r4(get(q, k, '一位の窓'))}、{int(get(q, k, '一位を超えた数'))}通り）" for k in ac)),
         ("5. 往復1.0pips でも、割り引き＋12月が1.0以上", all(get(T[new, 1.0], k, "割り引き十二月") >= 1 for k in ac), "　".join(f"{k} {r4(get(T[new, 1.0], k, '割り引き十二月'), 3)}" for k in ac))]
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for x in L:
        print("○" if x[1] else "×", x[0], "：", x[2])


def real():
    """本当に注文できる量（qu_lab の real を、短い形で）"""
    os.makedirs(OUT, exist_ok=True)
    put("短い形（11〜13時）")
    Q.setup, Q.OUT = (lambda: _S["G"]), OUT
    Q.real()


if __name__ == "__main__":
    dict(check=check, run=run, real=real)[CMD]()
