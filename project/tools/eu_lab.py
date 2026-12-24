#!/usr/bin/env python3
"""ユーロドルを欧州の朝に売る形を、見ていない2007〜2016年で確かめる（第92部、2026-12-24）。計画書 research/euro_morning.md。

使い方：python3 -I -u -W ignore project/tools/eu_lab.py check|run|more <2016年11月までのユーロドルの時間足> <ユーロなどの時間足> <ドル円の時間足> <Yahoo の日足 yd2> <bf_lab.py の9つの場所>
"""
import datetime as dt
import json
import multiprocessing as mp
import os
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, OLD, FXD, UJ, YD2, NINE = sys.argv[1], *sys.argv[2:6], sys.argv[6:15]
sys.argv = ["x", FXD, UJ, "x"]
import fc_lab as FC                                                      # noqa: E402

FS, r4, stab, tval = FC.FS, FC.r4, FC.stab, FC.tval
OUT = os.path.join(HERE, "..", "research", "euro_morning")
FC.PIP["EURUSD"] = .7e-4
LDN = "Europe/London"
DAYS = pd.date_range("2007-01-01", "2026-11-30")
N0, M17, M19, M23 = 239, 120, 144, 197                                   # 月は2007年1月から239か月。2017年1月・2019年1月・2023年6月の番目
MI = np.asarray((DAYS.year - 2007) * 12 + DAYS.month - 1)
OLDM = 119                                                               # 見ていない期間は2007年1月〜2016年11月の119か月


def both():
    """昔の表と今の表をつなぐ"""
    a = FS.MK["EURUSD"]
    FS.MK["EURUSD"] = (OLD,) + a[1:]
    H0 = FS.raw("EURUSD")
    FS.MK["EURUSD"] = a
    H1 = FS.raw("EURUSD")
    H = pd.concat([H0, H1], ignore_index=True)
    assert H.t.is_monotonic_increasing and H.t.is_unique
    FS.raw = lambda nm: H
    return FC.Pair("EURUSD"), H0, H1


def mon(R):
    b = np.isfinite(R)
    return np.bincount(MI[b], .5 * R[b], N0)


def form(P, a=9, b=13, s=-1, fee=1.0, tz=LDN, coin=None):
    """1回ごとの値動き（費用の前、向きをかけた後）・費用・量・月の成績"""
    g, w, c = P.leg(tz, a, b, DAYS)
    z = s * g * (1 if coin is None else coin)
    return z, fee * c, w, mon((z - fee * c) * w)


def check():
    P, H0, H1 = both()
    t = pd.to_datetime(P.t, unit="s")
    print("昔", len(H0), "本", pd.to_datetime(H0.t.iloc[0], unit="s"), "〜", pd.to_datetime(H0.t.iloc[-1], unit="s"), "　今", len(H1), "本", pd.to_datetime(H1.t.iloc[0], unit="s"))
    v = form(P)[3]
    a, b = stab(v[120:168]), stab(v[168:])
    print("2017〜2020年", r4(a), "・2021年から", r4(b), "（第90部は1.07・0.92）")
    assert abs(a - 1.07) < .006 and abs(b - .92) < .006
    at, bad, n = dict(zip(P.t.tolist(), P.o.tolist())), 0, 0
    g = P.leg(LDN, 9, 13, DAYS)[0]
    for i in range(0, 3622, 5):                                          # 2007〜2016年を、部品を使わずに数え直す
        q = DAYS[i].to_pydatetime()
        e = [at.get(int(q.replace(hour=h, tzinfo=ZoneInfo(LDN)).timestamp())) for h in (9, 13)]
        want = np.nan if None in e or q.weekday() > 4 else e[1] / e[0] - 1
        n += 1
        bad += (np.isfinite(want) != np.isfinite(g[i])) or (np.isfinite(want) and abs(want - g[i]) > 1e-12)
    print("昔の値段の数え直し", n, "日、違い", bad, "　値段のある日", int(np.isfinite(g[:3622]).sum()))
    assert bad == 0
    h = [dt.datetime(2010, m, 15, 9, tzinfo=ZoneInfo(LDN)).astimezone(dt.timezone.utc).hour for m in (1, 7)]
    assert h == [9, 8]
    j = json.load(open(os.path.join(YD2, "EURUSDX.json")))["chart"]["result"][0]
    y = pd.Series(j["indicators"]["quote"][0]["open"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True)).dropna()
    z = pd.concat([pd.Series(P.o, pd.to_datetime(P.t, unit="s", utc=True)).rename("d"), y.rename("y")], axis=1).dropna().loc["2008":"2016"]      # Yahoo の日足の始値は、ロンドンの夜0時の値段
    m = np.log(z).diff().dropna()
    m = m[(m.abs() < .05).all(axis=1)]
    print("　Yahoo の日足の始値との動きの相関：同じ日", r4(m.d.corr(m.y), 3), "、1日ずらす", r4(m.d.corr(m.y.shift(1)), 3), "　", len(m), "日　値段の差の真ん中", r4(1e4 * (z.d / z.y - 1).abs().median()), "pips ほど")
    assert m.d.corr(m.y) > .9 > .3 > abs(m.d.corr(m.y.shift(1)))


def grid(P):
    G, C, N = [], [], []
    for a in range(24):
        for k in range(1, 13):
            g, w, c = P.leg(LDN, a, (a + k) % 24, DAYS)
            if np.isfinite(g).sum() < 3000:
                continue
            G.append(mon(np.where(np.isfinite(g), g * w, np.nan)))
            C.append(mon(np.where(np.isfinite(g), c * w, np.nan)))
            N.append((a, k))
    return np.array(G), np.array(C), N


def add(h):
    """第91部の3つ一緒に、4つ目として足す"""
    G, BF, HC = _G["G"], _G["BF"], _G["HC"]
    P = BF.BL.pair(h)
    b1, b2 = HC.fee_b(.6), HC.fee_b(1.2)
    c, c2 = G["C"].months(), G["C"].months(mult=2.0)
    x, x2 = _G["e"], _G["e2"]
    S0 = dict(b=BF.trail(b1, 84), c=BF.trail(c), e=BF.trail(x))
    R = []
    for r in range(12):
        a1, a2, Sa = BF.rb(P, r)
        A1, A2, S = dict(a=a1, b=b1[84:], c=c, e=x), dict(a=a2, b=b2[84:], c=c2, e=x2), dict(S0, a=Sa)
        for q in ("abc", "abce", "ab", "abe", "e"):
            R.append(dict(始まり=h, 月=r + 1, 組=q, **dict(zip(BF.NM_, BF.five(BF.blend(A1, S, q), BF.blend(A2, S, q))))))
    return R


_G = {}


def run():
    os.makedirs(OUT, exist_ok=True)
    P, _, _ = both()
    z, c, w, v = form(P)
    v2 = form(P, fee=2.0)[3]
    o, n = (DAYS < "2016-12-01") & np.isfinite(z), (DAYS >= "2016-12-01") & np.isfinite(z)
    near = [stab(form(P, a, b)[3][:OLDM]) for a in (8, 9, 10) for b in (12, 13, 14)]
    rng, F = np.random.default_rng(92), []
    for _ in range(2000):
        F.append(stab(form(P, coin=rng.choice([-1.0, 1.0], len(DAYS)))[3][M19:]))
    p95 = float(np.quantile(F, .95))
    s = [stab(v[M19:]), stab(v[168:204]), stab(v[204:]), stab(v2[M19:])]
    print("2007〜2016年", int(o.sum()), "回、費用の前の1回", r4(100 * z[o].mean(), 4), "%（t", r4(tval(z[o])), "）、費用の後", r4(100 * (z - c)[o].mean(), 4), "%　2016年12月から", int(n.sum()), "回、費用の前", r4(100 * z[n].mean(), 4), "%（t", r4(tval(z[n])), "）")
    sys.argv = ["x", "run", *NINE]
    import hc_lab as HC
    HC.load()
    _G.update(G=HC.ready(), BF=HC.BF, HC=HC, e=v[120:], e2=v2[120:])
    with mp.get_context("fork").Pool(4) as p:
        W = pd.DataFrame([x for q in p.map(add, range(12), 1) for x in q])
    T = W.groupby("組", sort=False)[list(HC.BF.NM_)].median()
    T.round(3).to_csv(os.path.join(OUT, "add.csv"))
    A, B = T.loc["abc"], T.loc["abce"]
    ln = [("1. 見ていない2007〜2016年：費用の前がプラスで t 2以上", f"1回{r4(100 * z[o].mean(), 4)}%、t {r4(tval(z[o]))}（{int(o.sum())}回）", z[o].mean() > 0 and tval(z[o]) >= 2),
          ("2. 同じ期間の費用の後の安定度0.5以上", r4(stab(v[:OLDM])), stab(v[:OLDM]) >= .5),
          ("3. 近い形9通りの真ん中0.5以上（同じ期間）", f"{r4(np.median(near))}（{r4(min(near))}〜{r4(max(near))}）", np.median(near) >= .5),
          ("4. ★の決まり", f"2019年から{r4(s[0])}・2021〜23年{r4(s[1])}・2024〜26年{r4(s[2])}・費用2倍{r4(s[3])}・でたらめの95%点{r4(p95)}", s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p95),
          ("5. 3つ一緒に足すと、2019年からと1位の窓が両方0.1以上よくなる", f"2019年から{r4(A.二〇一九年から)} → {r4(B.二〇一九年から)}、1位の窓{r4(A.一位の窓)} → {r4(B.一位の窓)}", B.二〇一九年から >= A.二〇一九年から + .1 and B.一位の窓 >= A.一位の窓 + .1)]
    pd.DataFrame([dict(線=a, 数字=b, 判定="○" if q else "×") for a, b, q in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for a, b, q in ln:
        print("○" if q else "×", a, "：", b)
    print("1位と同じ窓（この形だけ）", r4(stab(v[M23:])))
    print(T.round(2).to_string())
    # 逆向き：昔の表で選び、2017年から見る
    G, C, N = grid(P)
    X = np.concatenate([G - C, -G - C])
    nm = [(a, k, "買い") for a, k in N] + [(a, k, "売り") for a, k in N]
    s1, s2 = np.array([stab(x[:OLDM]) for x in X]), np.array([stab(x[M17:]) for x in X])
    k = s1 >= 1
    print("逆向き：数えた形", len(X), "、2007〜2016年に1.0以上", int(k.sum()), "、その2017年からの真ん中", r4(np.median(s2[k])) if k.any() else None, "　前と後の順位の相関（買いの向き、費用の前）", r4(pd.Series([stab(x[:OLDM]) for x in G]).corr(pd.Series([stab(x[M17:]) for x in G]), method="spearman")))
    D = pd.DataFrame([dict(入る=f"{nm[i][0]}時", 持つ=f"{nm[i][1]}時間", 向き=nm[i][2], 二〇〇七から一六年=r4(s1[i]), 二〇一七年から=r4(s2[i])) for i in np.argsort(-s1)[:15]])
    D.to_csv(os.path.join(OUT, "back.csv"), index=False)
    print(D.to_string(index=False))
    # 1時間ごとの動き
    H = []
    for a in range(24):
        g = P.leg(LDN, a, (a + 1) % 24, DAYS)[0]
        if np.isfinite(g).sum() < 3000:
            continue
        q = [(100 * g[i & np.isfinite(g)].mean(), tval(g[i & np.isfinite(g)])) for i in (DAYS < "2016-12-01", DAYS >= "2016-12-01")]
        H.append(dict(ロンドンの時刻=f"{a}〜{a + 1}時", 昔の平均=r4(q[0][0], 4), 昔のt=r4(q[0][1]), 今の平均=r4(q[1][0], 4), 今のt=r4(q[1][1])))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "hours.csv"), index=False)
    print(H.to_string(index=False), "\n1時間ごとの動きの、昔と今の相関", r4(H.昔の平均.corr(H.今の平均)))
    Y = pd.DataFrame([dict(年=y, 回数=int(((DAYS.year == y) & np.isfinite(z)).sum()), 費用の前pips=r4(np.nanmean((z * P.at.reindex(DAYS.tz_localize(LDN).tz_convert("UTC").as_unit("s").asi8 + 9 * 3600).to_numpy())[DAYS.year == y]) * 1e4), 費用の後の一年パーセント=r4(v[12 * (y - 2007):12 * (y - 2007) + 12].sum())) for y in range(2007, 2027)])
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))


def more():
    """後から足した確かめ（判定は変えない）：昼1時（欧州の値決めの15分前）に終わる形をならべる・費用の上限・円"""
    P, _, _ = both()
    R = []
    for a in range(7, 13):
        z, c, w, v = form(P, a)
        i, j = (DAYS < "2016-12-01") & np.isfinite(z), (DAYS >= "2016-12-01") & np.isfinite(z)
        R.append(dict(入る=f"{a}時", 出る="13時", 昔の1回=r4(100 * z[i].mean(), 4), 昔のt=r4(tval(z[i])), 今の1回=r4(100 * z[j].mean(), 4), 今のt=r4(tval(z[j])), 昔_2007から16年=r4(stab(v[:OLDM])), 今_2017年から=r4(stab(v[M17:])), 二〇一九年から=r4(stab(v[M19:])), 一位の窓=r4(stab(v[M23:]))))
    V = np.array([form(P, a)[3] for a in range(7, 12)]).mean(0)          # 7〜11時に5分の1ずつ売り、13時に全部閉じる
    R.append(dict(入る="7〜11時に5つに分ける", 出る="13時", 昔_2007から16年=r4(stab(V[:OLDM])), 今_2017年から=r4(stab(V[M17:])), 二〇一九年から=r4(stab(V[M19:])), 一位の窓=r4(stab(V[M23:]))))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "before_fix.csv"), index=False)
    print(R.to_string(index=False))
    f = lambda q: form(P, fee=q / .7)[3]                                 # noqa: E731
    E = pd.DataFrame([dict(往復pips=q, 二〇〇七から一六年=r4(stab(f(q)[:OLDM])), 二〇一九年から=r4(stab(f(q)[M19:])), 二一から二三年=r4(stab(f(q)[168:204])), 二四から二六年=r4(stab(f(q)[204:]))) for q in (0, .3, .5, .7, 1.0, 1.4)])
    E.to_csv(os.path.join(OUT, "fee.csv"), index=False)
    print(E.to_string(index=False))
    z, c, w, v = form(P)
    x = P.at.reindex(DAYS.tz_localize(LDN).tz_convert("UTC").as_unit("s").asi8 + 9 * 3600).to_numpy()
    y = (z - c) * x * 1e4 * 161.53                                       # 1万通貨の円（1ドル161.53円）
    ok = np.isfinite(y)
    m = np.bincount(MI[ok], y[ok], N0)
    q = np.array([m[i:i + 12].sum() for i in range(M19, N0 - 11)])
    e = np.cumsum(m[M19:])
    print("1万通貨：2019年から1年ごとに", {yy: int(round(m[12 * (yy - 2007):12 * (yy - 2007) + 12].sum(), -2)) for yy in range(2019, 2027)}, "　12か月の合計の真ん中", int(round(np.median(q), -2)), "円、マイナスの割合", r4(100 * (q < 0).mean(), 0), "%　落ち込み", int(round((np.maximum.accumulate(np.r_[0, e]) - np.r_[0, e]).max(), -2)), "円")


if __name__ == "__main__":
    dict(check=check, run=run, more=more)[CMD]()
