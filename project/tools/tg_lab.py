#!/usr/bin/env python3
"""柱を1つだけ止める線は要るか（第254部、2026-12-27）。計画書 research/leg_lines.md。

使い方：python3 -I -W ignore project/tools/tg_lab.py <柱の npz（half/legs.npz）> <4・5・10銘柄の柱の npz> [check]     1回目
        … tg_lab.py <同じ2つ> again <くじの種> <形の番号0〜3>     2回目の1つぶん（約定の答え合わせを入れ、弱まるだけの世界を足す）
        … tg_lab.py <同じ2つ> sum                                  2回目のまとめ
        check を付けると、第253部の F と同じ数字になるかだけを見る
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ONLY, MODE = "check" in sys.argv[3:], sys.argv[3] if len(sys.argv) > 3 else "one"
AGAIN = MODE in ("again", "sum")
SEED = sys.argv[4] if MODE == "again" else "254" if AGAIN else "252"
SRC = open(os.path.join(HERE, "tf_lab.py"), encoding="utf-8").read().split("\ndef walk(")[0]
assert SRC.count("default_rng(252)") == 1
SRC = SRC.replace("default_rng(252)", f"default_rng({SEED})")
F = {"__file__": os.path.join(HERE, "tf_lab.py"), "__name__": "tf_part"}
exec(compile(SRC, "tf_lab.py", "exec"), F)                                # 道の作り方・強さ・診断の数字は、第253部の道具をそのまま使う
OUT = os.path.join(HERE, "..", "research", "leg_lines")
os.makedirs(OUT, exist_ok=True)
Z, N, YEARS, BASE, KIND, NIGHT, NOON, WEAK = (F[k] for k in "Z N YEARS BASE KIND NIGHT NOON WEAK".split())
RI, MI, YR, HM, H0, JS, ALL = (F[k] for k in "RI MI YR HM H0 JS ALL".split())
M = 12 * YEARS
WHOLE = {"形 N5 夕方版": 90_000., "形 N 夕方版": 82_500., "形 V6 夕方版": 105_000., "形 N5 週末版": 112_500.}
LINE = {"形 N5 夕方版": dict(v=3.25, d=2.5, y=2.5, b=6., e=8.), "形 N 夕方版": dict(n10e=4., d10e=2., y=2.25, b=6., e=8.),
        "形 V6 夕方版": dict(v=3.25, d=2.5, b=6., e=8., a=9.75), "形 N5 週末版": dict(w=4.25, h=4.75, y=2.5, b=6., e=8.)}
RULE = dict(P0=(None, None, 0), P1=(1., 1., 0), P15=(1.5, 1.5, 0), P2=(2., 2., 0), K=(None, None, 1), KF=(None, 1., 1), K15=(1.5, 1.5, 1))      # 株の線の倍率、ほかの柱の線の倍率、柱ごとの健康診断
EASY = "P0 K KF P2 P15 K15 P1".split()
NAME = dict(夜="夜の株", 昼="昼の株", y="高配当株", b="ドル円", e="ユーロドル", a="オススメの形")


def legs(form):
    q = ALL[form][0]
    n, d = next(k for k in q if k in NIGHT), next(k for k in q if k in NOON)
    return q, n, d


def worlds(form):
    q, n, d = legs(form)
    half = [(f"{NAME[a]}が半分", 1, k, .5) for a, k in (("夜", n), ("昼", d), *((x, x) for x in "ybe" if x in q))] if AGAIN else []
    return half + [("ふつう", 1, None, 1), ("追い風なし", 2, None, 1)] + [(f"{NAME[a]}が消える", 1, k, 1) for a, k in (("夜", n), ("昼", d), *((x, x) for x in "ybea" if x in q and not (x == "a" and "y" in q)))] + [
        ("夜の約定だけ悪い", 1, n, 2), ("昼の約定だけ悪い", 1, d, 2)]


def paths(form, w, gone, times):
    """柱ごとの、道×60か月の円"""
    o = {}
    for k, q in ALL[form][0].items():
        y, v = Z["y_" + k], F["level"](k, w)
        if k == gone:
            v = v.copy()
            v[:, 1:] = .5 * v[:, 1:] if times == .5 else times * F["dead"](k)[:, None]
        o[k] = q * ((y - y.mean(1, keepdims=True))[RI[:, None], MI] + v[RI][:, YR])
    return o


def power(form, gone, times):
    """月末ごとの、夜・昼の選ぶ力（直近12か月の平均、%）"""
    q, n, d = legs(form)
    dev, o = HM - HM.mean(0), []
    for i, (k, nm, fall) in enumerate(((n, "夜", .038), (d, "昼", .066))):
        live = np.ones(M)
        if k == gone and times < 2:
            live[12:] = 0 if times == 1 else .5
        x = dev[MI, i] + JS["直近の強さ"][nm] * (1 - fall) ** YR * live
        x = np.cumsum(np.concatenate([np.zeros((N, 1)), np.broadcast_to(H0[:, i], (N, 12)), x], 1), 1)
        o.append(((x[:, 12:] - x[:, :-12]) / 12)[:, 1:])
    return o


def bar(form):
    """診断が×になる境目（選ぶ力から出る円が、これを下回ると×）"""
    f = JS["形"][ALL[form][2]]
    w0 = np.array(f["分位"]) + f["昼の範囲"]
    g = np.linspace(-2e5, 4e5, 6001)
    ng = np.array([(np.median(w0 + a) < 5e4) or 100 * np.interp(0, w0 + a, np.linspace(0, 1, len(w0))) > 20 for a in g])
    return g[np.flatnonzero(ng).max() + 1], f["夜"] / JS["直近の強さ"]["夜"], f["昼"] / JS["直近の強さ"]["昼"]


def walk(form, rule, U, PW, bad=None):
    stock, other, kenko = RULE[rule]
    q, n, d = legs(form)
    cut, cn, cd = bar(form)
    line = {k: 1e4 * v * (m if (m := stock if k in (n, d) else other) else np.inf) for k, v in LINE[form].items()}
    on = {k: np.ones(N, bool) for k in U}
    cum, top, live, whole, best = {k: np.zeros(N) for k in U}, {k: np.zeros(N) for k in U}, np.ones(N, bool), np.zeros(N), np.zeros(N)
    look = np.random.default_rng(1).random((N, YEARS * 4)) < .9                        # 3か月に1回の約定の答え合わせで、悪い約定を見つけられるか
    G, wealth = {g: np.zeros(N) for g in ("fx", "st", "hold", "comp")}, np.full(N, BASE)
    for m in range(M):
        for k, u in U.items():
            x = np.where(live & on[k], u[:, m], 0.)
            G[KIND[k]] += x
            cum[k] += x
            whole += x
            if k in line:
                top[k] = np.maximum(top[k], cum[k])
                on[k] &= ~(top[k] - cum[k] >= line[k])
        if bad and m >= 12 and m % 3 == 2:
            on[bad] &= ~look[:, m // 3]
        best = np.maximum(best, whole)
        live &= ~(best - whole >= WHOLE[form])
        if kenko:
            on[n] &= ~(PW[0][:, m] <= 0)
            on[d] &= ~(PW[1][:, m] <= 0)
        live &= ~(cn * PW[0][:, m] * on[n] + cd * PW[1][:, m] * on[d] < cut)
        if m % 12 == 11:
            wealth += sum(G.values()) - F["tax"](G)
            G = {g: np.zeros(N) for g in G}
    return wealth, live, on


rows = []
FORMS = [] if MODE == "sum" else [list(LINE)[int(sys.argv[5])]] if MODE == "again" else list(LINE)[:1] if ONLY else list(LINE)
for form in FORMS:
    for nm, w, gone, times in worlds(form)[:1] if ONLY else worlds(form):
        U, PW = paths(form, w, gone, times), power(form, gone, times)
        for r in ("P0",) if ONLY else RULE:
            a, live, on = walk(form, r, U, PW, gone if AGAIN and times == 2 else None)
            rows.append(dict(形=form, 世界=nm, 決まり=r, 平均=a.mean() / 1e4, 真ん中=np.median(a) / 1e4, 悪い5=np.quantile(a, .05) / 1e4, 全部やめた=100 * (~live).mean(),
                             **{"止めた_" + NAME.get(k, "夜の株" if k in NIGHT else "昼の株" if k in NOON else k): 100 * (~v).mean() for k, v in on.items() if k != "g"}))
T = pd.DataFrame(rows)
if ONLY:
    print(T.round(2).to_string(index=False), "\n第253部の F：平均181.6・悪い5% 158.4・止まった道3.2%")
    sys.exit()
if MODE == "again":
    T.insert(0, "くじ", int(SEED))
    T.round(3).to_csv(os.path.join(OUT, f"part_{SEED}_{sys.argv[5]}.csv"), index=False)
    print(form, SEED, "済み")
    sys.exit()
if MODE == "sum":
    import glob
    part = sorted(glob.glob(os.path.join(OUT, "part_*.csv")))
    BIG = pd.concat([pd.read_csv(f) for f in part])
    BIG.to_csv(os.path.join(OUT, "again.csv"), index=False)
    for f in part:
        os.remove(f)
    HALF = BIG[BIG.世界.str.endswith("半分")]
    BIG = BIG[~BIG.世界.str.endswith("半分")]
    T = BIG[BIG.くじ == 254]
else:
    T.round(3).to_csv(os.path.join(OUT, "rules.csv"), index=False)


def score(form, share=.5):
    t = T[T.形 == form].pivot(index="決まり", columns="世界", values="平均")
    a = [c for c in t if c in ("ふつう", "追い風なし")]
    return (1 - share) * t[a].mean(axis=1) + share * t.drop(columns=a).mean(axis=1)


def safe(form):
    return T[T.形 == form].groupby("決まり").悪い5.min() >= .9 * BASE / 1e4


def pick(form):
    S, ok = score(form), safe(form)
    top = S[ok].max()
    return next(r for r in EASY if ok[r] and S[r] >= top - 1.0)


for form in LINE:
    print("\n==", form)
    order = [w[0] for w in worlds(form) if w[3] != .5]
    print(T[T.形 == form].pivot(index="世界", columns="決まり", values="平均")[list(RULE)].loc[order].round(1).to_string())
    print("悪い5%"), print(T[T.形 == form].pivot(index="世界", columns="決まり", values="悪い5")[list(RULE)].loc[order].round(1).to_string())
    print("S", score(form)[list(RULE)].round(2).to_dict(), "守り", [r for r in RULE if safe(form)[r]], "選ぶ", pick(form))


def real(rule):
    """本当の並び2つ。健康診断の×（全部止める）は、どちらの期間にも出ないものとして数えない"""
    R = os.path.join(HERE, "..", "research")
    A = pd.read_csv(os.path.join(R, "whole_2008", "months.csv"), index_col=0)
    B = pd.read_csv(os.path.join(R, "eight_years", "months.csv"))
    B = B[B.版 == "夕方版"].set_index("月")
    p = [pd.read_csv(os.path.join(R, "two_crashes", f), index_col=0) for f in ("daily_main.csv", "daily_crash.csv")]
    p = pd.concat(p)
    p = pd.DataFrame({"夜": 100 * (p.夜50 - p.夜の範囲), "昼": 100 * (p.昼50 - p.昼の範囲)})
    s = pd.read_csv(os.path.join(R, "shelf_life", "daily.csv"), index_col=0)
    stock, other, kenko = RULE[rule]
    tot, log = [], []
    for D, P in ((A, p), (B, s)):
        P = P.groupby(P.index.str[:7]).mean().rolling(12, min_periods=12).mean()
        G = 0.
        for k, nm in (("v", "夜の株"), ("d", "昼の株"), ("y", "高配当株"), ("b", "ドル円"), ("e", "ユーロドル"), ("g", "金")):
            m = stock if k in "vd" else other
            line = 1e4 * LINE["形 N5 夕方版"].get(k, np.inf) * (m or np.inf)
            c = t = 0.
            for mo, x in D[nm].items():
                c += x
                t = max(t, c)
                if t - c >= line or (kenko and k in "vd" and mo in P.index and P.at[mo, "夜" if k == "v" else "昼"] <= 0):
                    log.append(f"{nm} {mo}（あとに取り逃がした円 {D[nm][mo:].iloc[1:].sum() / 1e4:+.1f}万円）")
                    break
            G += c
        tot.append(G / 1e4)
    return tot, log


print("\n本当の並び（2003年5月〜2008年12月、2019年1月〜2026年11月の合計、万円）")
RR = {r: real(r) for r in RULE}
for r, (t, log) in RR.items():
    print(r, [round(x, 1) for x in t], round(sum(t), 1), log)
pd.DataFrame([dict(決まり=r, 前の期間=t[0], 後の期間=t[1], 合計=sum(t), 止めた柱="／".join(log)) for r, (t, log) in RR.items()]).round(2).to_csv(os.path.join(OUT, "real.csv"), index=False)      # 本当の並びは、1回目と2回目で同じ
f0 = "形 N5 夕方版"
c, S = pick(f0), score(f0)
bad5 = T[T.形 == f0].pivot(index="世界", columns="決まり", values="悪い5")
L = [("a S が P1 より1.0万円以上多い", S[c] - S["P1"] >= 1, f"{S[c]:.1f}（P1 は {S['P1']:.1f}）"),
     ("b どの世界でも、悪い5%が P1 より5.0万円を超えて悪くならない", (bad5[c] - bad5["P1"]).min() >= -5, f"いちばん悪い差 {(bad5[c] - bad5['P1']).min():+.1f}万円（{(bad5[c] - bad5['P1']).idxmin()}）"),
     ("c 重みを30%・70%にしても、P1 より1.0万円を超えて悪くならない", all(score(f0, x)[c] - score(f0, x)["P1"] >= -1 for x in (.3, .7)), "・".join(f"{score(f0, x)[c] - score(f0, x)['P1']:+.1f}" for x in (.3, .7))),
     ("d ほかの3つの形でも守りを通り、S が P1 を下回らない", all(safe(f)[c] and score(f)[c] >= score(f)["P1"] for f in list(LINE)[1:]), "／".join(f"{f} {score(f)[c] - score(f)['P1']:+.1f}（守り{'○' if safe(f)[c] else '×'}、選ばれるのは {pick(f)}）" for f in list(LINE)[1:])),
     ("e 本当の並びで、合計が P1 を下回らない", sum(RR[c][0]) >= sum(RR["P1"][0]) - 1e-9, f"{sum(RR[c][0]):.1f}（P1 は {sum(RR['P1'][0]):.1f}）")]
if MODE == "sum":
    h = HALF[(HALF.くじ == 254) & (HALF.形 == f0)].groupby("決まり").平均.mean()
    print("\n弱まるだけの5つの世界の平均", h[list(RULE)].round(1).to_dict())
    L.append(("f 弱まるだけの5つの世界の平均で、P1 を下回らない", h[c] >= h["P1"], f"{h[c]:.1f}（P1 は {h['P1']:.1f}）"))
    for sd in (255, 256):
        T = BIG[BIG.くじ == sd]
        L.append((f"くじ{sd} でも守りを通り、S が P1 を上回る", bool(safe(f0)[c]) and score(f0)[c] > score(f0)["P1"], f"{score(f0)[c]:.1f}（P1 は {score(f0)['P1']:.1f}、このくじで選ばれるのは {pick(f0)}）"))
print("\n選んだ決まり", c)
pd.DataFrame([dict(線=a, 判定="○" if b else "×", 数字=x) for a, b, x in L]).to_csv(os.path.join(OUT, "lines_again.csv" if MODE == "sum" else "lines.csv"), index=False)
for a, b, x in L:
    print("○" if b else "×", a, "　", x)
