#!/usr/bin/env python3
"""手引きの始め方（1株 → 4分の1 → 全量、やめる線つき）をそのまま通した最初の1年（第273部、2026-12-27）。計画書 research/first_year.md

使い方：python3 -I -W ignore project/tools/ty_lab.py <柱の npz（half/legs.npz）> <4・5・10銘柄の柱の npz>
月の道の作り方は tf_lab.py（第252・253部）と同じ。"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from month_end import FULL, QUARTER, judge  # noqa: E402

DOC = os.path.join(HERE, "..", "research")
OUT = os.path.join(DOC, "first_year")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
Z = {k: v for f in sys.argv[1:3] for k, v in np.load(f).items()}
BASE, BOX, N, YEARS = 975_000., 168_750., 40_000, int(os.environ.get("YEARS", 3))      # 年の数は、tz_lab.py から変えて使う
POOL = .000103 * 245 / 12 * 1.25 * BOX
s = 70_312 / BOX
hold = lambda y, g: dict(b=1, e=1, y=y / BOX, g=g / BOX)                   # noqa: E731
FORM = {"形 N5 夕方版": (dict(**hold(70_312, 70_312), v=1.5, d=1), "N5", 0, "形 N5 夕方版"), "形 N 夕方版": (dict(**hold(51_875, 51_875), n10e=1, d10e=1), "N", 0, "形 N 夕方版"),
        "形 V6 夕方版": (dict(a=.5, b=1, e=1, v=1.5, d=1), "V6", 0, "形 N5 夕方版"), "形 N5 週末版": (dict(**hold(70_312, 70_312), w=1.5, h=1), "N5", 1, "形 N5 週末版"),
        "形 D 夕方版": (dict(**hold(126_562, 126_562), t=126_562 / BOX, n10e=1), "D", 0, "形 D 夕方版")}
NIGHT, NOON = {"v", "w", "n10e"}, {"d", "h", "d10e"}
WEAK = {**{k: .038 for k in NIGHT | {"y"}}, **{k: .066 for k in NOON}}
KIND = {**dict(b="fx", e="fx", y="hold", g="hold", a="van", t="comp"), **{k: "st" for k in NIGHT | NOON}}
WORLD = {"これから": 1., "半分": .5, "追い風なし": None, "全部止まった": 0.}

rng = np.random.default_rng(252)                                         # 第252・253部と同じくじ（5年ぶん引いて、はじめの3年を使う）
RI, ST = rng.integers(0, 144, N), rng.integers(0, 93, (N, 20))
MI = (ST[:, :, None] + np.arange(3)).reshape(N, 60)[:, :12 * YEARS]
YR = np.arange(12 * YEARS) // 12
dead = lambda k: np.broadcast_to(np.ravel(Z["dead_" + k]), (144,)) if "dead_" + k in Z else np.zeros(144)      # noqa: E731


def level(k, w):
    """柱 k の、時刻の組ごと・年ごとの1か月の平均（1口の円）"""
    y = Z["y_" + k]
    base = np.minimum(float(Z["cut_" + k]) * y.mean(1), y[:, -23:].mean(1))
    if w == "半分":
        base = .5 * base
    elif w == "追い風なし":
        base = np.full(144, float(Z["mu_" + k])) if "mu_" + k in Z else 0 * base if k in "abgt" else base - (POOL if k in NOON else 0)
    elif w == "全部止まった":
        return np.repeat(np.array(dead(k))[:, None], YEARS, 1)
    return np.array([base * (1 - WEAK.get(k, 0.)) ** t for t in range(YEARS)]).T


def paths(form, w):
    o = {g: np.zeros((N, 12 * YEARS)) for g in ("fx", "st", "hold", "comp", "van")}
    for k, q in FORM[form][0].items():
        y = Z["y_" + k]
        o[KIND[k]] += q * ((y - y.mean(1, keepdims=True))[RI[:, None], MI] + level(k, w)[RI][:, YR])
    return o


B = pd.read_csv(os.path.join(DOC, "shelf_life", "daily.csv"))
B = B[["夜", "昼"]].groupby(B.日.str[:7]).mean()
HM, H0, JS = B["2019-01":"2026-11"].to_numpy(), B["2025-12":"2026-11"].to_numpy(), json.load(open(os.path.join(DOC, "shelf_life", "forms.json")))


def ill(form, w):
    """月末ごとの、健康診断が×かどうか（tf_lab.check と同じ式。効き目は、はじめから世界の割合）"""
    f, near = JS["形"][FORM[form][3]], JS["直近の強さ"]
    live, t, dev = 1. if WORLD[w] is None else WORLD[w], 0, HM - HM.mean(0)
    for q, (k, fall) in enumerate((("夜", .038), ("昼", .066))):
        x = dev[MI, q] + near[k] * (1 - fall) ** YR * live
        x = np.cumsum(np.concatenate([np.zeros((N, 1)), np.broadcast_to(H0[:, q], (N, 12)), x], 1), 1)
        t = t + f[k] * ((x[:, 12:] - x[:, :-12]) / 12)[:, 1:] / near[k]
    w0, g = np.array(f["分位"]) + f["昼の範囲"], np.linspace(-2e5, 4e5, 6001)
    ng = np.array([(np.median(w0 + a) < 5e4) or 100 * np.interp(0, w0 + a, np.linspace(0, 1, len(w0))) > 20 for a in g])
    return t < g[np.flatnonzero(ng).max() + 1]


def tax(G):
    own = np.maximum(G["fx"], 0) + np.maximum(G["comp"] + G["van"], 0)
    small = own <= 200_000
    t = np.maximum(G["fx"], 0) * np.where(small, .05, .20315) + np.maximum(G["comp"] + G["van"], 0) * np.where(small, .10, .20 * 1.021 + .10)
    return t + .20315 * np.maximum(G["st"] + G["hold"], 0)


def walk(form, U, bad, ramp=True):
    """手引きのとおりに歩く。月ごとの円（柱の種類ごと）、月ごとの大きさ（0 やめた、.01 1株、.25、1）"""
    _, key, week, _ = FORM[form]
    full, quarter = FULL[key][week] * 1e4, QUARTER[key][week] * 1e4
    M = 12 * YEARS
    size, step = np.full((N, M + 1), 1.), np.zeros(N)                    # step：いまの大きさになってからの月数
    if ramp:
        size[:, 0] = .01
    cum, top, got = np.zeros(N), np.zeros(N), np.zeros((N, M))
    home = U["fx"] + U["st"] + U["hold"] + U["comp"]
    for m in range(M):
        z = size[:, m]
        run, q, a, one = z > 0, z == .25, z == 1, z == .01
        got[:, m] = np.where(q, .25 * home[:, m], np.where(a, home[:, m] + U["van"][:, m], 0.))      # 判定に使う月の円。4分の1の間は Vantage を入れない
        cum, step = cum + got[:, m], step + 1
        top = np.maximum(top, cum)
        out = run & (bad[:, m] | (q & (top - cum >= quarter)) | (a & (top - cum >= full)))
        look = q & ~out & (step % 3 == 0)
        out |= look & (step >= 6) & (got[:, max(m - 5, 0):m + 1].sum(1) < 0)
        up = (look & ~out & (got[:, max(m - 2, 0):m + 1].sum(1) > 0)) | (one & ~out)
        size[:, m + 1] = np.where(out | (z == 0), 0., np.where(up, np.where(one, .25, 1.), z))
        cum, top, step = (np.where(up, 0., v) for v in (cum, top, step))
    size = size[:, :M]
    k = np.where(size == .01, 0., size)
    G = {g: U[g] * (k if g != "van" else size > 0) for g in U}            # Vantage は、はじめから同じ大きさ。やめたら一緒に止める
    return G, size


def test(form, U, bad, G, size, n=2000):
    """月末の判定の道具に、道の口座の合計を入れて、同じ動きになるかを見る"""
    _, key, week, _ = FORM[form]
    home, wrong, months = sum(G[g] for g in ("fx", "st", "hold", "comp")), 0, 0
    name = {.01: "1株", .25: "4分の1", 1.: "全量", 0.: "やめた"}
    put = {.01: 80_000., .25: 243_750., 1.: 975_000. - (137_500. if key == "V6" else 0)}
    for i in range(n):
        R, have, v, prev = [], 0., 0., None
        for m in range(12 * YEARS):
            z = float(size[i, m])
            if z == 0:
                break
            add = put[z] - (put[prev] if prev else 0) if z != prev else 0.
            add_v = 137_500. if key == "V6" and m == 0 else 0.
            have, v, prev = have + add + float(home[i, m]), v + add_v + float(G["van"][i, m]), z
            R.append(dict(月=str(m + 1), 量=name[z], 証券=.7 * have, 国内FX=.3 * have, 入金=add, 診断="×" if bad[i, m] else "", Vantage=v, V入金=add_v))
        for m, a in enumerate(judge(R, key, bool(week))):
            nxt = float(size[i, m + 1]) if m + 1 < 12 * YEARS else None
            if nxt is None:
                continue
            say = {0: float(size[i, m]), 1: .25, 2: 1., 3: .25, 9: 0.}[a[3]]
            months += 1
            wrong += say != nxt
    return wrong, months


def main():
    rows, curve, tool = [], [], []
    for form in FORM:
        for w in WORLD:
            U, bad = paths(form, w), ill(form, w)
            for way in ("手引き", "はじめから全量"):
                G, size = walk(form, U, bad, way == "手引き")
                tot = sum(G.values())
                y1 = tot[:, :12].sum(1)
                net = y1 - tax({g: G[g][:, :12].sum(1) for g in G})
                rows.append(dict(形=form, 世界=w, 始め方=way, 真ん中=np.median(y1) / 1e4, 悪い5=np.quantile(y1, .05) / 1e4, 良い5=np.quantile(y1, .95) / 1e4, マイナス=100 * (y1 < 0).mean(),
                                 手取り=np.median(net) / 1e4, 手取り悪い5=np.quantile(net, .05) / 1e4, 五か月目に全量=100 * (size[:, 4] == 1).mean(), 一年でやめた=100 * (size[:, 11] == 0).mean(),
                                 三年の合計=np.median(tot.sum(1)) / 1e4, 三年の悪い5=np.quantile(tot.sum(1), .05) / 1e4))
                if way == "手引き":
                    c = np.cumsum(tot[:, :12], 1) / 1e4
                    curve += [dict(形=form, 世界=w, 月=m + 1, 真ん中=np.median(c[:, m]), 悪い5=np.quantile(c[:, m], .05), 良い5=np.quantile(c[:, m], .95), 全量の割合=100 * (size[:, m] == 1).mean(), やめた割合=100 * (size[:, m] == 0).mean()) for m in range(12)]
                    if form in ("形 N5 夕方版", "形 V6 夕方版", "形 N5 週末版"):
                        tool.append((form, w, *test(form, U, bad, G, size)))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "table.csv"), index=False)
    pd.DataFrame(curve).round(3).to_csv(os.path.join(OUT, "months.csv"), index=False)
    print(T.round(1).to_string(index=False))
    print(pd.DataFrame(curve).query("形 == '形 N5 夕方版'").round(1).to_string(index=False))
    print("道具の答えのちがい（形、世界、ちがった月、くらべた月）", tool)
    q = T.set_index(["形", "世界", "始め方"]).loc["形 N5 夕方版"]
    a, z, fa, fz = q.loc[("これから", "手引き")], q.loc[("全部止まった", "手引き")], q.loc[("これから", "はじめから全量")], q.loc[("全部止まった", "はじめから全量")]
    L = [("1. これから：真ん中12万円以上、マイナス2%以下", a.真ん中 >= 12 and a.マイナス <= 2, f"{a.真ん中:.1f}万円、{a.マイナス:.1f}%"),
         ("2. 全部止まった：損の真ん中が3万円より浅く、悪い5%が10万円より浅い", z.真ん中 > -3 and z.悪い5 > -10, f"{z.真ん中:.1f}万円、{z.悪い5:.1f}万円"),
         ("3. これから：5か月目に全量が90%以上、まちがってやめるのが3%以下", a.五か月目に全量 >= 90 and a.一年でやめた <= 3, f"{a.五か月目に全量:.1f}%、{a.一年でやめた:.1f}%"),
         ("4. はじめから全量とくらべ、もうけ65%以上・損は半分以下", a.真ん中 >= .65 * fa.真ん中 and z.真ん中 >= .5 * fz.真ん中, f"{100 * a.真ん中 / fa.真ん中:.0f}%、損 {z.真ん中:.1f} と {fz.真ん中:.1f}万円"),
         ("5. 月末の道具の答えが全部同じ", sum(t[2] for t in tool) == 0, f"{sum(t[3] for t in tool):,}か月のうち、ちがい{sum(t[2] for t in tool)}")]
    pd.DataFrame([dict(線=a, 判定="○" if b else "×", 数字=c) for a, b, c in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for a, b, c in L:
        print("○" if b else "×", a, "：", c)
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    main()
