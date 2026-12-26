#!/usr/bin/env python3
"""やめる線に当たったあとの決まりを7通り比べる（第253部、2026-12-27）。計画書 research/after_line.md。

使い方：python3 -I -W ignore project/tools/tf_lab.py <柱の npz（half/legs.npz）>
        … tf_lab.py <柱の npz> <4・5・10銘柄の柱の npz>    ほかの形にも F を使ってよいか（後から足した確かめ）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, "..", "research")
OUT = os.path.join(DOC, "after_line")
os.makedirs(OUT, exist_ok=True)
Z = {k: v for f in sys.argv[1:3] for k, v in np.load(f).items()}
BASE, BOX, N, YEARS = 975_000., 168_750., 40_000, 5
POOL = .000103 * 245 / 12 * 1.25 * BOX                                   # 昼の株が、市場の上がりだけでもらっている1か月の円（第231部）
WEAK = dict(v=.038, w=.038, y=.038, d=.066, h=.066)                      # 1年ごとの弱まり（第231部）
KIND = dict(b="fx", e="fx", v="st", w="st", d="st", h="st", y="hold", g="hold", a="comp")
s = 70_312 / BOX
FORM = {"形 N5 夕方版": (dict(b=1, e=1, v=1.5, d=1, y=s, g=s), 60_000., "形 N5 夕方版"), "形 N5 週末版": (dict(b=1, e=1, w=1.5, h=1, y=s, g=s), 75_000., "形 N5 週末版"),
        "形 V6 夕方版": (dict(a=.5, b=1, e=1, v=1.5, d=1), 70_000., "形 N5 夕方版")}
t = lambda y, g: dict(b=1, e=1, y=y / BOX, g=g / BOX)                      # noqa: E731
D_ = lambda q: dict(b=1, e=1, y=q / BOX, g=q / BOX, t=q / BOX)            # noqa: E731
REST = {"形 N 夕方版": (dict(**t(51_875, 51_875), n10e=1, d10e=1), 55_000., "形 N 夕方版"), "形 N30 夕方版": (dict(**t(49_375, 49_375), n10e=1, d5e=1), 65_000., "形 N 夕方版"),
        "形 D 夕方版": (dict(**D_(126_562), n10e=1), 60_000., "形 D 夕方版"), "形 D5 夕方版": (dict(**D_(140_625), n5e=1), 55_000., "形 D5 夕方版"),
        "形 D4 夕方版": (dict(**D_(140_625), n4e=1), 55_000., "形 D4 夕方版"), "形 N 週末版": (dict(**t(51_875, 51_875), n10w=1, d10w=1), 80_000., "形 N 週末版"),
        "形 D 週末版": (dict(**D_(126_562), n10w=1), 70_000., "形 D 週末版"), "形 D5 週末版": (dict(**D_(140_625), n5w=1), 65_000., "形 D 週末版"),
        "形 D4 週末版": (dict(**D_(140_625), n4w=1), 65_000., "形 D 週末版"), "形 V6 週末版": (dict(a=.5, b=1, e=1, w=1.5, h=1), 80_000., "形 N5 週末版")}
NIGHT, NOON = {"v", "w", *(f"n{n}{e}" for n in (4, 5, 10) for e in "ew")}, {"d", "h", *(f"d{n}{e}" for n in (5, 10) for e in "ew")}
WEAK, KIND = {**WEAK, **{k: .038 for k in NIGHT}, **{k: .066 for k in NOON}}, {**KIND, "t": "comp", **{k: "st" for k in NIGHT | NOON}}
WORLD = {1: "ふつう", 2: "追い風なし", 3: "2年目に夜と昼が消える", 4: "2年目に全部消える", 5: "2年目から手元の約定だけ悪い"}
RULE = ("A", "B", "C", "D", "D1", "E", "F")
ALL = {**FORM, **REST}
EASY = "A F E D D1 C B".split()

rng = np.random.default_rng(252)                                         # 第252部と同じ道
RI, ST = rng.integers(0, 144, N), rng.integers(0, 93, (N, 4 * YEARS))
MI = (ST[:, :, None] + np.arange(3)).reshape(N, 12 * YEARS)
YR = np.arange(12 * YEARS) // 12
dead = lambda k: np.broadcast_to(np.ravel(Z["dead_" + k]), (144,)) if np.ravel(Z["dead_" + k]).size > 1 else np.full(144, float(Z["dead_" + k]))      # noqa: E731


def level(k, w):
    """柱 k の、年ごとの平均（1口・1か月の円）。w は世界の番号（0 は、世界5の紙の上の数字）"""
    y = Z["y_" + k]
    mean, late = y.mean(1), y[:, -23:].mean(1)
    base = np.minimum(float(Z["cut_" + k]) * mean, late)
    if w == 2:
        base = np.full(144, float(Z["mu_" + k])) if "mu_" + k in Z else 0 * base if k in "abgt" else base - (POOL if k in NOON else 0)
    v = np.array([base * (1 - WEAK.get(k, 0.)) ** t for t in range(YEARS)]).T
    if (w == 3 and k in NIGHT | NOON) or (w == 4 and k in NIGHT | NOON | set("ybe")):
        v[:, 1:] = dead(k)[:, None]
    if w == 5 and k in NIGHT | NOON:
        v[:, 1:] = 2 * dead(k)[:, None]
    return v


def paths(form, w):
    o = {g: np.zeros((N, 12 * YEARS)) for g in ("fx", "st", "hold", "comp")}
    for k, q in ALL[form][0].items():
        y = Z["y_" + k]
        o[KIND[k]] += q * ((y - y.mean(1, keepdims=True))[RI[:, None], MI] + level(k, w)[RI][:, YR])
    return o


def power():
    """上位50銘柄の、月ごとの成績（2019-01〜2026-11 の95か月、夜と昼）と、始まりの12か月、直近の強さ"""
    B = pd.read_csv(os.path.join(DOC, "shelf_life", "daily.csv"))
    m = B[["夜", "昼"]].groupby(B.日.str[:7]).mean()
    J = json.load(open(os.path.join(DOC, "shelf_life", "forms.json")))
    return m["2019-01":"2026-11"].to_numpy(), m["2025-12":"2026-11"].to_numpy(), J


HM, H0, JS = power()


def check(form, w):
    """月末ごとの、診断が×かどうか"""
    f, base = JS["形"][ALL[form][2]], JS["直近の強さ"]
    live = np.ones(12 * YEARS)
    if w in (3, 4):
        live[12:] = 0
    t, dev = 0, HM - HM.mean(0)
    for q, (k, fall) in enumerate((("夜", .038), ("昼", .066))):
        x = dev[MI, q] + base[k] * (1 - fall) ** YR * live
        x = np.cumsum(np.concatenate([np.zeros((N, 1)), np.broadcast_to(H0[:, q], (N, 12)), x], 1), 1)
        t = t + f[k] * ((x[:, 12:] - x[:, :-12]) / 12)[:, 1:] / base[k]
    w0 = np.array(f["分位"]) + f["昼の範囲"]
    g = np.linspace(-2e5, 4e5, 6001)
    ng = np.array([(np.median(w0 + a) < 5e4) or 100 * np.interp(0, w0 + a, np.linspace(0, 1, len(w0))) > 20 for a in g])
    return t < g[np.flatnonzero(ng).max() + 1]


def tax(G):
    own = np.maximum(G["fx"], 0) + np.maximum(G["comp"], 0)
    small = own <= 200_000
    t = np.maximum(G["fx"], 0) * np.where(small, .05, .20315) + np.maximum(G["comp"], 0) * np.where(small, .10, .20 * 1.021 + .10)
    return t + .20315 * np.maximum(G["st"] + G["hold"], 0)


def walk(rule, U, paper, bad, line):
    """1つの決まりで5年歩く。(5年後の合計, やめになったか, 線に当たった回数, 全量でない月の割合)"""
    line = line * (1.5 if rule == "F" else np.inf if rule == "E" else 1.)
    size, live = np.ones(N), np.ones(N, bool)
    cum, top, hits, state, clock, book, lost = (np.zeros(N) for _ in range(7))
    G, wealth, less, when = {g: np.zeros(N) for g in U}, np.full(N, BASE), np.zeros(N), np.full(N, 99.)
    tot = sum(U.values())
    for m in range(12 * YEARS):
        for g in G:
            G[g] += size * U[g][:, m]
        less += size < 1
        on = live & (state == 0)
        cum = np.where(on, cum + tot[:, m], cum)
        top = np.maximum(top, cum)
        hit = on & (top - cum >= line)
        hits += hit
        wait = live & (state == 1)                                       # この月は、当たった後の待ちの状態だった
        if rule == "B":
            book, clock = np.where(wait, book + paper[:, m], 0.), np.where(wait, clock + 1, 0.)
            back = wait & (clock >= 3) & (book >= line / 2)
        elif rule == "C":
            book, clock = np.where(wait, book + size * tot[:, m], 0.), np.where(wait, clock + 1, 0.)
            look = wait & (clock == 3)
            back = look & (book > 0)
            again = look & (book <= 0)
            live &= ~(again & (lost == 1))                               # 続けて2回マイナス
            lost = np.where(back, 0, np.where(again, 1, lost))
            book, clock = np.where(look, 0., book), np.where(look, 0., clock)
        else:
            back = np.zeros(N, bool)
        if rule in "AF":
            live &= ~hit
        elif rule in ("D", "D1"):
            if rule == "D1":
                live &= ~(hit & (hits >= 2))
            top = np.where(hit, cum, top)
        elif rule in "BC":
            state = np.where(hit, 1., np.where(back, 0., state))
            cum, top = np.where(back, 0., cum), np.where(back, 0., top)
        if bad is not None:
            live &= ~bad[:, m]
        when = np.where(~live & (when == 99), m + 1, when)
        size = np.where(~live, 0., np.where(state == 1, .25 if rule == "C" else 0., 1.))
        if m % 12 == 11:
            wealth += sum(G.values()) - tax(G)
            G = {g: np.zeros(N) for g in U}
    walk.when = when
    return wealth, ~live, hits, less / (12 * YEARS)


def rest():
    """ほかの形を A と F だけで数える。止まるまでの月（だめになった月＝13か月目から）も出す"""
    rows, L = [], []
    for form, (_, line, _) in ALL.items():
        for w, nm in WORLD.items():
            U, bad = paths(form, w), check(form, w)
            for r in "AF":
                a, out, hits, less = walk(r, U, None, bad, line)
                late = walk.when[walk.when > 12] - 12
                rows.append(dict(形=form, 線=line * (1.5 if r == "F" else 1) / 1e4, 世界=w, 名=nm, 決まり=r, 平均=a.mean() / 1e4, 真ん中=np.median(a) / 1e4, 悪い5=np.quantile(a, .05) / 1e4, やめになった=100 * out.mean(),
                                 止まるまでの月=np.median(late) if w > 2 else np.nan, 止まるまでの月_九割=np.quantile(late, .9) if w > 2 else np.nan))
        q = pd.DataFrame(rows).query("形 == @form").set_index(["世界", "決まり"])
        ok = [all(q.at[(w, "F"), "悪い5"] >= .9 * BASE / 1e4 for w in (3, 4, 5)), q.at[(1, "F"), "やめになった"] <= 10, all(q.at[(w, "F"), "平均"] >= q.at[(w, "A"), "平均"] for w in (1, 2))]
        L.append(dict(形=form, 守り="○" if ok[0] else "×", やめ10パーセント以下="○" if ok[1] else "×", 平均="○" if ok[2] else "×", 使う線=line * (1.5 if all(ok) else 1) / 1e4))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "rest.csv"), index=False)
    pd.DataFrame(L).to_csv(os.path.join(OUT, "rest_lines.csv"), index=False)
    print(T.round(1).to_string(index=False))
    print(pd.DataFrame(L).to_string(index=False))
    print("\n4分の1で始めている間に、線（全量に直した額）に当たる割合")
    for form in ("形 N5 夕方版", "形 N5 週末版", "形 V6 夕方版", "形 N 夕方版"):
        line = ALL[form][1]
        for nm, w in (("癖が残っている", 1), ("はじめから手元の約定が悪い", 5)):
            U = paths(form, w)
            c = np.cumsum(sum(U.values())[:, 12 * (w == 5):], 1)[:, :6]
            fall = np.maximum(np.maximum.accumulate(c, 1), 0) - c
            print(form, nm, {f"{line * m / 1e4:.2f}万円": [round(100 * (fall[:, :n].max(1) >= line * m).mean(), 1) for n in (3, 6)] for m in (1, 1.5)}, "（3か月、6か月）")


if len(sys.argv) > 2:
    rest()
    sys.exit()


rows = []
for form, (_, line, _) in FORM.items():
    for w, nm in WORLD.items():
        U = paths(form, w)
        paper = sum(paths(form, 1).values()) if w == 5 else sum(U.values())
        bad = check(form, w)
        if form == "形 N5 夕方版" and w == 1:                              # 検算：診断を使わない A は、第252部の「引き出す」と同じになるはず
            a, out, *_ = walk("A", U, paper, None, line)
            print("検算（第252部：真ん中177.7・悪い5% 112.5・止まった33.2%）", round(np.median(a) / 1e4, 1), round(np.quantile(a, .05) / 1e4, 1), round(100 * out.mean(), 1))
        for r in RULE:
            a, out, hits, less = walk(r, U, paper, bad, line)
            rows.append(dict(形=form, 世界=w, 名=nm, 決まり=r, 平均=a.mean() / 1e4, 真ん中=np.median(a) / 1e4, 悪い5=np.quantile(a, .05) / 1e4, 悪い1=np.quantile(a, .01) / 1e4, やめになった=100 * out.mean(),
                             当たった=100 * (hits > 0).mean(), 全量でない月=100 * less.mean(), 診断の罰=100 * bad.any(1).mean()))
T = pd.DataFrame(rows)
T.round(3).to_csv(os.path.join(OUT, "rules.csv"), index=False)
print(T.round(1).to_string(index=False))


def pick(form):
    t = T[T.形 == form].set_index(["世界", "決まり"])
    safe = [r for r in RULE if all(t.at[(w, r), "悪い5"] >= .9 * BASE / 1e4 for w in (3, 4, 5))]
    mean = {r: (t.at[(1, r), "平均"] + t.at[(2, r), "平均"]) / 2 for r in RULE}
    if not safe:
        return None, safe, mean, t
    top = max(mean[r] for r in safe)
    return next(r for r in EASY if r in safe and mean[r] >= top - 1.0), safe, mean, t


r, safe, mean, t = pick("形 N5 夕方版")
print("守りを通った決まり", safe, "　世界1と2の平均", {k: round(v, 1) for k, v in mean.items()}, "　選んだ決まり", r)
M = pd.read_csv(os.path.join(DOC, "whole_2008", "months.csv"), index_col=0)["形 N5"]


def real(rule, line=60_000.):
    """本当の2003年5月〜2008年12月。診断はずっと○とみなす"""
    v, size, cum, top, state, clock, book, lost, hits, o = M.to_numpy(), 1., 0., 0., 0, 0, 0., 0, 0, []
    line *= 1.5 if rule == "F" else 1e9 if rule == "E" else 1
    for x in v:
        o.append(size * x)
        if state == 0:
            cum += x
            top = max(top, cum)
            if top - cum >= line:
                hits += 1
                if rule in "AF" or (rule == "D1" and hits >= 2):
                    state, size = 9, 0.
                elif rule in ("D", "D1"):
                    top = cum
                else:
                    state, size, clock, book = 1, .25 if rule == "C" else 0., 0, 0.
        elif state == 1:
            clock, book = clock + 1, book + x
            if (rule == "B" and clock >= 3 and book >= line / 2) or (rule == "C" and clock == 3 and book > 0):
                state, size, cum, top = 0, 1., 0., 0.
            elif rule == "C" and clock == 3:
                lost += 1
                clock, book = 0, 0.
                if lost == 2:
                    state, size = 9, 0.
    return pd.Series(o, index=M.index)


R = {k: real(k) for k in RULE}
print("本当の2008年2〜12月（万円）", {k: round(v["2008-02":"2008-12"].sum() / 1e4, 1) for k, v in R.items()})
pd.DataFrame(R).round(0).to_csv(os.path.join(OUT, "real_2008.csv"))
L = []
if r:
    q = lambda w, k, c: t.at[(w, k), c]                                  # noqa: E731
    L.append(("a 世界1で「やめ」になる道が10%以下", q(1, r, "やめになった") <= 10, f"{q(1, r, 'やめになった'):.1f}%（A は {q(1, 'A', 'やめになった'):.1f}%）"))
    L.append(("b 世界1と2の両方で、平均が A より5万円以上多い", all(q(w, r, "平均") - q(w, "A", "平均") >= 5 for w in (1, 2)), "・".join(f"{q(w, r, '平均') - q(w, 'A', '平均'):+.1f}" for w in (1, 2))))
    L.append(("c 世界3〜5の悪い5%が、A より5万円を超えて悪くならない", all(q(w, r, "悪い5") - q(w, "A", "悪い5") >= -5 for w in (3, 4, 5)), "・".join(f"{q(w, r, '悪い5') - q(w, 'A', '悪い5'):+.1f}" for w in (3, 4, 5))))
    d = []
    for f in ("形 N5 週末版", "形 V6 夕方版"):
        r2, safe2, mean2, _ = pick(f)
        best = max([mean2[k] for k in safe2] or [np.nan])
        d.append((r in safe2 and best - mean2[r] <= 1.5, f"{f}：守りを通った {safe2}、いちばん良い決まりとの差 {best - mean2[r]:.1f}万円、選ばれるのは {r2}"))
    L.append(("d 週末版と V6 でも守りを通り、差が1.5万円以内", all(a for a, _ in d), "／".join(b for _, b in d)))
    x = R[r]["2008-02":"2008-12"].sum() / 1e4
    L.append(("e 本当の2008年で A より多い", x > 0, f"{x:+.1f}万円"))
pd.DataFrame([dict(線=a, 判定="○" if b else "×", 数字=c) for a, b, c in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
for a, b, c in L:
    print("○" if b else "×", a, "　", c)
