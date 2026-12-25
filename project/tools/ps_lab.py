#!/usr/bin/env python3
"""昼の株を足す厚さを、2018年までの数字と守りの線だけで決める（第178部、2026-12-25）。計画書 research/day_size.md。

使い方（引数の並びは pq_lab.py と同じ）
  python3 -I -W ignore project/tools/ps_lab.py choose <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/ps_lab.py run    <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/ps_lab.py years  <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/ps_lab.py list   <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/ps_lab.py fill   <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足の場所>
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:4]]
import pq_lab as D                                                       # noqa: E402
P, M, W, K, Q, F, R, A, HOLD, stab, r4, s3 = D.P, D.M, D.W, D.K, D.Q, D.F, D.R, D.A, D.HOLD, D.stab, D.r4, D.s3
ML, DAYDIR, OUT = ARG[3], D.DIR, os.path.join(HERE, "..", "research", "day_size")
NIGHT, SIZES = {10: 1.75, 5: 1.5}, (0, .5, .75, 1.0, 1.25)
NAME = {10: "形 J", 5: "形 J5"}
_Y = {}


def yields(b, t):
    if (b, t) not in _Y:
        _Y[b, t] = Q.month(A.leg(3, 0, one=b * R.PUT / 9, times=t)[0])
    return _Y[b, t]


def early(n, put):
    """2014〜18年の夜の株（点数 L。その年より前だけで学んだ点数）の、月の円と1ティックの円"""
    z, E = np.load(os.path.join(ML, "tab_main.npz")), [np.load(os.path.join(ML, f"early_{Y}.npz")) for Y in range(2014, 2019)]
    e, lin, tree = (np.concatenate([q[k] for q in E]) for k in ("e", "lin", "tree"))
    i, s, j = z["i"][e], z["s"][e], z["j"][e]
    r, t, st = np.zeros(len(M.DAY)), np.zeros(len(M.DAY)), np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        if M.DAY[s[a]] >= np.datetime64("2019-01-01"):
            continue
        o = a + np.argsort(-(P.pos(lin[a:b]) + P.pos(tree[a:b])), kind="stable")[:n]
        g = W.N[s[a], j[o]]
        y = np.minimum(np.floor(put / n / W.YEN[i[a] - 1, j[o]]), 99) * R.LAST[i[a], j[o]] * np.isfinite(g)
        r[s[a]], t[s[a]] = (np.nan_to_num(g) * y).sum(), (W.TICK[i[a], j[o]] * y).sum()
    return Q.month(r), Q.month(t)


def choose():
    """2016年1月〜2018年12月（6つの柱が全部そろう3年）だけで、昼の厚さを選ぶ"""
    os.makedirs(OUT, exist_ok=True)
    D.load(range(2014, 2019))
    H, rows = np.load(ARG[1]), []
    m = slice(84, 120)                                                   # 2009年1月＝0
    h = slice(72, 108)                                                   # 国内だけの形の表は2010年1月＝0
    for n, a in NIGHT.items():
        n0, nt = early(n, a * R.PUT)
        x, c = (Q.month(v) for v in D.play(0, n, R.PUT)[:2])
        for d in SIZES:
            b = (4 - a - d) / 3
            q = {}
            for k, bad in (("ふつう", 0), ("1ティック不利", 1)):
                y = n0 - bad * nt + d * (x - bad * c) + yields(b, 4.0 if bad else 2.0)
                L = [H["b"][i][h] + H["e"][i][h] + .75 * b * (H["g"][i][h] + H["t"][i][h]) + y[m] for i in range(24)]
                q[k], q[k + "の1年"] = np.median([stab(v) for v in L]), np.median([v.mean() * 12 for v in L])
            rows.append(dict(形=NAME[n], 昼の口=d, 残りの口=b, **q))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "choose.csv"), index=False)
    print(T.round(3).to_string(index=False))
    pick = {str(n): float(T[(T.形 == NAME[n]) & (T.昼の口 > 0)].sort_values("1ティック不利").iloc[-1].昼の口) for n in NIGHT}
    json.dump(pick, open(os.path.join(OUT, "pick.json"), "w"))
    print("選んだ昼の口：", {NAME[int(k)]: v for k, v in pick.items()})


def total(n, a, d, **kw):
    """夜 a 口・昼 d 口・残り3つに等分した時の、全体の数字"""
    z = np.load(os.path.join(DAYDIR, f"month_{n}.npz"))
    s = R.PUT * (1.75 if n == 10 else 1.5)
    if (n, a) not in total.N:
        total.N[n, a] = D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
    n0, nt = total.N[n, a]
    x, c = z["yen"] * d * R.PUT / s, z["tick"] * d * R.PUT / s
    b, tile = (4 - a - d) / 3, (lambda v: np.tile(v, (HOLD, 1)))
    off = lambda v, t: v - v[120:215].mean() - t[120:215].mean()         # noqa: E731
    V = dict(ふつう=(n0, .748, x, .75, 2.), 約定が不利=(n0 - nt, .597, x - c, .75, 4.), 夜が効かない=(off(n0, nt), 1., x, .75, 2.), 昼が効かない=(n0, .748, off(x, c), 1., 2.), 夜も昼も効かない=(off(n0, nt), 1., off(x, c), 1., 2.), 夜と昼のもうけが半分=(n0 - .5 * n0[120:215].mean(), .748, x - .5 * x[120:215].mean(), .75, 2.))
    return {k: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(v), cv), (tile(w), cw), (tile(yields(b, t)), .75)], dr) for k, (v, cv, w, cw, t) in V.items()}


total.N = {}


def run():
    global H, dr
    M.ready()
    H, dr = np.load(ARG[1]), F.draws()
    pick, rows, L = json.load(open(os.path.join(OUT, "pick.json"))), [], []
    for n, a in NIGHT.items():
        d = pick[str(n)]
        q = total(n, a, d)
        rows += [dict(形=NAME[n], 場合=k, 夜の口=a, 昼の口=d, **v) for k, v in q.items()]
        o, w, x, y, b, h = (q[k] for k in ("ふつう", "約定が不利", "夜が効かない", "昼が効かない", "夜も昼も効かない", "夜と昼のもうけが半分"))
        want = (3.25, 4.22, 4.55) if n == 10 else (3.14, 3.85, 4.41)
        Z = [(f"1. {want[0]}以上・窓{want[1]}以上・2019年から{want[2]}以上", o["割り引き十二月"] >= want[0] and round(o["一位の窓"], 2) >= want[1] and round(o["二〇一九年から"], 2) >= want[2], s3(o)),
             ("2. どの約定も1ティック不利でも2.38以上", w["割り引き十二月"] >= 2.38, s3(w)),
             ("3. 夜が止まっても、マイナスの年20%以下・真ん中プラス", x["マイナスの見込み"] <= 20 and x["割り引き一年"] > 0, f"{x['割り引き一年']:,.0f}円・{x['マイナスの見込み']:.1f}%"),
             ("4. 夜と昼が両方止まっても、真ん中がプラス", b["割り引き一年"] > 0, f"{b['割り引き一年']:,.0f}円・{b['マイナスの見込み']:.1f}%"),
             ("5. 夜と昼のもうけが両方とも半分でも1.887以上", h["割り引き十二月"] >= 1.887, s3(h))]
        print(f"\n{NAME[n]}：夜 {a * R.PUT:,.0f}円（1銘柄{a * R.PUT / n:,.0f}円）、昼 {d * R.PUT:,.0f}円（1銘柄{d * R.PUT / n:,.0f}円）、高配当株・金・暗号資産 {(4 - a - d) / 3 * R.PUT:,.0f}円ずつ")
        for v in Z:
            print("○" if v[1] else "×", v[0], "：", v[2])
            L.append(dict(形=NAME[n], 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
        print("　1年", f"{o['割り引き一年']:,.0f}円、悪い5% {o['悪い5パーセント']:,.0f}円、マイナス{o['マイナスの見込み']:.2f}%、一番深い月末 {o['一番深い月末']:,.0f}円")
    pd.DataFrame(L).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    print(T.drop(columns=["二一から二三年", "二四から二六年"]).round(2).to_string(index=False))


def years():
    """割り引き前の、年ごとの全体の円（形 J・J5 と、形 D・D5）"""
    M.ready()
    H, pick, rows = np.load(ARG[1]), json.load(open(os.path.join(OUT, "pick.json"))), []
    for n, a in NIGHT.items():
        z, s, n0 = np.load(os.path.join(DAYDIR, f"month_{n}.npz")), R.PUT * a, D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"][0]
        for nm, d in ((NAME[n], pick[str(n)]), ({10: "形 D", 5: "形 D5"}[n], 0.)):
            b = (4 - a - d) / 3
            v = np.median([(H["b"][i] + H["e"][i] + .75 * b * (H["g"][i] + H["t"][i]))[108:203] for i in range(24)], 0) + (n0 + z["yen"] * d * R.PUT / s + yields(b, 2.0))[120:215]
            rows.append(dict(形=nm, **{str(Y): v[12 * (Y - 2019):12 * (Y - 2018)].sum() for Y in range(2019, 2027)}, 負けた月=int((v < 0).sum()), 一番悪い月=v.min()))
        rows.append(dict(形=f"昼の株だけ（{NAME[n]} の中）", **{str(Y): (z["yen"] * pick[str(n)] * R.PUT / s)[120 + 12 * (Y - 2019):min(120 + 12 * (Y - 2018), 215)].sum() for Y in range(2019, 2027)}))
    T = pd.DataFrame(rows)
    T.round(0).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(T.round(0).to_string(index=False))


def trades(n):
    t = pd.read_csv(os.path.join(DAYDIR, f"trades_{n}.csv"), dtype={"銘柄": str}, parse_dates=["売買の日"])
    return t[(t.売買の日 >= "2024-12-26") & (t.売買の日 < "2026-12-01")]


def listing():
    u = sorted({c for n in NIGHT for c in trades(n).銘柄})
    m = sorted({c for c in trades(10).query("売買の日 >= '2026-11-26'").銘柄})
    open(os.path.join(DAYDIR, "codes.txt"), "w").write("H1 " + " ".join(u) + "\nM1 " + " ".join(m) + "\n")
    print("1時間足が要る銘柄", len(u))


def noon(code):
    """12時30分の始まりの値段（1時間足の、12時から15時24分までの最初の値段）。日ごと"""
    f = os.path.join(ARG[4], code + ".npz")
    if not os.path.exists(f):
        return {}
    h = np.load(f)
    s = h["t"] % 86400
    k = (h["o"] > 0) & (s >= 12 * 3600) & (s < 15.4 * 3600)
    dd, a = np.unique(h["t"][k] // 86400, return_index=True)
    return dict(zip(dd.tolist(), h["o"][k][a].tolist()))


def fill():
    """1時間足で：数分ずれた値段で買って売った時、12時30分に売った時"""
    M.ready()
    dn, code = np.load(ARG[0])["days"].astype(int), {str(c): k for k, c in enumerate(K.CODE)}
    O, C, _, O5, C5 = M.hourly(ARG[4])
    rows = []
    for n in NIGHT:
        t = trades(n)
        s, c, y = np.searchsorted(dn, t.売買の日.to_numpy().astype("datetime64[D]").astype(int)), t.銘柄.map(code).to_numpy(), (t.株数 * t.寄りの値段).to_numpy()
        half = {a: noon(str(K.CODE[a])) for a in np.unique(c)}
        h = np.array([half[a].get(int(dn[b]), np.nan) for a, b in zip(c, s)])
        h[np.abs(h / O[s, c] - 1) > .3] = np.nan
        ok = np.isfinite(O5[s, c]) & np.isfinite(C5[s, c]) & np.isfinite(O[s, c]) & np.isfinite(C[s, c])
        av = lambda a, b, k: 100 * ((b / a - 1)[k] * y[k]).sum() / y[k].sum()      # noqa: E731, B023
        h2 = np.isfinite(h) & np.isfinite(O[s, c]) & np.isfinite(C[s, c])
        rows.append(dict(銘柄=n, 売買の数=len(t), 値段のそろった割合=100 * ok.mean(), 公式の値段=av(O[s, c], C[s, c], ok), 数分ずれて買う=av(O5[s, c], C[s, c], ok), 売るのも数分前=av(O5[s, c], C5[s, c], ok), 引けで売る=av(O[s, c], C[s, c], h2), 十二時半で売る=av(O[s, c], h, h2)))
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "fill.csv"), index=False)
    print(X.round(3).to_string(index=False))


if __name__ == "__main__":
    dict(choose=choose, run=run, years=years, list=listing, fill=fill)[CMD]()
