#!/usr/bin/env python3
"""昼の株の範囲（501〜2000位か2001〜3000位）を、毎年1月に直前3年の成績で選び直す（第180部、2026-12-25）。計画書 research/day_pool.md。

使い方（引数の並びは pv_lab.py と同じ）
  python3 -I -W ignore project/tools/px_lab.py run  <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/px_lab.py list <kn の npz> <sv の npz> <kw の npz> <置き場>
  python3 -I -W ignore project/tools/px_lab.py close <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足の場所>
  python3 -I -W ignore project/tools/px_lab.py fill <kn の npz> <sv の npz> <kw の npz> <置き場> <1時間足の場所>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG]
import pv_lab as V                                                       # noqa: E402
S, D, P, M, W, K, Q, F, R, stab, s3 = V.S, V.D, V.P, V.M, V.S.W, V.K, V.Q, V.F, V.R, V.stab, V.s3
ML, OUT = ARG[3], os.path.join(HERE, "..", "research", "day_pool")
POOL = {0: "501〜2000位", 1: "2001〜3000位"}
NAME = {10: "形 K", 5: "形 K5"}


def legs(way):
    """{(範囲, 銘柄の数): (1口ぶんの月の円, 1ティックの円)}。2018年までは第177部の式、2019年からは way の式"""
    out = {}
    keep = D.DIR
    for years, lo, hi in ((range(2014, 2019), 60, 120), (range(2019, 2027), 120, 216)):
        D.DIR = keep if years[0] < 2019 else os.path.join(ML, V.WAYS[way])
        if not os.path.exists(os.path.join(D.DIR, "tab.npz")):
            os.symlink(os.path.join(keep, "tab.npz"), os.path.join(D.DIR, "tab.npz"))
        D.load(years)
        for k in POOL:
            for n in (10, 5):
                r, c = (Q.month(v)[lo:hi] for v in D.play(k, n, R.PUT * S.NIGHT[n])[:2])
                a, b = out.setdefault((k, n), (np.full(216, np.nan), np.full(216, np.nan)))
                live = np.cumsum(np.abs(r)) > 0                          # 2001〜3000位は、表が2015年から
                a[lo:hi], b[lo:hi] = np.where(live, r, np.nan) / S.NIGHT[n], np.where(live, c, np.nan) / S.NIGHT[n]
    D.DIR = keep
    return out


def choose(L, n, back):
    """年ごとに選んだ範囲と、つないだ月の円・1ティック（2001〜3000位は2ティック）の円"""
    x, c, pick = np.zeros(216), np.zeros(216), {}
    for Y in range(2019, 2027):
        a, b = (Y - 2009 - back) * 12, (Y - 2009) * 12
        w = {}
        for k in POOL:
            v = (L[k, n][0] - L[k, n][1])[a:b]
            v = v[np.isfinite(v)]
            w[k] = stab(v) if len(v) >= 12 else -9
        k = max(w, key=w.get)
        pick[Y] = k
        x[b:b + 12], c[b:b + 12] = L[k, n][0][b:b + 12], L[k, n][1][b:b + 12] * (2 if k else 1)
    return np.nan_to_num(x), np.nan_to_num(c), pick


def shift(v, t):
    """平均だけを、もうけゼロ・1ティックの費用だけ残った所まで下げる"""
    return v - v[120:215].mean() - t[120:215].mean()


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, Z, L, rows = np.load(ARG[1]), F.draws(), [], {}, []
    for w in ("元", "乱数1", "乱数2", "別の道具"):
        if os.path.exists(os.path.join(ML, V.WAYS[w], "score_2019.npz")):
            L[w] = legs(w)
    M.ready()
    for n in (10, 5):
        a, d, b, tile = S.NIGHT[n], 1.25, (4 - S.NIGHT[n] - 1.25) / 3, (lambda v: np.tile(v, (S.HOLD, 1)))
        n0, nt = D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
        go = lambda u, cu, v, cv, t: Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(u), cu), (tile(d * v), cv), (tile(S.yields(b, t)), .75)], dr)      # noqa: E731, B023
        res = {}
        for w, G in L.items():
            for back in ((3, 1, 2, 4, 5) if w == "元" else (3,)):
                x, c, pick = choose(G, n, back)
                res[w, back] = (go(n0, .748, x, .75, 2.), x, c, pick)
                q = res[w, back][0]
                rows.append(dict(形=NAME[n], 学び方=w, 見る年数=back, 範囲="・".join("小" if k else "大" for k in pick.values()), 昼だけ=stab(x[120:215]), 昼の1年=12 * d * x[120:215].mean(), 厳しい=q["割り引き十二月"], 窓=q["一位の窓"], 二〇一九年から=q["二〇一九年から"], 一年=q["割り引き一年"], 悪い5=q["悪い5パーセント"], マイナス=q["マイナスの見込み"]))
        o, x, c, pick = res["元", 3]
        bad, dead, both = go(n0 - nt, .597, x - c, .75, 4.), go(shift(n0, nt), 1., x, .75, 2.), go(shift(n0, nt), 1., shift(x, c), 1., 2.)
        z = x.copy()
        z[120:215] += x[192:215].mean() - x[120:215].mean()
        late = go(n0, .748, z, 1., 2.)
        lo, hold = ((3.25, 4.22, 4.55), 3.13) if n == 10 else ((3.14, 3.85, 4.41), 3.02)
        k4, k7 = [res["元", v][0]["割り引き十二月"] for v in (1, 2, 4, 5)], [res[w, 3][0]["割り引き十二月"] for w in L if w != "元"]
        T = [(f"1. {lo[0]}・{lo[1]}・{lo[2]}以上", o["割り引き十二月"] >= lo[0] and round(o["一位の窓"], 2) >= lo[1] and round(o["二〇一九年から"], 2) >= lo[2], s3(o)),
             ("2. 約定が不利（小さい株は2ティック）でも2.38以上", bad["割り引き十二月"] >= 2.38, s3(bad)),
             ("3a. 夜が止まっても、マイナス20%以下・真ん中プラス", dead["マイナスの見込み"] <= 20 and dead["割り引き一年"] > 0, f"{dead['割り引き一年']:,.0f}円・{dead['マイナスの見込み']:.1f}%"),
             ("3b. 夜も昼も止まっても、真ん中がプラス", both["割り引き一年"] > 0, f"{both['割り引き一年']:,.0f}円・{both['マイナスの見込み']:.1f}%"),
             (f"4. 見る年数が1・2・4・5年でも {lo[0]} 以上", min(k4) >= lo[0], "・".join(f"{v:.2f}" for v in k4)),
             (f"6. 昼が2025〜26年の平均のままでも {hold} 以上", late["割り引き十二月"] >= hold, s3(late)),
             (f"7. 学び方を変えても {lo[0]} 以上", len(k7) == 3 and min(k7) >= lo[0], "・".join(f"{v:.2f}" for v in k7))]
        print(f"\n{NAME[n]}：年ごとの範囲", {Y: POOL[k] for Y, k in pick.items()})
        for v in T:
            print("○" if v[1] else "×", v[0], "：", v[2])
            Z.append(dict(形=NAME[n], 線=v[0], 通ったか=bool(v[1]), 数字=v[2]))
        print("　1年", f"{o['割り引き一年']:,.0f}円、悪い5% {o['悪い5パーセント']:,.0f}円、マイナス{o['マイナスの見込み']:.2f}%、一番深い月末 {o['一番深い月末']:,.0f}円、2027年に使う範囲", POOL[int(stab((L['元'][1, n][0] - L['元'][1, n][1])[180:215]) > stab((L['元'][0, n][0] - L['元'][0, n][1])[180:215]))])
    pd.DataFrame(Z).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    print(X.round(2).to_string(index=False))


def small(n):
    """2001〜3000位の、2024年12月末からの取引"""
    D.load(range(2024, 2027))
    B = D.play(1, n, R.PUT * S.NIGHT[n])[4]
    s, j, q, px, x = B[:, 0].astype(int), B[:, 2].astype(int), B[:, 3], B[:, 4], B[:, 5]
    k = (M.DAY[s] >= np.datetime64("2024-12-26")) & (M.DAY[s] < np.datetime64("2026-12-01"))
    return s[k], j[k], (q * px)[k], x[k]


def listing():
    u = sorted({str(K.CODE[c]) for n in (10, 5) for c in small(n)[1]})
    open(os.path.join(D.DIR, "codes_A.txt"), "w").write(" ".join(u))
    print("1時間足が要る銘柄", len(u))


def first(c, s, dn):
    """その日の前場に売買があったか・15時より後に売買があったか（1・0。1時間足が無ければ欠け）"""
    am, pm = np.full(len(s), np.nan), np.full(len(s), np.nan)
    for a in np.unique(c):
        f = os.path.join(ARG[4], f"{K.CODE[a]}.npz")
        if not os.path.exists(f):
            continue
        h = np.load(f)
        k = (h["o"] > 0) & (h["v"] > 0)
        d, sec = h["t"][k] // 86400, h["t"][k] % 86400
        A, B, U = set(d[sec < 11.6 * 3600].tolist()), set(d[sec >= 15 * 3600].tolist()), set((h["t"] // 86400).tolist())
        for q in np.flatnonzero(c == a):
            x = int(dn[s[q]])
            if x in U:
                am[q], pm[q] = x in A, x in B
    return am, pm


def fill():
    dn, rows, Z = None, [], []
    for n in (10, 5):
        s, c, y, _ = small(n)
        if dn is None:
            dn = np.load(ARG[0])["days"].astype(int)
            O, C, _, O5, C5 = M.hourly(ARG[4])
        S.ARG[4:] = [ARG[4]]
        half = {a: S.noon(str(K.CODE[a])) for a in np.unique(c)}
        h = np.array([half[a].get(int(dn[b]), np.nan) for a, b in zip(c, s)])
        h[np.abs(h / O[s, c] - 1) > .3] = np.nan
        ok = np.isfinite(O5[s, c]) & np.isfinite(C5[s, c]) & np.isfinite(O[s, c]) & np.isfinite(C[s, c])
        av = lambda a, b, k: 100 * ((b / a - 1)[k] * y[k]).sum() / y[k].sum()      # noqa: E731, B023
        h2 = np.isfinite(h) & np.isfinite(O[s, c]) & np.isfinite(C[s, c])
        r = dict(銘柄=n, 売買の数=len(s), 値段のそろった割合=100 * ok.mean(), 公式の値段=av(O[s, c], C[s, c], ok), 数分ずれて買う=av(O5[s, c], C[s, c], ok), 売るのも数分前=av(O5[s, c], C5[s, c], ok), 十二時半で売る=av(O[s, c], h, h2))
        am, pm = first(c, s, dn)
        x, nx = C[s, c] / O[s, c] - 1, np.nan_to_num(M.N[np.minimum(s + 1, len(M.DAY) - 1), c])
        have = np.isfinite(am) & np.isfinite(x)                          # 1時間足が取れた日だけで比べる
        true, real = (x * y)[have].sum(), (np.where(am, np.where(pm, x, (1 + x) * (1 + nx) - 1), 0) * y)[have].sum()
        r.update(前場に売買なし=100 * (am[have] == 0).mean(), 十五時より後に売買なし=100 * (pm[have] == 0).mean(), 引けで売れた銘柄だけの昼=av(O[s, c], C[s, c], have & (pm == 1)), 売れなかった銘柄の昼=av(O[s, c], C[s, c], have & (pm == 0)), 本当に売れる分だけ=100 * real / y[have].sum())
        Z.append(dict(銘柄=n, 線="8. 引けで売れない銘柄を翌朝に売っても70%以上が残る", 通ったか=bool(real >= .7 * true), 数字=f"{100 * real / true:.0f}%"))
        rows.append(r)
        Z.append(dict(銘柄=n, 線="5. 寄りの数分後に買っても60%以上が残る", 通ったか=bool(r["数分ずれて買う"] >= .6 * r["公式の値段"]), 数字=f"{100 * r['数分ずれて買う'] / r['公式の値段']:.0f}%"))
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "fill.csv"), index=False)
    pd.DataFrame(Z).to_csv(os.path.join(OUT, "fill_lines.csv"), index=False)
    print(X.round(3).to_string(index=False), "\n", Z)


def close():
    """引け（15時より後）と前場に、本当に売買があったか：昼の株（501〜2000位）と、形 D・D5 の夜の株"""
    D.load(range(2024, 2027))
    dn, lo, hi, rows = np.load(ARG[0])["days"].astype(int), np.datetime64("2024-12-26"), np.datetime64("2026-12-01"), []

    def show(nm, c, s, y, r):
        am, pm = first(c, s, dn)
        h = np.isfinite(am)
        av = lambda k: 100 * (r[k] * y[k]).sum() / max(y[k].sum(), 1)    # noqa: E731
        rows.append(dict(何を=nm, 件数=int(h.sum()), 前場に売買なし=100 * (am[h] == 0).mean(), 十五時より後に売買なし=100 * (pm[h] == 0).mean(), 成績=av(h), 十五時より後に売買ありの成績=av(h & (pm == 1)), なしの成績=av(h & (pm == 0)), なしを数えないと残る割合=100 * (r * y)[h & (pm == 1)].sum() / (r * y)[h].sum()))

    for n in (10, 5):
        B = D.play(0, n, R.PUT * S.NIGHT[n])[4]
        s, j = B[:, 0].astype(int), B[:, 2].astype(int)
        k = (M.DAY[s] >= lo) & (M.DAY[s] < hi)
        show(f"昼の株 {n}銘柄（売る日）", j[k], s[k], (B[:, 3] * B[:, 4])[k], B[:, 5][k])
    old = R.PUT
    for n in (10, 5):
        R.PUT = S.NIGHT[n] * old
        bk = P.play("main", n)[0]["L 半分ずつ"][2]
        R.PUT = old
        d, e, c, y, g = (np.concatenate(v) for v in zip(*[(np.full(len(b[2]), b[0]), np.full(len(b[2]), b[1]), b[2], b[4], np.nan_to_num(b[5])) for b in bk]))
        k = (M.DAY[d] >= lo) & (M.DAY[e] < hi)
        show(f"夜の株 {n}銘柄（買う日）", c[k], d[k], y[k], g[k])
        show(f"夜の株 {n}銘柄（売る日）", c[k], e[k], y[k], g[k])
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "real_close.csv"), index=False)
    print(X.round(3).to_string(index=False))


def again():
    """線8の測り直し：1時間足に引けの板寄せが入っていないので、日足の終値が最後の足と違えば「引けで約定があった」と数える"""
    dn, a, rows = np.load(ARG[0])["days"].astype(int), np.load(ARG[0]), []
    C = a["C"]
    for n in (10, 5):
        s, c, y, x = small(n)
        am, pm = first(c, s, dn)
        last = np.full(len(s), np.nan)
        for q in np.unique(c):
            f = os.path.join(ARG[4], f"{K.CODE[q]}.npz")
            if os.path.exists(f):
                h = np.load(f)
                k = (h["o"] > 0) & (h["v"] > 0)
                d, w = h["t"][k] // 86400, h["c"][k]
                for i in np.flatnonzero(c == q):
                    b = np.searchsorted(d, dn[s[i]], side="right") - 1
                    if b >= 0 and d[b] == dn[s[i]]:
                        last[i] = w[b]
        g = np.abs(C[s, c] / last - 1)
        am, sold = am == 1, (pm == 1) | ((g > 2e-4) & (g < .3))
        nx, have = np.nan_to_num(M.N[np.minimum(s + 1, len(M.DAY) - 1), c]), np.isfinite(pm)
        real = np.where(am, np.where(sold, x, (1 + x) * (1 + nx) - 1), 0)
        q = 100 * (real * y)[have].sum() / (x * y)[have].sum()
        rows.append(dict(銘柄=n, 件数=int(have.sum()), 十五時より後の足なし=100 * (pm[have] == 0).mean(), 引けの約定が確かめられない=100 * (~sold[have]).mean(), 前場に売買なし=100 * (~am[have]).mean(), 公式の値段=100 * (x * y)[have].sum() / y[have].sum(), 本当に売れる分だけ=100 * (real * y)[have].sum() / y[have].sum(), 残る割合=q, 通ったか=bool(q >= 70)))
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "fill_again.csv"), index=False)
    print(X.round(3).to_string(index=False))


if __name__ == "__main__":
    dict(run=run, list=listing, fill=fill, close=close, again=again)[CMD]()
