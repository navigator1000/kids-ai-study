#!/usr/bin/env python3
"""週末だけの注文で回す形 P：週末の夜の株（点数 L）＋月曜の寄りで入れ替える「学ぶ株」（点数 S）（第183部、2026-12-25）。計画書 research/weekend_only.md。

使い方（<置き場> は pz_lab.py と同じ）
  python3 -I -W ignore project/tools/qa_lab.py choose <kn の npz> <sv の npz> <kw の npz> <置き場>
    2018年までの数字だけで、お金の割り方を並べる
  python3 -I -W ignore project/tools/qa_lab.py run    <kn の npz> <sv の npz> <kw の npz> <置き場>
    2019年からを1回だけ開ける
  python3 -I -W ignore project/tools/qa_lab.py more   <kn の npz> <sv の npz> <kw の npz> <置き場>
    後から足した確かめ（入れ替えの曜日）
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "none", *ARG[:4]]
import pz_lab as Z                                                       # noqa: E402
OUT = os.path.join(HERE, "..", "research", "weekend_only")
KIND = {"形 P": (10, 8), "形 P5": (5, 5)}                                 # 週末の夜の銘柄、学ぶ株の1週ぶんの銘柄
PICK = [1.75, 1.5, 0., .375]                                             # 夜（形 D と同じ）・学ぶ株・高配当株・金と暗号資産（口）
WEEKS, GAP = 2, .15                                                      # 持つ週、寄りで買えないとみなす上げ
D0 = np.datetime64


def start(last=None):
    global S, P, W, Q, R, F, D, stab, s3, HOLD, day, T, H, WE
    Z.lab()
    S, P, W, Q, R, F, D, stab, s3, HOLD = Z.S, Z.P, Z.W, Z.Q, Z.R, Z.F, Z.D, Z.stab, Z.s3, Z.HOLD
    Z.ready(last)
    day, T, H = Z.day, Z.T, np.load(ARG[1])
    WE = np.r_[0, (day[1:] - day[:-1]).astype(int)] >= 3                 # 売る日が、前の営業日から3日以上あとの晩


def weekly(B, put, n, shift=0, rng=None, close=False, book=None, end=None):
    """毎週、最初の営業日（＋shift 日）の寄りで、2週間前に買った n 銘柄を売り、点数の上から n 銘柄を買う。日ごとの円（費用の前）と、1ティックの円（買いと売りの合計）
    同じ寄りで売ったお金は使えないので、枠は3つ（1つは休み）。close：売った日の引けで買う（枠は2つ）"""
    r, c, own, end = np.zeros(T), np.zeros(T), [], end or T
    ds = np.array(sorted(B))                                             # 取引のあった日だけ（値段の記録には、取引のない祝日が混じっている）
    w = (day[ds] - D0("2009-01-05")).astype(int) // 7
    st = np.flatnonzero(np.r_[True, w[1:] != w[:-1]])
    fst = [int(ds[min(a + shift, b - 1)]) for a, b in zip(st, np.r_[st[1:], len(ds)])]
    one = put / (WEEKS + (not close)) / n
    for q, d in enumerate(fst):
        if d >= end:
            continue
        e = fst[q + WEEKS] if q + WEEKS < len(fst) else T
        own = [h for h in own if h[0] >= d]                              # けさ売る銘柄は、買い直さない
        j, yen, tk = B[d]
        k = np.flatnonzero((yen <= one) & ~np.isin(j, [x for h in own for x in h[1]]))
        k = rng.permutation(k)[:n] if rng is not None else k[:n]
        k = k[~Z.UP[d, j[k]]] if close else k[Z.HN[d, j[k]] < GAP]
        j, tk = j[k], tk[k]
        y = np.floor(one / yen[k]) * (W.YEN[d, j] if close else yen[k] * (1 + Z.HN[d, j]))
        v, on, ex = np.ones(len(j)), np.ones(len(j), bool), np.full(len(j), T)
        c[d] += (y * tk).sum()
        for u in range(d, end):
            if u > d:
                g = np.where(on, Z.HN[u, j], 0)
                r[u] += (y * v * g).sum()
                v = v * (1 + g)
            if u >= e:                                                   # 売る朝。寄らない銘柄は、寄る朝まで持つ
                s = on & (Z.OPEN[u, j] | (u >= e + 10))
                c[u] += (y * v * tk)[s].sum()
                ex[s], on = u, on & ~s
            if not on.any():
                break
            if u == d and close:
                continue
            g = np.where(on, Z.X[u, j], 0)
            r[u] += (y * v * g).sum()
            v = v * (1 + g)
        own.append((int(ex.max(initial=e)) if len(j) else e, j.tolist()))
        if book is not None:
            book += [(d, x, a_, b_, w_ - 1, t_) for x, a_, b_, w_, t_ in zip(ex, j, y, v, tk)]
    return r, c


def early(n, put):
    """2014〜18年の、週末の晩だけの夜の株（点数 L）の、月の円と1ティックの円"""
    z, E = np.load(os.path.join(ARG[3], "tab_main.npz")), [np.load(os.path.join(ARG[3], f"early_{Y}.npz")) for Y in range(2014, 2019)]
    e, lin, tree = (np.concatenate([q[k] for q in E]) for k in ("e", "lin", "tree"))
    i, s, j = z["i"][e], z["s"][e], z["j"][e]
    r, t, st = np.zeros(T), np.zeros(T), np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    for a, b in zip(st, np.r_[st[1:], len(i)]):
        if s[a] >= T or not WE[s[a]]:
            continue
        o = a + np.argsort(-(P.pos(lin[a:b]) + P.pos(tree[a:b])), kind="stable")[:n]
        g = W.N[s[a], j[o]]
        y = np.minimum(np.floor(put / n / W.YEN[i[a] - 1, j[o]]), 99) * R.LAST[i[a], j[o]] * np.isfinite(g)
        r[s[a]], t[s[a]] = (np.nan_to_num(g) * y).sum(), (W.TICK[i[a], j[o]] * y).sum()
    return Q.month(r), Q.month(t)


def choose():
    """2016〜18年の安定度を、割り方ごとに並べる。使う割り方は PICK に固定（夜のお金は形 D と同じ。いちばん良い割り方との差を見る）"""
    os.makedirs(OUT, exist_ok=True)
    start("2019-01-01")
    B, rows, m, h, pick = Z.table(range(2014, 2019)), [], slice(84, 120), slice(72, 108), {}
    for nm, (n, w) in KIND.items():
        N, G = early(n, R.PUT), [Q.month(v) for v in weekly(B, R.PUT, w)]
        v = G[0] - G[1]
        print(nm, "2014〜18年：週末の夜だけ", round(stab(N[0][60:120]), 2), "　学ぶ株だけ", round(stab(v[60:120]), 2), "（往復4ティック", round(stab((v - G[1])[60:120]), 2), "）　月の相関", round(np.corrcoef(N[0][60:120], v[60:120])[0, 1], 2))
        for a in (1., 1.5, 1.75, 2., 2.5):
            for t in (0., 1., 1.5, 2.):
                left = 4 - a - t
                if left < .5:
                    continue
                for c in (0., left / 3):
                    g, q = (left - c) / 2, []
                    for bad in (0, 1):
                        y = a * (N[0] - bad * N[1]) + t * (G[0] - (1 + bad) * G[1]) + (S.yields(c, 4.0 if bad else 2.0) if c else 0)
                        q.append(np.median([stab(H["b"][i][h] + H["e"][i][h] + .75 * g * (H["g"][i][h] + H["t"][i][h]) + y[m]) for i in range(24)]))
                    rows.append(dict(形=nm, 夜の口=a, 学ぶ株の口=t, 高配当株の口=c, 金と暗号資産の口=g, ふつう=q[0], 約定が不利=q[1]))
    X = pd.DataFrame(rows)
    X.round(4).to_csv(os.path.join(OUT, "choose.csv"), index=False)
    for nm in KIND:
        x = X[X.形 == nm].sort_values("約定が不利", ascending=False)
        print(x.head(4).round(3).to_string(index=False))
        print("使う割り方\n", x[(x.夜の口 == PICK[0]) & (x.学ぶ株の口 == PICK[1]) & (x.高配当株の口 == PICK[2])].round(3).to_string(index=False))
        pick[nm] = PICK
    json.dump(pick, open(os.path.join(OUT, "pick.json"), "w"), ensure_ascii=False)


def run():
    start()
    B, dr, pick = Z.table(range(2014, 2027)), F.draws(), json.load(open(os.path.join(OUT, "pick.json")))
    tile, on, old = (lambda v: np.tile(v, (HOLD, 1))), slice(120, 215), slice(60, 120)
    rows, one, L, Y = [], [], [], {}
    for nm, (n, w) in KIND.items():
        a, t, c, g = pick[nm]
        put = R.PUT
        R.PUT = a * put
        o = P.play("main", n)[0]["L 半分ずつ"]
        R.PUT = put
        n0, nt = (Q.month(np.where(WE, v, 0)) for v in o[:2])
        book = []
        r, k = weekly(B, t * put, w, book=book)
        m, f = Q.month(r), Q.month(k)
        v, u = m - f, m - 2 * f
        cut, bad = (float(np.clip(x[old].mean() / x[on].mean(), 0, .75)) if x[on].mean() > 0 else .75 for x in (v, u))
        rng, lot = np.random.default_rng(183 + n), []
        B2 = {d: q for d, q in B.items() if day[d] >= D0("2018-12-10")}
        for _ in range(100):
            x, y = weekly(B2, t * put, w, rng=rng)
            lot.append(stab((Q.month(x) - Q.month(y))[on]))
        alt = []
        for sh in (1, 2, 3):
            x, y = weekly(B, t * put, w, shift=sh)
            alt.append(stab((Q.month(x) - Q.month(y))[on]))
        x, y = weekly(B, t * put, w, close=True)
        cl = Q.month(x) - Q.month(y)
        b = pd.DataFrame(book, columns=["買う日", "売る日", "銘柄", "円", "成績", "ティック"])
        b = b[(b.売る日 < T) & (day[b.買う日] >= D0("2019-01-01"))]
        one.append(dict(形=nm, 学ぶ株だけ=stab(v[on]), 往復四ティック=stab(u[on]), 二一から二三年=stab(v[144:180]), 二四から二六年=stab(v[180:215]), 一位の窓=stab(v[173:215]), 二〇一四から一八年=stab(v[old]), くじの95=np.quantile(lot, .95), 火から木曜=np.mean(alt), 月曜の引けで買う=stab(cl[on]), 学ぶ株の一年=v[on].mean() * 12, 学ぶ株の悪い月=v[on].min(), 割り引き=cut, 割り引き_不利=bad,
                        一回の平均=100 * b.成績.mean(), 勝ち=100 * (b.成績 > 0).mean(), 回=len(b), 夜だけ=stab(n0[on]), 夜の一年=n0[on].mean() * 12, 月の相関=np.corrcoef(n0[on], v[on])[0, 1]))
        Y[nm + "：週末の夜"], Y[nm + "：学ぶ株"] = n0, v
        off = n0 - n0[on].mean() - nt[on].mean(), v - m[on].mean()
        C = dict(ふつう=(n0, .748, v, cut, 2.), 約定が不利=(n0 - nt, .597, u, bad, 4.), 夜が止まる=(off[0], 1., v, cut, 2.), 学ぶ株が止まる=(n0, .748, off[1], 1., 2.), 両方止まる=(off[0], 1., off[1], 1., 2.), 月曜の引けで買う=(n0, .748, cl, cut, 2.))
        q = {kk: Q.total(H, dict(s=0, g=.75 * g, t=.75 * g), [(tile(x), p), (tile(y), p2)] + ([(tile(S.yields(c, tm)), .75)] if c else []), dr) for kk, (x, p, y, p2, tm) in C.items()}
        rows += [dict(形=nm, 場合=kk, 夜の口=a, 学ぶ株の口=t, 高配当株の口=c, 金と暗号資産の口=g, **x) for kk, x in q.items()]
        z = one[-1]
        a0, bd, x1, x2, x3 = (q[kk] for kk in ("ふつう", "約定が不利", "夜が止まる", "学ぶ株が止まる", "両方止まる"))
        yen = lambda x: f"{x['割り引き一年']:,.0f}円・{x['マイナスの見込み']:.1f}%"      # noqa: E731
        ok = lambda x: x["割り引き一年"] > 0 and x["マイナスの見込み"] <= 20      # noqa: E731
        for ln, good, tx in (("1a. 2.46以上・窓3.17以上・2019年から3.57以上（形 T を超える）", a0["割り引き十二月"] >= 2.46 and round(a0["一位の窓"], 2) >= 3.17 and round(a0["二〇一九年から"], 2) >= 3.57, s3(a0)),
                             ("1b. 2.10以上・窓3.06以上・2019年から3.18以上（週末だけの形でいちばん）", a0["割り引き十二月"] >= 2.10 and round(a0["一位の窓"], 2) >= 3.06 and round(a0["二〇一九年から"], 2) >= 3.18, s3(a0)),
                             ("2. 約定が不利でも1.887以上", bd["割り引き十二月"] >= 1.887, s3(bd)),
                             ("3. 片方が止まっても、真ん中がプラス・マイナスの年20%以下", ok(x1) and ok(x2), f"夜が止まる {yen(x1)}、学ぶ株が止まる {yen(x2)}"),
                             ("4. 両方止まっても、真ん中がプラス", x3["割り引き一年"] > 0, yen(x3)),
                             ("5. 学ぶ株だけで1.0以上・前後半0.5以上・くじの95%点より上", z["学ぶ株だけ"] >= 1 and min(z["二一から二三年"], z["二四から二六年"]) >= .5 and z["学ぶ株だけ"] > z["くじの95"], f"{z['学ぶ株だけ']:.2f}（{z['二一から二三年']:.2f}・{z['二四から二六年']:.2f}）、くじ{z['くじの95']:.2f}"),
                             ("6. 火〜木曜の寄りで入れ替えても、学ぶ株の安定度が80%以上残る", z["火から木曜"] >= .8 * z["学ぶ株だけ"], f"{z['火から木曜']:.2f}（{'・'.join(f'{x:.2f}' for x in alt)}）")):
            L.append(dict(形=nm, 線=ln, 通ったか=bool(good), 数字=tx))
            print("○" if good else "×", nm, ln, "：", tx)
        print("　1年", f"{a0['割り引き一年']:,.0f}円、悪い5% {a0['悪い5パーセント']:,.0f}円、マイナス{a0['マイナスの見込み']:.2f}%、一番深い月末 {a0['一番深い月末']:,.0f}円")
        home = np.median([(H["b"][i] + H["e"][i] + .75 * g * (H["g"][i] + H["t"][i]))[108:203] for i in range(24)], 0)
        Y[nm + "：全体（割り引き前）"] = np.r_[np.full(120, np.nan), home + (n0 + v)[on] + (S.yields(c, 2.0)[on] if c else 0), np.nan]
    pd.DataFrame(L).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "totals.csv"), index=False)
    pd.DataFrame(one).round(4).to_csv(os.path.join(OUT, "alone.csv"), index=False)
    print(pd.DataFrame(rows).drop(columns=["二一から二三年", "二四から二六年", "夜の口", "学ぶ株の口", "高配当株の口"]).round(2).to_string(index=False))
    print(pd.DataFrame(one).round(3).T.to_string(header=False))
    V = pd.DataFrame({k: [np.nansum(v[12 * (y - 2009):min(12 * (y - 2008), 215)]) for y in range(2019, 2027)] for k, v in Y.items()}, index=range(2019, 2027)).round(-2).astype(int)
    V.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print(V.T.to_string())


def more():
    """後から足した確かめ（判定は変えない）：入れ替えの曜日を替えた時と、5つの曜日の平均にした時の、全体の数字"""
    start()
    B, dr, rows, on, old = Z.table(range(2014, 2027)), F.draws(), [], slice(120, 215), slice(60, 120)
    tile = lambda v: np.tile(v, (HOLD, 1))                               # noqa: E731
    for nm, (n, w) in KIND.items():
        a, t, c, g = PICK
        put = R.PUT
        R.PUT = a * put
        o = P.play("main", n)[0]["L 半分ずつ"]
        R.PUT = put
        n0 = Q.month(np.where(WE, o[0], 0))
        V = {}
        for sh in range(5):
            x, y = weekly(B, t * put, w, shift=sh)
            V["月火水木金"[sh] + "曜の寄り"] = Q.month(x) - Q.month(y)
        V["5つの曜日の平均"] = np.mean(list(V.values()), 0)
        for k, v in V.items():
            cut = float(np.clip(v[old].mean() / v[on].mean(), 0, .75))
            q = Q.total(H, dict(s=0, g=.75 * g, t=.75 * g), [(tile(n0), .748), (tile(v), cut)], dr)
            rows.append(dict(形=nm, 入れ替え=k, 学ぶ株だけ=stab(v[on]), 二〇一四から一八年=stab(v[old]), 割り引き=cut, 割り引き十二月=q["割り引き十二月"], 一位の窓=q["一位の窓"], 二〇一九年から=q["二〇一九年から"], 割り引き一年=q["割り引き一年"], マイナスの見込み=q["マイナスの見込み"]))
    X = pd.DataFrame(rows)
    X.round(3).to_csv(os.path.join(OUT, "weekdays.csv"), index=False)
    print(X.round(2).to_string(index=False))


if __name__ == "__main__":
    dict(choose=choose, run=run, more=more)[CMD]()
