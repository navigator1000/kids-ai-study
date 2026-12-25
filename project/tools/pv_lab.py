#!/usr/bin/env python3
"""昼の株の点数 H を、別の学び方で作り直しても、形 J・J5 が形 D・D5 を超えるか（第179部、2026-12-25）。計画書 research/day_shake.md。

使い方（<置き場> は pq_lab.py と同じ場所。学び直した点数は <置き場>/day_<名前>/ に書く）
  python3 -I -W ignore project/tools/pv_lab.py learn <kn の npz> <sv の npz> <kw の npz> <置き場> <seed1|seed2|lgb> <年,年,…> [<lightgbm の場所>]
  python3 -I -W ignore project/tools/pv_lab.py run   <kn の npz> <sv の npz> <kw の npz> <置き場>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
sys.argv = ["x", "run", *ARG[:4]]
import ps_lab as S                                                       # noqa: E402
D, P, M, K, Q, F, R, stab, s3 = S.D, S.P, S.M, S.K, S.Q, S.F, S.R, S.stab, S.s3
ML, OUT = ARG[3], os.path.join(HERE, "..", "research", "day_shake")
WAYS = {"元": "day", "数え直し": "rd", "乱数1": "day_seed1", "乱数2": "day_seed2", "別の道具": "day_lgb"}


def learn():
    """pq_lab.py の learn と同じ行・同じ答えで、木の作り方だけを変える（足し算の式は同じなので使い回す）"""
    way, d = ARG[4], os.path.join(ML, "day_" + ARG[4])
    os.makedirs(d, exist_ok=True)
    if way == "lgb":
        sys.path.insert(0, ARG[6])
        import lightgbm as g
        make = lambda: g.LGBMRegressor(max_depth=5, num_leaves=31, n_estimators=200, learning_rate=.05, min_child_samples=2000, min_child_weight=0, reg_lambda=50., random_state=0, n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True)      # noqa: E731
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor
        make = lambda: HistGradientBoostingRegressor(**{**P.TREE, "random_state": int(way[-1])})      # noqa: E731
    z, X = np.load(os.path.join(D.DIR, "tab.npz")), np.load(os.path.join(D.DIR, "tab_X.npy"), mmap_mode="r")
    s, g_, y, yr = z["s"], z["g"], z["y"], D.M_year()
    for Y in map(int, ARG[5].split(",")):
        k = np.flatnonzero((yr[s] < Y) & (g_ != 1) & np.isfinite(y))
        m = make().fit(np.asarray(X[k]), y[k])
        old = np.load(os.path.join(D.DIR, f"score_{Y}.npz"))
        np.savez(os.path.join(d, f"score_{Y}.npz"), e=old["e"], lin=old["lin"], tree=m.predict(np.asarray(X[old["e"]])))
        print(way, Y, "学んだ行", len(k), flush=True)


def month(way, n):
    """その学び方で選んだ時の、昼の株1口ぶん（16万8,750円）の、月の円と1ティックの円"""
    put = R.PUT * S.NIGHT[n]
    if way == "数え直し":
        z = np.load(os.path.join(ML, "rd", "rd_tab.npz"))
        dd, r, c = pd.to_datetime(z["date"]).to_numpy().astype("datetime64[M]").astype(int) - (2009 - 1970) * 12, np.zeros(216), np.zeros(216)
        i, s, kind, yen, pay, g, tk = (z[k] for k in ("i", "s", "kind", "yen", "pay", "g", "tick"))
        for Y in range(2019, 2027):
            q = np.load(os.path.join(ML, "rd", f"rd_{Y}.npz"))
            e, l, t = q["e"], q["lin"], q["tree"]
            cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
            for a, b in zip(cut[:-1], cut[1:]):
                k = np.flatnonzero(kind[e[a:b]] == 0)
                o = e[a:b][k[np.argsort(-(P.pos(l[a:b][k]) + P.pos(t[a:b][k])), kind="stable")[:n]]]
                w = np.minimum(np.floor(put / n / yen[o]), 99) * pay[o]
                r[dd[s[o[0]]]] += (w * g[o]).sum()
                c[dd[s[o[0]]]] += (w * tk[o]).sum()
    else:
        D.DIR, old = os.path.join(ML, WAYS[way]), D.DIR
        if not os.path.exists(os.path.join(D.DIR, "tab.npz")):
            os.symlink(os.path.join(old, "tab.npz"), os.path.join(D.DIR, "tab.npz"))
        D.load(range(2019, 2027))
        r, c = (Q.month(v) for v in D.play(0, n, put)[:2])
        D.DIR = old
    return r * R.PUT / put, c * R.PUT / put


def total(n, x, c, H, dr, cut=.75):
    a, d, b, tile = S.NIGHT[n], 1.25, (4 - S.NIGHT[n] - 1.25) / 3, (lambda v: np.tile(v, (S.HOLD, 1)))
    if n not in total.N:
        total.N[n] = D.CC_.nights(["L 半分ずつ"], n, a * R.PUT)["L 半分ずつ"]
    n0, nt = total.N[n]
    q = [Q.total(H, dict(s=0, g=.75 * b, t=.75 * b), [(tile(u), cu), (tile(d * v), cut), (tile(S.yields(b, t)), .75)], dr) for u, cu, v, t in ((n0, .748, x, 2.), (n0 - nt, .597, x - c, 4.))]
    return q


total.N = {}


def run():
    os.makedirs(OUT, exist_ok=True)
    M.ready()
    H, dr, rows, L = np.load(ARG[1]), F.draws(), [], []
    base = {n: total(n, np.zeros(216), np.zeros(216), H, dr)[0] for n in (10, 5)}
    for n in (10, 5):
        for w in WAYS:
            x, c = month(w, n)
            o, b = total(n, x, c, H, dr)
            z = x.copy()
            z[120:215] += x[192:215].mean() - x[120:215].mean()          # 平均を、2025年1月〜2026年11月の平均に下げる（揺れはそのまま）
            f = total(n, z, c, H, dr, 1.)[0]
            v = x[120:215]
            rows.append(dict(形=S.NAME[n], 学び方=w, 昼だけの安定度=stab(v), 昼の1年の円=v.mean() * 12 * 1.25, 直近2年の1年の円=x[192:215].mean() * 12 * 1.25, 厳しい数え方=o["割り引き十二月"], 窓=o["一位の窓"], 二〇一九年から=o["二〇一九年から"], 約定が不利=b["割り引き十二月"], 直近の弱さのまま=f["割り引き十二月"], 直近の弱さのままの窓=f["一位の窓"], 直近の弱さのままの1年=f["割り引き一年"]))
            print(rows[-1], flush=True)
        T = pd.DataFrame([r for r in rows if r["形"] == S.NAME[n]]).set_index("学び方")
        a, d = (3.25, 3.13) if n == 10 else (3.14, 3.02)
        new = T.drop("元")
        for t, ok, v in ((f"1. 新しい4通りのどれでも {a} 以上", (new.厳しい数え方 >= a).all(), "・".join(f"{q:.2f}" for q in new.厳しい数え方)),
                         ("2. 1ティック不利の、5通りの真ん中が2.38以上", T.約定が不利.median() >= 2.38, f"{T.約定が不利.median():.3f}（" + "・".join(f"{q:.2f}" for q in T.約定が不利) + "）"),
                         (f"3. 昼が2025〜26年の弱さのままでも {d} 以上（5通りの真ん中）", T.直近の弱さのまま.median() >= d, f"{T.直近の弱さのまま.median():.2f}（" + "・".join(f"{q:.2f}" for q in T.直近の弱さのまま) + "）"),
                         ("4. 昼の株だけの安定度が5通りとも1.0以上", (T.昼だけの安定度 >= 1).all(), "・".join(f"{q:.2f}" for q in T.昼だけの安定度))):
            print("○" if ok else "×", S.NAME[n], t, "：", v)
            L.append(dict(形=S.NAME[n], 線=t, 通ったか=bool(ok), 数字=v))
    pd.DataFrame(rows).round(3).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    pd.DataFrame(L).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print("参考：昼の株に何も入れない時（同じ割り方で、21万円を寝かせる）", {S.NAME[n]: s3(v) for n, v in base.items()})


if __name__ == "__main__":
    dict(learn=learn, run=run)[CMD]()
