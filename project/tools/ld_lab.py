#!/usr/bin/env python3
"""注文する時刻を何組かに分けて置く（第108部、2026-12-24）。計画書 research/split_hours.md。

使い方：
  python3 -I -u -W ignore project/tools/ld_lab.py prep <書き出す npz> <oh_lab.py の run と同じ引数>
  python3 -I -u -W ignore project/tools/ld_lab.py check|run <prep の npz> <oh_lab の置き場（dip_home.npz）>
  python3 -I -u -W ignore project/tools/ld_lab.py lots <tw_lab.py と同じ引数>
  python3 -I -u -W ignore project/tools/ld_lab.py fakes <prep の npz> <lf_lab.py の ladder.npz> <oh_lab.py の run と同じ引数>
"""
import multiprocessing as mp
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "..", "research", "split_hours")
CMD, ARG = sys.argv[1], sys.argv[2:]
CUT, DEC_A, FAKE = .6808510638297873, -.364, {"オススメの形": .6, "買い指値": 1.0, "2つ一緒": 1.11}
WAYS = {"分けない（1組）": [0], "2組（6時間おき）": [0, 6], "3組（2時間おき、手）": [10, 0, 2], "3組（4時間おき）": [0, 4, 8], "4組（3時間おき）": [0, 3, 6, 9], "6組（2時間おき）": [0, 2, 4, 6, 8, 10], "12組（毎時、自動）": list(range(12))}
Y = np.arange(24, 119) // 12
r4 = lambda x, n=2: f"{float(x):.{n}f}"                                  # noqa: E731


def stab(x):
    x = np.asarray(x, float)
    assert np.isfinite(x).all() and len(x) > 2
    return x.mean() / x.std(ddof=1) * 12 ** .5


def prep():
    """オススメの形（国内の費用）の月ごとの成績と、費用2倍、直前のぶれ。12の時刻 × 12の月"""
    sys.argv = ["x", "x", *ARG[1:]]
    import oh_lab as OH                                                  # noqa: E402
    OH.CMD = "x"
    OH.setup()
    JX = OH.JX
    JX.yen(True)
    m, m2, s = np.zeros((12, 12, 119)), np.zeros((12, 12, 119)), np.zeros((12, 12, 10))
    for h in range(12):
        B = JX.Book(h, JX.HOME, rest=True)
        for r in range(12):
            m[h, r], m2[h, r], s[h, r] = JX.mon(B.trades(r)), JX.mon(B.trades(r, 2.0)), B.past(r)
    np.savez(ARG[0], m=m, m2=m2, s=s)
    print("書いた", ARG[0], m.shape)


def load():
    a, f = np.load(ARG[0]), np.load(os.path.join(ARG[1], "dip_home.npz"))
    z = {}
    for nm, x, x2, s, q, d in (("オススメの形", a["m"], a["m2"], a["s"], CUT, np.full((12, 12), DEC_A)), ("買い指値", f["x"], f["x2"], f["v"], 1.0, f["d"])):
        x, x2 = x[:, :, 24:], x2[:, :, 24:]
        z[nm] = dict(x=x, x2=x2, c=x - (1 - q) * x.mean(2, keepdims=True), d=np.asarray(d, float), w=1 / s)
    return z


def ladder(z, hs, r, forms):
    """hs の時刻に等しく分けた時の、見たまま・費用2倍・割り引き＋12月。2つ一緒の時は、時刻ごとにぶれをそろえる"""
    X = X2 = C = 0.0
    for nm in forms:
        q = z[nm]
        for h in hs:
            w = q["w"][h, r][Y] if len(forms) > 1 else 1.0
            X, X2 = X + q["x"][h, r] * w, X2 + q["x2"][h, r] * w
            C = C + np.r_[q["c"][h, r] * w, q["d"][h, r] * (q["w"][h, r][9] if len(forms) > 1 else 1.0)]
    return X, X2, C


def table(z):
    rows = []
    for fn, forms in (("オススメの形", ["オススメの形"]), ("買い指値", ["買い指値"]), ("2つ一緒", ["オススメの形", "買い指値"])):
        for wn, w0 in WAYS.items():
            seen, v = set(), []
            for b in range(12):
                hs = tuple(sorted((h + b) % 12 for h in w0))
                if hs in seen:
                    continue
                seen.add(hs)
                for r in range(12):
                    x, x2, c = ladder(z, hs, r, forms)
                    v.append(dict(始まり=b, 一位の窓=stab(x[53:]), 二〇一九年から=stab(x), 二一から二三年=stab(x[24:60]), 二四から二六年=stab(x[60:]), 費用2倍=stab(x2), 割り引き十二月=stab(c)))
            v = pd.DataFrame(v)
            m = v.median()
            rows.append(dict(形=fn, 分け方=wn, 組の数=len(v), **{k: m[k] for k in v.columns[1:]}, 一位を超えた割合=100 * (v.一位の窓 > 1.273).mean(), 一番下=v.一位の窓.min(), 一番上=v.一位の窓.max()))
            if wn.startswith("3組（2時間"):
                g = v[v.始まり == 0].median()
                rows.append(dict(形=fn, 分け方="　うち朝7・9・11時と夜7・9・11時", 組の数=12, **{k: g[k] for k in v.columns[1:]}, 一位を超えた割合=100 * (v[v.始まり == 0].一位の窓 > 1.273).mean()))
    return pd.DataFrame(rows)


def check():
    T = table({k: v for k, v in load().items()})
    print(T[T.分け方.str.startswith("分けない")].round(2).T.to_string())


def run():
    os.makedirs(OUT, exist_ok=True)
    z = load()
    T = table(z)
    T.round(4).to_csv(os.path.join(OUT, "ways.csv"), index=False)
    print(T.round(2).to_string())
    for nm in z:
        R = np.stack([np.corrcoef(z[nm]["x"][:, r]) for r in range(12)]).mean(0)
        k = [np.mean([R[h, (h + j) % 12] for h in range(12)]) for j in range(1, 7)]
        print(nm, "時刻が1〜6時間ずれた時の、月の成績の連れ動き", [r4(v) for v in k])
    L = []
    for nm, fn, wn in (("(ア) オススメの形を3組（手）", "オススメの形", "3組（2時間おき、手）"), ("(イ) オススメの形を12組（自動）", "オススメの形", "12組（毎時、自動）"), ("(ウ) 買い指値を3組（手）", "買い指値", "3組（2時間おき、手）"), ("(エ) 買い指値を12組（自動）", "買い指値", "12組（毎時、自動）")):
        q = T[(T.形 == fn) & (T.分け方 == wn)].iloc[0]
        ok = q.一位の窓 > 1.273 and q.一位を超えた割合 >= 80 and q.二〇一九年から >= 1 and min(q.二一から二三年, q.二四から二六年, q.費用2倍) >= .5 and q.二〇一九年から > FAKE[fn] and q.割り引き十二月 >= 1
        L.append((nm, ok, f"1位と同じ窓{r4(q.一位の窓)}（{r4(q.一位を超えた割合, 0)}%）・2019年から{r4(q.二〇一九年から)}・{r4(q.二一から二三年)}/{r4(q.二四から二六年)}・費用2倍{r4(q.費用2倍)}・割り引き＋12月{r4(q.割り引き十二月)}"))
    q = T[(T.形 == "2つ一緒") & (T.分け方 == "3組（2時間おき、手）")].iloc[0]
    L.append(("2. 2つ一緒を3組に分けると、8割以上の組で1.27を超え、割り引き＋12月が1.21以上", q.一位を超えた割合 >= 80 and q.割り引き十二月 >= 1.21, f"{r4(q.一位の窓)}（{r4(q.一位を超えた割合, 0)}%）・{r4(q.割り引き十二月)}"))
    pd.DataFrame(L, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[1] else "×", q[0], "：", q[2])


def lots():
    """97.5万円の本当の量。分けない時と、2時間おきの3組。最小の量は2通り"""
    sys.argv = ["x", "run", *ARG]
    import tw_lab as T                                                   # noqa: E402
    global _T
    _T = T
    T.ready()
    T.OH.NFK = 0
    cap, big = T.CAP, dict(T.LOT)
    out = {}
    for nm, n, lot in (("分けない", 1, big), ("3組、BTC 0.01・ETH 0.1", 3, big), ("3組、BTC 0.001・ETH 0.01", 3, {k: v / 10 for k, v in big.items()}), ("分けない、BTC 0.001・ETH 0.01", 1, {k: v / 10 for k, v in big.items()})):
        T.CAP = cap / n
        T.LOT.clear()
        T.LOT.update(lot)
        with mp.get_context("fork").Pool(4) as p:
            Z = p.map(_job, range(12), 1)
        K = {(h, r): q for h, z in enumerate(Z) for r, q in enumerate(z)}
        v = []
        for b in range(12):
            for r in range(12):
                hs = [b] if n == 1 else [(b + j) % 12 for j in (10, 0, 2)]
                pa, pf = sum(K[h, r][0] for h in hs), sum(K[h, r][1] for h in hs)
                x = pa + pf
                c = np.r_[pa - (1 - CUT) * pa.mean() + pf, sum(K[h, r][3] for h in hs)]
                v.append((stab(x[53:]), stab(x), stab(c), c[:-1][24:].mean() * 12))
        v = np.array(v)
        out[nm] = dict(一位の窓=np.median(v[:, 0]), 一位を超えた割合=100 * (v[:, 0] > 1.273).mean(), 二〇一九年から=np.median(v[:, 1]), 割り引き十二月=np.median(v[:, 2]), 割り引いた1年の円=np.median(v[:, 3]))
    R = pd.DataFrame(out).T
    os.makedirs(OUT, exist_ok=True)
    R.round(3).to_csv(os.path.join(OUT, "lots.csv"))
    print(R.round(2).to_string())


def fakes():
    """2つ一緒を分けて置く時の、でたらめ。オススメの形は設定を毎年くじで、買い指値は荒れの印をずらしたもの（lf_lab.py の96回）"""
    a, z = np.load(ARG[0]), np.load(ARG[1])
    F = z["F"]
    sys.argv = ["x", "x", *ARG[2:]]
    import oh_lab as OH                                                  # noqa: E402
    OH.CMD = "x"
    OH.setup()
    JX = OH.JX
    JX.yen(True)
    G, rng = np.zeros((len(F), 12, 95)), np.random.default_rng(10808)
    for h in range(12):
        T = list(JX.Book(h, JX.HOME, rest=True).S.values())
        T = [t[-1] if isinstance(t, tuple) else t for t in T]
        for n in range(len(F)):
            x = np.zeros(119)
            for t in T:
                for y in range(2, 10):
                    j = int(rng.integers(len(JX.ST)))
                    x[12 * y:min(12 * y + 12, 119)] += t[j, 12 * y:min(12 * y + 12, 119)]
            G[n, h] = x[24:]
    A, X = a["m"][:, :, 24:], z["x"]
    k = lambda v: v / v.std(-1, ddof=1, keepdims=True)                   # noqa: E731
    rows = []
    for nm, w0 in WAYS.items():
        sets = sorted({tuple(sorted((h + b) % 12 for h in w0)) for b in range(12)})
        f = np.array([[stab(v), stab(v[53:])] for n in range(len(F)) for s in sets for v in [k(G[n, list(s)].mean(0)) + k(F[n, list(s)].mean(0))]])
        r = np.array([[stab(v), stab(v[53:])] for s in sets for q in range(12) for v in [k(A[list(s), q].mean(0)) + k(X[list(s), q].mean(0))]])
        g = np.array([stab(G[n, list(s)].mean(0)) for n in range(len(F)) for s in sets])
        m = np.median(r, 0)
        rows.append(dict(分け方=nm, 本物_2019年から=m[0], でたらめの真ん中=np.median(f[:, 0]), でたらめの95点=np.quantile(f[:, 0], .95), 本物以上のでたらめ=100 * (f[:, 0] >= m[0]).mean(), 本物_1位の窓=m[1], でたらめの95点_1位の窓=np.quantile(f[:, 1], .95), オススメの形だけのでたらめ95点=np.quantile(g, .95), オススメの形だけのでたらめ真ん中=np.median(g)))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "pair_fakes.csv"), index=False)
    print(T.round(2).to_string())


def _job(h):
    return _T.one(h)[1]


if __name__ == "__main__":
    dict(prep=prep, check=check, run=run, lots=lots, fakes=fakes)[CMD]()
