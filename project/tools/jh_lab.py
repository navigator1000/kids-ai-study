#!/usr/bin/env python3
"""何もしないで持つだけの成績を、ランキングと同じ物差しで並べる（第107部、2026-12-24）。計画書 research/just_hold.md。

使い方：python3 -I -u -W ignore project/tools/jh_lab.py check|run <日足の置き場> <b・c・e の月ごとの円 npz（fg_lab の data）> <オススメの形の月ごとの円と直前のぶれ npz（jx_lab の Book）> <ドル円の1時間足 2010年から> <同 2016年12月から>
"""
import glob
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "just_hold")
CMD, YD, LEGS, LEGA, HO, H = sys.argv[1:7]
CAP, PUT = 975_000, 400_000
DEC4 = dict(a=-7098.0, b=5400.0, c=600.0, e=5347.0)                      # 2026年12月（24日の朝まで）の円
FILES = {"S&P500（配当込み）": ("SPY", True), "ナスダック100（配当込み）": ("QQQ", True), "金（GLD）": ("GLD", True), "日経225（配当なし）": ("N225", False), "BTC": ("BTCD", True), "ETH": ("ETHD", True)}
r4 = lambda x, n=2: f"{float(x):.{n}f}"                                  # noqa: E731


def stab(x):
    x = np.asarray(x, float)
    assert np.isfinite(x).all() and len(x) > 2
    return x.mean() / x.std(ddof=1) * 12 ** .5


def yahoo(nm, adj=True):
    r = json.load(open(os.path.join(YD, nm + ".json")))["chart"]["result"][0]
    z = r["meta"].get("exchangeTimezoneName", "UTC")
    q = r["indicators"]["adjclose"][0]["adjclose"] if adj else r["indicators"]["quote"][0]["close"]
    d = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(z).tz_localize(None).normalize()
    s = pd.Series(q, d, dtype=float).dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def month(s):
    return s.groupby(s.index.to_period("M")).last()


def dukas():
    """月末のドル円（Dukascopy の1時間足、その月の最後の値）。取れている月だけ"""
    dt = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
    d = {}
    for p in sorted(glob.glob(os.path.join(HO, "*.bi5")) + glob.glob(os.path.join(H, "*.bi5"))):
        b = open(p, "rb").read()
        b = lzma.decompress(b) if b[:1] == b"\x5d" else b
        a = np.frombuffer(b, dt)
        v = a["c"][a["v"] > 0]
        if len(v) > 400:
            d[pd.Period(os.path.basename(p)[7:14], "M")] = v[-1] / 1e3
    return pd.Series(d).sort_index()


def fx():
    """月末のドル円。Dukascopy がある月はそれ、無い月は Yahoo（1日だけ3%以上飛んで戻る値は落とす。Yahoo はロンドンの夜0時の値なので、次の月の最初の値を使う）"""
    s = yahoo("USDJPYX", False)
    g = np.log(s)
    bad = ((g - g.shift(1)).abs() > .03) & ((g - g.shift(-1)).abs() > .03) & (np.sign(g - g.shift(1)) == np.sign(g - g.shift(-1)))
    s = s[~bad]
    y = s.groupby(s.index.to_period("M")).first()
    y.index = y.index - 1
    y.loc[s.index[-1].to_period("M")] = s.iloc[-1]
    y = y.sort_index()
    d = dukas()
    return d.combine_first(y), y, d, int(bad.sum())


def yen():
    """月ごとの増減（円で見た割合）。2026年12月は23日まで"""
    f = fx()[0]
    out = {}
    for k, (nm, usd) in FILES.items():
        m = month(yahoo(nm, nm in ("SPY", "QQQ", "GLD")))
        if usd:
            m = (m * f).dropna()
        out[k] = m.pct_change().dropna()
    return out


def cut_months(x, a, b):
    return x[(x.index >= a) & (x.index <= b)]


def check():
    f, y, d, bad = fx()
    j = pd.concat([y.rename("y"), d.rename("d")], axis=1).dropna()
    e = (j.y / j.d - 1).abs()
    print("月末のドル円、2つの出どころの違い：", len(j), "か月、真ん中", r4(100 * e.median(), 3), "%、いちばん大きい", r4(100 * e.max(), 2), "%", e.idxmax(), "　落とした飛び値", bad)
    a, p, g = month(yahoo("SPY")), month(yahoo("SPY", False)), month(yahoo("GSPC", False))
    j = pd.concat([a.rename("a"), p.rename("p"), g.rename("g")], axis=1).dropna()
    n = len(j) / 12
    an = {k: 100 * ((j[k].iloc[-1] / j[k].iloc[0]) ** (1 / n) - 1) for k in "apg"}
    print("年の増え方：SPY 配当込み", r4(an["a"]), "%、SPY 値段だけ", r4(an["p"]), "%、^GSPC", r4(an["g"]), "%", j.index[0], j.index[-1])
    assert abs(an["p"] - an["g"]) < .3 and e.median() < .005
    z = four()
    print("4つ一緒：1位と同じ窓", r4(np.median([stab(x[53:]) for x in z[0]])), "2019年から", r4(np.median([stab(x) for x in z[0]])), "割り引き＋12月", r4(np.median([stab(x) for x in z[1]])))


def legs():
    z, a = np.load(LEGS), np.load(LEGA)
    c = dict(zip("abce", z["cut"]))
    return dict(a=a["m"], b=np.tile(z["b"], (144, 1)), c=np.tile(z["c"], (144, 1)), e=np.tile(z["e"], (144, 1))), c


def weight(v, a=False):
    """毎年1月、直前24か月のぶれの逆数（2019〜2026年）。v は2017年1月からの119か月。オススメの形は道具の側で数えた直前のぶれを使う"""
    if a:
        return 1 / np.load(LEGA)["s"][:, 2:]
    return np.stack([1 / v[:, 12 * y - 24:12 * y].std(1, ddof=1) for y in range(2, 10)], 1)


def mix(parts):
    """parts：[(144×119 の月ごと, 割り引き, 12月)]、最初はオススメの形。戻り値は見たまま95か月と、割り引き＋12月の96か月"""
    y = np.arange(24, 119) // 12 - 2
    A, B = 0.0, 0.0
    for n, (v, q, d) in enumerate(parts):
        w = weight(v, n == 0)
        x = v[:, 24:119]
        A = A + x * w[:, y]
        B = B + np.c_[(x - (1 - q) * x.mean(1, keepdims=True)) * w[:, y], d * w[:, 7]]
    return A, B


def four(extra=()):
    L, c = legs()
    return mix([(L[k], c[k], DEC4[k]) for k in "abce"] + list(extra))


def hold_part(x, q):
    """持つだけの月ごと（2017年1月〜2026年11月）を144通りにそろえる"""
    v = cut_months(x, "2017-01", "2026-11").to_numpy()
    assert len(v) == 119
    return np.tile(v, (144, 1)), q, float(x.loc["2026-12"])


def run():
    os.makedirs(OUT, exist_ok=True)
    X, rows, q = yen(), [], {}
    gd, sp = X["金（GLD）"], X["S&P500（配当込み）"]
    j = pd.concat([sp.rename("s"), gd.rename("g")], axis=1).dropna()
    v = []
    w = np.array([.5, .5])
    for t, r in j.iterrows():
        if t.month == 1:
            w = np.array([.5, .5])
        g = w * (1 + r.to_numpy())
        v.append(g.sum() / w.sum() - 1)
        w = g / g.sum()
    X["S&P500 と金を半分ずつ"] = pd.Series(v, j.index)
    for k, x in X.items():
        a = x[x.index <= "2026-11"]
        n19, win = cut_months(a, "2019-01", "2026-11"), cut_months(a, "2023-06", "2026-11")
        assert len(n19) == 95 and len(win) == 42
        c = (1 + a).cumprod()
        full = a if a.index[0] <= pd.Period("1997-02") else a
        y12 = np.array([(1 + a.iloc[i:i + 12]).prod() - 1 for i in range(len(a) - 11)])
        q[k] = min(1.0, stab(full) / stab(n19))
        rows.append(dict(持つ物=k, 一位と同じ窓=stab(win), 二〇一九年から=stab(n19), 二一から二三年=stab(cut_months(a, "2021-01", "2023-12")), 二四から二六年=stab(cut_months(a, "2024-01", "2026-11")), 始まり=str(a.index[0]), 全部の期間=stab(full), 年の増え方=100 * ((1 + a).prod() ** (12 / len(a)) - 1), 一番深い落ち込み=100 * (c / c.cummax().clip(lower=1) - 1).min(), 一年でマイナス=100 * (y12 < 0).mean(), 悪い5パーセントの一年=100 * np.quantile(y12, .05), 二〇二六年十二月=100 * float(x.loc["2026-12"])))
    R = pd.DataFrame(rows).set_index("持つ物")
    R.round(3).to_csv(os.path.join(OUT, "hold.csv"))
    print(R.round(2).T.to_string())
    # 手法と混ぜる
    L, c = legs()
    S5, GD = hold_part(sp, q["S&P500（配当込み）"]), hold_part(gd, q["金（GLD）"])
    A = [(L["a"], c["a"], DEC4["a"])]
    sets = {"オススメの形（国内の費用）": mix(A), "オススメの形＋S&P500": mix(A + [S5]), "4つ一緒": four(), "4つ一緒＋S&P500": four([S5]), "4つ一緒＋S&P500と金": four([S5, GD])}
    M = pd.DataFrame({k: dict(一位と同じ窓=np.median([stab(x[53:]) for x in v[0]]), 二〇一九年から=np.median([stab(x) for x in v[0]]), 割り引き十二月=np.median([stab(x) for x in v[1]])) for k, v in sets.items()}).T
    M.round(3).to_csv(os.path.join(OUT, "mix.csv"))
    print(M.round(2).to_string(), "\n割り引き", {k: r4(v) for k, v in q.items()})
    rho = {k: np.median([np.corrcoef(np.r_[x[24:119]], S5[0][0, 24:119])[0, 1] for x in L[k]]) for k in "abce"}
    print("S&P500 を持つだけとの月ごとの連れ動き", {k: r4(v) for k, v in rho.items()})
    # 97.5万円：4つ一緒を今の量のまま、40万円を S&P500 へ
    rng = np.random.default_rng(107)
    i, s = rng.integers(0, 144, 40000), rng.integers(24, 117, (40000, 4))
    t = (s[:, :, None] + np.arange(3)).reshape(40000, 12)
    red = lambda v, z: v - (1 - z) * v[:, 24:119].mean(1, keepdims=True)  # noqa: E731
    base = sum(red(L[k], c[k])[i[:, None], t] for k in "abce").sum(1)
    r = S5[0][0]
    long = X["S&P500（配当込み）"]
    r = r - (1 - S5[1]) * r[24:119].mean()
    add = PUT * (np.prod(1 + r[t], 1) - 1)
    al = CAP * (np.prod(1 + r[t], 1) - 1)
    seen = sum(L[k][i[:, None], t] for k in "abce").sum(1)
    Y = pd.DataFrame({k: dict(真ん中=round(np.median(v), -2), 悪い5パーセント=round(np.quantile(v, .05), -2), マイナスの見込み=100 * (v < 0).mean()) for k, v in {"4つ一緒だけ（割り引き）": base, "4つ一緒＋S&P500 に40万円（割り引き）": base + add, "S&P500 に97.5万円を全部（割り引き）": al, "4つ一緒だけ（見たまま）": seen, "S&P500 に97.5万円を全部（見たまま）": CAP * (np.prod(1 + S5[0][0][t], 1) - 1)}.items()}).T
    Y.round(1).to_csv(os.path.join(OUT, "yen.csv"))
    print(Y.round(1).to_string())
    m, b, n = R.loc["S&P500（配当込み）"], Y.loc["4つ一緒だけ（割り引き）"], Y.loc["4つ一緒＋S&P500 に40万円（割り引き）"]
    G = [("1. 1位と同じ窓が1.27を超える", m.一位と同じ窓 > 1.273, r4(m.一位と同じ窓)),
         ("2. 2019年から1.0以上、前半と後半が0.5以上", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年) >= .5, f"{r4(m.二〇一九年から)}・{r4(m.二一から二三年)}・{r4(m.二四から二六年)}"),
         ("3. 1997年からの全部の期間でも0.6以上", stab(long[long.index <= "2026-11"]) >= .6, r4(m.全部の期間)),
         ("4. 4つ一緒に足すと、割り引き＋12月が0.10以上よい", M.割り引き十二月["4つ一緒＋S&P500"] - M.割り引き十二月["4つ一緒"] >= .1, f"{r4(M.割り引き十二月['4つ一緒'])} → {r4(M.割り引き十二月['4つ一緒＋S&P500'])}"),
         ("5. 40万円を回すと、割り引いた1年が2万円以上増え、マイナスの見込みが増えない", n.真ん中 - b.真ん中 >= 20000 and n.マイナスの見込み <= b.マイナスの見込み, f"{b.真ん中:,.0f}円・{r4(b.マイナスの見込み, 1)}% → {n.真ん中:,.0f}円・{r4(n.マイナスの見込み, 1)}%")]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
