#!/usr/bin/env python3
"""通った形を全部一緒に、97.5万円・最小ロットで回した時の1年（第30部、2026-12-24）。計画書 research/all_together.md。

使い方：python3 -I -W ignore project/tools/al_lab.py <日足> <指数> <a144.npy> <ドル円の1時間足> <ドル円の1分足> <指数の時間足> check|run
        同じ引数 awake <暗号> <金> <時間足> <1分足>   後から足した確かめ：夜中の合図を見送った時（後の4つは sc10_lab.py と同じ場所）
"""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "all_together")
YD, IDX, A144, FXH, FXM, IXH, CMD = sys.argv[1:8]
REST = sys.argv[8:12]
sys.argv = [sys.argv[0], YD, IDX, A144]
import ny_lab as Y                                                       # noqa: E402  Y.A＝オススメの形（144通り × 119か月、%）、Y.V＝押し目買い0.1ロット（%）
sys.argv = [sys.argv[0], FXH, "x", FXM]
import af_lab as AF                                                      # noqa: E402
import gt_lab as G                                                       # noqa: E402
sys.argv = [sys.argv[0], IXH, "x", YD]
import ff_lab as FF                                                      # noqa: E402

CAP, YEN, NM, N = 975_000, Y.I.YEN, 119, 40_000                          # 月の番号は2017年1月が0
r4 = lambda x, n=1: round(float(x) + 0.0, n)                             # noqa: E731
mon = lambda t: np.asarray((t.year - 2017) * 12 + t.month - 1)           # noqa: E731


def last(s):
    return float(Y.I.full_hourly(s).c.iloc[-1])


def bins(m, y):
    m, y = np.asarray(m), np.asarray(y, float)
    b = (m >= 0) & (m < NM)
    return np.bincount(m[b], y[b], NM)


def falls(path, cost, yen):
    T = pd.read_csv(os.path.join(RES, path))
    t = pd.to_datetime(T[[c for c in T if c.startswith("入った")][0]])
    y = (T["値動きパーセント"].to_numpy() / 100 - cost) * yen
    return bins(mon(pd.DatetimeIndex(t)), y), t, y


def forms():
    """形ごとの、月の損益（円）と、取引の表（日・円）"""
    SP, ND, BTC = 0.1 * last("GSPC") * YEN, 0.1 * last("NDX") * YEN, 0.01 * 59612.76 * YEN
    print("0.1ロットの大きさ：S&P500", round(SP), "円、ナスダック100", round(ND), "円。BTC 0.01ロット", round(BTC), "円。1ドル", YEN, "円")
    F, L = {}, {}
    F["S&P500 の押し目買い"] = Y.V / 100 * CAP
    q = Y.d.index[Y.tr[:, 0]]
    L["S&P500 の押し目買い"] = (len(q[q >= "2021-01-01"]) / 5.917, 2)
    for nm, p, c, y in (("S&P500 の急落買い", "index_fall/SP500/trades.csv", 0.0002, SP), ("ナスダック100の急落買い", "index_fall/trades.csv", 0.0002, ND), ("BTC の急落買い", "wild_all/trades.csv", 0.000535, BTC)):
        F[nm], t, _ = falls(p, c, y)
        L[nm] = ((t >= "2021-01-01").sum() / 5.917, 2)
    D = [d for d in AF.want(G.D0, dt.date(2026, 11, 30)) if os.path.exists(AF.path(d))]
    P, _ = AF.load(D)
    v = AF.short(P, 54, 80) - AF.COST
    F["仲値の後に売る"] = bins([(d.year - 2017) * 12 + d.month - 1 for d in D], v * 100)                    # 0.1ロット＝1pips で100円
    L["仲値の後に売る"] = (sum(d.year >= 2021 for d in D) / 5.917, 2)
    a = np.zeros(NM)
    for s, y in (("NAS100", ND), ("SP500", SP)):
        d, g = one(s)
        a += bins(mon(d), (g - FF.COST) * y)
    F["FOMC の前の買い"] = a
    L["FOMC の前の買い"] = (sum(d.year >= 2021 for d in FF.fomc()) / 5.917, 4)
    return F, L


def one(s):
    """FF.partB を1つの指数で（FF.partB は2つの平均を出す）"""
    O, A = FF.index(s)
    L = []
    for d in FF.fomc():
        p = d - pd.Timedelta(days=3 if d.dayofweek == 0 else 1)
        e, c = O.get(FF.at(p, 14)), O.get(FF.at(d, 13))
        if e is not None and c is not None:
            L.append((d, c / e - 1 - FF.SWAP * (d - p).days))
    d, g = zip(*L)
    return pd.DatetimeIndex(d), np.array(g)


class Draw:
    """同じ引き方をくり返し使う（くらべる時の運をそろえる）"""
    def __init__(self, a=48, seed=30):
        rng = np.random.default_rng(seed)
        self.a, self.i, s = a, rng.integers(0, 144, N), rng.integers(a, NM - 2, (N, 4))
        self.m = np.concatenate([np.stack([s[:, j] + q for q in range(3)], 1) for j in range(4)], 1)

    def look(self, x, base=1.0):
        """x＝足す月の損益（円、119か月）。資金に対する%で返す"""
        y = base * Y.A[self.i[:, None], self.m] * CAP / 100 + x[self.m]
        s, c = y.sum(1), np.cumsum(np.c_[np.zeros(N), y], 1)
        dd = (np.maximum.accumulate(c, 1) - c).max(1)
        return dict(真ん中の円=round(np.median(s), -2), 悪い方から5パーセントの円=round(np.quantile(s, .05), -2), 良い方から5パーセントの円=round(np.quantile(s, .95), -2), マイナスで終わる見込み=r4(100 * (s < 0).mean()),
                    落ち込みの真ん中パーセント=r4(100 * np.median(dd) / CAP, 2), 落ち込みが10パーセントを超える見込み=r4(100 * (dd > 0.1 * CAP).mean()))


def cut(x, k, a=48):
    """平均を k 倍にし、ばらつきはそのまま"""
    return x - (1 - k) * x[a:].mean()


def check():
    F, L = forms()
    w = pd.DataFrame(F)
    print("月の数", len(w), "　空き", int(w.isna().sum().sum()))
    d = Draw()
    z = d.look(np.zeros(NM))
    print("オススメの形だけの1年：真ん中", r4(100 * z["真ん中の円"] / CAP, 2), "%（next_year.md は+5.4%）、マイナス", z["マイナスで終わる見込み"], "%（25%）、悪い方から5%", r4(100 * z["悪い方から5パーセントの円"] / CAP, 2), "%（−7.6%）")
    z2 = d.look(F["S&P500 の押し目買い"])
    print("押し目買いを足すと：真ん中", r4(100 * z2["真ん中の円"] / CAP, 2), "%（+6.5%）、マイナス", z2["マイナスで終わる見込み"], "%（21%）")
    assert abs(z["マイナスで終わる見込み"] - 25) < 1.5 and abs(z2["マイナスで終わる見込み"] - 21) < 1.5
    # FOMC：2つの指数の平均が FF.partB と同じか
    P = {k: FF.index(k) for k in ("NAS100", "SP500")}
    g = FF.partB(FF.fomc(), P)
    a, b = one("NAS100"), one("SP500")
    m = pd.concat([pd.Series(a[1], a[0]), pd.Series(b[1], b[0])], axis=1).mean(axis=1).reindex(g[0])
    print("FOMC の計算の差", f"{np.abs(m - g[1]).max():.1e}")
    assert np.abs(m - g[1]).max() < 1e-12
    print("取引の数（1年あたり、2021年から）", {k: r4(v[0]) for k, v in L.items()})


def run():
    os.makedirs(OUT, exist_ok=True)
    F, L = forms()
    d, rows = Draw(), []
    z0 = d.look(np.zeros(NM))
    rows.append(dict(足す形="なし（オススメの形だけ）", 割引="", **z0))
    good = []
    for nm, x in F.items():
        for lab, k in (("数えたまま", 1.0), ("利益を半分", 0.5), ("利益をゼロ", 0.0)):
            z = d.look(cut(x, k))
            q = dict(足す形=nm, 割引=lab, **z)
            if k == 0.5:
                l1, l2, l3 = z["マイナスで終わる見込み"] < z0["マイナスで終わる見込み"], z["真ん中の円"] - z0["真ん中の円"] >= 10_000, z["落ち込みの真ん中パーセント"] - z0["落ち込みの真ん中パーセント"] < 2
                q["線"] = "".join("○" if v else "×" for v in (l1, l2, l3))
                q["答え"] = "足す値打ちあり" if l1 and l2 and l3 else "手間に合わない"
                if l1 and l2 and l3:
                    good.append(nm)
            rows.append(q)
    sets = {"足す値打ちありを全部": good, "6つ全部": list(F), "夜中の操作がいらないもの（押し目買い・仲値の後）": ["S&P500 の押し目買い", "仲値の後に売る"]}
    for nm, g in sets.items():
        for lab, k in (("数えたまま", 1.0), ("利益を半分", 0.5), ("利益をゼロ", 0.0)):
            rows.append(dict(足す形=nm + (f"（{len(g)}つ）" if "全部" in nm else ""), 割引=lab, **d.look(sum((cut(F[q], k) for q in g), np.zeros(NM)))))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(T.to_string(index=False))
    print("足す値打ちあり：", good)
    # 形ごとの大きさと手間
    H = []
    for nm, x in F.items():
        a, b = x[24:], x[48:]
        H.append(dict(形=nm, 一年の円_2019年から=round(a.mean() * 12, -2), 一年の円_2021年から=round(b.mean() * 12, -2), 一番悪い月の円=round(a.min(), -2), 一番悪い月=str(pd.Period("2017-01", "M") + 24 + int(a.argmin())), 一年の取引=r4(L[nm][0]), 一年の操作=r4(L[nm][0] * L[nm][1]),
                      操作1回あたりの円=round(b.mean() * 12 / (L[nm][0] * L[nm][1])), 月ごとの相関_オススメの形=r4(np.median([np.corrcoef(b, p[48:])[0, 1] for p in Y.A]), 2)))
    H = pd.DataFrame(H)
    H.to_csv(os.path.join(OUT, "each.csv"), index=False)
    print(H.to_string(index=False))
    C = pd.DataFrame({k: v[48:] for k, v in F.items()}).corr().round(2)
    C.to_csv(os.path.join(OUT, "corr.csv"))
    print(C.to_string())
    # 本当の並びで見た年ごと（オススメの形は144通りの真ん中）
    yr = 2017 + np.arange(NM) // 12
    E = [dict(年=int(y), オススメの形=round(np.median((Y.A[:, yr == y].sum(1))) * CAP / 100, -2), **{k: round(v[yr == y].sum(), -2) for k, v in F.items()}) for y in range(2019, 2027)]
    E = pd.DataFrame(E)
    E["合計"] = E.iloc[:, 1:].sum(axis=1)
    E.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(E.to_string(index=False))


def awake():
    """後から足した確かめ（判定は変えない）：0〜7時の合図を見送り、BTC は5分遅れて入った時"""
    F, L = forms()
    sys.argv = [sys.argv[0]] + REST
    import sc10_lab as T10
    _, K = T10.ready()
    BTC = 0.01 * 59612.76 * YEN
    get = lambda **k: T10.years(K[T10.MAIN][1], **k)                     # noqa: E731
    t = get()
    x0 = np.r_[np.zeros(24), np.bincount(t.m, (t.g - t.c) * BTC, 95)]
    print("BTC の急落買いを数え直した時の差（円、月ごとの最大）", r4(np.abs(x0 - F["BTC の急落買い"])[24:].max(), 2))
    assert np.abs(x0 - F["BTC の急落買い"])[24:].max() < 20
    F2 = dict(F)
    t = get(dl=5, awake=True)
    F2["BTC の急落買い"] = np.r_[np.zeros(24), np.bincount(t.m, (t.g - t.c) * BTC, 95)]
    n = {"BTC の急落買い": (t.m >= 24).sum() / 5.917}
    for nm, p, k in (("S&P500 の急落買い", "index_fall/SP500/trades.csv", "GSPC"), ("ナスダック100の急落買い", "index_fall/trades.csv", "NDX")):
        _, d, y = falls(p, 0.0002, 0.1 * last(k) * YEN)
        d = pd.DatetimeIndex(d)
        b = (d.hour + 9) % 24 >= 7
        F2[nm] = bins(mon(d)[b], y[b])
        n[nm] = (b & (d >= "2021-01-01")).sum() / 5.917
    d, rows = Draw(), []
    z0 = d.look(np.zeros(NM))
    rows.append(dict(足す形="なし（オススメの形だけ）", 割引="", 一年の取引="", 一年の円_2021年から="", **z0))
    for nm in ("BTC の急落買い", "S&P500 の急落買い", "ナスダック100の急落買い"):
        for lab, k in (("数えたまま", 1.0), ("利益を半分", 0.5)):
            rows.append(dict(足す形=nm, 割引=lab, 一年の取引=r4(n[nm]), 一年の円_2021年から=round(F2[nm][48:].mean() * 12, -2), **d.look(cut(F2[nm], k))))
    for nm, g in (("BTC の急落買い＋仲値の後", ["BTC の急落買い", "仲値の後に売る"]), ("FOMC の前を除く5つ", [q for q in F2 if not q.startswith("FOMC")])):
        for lab, k in (("数えたまま", 1.0), ("利益を半分", 0.5)):
            rows.append(dict(足す形=nm, 割引=lab, 一年の取引="", 一年の円_2021年から=round(sum(F2[q][48:].mean() for q in g) * 12, -2), **d.look(sum(cut(F2[q], k) for q in g))))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "awake.csv"), index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, awake=awake)[CMD]()
