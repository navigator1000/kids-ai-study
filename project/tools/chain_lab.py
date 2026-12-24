#!/usr/bin/env python3
"""オンチェーン指標で BTC と ETH を売買する（第87部、2026-12-24）。計画書 research/onchain.md。

使い方：python3 -I -W ignore project/tools/chain_lab.py <Coin Metrics の csv の置き場> <12銘柄の1時間足> <a144.npy> check|run
"""
import os
import sys

import numba as nb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV, BN, A144, CMD = sys.argv[1:5]
OUT = os.path.join(HERE, "..", "research", "onchain")
COST, SWAP = dict(btc=.000535, eth=.001714), dict(btc=.25, eth=.35)
KS, TH = (1, 7, 14, 30, 90), (0.0, 0.5, 1.0, 1.5)
TN = ("1日の変化", "7日の変化", "14日の変化", "30日の変化", "90日の変化", "365日平均からの離れ", "30日平均−60日平均")
MO = ("両方", "買いだけ", "売りだけ")
O0, T0, T1 = "2012-07-01", "2019-01-01", "2026-04-30"
CFG = [(t, d, th, m) for t in range(7) for d in (1, -1) for th in range(4) for m in range(3)]
r4 = lambda v, n=2: round(float(v), n)                                   # noqa: E731


def stab(v):
    v = np.asarray(v, float)
    s = v.std(ddof=1)
    return v.mean() / s * 12 ** .5 if s > 0 else np.nan


def raw(a):
    d = pd.read_csv(os.path.join(CSV, a + ".csv"), parse_dates=["time"], low_memory=False).set_index("time").loc[:"2026-05-23"]
    q = {c: pd.to_numeric(d[c], errors="coerce") for c in d if c not in ("AssetCompletionTime", "AssetEODCompletionTime")}
    lg = lambda v: np.log(v.where(v > 0))                                # noqa: E731
    X = {"アドレス": lg(q["AdrActCnt"]), "残高のあるアドレス": lg(q["AdrBalCnt"]), "送金の件数": lg(q["TxCnt"]), "計算力": lg(q["HashRate"]), "手数料": lg(q["FeeTotNtv"]), "採掘の売上": lg(q["IssTotUSD"]), "MVRV": lg(q["CapMVRVCur"]),
         "件数あたりの時価": lg(q["CapMrktCurUSD"] / q["TxCnt"]), "取引所の残高": lg(q["SplyExNtv"] / q["SplyCur"]), "差し引きの入金": ((q["FlowInExNtv"] - q["FlowOutExNtv"]) / q["SplyCur"]).cumsum(),
         "入金の量": lg(q["FlowInExNtv"] / q["SplyCur"]), "出来高": lg(q["volume_reported_spot_usd_1d"]), "値段だけ": lg(q["PriceUSD"])}
    return pd.DataFrame(X), q


def views(x):
    """7つの見方を、それまでの365日の平均と散らばりで割る。[見方][日]"""
    v = [x - x.shift(k) for k in KS] + [x - x.rolling(365, min_periods=300).mean(), x.rolling(30).mean() - x.rolling(60).mean()]
    return np.array([((y - y.rolling(365, min_periods=300).mean()) / y.rolling(365, min_periods=300).std()).to_numpy() for y in v])


class Coin:
    def __init__(self, a):
        X, q = raw(a)
        self.a, self.ix, p = a, X.index, q["PriceUSD"]
        self.names = list(X)
        self.z = np.array([views(X[c]) for c in X])                      # [指標][見方][日]
        r = p.pct_change()
        self.r, w = r.to_numpy(), .01 / r.rolling(30).std()
        self.w = w.shift(1).to_numpy()                                   # 前の日までのぶれ
        self.m = np.asarray((self.ix.year - 2011) * 12 + self.ix.month - 1)
        self.ok = np.isfinite(self.r) & np.isfinite(self.w)
        self.q, self.p = q, p

    def months(self, d0, d1):
        return int((pd.Timestamp(d0).year - 2011) * 12 + pd.Timestamp(d0).month - 1), int((pd.Timestamp(d1).year - 2011) * 12 + pd.Timestamp(d1).month)


@nb.njit(cache=True)
def grid(z, r, w, ok, mon, nm, cost, swap, d0, th, lag):
    """見方 z[7][日] の全部の設定の月の成績。[設定][月] と、向きが変わった数。日 j の値動きには j−lag の数字を使う"""
    n = 7 * 2 * len(th) * 3
    out, ch = np.zeros((n, nm)), np.zeros(n)
    c = 0
    for t in range(7):
        for d in (1, -1):
            for q in th:
                for m in range(3):
                    s0, w0 = 0.0, 0.0
                    for j in range(d0, len(r)):
                        if not ok[j]:
                            continue
                        x = z[t, j - lag]
                        s = 0.0
                        if x == x:
                            if x > q:
                                s = float(d)
                            elif x < -q:
                                s = -float(d)
                        if (m == 1 and s < 0) or (m == 2 and s > 0):
                            s = 0.0
                        if s != s0:
                            ch[c] += 1
                        out[c, mon[j]] += s * w[j] * r[j] - cost / 2 * (abs(s) * w[j] + abs(s0) * w0 if s != s0 else 0.0) - (swap / 365 * w[j] if s > 0 else 0.0)
                        s0, w0 = s, w[j]
                    c += 1
    return out, ch


def table(C, sh=0, mult=1.0, lag=2, only=None, d0=O0):
    """全部の指標の表。sh：数字を何日ずらすか"""
    n = int(C.m.max()) + 1
    i0 = int(np.searchsorted(C.ix, np.datetime64(d0)))
    R, H = [], []
    for k in range(len(C.names)) if only is None else only:
        z = C.z[k]
        if sh:
            f = int(np.flatnonzero(np.isfinite(z).any(0))[0])
            g = len(z[0]) if np.isfinite(z[:, -1]).any() else int(np.flatnonzero(np.isfinite(z).any(0))[-1]) + 1
            z = z.copy()
            z[:, f:g] = np.roll(z[:, f:g], sh, 1)
        o, h = grid(z, C.r, C.w, C.ok, C.m, n, mult * COST[C.a], SWAP[C.a], i0, np.array(TH), lag)
        R.append(o)
        H.append(h)
    return np.array(R), np.array(H)


def choose(R, C):
    """BTC の2012年7月〜2018年12月だけで、指標ごとに1つ選ぶ"""
    a, b = C.months(O0, "2018-12-31")
    v = R[:, :, a:b]
    s = v.std(2, ddof=1)
    st = np.where(s > 0, v.mean(2) / np.where(s > 0, s, 1) * 12 ** .5, -9)
    return st


def count(C):
    """選ぶ期間だけの、向きが変わった数"""
    i0, i1 = np.searchsorted(C.ix, np.datetime64(O0)), np.searchsorted(C.ix, np.datetime64("2019-01-01"))
    H = []
    for k in range(len(C.names)):
        H.append(grid(C.z[k][:, :i1], C.r[:i1], C.w[:i1], C.ok[:i1], C.m, int(C.m.max()) + 1, 0.0, 0.0, int(i0), np.array(TH), 2)[1])
    return np.array(H)


def pick(st, H, k):
    return int(np.argmax(np.where(H[k] >= 24, st[k], -9)))


def name(j):
    t, d, th, m = CFG[j]
    return f"{TN[t]}が{TH[th]:g}倍を{'上' if d > 0 else '上（向きは逆）'}・{MO[m]}"


def check():
    B, E = Coin("btc"), Coin("eth")
    for C in (B, E):
        o = np.load(os.path.join(BN, C.a.upper() + ".npy"))
        t = pd.to_datetime(o[:, 0] if o[0, 0] < 1e11 else o[:, 0] / 1000, unit="s")
        c = pd.Series(o[:, 4], index=t)
        c = c[~c.index.duplicated()]
        d = c[c.index.hour == 23]
        d.index = d.index.normalize()
        q = pd.concat([d, C.p], axis=1, keys=["bn", "cm"]).dropna().loc["2018":]
        x = q.bn / q.cm - 1
        rr = q.pct_change().dropna()
        print(C.a, "値段：日の終わりのバイナンスとの差の真ん中", f"{100 * x.abs().median():.3f}%", "　1日の値動きの相関", r4(rr.bn.corr(rr.cm), 4), "　日の数", len(q), "　始まり", C.ix[0].date(), "　終わり", C.ix[-1].date())
        w = rr.bn.shift(1).corr(rr.cm)
        print("　わざと1日ずらすと", r4(w, 3))
        assert rr.bn.corr(rr.cm) > .98 and abs(w) < .2                   # 朝9時の値段の決め方が少し違うので、ぴったりにはならない
    # 数字と値動きの時刻：わざと先を見る形（lag=-1）は良くなり、lag=2 は後の数字を変えても同じ
    z = B.z[6].copy()
    k = 3000
    a = grid(z, B.r, B.w, B.ok, B.m, int(B.m.max()) + 1, 0.0, 0.0, 600, np.array(TH), 2)[0]
    z[:, k:] = 9 * np.random.default_rng(0).normal(size=z[:, k:].shape)
    b = grid(z, B.r, B.w, B.ok, B.m, int(B.m.max()) + 1, 0.0, 0.0, 600, np.array(TH), 2)[0]
    m = B.m[k + 1]
    assert np.allclose(a[:, :m], b[:, :m]) and not np.allclose(a[:, m + 1:], b[:, m + 1:])
    p = views(pd.Series(np.log(B.p.to_numpy()), B.ix))
    f = lambda lag: max(stab(v[90:180]) for v in grid(p, B.r, B.w, B.ok, B.m, int(B.m.max()) + 1, 0.0, 0.0, 600, np.array(TH), lag)[0])      # noqa: E731
    print("値段の1日の変化で、当日の値動きを当てる形（わざと先を見る）の安定度", r4(f(0)), "　2日空けた本当の形のいちばん良いもの", r4(f(2)))
    assert f(0) > 8 > f(2)
    # 素直な書き方で1つの設定を数え直す
    j = CFG.index((3, -1, 2, 0))
    C, k = E, 0
    R, H = table(C)
    z, s0, w0, v = C.z[k][3], 0, 0.0, {}
    for i in range(int(np.searchsorted(C.ix, np.datetime64(O0))), len(C.ix)):
        if not C.ok[i]:
            continue
        x = z[i - 2]
        s = -1 if x > 1 else 1 if x < -1 else 0
        g = s * (.01 / np.std(C.r[i - 30:i], ddof=1)) * C.r[i]
        ww = .01 / np.std(C.r[i - 30:i], ddof=1)
        if s != s0:
            g -= COST["eth"] / 2 * (abs(s) * ww + abs(s0) * w0)
        if s > 0:
            g -= SWAP["eth"] / 365 * ww
        v[C.m[i]] = v.get(C.m[i], 0) + g
        s0, w0 = s, ww
    bad = max(abs(R[k, j, m] - g) for m, g in v.items())
    print("1つの設定の数え直し、月", len(v), "差の最大", f"{bad:.1e}")
    assert bad < 1e-9 and len(v) > 100
    print("指標", len(B.names) - 1, "個 ×", len(CFG), "通り。数字の抜け", int(np.isnan(B.z[:, :, 700:]).sum()), "（BTC、2年目から）")


FIX = ("MVRV が1を割ったら買い、3を超えたら降りる", "ハッシュリボン（30日平均が60日平均を上に抜けたら買い、下に抜けたら降りる）", "ピュエルが0.5を割ったら買い、2を超えたら降りる", "取引所の差し引き入金（7日）が多い時は売り・少ない時は買い（1倍の線）", "ずっと買い（比べる相手）")


def fixed(C):
    """よく書かれている決まりの向き"""
    q, n = C.q, len(C.ix)
    s = np.zeros((5, n))
    mv = q["CapMVRVCur"].to_numpy()
    pu = (q["IssTotUSD"] / q["IssTotUSD"].rolling(365).mean()).to_numpy()
    for i, (x, lo, hi) in ((0, (mv, 1, 3)), (2, (pu, .5, 2))):
        on = 0
        for j in range(n):
            if x[j] < lo:
                on = 1
            elif x[j] > hi:
                on = 0
            s[i, j] = on
    h = q["HashRate"]
    s[1] = (h.rolling(30).mean() > h.rolling(60).mean()).to_numpy()
    z = C.z[C.names.index("差し引きの入金")][1]
    s[3] = np.where(z > 1, -1, np.where(z < -1, 1, 0))
    s[4] = 1
    return s


def pnl(C, s, mult=1.0):
    out = np.zeros(int(C.m.max()) + 1)
    s = np.r_[0, 0, s[:-2]]
    s0 = w0 = 0.0
    for j in range(int(np.searchsorted(C.ix, np.datetime64(O0))), len(s)):
        if C.ok[j]:
            out[C.m[j]] += s[j] * C.w[j] * C.r[j] - (mult * COST[C.a] / 2 * (abs(s[j]) * C.w[j] + abs(s0) * w0) if s[j] != s0 else 0) - (SWAP[C.a] / 365 * C.w[j] if s[j] > 0 else 0)
            s0, w0 = s[j], C.w[j]
    return out


def run():
    os.makedirs(OUT, exist_ok=True)
    B, E = Coin("btc"), Coin("eth")
    (R, _), (R2, _), (Q, _) = table(B), table(B, mult=2.0), table(E)
    H, st = count(B), choose(R, B)
    n = len(B.names) - 1                                                 # 最後は「値段だけ」
    a, b = B.months(T0, T1)
    h1, h2 = B.months("2021-01-01", "2023-12-31"), B.months("2024-01-01", T1)
    o0, o1 = B.months(O0, "2018-12-31")
    J = [pick(st, H, k) for k in range(n + 1)]
    f = lambda v: [stab(v[a:b]), stab(v[h1[0]:h1[1]]), stab(v[h2[0]:h2[1]])]      # noqa: E731
    rows = []
    eth = [k for k in range(n) if B.names[k] != "計算力"]
    P, P2, PE = (sum(T[k, J[k]] for k in ks) / len(ks) for T, ks in ((R, range(n)), (R2, range(n)), (Q, eth)))
    for k in range(n + 1):
        x = R[k, J[k]]
        rows.append(dict(指標=B.names[k], 選んだ形=name(J[k]), 選んだ時=st[k, J[k]], 向きが変わった数=int(H[k, J[k]]), **dict(zip(("二〇一九年から", "二一から二三年", "二四から二六年"), f(x))), 費用2倍=stab(R2[k, J[k]][a:b]), ETH=stab(Q[k, J[k]][a:b]) if B.names[k] != "計算力" else np.nan,
                         百六十八通りの真ん中=np.nanmedian([stab(v[a:b]) for v in R[k]])))
    rows.append(dict(指標="12個を一緒に", 選んだ形="同じ重さ", 選んだ時=stab(P[o0:o1]), 向きが変わった数=0, **dict(zip(("二〇一九年から", "二一から二三年", "二四から二六年"), f(P))), 費用2倍=stab(P2[a:b]), ETH=stab(PE[a:b]), 百六十八通りの真ん中=np.nan))
    T = pd.DataFrame(rows)
    T.round(3).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print(T.round(2).to_string())
    rng, F = np.random.default_rng(87), []
    ln = min(int(np.isfinite(B.z[k]).any(0).sum()) for k in range(n))
    for sh in rng.integers(365, ln - 365, 1000).tolist():
        V, _ = table(B, sh, only=range(n))
        s = choose(V, B)
        x = [V[k, pick(s, H, k)] for k in range(n)]
        F.append([stab(sum(x)[a:b]), max(stab(v[a:b]) if v[a:b].std() > 0 else -9 for v in x)])
    F = np.array(F)
    f95 = np.quantile(F, .95, axis=0)
    g, pr = T.iloc[-1], T.iloc[n]
    L = [("1. 12個を一緒に回して、2019年からの BTC の安定度が1.0以上", r4(g.二〇一九年から), g.二〇一九年から >= 1),
         ("2. 前半・後半・費用2倍がどれも0.5以上", f"{r4(g.二一から二三年)}・{r4(g.二四から二六年)}・{r4(g.費用2倍)}", min(g.二一から二三年, g.二四から二六年, g.費用2倍) >= .5),
         ("3. ずらした1,000組の95%点より上", f"{r4(g.二〇一九年から)} 対 {r4(f95[0])}（上から{r4(100 * (F[:, 0] >= g.二〇一九年から).mean(), 0):.0f}%）", g.二〇一九年から > f95[0]),
         ("4. ETH で0.5以上", r4(g.ETH), g.ETH >= .5),
         ("5. 値段だけの形より0.1以上高い", f"{r4(g.二〇一九年から)} 対 {r4(pr.二〇一九年から)}", g.二〇一九年から >= pr.二〇一九年から + .1)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if v else "×") for p, q, v in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[2] else "×", q[0], "：", q[1])
    print("答え：", "★（仮）" if all(q[2] for q in L) else "使わない" if not (L[0][2] and L[2][2]) else "△")
    t = T.iloc[:n]
    print("1つだけで、でたらめの「12個のいちばん良いもの」の95%点", r4(f95[1]), "を超えた指標", list(t[t.二〇一九年から > f95[1]].指標))
    X = []
    for nm, sb, se in zip(FIX, fixed(B), fixed(E)):
        x, y = pnl(B, sb), pnl(E, se)
        i0, i1 = np.searchsorted(B.ix, np.datetime64(O0)), np.searchsorted(B.ix, np.datetime64(T0))
        X.append(dict(決まり=nm, 前_2012年7月から2018年=stab(x[o0:o1]), 後_2019年から=stab(x[a:b]), 二一から二三年=stab(x[h1[0]:h1[1]]), 二四から二六年=stab(x[h2[0]:h2[1]]), ETH_2019年から=stab(y[a:b]) if y[a:b].std() > 0 else np.nan, 後に入った回数=int((np.diff(np.abs(sb[i1:])) > 0).sum()), 後に持っていた日の割合=r4(100 * (sb[i1:] != 0).mean(), 0)))
    X = pd.DataFrame(X).round(2)
    X.to_csv(os.path.join(OUT, "famous.csv"), index=False)
    print(X.to_string())
    A = np.load(A144)[:, 24:24 + (b - a)]
    c = [np.corrcoef(v, P[a:b])[0, 1] for v in A]
    u = lambda v: v / v.std(ddof=1)                                      # noqa: E731
    print("オススメの形との相関", r4(np.median(c)), "　同じぶれで足した時（", b - a, "か月、144通りの真ん中）", r4(np.median([stab(v) for v in A])), "→", r4(np.median([stab(u(v) + u(P[a:b])) for v in A])))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
