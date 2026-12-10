"""第3の網羅探し VF：まだ一度も試していない「信号処理」の物差しで BTC・ETH・SOL を売り買いする。

VF01 カルマンフィルター（水準と傾きを毎回見直す）：傾きの向きで持つ。q＝傾きの変わりやすさ。
VF02 エーラースのスーパースムーザー＋ルーフィングフィルター：波の谷で買い・山で売り（逆張り）／滑らかな線の向き（順張り）。
VF03 順列エントロピー（並び方の乱雑さ）：乱雑さが低い（並びが揃っている）時だけ、直前の向きに乗る。
VF04 自己相関で測った「今の波の長さ」でサイン波の位置を出し、谷で買い・山で売る（エーラースのサイン波）。
VF05 フィッシャー変換（エーラース）：N本の中の位置を変換し、行き過ぎで逆張り／向きの変わり目で順張り。
VF06 ラゲールRSI（エーラース）：0.2を上に抜けたら買い・0.8を下に抜けたら売り。
VF07 フラクタル適応移動平均（FRAMA）：値段が線より上なら買い・下なら売り。
VF08 分散比（ローとマッキンレー）：24時間の分散比が1より大きい時は順張り、小さい時は逆張り。

足：1時間足と4時間足（VF01・VF07 は日足も）。コスト：往復 BTC・ETH 0.05%・SOL 0.10%、買いのスワップ BTC 年30%・ETH 年35%・SOL 年11.67%。
選び方：前半（2021〜2023）で一番安定度の高い設定 → 後半（2024〜2026-11）の安定度を見る。
ニセ：持ち方の並びを30日以上ずらしたもの10本で、同じ選び方をした時の後半の安定度。

使い方：python3 -I project/tools/v3_sigproc.py <cache/v3> <out>
"""
import os
import sys
from math import factorial

import numpy as np
import pandas as pd

FRONT = ("2021-01-01", "2023-12-31")
BACK = ("2024-01-01", "2026-11-30")
COST = {"BTC": 0.0005, "ETH": 0.0005, "SOL": 0.0010}
SWAPY = {"BTC": 0.30, "ETH": 0.35, "SOL": 0.1167}


def load(cache, sym, rule):
    z = np.load(os.path.join(cache, "h1", f"{sym}.npz"))
    df = pd.DataFrame({k: z[k] for k in ("o", "h", "l", "c")}, index=pd.to_datetime(z["t"], unit="ms"))
    df = df.loc["2020-06-01":"2026-11-30 23:00"]
    if rule != "1h":
        df = df.resample(rule, label="left", closed="left").agg({"o": "first", "h": "max", "l": "min", "c": "last"}).dropna()
    return df


# ---------- 物差し（どれも足の終値の時点で分かる値だけを使う） ----------
def kalman_slope(y, q):
    n = len(y)
    x = np.array([y[0], 0.0])
    P = np.eye(2)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = np.array([[q, 0.0], [0.0, q * q]]) * np.var(np.diff(y[:500]))
    R = np.var(np.diff(y[:500]))
    out = np.empty(n)
    for i in range(n):
        x = F @ x
        P = F @ P @ F.T + Q
        k = P[:, 0] / (P[0, 0] + R)
        x = x + k * (y[i] - x[0])
        P = P - np.outer(k, P[0])
        out[i] = x[1]
    return out


def super_smoother(x, L):
    a = np.exp(-1.414 * np.pi / L)
    b = 2 * a * np.cos(1.414 * np.pi / L)
    c2, c3 = b, -a * a
    c1 = 1 - c2 - c3
    out = np.array(x, dtype=float)
    for i in range(2, len(x)):
        out[i] = c1 * (x[i] + x[i - 1]) / 2 + c2 * out[i - 1] + c3 * out[i - 2]
    return out


def roofing(c, hp, lp):
    a = (np.cos(0.707 * 2 * np.pi / hp) + np.sin(0.707 * 2 * np.pi / hp) - 1) / np.cos(0.707 * 2 * np.pi / hp)
    h = np.zeros(len(c))
    for i in range(2, len(c)):
        h[i] = ((1 - a / 2) ** 2) * (c[i] - 2 * c[i - 1] + c[i - 2]) + 2 * (1 - a) * h[i - 1] - (1 - a) ** 2 * h[i - 2]
    return super_smoother(h, lp)


def perm_entropy(r, m, w):
    n = len(r)
    codes = np.zeros(n, dtype=np.int64)
    X = np.stack([r[i:n - m + 1 + i] for i in range(m)], axis=1)
    rk = np.argsort(np.argsort(X, axis=1), axis=1)
    cd = (rk * (m ** np.arange(m))).sum(axis=1)
    codes[m - 1:] = cd
    codes[:m - 1] = -1
    oh = pd.get_dummies(pd.Series(codes)).astype(float)
    oh = oh.drop(columns=[-1], errors="ignore")
    p = oh.rolling(w).mean()
    H = -(p * np.log(p.where(p > 0))).sum(axis=1, min_count=1) / np.log(factorial(m))
    return H.values


def dominant_period(x, lo=10, hi=48, avg=3):
    """自己相関の周期図（エーラース）を簡単にしたもの：lo〜hi本の中で一番強い周期。"""
    n = len(x)
    s = pd.Series(x)
    best = np.full(n, np.nan)
    cors = {}
    for lag in range(3, hi + 1):
        cors[lag] = s.rolling(hi).corr(s.shift(lag)).values
    C = np.stack([cors[l] for l in range(3, hi + 1)], axis=1)
    per = np.arange(lo, hi + 1)
    pw = np.zeros((n, len(per)))
    lags = np.arange(3, hi + 1)
    for j, P in enumerate(per):
        cs = np.cos(2 * np.pi * lags / P)
        sn = np.sin(2 * np.pi * lags / P)
        pw[:, j] = np.nansum(C * cs, axis=1) ** 2 + np.nansum(C * sn, axis=1) ** 2
    pw = pd.DataFrame(pw).ewm(span=avg).mean().values
    ok = np.isfinite(C).all(axis=1)
    best[ok] = per[np.argmax(pw[ok], axis=1)]
    return best


def sine_phase(x, period):
    """その時の周期で、直近1周期の値の DFT から位相を出す（0〜360度）。"""
    n = len(x)
    ph = np.full(n, np.nan)
    for i in range(60, n):
        P = period[i]
        if not np.isfinite(P):
            continue
        P = int(P)
        seg = x[i - P + 1:i + 1]
        k = np.arange(P)
        re = np.sum(seg * np.cos(2 * np.pi * k / P))
        im = np.sum(seg * np.sin(2 * np.pi * k / P))
        ph[i] = (np.degrees(np.arctan2(im, re)) + 360) % 360
    return ph


def fisher(c, N):
    s = pd.Series(c)
    lo, hi = s.rolling(N).min(), s.rolling(N).max()
    v = (2 * ((s - lo) / (hi - lo + 1e-12) - 0.5)).values
    val = np.zeros(len(c))
    fi = np.zeros(len(c))
    for i in range(1, len(c)):
        if not np.isfinite(v[i]):
            continue
        val[i] = np.clip(0.66 * v[i] + 0.67 * val[i - 1], -0.999, 0.999)
        fi[i] = 0.5 * np.log((1 + val[i]) / (1 - val[i])) + 0.5 * fi[i - 1]
    return fi


def laguerre_rsi(c, g):
    L0 = L1 = L2 = L3 = c[0]
    out = np.full(len(c), 0.5)
    for i in range(len(c)):
        l0p, l1p, l2p = L0, L1, L2
        L0 = (1 - g) * c[i] + g * L0
        L1 = -g * L0 + l0p + g * L1
        L2 = -g * L1 + l1p + g * L2
        L3 = -g * L2 + l2p + g * L3
        cu = max(L0 - L1, 0) + max(L1 - L2, 0) + max(L2 - L3, 0)
        cd = max(L1 - L0, 0) + max(L2 - L1, 0) + max(L3 - L2, 0)
        out[i] = cu / (cu + cd) if cu + cd > 0 else out[i - 1]
    return out


def frama(h, l, c, N):
    n = len(c)
    out = np.array(c, dtype=float)
    half = N // 2
    H, Lo = pd.Series(h), pd.Series(l)
    n1 = ((H.rolling(half).max() - Lo.rolling(half).min()) / half).values
    n2 = ((H.shift(half).rolling(half).max() - Lo.shift(half).rolling(half).min()) / half).values
    n3 = ((H.rolling(N).max() - Lo.rolling(N).min()) / N).values
    for i in range(1, n):
        if not (np.isfinite(n1[i]) and np.isfinite(n2[i]) and n1[i] + n2[i] > 0 and n3[i] > 0):
            continue
        dim = (np.log(n1[i] + n2[i]) - np.log(n3[i])) / np.log(2)
        a = float(np.clip(np.exp(-4.6 * (dim - 1)), 0.01, 1))
        out[i] = a * c[i] + (1 - a) * out[i - 1]
    return out


def hold_state(buy, sell):
    """買いの合図で+1、売りの合図で−1、それ以外は前のまま。"""
    s = np.where(buy, 1.0, np.where(sell, -1.0, np.nan))
    return pd.Series(s).ffill().fillna(0).values


def signals(df, bar):
    c = df["c"].values
    lc = np.log(c)
    r = np.diff(lc, prepend=lc[0])
    out = {}
    qs = (1e-3, 1e-2, 1e-1, 1.0)
    for q in qs:
        sl = kalman_slope(lc, q)
        out[("VF01", f"q={q}")] = np.sign(sl)
        if bar != "1d":
            z = sl / pd.Series(sl).rolling(500, min_periods=200).std().values
            out[("VF01", f"q={q}・強い時だけ")] = np.where(z > 0.5, 1.0, np.where(z < -0.5, -1.0, 0.0))
    if bar == "1d":
        for N in (10, 20, 40):
            fr = frama(df["h"].values, df["l"].values, c, N)
            out[("VF07", f"N={N}")] = np.where(c > fr, 1.0, -1.0)
        return out
    for hp, lp in ((48, 10), (96, 20), (24, 6)):
        rf = roofing(c, hp, lp)
        sd = pd.Series(rf).rolling(500, min_periods=200).std().values
        for k in (0.5, 1.0):
            buy = (rf > -k * sd) & (np.roll(rf, 1) <= -k * np.roll(sd, 1))
            sell = (rf < k * sd) & (np.roll(rf, 1) >= k * np.roll(sd, 1))
            out[("VF02", f"谷山・{hp}/{lp}・k={k}")] = hold_state(buy, sell)
        ss = super_smoother(c, lp * 2)
        out[("VF02", f"滑らかな線の向き・{lp * 2}")] = np.sign(np.diff(ss, prepend=ss[0]))
    for m in (3, 4):
        for w in (48, 96):
            pe = perm_entropy(r, m, w)
            thr = pd.Series(pe).rolling(2000, min_periods=500).quantile(0.2).shift(1).values
            low = pe <= thr
            for L in (1, 6, 24):
                mom = np.sign(pd.Series(lc).diff(L).values)
                out[("VF03", f"m={m}・w={w}・{L}本の向き")] = np.where(low, mom, 0.0)
                out[("VF03", f"比べる：いつも{L}本の向き・m={m}・w={w}")] = np.where(np.isfinite(pe), mom, 0.0) * 0 + mom
    dp = dominant_period(pd.Series(roofing(c, 48, 10)).values)
    ph = sine_phase(roofing(c, 48, 10), dp)
    for lead in (0, 45):
        p2 = (ph + lead) % 360
        buy = (p2 >= 180) & (p2 < 270) & ~((np.roll(p2, 1) >= 180) & (np.roll(p2, 1) < 270))
        sell = (p2 < 90) & ~(np.roll(p2, 1) < 90)
        out[("VF04", f"サイン波・先回り{lead}度")] = hold_state(buy, sell)
    for N in (10, 20, 40):
        fi = fisher(c, N)
        f1 = np.roll(fi, 1)
        out[("VF05", f"N={N}・向き")] = np.where(fi > f1, 1.0, -1.0)
        out[("VF05", f"N={N}・行き過ぎ逆張り")] = hold_state((fi < -1.5) & (fi > f1), (fi > 1.5) & (fi < f1))
    for g in (0.5, 0.7, 0.8):
        lr = laguerre_rsi(c, g)
        l1 = np.roll(lr, 1)
        out[("VF06", f"γ={g}")] = hold_state((lr > 0.2) & (l1 <= 0.2), (lr < 0.8) & (l1 >= 0.8))
    for N in (16, 48):
        fr = frama(df["h"].values, df["l"].values, c, N)
        out[("VF07", f"N={N}")] = np.where(c > fr, 1.0, -1.0)
    rs = pd.Series(r)
    for w, k in ((24 * 7, 4), (24 * 14, 6)) if bar == "1h" else ((42, 4), (84, 6)):
        vk = rs.rolling(k).sum().rolling(w).var() / (k * rs.rolling(w).var())
        mom = np.sign(rs.rolling(k).sum().values)
        out[("VF08", f"w={w}・k={k}")] = np.where(vk.values > 1.1, mom, np.where(vk.values < 0.9, -mom, 0.0))
    return out


def pnl(pos, df, sym, bar):
    per = {"1h": 1 / 24, "4h": 4 / 24, "1d": 1.0}[bar]
    p = pd.Series(np.nan_to_num(pos), index=df.index)
    nxt = df["c"].shift(-1) / df["c"] - 1
    g = p * nxt - p.diff().abs().fillna(p.abs()) * COST[sym] / 2 - p.clip(lower=0) * SWAPY[sym] / 365 * per
    return g.shift(1).fillna(0)          # 損益は次の足に付ける


def stab(x):
    m = x.resample("ME").sum()
    return float(m.mean() / m.std() * np.sqrt(12)) if m.std() > 0 else np.nan


def main(cache, out, K=10, seed=11):
    rng = np.random.default_rng(seed)
    rows, nulls = [], []
    for bar in ("1h", "4h", "1d"):
        for sym in ("BTC", "ETH", "SOL"):
            df = load(cache, sym, bar)
            S = signals(df, bar)
            per_day = {"1h": 24, "4h": 6, "1d": 1}[bar]
            for (vid, prm), pos in S.items():
                g = pnl(pos, df, sym, bar)
                f, b = g.loc[FRONT[0]:FRONT[1]], g.loc[BACK[0]:BACK[1]]
                ps = pd.Series(np.nan_to_num(pos), index=df.index)
                rows.append({"id": vid, "設定": prm, "足": bar, "coin": sym,
                             "前半_年%": f.mean() * 365 * per_day * 100, "前半_安定": stab(f),
                             "後半_年%": b.mean() * 365 * per_day * 100, "後半_安定": stab(b),
                             "年の回数": float(ps.diff().abs().sum() / 2 / (len(ps) / per_day / 365)),
                             "持つ割合": float((ps != 0).mean())})
                for k in range(K):
                    sh = int(rng.integers(30 * per_day, len(pos) - 30 * per_day))
                    gn = pnl(np.roll(np.nan_to_num(pos), sh), df, sym, bar)
                    nulls.append({"id": vid, "設定": prm, "足": bar, "coin": sym, "k": k,
                                  "前半_安定": stab(gn.loc[FRONT[0]:FRONT[1]]), "後半_安定": stab(gn.loc[BACK[0]:BACK[1]])})
            print(f"{bar} {sym} {len(S)}通り", flush=True)
    T, N = pd.DataFrame(rows), pd.DataFrame(nulls)
    T.to_csv(os.path.join(out, "vf_sigproc.csv"), index=False)
    N.to_csv(os.path.join(out, "vf_null.csv"), index=False)
    report(T, N)


def report(T, N):
    pd.set_option("display.width", 250)
    T = T[~T["設定"].str.startswith("比べる")]
    N = N[~N["設定"].str.startswith("比べる")]
    both = (T["前半_安定"] > 0) & (T["後半_安定"] > 0)
    print(f"== VF {len(T)}通り：前半・後半ともプラス {int(both.sum())}（{both.mean() * 100:.0f}%）")
    nb = ((N["前半_安定"] > 0) & (N["後半_安定"] > 0)).groupby(N.k).mean()
    print(f"   ニセ（持ち方をずらしたもの）で同じ割合：平均 {nb.mean() * 100:.0f}%・幅 {nb.min() * 100:.0f}〜{nb.max() * 100:.0f}%")
    sel = T.loc[T.groupby(["id", "足", "coin"])["前半_安定"].idxmax()]
    nsel = N.loc[N.groupby(["id", "足", "coin", "k"])["前半_安定"].idxmax()]
    nmed = nsel.groupby(["id", "足", "coin"])["後半_安定"].agg(["median", lambda v: v.quantile(0.9)])
    nmed.columns = ["ニセ後半_中央", "ニセ後半_90%"]
    sel = sel.join(nmed, on=["id", "足", "coin"])
    cols = ["id", "足", "coin", "設定", "前半_年%", "前半_安定", "後半_年%", "後半_安定", "ニセ後半_中央", "ニセ後半_90%", "年の回数"]
    print("== 前半で選んだ設定の後半（手法×足×銘柄）")
    print(sel[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    g = T.groupby(["id"]).apply(lambda d: pd.Series({"通り": len(d), "両方プラス%": ((d["前半_安定"] > 0) & (d["後半_安定"] > 0)).mean() * 100,
                                                     "後半の中央": d["後半_安定"].median()}), include_groups=False)
    print("== 手法ごと")
    print(g.round(2).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(pd.read_csv(os.path.join(sys.argv[2], "vf_sigproc.csv")), pd.read_csv(os.path.join(sys.argv[2], "vf_null.csv")))
    else:
        os.makedirs(sys.argv[2], exist_ok=True)
        main(sys.argv[1], sys.argv[2])
