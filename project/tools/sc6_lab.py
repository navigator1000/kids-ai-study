#!/usr/bin/env python3
"""荒れた時の逆張り（REB）を、まだ見ていない2019〜2024年の金で確かめる（2026-12-23、計画書 research/reb_gold.md）。

使い方（<暗号>・<金> は sc5_lab.py と同じ場所。<時間足>・<1分足> は Dukascopy の公開ファイルを置く場所）
  python3 -I -W ignore project/tools/sc6_lab.py <暗号> <金> <時間足> <1分足> days    時間足から、1分足を取る日を選ぶ（一覧を <1分足>/list.txt に）
  python3 -I -W ignore project/tools/sc6_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（見終わっている2025・2026年に同じ手順を当てる。2019〜2024年の成績は出さない）
  python3 -I -W ignore project/tools/sc6_lab.py <暗号> <金> <時間足> <1分足> count   2019〜2024年の合図の回数だけと、線を通る見込み（成績は出さない）。買値を取る一覧 list_ask.txt も書く
  python3 -I -W ignore project/tools/sc6_lab.py <暗号> <金> <時間足> <1分足> run     本番

ファイル：<時間足>/2019-01.bi5（XAUUSD/2019/00/BID_candles_hour_1.bi5。URL の月は0から）、<1分足>/2019-01-02.bi5（売値）、<1分足>/ask/2019-01-02.bi5（買値）。

決まり：5分足の RSI（14本）が20を下に抜けた最初の足で買い、80を上に抜けた最初の足で売り。次の1分の始値で入り、60分後の始値で出る。
入るのは、直近4時間の「5分間の値幅」の平均 u が値段の0.12%以上の時だけ。同時に持つのは1つ。60分以内に市場が閉まる時は入らない。
"""
import glob
import lzma
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc5_lab as L  # noqa: E402
import pandas as pd  # noqa: E402

S, DAY = L.S, L.DAY
DKH, DKM = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 5 else (".", ".")
OUT = os.path.join(HERE, "..", "research", "reb_gold")
S.OUT = OUT
U0, LO, HOLD = 0.0012, 20, 60
COST = L.COSTG                                    # 往復0.02%
HIT = (0.42, 0.90)                                # 1分足を取る日の線：時間足4〜5本の平均の値幅（%）と、3本の中の動き（%）。その時間が3本の中の端を付けたことも条件
WARM = 500                                        # つながった並びの始まりから、合図を使い始めるまでの分
GAP = 15                                          # これより長く値段がない所は、市場が閉まっていたとみなす
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])


def bi5(p):
    a = np.frombuffer(lzma.decompress(open(p, "rb").read()), DT)
    return a[a["v"] > 0]


def hours():
    """時間足の表（取引のあった時間だけ）。hr＝1970年からの時間"""
    R = []
    for f in sorted(glob.glob(os.path.join(DKH, "*.bi5"))):
        a = bi5(f)
        t0 = int(np.datetime64(os.path.basename(f)[:7] + "-01T00", "h").astype(np.int64))
        R.append(pd.DataFrame({"hr": t0 + (a["t"] // 3600).astype(np.int64), **{k: a[k] / 1000.0 for k in "ohlc"}}))
    H = pd.concat(R, ignore_index=True)
    assert H.hr.is_monotonic_increasing and H.hr.is_unique
    return H


def pick_days(H):
    """荒れた合図が出るかもしれない時間と、その前9本・後ろ3本の時間が入る日付（1970年からの日）"""
    r = (H.h - H.l) / H.c * 100
    mx = np.maximum(r.rolling(4).mean(), r.rolling(5).mean())
    lo3, hi3 = H.l.rolling(3).min(), H.h.rolling(3).max()
    dn, up = (hi3 - H.l) / H.c * 100, (H.h - lo3) / H.c * 100
    i = np.flatnonzero((mx >= HIT[0]) & (((dn >= HIT[1]) & (H.l <= lo3)) | ((up >= HIT[1]) & (H.h >= hi3))))
    j = np.unique((i[:, None] + np.arange(-9, 4)[None]).ravel())
    return np.unique(H.hr.to_numpy()[j[(j >= 0) & (j < len(H))]] // 24), H.hr.to_numpy()[i]


def daily_atr(H):
    """日足（日本時間9時区切り。金曜の引けの後と日曜の夜は金曜に入れる）の ATR（14日、前の日まで）。{日付: ATR}"""
    t = pd.to_datetime(H.hr.to_numpy() * 3600, unit="s")
    d = t.normalize()
    d = d.where(d.dayofweek != 6, d - pd.Timedelta(days=2))
    g = H.groupby(d).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("h", "size"))
    g = g[g.n >= 6]
    tr = np.maximum(g.h, g.c.shift()) - np.minimum(g.l, g.c.shift())
    a = tr.rolling(14).mean().shift()
    return {int(k.value // 86_400_000_000_000): float(v) for k, v in a.items()}


def chunks(M, H, days):
    """1分足 M（t は1970年からの分、o h l c）を、つながった並びに分ける。取っていない日をはさむ所と、並びの先頭で切る"""
    hr = H.hr.to_numpy()
    cov = np.isin(hr // 24, days)
    lab = np.cumsum(np.r_[True, cov[1:] != cov[:-1]])
    out = []
    t = M["t"]
    lb = dict(zip(hr[cov].tolist(), lab[cov].tolist()))
    of = np.array([lb.get(int(q), -1) for q in t // 60])
    for g in np.unique(of[of >= 0]):
        i = np.flatnonzero(of == g)
        tt = t[i]
        step = np.diff(tt)
        # 短い抜け（GAP 分まで）は前の終値で埋める。長い抜けは市場が閉まっていたとみなしてつなぐ
        add = np.flatnonzero((step > 1) & (step <= GAP))
        full = np.concatenate([tt] + [np.arange(tt[k] + 1, tt[k + 1]) for k in add]) if len(add) else tt
        full.sort()
        q = np.searchsorted(tt, full, "right") - 1
        ok = tt[q] == full
        c = M["c"][i][q]
        x = dict(t=full, ok=ok, c=c, **{k: np.where(ok, M[k][i][q], c) for k in "ohl"})
        out.append(x)
    return out


def prep(x, atr):
    """並び1つに、u・RSI の合図・入ってよい分・量を付ける"""
    n = len(x["t"])
    pc = S.lag(x["c"], 5)
    tr5 = np.fmax(S.rmax(x["h"], 5), pc) - np.fmin(S.rmin(x["l"], 5), pc)
    x["u"] = np.nan_to_num(S.rmean(tr5, 240) / x["c"]) if n > 250 else np.zeros(n)
    b = x["t"] // 5
    last = np.flatnonzero(np.r_[b[1:] != b[:-1], True])          # 時計の5分ごとの最後の分
    r = S.rsi(x["c"][last], 14)
    k, d = S.first(S.sign3(r < LO, r > 100 - LO))
    x["k"], x["d"] = last[k], d.astype(int)
    can = np.zeros(n, bool)
    i = np.arange(1, max(n - 61, 1))
    can[i] = (x["t"][np.minimum(i + 60, n - 1)] - x["t"][i - 1] == 61) & x["ok"][i] & x["ok"][i - 1]
    can[:WARM] = False
    x["can"] = can
    t = pd.to_datetime(x["t"] * 60, unit="s")
    dd = t.normalize()
    late = (dd.dayofweek == 6)
    dd = (dd.to_numpy().astype("datetime64[D]").astype(np.int64) - np.where(late, 2, 0))
    x["w"] = x["o"] / np.array([atr.get(int(q), np.nan) for q in dd])
    x["can"] &= np.isfinite(x["w"])
    return x


def trades(X, u0=U0, hold=HOLD, delay=0):
    out = []
    for z, x in enumerate(X):
        free, n = 0, len(x["t"])
        for k, s in zip(x["k"].tolist(), x["d"].tolist()):
            i = k + 1 + delay
            if k + 1 >= n or i < free or not x["can"][k + 1] or x["u"][k] < u0 or i + hold >= n or x["t"][i + hold] - x["t"][k] != 1 + delay + hold:
                continue
            free = i + hold
            out.append((x["t"][i], s, s * (x["o"][i + hold] / x["o"][i] - 1), x["w"][i], x["u"][k], z, i))
    return pd.DataFrame(out, columns=["t", "side", "g", "w", "u", "z", "i"])


def minutes(days, sub=""):
    R = []
    for d in days.tolist():
        p = os.path.join(DKM, sub, str(np.datetime64(d, "D")) + ".bi5")
        if os.path.exists(p):
            a = bi5(p)
            R.append((d * DAY + (a["t"] // 60).astype(np.int64), *[a[k] / 1000.0 for k in "ohlc"]))
    M = {k: np.concatenate([r[i] for r in R]) for i, k in enumerate("tohlc")}
    assert (np.diff(M["t"]) > 0).all()
    return M


def load():
    H = hours()
    d, _ = pick_days(H)
    have = np.array([os.path.exists(os.path.join(DKM, str(np.datetime64(q, "D")) + ".bi5")) for q in d.tolist()])
    lack = [str(np.datetime64(q, "D")) for q in d[~have].tolist() if not os.path.exists(os.path.join(DKM, str(np.datetime64(q, "D")) + ".bi5.none"))]
    assert not lack, f"まだ取れていない日 {len(lack)}: {lack[:5]}"
    atr = daily_atr(H)
    X = [prep(x, atr) for x in chunks(minutes(d), H, d)]
    return H, d, X


def days():
    H = hours()
    d, hit = pick_days(H)
    y = hit.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    d = d[d >= int(np.datetime64("2019-01-01", "D").astype(np.int64)) - 4]
    print("時間足", len(H), "本　荒れた時間", {int(q): int((y == q).sum()) for q in np.unique(y)}, "　取る日", len(d))
    os.makedirs(DKM, exist_ok=True)
    with open(os.path.join(DKM, "list.txt"), "w") as f:
        for q in d.tolist():
            s = str(np.datetime64(q, "D"))
            f.write(f"XAUUSD/{s[:4]}/{int(s[5:7]) - 1:02d}/{s[8:]}/BID_candles_min_1.bi5\t{os.path.join(DKM, s)}.bi5\n")


def tday(v, day):
    v = np.asarray(v, float)
    if len(v) < 3:
        return (float(v.mean()) if len(v) else np.nan), np.nan
    _, j = np.unique(day, return_inverse=True)
    mu = v.mean()
    return float(mu), float(mu / (np.sqrt((np.bincount(j, v - mu) ** 2).sum()) / len(v)))


def seen():
    """見つけるのに使った2025年2〜12月（現物の真ん中の値段）と2026年2〜11月（先物）の取引。sc5_lab の並びのまま"""
    R = []
    for a in L.SEGS:
        x = L.gbase(L.axis(a))
        k, d = next((k, q) for n, k, q, _ in L.gsignals("RSI", 5, x) if n == "14本20/80")
        free = 0
        for q, s in zip(k.tolist(), (-d).tolist()):
            i = q + 1
            if i < free or i + 61 >= len(x["can"]) or not x["can"][i] or x["u"][q] < U0 or x["mon"][q] not in L.TM:
                continue
            free = i + HOLD
            R.append((x["real"][i], int(s), s * (x["o"][i + HOLD] / x["o"][i] - 1), x["w"][i], x["u"][q], a))
    return pd.DataFrame(R, columns=["t", "side", "g", "w", "u", "a"])


def as_dk(a):
    """2025・2026年の1分足を、Dukascopy の時間足・1分足と同じ形の表にする（2025年は1回ごとの売値から）"""
    if a == "XAU25":
        from sc5_data import minute_bars
        f = sorted(glob.glob(os.path.join(L.GOLD, "spot", "*_t.npy")))
        t = np.concatenate([np.load(q) for q in f])
        b = np.concatenate([np.load(q.replace("_t.npy", "_p.npy"))[:, 1] for q in f])
        z = np.load(os.path.join(L.GOLD, "XAU25_1m.npz"))
        X, ok, t0 = minute_bars(t, np.stack([b, b], 1), int(z["t0"]), len(z["X"])), z["ok"], int(z["t0"])
    else:
        X, ok, t0 = L.source(a)
    m = t0 + np.arange(len(X))
    q = np.asarray(ok) & L.is_open(m)
    M = dict(t=m[q], **{k: np.asarray(X[q, i], float) for i, k in enumerate("ohlc")})
    H = pd.DataFrame({"hr": M["t"] // 60, **{k: M[k] for k in "ohlc"}}).groupby("hr").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index()
    return M, H, X, ok, t0


def check():
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    for a in L.SEGS:
        M, H, X0, ok, t0 = as_dk(a)
        d, _ = pick_days(H)
        q = np.isin(M["t"] // DAY, d)
        X = [prep(x, daily_atr(H)) for x in chunks({k: v[q] for k, v in M.items()}, H, d)]
        T = trades(X)
        x = L.gbase(L.axis(a, np.nan_to_num(np.asarray(X0)[:, :5]), ok, t0))
        k, s = next((k, q) for n, k, q, _ in L.gsignals("RSI", 5, x) if n == "14本20/80")
        W, free = [], 0
        for r, v in zip(k.tolist(), (-s).tolist()):
            i = r + 1
            if i < free or i + 61 >= len(x["can"]) or not x["can"][i] or x["u"][r] < U0:
                continue
            free = i + HOLD
            W.append((int(x["real"][i]), int(v), v * (x["o"][i + HOLD] / x["o"][i] - 1), x["w"][i]))
        W = pd.DataFrame(W, columns=["t", "side", "g", "w"])
        lo = max(int(T.t.min()), int(W.t.min()))                         # 全部の1分足で数える方は、慣らしの分だけ始まりが遅い
        T, W = T[T.t >= lo], W[W.t >= lo]
        J = T.merge(W, on=["t", "side"], how="outer", suffixes=("", "2"), indicator=True)
        b = J[J["_merge"] == "both"]
        print(bad(len(b) >= 0.96 * len(W) and len(T) <= 1.04 * len(W)), a, "取る日", len(d), "日。全部の1分足で数えた取引", len(W), "、取った日だけで数えた取引", len(T), "、同じ", len(b),
              "、値動きのずれ", f"{np.abs(b.g - b.g2).max():.1e}", "、量のずれ", f"{np.abs(b.w / b.w2 - 1).max():.1e}")
        print("   片方だけの取引", J[J["_merge"] != "both"][["t", "side", "_merge"]].assign(t=lambda z: z.t.to_numpy().astype("datetime64[m]").astype(str)).to_string(header=False, index=False).replace("\n", " / "))
        # 取引を1回ずつ、元の1分足から引き直す
        e = 0
        px = dict(zip(M["t"].tolist(), M["o"].tolist()))
        for r in T.itertuples():
            y0, y1 = px.get(int(r.t)), px.get(int(r.t) + HOLD)
            e += int(y0 is None or (y1 is not None and abs(r.side * (y1 / y0 - 1) - r.g) > 1e-12))
        print(bad(e == 0 and np.diff(T.t).min() >= HOLD), a, "取引の値段の食い違い", e, "、一番近い間隔", int(np.diff(T.t).min()), "分")
        # 荒れ方と RSI を、日付のある表から別の書き方で
        worst = 0.0
        z = pd.DataFrame({k: M[k] for k in "hlc"}, index=pd.Index(M["t"]))
        for r in T.sample(min(25, len(T)), random_state=1).itertuples():
            y = z.loc[:int(r.t) - 1].tail(260)
            y = y.reindex(np.arange(y.index[0], y.index[-1] + 1)) if y.index[-1] - y.index[0] < 280 else y
            y = y.assign(c=y.c.ffill())
            y = y.assign(h=y.h.fillna(y.c), l=y.l.fillna(y.c)).tail(245)
            tr = np.maximum(y.h.rolling(5).max(), y.c.shift(5)) - np.minimum(y.l.rolling(5).min(), y.c.shift(5))
            e_ = abs(float(tr.tail(240).mean() / y.c.iloc[-1]) / r.u - 1)
            assert np.isfinite(e_) and tr.tail(240).notna().all()
            worst = max(worst, e_)
        print(bad(worst < 1e-9), a, "5分間の値幅の平均のずれ", f"{worst:.0e}")
        Y = [dict(x_, k=x_["k"] - 1) for x_ in X]                          # わざと1分早い合図にすると、食い違いが出るはず
        J = trades(Y).merge(W, on=["t", "side"])
        print(bad(len(J) < 0.2 * len(W)), a, "わざと合図を1分ずらすと、同じ取引は", len(J), "/", len(W))
    H = hours()
    g = np.diff(H.hr.to_numpy())
    print(bad(len(H) > 30000 and (g > 1).mean() < 0.06), "2018年12月〜2024年12月の時間足", len(H), "本、1時間より長い間", int((g > 1).sum()), "か所、50時間より長い間", int((g > 50).sum()))
    y = pd.to_datetime(H.hr.to_numpy() * 3600, unit="s")
    op = L.is_open(H.hr.to_numpy() * 60 + 30)
    print("   ニューヨーク時間の決まりで閉まっているはずの時間にある足", int((~op).sum()), "本", str(y[~op][:3].tolist())[:120])


def count():
    H, d, X = load()
    T = trades(X)
    y = T.t.to_numpy().astype("datetime64[m]").astype("datetime64[Y]").astype(int) + 1970
    day = T.t.to_numpy() // DAY
    print("取った日", len(d), "、並び", len(X), "、取引", len(T), "回・", len(np.unique(day)), "日　年ごと", {int(v): int((y == v).sum()) for v in range(2018, 2025)}, "買い", int((T.side > 0).sum()))
    S.writer("count.csv", [dict(年=v, 回数=int((y == v).sum()), 日数=len(np.unique(day[y == v]))) for v in range(2019, 2025)])
    # 線を通る見込み：見つけた2年の取引を日ごとにまとめて引き直す（平均を1倍・半分・0に替える）
    B = seen()
    r = ((B.g - COST) * B.w).to_numpy()
    r2 = ((B.g - 2 * COST) * B.w).to_numpy()
    _, j = np.unique(B.t.to_numpy() // DAY, return_inverse=True)
    G = [np.flatnonzero(j == v) for v in range(j.max() + 1)]
    m, t = tday(r, B.t.to_numpy() // DAY)
    print("見つけた2年：", len(B), "回・", len(G), "日、費用の後の1回", round(m, 4), "R、t", round(t, 2), "、％の t", [round(v, 3) for v in tday(100 * (B.g - COST), B.t.to_numpy() // DAY)])
    rng, N = np.random.default_rng(6), len(np.unique(day[y >= 2019]))
    h1 = (np.unique(day[y >= 2019]).astype("datetime64[D]") < np.datetime64("2022-01-01")).sum()
    for f in (1.0, 0.5, 0.0):
        hit = 0
        for _ in range(4000):
            q = [G[v] for v in rng.integers(0, len(G), N)]
            i = np.concatenate(q)
            w = np.repeat(np.arange(N), [len(v) for v in q])
            v, v2 = r[i] - m * (1 - f), r2[i] - m * (1 - f)
            mu, tt = tday(v, w)
            hit += mu > 0 and tt >= 2 and v2.mean() > 0 and v[w < h1].mean() > 0 and v[w >= h1].mean() > 0
        print(f"本当の利幅が見つけた2年の{f:.1f}倍の時に、1〜3の線を全部通る割合 {100 * hit / 4000:.1f}%（{N}日）")
    with open(os.path.join(DKM, "list_ask.txt"), "w") as f:
        os.makedirs(os.path.join(DKM, "ask"), exist_ok=True)
        for q in np.unique(np.r_[T.t.to_numpy() // DAY, (T.t.to_numpy() + 190) // DAY]).tolist():
            s = str(np.datetime64(q, "D"))
            f.write(f"XAUUSD/{s[:4]}/{int(s[5:7]) - 1:02d}/{s[8:]}/ASK_candles_min_1.bi5\t{os.path.join(DKM, 'ask', s)}.bi5\n")


def summ(T, cost=COST):
    day = T.t.to_numpy() // DAY
    v = T.g.to_numpy() - cost
    m, t = tday(v * T.w.to_numpy(), day)
    return dict(回数=len(T), 日数=len(np.unique(day)), 一回のR=S.r4(m), t値=S.r4(t, 2), 一回の動き_費用の前パーセント=S.r4(100 * T.g.mean()), 費用を引いた後パーセント=S.r4(100 * v.mean()),
                パーセントのt値=S.r4(tday(v, day)[1], 2), 勝率=S.r4(100 * (v > 0).mean(), 1), 動き割る値幅=S.r4(T.g.sum() / T.u.sum(), 2))


def monthly(T, cost=COST):
    """2019年1月からの月ごとの R（2025年1月と2026年1月は、見つけた時と同じく数えない）"""
    m = T.t.to_numpy().astype("datetime64[m]").astype("datetime64[M]").astype(int) - (2019 - 1970) * 12
    q = (m >= 0) & (m < 95)
    v = np.bincount(m[q], ((T.g - cost) * T.w).to_numpy()[q], 95)
    return v


def run():
    H, d, X = load()
    T = trades(X)
    T = T[T.t >= int(np.datetime64("2019-01-01", "m").astype(np.int64))].reset_index(drop=True)
    y = T.t.to_numpy().astype("datetime64[m]").astype("datetime64[Y]").astype(int) + 1970
    a, b = T[y <= 2021], T[y >= 2022]
    s, s2 = summ(T), summ(T, 2 * COST)
    r = lambda z: float(((z.g - COST) * z.w).mean())          # noqa: E731
    pool = [(z, i) for z, x in enumerate(X) for i in np.flatnonzero(x["can"] & (np.r_[0, x["u"][:-1]] >= U0)).tolist()]
    zi = np.array(pool)
    G = np.array([X[z]["o"][i + HOLD] / X[z]["o"][i] - 1 for z, i in pool])
    w = np.array([X[z]["w"][i] for z, i in pool])
    rng = np.random.default_rng(20261223)
    Z = []
    for _ in range(4000):
        i = rng.integers(0, len(zi), len(T))
        Z.append(((T.side.to_numpy() * G[i] - COST) * w[i]).mean())
    Z = np.array(Z)
    line = [("1. 費用0.02%を引いた1回の平均がプラスで、日ごとの t が2以上", f"{s['一回のR']:+.4f}R、t {s['t値']}", s["一回のR"] > 0 and s["t値"] >= 2), ("2. 費用2倍（0.04%）でもプラス", f"{s2['一回のR']:+.4f}R", s2["一回のR"] > 0),
            ("3. 2019〜21年と2022〜24年がどちらもプラス", f"{r(a):+.4f}R（{len(a)}回）・{r(b):+.4f}R（{len(b)}回）", r(a) > 0 and r(b) > 0),
            ("4. 荒れた時のでたらめな入り4,000回の95%より上", f"上から{100 * (Z >= r(T)).mean():.1f}%（95%点 {np.quantile(Z, 0.95):+.4f}R）", r(T) > np.quantile(Z, 0.95))]
    S.writer("lines.csv", [dict(合格の線=q, 結果=v, 判定="○" if g else "×") for q, v, g in line])
    for q in line:
        print(q)
    B = seen()
    rows = [dict(期間="2019〜2024年（見ていない年）", **s)] + [dict(期間=f"{v}年", **summ(T[y == v])) for v in range(2019, 2025) if (y == v).sum()]
    rows += [dict(期間="買いだけ", **summ(T[T.side > 0])), dict(期間="売りだけ", **summ(T[T.side < 0])), dict(期間="見つけた2025〜26年", **summ(B)), dict(期間="2019〜2026年の全部", **summ(pd.concat([T, B], ignore_index=True)))]
    S.writer("main.csv", rows)
    print(pd.DataFrame(rows).to_string())
    # ランキングの物差し
    rows = []
    keep = np.setdiff1d(np.arange(95), (72, 84))
    for nm, c in (("費用0.02%", COST), ("費用2倍", 2 * COST), ("費用3倍", 3 * COST)):
        m = monthly(pd.concat([T, B], ignore_index=True), c)
        k = lambda i0, i1: S.r4(S.stab(m[keep[(keep >= i0) & (keep < i1)]]), 2)      # noqa: E731
        e = np.cumsum(m[keep] * 0.5)
        rows.append(dict(費用=nm, 二〇一九年から=k(0, 95), 二〇一九から二四年=k(0, 72), 二〇二一から二三年=k(24, 60), 二〇二四から二六年=k(60, 95), 年の増え方パーセント=S.r4(12 * 0.5 * m[keep].mean(), 2),
                         落ち込みパーセント=S.r4(float((np.maximum.accumulate(np.r_[0, e])[1:] - e).max()), 2), 取引のない月の割合=S.r4(100 * (m[keep] == 0).mean(), 0), 年の回数=S.r4((len(T) + len(B)) / (len(keep) / 12), 1)))
    S.writer("rank.csv", rows)
    print(pd.DataFrame(rows).to_string())
    np.savetxt(os.path.join(OUT, "months.csv"), np.c_[np.arange(95), monthly(pd.concat([T, B], ignore_index=True))], fmt=("%d", "%.5f"), delimiter=",", header="2019年1月からの月,R", comments="", encoding="utf-8")
    # 参考：荒れの線・持つ時間・遅れ・本当の売値と買値
    rows = []
    for n, kw in [("本番と同じ", {})] + [(f"荒れの線{v}%", dict(u0=v / 100)) for v in (0.15, 0.2, 0.25)] + [(f"持つ時間{v}分", dict(hold=v)) for v in (15, 30, 120)] + [(f"入るのが{v}分遅れ", dict(delay=v)) for v in (1, 3, 5, 10)]:
        q = trades(X, **kw)
        q = q[q.t >= T.t.min()]
        rows.append(dict(変えた所=n, **summ(q)))
    S.writer("near.csv", rows)
    print(pd.DataFrame(rows).to_string())
    q = np.unique(np.r_[T.t.to_numpy() // DAY, (T.t.to_numpy() + HOLD) // DAY])
    A = minutes(q, "ask")
    ask = dict(zip(A["t"].tolist(), A["o"].tolist()))
    B_ = minutes(q)
    bid = dict(zip(B_["t"].tolist(), B_["o"].tolist()))
    v, sp, i_ = [], [], []
    for n, r_ in enumerate(T.itertuples()):
        p = [ask.get(int(r_.t)), bid.get(int(r_.t)), ask.get(int(r_.t) + HOLD), bid.get(int(r_.t) + HOLD)]
        if None in p:
            continue
        v.append(p[3] / p[0] - 1 if r_.side > 0 else 1 - p[2] / p[1])
        sp.append(((p[0] - p[1]) / p[1] + (p[2] - p[3]) / p[3]) / 2)
        i_.append(n)
    K = T.iloc[i_]
    v, sp, yy = np.array(v), np.array(sp), y[i_]
    m, t = tday(v * K.w.to_numpy(), K.t.to_numpy() // DAY)
    rows = [dict(期間="2019〜2024年", 回数=len(v), 本当の売値買値で数えた1回パーセント=S.r4(100 * v.mean()), 一回のR=S.r4(m), t値=S.r4(t, 2), その時の差パーセント=S.r4(100 * sp.mean()), 差の上から5パーセント=S.r4(100 * np.quantile(sp, 0.95)))]
    rows += [dict(期間=f"{q}年", 回数=int((yy == q).sum()), 本当の売値買値で数えた1回パーセント=S.r4(100 * v[yy == q].mean()), 一回のR=S.r4(float((v * K.w.to_numpy())[yy == q].mean())), t値="", その時の差パーセント=S.r4(100 * sp[yy == q].mean()),
                  差の上から5パーセント=S.r4(100 * np.quantile(sp[yy == q], 0.95))) for q in range(2019, 2025) if (yy == q).sum()]
    S.writer("quotes.csv", rows)
    print(pd.DataFrame(rows).to_string())
    T.assign(時刻=T.t.to_numpy().astype("datetime64[m]").astype(str)).rename(columns=dict(side="向き", g="値動き", w="量", u="値幅"))[["時刻", "向き", "値動き", "量", "値幅"]].round(6).to_csv(os.path.join(OUT, "trades.csv"), index=False)


if __name__ == "__main__":
    {"days": days, "check": check, "count": count, "run": run}[sys.argv[5]]()
