#!/usr/bin/env python3
"""現物を買い、同じ量の無期限先物を売って、資金調達率を受け取る（第88部、2026-12-24）。計画書 research/cash_carry.md。

使い方：python3 -I -W ignore project/tools/carry_lab.py <先物の csv の置き場> <現物の1時間足> <a144.npy> get|check|run|more   （more はうしろに <マーク価格の csv の置き場> <Yahoo の日足の置き場>）
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numba as nb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW, BN, A144, CMD = sys.argv[1:5]
OUT = os.path.join(HERE, "..", "research", "cash_carry")
COINS = ("BTC", "ETH")
SPOT, PERP = .0011, .0006                                                # 片道の費用（手数料＋すべり）
LEG, MOVE, KEEP = 2 / 3, .15, .01                                        # 現物の割合・量を合わせ直す値動き・維持の証拠金
M0 = pd.Period("2020-01", "M")
CAP = 975_000
r4 = lambda v, n=2: round(float(v), n)                                   # noqa: E731


def stab(v):
    v = np.asarray(v, float)
    return v.mean() / v.std(ddof=1) * 12 ** .5


def get():
    """Deribit の1時間ごとの資金調達率（interest_1h）"""
    import requests

    def one(j):
        a, s, e = j
        for k in range(5):
            try:
                r = requests.get("https://www.deribit.com/api/v2/public/get_funding_rate_history", params=dict(instrument_name=a + "-PERPETUAL", start_timestamp=int(s.timestamp() * 1000), end_timestamp=int(e.timestamp() * 1000)), headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
                if r.status_code == 200:
                    return [(q["timestamp"], q["interest_1h"], q["interest_8h"], q["index_price"]) for q in r.json()["result"]]
            except (requests.RequestException, KeyError, json.JSONDecodeError):
                pass
            time.sleep(1 + 2 * k)
        raise RuntimeError(j)

    for a in COINS:
        t = pd.date_range("2019-12-31", "2026-12-01", freq="20D").tolist() + [pd.Timestamp("2026-12-01")]
        with ThreadPoolExecutor(4) as ex:
            v = [q for x in ex.map(one, [(a, p, q) for p, q in zip(t[:-1], t[1:])]) for q in x]
        d = pd.DataFrame(v, columns=["t", "h1", "h8", "px"]).drop_duplicates("t").sort_values("t")
        d.to_csv(os.path.join(RAW, f"deribit_{a}.csv"), index=False)
        print(a, len(d), pd.to_datetime(d.t.iloc[[0, -1]], unit="ms").tolist())


def load(a):
    """1時間ごと：現物の終値・先物の終値と高値・その時刻に受け取る率（Binance と Deribit）"""
    s = np.load(os.path.join(BN, a + ".npy"))
    S = pd.Series(s[:, 4], index=pd.to_datetime(s[:, 0] if s[0, 0] < 1e11 else s[:, 0] / 1000, unit="s") + pd.Timedelta(hours=1))
    K, F = [], []
    for f in sorted(os.listdir(RAW)):
        if f.startswith(a + "USDT_k_") and f.endswith(".csv"):
            x = pd.read_csv(os.path.join(RAW, f), header=None, usecols=range(5), low_memory=False)
            K.append(x[pd.to_numeric(x[0], errors="coerce").notna()].astype(float))
        elif f.startswith(a + "USDT_f_") and f.endswith(".csv"):
            F.append(pd.read_csv(os.path.join(RAW, f)))
    K, F = pd.concat(K), pd.concat(F)
    K.index = pd.to_datetime(K[0], unit="ms") + pd.Timedelta(hours=1)    # 終値の時刻
    f = pd.Series(F.last_funding_rate.to_numpy(float), index=pd.to_datetime(F.calc_time, unit="ms").dt.round("h"))
    d = pd.read_csv(os.path.join(RAW, f"deribit_{a}.csv"))
    g = pd.Series(d.h1.to_numpy(float), index=pd.to_datetime(d.t, unit="ms").dt.round("h"))
    ix = pd.date_range("2020-01-01 01:00", "2026-12-01 00:00", freq="h")
    one = lambda v: v[~v.index.duplicated()]                             # noqa: E731
    X = pd.DataFrame(dict(s=one(S).reindex(ix), p=one(K[4]).reindex(ix), h=one(K[2]).reindex(ix)))
    miss = X.isna().sum().to_dict()
    X[["s", "p"]] = X[["s", "p"]].ffill().bfill()
    X["h"] = X.h.fillna(X.p)
    X["f"], X["g"] = f.groupby(level=0).sum().reindex(ix).fillna(0.0), g.groupby(level=0).sum().reindex(ix).fillna(0.0)
    X.attrs.update(miss=miss, nf=len(f), ng=int(g.index.isin(ix).sum()), out=int((~f.index.isin(ix)).sum()))
    return X


@nb.njit(cache=True)
def _hold(s, p, h, r, hr, want, mult, start):
    n = len(s)
    E = np.empty(n)
    cash, q, ref, low, cnt, ent = start, 0.0, 0.0, 9.0, 0, 0.0          # cash：現物を引いた残り（受け取りもここへ入れる）、q：枚数、ent：先物を売った値段
    for i in range(n):
        if q > 0:
            cash += r[i] * q * p[i]                                      # 受け取り（マイナスなら払う）
            low = min(low, (cash + q * (ent - h[i])) / (q * h[i]))       # その1時間の高値での証拠金の余裕
        eq = cash + q * s[i] + q * (ent - p[i])
        if hr[i] == 0:                                                   # 朝9時
            if q > 0 and not want[i]:
                eq -= mult * q * (s[i] * SPOT + p[i] * PERP)
                cash, q = eq, 0.0
            elif want[i] and (q == 0 or abs(s[i] / ref - 1) >= MOVE):
                w = LEG * eq / s[i]
                eq -= mult * abs(w - q) * (s[i] * SPOT + p[i] * PERP)
                cash, q, ent, ref, cnt = eq - w * s[i], w, p[i], s[i], cnt + 1
        E[i] = eq
    return E, low, cnt


def hold(X, rate="f", mult=1.0, on=None, start=1.0):
    """資金1から始めて、1時間ごとの資金。on：日ごとの「持つか」（朝9時に決める）。戻り値：資金の並び・証拠金の余裕がいちばん小さかった時・量を合わせ直した回数"""
    s, p, h, r = (X[k].to_numpy(float) for k in ("s", "p", "h", rate))
    return _hold(s, p, h, r, X.index.hour.to_numpy().astype(np.int64), np.ones(len(s), np.bool_) if on is None else on, float(mult), float(start))


def monthly(X, E):
    """月ごとの増え方（%）"""
    e = pd.Series(E, index=X.index - pd.Timedelta(hours=1))
    m = e.groupby(e.index.to_period("M")).last()
    return 100 * (m / m.shift(1).fillna(1.0) - 1)


def rest(X, days, up, dn=0.0, rate="f"):
    """直近 days 日の平均（年率）が up を超えたら始め、dn を割ったらやめる"""
    y = X[rate].rolling(24 * days).sum().to_numpy() * 365 / days
    h, on, o = X.index.hour.to_numpy(), np.zeros(len(y), bool), False
    for i in np.flatnonzero(h == 0).tolist():
        o = bool(y[i] > up) if not o else not (y[i] < dn)
        on[i:i + 24] = o
    return on


def both(D, **k):
    """BTC と ETH に半分ずつ。月ごとの%の平均"""
    k2 = {q: v for q, v in k.items() if q != "on"}
    return sum(monthly(D[a], hold(D[a], on=k["on"][a] if k.get("on") else None, **k2)[0]) for a in COINS) / 2


W1 = slice("2023-06", "2026-11")


def five(v):
    return [stab(v[W1]), stab(v), stab(v["2021":"2023"]), stab(v["2024":"2026"])]


def check():
    for a in COINS:
        X = load(a)
        print(a, "1時間足の抜け", X.attrs["miss"], "　資金調達率", X.attrs["nf"], "回（範囲の外", X.attrs["out"], "）　Deribit", X.attrs["ng"], "時間　先物と現物の差の真ん中", f"{100 * (X.p / X.s - 1).abs().median():.3f}%", "　いちばん大きい", f"{100 * (X.p / X.s - 1).abs().max():.2f}%")
        assert X.attrs["nf"] > 7500 and X.attrs["ng"] > 60000 and (X.p / X.s - 1).abs().median() < .002
        # 値段がどう動いても打ち消し合うか：資金調達率0・費用0・先物＝現物なら、資金は1のまま
        Y = X.assign(p=X.s, h=X.s, f=0.0)
        e = hold(Y, mult=0.0)[0]
        print("　率0・費用0・先物＝現物の時の資金", r4(e.min(), 12), r4(e.max(), 12))
        assert abs(e - 1).max() < 1e-9
        # 1回ずつの数え直し：最初の合わせ直しまで
        E, low, cnt = hold(X)
        i0 = int(np.flatnonzero(X.index.hour == 0)[0])
        q = LEG / X.s.iloc[i0]
        eq = 1 - q * (X.s.iloc[i0] * SPOT + X.p.iloc[i0] * PERP)
        j = i0 + 24 * 7
        w = eq + sum(X.f.iloc[k] * q * X.p.iloc[k] for k in range(i0 + 1, j + 1)) + q * ((X.s.iloc[j] - X.s.iloc[i0]) - (X.p.iloc[j] - X.p.iloc[i0]))
        k = next(k for k in range(i0 + 24, len(X), 24) if abs(X.s.iloc[k] / X.s.iloc[i0] - 1) >= MOVE)
        print("　7日後の資金：道具", r4(E[j], 10), "　手で", r4(w, 10), "　最初の合わせ直し", X.index[k].date(), "　合わせ直した回数", cnt)
        assert k <= j or abs(E[j] - w) < 1e-12
        f = X.f[X.f != 0]
        print("　率を時刻で：", f.groupby(f.index.hour).size().to_dict())


def run():
    os.makedirs(OUT, exist_ok=True)
    D = {a: load(a) for a in COINS}
    H = {a: hold(D[a]) for a in COINS}
    M = {a: monthly(D[a], H[a][0]) for a in COINS}
    v, v2, vd = both(D), both(D, mult=2.0), both(D, rate="g")
    assert len(v) == 83
    s, s2, sd = five(v), five(v2), five(vd)
    yr = 12 * v[W1].mean()
    lo = min(H[a][1] for a in COINS)
    L = [("1. 1位と同じ物差しで1.27より上", r4(s[0]), s[0] > 1.27),
         ("2. ★の決まり（2020年から）", f"{r4(s[1])}・{r4(s[2])}・{r4(s[3])}・費用2倍{r4(s2[1])}", s[1] >= 1 and min(s[2], s[3], s2[1]) >= .5),
         ("3. Deribit でも同じ窓で1.27より上・2020年から1.0以上", f"{r4(sd[0])}・{r4(sd[1])}", sd[0] > 1.27 and sd[1] >= 1),
         ("4. 1位と同じ窓で年4%以上", f"{r4(yr)}%", yr >= 4),
         ("5. 証拠金がなくならない・いちばん悪い月が−3%より浅い", f"余裕のいちばん小さい時{r4(100 * lo, 1)}%（{100 * KEEP:g}%で強制的に閉じられる）・{r4(v.min())}%", lo > KEEP and v.min() > -3)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if o else "×") for p, q, o in L]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in L:
        print("○" if q[2] else "×", q[0], "：", q[1])
    print("月の平均の t 値", r4(v.mean() / v.std(ddof=1) * len(v) ** .5, 1), "　プラスの月", int((v > 0).sum()), "/", len(v), "　合わせ直した回数", {a: H[a][2] for a in COINS})
    R = [dict(形=n, **dict(zip(("一位の窓", "二〇二〇年から", "二一から二三年", "二四から二六年"), five(x))), 一年パーセント=12 * x.mean(), 一位の窓の一年=12 * x[W1].mean(), 直近12か月=x[-12:].sum(), いちばん悪い月=x.min())
         for n, x in (("いつも持つ（BTC・ETH 半分ずつ）", v), ("費用2倍", v2), ("BTC だけ", M["BTC"]), ("ETH だけ", M["ETH"]), ("Deribit の率", vd))]
    for d in (3, 7, 14, 30):
        for up in (.03, .05, .10):
            on = {a: rest(D[a], d, up) for a in COINS}
            x = both(D, on=on)
            R.append(dict(形=f"休む形：{d}日・年{100 * up:g}%で始める", **dict(zip(("一位の窓", "二〇二〇年から", "二一から二三年", "二四から二六年"), five(x))), 一年パーセント=12 * x.mean(), 一位の窓の一年=12 * x[W1].mean(), 直近12か月=x[-12:].sum(), いちばん悪い月=x.min(),
                          持っていた割合=100 * np.mean([on[a].mean() for a in COINS])))
    R = pd.DataFrame(R)
    R.round(3).to_csv(os.path.join(OUT, "forms.csv"), index=False)
    print(R.round(2).to_string())
    y = v.index.year
    f = lambda a, k: (D[a][k].groupby((D[a].index - pd.Timedelta(hours=1)).year).sum() * 100)      # noqa: E731
    Y = pd.DataFrame({"BTC の率の合計（%）": f("BTC", "f"), "ETH の率の合計（%）": f("ETH", "f"), "Deribit の BTC": f("BTC", "g"), "Deribit の ETH": f("ETH", "g"), "資金に対して（%）": v.groupby(y).sum(), "いちばん悪い月（%）": v.groupby(y).min(), "97.5万円（円）": v.groupby(y).sum() * CAP / 100}).round(2)
    Y.to_csv(os.path.join(OUT, "years.csv"), index_label="年")
    print(Y.to_string())
    print("2026年の月ごと", v["2026"].round(2).tolist())
    A = np.load(A144)[:, 36:119]                                         # 2020年1月から
    u = lambda q: q / q.std(ddof=1)                                      # noqa: E731
    c = np.median([np.corrcoef(q, v)[0, 1] for q in A])
    print("オススメの形との相関", r4(c), "　1位と同じ窓：オススメの形だけ", r4(np.median([stab(q[41:]) for q in A])), "→ 97.5万円の半分ずつ", r4(np.median([stab(q[41:] / 2 + v.to_numpy()[41:] / 2) for q in A])), "　同じぶれで", r4(np.median([stab(u(q)[41:] + u(v.to_numpy())[41:]) for q in A])))


def yahoo(f, tz="Europe/London"):
    j = json.load(open(f))["chart"]["result"][0]
    c = pd.Series(j["indicators"]["quote"][0]["close"], index=pd.to_datetime(j["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()).dropna()
    return c[~c.index.duplicated()]


def more():
    """後から足した確かめ（判定は変えない）：強制決済に使われるマーク価格・円で見た時・米国の短期金利との比べ"""
    mk, yd = sys.argv[5:7]
    D, lo = {a: load(a) for a in COINS}, {}
    for a in COINS:
        K = []
        for f in sorted(os.listdir(mk)):
            if f.startswith(a + "USDT_m_"):
                x = pd.read_csv(os.path.join(mk, f), header=None, usecols=range(5), low_memory=False)
                K.append(x[pd.to_numeric(x[0], errors="coerce").notna()].astype(float))
        K = pd.concat(K)
        K.index = pd.to_datetime(K[0], unit="ms") + pd.Timedelta(hours=1)
        K = K[~K.index.duplicated()].reindex(D[a].index)
        X = D[a].assign(h=np.maximum(K[2].fillna(0), K[4].fillna(D[a].p)))
        E, low, _ = hold(X)
        lo[a] = low
        w = (D[a].h / X.h - 1).sort_values(ascending=False).head(3)
        print(a, "マーク価格の抜け", int(K[2].isna().sum()), "時間　証拠金の余裕がいちばん小さい時", r4(100 * low, 1), "%　先物の高値がマーク価格の高値より高かった所", {str(i): f"{100 * v:.0f}%" for i, v in w.items()})
        # 朝9時だけ見て直す時、倍率を変えると
    v = both(D)
    fx = yahoo(os.path.join(yd, "USDJPYX.json"))
    m = fx.groupby(fx.index.to_period("M")).last()
    g = (m / m.shift(1))["2020-01":"2026-11"]
    y = 100 * ((1 + v / 100) * g.to_numpy() - 1)
    ir = yahoo(os.path.join(yd, "IRX.json"), "America/New_York")
    ir = ir.groupby(ir.index.to_period("M")).mean()["2020-01":"2026-11"]
    R = pd.DataFrame([dict(見方=n, **dict(zip(("一位の窓", "二〇二〇年から", "二一から二三年", "二四から二六年"), five(x))), 一位の窓の一年=12 * x[W1].mean(), 直近12か月=x[-12:].sum(), いちばん悪い月=x.min(), 落ち込み=(x.cumsum().cummax() - x.cumsum()).max())
                      for n, x in (("ドルで見た時（本命）", v), ("円で見た時（資金はドルのまま）", y), ("円で見た、ドルを持つだけ", 100 * (g - 1)), ("米国の短期金利を引いた残り（ドル）", v - ir.to_numpy() / 12))])
    R.round(3).to_csv(os.path.join(OUT, "yen.csv"), index=False)
    print(R.round(2).to_string())
    print("米国の3か月物の金利の平均：1位と同じ窓", r4(ir[W1].mean()), "%　直近12か月", r4(ir[-12:].mean()), "%")


if __name__ == "__main__":
    dict(get=get, check=check, run=run, more=more)[CMD]()
