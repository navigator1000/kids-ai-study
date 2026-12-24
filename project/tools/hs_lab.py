#!/usr/bin/env python3
"""売りの備えを、選び方を正して作り直す（第73部、2026-12-24）。計画書 research/short_side.md。

使い方：python3 -I -W ignore project/tools/hs_lab.py <2015年からの15分足> <cache_bw> <12銘柄の1時間足> <コインベースの1時間足> <Yahoo の日足> check|run
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
YD, CMD = sys.argv[5:7]
sys.argv = sys.argv[:5] + ["x"]
import hd_lab as HD                                                      # noqa: E402

TP, BL, KC = HD.TP, HD.BL, HD.KC
OUT = os.path.join(HERE, "..", "research", "short_side")
NM, MI, r4, stab, dd = TP.NM, TP.MI, TP.r4, TP.stab, HD.dd
M19, M21, M22, M24 = MI(2019), MI(2021), MI(2022), MI(2024)
NS = (5, 10, 20, 33, 50, 75, 100, 150, 200)
BARS = {n: 200 if n == 33 else 6 * n for n in NS}                        # 33日は、第66部と同じ200本


def below(K, h, n):
    """見る時刻ごとの持ち方：確定した最後の4時間足の終値が、直前 BARS 本の平均より下なら −1"""
    o, H, L, c, e = K.bars(4, h % 4)
    ma = pd.Series(c).rolling(BARS[n]).mean().to_numpy()
    s = np.where(c < ma, -1, 0)
    t = np.arange(K.t[0] + (h - K.t[0]) % 12, K.t[-1] + 1, 12)
    b = np.searchsorted(e, t, side="right") - 1
    return np.where(b >= 0, s[np.maximum(b, 0)], 0).astype(np.int8)


def short(K, h, n, shift=0):
    _, p, A, m = K.look(h)
    return TP.money(below(K, h, n), p, A, m, K.cost, K.sw, 30, shift, NM)[0]


def start(a):
    """200日の平均が出る月の、次の月"""
    K = KC.Coin(a)
    d = K.ix[0] + pd.Timedelta(days=200)
    return max(M19, MI(d.year, d.month) + 1)


def pick_short(R, r):
    """BL.picks の売り版：144通りの売りの設定だけから選ぶ"""
    Z = R.copy()
    Z[[j for j, st in enumerate(BL.ST) if st[2] > 0]] = 0
    return BL.picks(Z, r)


def old_bear(n):
    """見ていない2014年10月〜2015年8月の BTC。朝9時（世界標準時の0時）に、前の日までの終値だけを見る"""
    r = json.load(open(os.path.join(YD, "BTCD.json")))["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    d = pd.DataFrame(dict(o=q["open"], h=q["high"], l=q["low"], c=q["close"]), index=pd.to_datetime(r["timestamp"], unit="s").normalize()).dropna()
    d = d[~d.index.duplicated()]
    p = d.c.shift(1)
    tr = np.fmax(d.h, p) - np.fmin(d.l, p)
    A = tr.rolling(14).mean().shift(1)
    s = -(p < d.c.shift(1).rolling(n).mean()).astype(int)
    z = (d.index >= "2014-10-01") & (d.index < "2015-09-01")
    x, pos, size, n_in = [], 0, 0.0, 0
    for i in np.where(z)[0]:
        g = 0.0
        w = int(s.iloc[i]) if np.isfinite(A.iloc[i]) and i >= n else 0
        if w != pos:
            if pos:
                g -= .000535 / 2 * d.o.iloc[i] * size
            if w:
                size = 1 / A.iloc[i]
                g -= .000535 / 2 * d.o.iloc[i] * size
                n_in += 1
            pos = w
        if pos:
            g -= (d.o.iloc[i + 1] - d.o.iloc[i]) * size
        x.append(g)
    return pd.Series(x, d.index[z]), n_in, d.o


def check():
    C = {a: TP.Coin(a) for a in ("BTC", "ETH")}
    for a in C:
        d = np.abs(short(C[a], 0, 33) - HD.short(C[a], 0, HD.FORMS[2])).max()
        print(a, "33日＝第72部の200本平均の下だけ、違いの最大", d)
        assert d < 1e-12
    # 素直な数え直し（10銘柄の1つと BTC）
    bad = 0
    for a, h, n in (("BTC", 5, 20), ("DOGE", 0, 100), ("ETH", 9, 5)):
        K = C[a] if a in C else HD.coin(a)
        got, pos, z = np.zeros(NM), 0, 0.0
        ends = [j for j in range(3, len(K.t)) if (K.t[j] + 1) % 4 == h % 4]
        cl = [K.c[j] for j in ends]
        at = {int(K.t[j]) + 1: k for k, j in enumerate(ends)}
        S, p, A, m = K.look(h)
        t = np.arange(K.t[0] + (h - K.t[0]) % 12, K.t[-1] + 1, 12)
        for i in range(30, len(t) - 1):
            if m[i] < 0 or not A[i] > 0:
                pos = 0
                continue
            k = at[int(t[i])]
            w = 1 if k + 1 >= BARS[n] and cl[k] < sum(cl[k + 1 - BARS[n]:k + 1]) / BARS[n] - 1e-12 * cl[k] else 0
            if w != pos:
                got[m[i]] -= K.cost / 2 * p[i] * (1 / A[i] if w else z)
                z = 1 / A[i] if w else z
                pos = w
            if pos:
                got[m[i]] -= (p[i + 1] - p[i]) * z
        d = np.abs(got - short(K, h, n)[0]).max()
        print(a, h, "時", n, "日の数え直し、違いの最大", d)
        bad += d > 1e-9
    assert bad == 0
    R = BL.pair(0)[0][1]
    pk = pick_short(R, 0)
    print("売りの設定の選び方（9時）", [(b, st) for b, _, st in pk])
    assert all(st is None or st[2] < 0 for _, _, st in pk)
    print("200日の平均が出る月", {a: start(a) - MI(2017) for a in KC.NEW})
    x, k, o = old_bear(33)
    print("2014〜15年の BTC：", str(x.index[0].date()), "〜", str(x.index[-1].date()), "　値段", r4(o[x.index[0]], 0), "→", r4(o[x.index[-1]], 0), "　日数", len(x))


def run():
    os.makedirs(OUT, exist_ok=True)
    C = {a: TP.Coin(a) for a in ("BTC", "ETH")}
    # 段1：10銘柄だけで N を選ぶ
    st = {a: start(a) for a in KC.NEW}
    K = {a: HD.coin(a) for a in KC.NEW}
    act = np.array([sum(st[a] <= m for a in KC.NEW) for m in range(NM)], float)
    T = []
    for n in NS:
        v = sum(short(K[a], 0, n) * (np.arange(NM) >= st[a]) for a in KC.NEW)[:, M19:] / act[M19:]
        T.append(dict(日数=n, 安定度=stab(v[0]), 前半_2019から22=stab(v[0][:48]), 後半_2023から26=stab(v[0][48:]), 費用2倍=stab(v[1]), 一年=12 * v[0].mean()))
    T = pd.DataFrame(T)
    s = T.安定度.to_numpy()
    T["ならした値"] = [np.mean(s[max(0, i - 1):i + 2]) for i in range(len(s))]
    T.round(3).to_csv(os.path.join(OUT, "ten.csv"), index=False)
    print("段1：見ていない10銘柄の売り（費用の後）\n", T.round(2).to_string(index=False))
    best = int(T.日数[T.ならした値.idxmax()])
    print("選んだ N ＝", best, "日")
    btc = pd.read_csv(os.path.join(TP.D15, "BTC.csv"), index_col=0, parse_dates=True).close.resample("ME").last().pct_change()
    chg = np.array([btc.get(pd.Timestamp(TP.Y0 + k // 12, k % 12 + 1, 1) + pd.offsets.MonthEnd(0), np.nan) for k in range(NM)])
    W, one = [], None
    for h in range(12):
        X = {n: sum(short(C[a], h, n) for a in C) / 2 for n in NS}
        P = BL.pair(h)
        for r in range(12):
            pk = {s: BL.picks(R, r) for s, (_, R) in P.items()}
            ps = {s: pick_short(R, r) for s, (_, R) in P.items()}
            f = lambda q: np.r_[np.zeros(24), BL.months(pd.concat([BL.legs(DD, q[s]) for s, (DD, _) in P.items()])) * 2]      # noqa: E731
            b = f(pk)
            m0 = max(M19, max(p[0][0] for p in pk.values()) + 24)
            dn, up = chg <= -.1, chg >= .1
            dn[:m0] = up[:m0] = False
            q = dict(始まり=h, 選び直し=r + 1)

            def put(nm, y, y2=None):
                q.update({nm: stab(y[m0:]), nm + "_2022": stab(y[M22:]), nm + "_21": stab(y[M21:M24]), nm + "_24": stab(y[M24:]), nm + "_年": 12 * y[m0:].mean(), nm + "_落": dd(y[m0:]), nm + "_下": y[dn].mean(), nm + "_上": y[up].mean(), nm + "_倍": stab(y2[m0:]) if y2 is not None else np.nan})
            put("元", b)
            for n in NS:
                z = b[M19:M22].std() / X[n][0][M19:M22].std() / 2
                put(f"{n}日", b + z * X[n][0], b + z * X[n][1])
                q.update({f"{n}日_量": z, f"{n}日_単独": stab(X[n][0][M19:])})
                if h == r == 0 and n == best:
                    one = [b, z * X[n][0]]
            v = f(ps) if any(st is not None for p in ps.values() for _, _, st in p) else np.zeros(NM)
            put("形2", b + v)
            q.update({"形2_単独": stab(v[m0:]) if v[m0:].std() > 0 else 0.0, "形2_置いた年": np.mean([st is not None for p in ps.values() for b0, _, st in p if b0 >= 24])})
            if h == r == 0:
                one.append(v)
            W.append(q)
    W = pd.DataFrame(W)
    W.round(4).to_csv(os.path.join(OUT, "ways144.csv"), index=False)
    md = W.median(numeric_only=True)
    M = []
    for nm in ["元"] + [f"{n}日" for n in NS] + ["形2"]:
        M.append(dict(形={"元": "オススメの形だけ", "形2": "＋オススメの形の売りの側"}.get(nm, f"＋{nm}平均の下だけ売り" + ("（選んだ）" if nm == f"{best}日" else "")), 二〇一九年から=r4(md[nm]), 二〇二二年から=r4(md[nm + "_2022"]), 二一から二三=r4(md[nm + "_21"]), 二四から二六=r4(md[nm + "_24"]), 一年=r4(md[nm + "_年"], 1), 落ち込み=r4(md[nm + "_落"], 1), 下げ月=r4(md[nm + "_下"]), 上げ月=r4(md[nm + "_上"]), 費用2倍="" if nm in ("元", "形2") else r4(md[nm + "_倍"]), 上がった通り="" if nm == "元" else int((W[nm] > W.元).sum()), 単独="" if nm == "元" else r4(md[nm + "_単独"])))
    M = pd.DataFrame(M)
    M.to_csv(os.path.join(OUT, "main.csv"), index=False)
    print("段2：BTC と ETH の144通りの真ん中\n", M.to_string(index=False))
    print("形2：売りの注文を置いた年の割合の真ん中", r4(md["形2_置いた年"]))
    O = []
    for n in NS:
        x, k, o = old_bear(n)
        O.append(dict(日数=n, 合計R=r4(x.sum(), 1), 入った回=k, 日ごとのt=r4(x.mean() / x.std(ddof=1) * len(x) ** .5)))
    O = pd.DataFrame(O)
    O.to_csv(os.path.join(OUT, "bear2014.csv"), index=False)
    print("段3：2014年10月〜2015年8月の BTC（1R＝1% なら、そのまま%）\n", O.to_string(index=False))

    def line(nm):
        g = lambda k: md[nm + k] - md["元" + k]                          # noqa: E731
        return [g("") >= .1 and g("_2022") >= .1 and g("_21") >= 0 and g("_24") >= 0, g("_下") > 0 and md[nm + "_上"] >= .75 * md["元_上"], g("_落") < 0 and g("_年") >= 0]
    l1 = line(f"{best}日") + [bool(O[O.日数 == best].合計R.iloc[0] > 0)]
    print("形1の線", "".join("○" if q else "×" for q in l1), "　形2の線", "".join("○" if q else "×" for q in line("形2")))
    Y = pd.DataFrame({str(y): [r4(v[MI(y):MI(y + 1)].sum(), 1) for v in (one[0], one[1], one[0] + one[1], one[2])] for y in range(2018, 2027)}, index=["オススメの形", f"売りの備え（{best}日）", "合わせて", "形2の売りの側"])
    print("年ごと（9時と21時・1月、1R＝1%）\n", Y.to_string())
    Y.to_csv(os.path.join(OUT, "years.csv"))
    v = sum(short(C[a], 0, best)[0] * (np.arange(NM) >= (MI(2016, 8) if a == "ETH" else MI(2015, 9))) for a in C) / 2
    print("2015年9月〜2017年7月（上げ相場）に払う掛け金", r4(v[MI(2015, 9):MI(2017, 8)].sum() * md[f"{best}日_量"], 1), "%（足す量で）　量の真ん中", r4(md[f"{best}日_量"]))


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
