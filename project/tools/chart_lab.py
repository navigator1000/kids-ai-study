"""チャートの手法の総点検（2026-12-11）。

人がチャートを見て考える手法を約60種まとめ、同じ物差しで調べ直す。
  ・ローソク足の形：包み足・ピンバー・十字線・明けの明星・はらみ足・毛抜き底・赤三兵・大陽線・抱き線・
    インサイドバー・上げ三法・3本の反転
  ・値動きの形：前の足の高値抜け・NR4/NR7・ドンチャン・タートルスープ・ダブルボトム・逆三尊・三角持ち合い・
    高値と安値の切り上げ・ブレイク後の戻り・フィボナッチの押し・ガートレー・RSIのダイバージェンス
  ・指標：グランビルの法則・乖離（エンベロープ）・移動平均のクロス・MACD・RSI・ボリンジャー・ストキャス・
    一目（三役好転）・パラボリック・スーパートレンド・平均足・DMI・CCI・パーフェクトオーダー・ケルトナー・出来高の急増
  ・新しい切り口：CUSUM（累積の動きが一定を超えた時）、売買代金で区切った足
売りは値段を上下反転して同じ式で作る（売り買い対称）。入りは「次の始値」「逆指値」「指値」の3通り。
前回（candle2_lab.py）で決済の仕方が大事だとわかったので、決済は6通り（陰線2本・3本・10本・2R・
シャンデリア（高値からATR3本分）・手法そのものの決済）を全部試す。

使い方:
  python project/tools/chart_lab.py grid      # 総当たり（入りの合図をずらした4通りも）
  python project/tools/chart_lab.py analyze   # 集計（でたらめとの比較、12個に足して良くなるか）
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
from numba import njit

S = os.environ.get("S", "/tmp/claude-0/-home-user-kids-ai-study/344031ad-106c-5063-88fb-eef4b42f3afa/scratchpad")
CACHE = os.path.join(S, "cache")
OUT = os.path.join(S, "c3out")
SYMS = ["BTC", "ETH", "SOL"]
COST = {"BTC": 0.0005, "ETH": 0.0005, "SOL": 0.0010}      # 往復
SWAP = 0.30                                               # 買いのスワップ（年率・持った時間で日割り）。売りは0
START, END = "2018-01-01", "2026-11-28"
CAP = 300
NM, W_ALL, W_F, W_B, W_PRE = 120, (48, 119), (48, 84), (84, 119), (12, 48)
YEARS = 71 / 12
TFS = ["1h", "4h", "1d", "$4h", "$1h"]                     # $ は売買代金で区切った足（1日に6本・24本くらい）
EXITS = [("opp2", 1, 0.0), ("hold3", 2, 3.0), ("hold10", 2, 10.0), ("tgt2", 3, 2.0), ("chand3", 4, 3.0), ("nat", 5, 0.0)]
STOPS = [("pat", 0), ("atr", 1)]


# ---------------------------------------------------------------- データ
def load5(sym):
    os.makedirs(os.path.join(OUT, "bars"), exist_ok=True)
    p = os.path.join(OUT, "bars", f"{sym}_5m.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    df = pd.read_csv(os.path.join(CACHE, f"{sym}_5m.csv"), usecols=["t", "open", "high", "low", "close", "quote_volume"],
                     parse_dates=["t"], index_col="t")
    df = df[df.index < END].astype(float)
    df.to_pickle(p)
    return df


@njit(cache=True)
def _dollar(o, h, l, c, qv, thr, oo, oh, ol, oc, oq, os_, oe):
    k = 0
    acc = 0.0
    bo = bh = bl = 0.0
    s = 0
    started = False
    for i in range(len(o)):
        if not started:
            bo, bh, bl, s, started = o[i], h[i], l[i], i, True
        else:
            bh = max(bh, h[i])
            bl = min(bl, l[i])
        acc += qv[i]
        if acc >= thr[i]:
            oo[k], oh[k], ol[k], oc[k], oq[k], os_[k], oe[k] = bo, bh, bl, c[i], acc, s, i
            k += 1
            acc = 0.0
            started = False
    return k


def bars(sym, tf, offset=None):
    """(OHLC＋売買代金の DataFrame, 足の始まり, 足の終わり)。"""
    p = os.path.join(OUT, "bars", f"{sym}_{tf.replace('$', 'D')}_{offset or 0}.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    df = load5(sym)
    if tf.startswith("$"):
        per_day = {"$4h": 6, "$1h": 24}[tf]
        dv = df.quote_volume.resample("1D").sum()
        thr_d = dv.rolling(30, min_periods=10).mean().shift(1) / per_day     # 前の30日の平均（その日は使わない）
        thr = thr_d.reindex(df.index, method="ffill").bfill().values
        n = len(df)
        arr = [np.empty(n) for _ in range(5)] + [np.empty(n, np.int64), np.empty(n, np.int64)]
        k = _dollar(*(df[c].values for c in ("open", "high", "low", "close", "quote_volume")), thr, *arr)
        g = pd.DataFrame({"open": arr[0][:k], "high": arr[1][:k], "low": arr[2][:k], "close": arr[3][:k],
                          "quote_volume": arr[4][:k]}, index=df.index[arr[5][:k]])
        t1 = df.index[arr[6][:k]] + pd.Timedelta("5min")
    else:
        rule = {"1h": "1h", "4h": "4h", "1d": "24h"}[tf]
        r = df.resample(rule, offset=offset) if offset else df.resample(rule)
        g = r.agg({"open": "first", "high": "max", "low": "min", "close": "last", "quote_volume": "sum"}).dropna()
        t1 = g.index + pd.Timedelta(rule)
    res = (g, g.index, pd.DatetimeIndex(t1))
    pd.to_pickle(res, p)
    return res


def _days(idx):
    return (idx.values.astype("datetime64[s]").astype(np.int64) / 86400.0).astype(np.float64)


def prep(sym, tf, offset=None):
    g, t0, t1 = bars(sym, tf, offset)
    o, h, l, c, qv = (np.ascontiguousarray(g[k].values) for k in ("open", "high", "low", "close", "quote_volume"))
    a = atr(h, l, c)
    ema200 = pd.Series(c).ewm(span=200, adjust=False).mean().values
    te = pd.DatetimeIndex(t1) - pd.Timedelta("1min")
    mid = ((te.year - 2017) * 12 + te.month - 1).values.astype(np.int64)
    i0 = max(int(np.searchsorted(t0.values, np.datetime64(START))), 300)
    ok = a > 1e-5 * c
    return dict(o=o, h=h, l=l, c=c, qv=qv, a=a, t0=_days(t0), t1=_days(pd.DatetimeIndex(t1)), mid=mid, i0=i0,
                up=(c > ema200) & ok, dn=(c < ema200) & ok, ok=ok, has_pre=t0[0] < pd.Timestamp("2018-03-01"), t0i=t0)


# ---------------------------------------------------------------- 指標の部品
def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values


def sh(x, k=1):
    """k本前の値（はじめは NaN か False）。"""
    if x.dtype.kind in "iu":
        x = x.astype(float)
    y = np.empty_like(x)
    if x.dtype == bool:
        y[:k] = False
    else:
        y[:k] = np.nan
    y[k:] = x[:-k]
    return y


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().values


def sma(x, n):
    return pd.Series(x).rolling(n).mean().values


def rmax(x, n):
    return pd.Series(x).rolling(n).max().values


def rmin(x, n):
    return pd.Series(x).rolling(n).min().values


def rsi(c, n):
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.maximum(d, 0)).ewm(alpha=1 / n, adjust=False).mean().values
    dn = pd.Series(np.maximum(-d, 0)).ewm(alpha=1 / n, adjust=False).mean().values
    return 100 - 100 / (1 + up / np.where(dn > 0, dn, 1e-12))


@njit(cache=True)
def _sar(h, l, step, mx):
    n = len(h)
    tr = np.zeros(n, np.int64)
    up = True
    af = step
    ep = h[0]
    sar = l[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                up, sar, ep, af = False, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                up, sar, ep, af = True, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, mx)
        tr[i] = 1 if up else -1
    return tr


@njit(cache=True)
def _supertrend(h, l, c, a, m):
    n = len(c)
    tr = np.zeros(n, np.int64)
    ub = lb = 0.0
    d = 1
    for i in range(n):
        mid = (h[i] + l[i]) / 2
        bu, bl = mid + m * a[i], mid - m * a[i]
        if i == 0:
            ub, lb = bu, bl
        else:
            ub = bu if (bu < ub or c[i - 1] > ub) else ub
            lb = bl if (bl > lb or c[i - 1] < lb) else lb
            if d == 1 and c[i] < lb:
                d = -1
            elif d == -1 and c[i] > ub:
                d = 1
        tr[i] = d
    return tr


@njit(cache=True)
def _cusum(r, thr):
    n = len(r)
    ev = np.zeros(n, np.int64)
    sp = sn = 0.0
    for i in range(1, n):
        if thr[i] != thr[i]:
            continue
        sp = max(0.0, sp + r[i])
        sn = min(0.0, sn + r[i])
        if sp > thr[i]:
            ev[i] = 1
            sp = sn = 0.0
        elif sn < -thr[i]:
            ev[i] = -1
            sp = sn = 0.0
    return ev


@njit(cache=True)
def _mad(x, n):
    out = np.full(len(x), np.nan)
    for i in range(n - 1, len(x)):
        m = 0.0
        for j in range(i - n + 1, i + 1):
            m += x[j]
        m /= n
        s = 0.0
        for j in range(i - n + 1, i + 1):
            s += abs(x[j] - m)
        out[i] = s / n
    return out


def zigzag(h, l, c, a, r14, w=3):
    """フラクタル（左右 w 本）で山と谷を決め、交互に並べる。山・谷が決まった足で形を判定する。"""
    n = len(h)
    lmax = rmax(h, w)
    lmin = rmin(l, w)
    out = {k: [np.zeros(n, bool), np.full(n, np.nan), np.full(n, np.nan)] for k in
           ("DBOT", "IHS", "TRI", "HHHL", "FIB382", "FIB500", "FIB618", "GART", "RDIV")}
    last_hi = np.full(n, np.nan)
    piv = []                    # (+1 山 / -1 谷, 値, 位置)
    for i in range(2 * w + 1, n):
        k = i - w
        new = False
        if h[k] > lmax[k - 1] and h[k] >= h[k + 1:i + 1].max():
            if piv and piv[-1][0] == 1:
                if h[k] > piv[-1][1]:
                    piv[-1] = (1, h[k], k)
                    new = True
            else:
                piv.append((1, h[k], k))
                new = True
        if l[k] < lmin[k - 1] and l[k] <= l[k + 1:i + 1].min():
            if piv and piv[-1][0] == -1:
                if l[k] < piv[-1][1]:
                    piv[-1] = (-1, l[k], k)
                    new = True
            else:
                piv.append((-1, l[k], k))
                new = True
        his = [p for p in piv[-4:] if p[0] == 1]
        if his:
            last_hi[i] = his[-1][1]
        if not new or len(piv) < 2:
            continue
        P = piv[-5:]
        ai = a[i]
        t = [p[0] for p in P]
        v = [p[1] for p in P]
        x = [p[2] for p in P]
        if t[-1] == -1:                                          # 谷が決まった
            if len(P) >= 3 and t[-3:] == [-1, 1, -1] and abs(v[-3] - v[-1]) <= 0.5 * ai and x[-1] - x[-3] >= 5:
                out["DBOT"][0][i], out["DBOT"][1][i], out["DBOT"][2][i] = True, v[-2], min(v[-3], v[-1])
            if len(P) == 5 and t == [-1, 1, -1, 1, -1] and v[2] < v[0] and v[2] < v[4] and abs(v[0] - v[4]) <= ai:
                out["IHS"][0][i], out["IHS"][1][i], out["IHS"][2][i] = True, max(v[1], v[3]), v[4]
            if len(P) >= 4 and t[-4:] == [1, -1, 1, -1]:
                if v[-2] < v[-4] and v[-1] > v[-3]:
                    out["TRI"][0][i], out["TRI"][1][i], out["TRI"][2][i] = True, v[-2], v[-1]
                if v[-2] > v[-4] and v[-1] > v[-3]:
                    out["HHHL"][0][i], out["HHHL"][1][i], out["HHHL"][2][i] = True, v[-2], v[-1]
            if len(P) >= 3 and t[-3:] == [-1, 1, -1] and v[-1] < v[-3] and r14[x[-1]] > r14[x[-3]] + 3:
                out["RDIV"][0][i], out["RDIV"][2][i] = True, v[-1]
        else:                                                    # 山が決まった
            if t[-2] == -1 and v[-1] - v[-2] >= 3 * ai:
                for nm, rr in (("FIB382", 0.382), ("FIB500", 0.5), ("FIB618", 0.618)):
                    out[nm][0][i], out[nm][1][i], out[nm][2][i] = True, v[-1] - rr * (v[-1] - v[-2]), v[-2]
            if len(P) >= 4 and t[-4:] == [-1, 1, -1, 1]:
                X, A, B, C = v[-4], v[-3], v[-2], v[-1]
                if A > X and 0.55 <= (A - B) / (A - X) <= 0.70 and A > B and 0.38 <= (C - B) / (A - B) <= 0.89 and C < A:
                    out["GART"][0][i], out["GART"][1][i], out["GART"][2][i] = True, A - 0.786 * (A - X), X
    return out, last_hi


# ---------------------------------------------------------------- 手法の一覧（買いの向き。売りは上下反転で作る）
def library(o, h, l, c, qv, a):
    n = len(c)
    F = {}
    T = np.ones(n, bool)
    rng = h - l
    body = c - o
    ab = np.abs(body)
    bull, bear = c > o, c < o
    o1, h1, l1, c1 = sh(o), sh(h), sh(l), sh(c)
    ab1, ab2 = sh(ab), sh(ab, 2)

    def add(name, sig, slv=None, lv=None, etype=0, valid=1, xs=None, always=False):
        F[name] = dict(sig=np.nan_to_num(sig, nan=0).astype(bool), slv=l.copy() if slv is None else slv,
                       lv=np.full(n, np.nan) if lv is None else lv, etype=etype, valid=valid, xs=xs, always=always)

    # ローソク足の形
    eng = sh(bear) & bull & (o <= c1) & (c >= o1)
    add("包み足", eng, np.fmin(l, l1))
    add("大きな包み足", eng & (ab >= a), np.fmin(l, l1))
    lw = np.minimum(o, c) - l
    pin = (lw >= 2 * ab) & (lw >= 0.6 * rng) & ((c - l) >= 0.6 * rng) & (rng >= 0.8 * a)
    add("ピンバー", pin, l)
    add("ピンバーの高値抜け", pin, l, lv=h, etype=1, valid=1)
    add("下げの後の十字線", (ab <= 0.1 * rng) & (rng > 0) & (c1 < sh(c, 4)), l)
    ms = sh(bear, 2) & (ab2 >= 0.6 * a) & (ab1 <= 0.3 * a) & bull & (c >= (sh(o, 2) + sh(c, 2)) / 2)
    add("明けの明星", ms, np.fmin(np.fmin(l, l1), sh(l, 2)))
    add("はらみ足", sh(bear) & (ab1 >= 0.8 * a) & bull & (np.maximum(o, c) <= o1) & (np.minimum(o, c) >= c1), l1)
    add("毛抜き底", sh(bear) & bull & (np.abs(l - l1) <= 0.1 * a), np.fmin(l, l1))
    cl = (c - l) >= 0.7 * rng
    add("赤三兵", bull & sh(bull) & sh(bull, 2) & cl & sh(cl) & sh(cl, 2) & (c > c1) & (c1 > sh(c, 2)), sh(l, 2))
    add("大陽線（ATR1.5倍）", bull & (ab >= 1.5 * a) & ((h - c) <= 0.1 * rng), l)
    add("陽線（実体がATRの半分以上）", bull & (ab >= 0.5 * a), l)
    add("抱き線（前の高値の上で引け）", (h > h1) & (l < l1) & (c > h1), l)
    ins = (h < h1) & (l > l1)
    add("インサイドバー（親の高値抜け）", ins, l1, lv=h1, etype=1, valid=3)
    add("インサイドバー（自分の高値抜け）", ins, l, lv=h, etype=1, valid=2)
    small = T.copy()
    for k in (1, 2, 3):
        small &= (sh(ab, k) <= 0.6 * a) & (sh(h, k) <= sh(h, 4)) & (sh(l, k) >= sh(l, 4))
    add("上げ三法", sh(bull, 4) & (sh(ab, 4) >= a) & small & bull & (c > sh(h, 4)),
        np.fmin(np.fmin(sh(l, 1), sh(l, 2)), sh(l, 3)))
    add("3本の反転（安値の切り下げ止まり）", (l1 < sh(l, 2)) & (l1 < l) & (c > h1), l1)

    # 値動きの形
    add("前の足の高値抜け（毎回）", T, l, lv=h, etype=1, valid=1, always=True)
    add("NR4の高値抜け", rng <= rmin(rng, 4), l, lv=h, etype=1, valid=1)
    add("NR7の高値抜け", rng <= rmin(rng, 7), l, lv=h, etype=1, valid=1)
    for N, M in ((20, 10), (55, 20)):
        lo = rmin(l, M)
        add(f"ドンチャン{N}", T, lo, lv=rmax(h, N), etype=1, valid=1, xs=c < sh(lo), always=True)
    pl20 = sh(rmin(l, 20))
    add("タートルスープ（20本安値の割り込みから戻す）", (l < pl20) & (c > pl20), l)
    r14 = rsi(c, 14)
    zz, last_hi = zigzag(h, l, c, a, r14)
    names = {"DBOT": "ダブルボトム（ネックライン抜け）", "IHS": "逆三尊（ネックライン抜け）", "TRI": "三角持ち合いの上抜け",
             "HHHL": "高値と安値の切り上げ（直近の高値抜け）", "FIB382": "フィボナッチ38.2%の押し", "FIB500": "フィボナッチ50%の押し",
             "FIB618": "フィボナッチ61.8%の押し", "GART": "ガートレー（78.6%の押し）", "RDIV": "RSIのダイバージェンス"}
    for k, (sg, lv, slv) in zz.items():
        if k in ("FIB382", "FIB500", "FIB618", "GART"):
            add(names[k], sg, slv, lv=lv, etype=2, valid=20)
        elif k == "RDIV":
            add(names[k], sg, slv)
        else:
            add(names[k], sg, slv, lv=lv, etype=1, valid=10)
    brk = (c > last_hi) & (c1 <= last_hi)
    add("ブレイク後の戻り（抜けた高値まで指値）", brk, last_hi - a, lv=last_hi + 0.1 * a, etype=2, valid=10)

    # 指標
    for N in (20, 50):
        m = sma(c, N)
        sl = m - sh(m)
        rising5 = (sl > 0) & (sh(sl, 5) > 0)
        cross = (c > m) & (c1 <= sh(m))
        add(f"グランビル1（{N}本平均が上向きに変わり上抜け）", cross & (sl > 0) & (sh(sl, 5) <= 0), xs=c < m)
        add(f"グランビル2（上向きの{N}本平均を割って戻す）", cross & rising5, xs=c < m)
        add(f"グランビル3（上向きの{N}本平均で反発）", rising5 & (l <= m + 0.2 * a) & (c > m) & bull & (c1 > sh(m)), xs=c < m)
        g4 = (c < m - 3 * a) & (sl < 0)
        add(f"グランビル4（下向きの{N}本平均から大きく離れる）", g4 & ~sh(g4), xs=c >= m)
    m25 = sma(c, 25)
    for k in (2, 3):
        e = c < m25 - k * a
        add(f"25本平均から下にATR{k}本分（乖離）", e & ~sh(e), xs=c >= m25)
    for f_, s_ in ((9, 21), (20, 50), (50, 200)):
        ef, es = ema(c, f_), ema(c, s_)
        add(f"移動平均のクロス{f_}・{s_}", (ef > es) & (sh(ef) <= sh(es)), xs=ef < es)
    mac = ema(c, 12) - ema(c, 26)
    sg9 = ema(mac, 9)
    add("MACDのクロス（0より下）", (mac > sg9) & (sh(mac) <= sh(sg9)) & (mac < 0), xs=mac < sg9)
    add("RSI14が30を上抜け", (r14 > 30) & (sh(r14) <= 30), xs=r14 > 60)
    r2 = rsi(c, 2)
    add("RSI2が10未満", (r2 < 10) & (sh(r2) >= 10), xs=c > sma(c, 5))
    m20, sd20 = sma(c, 20), pd.Series(c).rolling(20).std().values
    ub, lb = m20 + 2 * sd20, m20 - 2 * sd20
    add("ボリンジャー：-2σの外から戻る", (c1 < sh(lb)) & (c > lb), xs=c >= m20)
    add("ボリンジャー：+2σを上抜け", (c > ub) & (c1 <= sh(ub)), xs=c < m20)
    bw = 4 * sd20 / m20
    q10 = pd.Series(bw).rolling(250).quantile(0.1).values
    sq = pd.Series((bw <= q10).astype(float)).rolling(5).max().values > 0
    add("ボリンジャー：縮んだ後の+2σ抜け", sq & (c > ub) & (c1 <= sh(ub)), xs=c < m20)
    ll14, hh14 = rmin(l, 14), rmax(h, 14)
    kf = 100 * (c - ll14) / np.where(hh14 > ll14, hh14 - ll14, np.nan)
    ks = sma(kf, 3)
    kd = sma(ks, 3)
    add("ストキャス（20未満でクロス）", (ks > kd) & (sh(ks) <= sh(kd)) & (ks < 20), xs=ks > 80)
    tenkan = (rmax(h, 9) + rmin(l, 9)) / 2
    kijun = (rmax(h, 26) + rmin(l, 26)) / 2
    spa, spb = sh((tenkan + kijun) / 2, 26), sh((rmax(h, 52) + rmin(l, 52)) / 2, 26)
    all3 = (tenkan > kijun) & (c > np.fmax(spa, spb)) & (c > sh(c, 26))
    add("一目：三役好転", all3 & ~sh(all3), xs=c < kijun)
    sar = _sar(h, l, 0.02, 0.2)
    add("パラボリックの反転", (sar == 1) & (sh(sar) == -1), xs=sar == -1)
    st = _supertrend(h, l, c, a, 3.0)
    add("スーパートレンドの反転", (st == 1) & (sh(st) == -1), xs=st == -1)
    hc = (o + h + l + c) / 4
    ho = np.empty(n)
    ho[0] = (o[0] + c[0]) / 2
    for i in range(1, n):
        ho[i] = (ho[i - 1] + hc[i - 1]) / 2
    hb = hc > ho
    add("平均足が2本続けて陽線", hb & sh(hb) & ~sh(hb, 2), xs=~hb)
    upm, dnm = h - h1, l1 - l
    pdm = np.where((upm > dnm) & (upm > 0), upm, 0.0)
    mdm = np.where((dnm > upm) & (dnm > 0), dnm, 0.0)
    pdi = 100 * pd.Series(pdm).ewm(alpha=1 / 14, adjust=False).mean().values / a
    mdi = 100 * pd.Series(mdm).ewm(alpha=1 / 14, adjust=False).mean().values / a
    dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    adx = pd.Series(dx).ewm(alpha=1 / 14, adjust=False).mean().values
    add("DMIのクロス（ADX20以上）", (pdi > mdi) & (sh(pdi) <= sh(mdi)) & (adx > 20), xs=pdi < mdi)
    tp = (h + l + c) / 3
    cci = (tp - sma(tp, 20)) / (0.015 * _mad(tp, 20))
    add("CCIが100を上抜け", (cci > 100) & (sh(cci) <= 100), xs=cci < 0)
    e5, e20, e60 = ema(c, 5), ema(c, 20), ema(c, 60)
    po = (e5 > e20) & (e20 > e60) & (e20 > sh(e20)) & (e60 > sh(e60))
    add("パーフェクトオーダー（5>20>60）", po & ~sh(po), xs=e5 < e20)
    kb = e20 + 2 * a
    add("ケルトナー上抜け", (c > kb) & (c1 <= sh(kb)), xs=c < e20)
    med = sh(pd.Series(qv).rolling(20).median().values)
    add("出来高の急増（3倍）と大きな陽線", (qv >= 3 * med) & bull & (ab >= a))

    # 新しい切り口：CUSUM
    lr = np.diff(np.log(np.abs(c)), prepend=np.log(np.abs(c[0])))
    lr = np.where(c > 0, lr, -lr) if c[0] < 0 else lr
    sd = sh(pd.Series(lr).rolling(100).std().values)
    for k in (2, 4):
        ev = _cusum(lr, k * sd)
        add(f"CUSUM{k}σの上向きで買い", ev == 1)
        add(f"CUSUM{k}σの下向きで買い（逆張り）", ev == -1)
    return F


def both_sides(d):
    """買い：そのまま。売り：値段を上下反転した系列で同じ式を作り、値段を戻す。"""
    o, h, l, c, qv, a = d["o"], d["h"], d["l"], d["c"], d["qv"], d["a"]
    L = library(o, h, l, c, qv, a)
    Sh = library(-o, -l, -h, -c, qv, a)
    for f in Sh.values():
        f["slv"], f["lv"] = -f["slv"], -f["lv"]
    return {1: L, -1: Sh}


# ---------------------------------------------------------------- 売買のまね（1度に1つ）
@njit(cache=True)
def sim(o, h, l, c, a, t0, t1, sig, lv, slv, xs, side, etype, valid, stype, xtype, xpar, cap, cost, swapd, i0,
        X, RA, HB, sw0, sw1):
    n = len(o)
    k = 0
    i = i0
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        e = -1
        ent = 0.0
        if etype == 0:
            e = i + 1
            ent = o[e]
        else:
            L = lv[i]
            if L == L:
                for j in range(i + 1, min(i + 1 + valid, n)):
                    if etype == 1:
                        if side > 0 and h[j] >= L:
                            e, ent = j, max(o[j], L)
                            break
                        if side < 0 and l[j] <= L:
                            e, ent = j, min(o[j], L)
                            break
                    else:
                        if side > 0 and l[j] <= L:
                            e, ent = j, min(o[j], L)
                            break
                        if side < 0 and h[j] >= L:
                            e, ent = j, max(o[j], L)
                            break
        if e < 0:
            i += 1
            continue
        st = slv[i] if stype == 0 else np.nan
        if st != st or (side > 0 and st >= ent) or (side < 0 and st <= ent):
            st = ent - side * 1.5 * a[i]
        risk = abs(ent - st)
        tg = ent + side * xpar * risk
        ext = ent
        cnt = 0
        x = -1
        px = 0.0
        last = min(e + cap, n)
        for j in range(e, last):
            if xtype == 3 and j > e and ((side > 0 and o[j] >= tg) or (side < 0 and o[j] <= tg)):
                px, x = o[j], j
                break
            if side > 0 and l[j] <= st:
                px, x = (st if j == e else min(o[j], st)), j
                break
            if side < 0 and h[j] >= st:
                px, x = (st if j == e else max(o[j], st)), j
                break
            if xtype == 3 and j > e and ((side > 0 and h[j] >= tg) or (side < 0 and l[j] <= tg)):
                px, x = tg, j
                break
            opp = (c[j] < o[j]) if side > 0 else (c[j] > o[j])
            if xtype == 1:
                cnt = cnt + 1 if opp else 0
                if cnt >= 2:
                    px, x = c[j], j
                    break
            elif xtype == 2:
                if j - e + 1 >= xpar:
                    px, x = c[j], j
                    break
            elif xtype == 4:
                if side > 0:
                    ext = max(ext, h[j])
                    st = max(st, ext - xpar * a[i])
                else:
                    ext = min(ext, l[j])
                    st = min(st, ext + xpar * a[i])
            elif xtype == 5:
                if xs[j]:
                    px, x = c[j], j
                    break
        if x < 0:
            x = last - 1
            px = c[x]
        g = side * (px - ent)
        # 買いのスワップ：ふだんは持った時間で日割り。sw0・sw1（足の始まり・終わりの時点のスワップの累計、vs_lab.py が渡す）があれば、その差
        cst = cost * ent + (((swapd * (t1[x] - t0[e])) if len(sw0) < 2 else (sw1[x] - sw0[e])) * ent if side > 0 else 0.0)
        X[k] = x
        RA[k] = (g - cst) / a[i]
        HB[k] = x - e + 1
        k += 1
        i = x
    return k


_NOSW = np.zeros(1)   # スワップの累計を渡さない時の印（今までどおり持った時間で日割り）


def run(d, f, side, sig, stype, xtype, xpar, cost):
    n = len(d["o"])
    X, HB, RA = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(n)
    xs = f["xs"] if f["xs"] is not None else np.zeros(n, bool)
    k = sim(d["o"], d["h"], d["l"], d["c"], d["a"], d["t0"], d["t1"], sig, f["lv"], f["slv"], xs, side, f["etype"],
            f["valid"], stype, xtype, xpar, CAP, cost, SWAP / 365, d["i0"], X, RA, HB, *d.get("sw", (_NOSW, _NOSW)))
    return X[:k], RA[:k], HB[:k]


def _stab(v):
    s = v.std()
    return v.mean() / s * np.sqrt(12) if s > 0 else 0.0


def summarize(d, X, RA, HB):
    m = d["mid"][X]
    mon = np.bincount(m, weights=RA * 0.5, minlength=NM)[:NM]
    sel = (m >= W_ALL[0]) & (m < W_ALL[1])
    ra = RA[sel]
    n = int(sel.sum())
    gp, gl = ra[ra > 0].sum(), -ra[ra < 0].sum()
    cum = np.cumsum(ra * 0.5)
    yrs = mon[48:120].reshape(6, 12).sum(1)
    return dict(n=n, tpy=n / YEARS, win=(ra > 0).mean() if n else np.nan, avgR=ra.mean() if n else np.nan,
                PF=gp / gl if gl > 0 else np.nan, ann=mon[W_ALL[0]:W_ALL[1]].mean() * 12,
                dd=(np.maximum.accumulate(np.r_[0.0, cum])[1:] - cum).max() if n else 0.0,
                s_all=_stab(mon[W_ALL[0]:W_ALL[1]]), s_f=_stab(mon[W_F[0]:W_F[1]]), s_b=_stab(mon[W_B[0]:W_B[1]]),
                s_pre=_stab(mon[W_PRE[0]:W_PRE[1]]) if d["has_pre"] else np.nan, lose_y=int((yrs < 0).sum()),
                hold=HB[sel].mean() if n else np.nan), mon


def shifted(d, f, s_):
    """ずらした入り用：注文の値段・損切りの値段が合図の足でしか決まっていない形（ダブルボトム・フィボなど）は、
    合図の足の終値からの距離（ATR何本分）にして一緒にずらし、ずらした先の終値から置き直す。"""
    c, a = d["c"], d["a"]
    g = dict(f)
    for k in ("lv", "slv"):
        v = f[k]
        if np.isnan(v).mean() > 0.5:
            rel = np.roll((v - c) / a, s_)
            g[k] = c + rel * a
    return g


# ---------------------------------------------------------------- 総当たり
def grid(K=4):
    os.makedirs(os.path.join(OUT, "grid"), exist_ok=True)
    for tf in TFS:
        for sym in SYMS:
            p = os.path.join(OUT, "grid", f"{sym}_{tf.replace('$', 'D')}.csv")
            if os.path.exists(p):
                continue
            t0 = time.time()
            d = prep(sym, tf)
            lib = both_sides(d)
            n = len(d["o"])
            rng = np.random.default_rng(zlib.crc32(f"{sym}{tf}c3".encode()))
            shifts = [0] + [int(rng.integers(int(0.1 * n), int(0.9 * n))) for _ in range(K)]
            rows, mons = [], []
            for side in (1, -1):
                for fam, f in lib[side].items():
                    for filt in (0, 1):
                        sig0 = f["sig"] & d["ok"]
                        if filt:
                            sig0 = sig0 & (d["up"] if side > 0 else d["dn"])
                        for z, s_ in enumerate(shifts):
                            if z and f["always"]:
                                continue
                            sig = np.ascontiguousarray(sig0 if z == 0 else np.roll(sig0, s_))
                            fz = f if z == 0 else shifted(d, f, s_)
                            for sname, stype in STOPS:
                                for xname, xt, xp in EXITS:
                                    if xname == "nat" and f["xs"] is None:
                                        continue
                                    X, RA, HB = run(d, fz, side, sig, stype, xt, xp, COST[sym])
                                    s, mon = summarize(d, X, RA, HB)
                                    s.update(sym=sym, tf=tf, fam=fam, side=side, filt=filt, stop=sname, exit=xname, null=z)
                                    rows.append(s)
                                    mons.append(mon[W_ALL[0]:W_ALL[1]].astype(np.float32))
            pd.DataFrame(rows).round(4).to_csv(p, index=False)
            np.save(p.replace(".csv", "_mon.npy"), np.array(mons))
            print(f"{sym} {tf}：{len(rows)}通り {time.time() - t0:.0f}秒", flush=True)


KEY = ["tf", "fam", "side", "filt", "stop", "exit"]


def load_grid():
    G, M = [], []
    for tf in TFS:
        for sym in SYMS:
            p = os.path.join(OUT, "grid", f"{sym}_{tf.replace('$', 'D')}.csv")
            if os.path.exists(p):
                G.append(pd.read_csv(p))
                M.append(np.load(p.replace(".csv", "_mon.npy")))
    G = pd.concat(G, ignore_index=True)
    M = np.concatenate(M)
    ok = (G.tpy >= 20) & (G.avgR > 0)
    G["pass1"] = ok & (G.s_f > 0) & (G.s_b > 0)
    G["passV"] = ok & (G.s_f >= 0.8) & (G.s_b >= 0.5)
    G["always"] = G.fam.isin(["前の足の高値抜け（毎回）", "ドンチャン20", "ドンチャン55"])
    return G, M


def pf12_vec():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from v3_breadth import pf12_monthly
    pm = pf12_monthly()
    idx = pd.period_range("2021-01", "2026-11", freq="M")
    return pm.reindex(idx).values                        # 2021-01 と 2021-02 は NaN


def stab_rows(A):
    s = A.std(axis=1)
    return np.where(s > 0, A.mean(axis=1) / np.where(s > 0, s, 1) * np.sqrt(12), 0.0)


def pf12_oos(M, WS=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)):
    """前半（2021-03〜2023-12）で12個に足す割合を選び、後半（2024-01〜2026-11）で12個の安定度がどれだけ上がるか。"""
    p = pf12_vec()
    f, b = slice(2, 36), slice(36, 71)
    pf, pb = p[f][None, :], p[b][None, :]
    base_f, base_b = stab_rows(pf)[0], stab_rows(pb)[0]
    best_w = np.zeros(len(M))
    best_s = np.full(len(M), base_f)
    for w in WS:
        s = stab_rows(pf + w * M[:, f])
        upd = s > best_s
        best_w[upd], best_s[upd] = w, s[upd]
    d_b = stab_rows(pb + best_w[:, None] * M[:, b]) - base_b
    d_b[best_w == 0] = 0.0
    corr = np.array([np.corrcoef(p[2:], m[2:])[0, 1] if m[2:].std() > 0 else 0 for m in M])
    return best_w, best_s - base_f, d_b, corr, base_f, base_b


def analyze():
    G, M = load_grid()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 300)
    E = G[~G.always]
    real, nul = E[E.null == 0], E[E.null > 0]
    print("■ 足ごとの合格数（入りが毎回の3つを除く。本物 / ずらし4通りの平均）")
    a = real.groupby("tf")[["pass1", "passV"]].sum()
    b = nul.groupby(["tf", "null"])[["pass1", "passV"]].sum().groupby("tf").agg(["mean", "max"])
    t = pd.DataFrame({"1次_本物": a.pass1, "1次_ずらし平均": b[("pass1", "mean")], "1次_ずらし最大": b[("pass1", "max")],
                      "強_本物": a.passV, "強_ずらし平均": b[("passV", "mean")], "強_ずらし最大": b[("passV", "max")]})
    print(t.round(1).to_string())
    print("合計", t.sum().round(1).to_dict(), "／本物の設定数", len(real))
    t.round(1).to_csv(os.path.join(OUT, "counts.csv"))
    # 手法ごと：強い基準の合格数（本物）とずらしの平均（1つの設定あたりに直して比べる）
    fr = real.groupby(["fam", "side"]).agg(設定数=("passV", "size"), 一次=("pass1", "sum"), 強=("passV", "sum"),
                                         平均安定度=("s_all", "mean"))
    fn = nul.groupby(["fam", "side"]).agg(一次_ずらし=("pass1", "mean"), 強_ずらし=("passV", "mean"))
    fam = fr.join(fn)
    fam["一次_ずらし"] *= fam["設定数"]
    fam["強_ずらし"] *= fam["設定数"]
    fam = fam.sort_values("強", ascending=False)
    fam.round(2).to_csv(os.path.join(OUT, "families.csv"))
    print("■ 手法ごと（強い基準の合格が多い順、上位35）")
    print(fam.head(35).round(2).to_string())
    alw = G[G.always & (G.null == 0)].groupby(["fam", "side", "tf"]).agg(一次=("pass1", "sum"), 強=("passV", "sum"),
                                                                       最高=("s_all", "max"))
    print("■ 入りが毎回の3つ（ずらしが作れない）")
    print(alw.to_string())
    # 3銘柄そろって
    for z in range(5):
        Z = G[(G.null == z) & ~G.always]
        u = Z.groupby(KEY).agg(n1=("pass1", "sum"), nV=("passV", "sum"))
        print(f"null={z}：3銘柄とも1次 {int((u.n1 == 3).sum())}、3銘柄とも強い基準 {int((u.nV == 3).sum())}")
    R = G[G.null == 0]
    u = R.groupby(KEY).agg(n1=("pass1", "sum"), nV=("passV", "sum"), min_sf=("s_f", "min"), min_sb=("s_b", "min"),
                           mean_s=("s_all", "mean"), min_tpy=("tpy", "min"), mean_ann=("ann", "mean"), mean_dd=("dd", "mean"))
    top3 = u[u.n1 == 3].sort_values("mean_s", ascending=False)
    top3.round(3).to_csv(os.path.join(OUT, "all3.csv"))
    print("■ 3銘柄とも1次合格（上位40）")
    print(top3.head(40).round(2).to_string())
    # 12個に足して良くなるか（前半で割合を選び、後半で確かめる）
    bw, d_f, d_b, corr, bf, bb = pf12_oos(M)
    G["w"], G["d_f"], G["d_b"], G["corr"] = bw, d_f, d_b, corr
    print(f"■ 12個だけの安定度：前半{bf:.2f}・後半{bb:.2f}")
    for z in range(5):
        Z = G[(G.null == z) & ~G.always]
        print(f"null={z}：前半で足す割合が0より大 {int((Z.w > 0).sum())}／{len(Z)}、後半で+0.10以上 {int((Z.d_b >= 0.1).sum())}、"
              f"+0.20以上 {int((Z.d_b >= 0.2).sum())}")
    # 3銘柄の合計で
    rows = []
    for z in range(5):
        Z = G[(G.null == z) & ~G.always]
        grp = Z.groupby(KEY).indices
        keys = [k for k, ix in grp.items() if len(ix) == 3]
        S3 = np.array([M[Z.index[grp[k]]].sum(axis=0) for k in keys])
        w3, f3, b3, c3, _, _ = pf12_oos(S3)
        print(f"null={z}（3銘柄の合計）：前半で足す割合>0 {int((w3 > 0).sum())}／{len(keys)}、後半で+0.10以上 {int((b3 >= 0.1).sum())}、"
              f"+0.20以上 {int((b3 >= 0.2).sum())}")
        if z == 0:
            T3 = pd.DataFrame(keys, columns=KEY).assign(w=w3, d_f=f3, d_b=b3, corr=c3)
            T3 = T3.merge(u.reset_index(), on=KEY)
            T3.sort_values("d_b", ascending=False).round(3).to_csv(os.path.join(OUT, "pf12_add3.csv"), index=False)
            print(T3.sort_values("d_b", ascending=False).head(25).round(2).to_string(index=False))
    R = G[G.null == 0]
    R.sort_values("d_b", ascending=False).head(300).round(3).to_csv(os.path.join(OUT, "pf12_add1.csv"), index=False)
    print("■ 銘柄ごとに、後半で12個の安定度を上げた上位30（本物）")
    print(R.sort_values("d_b", ascending=False)[["sym"] + KEY + ["tpy", "avgR", "s_all", "s_f", "s_b", "corr", "w", "d_f", "d_b"]]
          .head(30).round(2).to_string(index=False))


CANDS = {  # 名前: (足, 手法, 向き, 200本平均, 損切り, 決済)
    "ドンチャン55（4時間足・陰線2本で決済）": ("4h", "ドンチャン55", 1, 0, "pat", "opp2"),
    "ドンチャン20（4時間足・200本平均の上・陰線2本）": ("4h", "ドンチャン20", 1, 1, "pat", "opp2"),
    "ケルトナー上抜け（4時間足・200本平均の上・20本平均割れで決済）": ("4h", "ケルトナー上抜け", 1, 1, "pat", "nat"),
    "ボリンジャー+2σ抜け（売買代金の足・200本平均の上・中心線割れで決済）": ("$4h", "ボリンジャー：+2σを上抜け", 1, 1, "pat", "nat"),
    "一目の三役好転（4時間足・200本平均の上・基準線割れで決済）": ("4h", "一目：三役好転", 1, 1, "pat", "nat"),
    "前回のB（4時間足・強い陽線・200本平均の上・陰線2本）": ("4h", "陽線（実体がATRの半分以上）", 1, 1, "atr", "opp2"),
}


def cfg_run(d, lib, sym, fam, side, filt, stop, ex, cost_mult=1.0, shift_by=0):
    f = lib[side][fam]
    sig = f["sig"] & d["ok"]
    if filt:
        sig = sig & (d["up"] if side > 0 else d["dn"])
    if shift_by:
        sig = np.roll(sig, shift_by)
        f = shifted(d, f, shift_by)
    _, xt, xp = [e for e in EXITS if e[0] == ex][0]
    return run(d, f, side, np.ascontiguousarray(sig), dict(STOPS)[stop], xt, xp, COST[sym] * cost_mult)


def deep():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from registry import metrics_row
    p12 = pf12_vec()
    cache = {}

    def get(sym, tf, off=None):
        if (sym, tf, off) not in cache:
            d = prep(sym, tf, off)
            cache[(sym, tf, off)] = (d, both_sides(d))
        return cache[(sym, tf, off)]

    rng = np.random.default_rng(5)
    rows, mon3 = [], {}
    for name, (tf, fam, side, filt, stop, ex) in CANDS.items():
        tot = np.zeros(71)
        for sym in SYMS:
            d, lib = get(sym, tf)
            X, RA, HB = cfg_run(d, lib, sym, fam, side, filt, stop, ex)
            s, mon = summarize(d, X, RA, HB)
            tot += mon[W_ALL[0]:W_ALL[1]]
            n = len(d["o"])
            nul = []
            if not lib[side][fam]["always"]:
                for _ in range(100):
                    Xn, RAn, HBn = cfg_run(d, lib, sym, fam, side, filt, stop, ex,
                                           shift_by=int(rng.integers(int(0.1 * n), int(0.9 * n))))
                    nul.append(summarize(d, Xn, RAn, HBn)[0]["s_all"])
            Xc, RAc, HBc = cfg_run(d, lib, sym, fam, side, filt, stop, ex, cost_mult=2.0)
            offs = {}
            if tf == "4h":
                for off in ("1h", "2h", "3h"):
                    do, libo = get(sym, tf, off)
                    Xo, RAo, HBo = cfg_run(do, libo, sym, fam, side, filt, stop, ex)
                    offs[off] = summarize(do, Xo, RAo, HBo)[0]["s_all"]
            rows.append(dict(name=name, sym=sym, tpy=s["tpy"], win=s["win"], avgR=s["avgR"], PF=s["PF"], ann=s["ann"], dd=s["dd"],
                             hold=s["hold"], s_all=s["s_all"], s_f=s["s_f"], s_b=s["s_b"], s_pre=s["s_pre"], lose_y=s["lose_y"],
                             null_pct=(np.array(nul) < s["s_all"]).mean() * 100 if nul else np.nan,
                             cost2=summarize(d, Xc, RAc, HBc)[0]["s_all"], **{f"off{k}": v for k, v in offs.items()}))
            print(name, sym, "done", flush=True)
        mon3[name] = tot
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "deep.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(R.round(2).to_string(index=False))
    idx = pd.period_range("2021-01", "2026-11", freq="M")
    Mo = pd.DataFrame(mon3, index=idx)
    Mo["4つのブレイクの平均"] = Mo.iloc[:, :5].mean(axis=1) if False else Mo[list(CANDS)[:5]].mean(axis=1)
    Mo.to_csv(os.path.join(OUT, "deep_months.csv"))
    print("■ 月ごとの損益の相関（3銘柄の合計どうし）")
    C = Mo.assign(**{"12個": p12}).corr().round(2)
    C.to_csv(os.path.join(OUT, "deep_corr.csv"))
    print(C.to_string())
    st = lambda v: v.mean() / v.std() * np.sqrt(12)
    print("■ 3銘柄の合計と、12個に足した時")
    out = []
    for k in Mo.columns:
        v = Mo[k].values
        j = ~np.isnan(p12)
        best = max((st(p12[j] + w * v[j]), w) for w in np.arange(0, 1.01, 0.05))
        f, b = slice(2, 36), slice(36, 71)
        wf = max((st(p12[f] + w * v[f]), w) for w in np.arange(0, 1.01, 0.05))[1]
        daily = pd.Series(v, index=idx.to_timestamp())
        out.append(dict(名前=k, 年平均=v.mean() * 12, 安定度=st(v), 前半=st(v[:36]), 後半=st(v[36:]),
                        最悪の月=v.min(), 相関=np.corrcoef(p12[j], v[j])[0, 1], 同じ大きさで足す=st(p12[j] + v[j]),
                        最良の割合=best[1], 最良=best[0], 前半で選んだ割合=wf,
                        後半の変化=st(p12[b] + wf * v[b]) - st(p12[b])))
    O = pd.DataFrame(out)
    O.round(3).to_csv(os.path.join(OUT, "deep_pf12.csv"), index=False)
    print(f"12個だけ：{st(p12[~np.isnan(p12)]):.2f}（前半{st(p12[2:36]):.2f}・後半{st(p12[36:71]):.2f}）")
    print(O.round(2).to_string(index=False))


CATS = {
    "ローソク足の反転の形": ["包み足", "大きな包み足", "ピンバー", "ピンバーの高値抜け", "下げの後の十字線", "明けの明星", "はらみ足",
                       "毛抜き底", "3本の反転（安値の切り下げ止まり）", "タートルスープ（20本安値の割り込みから戻す）"],
    "ローソク足の勢いの形": ["赤三兵", "大陽線（ATR1.5倍）", "陽線（実体がATRの半分以上）", "抱き線（前の高値の上で引け）",
                       "インサイドバー（親の高値抜け）", "インサイドバー（自分の高値抜け）", "上げ三法", "NR4の高値抜け", "NR7の高値抜け"],
    "チャートの形（山と谷）": ["ダブルボトム（ネックライン抜け）", "逆三尊（ネックライン抜け）", "三角持ち合いの上抜け",
                       "高値と安値の切り上げ（直近の高値抜け）", "ブレイク後の戻り（抜けた高値まで指値）", "RSIのダイバージェンス"],
    "押し目の指値（フィボ・ガートレー）": ["フィボナッチ38.2%の押し", "フィボナッチ50%の押し", "フィボナッチ61.8%の押し", "ガートレー（78.6%の押し）"],
    "平均線と逆張りの指標": ["グランビル1（20本平均が上向きに変わり上抜け）", "グランビル2（上向きの20本平均を割って戻す）",
                       "グランビル3（上向きの20本平均で反発）", "グランビル4（下向きの20本平均から大きく離れる）",
                       "グランビル1（50本平均が上向きに変わり上抜け）", "グランビル2（上向きの50本平均を割って戻す）",
                       "グランビル3（上向きの50本平均で反発）", "グランビル4（下向きの50本平均から大きく離れる）",
                       "25本平均から下にATR2本分（乖離）", "25本平均から下にATR3本分（乖離）", "RSI14が30を上抜け", "RSI2が10未満",
                       "ボリンジャー：-2σの外から戻る", "ストキャス（20未満でクロス）", "移動平均のクロス9・21", "移動平均のクロス20・50",
                       "移動平均のクロス50・200", "MACDのクロス（0より下）"],
    "トレンドに乗る指標（ブレイク）": ["ボリンジャー：+2σを上抜け", "ボリンジャー：縮んだ後の+2σ抜け", "ケルトナー上抜け", "一目：三役好転",
                       "パーフェクトオーダー（5>20>60）", "CCIが100を上抜け", "DMIのクロス（ADX20以上）", "パラボリックの反転",
                       "スーパートレンドの反転", "平均足が2本続けて陽線", "出来高の急増（3倍）と大きな陽線"],
    "CUSUM（新しい切り口）": ["CUSUM2σの上向きで買い", "CUSUM4σの上向きで買い", "CUSUM2σの下向きで買い（逆張り）",
                         "CUSUM4σの下向きで買い（逆張り）"],
}


def cats():
    G, _ = load_grid()
    E = G[~G.always]
    rows = []
    for cat, fams in CATS.items():
        Z = E[E.fam.isin(fams)]
        for tfg, tfs in (("1時間足", ["1h", "$1h"]), ("4時間足", ["4h", "$4h"]), ("日足", ["1d"])):
            Y = Z[Z.tf.isin(tfs)]
            r, nl = Y[Y.null == 0], Y[Y.null > 0]
            rows.append(dict(分類=cat, 足=tfg, 設定数=len(r), 一次_本物=int(r.pass1.sum()), 一次_ずらし平均=nl.pass1.sum() / 4,
                             強_本物=int(r.passV.sum()), 強_ずらし平均=nl.passV.sum() / 4))
    C = pd.DataFrame(rows)
    C.round(1).to_csv(os.path.join(OUT, "categories.csv"), index=False)
    print(C.round(1).to_string(index=False))
    miss = set(E.fam.unique()) - {f for v in CATS.values() for f in v}
    print("分類にない手法：", miss)


def record_rows():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from registry import metrics_row, record
    D = pd.read_csv(os.path.join(OUT, "deep.csv"))
    P = pd.read_csv(os.path.join(OUT, "deep_pf12.csv")).set_index("名前")
    grp = "チャートの手法の総点検"
    cost_txt = "Vantage CFD（往復 BTC・ETH 0.05%・SOL 0.10%、買いスワップ年30%を持った時間で日割り、売り0%）"
    days = pd.date_range("2021-01-01", "2026-11-27", freq="D")
    basket = []
    for name, (tf, fam, side, filt, stop, ex) in CANDS.items():
        tot = pd.Series(0.0, index=days)
        tpy = 0.0
        for sym in SYMS:
            d = prep(sym, tf)
            lib = both_sides(d)
            X, RA, HB = cfg_run(d, lib, sym, fam, side, filt, stop, ex)
            t = pd.to_datetime(d["t1"][X] * 86400, unit="s") - pd.Timedelta("1min")
            g = pd.Series(RA * 0.5, index=t.normalize()).groupby(level=0).sum().reindex(days, fill_value=0.0)
            tot += g
            tpy += ((t >= "2021-01-01") & (t < END)).sum() / YEARS
        if name != list(CANDS)[-1]:
            basket.append(tot)
        sub = D[D.name == name]
        pr = P.loc[name]
        offs = f"区切りを1・2・3時間ずらすと各銘柄{sub[['off1h', 'off2h', 'off3h']].min().min():.2f}〜{sub[['off1h', 'off2h', 'off3h']].max().max():.2f}。" \
            if tf == "4h" else ""
        nul = f"入りをずらした100通りの中で{sub.null_pct.min():.0f}〜{sub.null_pct.max():.0f}%の位置。" if sub.null_pct.notna().all() else \
            "入りが毎回の手法なので、ずらした比較はできない。"
        m = metrics_row(tot, tpy)
        record(グループ=grp, 計画ID="C3", 名前=f"{name}（3銘柄の合計）", 銘柄="BTC・ETH・SOL", 時間足="4時間足" if tf == "4h" else "売買代金の足（1日6本）",
               コストの前提=cost_txt, **{"1回の量": "1銘柄ごとにATR1本分＝資金の0.5%（3銘柄で最大1.5%）"},
               メモ=f"銘柄ごとの安定度 {'/'.join(f'{v:.2f}' for v in sub.s_all)}（BTC/ETH/SOL）、2018〜2020は{'/'.join(f'{v:.2f}' for v in sub.s_pre.dropna())}（BTC/ETH）。"
                    f"{nul}コスト2倍で{sub.cost2.min():.2f}〜{sub.cost2.max():.2f}。{offs}12個との月の相関{pr['相関']:+.2f}、同じ大きさで足すと"
                    f"2.72→{pr['同じ大きさで足す']:.2f}、前半で選んだ割合で足すと後半は{pr['後半の変化']:+.2f}。", **m)
        print(name, {k: m[k] for k in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")})
    b = sum(basket) / len(basket)
    m = metrics_row(b)
    pr = P.loc["4つのブレイクの平均"]
    record(グループ=grp, 計画ID="C3", 名前="ブレイク系5つの平均（3銘柄の合計）", 銘柄="BTC・ETH・SOL", 時間足="4時間足",
           コストの前提=cost_txt, **{"1回の量": "5つの手法を1/5ずつ（1銘柄ごとにATR1本分＝資金の0.5%の1/5）"},
           メモ=f"5つの月ごとの相関は0.79〜0.96で、ほぼ同じもの。12個との相関{pr['相関']:+.2f}、同じ大きさで足すと2.72→{pr['同じ大きさで足す']:.2f}、"
                f"前半で選んだ割合で足すと後半は{pr['後半の変化']:+.2f}。", **m)
    print("平均", {k: m[k] for k in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年")})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
    {"grid": grid, "analyze": analyze, "deep": deep, "cats": cats, "record": record_rows}[mode]()
