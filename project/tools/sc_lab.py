#!/usr/bin/env python3
"""スキャルピングの検証（2026-12-22、計画書 research/scalping.md）。1分足で合図を作り、最長60分で決済する。

使い方（<先> は sc_data.py で1分足を保存した場所）
  python3 -I project/tools/sc_lab.py <先> check          道具の確かめ（合図・取引・選び直しを、素朴な計算と比べる）
  python3 -I project/tools/sc_lab.py <先> wall           動きの大きさと費用（表 wall.csv）
  python3 -I project/tools/sc_lab.py <先> run            全部の設定の月ごとの成績（<先>/run0.npz、1分遅れは run1.npz）
  python3 -I project/tools/sc_lab.py <先> rank           毎年選び直すランキングと費用の壁（ranking.csv ほか）
  python3 -I project/tools/sc_lab.py <先> fakes 100      でたらめな入り（fakes.csv）
  python3 -I project/tools/sc_lab.py <先> hold           合図のあと1〜240分の平均の伸び（hold.csv）
  python3 -I project/tools/sc_lab.py <先> ml             機械学習の上限（ml.csv・ml_top.csv）
  python3 -I project/tools/sc_lab.py <先> lines          過去1〜20日の高値・安値の線に触れた分を書き出す（このあと sc_data.py sec で1秒足を取る）
  python3 -I project/tools/sc_lab.py <先> long           同じ合図を1〜12時間持った時（long.csv・long_sum.csv、買いのスワップ込み）
  python3 -I project/tools/sc_lab.py <先> check2         足した部品の確かめ（長い日数の線・触れた秒・機械学習の特徴）
  python3 -I project/tools/sc_lab.py <先> sec            触れてから何秒で利益が消えるか（sec_slip.csv・sec_rank.csv）

1R＝日足のATR（14日）1つ分の値動き＝資金の0.5%。R＝値動き÷ATR。費用（往復、値段に対する割合）は spread_obs.csv の平均。
合図 A：足が確定した次の1分の始値で入る。合図 B：前もって線に置いた注文で、線の値段（始値が越えていれば始値）で入る。
"""
import csv
import os
import sys
import time
from multiprocessing import get_context
from zoneinfo import ZoneInfo

DST = sys.argv[1] if len(sys.argv) > 1 else "."
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(DST, "nbcache"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numba as nb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "scalping")
SYM = {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}
COINS = ("BTC", "ETH")
START = np.datetime64("2017-08-18T00:00", "m")
DAY = 1440
WARM = 15 * DAY                       # ATR（14日）がそろうまで入らない
MAXH = 60
TIMES = (1, 3, 5, 10, 15, 30, 60)     # 時間で決済
SLTP = ((1, 1), (1, 2), (2, 1), (2, 2), (2, 4), (2, 0))   # 損切り・利確（単位＝直近4時間の5分間の値幅の平均、0＝利確なし）
EXITS = [f"{h}分後" for h in TIMES] + [f"損切り{s}・利確{t or 'なし'}" for s, t in SLTP]
GATES = (0, 3, 6)                     # 直近4時間の5分間の値幅が、往復の費用の何倍以上なら入るか
FLIPS = (1, -1)
NX, NG, NF = len(EXITS), len(GATES), len(FLIPS)
M0, M1, NM = 8, 24, 119               # 2017年9月、2019年1月、2026年11月の次（2017年1月＝0）
KS = (1, 3, 10)
SETS = {"BTC": ("BTC",), "ETH": ("ETH",), "BTC・ETH": ("BTC", "ETH")}
MINCNT = 50
FAMS = {"SPIKE": "急な動き", "BREAK": "高値・安値ブレイク", "VOLBRK": "出来高つきブレイク", "EMAX": "移動平均のクロス", "PULL": "移動平均の押し目",
        "MACD": "MACD", "SQZ": "ボリンジャーの縮みからの抜け", "BOLL": "ボリンジャーの外", "RSI": "RSI", "STO": "ストキャス", "VWAP": "VWAP",
        "TREND": "パラボリック・スーパートレンド", "HA": "平均足", "ICHI": "一目", "RUN": "連続の足", "FLOW": "成行の偏り", "LEAD": "もう一方が先",
        "CANDLE": "ローソク足", "FALSE": "だましのブレイク", "MTF": "上の足の向き＋押し目", "CLOCK": "決まった時刻",
        "OPENR": "市場の始まりのレンジ抜け", "HILO": "過去1〜24時間の高値・安値の線", "PDHL": "前の日の高値・安値の線", "ATRB": "値幅ブレイクの線", "ROUND": "キリ番"}
TFS = (1, 5, 15)
B_FAMS = ("OPENR", "HILO", "PDHL", "ATRB", "ROUND")


def costs():
    p = os.path.join(HERE, "..", "research", "spread_obs.csv")
    r = list(csv.DictReader(open(p, encoding="utf-8")))
    out = {}
    for a in COINS:
        v = [(float(x["買値"]) - float(x["売値"])) / ((float(x["買値"]) + float(x["売値"])) / 2) for x in r if x["銘柄"] == a]
        out[a] = sum(v) / len(v)
    return out


COST = costs()


# ---------------------------------------------------------------- 1分足と、そこから作る基本の列
def load(a, dst=DST):
    X = np.load(os.path.join(dst, SYM[a] + ".npy"), mmap_mode="r")
    m = np.load(os.path.join(dst, SYM[a] + "_meta.npz"))
    s = int(START.astype(np.int64) - m["t0"])
    n = (len(X) - s) // DAY * DAY
    x = {k: np.ascontiguousarray(X[s:s + n, j]) for j, k in ((0, "o"), (1, "h"), (2, "l"), (3, "c"), (4, "v"), (6, "b"))}
    x["ok"] = np.ascontiguousarray(m["ok"][s:s + n])
    return x


def cut(x, i, j):
    return {k: v[i:j] for k, v in x.items()}


def days_atr(x, off=0):
    """off 分から始まる1日ごとの始値・高値・安値・終値と、その日の前の14日の ATR"""
    n = (len(x["o"]) - off) // DAY
    s = slice(off, off + n * DAY)
    o = x["o"][s].reshape(n, DAY)[:, 0]
    h, lo, c = x["h"][s].reshape(n, DAY).max(1), x["l"][s].reshape(n, DAY).min(1), x["c"][s].reshape(n, DAY)[:, -1]
    pc = np.r_[np.nan, c[:-1]]
    tr = np.fmax(h, pc) - np.fmin(lo, pc)
    tr[0] = np.nan
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    return o, h, lo, c, atr


def rmean(x, n):
    return pd.Series(x).rolling(n).mean().to_numpy()


def rstd(x, n, dd=1):
    return pd.Series(x).rolling(n).std(ddof=dd).to_numpy()


def rmax(x, n):
    return pd.Series(x).rolling(n).max().to_numpy()


def rmin(x, n):
    return pd.Series(x).rolling(n).min().to_numpy()


def lag(x, n=1):
    y = np.full(len(x), np.nan)
    y[n:] = x[:-n]
    return y


def base(x, a):
    """量（1つ分の値動きが何Rか）、5分間の値幅、月、入ってよい分"""
    atr = days_atr(x)[4]
    n = len(x["o"])
    w = x["o"] / np.repeat(atr, DAY)[:n]
    pc = lag(x["c"], 5)
    tr5 = np.fmax(rmax(x["h"], 5), pc) - np.fmin(rmin(x["l"], 5), pc)
    x["w"] = w
    x["u"] = np.nan_to_num(rmean(tr5, 240) / x["c"])
    t = START + np.arange(n)
    x["mon"] = (t.astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
    can = np.zeros(n, bool)          # can[i]：i 分の始値で入ってよいか
    can[1:] = x["ok"][1:] & x["ok"][:-1]
    can[:WARM] = False
    can[n - MAXH - 2:] = False
    x["can"] = can & np.isfinite(w)
    x["cost"] = COST[a]
    return x


# ---------------------------------------------------------------- 合図の部品
@nb.njit(cache=True)
def ema(x, n):
    a = 2.0 / (n + 1)
    y = np.empty(len(x))
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


@nb.njit(cache=True)
def rsi(c, n):
    y = np.full(len(c), np.nan)
    up = dn = 0.0
    for i in range(1, len(c)):
        d = c[i] - c[i - 1]
        g, l = max(d, 0.0), max(-d, 0.0)
        if i <= n:
            up += g / n
            dn += l / n
        else:
            up += (g - up) / n
            dn += (l - dn) / n
        if i >= n:
            y[i] = 50.0 if up + dn == 0 else 100.0 * up / (up + dn)
    return y


@nb.njit(cache=True)
def sar_dir(h, l, a0, a1):
    n = len(h)
    d = np.zeros(n, np.int8)
    up, ep, s, af = True, h[0], l[0], a0
    d[0] = 1
    for i in range(1, n):
        s = s + af * (ep - s)
        if up:
            s = min(s, l[i - 1])
            if i > 1:
                s = min(s, l[i - 2])
            if l[i] < s:
                up, s, ep, af = False, ep, l[i], a0
            elif h[i] > ep:
                ep = h[i]
                af = min(af + a0, a1)
        else:
            s = max(s, h[i - 1])
            if i > 1:
                s = max(s, h[i - 2])
            if h[i] > s:
                up, s, ep, af = True, ep, h[i], a0
            elif l[i] < ep:
                ep = l[i]
                af = min(af + a0, a1)
        d[i] = 1 if up else -1
    return d


@nb.njit(cache=True)
def st_dir(h, l, c, n, m):
    """スーパートレンドの向き（ATR はワイルダーの平均）"""
    N = len(c)
    d = np.zeros(N, np.int8)
    atr, fu, fl, cur = h[0] - l[0], 0.0, 0.0, 1
    for i in range(N):
        if i > 0:
            tr = max(h[i], c[i - 1]) - min(l[i], c[i - 1])
            atr += (tr - atr) / n
        mid = (h[i] + l[i]) / 2
        bu, bl = mid + m * atr, mid - m * atr
        if i == 0:
            fu, fl = bu, bl
        else:
            fu = bu if (bu < fu or c[i - 1] > fu) else fu
            fl = bl if (bl > fl or c[i - 1] < fl) else fl
            if cur == 1 and c[i] < fl:
                cur = -1
            elif cur == -1 and c[i] > fu:
                cur = 1
        d[i] = cur
    return d


@nb.njit(cache=True)
def ha_color(o, h, l, c):
    n = len(o)
    col = np.zeros(n, np.int8)
    ho, hc = o[0], (o[0] + h[0] + l[0] + c[0]) / 4
    col[0] = 1 if hc > ho else (-1 if hc < ho else 0)
    for i in range(1, n):
        ho = (ho + hc) / 2
        hc = (o[i] + h[i] + l[i] + c[i]) / 4
        col[i] = 1 if hc > ho else (-1 if hc < ho else 0)
    return col


@nb.njit(cache=True)
def runlen(s):
    """同じ印が何本続いているか"""
    y = np.zeros(len(s), np.int64)
    for i in range(len(s)):
        y[i] = 0 if s[i] == 0 else (y[i - 1] + 1 if i > 0 and s[i] == s[i - 1] else 1)
    return y


@nb.njit(cache=True)
def failed(c, st, hi, lo, k):
    """抜けてから k 本以内に、抜けた線の内側に終値が戻った足。向きは戻った向き"""
    out = np.zeros(len(c), np.int8)
    d, lev, j = 0, 0.0, -10 ** 9
    for i in range(len(c)):
        if d != 0:
            if i - j > k:
                d = 0
            elif (d > 0 and c[i] < lev) or (d < 0 and c[i] > lev):
                out[i] = -d
                d = 0
        if st[i] != 0 and (i == 0 or st[i - 1] != st[i]):
            d, j = st[i], i
            lev = hi[i] if d > 0 else lo[i]
    return out


def first(s):
    """状態に入った最初の足（足の番号、向き）"""
    s = np.asarray(s, np.int8)
    k = np.flatnonzero((s != 0) & (s != np.r_[np.int8(0), s[:-1]]))
    return k, s[k]


def sign3(up, dn):
    return np.where(up, 1, np.where(dn, -1, 0)).astype(np.int8)


def flipped(s):
    """向きが変わった足（印が 0 の間は前の向きを続ける）"""
    s = pd.Series(np.where(s == 0, np.nan, s)).ffill().fillna(0).to_numpy().astype(np.int8)
    k = np.flatnonzero((s[1:] != s[:-1]) & (s[:-1] != 0)) + 1
    return k, s[k]


def left(s):
    """状態から出て 0 に戻った足。向きは戻る向き（状態と逆）"""
    k = np.flatnonzero((s[1:] == 0) & (s[:-1] != 0)) + 1
    return k, (-s[k - 1]).astype(np.int8)


def bars(x, tf):
    n = len(x["o"]) // tf
    r = {k: x[k][:n * tf].reshape(n, tf) for k in "ohlcvb"}
    return dict(o=r["o"][:, 0].copy(), h=r["h"].max(1), l=r["l"].min(1), c=r["c"][:, -1].copy(), v=r["v"].sum(1), b=r["b"].sum(1))


def zmove(b, n, day):
    """n 本の動きが、その前の24時間の普段の揺れの何倍か"""
    lc = np.log(b["c"])
    sd = rstd(np.r_[0.0, np.diff(lc)], day)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (lc - lag(lc, n)) / (lag(sd, n) * np.sqrt(n))


# ---------------------------------------------------------------- 合図 A（足の確定で入る）。(名前, 足の番号, 向き) を順に返す
def fam_a(fam, tf, x, y):
    b = bars(x, tf)
    o, h, l, c, v = b["o"], b["h"], b["l"], b["c"], b["v"]
    day = DAY // tf
    if fam == "SPIKE":
        for n in (1, 3):
            z = zmove(b, n, day)
            for k in (3, 5, 8):
                yield f"{n}本で{k}倍", *first(sign3(z >= k, z <= -k))
    elif fam == "BREAK":
        for n in (20, 60, 240):
            yield f"{n}本", *first(sign3(c > lag(rmax(h, n)), c < lag(rmin(l, n))))
    elif fam == "VOLBRK":
        av = lag(rmean(v, day))
        for n in (20, 60):
            s = sign3(c > lag(rmax(h, n)), c < lag(rmin(l, n)))
            for m in (3, 6):
                yield f"{n}本・出来高{m}倍", *first(np.where(v >= m * av, s, 0))
    elif fam == "EMAX":
        for f, s in ((5, 20), (9, 21), (20, 75)):
            yield f"{f}と{s}", *flipped(np.sign(ema(c, f) - ema(c, s)))
    elif fam == "PULL":
        for p, q, r in ((5, 20, 75), (9, 21, 200)):
            e1, e2, e3 = ema(c, p), ema(c, q), ema(c, r)
            yield f"{p}・{q}・{r}", *first(sign3((e1 > e2) & (e2 > e3) & (l <= e2) & (c > e1), (e1 < e2) & (e2 < e3) & (h >= e2) & (c < e1)))
    elif fam == "MACD":
        for f, s, g, z in ((12, 26, 9, 0), (12, 26, 9, 1), (5, 35, 5, 0)):
            m = ema(c, f) - ema(c, s)
            k, d = flipped(np.sign(m - ema(m, g)))
            if z:
                q = m[k] * d < 0
                k, d = k[q], d[q]
            yield f"{f}・{s}・{g}" + ("・ゼロ線の向こう" if z else ""), k, d
    elif fam == "SQZ":
        mid, sd = rmean(c, 20), rstd(c, 20, 0)
        wd = sd / mid
        aw = rmean(wd, day)
        for q in (0.5, 0.7):
            ti = lag(wd) < q * lag(aw)
            yield f"幅{q}倍より狭い", *first(sign3(ti & (c > lag(mid + 2 * sd)), ti & (c < lag(mid - 2 * sd))))
    elif fam == "BOLL":
        mid, sd = rmean(c, 20), rstd(c, 20, 0)
        for k in (2, 2.5, 3):
            s = sign3(c > mid + k * sd, c < mid - k * sd)
            yield f"±{k}σの外", *first(s)
            if k != 2.5:
                yield f"±{k}σの中に戻る", *left(s)
    elif fam == "RSI":
        for n, lo in ((14, 30), (14, 20), (7, 20), (2, 5)):
            r = rsi(c, n)
            s = sign3(r > 100 - lo, r < lo)
            yield f"{n}本{lo}/{100 - lo}", *first(s)
            if (n, lo) == (14, 30):
                yield f"{n}本{lo}/{100 - lo}から戻る", *left(s)
    elif fam == "STO":
        for n in (14, 5):
            lo, hi = rmin(l, n), rmax(h, n)
            with np.errstate(invalid="ignore", divide="ignore"):
                k = rmean(np.where(hi > lo, 100 * (c - lo) / (hi - lo), 50.0), 3)
            d = rmean(k, 3)
            up = (k > d) & (lag(k) <= lag(d)) & (d < 20)
            yield f"{n}本", *first(sign3(up, (k < d) & (lag(k) >= lag(d)) & (d > 80)))
    elif fam == "VWAP":
        n = len(c)
        dd = np.arange(n) // day
        tp = (h + l + c) / 3
        cv, c1, c2 = (pd.Series(q).groupby(dd).cumsum().to_numpy() for q in (v, v * tp, v * tp * tp))
        with np.errstate(invalid="ignore", divide="ignore"):
            vw = c1 / cv
            sd = np.sqrt(np.maximum(c2 / cv - vw * vw, 0))
        late = np.arange(n) % day >= 60 // tf
        k, d = flipped(np.nan_to_num(np.sign(c - vw)))
        q = late[k]
        yield "抜けた", k[q], d[q]
        for m in (2, 3):
            yield f"{m}σ離れた", *first(sign3(late & (sd > 0) & (c > vw + m * sd), late & (sd > 0) & (c < vw - m * sd)))
    elif fam == "TREND":
        yield "パラボリック", *flipped(sar_dir(h, l, 0.02, 0.2))
        for m in (3.0, 2.0):
            yield f"スーパートレンド10・{m:.0f}", *flipped(st_dir(h, l, c, 10, m))
    elif fam == "HA":
        col = ha_color(o, h, l, c)
        rl = runlen(col)
        for m in (3, 5):
            k = np.flatnonzero((col[1:] == -col[:-1]) & (col[1:] != 0) & (rl[:-1] >= m)) + 1
            yield f"{m}本続いた後", k, col[k]
    elif fam == "ICHI":
        ten, kij = (rmax(h, 9) + rmin(l, 9)) / 2, (rmax(h, 26) + rmin(l, 26)) / 2
        s1, s2 = lag((ten + kij) / 2, 26), lag((rmax(h, 52) + rmin(l, 52)) / 2, 26)
        top, bot = np.maximum(s1, s2), np.minimum(s1, s2)
        k, d = flipped(np.nan_to_num(np.sign(ten - kij)))
        q = np.where(d > 0, c[k] > top[k], c[k] < bot[k])
        yield "転換線と基準線", k[q], d[q]
        yield "雲抜け", *first(sign3(c > top, c < bot))
    elif fam == "RUN":
        s = np.sign(c - o).astype(np.int8)
        rl = runlen(s)
        for m in (3, 5, 7):
            k = np.flatnonzero(rl == m)
            yield f"{m}本続いた", k, s[k]
    elif fam == "FLOW":
        for n in (1, 6):
            sv = v if n == 1 else pd.Series(v).rolling(n).sum().to_numpy()
            sb = b["b"] if n == 1 else pd.Series(b["b"]).rolling(n).sum().to_numpy()
            with np.errstate(invalid="ignore", divide="ignore"):
                f = np.where(sv > 0, (2 * sb - sv) / sv, 0.0)
                f[~np.isfinite(sv)] = np.nan
                z = (f - lag(rmean(f, day))) / lag(rstd(f, day))
            for k in (2, 3):
                yield f"{n}本・{k}つ分", *first(sign3(z >= k, z <= -k))
    elif fam == "LEAD":
        e = bars(y, tf)
        for n in (1, 3):
            z, zo = zmove(b, n, day), zmove(e, n, day)
            for k in (3, 5):
                yield f"{n}本で{k}倍", *first(sign3((zo >= k) & (z < 0.5 * zo), (zo <= -k) & (z > 0.5 * zo)))
    elif fam == "CANDLE":
        hi, lo, rg = rmax(h, 20), rmin(l, 20), h - l
        yield "長いひげ", *first(sign3((l <= lo) & (rg > 0) & (np.minimum(o, c) - l >= 2 / 3 * rg), (h >= hi) & (rg > 0) & (h - np.maximum(o, c) >= 2 / 3 * rg)))
        o1, c1 = lag(o), lag(c)
        yield "包み足", *first(sign3((c > o) & (c1 < o1) & (c >= o1) & (o <= c1) & (np.minimum(l, lag(l)) <= lo),
                                (c < o) & (c1 > o1) & (c <= o1) & (o >= c1) & (np.maximum(h, lag(h)) >= hi)))
    elif fam == "FALSE":
        for n in (20, 60):
            hi, lo = lag(rmax(h, n)), lag(rmin(l, n))
            s = failed(c, sign3(c > hi, c < lo), hi, lo, 3)
            k = np.flatnonzero(s)
            yield f"{n}本", k, s[k]
    elif fam == "MTF":
        r = rsi(c, 14)
        for up in {1: (15, 60), 5: (60,), 15: (240,)}[tf]:
            cu = bars(x, up)["c"]
            tr = np.sign(cu - ema(cu, 20))
            j = (np.arange(len(c)) + 1) * tf // up - 1
            t = np.where(j >= 0, tr[np.maximum(j, 0)], 0)
            for lo in (30, 40):
                yield f"上の足{up}分・RSI{lo}/{100 - lo}", *first(sign3((t > 0) & (r < lo), (t < 0) & (r > 100 - lo)))


def fam_clock(n):
    for q in range(48):
        k = np.arange(1, n // DAY) * DAY + 30 * q - 1
        yield f"日本時間{(q // 2 + 9) % 24}時{'30分' if q % 2 else ''}", k, np.ones(len(k), np.int8)


# ---------------------------------------------------------------- 合図 B（前もって線に置いた注文）。(1分の番号, 向き, 線で入った分の得) を返す
@nb.njit(cache=True)
def nb_openr(o, h, l, st, ln, watch):
    K, D, F = [], [], []
    for s in st:
        if s < 0 or s + ln + watch >= len(o):
            continue
        hi, lo = h[s:s + ln].max(), l[s:s + ln].min()
        for t in range(s + ln, s + ln + watch):
            up, dn = h[t] > hi, l[t] < lo
            if up and dn:
                break
            if up or dn:
                K.append(t)
                D.append(1 if up else -1)
                F.append(max(hi, o[t]) if up else min(lo, o[t]))
                break
    return np.array(K), np.array(D), np.array(F)


@nb.njit(cache=True)
def nb_hilo(o, h, l, hi, lo, gap):
    K, D, F = [], [], []
    a = b = -10 ** 9
    for t in range(1, len(o)):
        up, dn = h[t] > hi[t], l[t] < lo[t]
        if up and not dn and t - a >= gap:
            K.append(t)
            D.append(1)
            F.append(max(hi[t], o[t]))
        if dn and not up and t - b >= gap:
            K.append(t)
            D.append(-1)
            F.append(min(lo[t], o[t]))
        if up:
            a = t
        if dn:
            b = t
    return np.array(K), np.array(D), np.array(F)


@nb.njit(cache=True)
def nb_lines(o, h, l, st, up, dn):
    """1日ごとの上下の線（st＝その日の始まりの分）に、その日に初めて触れた分。始まりから越えている線は使わない。同じ1分に両方なら、その日はそこで終わり"""
    K, D, F = [], [], []
    for j in range(len(st)):
        s = st[j]
        if not (up[j] == up[j] and dn[j] == dn[j]) or s + DAY > len(o):
            continue
        u, d = o[s] <= up[j], o[s] >= dn[j]
        for t in range(s, s + DAY):
            a, b = u and h[t] > up[j], d and l[t] < dn[j]
            if a and b:
                break
            if a:
                K.append(t)
                D.append(1)
                F.append(max(up[j], o[t]))
                u = False
            if b:
                K.append(t)
                D.append(-1)
                F.append(min(dn[j], o[t]))
                d = False
            if not (u or d):
                break
    return np.array(K), np.array(D), np.array(F)


@nb.njit(cache=True)
def nb_round(o, h, l, c, step, gap):
    K, D, F = [], [], []
    last = np.full(4096, -10 ** 9)
    for t in range(DAY, len(o)):
        s = step[t // DAY]
        p = c[t - 1]
        u, d = np.floor(p / s) + 1, np.ceil(p / s) - 1
        a, b = h[t] > u * s, l[t] < d * s
        ku, kd = int(u) & 4095, int(d) & 4095
        if a and not b and t - last[ku] >= gap:
            K.append(t)
            D.append(1)
            F.append(max(u * s, o[t]))
        if b and not a and t - last[kd] >= gap:
            K.append(t)
            D.append(-1)
            F.append(min(d * s, o[t]))
        if a:
            last[ku] = t
        if b:
            last[kd] = t
        if t % DAY == DAY - 1:                 # 日が変わると刻みも変わりうるので、前の日の最後の値段で決め直す
            if t // DAY + 1 < len(step) and step[t // DAY + 1] != s:
                last[:] = -10 ** 9
    return np.array(K), np.array(D), np.array(F)


def session_starts(ndays, t0=START):
    """東京9時・ロンドン8時・ニューヨーク9時30分（現地時間、平日）の、始まりから数えた分"""
    d = pd.date_range(pd.Timestamp(t0), periods=ndays, freq="D")
    out = {}
    for name, tz, hm in (("東京", "Asia/Tokyo", "09:00"), ("ロンドン", "Europe/London", "08:00"), ("ニューヨーク", "America/New_York", "09:30")):
        loc = pd.DatetimeIndex(pd.to_datetime(d.strftime("%Y-%m-%d ") + hm)).tz_localize(ZoneInfo(tz)).tz_convert("UTC").tz_localize(None)
        m = ((loc - pd.Timestamp(t0)) / pd.Timedelta(minutes=1)).to_numpy().astype(np.int64)
        out[name] = m[d.dayofweek.to_numpy() < 5]
    return out


def nice(p):
    """p に一番近い 1・2・5×10^n（比で見て）"""
    c = np.array([m * 10.0 ** e for e in range(-3, 6) for m in (1, 2, 5)])
    return c[np.abs(np.log(c[None, :] / np.asarray(p)[:, None])).argmin(1)]


def fam_b(fam, x, t0=START):
    o, h, l, c = x["o"], x["h"], x["l"], x["c"]
    n = len(o)
    if fam == "OPENR":
        for name, st in session_starts(n // DAY, t0).items():
            for ln in (5, 15, 30):
                yield f"{name}・{ln}分", *nb_openr(o, h, l, st, ln, 120)
    elif fam == "HILO":
        for m in (60, 240, 1440):
            yield f"{m // 60}時間", *nb_hilo(o, h, l, lag(rmax(h, m)), lag(rmin(l, m)), 30)
    elif fam in ("PDHL", "ATRB"):
        for off, nm in ((0, "9時"), (720, "21時")):
            do, dh, dl, _, atr = days_atr(x, off)
            st = off + np.arange(len(do)) * DAY
            if fam == "PDHL":
                yield f"{nm}区切り", *nb_lines(o, h, l, st, lag(dh), lag(dl))
            else:
                for k in (0.2, 0.35, 0.5, 0.7):
                    yield f"{nm}・{k}倍", *nb_lines(o, h, l, st, do + k * atr, do - k * atr)
    elif fam == "ROUND":
        dc = c.reshape(-1, DAY)[:, -1]
        for g in (0.01, 0.005):
            step = nice(np.r_[c[0], dc[:-1]] * g)
            yield f"約{g * 100:g}%きざみ", *nb_round(o, h, l, c, step, 60)


def signals(fam, tf, x, y, t0=START):
    """(名前, 合図の1分の番号, 向き, 線で入った分の得（入る分の始値に対する割合、買いの向き）) を順に返す"""
    n = len(x["o"])
    if fam in B_FAMS:
        for name, k, d, f in fam_b(fam, x, t0):
            q = k < n - 1
            k, d, f = k[q].astype(np.int64), d[q].astype(np.int8), f[q]
            yield name, k, d, (x["o"][k + 1] - f) / x["o"][k + 1]
        return
    it = fam_clock(n) if fam == "CLOCK" else fam_a(fam, tf, x, y)
    for name, k, d in it:
        k = k.astype(np.int64) if fam == "CLOCK" else (k.astype(np.int64) + 1) * tf - 1
        q = k < n - 1
        yield name, k[q], np.asarray(d, np.int8)[q], np.zeros(int(q.sum()))


TASKS = [(f, t) for f in FAMS for t in ((1,) if f in B_FAMS + ("CLOCK",) else TFS)]


# ---------------------------------------------------------------- 決済の表と、1つの設定の成績
@nb.njit(cache=True)
def tab_sltp(o, h, l, u, sl, tp, side):
    """i 分の始値で入った時の、値動き（向きを付けた割合）と、次に入れるまでの分"""
    n = len(o)
    R = np.zeros(n, np.float32)
    D = np.full(n, MAXH, np.uint8)
    for i in range(1, n - MAXH):
        e, q = o[i], u[i - 1]
        s = e * (1 - side * sl * q)
        t = e * (1 + side * tp * q) if tp > 0 else side * np.inf
        px = 0.0
        for j in range(i, i + MAXH):
            if side > 0:
                if j > i and o[j] <= s:
                    px = o[j]
                elif l[j] <= s:
                    px = s
                elif h[j] >= t:
                    px = t
            else:
                if j > i and o[j] >= s:
                    px = o[j]
                elif h[j] >= s:
                    px = s
                elif l[j] <= t:
                    px = t
            if px > 0:
                D[i] = j - i + 1
                break
        if px == 0:
            px = o[i + MAXH]
        R[i] = side * (px / e - 1)
    return R, D


@nb.njit(cache=True)
def tab_time(o, H):
    R = np.zeros(len(o), np.float32)
    for i in range(len(o) - H):
        R[i] = o[i + H] / o[i] - 1
    return R


@nb.njit(cache=True)
def acc(idx, dr, adj, flip, RL, RS, DL, DS, H, u, thr, w, can, mon, cost, delay, out):
    """1つの設定を通しで行う。out＝[費用の前のR, 量（費用1あたりのR）, 回数, 勝ちの合計, 負けの合計, 勝ちの回数]×月"""
    free = 0
    for k in range(len(idx)):
        i = idx[k] + 1 + delay
        if i < free or i >= len(can) or not can[i] or u[idx[k]] < thr:
            continue
        s = dr[k] * flip
        if H > 0:
            r, d = (RL[i] if s > 0 else (RS[i] if len(RS) > 1 else -RL[i])), H
        elif s > 0:
            r, d = RL[i], DL[i]
        else:
            r, d = RS[i], DS[i]
        g = (r + s * adj[k]) * w[i]
        m = mon[i]
        out[0, m] += g
        out[1, m] += w[i]
        out[2, m] += 1
        q = g - cost * w[i]
        if q > 0:
            out[3, m] += q
            out[5, m] += 1
        else:
            out[4, m] -= q
        free = i + d


def tables(x):
    T = [(tab_time(x["o"], H), None, None, None, H) for H in TIMES]
    for sl, tp in SLTP:
        a, b = tab_sltp(x["o"], x["h"], x["l"], x["u"], sl, tp, 1), tab_sltp(x["o"], x["h"], x["l"], x["u"], sl, tp, -1)
        T.append((a[0], b[0], a[1], b[1], 0))
    return T


Z32, Z8 = np.zeros(1, np.float32), np.zeros(1, np.uint8)


def settings(x, T, k, d, adj, delay=0):
    """1つの合図の、決済×絞り×向きの成績（[決済, 絞り, 向き, 6, 月]）"""
    out = np.zeros((NX, NG, NF, 6, NM))
    for e, (RL, RS, DL, DS, H) in enumerate(T):
        for g, m in enumerate(GATES):
            for f, s in enumerate(FLIPS):
                acc(k, d, adj, s, RL, Z32 if RS is None else RS, Z8 if DL is None else DL, Z8 if DS is None else DS,
                    H, x["u"], m * x["cost"], x["w"], x["can"], x["mon"], x["cost"], delay, out[e, g, f])
    return out


G = {}


def setup(coins=COINS):
    for a in coins:
        G[a] = base(load(a), a)
    for a in coins:
        G[a]["T"] = tables(G[a])


def work(job):
    a, fam, tf, delay, shift = job
    x, y = G[a], G[COINS[1 - COINS.index(a)]]
    names, res, ev = [], [], []
    n = len(x["o"])
    for name, k, d, adj in signals(fam, tf, x, y):
        if shift:                              # でたらめ：合図を shift 日ずらす（時刻とまとまり方は同じ）
            k = (k + shift * DAY) % n
            q = np.argsort(k, kind="stable")
            k, d, adj = k[q], d[q], np.zeros(len(k))
        dl = 0 if fam in B_FAMS else delay
        res.append(settings(x, x["T"], k, d, adj, dl).astype(np.float32))
        names.append(name)
        ev.append(len(k))
    return job, names, np.stack(res), ev


def compute(delay=0, shift=0, pool=None):
    jobs = [(a, f, t, delay, shift) for a in COINS for f, t in TASKS]
    order = sorted(jobs, key=lambda j: (j[2] != 1, j[1] in B_FAMS))      # 重い1分足から
    got = {}
    it = pool.imap_unordered(work, order) if pool else map(work, order)
    for job, names, res, ev in it:
        got[job[:3]] = names, res, ev
    meta, R = [], {a: [] for a in COINS}
    for f, t in TASKS:
        names, _, ev = got[("BTC", f, t)]
        for i, nm in enumerate(names):
            meta.append((f, t, nm, ev[i], got[("ETH", f, t)][2][i]))
        for a in COINS:
            R[a].append(got[(a, f, t)][1])
    return meta, {a: np.concatenate(R[a]) for a in COINS}


def pool3():
    return get_context("fork").Pool(4)


# ---------------------------------------------------------------- 選び直し
def st_rows(x, dd=1):
    s = x.std(-1, ddof=dd)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, x.mean(-1) / s * np.sqrt(12), 0.0)


def stab(x):
    return float(st_rows(np.asarray(x, float)[None])[0])


def pick(net, cnt, K, groups):
    """毎年1月に、前の月までの成績で上位 K 個。groups＝{名前: 設定の番号}。戻り値 {名前: [(始まりの月, 番号の並び), …]}"""
    out = {g: [] for g in groups}
    for b in range(M1, NM, 12):
        tr = net[:, M0:b]
        sc = np.where((cnt[:, M0:b].sum(1) / ((b - M0) / 12) >= MINCNT) & (tr.mean(1) > 0), st_rows(tr), -np.inf)
        for g, ix in groups.items():
            s = sc[ix]
            k = np.argsort(-s, kind="stable")[:K]
            out[g].append((b, ix[k[np.isfinite(s[k])]]))
    return out


def follow(net, pk):
    x = np.zeros(NM - M1)
    for b, ix in pk:
        e = min(b + 12, NM)
        if len(ix):
            x[b - M1:e - M1] = net[ix, b:e].mean(0)
    return x


def halves(x):
    return stab(x), stab(x[24:60]), stab(x[60:])


def maxdd(x):
    """月ごとの合計で見た最大の落ち込み（資金に対する%、1R＝0.5%）"""
    c = np.r_[0.0, np.cumsum(x)] * 0.5
    return float((np.maximum.accumulate(c) - c).max())


def groups_of(meta):
    """なかま → 設定の番号（合図×決済×絞り×向き を1列に並べた時の番号）"""
    per = NX * NG * NF
    fam = np.repeat([FAMS_KEY[m[0]] for m in meta], per)
    g = {f: np.flatnonzero(fam == i) for i, f in enumerate(FAMS)}
    g["全部"] = np.arange(len(fam))
    return g


FAMS_KEY = {f: i for i, f in enumerate(FAMS)}


def label(meta, i):
    per = NX * NG * NF
    f, t, nm, _, _ = meta[i // per]
    e, g, s = np.unravel_index(i % per, (NX, NG, NF))
    return f"{FAMS[f]}（{'' if f in B_FAMS + ('CLOCK',) else f'{t}分足・'}{nm}）{'そのまま' if s == 0 else '逆の向き'}・{EXITS[e]}" + (f"・値幅が費用の{GATES[g]}倍以上" if g else "")


def parts(R, coins, mult=1.0, slip=0.0, c=None):
    """費用を引いた月ごとの成績と回数。mult＝費用の倍率、slip＝片道のすべり、c＝費用を直接決める時"""
    net = cnt = 0
    for a in coins:
        q = R[a].reshape(-1, 6, NM)
        net = net + q[:, 0] - ((COST[a] if c is None else c) * mult + 2 * slip) * q[:, 1]
        cnt = cnt + q[:, 2]
    return np.asarray(net, float), np.asarray(cnt, float)


def writer(name, rows, dst=None):
    p = os.path.join(dst or OUT, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("書いた", name, len(rows), "行", flush=True)


def r4(v, n=4):
    return "" if v is None or not np.isfinite(v) else round(float(v), n)


# ---------------------------------------------------------------- 確かめ
def nv_ema(x, n):
    y = [x[0]]
    for q in x[1:]:
        y.append(y[-1] + 2 / (n + 1) * (q - y[-1]))
    return y


def nv_rsi(c, n):
    up = sum(max(c[i] - c[i - 1], 0) for i in range(1, n + 1)) / n
    dn = sum(max(c[i - 1] - c[i], 0) for i in range(1, n + 1)) / n
    for i in range(n + 1, len(c)):
        up = (up * (n - 1) + max(c[i] - c[i - 1], 0)) / n
        dn = (dn * (n - 1) + max(c[i - 1] - c[i], 0)) / n
    return 50.0 if up + dn == 0 else 100 * up / (up + dn)


def nv_z(c, n, day):
    lc = np.log(c)
    r = [lc[i] - lc[i - 1] for i in range(1, len(lc))]
    r = r[-day - n:-n]
    return (lc[-1] - lc[-1 - n]) / (np.std(r, ddof=1) * n ** 0.5)


def nv_break(h, l, c, n):
    return 1 if c[-1] > max(h[-n - 1:-1]) else (-1 if c[-1] < min(l[-n - 1:-1]) else 0)


def nv_band(c, k):
    s = c[-20:]
    m, sd = sum(s) / 20, (sum((q - sum(s) / 20) ** 2 for q in s) / 20) ** 0.5
    return m + k * sd, m - k * sd, sd / m


def nv_state(fam, nm, tf, b, e, x1):
    """最後の足の時点での状態（1・-1・0）。渡された足（最後の足まで）だけを使う素朴な計算"""
    o, h, l, c, v = (b[k] for k in "ohlcv")
    day = DAY // tf
    num = [float(q) for q in "".join(ch if ch.isdigit() or ch == "." else " " for ch in nm).split()]
    if fam == "SPIKE":
        z = nv_z(c, int(num[0]), day)
        return 1 if z >= num[1] else (-1 if z <= -num[1] else 0)
    if fam == "BREAK":
        return nv_break(h, l, c, int(num[0]))
    if fam == "VOLBRK":
        return nv_break(h, l, c, int(num[0])) if v[-1] >= num[1] * np.mean(v[-day - 1:-1]) else 0
    if fam == "EMAX":
        return int(np.sign(nv_ema(c, num[0])[-1] - nv_ema(c, num[1])[-1]))
    if fam == "PULL":
        p, q, r = (nv_ema(c, k)[-1] for k in num)
        return 1 if p > q > r and l[-1] <= q and c[-1] > p else (-1 if p < q < r and h[-1] >= q and c[-1] < p else 0)
    if fam == "MACD":
        m = [p - q for p, q in zip(nv_ema(c, num[0]), nv_ema(c, num[1]))]
        return int(np.sign(m[-1] - nv_ema(m, num[2])[-1])), m[-1]
    if fam == "SQZ":
        up, dn, wd = nv_band(c[:-1], 2)
        aw = np.mean([nv_band(c[:len(c) - 1 - j], 2)[2] for j in range(day)])
        return 0 if not wd < num[0] * aw else (1 if c[-1] > up else (-1 if c[-1] < dn else 0))
    if fam == "BOLL":
        up, dn, _ = nv_band(c, num[0])
        return 1 if c[-1] > up else (-1 if c[-1] < dn else 0)
    if fam == "RSI":
        r = nv_rsi(c, int(num[0]))
        return 1 if r > num[2] else (-1 if r < num[1] else 0)
    if fam == "STO":
        n = int(num[0])

        def pk(j):
            z = len(c) - j
            hi, lo = max(h[z - n:z]), min(l[z - n:z])
            return 100 * (c[z - 1] - lo) / (hi - lo) if hi > lo else 50.0
        k = [np.mean([pk(j + i) for i in range(3)]) for j in range(4)]
        d, d1 = np.mean(k[:3]), np.mean(k[1:])
        return 1 if k[0] > d and k[1] <= d1 and d < 20 else (-1 if k[0] < d and k[1] >= d1 and d > 80 else 0)
    if fam == "VWAP":
        t = len(c) - 1
        s = t // day * day
        tp = [(h[i] + l[i] + c[i]) / 3 for i in range(s, t + 1)]
        w = v[s:t + 1]
        vw = sum(p * q for p, q in zip(tp, w)) / sum(w)
        if nm == "抜けた":
            return int(np.sign(c[-1] - vw))
        sd = max(sum(q * p * p for p, q in zip(tp, w)) / sum(w) - vw * vw, 0) ** 0.5
        if (t % day) * tf < 60 or sd <= 0:
            return 0
        return 1 if c[-1] > vw + num[0] * sd else (-1 if c[-1] < vw - num[0] * sd else 0)
    if fam == "HA":
        ho, col = None, []
        for i in range(len(c)):
            hc = (o[i] + h[i] + l[i] + c[i]) / 4
            ho = o[i] if ho is None else (ho + pc) / 2
            pc = hc
            col.append(int(np.sign(hc - ho)))
        j, m = len(col) - 2, 0
        while j >= 0 and col[j] == -col[-1] and col[-1] != 0:
            j, m = j - 1, m + 1
        return col[-1] if m >= num[0] else 0
    if fam == "ICHI":
        def mid(n, back):
            z = len(c) - back
            return (max(h[z - n:z]) + min(l[z - n:z])) / 2
        s1, s2 = (mid(9, 26) + mid(26, 26)) / 2, mid(52, 26)
        side = 1 if c[-1] > max(s1, s2) else (-1 if c[-1] < min(s1, s2) else 0)
        return side if nm == "雲抜け" else (int(np.sign(mid(9, 0) - mid(26, 0))), side)
    if fam == "RUN":
        n = int(num[0])
        s = [int(np.sign(c[-j] - o[-j])) for j in range(1, n + 2)]
        return s[0] if s[0] != 0 and all(q == s[0] for q in s[:n]) and s[n] != s[0] else 0
    if fam == "FLOW":
        n = int(num[0])

        def f(j):
            z = len(c) - j
            q = sum(v[z - n:z])
            return (2 * sum(b["b"][z - n:z]) - q) / q if q > 0 else 0.0
        past = [f(j) for j in range(1, day + 1)]
        z = (f(0) - np.mean(past)) / np.std(past, ddof=1)
        return 1 if z >= num[1] else (-1 if z <= -num[1] else 0)
    if fam == "LEAD":
        z, zo = nv_z(c, int(num[0]), day), nv_z(e["c"], int(num[0]), day)
        return 1 if zo >= num[1] and z < 0.5 * zo else (-1 if zo <= -num[1] and z > 0.5 * zo else 0)
    if fam == "CANDLE":
        rg = h[-1] - l[-1]
        lo, hi = l[-1] == min(l[-20:]), h[-1] == max(h[-20:])
        if nm == "長いひげ":
            return 1 if lo and rg > 0 and min(o[-1], c[-1]) - l[-1] >= 2 / 3 * rg else (-1 if hi and rg > 0 and h[-1] - max(o[-1], c[-1]) >= 2 / 3 * rg else 0)
        lo, hi = min(l[-2:]) <= min(l[-20:]), max(h[-2:]) >= max(h[-20:])
        if c[-1] > o[-1] and c[-2] < o[-2] and c[-1] >= o[-2] and o[-1] <= c[-2] and lo:
            return 1
        return -1 if c[-1] < o[-1] and c[-2] > o[-2] and c[-1] <= o[-2] and o[-1] >= c[-2] and hi else 0
    if fam == "MTF":
        up = int(num[0])
        m = len(c) * tf // up
        cu = [x1["c"][(j + 1) * up - 1] for j in range(m)]
        t = np.sign(cu[-1] - nv_ema(cu, 20)[-1])
        r = nv_rsi(c, 14)
        return 1 if t > 0 and r < num[1] else (-1 if t < 0 and r > num[2] else 0)
    raise KeyError(fam)


def nv_event(fam, nm, tf, b, e, x1):
    """最後の足で合図が出たか。1本前までの足でも同じ計算をして、変わり目かどうかを見る"""
    def upto(j):
        return ({k: q[:len(q) - j] for k, q in b.items()}, {k: q[:len(q) - j] for k, q in e.items()}, {k: q[:len(q) - j * tf] for k, q in x1.items()})
    s0 = nv_state(fam, nm, tf, *upto(0))
    if fam in ("STO", "HA", "RUN"):
        s1 = nv_state(fam, nm, tf, *upto(1)) if fam == "STO" else 0
        return s0 if s0 != s1 else 0
    if fam in ("EMAX", "MACD") or (fam, nm) in (("VWAP", "抜けた"), ("ICHI", "転換線と基準線")):
        def sg(q):
            return q[0] if isinstance(q, tuple) else q
        j, s1 = 1, 0
        while s1 == 0:                       # ちょうど 0 の足は飛ばす
            s1 = sg(nv_state(fam, nm, tf, *upto(j)))
            j += 1
        if sg(s0) == 0 or sg(s0) == s1:
            return 0
        if fam == "MACD" and "ゼロ線" in nm and s0[1] * s0[0] >= 0:
            return 0
        if fam == "ICHI" and s0[1] != s0[0]:
            return 0
        if fam == "VWAP" and ((len(b["c"]) - 1) % (DAY // tf)) * tf < 60:
            return 0
        return sg(s0)
    s1 = nv_state(fam, nm, tf, *upto(1))
    if "戻る" in nm:
        return -s1 if s1 != 0 and s0 == 0 else 0
    return s0 if s0 != 0 and s0 != s1 else 0


def nv_flips(fam, nm, b):
    """パラボリック・スーパートレンドを、別の書き方で最初から計算した向きの変わり目"""
    h, l, c = b["h"], b["l"], b["c"]
    out = {}
    if nm == "パラボリック":
        d, ep, s, af = 1, h[0], l[0], 0.02
        for i in range(1, len(c)):
            s = s + af * (ep - s)
            prev = range(max(i - 2, 0), i)
            s = min([s] + [l[j] for j in prev]) if d > 0 else max([s] + [h[j] for j in prev])
            if (l[i] < s) if d > 0 else (h[i] > s):
                d, s, ep, af = -d, ep, (l[i] if d > 0 else h[i]), 0.02
                out[i] = d
            else:
                ne = max(ep, h[i]) if d > 0 else min(ep, l[i])
                if ne != ep:
                    ep, af = ne, min(af + 0.02, 0.2)
        return out
    m = float(nm[-1])
    atr, d, U, L = h[0] - l[0], 1, None, None
    for i in range(len(c)):
        if i:
            atr = (atr * 9 + max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))) / 10
        bu, bl = (h[i] + l[i]) / 2 + m * atr, (h[i] + l[i]) / 2 - m * atr
        U = bu if U is None or c[i - 1] > U else min(U, bu)
        L = bl if L is None or c[i - 1] < L else max(L, bl)
        if d > 0 and c[i] < L or d < 0 and c[i] > U:
            d = -d
            out[i] = d
    return out


def nv_lines_b(fam, nm, x, day0):
    """合図 B を、1分ずつたどる素朴な計算で出す {分: (向き, 入る値段)}"""
    o, h, l, c = (x[k].tolist() for k in "ohlc")
    n, out = len(o), {}
    if fam == "HILO":
        m = int(nm[:-2]) * 60
        lu = ld = -10 ** 9
        for t in range(m, n):
            hi, lo = max(h[t - m:t]), min(l[t - m:t])
            up, dn = h[t] > hi, l[t] < lo
            if up and not dn and t - lu >= 30:
                out[t] = 1, max(hi, o[t])
            if dn and not up and t - ld >= 30:
                out[t] = -1, min(lo, o[t])
            lu, ld = t if up else lu, t if dn else ld
        return out
    if fam == "OPENR":
        city, ln = nm.split("・")
        ln = int(ln[:-1])
        tz, hh, mm = {"東京": ("Asia/Tokyo", 9, 0), "ロンドン": ("Europe/London", 8, 0), "ニューヨーク": ("America/New_York", 9, 30)}[city]
        rng = None
        for t in range(n):
            loc = (day0 + pd.Timedelta(minutes=t)).tz_localize("UTC").tz_convert(tz)
            k = loc.hour * 60 + loc.minute - hh * 60 - mm
            if k == 0:
                rng = [h[t], l[t], t] if loc.dayofweek < 5 else None
            elif rng and k > 0:
                q = t - rng[2]
                if q < ln:
                    rng[0], rng[1] = max(rng[0], h[t]), min(rng[1], l[t])
                elif q < ln + 120:
                    up, dn = h[t] > rng[0], l[t] < rng[1]
                    if up != dn:
                        out[t] = (1, max(rng[0], o[t])) if up else (-1, min(rng[1], o[t]))
                    if up or dn:
                        rng = None
        return {t: q for t, q in out.items()}
    if fam in ("PDHL", "ATRB"):
        off = 0 if nm.startswith("9時") else 720
        nd = (n - off) // DAY
        S = [off + d * DAY for d in range(nd)]
        dh, dl, dc = [max(h[s:s + DAY]) for s in S], [min(l[s:s + DAY]) for s in S], [c[s + DAY - 1] for s in S]
        for d in range(1, nd):
            if fam == "PDHL":
                up, dn = dh[d - 1], dl[d - 1]
            else:
                if d < 15:
                    continue
                k = float(nm.split("・")[1][:-1])
                atr = sum(max(dh[j], dc[j - 1]) - min(dl[j], dc[j - 1]) for j in range(d - 14, d)) / 14
                up, dn = o[S[d]] + k * atr, o[S[d]] - k * atr
            hu, hd = o[S[d]] > up, o[S[d]] < dn
            for t in range(S[d], S[d] + DAY):
                a, b = not hu and h[t] > up, not hd and l[t] < dn
                if a and b:
                    break
                if a:
                    out[t], hu = (1, max(up, o[t])), True
                if b:
                    out[t], hd = (-1, min(dn, o[t])), True
        return out
    if fam == "ROUND":
        g = float(nm[1:-4]) / 100
        seen, old = {}, None
        for t in range(DAY, n):
            d = t // DAY
            ref = c[d * DAY - 1] * g
            st = min((m * 10.0 ** e for e in range(-3, 6) for m in (1, 2, 5)), key=lambda q: abs(np.log(q / ref)))
            if st != old:
                seen, old = {}, st
            p = c[t - 1]
            iu, idn = int(np.floor(p / st)) + 1, int(np.ceil(p / st)) - 1
            a, b = h[t] > iu * st, l[t] < idn * st
            if a and not b and t - seen.get(iu, -10 ** 9) >= 60:
                out[t] = 1, max(iu * st, o[t])
            if b and not a and t - seen.get(idn, -10 ** 9) >= 60:
                out[t] = -1, min(idn * st, o[t])
            if a:
                seen[iu] = t
            if b:
                seen[idn] = t
        return out


def nv_trades(x, k, d, adj, ex, gate, flip, cost, delay=0):
    """1回ずつ足をたどって、月ごとの [費用の前, 量, 回数, 勝ち, 負け, 勝ちの回数] を出す"""
    o, h, l, c = x["o"], x["h"], x["l"], x["c"]
    out, free = {}, 0
    for t, s, ad in zip(k.tolist(), d.tolist(), adj.tolist()):
        i = t + 1 + delay
        if i < free or i < WARM or i + MAXH + 2 >= len(o) or not (x["ok"][i] and x["ok"][i - 1]):
            continue
        u5 = np.mean([max(h[j - 4:j + 1].max(), c[j - 5]) - min(l[j - 4:j + 1].min(), c[j - 5]) for j in range(t - 239, t + 1)]) / c[t]
        if u5 < gate * cost:
            continue
        ub = u5 if delay == 0 else np.mean([max(h[j - 4:j + 1].max(), c[j - 5]) - min(l[j - 4:j + 1].min(), c[j - 5]) for j in range(i - 240, i)]) / c[i - 1]
        s *= flip
        e = o[i]
        if ex < len(TIMES):
            px, nxt = o[i + TIMES[ex]], i + TIMES[ex]
        else:
            sl, tp = SLTP[ex - len(TIMES)]
            stop, goal = e - s * sl * ub * e, (e + s * tp * ub * e if tp else None)
            px, nxt = o[i + MAXH], i + MAXH
            for j in range(i, i + MAXH):
                if j > i and (o[j] - stop) * s <= 0:
                    px, nxt = o[j], j + 1
                    break
                if ((l[j] if s > 0 else h[j]) - stop) * s <= 0:
                    px, nxt = stop, j + 1
                    break
                if goal is not None and ((h[j] if s > 0 else l[j]) - goal) * s >= 0:
                    px, nxt = goal, j + 1
                    break
        dd = i // DAY
        tr = []
        for q in range(dd - 14, dd):
            z = slice(q * DAY, q * DAY + DAY)
            pc = c[q * DAY - 1]
            tr.append(max(h[z].max(), pc) - min(l[z].min(), pc))
        w = e / np.mean(tr)
        g = (s * (px / e - 1) + s * ad) * w
        q = out.setdefault(int(x["mon"][i]), np.zeros(6))
        net = g - cost * w
        q += [g, w, 1, max(net, 0), max(-net, 0), net > 0]
        free = nxt
    return out


def chk_sig(job):
    a, fam, tf = job
    rng = np.random.default_rng(FAMS_KEY[fam] * 10 + tf)
    nd = {1: 5, 5: 20, 15: 48}[tf]
    d0 = int(rng.integers(400, 3300))
    A = {q: cut(load(q), d0 * DAY, (d0 + nd) * DAY) for q in COINS}
    x, y = A[a], A[COINS[1 - COINS.index(a)]]
    b, e = bars(x, tf), bars(y, tf)
    bad = tot = hit = 0
    lowest = DAY // tf + (DAY // tf if fam == "SQZ" else 0) + 90
    last = len(b["c"]) - 1                      # 窓の最後の足は、次の足がないので道具は入らない。比べる所から外す
    for nm, k, d, _ in signals(fam, tf, x, y):
        j = (k + 1) // tf - 1
        E = dict(zip(j.tolist(), d.tolist()))
        if fam == "TREND":
            F = {t: q for t, q in nv_flips(fam, nm, b).items() if t < last}
            bad += int(F != E)
            tot += len(F)
            hit += len(F)
            continue
        if fam == "FALSE":
            continue
        j = j[j >= lowest]
        some = rng.choice(j, min(len(j), 12), replace=False).tolist() if len(j) else []
        near = [q + 1 for q in some if q + 1 < last]
        other = rng.integers(lowest, last, 12).tolist()
        for t in some + near + other:
            v = nv_event(fam, nm, tf, {q: z[:t + 1].tolist() for q, z in b.items()}, {q: z[:t + 1].tolist() for q, z in e.items()}, {"c": x["c"][:(t + 1) * tf]})
            bad += v != E.get(t, 0)
            tot += 1
            hit += v != 0
    if fam == "FALSE":
        for nm, k, d, _ in signals(fam, tf, x, y):
            n = int(nm[:-1])
            E = dict(zip(((k + 1) // tf - 1).tolist(), d.tolist()))
            h, l, c = b["h"].tolist(), b["l"].tolist(), b["c"].tolist()
            s = [0] * n + [nv_break(h[:t + 1], l[:t + 1], c[:t + 1], n) for t in range(n, len(c))]
            F, live = {}, None
            for t in range(n, last):
                if live and t - live[0] <= 3 and (c[t] - live[2]) * live[1] < 0:
                    F[t] = -live[1]
                    live = None
                if s[t] and s[t] != s[t - 1]:
                    live = t, s[t], (max(h[t - n:t]) if s[t] > 0 else min(l[t - n:t]))
            bad += int(F != E)
            tot += len(F)
            hit += len(F)
    return f"{a} {fam} {tf}分", tot, hit, bad


def chk_b(job):
    a, fam = job
    d0 = {"OPENR": 560, "HILO": 1500, "PDHL": 2000, "ATRB": 2600, "ROUND": 3000}[fam]
    nd = 12 if fam == "HILO" else 40
    x = cut(load(a), d0 * DAY, (d0 + nd) * DAY)
    day0 = pd.Timestamp(START) + pd.Timedelta(days=d0)
    bad = tot = 0
    for nm, k, d, adj in signals(fam, 1, x, None, np.datetime64(day0, "m")):
        F = nv_lines_b(fam, nm, x, day0)
        lo = {"HILO": 1440}.get(fam, 0)
        E = {t: (s, x["o"][t + 1] * (1 - q)) for t, s, q in zip(k.tolist(), d.tolist(), adj.tolist()) if t >= lo}
        F = {t: q for t, q in F.items() if lo <= t < len(x["o"]) - 1}
        if fam == "OPENR":                      # 窓の終わりにかかる日は、道具の側では数えない
            F = {t: q for t, q in F.items() if t < (nd - 1) * DAY}
            E = {t: q for t, q in E.items() if t < (nd - 1) * DAY}
        bad += int(set(E) != set(F)) + sum(E[t][0] != F[t][0] or abs(E[t][1] / F[t][1] - 1) > 1e-9 for t in set(E) & set(F))
        tot += len(F)
    return f"{a} {fam}", tot, tot, bad


def check():
    t0 = time.time()
    with pool3() as p:
        rs = p.map(chk_sig, [(a, f, t) for f, t in TASKS if f not in B_FAMS + ("CLOCK",) for a in COINS], chunksize=1)
        rb = p.map(chk_b, [(a, f) for f in B_FAMS for a in COINS], chunksize=1)
    for r in rs + rb:
        if r[3]:
            print("  合わない", r)
    print(f"合図：A は{len(rs)}組・{sum(r[1] for r in rs):,}か所（うち合図あり{sum(r[2] for r in rs):,}）で不一致{sum(r[3] for r in rs)}、"
          f"B は{len(rb)}組・{sum(r[1] for r in rb):,}個で不一致{sum(r[3] for r in rb)}　{time.time() - t0:.0f}秒", flush=True)
    # 取引：150日の窓で、でたらめに選んだ設定を1回ずつたどる
    rng = np.random.default_rng(7)
    worst, ntr = 0.0, 0
    for a in COINS:
        s = 1700 if a == "BTC" else 900
        A = {q: base(cut(load(q), s * DAY, (s + 60) * DAY), q) for q in COINS}
        x, y = A[a], A[COINS[1 - COINS.index(a)]]
        T = tables(x)
        for z in range(14):
            f, t = TASKS[int(rng.integers(len(TASKS)))]
            sg = list(signals(f, t, x, y))
            nm, k, d, adj = sg[int(rng.integers(len(sg)))]
            e, g, v, dl = int(rng.integers(NX)), int(rng.integers(NG)), int(rng.integers(NF)), int(rng.integers(2))
            m = settings(x, T, k, d, adj, dl)[e, g, v]
            q = nv_trades(x, k, d, adj, e, GATES[g], FLIPS[v], COST[a], dl)
            nv = np.zeros((6, NM))
            for mo, r in q.items():
                nv[:, mo] = r
            worst = max(worst, float(np.abs(m - nv).max()))
            ntr += int(nv[2].sum())
    print(f"取引：28通り・{ntr:,}回で、月ごとの合計の差は最大{worst:.1e}　{time.time() - t0:.0f}秒", flush=True)
    # 選び直し：でたらめな成績で、1年ずつ選ぶ素朴な計算と比べる
    net, cnt = rng.normal(0.0, 1, (400, NM)), rng.integers(0, 12, (400, NM)).astype(float)
    gr = {"a": np.arange(0, 150), "b": np.arange(150, 400), "全部": np.arange(400)}
    ng = 0
    for K in KS:
        pk = pick(net, cnt, K, gr)
        for g, ix in gr.items():
            y = []
            for yr in range(2019, 2027):
                b = (yr - 2017) * 12
                sc = []
                for i in ix.tolist():
                    q = net[i, 8:b]
                    if cnt[i, 8:b].sum() / (len(q) / 12) >= 50 and q.mean() > 0:
                        sc.append((-q.mean() / q.std(ddof=1), i))
                top = [i for _, i in sorted(sc)[:K]]
                y += [net[top, m].mean() if top else 0.0 for m in range(b, min(b + 12, 119))]
            ng += np.abs(np.array(y) - follow(net, pk[g])).max() > 1e-12
    print(f"選び直し：9通りで不一致{ng}")
    print("費用", COST, "　設定の数（銘柄ごと）", sum(len(list(signals(f, t, A['BTC'], A['ETH']))) for f, t in TASKS) * NX * NG * NF)


# ---------------------------------------------------------------- 動きの大きさと費用
def wall():
    rows = []
    for a in COINS:
        x = load(a)
        o = x["o"]
        yr = (START + np.arange(len(o))).astype("datetime64[Y]").astype(int) + 1970
        for H in (1, 3, 5, 10, 15, 30, 60, 240):
            r = np.abs(o[H:] / o[:-H] - 1)
            for y0, y1, nm in [(y, y, str(y)) for y in range(2018, 2027)] + [(2019, 2026, "2019年から")]:
                q = r[(yr[:-H] >= y0) & (yr[:-H] <= y1)]
                m = q.mean()
                rows.append(dict(銘柄=a, 期間=nm, 持つ分=H, 動きの平均パーセント=r4(m * 100), 動きの真ん中パーセント=r4(np.median(q) * 100), 費用の何倍=r4(m / COST[a], 2),
                                 要る勝率=r4(min(0.5 + COST[a] / (2 * m), 9.99) * 100, 1), 費用を超える動きの割合=r4((q > COST[a]).mean() * 100, 1)))
    writer("wall.csv", rows)


# ---------------------------------------------------------------- 全部の設定
def run(delays=(0, 1)):
    t0 = time.time()
    setup()
    print(f"表 {time.time() - t0:.0f}秒", flush=True)
    with pool3() as p:
        for dl in delays:
            meta, R = compute(dl, 0, p)
            np.savez(os.path.join(DST, f"run{dl}.npz"), meta=np.array(meta, dtype=object), **R)
            print(f"遅れ{dl}分：合図{len(meta)}、設定{len(meta) * NX * NG * NF:,}×2銘柄、取引{sum(float(R[a][..., 2, :].sum()) for a in COINS):,.0f}回　{time.time() - t0:.0f}秒", flush=True)


def loadrun(dl=0):
    z = np.load(os.path.join(DST, f"run{dl}.npz"), allow_pickle=True)
    return [tuple(m) for m in z["meta"]], {a: z[a] for a in COINS}


def rank():
    meta, R = loadrun(0)
    _, D1 = loadrun(1)
    gr = groups_of(meta)
    rows, picks, months = [], [], []
    for sn, coins in SETS.items():
        net, cnt = parts(R, coins)
        x2, _ = parts(R, coins, mult=2)
        s2, _ = parts(R, coins, slip=0.0002)
        s5, _ = parts(R, coins, slip=0.0005)
        d1, _ = parts(D1, coins)
        g0, _ = parts(R, coins, c=0.0)
        Q = {j: sum(R[a].reshape(-1, 6, NM)[:, j] for a in coins) for j in (1, 3, 4, 5)}
        for K in KS:
            pk = pick(net, cnt, K, gr)
            for g, p in pk.items():
                x = follow(net, p)
                a, b, c = halves(x)
                n = follow(cnt, p) * 1.0
                gs, un = follow(g0, p), follow(Q[1], p)
                win, los, wc = follow(Q[3], p), follow(Q[4], p), follow(Q[5], p)
                st2 = stab(follow(x2, p))
                mk = "★" if a >= 1 and b >= 0.5 and c >= 0.5 and st2 >= 0.5 else ("△" if a >= 0.5 and st2 >= 0 else "×")
                rows.append(dict(なかま=g, 名前=FAMS.get(g, "全部の中から選ぶ"), 銘柄=sn, 選ぶ数=K, 判定=mk, 安定度_2019年から=r4(a), 前半_2021から23=r4(b), 後半_2024から26=r4(c),
                                 費用2倍=r4(st2), 一分遅れ=r4(stab(follow(d1, p))), すべり002=r4(stab(follow(s2, p))), すべり005=r4(stab(follow(s5, p))),
                                 費用の前の安定度=r4(stab(gs)), 年の増え方パーセント=r4(x.mean() * 12 * 0.5, 2), 最大の落ち込みパーセント=r4(maxdd(x), 2),
                                 PF=r4(win.sum() / los.sum() if los.sum() > 0 else np.nan, 3), 勝率=r4(100 * wc.sum() / n.sum() if n.sum() else np.nan, 1),
                                 年の取引回数=r4(n.sum() / (len(x) / 12), 0), 一回の動き_費用の前パーセント=r4(100 * gs.sum() / un.sum() if un.sum() else np.nan),
                                 休んだ年=sum(len(ix) == 0 for _, ix in p)))
                months.append(dict(なかま=g, 銘柄=sn, 選ぶ数=K, **{f"{2017 + (M1 + i) // 12}-{(M1 + i) % 12 + 1:02d}": r4(v) for i, v in enumerate(x)}))
                if K <= 3:
                    for b0, ix in p:
                        for j, i in enumerate(ix.tolist()):
                            e = min(b0 + 12, NM)
                            picks.append(dict(なかま=g, 銘柄=sn, 選ぶ数=K, 年=2017 + b0 // 12, 順位=j + 1, 設定=label(meta, i), 選んだ時の安定度=r4(stab(net[i, M0:b0]), 2),
                                              その年のR=r4(net[i, b0:e].sum(), 2), その年の回数=r4(cnt[i, b0:e].sum(), 0)))
    rows.sort(key=lambda r: -r["安定度_2019年から"])
    writer("ranking.csv", rows)
    writer("picks.csv", picks)
    writer("months.csv", months)
    # 費用の壁：往復の費用を変えて、同じ選び直しをする
    lv = (0.0, 0.0001, 0.0002, 0.0003, 0.0004, 0.0005348, 0.0008, 0.00107, 0.0017136)
    wr = []
    for sn, coins in SETS.items():
        for c in lv:
            net, cnt = parts(R, coins, c=c)
            x2, _ = parts(R, coins, c=2 * c)
            for K in KS:
                pk = pick(net, cnt, K, gr)
                for g, p in pk.items():
                    a, b, h = halves(follow(net, p))
                    s2 = stab(follow(x2, p))
                    wr.append(dict(なかま=g, 銘柄=sn, 選ぶ数=K, 往復の費用パーセント=round(c * 100, 4), 安定度_2019年から=r4(a), 前半_2021から23=r4(b), 後半_2024から26=r4(h), 費用2倍=r4(s2),
                                   判定="★" if a >= 1 and b >= 0.5 and h >= 0.5 and s2 >= 0.5 else ("△" if a >= 0.5 and s2 >= 0 else "×")))
    writer("cost_levels.csv", wr)
    # 1つずつの設定（選び直しなし、2019年から）で、費用を引いて残ったものの数
    al = []
    for a in COINS:
        net, cnt = parts(R, (a,))
        g0, _ = parts(R, (a,), c=0.0)
        n = cnt[:, M1:].sum(1)
        use = n / ((NM - M1) / 12) >= MINCNT
        s, s0 = st_rows(net[:, M1:]), st_rows(g0[:, M1:])
        un = R[a].reshape(-1, 6, NM)[:, 1, M1:].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            per = g0[:, M1:].sum(1) / un * 100
        per2 = np.where(use, per, -np.inf)
        for g, ix in gr.items():
            i = ix[np.argmax(per2[ix])]
            al.append(dict(銘柄=a, なかま=g, 設定の数=int(use[ix].sum()), 費用の前でプラス=int((g0[ix][:, M1:].sum(1)[use[ix]] > 0).sum()), 費用の後でプラス=int((net[ix][:, M1:].sum(1)[use[ix]] > 0).sum()),
                           費用の後で安定度05以上=int((s[ix][use[ix]] >= 0.5).sum()), 安定度1以上=int((s[ix][use[ix]] >= 1).sum()),
                           一番大きい一回の動きパーセント=r4(per[i]), その設定=label(meta, i), その回数_年=r4(n[i] / ((NM - M1) / 12), 0), その安定度_費用の後=r4(s[i], 2), その安定度_費用の前=r4(s0[i], 2)))
    writer("all_settings.csv", al)


def fakes(n):
    t0 = time.time()
    meta, R = loadrun(0)
    gr = groups_of(meta)
    setup()
    nd = len(G["BTC"]["o"]) // DAY
    rng = np.random.default_rng(20261222)
    got = {}
    p = os.path.join(DST, "fakes.npz")
    with pool3() as pool:
        for z in range(n):
            _, Rz = compute(0, int(rng.integers(60, nd - 60)), pool)
            for sn, coins in SETS.items():
                net, cnt = parts(Rz, coins)
                x2, _ = parts(Rz, coins, mult=2)
                for K in KS:
                    for g, pk in pick(net, cnt, K, gr).items():
                        a, b, c = halves(follow(net, pk))
                        got.setdefault((g, sn, K), []).append((a, b, c, stab(follow(x2, pk))))
            if z % 10 == 0:
                print(z, f"{time.time() - t0:.0f}秒", flush=True)
                np.savez(p, keys=np.array(list(got), dtype=object), v=np.array([got[k] for k in got]))
    np.savez(p, keys=np.array(list(got), dtype=object), v=np.array([got[k] for k in got]))
    rows = []
    for (g, sn, K), v in got.items():
        v = np.array(v)
        s = (v[:, 0] >= 1) & (v[:, 1] >= 0.5) & (v[:, 2] >= 0.5) & (v[:, 3] >= 0.5)
        rows.append(dict(なかま=g, 銘柄=sn, 選ぶ数=K, 回数=len(v), 真ん中=r4(np.median(v[:, 0])), 上から5パーセント=r4(np.quantile(v[:, 0], 0.95)), 一番上=r4(v[:, 0].max()), 星になった数=int(s.sum())))
    writer("fakes.csv", rows)


@nb.njit(cache=True)
def nb_hold(idx, dr, adj, o, can, day, i0, hs):
    """240分以上あけた合図だけで、合図のあと hs 分の平均の伸び（向きを付けた割合）と、日ごとにまとめた誤差"""
    n = len(hs)
    s, q, dsum = np.zeros(n), np.zeros(n), np.zeros(n)
    free, cnt, cur = i0, 0, -1
    for k in range(len(idx)):
        i = idx[k] + 1
        if i < free or i + 240 >= len(o) or not can[i]:
            continue
        if day[i] != cur:
            q += dsum * dsum
            dsum[:] = 0
            cur = day[i]
        for j in range(n):
            r = dr[k] * (o[i + hs[j]] / o[i] - 1 + adj[k])
            s[j] += r
            dsum[j] += r
        cnt += 1
        free = i + 240
    q += dsum * dsum
    return cnt, s, q


def hold():
    meta = []
    hs = np.array([1, 3, 5, 10, 15, 30, 60, 120, 240])
    for a in COINS:
        G[a] = base(load(a), a)
    i0 = int(np.datetime64("2019-01-01T00:00", "m").astype(np.int64) - START.astype(np.int64))
    for a in COINS:
        x, y = G[a], G[COINS[1 - COINS.index(a)]]
        day = np.arange(len(x["o"])) // DAY
        for f, t in TASKS:
            for nm, k, d, adj in signals(f, t, x, y):
                c, s, q = nb_hold(k, d, adj, x["o"], x["can"], day, i0, hs)
                if c < 30:
                    continue
                r = dict(銘柄=a, なかま=f, 足=t, 合図=nm, 年の回数=r4(c / (95 / 12), 0))
                for j, H in enumerate(hs):
                    r[f"{H}分"] = r4(100 * s[j] / c)
                for H in (15, 60, 240):
                    j = int(np.flatnonzero(hs == H)[0])
                    r[f"{H}分のt値"] = r4(s[j] / np.sqrt(q[j]), 2)
                meta.append(r)
    writer("hold.csv", meta)


# ---------------------------------------------------------------- 機械学習の上限（計画の3番）
def feats(x, y):
    """5分足ごとの特徴（その足の確定までの値だけ）と、次の15分・60分の動き（普段の揺れで割る）"""
    b, e = bars(x, 5), bars(y, 5)
    o, h, l, c, v = b["o"], b["h"], b["l"], b["c"], b["v"]
    n, day = len(c), 288
    F = {}
    for m in (1, 3, 6, 12, 24, 48, 96, 288):
        F[f"動き{m}"] = zmove(b, m, day)
    for m in (1, 3, 6, 12, 48):
        F[f"相手の動き{m}"] = zmove(e, m, day)
    for m in (1, 3, 12):
        F[f"差{m}"] = F[f"動き{m}"] - F[f"相手の動き{m}"]
    av = rmean(v, day)
    with np.errstate(invalid="ignore", divide="ignore"):
        for m in (1, 3, 12):
            F[f"出来高{m}"] = np.log((rmean(v, m) if m > 1 else v) / av)
        for m in (1, 3, 12, 48):
            sv = pd.Series(v).rolling(m).sum().to_numpy()
            F[f"成行{m}"] = (2 * pd.Series(b["b"]).rolling(m).sum().to_numpy() - sv) / sv
        for m in (14, 2):
            F[f"RSI{m}"] = rsi(c, m)
        for m in (20, 288, 2016):
            lo, hi = rmin(l, m), rmax(h, m)
            F[f"位置{m}"] = (c - lo) / (hi - lo)
        r1 = np.r_[0.0, np.diff(np.log(c))]
        s12, s1, s7 = rstd(r1, 12), rstd(r1, day), rstd(r1, 2016)
        F["揺れ短"], F["揺れ長"], F["揺れ"] = np.log(s12 / s1), np.log(s1 / s7), np.log(s1)
        F["終値の位置"], F["実体"] = (c - l) / (h - l), (c - o) / (h - l)
        dd = np.arange(n) // day
        tp = (h + l + c) / 3
        cv, c1 = (pd.Series(q).groupby(dd).cumsum().to_numpy() for q in (v, v * tp))
        F["VWAP"] = np.log(c / (c1 / cv)) / s1
        mid, sd = rmean(c, 20), rstd(c, 20, 0)
        F["ボリンジャー"] = (c - mid) / sd
    k = np.arange(n)
    F["時刻s"], F["時刻c"] = np.sin(2 * np.pi * (k % day) / day), np.cos(2 * np.pi * (k % day) / day)
    F["分"], F["曜日"] = (k % 12).astype(float), ((k // day + 4) % 7).astype(float)
    X = np.column_stack([np.where(np.isfinite(q), q, np.nan) for q in F.values()]).astype(np.float32)
    t1 = (k + 1) * 5                      # 入る分
    Y = {}
    for H in (15, 60):
        q = np.full(n, np.nan)
        g = t1 + H < len(x["o"])
        q[g] = x["o"][t1[g] + H] / x["o"][t1[g]] - 1
        Y[H] = q
    ok = np.zeros(n, bool)
    g = t1 < len(x["o"])
    ok[g] = x["can"][t1[g]]
    return list(F), X, Y, s1, ok, t1


def ml():
    from sklearn.ensemble import HistGradientBoostingRegressor
    t0 = time.time()
    for a in COINS:
        G[a] = base(load(a), a)
    D = {a: feats(G[a], G[COINS[1 - COINS.index(a)]]) for a in COINS}
    yr = {a: (START + D[a][5]).astype("datetime64[Y]").astype(int) + 1970 for a in COINS}
    rows, top = [], []
    print("特徴", len(D["BTC"][0]), f"{time.time() - t0:.0f}秒", flush=True)
    for H in (15, 60):
        sq = np.sqrt(H / 5)
        P = {a: np.full(len(D[a][1]), np.nan) for a in COINS}
        for y in range(2019, 2027):
            XX, YY = [], []
            for a in COINS:
                _, X, Y, s1, ok, _ = D[a]
                q = ok & (yr[a] < y) & np.isfinite(Y[H]) & np.isfinite(s1)
                q &= np.arange(len(q)) < np.flatnonzero(yr[a] >= y)[0] - H // 5 - 1      # 次の年にかかる答えは学びに使わない
                i = np.flatnonzero(q)[::3]
                XX.append(X[i])
                YY.append(np.clip(Y[H][i] / (s1[i] * sq), -6, 6))
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=10.0,
                                              early_stopping=False, random_state=0).fit(np.concatenate(XX), np.concatenate(YY))
            for a in COINS:
                _, X, _, s1, _, _ = D[a]
                q = yr[a] == y
                P[a][q] = m.predict(X[q]) * s1[q] * sq
            print(H, y, sum(map(len, XX)), f"{time.time() - t0:.0f}秒", flush=True)
        for a in COINS:
            _, _, Y, _, ok, t1 = D[a]
            q = ok & np.isfinite(P[a]) & np.isfinite(Y[H]) & (yr[a] >= 2019)
            p, r = P[a][q], Y[H][q]
            hit = np.sign(p) * r
            od = np.argsort(-np.abs(p))
            for f in (1.0, 0.1, 0.01, 0.001):
                k = od[:int(len(od) * f)]
                top.append(dict(銘柄=a, 持つ分=H, 自信の強い順=f"上位{f * 100:g}%", 合図の数=len(k), 当たった割合=r4(100 * (hit[k] > 0).mean(), 2), 平均の動きパーセント=r4(100 * hit[k].mean()),
                                予想の平均パーセント=r4(100 * np.abs(p[k]).mean()), 費用パーセント=r4(100 * COST[a])))
        mo = {}
        for a in COINS:
            _, _, Y, _, ok, t1 = D[a]
            x = G[a]
            for mult in (0.5, 1.0, 1.5, 2.0):
                k = np.flatnonzero(ok & (np.abs(P[a]) >= mult * COST[a]))
                idx, dr = t1[k] - 1, np.sign(P[a][k]).astype(np.int8)
                out = np.zeros((6, NM))
                acc(idx, dr, np.zeros(len(idx)), 1, tab_time(x["o"], H), Z32, Z8, Z8, H, x["u"], 0.0, x["w"], x["can"], x["mon"], COST[a], 0, out)
                mo[(a, mult)] = out
        for sn, coins in SETS.items():
            for mult in (0.5, 1.0, 1.5, 2.0):
                o = {a: mo[(a, mult)][:, M1:] for a in coins}
                net = {c: sum(o[a][0] - c * COST[a] * o[a][1] for a in coins) for c in (0, 1, 2)}
                n = sum(o[a][2].sum() for a in coins)
                a_, b_, c_ = halves(net[1])
                rows.append(dict(銘柄=sn, 持つ分=H, 入る線=f"予想が費用の{mult}倍以上", 安定度_2019年から=r4(a_), 前半_2021から23=r4(b_), 後半_2024から26=r4(c_), 費用2倍=r4(stab(net[2])), 費用の前の安定度=r4(stab(net[0])),
                                 年の増え方パーセント=r4(net[1].mean() * 6, 2), 年の取引回数=r4(n / (95 / 12), 0),
                                 一回の動き_費用の前パーセント=r4(100 * sum(o[a][0].sum() for a in coins) / max(sum(o[a][1].sum() for a in coins), 1e-9))))
    writer("ml.csv", rows)
    writer("ml_top.csv", top)


# ---------------------------------------------------------------- 後から足した確かめ：線に触れてから何秒で利益が消えるか
NDAYS = (1, 2, 3, 5, 10, 20)
DELAYS = ("線の値段ちょうど", "触れた秒の終わり", 1, 2, 3, 5, 10, 30)


def day_lines(x, off, n):
    """過去 n 日（off 分区切り）の高値・安値に、その日に初めて触れた分・向き・約定の値段"""
    do, dh, dl, _, _ = days_atr(x, off)
    st = off + np.arange(len(do)) * DAY
    k, d, f = nb_lines(x["o"], x["h"], x["l"], st, lag(rmax(dh, n)), lag(rmin(dl, n)))
    q = k < len(x["o"]) - MAXH - 2
    return k[q], d[q].astype(np.int8), f[q]


def lines():
    for a in COINS:
        x = load(a)
        t = np.unique(np.concatenate([day_lines(x, off, n)[0] for off in (0, 720) for n in NDAYS]))
        np.save(os.path.join(DST, f"ev_{a}.npy"), t + START.astype(np.int64))
        print(a, "線に触れた分", len(t))


def touch(x, S, k, d, f):
    """1秒足で触れた秒を探し、遅れごとの約定の値段を返す（[合図, 遅れ]、見つからない時は nan）"""
    P = np.full((len(k), len(DELAYS)), np.nan)
    sec = np.full(len(k), -1)
    for i, (t, s, p) in enumerate(zip(k.tolist(), d.tolist(), f.tolist())):
        q = S.get(t + int(START.astype(np.int64)))
        if q is None:
            continue
        hit = np.flatnonzero(q[:60, 1] >= p) if s > 0 else np.flatnonzero(q[:60, 2] <= p)
        if not len(hit):
            continue
        j = int(hit[0])
        sec[i] = j
        P[i, 0], P[i, 1] = p, q[j, 3]
        for m, g in enumerate(DELAYS[2:]):
            P[i, 2 + m] = q[j + g, 0]
    return P, sec


def sec():
    t0 = time.time()
    setup()
    slip, R, meta, mis = [], {}, [], {}
    for a in COINS:
        x = G[a]
        z = np.load(os.path.join(DST, f"s1_{a}.npz"))
        S = dict(zip(z["t"].tolist(), z["x"]))
        T0 = int(START.astype(np.int64))
        m = np.array([[abs(q[:60, 1].max() / x["h"][t - T0] - 1), abs(q[:60, 2].min() / x["l"][t - T0] - 1)] for t, q in S.items()])
        mis[a] = int((m.max(1) > 1e-9).sum()), len(m)
        for off, nm in ((0, "9時"), (720, "21時")):
            for n in NDAYS:
                k, d, f = day_lines(x, off, n)
                P, se = touch(x, S, k, d, f)
                w = x["can"][k + 1] & (x["mon"][k] >= M1) & np.isfinite(P).all(1)
                e, s = x["o"][k + 1], d
                r = dict(銘柄=a, 線=f"過去{n}日", 区切り=nm, 年の回数=r4(w.sum() / (95 / 12), 0))
                for j, g in enumerate(DELAYS):
                    r[f"すべり_{g if isinstance(g, str) else f'{g}秒後'}"] = r4(100 * np.mean((s * (P[:, j] / f - 1))[w]))
                for j, g in enumerate(DELAYS):
                    r[f"残り60分_{g if isinstance(g, str) else f'{g}秒後'}"] = r4(100 * np.mean((s * (x["o"][k + 1 + 60] - P[:, j]) / P[:, j])[w]))
                    r[f"残り5分_{g if isinstance(g, str) else f'{g}秒後'}"] = r4(100 * np.mean((s * (x["o"][k + 1 + 5] - P[:, j]) / P[:, j])[w]))
                sl1 = (s * (P[:, 2] / f - 1))[w]
                r["1秒後のすべりの真ん中"], r["1秒後のすべりの上から1割"] = r4(100 * np.median(sl1)), r4(100 * np.quantile(sl1, 0.9))
                slip.append(r)
                for j, g in enumerate(DELAYS):
                    q = np.isfinite(P[:, j])
                    R[(a, nm, n, j)] = settings(x, x["T"], k[q].astype(np.int64), d[q], ((e - P[:, j]) / e)[q])
        print(a, "1秒足と1分足の高値・安値が合わない所", mis[a], f"{time.time() - t0:.0f}秒", flush=True)
    writer("sec_slip.csv", slip)
    rows, pk_rows = [], []
    keys = [(nm, n) for nm in ("9時", "21時") for n in NDAYS]
    per = NX * NG * NF
    for j, g in enumerate(DELAYS):
        A = {a: np.stack([R[(a, nm, n, j)] for nm, n in keys]).reshape(-1, 6, NM) for a in COINS}
        gr = {"前の日だけ": np.concatenate([np.arange(per) + i * per for i, (nm, n) in enumerate(keys) if n == 1]), "過去1〜20日": np.arange(len(keys) * per)}
        for sn, coins in SETS.items():
            net, cnt = parts(A, coins)
            x2, _ = parts(A, coins, mult=2)
            g0, _ = parts(A, coins, c=0.0)
            un = sum(A[a][:, 1] for a in coins)
            for K in KS:
                for gn, p in pick(net, cnt, K, gr).items():
                    x = follow(net, p)
                    a_, b_, c_ = halves(x)
                    s2 = stab(follow(x2, p))
                    rows.append(dict(線=gn, 銘柄=sn, 選ぶ数=K, 約定=g if isinstance(g, str) else f"{g}秒後", 判定="★" if a_ >= 1 and b_ >= 0.5 and c_ >= 0.5 and s2 >= 0.5 else ("△" if a_ >= 0.5 and s2 >= 0 else "×"),
                                     安定度_2019年から=r4(a_), 前半_2021から23=r4(b_), 後半_2024から26=r4(c_), 費用2倍=r4(s2), 年の増え方パーセント=r4(x.mean() * 6, 2), 年の取引回数=r4(follow(cnt, p).sum() / (95 / 12), 0),
                                     一回の動き_費用の前パーセント=r4(100 * follow(g0, p).sum() / max(follow(un, p).sum(), 1e-9)), 休んだ年=sum(len(ix) == 0 for _, ix in p)))
                    if K == 1:
                        for b0, ix in p:
                            for i in ix.tolist():
                                (nm, n), (e, h, s) = keys[i // per], np.unravel_index(i % per, (NX, NG, NF))
                                pk_rows.append(dict(線=gn, 銘柄=sn, 約定=g if isinstance(g, str) else f"{g}秒後", 年=2017 + b0 // 12, 設定=f"過去{n}日・{nm}区切り・{'抜けた向き' if s == 0 else '逆の向き'}・{EXITS[e]}" + (f"・値幅が費用の{GATES[h]}倍以上" if h else "")))
    writer("sec_rank.csv", rows)
    writer("sec_picks.csv", pk_rows)
    # 往復の費用を変えて同じ選び直しをする（線ちょうどと、1秒後の約定）
    cr = []
    for j, g in ((0, "線の値段ちょうど"), (2, "1秒後")):
        A = {a: np.stack([R[(a, nm, n, j)] for nm, n in keys]).reshape(-1, 6, NM) for a in COINS}
        gr = {"前の日だけ": np.concatenate([np.arange(per) + i * per for i, (nm, n) in enumerate(keys) if n == 1]), "過去1〜20日": np.arange(len(keys) * per)}
        for sn, coins in SETS.items():
            for c in (0.0001, 0.0002, 0.0003, 0.0004, 0.0005348):
                net, cnt = parts(A, coins, c=c)
                x2, _ = parts(A, coins, c=2 * c)
                for K in KS:
                    for gn, p in pick(net, cnt, K, gr).items():
                        a_, b_, c_ = halves(follow(net, p))
                        s2 = stab(follow(x2, p))
                        cr.append(dict(線=gn, 銘柄=sn, 選ぶ数=K, 約定=g, 往復の費用パーセント=round(c * 100, 4), 判定="★" if a_ >= 1 and b_ >= 0.5 and c_ >= 0.5 and s2 >= 0.5 else ("△" if a_ >= 0.5 and s2 >= 0 else "×"),
                                       安定度_2019年から=r4(a_), 前半_2021から23=r4(b_), 後半_2024から26=r4(c_), 費用2倍=r4(s2)))
    writer("sec_cost.csv", cr)


# ---------------------------------------------------------------- 後から足した確かめ：同じ合図を長く持つ
HL = (60, 120, 240, 480, 720)
RATE = {"BTC": 0.25, "ETH": 0.35}                     # 買いのスワップ（年、360日割り）。売りは0
FRI3 = (1, 1, 1, 1, 3, 0, 0)                          # ニューヨーク17時をまたいだ日の曜日ごとの晩の数
SLIPB = 0.0003                                        # 合図 B は、線ちょうどではなく1秒後の約定（平均のすべり）とみなす


def nights(n):
    """1分ごとの、その分までに過ぎた晩の合計"""
    v = np.zeros(n)
    for d in pd.date_range(pd.Timestamp(START), periods=n // DAY, freq="D"):
        t = pd.Timestamp(d.strftime("%Y-%m-%d ") + "17:00").tz_localize(ZoneInfo("America/New_York")).tz_convert("UTC").tz_localize(None)
        j = int((t - pd.Timestamp(START)) / pd.Timedelta(minutes=1))
        if 0 <= j < n:
            v[j] += FRI3[d.dayofweek]
    return np.cumsum(v)


def setup_long():
    for a in COINS:
        x = G[a] = base(load(a), a)
        n = len(x["o"])
        v = nights(n)
        x["can"] = x["can"].copy()
        x["can"][n - max(HL) - 2:] = False
        x["TL"] = []
        for H in HL:
            r = tab_time(x["o"], H)
            sw = np.zeros(n)
            sw[:n - H] = (v[H:] - v[:n - H]) * RATE[a] / 360     # 入った分のあとから出る分まで（出る分ちょうども数える）
            x["TL"].append(((r - sw).astype(np.float32), -r, H))


def work_long(job):
    a, fam, tf, delay = job
    x, y = G[a], G[COINS[1 - COINS.index(a)]]
    names, res = [], []
    for name, k, d, adj in signals(fam, tf, x, y):
        out = np.zeros((len(HL), NG, NF, 6, NM))
        for e, (RL, RS, H) in enumerate(x["TL"]):
            for g, m in enumerate(GATES):
                for f, s in enumerate(FLIPS):
                    acc(k, d, adj, s, RL, RS, Z8, Z8, H, x["u"], m * x["cost"], x["w"], x["can"], x["mon"], x["cost"], 0 if fam in B_FAMS else delay, out[e, g, f])
        res.append(out.astype(np.float32))
        names.append(name)
    return job, names, np.stack(res)


def long():
    t0 = time.time()
    setup_long()
    R, meta = {}, []
    with pool3() as p:
        for dl in (0, 1):
            got = {j[:3]: (n, r) for j, n, r in p.imap_unordered(work_long, [(a, f, t, dl) for a in COINS for f, t in TASKS])}
            for a in COINS:
                R[a, dl] = np.concatenate([got[(a, f, t)][1] for f, t in TASKS])
    meta = [(f, t, nm) for f, t in TASKS for nm in got[("BTC", f, t)][0]]
    print(f"計算 {time.time() - t0:.0f}秒", flush=True)
    nS, per = len(meta), NG * NF
    fam = np.repeat([FAMS_KEY[m[0]] for m in meta], per)
    ex = np.repeat([SLIPB if m[0] in B_FAMS else 0.0 for m in meta], per)[:, None]
    gr = {f: np.flatnonzero(fam == i) for i, f in enumerate(FAMS)}
    gr["全部"] = np.arange(len(fam))
    rows, picks = [], []
    for e, H in enumerate(HL):
        for sn, coins in SETS.items():
            def pt(dl, mult=1.0, slip=0.0, zero=False):
                net = cnt = 0
                for a in coins:
                    q = R[a, dl][:, e].reshape(nS * per, 6, NM)
                    net = net + q[:, 0] - (0 if zero else (COST[a] + ex) * mult + 2 * slip) * q[:, 1]
                    cnt = cnt + q[:, 2]
                return np.asarray(net, float), np.asarray(cnt, float)
            net, cnt = pt(0)
            x2, s2, d1, g0 = pt(0, 2.0)[0], pt(0, 1.0, 0.0002)[0], pt(1)[0], pt(0, zero=True)[0]
            un = sum(R[a, 0][:, e].reshape(nS * per, 6, NM)[:, 1] for a in coins)
            for K in KS:
                for g, p in pick(net, cnt, K, gr).items():
                    x = follow(net, p)
                    a_, b_, c_ = halves(x)
                    q2 = stab(follow(x2, p))
                    rows.append(dict(持つ分=H, なかま=g, 名前=FAMS.get(g, "全部の中から選ぶ"), 銘柄=sn, 選ぶ数=K, 判定="★" if a_ >= 1 and b_ >= 0.5 and c_ >= 0.5 and q2 >= 0.5 else ("△" if a_ >= 0.5 and q2 >= 0 else "×"),
                                     安定度_2019年から=r4(a_), 前半_2021から23=r4(b_), 後半_2024から26=r4(c_), 費用2倍=r4(q2), 一分遅れ=r4(stab(follow(d1, p))), すべり002=r4(stab(follow(s2, p))),
                                     年の増え方パーセント=r4(x.mean() * 6, 2), 最大の落ち込みパーセント=r4(maxdd(x), 2), 年の取引回数=r4(follow(cnt, p).sum() / (95 / 12), 0),
                                     一回の動き_費用の前パーセント=r4(100 * follow(g0, p).sum() / max(follow(un, p).sum(), 1e-9))))
                    if K == 1:
                        for b0, ix in p:
                            for i in ix.tolist():
                                f, t, nm = meta[i // per]
                                q, s = np.unravel_index(i % per, (NG, NF))
                                picks.append(dict(持つ分=H, なかま=g, 銘柄=sn, 年=2017 + b0 // 12, 設定=f"{FAMS[f]}（{'' if f in B_FAMS + ('CLOCK',) else f'{t}分足・'}{nm}）{'そのまま' if s == 0 else '逆の向き'}" + (f"・値幅が費用の{GATES[q]}倍以上" if q else "")))
    writer("long.csv", rows)
    writer("long_picks.csv", picks)
    r = pd.DataFrame(rows)
    writer("long_sum.csv", [dict(持つ分=H, 星=int((q["判定"] == "★").sum()), 三角=int((q["判定"] == "△").sum()), ばつ=int((q["判定"] == "×").sum()), 安定度の真ん中=r4(q["安定度_2019年から"].median(), 3),
                                 安定度がプラスの行=int((q["安定度_2019年から"] > 0).sum()), 行=len(q)) for H, q in r.groupby("持つ分")])


def check2():
    """足した部品の確かめ：長い日数の線（素朴に1分ずつ）、1秒足で触れた秒と約定の値段（素朴に1秒ずつ）、特徴（先の足を渡さなくても同じ値か）"""
    rng = np.random.default_rng(11)
    bad = tot = 0
    for a in COINS:
        x = cut(load(a), 1300 * DAY, 1345 * DAY)
        o, h, l = (x[q].tolist() for q in "ohl")
        for off in (0, 720):
            for n in NDAYS:
                E = {t: (s, f) for t, s, f in zip(*[q.tolist() for q in day_lines(x, off, n)])}
                F = {}
                for d in range(n, (len(o) - off) // DAY):
                    s = off + d * DAY
                    up, dn = max(h[s - n * DAY:s]), min(l[s - n * DAY:s])
                    hu, hd = o[s] > up, o[s] < dn
                    for t in range(s, s + DAY):
                        p, q = not hu and h[t] > up, not hd and l[t] < dn
                        if p and q:
                            break
                        if p:
                            F[t], hu = (1, max(up, o[t])), True
                        if q:
                            F[t], hd = (-1, min(dn, o[t])), True
                F = {t: q for t, q in F.items() if t < len(o) - MAXH - 2}
                bad += int(E != F)
                tot += len(F)
    print(f"長い日数の線：24通り・{tot:,}個で不一致{bad}")
    bad = tot = 0
    for a in COINS:
        p = os.path.join(DST, f"s1_{a}.npz")
        if not os.path.exists(p):
            print("1秒足がまだない", a)
            continue
        x = load(a)
        z = np.load(p)
        S = dict(zip(z["t"].tolist(), z["x"]))
        k, d, f = day_lines(x, 720, 3)
        i = np.sort(rng.choice(len(k), 200, replace=False))
        P, sec_ = touch(x, S, k[i], d[i], f[i])
        for t, s, v, g, w in zip(k[i].tolist(), d[i].tolist(), f[i].tolist(), P, sec_.tolist()):
            r = S[t + int(START.astype(np.int64))].tolist()
            j = next((j for j in range(60) if (r[j][1] >= v if s > 0 else r[j][2] <= v)), None)
            y = [v, r[j][3]] + [r[j + m][0] for m in (1, 2, 3, 5, 10, 30)] if j is not None else [np.nan] * 8
            bad += int(not np.array_equal(np.array(y), g, equal_nan=True) or (j if j is not None else -1) != w)
            tot += 1
    print(f"触れた秒と約定の値段：{tot}か所で不一致{bad}")
    v = nights(400 * DAY)                      # 晩の数：1日ずつ、その日のニューヨーク17時を過ぎたかを見る
    bad = 0
    for i, H in zip(rng.integers(0, 399 * DAY - 720, 300).tolist(), rng.choice(HL, 300).tolist()):
        a0, a1 = (pd.Timestamp(START) + pd.Timedelta(minutes=q) for q in (i, i + H))
        c = 0
        for d in pd.date_range(a0.normalize() - pd.Timedelta(days=1), a1.normalize() + pd.Timedelta(days=1)):
            z = pd.Timestamp(d.year, d.month, d.day, 17, tz="America/New_York").tz_convert("UTC").tz_localize(None)
            c += FRI3[d.dayofweek] * (a0 < z <= a1)
        bad += int(c != v[i + H] - v[i])
    print(f"スワップの晩の数：300か所で不一致{bad}")
    A = {q: base(cut(load(q), 2000 * DAY, 2045 * DAY), q) for q in COINS}
    nm, X, _, _, _, t1 = feats(A["BTC"], A["ETH"])
    worst, n = 0.0, 0
    for j in rng.integers(9000, len(X) - 20, 12).tolist():
        e = (j + 1) * 5
        B = {q: {c: v[:e] if isinstance(v, np.ndarray) else v for c, v in A[q].items()} for q in COINS}
        Y = feats(B["BTC"], B["ETH"])[1][-1]
        m = np.isfinite(X[j]) | np.isfinite(Y)
        worst = max(worst, float(np.nanmax(np.abs(X[j] - Y)[m] / (1 + np.abs(Y[m])))))
        n += int((np.isfinite(X[j]) != np.isfinite(Y)).sum())
    print(f"特徴{len(nm)}個：先の足を渡さずに計算した値との差は最大{worst:.1e}、欠けの食い違い{n}")


if __name__ == "__main__":
    cmd = sys.argv[2]
    if cmd == "fakes":
        fakes(int(sys.argv[3]))
    else:
        {"check": check, "wall": wall, "run": run, "rank": rank, "hold": hold, "ml": ml, "lines": lines, "sec": sec, "check2": check2, "long": long}[cmd]()
