#!/usr/bin/env python3
"""金（XAUUSD）のスキャルピングの検証に使うデータを作る（2026-12-23、計画書 research/scalping3.md）。

元のデータは3つ。どれも公開されているもので、取った ZIP や CSV は書き換えない。
  現物   2025年   Dukascopy の金の売値・買値（1回ごと）を集めた公開リポジトリ Touhid-HZ/xauusd-tick-data-2025（MIT）
  先物   2026年   Binance の金の無期限先物 XAUUSDT（1分足は sc_data.py の um:XAUUSDT、秒の値段は1回ごとの取引 aggTrades から）
  PAXG  2020年〜 Binance の PAXGUSDT（金1オンスに連動するトークン。1分足は sc_data.py、秒の値段は1秒足）

使い方：python3 -I project/tools/sc5_data.py <先> spot <リポジトリの場所>      週ごとの CSV → 1分足（真ん中の値段）と、1回ごとの値段の並び
       python3 -I project/tools/sc5_data.py <先> secs <名前>                 sc5_lab.py lines が書いた分（ev_<名前>.npy）の、始まりから95秒の1秒足を作る
       python3 -I project/tools/sc5_data.py <先> dk <Dukascopy から直接取った .bi5 の場所>   公開リポジトリと先物を、直接取った日と突き合わせる
"""
import glob
import gzip
import io
import lzma
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numba as nb
import numpy as np

NSEC = 95                             # 触れた分の始まりから取る秒の数（60秒＋30秒遅れまで）
MIN = 60000


@nb.njit(cache=True)
def parse_ticks(b, n):
    """'2025-03-05 00:00:00.192,2914.915,2913.945,…' の並びを、時刻（ミリ秒）・買値・売値（0.001ドル単位）にする。形がおかしい行があれば -行番号 を返す"""
    t = np.empty(n, np.int64)
    p = np.empty((n, 2), np.int32)
    i, k, N = 0, 0, len(b)
    while i < N and b[i] != 10:       # 見出しの行
        i += 1
    i += 1
    dcum = np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])

    def two(j):
        return (b[j] - 48) * 10 + (b[j + 1] - 48)

    while i + 23 < N:
        if b[i + 4] != 45 or b[i + 10] != 32 or b[i + 19] != 46 or b[i + 23] != 44 or k >= n:
            return -k - 1, t, p
        y, m, d = two(i) * 100 + two(i + 2), two(i + 5), two(i + 8)
        leap = 1 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 0
        days = (y - 1970) * 365 + (y - 1969) // 4 + dcum[m - 1] + (leap if m > 2 else 0) + d - 1
        t[k] = ((days * 24 + two(i + 11)) * 60 + two(i + 14)) * 60000 + two(i + 17) * 1000 + (b[i + 20] - 48) * 100 + two(i + 21)
        i += 24
        for q in range(2):
            v, dec = 0, -1
            while b[i] != 44 and b[i] != 10:
                if b[i] == 46:
                    dec = 0
                else:
                    v = v * 10 + (b[i] - 48)
                    if dec >= 0:
                        dec += 1
                i += 1
            dec = max(dec, 0)
            if dec > 3:
                return -k - 1, t, p
            for _ in range(3 - dec):
                v *= 10
            p[k, q] = v
            i += 1
        while i < N and b[i] != 10:   # 数量の2列は使わない
            i += 1
        i += 1
        k += 1
    return k, t, p


@nb.njit(cache=True)
def minute_bars(t, p, m0, n):
    """真ん中の値段の1分足（始値・高値・安値・終値・値の更新の数）と、買値−売値の平均。値のない分は nan"""
    X = np.full((n, 6), np.nan)
    for i in range(len(t)):
        j = t[i] // 60000 - m0
        if j < 0 or j >= n:
            continue
        v = (p[i, 0] + p[i, 1]) * 0.0005
        s = (p[i, 0] - p[i, 1]) * 0.001
        if X[j, 0] != X[j, 0]:
            X[j, 0] = X[j, 1] = X[j, 2] = v
            X[j, 4] = X[j, 5] = 0.0
        X[j, 1], X[j, 2], X[j, 3] = max(X[j, 1], v), min(X[j, 2], v), v
        X[j, 4] += 1
        X[j, 5] += s
    X[:, 5] /= X[:, 4]
    return X


def one_week(a):
    src, dst = a
    raw = gzip.open(src, "rb").read()
    b = np.frombuffer(raw, np.uint8)
    n = int((b == 10).sum())
    k, t, p = parse_ticks(b, n)
    assert k > 0 and k in (n - 1, n), (src, "読めない行", k, n)
    t, p = t[:k], p[:k]
    assert (np.diff(t) >= 0).all() and (p[:, 0] >= p[:, 1]).all() and p.min() > 1_000_000, (src, "並びか値がおかしい")
    w = os.path.basename(src)[9:17]
    np.save(os.path.join(dst, w + "_t.npy"), t)
    np.save(os.path.join(dst, w + "_p.npy"), p)
    return w, k, int(t[0]), int(t[-1])


def spot(dst, repo):
    t0 = time.time()
    out = os.path.join(dst, "spot")
    os.makedirs(out, exist_ok=True)
    f = sorted(glob.glob(os.path.join(repo, "data", "tick", "XAUUSD_2025_w*.csv.gz")))
    with ProcessPoolExecutor(4) as ex:
        W = sorted(ex.map(one_week, [(q, out) for q in f]))
    for a, b in zip(W[:-1], W[1:]):
        assert a[3] <= b[2], ("週の順番がおかしい", a, b)
    m0 = int(np.datetime64("2025-01-01T00:00", "m").astype(np.int64))
    n = 365 * 1440
    X = np.full((n, 6), np.nan)
    for w, *_ in W:
        t, p = np.load(os.path.join(out, w + "_t.npy"), mmap_mode="r"), np.load(os.path.join(out, w + "_p.npy"), mmap_mode="r")
        a, b = int(t[0] // MIN - m0), int(t[-1] // MIN - m0) + 1
        Y = minute_bars(np.asarray(t), np.asarray(p), m0 + a, b - a)
        q = np.isfinite(Y[:, 0])
        assert not np.isfinite(X[a:b][q, 0]).any(), "週が重なっている"
        X[a:b][q] = Y[q]
    ok = np.isfinite(X[:, 0])
    np.savez(os.path.join(dst, "XAU25_1m.npz"), t0=m0, X=X, ok=ok)
    print("週", len(W), "値の更新", f"{sum(w[1] for w in W):,}", "動いた分", f"{int(ok.sum()):,}", "始まり", np.datetime64(W[0][2], "ms"), "終わり", np.datetime64(W[-1][3], "ms"), f"{time.time() - t0:.0f}秒")


# ---------------------------------------------------------------- 秒の値段
@nb.njit(cache=True)
def sec_bars(t, v, m, out):
    """t（ミリ秒）と v（値段）の並びから、分 m[j] の始まりから NSEC 秒の1秒足を out[j] に入れる（取引のない秒は nan のまま）"""
    j0 = 0
    for i in range(len(t)):
        s = t[i] // 1000
        while j0 < len(m) and s >= m[j0] * 60 + out.shape[1]:
            j0 += 1
        j = j0
        while j < len(m) and s >= m[j] * 60:
            k = s - m[j] * 60
            if k < out.shape[1]:
                q = out[j, k]
                if q[0] != q[0]:
                    q[0] = q[1] = q[2] = v[i]
                q[1], q[2], q[3] = max(q[1], v[i]), min(q[2], v[i]), v[i]
            j += 1


@nb.njit(cache=True)
def fill_prev(out):
    """取引のない秒を前の終値で埋める"""
    for j in range(len(out)):
        c = np.nan
        for k in range(out.shape[1]):
            if out[j, k, 0] != out[j, k, 0]:
                out[j, k, :] = c
            c = out[j, k, 3]


@nb.njit(cache=True)
def parse_cols(b, n, ct, cp, nc):
    """カンマ区切りの数字だけの行から、ct 列（整数の時刻）と cp[0], cp[1], … 列（値段）を読む"""
    t = np.empty(n, np.int64)
    p = np.empty((n, len(cp)))
    i, k, N = 0, 0, len(b)
    while i < N:
        if b[i] < 48 or b[i] > 57:    # 見出しの行
            while i < N and b[i] != 10:
                i += 1
            i += 1
            continue
        c = 0
        while c < nc and i < N:
            v, dec, num = 0, -1, True
            while i < N and b[i] != 44 and b[i] != 10:
                if b[i] == 46:
                    dec = 0
                elif 48 <= b[i] <= 57:
                    v = v * 10 + (b[i] - 48)
                    if dec >= 0:
                        dec += 1
                else:
                    num = False
                i += 1
            if c == ct:
                t[k] = v if num else -1
            for q in range(len(cp)):
                if c == cp[q]:
                    p[k, q] = v / 10.0 ** max(dec, 0) if num else np.nan
            end = i >= N or b[i] == 10
            i += 1
            c += 1
            if end:
                break
        k += 1
    return k, t, p


def month_secs(a):
    """1か月の ZIP から、その月に始まる分 m の1秒足を作る"""
    path, kind, m = a
    with zipfile.ZipFile(path) as z:
        b = np.frombuffer(z.read(z.namelist()[0]), np.uint8)
    n = int((b == 10).sum()) + 1
    out = np.full((len(m), NSEC, 4), np.nan)
    if kind == "agg":                 # agg_trade_id, price, quantity, first, last, transact_time, is_buyer_maker
        k, t, p = parse_cols(b, n, 5, np.array([1]), 7)
        t, p = t[:k], p[:k, 0]
        assert (t > 1.6e12).all() and (t < 2e12).all() and np.isfinite(p).all(), path
        if not (np.diff(t) >= 0).all():
            o = np.argsort(t, kind="stable")
            t, p = t[o], p[o]
        sec_bars(t, p, m, out)
    else:                             # open_time, open, high, low, close, volume, …
        k, t, p = parse_cols(b, n, 0, np.array([1, 2, 3, 4, 5]), 12)
        t, p = t[:k], p[:k]
        s = np.where(t > 1e14, t // 1_000_000, t // 1000)
        assert (np.diff(s) > 0).all() and s[0] > 1.5e9 and np.isfinite(p).all(), path
        for j in range(NSEC):
            q = np.searchsorted(s, m * 60 + j)
            h = q < len(s)
            h[h] = (s[q[h]] == m[h] * 60 + j) & (p[q[h], 4] > 0)
            out[h, j] = p[q[h], :4]
    return m, out


def secs(dst, name):
    """ev_<名前>.npy の分（1970年からの分）の1秒足。月の終わりの分は、次の月にまたがる35秒を前の値で埋める"""
    t0 = time.time()
    ev = np.unique(np.load(os.path.join(dst, f"ev_{name}.npy")).astype(np.int64))
    mon = ev.astype("datetime64[m]").astype("datetime64[M]")
    got_m, got_x = [], []
    if name == "XAU25":
        for f in sorted(glob.glob(os.path.join(dst, "spot", "*_t.npy"))):
            t = np.load(f)
            m = ev[(ev >= t[0] // MIN) & (ev <= t[-1] // MIN)]
            if not len(m):
                continue
            p = np.load(f.replace("_t.npy", "_p.npy"))
            out = np.full((len(m), NSEC, 4), np.nan)
            sec_bars(t, (p[:, 0] + p[:, 1]) * 0.0005, m, out)
            got_m.append(m)
            got_x.append(out)
    else:
        jobs = []
        for u in np.unique(mon):
            y = str(u)
            p = (os.path.join(dst, "raw_paxg_1s", f"PAXGUSDT-1s-{y}.zip"), "kline") if name == "PAXG" else (os.path.join(dst, "raw_xau_agg", f"XAUUSDT-aggTrades-{y}.zip"), "agg")
            jobs.append((*p, ev[mon == u]))
        with ProcessPoolExecutor(3) as ex:
            for i, (m, x) in enumerate(ex.map(month_secs, jobs)):
                got_m.append(m)
                got_x.append(x)
                if i % 12 == 11:
                    print(name, i + 1, "/", len(jobs), f"{time.time() - t0:.0f}秒", flush=True)
    m, x = np.concatenate(got_m), np.concatenate(got_x)
    o = np.argsort(m, kind="stable")
    m, x = m[o], x[o]
    fill_prev(x)                      # その分の最初の取引より前の秒は nan のまま（触れたとみなさない）
    np.savez(os.path.join(dst, f"s1_{name}.npz"), t=m, x=x)
    print(name, "1秒足", len(m), "か所、値のない所", int(np.isnan(x[:, :60, 0]).all(1).sum()), f"{time.time() - t0:.0f}秒")


# ---------------------------------------------------------------- 直接取った日との突き合わせ
def dk_day(p):
    raw = lzma.decompress(open(p, "rb").read())
    a = np.frombuffer(raw, dtype=np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")]))
    return a[a["v"] > 0]


def dk(dst, d):
    z = np.load(os.path.join(dst, "XAU25_1m.npz"))
    um, meta = np.load(os.path.join(dst, "..", "sc", "um_XAUUSDT.npy"), mmap_mode="r"), np.load(os.path.join(dst, "..", "sc", "um_XAUUSDT_meta.npz"))
    for f in sorted(glob.glob(os.path.join(d, "XAUUSD_*_BID.bi5"))):
        day = os.path.basename(f)[7:17]
        b = dk_day(f)
        g = f.replace("_BID", "_ASK")
        a = dk_day(g) if os.path.exists(g) else None
        m = int(np.datetime64(day + "T00:00", "m").astype(np.int64)) + (b["t"] // 60).astype(np.int64)
        c = b["c"] / 1000.0
        if day < "2026":              # 1回ごとの値段から売値の1分足を作り直して比べる
            for tf in sorted(glob.glob(os.path.join(dst, "spot", "*_t.npy"))):
                t = np.load(tf, mmap_mode="r")
                if t[0] // MIN <= m[0] and m[-1] <= t[-1] // MIN + 1:
                    p = np.load(tf.replace("_t.npy", "_p.npy"), mmap_mode="r")
                    i, j = np.searchsorted(t, [m[0] * MIN, (m[-1] + 1) * MIN])
                    q = np.asarray(p[i:j])
                    Y = minute_bars(np.asarray(t[i:j]), np.stack([q[:, 1], q[:, 1]], 1), int(m[0]), int(m[-1] - m[0] + 1))[m - m[0]]
                    D = np.stack([np.abs(Y[:, k] - b[n] / 1000.0) for k, n in enumerate("ohlc")], 1)
                    print(day, "直接取った売値の1分足", len(b), "本。集めたデータから作った1分足と", f"ぴったり同じ {100 * np.mean((D < 0.0006).all(1)):.1f}%、一番大きいずれ {np.nanmax(D):.3f} ドル、値のない分 {int(np.isnan(D).any(1).sum())}")
        else:
            i = m - int(meta["t0"])
            f_ = um[i, 3]
            mid = (c + a["c"][np.searchsorted(a["t"], b["t"])] / 1000.0) / 2 if a is not None and np.isin(b["t"], a["t"]).all() else c
            r = f_ / mid - 1
            x, y = np.diff(np.log(f_[::5])), np.diff(np.log(mid[::5]))
            print(day, "先物と現物の1分足", len(b), f"本。値段の差の真ん中 {100 * np.median(r):+.3f}%（幅 {100 * np.quantile(r, 0.05):+.3f}〜{100 * np.quantile(r, 0.95):+.3f}%）、5分の動きの相関 {np.corrcoef(x, y)[0, 1]:.4f}")
        if a is not None and len(a) == len(b):
            s = (a["o"].astype(float) - b["o"]) / b["o"]
            print(day, f"現物の買値−売値 真ん中 {np.median(a['o'].astype(float) - b['o']) / 1000:.2f} ドル（{100 * np.median(s):.4f}%）")


if __name__ == "__main__":
    dst, what = sys.argv[1], sys.argv[2]
    if what == "spot":
        spot(dst, sys.argv[3])
    elif what == "secs":
        for nm in sys.argv[3:]:
            secs(dst, nm)
    elif what == "dk":
        dk(dst, sys.argv[3])
