#!/usr/bin/env python3
"""スキャルピングの検証に使う1分足を取る（2026-12-22、計画書 research/scalping.md）。

Binance の公開データ（data.binance.vision、月ごとの zip）から1分足を取り、銘柄ごとに1分きざみの抜けのない並びにして .npy で保存する。
列：始値・高値・安値・終値・出来高・約定の回数・成行の買いの出来高。抜けた分は前の終値で埋め、出来高0・印（ok=0）にする。

使い方：python3 -I project/tools/sc_data.py <保存先> BTCUSDT ETHUSDT              現物（2017-08〜2026-11）
       python3 -I project/tools/sc_data.py <保存先> um:XAUUSDT                    無期限先物（2025-12〜2026-11）
       python3 -I project/tools/sc_data.py <保存先> sec                            sc_lab.py lines が書いた分（ev_BTC.npy・ev_ETH.npy）の1秒足を370秒ずつ
"""
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://data.binance.vision/data"
LAST = (2026, 11)
COLS = ("open", "high", "low", "close", "volume", "trades", "takerbuy")


def month(raw, market, sym, y, m):
    """1か月ぶんの zip を取り（あれば取り直さない）、(時刻の分, 値) を返す。まだ上場していない月は None"""
    name = f"{sym}-1m-{y}-{m:02d}.zip"
    p = os.path.join(raw, name)
    if not os.path.exists(p):
        kind = "spot" if market == "spot" else "futures/um"
        for i in range(5):
            try:
                r = requests.get(f"{BASE}/{kind}/monthly/klines/{sym}/1m/{name}", headers=UA, timeout=60)
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                with open(p + ".part", "wb") as f:
                    f.write(r.content)
                os.replace(p + ".part", p)
                break
            except requests.RequestException:
                if i == 4:
                    raise
                time.sleep(2 ** i)
    z = zipfile.ZipFile(p)
    txt = z.read(z.namelist()[0]).decode()
    if txt[:9] == "open_time":
        txt = txt[txt.index("\n") + 1:]
    a = np.loadtxt(io.StringIO(txt), delimiter=",", usecols=(0, 1, 2, 3, 4, 5, 8, 9), ndmin=2)
    t = a[:, 0].astype(np.int64)
    t = np.where(t > 10 ** 14, t // 1000, t) // 60000      # 2025年からの現物はマイクロ秒
    return t, a[:, 1:]


def fetch(dst, spec):
    market, sym = spec.split(":") if ":" in spec else ("spot", spec)
    raw = os.path.join(dst, "raw_" + spec.replace(":", "_"))
    os.makedirs(raw, exist_ok=True)
    ms = [(y, m) for y in range(2017, LAST[0] + 1) for m in range(1, 13) if (2017, 8) <= (y, m) <= LAST]
    with ThreadPoolExecutor(8) as ex:
        got = [g for g in ex.map(lambda q: month(raw, market, sym, *q), ms) if g is not None]
    t, v = np.concatenate([g[0] for g in got]), np.concatenate([g[1] for g in got])
    o = np.argsort(t, kind="stable")
    t, v = t[o], v[o]
    keep = np.r_[True, np.diff(t) > 0]
    dup = int((~keep).sum())
    t, v = t[keep], v[keep]
    n = int(t[-1] - t[0] + 1)
    X = np.zeros((n, 7))
    ok = np.zeros(n, bool)
    X[t - t[0]] = v
    ok[t - t[0]] = True
    last = np.maximum.accumulate(np.where(ok, np.arange(n), 0))
    for j in range(4):
        X[~ok, j] = X[last[~ok], 3]
    out = os.path.join(dst, spec.replace(":", "_"))
    np.save(out + ".npy", X.astype(np.float64))
    np.savez(out + "_meta.npz", t0=t[0], ok=ok)
    gap = np.flatnonzero(np.diff(t) > 1)
    print(spec, "本数", n, "始まり", np.datetime64(int(t[0]), "m"), "終わり", np.datetime64(int(t[-1]), "m"), "抜けた分", int((~ok).sum()), "抜けた所", len(gap),
          "一番長い抜け（分）", int(np.diff(t).max() - 1), "重なり", dup, "値のおかしい足", int(((X[:, 1] < X[:, [0, 3]].max(1)) | (X[:, 2] > X[:, [0, 3]].min(1))).sum()), flush=True)


SEC, NSEC = "https://data-api.binance.vision/api/v3/klines", 370


def second(sym, minute, ses):
    """minute（1970年からの分）の始まりから 370 秒の 1 秒足（始値・高値・安値・終値）。取引のない秒は前の終値"""
    for i in range(7):
        try:
            r = ses.get(SEC, params=dict(symbol=sym, interval="1s", startTime=int(minute) * 60000, limit=NSEC), headers=UA, timeout=30)
            if r.status_code in (418, 429):
                time.sleep(float(r.headers.get("Retry-After", 10)) + 1)
                continue
            r.raise_for_status()
            a = np.array([[float(q) for q in k[:5]] for k in r.json()])
            break
        except requests.RequestException:
            if i == 6:
                raise
            time.sleep(2 ** i)
    out = np.full((NSEC, 4), np.nan)
    if len(a):
        j = ((a[:, 0] - int(minute) * 60000) // 1000).astype(int)
        q = (j >= 0) & (j < NSEC)
        out[j[q]] = a[q, 1:]
        c = np.nan
        for k in range(NSEC):
            if np.isnan(out[k, 0]):
                out[k] = c
            c = out[k, 3]
    return out


def seconds(dst):
    t0 = time.time()
    for a in ("BTC", "ETH"):
        ev = np.load(os.path.join(dst, f"ev_{a}.npy"))
        p = os.path.join(dst, f"s1_{a}.npz")
        have = dict(zip(*[np.load(p)[k] for k in ("t", "x")])) if os.path.exists(p) else {}
        todo = [t for t in ev.tolist() if t not in have]
        ses = requests.Session()
        ses.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=8))
        with ThreadPoolExecutor(8) as ex:
            for i, (t, x) in enumerate(zip(todo, ex.map(lambda t: second(a + "USDT", t, ses), todo))):
                have[t] = x
                if i % 2000 == 1999:
                    print(a, i + 1, "/", len(todo), f"{time.time() - t0:.0f}秒", flush=True)
        t = np.array(sorted(have))
        np.savez(p, t=t, x=np.stack([have[q] for q in t.tolist()]))
        print(a, "1秒足", len(t), "か所", f"{time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    if sys.argv[2] == "sec":
        seconds(sys.argv[1])
        sys.exit()
    for s in sys.argv[2:]:
        fetch(sys.argv[1], s)
