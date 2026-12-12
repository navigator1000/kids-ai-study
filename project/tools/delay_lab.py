"""注文が遅れた時の値幅ブレイク（9時の回・21時の回・2回）を、毎年選び直す正直な形で確かめる（2026-12-12）。

- 遅れ：区切り（9時・21時）から15分・30分・60分・90分たってから注文を置き、決済も同じだけ遅れる（翌日の同じ時刻の値段）。
- 注文を置く時に、値段がすでに逆指値の先にあったら：
  見送り＝その回は入らない（あとで戻ってきて逆指値に届けば入る）／成行＝その時の値段で入る。
  前の検証（XG03、夜の注文の遅れ）と同じ2つの決め方。
- 遅れはいつも同じだけあるとして、その成績で毎年1月に選び直す。ニセは省く（コスト2倍は入れる）。
- 15分足がそろわない日（90本未満）は遅れなしのまま。

使い方：python3 -I -W ignore project/tools/delay_lab.py <cache>
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import s1_lab as L  # noqa: E402
import two_lab as T  # noqa: E402  （読み込むと L.base を元の形に戻す）

OUT = os.path.join(HERE, "..", "research", "two_sessions")
DELAY = dict(d=0, mode="見送り")   # d：15分の何本分遅れるか
_orig = L.base
_load = T.load
_raw, _cache, _tok = {}, {}, [0]


def q15(cache, a, h, idx):
    """15分足の高値・安値・終値を、区切りの日（行）×15分（列、96本）に並べる。"""
    if a not in _raw:
        d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        _raw[a] = d[~d.index.duplicated()].sort_index()
    d = _raw[a]
    t = d.index - pd.Timedelta(hours=h)
    day = t.floor("D")
    slot = np.asarray((t - day) / pd.Timedelta(minutes=15)).astype(int)
    pos = pd.Index(idx).get_indexer(day)
    ok = pos >= 0
    n = len(idx)
    out = {}
    for x, col in (("H", "high"), ("L", "low"), ("C", "close")):
        m = np.full((n, 96), np.nan)
        m[pos[ok], slot[ok]] = d[col].to_numpy()[ok]
        out[x] = m
    out["full"] = np.isfinite(out["H"]).sum(axis=1) >= 90
    return out


def load_q(cache, coins, h):
    F = _load(cache, coins, h)
    for a in F:
        F[a]["q15"] = q15(cache, a, h, F[a]["idx"])
        _tok[0] += 1
        F[a]["tok"] = _tok[0]   # 下の path の覚え書きの見出し（id は使い回されることがあるので使わない）
    return F


T.load = load_q


def path(f, k, s, d):
    """遅れ d 本の時の、注文を置く時の値段・置いた後に届いたか・遅れた決済の値段（k と向きごとに一度だけ計算する）。"""
    key = (f["tok"], k, s, d)
    if key not in _cache:
        q = f["q15"]
        trig = f["o"] + s * k * f["rng"]
        p0 = q["C"][:, d - 1]
        with np.errstate(invalid="ignore"):
            if s > 0:
                already, post = p0 >= trig, np.nanmax(q["H"][:, d:], axis=1) >= trig
            else:
                already, post = p0 <= trig, np.nanmin(q["L"][:, d:], axis=1) <= trig
        px = np.r_[q["C"][1:, d - 1], np.nan]
        good = q["full"] & np.r_[q["full"][1:], False] & np.isfinite(p0) & np.isfinite(px)
        _cache[key] = (trig, p0, already, post, px, good)
    return _cache[key]


def base_delay(F, a, st, cost, DR, shift=0):
    d, mode = DELAY["d"], DELAY["mode"]
    R0, h0 = _orig(F, a, st, cost, DR, shift)
    if d == 0 or shift:
        return R0, h0
    k, n, s, v, dr, _ = st[:6]
    f, c = F[a], cost[a]
    atr, rng = f["atr"], f["rng"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(f["med"])   # ここから s1_lab.base と同じ絞り込み
        if n:
            ok &= s * DR[1 if dr == "BTC" else 0][(a, n)] > 0
        if v == "静か":
            ok &= f["atrp"] <= f["med"]
        elif v == "荒い":
            ok &= f["atrp"] > f["med"]
        elif v == "静か10":
            ok &= f["rv"] < f["rvmed"]
        elif v == "荒い10":
            ok &= f["rv"] >= f["rvmed"]
        elif v == "静かB10":
            ok &= f["brv"] < f["brvmed"]
        trig, p0, already, post, px, good = path(f, k, s, d)
        if mode == "見送り":
            hit, e = ok & ~already & post, trig
        else:
            hit, e = ok & (already | post), np.where(already, p0, trig)
        R = np.where(hit, (s * (px - e) - c * e - (VB.SWAP / 36500 * e if s > 0 else 0.0)) / atr, 0.0)
    return np.where(good, np.nan_to_num(R), R0), np.where(good, hit, h0)


L.base = base_delay


def main(cache):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    runs = [(0, "見送り")] + [(d, m) for d in (1, 2, 4, 6) for m in ("見送り", "成行")]
    for fam in ("RB", "S1W"):
        for sn, coins in T.SETS.items():
            ST = T.P.family(fam, len(coins))
            for d, m in runs:
                t0 = time.time()
                DELAY.update(d=d, mode=m)
                _cache.clear()
                S = {h: T.Session(cache, coins, h, ST, T.COSTS["見た値"]) for h in (0, 12)}
                for K in (1, 3, 5, 10):
                    W = {h: S[h].walk(K) for h in S}
                    for nm, x, x2 in (("9時だけ", W[0][0], W[0][1]), ("21時だけ", W[12][0], W[12][1]),
                                      ("9時と21時", 0.5 * (W[0][0] + W[12][0]), 0.5 * (W[0][1] + W[12][1]))):
                        rows.append(dict(形=fam, 銘柄=sn, 選ぶ数=K, 回=nm, 遅れ=f"{15 * d}分", 抜けていたら=m if d else "-", **T.stats(x, x2)))
                print(fam, sn, 15 * d, m, f"{time.time() - t0:.0f}秒", flush=True)
    DELAY.update(d=0, mode="見送り")
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "delay.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 1000)
    for (fam, sn, nm), g in D.groupby(["形", "銘柄", "回"], sort=False):
        print(fam, sn, nm)
        print(g.pivot_table(index=["遅れ", "抜けていたら"], columns="選ぶ数", values="安定度", sort=False).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
