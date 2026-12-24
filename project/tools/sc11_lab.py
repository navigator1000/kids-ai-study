#!/usr/bin/env python3
"""暗号資産の急落買いを、株価指数のナスダック100で確かめる（第11部、2026-12-23。計画書 research/index_fall.md）。

使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所。<指数> は h/ に時間足、m/ に1分足、yh/ に先物の5分足が入る場所）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> days  <指数> [市場]   時間足から、1分足を取る日を選ぶ（<指数>/<市場>_list.txt。成績は見ない）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> check <指数> [市場]   道具の確かめ（指数の成績は出さない）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> count <指数> [市場]   合図の回数と、合格の線を通る見込み（成績は見ない）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> run   <指数> [市場]   本番
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> ask   <指数> [市場]   後から足した確かめ：その時の本当の買値と売値で数え直す（<指数>/a に買値の1分足）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> mix   <指数> [市場]   後から足した確かめ：オススメの形・BTC の急落買い・指数の押し目買いと一緒に回した時、0.1ロットの円、2026年12月
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> three <指数>          第13部の判定：3つの指数を同じ大きさ（1R）で一緒に回した時（3つの run の後で。index_fall/three/ に書く）
  python3 -I -W ignore project/tools/sc11_lab.py <暗号> <金> <時間足> <1分足> ratio|six <指数>      第34部（index_fall3.md）：荒れの線の決め方と、6つを一緒に回す判定

決まり：5分足の RSI(14) が25を割った最初の足で、次の1分の始値で買う。直近4時間の「5分間の値幅」の平均が値段の0.25%以上の時だけ。
出口は「値幅の3倍で利確」「5分足の RSI が50に戻る」「4時間」「市場が閉まる」のうち、いちばん早いもの。損切りなし。買いだけ。
"""
import glob
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc10_lab as T10  # noqa: E402
import pandas as pd  # noqa: E402

C, M8, S = T10.C, T10.M8, T10.S
G, DAY, r4 = M8.G, M8.DAY, S.r4
OUT = os.path.join(HERE, "..", "research", "index_fall")
IDX = sys.argv[6] if len(sys.argv) > 6 else "."
NAME = sys.argv[7] if len(sys.argv) > 7 else "NAS100"
S.OUT = OUT if NAME == "NAS100" else os.path.join(OUT, NAME)      # ナスダック100のほかは、市場ごとのフォルダに書く
os.makedirs(S.OUT, exist_ok=True)
SYM = dict(NAS100="USATECHIDXUSD", SP500="USA500IDXUSD", JPN225="JPNIDXJPY", GER40="DEUIDXEUR", UK100="GBRIDXGBP", HK50="HKGIDXHKD")
MK = dict(NAS100=(0.0025, 0.0002), SP500=(0.0016, 0.0002), JPN225=(0.0030, 0.0004), GER40=(0.0020, 0.0002), UK100=(0.0015, 0.0002), HK50=(0.0028, 0.0004))      # 市場ごとの荒れの線と往復の費用。日足の値幅の比から決めた（第13部の計画書 index_fall2.md）
LO, E = 25, M8.NEW                                   # 本筋。出口は第8部で選んだ形のまま（最長240分・損切りなし・利確3倍・RSI50）
GATE, COST = MK[NAME]
GMIN = GATE                                          # 1分足を取る日を選ぶ線（本筋と同じ。これより低い線の表は作らない）
HITX = dict(A=3.5, D={3: 1.34, 4: 1.55, 6: 1.75}, R={2: 16.0, 3: 26.3, 4: 34.0})   # 日を選ぶ線。見終わった暗号資産9銘柄と金の合図3,318回の、端から1%の所
MN = lambda s: int(np.datetime64(s, "m").astype(np.int64))      # noqa: E731
I0 = MN("2019-01-01")


# ---------------------------------------------------------------- 値段
def hours(a):
    """時間足の表（取引のあった時間だけ）。G.hours と同じ形"""
    R = []
    for f in sorted(glob.glob(os.path.join(IDX, "h", SYM[a] + "_*.bi5"))):
        b = G.bi5(f)
        t0 = int(np.datetime64(f[-11:-4] + "-01T00", "h").astype(np.int64))
        R.append(pd.DataFrame({"hr": t0 + (b["t"] // 3600).astype(np.int64), **{k: b[k] / 1000.0 for k in "ohlc"}}))
    H = pd.concat(R, ignore_index=True)
    assert H.hr.is_monotonic_increasing and H.hr.is_unique
    return H


def lowrsi(H, n):
    """今の時間足の安値を今の値段とみなした、時間足の RSI(n)"""
    c, w = H.c.to_numpy(float), 1 / n
    d = np.diff(c, prepend=c[0])
    up, dn = (pd.Series(np.maximum(v, 0)).ewm(alpha=w, adjust=False).mean().shift().fillna(0).to_numpy() for v in (d, -d))
    q = H.l.to_numpy(float) - np.r_[c[0], c[:-1]]
    U, D = up * (1 - w) + w * np.maximum(q, 0), dn * (1 - w) + w * np.maximum(-q, 0)
    return 100 * U / np.maximum(U + D, 1e-12)


def pick(H, g=GMIN):
    """急落の合図が出るかもしれない時間と、その前9本・後ろ4本の時間が入る日付。前の終値からの飛びも値幅に入れる"""
    p = H.c.shift().fillna(H.o)
    r = (np.maximum(H.h, p) - np.minimum(H.l, p)) / H.c
    A = np.maximum(r.rolling(4).mean(), r.rolling(5).mean()).to_numpy()
    k = A >= HITX["A"] * g
    for n, v in HITX["D"].items():
        k &= ((H.h.rolling(n).max() - H.l) / H.c).to_numpy() >= v * A
    for n, v in HITX["R"].items():
        k &= lowrsi(H, n) <= v
    i = np.flatnonzero(k)
    j = np.unique((i[:, None] + np.arange(-9, 5)[None]).ravel())
    return np.unique(H.hr.to_numpy()[j[(j >= 0) & (j < len(H))]] // 24), H.hr.to_numpy()[i]


def minutes(a, days):
    R = []
    for d in days.tolist():
        f = os.path.join(IDX, "m", f"{SYM[a]}_{np.datetime64(d, 'D')}.bi5")
        if os.path.exists(f):
            b = G.bi5(f)
            R.append((d * DAY + (b["t"] // 60).astype(np.int64), *[b[k] / 1000.0 for k in "ohlc"]))
    M = {k: np.concatenate([r[i] for r in R]) for i, k in enumerate("tohlc")}
    assert (np.diff(M["t"]) > 0).all() and (M["l"] <= np.minimum(M["o"], M["c"]) + 1e-9).all() and (M["h"] >= np.maximum(M["o"], M["c"]) - 1e-9).all()
    return M


def ready(M, H, d):
    """1分足と時間足から、合図を数えられる並びを作る"""
    atr = G.daily_atr(H)
    X = [G.prep(x, atr) for x in G.chunks(M, H, d)]
    for x in X:
        x["T"] = x["t"].astype(np.int64)
        x["rr"] = M8.rsi_at(x["T"], x["c"])
        b = x["t"] // 5
        x["last"] = np.flatnonzero(np.r_[b[1:] != b[:-1], True])
        x["r5"] = S.rsi(x["c"][x["last"]], 14)
    return X


def load(a, g=GMIN):
    H = hours(a)
    d, _ = pick(H, g)
    d = d[d >= MN("2017-01-01") // DAY]
    f = lambda q: os.path.join(IDX, "m", f"{SYM[a]}_{np.datetime64(q, 'D')}.bi5")      # noqa: E731
    lack = [str(np.datetime64(q, "D")) for q in d.tolist() if not os.path.exists(f(q)) and not os.path.exists(f(q) + ".none")]
    assert not lack, f"まだ取れていない日 {len(lack)}: {lack[:5]}"
    return H, d, ready(minutes(a, d), H, d)


# ---------------------------------------------------------------- 取引
def sig(x, lo=LO, side=1):
    """RSI が線を割った（売りは 100−線 を超えた）最初の5分足"""
    k, d = S.first(S.sign3(x["r5"] < lo, x["r5"] > 100 - lo))
    k = x["last"][k[d == side]]
    return k, np.full(len(k), side, np.int64)


def trades(X, lo=LO, gate=GATE, e=E, dl=0, side=1, sh=0):
    """取引の一覧。t：入った時（1970年からの分）、g：費用の前の値動き、w：量（1R あたり）、u：合図の時の値幅、H：持った分。sh：合図をわざとずらす分（確かめ用）"""
    rows = []
    for z, x in enumerate(X):
        k, d = sig(x, lo, side)
        k, d = k[k + sh < len(x["T"])] + sh, d[k + sh < len(x["T"])]
        i, g, t, q = M8.go(x, k, d, gate, e, dl)
        rows.append(pd.DataFrame(dict(t=x["T"][i], side=side, g=g, w=x["w"][i], u=x["u"][q], H=t - x["T"][i], z=z, i=i)))
    q = pd.concat(rows, ignore_index=True)
    return q[np.isfinite(q.w)].sort_values("t", ignore_index=True)


def pool(X, gate=GATE, e=E, side=1):
    """同じくらい荒れた時に入れる分すべての結果 [時刻, 値動き, 量]"""
    out = []
    for x in X:
        i = np.flatnonzero(x["can"] & (np.r_[0, x["u"][:-1]] >= gate) & np.isfinite(x["w"]))
        i = i[i + 61 < len(x["t"])]
        if len(i):
            v = M8.go(x, i - 1, np.full(len(i), side, np.int64), 0.0, e, 0, 1)
            assert (v[0] == i).all()
            out.append(np.c_[x["t"][i], v[1], x["w"][i]])
    return np.concatenate(out)


def mon(t):
    return np.asarray(t).astype(np.int64).astype("datetime64[m]").astype("datetime64[M]").astype(int) - (2019 - 1970) * 12


def year(t):
    return np.asarray(t).astype(np.int64).astype("datetime64[m]").astype("datetime64[Y]").astype(int) + 1970


def monthly(q, mult=1.0):
    """2019年1月〜2026年11月の月ごとの R"""
    m = mon(q.t)
    b = (m >= 0) & (m < 95)
    return np.bincount(m[b], ((q.g - mult * COST) * q.w)[b], 95)


def summ(q, mult=1.0):
    n = q.g.to_numpy() - mult * COST
    p, t = G.tday(100 * n, q.t.to_numpy() // DAY)
    r, tr = G.tday(n * q.w.to_numpy(), q.t.to_numpy() // DAY)
    return dict(回数=len(q), 日数=len(np.unique(q.t // DAY)), 一回パーセント=r4(p, 3), t値=r4(t, 2), 一回のR=r4(r, 4), Rのt値=r4(tr, 2), 勝率=r4(100 * (n > 0).mean(), 1) if len(q) else np.nan, 一番の負けパーセント=r4(100 * n.min(), 2) if len(q) else np.nan,
                平均で持った分=r4(q.H.mean(), 0), 値幅の何倍=r4((n / q.u).mean(), 2))


def three(v):
    return [r4(S.stab(v), 2), r4(S.stab(v[24:60]), 2), r4(S.stab(v[60:]), 2)]


# ---------------------------------------------------------------- 日を選ぶ
def days():
    H = hours(NAME)
    d, hit = pick(H)
    d = d[d >= MN("2017-01-01") // DAY]
    y = hit.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    print(NAME, "時間足", len(H), "本（", str(np.datetime64(int(H.hr.iloc[0]), "h")), "〜", str(np.datetime64(int(H.hr.iloc[-1]), "h")), "）　合図が出るかもしれない時間", {int(q): int((y == q).sum()) for q in np.unique(y)}, "　取る日", len(d))
    print("  本筋の線だけで選ぶと", len(pick(H, GATE)[0]), "日")
    # 本筋の線で要る日を先に取る
    a = set(pick(H, GATE)[0].tolist())
    os.makedirs(os.path.join(IDX, "m"), exist_ok=True)
    with open(os.path.join(IDX, NAME + "_list.txt"), "w") as f:
        for q in [v for v in d.tolist() if v in a] + [v for v in d.tolist() if v not in a]:
            s = str(np.datetime64(q, "D"))
            f.write(f"{SYM[NAME]}/{s[:4]}/{int(s[5:7]) - 1:02d}/{s[8:]}/BID_candles_min_1.bi5\t{os.path.join(IDX, 'm', SYM[NAME] + '_' + s)}.bi5\n")


# ---------------------------------------------------------------- 道具の確かめ
def as_hours(M):
    return pd.DataFrame({"hr": M["t"] // 60, **{k: M[k] for k in "ohlc"}}).groupby("hr").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index()


def coinM(a):
    x = S.load(a) if a in S.SYM else C.load(a)
    t = int(S.START.astype("datetime64[m]").astype(np.int64)) + np.arange(len(x["o"]))
    q = np.asarray(x["ok"], bool)
    return dict(t=t[q], **{k: np.asarray(x[k], float)[q] for k in "ohlc"})


def same(A, B):
    k = ["t", "g", "u", "H"]
    if len(A) != len(B):
        return False
    return all(np.allclose(A[c].to_numpy(float), B[c].to_numpy(float), rtol=0, atol=1e-9) for c in k)


def bad(q):
    return "OK" if q else "★合わない"


def ctask(v):
    """見終わっているデータ1つで、全部の1分足で数えた取引と、選んだ日だけで数えた取引を比べる"""
    a, g = v
    M = coinM(a) if a in ("BTC", "ETH") else G.as_dk(a)[0]
    H = as_hours(M)
    d, _ = pick(H, g)
    full = ready(M, H, np.unique(M["t"] // DAY))
    q = np.isin(M["t"] // DAY, d)
    part = ready({k: v[q] for k, v in M.items()}, H, d)
    A, B, W = trades(full, gate=g), trades(part, gate=g), trades(part, gate=g, sh=1)
    b = A.t.isin(B.t)
    u = np.isclose(A[b].g.to_numpy(), B[B.t.isin(A.t)].g.to_numpy(), atol=1e-9, rtol=0).mean()
    out = [f"1. {a} 線{100 * g:.2f}%：全部の1分足で {len(A)} 回、選んだ {len(d)} 日（全部で {len(np.unique(M['t'] // DAY))} 日）だけで {len(B)} 回。両方にある {int(b.sum())} 回、値動きも同じ {100 * u:.1f}% "
           + ("ぴったり同じ " if same(A, B) else f"1回の平均は {100 * A.g.mean():+.3f}% と {100 * B.g.mean():+.3f}% ") + bad(b.mean() >= 0.98 and len(B) - b.sum() <= 0.01 * len(A) and u > 0.99) + f"　合図を1分ずらすと同じ取引は {int(A.t.isin(W.t).sum())} 回 " + bad(A.t.isin(W.t).sum() <= 0.02 * len(A))]
    # 出口を、別に書いた遅い数え方で
    v = [slow(full[int(z)], int(i), u) for z, i, u in zip(A.z, A.i, A.u)]
    w = np.array([slow(full[int(z)], int(i), u, 2.9)[0] for z, i, u in zip(A.z, A.i, A.u)])
    out.append("   遅い数え方と " + bad(np.allclose([q[0] for q in v], A.g, atol=1e-9, rtol=0) and [q[1] for q in v] == A.H.tolist()) + f"　利確をわざと2.9倍にすると違う回 {int((np.abs(w - A.g) > 1e-9).sum())}")
    if a in ("BTC", "ETH"):
        x = M8.coin(a)
        k, s = C.signal(x, 5, 14, LO)
        k = k[s > 0]
        i, r, t, _ = M8.go(x, k, np.ones(len(k), np.int64), g, E)
        p = pd.DataFrame(dict(t=int(S.START.astype("datetime64[m]").astype(np.int64)) + i, r=r))
        p, Q = p[p.t >= I0], A[A.t >= I0]
        j = np.isin(Q.t, p.t)
        out.append(f"   第10部の部品で数えた同じ形 {len(p)} 回と、この道具 {len(Q)} 回。同じ時に入ったのは {int(j.sum())} 回 " + bad(j.mean() >= 0.985 and len(p) - j.sum() <= 0.015 * len(p)) + f"（値段の抜けの埋め方がちがう所だけ：{', '.join(str(np.datetime64(int(v), 'm')) for v in np.setxor1d(Q.t, p.t))}）"  f"　値動きの差の最大 {np.abs(Q[j].g.to_numpy() - p[p.t.isin(Q.t)].r.to_numpy()).max():.2g}")
    return out


def check():
    # 1. 見終わっているデータ（BTC・ETH・金）で、日の選び方と数え方を確かめる
    with get_context("fork").Pool(4) as p:
        for o in p.imap(ctask, [("BTC", 0.005), ("ETH", 0.006), ("XAU25", 0.0012), ("XAU26", 0.0012)], chunksize=1):
            print("\n".join(o), flush=True)
    # 2. 指数の実物（先物の5分足、2026年10〜12月）：日の選び方が、5分足で出た合図を全部つかまえるか。成績は見ない
    yahoo()
    # 3. 取った1分足から作った時間足と、時間足のファイル
    f = sorted(glob.glob(os.path.join(IDX, "m", SYM[NAME] + "_*.bi5")))
    if f:
        d = np.array([int(np.datetime64(q[-14:-4], "D").astype(int)) for q in f])
        M, H = minutes(NAME, d), hours(NAME)
        A = as_hours(M).merge(H, on="hr", suffixes=("", "_h"))
        e = np.max([np.abs(A[k] / A[k + "_h"] - 1).to_numpy() for k in "ohlc"], axis=0)
        full = int(np.isin(H.hr // 24, d).sum())
        print(f"3. {NAME} の1分足 {len(f)} 日・{len(M['t'])} 本から作った時間足 {len(A)} 本と、時間足のファイル {full} 本。値段がちがう時間 {int((e > 1e-6).sum())}（最大 {100 * e.max():.3f}%、配信元のファイルどうしのちがい）", bad((e > 1e-6).mean() < 0.001 and len(A) == full))


def slow(x, i, u, tp=3.0):
    """入った分から、1分ずつ見て出口を決める（sim とは別に書いた、確かめ用）"""
    e = x["o"][i]
    t = i
    while True:
        a = x["o"][t] / e - 1
        if t > i and (x["T"][t] - x["T"][i] >= 240 or a >= tp * u or (x["T"][t] % 5 == 0 and x["r5"][np.searchsorted(x["last"], t, "left") - 1] >= 50)):
            return a, int(x["T"][t] - x["T"][i])
        if x["h"][t] / e - 1 > tp * u:
            return tp * u, int(x["T"][t] + 1 - x["T"][i])
        if t + 1 >= len(x["T"]) or x["T"][t + 1] - x["T"][t] > 1:
            return x["c"][t] / e - 1, int(x["T"][t] + 1 - x["T"][i])
        t += 1


def yahoo():
    f = os.path.join(IDX, "yh", dict(NAS100="NQF", SP500="ESF", JPN225="NKDF").get(NAME, "x") + "_5m.json")
    if not os.path.exists(f):
        return
    J = json.load(open(f))
    z = J["indicators"]["quote"][0]
    D = pd.DataFrame(dict(t=np.array(J["timestamp"]) // 60, o=z["open"], h=z["high"], l=z["low"], c=z["close"])).dropna()
    D = D[D.t % 5 == 0].reset_index(drop=True)
    p = D.c.shift()
    u = ((np.fmax(D.h, p) - np.fmin(D.l, p)).rolling(48).mean() / D.c).to_numpy()
    r = S.rsi(D.c.to_numpy(float), 14)
    M = {k: D[k].to_numpy() for k in "tohlc"}
    H = as_hours(M)
    for g in (0.8 * GATE, GATE):
        d, hit = pick(H, g)
        k = np.flatnonzero((r < LO) & (np.r_[99.0, r[:-1]] >= LO) & (u >= g) & (np.arange(len(D)) > 120))
        on = np.isin(D.t.to_numpy()[k] // DAY, d)
        # 合図の8時間前から4時間後までの日も入っているか
        w = np.isin((D.t.to_numpy()[np.maximum(k - 100, 0)]) // DAY, d) & np.isin((D.t.to_numpy()[np.minimum(k + 48, len(D) - 1)]) // DAY, d)
        print(f"2. 先物の5分足（{len(np.unique(D.t // DAY))} 日分）線{100 * g:.2f}%：合図 {len(k)} 回・{len(np.unique(D.t.to_numpy()[k] // DAY))} 日。選んだ日 {len(d)}、合図の日が入っている {int(on.sum())} 回、前後も入っている {int(w.sum())} 回", bad(on.all() and w.all()))


# ---------------------------------------------------------------- 回数と、線を通る見込み（成績は見ない）
def seen_coin(a):
    """見終わった暗号資産の同じ形（線はそれぞれ BTC の0.5%と同じ、上位5.3%の荒れ）：[日, 値幅の何倍もうかったか（費用の前）]"""
    x = M8.coin(a)
    i0 = C.I19
    g = float(np.quantile(x["u"][i0:][x["can"][i0:]], 0.947))
    k, d = C.signal(x, 5, 14, LO)
    k = k[d > 0]
    i, r, t, q = M8.go(x, k, np.ones(len(k), np.int64), g, E)
    b = i >= i0
    return a, i[b] // DAY, (r / x["u"][q])[b]


def count():
    H, d, X = load(NAME)
    rows = []
    for lo in (20, 25, 30):
        for g in (round(k * GATE, 6) for k in (1, 1.2, 1.4)):
            q = trades(X, lo=lo, gate=g)
            y = year(q.t)
            rows.append(dict(RSI=lo, 線パーセント=round(100 * g, 4), 回数=len(q), 日数=len(np.unique(q.t // DAY)), **{str(v): int((y == v).sum()) for v in range(2017, 2027)}))
    D = pd.DataFrame(rows)
    print(D.to_string(index=False))
    S.writer("count.csv", rows)
    q = trades(X)
    nd, u = len(np.unique(q.t // DAY)), q.u.to_numpy()
    n = len(q)
    print("本筋", n, "回・", nd, "日　値幅の真ん中", round(100 * float(np.median(u)), 3), "%　費用÷値幅", round(COST / float(np.median(u)), 3))
    with get_context("fork").Pool(4) as p:
        A = p.map(seen_coin, ["BTC", "ETH"] + list(M8.N11), chunksize=1)
    rng, rows = np.random.default_rng(20261223), []
    for nm, use in (("BTC", ["BTC"]), ("BTC と ETH", ["BTC", "ETH"]), ("13銘柄", [a for a, *_ in A])):
        day = [v[dd == j] for a, dd, v in A if a in use for j in np.unique(dd)]
        mu = float(np.mean(np.concatenate(day)))
        for ef, tx in ((1.0, "同じ"), (0.5, "半分"), (0.0, "ゼロ")):
            ok = ok2 = 0
            for _ in range(2000):
                j = rng.integers(0, len(day), nd)
                v = np.concatenate([day[c] for c in j]) - (1 - ef) * mu - COST / float(np.median(u))
                m, t = G.tday(v, np.repeat(np.arange(nd), [len(day[c]) for c in j]))
                h = np.repeat(np.arange(nd) % 2, [len(day[c]) for c in j])
                a = m > 0 and t >= 2
                b = v.mean() - COST / float(np.median(u)) > 0 and v[h == 0].mean() > 0 and v[h == 1].mean() > 0
                ok += a
                ok2 += a and b
            rows.append(dict(もと=nm, 効き目=tx, もとの平均_値幅の何倍=r4(mu, 2), 線1を通るパーセント=r4(ok / 20, 1), 線1から3を通るパーセント=r4(ok2 / 20, 1)))
    print(pd.DataFrame(rows).to_string(index=False))
    S.writer("power.csv", rows)


# ---------------------------------------------------------------- 本番
def run():
    H, d, X = load(NAME)
    q, y = trades(X), None
    y = year(q.t)
    s, s2 = summ(q), summ(q, 2)
    m = lambda z, c=1: float(((z.g - c * COST) * z.w).mean()) if len(z) else np.nan      # noqa: E731
    P = pool(X)
    rng = np.random.default_rng(20261223)
    Z = np.array([((P[i, 1] - COST) * P[i, 2]).mean() for i in (rng.integers(0, len(P), len(q)) for _ in range(4000))])
    a, b = q[y <= 2021], q[y >= 2022]
    F95 = float(np.quantile(Z, 0.95))
    ln = [("1. 費用を引いた1回の平均がプラスで、日ごとの t 値が2以上", f"{s['一回のR']:+.4f}R（{s['一回パーセント']:+.3f}%）、t {s['Rのt値']}", s["一回のR"] > 0 and s["Rのt値"] >= 2),
          (f"2. 費用2倍（往復{200 * COST:.2f}%）でもプラス", f"{s2['一回のR']:+.4f}R", s2["一回のR"] > 0),
          ("3. 2017〜21年と2022〜26年がどちらもプラス", f"{m(a):+.4f}R（{len(a)}回）・{m(b):+.4f}R（{len(b)}回）", m(a) > 0 and m(b) > 0),
          ("4. 荒れた時のでたらめな買い4,000回の95%より上", f"上から{100 * (Z >= s['一回のR']).mean():.1f}%（でたらめの平均 {Z.mean():+.4f}R、95%点 {F95:+.4f}R）", s["一回のR"] > F95)]
    S.writer("lines.csv", [dict(市場=NAME, 合格の線=k, 結果=v, 判定="○" if g else "×") for k, v, g in ln])
    for k in ln:
        print(k)
    rows = [dict(期間="2017〜2026年の全部", **s), dict(期間="2019年から", **summ(q[y >= 2019]))] + [dict(期間=f"{v}年", **summ(q[y == v])) for v in range(2017, 2027) if (y == v).sum()]
    S.writer("main.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    # ランキングの物差し
    v, v2 = monthly(q), monthly(q, 2)
    A, A2 = three(v), three(v2)
    mm = mon(P[:, 0])
    F = []
    for _ in range(2000):                             # 200組だと95%点が±0.06ぶれるので、第13部の前に増やした
        i = rng.integers(0, len(P), len(q))
        F.append(S.stab(np.bincount(np.clip(mm[i], -1, 95) + 1, (P[i, 1] - COST) * P[i, 2], 97)[1:96]))
    f95 = float(np.quantile(F, 0.95))
    raw = [S.stab(v), S.stab(v[24:60]), S.stab(v[60:]), S.stab(v2)]                             # 判定は、丸める前の数字で
    star = all(k[2] for k in ln) and raw[0] >= 1 and min(raw[1:]) >= 0.5 and raw[0] > f95
    tri = raw[0] >= 0.5 and raw[3] >= 0
    rows = [dict(形="本筋", 二〇一九年から=A[0], 二〇二一から二三年=A[1], 二〇二四から二六年=A[2], 費用2倍=A2[0], 費用3倍=three(monthly(q, 3))[0], でたらめの95点=r4(f95, 2), 一年パーセント=r4(6 * v.mean(), 2), 落ち込みパーセント=r4(0.5 * M8.R.maxdd(v), 2),
                 プラスの年=int(sum(v[i:i + 12].sum() > 0 for i in range(0, 95, 12))), 判定="★（仮）" if star else "△" if tri else "×")]
    S.writer("rank.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    # 参考の表
    rows = []
    var = [("本筋", {})] + [(f"RSI {lo}", dict(lo=lo)) for lo in (20, 30)] + [(f"荒れの線 {100 * g:.2f}%", dict(gate=g)) for g in (round(1.2 * GATE, 6), round(1.4 * GATE, 6))] + [(f"入るのが{k}分おくれ", dict(dl=k)) for k in (1, 3, 5, 10)]
    var += [("出口：60分だけ", dict(e=(60, 0, 0, 0))), ("出口：4時間だけ", dict(e=(240, 0, 0, 0))), ("出口：利確なし・RSI50か4時間", dict(e=(240, 0, 0, 1))), ("売りだけ（RSI が75を超えたら売り）", dict(side=-1))]
    for n, kw in var:
        t = trades(X, **kw)
        z = summ(t)
        k = three(monthly(t))
        rows.append(dict(変えた所=n, 回数=z["回数"], 一回パーセント=z["一回パーセント"], 一回のR=z["一回のR"], Rのt値=z["Rのt値"], 勝率=z["勝率"], 二〇一九年からの安定度=k[0], 二一から二三年=k[1], 二四から二六年=k[2]))
    S.writer("more.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    o = q.assign(入った時_UTC=[str(np.datetime64(int(v), "m")) for v in q.t], 値動きパーセント=(100 * q.g).round(4), 値幅パーセント=(100 * q.u).round(4), 量=q.w.round(3), 持った分=q.H)[["入った時_UTC", "値動きパーセント", "値幅パーセント", "量", "持った分"]]
    S.writer("trades.csv", o.to_dict("records"))


# ---------------------------------------------------------------- 後から足した確かめ（判定は変えない）
def ask():
    H, d, X = load(NAME)
    q = trades(X)
    R = {}
    for f in glob.glob(os.path.join(IDX, "a", SYM[NAME] + "_*.bi5")):
        b = G.bi5(f)
        t0 = int(np.datetime64(f[-14:-4], "D").astype(int)) * DAY
        R.update(zip((t0 + b["t"] // 60).tolist(), zip((b["o"] / 1000).tolist(), (b["c"] / 1000).tolist())))
    rows = []
    for z in q.itertuples():
        x, i = X[z.z], int(z.i)
        e = x["o"][i]
        if int(z.t) not in R:
            print("買値がない", np.datetime64(int(z.t), "m"))
            continue
        ea = R[int(z.t)][0]
        rows.append(dict(t=str(np.datetime64(int(z.t), "m")), 年=int(year([z.t])[0]), 差のポイント=ea - e, 差のパーセント=100 * (ea / e - 1), 値動き=100 * z.g, 本当の差で=100 * ((1 + z.g) * e / ea - 1), w=z.w, day=z.t // DAY, 時=(int(z.t) // 60 + 9) % 24))
    D = pd.DataFrame(rows)
    m, t = G.tday(D["本当の差で"].to_numpy(), D.day.to_numpy())
    r, tr = G.tday((D["本当の差で"] / 100 * D.w).to_numpy(), D.day.to_numpy())
    out = [dict(期間="全部", 回数=len(D), 差の真ん中ポイント=r4(D["差のポイント"].median(), 2), 差の真ん中パーセント=r4(D["差のパーセント"].median(), 4), 差の平均パーセント=r4(D["差のパーセント"].mean(), 4), 差の最大パーセント=r4(D["差のパーセント"].max(), 3), 一回パーセント=r4(m, 3), 一回のR=r4(r, 4), Rのt値=r4(tr, 2))]
    for y, z in D.groupby("年"):
        out.append(dict(期間=f"{y}年", 回数=len(z), 差の真ん中ポイント=r4(z["差のポイント"].median(), 2), 差の真ん中パーセント=r4(z["差のパーセント"].median(), 4), 差の平均パーセント=r4(z["差のパーセント"].mean(), 4), 差の最大パーセント=r4(z["差のパーセント"].max(), 3), 一回パーセント=r4(z["本当の差で"].mean(), 3)))
    h = D["時"]
    for nm, z in (("日本時間0〜5時", D[h < 6]), ("日本時間7〜8時", D[(h >= 7) & (h < 9)]), ("日本時間9〜24時", D[h >= 9])):
        out.append(dict(期間=nm, 回数=len(z), 差の真ん中ポイント=r4(z["差のポイント"].median(), 2), 差の真ん中パーセント=r4(z["差のパーセント"].median(), 4), 差の平均パーセント=r4(z["差のパーセント"].mean(), 4), 差の最大パーセント=r4(z["差のパーセント"].max(), 3), 一回パーセント=r4(z["本当の差で"].mean(), 3)))
    print(pd.DataFrame(out).to_string(index=False))
    S.writer("ask.csv", out)


def three_markets():
    """第13部の判定（計画書 index_fall2.md）。3つとも4本の線を通り、合わせた月ごとの R が★の線を全部満たした時だけ★（仮）"""
    ALL = ("NAS100", "SP500", "JPN225")
    here = os.path.join(HERE, "..", "research")
    L = {a: pd.read_csv(os.path.join(OUT, "" if a == "NAS100" else a, "lines.csv")) for a in ALL}
    ok = {a: bool((L[a]["判定"] == "○").all()) and len(L[a]) == 4 for a in ALL}
    Q, V, V2, V3, P = {}, {}, {}, {}, {}
    mo = lambda q, c, k: np.bincount((m := mon(q.t))[(b := (m >= 0) & (m < 95))], ((q.g - k * c) * q.w)[b], 95)      # noqa: E731
    for a in ALL:
        g, c = MK[a]
        _, _, X = load(a, g)
        q = trades(X, gate=g)
        T = pd.read_csv(os.path.join(OUT, "" if a == "NAS100" else a, "trades.csv"))
        assert len(q) == len(T) and np.allclose(100 * q.g, T["値動きパーセント"], atol=6e-5), a          # run と同じ取引か
        Q[a], V[a], V2[a], V3[a], P[a] = q, mo(q, c, 1), mo(q, c, 2), mo(q, c, 3), pool(X, gate=g)
        print(a, "4本の線", "全部通過" if ok[a] else "不通過", "　", len(q), "回")
    rng, rows = np.random.default_rng(20261224), []
    for nm, use in [("3つ一緒", ALL), ("ナスダック100と S&P500", ALL[:2]), ("ナスダック100と日経225", (ALL[0], ALL[2])), ("ナスダック100だけ", ALL[:1]), ("S&P500 だけ", ALL[1:2]), ("日経225だけ", ALL[2:])]:
        v, v2, v3 = (sum(z[a] for a in use) for z in (V, V2, V3))
        F = []
        for _ in range(2000):                         # 荒れた時のでたらめな買い：市場ごとに同じ回数
            x = np.zeros(95)
            for a in use:
                p = P[a][rng.integers(0, len(P[a]), len(Q[a]))]
                x += np.bincount(np.clip(mon(p[:, 0]), -1, 95) + 1, (p[:, 1] - MK[a][1]) * p[:, 2], 97)[1:96]
            F.append(S.stab(x))
        f95 = float(np.quantile(F, 0.95))
        raw = [S.stab(v), S.stab(v[24:60]), S.stab(v[60:]), S.stab(v2)]                          # 判定は丸める前の数字で
        star = all(ok[a] for a in use) and raw[0] >= 1 and min(raw[1:]) >= 0.5 and raw[0] > f95
        z = pd.concat([Q[a].assign(n=(Q[a].g - MK[a][1]), m=a) for a in use])
        r, t = G.tday((z.n * z.w).to_numpy(), z.t.to_numpy() // DAY)
        rows.append(dict(形=nm, 回数=len(z), 一回のR=r4(r, 4), 日ごとのt値=r4(t, 2), 二〇一九年から=r4(raw[0], 2), 丸める前=r4(raw[0], 4), 二〇二一から二三年=r4(raw[1], 2), 二〇二四から二六年=r4(raw[2], 2), 費用2倍=r4(raw[3], 2), 費用3倍=r4(S.stab(v3), 2), でたらめの95点=r4(f95, 2),
                         一年パーセント=r4(6 * v.mean(), 2), 落ち込みパーセント=r4(0.5 * M8.R.maxdd(v), 2), 動きのあった月=int((v != 0).sum()), 判定="★（仮）" if star else "△" if raw[0] >= 0.5 and raw[3] >= 0 else "×", 使い道="判定" if len(use) == 3 else "参考"))
    S.OUT = os.path.join(OUT, "three")
    os.makedirs(S.OUT, exist_ok=True)
    S.writer("rank.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    # 同じ日に入った割合と、月ごとの相関
    D = {a: set((Q[a].t // DAY).tolist()) for a in ALL}
    rows = []
    for a, b in ((ALL[0], ALL[1]), (ALL[0], ALL[2]), (ALL[1], ALL[2])):
        rows.append(dict(組=f"{a}・{b}", 同じ日=len(D[a] & D[b]), 日数の少ない方=min(len(D[a]), len(D[b])), 月ごとの相関=r4(np.corrcoef(V[a], V[b])[0, 1], 2)))
    print("どれかに入った日", len(set.union(*D.values())), "　2つ以上に入った日", sum(sum(x in D[a] for a in ALL) >= 2 for x in set.union(*D.values())))
    S.writer("overlap.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    Y = [dict(年=f"{y}年", **{a: int((year(Q[a].t) == y).sum()) for a in ALL}, **{a + "_R": r4(float(((Q[a].g - MK[a][1]) * Q[a].w)[year(Q[a].t) == y].sum()), 3) for a in ALL}) for y in range(2017, 2027)]
    S.writer("years.csv", Y)
    print(pd.DataFrame(Y).to_string(index=False))
    # オススメの形・BTC の急落買い・S&P500 の押し目買い（本当のスワップで数えた月ごとの R）と一緒に回した時
    T = pd.read_csv(os.path.join(here, "wild_all", "trades.csv"))
    m = (pd.to_datetime(T["入った時刻_UTC"]).dt.year - 2019) * 12 + pd.to_datetime(T["入った時刻_UTC"]).dt.month - 1
    b = (m >= 0) & (m < 95)
    rl = np.bincount(m[b], ((T["値動きパーセント"] / 100 - 0.000535) * T["量"] / 6)[b], 95)
    dip = pd.read_csv(os.path.join(here, "index_dip", "vantage", "monthly.csv"))["B：S&P500だけ"].to_numpy()
    O, rows, K = M8.R.Data(), [], M8.R.LAM
    base = np.array([S.stab(a) for a in O.A.values()])
    v = sum(V.values())
    for nm, x in (("なし", 0 * v), ("3つの指数の急落買い（1回0.5%）", K * v), ("3つの指数の急落買い（1回1%）", 2 * K * v), ("S&P500 と日経225だけ（1回0.5%）", K * (V["SP500"] + V["JPN225"])), ("BTC の急落買い（1回1%を6つに分ける）", 2 * K * rl), ("BTC ＋3つの指数の急落買い", 2 * K * rl + K * v),
                  ("S&P500 の押し目買い（1回0.5%）", K * dip), ("S&P500 の押し目買い＋BTC ＋3つの指数の急落買い", K * dip + 2 * K * rl + K * v)):
        o = M8.R.outlook(O, {k: x for k in range(1, 13)})
        rows.append(dict(足すもの=nm, 見込みの安定度=r4(o[0], 2), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 月ごとの落ち込みパーセント=r4(o[4], 1), 上がった通り=int((np.array([S.stab(a + x) for a in O.A.values()]) > base).sum())))
    S.writer("mix.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------- 第34部（index_fall3.md）：ドイツ・イギリス・香港
NEW3 = ("GER40", "UK100", "HK50")


def ratio():
    """荒れの線を決めるための、日足の値幅の比（2024年8月〜2026年11月の真ん中どうし）。成績は見ない"""
    R = {}
    for a in SYM:
        if not glob.glob(os.path.join(IDX, "h", SYM[a] + "_*.bi5")):
            print(a, "時間足がない")
            continue
        H = hours(a)
        D = H.groupby(H.hr // 24).agg(h=("h", "max"), l=("l", "min"), c=("c", "last"), n=("c", "size"))
        p = D.c.shift()
        r = ((np.maximum(D.h, p) - np.minimum(D.l, p)) / D.c)[(D.n >= 6) & (D.index >= MN("2024-08-01") // DAY) & (D.index < MN("2026-12-01") // DAY)]
        y = (H.hr // 24).to_numpy().astype("datetime64[D]").astype("datetime64[Y]").astype(int) + 1970
        R[a] = float(r.median())
        q = R[a] / R["NAS100"]
        print(f"{a}　時間足 {len(H)} 本（{np.datetime64(int(H.hr.iloc[0]), 'h')}〜{np.datetime64(int(H.hr.iloc[-1]), 'h')}）　1日の値幅の真ん中 {100 * R[a]:.3f}%　比 {q:.3f}　→ 荒れの線 {0.25 * q:.2f}%　年ごとの本数", {int(v): int((y == v).sum()) for v in np.unique(y)})


def six():
    """A：新しい指数をまとめて。B：前の3つと合わせて"""
    new = [a for a in NEW3 if np.isfinite(MK[a][0])]
    ALL = ["NAS100", "SP500", "JPN225"] + new
    S.OUT = os.path.join(OUT, "six")
    os.makedirs(S.OUT, exist_ok=True)
    mo = lambda q, c, k: np.bincount((m := mon(q.t))[(b := (m >= 0) & (m < 95))], ((q.g - k * c) * q.w)[b], 95)      # noqa: E731
    Q, P = {}, {}
    for a in ALL:
        g, c = MK[a]
        _, _, X = load(a, g)
        Q[a], P[a] = trades(X, gate=g), pool(X, gate=g)
        if a not in new:
            T = pd.read_csv(os.path.join(OUT, "" if a == "NAS100" else a, "trades.csv"))
            assert len(Q[a]) == len(T) and np.allclose(100 * Q[a].g, T["値動きパーセント"], atol=6e-5), a             # 前の部と同じ取引か
    rng = np.random.default_rng(20261234)
    R = lambda q, a, k=1: ((q.g - k * MK[a][1]) * q.w).to_numpy()        # noqa: E731
    r, r2 = (np.concatenate([R(Q[a], a, k) for a in new]) for k in (1, 2))
    t = np.concatenate([Q[a].t.to_numpy() for a in new])
    y = year(t)
    m, tv = G.tday(r, t // DAY)
    F = np.array([np.concatenate([(lambda p: (p[:, 1] - MK[a][1]) * p[:, 2])(P[a][rng.integers(0, len(P[a]), len(Q[a]))]) for a in new]).mean() for _ in range(2000)])
    pc = 100 * np.concatenate([(Q[a].g - MK[a][1]).to_numpy() for a in new])
    L = [("A1. 新しい指数：1回の平均がプラスで、日ごとの t 値が2以上", f"{len(r)}回・{len(np.unique(t // DAY))}日、{r.mean():+.4f}R（{pc.mean():+.3f}%）、t {tv:.2f}", r.mean() > 0 and tv >= 2),
         ("A2. 費用2倍でもプラス", f"{r2.mean():+.4f}R", r2.mean() > 0),
         ("A3. 2017〜21年と2022〜26年がどちらもプラス", f"{r[y <= 2021].mean():+.4f}R（{(y <= 2021).sum()}回）・{r[y >= 2022].mean():+.4f}R（{(y >= 2022).sum()}回）", r[y <= 2021].mean() > 0 and r[y >= 2022].mean() > 0),
         ("A4. でたらめな買い2,000組の95%点より上", f"95%点 {np.quantile(F, .95):+.4f}R、本物以上 {(F >= r.mean()).sum()}/2000", r.mean() > np.quantile(F, .95))]
    rows = []
    for nm, use in [("ぜんぶ一緒（判定）", ALL), ("新しい指数だけ", new), ("前の3つ", ALL[:3])] + [(a + "だけ", [a]) for a in ALL]:
        v, v2 = (sum(mo(Q[a], MK[a][1], k) for a in use) for k in (1, 2))
        Z = []
        for _ in range(2000):
            x = np.zeros(95)
            for a in use:
                p = P[a][rng.integers(0, len(P[a]), len(Q[a]))]
                x += np.bincount(np.clip(mon(p[:, 0]), -1, 95) + 1, (p[:, 1] - MK[a][1]) * p[:, 2], 97)[1:96]
            Z.append(S.stab(x))
        raw = [S.stab(v), S.stab(v[24:60]), S.stab(v[60:]), S.stab(v2)]
        z = np.concatenate([R(Q[a], a) for a in use])
        q, tq = G.tday(z, np.concatenate([Q[a].t.to_numpy() for a in use]) // DAY)
        rows.append(dict(形=nm, 回数=len(z), 一回のR=r4(z.mean(), 4), 一回パーセント=r4(100 * np.concatenate([(Q[a].g - MK[a][1]).to_numpy() for a in use]).mean(), 3), 日ごとのt値=r4(tq, 2), 勝率=r4(100 * (z > 0).mean(), 1), 二〇一九年から=r4(raw[0], 2), 丸める前=r4(raw[0], 4), 二〇二一から二三年=r4(raw[1], 2), 二〇二四から二六年=r4(raw[2], 2), 費用2倍=r4(raw[3], 2),
                         でたらめの95点=r4(np.quantile(Z, .95), 2), 一年パーセント=r4(6 * v.mean(), 2), 落ち込みパーセント=r4(0.5 * M8.R.maxdd(v), 2), 動きのあった月=int((v != 0).sum())))
        if use == ALL:
            L += [("B5. ぜんぶ一緒の安定度（2019年から）が1.0以上", f"{raw[0]:.3f}", raw[0] >= 1), ("B6. 2021〜23年・2024〜26年・費用2倍がどれも0.5以上", f"{raw[1]:.2f}・{raw[2]:.2f}・{raw[3]:.2f}", min(raw[1:]) >= .5),
                  ("B7. でたらめ2,000組の95%点より上", f"95%点 {np.quantile(Z, .95):.2f}", raw[0] > np.quantile(Z, .95))]
    ok = [bool(k[2]) for k in L]
    ans = "★（仮）" if all(ok) else "△（新しい指数でも効くが、★に届かない）" if all(ok[:4]) else "第13部の△のまま"
    for k in L:
        print("○" if k[2] else "×", k[0], "：", k[1])
    print("答え：", ans)
    S.writer("lines.csv", [dict(線=k[0], 数字=k[1], 判定="○" if k[2] else "×") for k in L] + [dict(線="答え", 数字=ans, 判定="")])
    S.writer("rank.csv", rows)
    print(pd.DataFrame(rows).T.to_string(header=False))
    D = {a: set((Q[a].t // DAY).tolist()) for a in ALL}
    E = [dict(指数=a, 日数=len(D[a]), **{b: len(D[a] & D[b]) for b in ALL}) for a in ALL]
    S.writer("overlap.csv", E)
    print("同じ日に入った日数\n", pd.DataFrame(E).to_string(index=False), "\nどれかに入った日", len(set.union(*D.values())))
    Y = [dict(年=f"{v}年", **{a: int((year(Q[a].t) == v).sum()) for a in ALL}, **{a + "_R": r4(float(R(Q[a], a)[year(Q[a].t) == v].sum()), 2) for a in ALL}) for v in range(2017, 2027)]
    S.writer("years.csv", Y)
    print(pd.DataFrame(Y).to_string(index=False))
    h = {a: ((Q[a].t // 60 + 9) % 24).to_numpy() for a in ALL}
    W = [dict(日本時間=nm, **{a: int(((h[a] >= lo) & (h[a] < hi)).sum()) for a in ALL}, 新しい指数の一回のR=r4(np.concatenate([R(Q[a], a)[(h[a] >= lo) & (h[a] < hi)] for a in new]).mean(), 3)) for nm, lo, hi in (("0〜7時", 0, 7), ("7〜12時", 7, 12), ("12〜18時", 12, 18), ("18〜24時", 18, 24))]
    S.writer("hours.csv", W)
    print(pd.DataFrame(W).to_string(index=False))


def mix():
    H, d, X = load(NAME)
    q = trades(X)
    v = monthly(q)
    here = os.path.join(HERE, "..", "research")
    T = pd.read_csv(os.path.join(here, "wild_all", "trades.csv"))
    m = (pd.to_datetime(T["入った時刻_UTC"]).dt.year - 2019) * 12 + pd.to_datetime(T["入った時刻_UTC"]).dt.month - 1
    b = (m >= 0) & (m < 95)
    rl = np.bincount(m[b], ((T["値動きパーセント"] / 100 - 0.000535) * T["量"] / 6)[b], 95)
    dip = pd.read_csv(os.path.join(here, "index_dip", "monthly.csv"))["B"].to_numpy()
    print("月ごとの相関：BTC の急落買い", r4(np.corrcoef(v, rl)[0, 1], 2), "　指数の押し目買い B", r4(np.corrcoef(v, dip)[0, 1], 2), "　BTC と同じ日に入った日", len(set(q.t // DAY) & set((pd.to_datetime(T["入った時刻_UTC"]) - pd.Timestamp("1970-01-01")).dt.days.tolist())), "/", len(np.unique(q.t // DAY)))
    D, rows = M8.R.Data(), []
    base = np.array([S.stab(a) for a in D.A.values()])
    L = M8.R.LAM
    for nm, x in (("なし", 0 * v), ("ナスダック100の急落買い（量1）", L * v), ("（量2）", 2 * L * v), ("（量4）", 4 * L * v), ("BTC の急落買い（量2）", 2 * L * rl), ("BTC の急落買い（量2）＋ナスダック100（量2）", 2 * L * (rl + v)), ("指数の押し目買い B（量1）", L * dip), ("B（量1）＋BTC の急落買い（量2）", L * dip + 2 * L * rl), ("B（量1）＋BTC（量2）＋ナスダック100（量2）", L * dip + 2 * L * (rl + v))):
        o = M8.R.outlook(D, {k: x for k in range(1, 13)})
        rows.append(dict(足すもの=nm, 見込みの安定度=r4(o[0], 2), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 月ごとの落ち込みパーセント=r4(o[4], 1), 上がった通り=int((np.array([S.stab(a + x) for a in D.A.values()]) > base).sum())))
    print(pd.DataFrame(rows).to_string(index=False))
    S.writer("mix.csv", rows)
    px = float(H.c.iloc[-1])
    y = (q.g - COST).to_numpy() * px * 0.1 * 161.53
    yy = year(q.t)
    c = np.cumsum(y)
    print("今の値段", px, "　0.1ロット", round(px * 0.1 * 161.53), "円　1年に", r4(y[yy >= 2019].sum() / (95 / 12), 0), "円　一番の負け", r4(y.min(), 0), "円　落ち込み", r4((np.maximum.accumulate(np.r_[0, c])[1:] - c).max(), 0), "円")
    f = os.path.join(IDX, "yh", "NQF_5m.json")
    J = json.load(open(f))
    z = J["indicators"]["quote"][0]
    K = pd.DataFrame(dict(t=np.array(J["timestamp"]) // 60, o=z["open"], h=z["high"], l=z["low"], c=z["close"])).dropna()
    K = K[K.t % 5 == 0].reset_index(drop=True)
    p = K.c.shift()
    u = ((np.fmax(K.h, p) - np.fmin(K.l, p)).rolling(48).mean() / K.c).to_numpy()
    r = S.rsi(K.c.to_numpy(float), 14)
    free = 0
    for k in np.flatnonzero((r < LO) & (np.r_[99.0, r[:-1]] >= LO) & (u >= GATE) & (np.arange(len(K)) > 120)):
        i = k + 1
        if i < free or i + 12 >= len(K):
            continue
        e, j = K.o[i], i
        while True:
            if K.h[j] / e - 1 > 3 * u[k]:
                g = 3 * u[k]
                break
            if r[j] >= 50 or j - i >= 47 or K.t[j + 1] - K.t[j] > 15:
                g = K.c[j] / e - 1
                break
            j += 1
        free = j + 1
        print("先物の5分足で見た2026年10〜12月の合図", np.datetime64(int(K.t[i]), "m"), "値幅", r4(100 * u[k], 2), "%　値動き", r4(100 * g, 2), "%", (j - i + 1) * 5, "分")
    print("12月の5分足の値幅の最大", r4(100 * np.nanmax(u[K.t.to_numpy() >= MN("2026-12-01")]), 3), "%")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    dict(days=days, check=check, count=count, run=run, ask=ask, mix=mix, three=three_markets, ratio=ratio, six=six)[sys.argv[5]]()
