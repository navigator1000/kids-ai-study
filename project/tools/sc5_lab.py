#!/usr/bin/env python3
"""金（XAUUSD）のスキャルピングの検証（2026-12-23、計画書 research/scalping3.md）。

BTC・ETH で選んだ設定を、選ぶ時に見ていない金でそのまま使う。合図・決済・取引の計算は第1部の sc_lab.py をそのまま使い、金の時間の並びだけをここで作る。

使い方（<暗号> は sc_lab.py run と sec まで済んだ第1部の場所、<金> は sc5_data.py spot で作った場所）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> picks      BTC・ETH の成績だけで選ばれる設定（picks.csv。金は見ない）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> lines      金で線に触れた分を書き出す（このあと sc5_data.py <金> secs XAU25 XAU26）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> check      道具の確かめ
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> run        本番と表（main.csv・table.csv・cross.csv・cost.csv・delay.csv・slip.csv・months.csv・all.csv）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> fakes 200  でたらめな入り（fakes.csv）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> quotes     2025年の本当の売値・買値で、本番の形を1回ずつ動かす（quotes.csv）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> rebg       後から足した確かめ：荒れた時の逆張り（REB）と同じ形を金で（reb_gold.csv）
  python3 -I -W ignore project/tools/sc5_lab.py <暗号> <金> rebnear    後から足した確かめ：その周りの設定（reb_near.csv）

時間の並び：平日だけをつなぎ、金曜の引け（ニューヨーク17時）の後ろに日曜の夜をつなぐ。1日は日本時間9時から24時間（1440分）。
"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc_lab as S  # noqa: E402
import numba as nb  # noqa: E402
import pandas as pd  # noqa: E402

GOLD = sys.argv[2] if len(sys.argv) > 2 else "."
OUT = os.path.join(HERE, "..", "research", "scalping3")
S.OUT = OUT
DAY, NM = S.DAY, S.NM
SEGS = ("XAU25", "XAU26")
RANGE = {"XAU25": ("2025-01-01", "2025-12-31"), "XAU26": ("2026-01-01", "2026-11-30")}
COSTG = 0.0002                                    # 金の往復の費用（想定）。Dukascopy の買値−売値の2025年の平均 0.018% を丸めた
CSEL = 0.0004                                     # BTC・ETH で設定を選ぶ時の費用（値動きに対する重さが金の 0.02% と同じ）
SETC = ("BTC", "ETH")
SKIP = ("FLOW", "LEAD")                           # 金では使えない合図（成行の偏りのデータがない・相手の銘柄がない）
FAMS = [f for f in S.FAMS if f not in SKIP]
TASKS = [(f, t) for f, t in S.TASKS if f in FAMS]
PER = S.NX * S.NG * S.NF
T25, T26 = np.arange(97, 108), np.arange(109, 119)   # 2025年2〜12月、2026年2〜11月（2017年1月＝0）
TM = np.r_[T25, T26]
YB = {2025: 96, 2026: 108}
DL = ("線ちょうど", 1, 2, 3, 5, 10, 30)            # 約定の遅さ（秒）
MAINJ = 1                                         # 本番は1秒後
NY = "America/New_York"
FULL = ("2025-01-01", "2025-04-18", "2025-12-25", "2026-01-01", "2026-04-03")       # 1日休み（前の日の18時から）
EARLY = {870: ("2025-01-20", "2025-02-17", "2025-05-26", "2025-06-19", "2025-09-01", "2025-11-27",
               "2026-01-19", "2026-02-16", "2026-05-25", "2026-06-19", "2026-09-07", "2026-11-26"),
         780: ("2025-07-04", "2026-07-03"), 885: ("2025-11-28", "2026-11-27"), 825: ("2025-12-24",)}   # 早じまい（ニューヨーク時間の分）


# ---------------------------------------------------------------- 金の時間の並び
def is_open(m):
    """1970年からの分 m に市場が開いているか（ニューヨーク時間の決まりと休み）"""
    t = pd.DatetimeIndex(np.asarray(m).astype("datetime64[m]").astype("datetime64[s]")).tz_localize("UTC").tz_convert(NY)
    wd, hm = t.dayofweek.to_numpy(), t.hour.to_numpy() * 60 + t.minute.to_numpy()
    day = t.tz_localize(None).normalize().to_numpy().astype("datetime64[D]")
    o = ~((wd == 5) | ((wd == 4) & (hm >= 1020)) | ((wd == 6) & (hm < 1080)) | ((hm >= 1020) & (hm < 1080)))
    for d in FULL:
        d = np.datetime64(d)
        o &= ~(((day == d) & (hm < 1080)) | ((day == d - 1) & (hm >= 1080)))
    for cut, ds in EARLY.items():
        o &= ~(np.isin(day, np.array(ds, "datetime64[D]")) & (hm >= cut) & (hm < 1080))
    return o


def source(a):
    if a == "XAU25":
        z = np.load(os.path.join(GOLD, "XAU25_1m.npz"))
        return z["X"][:, :5], z["ok"], int(z["t0"])
    m = np.load(os.path.join(S.DST, "um_XAUUSDT_meta.npz"))
    X = np.load(os.path.join(S.DST, "um_XAUUSDT.npy"), mmap_mode="r")
    return np.asarray(X[:, :5]), np.asarray(m["ok"]) & (np.asarray(X[:, 5]) > 0), int(m["t0"])


def axis(a, X=None, ok=None, t0=None):
    """平日だけの並び。金曜の引けの後ろは日曜の夜。開いている時間が6時間より短い日は並びから外す"""
    if X is None:
        X, ok, t0 = source(a)
    d = pd.bdate_range(*RANGE[a]).to_numpy().astype("datetime64[D]")
    real = (d.astype("datetime64[m]").astype(np.int64)[:, None] + np.arange(DAY)[None])
    t = pd.DatetimeIndex(real.ravel().astype("datetime64[m]").astype("datetime64[s]")).tz_localize("UTC").tz_convert(NY)
    late = (t.dayofweek.to_numpy() == 4) & (t.hour.to_numpy() >= 17)
    real = (real.ravel() + np.where(late, 2 * DAY, 0)).reshape(real.shape)
    op = is_open(real.ravel()).reshape(real.shape)
    keep = op.sum(1) >= 360
    real, op, d = real[keep].ravel(), op[keep].ravel(), d[keep]
    j = real - t0
    has = (j >= 0) & (j < len(X))
    good = np.zeros(len(real), bool)
    good[has] = ok[j[has]]
    good &= op
    x = {k: np.zeros(len(real)) for k in "ohlcv"}
    for i, k in enumerate("ohlcv"):
        x[k][good] = X[j[good], i]
    last = np.maximum.accumulate(np.where(good, np.arange(len(real)), 0))
    first = int(np.flatnonzero(good)[0])
    last = np.maximum(last, first)
    for k in "ohl":
        x[k][~good] = x["c"][last[~good]]
    x["c"][~good] = x["c"][last[~good]]
    x.update(b=np.zeros(len(real)), ok=good, open=op, real=real, dates=d)
    return x


def ffill(y):
    k = np.maximum.accumulate(np.where(np.isfinite(y), np.arange(len(y)), 0))
    return np.nan_to_num(y[k])


def gbase(x, cost=COSTG):
    """量・5分間の値幅・月・入ってよい分。足から作る合図のために、閉まっている分を抜いた並び（xc）も持つ"""
    n = len(x["o"])
    atr = S.days_atr(x)[4]
    x["w"] = x["o"] / np.repeat(atr, DAY)
    ix = np.flatnonzero(x["open"])
    xc = {k: x[k][ix] for k in "ohlcvb"}
    pc = S.lag(xc["c"], 5)
    tr5 = np.fmax(S.rmax(xc["h"], 5), pc) - np.fmin(S.rmin(xc["l"], 5), pc)
    u = np.full(n, np.nan)
    u[ix] = np.nan_to_num(S.rmean(tr5, 240) / xc["c"])
    x["u"] = ffill(u)
    x["mon"] = (x["real"].astype("datetime64[m]").astype("datetime64[M]").astype(int) - (2017 - 1970) * 12).astype(np.int64)
    c = np.r_[0, np.cumsum(x["open"])]
    can = np.zeros(n, bool)
    i = np.arange(1, n - S.MAXH - 1)
    can[i] = (c[i + S.MAXH + 1] - c[i - 1] == S.MAXH + 2) & x["ok"][i] & x["ok"][i - 1]     # 入る前の分から60分後までずっと開いている
    can[:S.WARM] = False
    x["can"] = can & np.isfinite(x["w"])
    x["cost"] = cost
    x["ix"], x["xc"], x["row"] = ix, xc, ix // DAY
    return x


# ---------------------------------------------------------------- 合図
def vwap(xc, row, tf):
    """その日（日本時間9時から）の VWAP。第1部と同じ式で、日の区切りだけを実際の日付にする"""
    b = S.bars(xc, tf)
    c, n = b["c"], len(b["c"])
    r = row[:n * tf:tf]
    tp = (b["h"] + b["l"] + c) / 3
    cv, c1, c2 = (pd.Series(q).groupby(r).cumsum().to_numpy() for q in (b["v"], b["v"] * tp, b["v"] * tp * tp))
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = c1 / cv
        sd = np.sqrt(np.maximum(c2 / cv - vw * vw, 0))
    late = pd.Series(np.ones(n)).groupby(r).cumsum().to_numpy() - 1 >= 60 // tf
    k, d = S.flipped(np.nan_to_num(np.sign(c - vw)))
    q = late[k]
    yield "抜けた", k[q], d[q]
    for m in (2, 3):
        yield f"{m}σ離れた", *S.first(S.sign3(late & (sd > 0) & (c > vw + m * sd), late & (sd > 0) & (c < vw - m * sd)))


def sessions(dates):
    out = {}
    for name, tz, hm in (("東京", "Asia/Tokyo", "09:00"), ("ロンドン", "Europe/London", "08:00"), ("ニューヨーク", NY, "09:30")):
        d = pd.DatetimeIndex(dates.astype("datetime64[s]"))
        u = pd.DatetimeIndex(pd.to_datetime(d.strftime("%Y-%m-%d ") + hm)).tz_localize(tz).tz_convert("UTC").tz_localize(None)
        out[name] = np.arange(len(d)) * DAY + ((u - d) / pd.Timedelta(minutes=1)).to_numpy().astype(np.int64)
    return out


def gsignals(fam, tf, x):
    """(名前, 並びの上の合図の分, 向き, 線の値段か None) を順に返す。入るのは次の分"""
    n = len(x["o"])
    if fam == "CLOCK":
        it = ((nm, k, d, None) for nm, k, d in S.fam_clock(n))
    elif fam == "OPENR":
        it = ((f"{nm}・{ln}分", *S.nb_openr(x["o"], x["h"], x["l"], st, ln, 120)) for nm, st in sessions(x["dates"]).items() for ln in (5, 15, 30))
    elif fam == "HILO":                            # 「過去1時間」は開いている時間で数える
        it = ((nm, x["ix"][k], d, f) for nm, k, d, f in S.fam_b("HILO", x["xc"]))
    elif fam in S.B_FAMS:
        it = S.fam_b(fam, x)
    else:
        g = vwap(x["xc"], x["row"], tf) if fam == "VWAP" else S.fam_a(fam, tf, x["xc"], None)
        it = ((nm, x["ix"][(k.astype(np.int64) + 1) * tf - 1], d, None) for nm, k, d in g)
    for nm, k, d, f in it:
        q = k < n - 1
        yield nm, k[q].astype(np.int64), np.asarray(d, np.int8)[q], None if f is None else f[q]


def touch(x, sec, k, d, f):
    """1秒足で線に触れた秒を探し、遅れごとの約定の値段を返す（[合図, 遅れ]。見つからない時は nan）"""
    P = np.full((len(k), len(DL)), np.nan)
    m = x["real"][k]
    p = np.searchsorted(sec["t"], m)
    p[p >= len(sec["t"])] = 0
    has = sec["t"][p] == m
    q = sec["x"][p]
    hit = np.where(d[:, None] > 0, q[:, :60, 1] >= f[:, None] - 1e-9, q[:, :60, 2] <= f[:, None] + 1e-9) & has[:, None]
    j = np.where(hit.any(1), hit.argmax(1), -1)
    r = np.arange(len(k))
    P[:, 0] = f
    for i, g in enumerate(DL[1:]):
        P[:, i + 1] = q[r, np.maximum(j, 0) + g, 0]
    P[j < 0] = np.nan
    return P, j


def settings2(x, T, k, d, af, ar, delay=0):
    """決済×絞り×向き。抜けた向き（af）と逆の向き（ar）で、線で入った分の得を分ける"""
    out = np.zeros((S.NX, S.NG, S.NF, 6, NM))
    for e, (RL, RS, dl, ds, H) in enumerate(T):
        for g, m in enumerate(S.GATES):
            for f, s in enumerate(S.FLIPS):
                S.acc(k, d, af if s > 0 else ar, s, RL, S.Z32 if RS is None else RS, S.Z8 if dl is None else dl, S.Z8 if ds is None else ds,
                      H, x["u"], m * x["cost"], x["w"], x["can"], x["mon"], x["cost"], delay, out[e, g, f])
    return out


def adjs(o1, d, f, p):
    """入る分の始値 o1 に対する得。抜けた向きは遅れた約定 p、逆の向きは線の指値なので p が線より有利でも線の値段 f まで"""
    r = np.where(d > 0, np.minimum(p, f), np.maximum(p, f))       # 逆の向き：上に抜けた時は売り（低い方）、下に抜けた時は買い（高い方）
    return (o1 - p) / o1, (o1 - r) / o1


G = {}


def gsetup():
    for a in SEGS:
        G[a] = gbase(axis(a))
        G[a]["T"] = S.tables(G[a])
        p = os.path.join(GOLD, f"s1_{a}.npz")
        if os.path.exists(p):
            z = np.load(p)
            G[a]["sec"] = dict(t=z["t"], x=z["x"])


def work(job):
    """1つのなかま・足の、全部の設定。jd＝約定の遅さの番号、md＝足の確定から入るまでの遅れ（分）、shift＝でたらめ（日）"""
    a, fam, tf, jd, md, shift = job
    x = G[a]
    n = len(x["o"])
    names, res, miss = [], [], 0
    for nm, k, d, f in gsignals(fam, tf, x):
        z = np.zeros(len(k))
        af = ar = z
        if shift:
            k = (k + shift * DAY) % n
            q = np.argsort(k, kind="stable")
            k, d = k[q], d[q]
            q = k < n - 1
            k, d = k[q], d[q]
            af = ar = np.zeros(len(k))
        elif f is not None:
            P, _ = touch(x, x["sec"], k, d, f)
            q = np.isfinite(P[:, jd])
            miss += int((~q & x["can"][k + 1]).sum())
            k, d, f, P = k[q], d[q], f[q], P[q]
            af, ar = adjs(x["o"][k + 1], d, f, P[:, jd])
        res.append(settings2(x, x["T"], k, d, af, ar, 0 if f is not None else md).astype(np.float32))
        names.append(nm)
    return job, names, np.stack(res), miss


def compute(pool, jd=MAINJ, md=0, shifts=None, tasks=TASKS):
    """{銘柄: [合図, 決済, 絞り, 向き, 6, 月]} と合図の名前の並び"""
    jobs = [(a, f, t, jd, md, shifts[a] if shifts else 0) for a in SEGS for f, t in tasks]
    got, miss = {}, 0
    for job, names, res, ms in pool.imap_unordered(work, sorted(jobs, key=lambda j: j[2] != 1)):
        got[job[:3]] = names, res
        miss += ms
    meta = [(f, t, nm) for f, t in tasks for nm in got[(SEGS[0], f, t)][0]]
    assert meta == [(f, t, nm) for f, t in tasks for nm in got[(SEGS[1], f, t)][0]]
    return meta, sum(np.concatenate([got[(a, f, t)][1] for f, t in tasks]).astype(np.float64) for a in SEGS), miss


# ---------------------------------------------------------------- BTC・ETH で選ぶ
def crypto():
    """第1部の成績（足の確定で入る形と、線の形）。前の日の高値・安値だけは、触れて1秒後の約定で数え直したものに入れ替える"""
    p = os.path.join(GOLD, "crypto_pdhl.npz")
    if not os.path.exists(p):
        S.setup()
        got = {}
        for a in SETC:
            x = S.G[a]
            z = np.load(os.path.join(S.DST, f"s1_{a}.npz"))
            sec = dict(zip(z["t"].tolist(), z["x"]))
            r = []
            for off in (0, 720):
                k, d, f = S.day_lines(x, off, 1)
                P, _ = S.touch(x, sec, k, d, f)
                q = np.isfinite(P[:, 2])
                k, d, f, P = k[q].astype(np.int64), d[q], f[q], P[q]
                r.append(settings2(x, x["T"], k, d, *adjs(x["o"][k + 1], d, f, P[:, 2])))
            got[a] = np.stack(r)
        np.savez(p, **got)
        S.G.clear()
    meta, R = S.loadrun(0)
    z = np.load(p)
    i = [j for j, m in enumerate(meta) if m[0] == "PDHL"]
    keep = [j for j, m in enumerate(meta) if m[0] not in SKIP]
    for a in SETC:
        R[a] = R[a].astype(np.float64)
        R[a][i] = z[a]
        R[a] = R[a][keep]
    return [meta[j][:3] for j in keep], R


def groups(meta):
    fam = np.repeat([FAMS.index(m[0]) for m in meta], PER)
    g = {f: np.flatnonzero(fam == i) for i, f in enumerate(FAMS)}
    g["全部"] = np.arange(len(fam))
    return g


def label(meta, i):
    f, t, nm = meta[i // PER]
    e, g, s = np.unravel_index(i % PER, (S.NX, S.NG, S.NF))
    return (f"{S.FAMS[f]}（{'' if f in S.B_FAMS + ('CLOCK',) else f'{t}分足・'}{nm}）{'そのまま' if s == 0 else '逆の向き'}・{S.EXITS[e]}"
            + (f"・値幅が費用の{S.GATES[g]}倍以上" if g else ""))


def cpicks():
    """{(なかま, 選ぶ数): {年: 設定の番号の並び}}"""
    meta, R = crypto()
    net, cnt = S.parts(R, SETC, c=CSEL)
    gr = groups(meta)
    out = {}
    for K in S.KS:
        for g, p in S.pick(net, cnt, K, gr).items():
            out[(g, K)] = {y: dict(p)[b] for y, b in YB.items()}
    return meta, out, net, cnt


def picks():
    meta, pk, net, cnt = cpicks()
    rows = []
    for (g, K), p in pk.items():
        for y, ix in p.items():
            for j, i in enumerate(ix.tolist()):
                b = YB[y]
                rows.append(dict(なかま=g, 名前=S.FAMS.get(g, "全部の中から選ぶ"), 選ぶ数=K, 年=y, 順位=j + 1, 設定=label(meta, i), 番号=i,
                                 BTC_ETHの安定度=S.r4(S.stab(net[i, S.M0:b]), 2), BTC_ETHの年の回数=S.r4(cnt[i, S.M0:b].sum() / ((b - S.M0) / 12), 0)))
    S.writer("picks.csv", rows)
    for r in rows:
        if r["なかま"] == "PDHL" and r["選ぶ数"] == 3:
            print(r["年"], r["順位"], r["設定"], "安定度", r["BTC_ETHの安定度"], "年", r["BTC_ETHの年の回数"], "回")


# ---------------------------------------------------------------- 本番と表
def st3(x):
    return S.stab(x[TM]), S.stab(x[T25]), S.stab(x[T26])


def follow(net, p):
    x = np.zeros(NM)
    for y, t in ((2025, T25), (2026, T26)):
        if len(p[y]):
            x[t] = net[p[y]][:, t].mean(0)
    return x


def verdict(a, b, c, s2):
    return "★（仮）" if a >= 1 and b >= 0.5 and c >= 0.5 and s2 >= 0.5 else ("△" if a >= 0.5 and s2 >= 0 else "×")


def score(Q, p, c=COSTG):
    """Q＝[設定, 6, 月]。費用 c と2c の時の成績"""
    n1, n2 = Q[:, 0] - c * Q[:, 1], Q[:, 0] - 2 * c * Q[:, 1]
    x = follow(n1, p)
    a, b, h = st3(x)
    s2 = st3(follow(n2, p))[0]
    return x, a, b, h, s2


def line(Q, p, c=COSTG):
    x, a, b, h, s2 = score(Q, p, c)
    g, un, n = follow(Q[:, 0], p)[TM], follow(Q[:, 1], p)[TM], follow(Q[:, 2], p)[TM]
    return dict(判定=verdict(a, b, h, s2), 安定度_21か月=S.r4(a, 2), 二〇二五年=S.r4(b, 2), 二〇二六年=S.r4(h, 2), 費用2倍=S.r4(s2, 2),
                年の増え方パーセント=S.r4(x[TM].mean() * 6, 2), 最大の落ち込みパーセント=S.r4(S.maxdd(x[TM]), 2), 年の取引回数=S.r4(n.sum() / 21 * 12, 0),
                一回の動き_費用の前パーセント=S.r4(100 * g.sum() / un.sum() if un.sum() else np.nan))


def cross(Q, cnt, gr, K, c=COSTG):
    """片方の年で選び、もう片方で試す"""
    net = Q[:, 0] - c * Q[:, 1]
    p = {}
    for y, learn in ((2026, T25), (2025, T26)):
        tr = net[:, learn]
        sc = np.where((cnt[:, learn].sum(1) / (len(learn) / 12) >= S.MINCNT) & (tr.mean(1) > 0), S.st_rows(tr), -np.inf)
        for g, ix in gr.items():
            s = sc[ix]
            k = np.argsort(-s, kind="stable")[:K]
            p.setdefault(g, {})[y] = ix[k[np.isfinite(s[k])]]
    return p


def pool4():
    return S.get_context("fork").Pool(4)


def run():
    t0 = time.time()
    meta, pk, *_ = cpicks()
    gsetup()
    print(f"準備 {time.time() - t0:.0f}秒", flush=True)
    gr = groups(meta)
    main = pk[("PDHL", 3)]
    with pool4() as pool:
        m2, R, miss = compute(pool)
        assert m2 == meta
        print(f"1秒後の約定 {time.time() - t0:.0f}秒、触れた秒が見つからない線 {miss}", flush=True)
        _, D1, _ = compute(pool, md=1, tasks=[t for t in TASKS if t[0] not in S.B_FAMS])
        LT = [t for t in TASKS if t[0] in S.B_FAMS]
        late = {DL[j]: compute(pool, jd=j, tasks=LT)[:2] for j in range(len(DL)) if j != MAINJ}
    print(f"遅れの分 {time.time() - t0:.0f}秒", flush=True)
    Q = R.reshape(-1, 6, NM)
    np.savez(os.path.join(GOLD, "run.npz"), Q=Q.astype(np.float32), meta=np.array(meta, dtype=object))
    # 本番
    row = dict(形="本番：前の日の高値・安値の線、BTC・ETH で選んだ3つ、1秒後の約定", 往復の費用パーセント=COSTG * 100, **line(Q, main))
    S.writer("main.csv", [row])
    print(row, flush=True)
    # 表：BTC・ETH で選んだ設定
    rows, mon = [], []
    b1 = {m: i for i, m in enumerate([m for m in meta if m[0] not in S.B_FAMS])}
    D = np.zeros_like(R)
    for i, m in enumerate(meta):
        if m in b1:
            D[i] = D1[b1[m]]
    D = D.reshape(-1, 6, NM)
    lm = [m for m in meta if m[0] in S.B_FAMS]
    L3 = R.copy()
    for i, m in enumerate(meta):
        if m in lm:
            L3[i] = late[3][1][late[3][0].index(m)]
    L3 = L3.reshape(-1, 6, NM)
    for (g, K), p in pk.items():
        r = dict(なかま=g, 名前=S.FAMS.get(g, "全部の中から選ぶ"), 選ぶ数=K, **line(Q, p))
        x = follow(Q[:, 0] - COSTG * Q[:, 1], p)
        ln = g in S.B_FAMS or g == "全部"
        r["遅れた時"] = S.r4(st3(follow((L3 if ln else D)[:, 0] - COSTG * (L3 if ln else D)[:, 1], p))[0], 2)
        r["遅れの中身"] = "3秒後" if ln else "1分後"
        r["費用001"] = S.r4(score(Q, p, 0.0001)[1], 2)
        rows.append(r)
        mon.append(dict(なかま=g, 選ぶ数=K, **{f"{2017 + i // 12}-{i % 12 + 1:02d}": S.r4(x[i]) for i in TM}))
    rows.sort(key=lambda r: -r["安定度_21か月"])
    S.writer("table.csv", rows)
    S.writer("months.csv", mon)
    # 参考：金の片方の年で選び、もう片方で試す
    rows = []
    for K in S.KS:
        for g, p in cross(Q, Q[:, 2], gr, K).items():
            rows.append(dict(なかま=g, 名前=S.FAMS.get(g, "全部の中から選ぶ"), 選ぶ数=K, **line(Q, p), 費用001=S.r4(score(Q, cross(Q, Q[:, 2], {g: gr[g]}, K, 0.0001)[g], 0.0001)[1], 2),
                             二〇二五年に選んだ1位=label(meta, int(p[2026][0])) if len(p[2026]) else "", 二〇二六年に選んだ1位=label(meta, int(p[2025][0])) if len(p[2025]) else ""))
    rows.sort(key=lambda r: -r["安定度_21か月"])
    S.writer("cross.csv", rows)
    # 費用の段（本番と、表の選ぶ数3の行）
    rows = []
    for g in ("PDHL", "HILO", "ROUND", "ATRB", "OPENR", "BREAK", "全部"):
        for c in (0.0, 0.00005, 0.0001, 0.0002, 0.0003, 0.0004):
            x, a, b, h, s2 = score(Q, pk[(g, 3)], c)
            rows.append(dict(なかま=g, 往復の費用パーセント=round(c * 100, 4), 判定=verdict(a, b, h, s2), 安定度_21か月=S.r4(a, 2), 二〇二五年=S.r4(b, 2), 二〇二六年=S.r4(h, 2), 費用2倍=S.r4(s2, 2)))
    S.writer("cost.csv", rows)
    # 約定の遅さ（線の5つのなかま、選ぶ数3）
    rows = []
    for j, g_ in enumerate(DL):
        Z = R.copy()
        if j != MAINJ:
            for i, m in enumerate(meta):
                if m in lm:
                    Z[i] = late[g_][1][late[g_][0].index(m)]
        Z = Z.reshape(-1, 6, NM)
        for g in S.B_FAMS:
            r = line(Z, pk[(g, 3)])
            rows.append(dict(なかま=g, 約定=g_ if isinstance(g_, str) else f"{g_}秒後", **{k: r[k] for k in ("判定", "安定度_21か月", "二〇二五年", "二〇二六年", "費用2倍", "一回の動き_費用の前パーセント")}))
    S.writer("delay.csv", rows)
    # 線に触れた後の走り（設定を選ばない、全部の回の平均）
    rows = []
    for fam in S.B_FAMS:
        for a in SEGS + ("両方",):
            for nm in [m[2] for m in meta if m[0] == fam]:
                A = []
                for s_ in (SEGS if a == "両方" else (a,)):
                    x = G[s_]
                    k, d, f = next((k, d, f) for q, k, d, f in gsignals(fam, 1, x) if q == nm)
                    P, _ = touch(x, x["sec"], k, d, f)
                    w = x["can"][k + 1] & np.isfinite(P).all(1) & np.isin(x["mon"][k], TM)
                    o, d_ = x["o"], d[w]
                    A.append(np.c_[d_ * (P[w, 1] / f[w] - 1), d_ * (P[w, 3] / f[w] - 1), *[d_ * (o[k[w] + 1 + h] / P[w, 1] - 1) for h in (1, 5, 15, 30, 60)], d_ > 0])
                A = np.concatenate(A) * 100
                if len(A):
                    rows.append(dict(なかま=fam, 線=nm, 期間=a, 回数=len(A), 買いの割合=S.r4(A[:, 7].mean(), 1), すべり_1秒後=S.r4(A[:, 0].mean()), すべり_3秒後=S.r4(A[:, 1].mean()),
                                     **{f"残り_{h}分後": S.r4(A[:, 2 + i].mean()) for i, h in enumerate((1, 5, 15, 30, 60))}, 残り60分のt=S.r4(A[:, 6].mean() / (A[:, 6].std(ddof=1) / len(A) ** 0.5), 2)))
    S.writer("slip.csv", rows)
    # 1つずつの設定（選び直しなし）
    rows = []
    n = Q[:, 2][:, TM].sum(1)
    use = n / 21 * 12 >= S.MINCNT
    g0, g1, g2 = Q[:, 0][:, TM].sum(1), *((Q[:, 0] - c * Q[:, 1])[:, TM].sum(1) for c in (0.0001, COSTG))
    both = ((Q[:, 0] - COSTG * Q[:, 1])[:, T25].sum(1) > 0) & ((Q[:, 0] - COSTG * Q[:, 1])[:, T26].sum(1) > 0)
    for g, ix in gr.items():
        i = ix[use[ix]]
        rows.append(dict(なかま=g, 設定の数=len(i), 費用の前でプラス=int((g0[i] > 0).sum()), 費用001でプラス=int((g1[i] > 0).sum()), 費用002でプラス=int((g2[i] > 0).sum()), 費用002で両方の年がプラス=int(both[i].sum())))
    S.writer("all.csv", rows)
    print(f"全部で {time.time() - t0:.0f}秒")


def fakes(n):
    """合図の時刻を日数だけずらして、同じ設定（BTC・ETH で選んだもの）で数える。線で入った分の得はなし"""
    t0 = time.time()
    meta, pk, *_ = cpicks()
    gsetup()
    rng = np.random.default_rng(20261223)
    nd = {a: len(G[a]["o"]) // DAY for a in SEGS}
    A = np.zeros((n, len(pk), 5))
    gr = groups(meta)
    ck = [(g, K) for K in S.KS for g in gr]
    C = np.zeros((n, len(ck), 5))                    # 片方の年で選び、もう片方で試す形（結果を見た後に足した）
    with pool4() as pool:
        for z in range(n):
            m2, R, _ = compute(pool, shifts={a: int(rng.integers(10, nd[a] - 10)) for a in SEGS})
            Q = R.reshape(-1, 6, NM)
            for i, p in enumerate(pk.values()):
                _, a, b, h, s2 = score(Q, p)
                A[z, i] = a, b, h, s2, verdict(a, b, h, s2) == "★（仮）"
            i = 0
            for K in S.KS:
                for g, p in cross(Q, Q[:, 2], gr, K).items():
                    assert ck[i] == (g, K)
                    _, a, b, h, s2 = score(Q, p)
                    C[z, i] = a, b, h, s2, verdict(a, b, h, s2) == "★（仮）"
                    i += 1
            if z % 25 == 0:
                print(z, f"{time.time() - t0:.0f}秒", flush=True)
    np.save(os.path.join(GOLD, "fakes.npy"), A)
    np.save(os.path.join(GOLD, "fakes_cross.npy"), C)
    xc, rows = pd.read_csv(os.path.join(OUT, "cross.csv")), []
    for i, (g, K) in enumerate(ck):
        v, r = C[:, i, 0], xc[(xc["なかま"] == g) & (xc["選ぶ数"] == K)].iloc[0]
        rows.append(dict(なかま=g, 選ぶ数=K, 回数=n, 真ん中=S.r4(np.median(v), 2), 上から5パーセント=S.r4(np.quantile(v, 0.95), 2), 一番上=S.r4(v.max(), 2), 星になった割合=S.r4(100 * C[:, i, 4].mean(), 1),
                         本物=r["安定度_21か月"], 本物以上の割合=S.r4(100 * (v >= r["安定度_21か月"]).mean(), 1)))
    S.writer("fakes_cross.csv", rows)
    st = C[:, :, 4].sum(1)
    print("片方の年で選ぶ形：でたらめ1回あたりの★の数 平均", round(float(st.mean()), 2), "95%点", float(np.quantile(st, 0.95)), "一番多い", int(st.max()), "　本物", int((xc["判定"] == "★（仮）").sum()),
          "　75行で一番高い安定度の95%点", round(float(np.quantile(C[:, :, 0].max(1), 0.95)), 2), "本物の一番上", xc["安定度_21か月"].max())
    tb = pd.read_csv(os.path.join(OUT, "table.csv"))
    rows = []
    for i, (g, K) in enumerate(pk):
        v, r = A[:, i, 0], tb[(tb["なかま"] == g) & (tb["選ぶ数"] == K)].iloc[0]
        rows.append(dict(なかま=g, 選ぶ数=K, 回数=n, 真ん中=S.r4(np.median(v), 2), 上から5パーセント=S.r4(np.quantile(v, 0.95), 2), 一番上=S.r4(v.max(), 2), 星になった割合=S.r4(100 * A[:, i, 4].mean(), 1),
                         本物=r["安定度_21か月"], 本物以上の割合=S.r4(100 * (v >= r["安定度_21か月"]).mean(), 1)))
    S.writer("fakes.csv", rows)
    st = A[:, :, 4].sum(1)
    print("でたらめ1回あたりの★の数：平均", round(float(st.mean()), 2), "95%点", float(np.quantile(st, 0.95)), "一番多い", int(st.max()), "　本物の★の数", int((tb["判定"] == "★（仮）").sum()))
    print([r for r in rows if r["なかま"] == "PDHL" and r["選ぶ数"] == 3], f"{time.time() - t0:.0f}秒")


def lines():
    for a in SEGS:
        x = gbase(axis(a))
        ev = [k for f in S.B_FAMS for _, k, _, _ in gsignals(f, 1, x)]
        k = np.unique(np.concatenate(ev))
        np.save(os.path.join(GOLD, f"ev_{a}.npy"), x["real"][k])
        print(a, "日数", len(x["dates"]), "開いている分", int(x["open"].sum()), "その中で値のない分", int((x["open"] & ~x["ok"]).sum()), "線に触れた分", len(k))


# ---------------------------------------------------------------- 2025年の本当の売値・買値で動かす
@nb.njit(cache=True)
def nb_quotes(t, ask, bid, i0, side, up, unit, sl, tp, t_exit, wait):
    """線に触れた時刻から wait ミリ秒後の値段で入り、時間か損切り・利確で出る。戻り値＝(入った値段, 出た値段, 触れた番号)"""
    n = len(t)
    i = i0
    while i < n and ((side > 0 and ask[i] < up) or (side < 0 and bid[i] > up)):
        i += 1
    j = i
    while j + 1 < n and t[j + 1] <= t[i] + wait:
        j += 1
    e = ask[j] if side > 0 else bid[j]
    s = e * (1 - side * sl * unit) if sl > 0 else -side * 1e18
    g = e * (1 + side * tp * unit) if tp > 0 else side * 1e18
    k = j + 1
    while k < n and t[k] < t_exit:
        q = bid[k] if side > 0 else ask[k]
        if (q - s) * side <= 0:
            return e, q, i
        if (q - g) * side >= 0:
            return e, g, i
        k += 1
    k = min(k, n - 1)
    return e, (bid[k] if side > 0 else ask[k]), i


def quotes():
    """本番の形の2025年分。前の日の高値・安値は売値の足（チャートの足）で引き、買いの逆指値は買値が、売りの逆指値は売値が線に届いた時に出る"""
    meta, pk, *_ = cpicks()
    f = sorted(glob.glob(os.path.join(GOLD, "spot", "*_t.npy")))
    t = np.concatenate([np.load(q) for q in f])
    p = np.concatenate([np.load(q.replace("_t.npy", "_p.npy")) for q in f])
    ask, bid = p[:, 0] * 0.001, p[:, 1] * 0.001
    del p
    from sc5_data import minute_bars
    z = np.load(os.path.join(GOLD, "XAU25_1m.npz"))
    b_ = np.round(bid * 1000).astype(np.int32)
    B = minute_bars(t, np.stack([b_, b_], 1), int(z["t0"]), len(z["X"]))
    A = minute_bars(t, np.stack([np.round(ask * 1000).astype(np.int32)] * 2, 1), int(z["t0"]), len(z["X"]))
    x, xb, xa = gbase(axis("XAU25")), axis("XAU25", np.nan_to_num(B[:, :5]), z["ok"], int(z["t0"])), axis("XAU25", np.nan_to_num(A[:, :5]), z["ok"], int(z["t0"]))
    rows, det = [], []
    for wait in (0, 1000, 3000, 10000):
        tot = []
        for i in pk[("PDHL", 3)][2025].tolist():
            (_, _, nm), (e, g, s) = meta[i // PER], np.unravel_index(i % PER, (S.NX, S.NG, S.NF))
            off = 0 if nm.startswith("9時") else 720
            flip = S.FLIPS[s]
            assert flip == 1, "逆の向きは、この数え方では扱わない"
            _, dh, dl, _, _ = S.days_atr(xb, off)
            H = S.TIMES[e] if e < len(S.TIMES) else 60
            sl, tp = (0, 0) if e < len(S.TIMES) else S.SLTP[e - len(S.TIMES)]
            free, got = 0, []
            ev = []
            for r in range(1, len(dh)):               # 1日ごとに、上と下の線へ初めて届いた分を探す
                s0 = off + r * DAY
                q = slice(s0, min(s0 + DAY, len(x["o"])))
                for side, lv in ((1, dh[r - 1]), (-1, dl[r - 1])):
                    start = xa["o"][s0] if side > 0 else xb["o"][s0]
                    if (start - lv) * side > 0:
                        continue
                    hit = np.flatnonzero((xa["h"][q] >= lv) & x["ok"][q]) if side > 0 else np.flatnonzero((xb["l"][q] <= lv) & x["ok"][q])
                    if len(hit):
                        ev.append((s0 + int(hit[0]), side, lv))
            for k, side, lv in sorted(ev):
                if k + 1 >= len(x["can"]) or not x["can"][k + 1] or k + 1 < free or x["u"][k] < S.GATES[g] * COSTG or x["mon"][k] not in T25:
                    continue
                i0 = np.searchsorted(t, x["real"][k] * 60000)
                en, exi, _ = nb_quotes(t, ask, bid, i0, side, lv, x["u"][k], sl, tp, (x["real"][k + 1 + H]) * 60000, wait)
                r_ = side * (exi / en - 1)
                got.append((x["mon"][k], r_ * x["w"][k + 1], r_, side))
                free = k + 1 + H                      # 損切り・利確でも、次は60分後から（第1部より少し控えめ）
            got = np.array(got)
            tot.append(np.bincount(got[:, 0].astype(int), got[:, 1], NM))
            det.append(dict(設定=label(meta, i), 約定の遅れミリ秒=wait, 回数=len(got), 一回の平均パーセント=S.r4(100 * got[:, 2].mean()), 勝率=S.r4(100 * (got[:, 2] > 0).mean(), 1),
                            買いだけの平均=S.r4(100 * got[got[:, 3] > 0, 2].mean()), 売りだけの平均=S.r4(100 * got[got[:, 3] < 0, 2].mean()), 安定度_2025年=S.r4(S.stab(tot[-1][T25]), 2)))
        rows.append(dict(設定="3つの平均", 約定の遅れミリ秒=wait, 回数="", 一回の平均パーセント="", 勝率="", 買いだけの平均="", 売りだけの平均="", 安定度_2025年=S.r4(S.stab(np.mean(tot, 0)[T25]), 2)))
    S.writer("quotes.csv", rows + det)
    for r in rows + det:
        print(r)


def rebg():
    """後から足した確かめ：第2部の「荒れた時の逆張り（REB）」と同じ形を金に当てる。RSI（14本）20/80 の逆向き、次の分に入り60分後に出る。
    2025年は、入る時と出る時の本当の売値・買値でも数える（入るのは1秒・10秒・60秒後）"""
    t = np.concatenate([np.load(q) for q in sorted(glob.glob(os.path.join(GOLD, "spot", "*_t.npy")))])
    pr = np.concatenate([np.load(q) for q in sorted(glob.glob(os.path.join(GOLD, "spot", "*_p.npy")))])
    xs = {a: gbase(axis(a)) for a in SEGS}
    det = []
    for tf in (5, 1):
        for a, x in xs.items():
            k, d = next((k, d) for q, k, d, _ in gsignals("RSI", tf, x) if q == "14本20/80")
            for u0 in (0.0, 0.0006, 0.0009, 0.0012, 0.0015, 0.002, 0.0025):
                free = 0
                for q, s in zip(k.tolist(), (-d).tolist()):
                    i = q + 1
                    if i < free or i + 61 >= len(x["can"]) or not x["can"][i] or x["u"][q] < u0 or x["mon"][q] not in TM:
                        continue
                    free = i + 60
                    r = dict(足=tf, 絞り=100 * u0, 期間=a, 月=int(x["mon"][q]), 日=int(x["real"][i]) // DAY, 向き=int(s), u=x["u"][q], w=x["w"][i], g=s * (x["o"][i + 60] / x["o"][i] - 1))
                    if a == "XAU25":
                        for dl in (1, 10, 60):
                            j = np.searchsorted(t, [int(x["real"][i]) * 60000 + dl * 1000, int(x["real"][i + 60]) * 60000 + dl * 1000])
                            ask, bid = pr[j, 0] * 0.001, pr[j, 1] * 0.001
                            en, ex = (ask[0], bid[1]) if s > 0 else (bid[0], ask[1])
                            r[f"本当_{dl}秒"] = s * (ex / en - 1)
                            r[f"差_{dl}秒"] = float(((ask - bid) / bid).mean())
                    det.append(r)
    A = pd.DataFrame(det)
    tt = lambda v, day: (lambda e: v.mean() / (np.sqrt((e ** 2).sum()) / len(v)))(np.bincount(np.unique(day, return_inverse=True)[1], v - v.mean())) if len(v) > 2 else np.nan      # noqa: E731
    rows = []
    for (tf, u0), z in A.groupby(["足", "絞り"], sort=False):
        for nm, q in (("2年まとめて", z), ("2025年", z[z["期間"] == "XAU25"]), ("2026年", z[z["期間"] == "XAU26"]), ("買いだけ", z[z["向き"] > 0]), ("売りだけ", z[z["向き"] < 0])):
            ms = TM if nm not in ("2025年", "2026年") else (T25 if nm == "2025年" else T26)
            m = np.bincount(q["月"], (q.g - COSTG) * q.w, NM)[ms]
            r = dict(足=f"{tf}分", 値幅の下限パーセント=S.r4(u0), 期間=nm, 回数=len(q), 日数=q["日"].nunique(), 一回の動き_費用の前パーセント=S.r4(100 * q.g.mean()), t値=S.r4(tt(q.g.to_numpy(), q["日"].to_numpy()), 2),
                     費用を引いた後パーセント=S.r4(100 * (q.g.mean() - COSTG)), 勝率=S.r4(100 * (q.g > COSTG).mean(), 1), 安定度=S.r4(S.stab(m), 2), 動き割る値幅=S.r4(q.g.sum() / q.u.sum(), 2),
                     **{f"本当の売値買値_{dl}秒後パーセント": "" for dl in (1, 10, 60)}, その時の買値引く売値パーセント="")
            if nm == "2025年":
                for dl in (1, 10, 60):
                    r[f"本当の売値買値_{dl}秒後パーセント"] = S.r4(100 * q[f"本当_{dl}秒"].mean())
                r["その時の買値引く売値パーセント"] = S.r4(100 * q["差_1秒"].mean())
            rows.append(r)
    S.writer("reb_gold.csv", rows)
    print(pd.DataFrame(rows).to_string())


def rebnear():
    """後から足した確かめ：金の荒れた時の逆張りの、周りの設定・荒れ方の区切り・時間足に替えた形（reb_near.csv）"""
    xs = {a: gbase(axis(a)) for a in SEGS}
    for x in xs.values():                          # 荒れ方：u ÷ 前の30日（開いている時間で41,400分）の平均
        u = x["u"][x["ix"]]
        cs, i = np.r_[0.0, np.cumsum(u)], np.arange(len(u))
        lo = np.maximum(i - 41400, 0)
        x["rel"] = np.full(len(x["u"]), np.nan)
        x["rel"][x["ix"]] = np.where(i >= 13800, u / np.maximum((cs[i] - cs[lo]) / np.maximum(i - lo, 1), 1e-12), np.nan)

    def one(tf=5, n=14, lo=20, ph=0, H=60, u0=0.0012, dl=0, rel=(0, 99)):
        R = []
        for a, x in xs.items():
            c = x["xc"]["c"][ph:]
            r_ = S.rsi(c[:len(c) // tf * tf].reshape(-1, tf)[:, -1], n)
            k, d = S.first(S.sign3(r_ < lo, r_ > 100 - lo))
            k, free = x["ix"][(k + 1) * tf - 1 + ph], 0
            for q, s_ in zip(k.tolist(), d.tolist()):
                i = q + 1 + dl
                if i < free or i + H + 1 >= len(x["can"]) or not x["can"][q + 1] or x["u"][q] < u0 or x["mon"][q] not in TM or x["real"][i + H] - x["real"][q] != 1 + dl + H:
                    continue
                if rel != (0, 99) and not rel[0] < x["rel"][q] <= rel[1]:
                    continue
                free = i + H
                R.append((a, int(x["real"][i]) // DAY, s_, 100 * s_ * (x["o"][i + H] / x["o"][i] - 1)))
        return pd.DataFrame(R, columns=["a", "day", "s", "g"])

    def hourly(z0, w0):
        """直前の1時間の動きが、ふだんの1時間の値幅の z0 倍以上、直近4時間の値幅が w0 倍以上の時、次の1時間に逆へ"""
        R = []
        for a, x in xs.items():
            o = x["ix"][x["ok"][x["ix"]]]
            H = pd.DataFrame(dict(h=x["h"][o], l=x["l"][o], c=x["c"][o], o=x["o"][o], hr=x["real"][o] // 60)).groupby("hr").agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last")).reset_index()
            pc = H.c.shift()
            tr = (np.fmax(H.h, pc) - np.fmin(H.l, pc)) / H.c
            base = tr.rolling(690).mean().shift()
            z, w, mv = (H.c / pc - 1) / base, tr.rolling(4).mean() / base, H.c / pc - 1
            ok = (H.hr.shift(-1) - H.hr == 1) & (H.hr.shift(-2) - H.hr == 2) & (H.hr - H.hr.shift() == 1) & (z.abs() >= z0) & (w >= w0)
            q = H[ok]
            R.append(pd.DataFrame(dict(a=a, day=q.hr // 24, s=-np.sign(mv[ok]), g=-100 * np.sign(mv[ok]) * (H.o.shift(-2)[ok] / H.o.shift(-1)[ok] - 1))))
        return pd.concat(R)

    tt = lambda v, day: (lambda e: v.mean() / (np.sqrt((e ** 2).sum()) / len(v)))(np.bincount(np.unique(day, return_inverse=True)[1], v - v.mean())) if len(v) > 4 else np.nan      # noqa: E731
    J = [("本番の形", "5分足・14本・20/80・60分", one())]
    J += [("足の区切りをずらす", f"{p}分", one(ph=p)) for p in range(1, 5)] + [("足の長さ", f"{v}分足", one(tf=v)) for v in (1, 2, 3, 4, 6, 7, 10, 15)]
    J += [("RSI の本数と線", f"{n}本 {v}/{100 - v}", one(n=n, lo=v)) for n in (7, 10, 14, 21) for v in (15, 20, 25, 30)] + [("持つ時間", f"{v}分", one(H=v)) for v in (10, 15, 20, 30, 45)] + [("入る遅れ", f"{v}分", one(dl=v)) for v in (1, 2, 3, 5, 10, 15)]
    J += [("荒れの線", f"{v / 100:.2f}%", one(u0=v / 10000)) for v in (8, 9, 10, 11, 13, 14, 15, 16, 18)]
    J += [("ふだんの値幅の何倍か（下限なし）", f"{a}〜{b}倍" if b < 99 else f"{a}倍より上", one(u0=0, rel=(a, b))) for a, b in ((0, 0.75), (0.75, 1), (1, 1.25), (1.25, 1.5), (1.5, 2), (2, 99.1))]
    J += [("時間足に替える（1時間の動き・荒れ方）", f"{a}倍以上・{b}倍以上", hourly(a, b)) for a, b in ((1.0, 1.5), (1.5, 1.5), (1.5, 2.0), (2.0, 2.0), (3.0, 2.0))]
    rows = [dict(変えた所=a, 中身=b, 回数=len(q), 一回の動き_費用の前パーセント=S.r4(q.g.mean()), t値=S.r4(tt(q.g.to_numpy(), q.day.to_numpy()), 2), 二〇二五年=S.r4(q.g[q.a == "XAU25"].mean()), 二〇二六年=S.r4(q.g[q.a == "XAU26"].mean()),
                 買い=S.r4(q.g[q.s > 0].mean()), 売り=S.r4(q.g[q.s < 0].mean())) for a, b, q in J]
    S.writer("reb_near.csv", rows)
    print(pd.DataFrame(rows).to_string())


# ---------------------------------------------------------------- 確かめ
def check():
    rng = np.random.default_rng(5)
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    X, ok, t0 = source("XAU25")
    m = t0 + np.arange(len(X))
    op = is_open(m)
    print(bad((ok & ~op).sum() == 0 and (op & ~ok).mean() < 0.001), "開いている時間の決まり（2025年）：外で値が動いた分", int((ok & ~op).sum()), "、中で値のない分", int((op & ~ok).sum()), "/", int(op.sum()))
    gsetup()
    for a in SEGS:
        x = G[a]
        X, ok, t0 = source(a)
        n = len(x["o"])
        # 並び：でたらめな500分を、日付から素朴に引き直す
        e = 0
        for i in rng.integers(0, n, 500).tolist():
            d, mi = x["dates"][i // DAY], i % DAY
            r = pd.Timestamp(d) + pd.Timedelta(minutes=mi)
            q = r.tz_localize("UTC").tz_convert(NY)
            if q.dayofweek == 4 and q.hour >= 17:
                r += pd.Timedelta(days=2)
            j = int(r.value // 60_000_000_000) - t0
            v = bool(ok[j]) and bool(is_open(np.array([j + t0]))[0])
            e += int(x["real"][i] != j + t0 or v != x["ok"][i] or (v and not np.array_equal([x[k][i] for k in "ohlc"], X[j, :4])))
        # 閉まっている分に値が動いていないか、入ってよい分の後ろ60分が全部開いているか
        c = np.flatnonzero(x["can"])
        w = rng.choice(c, 300)
        e2 = sum(int(not x["open"][i - 1:i + 61].all() or x["real"][i + 60] - x["real"][i] != 60) for i in w.tolist())
        print(bad(e == 0 and e2 == 0), a, "並び500か所の食い違い", e, "、入ってよい分300か所の食い違い", e2, "、日数", len(x["dates"]))
        # ATR：日ごとの高値・安値を pandas で作り直す（並びの1日＝日付ごと。日曜の夜は金曜に入れる）
        s = pd.DataFrame(dict(t=pd.to_datetime(np.arange(len(X)) * 60 + t0 * 60, unit="s"), h=X[:, 1], l=X[:, 2], c=X[:, 3]))[ok & is_open(t0 + np.arange(len(X)))]
        dd = s.t.dt.normalize()
        dd = dd.where(dd.dt.dayofweek != 6, dd - pd.Timedelta(days=2))
        g = s.groupby(dd).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")).reindex(pd.DatetimeIndex(x["dates"].astype("datetime64[s]")))
        tr = np.maximum(g.h, g.c.shift()) - np.minimum(g.l, g.c.shift())
        atr = tr.rolling(14).mean().shift().to_numpy()
        i = rng.choice(c, 300)
        df = np.nanmax(np.abs(x["w"][i] - x["o"][i] / atr[i // DAY]) / x["w"][i])
        # 5分間の値幅の平均：開いている分だけを並べて数え直す
        xo = np.flatnonzero(x["open"])
        e3 = 0.0
        for k in rng.choice(c, 40).tolist():
            z = xo[np.searchsorted(xo, k) - 245:np.searchsorted(xo, k) + 1]
            H, L, C = x["h"][z], x["l"][z], x["c"][z]
            v = np.mean([max(H[j - 4:j + 1].max(), C[j - 5]) - min(L[j - 4:j + 1].min(), C[j - 5]) for j in range(6, 246)]) / C[-1]
            e3 = max(e3, abs(v / x["u"][k] - 1))
        print(bad(df < 1e-9 and e3 < 1e-9), a, "量（ATR）のずれ", f"{df:.1e}", "、5分間の値幅のずれ", f"{e3:.1e}")
        # 足の合図：元の分足から pandas で足を作り直し、別の書き方の RSI・ブレイク・ボリンジャー・移動平均と比べる
        o1 = pd.DataFrame({k: x[k][xo] for k in "ohlc"})
        tot = mis = 0
        for tf in (1, 5, 15):
            b = o1.groupby(np.arange(len(o1)) // tf).agg(dict(o="first", h="max", l="min", c="last"))[:len(o1) // tf]
            dl = b.c.diff()
            up, dn = dl.clip(lower=0), (-dl).clip(lower=0)
            au, ad = up[1:].copy(), dn[1:].copy()
            au.iloc[13], ad.iloc[13] = up[1:15].mean(), dn[1:15].mean()
            au, ad = au[13:].ewm(alpha=1 / 14, adjust=False).mean(), ad[13:].ewm(alpha=1 / 14, adjust=False).mean()
            rs = (100 * au / (au + ad)).reindex(b.index).to_numpy()
            mid, sd = b.c.rolling(20).mean(), b.c.rolling(20).std(ddof=0)
            e5, e20 = b.c.ewm(span=5, adjust=False).mean(), b.c.ewm(span=20, adjust=False).mean()
            st = {("RSI", "14本20/80"): np.where(rs > 80, 1, np.where(rs < 20, -1, 0)),
                  ("BREAK", "60本"): np.where(b.c > b.h.rolling(60).max().shift(), 1, np.where(b.c < b.l.rolling(60).min().shift(), -1, 0)),
                  ("BOLL", "±2σの外"): np.where(b.c > mid + 2 * sd, 1, np.where(b.c < mid - 2 * sd, -1, 0)), ("EMAX", "5と20"): np.sign(e5 - e20).to_numpy()}
            for (fam, nm), s_ in st.items():
                s_ = np.asarray(s_)
                if fam == "EMAX":
                    k = np.flatnonzero((s_[1:] != s_[:-1]) & (s_[:-1] != 0) & (s_[1:] != 0)) + 1
                else:
                    k = np.flatnonzero((s_ != 0) & (s_ != np.r_[0, s_[:-1]]))
                want = {(int(xo[(q + 1) * tf - 1]), int(s_[q])) for q in k.tolist() if q > 200}
                gk, gd = next((k, d) for q, k, d, _ in gsignals(fam, tf, x) if q == nm)
                have = {(int(q), int(d)) for q, d in zip(gk, gd) if q > xo[201 * tf]}
                tot += len(want)
                mis += len(want ^ have)
        print(bad(tot > 5000 and mis <= tot * 2e-4), a, "足の合図", tot, "か所で食い違い", mis)
        # 前の日の高値・安値の線：日付ごとの表から作り直す
        tot = mis = 0
        for off, nm in ((0, "9時区切り"), (720, "21時区切り")):
            z = pd.DataFrame({k: x[k] for k in "ohl"})
            r = (np.arange(n) - off) // DAY
            z["r"] = r
            z = z[(r >= 0) & (r < (n - off) // DAY)]
            hh, ll = z.groupby("r").h.max(), z.groupby("r").l.min()
            want = set()
            for d in range(1, len(hh)):
                q = z[z.r == d]
                u, w_ = hh[d - 1], ll[d - 1]
                a_, b_ = (q.index[(q.h > u)] if q.o.iloc[0] <= u else []), (q.index[(q.l < w_)] if q.o.iloc[0] >= w_ else [])
                a_, b_ = (int(a_[0]) if len(a_) else None), (int(b_[0]) if len(b_) else None)
                if a_ is not None and a_ == b_:
                    continue
                want |= {(k, s_) for k, s_ in ((a_, 1), (b_, -1)) if k is not None}
            gk, gd = next((k, d) for q, k, d, _ in gsignals("PDHL", 1, x) if q == nm)
            tot += len(want)
            mis += len(want ^ set(zip(gk.tolist(), gd.tolist())))
        print(bad(tot > 300 and mis == 0), a, "前の日の高値・安値の線", tot, "か所で食い違い", mis)
        # 1秒後の約定：2025年は1回ごとの値段から、触れた時と次の秒の値段を素朴に引き直す
        k, d, f = next((k, d, f) for q, k, d, f in gsignals("HILO", 1, x) if q == "4時間")
        P, j = touch(x, x["sec"], k, d, f)
        lost = int((j < 0).sum())
        if a == "XAU25":
            fs = sorted(glob.glob(os.path.join(GOLD, "spot", "*_t.npy")))
            first = np.array([np.load(q, mmap_mode="r")[0] for q in fs])
            e4 = 0
            for i in rng.choice(np.flatnonzero(j >= 0), 200, replace=False).tolist():
                ms = int(x["real"][k[i]]) * 60000
                q = fs[int(np.searchsorted(first, ms, "right")) - 1]
                t = np.load(q, mmap_mode="r")
                i0, i1 = np.searchsorted(t, [ms, ms + 95000])
                tt, pp = np.asarray(t[i0:i1]), np.load(q.replace("_t.npy", "_p.npy"), mmap_mode="r")[i0:i1].astype(float).mean(1) * 0.001
                c = np.flatnonzero(pp >= f[i] - 1e-9 if d[i] > 0 else pp <= f[i] + 1e-9)[0]
                for jj, g_ in ((1, 1), (3, 3)):
                    s0 = (tt[c] // 1000 + g_) * 1000
                    q_ = np.flatnonzero((tt >= s0) & (tt < s0 + 1000))
                    v = pp[q_[0]] if len(q_) else pp[np.flatnonzero(tt < s0)[-1]]
                    e4 += int(abs(v - P[i, jj]) > 1e-6)
            print(bad(e4 == 0 and lost == 0), a, "1秒後・3秒後の約定400か所の食い違い", e4, "、触れた秒が見つからない線", lost, "/", len(k))
        else:
            z = x["sec"]
            q = np.searchsorted(z["t"], x["real"][k])
            v = np.stack([np.nanmax(z["x"][q, :60, 1], 1) / x["h"][k] - 1, np.nanmin(z["x"][q, :60, 2], 1) / x["l"][k] - 1], 1)
            print(bad(lost <= len(k) * 0.002), a, "触れた秒が見つからない線", lost, "/", len(k), "、秒の高値・安値と1分足のずれの一番大きいもの", f"{100 * np.nanmax(np.abs(v)):.4f}%")
        # 取引：1回ずつ足をたどる
        worst, cnt = 0.0, 0
        sg = [(fam, tf, nm, k, d, f) for fam, tf in (("BREAK", 5), ("RSI", 5), ("PDHL", 1), ("ROUND", 1), ("CLOCK", 1)) for nm, k, d, f in list(gsignals(fam, tf, x))[:3]]
        for fam, tf, nm, k, d, f in [sg[i] for i in rng.choice(len(sg), 10, replace=False)]:
            af = ar = np.zeros(len(k))
            if f is not None:
                P, _ = touch(x, x["sec"], k, d, f)
                q = np.isfinite(P[:, 1])
                k, d, f, P = k[q], d[q], f[q], P[q]
                af, ar = adjs(x["o"][k + 1], d, f, P[:, 1])
            r = settings2(x, x["T"], k, d, af, ar)
            for _ in range(4):
                e_, g, s = int(rng.integers(S.NX)), int(rng.integers(S.NG)), int(rng.integers(S.NF))
                y = nv(x, k, d, f, None if f is None else P[:, 1], e_, S.GATES[g], S.FLIPS[s], atr)
                for mo in range(NM):
                    worst = max(worst, float(np.abs(np.array(y.get(mo, np.zeros(3))) - r[e_, g, s, :3, mo]).max()))
                cnt += int(r[e_, g, s, 2].sum())
        print(bad(worst < 2e-6 * max(cnt, 1) ** 0.5 and cnt > 1000), a, "取引", cnt, "回を1回ずつたどった月ごとの差", f"{worst:.1e}")
    # わざと間違えると食い違うか
    x = G["XAU25"]
    k, d, f = next((k, d, f) for q, k, d, f in gsignals("PDHL", 1, x) if q == "9時区切り")
    P, _ = touch(x, x["sec"], k, d, f)
    af, ar = adjs(x["o"][k + 1], d, f, P[:, 1])
    r = settings2(x, x["T"], k, d, af, ar)
    y = nv(x, k + 1, d, f, P[:, 1], 5, 0, 1, None)
    dif = max(float(np.abs(np.array(y.get(mo, np.zeros(3))) - r[5, 0, 0, :3, mo]).max()) for mo in range(NM))
    print(bad(dif > 1e-3), "わざと1分ずらすと食い違う", f"{dif:.3f}")
    # BTC・ETH で選んだ設定：素朴に選び直す
    meta, R = crypto()
    ids = [i for i, m in enumerate(meta) if m[0] == "PDHL"]
    _, pk, *_ = cpicks()
    e = 0
    for y, b in YB.items():
        best = []
        for i in ids:
            for q in range(PER):
                e_, g, s = np.unravel_index(q, (S.NX, S.NG, S.NF))
                z = sum(R[a][i, e_, g, s, 0, S.M0:b] - CSEL * R[a][i, e_, g, s, 1, S.M0:b] for a in SETC)
                c = sum(R[a][i, e_, g, s, 2, S.M0:b].sum() for a in SETC)
                if c / ((b - S.M0) / 12) >= S.MINCNT and z.mean() > 0:
                    best.append((float(z.mean() / z.std(ddof=1)), i * PER + q))
        best.sort(key=lambda v: (-v[0], v[1]))
        e += int([v[1] for v in best[:3]] != pk[("PDHL", 3)][y].tolist())
    print(bad(e == 0), "BTC・ETH で選んだ3つを素朴に選び直した食い違い", e)


def nv(x, k, d, f, p, ex, gate, flip, atr):
    """1回ずつ足をたどって、月ごとの [費用の前, 量, 回数] を出す"""
    o, h, l = x["o"].tolist(), x["h"].tolist(), x["l"].tolist()
    out, free = {}, 0
    for z, (t, s) in enumerate(zip(k.tolist(), d.tolist())):
        i = t + 1
        if i < free or i >= len(o) - 61 or not x["can"][i] or x["u"][t] < gate * x["cost"]:
            continue
        s *= flip
        e = o[i]
        ent = e
        if f is not None:                          # 抜けた向きは1秒後の値段、逆の向きは線の指値（線より有利にはならない）
            ent = p[z] if flip > 0 else (min(p[z], f[z]) if d[z] > 0 else max(p[z], f[z]))
        if ex < len(S.TIMES):
            px, nxt = o[i + S.TIMES[ex]], i + S.TIMES[ex]
        else:
            sl, tp = S.SLTP[ex - len(S.TIMES)]
            ub = x["u"][t]
            stop, goal = e - s * sl * ub * e, (e + s * tp * ub * e if tp else None)
            px, nxt = o[i + 60], i + 60
            for j in range(i, i + 60):
                if j > i and (o[j] - stop) * s <= 0:
                    px, nxt = o[j], j + 1
                    break
                if ((l[j] if s > 0 else h[j]) - stop) * s <= 0:
                    px, nxt = stop, j + 1
                    break
                if goal is not None and ((h[j] if s > 0 else l[j]) - goal) * s >= 0:
                    px, nxt = goal, j + 1
                    break
        w = e / atr[i // DAY] if atr is not None else x["w"][i]
        q = out.setdefault(int(x["mon"][i]), np.zeros(3))
        q += [(s * (px / e - 1) + s * (e - ent) / e) * w, w, 1]
        free = nxt
    return out


if __name__ == "__main__":
    cmd = sys.argv[3]
    if cmd == "fakes":
        fakes(int(sys.argv[4]))
    else:
        {"picks": picks, "lines": lines, "check": check, "run": run, "quotes": quotes, "rebg": rebg, "rebnear": rebnear}[cmd]()
