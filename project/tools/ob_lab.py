#!/usr/bin/env python3
"""オススメの形（RB2-BE-1、値幅ブレイク・1日2回・BTC と ETH）を、まだ見ていない2015〜2017年の値段で確かめる（第15部、2026-12-24）。

計画書 research/old_breakout.md。使い方（<暗号> は rc_a.npz の場所、<cache_bw> は Binance の15分足、<古い1分足> は sc8_lab.py の cbget が作った cbold、<つなぎ先> は新しいフォルダ）
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> build   コインベースの1分足を15分足にして、Binance の前につなぐ
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> prep    始まりの時刻24通り × 288通りの設定の、月ごとの損益を作る（4つに分けて同時に）
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> check   今までの数字と合うか（古い期間の成績は出さない）
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> count   線を通る見込み（2019年からの成績と、古い期間のでたらめだけで数える）
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> run     本番
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> more    後から足した確かめ：年とともに弱まっていないか、学びを2015年からにした時
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> yahoo <Yahoo の BTC-USD の日足の JSON>   参考：2014年10月〜2015年7月の BTC、朝9時の回だけ
  python3 -I -W ignore project/tools/ob_lab.py <暗号> <cache_bw> <古い1分足> <つなぎ先> dec <12月の1分足の場所>   2026年12月の途中経過

数字の単位：月の損益は、1R＝資金の1%の時の%（9時の回と21時の回の合計。1回の取引は0.5R）。月の番号は2015年1月が0。
"""
import glob
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import st_lab as T1  # noqa: E402

DST, BW, CBO, NEW = sys.argv[1:5]
VB, TL, L, P, SW, VS = T1.VB, T1.TL, T1.L, T1.P, T1.SW, T1.VS
OUT = os.path.join(HERE, "..", "research", "old_breakout")
COINS = ("BTC", "ETH")
BAR15 = pd.Timedelta(minutes=15)
CUT = pd.Timestamp("2017-08-17 04:00")                 # Binance の15分足の始まり
START = {"BTC": pd.Timestamp("2015-08-03"), "ETH": pd.Timestamp("2016-07-01")}   # 入ってよい最初の日。ETH は取引のある分が少ない2016年6月までを使わない
NMO = 144                                              # 2015年1月〜2026年12月
A0, A1 = 7, 31                                         # 2015年8月〜2017年7月（コインベースだけの24か月）
W0, W1 = 24, 48                                        # 2017年1月〜2018年12月
Y19, END = 48, 143                                     # 2019年1月〜2026年11月
ST = P.family("RB", 2)
COST = dict(T1.V.COST)
LAST = "2026-12-01"
r4 = lambda x, n=4: round(float(x), n)                 # noqa: E731


# ---------------------------------------------------------------- 値段
def minutes(a, clean=True):
    """コインベースの1分足。clean：前と後の値段から2割以上はずれた1分の高値・安値を、始値と終値までに直す（ETH の4か所。2017年6月21日の0.1ドルなど）"""
    q = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(CBO, f"{a}_20*.npy")))])
    d = pd.DataFrame({"open": q[:, 3], "high": q[:, 2], "low": q[:, 1], "close": q[:, 4]}, index=pd.to_datetime(q[:, 0].astype("int64"), unit="m"))
    assert d.index.is_monotonic_increasing and d.index.is_unique
    if clean:
        pc = d.close.shift()
        lo, hi = d.low < 0.8 * np.minimum(pc, d.close), d.high > 1.25 * np.maximum(pc, d.close)
        d.loc[lo, "low"] = d.loc[lo, ["open", "close"]].min(axis=1)
        d.loc[hi, "high"] = d.loc[hi, ["open", "close"]].max(axis=1)
    return d


def agg(d, rule):
    g = d.resample(rule)
    return pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(), "close": g["close"].last()}).dropna()


def build():
    for dst, clean in ((NEW, True), (NEW + "_raw", False)):
        os.makedirs(dst, exist_ok=True)
        for a in COINS:
            new = pd.read_csv(os.path.join(BW, f"{a}_15m.csv"), index_col=0, parse_dates=True)
            new = new[~new.index.duplicated()].sort_index()
            assert new.index[0] == CUT
            old = agg(minutes(a, clean), "15min")
            d = pd.concat([old[old.index < CUT], new[["open", "high", "low", "close"]]])
            d.index.name = "t"
            d.to_csv(os.path.join(dst, f"{a}_15m.csv"))
            day = pd.read_csv(os.path.join(BW, f"{a}.csv"), index_col=0, parse_dates=True)
            head = agg(d[d.index < CUT.normalize() + pd.Timedelta(days=1)], "1D")
            e = pd.concat([head, day[day.index > CUT.normalize()][["open", "high", "low", "close"]]])
            e.index.name = "t"
            assert e.index.is_unique and e.index.is_monotonic_increasing
            e.to_csv(os.path.join(dst, f"{a}.csv"))
            print(dst.split("/")[-1], a, "15分足", len(d), "（うちコインベース", int((d.index < CUT).sum()), "）　日足", len(e), str(e.index[0])[:10], "〜", str(e.index[-1])[:10])


# ---------------------------------------------------------------- 設定ごとの月の損益
def day_load(cache, a):
    df = pd.read_csv(os.path.join(cache, f"{a}.csv"), index_col=0, parse_dates=True)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df[~df.index.duplicated()].sort_index()[lambda x: x.index < LAST]


def bars(cache, a, h, last):
    """st_lab.bars_fast から「2017年1月から」の切り取りを外したもの"""
    d = T1.d15(cache, a).copy(deep=False)
    d.index = d.index - pd.Timedelta(hours=h)
    df = agg(d, "1D")
    df = df[(df > 0).all(axis=1)]
    return df[df.index <= last]


def setup():
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    SW.PRECISE["on"] = True
    VB.load, TL.bars, TL.load, L.base, L.NM = day_load, bars, T1.load_hr, T1.base_hr, NMO


def feats(cache, h, start=True):
    """銘柄ごとの日足の特徴。静か・荒いの条件がない設定は、過去120日がそろう前から使う"""
    setup()
    F = TL.load(cache, COINS, h)
    for a, f in F.items():
        f["mi"] = (f["idx"].year - 2015) * 12 + f["idx"].month.to_numpy() - 1
        f["mi"] = np.asarray(f["mi"])
        if start:
            f["atr"] = np.where(f["idx"] >= START[a], f["atr"], np.nan)
    G = {a: {**f, "med": np.nan_to_num(f["med"])} for a, f in F.items()}
    return F, G


def parts(F, G, DR, cal, st, cost, sh=None):
    return L.setting_parts(G if st[3] == "なし" else F, COINS, st, cost, DR, cal, sh)


def months(cache, h, start=True):
    F, G = feats(cache, h, start)
    DR = L.dirs(F)
    cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
    c2 = {a: 2 * v for a, v in COST.items()}
    return tuple(np.array([L.monthly(F, parts(F, G, DR, cal, st, c)) for st in ST]) for c in (COST, c2))


def task(job):
    return job, months(*job)


def prep():
    t0 = time.time()
    jobs = [(NEW, h) for h in range(24)] + [(NEW + "_raw", h) for h in (0, 12)] + [(BW, h, False) for h in (0, 5, 12)]
    with get_context("fork").Pool(4) as p:
        got = dict(p.imap_unordered(task, jobs))
    d = {}
    for j, (R, R2) in got.items():
        nm = {NEW: "n", NEW + "_raw": "r", BW: "b"}[j[0]]
        d[f"{nm}{j[1]}"], d[f"{nm}{j[1]}_2"] = R, R2
    np.savez(os.path.join(NEW, "months.npz"), **d)
    print("できた", round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 選び方と、つなぎ方
def stab(x):
    x = np.asarray(x, float)
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def pick(R, b, m0, K=1):
    """月 m0〜b の前までの成績で上位K個（wf_lab.walk・st_lab.choose と同じ決まり）"""
    tr = R[:, m0:b]
    sc = T1.WL.stab_rows(tr)
    sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
    top = np.argsort(-sc)[:K]
    return top[np.isfinite(sc[top])]


def anchors(m, b0, b1):
    return [b0] + [b for b in range(b0 + m - 1, b1, 12) if b > b0]


def walk(R, X, m, b0, b1, m0, K=1):
    """b0〜b1 を、毎年 m 月に選び直して回す。R で選び、X（費用ちがいなど）で損益を数える"""
    bs, x, pk = anchors(m, b0, b1), np.zeros(b1 - b0), []
    for i, b in enumerate(bs):
        e = bs[i + 1] if i + 1 < len(bs) else b1
        top = pick(R, b, m0, K)
        pk.append((b, e, top))
        x[b - b0:e - b0] = X[top, b:e].mean(axis=0) if len(top) else 0.0
    return x, pk


class D:
    """つないだ値段の月の損益（N・N2）と、今までの検証の月の損益（B・B2。月の番号を2015年1月からに直したもの）"""

    def __init__(self):
        n, a = np.load(os.path.join(NEW, "months.npz")), np.load(os.path.join(DST, "rc_a.npz"))
        pad = lambda v: np.hstack([np.zeros((len(v), 24)), v])      # noqa: E731
        self.n = n
        self.N, self.N2 = ({h: n[f"n{h}{s}"] for h in range(24)} for s in ("", "_2"))
        self.B, self.B2 = ({h: pad(a[f"{k}{h}"]) for h in range(24)} for k in ("R", "R2_"))

    def pub(self, h, m, K=1, two=False):
        """今までの検証（2019年1月〜2026年11月）。戻り値：月の損益、選んだ設定"""
        return walk(self.B[h], (self.B2 if two else self.B)[h], m, Y19, END, 36, K)

    def last(self, h, m, K=1):
        """2026年に使っている設定（m 月に選び直した最後のもの）"""
        return self.pub(h, m, K)[1][-1][2]


def pair(f, h):
    return f(h) + f(h + 12)


# ---------------------------------------------------------------- 確かめ
def check():
    d, t0 = D(), time.time()
    for h in (0, 5, 12):                    # 道具：Binance だけの値段で流すと、今までの検証と同じ
        for s, B in (("", d.B), ("_2", d.B2)):
            v = d.n[f"b{h}{s}"][:, 36:END] - B[h][:, 36:END]
            q = np.array([st[3] == "なし" for st in ST])
            assert np.abs(v).max() < 1e-9, (h, s, np.abs(v).max())
    print("1. Binance だけの値段で流した288通りの月の損益が、今までの検証と一致（3つの時刻、費用1倍と2倍）")
    q = np.array([st[3] == "なし" for st in ST])
    odd = []
    for h in range(24):
        F, tie = feats(NEW, h)[0], set()       # 始値が平均とぴったり同じ日は、計算の丸め誤差で上か下に転ぶ。その月だけは違ってもよい
        for f in F.values():
            for v in f["ma"].values():
                tie |= set(f["mi"][np.abs(v - f["o"]) < 1e-9 * f["o"]].tolist())
        v = np.abs(d.N[h] - d.B[h]) > 1e-9
        bad = set(np.flatnonzero(v[q][:, 36:END].any(axis=0)) + 36) | set(np.flatnonzero(v[~q][:, 60:END].any(axis=0)) + 60)
        assert bad <= tie, (h, bad, tie)
        odd += [(f"{(h + 9) % 24}時", f"{2015 + m // 12}年{m % 12 + 1}月") for m in sorted(bad)]
    print("2. つないだ値段でも、静か・荒いの条件がない設定は2018年1月から、条件がある設定も2020年1月から一致（24の時刻）。始値と平均がぴったり同じ日があって違った月：", odd)
    P0 = pd.read_csv(os.path.join(HERE, "..", "research", "start_time", "picks.csv"))
    name = lambda t: "k{}|{}|{}|{}|向き自分|なし".format(ST[t][0], f"{ST[t][1]}日平均" if ST[t][1] else "平均なし", "買い" if ST[t][2] > 0 else "売り", ST[t][3])      # noqa: E731
    n = 0
    for h in range(24):
        for b, _, top in d.pub(h, 1)[1]:
            g = P0[(P0["始まり"] == f"{(h + 9) % 24}時") & (P0["選んだ年"] == 2015 + b // 12)]
            assert len(g) == 1 and g.iloc[0]["設定"] == name(top[0]), (h, b)
            n += 1
    X = {(h, m): pair(lambda g: d.pub(g, m)[0], h) for h in range(12) for m in range(1, 13)}
    v = np.array([stab(x) for x in X.values()])
    print(f"3. 選んだ設定 {n} 件が start_time/picks.csv と一致。9時と21時の安定度 {stab(X[0, 1]):.3f}（1.475のはず）、144通りの真ん中 {np.median(v):.3f}（0.94のはず）")
    assert abs(stab(X[0, 1]) - 1.475) < 1e-3 and round(float(np.median(v)), 2) == 0.94
    F, _ = feats(NEW, 0)
    G = feats(NEW, 12)[0]
    for a in COINS:
        for nm, f in (("9時", F[a]), ("21時", G[a])):
            i = f["idx"]
            k = np.flatnonzero(np.isfinite(f["atr"]))[0]
            g = np.diff(i).astype("timedelta64[D]").astype(int)
            print(f"4. {a} {nm}：日足 {len(i)} 本 {str(i[0])[:10]}〜{str(i[-1])[:10]}　入ってよい最初の日 {str(i[k])[:10]}　抜けた日 {int((g > 1).sum())}")
    print(round(time.time() - t0), "秒")


# ---------------------------------------------------------------- 線を通る見込み
def shifts(h, tops, cost, a0, a1):
    """古い期間の、日をずらしたでたらめ（始値で入る）。1つの回の、ずらした日数 × 月の損益"""
    F, G = feats(NEW, h)
    DR = L.dirs(F)
    out = {}
    for t in tops:
        st, v = ST[t], 0.0
        for a in COINS:
            f = G[a]
            i = np.flatnonzero((f["idx"] >= START[a]) & (f["mi"] >= a0) & (f["mi"] < a1))
            hit = L.base(G if st[3] == "なし" else F, a, st, cost, DR)[1][i]
            e = f["o"][i]
            sw = VS.RATE[a] / 36000 * np.asarray(VS.FRI3, float)[f["dow"][i]] * e if st[2] > 0 else 0.0
            r = (st[2] * (f["c"][i] - e) - cost[a] * e - sw) / f["atr"][i]
            n, mi = len(i), f["mi"][i] - a0
            M = np.zeros((n, a1 - a0))
            for s in range(n):
                M[s] = np.bincount(mi, weights=np.where(np.roll(hit, s), r, 0.0) * 0.5, minlength=a1 - a0)
            v = v + M[np.arange(30, 30 + 660) % n] if not isinstance(v, float) else M[np.arange(30, 30 + 660) % n]
        out[t] = (v, int(hit.sum()))
    return out


def count():
    d = D()
    X = np.array([pair(lambda g: d.pub(g, m)[0], h) for h in range(12) for m in range(1, 13)])
    w = np.array([[stab(x[i:i + 24]) for i in range(0, 95 - 23)] for x in X])
    print(f"2019年からの24か月ごとの安定度（144通り × 72の区切り）：真ん中 {np.median(w):.2f}、0.5以上 {100 * (w >= .5).mean():.0f}%、0以上 {100 * (w >= 0).mean():.0f}%")
    md = np.median(w, axis=0)
    print(f"　144通りの真ん中で見ると：0.5以上 {100 * (md >= .5).mean():.0f}%（いちばん低い区切り {md.min():.2f}）")
    rng = np.random.default_rng(15)
    for s in (0.94, 0.6, 0.0):
        z = rng.normal(s / np.sqrt(12), 1, (200000, 24))
        q = z.mean(1) / z.std(1, ddof=1) * np.sqrt(12)
        print(f"　本当の安定度が{s}なら、24か月で0.5以上になる見込み {100 * (q >= .5).mean():.0f}%、マイナスになる見込み {100 * (q < 0).mean():.0f}%")
    c = np.cumsum(np.hstack([np.zeros((144, 1)), X]), axis=1)
    y12 = (c[:, 12:] - c[:, :-12]).min(axis=1)
    print(f"2019年からのいちばん悪い12か月（1R＝1%）：9時と21時 {y12[0]:.1f}%、144通りの真ん中 {np.median(y12):.1f}%、下から10% {np.quantile(y12, .1):.1f}%")
    Y = np.array([[x[12 * i:12 * i + 12].sum() for i in range(8)] for x in X])
    print("　年ごと（144通りの真ん中）", {2019 + i: r4(np.median(Y[:, i]), 1) for i in range(8)})
    t = {h: d.last(h, 1)[0] for h in (0, 12)}
    for h, j in t.items():
        print(f"今の設定 {(h + 9) % 24}時：", ST[j][:4])
    Z = [shifts(h, [t[h]], COST, A0, A1)[t[h]] for h in (0, 12)]
    v = Z[0][0] + Z[1][0]
    s = np.array([stab(x) for x in v])
    print(f"2015年8月〜2017年7月のでたらめ（日をずらして始値で買う、{len(s)}通り）：安定度の真ん中 {np.median(s):.2f}、95%点 {np.quantile(s, .95):.2f}、2年の合計の真ん中 {np.median(v.sum(1)):.1f}%")


# ---------------------------------------------------------------- 本番
HM = [(h, m) for h in range(12) for m in range(1, 13)]
sname = lambda t: "{}・k={:g}・{}{}".format("買い" if ST[t][2] > 0 else "売り", ST[t][0], f"{ST[t][1]}日平均" if ST[t][1] else "平均なし", "" if ST[t][3] == "なし" else "・" + ST[t][3])      # noqa: E731
med = lambda v: float(np.median(v))      # noqa: E731


def write(name, rows):
    q = pd.DataFrame(rows)
    q.to_csv(os.path.join(OUT, name), index=False)
    print("書いた", name, len(q), "行")
    return q


def trades(cache, h, t, cost, a0, a1, opens=None):
    """1つの設定の取引を1行ずつ。opens="平均"：平均の条件だけで始値で買う、"毎日"：毎日始値で買う（線に届くのは待たない）"""
    F, G = feats(cache, h)
    DR, st, out = L.dirs(F), ST[t], []
    for a in COINS:
        f = G[a] if st[3] == "なし" else F[a]
        if opens:
            hit = np.isfinite(f["atr"]) & (f["atr"] > 0)
            if opens == "平均" and st[1]:
                hit &= st[2] * DR[0][a, st[1]] > 0
            e = f["o"]
            sw = VS.RATE[a] / 36000 * np.asarray(VS.FRI3, float)[f["dow"]] * e
            R = (f["c"] - e - cost[a] * e - sw) / f["atr"]
        else:
            R, hit = L.base({**F, a: f}, a, st, cost, DR)
            e = f["o"] + st[2] * st[0] * f["rng"]
        i = np.flatnonzero(np.asarray(hit) & (f["mi"] >= a0) & (f["mi"] < a1))
        out.append(pd.DataFrame(dict(回=f"{(h + 9) % 24}時", 銘柄=a, 日=[str(x)[:10] for x in f["idx"][i]], 月=f["mi"][i], 入った値=e[i], 終わりの値=f["c"][i], 値幅=f["atr"][i], R=R[i])))
    return pd.concat(out, ignore_index=True)


def mon(T, a0, a1):
    return np.bincount(T["月"].to_numpy() - a0, T.R.to_numpy() * 0.5, a1 - a0)


def summ(T, a0, a1):
    x = mon(T, a0, a1)
    g = 100 * (T["終わりの値"] / T["入った値"] - 1)
    return dict(回数=len(T), 勝率=r4(100 * (T.R > 0).mean(), 1), 一回のR=r4(T.R.mean(), 3), 一回の値動き=r4(g.mean(), 2), 安定度=r4(stab(x), 2), 合計パーセント=r4(x.sum(), 1), いちばん悪い月=r4(x.min(), 1), いちばん悪い一回のR=r4(T.R.min(), 2))


def run():
    d, rows, c1 = D(), [], COST
    c2, c3 = ({a: k * v for a, v in COST.items()} for k in (2, 3))
    cur = {h: int(d.last(h, 1)[0]) for h in (0, 12)}
    fix = lambda X, h, m, a0, a1: sum(X[g][d.last(g, m)[0], a0:a1] for g in (h, h + 12))      # noqa: E731
    old = lambda h, m, K=1, X=None, src=None: sum(walk((src or d.N)[g], (X or src or d.N)[g], m, W0, W1, A0, K)[0] for g in (h, h + 12))      # noqa: E731
    pub = {hm: pair(lambda g, m=hm[1]: d.pub(g, m)[0], hm[0]) for hm in HM}
    # 線1・3・4：今の設定を、見ていない24か月に
    x1, x12 = fix(d.N, 0, 1, A0, A1), fix(d.N2, 0, 1, A0, A1)
    T = pd.concat([trades(NEW, h, t, c1, A0, A1) for h, t in cur.items()], ignore_index=True)
    assert np.abs(mon(T, A0, A1) - x1).max() < 1e-9
    T.drop(columns="月").round(6).to_csv(os.path.join(OUT, "trades.csv"), index=False)
    Z = sum(shifts(h, [t], c1, A0, A1)[t][0] for h, t in cur.items())
    z = np.array([stab(v) for v in Z])
    f144 = np.array([stab(fix(d.N, h, m, A0, A1)) for h, m in HM])
    # 線2・3・5：毎年選び直す決まりを、2017年と2018年に
    E, E2 = {hm: old(*hm) for hm in HM}, {hm: old(*hm, X=d.N2) for hm in HM}
    e, e2 = (np.array([stab(v) for v in q.values()]) for q in (E, E2))
    y18 = np.array([v[12:].sum() for v in E.values()])
    A = {hm: np.r_[E[hm], pub[hm]] for hm in HM}
    full, p95 = (np.array([stab(v) for v in q.values()]) for q in (A, pub))
    np.save(os.path.join(NEW, "a144.npy"), np.array(list(A.values())))      # 2017年1月〜2026年11月の144通り（dc_lab.py の ten が使う）
    L5 = [("1", "今の設定を2015年8月〜2017年7月に当てて、安定度0.5以上", stab(x1), stab(x1) >= 0.5),
          ("2", "毎年選び直す決まりの2017〜18年、144通りの真ん中が0.5以上", med(e), med(e) >= 0.5),
          ("3", "1と2が、費用2倍でもプラス", min(stab(x12), med(e2)), min(stab(x12), med(e2)) > 0),
          ("4", "1が、日をずらして始値で買うでたらめの95%点より上", stab(x1) - np.quantile(z, .95), stab(x1) > np.quantile(z, .95)),
          ("5", "2018年の1年の損益（144通りの真ん中）が−10.0%より悪くない", med(y18), med(y18) >= -10.0)]
    q = write("lines.csv", [dict(線=a, 内容=b, 数字=r4(v, 3), 判定="○" if ok else "×") for a, b, v, ok in L5])
    print(q.to_string())
    print(f"　1：{stab(x1):.3f}（2年で{x1.sum():+.1f}%、{len(T)}回）、始まりの時刻と月の144通りの真ん中 {med(f144):.2f}（0.5以上 {100 * (f144 >= .5).mean():.0f}%）")
    print(f"　2：9時と21時 {stab(E[0, 1]):.2f}（2017年 {E[0, 1][:12].sum():+.1f}%、2018年 {E[0, 1][12:].sum():+.1f}%）、144通りの真ん中 {med(e):.2f}（2017年 {med([v[:12].sum() for v in E.values()]):+.1f}%、2018年 {med(y18):+.1f}%、下から10% {np.quantile(y18, .1):+.1f}%）")
    print(f"　3：1は {stab(x12):.2f}、2は {med(e2):.2f}")
    print(f"　4：でたらめの真ん中 {med(z):.2f}、95%点 {np.quantile(z, .95):.2f}、本物以上 {int((z >= stab(x1)).sum())}/{len(z)}")
    print(f"見込み（144通りの真ん中）：2019年から {med(p95):.3f} → 2017年から（119か月） {med(full):.3f}　9時と21時 {stab(pub[0, 1]):.2f} → {stab(A[0, 1]):.2f}")
    # 見込みの表：選ぶ数、学びの始まり
    for K in (1, 3, 5, 10):
        pk = {hm: pair(lambda g, m=hm[1]: d.pub(g, m, K)[0], hm[0]) for hm in HM}
        ek = {hm: old(*hm, K) for hm in HM}
        lk = {hm: sum(walk(d.N[g], d.N[g], hm[1], W0, END, A0, K)[0] for g in (hm[0], hm[0] + 12)) for hm in HM}      # 学びをいつも2015年8月から
        rows.append(dict(形=f"RB2-BE-{K}", 二〇一九年から=r4(med([stab(v) for v in pk.values()]), 3), 二〇一七年と一八年=r4(med([stab(v) for v in ek.values()]), 3), 二〇一七年から=r4(med([stab(np.r_[ek[k], pk[k]]) for k in HM]), 3),
                         学びを二〇一五年からにした二〇一九年から=r4(med([stab(v[24:]) for v in lk.values()]), 3), 学びを二〇一五年からにした二〇一七年から=r4(med([stab(v) for v in lk.values()]), 3),
                         九時21時_二〇一七年から=r4(stab(np.r_[ek[0, 1], pk[0, 1]]), 3), 二〇一八年の損益=r4(med([v[12:].sum() for v in ek.values()]), 1), 一年パーセント_二〇一七年から=r4(med([np.r_[ek[k], pk[k]].sum() / 119 * 12 for k in HM]), 1)))
    print(write("outlook.csv", rows).T.to_string())
    # 年ごと
    rows, F0 = [], fix(d.N, 0, 1, 0, NMO)
    for y in range(2015, 2027):
        i = slice(12 * (y - 2015), min(12 * (y - 2015) + 12, END))
        w = [A[k][12 * (y - 2017):12 * (y - 2017) + 12].sum() for k in HM] if y >= 2017 else [np.nan]
        rows.append(dict(年=y, 今の設定_9時と21時=r4(F0[i].sum(), 1), 毎年選び直す_9時と21時=r4(A[0, 1][12 * (y - 2017):12 * (y - 2017) + 12].sum(), 1) if y >= 2017 else "", 毎年選び直す_144通りの真ん中=r4(med(w), 1) if y >= 2017 else "",
                         下から10パーセント=r4(np.quantile(w, .1), 1) if y >= 2017 else "", プラスの割合=r4(100 * (np.array(w) > 0).mean(), 0) if y >= 2017 else ""))
    print(write("years.csv", rows).to_string())
    # 分けて見る・条件を変える（今の設定、見ていない24か月）
    rows, g = [], lambda n, q, a0=A0, a1=A1: rows.append(dict(分け方=n, **summ(q, a0, a1)))      # noqa: E731
    g("全部", T)
    for k in ("回", "銘柄"):
        for v in T[k].unique():
            g(v, T[T[k] == v])
    for n, c, cache in (("費用2倍", c2, NEW), ("費用3倍", c3, NEW), ("ETH の飛んだ値段を直さない", c1, NEW + "_raw")):
        g(n, pd.concat([trades(cache, h, t, c, A0, A1) for h, t in cur.items()], ignore_index=True))
    for n, o in (("線を待たず、平均の上の日に始値で買う", "平均"), ("毎日、始値で買う", "毎日")):
        g(n, pd.concat([trades(NEW, h, t, c1, A0, A1, o) for h, t in cur.items()], ignore_index=True))
    g("（比べ）2019年1月〜2026年11月", pd.concat([trades(NEW, h, t, c1, Y19, END) for h, t in cur.items()], ignore_index=True), Y19, END)
    print(write("split.csv", rows).to_string())
    # 288通り
    rows = []
    for nm, sd in (("買い", 1), ("売り", -1)):
        j = [t for t, st in enumerate(ST) if st[2] == sd]
        o, n = ([stab(d.N[0][t, a:b] + d.N[12][t, a:b]) for t in j] for a, b in ((A0, A1), (Y19, END)))
        rows.append(dict(向き=nm, 設定=len(j), 見ていない24か月でプラス=int((np.array(o) > 0).sum()), 安定度0_5以上=int((np.array(o) >= .5).sum()), 真ん中=r4(np.nanmedian(o), 2), 二〇一九年からの真ん中=r4(np.nanmedian(n), 2),
                         順位の相関=r4(pd.Series(o).rank().corr(pd.Series(n).rank()), 2)))
    print(write("sets.csv", rows).to_string())
    rows = []
    for h in range(24):
        for b, e_, top in walk(d.N[h], d.N[h], 1, W0, W1, A0)[1]:
            rows.append(dict(始まり=f"{(h + 9) % 24}時", 選んだ年=2015 + b // 12, 設定=sname(int(top[0])) if len(top) else "休み", その年の損益=r4(d.N[h][top, b:e_].mean(axis=0).sum(), 1) if len(top) else 0.0))
    print(write("picks.csv", rows)[lambda x: x["始まり"].isin(["9時", "21時"])].to_string())
    pd.DataFrame({"月": [f"{2017 + i // 12}-{i % 12 + 1:02d}" for i in range(119)], "9時と21時": A[0, 1].round(4), "144通りの真ん中": np.median(np.array(list(A.values())), axis=0).round(4)}).to_csv(os.path.join(OUT, "months.csv"), index=False)


# ---------------------------------------------------------------- 後から足した確かめ（判定は変えない）
def more():
    d, rows = D(), []
    # 1. 弱まっていないか：買いの144通りを全部同じ量で回した時（選び方の運が入らない）と、今の設定
    ERA = [("2015年8月〜2017年7月", A0, A1), ("2017年8月〜2018年", A1, Y19), ("2019〜2020年", 48, 72), ("2021〜2023年", 72, 108), ("2024〜2026年", 108, END)]
    buy = [t for t, st in enumerate(ST) if st[2] > 0]
    cur = {h: int(d.last(h, 1)[0]) for h in (0, 12)}
    TR = pd.concat([trades(NEW, h, t, COST, A0, END) for h, t in cur.items()], ignore_index=True)
    AV = sum(d.N[h][buy].mean(axis=0) for h in (0, 12))
    A24 = sum(d.N[h][buy].mean(axis=0) for h in range(24)) / 12
    for n, a, b in ERA:
        q = TR[(TR["月"] >= a) & (TR["月"] < b)]
        w = [stab(sum(walk(d.N[g], d.N[g], m, W0, END, A0)[0][a - W0:b - W0] for g in (h, h + 12))) for h, m in HM] if a >= W0 else [np.nan]
        v = [stab(pair(lambda g, m=m: d.pub(g, m)[0], h)[a - Y19:b - Y19]) for h, m in HM] if a >= Y19 else [np.nan]
        rows.append(dict(時期=n, 今の設定の回数=len(q), 今の設定の一回のR=r4(q.R.mean(), 3), 今の設定の安定度=r4(stab(mon(q, a, b)), 2), 買い144通りの平均の安定度=r4(stab(AV[a:b]), 2), 買い144通りの一年=r4(AV[a:b].mean() * 12, 1),
                         買い144通りの24の時刻の平均の安定度=r4(stab(A24[a:b]), 2), 毎年選び直す_144通りの真ん中=r4(med(v), 2) if a >= Y19 else "", 学びを2015年から_144通りの真ん中=r4(med(w), 2) if a >= W0 else ""))
    print(write("decay.csv", rows).to_string())
    rows = []
    for n, y in (("9時と21時、買い144通りの平均", AV), ("24の時刻、買い144通りの平均", A24)):
        for y0, a in ((2015, A0), (2017, W0), (2019, 48), (2021, 72), (2022, 84)):
            x = np.arange(a, END)
            b, c = np.polyfit(x, y[a:END], 1)
            e = y[a:END] - b * x - c
            se = np.sqrt((e ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
            rows.append(dict(平均のとり方=n, 数え始め=f"{y0}年", 一年ごとの変わり方=r4(144 * b, 2), t値=r4(b / se, 1), 一年の平均=r4(12 * y[a:END].mean(), 1), 安定度=r4(stab(y[a:END]), 2), 線をのばした2027年=r4(12 * (b * (END + 6) + c), 1)))
    print(write("trend.csv", rows).to_string())
    # 2. 学びの始まりを2015年8月に延ばした時
    rows = []
    for K in (1, 3, 5, 10):
        for n, m0, R, R2 in (("2018年1月から（今まで）", 36, d.B, d.B2), ("2015年8月から", A0, d.N, d.N2)):
            v = np.array([sum(walk(R[g], R[g], m, Y19, END, m0, K)[0] for g in (h, h + 12)) for h, m in HM])
            u = np.array([sum(walk(R[g], R2[g], m, Y19, END, m0, K)[0] for g in (h, h + 12)) for h, m in HM])
            f = lambda a, b, z=v: med([stab(q[a:b]) for q in z])      # noqa: E731
            s1 = np.array([stab(q) for q in v])
            rows.append(dict(形=f"RB2-BE-{K}", 学び=n, 二〇一九年から=r4(f(0, 95), 2), 九時と21時=r4(s1[0], 2), 下から10パーセント=r4(np.quantile(s1, .1), 2), 二〇一九から二〇年=r4(f(0, 24), 2), 二〇二一から二三年=r4(f(24, 60), 2), 二〇二四から二六年=r4(f(60, 95), 2),
                             二〇二一年から=r4(f(24, 95), 2), 費用2倍=r4(f(0, 95, u), 2), 一年パーセント=r4(med(v.mean(1) * 12), 1), 二〇二一年からの一年パーセント=r4(med(v[:, 24:].mean(1) * 12), 1), 月で見た落ち込み=r4(med([(np.maximum.accumulate(np.r_[0, np.cumsum(q)]) - np.r_[0, np.cumsum(q)]).max() for q in v]), 1)))
    print(write("learn.csv", rows).to_string())
    rows = []
    for h in (0, 12):
        for y in range(2019, 2028):
            b = min(12 * (y - 2015), END)
            i, j = pick(d.B[h], b, 36, 3), pick(d.N[h], b, A0, 3)
            rows.append(dict(始まり=f"{(h + 9) % 24}時", 年=y, 今まで=sname(int(i[0])), 学びを2015年から=sname(int(j[0])), 今までの2と3番目="、".join(sname(int(k)) for k in i[1:]), 学びを2015年からの2と3番目="、".join(sname(int(k)) for k in j[1:])))
    print(write("learn_picks.csv", rows).to_string())


def yahoo():
    """参考：2014年10月〜2015年7月の BTC（下げ相場）。Yahoo の日足（UTC の1日＝朝9時の回）だけ。重なる期間で、コインベースの日足と成績を比べる"""
    import json
    setup()
    r = json.load(open(sys.argv[6]))["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    y = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close")}, index=pd.to_datetime(r["timestamp"], unit="s").normalize()).dropna()
    rows, buy = [], [t for t, st in enumerate(ST) if st[2] > 0 and st[3] == "なし"]
    for nm, d in (("Yahoo の日足", y), ("コインベースの日足", day_load(NEW, "BTC"))):
        f = VB.feats(d)
        f["dow"], f["med"], f["mi"] = f["idx"].dayofweek.to_numpy(), np.zeros(len(d)), np.asarray((f["idx"].year - 2014) * 12 + f["idx"].month - 1)
        F = {"BTC": f}
        DR = L.dirs(F)
        for lab, a, b in (("2014年10月〜2015年7月", 9, 19), ("2015年8月〜2017年7月", 19, 43)):
            if nm[0] == "コ" and a == 9:
                continue
            i = (f["mi"] >= a) & (f["mi"] < b)
            Z = {}
            for t in buy:
                R, hit = VS.base_vs(F, "BTC", ST[t], COST, DR)        # スワップは、入った日は全部払うとみなす（日足では時刻が分からない）
                Z[t] = (R[i & hit], np.bincount(f["mi"][i] - a, R[i] * 0.5, b - a))
            c = int(D().last(0, 1)[0])
            v = np.mean([z[1] for z in Z.values()], axis=0)
            rows.append(dict(値段=nm, 期間=lab, BTCの値動き=r4(100 * (f["c"][i][-1] / f["o"][i][0] - 1), 0), 今の設定の回数=len(Z[c][0]), 今の設定の一回のR=r4(Z[c][0].mean(), 3), 今の設定の合計=r4(Z[c][1].sum(), 1), 今の設定の安定度=r4(stab(Z[c][1]), 2),
                             買い48通りの平均の一回のR=r4(np.mean([z[0].mean() for z in Z.values()]), 3), 買い48通りの平均の合計=r4(v.sum(), 1), 買い48通りの平均の安定度=r4(stab(v), 2), プラスの設定=sum(z[1].sum() > 0 for z in Z.values())))
    print(write("yahoo.csv", rows).T.to_string())


def dec():
    """2026年12月の途中経過（まだ見ていない、いちばん新しい期間）。sys.argv[6]＝{BTC,ETH}_1020.npy と、その続きの1分足（k/）がある場所"""
    import json
    global LAST
    d, src, tmp = D(), sys.argv[6], NEW + "_dec"
    os.makedirs(tmp, exist_ok=True)
    end = None
    for a in COINS:
        q = np.load(os.path.join(src, f"{a}_1020.npy"))
        k = [[int(v[0]) // 60000, *map(float, v[1:5])] for f in sorted(glob.glob(os.path.join(src, "k", f"{a}_*.json"))) for v in json.load(open(f))]
        q = pd.DataFrame(np.vstack([q, k]), columns=["t", "open", "high", "low", "close"]).drop_duplicates("t", keep="last").sort_values("t")
        assert (np.diff(q.t) == 1).all(), a
        m = agg(q.set_index(pd.to_datetime(q.t.astype("int64"), unit="m"))[["open", "high", "low", "close"]].iloc[:-1], "15min")
        old = pd.read_csv(os.path.join(NEW, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        j = old.join(m, rsuffix="_n", how="inner")
        assert len(j) > 3000 and np.abs(j.close / j.close_n - 1).max() < 1e-9 and np.abs(j.high / j.high_n - 1).max() < 1e-9      # 重なる期間は、今までの値段と同じ
        n = pd.concat([old[old.index >= "2025-01-01"], m[m.index > old.index[-1]]])
        n.index.name = "t"
        n.to_csv(os.path.join(tmp, f"{a}_15m.csv"))
        agg(n, "1D").to_csv(os.path.join(tmp, f"{a}.csv"))
        end = n.index[-1] if end is None else min(end, n.index[-1])
    rows, LAST = [], "2027-01-01"
    for h in range(24):
        t = int(d.last(h, 1)[0])
        q = trades(tmp, h, t, COST, 143, 144)
        q = q[pd.to_datetime(q["日"]) + pd.Timedelta(hours=h + 24) <= end + BAR15]       # 24時間たった取引だけ
        rows.append(q.assign(設定=sname(t), h=h))
    T = pd.concat(rows, ignore_index=True)
    print("ここまでの値段", end, "（UTC）　BTC", [r4(v, 0) for v in agg(pd.read_csv(os.path.join(tmp, "BTC_15m.csv"), index_col=0, parse_dates=True)["2026-12-01":], "1D").iloc[[0, -1]][["open", "close"]].to_numpy().ravel()[[0, 3]]])
    q = T[T.h.isin([0, 12])]
    print(q.drop(columns=["月", "h"]).round(4).to_string())
    P = [0.5 * T[T.h.isin([h, h + 12])].R.sum() for h in range(12)]
    print(f"オススメの形の12月：{len(q)}回、合計 {0.5 * q.R.sum():+.2f}%（1R＝1%）。始まりの時刻12組：真ん中 {med(P):+.2f}%、いちばん下 {min(P):+.2f}%、いちばん上 {max(P):+.2f}%、プラス {sum(v > 0 for v in P)}組")
    q.drop(columns=["月", "h"]).round(6).to_csv(os.path.join(OUT, "december.csv"), index=False)
    for h in (0, 12):                       # 12月のここまでを足して選び直すと、2027年の設定はどうなるか（確定は1月）
        v = months(tmp, h)[0][:, 143]
        for n, X, m0 in (("今までの学び", d.B[h], 36), ("学びを2015年8月から", d.N[h], A0)):
            Y = X.copy()
            Y[:, 143] = v
            print(f"　2027年の設定（{(h + 9) % 24}時、{n}）：", "、".join(sname(int(k)) for k in pick(Y, 144, m0, 3)))


def main():
    os.makedirs(OUT, exist_ok=True)
    dict(build=build, prep=prep, check=check, count=count, run=run, more=more, yahoo=yahoo, dec=dec)[sys.argv[5]]()


if __name__ == "__main__":
    main()
