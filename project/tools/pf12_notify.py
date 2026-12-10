#!/usr/bin/env python3
"""12個の注文（project/research/pf12_run.md）の「今日の注文」を計算して LINE に送り、前向きの記録をとる。

決まり（検証は pf1_lab.py・pf12_lab.py の「手で回す形」：決済は翌朝8時15分・上下の逆指値は別々・2番と12番は片側だけ）:
  ・1日の区切りは日本時間8時20分。条件は朝8時15分までにわかる値の1年の順位（pf1_lab.feature_table と同じ計算）。
  ・朝8:20（7〜10番）・昼12:30（2・4・5・6・12番）・夜22:30（1・3・11番）に、その時刻の注文を出す。
  ・量は1つにつき0.01ロット。同じ注文が重なったら（2・5・6番）足す。
  ・決済は翌朝8:15。逆指値は置いてから4時間（22:30だけ3時間15分）で取り消す。
  ・損切り・利確は入った値段から ATR×倍（ATR は UTC の日足の14日平均。検証と同じ）。損切りを先に見る。利確は次の足から。
  ・通知が時刻より15分以上遅れた時（作業環境の使用量の上限などで）は、成行と、もう値段が抜けた・期限の過ぎた逆指値を
    見送る（記録の状態も「見送り」）。まだ値段が届いていない逆指値は、そのまま置けば検証と同じになるので出す。
データ:
  ・値段・出来高は Binance の現物の5分足（ETHUSDT・SOLUSDT・BTCUSDT、data-api.binance.vision）。検証と同じ。
  ・DVOL は Deribit（www.deribit.com）。
  ・建玉・全体の口座のロング比率は Binance の先物の公開データ（data.binance.vision の日ごとのファイル）。
    この作業環境からは Binance の先物の API が使えない（Binance の地域の制限）。日ごとのファイルは UTC の日が終わってから
    約7時間後（日本時間16時ごろ）に出るので、ロング比率は朝・昼は前の日の8:55まで、夜はその日の8:55までの値で判定する
    （1・4・7・8番。文面に書く）。建玉（11番、夜）はその日の8:15の値がそろう。

使い方:
  python3 project/tools/pf12_notify.py morning|noon|night                    文面を表示するだけ（記録しない・待たない）
  python3 project/tools/pf12_notify.py morning|noon|night --send --log <csv>   その時刻まで待ってから計算し、LINE に送り、記録に足す
  python3 project/tools/pf12_notify.py status --log <csv>                     記録を今の値動きで確かめ直して表示
  python3 project/tools/pf12_notify.py replay <キャッシュ> [stale]            過去のデータで流し、検証（pf12_run_trades.csv）と同じか確かめる
  --now "2026-12-10 03:31"（UTC）で、その時刻に動かしたことにできる（試し用。待たない）
LINE への送信は line_notify.py と同じ（Messaging API の broadcast。トークンはこの作業環境のネットワークの設定で付く）。
"""
import argparse
import csv
import io
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import line_notify as LN  # noqa: E402
import marketdata as MD  # noqa: E402

B5, DAY, JST = pd.Timedelta(minutes=5), pd.Timedelta(days=1), pd.Timedelta(hours=9)
SH = 280                                   # 日本時間8時20分＝UTC23時20分＝UTCの日の中の280本目
EXIT, EXIT0 = 279, 240                     # 決済は8時15分。逆指値を置いておく長さは元の決済（5時）で決まる
SLOTS = {"morning": 280, "noon": 42, "night": 162}
SLOT_JP = {"morning": "朝8:20", "noon": "昼12:30", "night": "夜22:30"}
LATE = pd.Timedelta(minutes=15)            # 通知がこれより遅れたら、成行と、もう値段が抜けた逆指値は見送る
COINS = ("ETH", "SOL")
COST = {"ETH": 0.0005, "SOL": 0.001}
SWAP = {"ETH": 0.35 / 360, "SOL": 0.116667 / 360}
SCHED = np.array([1, 1, 1, 1, 3, 0, 0])   # スワップの時刻（UTC）の曜日ごとの日数（xs2_lab.add_swap と同じ）
LOT = {"ETH": 1.0, "SOL": 10.0}
ARCH = "https://data.binance.vision/data/futures/um/daily/metrics"
WD = "月火水木金土日"
warnings.filterwarnings("ignore", category=RuntimeWarning)
CACHE = os.environ.get("PF12_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "pf12_notify"))

# 12個（pf_search_short_rep.csv の順）。cond は (値, 種類, 状態)。tri：その状態の日。dir：取引の向きとの関係（0 同じ・1 逆・2 真ん中）
PICKS = [
    dict(no=1, coin="ETH", slot="night", kind="B", dirn="crowd", sl=1.0, tp=2.0, cond=(("atr", "tri", 0), ("dvolc", "tri", 0)),
         what="成行・ETHのロング比率の逆張り"),
    dict(no=2, coin="SOL", slot="noon", kind="A", lb=288, one=("btc1", -1), sl=0.5, tp=1.0, cond=(("btc1", "dir", 1), ("skew", "dir", 2)),
         what="直前24時間の高値・安値へ逆指値（BTCの前の日と逆の側だけ）"),
    dict(no=3, coin="SOL", slot="night", kind="A", lb=96, sl=1.0, tp=2.0, cond=(("atr", "tri", 2), ("rng", "tri", 0)),
         what="直前8時間の高値・安値へ逆指値（上下）"),
    dict(no=4, coin="SOL", slot="noon", kind="B", dirn="crowd", sl=1.0, tp=0.0, cond=(("dvolc", "tri", 0), ("vlm", "tri", 2)),
         what="成行・SOLのロング比率の逆張り"),
    dict(no=5, coin="SOL", slot="noon", kind="A", lb=288, sl=0.5, tp=1.0, cond=(("vlm", "tri", 0), ("skew", "dir", 2)),
         what="直前24時間の高値・安値へ逆指値（上下）"),
    dict(no=6, coin="SOL", slot="noon", kind="A", lb=288, sl=0.5, tp=1.0, cond=(("vlm", "tri", 0), ("wkend", "tri", 1)),
         what="直前24時間の高値・安値へ逆指値（上下）"),
    dict(no=7, coin="ETH", slot="morning", kind="W", sl=1.0, tp=2.0, cond=(("dvolc", "tri", 0), ("ma20", "dir", 0)),
         what="成行・BTCのロング比率の逆張り（WC03b）"),
    dict(no=8, coin="ETH", slot="morning", kind="A", lb=48, sl=1.0, tp=0.0, cond=(("dvolc", "tri", 1), ("crowd", "dir", 2)),
         what="直前4時間の高値・安値へ逆指値（上下）"),
    dict(no=9, coin="SOL", slot="morning", kind="B", dirn="ma20", sl=1.0, tp=0.0, cond=(("dvolc", "tri", 0), ("vlm", "tri", 2)),
         what="成行・20日平均の側"),
    dict(no=10, coin="SOL", slot="morning", kind="B", dirn="ma20", sl=1.0, tp=2.0, cond=(("skew", "dir", 0), ("wkend", "tri", 0)),
         what="成行・20日平均の側"),
    dict(no=11, coin="SOL", slot="night", kind="B", dirn="mom24", sl=1.0, tp=1.0, cond=(("oi", "tri", 2), ("mom1", "dir", 1)),
         what="成行・直前24時間の向き"),
    dict(no=12, coin="ETH", slot="noon", kind="A", lb=288, one=("mom5", 1), sl=0.5, tp=1.0, cond=(("vlm", "tri", 0), ("mom5", "dir", 0)),
         what="直前24時間の高値・安値へ逆指値（5日の値動きの側だけ）"),
]
COND_JP = {  # 条件（この日だけ注文する）。合わなかった時に「なし」の理由として出す
    ("atr", 0): "ATRが低い日だけ", ("atr", 2): "ATRが高い日だけ", ("rng", 0): "前の日の値幅が狭い日だけ",
    ("dvolc", 0): "DVOLが下げた日だけ", ("dvolc", 1): "DVOLの変化が小さい日だけ", ("vlm", 0): "前の日の出来高が少ない日だけ",
    ("vlm", 2): "前の日の出来高が多い日だけ", ("oi", 2): "建玉が大きく増えた日だけ", ("wkend", 0): "土日だけ", ("wkend", 1): "平日だけ",
    ("skew", 2): "スキューが真ん中の日だけ", ("skew", 0): "スキューと同じ向きの時だけ", ("crowd", 2): "ロング比率が真ん中の日だけ",
    ("ma20", 0): "20日平均の側と同じ向きの時だけ", ("mom1", 1): "前の日の動きと逆の時だけ", ("btc1", 1): "BTCの前の日と逆の向きだけ",
    ("mom5", 0): "5日の動きと同じ向きだけ",
}


def summer(day):
    """米国の夏時間（3月の第2日曜〜11月の第1日曜）の日か。この間は Vantage のサーバーが GMT+3、スワップの時刻が UTC21時。"""
    mar, nov = pd.Timestamp(day.year, 3, 1), pd.Timestamp(day.year, 11, 1)
    start = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    end = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    return start <= day.normalize() < end


# ---------------------------------------------------------------- 計算の部品（pf1_lab・xs1_lab・z1_lab・z2_lab と同じ）
def tri(r):
    r = np.asarray(r, float)
    o = np.full(len(r), -1)
    ok = np.isfinite(r)
    o[ok] = np.minimum((r[ok] * 3).astype(int), 2)
    return o


def rank_now(x, n=365, mp=180):
    return pd.Series(np.asarray(x, float)).rolling(n, min_periods=mp).rank(pct=True).to_numpy()


def rk365(x):
    return pd.Series(np.asarray(x, float)).shift(1).rolling(365, min_periods=180).rank(pct=True).to_numpy()


def daily(dO, dH, dL, dC):
    pc = np.r_[np.nan, dC[:-1]]
    with np.errstate(all="ignore"):
        tr = np.nanmax(np.vstack([dH - dL, np.abs(dH - pc), np.abs(dL - pc)]), axis=0)
    return dict(dO=dO, dH=dH, dL=dL, dC=dC, atr=pd.Series(tr).rolling(14).mean().shift(1).to_numpy(), rng=np.r_[np.nan, (dH - dL)[:-1]])


def prev(v):
    return np.r_[np.nan, np.asarray(v, float)[:-1]]


class Mkt:
    """5分足（UTCの0時からの格子）・UTCの日の足・8時20分区切りの日の足と、条件の値。"""

    def __init__(self, K, MET, DV, d0, end):
        self.d0 = pd.Timestamp(d0)
        g5 = pd.date_range(self.d0, end, freq="5min", inclusive="left")
        self.g5, self.N = g5, len(g5)
        self.F, self.V, self.real = {}, {}, {}
        for a, df in K.items():
            f = df[~df.index.duplicated()].sort_index().reindex(g5)
            ok = np.flatnonzero(f["close"].notna().to_numpy())
            self.real[a] = int(ok[-1]) if len(ok) else -1        # 本当にある最後の足
            for c in ("open", "high", "low", "close"):
                f[c] = f[c].ffill()
            self.F[a] = {k: np.ascontiguousarray(f[c].to_numpy(float)) for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"))}
            self.V[a] = np.nan_to_num(f["volume"].to_numpy(float))
        nd = -(-self.N // 288)
        m = -(-(self.N - SH) // 288)
        self.nd, self.m = nd, m
        self.U, self.S, self.s = {}, {}, {}
        for a, F in self.F.items():
            M = {k: np.r_[F[k], np.full(nd * 288 - self.N, np.nan)].reshape(nd, 288) for k in "OHLC"}
            self.U[a] = daily(M["O"][:, 0], M["H"].max(1), M["L"].min(1), M["C"][:, -1])        # UTCの日（取引の ATR）
            S = {k: np.r_[F[k][SH:], np.full(m * 288 - (self.N - SH), np.nan)] for k in "OHLC"}
            Sm = {k: S[k].reshape(m, 288) for k in S}
            self.S[a] = S
            self.s[a] = daily(Sm["O"][:, 0], Sm["H"].max(1), Sm["L"].min(1), Sm["C"][:, -1])   # 8時20分区切り
        self.t815 = self.d0 + SH * B5 + pd.to_timedelta(np.arange(m), unit="D") - B5
        self.MET, self.DV = MET, DV
        self.FT = {a: self.features(a) for a in COINS}
        self.crowd_h = {a: self.hourly_rank(a) for a in COINS}
        self.wc = self.wc03b()

    # ---- 条件（pf1_lab.feature_table と同じ）
    def log_ratio(self, a):
        met = self.MET.get(a)
        if met is None or not len(met):
            return pd.Series(dtype=float)
        met = met[~met.index.duplicated(keep="last")].sort_index()
        s = met["count_long_short_ratio"].astype(float)
        return np.log(s[s > 0])

    def features(self, a):
        s, m, t815 = self.s[a], self.m, self.t815
        dO, dC = s["dO"], s["dC"]
        out = {}
        with np.errstate(all="ignore"):
            out["atr"] = tri(rank_now(s["atr"]))
            out["rng"] = tri(rank_now(s["rng"] / s["atr"]))
            out["mom1"] = np.sign(prev(dC - dO))
            out["mom5"] = np.sign(prev(dC) - np.r_[np.full(5, np.nan), dO[:-5]])
            out["ma20"] = np.sign(prev(dC) - pd.Series(dC).rolling(20).mean().shift(1).to_numpy())
            Bs = self.s["BTC"]
            out["btc1"] = np.sign(prev(Bs["dC"][:m] - Bs["dO"][:m]))
            v = np.r_[self.V[a][SH:], np.zeros(m * 288 - (self.N - SH))].reshape(m, 288).sum(1)
            out["vlm"] = tri(rank_now(prev(v)))
            G = self.log_ratio(a)
            cr = rank_now(G.reindex(t815, method="ffill").to_numpy()) if len(G) else np.full(m, np.nan)
            out["crowd"] = np.where(np.isfinite(cr), np.where(cr >= 0.7, -1.0, np.where(cr <= 0.3, 1.0, 0.0)), np.nan)
            met = self.MET.get(a)
            if met is not None and len(met) and (met["sum_open_interest"].astype(float) > 0).any():
                oi = met["sum_open_interest"].astype(float)
                oi = oi[(oi > 0) & ~oi.index.duplicated(keep="last")].sort_index()
                o1, o0 = oi.reindex(t815, method="ffill").to_numpy(), oi.reindex(t815 - DAY, method="ffill").to_numpy()
                out["oi"] = tri(rank_now(np.where(t815 >= oi.index[0] + DAY, o1 / o0 - 1, np.nan)))
            else:
                out["oi"] = np.full(m, -1)
            if self.DV is not None and len(self.DV):
                dv = self.DV[~self.DV.index.duplicated(keep="last")].sort_index()
                dvv = dv.reindex(t815 - pd.Timedelta(minutes=75), method="ffill")
                dvv[t815 - pd.Timedelta(minutes=75) < dv.index[0]] = np.nan
                dvv = dvv.to_numpy()
                out["dvolc"] = tri(rank_now(dvv - prev(dvv)))
            else:
                out["dvolc"] = np.full(m, -1)
            r = np.r_[np.nan, np.diff(np.log(self.S[a]["C"]))][:m * 288].reshape(m, 288)
            r = np.where(np.isfinite(r), r, 0.0)
            rv = (r ** 2).sum(1)
            rv = np.where(rv > 0, rv, np.nan)
            sk = np.sqrt(288) * (r ** 3).sum(1) / rv ** 1.5
            rz = rk365(sk)
            out["skew"] = np.where(np.isfinite(rz), np.where(rz >= 0.8, 1.0, np.where(rz <= 0.2, -1.0, 0.0)), np.nan)
        wd = (pd.DatetimeIndex(t815) + pd.Timedelta(hours=9, minutes=5)).dayofweek
        out["wkend"] = np.where(wd >= 5, 0, 1)
        return out

    def hourly_rank(self, a):
        """1・4番の向き：全体の口座のロング比率の1時間ごとの値の、1年（8760時間）の中の順位（その1時間が終わった時にわかる）。"""
        G = self.log_ratio(a)
        if not len(G):
            return pd.Series(dtype=float)
        r1 = G.resample("1h").last().rolling(8760, min_periods=4320).rank(pct=True)
        r1.index = r1.index + pd.Timedelta(hours=1)
        return r1

    def wc03b(self):
        """7番の向き：BTCの全体の口座のロング比率の、朝8時15分の値の1年の順位。上から2割で売り・下から2割で買い。"""
        G = self.log_ratio("BTC")
        if not len(G):
            return np.zeros(self.m)
        r = rank_now(G.reindex(self.t815, method="ffill").to_numpy())
        return -np.where(r >= 0.8, 1, np.where(r <= 0.2, -1, 0))

    # ---- 注文
    def bar_time(self, b):
        return self.d0 + int(b) * B5

    def cycle_of(self, t):
        return int((pd.Timestamp(t) - (self.d0 + SH * B5)) // DAY)

    def slot_bar(self, c, slot):
        bod = SLOTS[slot]
        return (c + (1 if bod < SH else 0)) * 288 + bod

    def cond_ok(self, p, c, side):
        """条件に合うか（side はその注文の向き）と、合わない時の理由。"""
        ft = self.FT[p["coin"]]
        for f, kind, k in p["cond"]:
            v = ft[f][c] if c < len(ft[f]) else np.nan
            if not np.isfinite(v) or (kind == "tri" and v < 0):
                return False, "データなし"
            if kind == "tri":
                ok = v == k
            else:
                rel = v * side
                ok = (rel > 0) if k == 0 else ((rel < 0) if k == 1 else (rel == 0))
            if not ok:
                return False, COND_JP.get((f, k), f)
        return True, ""

    def direction(self, p, b):
        a = p["coin"]
        C = self.F[a]["C"]
        if p["dirn"] == "crowd":
            cr = self.crowd_h[a].reindex([self.bar_time(b - 1)], method="ffill").to_numpy()[0] if len(self.crowd_h[a]) else np.nan
            return (-1 if cr >= 0.7 else (1 if cr <= 0.3 else 0)), cr
        if p["dirn"] == "ma20":
            ma = np.mean(C[b - 5760:b])
            return int(np.sign(C[b - 1] - ma)), ma
        if p["dirn"] == "mom24":
            return int(np.sign(C[b - 1] - C[b - 289])), C[b - 289]
        raise ValueError(p["dirn"])

    def orders(self, c, slot, picks=PICKS):
        """日 c の、その時刻の注文。逆指値は向きごとに1つ（上下に置く形は2つ）。条件に合わないものは skip に理由を入れる。"""
        out, skip = [], []
        for p in picks:
            if p["slot"] != slot:
                continue
            a = p["coin"]
            b = self.slot_bar(c, slot)
            last = (c + 1) * 288 + EXIT
            last0 = (c + 1) * 288 + EXIT0
            d = b // 288
            A = self.U[a]["atr"][d] if d < len(self.U[a]["atr"]) else np.nan
            base = dict(no=p["no"], coin=a, slot=slot, c=c, b=b, last=last, A=A, slk=p["sl"], tpk=p["tp"])
            if not (A > 0) or b < 5761 or b - 1 > self.real[a]:
                skip.append((p["no"], "データ不足"))
                continue
            if p["kind"] == "A":
                F = self.F[a]
                hi, lo = np.max(F["H"][b - p["lb"]:b]), np.min(F["L"][b - p["lb"]:b])
                sides = (1, -1)
                if "one" in p:
                    f, sg = p["one"]
                    v = self.FT[a][f][c]
                    sides = (int(sg * v),) if np.isfinite(v) and v != 0 else ()
                    if not sides:
                        skip.append((p["no"], "向きが決まらない"))
                        continue
                watch = min(48, (last0 - b) // 2)
                why = ""
                for sd in sides:
                    ok, why = self.cond_ok(p, c, sd)
                    if ok:
                        out.append(dict(base, kind=1, side=sd, level=hi if sd > 0 else lo, watch=watch))
                if not any(o["no"] == p["no"] for o in out):
                    skip.append((p["no"], why))
                continue
            if p["kind"] == "W":
                sd = int(self.wc[c]) if c < len(self.wc) else 0
                ref = None
            else:
                sd, ref = self.direction(p, b)
            if sd == 0:
                why = "BTCのロング比率が真ん中" if p["kind"] == "W" else ("ロング比率が真ん中" if p.get("dirn") == "crowd" else "向きが決まらない")
                skip.append((p["no"], "データなし" if p.get("dirn") == "crowd" and not np.isfinite(ref) else why))
                continue
            ok, why = self.cond_ok(p, c, sd)
            if ok:
                out.append(dict(base, kind=0, side=sd, level=np.nan, watch=1))
            else:
                skip.append((p["no"], why))
        return out, skip

    # ---- 約定・決済（pf1_lab._sim と同じ）
    def simulate(self, o):
        a = o["coin"]
        O, H, L, C = (self.F[a][k] for k in "OHLC")
        real, b, last, A = self.real[a], o["b"], o["last"], o["A"]
        side, e, j = o["side"], np.nan, -1
        if o["kind"] == 0:
            if b > real:
                return dict(state="待ち")
            j, e = b, O[b]
        else:
            U = o["level"] if side > 0 else np.nan
            D = o["level"] if side < 0 else np.nan
            wend = min(b + o["watch"], last - 1)
            for t in range(b, wend):
                if t > real:
                    return dict(state="待ち")
                if side > 0 and H[t] >= U:
                    j, e = t, max(O[t], U)
                    break
                if side < 0 and L[t] <= D:
                    j, e = t, min(O[t], D)
                    break
            if j < 0:
                return dict(state="約定せず")
        s_ = e - side * o["slk"] * A
        t_ = e + side * o["tpk"] * A if o["tpk"] > 0 else np.nan
        xp, xb, why = C[last - 1], last - 1, "8:15に決済"
        for t in range(j, last):
            if t > real:
                return dict(state="持っている", j=j, e=e, sl=s_, tp=t_)
            if side > 0:
                if L[t] <= s_:
                    xp, xb, why = (s_ if t == j else min(O[t], s_)), t, "損切り"
                    break
                if t > j and t_ == t_ and H[t] >= t_:
                    xp, xb, why = max(O[t], t_), t, "利確"
                    break
            else:
                if H[t] >= s_:
                    xp, xb, why = (s_ if t == j else max(O[t], s_)), t, "損切り"
                    break
                if t > j and t_ == t_ and L[t] <= t_:
                    xp, xb, why = min(O[t], t_), t, "利確"
                    break
        if xb > real:
            return dict(state="持っている", j=j, e=e, sl=s_, tp=t_)
        te, tx = self.bar_time(j), self.bar_time(xb + 1)
        gross = side * (xp - e) / A
        if side > 0:                                   # 買いがスワップの時刻（UTC22時、夏は21時）をまたいだら（xs2_lab.add_swap と同じ）
            day = te.normalize()
            roll = day + pd.Timedelta(hours=21 if summer(day) else 22)
            if roll <= te:
                roll += DAY
            if roll < tx:
                gross -= SCHED[roll.dayofweek] * SWAP[a] * e / A
        R = gross - COST[a] * e / A
        return dict(state="決済", j=j, e=e, sl=s_, tp=t_, xb=xb, xp=xp, te=te, tx=tx, why=why, R=R)


# ---------------------------------------------------------------- データ
def _get(url, tries=3):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == tries - 1:
                raise
        except Exception:
            if k == tries - 1:
                raise
        time.sleep(1.5)


def metrics_live(coin, now, days=380):
    """先物の公開データ（日ごとのファイル）。出ているものだけ。取ったファイルは CACHE に置いて、次から使い回す。"""
    os.makedirs(CACHE, exist_ok=True)
    sym = f"{coin}USDT"
    ds = pd.date_range((now - pd.Timedelta(days=days)).normalize(), now.normalize(), freq="D")

    def one(d):
        p = os.path.join(CACHE, f"{sym}-metrics-{d:%Y-%m-%d}.csv")
        if os.path.exists(p):
            return pd.read_csv(p)
        z = _get(f"{ARCH}/{sym}/{sym}-metrics-{d:%Y-%m-%d}.zip")
        if z is None:
            return None
        with zipfile.ZipFile(io.BytesIO(z)) as f:
            df = pd.read_csv(f.open(f.namelist()[0]))
        df.to_csv(p, index=False)
        return df

    with ThreadPoolExecutor(16) as ex:
        parts = [x for x in ex.map(one, ds) if x is not None]
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["create_time"])
    df = df.drop(columns=["create_time", "symbol"]).drop_duplicates("time").sort_values("time")
    return df.set_index("time")


def dvol_live(now, days=380):
    rows, end = [], int(now.timestamp() * 1000)
    st = int((now - pd.Timedelta(days=days)).timestamp() * 1000)
    while end > st:
        import json
        d = json.loads(_get("https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC"
                            f"&start_timestamp={st}&end_timestamp={end}&resolution=3600"))["result"]
        data = d.get("data") or []
        if not data:
            break
        rows += data
        first = min(v[0] for v in data)
        if first >= end:
            break
        end = first - 1
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"])
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    return df.drop_duplicates("t").sort_values("t").set_index("t")["close"]


def klines(sym, start, end=None):
    df = MD.binance_klines_fast(sym, "5m", start.strftime("%Y-%m-%d %H:%M"), end, workers=6)
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    return df


def fetch_live(now, days=400):
    """値段（400日）・先物の公開データ（380日）・DVOL（380日）。"""
    start = (now - pd.Timedelta(days=days)).normalize()
    with ThreadPoolExecutor(6) as ex:
        fk = {a: ex.submit(klines, f"{a}USDT", start if a != "BTC" else (now - pd.Timedelta(days=40)).normalize()) for a in ("ETH", "SOL", "BTC")}
        fm = {a: ex.submit(metrics_live, a, now) for a in ("ETH", "SOL", "BTC")}
        fd = ex.submit(dvol_live, now)
        K = {a: f.result() for a, f in fk.items()}
        MET = {a: _safe(f, pd.DataFrame(), f"{a}の先物の公開データ") for a, f in fm.items()}
        DV = _safe(fd, pd.Series(dtype=float), "DVOL")
    return dict(K=K, MET=MET, DV=DV, d0=start)


def _safe(fut, default, name):
    try:
        return fut.result()
    except Exception as e:  # noqa: BLE001
        print(f"{name}が取れなかった：{e}", file=sys.stderr)
        return default


def top_up(data, now):
    """時刻のあとに、終わった5分足だけを足す。"""
    for a, df in data["K"].items():
        new = klines(f"{a}USDT", df.index[-1] - pd.Timedelta(minutes=30), None)
        data["K"][a] = pd.concat([df, new])
        data["K"][a] = data["K"][a][~data["K"][a].index.duplicated(keep="last")].sort_index()


def make_mkt(data, now):
    return Mkt(data["K"], data["MET"], data["DV"], data["d0"], now.normalize() + 3 * DAY)


# ---------------------------------------------------------------- 記録
FIELDS = ["注文ID", "日", "時刻", "番号", "銘柄", "注文", "向き", "逆指値", "ATR", "損切りATR倍", "利確ATR倍", "ロット", "通知（日本時間）",
          "受付の終わり（日本時間）", "決済の時刻（日本時間）", "状態", "入った時刻（日本時間）", "入った値段", "損切り", "利確",
          "決済（日本時間）", "決済の値段", "決済の理由", "R", "円（0.01ロット）", "ドル円", "メモ"]


def load_log(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_log(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def jst(t, fmt="%Y-%m-%d %H:%M"):
    return f"{pd.Timestamp(t) + JST:{fmt}}"


def from_jst(s):
    return pd.Timestamp(s) - JST


def refresh(mk, rows, fx):
    """待ち・持っている注文を、今の値動きで確かめ直す。"""
    for r in rows:
        if r["状態"] not in ("待ち", "持っている"):
            continue
        c = mk.cycle_of(from_jst(r["日"] + " 08:20"))
        slot = {"8:20": "morning", "12:30": "noon", "22:30": "night"}[r["時刻"]]
        o = dict(no=int(r["番号"]), coin=r["銘柄"], slot=slot, c=c, b=mk.slot_bar(c, slot), last=(c + 1) * 288 + EXIT, A=float(r["ATR"]),
                 slk=float(r["損切りATR倍"]), tpk=float(r["利確ATR倍"]), kind=0 if r["注文"] == "成行" else 1, side=1 if r["向き"] == "買い" else -1,
                 level=float(r["逆指値"]) if r["逆指値"] else np.nan, watch=min(48, (((c + 1) * 288 + EXIT0) - mk.slot_bar(c, slot)) // 2))
        if o["b"] >= mk.N:
            continue
        res = mk.simulate(o)
        r["状態"] = res["state"]
        if "e" in res:
            r["入った時刻（日本時間）"], r["入った値段"] = jst(mk.bar_time(res["j"])), f"{res['e']:.4f}"
            r["損切り"] = f"{res['sl']:.4f}"
            r["利確"] = f"{res['tp']:.4f}" if np.isfinite(res["tp"]) else ""
        if res["state"] == "決済":
            r["決済（日本時間）"], r["決済の値段"], r["決済の理由"] = jst(res["tx"]), f"{res['xp']:.4f}", res["why"]
            r["R"] = f"{res['R']:.4f}"
            r["円（0.01ロット）"] = f"{res['R'] * 0.01 * LOT[o['coin']] * o['A'] * float(r.get('ドル円') or fx):.0f}"
    return rows


def stats(rows):
    done = [r for r in rows if r["状態"] == "決済"]
    if not done:
        return None
    R = np.array([float(r["R"]) for r in done])
    y = np.array([float(r["円（0.01ロット）"]) for r in done])
    order = np.argsort([r["決済（日本時間）"] for r in done], kind="stable")
    cy = np.cumsum(y[order])
    dd = float(np.max(np.maximum.accumulate(np.r_[0.0, cy])[1:] - cy))
    pf = R[R > 0].sum() / -R[R < 0].sum() if (R < 0).any() else np.inf
    return dict(n=len(done), pf=pf, yen=y.sum(), dd=dd, win=int((R > 0).sum()))


# ---------------------------------------------------------------- 文面
def px(v):
    return f"{v:,.2f}"


def sjp(s):
    return "買い" if s > 0 else "売り"


def server_time(t):
    """MT5（Vantage）のサーバーの時刻：日本時間の7時間前（米国の夏時間は6時間前）。"""
    return t + JST - pd.Timedelta(hours=6 if summer(t) else 7)


def slot_time(now, slot):
    """now に一番近い、その時刻（UTC）。始まる15分前から6時間あとまで。"""
    bod = SLOTS[slot]
    for k in (0, -1, 1):
        t = now.normalize() + pd.Timedelta(days=k) + bod * B5
        if t - pd.Timedelta(minutes=15) <= now < t + pd.Timedelta(hours=6):
            return t
    raise SystemExit(f"{slot} の時刻の近くではありません（UTC {now}）")


def group_orders(os_):
    """同じ銘柄・同じ向き・同じ値段の逆指値（2・5・6番）は1つにまとめて、ロットを足す。"""
    g = {}
    for o in os_:
        key = (o["coin"], o["kind"], o["side"], round(o["level"], 6) if o["kind"] == 1 else o["no"], o["slk"], o["tpk"])
        g.setdefault(key, []).append(o)
    return list(g.values())


def order_text(grp, now_px):
    o = grp[0]
    nos = "・".join(f"{x['no']}番" for x in grp)
    lot = f"{0.01 * len(grp):.2f}ロット"
    A, sd = o["A"], o["side"]
    slw, tpw = o["slk"] * A, o["tpk"] * A
    if o["kind"] == 0:
        e = now_px[o["coin"]]
        tp = f"・利確 約{px(e + sd * tpw)}（ATR×{o['tpk']:g}）" if o["tpk"] > 0 else "・利確なし"
        return [f"{nos} {o['coin']} 成行で{sjp(sd)} {lot}（今 {px(e)}）",
                f"　損切り 約{px(e - sd * slw)}（入った値段から{px(slw)}・ATR×{o['slk']:g}）{tp}"]
    e = o["level"]
    tp = f"・利確 {px(e + sd * tpw)}" if o["tpk"] > 0 else "・利確なし"
    beyond = (now_px[o["coin"]] >= e) if sd > 0 else (now_px[o["coin"]] <= e)
    mark = "（もう抜けている→成行で入る）" if beyond else ""
    return [f"{nos} {o['coin']} {sjp(sd)}の逆指値 {px(e)} {lot}{mark}", f"　損切り {px(e - sd * slw)}{tp}"]


def late_split(mk, os_, now):
    """通知が遅れた時に、まだ出せる注文（値段が届いていない逆指値）と、見送る注文（成行・もう値段が抜けた逆指値・期限の過ぎた逆指値）に分ける。
    値段が抜けたかは、時刻の足から now の足まで（逆指値を置いておく間だけ）の高値・安値で見る（simulate の約定と同じ見方）。"""
    keep, drop = [], []
    nb = int((now - mk.d0) // B5)
    for o in os_:
        if o["kind"] == 0:
            drop.append((o, "成行の時刻を過ぎた"))
            continue
        if now >= mk.bar_time(o["b"] + o["watch"]):
            drop.append((o, "逆指値の期限を過ぎた"))
            continue
        F = mk.F[o["coin"]]
        e = min(nb, mk.real[o["coin"]], o["b"] + o["watch"] - 1, o["last"] - 2)
        seg = slice(o["b"], e + 1)
        hit = e >= o["b"] and (np.max(F["H"][seg]) >= o["level"] if o["side"] > 0 else np.min(F["L"][seg]) <= o["level"])
        if hit:
            drop.append((o, "もう値段が抜けた"))
        else:
            keep.append(o)
    return keep, drop


def order_row(mk, o, day, slot, now, fx):
    x = mk.bar_time(o["b"] + o["watch"]) if o["kind"] == 1 else mk.bar_time(o["b"] + 1)
    return {"注文ID": f"{day} {o['no']}番 {sjp(o['side'])}", "日": day, "時刻": SLOT_JP[slot][1:], "番号": o["no"], "銘柄": o["coin"],
            "注文": "成行" if o["kind"] == 0 else "逆指値", "向き": sjp(o["side"]), "逆指値": f"{o['level']:.4f}" if o["kind"] == 1 else "",
            "ATR": f"{o['A']:.4f}", "損切りATR倍": f"{o['slk']:g}", "利確ATR倍": f"{o['tpk']:g}", "ロット": "0.01", "通知（日本時間）": jst(now),
            "受付の終わり（日本時間）": jst(x), "決済の時刻（日本時間）": jst(mk.bar_time(o["last"])), "状態": "待ち", "ドル円": f"{fx:.2f}"}


def run(slot, now, mk, rows, fx, fx_src, stale_note):
    T = slot_time(now, slot)
    b = int(round((T - mk.d0) / B5))
    c = (b - SH) // 288 if b >= SH else 0
    day = jst(mk.d0 + SH * B5 + c * DAY, "%Y-%m-%d")
    if any(r["日"] == day and r["時刻"] == {"morning": "8:20", "noon": "12:30", "night": "22:30"}[slot] for r in rows):
        return "dup", rows
    os_, skip = mk.orders(c, slot)
    late, late_m = now - T >= LATE, int((now - T).total_seconds() // 60)
    drop = []
    if late:
        os_, drop = late_split(mk, os_, now)
    now_px = {a: float(mk.F[a]["C"][mk.real[a]]) for a in COINS}
    tj = T + JST
    head = f"【12個の注文 {tj.month}/{tj.day}({WD[tj.dayofweek]}) {SLOT_JP[slot]}】"
    lines = [head]
    if late:
        lines.append(f"※ この通知は{late_m}分遅れました。成行と、通知までに値段が抜けた逆指値・期限の過ぎた逆指値は見送る（記録も見送り）。")
    if slot == "morning":
        lines.append("8:15の決済がまだなら今決済し、残っている予約注文を取り消す。")
    grps = group_orders(os_)
    if grps:
        stops = [o for o in os_ if o["kind"] == 1]
        if stops:
            x = mk.bar_time(stops[0]["b"] + stops[0]["watch"])
            lines.append(f"■ {SLOT_JP[slot][1:]}の注文（逆指値の期限 {jst(x, '%H:%M')}・MT5のサーバー時刻で{server_time(x):%H:%M}）")
        else:
            lines.append(f"■ {SLOT_JP[slot][1:]}の注文")
        for g in grps:
            lines += order_text(g, now_px)
    else:
        lines.append(f"■ {SLOT_JP[slot][1:]}の注文はなし")
    if skip:
        lines.append("なし：" + "・".join(f"{n}番（{w}）" for n, w in skip))
    if drop:
        lines.append("見送り：" + "・".join(f"{o['no']}番 {o['coin']} {sjp(o['side'])}（{w}）" for o, w in drop))
    if slot == "morning":
        plan = []
        for s2 in ("noon", "night"):
            cands = []
            for p in PICKS:
                if p["slot"] != s2:
                    continue
                if p["no"] == 11:
                    cands.append("11番は夜に判定")
                    continue
                pre = [x for x in p["cond"] if x[1] == "tri" or (x[1] == "dir" and x[2] == 2)]
                ok = all(mk.cond_ok(dict(p, cond=(x,)), c, 1)[0] for x in pre)
                if ok and "one" in p:
                    f, sg = p["one"]
                    v = mk.FT[p["coin"]][f][c]
                    ok = np.isfinite(v) and v != 0
                    if ok:
                        cands.append(f"{p['no']}番（{p['coin']}・{sjp(sg * v)}だけ）")
                        continue
                if ok:
                    cands.append(f"{p['no']}番（{p['coin']}）")
            plan.append(f"{SLOT_JP[s2][1:]}：" + ("・".join(cands) if cands else "なし"))
        lines.append("■ きょうの昼・夜（条件は朝に決まる。向きと値段はその時刻に送る）")
        lines += plan
    if any(o["kind"] == 1 for o in os_):
        sides = {}
        for o in os_:
            if o["kind"] == 1:
                sides.setdefault(o["no"], set()).add(o["side"])
        both = any(len(v) == 2 for v in sides.values())      # 上下の両方が残っている番号があるか
        lines.append(("逆指値は上下を別々に置く。" if both else "") + ("置く前に" if late else "もう") + "値段が抜けていたら成行で入る（損切り・利確の値段はそのまま）。"
                     "約定しなかった逆指値は期限で取り消す。")
    lines.append("決済はあすの朝8:15。")
    if stale_note:
        lines.append(stale_note)
    lines.append(f"ATR：ETH {mk.U['ETH']['atr'][b // 288]:,.1f}・SOL {mk.U['SOL']['atr'][b // 288]:,.2f}ドル／値段はBinance（Vantageとは少しずれます）")
    if slot == "morning":
        prev_res = [r for r in rows if r["状態"] in ("決済", "約定せず") and r["日"] == jst(mk.d0 + SH * B5 + (c - 1) * DAY, "%Y-%m-%d")]
        res = [f"{r['番号']}番{r['銘柄']}{r['向き']} " + (f"{float(r['R']):+.2f}R・{int(float(r['円（0.01ロット）'])):+,}円" if r["状態"] == "決済" else "約定せず")
               for r in prev_res]
        lines.append("前の日の結果：" + ("、".join(res) if res else "取引なし"))
    st = stats(rows)
    lines.append(f"記録：決済{st['n']}回・勝ち{st['win']}回・PF{st['pf']:.2f}・{st['yen']:+,.0f}円（0.01ロット）・落ち込み{st['dd']:,.0f}円"
                 if st else "記録：これから（0.01ロットで数える）")
    text = "\n".join(lines)
    for o in os_:
        rows.append({**order_row(mk, o, day, slot, now, fx), "メモ": stale_note if (o["no"] in (1, 4, 7, 8) and stale_note) else ""})
    for o, w in drop:
        rows.append({**order_row(mk, o, day, slot, now, fx), "ロット": "0", "状態": "見送り", "メモ": f"通知が{late_m}分遅れたので見送り（{w}）"})
    for n, w in skip:
        p = next(q for q in PICKS if q["no"] == n)
        rows.append({"注文ID": f"{day} {n}番", "日": day, "時刻": SLOT_JP[slot][1:], "番号": n, "銘柄": p["coin"], "ロット": "0",
                     "通知（日本時間）": jst(now), "状態": "なし", "メモ": w})
    return text, rows


def stale_text(mk, slot):
    nos = {"morning": "7・8番", "noon": "4番", "night": "1番"}[slot]
    t = [mk.MET[a].index[-1] for a in ("ETH", "SOL", "BTC") if a in mk.MET and len(mk.MET[a])]
    if not t:
        return f"ロング比率・建玉のデータが取れなかった（{nos}・11番は見送り）。"
    return (f"{nos}のロング比率は{jst(min(t), '%m/%d %H:%M')}までの値で判定（BinanceのAPIがこの作業環境から使えないので、"
            "1日遅れで出る公開ファイルの値）。")


# ---------------------------------------------------------------- 過去で流す（確かめ）
def replay(cache, stale=False):
    import binance_futures_data as BF
    K = {a: pd.read_csv(os.path.join(cache, f"{a}_5m.csv"), index_col=0, parse_dates=True) for a in ("ETH", "SOL", "BTC")}
    MET = {a: BF.metrics(cache, a) for a in ("ETH", "SOL", "BTC")}
    DV = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    END = pd.Timestamp("2026-11-25")
    t0 = time.time()
    mk = Mkt(K, MET, DV, "2020-09-01", END + pd.Timedelta(days=2))
    print(f"準備 {time.time() - t0:.0f}秒")
    if stale:
        stale_patch(mk)
    trades = []
    c0, c1 = mk.cycle_of(pd.Timestamp("2021-01-01") - DAY), mk.cycle_of(END + DAY)
    for c in range(c0, c1 + 1):
        for slot in ("morning", "noon", "night"):
            os_, _ = mk.orders(c, slot)
            for o in os_:
                r = mk.simulate(o)
                if r["state"] == "決済" and pd.Timestamp("2021-01-01") <= r["te"] < END + DAY:
                    trades.append(dict(番号=o["no"], 銘柄=o["coin"], 向き=sjp(o["side"]), 入った時刻=jst(r["te"]), 決済の時刻=jst(r["tx"]),
                                       入った値段=r["e"], 決済の値段=r["xp"], ATR=o["A"], R=r["R"]))
    T = pd.DataFrame(trades)
    print(f"取引 {len(T)}回（{time.time() - t0:.0f}秒）")
    ref = pd.read_csv(os.path.join(HERE, "..", "research", "pf12_run_trades.csv"))
    ref = ref.rename(columns={"入った時刻（日本時間）": "入った時刻", "決済の時刻（日本時間）": "決済の時刻", "R（コスト・スワップ込み）": "R"})
    key = ["番号", "入った時刻", "向き"]
    M = T.merge(ref, on=key, how="outer", suffixes=("", "_検証"), indicator=True)
    both = M[M["_merge"] == "both"]
    print("検証と同じ取引：", len(both), "／ こちらだけ：", int((M["_merge"] == "left_only").sum()), "／ 検証だけ：", int((M["_merge"] == "right_only").sum()))
    if len(both):
        dR = (both["R"] - both["R_検証"]).abs()
        print(f"R の差：最大 {dR.max():.2e}・0.001より大きい {int((dR > 1e-3).sum())}回 ／ 決済の時刻が違う {int((both['決済の時刻'] != both['決済の時刻_検証']).sum())}回")
    for k, g in T.groupby("番号"):
        R = g["R"].to_numpy()
        rr = ref[ref["番号"] == k]["R"].to_numpy()
        print(f"{k:>2}番：{len(g)}回・PF{R[R > 0].sum() / -R[R < 0].sum():.2f}（検証 {len(rr)}回・PF{rr[rr > 0].sum() / -rr[rr < 0].sum():.2f}）")
    R = T["R"].to_numpy()
    print(f"12個：{len(T)}回・PF{R[R > 0].sum() / -R[R < 0].sum():.2f}")
    bad = M[M["_merge"] != "both"].head(12)
    if len(bad):
        print(bad[key + ["_merge", "R", "R_検証"]].to_string())
    return mk, T


def stale_patch(mk):
    """先物の公開データが遅れて出る分を入れる（朝・昼は前の日の8:55まで、夜はその日の8:55まで）。
    1日の区切りの値（8番のロング比率・7番の向き）は、その日の値だけが古く、過去の日の値はそろっている。"""
    m = mk.m
    for a in COINS + ("BTC",):
        G = mk.log_ratio(a)
        if not len(G):
            continue
        x = G.reindex(mk.t815, method="ffill").to_numpy()
        xs = G.reindex(mk.t815 - pd.Timedelta(hours=23, minutes=20), method="ffill").to_numpy()   # 朝の時点で一番新しい値（前の日のUTC23:55）
        r = np.full(m, np.nan)
        for c in range(m):
            w = x[max(0, c - 364):c]
            w = w[np.isfinite(w)]
            if not np.isfinite(xs[c]) or len(w) + 1 < 180:
                continue
            r[c] = ((w < xs[c]).sum() + 1 + (w == xs[c]).sum() / 2) / (len(w) + 1)
        if a == "BTC":
            mk.wc = -np.where(r >= 0.8, 1, np.where(r <= 0.2, -1, 0))
        else:
            mk.FT[a]["crowd"] = np.where(np.isfinite(r), np.where(r >= 0.7, -1.0, np.where(r <= 0.3, 1.0, 0.0)), np.nan)
    # 1・4番の向き：使える1時間の値は、昼（UTC3時半）は前の日のUTC0時まで、夜（UTC13時半）はその日のUTC0時まで
    for a in COINS:
        r1 = mk.crowd_h[a]
        mk.crowd_h[a] = None
        mk.__dict__.setdefault("crowd_lag", {})[a] = r1
    orig = Mkt.direction

    def direction(self, p, b):
        if p["dirn"] != "crowd":
            return orig(self, p, b)
        t = self.bar_time(b - 1)
        cut = (t - pd.Timedelta(hours=8)).normalize()                       # その日の朝の UTC0時（前の日のファイルが出たあと）まで
        cr = self.crowd_lag[p["coin"]].reindex([cut], method="ffill").to_numpy()[0]
        return (-1 if cr >= 0.7 else (1 if cr <= 0.3 else 0)), cr
    Mkt.direction = direction


# ---------------------------------------------------------------- 本体
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["morning", "noon", "night", "status", "replay"])
    ap.add_argument("cache", nargs="?")
    ap.add_argument("mode", nargs="?")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--now")
    a = ap.parse_args()
    if a.kind == "replay":
        replay(a.cache, stale=(a.mode == "stale"))
        return
    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC").tz_localize(None)
    rows = load_log(a.log)
    t0 = time.time()
    data = fetch_live(now)
    print(f"データ：{time.time() - t0:.0f}秒（ETHの5分足 {len(data['K']['ETH']):,}本・先物の公開データ {data['MET']['ETH'].index[-1]} まで）")
    if a.kind == "status":
        mk = make_mkt(data, now)
        fx, _ = LN.usdjpy()
        rows = refresh(mk, rows, fx)
        st = stats(rows)
        print(st)
        if a.log:
            save_log(a.log, rows)
        return
    T = slot_time(now, a.kind)
    if a.send and not a.now:
        while pd.Timestamp.now(tz="UTC").tz_localize(None) < T + pd.Timedelta(seconds=20):
            time.sleep(5)
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if now >= T:
        top_up(data, now)
    mk = make_mkt(data, now)
    fx, fx_src = LN.usdjpy()
    rows = refresh(mk, rows, fx)
    text, rows = run(a.kind, now, mk, rows, fx, fx_src, stale_text(mk, a.kind))
    if text == "dup":
        print("この回の注文はもう記録してある")
        return
    print(text)
    if a.send:
        print("LINE:", LN.send_line(text))
    if a.log:
        save_log(a.log, rows)
        print("記録:", a.log)


if __name__ == "__main__":
    main()
