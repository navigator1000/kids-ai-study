#!/usr/bin/env python3
"""PF（利益の合計÷損失の合計）が1.5以上になる条件を探す（結果は project/research/pf_search.md・pf_search_results.csv）。

探し方（結果を見る前に決めた決まり）
  土台の形（ETH・SOL それぞれ。約720通り）
    A 決まった時刻（日本時間 8:20・12:30・16:00・21:00・22:30）に、直前4・8・24時間の高値・安値へ上下の逆指値（先に届いた方だけ）。
      損切り ATR×0.5・1、利確 ATR×1・2・3 かなし、日本時間5時に決済（8:20 は翌日の5時）。
    B 決まった時刻に、決まりで向きを決めて成行（直前4・24時間の向きか逆、BTCの直前24時間の向き、全体の口座のロング比率の逆張り、
      BTCの資金調達率の逆張り、直前24時間の成行の偏りの向き、20日平均の側）。損切り ATR×1、利確 ATR×1・2 かなし、日本時間5時に決済。
    C 1時間足の出来事のあと5分で成行（1時間で大きく動いた・24時間の高値・安値を抜けた・RSI・出来高の急増・ボリンジャーバンドの外）。
      乗るか逆、損切り ATR×0.5・1、利確 ATR×1・2、4時間か12時間で決済。前の取引が終わるまで次は入らない。
    D 今の候補の朝・昼・夜と、候補（ETH・FOMCの日は休む）、WC03b・WD02・WA02・ZD01（ETH・SOL）。
  条件：その日の朝8時15分までにわかる値だけで作った41個（値動きの大きさ・前の日の値幅・勢い・20日平均・BTCの向き・ロング比率・
    資金調達率・建玉・DVOL・出来高・成行の偏り・スキュー・週末・米国の発表の日）と、違う種類の2つの組み合わせ。
  「見つかった」：前半（2021〜2023年）と後半（2024年〜2026年11月）の両方で PF1.5以上・それぞれ50回以上・倍のコストでも PF1.3以上。
  偶然の分：条件の値の日付を200日以上ずらした「ニセの条件」で同じ探し方を20回やり、何件見つかってしまうかを数える。
  過剰適合の確率（PBO）：期間を10個に分け、半分（5個）で一番PFが高かった条件が、残り半分で真ん中より下になる割合（252通り）。
  前の期間で選んで後の期間で見る（wf）：分け方A（2021年1月〜2024年7月で選ぶ → 2024年7月〜2026年11月で見る）と
    分け方B（2021年1月〜2025年9月で選ぶ → 2025年9月〜2026年11月で見る）。選び方は RULES の8通りで、ニセの条件でも同じことをする。
PF は手数料・スワップを引いたあとの1回ごとの R（1R＝ATR1本分。xs1_lab と同じ物差し）で計算する。
使い方: python3 -I project/tools/pf1_lab.py <キャッシュ>          探して、偶然の分とPBOを出す（pf_search_results.csv・pf_search_calibration.csv）
        python3 -I project/tools/pf1_lab.py <キャッシュ> report   落ち込みの小さい順・まとめて動かした時（pf_search_short_*.csv・pf_search_together.csv）
        python3 -I project/tools/pf1_lab.py <キャッシュ> wf       前の期間だけで選び、後の期間で見る（pf_search_walkforward*.csv）
        python3 -I project/tools/pf1_lab.py <キャッシュ> noise    PFの偶然のブレ（pf_search_noise.csv）
        python3 -I project/tools/pf1_lab.py <キャッシュ> spread   スプレッドを広げた時のPF（pf_search_spread.csv）
"""
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import binance_futures_data as BF  # noqa: E402
import y3_lab as Y3  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, D0, DAY  # noqa: E402
from y2_lab import cand_filter  # noqa: E402
from z1_lab import oco, us_events, zd01_feats, rk365  # noqa: E402
from z2_lab import vol5, local_bars, rank_now, morning, morning_rank, log_ratio, wd02_vote, NY  # noqa: E402

SH = XL.SH
RES = os.path.join(HERE, "..", "research")
OUT_CSV = os.path.join(RES, "pf_search_results.csv")
TIMES = {"8:20": 280, "12:30": 42, "16:00": 84, "21:00": 144, "22:30": 162}   # 日本時間 → UTCの日の中の5分足の番号
EXIT_BOD = 240                                                                 # 日本時間5時（UTC20時）
NMIN, PFMIN, PF2MIN = 50, 1.5, 1.3
NBLK = 10
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}秒] {msg}", flush=True)


# ---------------------------------------------------------------- 取引の計算（numba）
@njit(cache=True)
def _sim(O, H, L, C, atrd, b0, kind, up, dn, sd, slk, slopp, tpk, watch, last, excl):
    """kind 0：足 b0 の始値で sd の向きに成行。kind 1：b0 から watch 本のあいだ up・dn に逆指値（先に届いた方だけ、同じ足で両方なら見送り）。
    損切り：slopp なら反対側の線、ほかは ATR×slk。利確 ATR×tpk（0なら置かない）。last 本目の手前で決済。
    損切りを先に見る（入った足でも）、利確は次の足から（z1_lab.exit_scan と同じ）。excl なら前の取引が終わるまで次は入らない。"""
    n = len(b0)
    N = len(O)
    rj = np.full(n, -1, np.int64)
    rs = np.zeros(n, np.int64)
    re = np.full(n, np.nan)
    rx = np.full(n, np.nan)
    rxb = np.full(n, -1, np.int64)
    busy = -1
    for i in range(n):
        b = b0[i]
        if b < 1 or last[i] >= N - 1 or last[i] <= b + 1:
            continue
        if excl and b <= busy:
            continue
        d = b // 288
        if d >= len(atrd):
            continue
        A = atrd[d]
        if not (A > 0):
            continue
        j, side, e = -1, 0, np.nan
        U, D = up[i], dn[i]
        if kind[i] == 0:
            side = sd[i]
            if side == 0:
                continue
            j, e = b, O[b]
        else:
            wend = min(b + watch[i], last[i] - 1)
            for t in range(b, wend):
                hu = (U == U) and H[t] >= U
                hd = (D == D) and L[t] <= D
                if hu and hd:
                    break
                if hu:
                    j, side, e = t, 1, max(O[t], U)
                    break
                if hd:
                    j, side, e = t, -1, min(O[t], D)
                    break
            if j < 0:
                continue
        s_ = e - side * slk * A
        if slopp and kind[i] == 1:
            o_ = D if side > 0 else U
            if o_ == o_:
                s_ = o_
        t_ = e + side * tpk * A if tpk > 0 else np.nan
        xp, xb = C[last[i] - 1], last[i] - 1
        for t in range(j, last[i]):
            if side > 0:
                if L[t] <= s_:
                    xp = s_ if t == j else min(O[t], s_)
                    xb = t
                    break
                if t > j and t_ == t_ and H[t] >= t_:
                    xp = max(O[t], t_)
                    xb = t
                    break
            else:
                if H[t] >= s_:
                    xp = s_ if t == j else max(O[t], s_)
                    xb = t
                    break
                if t > j and t_ == t_ and L[t] <= t_:
                    xp = min(O[t], t_)
                    xb = t
                    break
        rj[i], rs[i], re[i], rx[i], rxb[i] = j, side, e, xp, xb
        busy = xb
    return rj, rs, re, rx, rxb


def ttable(a, X, s, e, xp, eb, xb):
    """z1_lab.table と同じ形（手数料・スワップつき）。期間（2021年〜2026年11月25日）の外の取引は除く。"""
    x = X[a]
    Ad = x["atr"][np.minimum(eb // 288, len(x["atr"]) - 1)]
    T = pd.DataFrame(dict(coin=a, side=s.astype(int), e=e, xp=xp, te=D0 + pd.to_timedelta(eb * 5, unit="m"),
                          tx=D0 + pd.to_timedelta((xb + 1) * 5, unit="m"), A=Ad, w=1.0, gross=s * (xp - e) / Ad, costR=XL.COST[a] * e / Ad))
    T = T[np.isfinite(T.gross) & (T.te >= XL.START) & (T.te < XL.END + DAY)].reset_index(drop=True)
    return X2.add_swap(T)


def sim(X, a, b0, kind, up=None, dn=None, sd=None, slk=1.0, slopp=False, tpk=0.0, watch=48, last=None, excl=False):
    F = X[a]["F"]
    b0 = np.asarray(b0, np.int64)
    n = len(b0)
    full = lambda v, dt=float: np.full(n, v, dt) if np.ndim(v) == 0 else np.asarray(v, dt)  # noqa: E731
    rj, rs, re, rx, rxb = _sim(F["O"], F["H"], F["L"], F["C"], X[a]["atr"], b0, full(kind, np.int64),
                               full(np.nan if up is None else up), full(np.nan if dn is None else dn), full(0 if sd is None else sd, np.int64),
                               float(slk), bool(slopp), float(tpk), full(watch, np.int64), full(last, np.int64), bool(excl))
    ok = rj >= 0
    return ttable(a, X, rs[ok], re[ok], rx[ok], rj[ok], rxb[ok])


# ---------------------------------------------------------------- 土台の形
def at_time(X, a, bod):
    nd = X[a]["nd"]
    d = np.arange(nd)
    b = d * 288 + bod
    last = np.where(bod >= EXIT_BOD, (d + 1) * 288 + EXIT_BOD, d * 288 + EXIT_BOD)
    return b, last


def fam_a(X, a):
    F = X[a]["F"]
    N = len(F["O"])
    roll = {lb: (pd.Series(F["H"]).rolling(lb).max().shift(1).to_numpy(), pd.Series(F["L"]).rolling(lb).min().shift(1).to_numpy())
            for lb in (48, 96, 288)}
    out = {}
    for tn, bod in TIMES.items():
        b, last = at_time(X, a, bod)
        bi = np.minimum(b, N - 1)
        watch = np.minimum(48, (last - b) // 2)
        for lb in (48, 96, 288):
            hi, lo = roll[lb][0][bi], roll[lb][1][bi]
            for slk in (0.5, 1.0):
                for tpk in (0.0, 1.0, 2.0, 3.0):
                    nm = f"A {tn}に直前{lb // 12}時間の高値・安値へ逆指値・損切りATR×{slk:g}・" + (f"利確ATR×{tpk:g}" if tpk else "利確なし")
                    out[nm] = sim(X, a, b, 1, up=hi, dn=lo, slk=slk, tpk=tpk, watch=watch, last=last)
    return out


def dir_inputs(cache, X, VO):
    """B の向きの材料（5分足の並び。足 b の始値の時にわかる値）。"""
    g5 = pd.date_range(D0, XL.END + pd.Timedelta(days=2), freq="5min", inclusive="left")
    out = {}
    fd = pd.read_csv(os.path.join(cache, "BTC_funding.csv"), parse_dates=["time"]).set_index("time")["rate"].sort_index()
    fd = fd[~fd.index.duplicated(keep="last")]
    fr = fd.rolling(1095, min_periods=540).rank(pct=True)
    out["fund"] = fr.reindex(g5, method="ffill").to_numpy()
    for a in XL.COINS:
        G = log_ratio(cache, a, "count_long_short_ratio")
        h1 = G.resample("1h").last()
        r1 = h1.rolling(8760, min_periods=4320).rank(pct=True)
        r1.index = r1.index + pd.Timedelta(hours=1)      # その1時間が終わった時にわかる
        out[f"crowd_{a}"] = r1.reindex(g5, method="ffill").to_numpy()
        fl = np.cumsum(2 * VO[a]["B"] - VO[a]["V"])
        out[f"tk_{a}"] = fl
    return out


def fam_b(X, a, DI):
    F = X[a]["F"]
    C, CB = F["C"], X["BTC"]["F"]["C"]
    N = len(C)
    cs = np.cumsum(np.nan_to_num(C))
    out = {}
    for tn, bod in TIMES.items():
        b, last = at_time(X, a, bod)
        bi = np.clip(b, 290 * 20, N - 1)
        valid = (b >= 5760 + 1) & (b < N)
        mom = lambda arr, k: np.where(valid, np.sign(arr[bi - 1] - arr[bi - 1 - k]), 0)  # noqa: E731
        cr = DI[f"crowd_{a}"][bi - 1]
        fu = DI["fund"][bi - 1]
        tk = DI[f"tk_{a}"]
        ma20 = (cs[bi - 1] - cs[bi - 1 - 5760]) / 5760
        rules = {"直前4時間の向き": mom(C, 48), "直前24時間の向き": mom(C, 288), "直前4時間の逆": -mom(C, 48), "直前24時間の逆": -mom(C, 288),
                 "BTCの直前24時間の向き": mom(CB, 288),
                 "全体の口座のロング比率の逆張り（1年の上から3割で売り・下から3割で買い）": np.where(cr >= 0.7, -1, np.where(cr <= 0.3, 1, 0)),
                 "BTCの資金調達率の逆張り（1年の上から3割で売り・下から3割で買い）": np.where(fu >= 0.7, -1, np.where(fu <= 0.3, 1, 0)),
                 "直前24時間の成行の偏りの向き": np.where(valid, np.sign(tk[bi - 1] - tk[bi - 1 - 288]), 0),
                 "20日平均の側（上なら買い・下なら売り）": np.where(valid, np.sign(C[bi - 1] - ma20), 0)}
        for rn, sd in rules.items():
            sd = np.nan_to_num(sd).astype(np.int64)
            for tpk in (0.0, 1.0, 2.0):
                nm = f"B {tn}に成行：{rn}・損切りATR×1・" + (f"利確ATR×{tpk:g}" if tpk else "利確なし")
                out[nm] = sim(X, a, b, 0, sd=sd, slk=1.0, tpk=tpk, last=last)
    return out


def fam_c(X, a, VO):
    F = X[a]["F"]
    nh = len(F["O"]) // 12
    O_, H_, L_, C_ = (F[k][:nh * 12].reshape(nh, 12) for k in "OHLC")
    Oh, Hh, Lh, Ch = O_[:, 0], H_.max(1), L_.min(1), C_[:, -1]
    Vh = VO[a]["V"][:nh * 12].reshape(nh, 12).sum(1)
    Ah = X[a]["atr"][np.minimum(np.arange(nh) * 12 // 288, len(X[a]["atr"]) - 1)]
    ret = Ch - Oh
    hi24 = pd.Series(Hh).rolling(24).max().shift(1).to_numpy()
    lo24 = pd.Series(Lh).rolling(24).min().shift(1).to_numpy()
    dC = pd.Series(Ch).diff()
    up, dn = dC.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean(), (-dC).clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = (100 - 100 / (1 + up / dn)).to_numpy()
    vmed = pd.Series(Vh).rolling(720, min_periods=360).median().shift(1).to_numpy()
    m20, s20 = pd.Series(Ch).rolling(20).mean().to_numpy(), pd.Series(Ch).rolling(20).std().to_numpy()
    with np.errstate(invalid="ignore"):
        trig = {"1時間でATR×0.5以上動いた": np.where(np.abs(ret) >= 0.5 * Ah, np.sign(ret), 0),
                "1時間でATR×1以上動いた": np.where(np.abs(ret) >= 1.0 * Ah, np.sign(ret), 0),
                "1時間足の終値で24時間の高値・安値を抜けた": np.where(Ch > hi24, 1, np.where(Ch < lo24, -1, 0)),
                "RSI（14本・1時間足）が80以上か20以下": np.where(rsi >= 80, 1, np.where(rsi <= 20, -1, 0)),
                "1時間の出来高が30日の中央値の3倍以上（その1時間の向き）": np.where(Vh >= 3 * vmed, np.sign(ret), 0),
                "1時間足の終値がボリンジャーバンド（20本・2.5σ）の外": np.where(Ch > m20 + 2.5 * s20, 1, np.where(Ch < m20 - 2.5 * s20, -1, 0))}
    t_lo = int((XL.START - D0) / pd.Timedelta(hours=1)) - 24
    out = {}
    for tn, dr in trig.items():
        dr = np.nan_to_num(dr).astype(np.int64)
        h = np.flatnonzero(dr != 0)
        h = h[h >= t_lo]
        b0 = (h + 1) * 12 + 1
        for mode, sg in (("乗る", 1), ("逆", -1)):
            for slk in (0.5, 1.0):
                for tpk in (1.0, 2.0):
                    for hold in (48, 144):
                        nm = f"C {tn}→{mode}・損切りATR×{slk:g}・利確ATR×{tpk:g}・{hold // 12}時間"
                        out[nm] = sim(X, a, b0, 0, sd=dr[h] * sg, slk=slk, tpk=tpk, last=b0 + hold, excl=True)
    return out


def fam_d(cache, X, days, VO):
    am = {a: X2.hl820(a, X, 1.0, 2.0, 288) for a in XL.COINS}
    pm = {a: X2.range_brk(a, X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC") for a in XL.COINS}
    ni = {a: X5.night(a, X, days) for a in XL.COINS}
    d, r, dd = Y3.event_bars(Y3.FOMC, 14, 0, days)
    fomc = np.array(sorted(set(Y3.cycle_of(D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")))))
    EV = us_events(cache)
    cn_d = pd.DatetimeIndex(sorted(set(pd.to_datetime(EV["雇用統計"])) | set(pd.to_datetime(EV["CPI"]))))
    b_cn = local_bars(cn_d, 8, 30, NY)
    Gb = log_ratio(cache, "BTC", "count_long_short_ratio")
    out = {}
    for a in XL.COINS:
        z = zd01_feats(X, a)
        rz = rk365(z.sk)
        out[(a, "D 今の候補の朝（前の日の高値・安値の逆指値・損切りATR×1・利確ATR×2）")] = am[a]
        out[(a, "D 今の候補の昼（9時〜12時25分の範囲をBTCの向きに抜けたら）")] = pm[a]
        out[(a, "D 今の候補の夜（米国株の始まり30分の範囲の上下に逆指値）")] = ni[a]
        out[(a, "D WC03b（BTCの全体の口座のロング比率の逆張り・朝）")] = morning_rank(X, a, Gb, -1, 0.2)
        out[(a, "D WD02（朝の勢いの3つがすべて同じ向き）")] = wd02_vote(X, VO, a, need=3)
        out[(a, "D WA02（雇用統計とCPIの前に上下の逆指値）")] = oco(X, a, b_cn, 0.25, "opp", 0.0, 48, watch=12)
        out[(a, "D ZD01（前の日のスキューの向きに朝入る）")] = morning(X, a, np.where(rz >= 0.8, 1, np.where(rz <= 0.2, -1, 0)))
    out[("ETH", "D 今の候補（ETHの朝＋昼＋夜・FOMCの日は休む）")] = cand_filter({"朝": am["ETH"], "昼": pm["ETH"], "夜": ni["ETH"]},
                                                                            lambda T, c: ~np.isin(c, fomc))
    for k in out:
        T = out[k]
        out[k] = T[(T.te >= XL.START) & (T.te < XL.END + DAY)].reset_index(drop=True)
    return out


def bases(cache, X, days, VO):
    DI = dir_inputs(cache, X, VO)
    B = {}
    for a in XL.COINS:
        for fam in (lambda: fam_a(X, a), lambda: fam_b(X, a, DI), lambda: fam_c(X, a, VO)):
            for nm, T in fam().items():
                B[(a, nm)] = T
        log(f"{a}：土台の形 {sum(1 for k in B if k[0] == a)} 通り")
    B.update(fam_d(cache, X, days, VO))
    return B


# ---------------------------------------------------------------- 条件（朝8時15分までにわかる値）
FEATS = [  # (名前, 種類, 状態ごとのラベル)
    ("atr", "tri", ("値動きの大きさ（ATRの1年の順位）が下3分の1", "ATRが真ん中3分の1", "ATRが上3分の1")),
    ("rng", "tri", ("前の日の値幅がATRに比べて狭い（下3分の1）", "前の日の値幅が真ん中", "前の日の値幅が広い（上3分の1）")),
    ("oi", "tri", ("建玉の24時間の増え方が下3分の1", "建玉の増え方が真ん中", "建玉の増え方が上3分の1")),
    ("dvol", "tri", ("DVOL（BTC）が1年の下3分の1", "DVOLが真ん中", "DVOLが上3分の1")),
    ("dvolc", "tri", ("DVOLの24時間の変化が下3分の1（下げ）", "DVOLの変化が真ん中", "DVOLの変化が上3分の1（上げ）")),
    ("vlm", "tri", ("前の日の出来高が1年の下3分の1", "前の日の出来高が真ん中", "前の日の出来高が上3分の1")),
    ("mom1", "dir2", ("前の日の値動きと同じ向き", "前の日の値動きと逆の向き")),
    ("mom5", "dir2", ("5日の値動きと同じ向き", "5日の値動きと逆の向き")),
    ("ma20", "dir2", ("20日平均の側（上なら買い・下なら売り）", "20日平均と逆の側")),
    ("btc1", "dir2", ("BTCの前の日の向きと同じ", "BTCの前の日の向きと逆")),
    ("taker", "dir2", ("前の日の成行の偏りと同じ向き", "前の日の成行の偏りと逆の向き")),
    ("crowd", "dir3", ("全体の口座のロング比率の逆張りの向き（1年の上から3割で売り・下から3割で買い）", "ロングの口座が多い側と同じ向き", "ロング比率が真ん中の日")),
    ("fund", "dir3", ("BTCの資金調達率の逆張りの向き（1年の上から3割で売り・下から3割で買い）", "資金調達率の向きと同じ", "資金調達率が真ん中の日")),
    ("skew", "dir3", ("前の日のスキューの向き（上から2割→買い・下から2割→売り）", "前の日のスキューと逆の向き", "スキューが真ん中の日")),
    ("wkend", "bin", ("週末（土・日の8時20分から）", "平日")),
    ("event", "bin", ("米国の大きな発表かFOMCの日", "発表のない日")),
]
CONDS = [("all", -9, "条件なし")] + [(f, i, lab) for f, kind, labs in FEATS for i, lab in enumerate(labs)]
CF = np.array([c[0] for c in CONDS])


def feature_table(cache, X, a, VO, ev_cycles):
    """8時20分区切りの日 d ごとの値（d の朝8時15分までにわかるもの）。tri・bin は状態の番号（わからない日は -1）、dir は向き（nan はわからない）。"""
    x, m = X[a], X[a]["sm"]
    s = x["s"]
    t815 = XL.D0 + pd.Timedelta(minutes=5 * SH) + pd.to_timedelta(np.arange(m), unit="D") - pd.Timedelta(minutes=5)
    prev = lambda v: np.r_[np.nan, np.asarray(v, float)[:-1]]  # noqa: E731
    dO, dC = s["dO"][:m], s["dC"][:m]
    def tri(r):
        r = np.asarray(r, float)
        o = np.full(len(r), -1)
        ok = np.isfinite(r)
        o[ok] = np.minimum((r[ok] * 3).astype(int), 2)
        return o
    out = {}
    out["atr"] = tri(rank_now(s["atr"][:m]))
    with np.errstate(all="ignore"):
        out["rng"] = tri(rank_now(s["rng"][:m] / s["atr"][:m]))
        out["mom1"] = np.sign(prev(dC - dO))
        out["mom5"] = np.sign(prev(dC) - np.r_[np.full(5, np.nan), dO[:-5]])
        ma = pd.Series(dC).rolling(20).mean().shift(1).to_numpy()
        out["ma20"] = np.sign(prev(dC) - ma)
        Bs = X["BTC"]["s"]
        out["btc1"] = np.sign(prev(Bs["dC"][:m] - Bs["dO"][:m]))
        sl_ = slice(SH, SH + m * 288)
        Vc, Bc = VO[a]["V"][sl_].reshape(m, 288).sum(1), VO[a]["B"][sl_].reshape(m, 288).sum(1)
        out["vlm"] = tri(rank_now(prev(Vc)))
        out["taker"] = np.sign(prev((2 * Bc - Vc) / np.where(Vc > 0, Vc, np.nan)))
        cr = rank_now(log_ratio(cache, a, "count_long_short_ratio").reindex(t815, method="ffill").to_numpy())
        out["crowd"] = np.where(np.isfinite(cr), np.where(cr >= 0.7, -1.0, np.where(cr <= 0.3, 1.0, 0.0)), np.nan)
        fd = pd.read_csv(os.path.join(cache, "BTC_funding.csv"), parse_dates=["time"]).set_index("time")["rate"].sort_index()
        fd = fd[~fd.index.duplicated(keep="last")]
        fr = rank_now(fd.reindex(t815, method="ffill").to_numpy())
        out["fund"] = np.where(np.isfinite(fr), np.where(fr >= 0.7, -1.0, np.where(fr <= 0.3, 1.0, 0.0)), np.nan)
        met = BF.metrics(cache, a)
        oi = met["sum_open_interest"].astype(float)
        oi = oi[(oi > 0) & ~oi.index.duplicated(keep="last")].sort_index()
        o1, o0 = oi.reindex(t815, method="ffill").to_numpy(), oi.reindex(t815 - DAY, method="ffill").to_numpy()
        out["oi"] = tri(rank_now(np.where(t815 >= oi.index[0] + DAY, o1 / o0 - 1, np.nan)))
        dv = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
        dv = dv[~dv.index.duplicated(keep="last")].sort_index()
        dvv = dv.reindex(t815 - pd.Timedelta(minutes=75), method="ffill")
        dvv[t815 - pd.Timedelta(minutes=75) < dv.index[0]] = np.nan
        dvv = dvv.to_numpy()
        out["dvol"] = tri(rank_now(dvv))
        out["dvolc"] = tri(rank_now(dvv - prev(dvv)))
        rz = rk365(zd01_feats(X, a).sk)
        out["skew"] = np.where(np.isfinite(rz), np.where(rz >= 0.8, 1.0, np.where(rz <= 0.2, -1.0, 0.0)), np.nan)
    wd = (pd.DatetimeIndex(t815) + pd.Timedelta(hours=9, minutes=5)).dayofweek   # 日本時間の曜日
    out["wkend"] = np.where(wd >= 5, 0, 1)
    out["event"] = np.where(np.isin(np.arange(m), ev_cycles), 0, 1)
    return out


def event_cycles(cache, days):
    EV = us_events(cache)
    ds = pd.DatetimeIndex(sorted(set().union(*[set(pd.to_datetime(v)) for v in EV.values()])))
    b = local_bars(ds, 8, 30, NY)
    d, r, dd = Y3.event_bars(Y3.FOMC, 14, 0, days)
    fomc = Y3.cycle_of(D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m"))
    return np.unique(np.r_[(b - SH) // 288, fomc])


def cond_matrix(T, FT, shift=0):
    """取引ごとに、条件 CONDS を満たすか（行＝条件・列＝取引）。shift≠0 なら条件の値を shift 日ずらす（ニセの条件）。"""
    n = len(T)
    M = np.zeros((len(CONDS), n), bool)
    M[0] = True
    if not n:
        return M
    a = T.coin.iloc[0]
    ft = FT[a]
    d = np.clip(X4.cday(T), 0, None)
    side = T.side.to_numpy()
    for f, kind, labs in FEATS:
        v = ft[f]
        if shift:
            v = np.roll(v, shift)
        vd = v[np.minimum(d, len(v) - 1)]
        rows = np.flatnonzero(CF == f)
        if kind in ("tri", "bin"):
            for i, r in enumerate(rows):
                M[r] = vd == i
        else:
            rel = vd * side
            M[rows[0]] = rel > 0
            M[rows[1]] = rel < 0
            if kind == "dir3":
                M[rows[2]] = rel == 0
    return M


def pair_index():
    I, J = [0], [0]
    for i in range(1, len(CONDS)):
        I.append(i)
        J.append(i)
    for i, j in itertools.combinations(range(1, len(CONDS)), 2):
        if CF[i] != CF[j]:
            I.append(i)
            J.append(j)
    return np.array(I), np.array(J)


PI, PJ = pair_index()


def pair_sums(M, v):
    Mf = M.astype(np.float32)
    S = (Mf * v.astype(np.float32)[None, :]) @ Mf.T
    return S[PI, PJ]


def stats_of(T, M, blocks=False):
    R = (T.w * (T.gross - T.costR)).to_numpy()
    R2 = (T.w * (T.gross - 2 * T.costR)).to_numpy()
    te = T.te.to_numpy()
    fr = (te < np.datetime64(XL.SPLIT)).astype(float)
    bk = 1.0 - fr
    P, Q, P2, Q2 = np.maximum(R, 0), np.maximum(-R, 0), np.maximum(R2, 0), np.maximum(-R2, 0)
    out = dict(Wf=pair_sums(M, P * fr), Lf=pair_sums(M, Q * fr), Nf=pair_sums(M, fr), Wb=pair_sums(M, P * bk), Lb=pair_sums(M, Q * bk),
               Nb=pair_sums(M, bk), W2=pair_sums(M, P2), L2=pair_sums(M, Q2))
    if blocks:   # 期間を10個に分けたブロックごとの合計（そのブロックの取引だけで、5つの値をまとめて1回の掛け算にする）
        k = block_of(te)
        V = np.stack([P, Q, np.ones(len(R)), P2, Q2]).astype(np.float32)
        for nm in BSTATS:
            out[nm] = np.zeros((len(PI), NBLK), np.float32)
        nc = len(CONDS)
        for i in range(NBLK):
            sel = k == i
            if sel.any():
                Mi = M[:, sel].astype(np.float32)
                Sb = ((Mi[None, :, :] * V[:, None, sel]).reshape(len(BSTATS) * nc, -1) @ Mi.T).reshape(len(BSTATS), nc, nc)
                for j, nm in enumerate(BSTATS):
                    out[nm][:, i] = Sb[j][PI, PJ]
    return out


EDGES = pd.date_range(XL.START, XL.END + DAY, periods=NBLK + 1).to_numpy()   # ブロックの境目（約7か月ごと）
BSTATS = ("BW", "BL", "BN", "B2W", "B2L")


def block_of(te):
    return np.clip(np.searchsorted(EDGES, np.asarray(te, "datetime64[ns]"), side="right") - 1, 0, NBLK - 1)


def pf(W, L):
    with np.errstate(all="ignore"):
        return np.where(L > 0, W / L, np.where(W > 0, np.inf, np.nan))


# ---------------------------------------------------------------- 結果のまとめ
def maxdd(T):
    R = (T.w * (T.gross - T.costR)).to_numpy()[np.argsort(T.tx.to_numpy(), kind="stable")]
    c = np.cumsum(R)
    return float(np.max(np.maximum.accumulate(np.r_[0.0, c])[1:] - c)) if len(c) else 0.0


def describe(T):
    R = (T.w * (T.gross - T.costR)).to_numpy()
    te = T.te
    fr = te < XL.SPLIT
    st = XL.strength(T)
    yrs = XL.YRS
    by_y = pd.Series(R).groupby(te.dt.year.to_numpy()).sum()
    return dict(回数=len(T), 一日の回数=round(len(T) / ((XL.END - XL.START).days + 1), 3), PF=round(float(pf(R[R > 0].sum(), -R[R < 0].sum())), 2),
                前半PF=round(float(pf(R[fr][R[fr] > 0].sum(), -R[fr][R[fr] < 0].sum())), 2),
                後半PF=round(float(pf(R[~fr][R[~fr] > 0].sum(), -R[~fr][R[~fr] < 0].sum())), 2),
                勝率=round(float((R > 0).mean() * 100), 1), 一回の平均R=round(float(R.mean()), 3), 年のR=round(float(R.sum() / yrs), 1),
                最大の落ち込みR=round(maxdd(T), 1), 年平均=round(st["a"], 1), 安定度=round(st["s"], 2),
                マイナスの年=int((by_y < 0).sum()), 年ごとのR="・".join(f"{y}:{v:+.1f}" for y, v in by_y.items()))


STATS = ("Wf", "Lf", "Nf", "Wb", "Lb", "Nb", "W2", "L2")
CRIT = {"基準1（最初の決まり）": "前半・後半それぞれ50回以上でPF1.5以上・倍のコストでPF1.3以上",
        "基準2（回数を増やす）": "基準1で、前半・後半それぞれ150回以上",
        "基準3（もう一方の銘柄でも）": "基準1で、同じ形・同じ条件のもう一方の銘柄（ETH⇔SOL）でも前半・後半それぞれ30回以上でPF1.3以上",
        "基準4（条件1つだけ）": "基準1で、条件を1つだけ使うもの（組み合わせなし）",
        "基準5（参考：PF1.3・回数多め）": "前半・後半それぞれ200回以上でPF1.3以上・倍のコストでPF1.15以上"}


def run_stats(B, keys, FT, shift=0, blocks=False):
    """土台×条件の組ごとの合計。blocks なら、ブロックごとの合計（土台×組×ブロック）も返す。"""
    out = {s: np.zeros((len(keys), len(PI)), np.float32) for s in STATS}
    BS = {s: np.zeros((len(keys), len(PI), NBLK), np.float32) for s in BSTATS} if blocks else None
    for bi, k in enumerate(keys):
        st = stats_of(B[k], cond_matrix(B[k], FT, shift), blocks=blocks)
        for s in STATS:
            out[s][bi] = st[s]
        if blocks:
            for s in BSTATS:
                BS[s][bi] = st[s]
    return out, BS


def criteria(S, other):
    PFf, PFb, PF2 = pf(S["Wf"], S["Lf"]), pf(S["Wb"], S["Lb"]), pf(S["W2"], S["L2"])
    k1 = (S["Nf"] >= NMIN) & (S["Nb"] >= NMIN) & (PFf >= PFMIN) & (PFb >= PFMIN) & (PF2 >= PF2MIN)
    o = np.where(other >= 0, other, 0)
    rep = (other >= 0)[:, None] & (S["Nf"][o] >= 30) & (S["Nb"][o] >= 30) & (PFf[o] >= 1.3) & (PFb[o] >= 1.3)
    k5 = (S["Nf"] >= 200) & (S["Nb"] >= 200) & (PFf >= 1.3) & (PFb >= 1.3) & (PF2 >= 1.15)
    return dict(zip(CRIT, (k1, k1 & (S["Nf"] >= 150) & (S["Nb"] >= 150), k1 & rep, k1 & (PI == PJ)[None, :], k5)))


def main(cache):
    X, days, fx = XL.load(cache)
    log("データを読んだ")
    VO = {a: vol5(cache, a) for a in ("BTC",) + XL.COINS}
    B = bases(cache, X, days, VO)
    keys = list(B)
    pos = {k: i for i, k in enumerate(keys)}
    other = np.array([pos.get(("SOL" if k[0] == "ETH" else "ETH", k[1]), -1) for k in keys])
    log(f"土台の形 {len(keys)} 通り（取引 {sum(len(B[k]) for k in keys):,} 回）")
    evc = event_cycles(cache, days)
    FT = {a: feature_table(cache, X, a, VO, evc) for a in XL.COINS}
    for a in XL.COINS:
        cov = {f: float(np.mean((FT[a][f] >= 0) if FT[a][f].dtype.kind == "i" else np.isfinite(FT[a][f]))) for f, _, _ in FEATS}
        log(f"{a}：条件の値がある日の割合 " + "・".join(f"{f}{v:.0%}" for f, v in cov.items()))
    nb, npair = len(keys), len(PI)
    S, BS = run_stats(B, keys, FT, 0, blocks=True)
    real = criteria(S, other)
    log(f"条件の組 {nb * npair:,} 通り（土台 {nb} × 条件 {npair}）")
    # ---- ニセの条件（条件の値の日付を200日以上ずらす。土台の取引はそのまま）
    rng = np.random.default_rng(20261209)
    m = min(len(v) for a in XL.COINS for v in FT[a].values())
    shifts = rng.integers(200, m - 200, 20)
    null = {c: [] for c in CRIT}
    null_bases = []
    for s_ in shifts:
        cr = criteria(run_stats(B, keys, FT, int(s_))[0], other)
        for c in CRIT:
            null[c].append(int(cr[c].sum()))
        null_bases.append(int(cr["基準1（最初の決まり）"].any(1).sum()))
    calib = []
    for c, desc in CRIT.items():
        r_, nl = int(real[c].sum()), np.array(null[c])
        calib.append(dict(基準=c, 中身=desc, 本番=r_, ニセの中央値=float(np.median(nl)), ニセの最小=int(nl.min()), ニセの最大=int(nl.max()),
                          ニセが本番以上だった回数=int((nl >= r_).sum()), 偶然の割合の目安=round(min(1.0, np.median(nl) / r_) * 100) if r_ else np.nan))
        log(f"{c}：本番 {r_}・ニセ 中央値{np.median(nl):.0f}（{nl.min()}〜{nl.max()}）・ニセが本番以上 {(nl >= r_).sum()}/20")
    log(f"見つかった土台の数（基準1）：本番 {int(real['基準1（最初の決まり）'].any(1).sum())}・ニセ 中央値{np.median(null_bases):.0f}")
    # ---- PBO（期間を10に分けて、半分で選んだ一番が残り半分で何位か）
    BW, BL, BN = (BS[s].reshape(-1, NBLK) for s in ("BW", "BL", "BN"))
    ranks, oos_best, is_best = [], [], []
    for cmb in itertools.combinations(range(NBLK), NBLK // 2):
        isb = np.zeros(NBLK, bool)
        isb[list(cmb)] = True
        Wi, Li, Ni = BW[:, isb].sum(1), BL[:, isb].sum(1), BN[:, isb].sum(1)
        Wo, Lo, No = BW[:, ~isb].sum(1), BL[:, ~isb].sum(1), BN[:, ~isb].sum(1)
        pi_, po = pf(Wi, Li), pf(Wo, Lo)
        elig = (Ni >= 2 * NMIN) & (No >= 2 * NMIN) & np.isfinite(pi_) & np.isfinite(po)
        b = np.flatnonzero(elig)[np.argmax(pi_[elig])]
        ranks.append(float(np.mean(po[elig] < po[b])))
        oos_best.append(float(po[b]))
        is_best.append(float(pi_[b]))
    pbo = float(np.mean(np.array(ranks) < 0.5))
    log(f"PBO {pbo:.0%}（252通り）。半分で一番の PF の中央値 {np.median(is_best):.2f} → 残り半分 {np.median(oos_best):.2f}")
    # ---- 見つかったもの（基準1）の中身
    rows = []
    for bi, ci in np.argwhere(real["基準1（最初の決まり）"]):
        k = keys[bi]
        T = B[k]
        M = cond_matrix(T, FT)
        i, j = PI[ci], PJ[ci]
        sub = T[M[i] & M[j]]
        cond = cond_label(ci)
        rep = np.nan
        if other[bi] >= 0:
            T2 = B[keys[other[bi]]]
            M2 = cond_matrix(T2, FT)
            s2 = T2[M2[i] & M2[j]]
            R2 = (s2.w * (s2.gross - s2.costR)).to_numpy()
            rep = round(float(pf(R2[R2 > 0].sum(), -R2[R2 < 0].sum())), 2) if len(R2) >= NMIN else np.nan
        RB = (T.w * (T.gross - T.costR)).to_numpy()
        rows.append(dict(銘柄=k[0], 土台=k[1], 条件=cond, **describe(sub), 土台のPF=round(float(pf(RB[RB > 0].sum(), -RB[RB < 0].sum())), 2),
                         もう一方の銘柄のPF=rep, **{c[:3]: bool(real[c][bi, ci]) for c in list(CRIT)[1:4]}))
    R = pd.DataFrame(rows)
    if len(R):
        R = R.sort_values(["最大の落ち込みR", "PF"], ascending=[True, False]).reset_index(drop=True)
    R.to_csv(OUT_CSV, index=False)
    pd.DataFrame(calib).to_csv(os.path.join(RES, "pf_search_calibration.csv"), index=False)
    log(f"見つかった {len(R)} 通りを {os.path.relpath(OUT_CSV)} に保存")
    summary = dict(n_bases=nb, n_pairs=npair, n_combo=nb * npair, pbo=pbo, is_med=float(np.median(is_best)), oos_med=float(np.median(oos_best)),
                   oos_ge15=float(np.mean(np.array(oos_best) >= 1.5)))
    print(summary)
    return X, fx, B, FT, R, summary


def cond_label(ci):
    i, j = PI[ci], PJ[ci]
    return "条件なし" if i == 0 else CONDS[i][2] if i == j else f"{CONDS[i][2]}＋{CONDS[j][2]}"


def subset(B, FT, coin, base, cond):
    lab = {c[2]: i for i, c in enumerate(CONDS)}
    T = B[(coin, base)]
    if cond == "条件なし":
        return T
    p = cond.split("＋")
    M = cond_matrix(T, FT)
    return T[M[lab[p[0]]] & M[lab[p[-1]]]]


def rr(T):
    return (T.w * (T.gross - T.costR)).to_numpy()


def pf_of(T):
    R = rr(T)
    return float(pf(R[R > 0].sum(), -R[R < 0].sum()))


def bets(T):
    """同じ賭けかを見る印（銘柄・8時20分区切りの日・向き）。同じ日に同じ向きなら、入る時刻が違っても同じ賭けとみなす。"""
    return set(zip(T.coin, X4.cday(T), T.side))


def pick_low_dd(items, top=12, overlap=0.5):
    """items：(落ち込み, PF, 取引の表, その他) の並び。落ち込みの小さい順（同じならPFの高い順）に見て、
    すでに選んだものと賭けの半分より多くが重なるもの（重なり÷合わせた数 > overlap）は除く。"""
    picked, sets = [], []
    for it in sorted(items, key=lambda r: (r[0], -r[1])):
        ks = bets(it[2])
        if not ks or any(len(ks & k2) / len(ks | k2) > overlap for k2 in sets):
            continue
        picked.append(it)
        sets.append(ks)
        if len(picked) >= top:
            break
    return picked


def money(T, fx):
    cs = X4.csum(T, fx, (0.03, 0.05))
    return dict(量3の後半の中央値=round(cs[0.03]["m2"]), 量3の落ち込み中央値=round(cs[0.03]["ddm"]), 量5の後半の中央値=round(cs[0.05]["m2"]),
                量5の後半の下から1割=round(cs[0.05]["p10"]), 量5の落ち込み中央値=round(cs[0.05]["ddm"]), 量5の落ち込み最大=round(cs[0.05]["ddx"]))


def shortlist(R, B, FT, fx, top=12):
    """見つかったもの R から、落ち込みの小さい順に、賭けの重なりを除いて選び、複利（5,000円から・1年）を足す。"""
    items = [(r["最大の落ち込みR"], r["PF"], subset(B, FT, r["銘柄"], r["土台"], r["条件"]), r) for _, r in R.iterrows()]
    picked = pick_low_dd(items, top)
    return pd.DataFrame([dict(r, **money(sub, fx)) for _, _, sub, r in picked]), [sub for _, _, sub, _ in picked]


def together(subs, fx, label):
    """選んだものを全部いっしょに動かした時（時間が重なってもそれぞれ持つ）。"""
    P = cat(*subs)
    return dict(まとめ=label, 数=len(subs), **describe(P), **money(P, fx))


SHOW = ["銘柄", "土台", "条件", "回数", "一日の回数", "PF", "前半PF", "後半PF", "勝率", "年のR", "最大の落ち込みR", "マイナスの年",
        "土台のPF", "もう一方の銘柄のPF", "量3の後半の中央値", "量5の後半の中央値", "量5の後半の下から1割", "量5の落ち込み中央値"]


def freq_table(B, keys, FT):
    """取引の多さ（1日の回数）ごとに、前半と後半の低い方のPFがどこまで届くか（条件の組の全部から）。土台の種類ごとの回数も。"""
    nd = (XL.END - XL.START).days + 1
    S, _ = run_stats(B, keys, FT)
    n = (S["Nf"] + S["Nb"]) / nd
    lo = np.minimum(pf(S["Wf"], S["Lf"]), pf(S["Wb"], S["Lb"]))
    rows = []
    for t in (0.1, 0.3, 0.5, 1.0, 2.0, 4.0):
        ok = (n >= t) & np.isfinite(lo)
        bi, ci = np.unravel_index(np.argmax(np.where(ok, lo, -1)), lo.shape)
        rows.append(dict(一日の回数=f"{t:g}回以上", 組の数=int(ok.sum()), 低い方のPFの一番=round(float(lo[bi, ci]), 2) if ok.any() else np.nan,
                         その組="・".join((keys[bi][0], keys[bi][1], cond_label(ci))) if ok.any() else "",
                         低い方のPFが13以上=int((lo[ok] >= 1.3).sum()), 低い方のPFが15以上=int((lo[ok] >= 1.5).sum())))
    F = pd.DataFrame(rows)
    fam = pd.DataFrame([dict(種類=k[1][0], 一日の回数=len(B[k]) / nd) for k in keys])
    G = fam.groupby("種類")["一日の回数"].agg(["count", "median", "max"]).round(2)
    return F, G


def report(cache):
    """main のあとで：見つかったものから、賭けの重なりを除いて落ち込みの小さい順に選び、複利をつけ、まとめて動かした時も見る。"""
    X, days, fx = XL.load(cache)
    VO = {a: vol5(cache, a) for a in ("BTC",) + XL.COINS}
    B = bases(cache, X, days, VO)
    FT = {a: feature_table(cache, X, a, VO, event_cycles(cache, days)) for a in XL.COINS}
    F, G = freq_table(B, list(B), FT)
    print("==== 取引の多さごとの、前半と後半の低い方のPFの一番（条件の組の全部から。前半・後半それぞれ1回以上）")
    print(F.to_string())
    print("==== 土台の種類ごとの1日の回数（土台の数・中央値・一番多いもの）")
    print(G.to_string())
    F.to_csv(os.path.join(RES, "pf_search_freq.csv"), index=False)
    ck = ("ETH", "D 今の候補（ETHの朝＋昼＋夜・FOMCの日は休む）")
    print("==== 参考：今の候補（条件なし）", describe(B[ck]))
    R = pd.read_csv(OUT_CSV)
    tog = []
    for nm, sel, fn in (("基準3：もう一方の銘柄でも PF1.3以上", R["基準3"].to_numpy(), "rep"), ("基準1：見つかった全部", np.ones(len(R), bool), "all")):
        S, subs = shortlist(R[sel], B, FT, fx)
        print(f"\n==== 落ち込みの小さい順（{nm}・賭けの半分より多くが重なるものは除く）")
        for _, r in S.iterrows():
            print("  " + " | ".join(f"{c}={r[c]}" for c in SHOW))
        S.to_csv(os.path.join(RES, f"pf_search_short_{fn}.csv"), index=False)
        for lab, ix in ((f"{nm}：上の全部", range(len(subs))), (f"{nm}：上の上から5つ", range(min(5, len(subs)))),
                        (f"{nm}：上のうちETHだけ", [i for i in range(len(subs)) if S.iloc[i]["銘柄"] == "ETH"])):
            if len(ix):
                tog.append(together([subs[i] for i in ix], fx, lab))
    G = pd.DataFrame(tog)
    print("\n==== まとめて動かした時")
    for _, r in G.iterrows():
        print("  " + " | ".join(f"{c}={r[c]}" for c in G.columns if c not in ("年ごとのR",)))
        print("      年ごと " + r["年ごとのR"])
    G.to_csv(os.path.join(RES, "pf_search_together.csv"), index=False)


def spread_table(cache, mults=(0, 1, 2, 3, 4, 5, 6)):
    """スプレッド（往復のコスト。ETH 0.05%・SOL 0.10%）を何倍にしたら PF がどう変わるか。
    基準3の落ち込みの小さい順12個（pf_search_short_rep.csv）・ETHの4つ・12個まとめて・今の候補。スワップはそのまま。"""
    X, days, fx = XL.load(cache)
    VO = {a: vol5(cache, a) for a in ("BTC",) + XL.COINS}
    B = bases(cache, X, days, VO)
    FT = {a: feature_table(cache, X, a, VO, event_cycles(cache, days)) for a in XL.COINS}
    S = pd.read_csv(os.path.join(RES, "pf_search_short_rep.csv"))
    items = [(f"{i + 1}（{r['銘柄']}）", subset(B, FT, r["銘柄"], r["土台"], r["条件"])) for i, r in S.iterrows()]
    eth = [t for (nm, t) in items if "ETH" in nm]
    items += [("ETHの4つまとめて", cat(*eth)), ("12個まとめて", cat(*[t for _, t in items])),
              ("今の候補（ETHの朝＋昼＋夜・FOMCの日は休む）", B[("ETH", "D 今の候補（ETHの朝＋昼＋夜・FOMCの日は休む）")])]
    grid = np.round(np.arange(0, 30.001, 0.05), 2)
    rows = []
    for nm, T in items:
        g, c = (T.w * T.gross).to_numpy(), (T.w * T.costR).to_numpy()
        pfm = lambda m: float(pf(np.maximum(g - m * c, 0).sum(), np.maximum(m * c - g, 0).sum()))  # noqa: E731
        row = dict(名前=nm, 回数=len(T), 一回のスプレッドのR=round(float(c.mean()), 4), スプレッド前の一回の平均R=round(float(g.mean()), 3))
        for m in mults:
            row[f"PF（{m}倍）"] = round(pfm(m), 2)
        for tgt in (1.5, 1.0):
            below = [m for m in grid if pfm(m) < tgt]
            row[f"PF{tgt:g}を割る倍率"] = below[0] if below else np.nan
        rows.append(row)
    D = pd.DataFrame(rows)
    px = X["ETH"]["F"]["C"]
    last = float(px[np.isfinite(px)][-1])
    print(f"ETHの最後の値段 {last:,.0f}ドル（往復0.05%＝{last * 0.0005:.2f}ドル）")
    print(D.to_string())
    D.to_csv(os.path.join(RES, "pf_search_spread.csv"), index=False)


# ---------------------------------------------------------------- 選び方そのものを確かめる（前の期間だけで選び、選ぶのに使っていない後の期間で見る）
FOLDS = {"A": ((0, 1, 2), (3, 4, 5), (6, 7, 8, 9)),   # 選ぶ：2021年1月〜2024年7月（その中を前半・後半に分ける） → 見る：2024年7月〜2026年11月
         "B": ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9))}   # 選ぶ：2021年1月〜2025年9月 → 見る：2025年9月〜2026年11月


def span(blocks):
    return pd.Timestamp(EDGES[blocks[0]]), pd.Timestamp(EDGES[blocks[-1] + 1])


RULES = {  # 名前: (PFの下限, 前半・後半それぞれの回数の下限（約3年あたり）, もう一方の銘柄でも, 条件の使い方)
    "基準1：PF1.5以上・50回以上": (1.5, 50, False, "any"),
    "基準3：基準1＋もう一方の銘柄でもPF1.3以上": (1.5, 50, True, "any"),
    "基準2：PF1.5以上・150回以上": (1.5, 150, False, "any"),
    "PF1.3以上・150回以上": (1.3, 150, False, "any"),
    "PF1.3以上・150回以上＋もう一方の銘柄でもPF1.1以上": (1.3, 150, True, "any"),
    "PF1.2以上・300回以上": (1.2, 300, False, "any"),
    "条件1つだけでPF1.3以上・150回以上": (1.3, 150, False, "single"),
    "条件なし（土台だけ）でPF1.2以上・150回以上": (1.2, 150, False, "none"),
}
SHORT_RULES = ("基準3：基準1＋もう一方の銘柄でもPF1.3以上", "基準1：PF1.5以上・50回以上", "PF1.3以上・150回以上＋もう一方の銘柄でもPF1.1以上")


def fold_pick(BS, other, fr, bk):
    """選ぶ期間（前半のブロック fr・後半のブロック bk）だけで、RULES のそれぞれの選び方を当てる。
    回数の下限はブロックの数に合わせて減らす。倍のコストでは PF が 1＋0.6×(下限−1) 以上（PF1.5なら1.3）。
    もう一方の銘柄は、回数の下限の6割以上で PF が下限−0.2 以上（PF1.5なら1.3）。"""
    sc = len(fr) / (NBLK / 2)
    s = lambda nm, b: BS[nm][:, :, list(b)].sum(-1)  # noqa: E731
    Wf, Lf, Nf, Wb, Lb, Nb = s("BW", fr), s("BL", fr), s("BN", fr), s("BW", bk), s("BL", bk), s("BN", bk)
    PFf, PFb, PF2 = pf(Wf, Lf), pf(Wb, Lb), pf(s("B2W", fr + bk), s("B2L", fr + bk))
    o = np.where(other >= 0, other, 0)
    out = {}
    for nm, (pmin, nmin, rep, use) in RULES.items():
        k = (Nf >= nmin * sc) & (Nb >= nmin * sc) & (PFf >= pmin) & (PFb >= pmin) & (PF2 >= 1 + 0.6 * (pmin - 1))
        if rep:
            k &= ((other >= 0)[:, None] & (Nf[o] >= 0.6 * nmin * sc) & (Nb[o] >= 0.6 * nmin * sc) & (PFf[o] >= pmin - 0.2)
                  & (PFb[o] >= pmin - 0.2))
        if use == "single":
            k &= ((PI == PJ) & (PI != 0))[None, :]
        elif use == "none":
            k &= (PI == 0)[None, :]
        out[nm] = k
    return out


def fold_test(BS, k, te):
    """選ばれた組（k）の、見る期間（ブロック te）での成績。まとめたPF＝選ばれた組の勝ちの合計÷負けの合計。"""
    s = lambda nm: BS[nm][:, :, list(te)].sum(-1)  # noqa: E731
    Wt, Lt, Nt = s("BW"), s("BL"), s("BN")
    bi, ci = np.nonzero(k)
    if not len(bi):
        return dict(選ばれた数=0)
    wt, lt, nt = Wt[bi, ci], Lt[bi, ci], Nt[bi, ci]
    ok = nt >= 10
    pc = pf(wt, lt)[ok]
    return dict(選ばれた数=int(len(bi)), 見る期間の回数の中央値=float(np.median(nt)), まとめたPF=float(pf(wt.sum(), lt.sum())),
                PFの中央値=float(np.nanmedian(pc)) if ok.any() else np.nan, PF15以上の割合=float(np.mean(pc >= 1.5)) if ok.any() else np.nan,
                PF1より上の割合=float(np.mean(pc > 1.0)) if ok.any() else np.nan, 同じ土台の条件なしのPF=float(pf(Wt[bi, 0].sum(), Lt[bi, 0].sum())))


def fold_shortlist(B, keys, FT, fx, k, fr, bk, te, top=12):
    """選ぶ期間だけで落ち込みの小さい順に選び（賭けの重なりは除く）、見る期間の成績を一つずつと、まとめて動かした時で見る。"""
    s0, s1 = span(fr + bk)
    t0, t1 = span(te)
    yt = (t1 - t0).days / 365.25
    Mc, items = {}, []
    for bi, ci in np.argwhere(k):
        T = B[keys[bi]]
        if bi not in Mc:
            Mc[bi] = cond_matrix(T, FT)
        sub = T[Mc[bi][PI[ci]] & Mc[bi][PJ[ci]]]
        a = sub[(sub.te >= s0) & (sub.te < s1)]
        items.append((maxdd(a), pf_of(a), a, (keys[bi], cond_label(ci), sub[(sub.te >= t0) & (sub.te < t1)], sub)))
    picked = pick_low_dd(items, top)
    rows = []
    for dd, p, a, (k_, cond, b, _) in picked:
        rows.append(dict(銘柄=k_[0], 土台=k_[1], 条件=cond, 選ぶ期間の回数=len(a), 選ぶ期間のPF=round(p, 2), 選ぶ期間の落ち込みR=round(dd, 1),
                         見る期間の回数=len(b), 見る期間のPF=round(pf_of(b), 2), 見る期間の年のR=round(rr(b).sum() / yt, 1), 見る期間の落ち込みR=round(maxdd(b), 1)))
    if not picked:
        return pd.DataFrame(rows), {}
    A_ = cat(*[it[2] for it in picked])
    B_ = cat(*[it[3][2] for it in picked])
    F_ = cat(*[it[3][3] for it in picked])
    tog = dict(選んだ数=len(picked), 選ぶ期間の一日の回数=round(len(A_) / (s1 - s0).days, 2), 選ぶ期間のPF=round(pf_of(A_), 2),
               選ぶ期間の落ち込みR=round(maxdd(A_), 1), 見る期間の一日の回数=round(len(B_) / (t1 - t0).days, 2), 見る期間のPF=round(pf_of(B_), 2),
               見る期間の年のR=round(rr(B_).sum() / yt, 1), 見る期間の落ち込みR=round(maxdd(B_), 1))
    starts = XL.STARTS[(XL.STARTS >= t0)]
    if len(starts):   # 見る期間の中で始めた1年の複利（5,000円から）
        for r_ in (0.03, 0.05):
            g = XL.summ(XL.rolling(F_, r_, fx), starts)
            tog[f"見る期間に始めた1年の量{r_ * 100:g}%の中央値"] = round(g["med"])
            tog[f"見る期間に始めた1年の量{r_ * 100:g}%の下から1割"] = round(g["p10"])
        tog["見る期間に始めた1年の数"] = int(g["n"])
    return pd.DataFrame(rows), tog


def walkforward(cache, nnull=20):
    X, days, fx = XL.load(cache)
    VO = {a: vol5(cache, a) for a in ("BTC",) + XL.COINS}
    B = bases(cache, X, days, VO)
    keys = list(B)
    pos = {k: i for i, k in enumerate(keys)}
    other = np.array([pos.get(("SOL" if k[0] == "ETH" else "ETH", k[1]), -1) for k in keys])
    FT = {a: feature_table(cache, X, a, VO, event_cycles(cache, days)) for a in XL.COINS}
    _, BS = run_stats(B, keys, FT, 0, blocks=True)
    log("ブロックごとの合計（本番）")
    real, picks = {}, {}
    for f, (fr, bk, te) in FOLDS.items():
        picks[f] = fold_pick(BS, other, fr, bk)
        for c, k in picks[f].items():
            real[(f, c)] = fold_test(BS, k, te)
        Nt = BS["BN"][:, :, list(te)].sum(-1)
        allpf = pf(BS["BW"][:, :, list(te)].sum(-1), BS["BL"][:, :, list(te)].sum(-1))[Nt >= 10]
        real[(f, "選ばない（回数10回以上の組の全部）")] = dict(選ばれた数=int(allpf.size), PFの中央値=float(np.nanmedian(allpf)),
                                                     PF15以上の割合=float(np.mean(allpf >= 1.5)), PF1より上の割合=float(np.mean(allpf > 1.0)))
    rng = np.random.default_rng(20261209)   # main と同じずらし方
    m = min(len(v) for a in XL.COINS for v in FT[a].values())
    shifts = rng.integers(200, m - 200, 20)[:nnull]
    null = {kk: [] for kk in real}
    for s_ in shifts:
        _, BSn = run_stats(B, keys, FT, int(s_), blocks=True)
        for f, (fr, bk, te) in FOLDS.items():
            for c, k in fold_pick(BSn, other, fr, bk).items():
                null[(f, c)].append(fold_test(BSn, k, te))
        del BSn
    log(f"ニセの条件 {len(shifts)} 回")
    rows = []
    for (f, c), r in real.items():
        fr, bk, te = FOLDS[f]
        (s0, s1), (t0, t1) = span(fr + bk), span(te)
        row = dict(分け方=f, 選ぶ期間=f"{s0:%Y-%m-%d}〜{s1 - DAY:%Y-%m-%d}", 見る期間=f"{t0:%Y-%m-%d}〜{t1 - DAY:%Y-%m-%d}", 基準=c, **r)
        nl = pd.DataFrame(null[(f, c)])
        if len(nl) and RULES.get(c, (0, 0, False, ""))[3] != "none":
            row.update(ニセの選ばれた数の中央値=float(nl["選ばれた数"].median()))
            for col in ("まとめたPF", "PFの中央値", "PF15以上の割合"):
                if col in nl:
                    row[f"ニセの{col}の中央値"] = float(nl[col].median())
            if "まとめたPF" in nl and "まとめたPF" in r:
                row["ニセのまとめたPFが本番以上の回数"] = int((nl["まとめたPF"] >= r["まとめたPF"]).sum())
        rows.append(row)
    W = pd.DataFrame(rows)
    W.to_csv(os.path.join(RES, "pf_search_walkforward.csv"), index=False)
    print(W.round(3).to_string())
    outs = []
    for f, (fr, bk, te) in FOLDS.items():
        for c in SHORT_RULES:
            L, tog = fold_shortlist(B, keys, FT, fx, picks[f][c], fr, bk, te)
            print(f"\n==== 分け方{f}・{c}：選ぶ期間だけで落ち込みの小さい順に選んだもの → 見る期間")
            print(L.to_string())
            print("  まとめて動かした時：", tog)
            L.insert(0, "基準", c)
            L.insert(0, "分け方", f)
            outs.append(L)
            outs.append(pd.DataFrame([dict(分け方=f, 基準=c, 銘柄="まとめて", **{k_: v for k_, v in tog.items()})]))
    pd.concat(outs, ignore_index=True).to_csv(os.path.join(RES, "pf_search_walkforward_short.csv"), index=False)


# ---------------------------------------------------------------- PFの偶然のブレ
def pf_noise(cache, reps=10000, seed=1):
    """B の土台（損切りATR×1・利確ATR×2）の取引の R の形を借り、勝ちの大きさを伸び縮みさせて本当のPFを 1.0・1.2・1.5 にし、
    N回をくじ引きで選んだ時に、見えるPFがどこまでぶれるかを見る。"""
    X, days, fx = XL.load(cache)
    VO = {a: vol5(cache, a) for a in ("BTC",) + XL.COINS}
    DI = dir_inputs(cache, X, VO)
    R = np.concatenate([rr(T) for a in XL.COINS for nm, T in fam_b(X, a, DI).items() if nm.endswith("利確ATR×2")])
    R = R[R != 0]
    rng = np.random.default_rng(seed)
    rows = []
    for true in (1.0, 1.2, 1.5):
        c = true * (-R[R < 0].sum()) / R[R > 0].sum()
        Rt = np.where(R > 0, R * c, R)
        for n in (30, 50, 100, 150, 200, 300, 500, 1000):
            s = Rt[rng.integers(0, len(Rt), (reps, n))]
            p = pf(np.maximum(s, 0).sum(1), np.maximum(-s, 0).sum(1))
            rows.append(dict(本当のPF=true, 回数=n, 下から5パーセント=round(float(np.quantile(p, 0.05)), 2), 中央値=round(float(np.median(p)), 2),
                             上から5パーセント=round(float(np.quantile(p, 0.95)), 2), PF15以上に見える割合=round(float(np.mean(p >= 1.5)) * 100, 1),
                             PF1未満に見える割合=round(float(np.mean(p < 1.0)) * 100, 1)))
    D = pd.DataFrame(rows)
    print(f"借りた取引 {len(R):,} 回（勝率 {np.mean(R > 0):.0%}）")
    print(D.to_string())
    D.to_csv(os.path.join(RES, "pf_search_noise.csv"), index=False)


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    {"report": report, "wf": walkforward, "noise": pf_noise, "spread": spread_table}.get(mode, main)(sys.argv[1])
