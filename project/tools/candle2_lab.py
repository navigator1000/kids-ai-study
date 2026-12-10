"""ローソク足の連続で入る形を調べる（2026-12-11）。

出発点（本人のアイデア）：
  陽線が2本続いたら、次の足の始値で買う。損切りは1本前の足（2本目の陽線）の安値。
  値段が2本目の陽線の高値を超えた後、陰線が確定したらその終値で手じまう。

これをそのまま BTC・ETH・SOL × 5分足〜日足で調べ、似た形（本数・足の形・損切り・手じまい・
売りの鏡写し・逆張り・トレンドの絞り込み）を総当たりして、偶然の当たりがないか探す。
入りの合図を時間方向にずらした「でたらめな入り」（手じまいの決まりは同じ）と必ず比べる。

使い方:
  python project/tools/candle2_lab.py user      # 本人の形そのまま（+ ずらした入り100通りとの比較）
  python project/tools/candle2_lab.py grid      # 似た形の総当たり（+ ずらした入り4通り）
  python project/tools/candle2_lab.py analyze   # 総当たりの集計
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
OUT = os.path.join(S, "c2out")
SYMS = ["BTC", "ETH", "SOL"]
COST = {"BTC": 0.0005, "ETH": 0.0005, "SOL": 0.0010}      # 往復（スプレッド込み）
SWAP = 0.30                                               # 買いのスワップ（年率・日割り）。売りは0
TFS = {"5m": ("5min", 5), "15m": ("15min", 15), "1h": ("1h", 60), "4h": ("4h", 240), "1d": ("1D", 1440)}
START, END = "2018-01-01", "2026-11-28"
CAP = 300                                                 # 1回の取引は最長300本で打ち切り
# 月の番号（2017年1月＝0）。全体＝2021-01〜2026-11、前半＝2021〜2023、後半＝2024〜2026-11、前の期間＝2018〜2020
W_ALL, W_F, W_B, W_PRE = (48, 119), (48, 84), (84, 119), (12, 48)
NM = 120
YEARS = 71 / 12

MODES = [("follow_L", "bull", 1), ("follow_S", "bear", -1), ("fade_L", "bear", 1), ("fade_S", "bull", -1)]
STOPS = [("prev", 0), ("pat", 1), ("atr1", 2), ("none", 3)]
EXITS = [("user", 0, 0.0), ("opp1", 1, 0.0), ("opp2", 2, 0.0), ("hold1", 3, 1.0), ("hold3", 3, 3.0), ("hold10", 3, 10.0),
         ("tgt1", 4, 1.0), ("tgt2", 4, 2.0), ("trail", 5, 0.0), ("oppwin", 6, 0.0)]
SHAPES = ["plain", "stair", "strong"]
JP = {"follow_L": "陽線→買い", "follow_S": "陰線→売り", "fade_L": "陰線→買い（逆張り）", "fade_S": "陽線→売り（逆張り）",
      "prev": "1本前の安値（売りは高値）", "pat": "形の中の最安値", "atr1": "ATR1本分", "none": "なし",
      "user": "高値更新後の陰線", "opp1": "最初の陰線", "opp2": "陰線2本", "hold1": "1本で決済", "hold3": "3本で決済",
      "hold10": "10本で決済", "tgt1": "損切り幅の1倍で利確", "tgt2": "損切り幅の2倍で利確", "trail": "足ごとに損切りを引き上げ",
      "oppwin": "利が乗った陰線", "plain": "ふつう", "stair": "高値も安値も切り上げ", "strong": "実体がATRの半分以上"}


# ---------------------------------------------------------------- データ
def bars(sym, tf, offset=None):
    """5分足から作った OHLC（UTC 区切り。offset で区切りをずらせる）。"""
    os.makedirs(os.path.join(OUT, "bars"), exist_ok=True)
    p = os.path.join(OUT, "bars", f"{sym}_{tf}_{offset or 0}.pkl")
    if os.path.exists(p):
        return pd.read_pickle(p)
    p5 = os.path.join(OUT, "bars", f"{sym}_5m_0.pkl")
    if os.path.exists(p5):
        df = pd.read_pickle(p5)
    else:
        df = pd.read_csv(os.path.join(CACHE, f"{sym}_5m.csv"), usecols=["t", "open", "high", "low", "close"],
                         parse_dates=["t"], index_col="t")
        df = df[(df.index < END)].astype(float)
        df.to_pickle(p5)
    if tf != "5m":
        rule = "24h" if (offset and tf == "1d") else TFS[tf][0]        # "1D" は offset が効かないため
        r = df.resample(rule, offset=offset) if offset else df.resample(rule)
        df = r.agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        df.to_pickle(p)
    return df


def atr(h, l, c, n=14):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values


def shift(x, k):
    y = np.zeros_like(x)
    y[k:] = x[:-k]
    return y


def prep(sym, tf, offset=None):
    df = bars(sym, tf, offset)
    o, h, l, c = (np.ascontiguousarray(df[k].values) for k in ("open", "high", "low", "close"))
    a = atr(h, l, c)
    ema = pd.Series(c).ewm(span=200, adjust=False).mean().values
    mid = ((df.index.year - 2017) * 12 + df.index.month - 1).values.astype(np.int64)
    i0 = max(int(np.searchsorted(df.index.values, np.datetime64(START))), 300)
    bull, bear = c > o, c < o
    hh, hl = np.r_[False, h[1:] > h[:-1]], np.r_[False, l[1:] > l[:-1]]
    lh, ll = np.r_[False, h[1:] < h[:-1]], np.r_[False, l[1:] < l[:-1]]
    strong = np.abs(c - o) >= 0.5 * a
    base = {("bull", "plain"): bull, ("bear", "plain"): bear, ("bull", "stair"): bull & hh & hl,
            ("bear", "stair"): bear & lh & ll, ("bull", "strong"): bull & strong, ("bear", "strong"): bear & strong}
    P = {}
    for (d, s), x in base.items():
        r = x.copy()
        for N in range(1, 5):
            if N > 1:
                r = r & shift(x, N - 1)
            P[(d, N, s)] = r.copy()
    ok = a > 1e-5 * c
    return dict(df=df, o=o, h=h, l=l, c=c, a=a, up=(c > ema) & ok, dn=(c < ema) & ok, ok=ok, mid=mid, i0=i0, P=P,
                swapbar=SWAP / 365 * TFS[tf][1] / 1440, has_pre=df.index[0] < pd.Timestamp("2018-03-01"))


# ---------------------------------------------------------------- 売買のまね（1度に1つだけ持つ）
@njit(cache=True)
def sim(o, h, l, c, a, sig, side, stype, N, xtype, xpar, cap, cost, swapbar, i0, X, RA, RR, HB):
    n = len(o)
    k = 0
    i = i0
    while i < n - 1:
        if not sig[i]:
            i += 1
            continue
        e = i + 1
        ent = o[e]
        if stype == 0:
            st = l[i] if side > 0 else h[i]
        elif stype == 1:
            st = l[i] if side > 0 else h[i]
            for q in range(1, N):
                if side > 0:
                    st = min(st, l[i - q])
                else:
                    st = max(st, h[i - q])
        elif stype == 2:
            st = ent - side * a[i]
        else:
            st = -1e300 if side > 0 else 1e300
        if (side > 0 and st >= ent) or (side < 0 and st <= ent):   # 始値がすでに損切りの外：入らない
            i += 1
            continue
        risk = (ent - st) * side if stype != 3 else a[i]
        ref = h[i] if side > 0 else l[i]
        tg = ent + side * xpar * risk
        made = False
        cnt = 0
        x = -1
        px = 0.0
        last = min(e + cap, n)
        for j in range(e, last):
            if xtype == 4 and ((side > 0 and o[j] >= tg) or (side < 0 and o[j] <= tg)):
                px = o[j]
                x = j
                break
            if side > 0:
                if l[j] <= st:
                    px = min(o[j], st)
                    x = j
                    break
            else:
                if h[j] >= st:
                    px = max(o[j], st)
                    x = j
                    break
            if xtype == 4 and ((side > 0 and h[j] >= tg) or (side < 0 and l[j] <= tg)):
                px = tg
                x = j
                break
            if side > 0:
                if h[j] > ref:
                    made = True
                opp = c[j] < o[j]
            else:
                if l[j] < ref:
                    made = True
                opp = c[j] > o[j]
            if xtype == 0:
                if made and opp:
                    px = c[j]
                    x = j
                    break
            elif xtype == 1:
                if opp:
                    px = c[j]
                    x = j
                    break
            elif xtype == 2:
                cnt = cnt + 1 if opp else 0
                if cnt >= 2:
                    px = c[j]
                    x = j
                    break
            elif xtype == 3:
                if j - e + 1 >= xpar:
                    px = c[j]
                    x = j
                    break
            elif xtype == 5:
                if side > 0:
                    st = max(st, l[j])
                else:
                    st = min(st, h[j])
            elif xtype == 6:
                if opp and (c[j] - ent) * side > 0:
                    px = c[j]
                    x = j
                    break
        if x < 0:
            x = last - 1
            px = c[x]
        g = side * (px - ent)
        hb = x - e + 1
        cst = cost * ent + (swapbar * hb * ent if side > 0 else 0.0)
        X[k] = x
        RA[k] = (g - cst) / a[i]
        RR[k] = (g - cst) / risk
        HB[k] = hb
        k += 1
        i = x
    return k


def run(d, sig, side, stype, N, xtype, xpar, cost):
    n = len(d["o"])
    X, HB = np.empty(n, np.int64), np.empty(n, np.int64)
    RA, RR = np.empty(n), np.empty(n)
    k = sim(d["o"], d["h"], d["l"], d["c"], d["a"], sig, side, stype, N, xtype, xpar, CAP, cost, d["swapbar"], d["i0"],
            X, RA, RR, HB)
    return X[:k], RA[:k], RR[:k], HB[:k]


def _stab(v):
    s = v.std()
    return v.mean() / s * np.sqrt(12) if s > 0 else 0.0


def summarize(d, X, RA, RR, HB):
    m = d["mid"][X]
    mon = np.bincount(m, weights=RA * 0.5, minlength=NM)[:NM]
    sel = (m >= W_ALL[0]) & (m < W_ALL[1])
    ra, rr = RA[sel], RR[sel]
    n = int(sel.sum())
    gp, gl = ra[ra > 0].sum(), -ra[ra < 0].sum()
    cum = np.cumsum(ra * 0.5)
    rf, rb = RA[(m >= W_F[0]) & (m < W_F[1])], RA[(m >= W_B[0]) & (m < W_B[1])]
    yrs = mon[48:120].reshape(6, 12).sum(1)
    return dict(n=n, tpy=n / YEARS, win=(ra > 0).mean() if n else np.nan, avgR=ra.mean() if n else np.nan,
                PF=gp / gl if gl > 0 else np.nan, ann=mon[W_ALL[0]:W_ALL[1]].mean() * 12,
                dd=(np.maximum.accumulate(np.r_[0.0, cum])[1:] - cum).max() if n else 0.0,
                s_all=_stab(mon[W_ALL[0]:W_ALL[1]]), s_f=_stab(mon[W_F[0]:W_F[1]]), s_b=_stab(mon[W_B[0]:W_B[1]]),
                s_pre=_stab(mon[W_PRE[0]:W_PRE[1]]) if d["has_pre"] else np.nan,
                r_f=rf.mean() if len(rf) else np.nan, r_b=rb.mean() if len(rb) else np.nan,
                lose_y=int((yrs < 0).sum()), hold=HB[sel].mean() if n else np.nan,
                rr=rr.mean() if n else np.nan, rr_med_risk=np.nan), mon


def signal(d, pdir, N, shape, side, filt):
    s = d["P"][(pdir, N, shape)] & d["ok"]
    if filt:
        s = s & (d["up"] if side > 0 else d["dn"])
    return np.ascontiguousarray(s)


# ---------------------------------------------------------------- 本人の形
def user():
    os.makedirs(OUT, exist_ok=True)
    rows, yrows = [], []
    rng = np.random.default_rng(11)
    for sym in SYMS:
        for tf in TFS:
            t0 = time.time()
            d = prep(sym, tf)
            n = len(d["o"])
            for label, (pdir, side, stype, xt, xp, filt) in {
                    "本人の形": ("bull", 1, 0, 0, 0.0, 0),
                    "手じまい＝最初の陰線": ("bull", 1, 0, 1, 0.0, 0),
                    "200本平均より上だけ": ("bull", 1, 0, 0, 0.0, 1),
                    "売りの鏡写し": ("bear", -1, 0, 0, 0.0, 0)}.items():
                sig = signal(d, pdir, 2, "plain", side, filt)
                X, RA, RR, HB = run(d, sig, side, stype, 2, xt, xp, COST[sym])
                s, mon = summarize(d, X, RA, RR, HB)
                # 同じ手じまいで、入りだけ時間方向にずらす（100通り）
                nul = []
                for _ in range(100):
                    sh = int(rng.integers(int(0.1 * n), int(0.9 * n)))
                    Xn, RAn, RRn, HBn = run(d, np.ascontiguousarray(np.roll(sig, sh)), side, stype, 2, xt, xp, COST[sym])
                    sn, _ = summarize(d, Xn, RAn, RRn, HBn)
                    nul.append((sn["avgR"], sn["s_all"]))
                nul = np.array(nul)
                s.update(sym=sym, tf=tf, kind=label, null_avgR=np.nanmedian(nul[:, 0]), null_s=np.nanmedian(nul[:, 1]),
                         pct_avgR=(nul[:, 0] < s["avgR"]).mean() * 100, pct_s=(nul[:, 1] < s["s_all"]).mean() * 100)
                rows.append(s)
                if label == "本人の形":
                    yr = pd.Series(mon[12:120].reshape(9, 12).sum(1), index=range(2018, 2027))
                    yrows.append(dict(sym=sym, tf=tf, **{str(y): round(v, 1) for y, v in yr.items()}))
            print(f"{sym} {tf} {n}本 {time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "user.csv"), index=False)
    pd.DataFrame(yrows).to_csv(os.path.join(OUT, "user_years.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["kind", "sym", "tf", "tpy", "win", "avgR", "PF", "ann", "dd", "s_all", "s_f", "s_b", "s_pre", "lose_y", "hold",
            "rr", "null_avgR", "pct_avgR", "null_s", "pct_s"]
    print(R[cols].round(3).to_string(index=False))
    print(pd.DataFrame(yrows).to_string(index=False))


# ---------------------------------------------------------------- 総当たり
def grid(K=4):
    os.makedirs(os.path.join(OUT, "grid"), exist_ok=True)
    for sym in SYMS:
        for tf in TFS:
            p = os.path.join(OUT, "grid", f"{sym}_{tf}.csv")
            if os.path.exists(p):
                continue
            t0 = time.time()
            d = prep(sym, tf)
            n = len(d["o"])
            rng = np.random.default_rng(zlib.crc32(f"{sym}{tf}".encode()))
            shifts = [0] + [int(rng.integers(int(0.1 * n), int(0.9 * n))) for _ in range(K)]
            rows = []
            for N in range(1, 5):
                for shape in SHAPES:
                    for mode, pdir, side in MODES:
                        for filt in (0, 1):
                            sig0 = signal(d, pdir, N, shape, side, filt)
                            for z, sh in enumerate(shifts):
                                sig = sig0 if sh == 0 else np.ascontiguousarray(np.roll(sig0, sh))
                                for sname, stype in STOPS:
                                    for xname, xt, xp in EXITS:
                                        X, RA, RR, HB = run(d, sig, side, stype, N, xt, xp, COST[sym])
                                        s, _ = summarize(d, X, RA, RR, HB)
                                        s.update(sym=sym, tf=tf, N=N, shape=shape, mode=mode, filt=filt, stop=sname,
                                                 exit=xname, null=z)
                                        rows.append(s)
            pd.DataFrame(rows).round(4).to_csv(p, index=False)
            print(f"{sym} {tf}：{len(rows)}通り {time.time() - t0:.0f}秒", flush=True)


KEY = ["tf", "N", "shape", "mode", "filt", "stop", "exit"]


def analyze():
    G = pd.concat([pd.read_csv(os.path.join(OUT, "grid", f)) for f in sorted(os.listdir(os.path.join(OUT, "grid")))])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    ok = (G.tpy >= 20) & (G.avgR > 0)
    G["pass1"] = ok & (G.s_f > 0) & (G.s_b > 0)                       # 1次：コスト込みでプラス・前後半ともプラス・年20回以上
    G["passV"] = ok & (G.s_f >= 0.8) & (G.s_b >= 0.5)                 # 前半で選ぶ基準＋後半で確かめる基準
    print("■ 銘柄×足ごとの合格数（本物 / ずらした入り4通りの平均・最大）")
    t = G.groupby(["sym", "tf", "null"])[["pass1", "passV"]].sum().unstack("null")
    out = pd.DataFrame({"1次_本物": t["pass1"][0], "1次_ずらし平均": t["pass1"].iloc[:, 1:].mean(axis=1),
                        "1次_ずらし最大": t["pass1"].iloc[:, 1:].max(axis=1), "強_本物": t["passV"][0],
                        "強_ずらし平均": t["passV"].iloc[:, 1:].mean(axis=1), "強_ずらし最大": t["passV"].iloc[:, 1:].max(axis=1)})
    print(out.round(1).to_string())
    print("合計", out.sum().round(1).to_dict())
    # 3銘柄そろって合格する形
    R = G[G.null == 0]
    for z in range(0, 5):
        Z = G[G.null == z]
        u = Z.groupby(KEY).agg(n_pass1=("pass1", "sum"), n_passV=("passV", "sum"), min_sf=("s_f", "min"),
                               min_sb=("s_b", "min"), min_tpy=("tpy", "min"), min_avgR=("avgR", "min"))
        print(f"null={z}：3銘柄とも1次合格 {int((u.n_pass1 == 3).sum())}通り、3銘柄とも強い基準 {int((u.n_passV == 3).sum())}通り"
              f"、BTCとETHで強い基準 {int(((Z[Z.sym.isin(['BTC', 'ETH'])].groupby(KEY).passV.sum()) == 2).sum())}通り")
    u = R.groupby(KEY).agg(n_pass1=("pass1", "sum"), n_passV=("passV", "sum"), min_sf=("s_f", "min"), min_sb=("s_b", "min"),
                           mean_sall=("s_all", "mean"), min_tpy=("tpy", "min"), mean_avgR=("avgR", "mean"),
                           mean_ann=("ann", "mean"))
    top = u[u.n_pass1 == 3].sort_values("mean_sall", ascending=False)
    print("■ 3銘柄とも1次合格（上位40）")
    print(top.head(40).round(3).to_string())
    top.round(4).to_csv(os.path.join(OUT, "grid_all3.csv"))
    print("■ 銘柄ごとの強い基準（本物）上位")
    print(R[R.passV].sort_values("s_all", ascending=False)[["sym"] + KEY + ["tpy", "win", "avgR", "PF", "ann", "dd", "s_all",
                                                                       "s_f", "s_b", "s_pre", "lose_y"]].head(60).round(3)
          .to_string(index=False))
    # どの部品が効いているか：本物とずらしの差（1次合格率）
    print("■ 部品ごとの1次合格率（本物 − ずらし平均、ポイント）")
    for col in ["tf", "N", "shape", "mode", "filt", "stop", "exit"]:
        a = G[G.null == 0].groupby(col).pass1.mean() * 100
        b = G[G.null > 0].groupby(col).pass1.mean() * 100
        print(col, " ".join(f"{k}:{a[k]:.1f}/{b[k]:.1f}" for k in a.index))


# ---------------------------------------------------------------- 生き残った形の深掘り
CANDS = {  # 名前: (足, 本数, 形, 向き, 200本平均の絞り込み, 損切り, 手じまい)
    "A 4時間足・強い陽線1本・損切りなし・陰線2本": ("4h", 1, "strong", "follow_L", 1, "none", "opp2"),
    "B 4時間足・強い陽線1本・ATR損切り・陰線2本": ("4h", 1, "strong", "follow_L", 1, "atr1", "opp2"),
    "C 4時間足・陽線2本・1本前の安値・陰線2本": ("4h", 2, "plain", "follow_L", 1, "prev", "opp2"),
    "D 4時間足・陽線2本・1本前の安値・本人の利確": ("4h", 2, "plain", "follow_L", 1, "prev", "user"),
    "E 日足・陰線2本で売り・1本前の高値・足ごとに引き下げ": ("1d", 2, "plain", "follow_S", 1, "prev", "trail"),
    "F 日足・本人の形そのまま": ("1d", 2, "plain", "follow_L", 0, "prev", "user"),
}


def cfg_run(d, sym, tf, N, shape, mode, filt, stop, ex, cost_mult=1.0, pat_shift=0, only_filter=False):
    pdir, side = {m: (p, s) for m, p, s in MODES}[mode]
    stype = dict(STOPS)[stop]
    _, xt, xp = [e for e in EXITS if e[0] == ex][0]
    pat = d["P"][(pdir, N, shape)]
    if only_filter:
        pat = np.ones_like(pat)
    if pat_shift:
        pat = np.roll(pat, pat_shift)
    sig = pat & d["ok"]
    if filt:
        sig = sig & (d["up"] if side > 0 else d["dn"])
    return run(d, np.ascontiguousarray(sig), side, stype, N, xt, xp, COST[sym] * cost_mult)


def daily_pnl(d, X, RA):
    t = d["df"].index[X]
    g = pd.Series(RA * 0.5, index=t.normalize()).groupby(level=0).sum()
    return g.reindex(pd.date_range("2021-01-01", "2026-11-27", freq="D"), fill_value=0.0)


def deep():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from v3_breadth import pf12_monthly
    pm = pf12_monthly()
    G = pd.concat([pd.read_csv(os.path.join(OUT, "grid", f)) for f in sorted(os.listdir(os.path.join(OUT, "grid")))])
    G = G[G.null == 0]
    rng = np.random.default_rng(7)
    rows, mons, yrs = [], {}, []
    cache = {}
    for name, (tf, N, shape, mode, filt, stop, ex) in CANDS.items():
        for sym in SYMS:
            d = cache.setdefault((sym, tf, None), prep(sym, tf))
            X, RA, RR, HB = cfg_run(d, sym, tf, N, shape, mode, filt, stop, ex)
            s, mon = summarize(d, X, RA, RR, HB)
            n = len(d["o"])
            # 絞り込みはそのまま、形だけを時間方向にずらす（形が絞り込みに上乗せしているか）
            nul = []
            for _ in range(100):
                Xn, RAn, RRn, HBn = cfg_run(d, sym, tf, N, shape, mode, filt, stop, ex,
                                            pat_shift=int(rng.integers(int(0.1 * n), int(0.9 * n))))
                sn, _ = summarize(d, Xn, RAn, RRn, HBn)
                nul.append((sn["avgR"], sn["s_all"], sn["ann"]))
            nul = np.array(nul)
            # 絞り込みだけ（形なし：200本平均の上ならいつでも入る）
            Xb, RAb, RRb, HBb = cfg_run(d, sym, tf, N, shape, mode, filt, stop, ex, only_filter=True)
            sb, _ = summarize(d, Xb, RAb, RRb, HBb)
            # コスト2倍
            Xc, RAc, RRc, HBc = cfg_run(d, sym, tf, N, shape, mode, filt, stop, ex, cost_mult=2.0)
            sc, _ = summarize(d, Xc, RAc, RRc, HBc)
            # 足の区切りをずらす（Vantage のサーバー時間は UTC+2〜3）
            offs = {}
            for off in (["1h", "2h", "3h"] if tf == "4h" else ["2h", "3h", "12h"]):
                do = cache.setdefault((sym, tf, off), prep(sym, tf, off))
                Xo, RAo, RRo, HBo = cfg_run(do, sym, tf, N, shape, mode, filt, stop, ex)
                so, _ = summarize(do, Xo, RAo, RRo, HBo)
                offs[off] = so
            # 近い設定（1か所だけ変えたもの）で前後半ともプラスの割合
            base = dict(tf=tf, N=N, shape=shape, mode=mode, filt=filt, stop=stop, exit=ex)
            g = G[G.sym == sym]
            nb = []
            for col in ["N", "shape", "stop", "exit", "filt"]:
                q = g
                for k, v in base.items():
                    if k != col:
                        q = q[q[k] == v]
                q = q[q[col] != base[col]]
                if col == "N":
                    q = q[(q.N - N).abs() == 1]
                nb.append(q)
            nb = pd.concat(nb)
            mon_s = pd.Series(mon[48:119], index=pd.period_range("2021-01", "2026-11", freq="M"))
            mons[(name, sym)] = mon_s
            yr = pd.Series(mon[12:120].reshape(9, 12).sum(1), index=range(2018, 2027))
            yrs.append(dict(name=name, sym=sym, **{str(y): round(v, 1) for y, v in yr.items()}))
            j = pd.concat([pm, mon_s], axis=1, keys=["pf12", "new"]).dropna()
            rows.append(dict(name=name, sym=sym, tpy=s["tpy"], win=s["win"], avgR=s["avgR"], PF=s["PF"], ann=s["ann"], dd=s["dd"],
                             hold=s["hold"], s_all=s["s_all"], s_f=s["s_f"], s_b=s["s_b"], s_pre=s["s_pre"], lose_y=s["lose_y"],
                             null_pct=(nul[:, 1] < s["s_all"]).mean() * 100, null_med=np.median(nul[:, 1]),
                             only_filter_s=sb["s_all"], only_filter_avgR=sb["avgR"], cost2_s=sc["s_all"],
                             **{f"off{k}": v["s_all"] for k, v in offs.items()},
                             nb_both=((nb.s_f > 0) & (nb.s_b > 0)).mean() * 100, nb_n=len(nb),
                             corr_pf12=j["pf12"].corr(j["new"])))
            print(name, sym, "done", flush=True)
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "deep.csv"), index=False)
    Y = pd.DataFrame(yrs)
    Y.to_csv(os.path.join(OUT, "deep_years.csv"), index=False)
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    print(R.round(2).to_string(index=False))
    print(Y.to_string(index=False))
    # 12個に足したとき（3銘柄そろえて足す。1銘柄あたり ATR1本＝資金の0.5%）
    base = pm.mean() / pm.std() * np.sqrt(12)
    print(f"12個だけ：安定度 {base:.2f}（{pm.index.min()}〜{pm.index.max()}）")
    for name in CANDS:
        add = sum(mons[(name, s)] for s in SYMS)
        j = pd.concat([pm, add], axis=1, keys=["pf12", "new"]).dropna()
        tot = j.sum(axis=1)
        print(f"{name}：3銘柄の安定度 {add.mean() / add.std() * np.sqrt(12):.2f} 年{add.mean() * 12:+.1f}% "
              f"12個との相関 {j.corr().iloc[0, 1]:+.2f} → 足すと {tot.mean() / tot.std() * np.sqrt(12):.2f}（年{tot.mean() * 12:+.1f}%）")
    pickle_path = os.path.join(OUT, "deep_months.pkl")
    pd.to_pickle(mons, pickle_path)


def record_rows():
    """results.csv に記録する（本人の形 1時間足・4時間足・日足 × 3銘柄、候補B × 3銘柄、候補 A・B・C・E の3銘柄合計）。"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from registry import metrics_row, record
    from v3_breadth import pf12_monthly
    pm = pf12_monthly()
    U = pd.read_csv(os.path.join(OUT, "user.csv"))
    D = pd.read_csv(os.path.join(OUT, "deep.csv"))
    grp, cost_txt = "ローソク足の連続", "Vantage CFD（往復 BTC・ETH 0.05%・SOL 0.10%、買いスワップ年30%を日割り、売り0%）"
    cache = {}

    def series(sym, tf, cfg, off=None):
        d = cache.setdefault((sym, tf, off), prep(sym, tf, off))
        X, RA, RR, HB = cfg_run(d, sym, tf, *cfg)
        g = daily_pnl(d, X, RA)
        t = d["df"].index[X]
        return g, ((t >= "2021-01-01") & (t < END)).sum() / YEARS

    def pf12_mix(g):
        mo = g.resample("ME").sum()
        mo.index = mo.index.to_period("M")
        j = pd.concat([pm, mo], axis=1, keys=["pf12", "new"]).dropna()
        st = lambda v: v.mean() / v.std() * np.sqrt(12)
        best = max((st(j.pf12 + w * j.new), w) for w in np.arange(0, 1.01, 0.05))
        return j.corr().iloc[0, 1], st(j.pf12), st(j.pf12 + j.new), best

    tfj = {"1h": "1時間足", "4h": "4時間足", "1d": "日足"}
    for tf in ("1h", "4h", "1d"):
        for sym in SYMS:
            g, tpy = series(sym, tf, (2, "plain", "follow_L", 0, "prev", "user"))
            u = U[(U.kind == "本人の形") & (U.sym == sym) & (U.tf == tf)].iloc[0]
            m = metrics_row(g, tpy)
            pre = f"、2018〜2020は{u.s_pre:.2f}" if u.s_pre == u.s_pre else ""
            record(グループ=grp, 計画ID="C2-本人", 名前=f"本人の形（陽線2本→次の始値で買い・1本前の安値で損切り・高値更新後の陰線で決済）・{tfj[tf]}・{sym}",
                   銘柄=sym, 時間足=tfj[tf], コストの前提=cost_txt,
                   メモ=f"1回平均{u.avgR:+.3f}R・勝率{u.win * 100:.0f}%・PF{u.PF:.2f}。安定度 前半{u.s_f:.2f}/後半{u.s_b:.2f}{pre}。"
                        f"同じ決済で入りだけずらした100通りの中で{u.pct_s:.0f}%の位置。", **m)
    cands = {"A": ("4h", (1, "strong", "follow_L", 1, "none", "opp2")), "B": ("4h", (1, "strong", "follow_L", 1, "atr1", "opp2")),
             "C": ("4h", (2, "plain", "follow_L", 1, "prev", "opp2")), "E": ("1d", (2, "plain", "follow_S", 1, "prev", "trail"))}
    names = {k: [n for n in CANDS if n.startswith(k + " ")][0] for k in cands}
    for k, (tf, cfg) in cands.items():
        gs = {}
        for sym in SYMS:
            g, tpy = series(sym, tf, cfg)
            gs[sym] = (g, tpy)
            if k == "B":
                r = D[(D.name == names[k]) & (D.sym == sym)].iloc[0]
                m = metrics_row(g, tpy)
                pre = f"、2018〜2020は{r.s_pre:.2f}" if r.s_pre == r.s_pre else ""
                record(グループ=grp, 計画ID="C2-B", 名前=f"{names[k][2:]}（200本平均より上だけ）・{sym}", 銘柄=sym, 時間足="4時間足",
                       コストの前提=cost_txt,
                       メモ=f"安定度 前半{r.s_f:.2f}/後半{r.s_b:.2f}{pre}。200本平均はそのまま形だけずらした100通りの中で{r.null_pct:.0f}%の位置"
                            f"（形なしで入ると{r.only_filter_s:.2f}）。コスト2倍で{r.cost2_s:.2f}。4時間足の区切りを1・2・3時間ずらすと"
                            f"{r.off1h:.2f}/{r.off2h:.2f}/{r.off3h:.2f}。近い設定で前後半ともプラス{r.nb_both:.0f}%。", **m)
        g3 = sum(v[0] for v in gs.values())
        tpy3 = sum(v[1] for v in gs.values())
        m = metrics_row(g3, tpy3)
        c, base, eq, (bst, w) = pf12_mix(g3)
        sub = D[D.name == names[k]]
        offtxt = (f"Vantage の区切り（UTC+2・+3）に近い2h・1hずらしでは各銘柄{sub.off2h.min():.2f}〜{sub.off2h.max():.2f}・"
                  f"{sub.off1h.min():.2f}〜{sub.off1h.max():.2f}。" if tf == "4h" else
                  f"日足の区切りを2h・3hずらすと各銘柄{sub.off2h.min():.2f}〜{sub.off2h.max():.2f}・{sub.off3h.min():.2f}〜{sub.off3h.max():.2f}。")
        record(グループ=grp, 計画ID=f"C2-{k}", 名前=f"{names[k][2:]}（3銘柄の合計）", 銘柄="BTC・ETH・SOL",
               時間足={"4h": "4時間足", "1d": "日足"}[tf], コストの前提=cost_txt, **{"1回の量": "1銘柄ごとにATR1本分＝資金の0.5%（3銘柄で最大1.5%）"},
               メモ=f"銘柄ごとの安定度 {'/'.join(f'{v:.2f}' for v in sub.s_all)}（BTC/ETH/SOL）。{offtxt}"
                    f"12個との月の相関{c:+.2f}。同じ大きさで足すと安定度{base:.2f}→{eq:.2f}、いちばん良い割合（{w:.2f}倍）でも{bst:.2f}。", **m)
        print(k, {kk: m[kk] for kk in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "前半の年平均%", "後半の年平均%", "年の取引回数")},
              f"相関{c:+.2f} 足すと{base:.2f}→{eq:.2f} 最良{bst:.2f}(w={w:.2f})")
    # Vantage の区切りに近い4時間足（2hずらし）で B を3銘柄合計
    g3 = sum(series(sym, "4h", cands["B"][1], "2h")[0] for sym in SYMS)
    m = metrics_row(g3)
    print("B（2hずらしの4時間足）", {kk: m[kk] for kk in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "前半の年平均%", "後半の年平均%")})


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "user"
    {"user": user, "grid": grid, "analyze": analyze, "deep": deep, "record": record_rows}[mode]()
