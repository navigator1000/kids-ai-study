#!/usr/bin/env python3
"""BTCが大きく動く前触れ 第1回（「大きく動きそうな時」の通知を作るための検証）。

「大きく動いた」：1時間足の終わり（判定の時刻）から24時間以内に、今の値段から上下どちらかに、ふだんの2倍以上動いた時。
  ふだん＝過去30日の「24時間以内の動き（今の値段から上下の大きい方）」の中央値（判定の時刻までに終わった分だけ）。
  3倍以上を「特大」とし、参考に「5%以上」も見る。
前触れ：判定の時刻までにわかることだけで作る（値動きの縮み・DVOL・建玉・資金調達率・ロング・ショート比率・発表の前・
  オプションの満期・組み合わせ）。「下から1割」などは、その時までの過去1年の中での順位。
合図：前触れが出たら1回送り、24時間は同じ合図を送らない。
物差し：
  当たり＝合図のあと24時間以内に大きく動いた割合。
  ふだん＝合図と同じ月のランダムな時刻（合図と同じ数）の当たりを1,000回出した平均（その頃の相場の荒さをそろえる）。
  倍率＝当たり÷ふだん。上位％＝ランダムな1,000回のうち、当たりが合図と同じか上だった割合（小さいほど偶然では説明しにくい）。
  前触れの割合＝大きく動いた回（24時間以内に大きく動く時間が続いたひとかたまり）のうち、合図が出ていた割合。
  前半（2021〜2023年）で選び、後半（2024年〜2026年11月）で確かめる。値動きだけの前触れは2018〜2020年でも見る。
結果は project/research/big_move_results.csv（グループ「大きな動きの前触れ第1回」）。
使い方: python3 -I project/tools/bm1_lab.py <キャッシュ>
"""
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fomc_dates as FD  # noqa: E402

GROUP = "大きな動きの前触れ第1回"
OUT = os.path.join(HERE, "..", "research", "big_move_results.csv")
HZ = 24                                   # 先を見る時間（時間）
YEAR = 24 * 365
END = pd.Timestamp("2026-11-25")
PERIODS = {"2018〜2020年": ("2018-01-01", "2021-01-01"), "前半": ("2021-01-01", "2024-01-01"), "後半": ("2024-01-01", "2026-11-25")}
DRAWS = 1000


# ---------------------------------------------------------------- データ
def hourly(cache):
    """BTCUSDT（Binance の現物）の5分足から1時間足。抜けた時間は前の終値で埋める。足の時刻は始まり（UTC）。"""
    df = pd.read_csv(os.path.join(cache, "BTC_5m.csv"), usecols=["t", "open", "high", "low", "close"], parse_dates=["t"], index_col="t")
    h = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h = h.reindex(pd.date_range(h.index[0], h.index[-1], freq="1h"))
    h["close"] = h["close"].ffill()
    for c in ("open", "high", "low"):
        h[c] = h[c].fillna(h["close"])
    return h[h.index >= "2017-01-01"]


def side_data(cache, idx):
    """DVOL・建玉・ロング・ショート比率・資金調達率を、1時間足の時刻（足の始まり）にそろえる。足の終わりまでにわかる値だけ。"""
    out = pd.DataFrame(index=idx)
    dv = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    out["dvol"] = dv.reindex(idx)                                        # その時間の足の終わりの値
    m = pd.read_csv(os.path.join(cache, "BTC_metrics.csv"), parse_dates=["time"]).set_index("time").sort_index()
    m = m[~m.index.duplicated()]
    mh = m.resample("1h").last()                                         # 足の中の最後（xx:55）の値
    out["oi"] = mh["sum_open_interest"].reindex(idx)
    out["ls"] = mh["count_long_short_ratio"].reindex(idx)
    out["top"] = mh["sum_toptrader_long_short_ratio"].reindex(idx)
    f = pd.read_csv(os.path.join(cache, "BTC_funding.csv"), parse_dates=["time"]).set_index("time")["rate"].sort_index()
    f3 = f.rolling(3).mean()
    # 判定の時刻（足の終わり）までに決まった資金調達率
    pos = np.searchsorted(f3.index.to_numpy(), (idx + pd.Timedelta(hours=1)).to_numpy(), side="right") - 1
    out["fund3"] = np.where(pos >= 0, f3.to_numpy()[np.clip(pos, 0, None)], np.nan)
    return out


def event_times():
    """FOMC の声明（米国東部時間14時）と CPI（8時30分）の時刻（UTC）。CPI の日は y3_lab.py の一覧。"""
    src = open(os.path.join(HERE, "y3_lab.py"), encoding="utf-8").read()
    cpi = re.search(r'CPI = """(.*?)"""', src, re.S).group(1).split()
    et = lambda d, hm: pd.Timestamp(f"{d} {hm}").tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)  # noqa: E731
    return {"FOMC": pd.DatetimeIndex([et(d, "14:00") for d in FD.FOMC]), "CPI": pd.DatetimeIndex([et(d, "08:30") for d in cpi])}


def expiries(idx):
    """Deribit の月末の満期（その月の最後の金曜の8時UTC）と、3・6・9・12月の満期。"""
    months = pd.period_range(idx[0], idx[-1] + pd.Timedelta(days=40), freq="M")
    ex, q = [], []
    for p in months:
        last = p.to_timestamp(how="end").normalize()
        fri = last - pd.Timedelta(days=(last.dayofweek - 4) % 7) + pd.Timedelta(hours=8)
        ex.append(fri)
        if p.month in (3, 6, 9, 12):
            q.append(fri)
    return pd.DatetimeIndex(ex), pd.DatetimeIndex(q)


# ---------------------------------------------------------------- 先の動き（答え）
def targets(h):
    C, H, L = h["close"].to_numpy(), h["high"].to_numpy(), h["low"].to_numpy()
    n = len(h)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    mh, ml = np.full(n, np.nan), np.full(n, np.nan)
    mh[:n - HZ] = sw(H[1:], HZ).max(axis=1)[:n - HZ]
    ml[:n - HZ] = sw(L[1:], HZ).min(axis=1)[:n - HZ]
    exc = pd.Series(np.maximum(mh / C - 1, 1 - ml / C) * 100, index=h.index)
    usual = exc.shift(HZ).rolling(24 * 30, min_periods=24 * 20).median()        # 判定の時刻までに終わった30日分
    ok = exc.notna() & usual.notna() & (h.index < END)
    return pd.DataFrame({"exc": exc, "usual": usual, "rel": exc / usual, "ok": ok})


# ---------------------------------------------------------------- 前触れ
def rank1y(s):
    """過去1年（その時を含む）の中での順位（0〜1）。半年分たまるまでは出さない。"""
    return s.rolling(YEAR, min_periods=YEAR // 2).rank(pct=True)


def features(h, side, ev, exp_m, exp_q):
    C, H, L = h["close"], h["high"], h["low"]
    F = pd.DataFrame(index=h.index)
    for k in (24, 72, 168):
        F[f"rng{k}"] = (H.rolling(k).max() - L.rolling(k).min()) / C * 100
        F[f"rk_rng{k}"] = rank1y(F[f"rng{k}"])
    prev = np.vstack([F["rng24"].shift(24 * j).to_numpy() for j in range(1, 7)])
    with np.errstate(all="ignore"):
        F["nr7"] = F["rng24"].to_numpy() < np.min(np.where(np.isnan(prev), np.inf, prev), axis=0)
    F["ret24"] = (C / C.shift(24) - 1) * 100
    lr = np.log(C).diff()
    F["rv7"] = lr.rolling(168).std() * np.sqrt(24 * 365) * 100
    F["dvol"] = side["dvol"]
    F["rk_dvol"] = rank1y(side["dvol"])
    F["ddv24"] = side["dvol"] - side["dvol"].shift(24)
    F["rk_ddv24"] = rank1y(F["ddv24"])
    F["ivrv"] = side["dvol"] / F["rv7"]
    F["rk_ivrv"] = rank1y(F["ivrv"])
    F["doi24"] = (side["oi"] / side["oi"].shift(24) - 1) * 100
    F["doi72"] = (side["oi"] / side["oi"].shift(72) - 1) * 100
    F["rk_doi24"] = rank1y(F["doi24"])
    F["rk_doi72"] = rank1y(F["doi72"])
    F["rk_fund"] = rank1y(side["fund3"])
    F["rk_ls"] = rank1y(side["ls"])
    F["rk_top"] = rank1y(side["top"])
    dec = h.index + pd.Timedelta(hours=1)                    # 判定の時刻（足の終わり）
    d = dec.to_numpy()

    def within(ts, a, b):
        """判定の時刻 t に、ts のどれかが (t+a, t+b] にあるか（時間）。"""
        x = np.sort(ts.to_numpy())
        lo = np.searchsorted(x, d + np.timedelta64(a, "h"), side="right")
        hi = np.searchsorted(x, d + np.timedelta64(b, "h"), side="right")
        return hi > lo
    F["ev_fomc"] = within(ev["FOMC"], 0, 24)
    F["ev_cpi"] = within(ev["CPI"], 0, 24)
    F["ev_any"] = F["ev_fomc"] | F["ev_cpi"]
    F["ev_known"] = (dec >= pd.Timestamp("2021-01-01")) & (dec < pd.Timestamp("2026-12-01"))   # 発表日の一覧がある期間
    F["exp_before"] = within(exp_m, 0, 24)
    F["expq_before"] = within(exp_q, 0, 24)
    F["exp_after"] = within(exp_m, -12, 0)
    F["dow"] = dec.dayofweek
    return F


def signals(F):
    """前触れの候補。値は (名前, 決まり, 合図の bool 配列, データが要る列)。"""
    lo, hi = 0.10, 0.90
    S = []

    def add(i, name, rule, cond, need):
        S.append((i, name, rule, cond.fillna(False).to_numpy() if hasattr(cond, "fillna") else cond, need))
    add("B01", "縮み（24時間）", "24時間の値幅が過去1年の下から1割", F.rk_rng24 <= lo, ["rk_rng24"])
    add("B02", "縮み（3日）", "3日の値幅が過去1年の下から1割", F.rk_rng72 <= lo, ["rk_rng72"])
    add("B03", "縮み（7日）", "7日の値幅が過去1年の下から1割", F.rk_rng168 <= lo, ["rk_rng168"])
    add("B04", "NR7（24時間）", "24時間の値幅が、その前の24時間ずつ6回分のどれよりも小さい", F.nr7, ["rng24"])
    add("B05", "縮み（7日・下から5%）", "7日の値幅が過去1年の下から5%", F.rk_rng168 <= 0.05, ["rk_rng168"])
    add("V01", "DVOLが高い", "DVOLが過去1年の上から1割", F.rk_dvol >= hi, ["rk_dvol"])
    add("V02", "DVOLが低い", "DVOLが過去1年の下から1割", F.rk_dvol <= lo, ["rk_dvol"])
    add("V03", "DVOLの上げ", "DVOLの24時間の上げが過去1年の上から1割", F.rk_ddv24 >= hi, ["rk_ddv24"])
    add("V04", "IV÷RVが高い", "DVOL÷過去7日の実際の値動き（年率）が過去1年の上から1割", F.rk_ivrv >= hi, ["rk_ivrv"])
    add("V05", "IV÷RVが低い", "DVOL÷過去7日の実際の値動きが過去1年の下から1割", F.rk_ivrv <= lo, ["rk_ivrv"])
    add("O01", "建玉の急な増え（24時間）", "建玉（BTCの枚数）の24時間の増え方が過去1年の上から1割", F.rk_doi24 >= hi, ["rk_doi24"])
    add("O02", "建玉の急な増え（3日）", "建玉の3日の増え方が過去1年の上から1割", F.rk_doi72 >= hi, ["rk_doi72"])
    add("O03", "資金調達率が極端", "直近3回の資金調達率が過去1年の上下5%", (F.rk_fund >= 0.95) | (F.rk_fund <= 0.05), ["rk_fund"])
    add("O04", "ロング・ショート比率が極端", "全体の口座のロング÷ショートが過去1年の上下5%", (F.rk_ls >= 0.95) | (F.rk_ls <= 0.05), ["rk_ls"])
    add("O05", "上位トレーダーの比率が極端", "上位トレーダーの建玉のロング÷ショートが過去1年の上下5%", (F.rk_top >= 0.95) | (F.rk_top <= 0.05), ["rk_top"])
    add("E01", "FOMCの前", "24時間以内にFOMCの声明", F.ev_fomc, ["ev_known"])
    add("E02", "CPIの前", "24時間以内にCPIの発表", F.ev_cpi, ["ev_known"])
    add("E03", "FOMCかCPIの前", "24時間以内にFOMCの声明かCPIの発表", F.ev_any, ["ev_known"])
    add("E04", "月末のオプションの満期の前", "24時間以内にDeribitの月末の満期（最後の金曜の8時UTC）", F.exp_before, [])
    add("E05", "四半期の満期の前", "24時間以内に3・6・9・12月の満期", F.expq_before, [])
    add("E06", "月末の満期の後", "月末の満期から12時間以内", F.exp_after, [])
    add("K01", "もう動いている（くらべ用）", "24時間の値幅が過去1年の上から1割", F.rk_rng24 >= hi, ["rk_rng24"])
    add("C01", "縮み＋DVOLの上げ", "24時間の値幅が下から2割で、DVOLの24時間の上げが上から2割", (F.rk_rng24 <= 0.2) & (F.rk_ddv24 >= 0.8), ["rk_rng24", "rk_ddv24"])
    add("C02", "縮み＋建玉の増え", "3日の値幅が下から2割で、建玉の3日の増え方が上から2割", (F.rk_rng72 <= 0.2) & (F.rk_doi72 >= 0.8), ["rk_rng72", "rk_doi72"])
    add("C03", "縮み＋発表の前", "24時間の値幅が下から3割で、24時間以内にFOMCかCPI", (F.rk_rng24 <= 0.3) & F.ev_any, ["rk_rng24", "ev_known"])
    add("C04", "縮み＋IV÷RVが高い", "7日の値幅が下から2割で、IV÷RVが上から2割", (F.rk_rng168 <= 0.2) & (F.rk_ivrv >= 0.8), ["rk_rng168", "rk_ivrv"])
    add("C05", "縮み＋DVOLが低い", "7日の値幅が下から2割で、DVOLが下から2割（嵐の前の静けさ）", (F.rk_rng168 <= 0.2) & (F.rk_dvol <= 0.2), ["rk_rng168", "rk_dvol"])
    return S


# ---------------------------------------------------------------- 物差し
def fire(sig, ok):
    """合図：前触れが出た時刻。前の合図から24時間たつまでは出さない。"""
    out, last = [], -10 ** 9
    for i in np.flatnonzero(sig & ok):
        if i - last >= HZ:
            out.append(i)
            last = i
    return np.array(out, dtype=int)


def month_pools(idx, ok):
    m = (idx.year * 12 + idx.month).to_numpy()
    pools = {}
    for k in np.unique(m):
        pools[k] = np.flatnonzero((m == k) & ok)
    return m, pools


def evaluate(al, T, m, pools, rng):
    """合図 al（足の番号）の当たりと、同じ月のランダムな時刻との比べ。"""
    out = {}
    if len(al) == 0:
        return None
    big2 = (T["rel"] >= 2).to_numpy()
    big3 = (T["rel"] >= 3).to_numpy()
    abs5 = (T["exc"] >= 5).to_numpy()
    exc = T["exc"].to_numpy()
    mk = m[al]
    sizes = np.array([len(pools[k]) for k in mk])
    keep = sizes > 0
    al, mk, sizes = al[keep], mk[keep], sizes[keep]
    r = rng.random((DRAWS, len(al)))
    pick = np.empty((DRAWS, len(al)), dtype=int)
    for j, k in enumerate(mk):
        pick[:, j] = pools[k][(r[:, j] * sizes[j]).astype(int)]
    for name, y in (("大", big2), ("特大", big3), ("5%", abs5)):
        hit = y[al].mean()
        rnd = y[pick].mean(axis=1)
        out[name] = (hit, rnd.mean(), (rnd >= hit).mean())
    out["動き"] = (exc[al].mean(), exc[pick].mean())
    out["n"] = len(al)
    return out


def coverage(al, T, lo, hi):
    """大きく動いた回（24時間以内に大きく動く時間が続いたひとかたまり）のうち、合図が出ていた割合。"""
    big = ((T["rel"] >= 2) & T["ok"]).to_numpy()
    idx = np.arange(len(big))
    inside = (idx >= lo) & (idx < hi)
    b = big & inside
    start = np.flatnonzero(b & ~np.r_[False, b[:-1]])
    end = np.flatnonzero(b & ~np.r_[b[1:], False])
    if len(start) == 0:
        return np.nan, 0
    a = np.zeros(len(big) + 1, dtype=int)
    a[al] = 1
    cs = np.r_[0, np.cumsum(a)]
    got = cs[end + 1] - cs[start] > 0
    return got.mean(), len(start)


def save(rows):
    cols = ["記録日", "グループ", "ID", "名前", "決まり", "期間", "合図の回数", "1か月の合図", "当たり（大）%", "ふだん（大）%", "倍率（大）",
            "上位%（大）", "当たり（特大）%", "ふだん（特大）%", "倍率（特大）", "当たり（5%以上）%", "ふだん（5%以上）%", "24時間の動きの平均%",
            "ふだんの動きの平均%", "前触れの割合%", "メモ"]
    new = pd.DataFrame(rows, columns=cols)
    if os.path.exists(OUT):
        old = pd.read_csv(OUT)
        old = old[~((old["グループ"] == GROUP) & old["ID"].isin(new["ID"]))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(OUT, index=False, encoding="utf-8")


def main(cache):
    h = hourly(cache)
    side = side_data(cache, h.index)
    ev = event_times()
    exp_m, exp_q = expiries(h.index)
    T = targets(h)
    F = features(h, side, ev, exp_m, exp_q)
    S = signals(F)
    ok = T["ok"].to_numpy()
    m, pools = month_pools(h.index, ok)
    rng = np.random.default_rng(7)
    rows, today = [], date.today().isoformat()
    print("BTC：24時間以内に、ふだん（過去30日の中央値）の2倍以上動いた割合（大）・3倍以上（特大）・5%以上")
    for p, (a, b) in PERIODS.items():
        w = ok & (h.index >= a) & (h.index < b)
        print(f"  {p}：大{(T.rel[w] >= 2).mean() * 100:.1f}%・特大{(T.rel[w] >= 3).mean() * 100:.1f}%・5%以上{(T.exc[w] >= 5).mean() * 100:.1f}%"
              f"・ふだんの動き（中央値の平均）{T.usual[w].mean():.2f}%")
    print("\n  ID   名前                         期間          回数  月  当たり(大) ふだん 倍率  上位%  特大の倍率  5%以上(合図/ふだん)  前触れの割合")
    for sid, name, rule, sig, need in S:
        avail = np.ones(len(h), dtype=bool)
        for c in need:
            avail &= F[c].notna().to_numpy() & (F[c].to_numpy() != False) if c == "ev_known" else F[c].notna().to_numpy()  # noqa: E712
        for p, (a, b) in PERIODS.items():
            w = ok & avail & np.asarray(h.index >= a) & np.asarray(h.index < b)
            if w.sum() < 24 * 200:
                continue
            al = fire(sig & w, w)
            res = evaluate(al, T, m, pools, rng)
            if res is None or res["n"] < 5:
                continue
            months = w.sum() / (24 * 30.4)
            lo_i, hi_i = np.flatnonzero(w)[[0, -1]]
            cov, nb = coverage(al, T, lo_i, hi_i + 1)
            h2, r2, p2 = res["大"]
            h3, r3, _ = res["特大"]
            h5, r5, _ = res["5%"]
            print(f"  {sid}  {name:24s} {p:10s} {res['n']:5d} {res['n'] / months:4.1f}  {h2 * 100:6.1f}%  {r2 * 100:5.1f}% {h2 / r2:4.2f} {p2 * 100:5.1f}"
                  f"   {h3 / r3 if r3 else np.nan:5.2f}   {h5 * 100:5.1f}/{r5 * 100:4.1f}%   {cov * 100:5.1f}%（{nb}回）")
            rows.append([today, GROUP, sid, name, rule, p, res["n"], round(res["n"] / months, 2), round(h2 * 100, 1), round(r2 * 100, 1),
                         round(h2 / r2, 2), round(p2 * 100, 1), round(h3 * 100, 1), round(r3 * 100, 1), round(h3 / r3, 2) if r3 else "",
                         round(h5 * 100, 1), round(r5 * 100, 1), round(res["動き"][0], 2), round(res["動き"][1], 2), round(cov * 100, 1), ""])
    save(rows)
    return h, T, F, S


if __name__ == "__main__":
    main(sys.argv[1])
