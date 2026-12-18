"""少ない資金で大きく勝つ手法の検証（2026-12-17、計画書 research/big_win.md）。

第1部：ランキングで★になった手法（選ぶ数1か3の12個）の取引の一覧に、量を大きくした複利をかけ、
10万円から1年で10倍（100万円）に届く割合・なくなる（1万円を割る）割合を数える。
第3部：取引所の間の価格差（Binance とコインベースの1分足）を測る。

使い方：
  python3 -I -W ignore project/tools/bw_lab.py <cache> fetch          データを新しいフォルダ <cache> に取る
  python3 -I -W ignore project/tools/bw_lab.py <cache> trades <形>     形＝RB・TWO・S1W・S1F（1つの形ごとに別に動かす。
                                                                       ラボを読み込むと s1_lab.base が差し替わるため）
  python3 -I -W ignore project/tools/bw_lab.py <cache> sim            量を変えた複利の計算と★の判定
  python3 -I -W ignore project/tools/bw_lab.py <cache> gap            価格差を測る
  python3 -I -W ignore project/tools/bw_lab.py - report               別枠のランキング（research/big_win/ranking.csv・dash_bigwin.json・ranking_table.md）
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import marketdata as MD  # noqa: E402
import rank_lab as RK  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "big_win")
IDS = ("RB-BE-1", "RB2-ETH-1", "RB2-ETH-3", "RB2-BE-1", "RB2-BE-3", "S1W2-ETH-3", "S1W2-BE-1", "S1W2-BE-3",
       "S1W-BE-1", "S1W-BE-3", "S1F-BE-1", "S1F-BE-3")
COINS = ("BTC", "ETH")
START, TARGET, RUIN = 100_000, 10.0, 0.1
RS = (1, 2, 3, 5, 7.5, 10, 15, 20, 30, 40, 50, 75)   # 1R で資金の何%
DAYS, BLOCK, NPATH, NNULL, NINNER = 365, 20, 4000, 200, 1000
HALF = {"前半": ("2019-01-01", "2022-12-31"), "後半": ("2023-01-01", "2026-11-30")}
CAL = pd.date_range("2019-01-01", "2026-11-30", freq="D")
MARGIN = 0.002   # BTC・ETH の証拠金（500倍）
COST = RK.COST["見た値"]


# ---------------------------------------------------------------- データ
def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    t0 = time.time()
    for a in COINS:
        p = os.path.join(cache, f"{a}.csv")
        if not os.path.exists(p):
            MD.binance_klines(f"{a}USDT", "1d", "2017-08-01").to_csv(p)
        p = os.path.join(cache, f"{a}_15m.csv")
        if not os.path.exists(p):
            d = MD.binance_klines_fast(f"{a}USDT", "15m", "2017-08-01", "2026-12-01")
            d[["open", "high", "low", "close"]].to_csv(p)
        print(a, f"{time.time() - t0:.0f}秒", flush=True)
    p = os.path.join(cache, "USDJPY.csv")
    if not os.path.exists(p):
        MD.yahoo_daily("JPY=X")[["close"]].to_csv(p)


# ---------------------------------------------------------------- 取引の一覧（ランキングと同じ計算で作り直す）
def save(t1, t2, mid):
    T1, T2 = pd.concat(t1, ignore_index=True), pd.concat(t2, ignore_index=True)
    assert len(T1) == len(T2) and (T1.d.values == T2.d.values).all() and (T1.coin.values == T2.coin.values).all()
    T = pd.DataFrame(dict(d=pd.to_datetime(T1.d).dt.strftime("%Y-%m-%d"), coin=T1.coin, w=T1.w, R=T1.R, w2=T2.w, R2=T2.R))
    os.makedirs(OUT, exist_ok=True)
    T.round(6).to_csv(os.path.join(OUT, f"trades_{mid}.csv"), index=False)
    mon = (T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.to_period("M")).sum().reindex(RK.LONG, fill_value=0.0)
    E = pd.read_csv(os.path.join(RK.OUT, "entries.csv"))
    ref = E[(E.id == mid) & (E["コスト"] == "見た値")]["2019年から"]
    print(mid, len(T), "取引・2019年から", round(RK.stab(mon), 4), "（ランキング", round(float(ref.iloc[0]), 4) if len(ref) else "なし", "）",
          "最初", T.d.min(), flush=True)


def years(pk):
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        yield y0, y0 + pd.DateOffset(years=1), top


def tr_rb(cache):
    import vb_lab as VB
    import wf_lab as WL
    F = {a: VB.feats(VB.load(cache, a)) for a in COINS}
    ST = VB.settings()
    R = sum(np.array([VB.one(F[a], st, COST[a])[0] for st in ST]) for a in COINS)
    _, pk = WL.walk(R, 1)
    t1, t2 = [], []
    for y0, y1, top in years(pk):
        for t in top:
            for a in COINS:
                idx = F[a]["idx"]
                for m, lst in ((1, t1), (2, t2)):
                    r, hit = VB.rday(F[a], ST[t], m * COST[a])
                    sel = np.asarray(hit & (idx >= y0) & (idx < y1))
                    lst.append(pd.DataFrame(dict(d=idx[sel], R=r[sel], w=1.0 / len(top), coin=a)))
    save(t1, t2, "RB-BE-1")


def tr_two(cache):
    import prep_lab as P
    import two_lab as TL
    c2 = {a: 2 * v for a, v in COST.items()}
    want = {("RB", "ETHだけ"): (1, 3), ("RB", "BTCとETH"): (1, 3), ("S1W", "ETHだけ"): (3,), ("S1W", "BTCとETH"): (1, 3)}
    for (fam, sn), ks in want.items():
        t0 = time.time()
        coins = TL.SETS[sn]
        ST = P.family(fam, len(coins))
        S = {h: TL.Session(cache, coins, h, ST, COST) for h in (0, 12)}
        for K in ks:
            W = {h: S[h].walk(K) for h in S}
            t1 = S[0].trades(W[0][2], 0.5, COST) + S[12].trades(W[12][2], 0.5, COST)
            t2 = S[0].trades(W[0][2], 0.5, c2) + S[12].trades(W[12][2], 0.5, c2)
            save(t1, t2, f"{fam}2-{dict(ETHだけ='ETH', BTCとETH='BE')[sn]}-{K}")
        print(fam, sn, f"{time.time() - t0:.0f}秒", flush=True)


def tr_s1(cache, fill):
    import wf_lab as WL
    c2 = {a: 2 * v for a, v in COST.items()}
    if fill:
        import fill_lab as FL
        L, P = FL.L, FL.P
        F, DR, cal, _ = FL.setup(cache)
        ST = [st + (c, "なし") for st in P.family("S1W", 2) for c in ("なし", "21時", "1時", "5時")]
    else:
        import s1_lab as L
        F = L.load(cache)
        DR = L.dirs(F)
        cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
        ST = L.settings("BTCとETH")
    R = np.array([L.monthly(F, L.setting_parts(F, COINS, st, COST, DR, cal)) for st in ST])
    for K in (1, 3):
        _, pk = WL.walk(R, K)
        t1, t2 = [], []
        for y0, y1, top in years(pk):
            for t in top:
                t1 += L.trades(F, L.setting_parts(F, COINS, ST[t], COST, DR, cal), y0, y1, 1.0 / len(top))
                t2 += L.trades(F, L.setting_parts(F, COINS, ST[t], c2, DR, cal), y0, y1, 1.0 / len(top))
        save(t1, t2, f"{'S1F' if fill else 'S1W'}-BE-{K}")


# ---------------------------------------------------------------- 複利の計算
def market(cache):
    """日ごと・銘柄ごとの「0.01ロットで1R動いた時の円」と「0.01ロットの証拠金（円）」。"""
    import vb_lab as VB
    fx = pd.read_csv(os.path.join(cache, "USDJPY.csv"), index_col=0, parse_dates=True)["close"]
    fx = fx.reindex(pd.date_range(fx.index[0], CAL[-1], freq="D")).ffill().shift(1).reindex(CAL)   # 前日のドル円
    U, MG = np.zeros((len(CAL), 2)), np.zeros((len(CAL), 2))
    for j, a in enumerate(COINS):
        f = VB.feats(VB.load(cache, a))
        s = pd.DataFrame(dict(atr=f["atr"], o=f["o"]), index=f["idx"]).reindex(CAL).ffill()
        U[:, j] = s.atr.to_numpy() * 0.01 * RK.LOT[a] * fx.to_numpy()
        MG[:, j] = s.o.to_numpy() * 0.01 * RK.LOT[a] * fx.to_numpy() * MARGIN
    assert np.isfinite(U).all() and np.isfinite(MG).all()
    return U, MG


def panel(T, rc="R", wc="w"):
    """取引の一覧を、日×銘柄の「重みの合計 W・取引の数 N・重み×R の合計 RW」にまとめる。"""
    j = CAL.get_indexer(pd.to_datetime(T.d))
    ok = j >= 0
    c = T.coin.map({a: i for i, a in enumerate(COINS)}).to_numpy()[ok]
    j = j[ok]
    W, N, RW = (np.zeros((len(CAL), 2)) for _ in range(3))
    np.add.at(W, (j, c), T[wc].to_numpy()[ok])
    np.add.at(N, (j, c), 1.0)
    np.add.at(RW, (j, c), (T[wc] * T[rc]).to_numpy()[ok])
    return W, N, RW


def simulate(paths, W, N, RW, U, MG, r, start=START):
    """paths：(本数, 日数) の CAL の番号。毎日その日の資金で量を決め、10倍でやめ、1割を割ったらやめる。"""
    P = paths.shape[0]
    E = np.full(P, float(start))
    alive = np.ones(P, bool)
    h10, h3, ruin = (np.zeros(P, bool) for _ in range(3))
    rr = r / 100.0
    for t in range(paths.shape[1]):
        j = paths[:, t]
        pnl = np.zeros(P)
        for c in range(2):
            w = W[j, c]
            on = alive & (w > 0)
            if not on.any():
                continue
            u = U[j, c]
            units = np.maximum(np.floor(rr * E * w / u), N[j, c])          # 0.01ロットの数（1つの取引は最小0.01ロット）
            units = np.minimum(units, np.floor(E / (2 * MG[j, c])))        # 証拠金の合計が資金を超えない
            pnl += np.where(on, units * u * RW[j, c] / np.where(w > 0, w, 1.0), 0.0)
        E = np.where(alive, np.maximum(E + pnl, 0.0), E)                   # ゼロカット
        h3 |= alive & (E >= 3 * start)
        n10 = alive & (E >= TARGET * start)
        nr = alive & ~n10 & (E < RUIN * start)
        h10 |= n10
        ruin |= nr
        alive &= ~(n10 | nr)
    return E, h10, h3, ruin


def span(half):
    s0, s1 = HALF[half]
    return CAL.get_loc(pd.Timestamp(s0)), CAL.get_loc(pd.Timestamp(s1)) + 1


def boot(lo, hi, P, rng, days=DAYS):
    nb = -(-days // BLOCK)
    st = rng.integers(lo, hi - BLOCK + 1, size=(P, nb))
    return (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(P, -1)[:, :days]


def real(half):
    s0, s1 = HALF[half]
    starts = pd.date_range(s0, pd.Timestamp(s1) - pd.Timedelta(days=DAYS - 1), freq="MS")
    return CAL.get_indexer(starts)[:, None] + np.arange(DAYS)[None, :]


def stats(res):
    E, h10, h3, ruin = res
    return {"10倍": 100 * h10.mean(), "3倍": 100 * h3.mean(), "なくなる": 100 * ruin.mean(), "中央値": float(np.median(E))}


def null_p10(W, N, RW, RW2, U, MG, r, half, seed):
    """期待値ゼロのニセ：銘柄ごとに、コストを引く前の平均の勝ちを引いて、平均のコストだけ払う形にする。"""
    lo, hi = span(half)
    sw = W[lo:hi].sum(axis=0)
    m = RW[lo:hi].sum(axis=0) / np.where(sw > 0, sw, 1)                   # 1重みあたりの平均（コスト込み）
    cbar = (RW - RW2)[lo:hi].sum(axis=0) / np.where(sw > 0, sw, 1)        # 1重みあたりの平均のコスト
    RW0 = RW - (m + cbar)[None, :] * W                                     # 平均は −コスト になる
    rng = np.random.default_rng(seed)
    L = hi - lo
    out = []
    for _ in range(NNULL):
        H = boot(lo, hi, 1, rng, L)[0]                                     # ありえた後半
        inner = boot(0, L, NINNER, rng)
        out.append(100 * simulate(H[inner], W, N, RW0, U, MG, r)[1].mean())
    return np.array(out)


def sim(cache):
    U, MG = market(cache)
    grid, res = [], []
    for mid in IDS:
        t0 = time.time()
        T = pd.read_csv(os.path.join(OUT, f"trades_{mid}.csv"))
        W, N, RW = panel(T)
        W2, N2, RW2 = panel(T, "R2", "w2")
        P = {h: boot(*span(h), NPATH, np.random.default_rng(zlib.crc32(f"bw{mid}{h}".encode()))) for h in HALF}
        for h in HALF:
            for r in RS:
                s = stats(simulate(P[h], W, N, RW, U, MG, r))
                q = simulate(real(h), W, N, RW, U, MG, r)
                grid.append(dict(id=mid, 期間=h, 量=r, **s, 本物の1年=q[1].size, 本物で10倍=int(q[1].sum()),
                                 本物で3倍=int(q[2].sum()), 本物でなくなる=int(q[3].sum()), 本物の中央値=float(np.median(q[0]))))
        G = pd.DataFrame([g for g in grid if g["id"] == mid])
        g1 = G[G["期間"] == "前半"]
        rs = float(g1[g1["10倍"] >= g1["10倍"].max() - 0.5]["量"].min())
        b = G[(G["期間"] == "後半") & (G["量"] == rs)].iloc[0]
        a = G[(G["期間"] == "前半") & (G["量"] == rs)].iloc[0]
        d2 = stats(simulate(P["後半"], W2, N2, RW2, U, MG, rs))
        s3 = stats(simulate(P["後半"], W, N, RW, U, MG, rs, start=30_000))
        nl = null_p10(W, N, RW, RW2, U, MG, rs, "後半", zlib.crc32(f"bwnull{mid}".encode()))
        lo, hi = span("後半")
        mon = (T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.to_period("M")).sum()
        mon = mon.reindex(pd.period_range(CAL[lo], CAL[hi - 1], freq="M"), fill_value=0.0)
        row = dict(id=mid, 選んだ量=rs, 前半_10倍=a["10倍"], 前半_なくなる=a["なくなる"], 後半_10倍=b["10倍"], 後半_3倍=b["3倍"],
                   後半_なくなる=b["なくなる"], 後半_中央値=b["中央値"], 後半_本物の1年=int(b["本物の1年"]), 後半_本物で10倍=int(b["本物で10倍"]),
                   後半_本物でなくなる=int(b["本物でなくなる"]), コスト2倍_10倍=d2["10倍"], コスト2倍_なくなる=d2["なくなる"],
                   ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                   万円3から_10倍=s3["10倍"], 万円3から_なくなる=s3["なくなる"], 後半の安定度=RK.stab(mon.to_numpy()),
                   後半の1日の取引=float(N[lo:hi].sum() / (hi - lo)))
        ok = row["後半_10倍"] >= 15 and row["コスト2倍_10倍"] > 10 and row["後半_10倍"] > row["ニセの95点"]
        row["判定"] = "★" if ok else ("△" if row["後半_10倍"] > 10 else "×")
        res.append(row)
        print(mid, "量", rs, "後半10倍", round(row["後半_10倍"], 1), "なくなる", round(row["後半_なくなる"], 1), "ニセ95", round(row["ニセの95点"], 1),
              row["判定"], f"{time.time() - t0:.0f}秒", flush=True)
    pd.DataFrame(grid).round(3).to_csv(os.path.join(OUT, "grid.csv"), index=False)
    D = pd.DataFrame(res).sort_values("後半_10倍", ascending=False)
    D.round(3).to_csv(os.path.join(OUT, "result.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D.round(2).to_string(index=False))


# ---------------------------------------------------------------- 価格差（第3部）
def cb_1m(pid, start, end):
    rows, t = [], start
    while t < end:
        t2 = min(t + pd.Timedelta(minutes=299), end)
        rows += MD._get(f"https://api.exchange.coinbase.com/products/{pid}/candles?granularity=60"
                        f"&start={t.strftime('%Y-%m-%dT%H:%M:%SZ')}&end={t2.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        t = t2 + pd.Timedelta(minutes=1)
        time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"]).drop_duplicates("t")
    return pd.Series(df.close.to_numpy(float), index=pd.to_datetime(df.t, unit="s")).sort_index()


def gap(cache):
    os.makedirs(cache, exist_ok=True)
    start, end = pd.Timestamp("2026-12-02 00:00"), pd.Timestamp("2026-12-16 00:00")
    p = os.path.join(cache, "USDT-USD_1m.csv")
    if not os.path.exists(p):
        cb_1m("USDT-USD", start, end).rename("close").to_csv(p)
    usdt = pd.read_csv(p, index_col=0, parse_dates=True)["close"]
    rows = []
    for a in COINS:
        p1, p2 = os.path.join(cache, f"{a}_binance_1m.csv"), os.path.join(cache, f"{a}-USD_1m.csv")
        if not os.path.exists(p1):
            MD.binance_klines_fast(f"{a}USDT", "1m", str(start), str(end))[["close"]].to_csv(p1)
        if not os.path.exists(p2):
            cb_1m(f"{a}-USD", start, end).rename("close").to_csv(p2)
        bn = pd.read_csv(p1, index_col=0, parse_dates=True)["close"]
        cb = pd.read_csv(p2, index_col=0, parse_dates=True)["close"]
        df = pd.concat(dict(bn=bn, cb=cb, u=usdt.reindex(bn.index).ffill()), axis=1).dropna()
        g = 100 * (df.cb / (df.bn * df.u) - 1)
        ag = g.abs()
        rows.append({"銘柄": a, "そろった1分": len(g), "差の中央値%": g.median(), "差の大きさの中央値%": ag.median(), "99%点%": ag.quantile(0.99),
                     "いちばん大きい差%": ag.max(), **{f"{x}%を超えた割合%": 100 * float((ag > x).mean()) for x in (0.1, 0.2, 0.5, 1.0)}})
    D = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    D.round(4).to_csv(os.path.join(OUT, "gap.csv"), index=False)
    print(D.round(4).to_string(index=False))


# ---------------------------------------------------------------- 別枠のランキング（大勝ちランキング）
REFS = [
    dict(key="ref-zero", 名前="期待値ゼロの賭け（どんな量でも）",
         メモ="10倍に届くのは多くて10回に1回（1万円を割ったらやめる決まりなら9.1%）。同じ量のニセ（コストあり・1年）では平均1.5〜2.7%"),
    dict(key="ref-max", 名前="上限の500倍まで張る",
         メモ="ETH の売り買いの差（往復0.171%）だけで資金の約85%が消える。1R（ETH の値段の約4.5%）逆に動けば一度でなくなる"),
    dict(key="ref-mg", 名前="ナンピン・マーチンゲール（2026-11-20 の検証）",
         メモ="1回の勝ちは資金の0.06〜0.08%、1回の負けは3.8〜8.5%。ETH の定番の形は年−11.4%で口座が1回飛んだ。小さく勝って大きく負ける形"),
    dict(key="ref-arb", 名前="取引所の間の価格差（Binance とコインベース）",
         メモ="2026年12月2〜16日の1分足で、差が0.2%を超えたのは BTC 6分・ETH 3分（2万160分のうち）。手数料を両側で払うだけで0.2%以上かかる"),
]
NUMS = ("量", "10倍", "なくなる", "3倍", "中央値", "コスト2倍_10倍", "コスト2倍_なくなる", "ニセの95点", "ニセの平均", "万円3_10倍", "万円3_なくなる", "前半_10倍")


def report():
    import json
    D = pd.read_csv(os.path.join(OUT, "result.csv")).sort_values("後半_10倍", ascending=False, kind="stable").reset_index(drop=True)
    E = pd.read_csv(os.path.join(RK.OUT, "entries.csv"))
    E = E[E["コスト"] == "見た値"].set_index("id")
    rows = []
    for i, r in D.iterrows():
        rows.append({"key": r.id, "順位": str(i + 1), "判定": r["判定"], "id": r.id, "名前": E.at[r.id, "名前"], "銘柄": E.at[r.id, "銘柄"],
                     "量": r["選んだ量"], "10倍": r["後半_10倍"], "なくなる": r["後半_なくなる"], "3倍": r["後半_3倍"], "中央値": r["後半_中央値"] / 1e4,
                     "コスト2倍_10倍": r["コスト2倍_10倍"], "コスト2倍_なくなる": r["コスト2倍_なくなる"], "ニセの95点": r["ニセの95点"],
                     "ニセの平均": r["ニセの平均"], "本物": f"{r['後半_本物で10倍']}本・{r['後半_本物でなくなる']}本", "万円3_10倍": r["万円3から_10倍"],
                     "万円3_なくなる": r["万円3から_なくなる"], "前半_10倍": r["前半_10倍"], "メモ": f"{r.id}・{E.at[r.id, '銘柄']}"})
    for x in REFS:
        rows.append({"順位": "参考", "判定": "参考", "id": x["key"], "銘柄": "", "本物": None, **{k: None for k in NUMS}, **x})
    for x in rows:
        for k in NUMS:
            x[k] = None if x[k] is None or pd.isna(x[k]) else round(float(x[k]) + 1e-9, 1)   # 小数1けた（5は切り上げ）
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "ranking.csv"), index=False)
    with open(os.path.join(OUT, "dash_bigwin.json"), "w") as f:
        json.dump(rows, f, ensure_ascii=False)
    f1 = lambda v: "—" if v is None else f"{v:.1f}"  # noqa: E731
    out = ["| 順位 | 判定 | 手法 | 量 | 10倍に届く | なくなる | 3倍に届く | 1年後の中央値 | コスト2倍（10倍・なくなる） | ニセの95点 | 本物の1年36本（10倍・なくなる） | 3万円から（10倍・なくなる） |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        if x["順位"] == "参考":
            out.append(f"| 参考 | — | {x['名前']} | — | — | — | — | — | — | — | — | {x['メモ']} |")
            continue
        q = x["量"]
        out.append(f"| {x['順位']} | {x['判定']} | {x['名前']}（{x['id']}） | {q:g}% | {f1(x['10倍'])}% | {f1(x['なくなる'])}% | {f1(x['3倍'])}% | "
                   f"{f1(x['中央値'])}万円 | {f1(x['コスト2倍_10倍'])}%・{f1(x['コスト2倍_なくなる'])}% | {f1(x['ニセの95点'])}% | {x['本物']} | "
                   f"{f1(x['万円3_10倍'])}%・{f1(x['万円3_なくなる'])}% |")
    with open(os.path.join(OUT, "ranking_table.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    cache, cmd = sys.argv[1], sys.argv[2]
    if cmd == "fetch":
        fetch(cache)
    elif cmd == "trades":
        {"RB": tr_rb, "TWO": tr_two, "S1W": lambda c: tr_s1(c, False), "S1F": lambda c: tr_s1(c, True)}[sys.argv[3]](cache)
    elif cmd == "sim":
        sim(cache)
    elif cmd == "gap":
        gap(cache)
    elif cmd == "report":
        report()
