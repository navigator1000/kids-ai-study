"""予想の確率で量を変える手法 第2部の確かめ（2026-12-19、計画書 research/conf_size2_check.md）。

使う候補（RB2-BE-1×P5・S1W2-BE-1×P5）を、Vantage の仕様どおりの費用（vs_lab.py と同じ5つの組）と、
コインベースの値段（cb_lab.py と同じ A・B・C）で流し直す。P5 の量：前の20日のうち上がった日が11日以上なら買い1.5倍・売り0.5倍、
9日以下なら買い0.5倍・売り1.5倍、10日なら1倍。

使い方：python3 -I -W ignore project/tools/cs2v_lab.py <cache_bw> run
       python3 -I -W ignore project/tools/cs2v_lab.py <cache_bw> precise   後から足した確かめ（判定は変えない）：「仕様どおり」の A と C で、
         量を入れ替えたニセを2,000本に増やし、本物以上になった割合を数える（precise.csv）
  <cache_bw> は bw_lab.py fetch のフォルダ（日足と15分足）。コインベースの値段は「<cache_bw>_cb」
  （cb_lab.py fetch で新しいフォルダに6時間足を取り、cb_lab.py <cache_bw> build <そのフォルダ> で作る）。
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_lab as VS  # noqa: E402  （読み込むと s1_lab.base が base_vs に替わり、two_lab の日足づくりが _cb のキャッシュに対応する）
import cs2_lab as C2  # noqa: E402

TL, L, P, RK, VB = VS.TL, VS.L, VS.P, VS.RK, VS.VB
OUT = os.path.join(HERE, "..", "research", "conf_size2_check")
CANDS = {"RB2-BE-1": "RB", "S1W2-BE-1": "S1W"}
COINS = ("BTC", "ETH")
COST = RK.COST["見た値"]
TWO = ("今の費用", "仕様どおり")


def updays(cache):
    """銘柄ごとの、前の20日（9時の日足）のうち上がった日の数（日付→数）。"""
    out = {}
    for a in COINS:
        df = VB.load(cache, a)
        out[a] = (df.close > df.open).astype(float).rolling(20).sum().shift(1)
    return out


def p5_size(T, n):
    k = np.full(len(T), np.nan)
    for a in COINS:
        i = (T.coin == a).to_numpy()
        k[i] = n[a].reindex(T.d[i]).to_numpy()
    sg = np.sign(T.s.to_numpy() * (k - 10.0))
    return np.where(np.isfinite(sg), 1.0 + 0.5 * sg, 1.0), int(np.isnan(k).sum())


def trades(fam, S_sel, S_tr, cost):
    c2 = {a: 2 * v for a, v in cost.items()}
    W = {h: S_sel[h].walk(1) for h in S_sel}
    t1, t2 = [], []
    for h in (0, 12):
        t1 += C2.sess_trades(L, S_tr[h], W[h][2], 0.5, cost, h)
        t2 += C2.sess_trades(L, S_tr[h], W[h][2], 0.5, c2, h)
    T1, T2 = pd.concat(t1, ignore_index=True), pd.concat(t2, ignore_index=True)
    assert len(T1) == len(T2) and (T1.d.values == T2.d.values).all()
    T = pd.DataFrame(dict(d=pd.to_datetime(T1.d), coin=T1.coin, s=T1.s.astype(int), h=T1.h.astype(int), w=T1.w, R=T1.R, w2=T2.w, R2=T2.R))
    return T[(T.d >= "2019-01-01") & (T.d < "2026-12-01")].reset_index(drop=True)


def evaluate(T, n, seed):
    sz, miss = p5_size(T, n)
    mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
    rw, rw2 = (T.R * T.w * 0.5).to_numpy(), (T.R2 * T.w2 * 0.5).to_numpy()
    bc = lambda x: np.bincount(mi, weights=x, minlength=C2.NM)[:C2.NM]  # noqa: E731
    mon0, mon1 = bc(rw), bc(rw * sz)
    b0, r1 = C2.stabs(mon0), C2.stabs(mon1)
    b2, r2 = C2.stabs(bc(rw2)), C2.stabs(bc(rw2 * sz))
    g = T.groupby(["d", "coin", "s", "h"], sort=False).ngroup().to_numpy()
    gs = pd.Series(sz).groupby(g).first().to_numpy()
    assert np.allclose(gs[g], sz)
    gcoin = pd.Series(T.coin.to_numpy()).groupby(g).first().to_numpy()
    gyr = pd.Series(T.d.dt.year.to_numpy()).groupby(g).first().to_numpy()
    blocks = [np.flatnonzero((gcoin == a) & (gyr == Y)) for a in COINS for Y in range(2019, 2027)]
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    ns = []
    for _ in range(C2.NNULL):
        q = gs.copy()
        for bl in blocks:
            q[bl] = gs[rng.permutation(bl)]
        ns.append(RK.stab(bc(rw * q[g])))
    hi, lo = sz == C2.BIG, sz == C2.SMALL
    row = dict(**r1, コスト2倍_2019年から=r2["安定度_2019年から"], もとの安定度=b0["安定度"], もとの2019年から=b0["安定度_2019年から"],
               もとの2021_2023=b0["2021-2023"], もとの2024_2026=b0["2024-2026"], もとのコスト2倍=b2["安定度_2019年から"], もとの年=b0["年"],
               上乗せ_2019年から=r1["安定度_2019年から"] - b0["安定度_2019年から"], 入れ替えたニセの95点=float(np.quantile(ns, 0.95)),
               取引の数=len(T), 数えられない取引=miss, 平均の量=float(sz.mean()),
               大きくした取引の平均R=float(T.R[hi].mean()), 小さくした取引の平均R=float(T.R[lo].mean()))
    ok3 = (row["安定度_2019年から"] >= 1.0 and row["2021-2023"] >= 0.5 and row["2024-2026"] >= 0.5 and row["コスト2倍_2019年から"] >= 0.5)
    better = row["安定度_2019年から"] > row["もとの2019年から"]
    star = (ok3 and better and row["安定度_2019年から"] > row["入れ替えたニセの95点"]
            and row["2021-2023"] >= row["もとの2021_2023"] and row["2024-2026"] >= row["もとの2024_2026"])
    row["判定"] = "★" if star else ("△" if ok3 and better else "×")
    return row, mon0, mon1


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cb = cache.rstrip("/") + "_cb"
    assert all(abs(TL.COSTS["見た値"][a] - COST[a]) < 1e-12 for a in COINS)
    n_bn, n_cb = updays(cache), updays(cb)
    coins = TL.SETS["BTCとETH"]
    rows, mons = [], {}
    ref = pd.read_csv(os.path.join(C2.OUT, "months.csv"), index_col=0)
    for var in VS.VARIANTS:
        VS.CUR.update(VS.VARIANTS[var])
        cost = {a: v + VS.CUR["slip"] for a, v in COST.items()}
        for cand, fam in CANDS.items():
            ST = P.family(fam, len(coins))
            SB = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
            sets = [("A：Binance", SB, SB, n_bn)]
            if var in TWO:
                SC = {h: TL.Session(cb, coins, h, ST, cost) for h in (0, 12)}
                sets += [("B：コインベース", SC, SC, n_cb), ("C：Binanceで選びコインベースで取引", SB, SC, n_cb)]
            for gname, S_sel, S_tr, n in sets:
                T = trades(fam, S_sel, S_tr, cost)
                row, mon0, mon1 = evaluate(T, n, f"cs2v{cand}{gname}{var}")
                row = dict(候補=f"{cand}×P5", 値段=gname, 費用=var, **row)
                if gname.startswith("A") and var == "今の費用":
                    old = pd.read_csv(os.path.join(C2.OUT, f"trades_{cand}.csv"))
                    same = len(old) == len(T) and np.allclose(old.R, T.R.round(6), atol=1e-8)
                    dm = float(np.abs(np.round(mon1, 4) - ref[f"{cand}×P5"].to_numpy()).max())
                    print(cand, "第2部の取引の一覧と", "同じ" if same else "違う", "・第2部の月ごとの損益との差の最大", dm, flush=True)
                    row["第2部との差"] = dm
                rows.append(row)
                mons[f"{cand}×P5｜{gname[0]}｜{var}"] = mon1
                mons[f"{cand}（もと）｜{gname[0]}｜{var}"] = mon0
                print(cand, gname[:2], var, "2019年から", round(row["安定度_2019年から"], 3), "もと", round(row["もとの2019年から"], 3),
                      "ニセ95", round(row["入れ替えたニセの95点"], 3), "コスト2倍", round(row["コスト2倍_2019年から"], 3), row["判定"],
                      f"{time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "result.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 250)
    print(R[["候補", "値段", "費用", "安定度", "もとの安定度", "安定度_2019年から", "もとの2019年から", "上乗せ_2019年から", "2021-2023", "2024-2026",
             "コスト2倍_2019年から", "入れ替えたニセの95点", "大きくした取引の平均R", "小さくした取引の平均R", "判定"]].round(3).to_string(index=False))


def precise(cache, nnull=2000):
    cb = cache.rstrip("/") + "_cb"
    n_bn, n_cb = updays(cache), updays(cb)
    coins = TL.SETS["BTCとETH"]
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    cost = dict(COST)
    rows = []
    for cand, fam in CANDS.items():
        ST = P.family(fam, len(coins))
        SB = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
        SC = {h: TL.Session(cb, coins, h, ST, cost) for h in (0, 12)}
        for gname, S_sel, S_tr, n in (("A：Binance", SB, SB, n_bn), ("C：Binanceで選びコインベースで取引", SB, SC, n_cb)):
            T = trades(fam, S_sel, S_tr, cost)
            sz, _ = p5_size(T, n)
            mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
            rw = (T.R * T.w * 0.5).to_numpy()
            bc = lambda x: np.bincount(mi, weights=x, minlength=C2.NM)[:C2.NM]  # noqa: E731
            real, base = RK.stab(bc(rw * sz)), RK.stab(bc(rw))
            g = T.groupby(["d", "coin", "s", "h"], sort=False).ngroup().to_numpy()
            gs = pd.Series(sz).groupby(g).first().to_numpy()
            gcoin = pd.Series(T.coin.to_numpy()).groupby(g).first().to_numpy()
            gyr = pd.Series(T.d.dt.year.to_numpy()).groupby(g).first().to_numpy()
            blocks = [np.flatnonzero((gcoin == a) & (gyr == Y)) for a in COINS for Y in range(2019, 2027)]
            rng = np.random.default_rng(zlib.crc32(f"cs2vprecise{cand}{gname}".encode()))
            ns = []
            for _ in range(nnull):
                q = gs.copy()
                for bl in blocks:
                    q[bl] = gs[rng.permutation(bl)]
                ns.append(RK.stab(bc(rw * q[g])))
            ns = np.array(ns)
            rows.append(dict(候補=f"{cand}×P5", 値段=gname, 費用="仕様どおり", 本物=real, もとの手法=base, ニセの本数=nnull,
                             ニセの平均=float(ns.mean()), ニセの95点=float(np.quantile(ns, 0.95)), ニセが本物以上の割合=100 * float((ns >= real).mean()),
                             ニセがもとの手法以上の割合=100 * float((ns >= base).mean())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "precise.csv"), index=False)


if __name__ == "__main__":
    {"run": run, "precise": precise}[sys.argv[2]](sys.argv[1])
