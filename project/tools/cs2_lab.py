"""予想の確率で量を変える手法の検証 第2部（2026-12-19、計画書 research/conf_size2.md）。

★の手法（選ぶ数1か3の12個）の取引ごとに、その取引の向きに動く確率を8つのやり方で出し、
自信が高い取引は量1.5倍、低い取引は0.5倍にする。

使い方：
  python3 -I -W ignore project/tools/cs2_lab.py <cache_bw> trades <形>  形＝RB・TWO・S1W・S1F（1つの形ごとに別に動かす。
        ラボを読み込むと s1_lab.base が差し替わるため）。大勝ちの検証と同じ計算で取引の一覧を作り直し、
        向き（s：買い1・売り−1）と回（h：9時0・21時12）を足す。<cache_bw> は bw_lab.py fetch のフォルダ
  python3 -I -W ignore project/tools/cs2_lab.py <cache_cs> run         量を変える形・ニセ・ランキング（research/conf_size2/）。
        <cache_cs> は cs_lab.py fetch のフォルダ。scikit-learn が要る
  python3 -I -W ignore project/tools/cs2_lab.py <cache_cs> pooled      後から足した確かめ（判定は変えない）：第1部の予想を日にちごとずらしたニセ200本を
        12個の手法に同時にかけ、12個の平均の安定度（2019年から）を本物と比べる。年ごとの上乗せも数える（pooled.csv・by_year.csv）
  python3 -I -W ignore project/tools/cs2_lab.py - report               ランキングの表（ranking_table.md、全部）とページ用の表（dash_confsize2.json、★と△）
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rank_lab as RK  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "conf_size2")
BW = os.path.join(HERE, "..", "research", "big_win")
IDS = ("RB-BE-1", "RB2-ETH-1", "RB2-ETH-3", "RB2-BE-1", "RB2-BE-3", "S1W2-ETH-3", "S1W2-BE-1", "S1W2-BE-3",
       "S1W-BE-1", "S1W-BE-3", "S1F-BE-1", "S1F-BE-3")
COINS = ("BTC", "ETH")
COST = RK.COST["見た値"]
NNULL, ZHI, ZLO, BIG, SMALL = 200, 0.5, -0.5, 1.5, 0.5
DIRF = ["r1", "r3", "r5", "r10", "r20", "m20", "m50", "pos20", "clv", "tb", "up10", "xr1", "xr5"]
FLATF = ["vr", "vol", "dsin", "dcos", "eth"]
MNAMES = {"M1": "取引から学ぶロジスティック回帰", "M2": "取引から学ぶ木のモデル"}
NM = len(RK.LONG)                     # 2019-01〜2026-11 の95か月
I0 = RK.LONG.get_loc(RK.W0)           # 比べる期間の始まり（2023-06）


# ---------------------------------------------------------------- 取引の一覧（向きと回つき）
def years(pk):
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        yield y0, y0 + pd.DateOffset(years=1), top


def save(t1, t2, mid):
    T1, T2 = pd.concat(t1, ignore_index=True), pd.concat(t2, ignore_index=True)
    T = pd.DataFrame(dict(d=pd.to_datetime(T1.d).dt.strftime("%Y-%m-%d"), coin=T1.coin, s=T1.s.astype(int), h=T1.h.astype(int),
                          w=T1.w, R=T1.R, w2=T2.w, R2=T2.R)).round(6)
    B = pd.read_csv(os.path.join(BW, f"trades_{mid}.csv"))
    same = (len(B) == len(T) and (B.d.values == T.d.values).all() and (B.coin.values == T.coin.values).all()
            and (T1.s.values == T2.s.values).all()
            and np.allclose(B[["w", "R", "w2", "R2"]].to_numpy(), T[["w", "R", "w2", "R2"]].to_numpy(), atol=1e-8))
    print(mid, len(T), "取引・大勝ちの一覧と", "同じ" if same else "違う", "・買い", int((T.s > 0).sum()), "売り", int((T.s < 0).sum()),
          "・21時", int((T.h == 12).sum()), flush=True)
    assert same
    os.makedirs(OUT, exist_ok=True)
    T.to_csv(os.path.join(OUT, f"trades_{mid}.csv"), index=False)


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
                    lst.append(pd.DataFrame(dict(d=idx[sel], R=r[sel], w=1.0 / len(top), coin=a, s=ST[t][2], h=0)))
    save(t1, t2, "RB-BE-1")


def sess_trades(L, S, pk, w0, cost, h):
    out = []
    for y0, y1, top in years(pk):
        for t in top:
            out += [x.assign(s=S.ST[t][2], h=h) for x in
                    L.trades(S.F, L.setting_parts(S.F, S.coins, S.ST[t], cost, S.DR, S.cal), y0, y1, w0 / len(top))]
    return out


def tr_two(cache):
    import prep_lab as P
    import two_lab as TL
    c2 = {a: 2 * v for a, v in COST.items()}
    want = {("RB", "ETHだけ"): (1, 3), ("RB", "BTCとETH"): (1, 3), ("S1W", "ETHだけ"): (3,), ("S1W", "BTCとETH"): (1, 3)}
    for (fam, sn), ks in want.items():
        coins = TL.SETS[sn]
        ST = P.family(fam, len(coins))
        S = {h: TL.Session(cache, coins, h, ST, COST) for h in (0, 12)}
        for K in ks:
            W = {h: S[h].walk(K) for h in S}
            t1, t2 = [], []
            for h in (0, 12):
                t1 += sess_trades(TL.L, S[h], W[h][2], 0.5, COST, h)
                t2 += sess_trades(TL.L, S[h], W[h][2], 0.5, c2, h)
            save(t1, t2, f"{fam}2-{dict(ETHだけ='ETH', BTCとETH='BE')[sn]}-{K}")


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
                for c, lst in ((COST, t1), (c2, t2)):
                    lst += [x.assign(s=ST[t][2], h=0) for x in
                            L.trades(F, L.setting_parts(F, COINS, ST[t], c, DR, cal), y0, y1, 1.0 / len(top))]
        save(t1, t2, f"{'S1F' if fill else 'S1W'}-BE-{K}")


# ---------------------------------------------------------------- 確率と量
def part1(cache):
    """第1部の6つの予想（その日に上がる確率 p と、その年の k）を作り直し、第1部の pred.csv と同じか確かめる。"""
    import cs_lab as CS
    D = CS.panel(cache)
    P = {m: CS.walk(D, m)[:2] for m in CS.NAMES}
    old = pd.read_csv(os.path.join(HERE, "..", "research", "conf_size", "pred.csv"))
    T = D[D.date >= CS.P0]
    for m in CS.NAMES:
        diff = np.abs(np.round(P[m][0][T.index], 5) - old[m].to_numpy()).max()
        print("第1部の予想", m, "pred.csv との差の最大", float(diff), flush=True)
    return D, P, CS.NAMES


def meta_walk(T, X, model, ok):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    z = np.zeros(len(T))
    yr = T.d.dt.year.to_numpy()
    y = (T.R > 0).to_numpy().astype(int)
    for Y in range(2020, 2027):
        tr, te = (yr < Y) & ok, yr == Y
        if not te.any() or tr.sum() < 50 or len(np.unique(y[tr])) < 2:
            continue
        mdl = (make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)) if model == "M1" else
               HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=50,
                                              l2_regularization=1.0, early_stopping=False, random_state=0))
        mdl.fit(X[tr], y[tr])
        a, b = mdl.predict_proba(X[tr])[:, 1], mdl.predict_proba(X[te])[:, 1]
        k = np.mean(np.abs(a - a.mean()))
        if k > 0:
            z[te] = (b - a.mean()) / k
    return z


def size_of(z):
    return np.where(z > ZHI, BIG, np.where(z < ZLO, SMALL, 1.0))


def stabs(mon):
    s = RK.stab
    cmp = mon[I0:]
    return dict(安定度=s(cmp), 前半=s(cmp[:RK.HALF]), 後半=s(cmp[RK.HALF:]), 安定度_2019年から=s(mon),
                **{"2021-2023": s(mon[24:60]), "2024-2026": s(mon[60:])}, 年=float(cmp.sum() / RK.YRS))


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    D, P, PN = part1(cache)
    names = {**PN, **MNAMES}
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([D.date, D.coin]))
    rows, mons, buck = [], {}, []
    for mid in IDS:
        T = pd.read_csv(os.path.join(OUT, f"trades_{mid}.csv"), parse_dates=["d"])
        T = T[(T.d >= "2019-01-01") & (T.d < "2026-12-01")].reset_index(drop=True)
        ri = key.reindex(pd.MultiIndex.from_arrays([T.d, T.coin])).to_numpy()
        miss = np.isnan(ri)
        ri = np.where(miss, 0, ri).astype(int)
        mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
        yr = T.d.dt.year.to_numpy()
        s = T.s.to_numpy().astype(float)
        X = np.column_stack([s * D[f].to_numpy()[ri] for f in DIRF] + [D[f].to_numpy()[ri] for f in FLATF] + [s, T.h.to_numpy() / 12])
        g = T.groupby(["d", "coin", "s", "h"], sort=False).ngroup().to_numpy()
        gcoin = pd.Series(T.coin.to_numpy()).groupby(g).first().to_numpy()
        gyr = pd.Series(yr).groupby(g).first().to_numpy()
        blocks = [np.flatnonzero((gcoin == a) & (gyr == Y)) for a in COINS for Y in range(2019, 2027)]
        rw, rw2 = (T.R * T.w * 0.5).to_numpy(), (T.R2 * T.w2 * 0.5).to_numpy()
        mon0 = np.bincount(mi, weights=rw, minlength=NM)[:NM]
        b0, b2 = stabs(mon0), stabs(np.bincount(mi, weights=rw2, minlength=NM)[:NM])
        mons[f"{mid}（もと）"] = mon0
        print(mid, len(T), "取引・特徴のない取引", int(miss.sum()), "・もとの2019年から", round(b0["安定度_2019年から"], 4),
              "コスト2倍", round(b2["安定度_2019年から"], 4), flush=True)
        for m in names:
            if m in P:
                p, k = P[m]
                z = np.where(miss, 0.0, s * (p[ri] - 0.5) / k[ri])
                z = np.nan_to_num(z)
            else:
                z = np.where(miss, 0.0, meta_walk(T, X, m, ~miss))
            sz = size_of(z)
            gs = pd.Series(sz).groupby(g).first().to_numpy()
            assert np.allclose(gs[g], sz)
            mon1 = np.bincount(mi, weights=rw * sz, minlength=NM)[:NM]
            r1, r2 = stabs(mon1), stabs(np.bincount(mi, weights=rw2 * sz, minlength=NM)[:NM])
            rng = np.random.default_rng(zlib.crc32(f"cs2{mid}{m}".encode()))
            ns = []
            for _ in range(NNULL):
                q = gs.copy()
                for bl in blocks:
                    q[bl] = gs[rng.permutation(bl)]
                ns.append(RK.stab(np.bincount(mi, weights=rw * q[g], minlength=NM)[:NM]))
            win = (T.R > 0).to_numpy()
            hi, lo = sz == BIG, sz == SMALL
            row = dict(id=f"{mid}×{m}", もとの手法=mid, 確率の出し方=f"{m} {names[m]}", **r1, コスト2倍_2019年から=r2["安定度_2019年から"],
                       もとの安定度=b0["安定度"], もとの2019年から=b0["安定度_2019年から"], もとの2021_2023=b0["2021-2023"],
                       もとの2024_2026=b0["2024-2026"], もとの年=b0["年"],
                       上乗せ_2019年から=r1["安定度_2019年から"] - b0["安定度_2019年から"], 入れ替えたニセの95点=float(np.quantile(ns, 0.95)),
                       入れ替えたニセの平均=float(np.mean(ns)),
                       大きくした割合=100 * float(hi.mean()), 小さくした割合=100 * float(lo.mean()),
                       大きくした取引の勝率=100 * float(win[hi].mean()) if hi.any() else np.nan,
                       小さくした取引の勝率=100 * float(win[lo].mean()) if lo.any() else np.nan, 全体の勝率=100 * float(win.mean()),
                       大きくした取引の平均R=float(T.R[hi].mean()) if hi.any() else np.nan,
                       小さくした取引の平均R=float(T.R[lo].mean()) if lo.any() else np.nan, 全体の平均R=float(T.R.mean()))
            ok3 = (row["安定度_2019年から"] >= 1.0 and row["2021-2023"] >= 0.5 and row["2024-2026"] >= 0.5 and row["コスト2倍_2019年から"] >= 0.5)
            better = row["安定度_2019年から"] > row["もとの2019年から"]
            star = (ok3 and better and row["安定度_2019年から"] > row["入れ替えたニセの95点"]
                    and row["2021-2023"] >= row["もとの2021_2023"] and row["2024-2026"] >= row["もとの2024_2026"])
            row["判定"] = "★" if star else ("△" if ok3 and better else "×")
            rows.append(row)
            mons[row["id"]] = mon1
            for nm, sel in (("大きく", hi), ("そのまま", sz == 1.0), ("小さく", lo)):
                buck.append(dict(id=row["id"], 量=nm, 取引の数=int(sel.sum()), 勝率=100 * float(win[sel].mean()) if sel.any() else np.nan,
                                 平均R=float(T.R[sel].mean()) if sel.any() else np.nan))
            print(row["id"], "2019年から", round(row["安定度_2019年から"], 2), "もと", round(row["もとの2019年から"], 2),
                  "ニセ95", round(row["入れ替えたニセの95点"], 2), "比べる期間", round(row["安定度"], 2), row["判定"],
                  f"{time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows).sort_values("安定度", ascending=False, kind="stable").reset_index(drop=True)
    R.insert(0, "順位", np.arange(1, len(R) + 1))
    R.round(4).to_csv(os.path.join(OUT, "ranking.csv"), index=False)
    pd.DataFrame(buck).round(4).to_csv(os.path.join(OUT, "buckets.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    S = R.assign(m=R["確率の出し方"]).groupby("m", sort=False).agg(
        上乗せがプラスの数=("上乗せ_2019年から", lambda x: int((x > 0).sum())), 上乗せの平均=("上乗せ_2019年から", "mean"),
        星の数=("判定", lambda x: int((x == "★").sum())), 三角の数=("判定", lambda x: int((x == "△").sum())))
    S = S.reindex([f"{m} {names[m]}" for m in names])
    S.round(4).to_csv(os.path.join(OUT, "by_forecast.csv"))
    pd.set_option("display.width", 250)
    print(S.round(3).to_string())
    print(R[["順位", "判定", "id", "安定度", "もとの安定度", "安定度_2019年から", "もとの2019年から", "上乗せ_2019年から", "2021-2023", "2024-2026",
             "コスト2倍_2019年から", "入れ替えたニセの95点", "大きくした取引の勝率", "小さくした取引の勝率"]].round(2).head(30).to_string(index=False))


def pooled(cache):
    D, P, PN = part1(cache)
    key = pd.Series(np.arange(len(D)), index=pd.MultiIndex.from_arrays([D.date, D.coin]))
    late = (D.date >= "2019-01-01").to_numpy()
    rows_c = [np.flatnonzero(late & (D.coin == a).to_numpy()) for a in COINS]
    n = len(rows_c[0])
    assert all(len(r) == n for r in rows_c)
    M = []
    for mid in IDS:
        T = pd.read_csv(os.path.join(OUT, f"trades_{mid}.csv"), parse_dates=["d"])
        T = T[(T.d >= "2019-01-01") & (T.d < "2026-12-01")].reset_index(drop=True)
        ri = key.reindex(pd.MultiIndex.from_arrays([T.d, T.coin])).to_numpy().astype(int)
        M.append((mid, ri, T.s.to_numpy().astype(float), ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy(),
                  (T.R * T.w * 0.5).to_numpy(), T.d.dt.year.to_numpy()))

    def avg(p, k):
        return float(np.mean([RK.stab(np.bincount(mi, weights=rw * size_of(np.nan_to_num(s * (p[ri] - 0.5) / k[ri])), minlength=NM)[:NM])
                              for _, ri, s, mi, rw, _ in M]))
    out, yrs = [], []
    base = float(np.mean([RK.stab(np.bincount(mi, weights=rw, minlength=NM)[:NM]) for _, ri, s, mi, rw, _ in M]))
    for m, (p, k) in P.items():
        real = avg(p, k)
        rng = np.random.default_rng(zlib.crc32(f"cs2pool{m}".encode()))
        ns = []
        for _ in range(NNULL):
            z = int(rng.integers(int(0.1 * n), int(0.9 * n)))
            q = p.copy()
            for r in rows_c:
                q[r] = np.roll(p[r], z)
            ns.append(avg(q, k))
        out.append(dict(予想=f"{m} {PN[m]}", 本物の平均=real, もとの手法の平均=base, ずらしたニセの平均=float(np.mean(ns)),
                        ずらしたニセの95点=float(np.quantile(ns, 0.95)), ニセが本物以上の割合=100 * float(np.mean(np.array(ns) >= real))))
        for mid, ri, s, mi, rw, yr in M:
            sz = size_of(np.nan_to_num(s * (p[ri] - 0.5) / k[ri]))
            for Y in range(2019, 2027):
                i = yr == Y
                yrs.append(dict(予想=m, 手法=mid, 年=Y, もと=float(rw[i].sum()), 量を変えた形=float((rw * sz)[i].sum())))
        print(out[-1], flush=True)
    pd.DataFrame(out).round(4).to_csv(os.path.join(OUT, "pooled.csv"), index=False)
    Y = pd.DataFrame(yrs)
    Y["上乗せ"] = Y["量を変えた形"] - Y["もと"]
    W = Y.groupby(["予想", "年"]).上乗せ.mean().unstack()
    W.round(3).to_csv(os.path.join(OUT, "by_year.csv"))
    print("年ごとの上乗せ（12個の平均、資金の%）")
    print(W.round(2).to_string())


NOTES = {"RB2-BE-1×P5": "使う候補", "S1W2-BE-1×P5": "使う候補",
         "RB2-ETH-3×P4": "量を変えた取引の成績に差がなく、たまたまの疑いが強い。使う候補にしない"}   # 結果を見た後の読み（conf_size2.md）


def report(cache=None):
    import json
    R = pd.read_csv(os.path.join(OUT, "ranking.csv"))
    h = lambda x, d=2: "—" if pd.isna(x) else f"{round(float(x) + 1e-9, d):.{d}f}"  # noqa: E731
    cols = [("安定度", "安定度（2023年6月から）"), ("もとの安定度", "もとの手法"), ("安定度_2019年から", "2019年から"), ("もとの2019年から", "もとの手法"),
            ("上乗せ_2019年から", "上乗せ"), ("2021-2023", "2021〜23年"), ("2024-2026", "2024〜26年"), ("コスト2倍_2019年から", "コスト2倍（2019年から）"),
            ("入れ替えたニセの95点", "入れ替えたニセの95点"), ("大きくした取引の平均R", "1.5倍の取引の平均R"), ("小さくした取引の平均R", "0.5倍の取引の平均R")]
    md = ["| 順位 | 判定 | もとの手法 | 確率の出し方 | " + " | ".join(b for _, b in cols) + " |", "|" + "---|" * (4 + len(cols))]
    js = []
    for _, r in R.iterrows():
        md.append(f"| {r['順位']} | {r['判定']} | {r['もとの手法']} | {r['確率の出し方']} | " + " | ".join(h(r[a], 3 if a.endswith("平均R") else 2) for a, _ in cols) + " |")
        if r["判定"] in ("★", "△"):
            js.append(dict(key=r["id"], 順位=int(r["順位"]), もとの手法=r["もとの手法"], 確率の出し方=r["確率の出し方"], 判定=r["判定"],
                           メモ=NOTES.get(r["id"], ""),
                           **{a: float(h(r[a], 3 if a.endswith("平均R") else 2)) for a, _ in cols}))
    open(os.path.join(OUT, "ranking_table.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(OUT, "dash_confsize2.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(md[:8]), "\n…", len(md) - 2, "行・ページ用", len(js), "行")


if __name__ == "__main__":
    cmd = sys.argv[2]
    if cmd == "trades":
        {"RB": tr_rb, "TWO": tr_two, "S1W": lambda c: tr_s1(c, False), "S1F": lambda c: tr_s1(c, True)}[sys.argv[3]](sys.argv[1])
    else:
        {"run": run, "pooled": pooled, "report": report}[cmd](sys.argv[1])
