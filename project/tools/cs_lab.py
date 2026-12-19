"""予想の確率で量を変える手法の検証（2026-12-19、計画書 research/conf_size.md）。

毎朝9時（日本時間＝Binance の日足の始まり）に、その日に BTC・ETH が上がる確率 p を6つのやり方で予想し、
p が50%から離れている日ほど量を大きくして翌朝9時まで持つ。予想は毎年1月に、前の年までのデータで学び直す。

使い方：python3 -I -W ignore project/tools/cs_lab.py <cache> fetch   日足（出来高・成行の買いの量つき）を新しいフォルダ <cache> に取る
       python3 -I -W ignore project/tools/cs_lab.py <cache> run     予想・量・ニセ・ランキング（research/conf_size/）。scikit-learn が要る
       python3 -I -W ignore project/tools/cs_lab.py <cache> report  ランキングの表（ranking_table.md）とページ用の表（dash_confsize.json）を作る
       python3 -I -W ignore project/tools/cs_lab.py <cache> diag    後から見た内訳：損益を値動き・売り買いの差・スワップに分け、自信が高い日の値動きを見る（diag.csv）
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
import vb_lab as VB  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "conf_size")
COINS = ("BTC", "ETH")
SETS = {"BTC": ("BTC",), "ETH": ("ETH",), "BE": ("BTC", "ETH")}
SETNAME = {"BTC": "BTC", "ETH": "ETH", "BE": "BTC・ETH"}
COST = RK.COST["見た値"]
RATE = {"BTC": 25.0, "ETH": 35.0}                   # 買いのスワップ（年率%・360日割り）
NIGHTS = np.array([1, 1, 1, 1, 3, 0, 0], float)    # 足の日付の曜日（月〜日）ごとの晩の数
FEAT0, P0, P1 = "2017-10-01", "2019-01-01", "2026-11-30"
YEARS = range(2019, 2027)
NNULL, CAP = 200, 3.0
FEATS = ["r1", "r3", "r5", "r10", "r20", "m20", "m50", "vr", "pos20", "clv", "vol", "tb", "up10", "dsin", "dcos", "xr1", "xr5", "eth"]
FEW = ["r1", "r5", "r20", "m50"]
NAMES = {"P1": "ロジスティック回帰", "P2": "似た日（100日）", "P3": "木のモデル（勾配ブースティング）", "P4": "勝率表（18のます目）",
         "P5": "最近の上がった日（学ばない）", "P6": "ロジスティック回帰（4つの特徴だけ）"}


# ---------------------------------------------------------------- データと特徴
def fetch(cache):
    import marketdata as MD
    os.makedirs(cache, exist_ok=True)
    for a in COINS:
        p = os.path.join(cache, f"{a}.csv")
        if os.path.exists(p):
            continue
        rows, t = [], int(pd.Timestamp("2017-08-01").timestamp() * 1000)
        while True:
            d = MD._get(f"https://data-api.binance.vision/api/v3/klines?symbol={a}USDT&interval=1d&limit=1000&startTime={t}")
            if not d:
                break
            rows += d
            if len(d) < 1000:
                break
            t = d[-1][0] + 1
        MD._klines_frame(rows)[["open", "high", "low", "close", "volume", "taker_buy"]].to_csv(p)
        print(a, "日足", len(rows), flush=True)


def prev(x, k=1):
    return np.r_[np.full(k, np.nan), x[:-k]]


def coin_frame(cache, a):
    df = VB.load(cache, a)
    f = VB.feats(df)
    o, h, lo, c, v, tb = (df[x].to_numpy(float) for x in ("open", "high", "low", "close", "volume", "taker_buy"))
    atr = f["atr"]
    c1 = prev(c)
    F = {f"r{k}": (c1 - prev(c, k + 1)) / atr / np.sqrt(k) for k in (1, 3, 5, 10, 20)}
    F["m20"] = (c1 - prev(pd.Series(c).rolling(20).mean().to_numpy())) / atr
    F["m50"] = (c1 - prev(pd.Series(c).rolling(50).mean().to_numpy())) / atr
    tr = np.nanmax(np.vstack([h - lo, np.abs(h - prev(c)), np.abs(lo - prev(c))]), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        F["vr"] = np.log(prev(pd.Series(tr).rolling(5).mean().to_numpy()) / prev(pd.Series(tr).rolling(20).mean().to_numpy()))
        hh, ll = prev(pd.Series(h).rolling(20).max().to_numpy()), prev(pd.Series(lo).rolling(20).min().to_numpy())
        F["pos20"] = (c1 - ll) / (hh - ll) - 0.5
        h1, l1 = prev(h), prev(lo)
        F["clv"] = np.where(h1 > l1, (c1 - l1) / (h1 - l1) - 0.5, 0.0)
        F["vol"] = np.log(prev(v) / prev(pd.Series(v).rolling(20).mean().to_numpy()))
        F["tb"] = prev(tb / v) - 0.5      # 前日の出来高のうち、成行の買いの割合
    up = (c > o).astype(float)
    F["up10"] = prev(pd.Series(up).rolling(10).mean().to_numpy()) - 0.5
    F["up20"] = prev(pd.Series(up).rolling(20).mean().to_numpy())   # P5 だけが使う
    dow = df.index.dayofweek.to_numpy()
    F["dsin"], F["dcos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    D = pd.DataFrame(F, index=df.index)
    D["y"] = up
    D["g"] = (c - o) / atr          # 9時から翌朝9時まで持った時の値動き（R）
    D["o"], D["atr"], D["dow"] = o, atr, dow
    return D


def panel(cache):
    C = {a: coin_frame(cache, a) for a in COINS}
    for a, b in (("BTC", "ETH"), ("ETH", "BTC")):
        C[a]["xr1"] = C[b]["r1"].reindex(C[a].index)
        C[a]["xr5"] = C[b]["r5"].reindex(C[a].index)
        C[a]["eth"] = float(a == "ETH")
        C[a]["coin"] = a
    D = pd.concat([C[a] for a in COINS]).rename_axis("date").reset_index()
    D = D[(D.date >= FEAT0) & (D.date <= P1)]
    D = D[np.isfinite(D[FEATS + ["up20", "g", "o", "atr"]]).all(axis=1)].reset_index(drop=True)
    return D


# ---------------------------------------------------------------- 予想の出し方
def fit_predict(m, tr, te):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if m == "P5":
        f = lambda X: np.clip(X["up20"].to_numpy(), 0.3, 0.7)  # noqa: E731
        return f(tr), f(te)
    if m == "P4":
        q5, qv = np.quantile(tr.r5, [1 / 3, 2 / 3]), np.quantile(tr.vr, [1 / 3, 2 / 3])
        cell = lambda X: np.digitize(X.r5, q5) * 6 + np.digitize(X.vr, qv) * 2 + X.eth.astype(int).to_numpy()  # noqa: E731
        base = tr.y.mean()
        ct = pd.DataFrame(dict(c=cell(tr), y=tr.y.to_numpy())).groupby("c").y.agg(["sum", "count"])
        pc = (ct["sum"] + 10 * base) / (ct["count"] + 10)
        look = lambda X: pd.Series(cell(X)).map(pc).fillna(base).to_numpy()  # noqa: E731
        return look(tr), look(te)
    cols = FEW if m == "P6" else FEATS
    model = {"P1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
             "P6": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
             "P2": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=100)),
             "P3": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100,
                                                          l2_regularization=1.0, early_stopping=False, random_state=0)}[m]()
    model.fit(tr[cols].to_numpy(), tr.y.to_numpy())
    return model.predict_proba(tr[cols].to_numpy())[:, 1], model.predict_proba(te[cols].to_numpy())[:, 1]


def walk(D, m):
    """毎年1月に、前の年の12月までで学び直す。戻り値：予想 p、その年の k（学んだ期間の |p−0.5| の平均）、自信が高い日の線（上位20%）。"""
    p = np.full(len(D), np.nan)
    k = np.full(len(D), np.nan)
    hi = np.full(len(D), np.nan)
    for Y in YEARS:
        tr = D[D.date < f"{Y}-01-01"]
        te = D[(D.date >= f"{Y}-01-01") & (D.date < f"{Y + 1}-01-01")]
        if not len(te):
            continue
        a, b = fit_predict(m, tr, te)
        p[te.index] = b
        k[te.index] = np.mean(np.abs(a - 0.5))
        hi[te.index] = np.quantile(np.abs(a - 0.5), 0.8)
    return p, k, hi


# ---------------------------------------------------------------- 損益
def sizes(p, k):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.clip((p - 0.5) / k, -CAP, CAP), np.sign(p - 0.5)


def day_r(x, a, cmult=1.0):
    """x：1銘柄の、日付順の毎日の量。持ち替えた量の分だけ売り買いの差の半分を払い、買いはスワップを払う（R）。"""
    m = x["m"].to_numpy()
    dm = np.abs(np.diff(np.r_[0.0, m]))
    k = x.o.to_numpy() / x.atr.to_numpy()
    cost = cmult * COST[a] / 2 * dm * k
    swap = np.where(m > 0, m * RATE[a] / 36000 * NIGHTS[x.dow.to_numpy()] * k, 0.0)
    return m * x.g.to_numpy() - cost - swap


def monthly(T, coins, col, cmult=1.0):
    """T：予想する期間の行（銘柄・日付順）。col の量で持った時の、月ごとの損益（資金の%、1R＝0.5%）。"""
    out = []
    for a in coins:
        x = T[T.coin == a].assign(m=T.loc[T.coin == a, col].to_numpy())
        r = day_r(x, a, cmult) * 0.5
        out.append(pd.Series(r, index=x.date.to_numpy()))
    d = pd.concat(out).groupby(level=0).sum().sort_index()
    return d.groupby(d.index.to_period("M")).sum().reindex(RK.LONG, fill_value=0.0), d


def stabs(mon):
    s = lambda a, b: RK.stab(mon[pd.Period(a, "M"):pd.Period(b, "M")].to_numpy())  # noqa: E731
    cmp = mon[RK.W0:RK.W1].to_numpy()
    return dict(安定度=RK.stab(cmp), 前半=RK.stab(cmp[:RK.HALF]), 後半=RK.stab(cmp[RK.HALF:]), 安定度_2019年から=RK.stab(mon.to_numpy()),
                **{"2021-2023": s("2021-01", "2023-12"), "2024-2026": s("2024-01", "2026-11")}, 年=float(cmp.sum() / RK.YRS))


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    D = panel(cache)
    print("行", len(D), "最初", D.date.min().date(), "最後", D.date.max().date(), f"{time.time() - t0:.0f}秒", flush=True)
    T = D[D.date >= P0].copy()
    pred = T[["date", "coin", "y", "g"]].copy()
    rows, cal, mons = [], [], {}
    yen = {a: RK.yen_r(D[D.coin == a].atr.iloc[-1], a) for a in COINS}
    for m in NAMES:
        p, k, hi = walk(D, m)
        T["p"], T["k"], T["hi"] = p[T.index], k[T.index], hi[T.index]
        T["m1"], T["m0"] = sizes(T.p.to_numpy(), T.k.to_numpy())
        pred[m] = T.p.round(5)
        # 確率の当たり具合（2つの銘柄をまとめて）
        bins = pd.cut(T.p, [0, 0.46, 0.48, 0.50, 0.52, 0.54, 1.0], right=False)
        for b, g in T.groupby(bins, observed=True):
            cal.append(dict(予想=m, 確率の区切り=str(b), 日数=len(g), 予想の平均=g.p.mean(), 実際に上がった割合=g.y.mean()))
        for sid, coins in SETS.items():
            S = T[T.coin.isin(coins)].sort_values(["coin", "date"]).reset_index(drop=True)
            mon1, day1 = monthly(S, coins, "m1")
            mon0, _ = monthly(S, coins, "m0")
            mon2, _ = monthly(S, coins, "m1", 2.0)
            r1, r0, r2 = stabs(mon1), stabs(mon0), stabs(mon2)
            hit = (np.sign(S.m0) == np.sign(S.g)) & (S.m0 != 0) & (S.g != 0)
            live = (S.m0 != 0) & (S.g != 0)
            conf = live & (np.abs(S.p - 0.5) > S.hi)
            # ニセ1：予想の並びを回してずらす（2つの銘柄は同じだけ）
            rng = np.random.default_rng(zlib.crc32(f"cs{m}{sid}shift".encode()))
            n = int((S.coin == coins[0]).sum())
            ns = []
            for _ in range(NNULL):
                z = int(rng.integers(int(0.1 * n), int(0.9 * n)))
                X = S.copy()
                for a in coins:
                    i = X.coin == a
                    X.loc[i, "m1"] = sizes(np.roll(X.loc[i, "p"].to_numpy(), z), X.loc[i, "k"].to_numpy())[0]
                ns.append(RK.stab(monthly(X, coins, "m1")[0].to_numpy()))
            # ニセ2：向きはそのまま、量の大きさだけを同じ年・同じ銘柄の中でかき混ぜる
            rng = np.random.default_rng(zlib.crc32(f"cs{m}{sid}size".encode()))
            yr = S.date.dt.year.to_numpy()
            grp = [np.flatnonzero((S.coin == a).to_numpy() & (yr == Y)) for a in coins for Y in YEARS]
            mag, sg = np.abs(S.m1.to_numpy()), np.sign(S.m1.to_numpy())
            nz = []
            for _ in range(NNULL):
                mm = mag.copy()
                for g in grp:
                    mm[g] = mag[rng.permutation(g)]
                nz.append(RK.stab(monthly(S.assign(m1=sg * mm), coins, "m1")[0].to_numpy()))
            eq = np.r_[0.0, day1[str(RK.W0.start_time.date()):].cumsum().to_numpy()]
            row = dict(id=f"{m}-{sid}", 名前=NAMES[m], 銘柄=SETNAME[sid], **r1,
                       量は同じ形の安定度=r0["安定度"], 量は同じ形の2019年から=r0["安定度_2019年から"],
                       コスト2倍_2019年から=r2["安定度_2019年から"], コスト2倍=r2["安定度"],
                       ずらしたニセの平均=float(np.mean(ns)), ずらしたニセの95点=float(np.quantile(ns, 0.95)),
                       入れ替えたニセの95点=float(np.quantile(nz, 0.95)),
                       当たった割合=100 * float(hit.sum() / live.sum()), 自信が高い日の当たり=100 * float((hit & conf).sum() / max(conf.sum(), 1)),
                       自信が高い日の割合=100 * float(conf.sum() / live.sum()), 平均の量=float(np.abs(S.m1).mean()),
                       最大の落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
                       始める資金の目安=max(yen[a] for a in coins) / (RK.RISK * 0.25))
            ok = (row["安定度_2019年から"] >= 1.0 and row["安定度_2019年から"] > row["ずらしたニセの95点"] and row["2021-2023"] >= 0.5
                  and row["2024-2026"] >= 0.5 and row["コスト2倍_2019年から"] >= 0.5
                  and row["安定度_2019年から"] > row["量は同じ形の2019年から"] and row["安定度_2019年から"] > row["入れ替えたニセの95点"])
            row["判定"] = "★" if ok else ("△" if row["安定度"] >= 0.5 and row["コスト2倍"] >= 0 else "×")
            rows.append(row)
            mons[row["id"]] = mon1.round(4)
            print(row["id"], "比べる期間", round(row["安定度"], 2), "2019年から", round(row["安定度_2019年から"], 2),
                  "量は同じ", round(row["量は同じ形の2019年から"], 2), "ずらし95", round(row["ずらしたニセの95点"], 2),
                  "入れ替え95", round(row["入れ替えたニセの95点"], 2), row["判定"], f"{time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows).sort_values("安定度", ascending=False, kind="stable").reset_index(drop=True)
    R.insert(0, "順位", np.arange(1, len(R) + 1))
    R.round(4).to_csv(os.path.join(OUT, "ranking.csv"), index=False)
    pd.DataFrame(cal).round(4).to_csv(os.path.join(OUT, "calib.csv"), index=False)
    pd.DataFrame(mons).rename_axis("月").to_csv(os.path.join(OUT, "months.csv"))
    pred.assign(date=pred.date.dt.strftime("%Y-%m-%d")).to_csv(os.path.join(OUT, "pred.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[["順位", "判定", "id", "安定度", "安定度_2019年から", "量は同じ形の2019年から", "2021-2023", "2024-2026", "コスト2倍_2019年から",
             "ずらしたニセの95点", "入れ替えたニセの95点", "当たった割合", "自信が高い日の当たり", "年"]].round(2).to_string(index=False))


def report(cache=None):
    import json
    R = pd.read_csv(os.path.join(OUT, "ranking.csv"))
    h = lambda x, d=2: f"{round(float(x) + 1e-9, d):.{d}f}"  # noqa: E731
    cols = [("安定度", "安定度（2023年6月から）"), ("安定度_2019年から", "2019年から"), ("量は同じ形の2019年から", "量は同じ形（2019年から）"),
            ("2021-2023", "2021〜23年"), ("2024-2026", "2024〜26年"), ("コスト2倍_2019年から", "コスト2倍（2019年から）"),
            ("ずらしたニセの95点", "ずらしたニセの95点"), ("入れ替えたニセの95点", "入れ替えたニセの95点")]
    pct = [("当たった割合", "当たった割合（%）"), ("自信が高い日の当たり", "自信が高い日の当たり（%）"), ("年", "1年あたり（資金の%）")]
    md = ["| 順位 | 判定 | 予想の出し方 | 銘柄 | " + " | ".join(b for _, b in cols + pct) + " |", "|" + "---|" * (4 + len(cols) + len(pct))]
    js = []
    for _, r in R.iterrows():
        md.append(f"| {r['順位']} | {r['判定']} | {r['id'].split('-')[0]} {r['名前']} | {r['銘柄']} | "
                  + " | ".join(h(r[a]) for a, _ in cols) + " | " + " | ".join(h(r[a], 1) for a, _ in pct) + " |")
        js.append(dict(key=r["id"], 順位=int(r["順位"]), 名前=f"{r['id'].split('-')[0]} {r['名前']}", 銘柄=r["銘柄"], 判定=r["判定"],
                       **{a: float(h(r[a])) for a, _ in cols}, **{a: float(h(r[a], 1)) for a, _ in pct}))
    open(os.path.join(OUT, "ranking_table.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(OUT, "dash_confsize.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(md))
    print(R[["id", "最大の落ち込み", "始める資金の目安", "自信が高い日の割合", "平均の量", "前半", "後半"]].round(2).to_string(index=False))


def diag(cache):
    """後から見たもの（判定は変えない）。2019-01〜2026-11、2つの銘柄まとめて（BE）。%は資金に対する1年あたり。"""
    D = panel(cache)
    T = D[D.date >= P0].copy()
    yrs = len(RK.LONG) / 12
    rows = []
    for m in NAMES:
        p, k, hi = walk(D, m)
        T["p"], T["k"], T["hi"] = p[T.index], k[T.index], hi[T.index]
        T["m1"], T["m0"] = sizes(T.p.to_numpy(), T.k.to_numpy())
        S = T.sort_values(["coin", "date"]).reset_index(drop=True)
        tot = dict(値動き=0.0, 売り買いの差=0.0, スワップ=0.0, 量は同じ形の値動き=0.0)
        for a in COINS:
            x = S[S.coin == a]
            m1 = x.m1.to_numpy()
            kk = x.o.to_numpy() / x.atr.to_numpy()
            tot["値動き"] += float((m1 * x.g).sum())
            tot["売り買いの差"] -= float((COST[a] / 2 * np.abs(np.diff(np.r_[0.0, m1])) * kk).sum())
            tot["スワップ"] -= float(np.where(m1 > 0, m1 * RATE[a] / 36000 * NIGHTS[x.dow.to_numpy()] * kk, 0.0).sum())
            tot["量は同じ形の値動き"] += float((x.m0 * x.g).sum())
        d = np.sign(S.p - 0.5) * S.g
        conf = np.abs(S.p - 0.5) > S.hi
        up = S.p > 0.5
        rows.append(dict(予想=m, 上がると予想した日の割合=100 * float(up.mean()), 平均の量=float(np.abs(S.m1).mean()),
                         **{c: v * 0.5 / yrs for c, v in tot.items()}, 差し引き=sum(v for c, v in tot.items() if c != "量は同じ形の値動き") * 0.5 / yrs,
                         自信が高い日の値動き=float(d[conf].mean()), ほかの日の値動き=float(d[~conf].mean()),
                         上がると予想した日の値動き=float(S.g[up].mean()), 下がると予想した日の値動き=float(S.g[~up].mean())))
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "diag.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(3).to_string(index=False))
    print("全部の日の値動きの平均（R）", round(float(T.g.mean()), 4), "上がった日", round(float(T.g[T.y == 1].mean()), 3), "下がった日", round(float(T.g[T.y == 0].mean()), 3))


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "report": report, "diag": diag}[sys.argv[2]](sys.argv[1])
