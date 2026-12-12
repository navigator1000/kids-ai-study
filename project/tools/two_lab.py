"""値幅ブレイクを1日2回（日本時間9時と21時）に分けて回す形を、毎年選び直す正直な形で確かめる（2026-12-12）。

- 9時の回は今までの日足（Binance の UTC の1日）。21時の回は15分足から「日本時間21時に始まり翌日21時に終わる」日足を作る。
- それぞれの回で、値幅ブレイク＋S1の工夫（S1W）の設定から毎年1月に上位 K 個を選び、2つの回を半分ずつの重みで足す。
  1回あたりの量は半分（1個あたり資金の0.5%÷2K）なので、始める資金は1回だけの形の2倍。
- 2回目の時刻は、9時からいちばん離れた21時を先に決めた。ほかの時刻（15時・3時）は、時刻の選び方で結果がどれだけ揺れるかを見るためだけに使う。

使い方：python3 -I -W ignore project/tools/two_lab.py <cache> check|run|record
"""
import os
import pickle
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import wf_lab as WL  # noqa: E402
import rank_lab as RK  # noqa: E402
import s1_lab as L  # noqa: E402
import prep_lab as P  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "two_sessions")
L.base = P._base   # prep_lab の差し替え（休む曜日など）は使わない
JST = {0: "9時", 6: "15時", 12: "21時", 18: "3時"}   # UTC の時 → 日本時間
SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH")}
COSTS = {"見た値": RK.COST["見た値"], "想定": RK.COST["想定"]}


def bars(cache, a, h, last):
    """15分足から、UTC の h 時に始まる日足を作る（日付は始まりの日）。"""
    d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].sort_index()
    d.index = d.index - pd.Timedelta(hours=h)   # h 時を0時に動かしてから1日ごとにまとめる（resample の offset はこの pandas では効かない）
    g = d.resample("1D")
    df = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last())).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df[(df.index >= "2017-01-01") & (df.index <= last)]


def load(cache, coins, h):
    if h == 0:
        return P.load(cache, coins)
    last = min(VB.load(cache, a).index[-1] for a in coins)   # 9時の日足と同じ日までにそろえる
    F = {a: VB.feats(bars(cache, a, h, last)) for a in coins}
    for f in F.values():
        rv = np.log(pd.Series(f["c"])).diff().rolling(10).std().shift(1)
        f["rv"], f["rvmed"] = rv.to_numpy(), rv.rolling(365, min_periods=200).median().to_numpy()
        f["dow"] = f["idx"].dayofweek.to_numpy()
    if "BTC" in F:
        b = {x: pd.Series(F["BTC"][x], F["BTC"]["idx"]) for x in ("rv", "rvmed")}
        for f in F.values():
            f["brv"], f["brvmed"] = (b[x].reindex(f["idx"]).to_numpy() for x in ("rv", "rvmed"))
    return F


class Session:
    """1つの回（時刻）の、設定ごとの月の損益（見た値・コスト2倍・ニセ4本）。"""

    def __init__(self, cache, coins, h, ST, cost, null=False):
        # BTC の向きを使う設定があるので、ETH だけの時も BTC を読む
        self.F = load(cache, ("BTC",) + tuple(a for a in coins if a != "BTC"), h)
        self.DR = L.dirs(self.F)
        F = self.F
        self.cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
        self.coins, self.ST, self.cost = coins, ST, cost
        c2 = {a: 2 * v for a, v in cost.items()}
        mon = lambda st, c, sh=None: L.monthly(F, L.setting_parts(F, coins, st, c, self.DR, self.cal, sh))  # noqa: E731
        self.R = np.array([mon(st, cost) for st in ST])
        self.R2 = np.array([mon(st, c2) for st in ST])
        self.NZ = None
        if null:
            self.NZ = np.array([[mon(st, cost, {a: L.shift_of(F, a, st, z) for a in coins}) for st in ST] for z in range(1, 5)])

    def walk(self, K, R=None):
        x, pk = WL.walk(self.R if R is None else R, K)
        x2 = np.full(len(x), np.nan)
        for b, top in pk.items():
            e = min(b + 12, WL.M1)
            x2[b - 24:e - 24] = self.R2[top, b:e].mean(axis=0) if len(top) else 0.0
        return x, x2, pk

    def trades(self, pk, w0, cost):
        out = []
        for b, top in pk.items():
            y0 = pd.Timestamp(2017 + b // 12, 1, 1)
            y1 = y0 + pd.DateOffset(years=1)
            for t in top:
                out += L.trades(self.F, L.setting_parts(self.F, self.coins, self.ST[t], cost, self.DR, self.cal), y0, y1, w0 / len(top))
        return out


def stats(x, x2):
    r = WL._row(x)
    return dict(**r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2), 年_2023年6月から=float(np.nanmean(x[VB.W0 - 24:]) * 12))


def check(cache):
    """(1) 15分足から作った9時の日足が今までの日足と同じか。(2) 回ごとの成績と、9時と組んだ時の成績（ニセは省く）。"""
    os.makedirs(OUT, exist_ok=True)
    for a in ("BTC", "ETH"):
        d0 = VB.load(cache, a)
        d1 = bars(cache, a, 0, d0.index[-1])
        j = d0.join(d1, rsuffix="_15", how="inner")
        diff = {x: float((np.abs(j[x] - j[x + "_15"]) / j[x]).max()) for x in ("open", "high", "low", "close")}
        print(a, "日足", len(d0), "15分足から", len(d1), "一致した日", len(j), "いちばん大きい差", {k: round(v, 5) for k, v in diff.items()}, flush=True)
    rows, cors = [], []
    for fam in ("S1W", "RB"):
        for sn, coins in SETS.items():
            ST = P.family(fam, len(coins))
            S = {h: Session(cache, coins, h, ST, COSTS["見た値"]) for h in JST}
            for K in (1, 3, 5, 10):
                W = {h: S[h].walk(K) for h in JST}
                for h in JST:
                    rows.append(dict(形=fam, 銘柄=sn, 選ぶ数=K, 回="1回：" + JST[h], **stats(W[h][0], W[h][1])))
                for h in (12, 6, 18):
                    x = 0.5 * (W[0][0] + W[h][0])
                    x2 = 0.5 * (W[0][1] + W[h][1])
                    rows.append(dict(形=fam, 銘柄=sn, 選ぶ数=K, 回=f"2回：9時と{JST[h]}", **stats(x, x2)))
                    m = np.isfinite(W[0][0]) & np.isfinite(W[h][0])
                    cors.append(dict(形=fam, 銘柄=sn, 選ぶ数=K, 組=f"9時と{JST[h]}", 月の損益の相関=float(np.corrcoef(W[0][0][m], W[h][0][m])[0, 1])))
            print(fam, sn, "おわり", flush=True)
    D, C = pd.DataFrame(rows), pd.DataFrame(cors)
    D.to_csv(os.path.join(OUT, "check.csv"), index=False)
    C.to_csv(os.path.join(OUT, "corr.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(D[["形", "銘柄", "選ぶ数", "回", "安定度_2023年6月から", "安定度", "2021-2023", "2024-2026", "コスト2倍", "年"]].round(2).to_string(index=False))
    print(C.round(2).to_string(index=False))


KS4 = (1, 3, 5, 10)
NAMES = {"RB": "値幅ブレイク", "S1W": "値幅ブレイク＋S1の工夫"}


def run(cache):
    """9時と21時の2回（上位 K 個ずつ）を、ニセ200回つきで確かめてランキングに足す（工夫なしの値幅ブレイクと S1の工夫つき × BTCとETH・ETH だけ）。"""
    os.makedirs(OUT, exist_ok=True)
    rows, rank_rows, rank_months, daily, picks = [], [], {}, {}, []
    yen = None
    for cn, cost in COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for fam in ("RB", "S1W"):
            for sn, coins in SETS.items():
                t0 = time.time()
                ST = P.family(fam, len(coins))
                S = {h: Session(cache, coins, h, ST, cost, null=True) for h in (0, 12)}
                if yen is None:
                    yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in S[0].F}
                rng = np.random.default_rng(zlib.crc32(f"two{cn}{fam}{sn}".encode()))
                for K in KS4:
                    W = {h: S[h].walk(K) for h in S}
                    x, x2 = 0.5 * (W[0][0] + W[12][0]), 0.5 * (W[0][1] + W[12][1])
                    nl = []
                    for _ in range(L.NNULL):
                        xs = []
                        for h in S:
                            zc = rng.integers(0, 4, len(ST))
                            xs.append(WL.walk(S[h].NZ[zc, np.arange(len(ST))], K)[0])
                        nl.append(WL._st(0.5 * (xs[0] + xs[1])))
                    nl = np.array(nl)
                    r = WL._row(x)
                    row = dict(コスト=cn, 形=fam, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2),
                               ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                               **{f"{JST[h]}だけ": WL._st(W[h][0]) for h in S},
                               月の損益の相関=float(np.corrcoef(W[0][0], W[12][0])[0, 1]))
                    rows.append(row)
                    for h in S:
                        for b, top in W[h][2].items():
                            for i, t in enumerate(top):
                                picks.append(dict(コスト=cn, 形=fam, 銘柄=sn, 選ぶ数=K, 回=JST[h], 年=2017 + b // 12, 順位=i + 1, 設定=L.key(ST[t])))
                    tr = S[0].trades(W[0][2], 0.5, cost) + S[12].trades(W[12][2], 0.5, cost)
                    tr2 = S[0].trades(W[0][2], 0.5, c2) + S[12].trades(W[12][2], 0.5, c2)
                    chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
                    sid = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}[sn]
                    meta = dict(id=f"{fam}2-{sid[0]}-{K}", 名前=f"{NAMES[fam]}・1日2回（9時と21時、上位{K}個ずつを毎年選び直す）", なかま="値幅ブレイク",
                                銘柄=sid[1], 時間足="日足（9時と21時）",
                                選び方="毎年1月に、前の月までの成績で9時の回と21時の回それぞれ選び直す" + ("。BTC の向き・連敗の翌日2倍も選べる" if fam == "S1W" else ""),
                                種類="正直", メモ="9時に始まる日足と、15分足から作った21時に始まる日足で、同じ値幅ブレイクを別々に回し、半分ずつの重みで足した",
                                追加日="2026-12-12")
                    T1, T2 = pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True)
                    er, em = RK.entry(meta, cn, T1, T2, chk, 2 * max(yen[a] for a in coins) * K / RK.RISK)
                    rank_rows.append(er)
                    rank_months[(meta["id"], cn)] = em
                    T = T1[T1.d >= pd.Timestamp("2019-01-01")]
                    daily[(cn, fam, sn, K)] = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum()
                                               .reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0),
                                               len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25), row)
                print(cn, fam, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    RK.add_entries(rank_rows, rank_months)
    with open(os.path.join(RK.tmp(cache), "two_daily.pkl"), "wb") as f:
        pickle.dump(daily, f)
    pd.set_option("display.width", 250)
    print(D[["コスト", "形", "銘柄", "選ぶ数", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "ニセが本物以上",
             "9時だけ", "21時だけ", "月の損益の相関"]].round(2).to_string(index=False))


def record(cache):
    """results.csv に4行（見た値：値幅ブレイク ETH の上位1・3個、S1の工夫つき ETH の上位3個、値幅ブレイク BTCとETH の上位1個）"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "two_daily.pkl"), "rb") as f:
        daily = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for fam, sn, K in (("RB", "ETHだけ", 1), ("RB", "ETHだけ", 3), ("S1W", "ETHだけ", 3), ("RB", "BTCとETH", 1)):
        dl, tpy, r = daily[("見た値", fam, sn, K)]
        memo = (f"値幅ブレイク（始値±k×前の日の値幅へ逆指値、次の区切りで決済）を、日本時間9時に始まる日足と21時に始まる日足（15分足から作った）で別々に回し、"
                f"それぞれ毎年1月に前の年までの成績で上位{K}個を選んで、半分ずつの重みで足す"
                + ("（S1の工夫：BTC の向き・10日の実現ボラ・連敗の翌日2倍も選べる）" if fam == "S1W" else "") + "。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}（9時だけ {r['9時だけ']:.2f}・21時だけ {r['21時だけ']:.2f}、2回の月の損益の相関 {r['月の損益の相関']:.2f}）。"
                f"ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。")
        rec(グループ="1日2回の値幅ブレイク", 計画ID="TW", 名前=f"{NAMES[fam]}・1日2回（9時と21時）を毎年選び直す（{sn}・上位{K}個ずつ・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時と21時の区切り）", コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分）",
            **{"1回の量": f"9時と21時の回でそれぞれ{K}個、1個あたり1銘柄ごとにATR1本分＝資金の0.5%÷{2 * K}"},
            メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(fam, sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "record": record}[sys.argv[2]](sys.argv[1])
