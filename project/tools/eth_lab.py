"""ETH だけの値幅ブレイクを強くできるかを、その時点までのデータだけで選ぶ形で確かめる（2026-12-12）

少ない資金（0.01ロットで数万円）で回せるのは ETH だけの形。前の回（第4〜7回）で効いた工夫のうち、ETH だけでも使えるものを
「選べる設定」として足し、毎年1月に前の月までの成績で上位 K 個を選び直す（s1_lab・wf_lab.walk と同じ決まり）。
  ・s1_lab の設定（k・平均の日数・買い/売り・値動きの条件・向き：自分/BTC）
  ・値動きの条件に「BTC の10日の実現ボラが1年の中央値より小さい日」（R15）を足して6通り
  ・勝ち負けの後の量（4通り）：そのまま／2連敗の翌日2倍（S4案）／それに加えて勝った翌日0.5倍（R02）／
                               連敗の日数で段階的に1日1.25・2日1.5・3日から2倍（R01）
  ・値動きの大きさで量（2通り）：そのまま／ATR÷始値の順位（過去1年）で3段階1.5・1.0・0.5（E07）
0.5倍や1.25倍は0.01ロットでは置けないので、始める資金はその分だけ大きくする（0.5倍・1.5倍を使う設定は2倍、1.25倍は4倍）。
比べ方は手法ランキングと同じ（2023年6月〜2026年11月、見た値と想定のコスト、ニセ200回、コスト2倍）。

python3 -I -W ignore project/tools/eth_lab.py $S/cache run      # 計算して research/eth_boost/ とランキングの表に書く
python3 -I -W ignore project/tools/eth_lab.py $S/cache record   # results.csv に書く
"""
import os
import pickle
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import wf_lab as WL  # noqa: E402
import rank_lab as RK  # noqa: E402
import s1_lab as L  # noqa: E402

RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "eth_boost")
COSTS = L.COSTS
A = "ETH"
KS = (1, 3, 5, 10)
NNULL = 200
W0 = 77
NM = VB.NM
VOLS = L.VOLS + ("静かB10",)
SIZES = ("なし", "2連敗で2倍", "2連敗で2倍・勝った翌日0.5倍", "連敗の日数で段階")
QS = ("なし", "ATRの順位で3段階")
FACTOR = {"なし": 1, "2連敗で2倍": 1, "2連敗で2倍・勝った翌日0.5倍": 2, "連敗の日数で段階": 4, "ATRの順位で3段階": 2}


def settings():
    return [(k, n, s, v, dr, z, q) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in VOLS
            for dr in (("自分", "BTC") if n else ("自分",)) for z in SIZES for q in QS]


def key(st):
    return L.key(st[:6]) + f"|{st[6]}"


def qweight(f):
    """E07：ATR÷始値の過去1年の順位（0〜1）で、静かな3分の1は1.5倍・真ん中1.0倍・荒い3分の1は0.5倍。"""
    rk = pd.Series(f["atrp"]).rolling(365, min_periods=120).rank(pct=True).to_numpy()
    return np.where(np.isnan(rk), 1.0, np.where(rk <= 1 / 3, 1.5, np.where(rk <= 2 / 3, 1.0, 0.5)))


def size_mult(R, h, z):
    """勝ち負けの後の量。前の日まで（今日は入れない）にわかっている、その設定の取引の結果だけで決める。"""
    if z == "なし":
        return 1.0
    n = h.astype(float)
    w = (h & (R > 0)).astype(float)
    m = L.mult(n, w)
    if z == "2連敗で2倍":
        return m
    if z == "2連敗で2倍・勝った翌日0.5倍":
        pn, pw = np.r_[0.0, n[:-1]], np.r_[0.0, w[:-1]]
        return m * np.where((pn >= 1) & (pw == pn), 0.5, 1.0)
    t = np.flatnonzero(h)                       # 連敗の日数で段階
    if not len(t):
        return 1.0
    loss = R[t] <= 0
    c = np.cumsum(loss)
    streak = c - np.maximum.accumulate(np.where(~loss, c, 0))
    j = np.searchsorted(t, np.arange(len(R)), side="left") - 1
    s = np.where(j >= 0, streak[np.maximum(j, 0)], 0)
    return np.select([s >= 3, s == 2, s == 1], [2.0, 1.5, 1.25], 1.0)


class Book:
    """土台の R（量の決まりの前）を、設定の前半5つごとに1回だけ計算して使い回す。"""

    def __init__(self, F, DR, cost):
        self.F, self.DR, self.cost, self.memo = F, DR, cost, {}
        self.qw = qweight(F[A])

    def base(self, st, cm=1.0, z=0):
        k = (st[:5], cm, z)
        if k not in self.memo:
            sh = L.shift_of(self.F, A, st, z) if z else 0
            self.memo[k] = L.base(self.F, A, st[:5] + ("",), {A: cm * self.cost[A]}, self.DR, sh)
        return self.memo[k]

    def series(self, st, cm=1.0, z=0):
        R, h = self.base(st, cm, z)
        R = R * size_mult(R, h, st[5])
        if st[6] != "なし":
            R = R * self.qw
        return R, h

    def monthly(self, st, cm=1.0, z=0):
        R, _ = self.series(st, cm, z)
        return np.bincount(self.F[A]["mi"], weights=R * 0.5, minlength=NM)[:NM]


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F = L.load(cache)
    DR = L.dirs(F)
    ST = settings()
    yen = RK.yen_r(pd.Series(F[A]["atr"]).dropna().iloc[-1], A)
    idx = F[A]["idx"]
    rows, picks, rank_rows, rank_months, daily = [], [], [], {}, {}
    for cn, cost in COSTS.items():
        bk = Book(F, DR, cost)
        R = np.array([bk.monthly(st) for st in ST])
        R2 = np.array([bk.monthly(st, 2.0) for st in ST])
        NZ = np.array([[bk.monthly(st, 1.0, z) for st in ST] for z in range(1, 5)])
        rng = np.random.default_rng(zlib.crc32(f"eb{cn}".encode()))
        for K in KS:
            x, pk = WL.walk(R, K)
            x2 = np.full(len(x), np.nan)
            for b, top in pk.items():
                e = min(b + 12, WL.M1)
                x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
            nl = []
            for _ in range(NNULL):
                zc = rng.integers(0, 4, len(ST))
                xn, _ = WL.walk(NZ[zc, np.arange(len(ST))], K)
                nl.append(WL._st(xn))
            nl = np.array(nl)
            r = WL._row(x)
            allp = [ST[t] for top in pk.values() for t in top]
            row = dict(コスト=cn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[W0 - 24:]), コスト2倍=WL._st(x2),
                       ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                       **{f"量：{z}": 100 * np.mean([p[5] == z for p in allp]) for z in SIZES[1:]},
                       ATRの順位で3段階=100 * np.mean([p[6] != "なし" for p in allp]),
                       BTCの静かな日=100 * np.mean([p[3] == "静かB10" for p in allp]),
                       BTCの向き=100 * np.mean([p[4] == "BTC" for p in allp]))
            rows.append(row)
            if K == 3:
                for b, top in pk.items():
                    for i, t in enumerate(top):
                        picks.append(dict(コスト=cn, 年=2017 + b // 12, 順位=i + 1, 設定=key(ST[t])))
            tr, tr2 = [], []
            for b, top in pk.items():
                y0 = pd.Timestamp(2017 + b // 12, 1, 1)
                y1 = y0 + pd.DateOffset(years=1)
                sel = np.asarray((idx >= y0) & (idx < y1))
                for t in top:
                    for cm, lst in ((1.0, tr), (2.0, tr2)):
                        Rs, h = bk.series(ST[t], cm)
                        m = sel & h
                        lst.append(pd.DataFrame(dict(d=idx[m], R=np.broadcast_to(Rs, h.shape)[m], w=1.0 / len(top), coin=A)))
            last = pk[max(pk)]
            fac = max(FACTOR[ST[t][5]] * FACTOR[ST[t][6]] for t in last) if len(last) else 1
            chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
            meta = dict(id=f"EB-ETH-{K}", 名前=f"値幅ブレイク＋量の工夫（上位{K}個を毎年選び直す）", なかま="値幅ブレイク", 銘柄="ETH",
                        時間足="日足", 選び方="毎年1月に、前の月までの成績で選び直す。勝ち負けの後の量・ATRの順位での量も選べる", 種類="正直",
                        メモ="ETH だけ。S1 の工夫に、第4〜7回の量の工夫（R01・R02・E07）と BTC の静かな日（R15）を選べる形で足した")
            T1, T2 = pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True)
            er, em = RK.entry(meta, cn, T1, T2, chk, yen * K * fac / RK.RISK)
            rank_rows.append(er)
            rank_months[(meta["id"], cn)] = em
            T = T1[T1.d >= pd.Timestamp("2019-01-01")]
            daily[(cn, K)] = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum()
                              .reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0),
                              len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25), row, fac)
        print(cn, "おわり", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    RK.add_entries(rank_rows, rank_months)
    with open(os.path.join(RK.tmp(cache), "eth_daily.pkl"), "wb") as f:
        pickle.dump(daily, f)
    pd.set_option("display.width", 250)
    print(D.drop(columns=[c for c in D.columns if c in ("年", "落ち込み", "プラスの年", "2019-2020")]).round(2).to_string(index=False))


def record(cache):
    """results.csv に4行（上位3個と上位10個、想定と見た値）"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "eth_daily.pkl"), "rb") as f:
        daily = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = {"想定": "往復 ETH 0.05%", "見た値": f"往復 ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"}
    for cn in ("想定", "見た値"):
        for K in (3, 10):
            dl, tpy, r, fac = daily[(cn, K)]
            memo = (f"値幅ブレイク（毎日9時に始値±k×前の日の値幅へ逆指値、翌朝9時に決済）の設定に、S1 の工夫と第4〜7回の量の工夫（2連敗の翌日2倍・"
                    f"勝った翌日0.5倍・連敗の日数で段階・ATRの順位で3段階）と BTC の静かな日を選べる形で足し、毎年1月に前の年までの成績で上位{K}個を選ぶ。"
                    f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                    f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                    f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。いちばん新しい年の設定では0.01ロットの{fac}倍が1単位。")
            rec(グループ="ETHだけを強くする確かめ", 計画ID="EB", 名前=f"ETHだけの値幅ブレイク＋量の工夫を毎年選び直す（上位{K}個・{cn}のコスト）",
                銘柄="ETH", 時間足="日足（日本時間9時区切り）", コストの前提=f"Vantage CFD（{ctxt[cn]}、買いはスワップ年30%を1晩分）",
                **{"1回の量": f"選んだ{K}個を同じ重み（1個あたりATR1本分＝資金の0.5%÷{K}。量の決まりを選んだ設定はその倍率を掛ける）"},
                メモ=memo, **metrics_row(dl, tpy))
            m = metrics_row(dl, tpy)
            print(cn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"run": run, "record": record}[sys.argv[2]](sys.argv[1])
