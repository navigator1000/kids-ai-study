"""前の候補（S1・S4案・R03）を、その時点までのデータだけで選ぶ形にして確かめる

値幅ブレイク（日足、vb_lab と同じ作り）に、前の候補で効いた工夫を「選べる設定」として足し、
毎年1月に前の月までの成績で選び直す（wf_lab.walk と同じ決まり）。
  ・向き：自分の平均（今まで）／BTC の平均（S1 の「ETH も BTC の向き」）
  ・量：そのまま／直近2日に取った取引が全部負けなら翌日2倍（S4案）／2銘柄の負けを合わせて数える（R03、BTCとETHの組だけ）
  ・値動きの条件：vb_lab の3通り（なし・静か・荒い。ATR÷始値で判定）に、S1 で使った決め方
    （10日の値動きのばらつき＝実現ボラが、過去1年の中央値より小さい日／以上の日）の2通りを足した5通り
比べ方は手法ランキングと同じ（2023年6月〜2026年11月、見た値と想定のコスト、ニセ200回、コスト2倍）。
参考として、全部の期間を見てから選んだ S1・S4案・R03 をそのまま計算した成績も出す。

python3 -I -W ignore project/tools/s1_lab.py $S/cache run      # 計算して research/s1_honest/ とランキングの表に書く
python3 -I -W ignore project/tools/s1_lab.py $S/cache record   # results.csv に書く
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

RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "s1_honest")
COSTS = {"見た値": RK.COST["見た値"], "想定": RK.COST["想定"]}   # 見た値は research/spread_obs.csv の平均
SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH")}
KS = (1, 3, 5, 10)
NNULL = 200
W0 = 77
NM = VB.NM
VOLS = VB.VOLS + ("静か10", "荒い10")  # 10 は「10日の実現ボラで判定」（S1・E05 と同じ）


def settings(sn):
    sizes = ("なし", "2連敗で2倍") + (("2連敗で2倍・合わせて",) if len(SETS[sn]) > 1 else ())
    return [(k, n, s, v, dr, z) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in VOLS
            for dr in (("自分", "BTC") if n else ("自分",)) for z in sizes]


def key(st):
    k, n, s, v, dr, z = st
    return f"k{k}|{f'{n}日平均' if n else '平均なし'}|{'買い' if s > 0 else '売り'}|{v}|向き{dr}|{z}"


def load(cache):
    """vb_lab の特徴に、10日の実現ボラ（前日までの終値の対数変化のばらつき）と、その過去1年の中央値を足す。"""
    F = {a: VB.feats(VB.load(cache, a)) for a in ("BTC", "ETH")}
    for f in F.values():
        rv = np.log(pd.Series(f["c"])).diff().rolling(10).std().shift(1)
        f["rv"], f["rvmed"] = rv.to_numpy(), rv.rolling(365, min_periods=200).median().to_numpy()
    # BTC の10日の実現ボラを各銘柄の日付にそろえたもの（eth_lab の「静かB10」で使う）
    b = {x: pd.Series(F["BTC"][x], F["BTC"]["idx"]) for x in ("rv", "rvmed")}
    for f in F.values():
        f["brv"], f["brvmed"] = (b[x].reindex(f["idx"]).to_numpy() for x in ("rv", "rvmed"))
    return F


def dirs(F):
    """「始値が n 日平均より上か」（+1／−1／0）。自分の分と、BTC の分を各銘柄の日付にそろえたもの。"""
    own = {(a, n): np.sign(np.nan_to_num(F[a]["o"] - F[a]["ma"][n])) for a in F for n in VB.NS[1:]}
    btc = {(a, n): pd.Series(own[("BTC", n)], index=F["BTC"]["idx"]).reindex(F[a]["idx"]).fillna(0.0).to_numpy()
           for a in F for n in VB.NS[1:]}
    return own, btc


def base(F, a, st, cost, DR, shift=0):
    """1つの設定・1銘柄の毎日の R と、入った日の印（量の決まりの前）。shift≠0 はニセ（入る日をずらし、始値で入る）。"""
    k, n, s, v, dr, _ = st
    f, cost = F[a], cost[a]
    o, h, c, l, atr, rng = f["o"], f["h"], f["c"], f["l"], f["atr"], f["rng"]
    with np.errstate(invalid="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(f["med"])
        if n:
            ok &= s * DR[1 if dr == "BTC" else 0][(a, n)] > 0
        if v == "静か":
            ok &= f["atrp"] <= f["med"]
        elif v == "荒い":
            ok &= f["atrp"] > f["med"]
        elif v == "静か10":
            ok &= f["rv"] < f["rvmed"]
        elif v == "荒い10":
            ok &= f["rv"] >= f["rvmed"]
        elif v == "静かB10":
            ok &= f["brv"] < f["brvmed"]
        trig = o + s * k * rng
        hit = ok & ((h >= trig) if s > 0 else (l <= trig))
        e = trig
        if shift:
            hit = np.roll(hit, shift) & (atr > 0)
            e = o
        R = np.where(hit, (s * (c - e) - cost * e - (VB.SWAP / 36500 * e if s > 0 else 0.0)) / atr, 0.0)
    return np.nan_to_num(R), hit


def last2(v):
    c = np.r_[0.0, np.cumsum(v)]
    d = np.arange(len(v))
    return c[d] - c[np.maximum(0, d - 2)]


def mult(n, w):
    """前の2日（今日は入れない）に取引があって、全部負けなら2倍"""
    return 1.0 + ((last2(n) >= 1) & (last2(w) == 0))


def apply_size(F, parts, rule, cal):
    """parts：銘柄→(R, hit, 重み)の並び。rule に合わせて R に倍率を掛ける（取った取引の勝ち負けで数える）。"""
    if rule == "なし":
        return parts
    nw = {}
    for a, lst in parts.items():
        n = sum(h.astype(float) for _, h, _ in lst)
        w = sum((h & (R > 0)).astype(float) for R, h, _ in lst)
        nw[a] = (n, w)
    if rule == "2連敗で2倍":
        m = {a: mult(*nw[a]) for a in parts}
    else:
        tn = sum(pd.Series(nw[a][0], F[a]["idx"]).reindex(cal, fill_value=0.0) for a in parts).to_numpy()
        tw = sum(pd.Series(nw[a][1], F[a]["idx"]).reindex(cal, fill_value=0.0) for a in parts).to_numpy()
        mm = pd.Series(mult(tn, tw), cal)
        m = {a: mm.reindex(F[a]["idx"]).to_numpy() for a in parts}
    return {a: [(R * m[a], h, wt) for R, h, wt in lst] for a, lst in parts.items()}


def setting_parts(F, coins, st, cost, DR, cal, shifts=None):
    parts = {a: [base(F, a, st, cost, DR, shifts[a] if shifts else 0) + (1.0,)] for a in coins}
    return apply_size(F, parts, st[5], cal)


def monthly(F, parts):
    return sum(np.bincount(F[a]["mi"], weights=R * wt * 0.5, minlength=NM)[:NM] for a, lst in parts.items() for R, _, wt in lst)


def shift_of(F, a, st, z):
    n = len(F[a]["o"])
    return int(np.random.default_rng(zlib.crc32(f"{a}{key(st[:5] + ('',))}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))


def trades(F, parts, y0, y1, w0):
    out = []
    for a, lst in parts.items():
        idx = F[a]["idx"]
        for R, h, wt in lst:
            sel = np.asarray(h & (idx >= y0) & (idx < y1))
            out.append(pd.DataFrame(dict(d=idx[sel], R=R[sel], w=w0 * wt, coin=a)))
    return out


def fixed_parts(F, coins, cost, DR, cal, rule):
    """S1：k0.8・5日平均（向きは BTC）・静かな日だけ、買い×1＋売り×0.5。S4案・R03 は量の決まりを足したもの。"""
    parts = {}
    for a in coins:
        RL, hL = base(F, a, (0.8, 5, 1, "静か10", "BTC", ""), cost, DR)
        RS, hS = base(F, a, (0.8, 5, -1, "静か10", "BTC", ""), cost, DR)
        parts[a] = [(RL, hL, 1.0), (RS, hS, 0.5)]
    return apply_size(F, parts, rule, cal)


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F = load(cache)
    DR = dirs(F)
    cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in F}
    rows, picks, rank_rows, rank_months, daily = [], [], [], {}, {}
    for cn, cost in COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for sn, coins in SETS.items():
            ST = settings(sn)
            R = np.array([monthly(F, setting_parts(F, coins, st, cost, DR, cal)) for st in ST])
            R2 = np.array([monthly(F, setting_parts(F, coins, st, c2, DR, cal)) for st in ST])
            NZ = np.array([[monthly(F, setting_parts(F, coins, st, cost, DR, cal, {a: shift_of(F, a, st, z) for a in coins}))
                            for st in ST] for z in range(1, 5)])
            rng = np.random.default_rng(zlib.crc32(f"s1{cn}{sn}".encode()))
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
                row = dict(コスト=cn, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[W0 - 24:]), コスト2倍=WL._st(x2),
                           ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                           BTCの向きを選んだ割合=100 * np.mean([p[4] == "BTC" for p in allp]),
                           連敗で2倍を選んだ割合=100 * np.mean([p[5] != "なし" for p in allp]),
                           静かな日だけを選んだ割合=100 * np.mean([p[3] in ("静か", "静か10") for p in allp]))
                rows.append(row)
                if K == 3:
                    for b, top in pk.items():
                        for i, t in enumerate(top):
                            picks.append(dict(コスト=cn, 銘柄=sn, 年=2017 + b // 12, 順位=i + 1, 設定=key(ST[t])))
                # ランキングの表に載せる取引の一覧
                tr, tr2 = [], []
                for b, top in pk.items():
                    y0 = pd.Timestamp(2017 + b // 12, 1, 1)
                    y1 = y0 + pd.DateOffset(years=1)
                    for t in top:
                        tr += trades(F, setting_parts(F, coins, ST[t], cost, DR, cal), y0, y1, 1.0 / len(top))
                        tr2 += trades(F, setting_parts(F, coins, ST[t], c2, DR, cal), y0, y1, 1.0 / len(top))
                chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
                sid = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}[sn]
                meta = dict(id=f"S1W-{sid[0]}-{K}", 名前=f"値幅ブレイク＋S1の工夫（上位{K}個を毎年選び直す）", なかま="値幅ブレイク", 銘柄=sid[1],
                            時間足="日足", 選び方="毎年1月に、前の月までの成績で選び直す。BTC の向き・連敗の翌日2倍も選べる", 種類="正直",
                            メモ="値幅ブレイクの設定に、前の候補 S1・S4案・R03 の工夫を選べる形で足したもの")
                er, em = RK.entry(meta, cn, pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True), chk,
                                  max(yen[a] for a in coins) * K / RK.RISK)
                rank_rows.append(er)
                rank_months[(meta["id"], cn)] = em
                T = pd.concat(tr, ignore_index=True)
                T = T[T.d >= pd.Timestamp("2019-01-01")]
                daily[(cn, sn, K)] = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum()
                                      .reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0),
                                      len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25), row)
            print(cn, sn, "おわり", flush=True)
        # 参考：全部の期間を見てから選んだ S1・S4案・R03（BTC と ETH）
        for rule, rid, nm in (("なし", "REF-S1", "S1（ETH も BTC の向き＋静かな日だけ・固定）"),
                              ("2連敗で2倍", "REF-S4", "S4案（S1＋2連敗の翌日2倍・固定）"),
                              ("2連敗で2倍・合わせて", "REF-R03", "R03（S4案の負けを2銘柄合わせて数える・固定）")):
            p1 = fixed_parts(F, ("BTC", "ETH"), cost, DR, cal, rule)
            p2 = fixed_parts(F, ("BTC", "ETH"), c2, DR, cal, rule)
            t0, t1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2027-01-01")
            meta = dict(id=rid, 名前=nm, なかま="値幅ブレイク", 銘柄="BTC・ETH", 時間足="日足", 選び方="前の検証で、全部の期間を見てから選んだ形",
                        種類="参考", メモ="k0.8・5日平均（向きは BTC）・静かな日（10日の実現ボラが1年の中央値より小さい日）だけ、買い×1＋売り×0.5")
            er, em = RK.entry(meta, cn, pd.concat(trades(F, p1, t0, t1, 1.0), ignore_index=True),
                              pd.concat(trades(F, p2, t0, t1, 1.0), ignore_index=True), None, max(yen.values()) / RK.RISK)
            rank_rows.append(er)
            rank_months[(rid, cn)] = em
            full = monthly(F, p1)
            rows.append(dict(コスト=cn, 銘柄="BTCとETH", 選ぶ数=-1, 形=nm, 安定度_全期間=VB.stab(full[(F["BTC"]["mi"].min() + 1):WL.M1]),
                             **WL._row(full[24:WL.M1]), 安定度_2023年6月から=VB.stab(full[W0:WL.M1])))
    D = pd.DataFrame(rows)
    D["形"] = D["形"].where(D["選ぶ数"] < 0, D["選ぶ数"].map(lambda k: f"毎年選び直す・上位{k}個"))
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    RK.add_entries(rank_rows, rank_months)
    with open(os.path.join(RK.tmp(cache), "s1_daily.pkl"), "wb") as f:
        pickle.dump(daily, f)
    pd.set_option("display.width", 250)
    cols = ["コスト", "銘柄", "形", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "ニセが本物以上",
            "BTCの向きを選んだ割合", "連敗で2倍を選んだ割合", "静かな日だけを選んだ割合", "安定度_全期間"]
    print(D[[c for c in cols if c in D]].round(2).to_string(index=False))


def record(cache):
    """results.csv に4行（前の回の BT 行と同じ組：ETH だけ・上位3個と、BTCとETH・上位10個、想定と見た値）"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "s1_daily.pkl"), "rb") as f:
        daily = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = {"想定": "往復 BTC・ETH 0.05%", "見た値": f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"}
    for cn, sn, K in (("想定", "ETHだけ", 3), ("見た値", "ETHだけ", 3), ("想定", "BTCとETH", 10), ("見た値", "BTCとETH", 10)):
        dl, tpy, r = daily[(cn, sn, K)]
        memo = (f"値幅ブレイク（毎日9時に始値±k×前の日の値幅へ逆指値、翌朝9時に決済）の設定に、前の候補の工夫（向きを BTC の平均で見る・"
                f"10日の実現ボラで静かな日／荒い日を分ける・直近2日に取った取引が全部負けなら翌日2倍・2銘柄の負けを合わせて数える）を選べる形で足し、毎年1月に前の年までの成績で上位{K}個を選ぶ。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。選ばれた設定のうち BTC の向き{r['BTCの向きを選んだ割合']:.0f}%・"
                f"連敗で2倍{r['連敗で2倍を選んだ割合']:.0f}%・静かな日だけ{r['静かな日だけを選んだ割合']:.0f}%。")
        rec(グループ="前の候補の正直な確かめ", 計画ID="S1W", 名前=f"値幅ブレイク＋S1の工夫を毎年選び直す（{sn}・上位{K}個・{cn}のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）", コストの前提=f"Vantage CFD（{ctxt[cn]}、買いはスワップ年30%を1晩分）",
            **{"1回の量": f"選んだ{K}個を同じ重み（1個あたり、1銘柄ごとにATR1本分＝資金の0.5%÷{K}。連敗の翌日2倍を選んだ設定はその日だけ2倍）"},
            メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(cn, sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    cache, mode = sys.argv[1], sys.argv[2]
    dict(run=run, record=record)[mode](cache)
