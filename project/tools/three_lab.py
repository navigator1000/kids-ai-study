#!/usr/bin/env python3
"""値幅ブレイクを1日3回（日本時間9時・15時・21時）に分けて回す形を、毎年選び直す正直な形で確かめる（2026-12-13）。

前の two_lab.py では、9時と21時の2回に分けると、ETH だけ・上位1個で弱点だった2021〜23年が0.17→0.76に良くなり、
始める資金約7.8万円の★（RB2-ETH-1）になった。持ち続ける決済の確かめ（hb_lab.py）で、値幅ブレイクのもうけはブレイクした日のうちに
出ることもわかった。そこで、取引の時刻をさらに分けると、同じ性質の取引を別々の時刻で重ねられ、月の損益がならされるかを確かめる。

決まり（流す前に決めたもの）
  回：日本時間9時・15時・21時に始まる日足（15時と21時は15分足から作る。two_lab.py と同じ）。起きている時間に6時間おきに置ける3つ。
  設定：two_lab.py と同じ（値幅ブレイク288通り「RB」と、値幅ブレイク＋S1の工夫「S1W」）。それぞれの回で、毎年1月に前の月までの成績で
        上位 K 個（K＝1・3・5・10）を選び直し、3つの回を3分の1ずつの重みで足す（1回あたりの量も3分の1）。
  銘柄：ETH だけ・BTC と ETH。コスト：ランキングと同じ見た値と想定。始める資金は1回だけの形の3倍。
  ニセ：回ごとに、入る日をずらした4通りから設定ごとにでたらめに1つ選び、同じ選び直しを200回（two_lab.py と同じ作り）。
  ★：ランキングと同じ（2019年から1.0以上・ニセの95%点より上・2021〜23年と2024〜26年が0.5以上・コスト2倍で0.5以上）。
  比べる相手：同じ計算の中の2回（9時と21時）＝ランキングの RB2・S1W2 と、1回ずつ。

使い方：python3 -I -W ignore project/tools/three_lab.py <キャッシュ> run|rank_add|record（rank_add と record は run のあと）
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
import two_lab as TL  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "three_sessions")
JST3 = {0: "9時", 6: "15時", 12: "21時"}
SETS, COSTS, KS4, NAMES = TL.SETS, TL.COSTS, TL.KS4, TL.NAMES
SID = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    rows, rank_rows, rank_months, daily, picks = [], [], {}, {}, []
    yen = None
    for cn, cost in COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for fam in ("RB", "S1W"):
            for sn, coins in SETS.items():
                t0 = time.time()
                ST = P.family(fam, len(coins))
                S = {h: TL.Session(cache, coins, h, ST, cost, null=True) for h in JST3}
                if yen is None:
                    yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in S[0].F}
                rng = np.random.default_rng(zlib.crc32(f"three{cn}{fam}{sn}".encode()))
                for K in KS4:
                    W = {h: S[h].walk(K) for h in S}
                    x = sum(W[h][0] for h in S) / 3
                    x2 = sum(W[h][1] for h in S) / 3
                    two = 0.5 * (W[0][0] + W[12][0])
                    two2 = 0.5 * (W[0][1] + W[12][1])
                    nl = []
                    for _ in range(L.NNULL):
                        xs = []
                        for h in S:
                            zc = rng.integers(0, 4, len(ST))
                            xs.append(WL.walk(S[h].NZ[zc, np.arange(len(ST))], K)[0])
                        nl.append(WL._st(sum(xs) / 3))
                    nl = np.array(nl)
                    r = WL._row(x)
                    rt = WL._row(two)
                    row = dict(コスト=cn, 形=fam, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2),
                               ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                               **{f"{JST3[h]}だけ": WL._st(W[h][0]) for h in S},
                               **{f"2回_{k_}": v for k_, v in rt.items() if k_ in ("安定度", "2021-2023", "2024-2026")},
                               **{"2回_安定度_2023年6月から": VB.stab(two[VB.W0 - 24:]), "2回_コスト2倍": WL._st(two2)},
                               相関_9時と15時=float(np.corrcoef(W[0][0], W[6][0])[0, 1]), 相関_9時と21時=float(np.corrcoef(W[0][0], W[12][0])[0, 1]),
                               相関_15時と21時=float(np.corrcoef(W[6][0], W[12][0])[0, 1]),
                               **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                               始める資金=3 * max(yen[a] for a in coins) * K / RK.RISK)
                    row["判定"] = "★" if (r["安定度"] >= 1.0 and r["安定度"] > row["ニセの95点"] and r["2021-2023"] >= 0.5
                                         and r["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5) else "×"
                    rows.append(row)
                    print(cn, fam, sn, K, "3回", [round(row[c_], 2) for c_ in ("安定度", "2021-2023", "2024-2026", "コスト2倍", "ニセの95点")],
                          "2回", [round(row[c_], 2) for c_ in ("2回_安定度", "2回_2021-2023", "2回_2024-2026", "2回_コスト2倍")], row["判定"], flush=True)
                    for h in S:
                        for b, top in W[h][2].items():
                            for i, t in enumerate(top):
                                picks.append(dict(コスト=cn, 形=fam, 銘柄=sn, 選ぶ数=K, 回=JST3[h], 年=2017 + b // 12, 順位=i + 1, 設定=L.key(ST[t])))
                    tr = sum((S[h].trades(W[h][2], 1 / 3, cost) for h in S), [])
                    tr2 = sum((S[h].trades(W[h][2], 1 / 3, c2) for h in S), [])
                    chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
                    meta = dict(id=f"{fam}3-{SID[sn][0]}-{K}", 名前=f"{NAMES[fam]}・1日3回（9時・15時・21時、上位{K}個ずつを毎年選び直す）",
                                なかま="値幅ブレイク", 銘柄=SID[sn][1], 時間足="日足（9時・15時・21時）",
                                選び方="毎年1月に、前の月までの成績で9時・15時・21時の回それぞれ選び直す" + ("。BTC の向き・連敗の翌日2倍も選べる" if fam == "S1W" else ""),
                                種類="正直", メモ="9時に始まる日足と、15分足から作った15時・21時に始まる日足で、同じ値幅ブレイクを別々に回し、3分の1ずつの重みで足した",
                                追加日="2026-12-13")
                    T1, T2 = pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True)
                    er, em = RK.entry(meta, cn, T1, T2, chk, row["始める資金"])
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
    pd.DataFrame(rank_rows).to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    with open(os.path.join(RK.tmp(cache), "three_run.pkl"), "wb") as f:
        pickle.dump(dict(rank_rows=rank_rows, rank_months=rank_months, daily=daily), f)
    pd.set_option("display.width", 320)
    print(D[["コスト", "形", "銘柄", "選ぶ数", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "ニセが本物以上",
             "9時だけ", "15時だけ", "21時だけ", "2回_安定度", "2回_2021-2023", "2回_安定度_2023年6月から", "始める資金", "判定"]].round(2).to_string(index=False))


def rank_add(cache, ids=""):
    """ランキングに足す（ids：足す id をカンマでつないだもの。空なら全部）。"""
    with open(os.path.join(RK.tmp(cache), "three_run.pkl"), "rb") as f:
        d = pickle.load(f)
    want = set(ids.split(",")) if ids else None
    rows = [r for r in d["rank_rows"] if want is None or r["id"] in want]
    months = {k: v for k, v in d["rank_months"].items() if want is None or k[0] in want}
    RK.add_entries(rows, months)
    print("ランキングに足した", len(rows), sorted({r["id"] for r in rows}))


def record(cache, which="RB|ETHだけ|1,S1W|ETHだけ|1,RB|BTCとETH|1"):
    """results.csv に書く（見た値）。which：形|銘柄|選ぶ数 をカンマでつないだもの。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "three_run.pkl"), "rb") as f:
        daily = pickle.load(f)["daily"]
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for item in which.split(","):
        fam, sn, K = item.split("|")
        K = int(K)
        dl, tpy, r = daily[("見た値", fam, sn, K)]
        memo = (f"値幅ブレイク（始値±k×前の日の値幅へ逆指値、次の区切りで決済）を、日本時間9時・15時・21時に始まる日足（15時と21時は15分足から作った）で別々に回し、"
                f"それぞれ毎年1月に前の年までの成績で上位{K}個を選んで、3分の1ずつの重みで足す"
                + ("（S1の工夫：BTC の向き・10日の実現ボラ・連敗の翌日2倍も選べる）" if fam == "S1W" else "") + "。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}（9時だけ {r['9時だけ']:.2f}・15時だけ {r['15時だけ']:.2f}・21時だけ {r['21時だけ']:.2f}、"
                f"2回（9時と21時）{r['2回_安定度']:.2f}）。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。判定：{r['判定']}。")
        rec(記録日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat(), グループ="1日3回の値幅ブレイク", 計画ID="TH", 名前=f"{NAMES[fam]}・1日3回（9時・15時・21時）を毎年選び直す（{sn}・上位{K}個ずつ・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時・15時・21時の区切り）", コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分）",
            **{"1回の量": f"3つの回でそれぞれ{K}個、1個あたり1銘柄ごとにATR1本分＝資金の0.5%÷{3 * K}"},
            メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(fam, sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"run": run, "rank_add": lambda c: rank_add(c, *sys.argv[3:]), "record": lambda c: record(c, *sys.argv[3:])}[sys.argv[2]](sys.argv[1])
