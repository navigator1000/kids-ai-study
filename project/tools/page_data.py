#!/usr/bin/env python3
"""ランキングのページ（Data 型）に添えるデータのうち、ほかの検証の結果から作るものを書き出す。計算はしない（数字は各検証の CSV のまま、または2倍するだけ）。

使い方: python3 -I project/tools/page_data.py
出力：
  research/rank/dash_plan.json       オススメの形（RB2-BE-1）を 1R＝資金の0.5・1・2%で回す時の、要る資金と見込み
                                     （risk_size/result.csv・start_time/risk12.csv・start_time/grid.csv。含み損も入れた落ち込みは reb_combo/intraday.csv）
  research/rank/dash_picks.json      同じ形が毎年1月に選んだ設定（start_time/picks.csv）
  research/rank/dash_lines.json      同じ形の始まりの時刻だけを変えた12組の、損益の積み上がり（start_time/months.csv。1R＝1%、複利なし）
  research/scalping/dash_scalping.json   スキャルピングのやり方ごとに、いちばん良かった行（scalping/ranking.csv）
  research/scalping2/dash_reb.json       荒れた時の逆張りを BTC と ETH で毎年選び直した9つの形（scalping2/wf.csv）
  research/scalping2/dash_rebcoins.json  同じ決まりを13銘柄に当てた結果（scalping2/coins.csv・pool.csv）
  research/reb_combo/dash_rebmix.json    オススメの形に荒れた時の逆張りを足した時の見込み（reb_combo/stress.csv・forms.csv・extra.csv）
  research/reb_combo/dash_rebyears.json  足した分の年ごとの損益（reb_combo/b_years.csv）
  research/scalping3/dash_gold.json      金のスキャルピング：先に決めた本命1本と、ほかのやり方ごとにいちばん良かった行（scalping3/main.csv・table.csv）
  research/scalping3/dash_goldreb.json   荒れた時の逆張りを金に当てた時の1回の平均（scalping3/reb_gold.csv の5分足・値幅0.12%以上）
"""
import json
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research")


def rd(*p, **k):
    return pd.read_csv(os.path.join(RES, *p), **k)


def r2(v, n=2):
    return None if pd.isna(v) else round(float(v), n) + 0.0


def save(rows, *p):
    with open(os.path.join(RES, *p), "w", encoding="utf-8") as f:
        json.dump({"rows": rows}, f, ensure_ascii=False)
    print("/".join(p), len(rows), os.path.getsize(os.path.join(RES, *p)))


def plan():
    R = rd("risk_size", "result.csv")
    R = R[(R["費用"] == "仕様どおり") & (R["形"] == "RB2-BE-1")].set_index("一R")
    C = rd("risk_size", "capital.csv")
    C = C[C["形"] == "RB2-BE-1"].set_index("一R")["要る資金"]
    T = rd("start_time", "risk12.csv")
    T = T[T["形"] == "RB2-BE-1"]
    G = rd("start_time", "grid.csv")
    I = rd("reb_combo", "intraday.csv").set_index("時刻")     # 1R＝1%、もうけを足さずに1分ごとに数えた値
    yc = "年"
    assert len(G) == 144 and T["時刻"].nunique() == 12
    rows = []
    for k, x in (("0.5%", 1), ("1%", 2), ("2%", 4)):
        t = T[T["一R"] == k]
        cap, lo, hi, dd = C[k] / 1e4, t["一年の増え方_複利"].median(), G[yc].median() * x, t["いちばん大きい落ち込み"].median()
        n = t["目安"].value_counts()
        rows.append({"key": k, "一R": k, "要る資金": r2(cap, 1), "年_低": r2(lo, 1), "年_高": r2(hi, 1), "円_低": r2(cap * lo / 100, 1), "円_高": r2(cap * hi / 100, 1),
                     "落ち込み": r2(dd, 1), "円_落ち込み": r2(cap * dd / 100, 1), "丸": int(n.get("○", 0)), "三角": int(n.get("△", 0)), "ばつ": int(n.get("×", 0)),
                     "いちばん悪い回": r2(R.at[k, "いちばん悪い回"], 1), "円_悪い回": r2(cap * R.at[k, "いちばん悪い回"] / 100, 1)})
        if k == "1%":
            v = I["Aだけ_落ち込み"].median()
            rows[-1].update({"含み損も_落ち込み": r2(v, 1), "含み損も_円": r2(cap * v / 100, 1), "含み損も_今の組": r2(I.at["9時と21時", "Aだけ_落ち込み"], 1),
                             "悪い24時間": r2(I["Aだけ_最悪の24時間"].median(), 1)})
    save(rows, "rank", "dash_plan.json")


def picks():
    P = rd("start_time", "picks.csv")
    rows = []
    for _, r in P[P["始まり"].isin(["9時", "21時"])].iterrows():
        k, ma, side, vol, own, size = r["設定"].split("|")
        rows.append({"key": f"{r['選んだ年']}-{r['始まり']}", "年": int(r["選んだ年"]), "回": {"9時": "朝9時", "21時": "夜21時"}[r["始まり"]], "倍率": float(k[1:]),
                     "平均": None if ma == "平均なし" or ma == "なし" else int(ma.replace("日平均", "")), "向き": f"{side}だけ", "値動きの条件": vol})
        assert own == "向き自分" and size == "なし"
    assert len(rows) == 16
    save(rows, "rank", "dash_picks.json")


def lines():
    M = rd("start_time", "months.csv").set_index("月")
    rows = []
    for c in [c for c in M.columns if c.startswith("RB2-BE-1｜")]:
        cum = 0.0
        for m, v in M[c].items():
            cum += 2 * v
            rows.append({"key": f"{c.split('｜')[1]}｜{m}", "組": c.split("｜")[1], "月": m, "損益": r2(2 * v, 3), "累計": r2(cum, 3)})
    assert len(rows) == 12 * 95
    save(rows, "rank", "dash_lines.json")


def why(r, names):
    """★に届かない理由（線に届かなかったもの）"""
    out = [t for t, v, lim in names if not r[v] >= lim]
    return "・".join(out)


def scalping():
    R = rd("scalping", "ranking.csv")
    assert len(R) == 243 and not (R["判定"] == "★").any()
    B = R.sort_values("安定度_2019年から", ascending=False, kind="stable").groupby("なかま", sort=False).head(1)
    names = (("2019年から", "安定度_2019年から", 1.0), ("2021〜23年", "前半_2021から23", 0.5), ("2024〜26年", "後半_2024から26", 0.5), ("費用2倍", "費用2倍", 0.5))
    rows = []
    for i, (_, r) in enumerate(B.iterrows()):
        none = r["年の取引回数"] == 0
        g = lambda c, n=2: None if none else r2(r[c], n)
        rows.append({"key": r["なかま"], "順位": i + 1, "やり方": r["名前"], "銘柄": r["銘柄"], "選ぶ数": int(r["選ぶ数"]), "判定": r["判定"], "費用の前": g("費用の前の安定度"),
                     "安定度": g("安定度_2019年から"), "前の期間": g("前半_2021から23"), "後の期間": g("後半_2024から26"), "費用2倍": g("費用2倍"), "一分遅れ": g("一分遅れ"),
                     "年": g("年の増え方パーセント", 1), "落ち込み": g("最大の落ち込みパーセント", 1), "勝率": g("勝率", 0), "年の取引回数": int(r["年の取引回数"]),
                     "届かなかった線": "選べる設定がなく、取引なし" if none else why(r, names)})
    save(rows, "scalping", "dash_scalping.json")


def reb():
    W = rd("scalping2", "wf.csv").sort_values("安定度_2019年から", ascending=False, kind="stable")
    names = (("2019年から", "安定度_2019年から", 1.0), ("2021〜23年", "前半_2021から23", 0.5), ("2024〜26年", "後半_2024から26", 0.5), ("費用2倍", "費用2倍", 0.5))
    rows = []
    for i, (_, r) in enumerate(W.iterrows()):
        rows.append({"key": r["形"], "順位": i + 1, "形": r["形"], "銘柄": r["銘柄"], "選ぶ数": int(r["選ぶ数"]), "判定": r["判定"], "安定度": r2(r["安定度_2019年から"]),
                     "前の期間": r2(r["前半_2021から23"]), "後の期間": r2(r["後半_2024から26"]), "費用2倍": r2(r["費用2倍"]), "費用3倍": r2(r["費用3倍"]),
                     "五分遅れ": r2(r["五分遅れ"]), "年": r2(r["年の増え方パーセント"], 1), "落ち込み": r2(r["最大の落ち込みパーセント"], 1), "年の取引回数": int(r["年の取引回数"]),
                     "届かなかった線": why(r, names)})
    save(rows, "scalping2", "dash_reb.json")
    C, P = rd("scalping2", "coins.csv"), rd("scalping2", "pool.csv")
    C["種類"] = np.where(C["銘柄"] == "ETH", "見つけた銘柄", np.where(C["銘柄"] == "BTC", "見つける時に見た", "見ていない"))
    C = C.sort_values("一回の平均_費用の後", ascending=False)
    C = pd.concat([C[C["種類"] == "見ていない"], C[C["種類"] != "見ていない"]])
    P = P[P["銘柄"] == "見ていない11銘柄"].assign(種類="まとめ")
    rows = []
    for _, r in pd.concat([C, P]).iterrows():
        rows.append({"key": r["銘柄"], "銘柄": r["銘柄"], "種類": r["種類"], "回数": int(r["取引回数"]), "平均": r2(r["一回の平均_費用の後"]), "t値": r2(r["t値_費用の後"], 1),
                     "勝率": r2(r["勝率_費用の後"], 0), "前の期間": r2(r["年2021から23"]), "後の期間": r2(r["年2024から26"]), "買い": r2(r["買いの平均_費用の後"]),
                     "売り": r2(r["売りの平均_費用の後"]), "一番の負け": r2(r["一番の負けパーセント"], 1)})
    assert len(rows) == 14 and sum(x["平均"] > 0 for x in rows if x["種類"] == "見ていない") == 10
    save(rows, "scalping2", "dash_rebcoins.json")


def rebmix():
    S, F, E = rd("reb_combo", "stress.csv").set_index("足すもの"), rd("reb_combo", "forms.csv").iloc[0], rd("reb_combo", "extra.csv").set_index("項目")["数字"]
    assert F["足すもの"] == "なし（A だけ）"
    rows = []
    for key, t, r in (("だけ", "オススメの形だけ", F), ("一緒", "一緒に回す", S.loc["費用1倍・遅れなし"]), ("手で", "一緒に回す（人の手で）", S.loc["手で回す（0〜7時は見送り・5分遅れ）"])):
        rows.append({"key": key, "回し方": t, "安定度": r2(r["見込み"]), "上乗せ": r2(r["上乗せ"]), "年": r2(r["一年パーセント"], 1), "円": r2(r["一年の円_97万5千円"] / 1e4, 1),
                     "直近の年": r2(r["一年_2023から26"], 1), "落ち込み": r2(r["落ち込みパーセント"], 1)})
    small = E["BTC の B の量（97.5万円・1R＝1%・今の値段）"].split("0.01枚に届かない回")[1].split("%")[0]
    gone = E["B の費用を広げて、見込みの上乗せがなくなる所"].split("2023〜26年の B の利益は")[1].split("倍")[0]
    rows[1].update({"BTCの量が足りない回": int(small), "利益が消える費用の倍率": int(gone)})
    save(rows, "reb_combo", "dash_rebmix.json")
    Y = rd("reb_combo", "b_years.csv")
    rows = [{"key": str(int(r["年"])), "年": f"{int(r['年'])}年", "回数": int(r["Bの回数"]), "日数": int(r["合図の日"]), "合計": r2(r["合計_資金パーセント"]), "円": int(round(r["円_97万5千円"], -2))} for _, r in Y.iterrows()]
    late = E["B の2023年1月〜2026年11月の合計（1月の選び直し）"]
    n, d = (int(late.split("、")[i].rstrip("回日")) for i in (1, 2))
    q = Y[Y["年"] >= 2023]
    assert (n, d) == (q["Bの回数"].sum(), q["合図の日"].sum()) and len(rows) == 8
    rows.append({"key": "2023から", "年": "2023年から", "回数": n, "日数": d, "合計": r2(float(late.split("%")[0])), "円": int(round(int(late.split("で")[1].split("円")[0]), -2))})
    save(rows, "reb_combo", "dash_rebyears.json")


def gold():
    M, T = rd("scalping3", "main.csv").iloc[0], rd("scalping3", "table.csv")
    assert len(T) == 75 and not T["判定"].str.contains("★").any() and M["往復の費用パーセント"] == 0.02
    q = T[(T["なかま"] == "PDHL") & (T["選ぶ数"] == 3)].iloc[0]
    assert all(q[c] == M[c] for c in ("安定度_21か月", "二〇二五年", "二〇二六年", "費用2倍", "判定", "一回の動き_費用の前パーセント"))
    B = T[T["なかま"] != "PDHL"].sort_values("安定度_21か月", ascending=False, kind="stable").groupby("なかま", sort=False).head(1)
    B = pd.concat([B[B["年の取引回数"] > 0], B[B["年の取引回数"] == 0]])
    names = (("21か月", "安定度_21か月", 1.0), ("2025年", "二〇二五年", 0.5), ("2026年", "二〇二六年", 0.5), ("費用2倍", "費用2倍", 0.5))
    rows = []
    for i, (_, r) in enumerate(pd.concat([q.to_frame().T, B]).iterrows()):
        none = r["年の取引回数"] == 0
        g = lambda c, n=2: None if none else r2(r[c], n)
        rows.append({"key": "本命" if i == 0 else r["なかま"], "やり方": r["名前"], "選ぶ数": int(r["選ぶ数"]), "判定": r["判定"], "安定度": g("安定度_21か月"), "二〇二五年": g("二〇二五年"), "二〇二六年": g("二〇二六年"),
                     "費用2倍": g("費用2倍"), "年": g("年の増え方パーセント", 1), "落ち込み": g("最大の落ち込みパーセント", 1), "一回の動き": g("一回の動き_費用の前パーセント", 3), "年の取引回数": int(r["年の取引回数"]),
                     "届かなかった線": "選べる設定がなく、取引なし" if none else why(r, names)})
    assert len(rows) == 25
    save(rows, "scalping3", "dash_gold.json")
    R = rd("scalping3", "reb_gold.csv")
    R = R[(R["足"] == "5分") & (R["値幅の下限パーセント"] == 0.12)].set_index("期間")
    rows = [{"key": k, "区分": n, "回数": int(R.loc[k, "回数"]), "平均": r2(R.loc[k, "費用を引いた後パーセント"], 3), "費用の前": r2(R.loc[k, "一回の動き_費用の前パーセント"], 3), "勝率": r2(R.loc[k, "勝率"], 0), "t値_費用の前": r2(R.loc[k, "t値"], 1)}
            for k, n in (("2年まとめて", "まとめ"), ("2025年", "2025年"), ("2026年", "2026年"), ("買いだけ", "買い"), ("売りだけ", "売り"))]
    assert rows[0]["回数"] == rows[1]["回数"] + rows[2]["回数"] == rows[3]["回数"] + rows[4]["回数"]
    save(rows, "scalping3", "dash_goldreb.json")


if __name__ == "__main__":
    plan()
    picks()
    lines()
    scalping()
    reb()
    rebmix()
    gold()
