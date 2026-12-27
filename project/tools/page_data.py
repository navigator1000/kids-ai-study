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
  research/scalping3/dash_goldreb.json   荒れた時の逆張りを金に当てた時の1回の平均（scalping3/reb_gold.csv の5分足・値幅0.12%以上、まだ見ていなかった2019〜2024年は reb_gold/main.csv）
  research/reb_exit/dash_reb2.json       荒れた時の逆張りの出口を選び直した9つの形（reb_exit/wf.csv・shift.csv・dec_main.csv・deep_costs.csv・mix.csv）
  research/dip_limit/dash_dip.json       荒れた日の朝9時・夜9時に下へ買い指値を置く9つの形（dip_limit/forms.csv・more_dec.csv・more_stress.csv・mix.csv）
  research/wild_all/dash_fall.json       BTC が荒れた日の急落買いと、比べた形（wild_all/main.csv・fair.csv・more_*.csv・use.csv・stop.csv。前の形は reb_exit/wf.csv）
  research/dip_limit/dash_wildyears.json 急落買いと買い指値の、年ごとの損益（wild_all/years.csv・dip_limit/more_years.csv と、それぞれの2026年12月）
  research/index_dip/dash_index.json     株価指数の押し目買いの7つの形と、ナスダック100の急落買い（index_dip/vantage/ の real.csv・two.csv・use.csv・real_yen.csv、dip_combo/ の old.csv・old_years.csv・old_mix.csv と、index_fall/ の main.csv・ask.csv・rank.csv・more.csv・mix.csv）
  research/index_dip/dash_indexmix.json  オススメの形に株価指数の押し目買いを足した時の見込み（index_dip/vantage/mix.csv・mix_dd.csv）
  research/index_dip/dash_indexyears.json 上の2つの年ごとの損益（index_dip/vantage/years.csv・december.csv と index_fall/trades.csv）
  research/index_dip/dash_indexten.json  オススメの形に S&P500 の押し目買いを足した時の、2017〜2026年の成績を量ごとに（dip_combo/ten.csv）
  research/old_breakout/dash_oldcheck.json オススメの形を、見つける時に使っていない2015〜2018年で確かめた結果と年ごとの損益（old_breakout/ の lines.csv・split.csv・years.csv、dip_combo/ten.csv）
  research/after_fix/dash_fixsell.json・dash_fixcost.json・dash_fixdates.json  ドル円の仲値の後に売る形（after_fix/ の lines.csv・years.csv・cost.csv・stop.csv・real_cost.csv・yen.csv・dates_2027.csv）
  research/next_year/dash_outyear.json   1年回した時の幅（next_year/outlook.csv）と年末年始（year_end/winters.csv・main.csv）
  research/rank/dash_tried.json          ×だった8つの手法（それぞれの lines.csv・gate.csv）
  research/rank/dash_forms.json・dash_formrun.json・dash_stages.json・dash_formyears.json・dash_formfirst.json・dash_formstops.json・dash_formsplit.json・dash_formfive.json・dash_formstart.json・dash_formdates.json・dash_formfacts.json
                                         新しい1位のグループ（日本株を引けで買って翌朝売る形）：順位と見込み・1日の流れ・口座を足す順番・年ごとの円・始めてからの数か月・やめる線・お金の割り方・5年続けた時・確かめの数字（第219〜253部の CSV。お金の割り方は s_kabu_rules/、年ごとの円は whole_2008/all_months.csv、やめる線と5年は after_line/）
  research/gold_breakout/dash_goldbreak.json オススメの形の決まりを金に当てた結果と年ごとの損益（gold_breakout/lines.csv・years.csv）
  research/other_coins/dash_expect.json  オススメの形の見込みを、見ていない10銘柄の成績と合わせて下げた値（other_coins/main.csv・more.csv・alone.csv と start_time/grid.csv・old_breakout/dash_oldcheck.json）。dash_plan.json の見込みもこの値
  research/mix_size/dash_fixyen.json・dash_fixlots.json  仲値の後の売りの年ごとの損益（2010〜2026年）と、オススメの形に何ロット足すか（mix_size/each_year.csv・lots.csv、after_fix/old_lines.csv・old_years.csv）
  research/when_to_stop/dash_stopline.json  やめる線と始め直し（when_to_stop/lines.csv・restart.csv）
  research/rank/dash_keepway.json        オススメの形のやり方を変えた時の成績（entry_way/・both_break/・strong_coin/・stack/ の main.csv・ways144.csv・ten.csv）
  research/slip/dash_fillgap.json        約定のずれの実測（slip/main.csv・slip.csv・worst.csv）
  research/rank/dash_combo.json・dash_comboyears.json・dash_comborun.json  1位を超えた組み合わせ2つと、S&P500 を持つだけの比べ・年ごとの円・回し方
                                         （home_only/ の main.csv・worlds.csv・simple.csv・harder.csv・like2008.csv・years.csv、euro_two/ の sets.csv・real.csv、spare_money/ の alone.csv・page_year.csv・sp_years.csv、just_hold/hold.csv、recount4/yen_by_year.csv、four_start/stops.csv）
  research/index_fall/dash_fallold.json  株価指数の急落買いを、見つけた年代と見ていない年代に分けた成績（index_fall/old/both.csv と trades.csv）
"""
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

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


def expect():
    """見込みの直し方（第62部）：BTC と ETH の値と、見ていない10銘柄から2つ選んだ45組の値の、真ん中"""
    M, W = rd("other_coins", "main.csv").iloc[0], rd("other_coins", "more.csv").set_index("比べ方").loc["費用の後（片方は BTC、もう片方は ETH と同じ費用）"]
    assert M.iloc[-1] == "○○×" and M["取引"] == 7808, "合否が変わったなら、カードの言葉を書き直す"
    O = {r["key"]: r for r in json.load(open(os.path.join(RES, "old_breakout", "dash_oldcheck.json"), encoding="utf-8"))["rows"]}["2021年から"]
    G = rd("start_time", "grid.csv")
    H = json.load(open(os.path.join(RES, "start_time", "dash_outlook.json"), encoding="utf-8"))
    H = {r["key"]: r for r in (H["rows"] if isinstance(H, dict) else H)}["RB2-BE-1"]
    now = {"2019年から": (r2(H["安定度_見込み"]), 2 * G["年"].median()), "2021年から": (O["安定度"], O["一年"])}
    no = {k: None for k in ("期間", "BTCとETH", "十銘柄", "間", "低", "高", "年_低", "年_高", "回数", "一回", "t値", "最近の一回", "一緒", "一緒の回数", "だけ", "だけの回数")}
    rows, mid = [], {}
    for k, (v, y) in now.items():
        t = float(W["45組の真ん中_" + k])
        mid[k] = ((v + t) / 2, (v + t) / 2 / v * y)
        rows.append({**no, "key": k, "期間": k, "BTCとETH": v, "十銘柄": r2(t), "間": r2(mid[k][0])})
    a, b = mid["2021年から"], mid["2019年から"]
    A = rd("other_coins", "alone.csv")
    A = A[A["年"] == "2019〜2026"].set_index("回")
    x, y = A.loc["BTC か ETH も入った回"], A.loc["BTC も ETH も入らなかった回"]
    assert x["回数"] + y["回数"] == M["取引"]
    s = {**no, "key": "まとめ", "低": r2(a[0], 1), "高": r2(b[0], 1), "年_低": r2(a[1], 1), "年_高": r2(b[1], 1), "回数": int(M["取引"]), "一回": r2(M["費用の前の1回R"]), "t値": r2(M["t"], 1), "最近の一回": r2(M["二〇二四年からの1回R"])}
    s.update({"一緒": r2(x["費用の前R"]), "一緒の回数": int(x["回数"]), "だけ": r2(y["費用の前R"]), "だけの回数": int(y["回数"])})
    rows.insert(0, s)
    save(rows, "other_coins", "dash_expect.json")
    return rows


def plan():
    R = rd("risk_size", "result.csv")
    R = R[(R["費用"] == "仕様どおり") & (R["形"] == "RB2-BE-1")].set_index("一R")
    C = rd("risk_size", "capital.csv")
    C = C[C["形"] == "RB2-BE-1"].set_index("一R")["要る資金"]
    T = rd("start_time", "risk12.csv")
    T = T[T["形"] == "RB2-BE-1"]
    G = rd("start_time", "grid.csv")
    I = rd("reb_combo", "intraday.csv").set_index("時刻")     # 1R＝1%、もうけを足さずに1分ごとに数えた値
    X = {r["key"]: r for r in expect()}["まとめ"]            # 1R＝1% の時の、下げた見込み
    yc = "年"
    assert len(G) == 144 and T["時刻"].nunique() == 12
    rows = []
    for k, x in (("0.5%", 1), ("1%", 2), ("2%", 4)):
        t = T[T["一R"] == k]
        cap, lo, hi, dd = C[k] / 1e4, t["一年の増え方_複利"].median(), G[yc].median() * x, t["いちばん大きい落ち込み"].median()
        n = t["目安"].value_counts()
        a, b = X["年_低"] * x / 2, X["年_高"] * x / 2
        rows.append({"key": k, "一R": k, "要る資金": r2(cap, 1), "年_低": r2(a, 1), "年_高": r2(b, 1), "円_低": r2(cap * a / 100, 1), "円_高": r2(cap * b / 100, 1), "前の年_低": r2(lo, 1), "前の年_高": r2(hi, 1),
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
    U = rd("reb_gold", "main.csv").set_index("期間")
    row = lambda k, n, q, big: {"key": k, "区分": n, "回数": int(q["回数"]), "平均": r2(q["費用を引いた後パーセント"], 4), "費用の前": r2(q["一回の動き_費用の前パーセント"], 4), "勝率": r2(q["勝率"], 0), "まとめ": big}
    rows = [row("見ていない6年", "2019〜24年", U.loc["2019〜2024年（見ていない年）"], 1)] + [row(f"{y}年", f"{y}年", U.loc[f"{y}年"], 0) for y in range(2019, 2025)]
    rows += [row("2年まとめて", "2025〜26年", R.loc["2年まとめて"], 1)] + [row(k, k, R.loc[k], 0) for k in ("2025年", "2026年")]
    assert rows[0]["回数"] == sum(r["回数"] for r in rows[1:7]) == 118 and rows[7]["回数"] == rows[8]["回数"] + rows[9]["回数"] == 136
    assert not (rd("reb_gold", "lines.csv")["判定"] == "○").all()
    save(rows, "scalping3", "dash_goldreb.json")


NAMES = (("2019年から", "安定度_2019年から", 1.0), ("2021〜23年", "前半_2021から23", 0.5), ("2024〜26年", "後半_2024から26", 0.5), ("費用2倍", "費用2倍", 0.5))
WHO = {"BTC": "BTC", "ETH": "ETH", "BE": "BTC・ETH"}


def wild():
    W, H, D, C = (rd("reb_exit", f + ".csv").set_index("形") for f in ("wf", "shift", "dec_main", "deep_costs"))
    X = rd("reb_exit", "mix.csv")
    M = X[X["足す量"] == 2].set_index("回し方")["見込みの安定度"]
    rows = []
    for i, (f, r) in enumerate(W.sort_values("安定度_2019年から", ascending=False, kind="stable").iterrows()):
        _, a, k = f.split("-")
        h, y = H.loc[f], why(r, NAMES)
        mid = {"安定度_2019年から": h["見込み_60通りの真ん中"], "前半_2021から23": h["前半の真ん中"], "後半_2024から26": h["後半の真ん中"], "費用2倍": h["費用2倍の真ん中"]}
        star = r["判定"].startswith("★") and not why(mid, NAMES)      # 60通りの真ん中でも線を越えた形だけを★（仮）のまま残す
        q = {"key": f, "順位": i + 1, "形": f, "銘柄": WHO[a], "選ぶ数": int(k), "判定": "★" if star else "△", "安定度": r2(r["安定度_2019年から"]), "前の期間": r2(r["前半_2021から23"]), "後の期間": r2(r["後半_2024から26"]),
             "費用2倍": r2(r["費用2倍"]), "費用3倍": r2(r["費用3倍"]), "五分遅れ": r2(r["五分遅れ"]), "真ん中": r2(h["見込み_60通りの真ん中"]), "年の取引回数": int(r["年の回数"]),
             "届かなかった線": "" if star else y or "数え方を変えた時の" + why(mid, NAMES)}
        n = f"BTC・上位{k}個"
        if a == "BTC" and n in D.index:
            d = D.loc[n]
            q.update({"十二月も入れた": r2(d["安定度_12月も入れて"]), "十二月の回数": int(d["取引"]), "十二月の勝ち": int(d["勝ち"]), "十二月の円": int(d["円_1つの設定に0_01ロット"]), "費用5倍": r2(C.loc[f, "費用5倍"]), "足した見込み": r2(M[f"＋{n}"])})
        rows.append(q)
    assert [r["key"] for r in rows if r["判定"] == "★"] == ["REB2-BTC-10", "REB2-BTC-3"]
    save(rows, "reb_exit", "dash_reb2.json")

    F, E, T, X = rd("dip_limit", "forms.csv").set_index("形"), rd("dip_limit", "more_dec.csv"), rd("dip_limit", "more_stress.csv").set_index("形"), rd("dip_limit", "mix.csv")
    E = E[E["銘柄"] == "合計"].set_index("形")
    M = X[X["足す量"] == 1].set_index("回し方")["見込みの安定度"]
    rows = []
    for i, (f, r) in enumerate(F.sort_values("安定度_2019年から", ascending=False, kind="stable").iterrows()):
        _, a, k = f.split("-")
        y = why(r, NAMES + (("ニセの95点", "安定度_2019年から", r["ニセの95点"]),))
        q = {"key": f, "順位": i + 1, "形": f, "銘柄": WHO[a], "選ぶ数": int(k), "本命": int(f == "DIP-BE-3"), "判定": "△", "安定度": r2(r["安定度_2019年から"]), "前の期間": r2(r["前半_2021から23"]), "後の期間": r2(r["後半_2024から26"]), "費用2倍": r2(r["費用2倍"]),
             "費用3倍": r2(r["費用3倍"]), "ニセの95点": r2(r["ニセの95点"]), "真ん中": r2(r["一四四通りの真ん中"]), "年の取引回数": int(r["年の回数"]), "届かなかった線": y}
        if f in E.index:
            q.update({"十二月のR": r2(E.loc[f, "R"]), "十二月も入れた": r2(E.loc[f, "安定度_12月も入れて"])})
        if f == "DIP-BE-3":
            assert not y and q["十二月も入れた"] < 1 and (rd("dip_limit", "lines.csv")["判定"] == "○").all()
            q.update({"六十分遅れ": r2(T.loc[f, "置くのが60分遅れ"]), "足した見込み": r2(M["＋DIP-BE-3"]), "足す前の見込み": r2(X["見込みの安定度"].iloc[0]), "届かなかった線": "2026年12月を足すと、2019年から"})
        elif not y:
            q["届かなかった線"] = "本命ではない（参考）"
        rows.append(q)
    assert (F["費用2倍"] >= 0).all() and (F["安定度_2019年から"] >= 0.5).all()
    save(rows, "dip_limit", "dash_dip.json")

    A, B = rd("wild_all", "years.csv").set_index("形").loc["RSI（買いだけ）＋線"], rd("dip_limit", "more_years.csv").set_index("形").loc["DIP-BE-3"]
    rows = [{"key": str(y), "年": f"{y}年", "注": "11月まで" if y == 2026 else "", "急落買い": r2(A[f"{y}年"], 4), "指値": r2(B[f"{y}年"], 4)} for y in range(2019, 2027)]
    rows.append({"key": "2026-12", "年": "2026年12月", "注": "見つけた後", "急落買い": r2(0.5 * rd("wild_all", "more_dec.csv").set_index("形").loc["RL-BTC-3", "十二月のR"] * (1 + 1e-9)), "指値": r2(0.5 * E.loc["DIP-BE-3", "R"] * (1 + 1e-9))})      # 1R＝資金の0.5%。四捨五入が切り捨てにならないように
    save(rows, "dip_limit", "dash_wildyears.json")


def fall():
    w = lambda f, k: rd("wild_all", f + ".csv").set_index(k)                              # noqa: E731
    M, D, C, U, T, X = w("main", "形"), w("more_dec", "形"), w("more_cost", "条件"), w("use", "形"), w("stop", "損切り"), rd("wild_all", "more_mix.csv")
    F = rd("wild_all", "fair.csv").set_index(["形", "上位"])
    old = rd("reb_exit", "wf.csv").set_index("形").loc["REB2-BTC-3"]
    assert (rd("wild_all", "lines.csv")["判定"] == "○").all() and len(rd("wild_all", "lines.csv")) == 9
    L = [("RL-BTC-3", "BTC、RSI＋線、上位3個", "RL-BTC-3・先に決めた本命", ("RSI の買いだけ＋線", 3)), ("RL-BTC-10", "BTC、RSI＋線、上位10個", "RL-BTC-10", ("RSI の買いだけ＋線", 10)),
         ("RBUY-BTC-3", "BTC、RSI だけ、上位3個", "RBUY-BTC-3", ("RSI の買いだけ", 3)), ("LBUY-BTC-3", "BTC、線だけ、上位3個", "LBUY-BTC-3", ("線だけ", 3)),
         ("RL-BE-3", "BTC と ETH、RSI＋線、上位3個", "RL-BE-3", None), ("RL-ETH-3", "ETH、RSI＋線、上位3個", "RL-ETH-3", None), ("REB2-BTC-3", "前の形（BTC、RSI で売りもやる）", "REB2-BTC-3・今回と入れ替え", ("第8部の形（売りもやる）", 3))]
    rows = []
    for k, n, sub, z in L:
        r = old if k == "REB2-BTC-3" else M.loc[k]
        mid, late = (r2(F.loc[z, "真ん中"]), r2(F.loc[z, "五分遅れ"])) if z else (None, None)
        y = why(r, NAMES) or ("数え方を変えた時の2019年から" if mid is not None and mid < 1 else "") or ("" if k in ("RL-BTC-3", "REB2-BTC-3") else "本命ではない（参考）")
        rows.append({"key": k, "名前": n, "注": sub, "判定": "△" if y else "★", "安定度": r2(r["安定度_2019年から"]), "真ん中": mid, "遅れの真ん中": late, "前の期間": r2(r["前半_2021から23"]), "後の期間": r2(r["後半_2024から26"]), "費用2倍": r2(r["費用2倍"]), "届かなかった線": y})
    rows.sort(key=lambda r: -r["安定度"])
    d, u, x = D.loc["RL-BTC-3"], U.loc["RSI の買いだけ＋線"], X[X["足す量"] == 2].set_index("回し方")["見込みの安定度"]
    rows[0].update({"十二月も入れた": r2(d["十二月も足して"]), "十二月の回数": int(d["取引"]), "十二月の勝ち": int(d["勝ち"]), "十二月の円": int(d["円"]), "費用5倍": r2(C.loc["費用5倍", "安定度"]), "足す前の見込み": r2(X["見込みの安定度"].iloc[0]), "足した見込み": r2(x["＋RL-BTC-3"]),
                    "一年の取引": int(u["一年の取引"]), "一年の円": int(u["一年の円_2023年から"]), "含み損の最大": r2(-u["含み損の最大パーセント"], 1), "近い損切り": r2(T.loc["値幅の5倍", "安定度"]), "遠い損切り": r2(T.loc["値幅の20倍", "安定度"])})
    assert rows[0]["key"] == "RL-BTC-3" and [r["key"] for r in rows if r["判定"] == "★"] == ["RL-BTC-3", "REB2-BTC-3"]
    save(rows, "wild_all", "dash_fall.json")


def index():
    v = lambda f, *k: rd("index_dip", "vantage", f + ".csv").set_index(list(k))                 # noqa: E731
    R, U, Y, D = rd("index_dip", "vantage", "real.csv"), v("use", "変えた所"), rd("index_dip", "vantage", "real_yen.csv"), rd("index_dip", "vantage", "december.csv")
    Y = Y[Y["円の数え方"] == "今の値段に直す"].set_index("指数")
    T = rd("index_dip", "vantage", "two.csv")
    fake = {str(k)[0]: x for k, x in zip(T.iloc[:, 0], T[[c for c in T.columns if "95" in c][0]])}
    two, lim = "S&P500 とナスダック100", {"二〇一九年から": 1.0, "二〇二一から二三年": 0.5, "二〇二四から二六年": 0.5, "費用2倍": 0.5}
    say = {"二〇一九年から": "2019年から", "二〇二一から二三年": "2021〜23年", "二〇二四から二六年": "2024〜26年", "費用2倍": "費用2倍"}
    how = {"A": "RSI(2)が10未満・200日平均の上", "B": "RSI(2)が10未満", "C": "1日の値幅の下20%で引けた", "D": "3日続けて下げた", "E": "7日間の安値"}
    rows = []
    for r in R.to_dict("records"):
        k, nm = r["決まり"], r["形"]
        miss = [say[c] for c, x in lim.items() if not (r["丸める前"] if c == "二〇一九年から" else r[c]) >= x]
        if nm == two and not r["丸める前"] > fake[k]:
            miss.append("ニセの95点")
        assert miss, "★の形があるなら、カードの言葉を書き直す"
        rows.append({"key": k if nm == two else {"S&P500 だけ": "B-SP", "ナスダック100だけ": "B-NAS"}[nm], "形": nm, "決まり": how[k], "注": {"A": "A・先に決めた本筋"}.get(k, k), "判定": "△" if r["丸める前"] >= 0.5 and r["費用2倍"] >= 0 else "×",
                     "安定度": r2(r["丸める前"], 3), "見込み": r2(r["時刻7通りの平均"]), "チャート": r2(r["チャートの日足"]), "前の期間": r2(r["二〇二一から二三年"]), "後の期間": r2(r["二〇二四から二六年"]), "費用2倍": r2(r["費用2倍"]),
                     "勝率": r2(r["勝率"], 1), "回数": int(r["回数"]), "届かなかった線": "・".join(miss)})
    q = {r["key"]: r for r in rows}
    assert q["B"]["安定度"] == 0.997 and len(rows) == 7
    q["B"].update({"スワップなし": r2(U.loc["スワップなし", "二〇一九年から"]), "一日おくれ": r2(U.loc["1日おくれ", "二〇一九年から"]), "一年": r2(R["一年パーセント"][0], 1), "落ち込み": r2(R["落ち込みパーセント"][0], 1)})
    q["B-SP"]["半パーセントの円"] = int(round(R["一年パーセント"][1] * 9750, -3))      # 97.5万円で1回0.5%の時
    O, Y0 = rd("dip_combo", "old.csv"), rd("dip_combo", "old_years.csv").set_index("年")      # 1990年からの S&P500（第14部）
    k = "荒れ具合で決める（1回0.5%）"
    O = O[(O["決まり"] == "B") & (O["量"] == k) & (O["スワップ"] == "年7.9%")].set_index("期間")
    W = rd("dip_combo", "old_mix.csv").set_index("量").loc[k]
    q["B-SP"].update({"二〇一八年": r2(Y0.loc[2018, "B・" + k], 1), "三十七年の円": int(round(O.loc["全部", "一年パーセント"] * 9750, -3)), "三十七年の見込み": r2(W["真ん中"]), "上がった時期": int(W["もとの形より上がった割合"])})
    for k, i in (("B-SP", "S&P500"), ("B-NAS", "ナスダック100")):
        y = Y.loc[i]
        q[k].update({"一年の円": int(round(y["一年の円"], -2)), "直近の円": int(round(y["二〇二三年から一年の円"], -2)), "落ち込みの円": int(round(y["含み損も入れた落ち込みの円"], -2)), "一番の負けの円": int(round(y["一番の負けの円"], -2))})
    M, A, K, P, X = (rd("index_fall", f + ".csv") for f in ("main", "ask", "rank", "more", "mix"))
    m, a, x = M.iloc[0], A.iloc[0], X.set_index("足すもの")["見込みの安定度"]
    k = K.iloc[0]
    assert m["回数"] == a["回数"] == 86 and (rd("index_fall", "lines.csv")["判定"] == "○").all()
    p = P.set_index("変えた所")
    rows.append({"key": "FALL-NAS", "形": "ナスダック100の急落買い", "決まり": "5分足のRSI(14)が25未満・値幅0.25%以上", "注": "RL-NAS", "判定": "△", "安定度": r2(p.loc["本筋", "二〇一九年からの安定度"]), "回数": int(m["回数"]), "勝率": r2(m["勝率"], 1), "一回": r2(m["一回パーセント"], 3), "t値": r2(m["Rのt値"], 1),
                 "本当の差で一回": r2(a["一回パーセント"], 3), "差のポイント": r2(a["差の真ん中ポイント"]), "差のパーセント": r2(a["差の真ん中パーセント"], 3), "一番の負け": r2(m["一番の負けパーセント"], 1), "足す前の見込み": r2(x["なし"]), "足した見込み": r2(x["（量2）"]), "夜中の回数": int(A.set_index("期間").loc["日本時間0〜5時", "回数"]),
                 "十分おくれ": r2(p.loc["入るのが10分おくれ", "一回パーセント"], 3)})
    M2, A2, K2 = (rd("index_fall", "SP500", f + ".csv") for f in ("main", "ask", "rank"))
    m2, a2 = M2.iloc[0], A2.iloc[0]
    assert m2["回数"] == a2["回数"] == 154 and (rd("index_fall", "SP500", "lines.csv")["判定"] == "○").all()
    V = rd("index_fall", "three", "overlap.csv").set_index("組").loc["NAS100・SP500"]
    rows.append({"key": "FALL-SP", "形": "S&P500 の急落買い", "決まり": "5分足のRSI(14)が25未満・値幅0.16%以上", "注": "RL-SP", "判定": "△", "安定度": r2(rd("index_fall", "three", "rank.csv").set_index("形").loc["S&P500 だけ", "丸める前"]), "回数": int(m2["回数"]), "勝率": r2(m2["勝率"], 1), "一回": r2(m2["一回パーセント"], 3), "t値": r2(m2["Rのt値"], 1),
                 "本当の差で一回": r2(a2["一回パーセント"], 3), "差のポイント": r2(a2["差の真ん中ポイント"]), "差のパーセント": r2(a2["差の真ん中パーセント"], 3), "一番の負け": r2(m2["一番の負けパーセント"], 1), "夜中の回数": int(A2.set_index("期間").loc["日本時間0〜5時", "回数"]), "同じ日": int(V["同じ日"]), "同じ日の母数": int(V["日数の少ない方"])})
    for k, f, px in (("FALL-NAS", ("trades.csv",), 45e4), ("FALL-SP", ("SP500", "trades.csv"), 12e4)):      # 0.1ロットの大きさ（円）。index_fall2.md
        T = rd("index_fall", *f)
        g = (T["値動きパーセント"] - 0.02) / 100
        next(r for r in rows if r["key"] == k)["一年の円"] = int(round(g[T["入った時_UTC"].str[:4].astype(int) >= 2019].sum() / (95 / 12) * px, -2))
    F = rd("dip_combo", "swap.csv")
    f = F[F["スワップ"].str.startswith("先物の CFD・金利の差が年2.5%")]["安定度"]
    assert len(f) == 3 and abs(F["安定度"].iloc[0] - q["B-SP"]["安定度"]) < 0.01
    q["B-SP"].update({"先物_低": r2(f.min()), "先物_高": r2(f.max())})
    keys = list(dict.fromkeys(k for r in rows for k in r))
    save([{k: r.get(k) for k in keys} for r in rows], "index_dip", "dash_index.json")      # 表の見出しの印は、1行目に全部の列があることが条件

    X, W = rd("index_dip", "vantage", "mix.csv").set_index(["足すもの", "量"]), rd("index_dip", "vantage", "mix_dd.csv").set_index(["形", "足す量_B"])
    rows = []
    for key, nm, a, b in (("なし", "オススメの形だけ", ("なし", 0), ("B", 0)), ("SP1", "＋S&P500（1回0.5%）", ("B：S&P500だけ", 1), ("B：S&P500だけ", 1)), ("SP2", "＋S&P500（1回1%）", ("B：S&P500だけ", 2), ("B：S&P500だけ", 2)),
                          ("B1", "＋2つの指数（1回0.5%ずつ）", ("B", 1), ("B", 1)), ("B2", "＋2つの指数（1回1%ずつ）", ("B", 2), ("B", 2))):
        x, w = X.loc[a], W.loc[b]
        assert key == "なし" or x["上がった通り"] == 144
        rows.append({"key": key, "足すもの": nm, "見込み": r2(x["見込みの安定度"]), "前の期間": r2(x["二〇二一から二三年"]), "後の期間": r2(x["二〇二四から二六年"]), "年": r2(x["一年パーセント"], 1), "落ち込み": r2(w["落ち込みパーセント_含み損も"], 1), "悪い24時間": r2(w["いちばん悪い24時間"], 1)})
    save(rows, "index_dip", "dash_indexmix.json")

    Y, T = v("years", "形"), rd("index_fall", "trades.csv")
    g = T.assign(R=(T["値動きパーセント"] / 100 - 0.0002) * T["量"], 年=T["入った時_UTC"].str[:4].astype(int)).groupby("年")["R"].agg(["size", "sum"])
    assert abs(g["sum"].sum() / 86 - m["一回のR"]) < 1e-3, g["sum"].sum() / 86
    h = rd("index_fall", "three", "years.csv").set_index("年")
    assert abs(h["NAS100_R"].sum() - g["sum"].sum()) < 0.01 and int(h["SP500"].sum()) == 154
    rows = [{"key": str(y), "年": f"{y}年", "注": "11月まで" if y == 2026 else "", "押し目買い": None if y < 2019 else r2(Y.loc["S&P500 だけ", f"{y}年"], 4), "二つの指数": None if y < 2019 else r2(Y.loc[two, f"{y}年"], 4), "急落買い": r2(0.5 * g["sum"].get(y, 0), 4), "急落買いの回数": int(g["size"].get(y, 0)), "SPの急落買い": r2(0.5 * h.loc[f"{y}年", "SP500_R"], 4), "SPの急落買いの回数": int(h.loc[f"{y}年", "SP500"])} for y in range(2018, 2027)]
    d = D.set_index("指数")["R"]
    assert list(d.index) == ["S&P500"]
    rows.append({"key": "2026-12", "年": "2026年12月", "注": "21日まで", "押し目買い": r2(0.5 * d.sum(), 4), "二つの指数": r2(0.25 * d.sum(), 4), "急落買い": None, "急落買いの回数": None, "SPの急落買い": None, "SPの急落買いの回数": None})
    save(rows, "index_dip", "dash_indexyears.json")



def unseen():
    L, P = rd("old_breakout", "lines.csv"), rd("old_breakout", "split.csv").set_index("分け方").loc["全部"]
    Y, T = rd("old_breakout", "years.csv").set_index("年"), rd("dip_combo", "ten.csv").set_index("足す量")
    N, D = T.loc["なし"], rd("dip_combo", "lines.csv")
    assert len(L) == 5 and (L["判定"] == "○").all() and len(D) == 9 and (D["判定"] == "○").all(), "線を外したなら、カードの言葉を書き直す"
    y = Y["毎年選び直す_144通りの真ん中"].dropna()
    assert abs(y.loc[2018] - N["二〇一八年"]) < 0.06 and abs(y.loc[2021:].sum() / (71 / 12) - N["二〇二一年からの一年パーセント"]) < 0.6
    no = {"年": None, "損益": None, "注": "", "回数": None, "勝率": None, "安定度": None, "合計": None, "一年": None, "円": None}
    rows = [{**no, "key": "見ていない2年", "回数": int(P["回数"]), "勝率": r2(P["勝率"], 0), "安定度": r2(P["安定度"]), "合計": r2(P["合計パーセント"], 1)},
            {**no, "key": "2021年から", "安定度": r2(N["二〇二一年から"]), "一年": r2(N["二〇二一年からの一年パーセント"], 1), "円": r2(N["二〇二一年からの一年パーセント"] * 0.975, 0)}]
    rows += [{**no, "key": str(i), "年": f"{i}年", "損益": r2(v, 1), "注": "11月まで" if i == 2026 else ""} for i, v in y.items()]
    save(rows, "old_breakout", "dash_oldcheck.json")

    nm = {"なし": ("なし", "足さない"), "いつも0.1ロット": ("0.1ロット", "0.1ロット"), "いつも0.2ロット": ("0.2ロット", "0.2ロット"),
          "荒れ具合で決めて、上限0.3ロット": ("上限", "荒れ具合で決める（0.3ロットまで）"), "荒れ具合で決める（1回0.5%）": ("荒れ具合", "荒れ具合で決める（1回0.5%）")}
    rows = [{"key": nm[k][0], "量": nm[k][1], "安定度": r2(r["二〇二一年から"]), "年": r2(r["二〇二一年からの一年パーセント"], 1), "二〇一八年": r2(r["二〇一八年"], 1), "落ち込み": r2(r["月で見た落ち込み"], 1), "上がった通り": int(r["上がった通り"])} for k, r in T.iterrows()]
    assert len(rows) == 5 and all(r["上がった通り"] == 144 for r in rows[1:])
    save(rows, "index_dip", "dash_indexten.json")

    G, Y = rd("gold_breakout", "lines.csv").set_index("線"), rd("gold_breakout", "years.csv")
    assert (G["判定"] == "×").all()
    a, b = re.findall(r"[0-9.]+", G.loc[3, "数字"])[:2]
    no = {"年": None, "損益": None, "注": "", "見込み": None, "足す前": None, "足した後": None}
    rows = [{**no, "key": "まとめ", "見込み": r2(G.loc[2, "数字"]), "足す前": r2(a), "足した後": r2(b)}]
    rows += [{**no, "key": str(int(r["年"])), "年": f"{int(r['年'])}年", "損益": r2(r["真ん中144通り"], 1), "注": "11月まで" if r["年"] == 2026 else ""} for r in Y.to_dict("records")]
    save(rows, "gold_breakout", "dash_goldbreak.json")


def fixsell():
    L, Y, C, P, K, E, O = (rd("after_fix", f + ".csv") for f in ("lines", "years", "cost", "stop", "real_cost", "yen", "all_gate"))
    assert list(L["判定"]) == ["×", "○", "○", "○"], "合否が変わったなら、カードの言葉を書き直す"
    a = [float(x) for x in L["数字"][0].split("／")]
    y, c = Y.iloc[0], C[C["往復の費用pips"] == 1.6].set_index("形")
    st, e = P.set_index("損切りpips"), E.iloc[0]
    late = next(k for k in c.index if "1分遅れ" in k)
    no = {k: None for k in ("年", "後", "前", "回数", "注", "勝率", "安定度", "前の期間", "後の期間", "費用2倍", "五十四分", "一分遅れ", "損切りの平均", "損切りの最悪", "損切りの回数", "年の回数", "円", "落ち込みの円", "ほかの日", "ほかの日の回数")}
    rows = [{**no, "key": "まとめ", "回数": int(y["回数"]), "前": r2(y["費用の前pips"], 1), "後": r2(y["費用の後pips"], 1), "勝率": r2(y["勝率"], 0), "安定度": a[0], "前の期間": a[1], "後の期間": a[2], "費用2倍": a[3],
             "五十四分": r2(c.loc["9時54分に売る", "一回の平均pips"], 1), "一分遅れ": r2(c.loc[late, "一回の平均pips"], 1), "損切りの平均": r2(st.loc["30", "一回の平均pips"], 1), "損切りの最悪": r2(st.loc["30", "いちばん悪い回pips"], 0), "損切りの回数": int(st.loc["30", "損切りの回数"]),
             "年の回数": int(round(e["一年の回数"])), "円": int(round(e["点一ロットの一年の円"], -3)), "落ち込みの円": int(round(e["いちばん深い落ち込みpips"] * 100, -3)), "ほかの日": r2(O["費用の前pips"][0], 1), "ほかの日の回数": int(O["回数"][0])}]
    for r in Y.iloc[1:].to_dict("records"):
        seen = "思いついた" in r["組"]
        rows.append({**no, "key": "見つけた時" if seen else r["組"][:4], "年": "3月30日から" if seen else r["組"][:5], "注": "見つけた時" if seen else "3月25日まで" if "（" in r["組"] else "", "回数": int(r["回数"]), "前": r2(r["費用の前pips"], 1), "後": r2(r["費用の後pips"], 1), "勝率": r2(r["勝率"], 0)})
    assert len(rows) == 12 and all(r["前"] > 0 for r in rows)
    save(rows, "after_fix", "dash_fixsell.json")
    rows = []
    for r in K.to_dict("records"):
        if r["往復の費用pips"] in (0.9, 1.2, 1.5, 1.6, 1.8, 2.0):
            j = "★" if r["四本の線"] == "○○○○" else "△" if r["安定度2019年から"] >= 0.5 and r["費用2倍"] >= 0 and r["真ん中25通り"] >= 0.5 else "×"
            rows.append({"key": f"費用{r['往復の費用pips']}", "差": f"{r['往復の費用pips'] / 100:.3f}円", "費用": r["往復の費用pips"], "判定": j, "安定度": r2(r["安定度2019年から"]), "費用2倍": r2(r["費用2倍"]), "円": int(round(r["一年の円_0_1ロット"], -3))})
    assert [r["判定"] for r in rows] == ["★", "★", "★", "△", "△", "×"], rows
    save(rows, "after_fix", "dash_fixcost.json")
    D = rd("after_fix", "dates_2027.csv")
    rows = [{"key": "{}-{:02d}".format(*map(int, re.findall(r"[0-9]+", r["月"]))), "月": r["月"], "日": r["ゴトー日"]} for r in D.to_dict("records")]
    assert len(rows) == 13
    save(rows, "after_fix", "dash_fixdates.json")


def fixmore():
    """仲値の後の売りの、17年の年ごとの損益と、オススメの形に何ロット足すか（第32・46部）"""
    Y, L, O, C = rd("mix_size", "each_year.csv"), rd("mix_size", "lots.csv"), rd("after_fix", "old_years.csv").set_index("組"), rd("mix_size", "fee.csv")
    assert list(rd("after_fix", "old_lines.csv")["判定"]) == ["○", "×", "○", "×"] and len(Y) == 17
    o, z = O.loc["2010〜2016年の全部"], [O.loc[f"{y}年", "費用の前pips"] for y in range(2010, 2017)]
    no = {k: None for k in ("年", "円", "注", "回数", "前", "t値", "今の値段なら", "勝った年", "年の数", "続いた負け")}
    y = Y["点一ロットの円"]
    lose = int((Y[Y["年"].between(2012, 2016)]["点一ロットの円"] < 0).sum())
    assert all(v > 0 for v in z) and lose == 4, "2012〜2016年の負けの数が変わったなら、カードの言葉を書き直す"
    rows = [{**no, "key": "まとめ", "回数": int(o["回数"]), "前": r2(o["費用の前pips"], 2), "t値": r2(o["費用の前t値"], 1), "今の値段なら": r2(o["費用の前_今の値段なら何pips"], 1), "勝った年": int((y > 0).sum()), "年の数": len(Y), "続いた負け": lose}]
    rows += [{**no, "key": str(int(r["年"])), "年": f"{int(r['年'])}年", "円": r2(r["点一ロットの円"] / 1e4, 1), "注": "見ていない年" if r["年"] < 2017 else "11月まで" if r["年"] == 2026 else "", "回数": int(r["回数"])} for r in Y.to_dict("records")]
    save(rows, "mix_size", "dash_fixyen.json")
    rows = []
    for r in L.to_dict("records"):
        if r["ロット"] in (0, .1, .2, .3, .4, .5):
            rows.append({"key": f"{r['ロット']:.1f}", "量": "足さない" if r["ロット"] == 0 else f"{r['ロット']:.1f}ロット", "真ん中": r2(r["真ん中の円"] / 1e4, 1), "マイナス": r2(r["マイナスで終わる見込み"], 0), "落ち込み": r2(r["落ち込みの真ん中パーセント"] + 1e-9, 1), "損切り": int(r["損切りで減る円"]) or None, "線": r["線"] if isinstance(r["線"], str) else ""})
    assert [r["key"] for r in rows if r["線"] == "○○○"] == ["0.1", "0.2", "0.3"], "合う量が変わったなら、カードの言葉を書き直す"
    c = C[C["ロット"] == .3].set_index("往復の費用")
    rows[3].update({"往復2pipsの真ん中": r2(c.loc[2.0, "真ん中の円"] / 1e4, 1)})
    save([{**{"往復2pipsの真ん中": None}, **r} for r in rows], "mix_size", "dash_fixlots.json")


def stopline():
    """やめる線（第48部）と、始め直し（第51部）"""
    L, R = rd("when_to_stop", "lines.csv"), rd("when_to_stop", "restart.csv")
    L = L[L["選んだ"] == "◎"].set_index("持ち方")
    assert (L["線の種類"] == "1. 落ち込み").all() and len(L) == 3, "線の種類が変わったなら、カードの言葉を書き直す"
    nm = {"オススメの形だけ（1R＝1%）": ("だけ", "オススメの形だけ", "1R＝1%"), "仲値の後の売りだけ（0.1ロット）": ("仲値", "仲値の後の売りだけ", "0.1ロット"), "両方（1R＝1%と0.3ロット）": ("両方", "両方", "1R＝1%と0.3ロット")}
    rows = []
    for k, (key, a, b) in nm.items():
        l, r = L.loc[k], R[R["持ち方"] == k].set_index("決まり")
        r0, r4 = r.loc["0. 止めない"], r.loc["4. 線の半分だけ戻ったら再開"]
        assert r4["四つの平均"] == r["四つの平均"].max(), "いちばん良い始め直しが変わったなら、カードの言葉を書き直す"
        rows.append({"key": key, "持ち方": a, "量": b, "線": r2(l["線パーセント"], 1), "線の円": int(l["線の円"]), "戻す円": int(l["線の円"] / 2), "まちがい": r2(l["間違ってやめる_3年"], 0), "気づける": r2(l["気づける_3年"], 0),
                     "残る割合": r2(r4["Aで残る割合"], 0), "止めない時の負け": r2(r0["D. はじめから効いていない"] / 1e4, 0), "止めた時の負け": r2(r4["D. はじめから効いていない"] / 1e4, 0)})
    save(rows, "when_to_stop", "dash_stopline.json")


def keepway():
    """オススメの形のやり方を変えた時（第63・70・76・80部）。どれも144通りの真ん中、1R＝1%"""
    E, T, B, W, K = rd("entry_way", "main.csv").set_index("入り方"), rd("entry_way", "ten.csv").set_index("入り方"), rd("both_break", "main.csv").set_index("形"), rd("strong_coin", "ways144.csv").median(numeric_only=True), rd("stack", "main.csv").set_index("形")
    v, y = E.loc["元", "真ん中"], E.loc["元", "一年"]
    assert abs(W["元"] - v) < .006 and abs(B.loc["元の形", "真ん中"] - v) < .006 and abs(K.loc["元", "安定度"] - v) < .006      # 4つの検証の「元の形」が同じもの
    a, b = E.loc["戻り0"], E.loc["終値1時間"]
    L = [("戻り", "抜けた後、線まで戻るのを待って買う", a["真ん中"], a["一年"], "戻らずに走った回が、もうけの元だった"),
         ("終値", "1時間足が線の上で終わってから買う", b["真ん中"], b["一年"], f"だましは減るが、もうけも減る。見ていない10銘柄では{T.loc['元', '安定度']:.2f}から{T.loc['終値1時間', '安定度']:.2f}に落ちた"),
         ("片方", "片方しか買えていなければ、12時間後に閉じる", B.loc["12時間後に降りる", "真ん中"], B.loc["12時間後に降りる", "一年パーセント"], "もう片方が後から追いつく日を逃す"),
         ("強い", "BTC と ETH の、最近強い方だけに注文を出す", W["強い"], W["強い_年"], "弱い方の回でも、同じくらい勝てていた"),
         ("重なり", "前の回が2つとも残っていたら休む", K.loc["S1 重なったら休む", "安定度"], K.loc["S1 重なったら休む", "年"], "落ち込みは少し減るが、もうけも同じだけ減る"),
         ("半分", "1日の値幅1つ分で、半分だけ先に利確する", K.loc["P1 1.0倍で半分利確", "安定度"], K.loc["P1 1.0倍で半分利確", "年"], "大きく伸びる回を、自分で小さくしてしまう")]
    rows = [{"key": "元", "やり方": "今のまま", "安定度": r2(v), "年": r2(y, 1), "分かったこと": "届いたら逆指値で買い、2つとも24時間持つ"}] + [{"key": k, "やり方": n, "安定度": r2(x), "年": r2(z, 1), "分かったこと": t} for k, n, x, z, t in L]
    assert all(r["年"] < rows[0]["年"] for r in rows[1:])
    save(rows, "rank", "dash_keepway.json")


def fillgap():
    """約定のずれの実測（第69部）"""
    M, P, Z = rd("slip", "main.csv").set_index("入る値段"), rd("slip", "slip.csv"), rd("slip", "worst.csv")
    P = P[P["秒"] == 1].set_index("銘柄")
    a, b, c = (M.loc[k] for k in ("線ちょうど", "1秒後", "60秒後"))
    rows = [{"key": "まとめ", "回数": int(P.at["両方", "回数"]), "BTC": r2(P.at["BTC", "平均"], 3), "ETH": r2(P.at["ETH", "平均"], 3), "最悪": r2(Z["s1"].max(), 2), "元の安定度": r2(a["二〇一九年から"]), "一秒後": r2(b["二〇一九年から"]), "一分後": r2(c["二〇一九年から"]), "年の円": int(round((a["一年"] - b["一年"]) * 9750, -2))}]
    assert rows[0]["回数"] == 1842
    save(rows, "slip", "dash_fillgap.json")


def fallold():
    """株価指数の急落買いを、見つけた年代（2017〜26年）と見ていない年代（2012〜16年）に分けて見る（第47部）"""
    B = rd("index_fall", "old", "both.csv").set_index(["物", "いつ"])
    rows = []
    for k, n, px in (("SP", "S&P500", 12e4), ("NAS", "ナスダック100", 45e4), ("JP", "日経225", None)):
        a, b, c = B.loc[(n, "2017〜26年")], B.loc[(n, "2013〜16年")], B.loc[(n, "合わせて")]
        yen = None if px is None else int(round(c["回数"] * c["一回パーセント"] / 100 * px / (179 / 12), -2))      # 2012年1月〜2026年11月の179か月で割る。0.1ロットの大きさは index_fall2.md
        rows.append({"key": k, "指数": n, "判定": "×" if k == "JP" else "△", "後の回数": int(a["回数"]), "後の一回": r2(a["一回パーセント"]), "前の回数": int(b["回数"]), "前の一回": r2(b["一回パーセント"]), "合わせて": r2(c["一回パーセント"]), "一年の円": yen, "前の最悪": r2(b["一番の負けパーセント"], 1)})
    assert rows[0]["前の一回"] > 0 and rows[1]["前の一回"] > 0 and rows[2]["前の一回"] < 0
    save(rows, "index_fall", "dash_fallold.json")


def combo():
    """1位を超えた組み合わせ（第98・99・113・114部）と、S&P500 を持つだけ（第107部）。金額は万円、97.5万円で回した時"""
    up = lambda v, n=1: float(Decimal(str(v)).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)) + 0.0      # 四捨五入  # noqa: E731
    man = lambda v: up(float(v) / 1e4)                                   # noqa: E731
    H, W, S = rd("home_only", "main.csv").iloc[0], rd("home_only", "worlds.csv").set_index("世界"), rd("home_only", "simple.csv").set_index("形")
    X, B, Y = rd("home_only", "harder.csv").set_index("変えた所")["割り引き十二月"], rd("home_only", "like2008.csv").iloc[0], rd("home_only", "years.csv", index_col=0)
    F = rd("euro_two", "sets.csv")
    F = F[(F["口座"] == "Vantage") & (F["組"] == "abce") & (F["形"] == "短い形（11〜13時）") & (F["往復"] == .7)].iloc[0]
    R = rd("euro_two", "real.csv")
    R = R[(R["口座"] == "Vantage") & (R["量"] == "a 1％・b 3万・c 0.3・e 1万")].iloc[0]
    P, A, O = rd("spare_money", "page_year.csv").set_index("形"), rd("spare_money", "alone.csv").set_index("形").loc["S&P500"], rd("just_hold", "hold.csv").set_index("持つ物").loc["S&P500（配当込み）"]
    T, V = rd("home_only", "lines.csv"), rd("euro_two", "lines.csv")
    assert T["通ったか"].all() and len(T) == 7 and V["通ったか"].all() and H["一位の窓"] > 1.273 < F["一位の窓"], "合否が変わったなら、カードの言葉を書き直す"
    C4 = rd("recount4", "compare.csv")["数え直しの回数"].sum()
    CH = len(rd("recount_home", "fx_trades.csv"))
    a, e, t, no = W.loc["割り引き"], W.loc["ユーロドルが効かない（ほかは割り引き）"], S.loc["トレンド抜き（S&P500 と金を33.75万円ずつ）"], ("全部の期間", "一番深い落ち込み")
    f, g, h = (P.loc[k] for k in ("4つ一緒（Vantage、余りは現金）", "4つ一緒（Vantage、余り40万円は3等分）", "S&P500 を97.5万円持つだけ"))
    one = lambda r: {"年": man(r["真ん中"]), "悪い年": man(r["悪い5パーセント"]), "マイナス": int(up(r["マイナスの見込み"], 0))}      # noqa: E731
    rows = [
        {"key": "国内だけ", "形": "国内だけの形", "口座": "国内FX＋現物", "判定": "★（仮）", "安定度": up(H["一位の窓"], 2), "2019年から": up(H["二〇一九年から"], 2), "割り引き": up(H["割り引き十二月"], 2), **one(a),
         "見たまま_年": man(W.at["見たまま", "真ん中"]), "年の数": len(Y), "マイナスの年": int((Y["合計"] < 0).sum()), "取引": CH, "止まった時_年": man(e["真ん中"]), "止まった時_マイナス": int(up(e["マイナスの見込み"], 0)),
         "ユーロドル_今年": man(Y.at[2026, "ユーロドル"]), "ドル円が広い時": up(X["ドル円0.27（往復1.27pips）"], 2), "暴落の年": man(B["合計"]), "抜き_安定度": up(t["一位の窓"], 2), "抜き_割り引き": up(t["割り引き十二月"], 2),
         "余り_年": None, "余り_マイナス": None, **dict.fromkeys(no)},
        {"key": "4つ一緒", "形": "4つ一緒", "口座": "Vantage＋国内FX", "判定": "★（仮）", "安定度": up(F["一位の窓"], 2), "2019年から": up(F["二〇一九年から"], 2), "割り引き": up(F["割り引き十二月"], 2), **one(f),
         "見たまま_年": man(R["見たまま_一年の円"]), "取引": int(C4), "余り_年": man(g["真ん中"]), "余り_マイナス": int(up(g["マイナスの見込み"], 0))},
        {"key": "SP500", "形": "S&P500 を持つだけ", "口座": "投資信託など", "判定": "参考", "安定度": up(A["一位の窓"], 2), "2019年から": up(A["二〇一九年から"], 2), "割り引き": up(A["割り引き十二月"], 2), **one(h),
         "全部の期間": up(O["全部の期間"], 2), "一番深い落ち込み": int(up(-O["一番深い落ち込み"], 0))}]
    rows = [{k: r.get(k) for k in rows[0]} for r in rows]
    save(rows, "rank", "dash_combo.json")
    Q, Z = rd("spare_money", "sp_years.csv").set_index("年").iloc[:, 0], rd("recount4", "yen_by_year.csv").set_index("形").loc["合計"]
    save([{"key": str(y), "年": f"{y}年", "注": "11月まで" if y == 2026 else None, "国内だけ": man(Y.at[y, "合計"]), "SP500": man(Q[y]), "4つ一緒": man(Z[str(y)]) if str(y) in Z.index else None} for y in Y.index], "rank", "dash_comboyears.json")
    K = rd("four_start", "stops.csv")
    K = K[(K["ユーロドル"] == "1万通貨") & (K["a_の口座"] == "Vantage")].set_index("線")["円"]
    E = float(rd("stop_cliff", "official.csv").set_index("形").at["形 N5 夕方版", "ユーロドル"])      # ユーロドルの線は第239部で決め直した額（前は6.1万円）
    fix = ("ゴトー日 9:54→10:20", "ドル円を売り、買い戻す")
    eur = ("平日 20:00→22:00", "ユーロドルを売り、買い戻す")
    L = [("国内だけ", *fix, "3万通貨。30pips 上に損切り", man(K["仲値の後の売り"])), ("国内だけ", *eur, "1万通貨。夏時間は19:00→21:00", E),
         ("国内だけ", "始める日と毎年1月", "S&P500 の投信を買って持つ", "22.5万円", None), ("国内だけ", "始める日と毎年1月", "金の投信か ETF を買って持つ", "22.5万円", None),
         ("国内だけ", "毎朝1回", "BTC と ETH の現物を、上がる勢いに合わせて増やす・減らす", "11.25万円の箱を1つずつ", None),
         ("4つ一緒", "毎日 9:00 と 21:00", "オススメの形（BTC と ETH）", "Vantage、1R＝資金の1%", man(K["オススメの形"])), ("4つ一緒", *fix, "国内FX、3万通貨。30pips 上に損切り", man(K["仲値の後の売り"])),
         ("4つ一緒", "合図の翌朝 9:00", "S&P500 の押し目を買う", "Vantage、0.3ロット", None), ("4つ一緒", *eur, "国内FX、1万通貨。夏時間は19:00→21:00", E),
         ("4つ一緒", "月末に1回", "4つの合計を見る", "ここに届いたら全部止める", man(K["全体"]))]
    save([{"key": f"{c}-{i + 1}", "組": c, "いつ": w, "何をする": d, "量": q, "線": v} for i, (c, w, d, q, v) in enumerate(L)], "rank", "dash_comborun.json")


def forms():
    """いまの1位のグループ（日本株を引けで買って翌朝売る形、第219〜275部）。金額は万円、97.5万円で回した時。お金の割り方は第245部、やめる線は第253部、1日2回版は第266部、最初の1年は第273部、国内FX 25万円は第274部"""
    up = lambda v, n=1: None if v is None or pd.isna(v) else float(Decimal(str(v)).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP)) + 0.0      # 四捨五入  # noqa: E731
    man = lambda v, n=1: None if v is None or pd.isna(v) else up(float(v) / 1e4, n)      # noqa: E731
    E, O, N = (rd(*p).set_index("形") for p in (("evening_guard", "forms.csv"), ("one_account", "forms.csv"), ("no_tailwind", "forms.csv")))
    K, PF, L, T = rd("s_kabu_rules", "forms.csv"), rd("s_kabu_rules", "page_forms.csv").set_index("形"), rd("shelf_life", "years.csv"), rd("s_kabu_rules", "page_tax.csv")
    K = K[K["余力の作り方"].str.startswith("本線")].assign(形=lambda t: t["形"] + " " + t["版"]).set_index("形")
    T, L = T[T["数え方"] == "割り引いた1年"].set_index("形")["手取り"], L[L["道すじ"] == "いま（直近23か月）"].set_index("形")
    M, C = rd("reit_add", "forms_home.csv", index_col=0).loc["月1回版"], {r["key"]: r for r in json.load(open(os.path.join(RES, "rank", "dash_combo.json"), encoding="utf-8"))["rows"]}
    A = rd("after_line", "official.csv").set_index("形")
    whole = lambda k: float(A.at[k, "全量の線"])                         # noqa: E731
    now = "いまのまま（オススメの形だけ）"
    home, sp, four = (C[k] for k in ("国内だけ", "SP500", "4つ一緒"))
    six = ("割り引き", "安定度", "2019年から")
    of = lambda r, *k: dict(zip(six, (up(r[c], 2) for c in k)))          # noqa: E731
    hon = lambda k: dict(**of(K.loc[k], "厳しい", "窓", "二〇一九年から"), 不利=up(K.at[k, "約定が不利"], 2), 年=man(K.at[k, "割り引き：1年"]), 悪い年=man(K.at[k, "割り引き：悪い5%"]),      # noqa: E731
                         追い風なし=man(K.at[k, "追い風なし：1年"]), 追い風なし_マイナス=up(K.at[k, "追い風なし：マイナス"]), 手取り=man(T[k]), やめる線=whole(k))
    old = lambda r: {k: r[k] for k in (*six, "年", "悪い年")}            # noqa: E731
    d, two = "形 D 夕方版", "国内FX・証券"
    T2 = rd("two_times", "forms.csv").set_index(["形", "版", "買い方"]).loc[("形 N5", "夕方版", "1日2回")]
    rows = [
        dict(key="N", 形="形 N 夕方版", 判定="★（仮）", 人="手堅さを優先。口座は2つ", 口座=two, 注文="40件", **hon("形 N 夕方版")),
        dict(key="N5", 形="形 N5 夕方版", 判定="★（仮）", 人="注文は夜・朝・昼すぎの3回。口座は2つ", 口座=two, 注文="20件", **hon("形 N5 夕方版")),
        dict(key="V6", 形="形 V6 夕方版", 判定="★（仮）", 人="Vantage も続けたい。口座は3つ", 口座="Vantage・" + two, 注文="20件", 注文_注="＋9時と21時", **hon("形 V6 夕方版")),
        dict(key="D", 形=d, 判定="★（仮）", 人="昼の売り買いはしたくない。口座は3つ", 口座=two + "・暗号資産の現物", 注文="20件", **of(E.loc[d], "厳しい", "窓", "二〇一九年から"), 不利=up(E.at[d, "約定が不利"], 2), 年=man(E.at[d, "一年"]), 悪い年=man(E.at[d, "悪い5"]),
             追い風なし=man(L.at[d, "追い風なしの1年"]), 追い風なし_マイナス=up(L.at[d, "マイナスの年"]), 手取り=man(T["形 D 夕方版（余力は外から）"]), やめる線=whole(d)),
        dict(key="二", 形="形 N5 1日2回版", 判定="★（仮）", 人="画面を開くのは夕方と昼休みの2回だけ。口座は2つ", 口座=two, 注文="20件", **of(T2, "厳しい", "窓", "二〇一九年から"), 不利=up(T2["約定が不利"], 2), 年=man(T2["割り引き：1年"]), 悪い年=man(T2["割り引き：悪い5%"]),
             追い風なし=man(T2["追い風なし：1年"]), 追い風なし_マイナス=up(T2["追い風なし：マイナス"]), やめる線=T2["やめる線"] / 1e4),
        dict(key="W5", 形="形 N5 週末版", 判定="★（仮）", 人="表づくりは週末に1回。口座は2つ", 口座=two, 注文="20件", **hon("形 N5 週末版")),
        dict(key="M1", 形="月1回版", 判定="△", 人="注文は1日10件まで。口座は3つ", 口座=two + "・暗号資産の現物", 注文="10件", **of(M, "割り引き十二月", "窓", "二〇一九年から"), 年=man(M["割り引いた一年"]), 悪い年=man(M["悪い5"]),
             追い風なし=man(N.at["月1回版", "追い風なし1年"]), 追い風なし_マイナス=up(N.at["月1回版", "追い風なし：マイナス"])),
        dict(key="国内", 形="国内だけの形", 判定="★（仮）", 人="個別の株は買わない", 口座="国内FX・現物", 注文="なし", **old(home), 追い風なし=man(N.at["ページの1位（国内だけの形）", "追い風なし1年"]), 追い風なし_マイナス=up(N.at["ページの1位（国内だけの形）", "追い風なし：マイナス"])),
        dict(key="4つ", 形="4つ一緒", 判定="★（仮）", 人="Vantage と国内FX だけで回す", 口座="Vantage・国内FX", 注文="なし", **old(four)),
        dict(key="持つだけ", 形="S&P500 を持つだけ", 判定="参考", 人="何もしない", 口座="投資信託など", 注文="なし", **old(sp)),
        dict(key="いま", 形="オススメの形だけ", 判定="参考", 人="いまの Vantage だけ", 口座="Vantage", 注文="なし", 注文_注="9時と21時", **of(O.loc[now], "厳しい", "窓", "二〇一九年から"), 年=man(O.at[now, "割り引き：1年"]), 悪い年=man(O.at[now, "割り引き：悪い5%"]),
             不利=up(O.at[now, "約定が不利"], 2), 追い風なし=man(O.at[now, "追い風なし：1年"]), 追い風なし_マイナス=up(O.at[now, "追い風なし：マイナス"]), 手取り=man(T[now]))]
    cols = ("key", "順位", "形", "判定", "人", "口座", "注文", "注文_注", "割り引き", "安定度", "2019年から", "不利", "年", "悪い年", "手取り", "追い風なし", "追い風なし_マイナス", "やめる線")
    main = [r for r in rows if r["判定"] != "参考"]
    assert [r["割り引き"] for r in main] == sorted((r["割り引き"] for r in main), reverse=True), "順番が変わったなら、カードの言葉も書き直す"
    for i, r in enumerate(main):
        r["順位"] = i + 1
    rows = [{k: r.get(k) for k in cols} for r in rows]
    F = {r["key"]: r for r in rows}
    assert F["N5"]["年"] == 24.6 and F["N5"]["割り引き"] == 3.47 and F["V6"]["割り引き"] == 3.42
    save(rows, "rank", "dash_forms.json")
    s7 = PF.loc["形 V7S 夕方版"]
    pick = lambda r, lose: dict(年=r["年"], 悪い年=r["悪い年"], 手取り=r["手取り"], マイナス=up(lose, 0), 追い風なし_マイナス=r["追い風なし_マイナス"])      # noqa: E731
    save([dict(key="段0", 段="いま", すること="Vantage でオススメの形だけ", 口座="足さない", **pick(F["いま"], O.at[now, "割り引き：マイナス"])),
          dict(key="段1", 段="1歩目", すること="証券口座で夜の株と昼の株を始め、Vantage は半分の大きさに", 口座="証券", 年=man(s7["割り引き：1年"]), 悪い年=man(s7["割り引き：悪い5%"]), 手取り=man(T["形 V7S 夕方版"]), マイナス=up(s7["割り引き：マイナス"], 1), 追い風なし_マイナス=up(s7["追い風なし：マイナス"])),
          dict(key="段2", 段="2歩目", すること="ドル円とユーロドルを国内FX で足す（形 V6 夕方版）", 口座="国内FX", **pick(F["V6"], PF.at["形 V6 夕方版", "割り引き：マイナス"])),
          dict(key="段3", 段="3歩目", すること="Vantage をやめて、配当の多い株と金に替える（形 N5 夕方版）", 口座="Vantage を閉じる", **pick(F["N5"], PF.at["形 N5 夕方版", "割り引き：マイナス"]))], "rank", "dash_stages.json")
    # お金の割り方（円）
    box, spare = 168_750, json.load(open(os.path.join(RES, "s_kabu_rules", "spare.json"), encoding="utf-8"))
    split = {"N5": dict(国内FX=300_000, 夜の株=1.5 * box, 昼の株=1.25 * box, 配当の多い株=70_312.5, 金=70_312.5, 余力=70_312.5), "N": dict(国内FX=300_000, 夜の株=1.75 * box, 昼の株=1.25 * box, 配当の多い株=51_875, 金=51_875, 余力=65_000),
             "V6": dict(国内FX=300_000, 夜の株=1.5 * box, 昼の株=1.25 * box, 余力=73_437.5, Vantage=137_500), "D": dict(国内FX=300_000, 夜の株=1.75 * box, 配当の多い株=126_562.5, 金=126_562.5, 暗号資産の現物=126_562.5)}
    assert all(abs(sum(v.values()) - 975_000) < 1 for v in split.values()) and split["N"]["余力"] >= spare["形 N"] and split["N5"]["余力"] >= spare["形 N5"]
    note = {"国内FX": "FX の口座", "夜の株": "引けで買い、翌朝売る", "昼の株": "12時30分に買い、引けで売る", "配当の多い株": "9銘柄を3か月ずつ", "金": "投信か ETF を持つだけ", "余力": "買い注文で押さえられる分", "Vantage": "オススメの形を半分の量で", "暗号資産の現物": "BTC と ETH"}
    save([{"key": k, "箱": k, "注": note[k], **{f: man(v.get(k)) for f, v in split.items()}, "D_外": 7.0 if k == "余力" else None} for k in note], "rank", "dash_formsplit.json")
    # 1日の流れ
    put = lambda q: f"5銘柄、合わせて{man(q * box)}万円まで"               # noqa: E731（余ったお金で1株ずつ足すので、1銘柄ごとの上限ではなく合計で書く。第275部）
    day = lambda: [                                                      # noqa: E731（為替を押してよい幅は第257部、売る数は第272部）
        ("引けの後〜翌朝7:00", "引けで買えた夜の株を、翌朝の寄り付きで売る注文", "5銘柄、買った数だけ"),
        ("7:00〜10:30", "昼の株を、12時30分の値段で買う注文", put(1.25)),
        ("13:00〜14:00", "昼の株を引けで売る注文と、夜の株を引けで買う注文", "夜の株は" + put(1.5)),
        ("ゴトー日 9:54→10:20", "ドル円を売り、買い戻す", "3万通貨。30pips 上に損切り。売りは9:53〜54、買い戻しは10:20〜24の間"),
        ("平日 20:00→22:00", "ユーロドルを売り、買い戻す", "1万通貨。売りは前後5分、買い戻しは21:55〜22:02の間。夏時間はどれも1時間早い")]
    run = [("N5", *r) for r in day()] + [("N5", "月に1回の引け", "3か月前に買った配当の多い株を3つ売り、次の営業日の引けで新しい3つを買う", f"売りは権利付き最終日。いつも9銘柄、合わせて{man(split['N5']['配当の多い株'])}万円まで"), ("N5", "始める日", "金の上場投信を買い、そのまま持つ", "7.0万円。314A など。1540は割高になりやすいので避ける")]
    run += [("二", "引けの後〜翌朝7:00", "夜の株を売る注文と、昼の株を買う注文", "どちらも朝の寄り付きの値段。その日の引けの売りが画面に出てから"), ("二", "10:30〜14:00", "昼の株を引けで売る注文と、夜の株を引けで買う注文", "12時〜13時の昼休みで足りる"), ("二", "そのほか", "為替・配当の多い株・金", "上の表と同じ")]
    run += [("V6", "毎日 9:00 と 21:00", "オススメの形を、いままでの半分の大きさで回す", "BTC 0.01枚・ETH 0.17枚ほど（12月25日の値段）")] + [("V6", *r) for r in day()]
    save([{"key": f"{c}-{i + 1}", "組": c, "いつ": t, "何をする": w, "量": q} for i, (c, t, w, q) in enumerate(run)], "rank", "dash_formrun.json")
    # 年ごとの円：2003〜2026年を、いまの割り方で1つにつないだもの（第248部）。2009年1月〜2010年8月は始値が壊れていて数えられない
    Y = rd("whole_2008", "all_months.csv", index_col=0)["円"]
    G, few = Y.groupby(Y.index.str[:4]), {2003: "5月から", 2010: "9月から", 2026: "11月まで"}
    years = [{"key": f"円{y}", "年": f"{y}年", "注": few.get(int(y)), "N5": man(v.sum()), "負けた月": int((v < 0).sum()), "月の数": len(v), "いちばん悪い月": man(v.min())} for y, v in G]
    k = next(i for i, r in enumerate(years) if r["key"] == "円2010")
    years.insert(k, {"key": "円2009", "年": "2009年", "注": "始値が壊れていて数えない", "N5": None, "負けた月": None, "月の数": 0, "いちばん悪い月": None})
    assert min(r["N5"] for r in years if r["N5"] is not None) > 0, "マイナスの年が出たなら、言葉を書き直す"
    save(years, "rank", "dash_formyears.json")
    # 始めてからの数か月
    Q1 = rd("s_kabu_rules", "page_first.csv")
    Q1 = Q1[Q1["形"] == "形 N5 夕方版"].set_index(["世界", "月"])
    save([{"key": f"{t}か月", "期間": n, "真ん中": man(Q1.at[("見込みどおり", t), "真ん中"]), "悪い5": man(Q1.at[("見込みどおり", t), "悪い5パーセント"]), "マイナス": up(Q1.at[("見込みどおり", t), "マイナスの割合"], 1 if t == 6 else 0),
           "止まった時": up(Q1.at[("全部止まった", t), "マイナスの割合"], 0)} for t, n in ((1, "1か月目"), (3, "3か月の合計"), (6, "6か月の合計"), (12, "1年の合計"))], "rank", "dash_formfirst.json")
    # 5年続けた時（税の後、もうけを足す）
    P5 = rd("after_line", "five_paths.csv")
    out5 = P5[P5["お金"] == "引き出す"].set_index(["形", "場合", "年"]).loc[("形 N5 夕方版", "ふつう", 5)]
    P5 = P5[P5["お金"] == "足す"].set_index(["形", "場合", "年"])
    five = [("N5", "形 N5 夕方版", "いまの見込みのまま", "形 N5 夕方版", "ふつう"), ("V6", "形 V6 夕方版", "Vantage も続ける", "形 V6 夕方版", "ふつう"), ("持つだけ", "S&P500 を持つだけ", "何もしない", "S&P500 を持つだけ", "ふつう"), ("いま", "オススメの形だけ", "いまの Vantage だけ", now, "ふつう"),
            ("N5風", "追い風が5年ずっと無い", "形 N5 夕方版", "形 N5 夕方版", "追い風なし"), ("N5半", "2年目に夜と昼の癖が消える", "形 N5 夕方版", "形 N5 夕方版", "2年目に夜と昼が消える"), ("N5全", "2年目に全部の癖が消える", "形 N5 夕方版", "形 N5 夕方版", "2年目に全部消える")]
    save([{"key": k, "組": "比べる" if i < 4 else "だめな時", "形": a, "注": b, **{f"{y}年後": man(P5.at[(f, w, y), "真ん中"]) for y in (1, 3, 5)}, **{f"{y}年後の悪い5": man(P5.at[(f, w, y), "悪い5"]) for y in (1, 3, 5)},
           "元手割れ": up(P5.at[(f, w, 5), "入れたお金を下回る"])} for i, (k, a, b, f, w) in enumerate(five)], "rank", "dash_formfive.json")
    # やめる線（第253部）。柱ごとの円の線は、第254部でやめた
    stop = [{"key": k, "形": k, "全量": float(A.at[k, "全量の線"]), "4分の1": float(A.at[k, "4分の1の間の線"])} for k in ("形 N5 夕方版", "形 N 夕方版", "形 V6 夕方版", "形 D 夕方版", "形 N5 週末版")]
    save(stop, "rank", "dash_formstops.json")
    # 手引きどおりに始めた最初の1年（第273部）
    B1 = rd("first_year", "table.csv")
    B1 = B1[(B1["形"] == "形 N5 夕方版") & (B1["始め方"] == "手引き")].set_index("世界")
    save([{"key": k, "場合": n, "注": m, "真ん中": up(B1.at[k, "真ん中"]), "悪い5": up(B1.at[k, "悪い5"]), "マイナス": up(B1.at[k, "マイナス"], 0), "やめる": up(B1.at[k, "一年でやめた"], 0)}
          for k, n, m in (("これから", "見込みどおり", "過去より弱めに見た強さ"), ("追い風なし", "市場の追い風が消えた", "銘柄を選ぶ力だけが残る"), ("半分", "半分しか効かない", "どの柱も"), ("全部止まった", "はじめから効かない", "どの柱も"))], "rank", "dash_formstart.json")
    # 2027年に変わること（第257・259・260部）
    save([{"key": f"日{i + 1}", "いつ": t, "変わること": w, "すること": q} for i, (t, w, q) in enumerate((
        ("3月1日", "株価の刻みが変わる（多くの株で、1円から2〜5円へ粗くなる見込み）", "注文は同じ。最初の週に約定の答え合わせをする。全量へ上げるのは、これが済んでから"),
        ("3月28日〜10月30日", "欧州の夏時間", "ユーロドルは19:00に売り、21:00に買い戻す"),
        ("10月12日", "引けの値段が決まる時刻が、15時29分30秒〜30分のどこかになる", "注文は同じ。9月に S株の締め切りのお知らせを読む。はじめの1か月は、健康診断を週に1回")))], "rank", "dash_formdates.json")
    # 確かめの数字
    X5, O5 = rd("fx_cash", "forms.csv").set_index("形").loc["形 N5 夕方版（FX 25万円）"], rd("odd_money", "table.csv").set_index(["量", "決め方"])
    seen = sum(rd("second_source", "compare.csv")[c].notna().sum() for c in ("始値_写し", "終値_写し", "前日終値_写し"))
    deals = sum(len(rd("audit_n5", f"trades_{y}.csv")) for y in range(2018, 2027))
    U, W = rd("back_in_time", "power.csv").set_index(["柱", "銘柄"]), rd("world_night", "groups.csv").set_index(["組", "期間"])
    P = rd("shelf_life", "years.csv")
    P = P[(P["形"] == "形 N5 夕方版") & (P["道すじ"] == "続き")].set_index("年")
    S1, Z = PF.loc["形 N5 夕方版"], rd("s_kabu_rules", "page_touch.csv", index_col=0)
    R8, era = rd("eight_years", "feel.csv").set_index(["版", "種類"]), "2019年1月〜2026年11月"
    noon = rd("evening_touch", "table.csv")
    noon = noon[(noon["版"] == "夕方版") & (noon["形"] == "形 D") & (noon["触らない所"] == "4 昼休みなし（12時30分買い）")]["一年"].iloc[0]
    peak = Y.loc["2003-05":"2008-12"].cumsum()
    both = "夜の株（夕方版）＋昼の株（夕方版）が止まる："
    e, two_ = "夕方版", "2つ一緒"
    f5 = lambda k, w, y, c: man(P5.at[(k, w, y), c])                     # noqa: E731
    fact = {"key": "まとめ", "昔_夜": up(U.at[("夜の株", 5), "選ぶ力"], 2), "昔_昼": up(U.at[("昼の株（寄り→引け）", 5), "選ぶ力"], 2), "海外_銘柄": 1488, "米国小型": up(W.at[("米国の小型", era), "夜50"], 3), "欧州": up(W.at[("欧州", era), "夜50"], 3), "米国大型_最近": up(W.at[("米国の大型", "2024〜26年"), "夜50"], 3),
            "弱まり_夜": up(100 * (1 - P.at[2028, "夜"] / P.at[2027, "夜"])), "弱まり_昼": up(100 * (1 - P.at[2028, "昼"] / P.at[2027, "昼"])), "いつまで": int(P.index[P["判定"] == "○"].max()),
            "両方止まった_年": man(S1[both + "1年"]), "両方止まった_マイナス": up(S1[both + "マイナス"], 0), "夜が止まった_年": man(S1["夜の株（夕方版）が止まる：1年"]), "夜が止まった_マイナス": up(S1["夜の株（夕方版）が止まる：マイナス"], 0),
            "小さい_元手": up(97.5 / 4), "小さい_年": man(Z.at["4分の1", "割り引き：1年"]), "小さい_悪い年": man(Z.at["4分の1", "割り引き：悪い5%"]), "ドル円なし_年": man(Z.at["ドル円なし", "割り引き：1年"]), "ユーロドルなし_年": man(Z.at["ユーロドルなし", "割り引き：1年"]), "昼なし_年": man(noon),
            "月の数": len(Y), "負けた月": int((Y < 0).sum()), "年の平均": man(Y.mean() * 12), "マイナスの年": sum(r["N5"] < 0 for r in years if r["N5"] is not None), "いちばん悪い月": man(Y.min()), "いちばん悪い月_いつ": Y.idxmin(),
            "暴落_年": man(Y.loc["2008-01":"2008-12"].sum()), "暴落_へこみ": up(float((peak.cummax() - peak).loc["2008-01"]) / 1e4, 2),
            "手ざわり_夜": round(R8.at[(e, "夜の株"), "一件の平均円"]), "手ざわり_夜勝ち": up(R8.at[(e, "夜の株"), "勝った件"], 0), "手ざわり_昼": round(R8.at[(e, "昼の株"), "一件の平均円"]), "手ざわり_昼勝ち": up(R8.at[(e, "昼の株"), "勝った件"], 0),
            "手ざわり_プラスの日": up(R8.at[(e, two_), "プラスの日"], 0), "手ざわり_続けて負け": int(R8.at[(e, two_), "続けて負けた日"]), "手ざわり_悪い日": up(R8.at[(e, two_), "いちばん悪い日"] / 1e4), "五年_N5": f5("形 N5 夕方版", "ふつう", 5, "真ん中"), "五年_いま": f5(now, "ふつう", 5, "真ん中"),
            "五年_引き出す": man(out5["真ん中"]), "五年_引き出す_悪い": man(out5["悪い5"]),
            "最初の年": up(B1.at["これから", "真ん中"]), "最初の年_悪い": up(B1.at["これから", "悪い5"]), "最初の年_手取り": up(B1.at["これから", "手取り"]), "最初の年_全量へ": up(B1.at["これから", "五か月目に全量"], 0),
            "FX25_年": man(X5["割り引き：1年"]), "FX25_悪い年": man(X5["割り引き：悪い5%"]), "FX25_割り引き": up(X5["厳しい"], 2), "照らした値段": int(seen), "全取引": int(deals), "端数_4分の1": up(100 * (O5.at[(.25, "足す"), "一年の円"] / O5.at[(.25, "切り捨て"), "一年の円"] - 1), 0)}
    save([fact], "rank", "dash_formfacts.json")
    print(json.dumps(fact, ensure_ascii=False))


def outyear():
    O, W, M = rd("next_year", "outlook.csv"), rd("year_end", "winters.csv"), rd("year_end", "main.csv")
    O = O[O["もとにした期間"] == "2021年から"]
    no = {k: None for k in ("形", "マイナス", "悪い5", "悪い25", "真ん中", "良い25", "良い5", "円_悪い5", "円_真ん中", "途中", "回数", "一回", "ほかの日", "プラスの冬", "冬の数", "悪い冬")}
    rows = []
    for k, r in zip(("だけ", "足す"), O.to_dict("records")):
        rows.append({**no, "key": k, "形": "オススメの形だけ" if k == "だけ" else "＋S&P500 0.1ロット", "マイナス": int(r["マイナスで終わる見込み"]), "悪い5": r2(r["悪い方から5パーセント"], 1), "悪い25": r2(r["悪い方から25パーセント"], 1), "真ん中": r2(r["真ん中"], 1), "良い25": r2(r["良い方から25パーセント"], 1), "良い5": r2(r["良い方から5パーセント"], 1),
                     "円_悪い5": r2(r["悪い方から5パーセントの円"] / 1e4, 1), "円_真ん中": r2(r["真ん中の円"] / 1e4, 1), "途中": int(r["途中の落ち込みが10パーセントを超える見込み"])})
    assert rd("year_end", "random.csv")["答え"][0] == "休む理由はない" and len(rows) == 2
    m = M[M["期間"] == "2019〜2026年"].set_index("組")
    rows.append({**no, "key": "年末年始", "形": "12月24日〜1月3日", "回数": int(m.loc["年末年始", "回数"]), "一回": r2(m.loc["年末年始", "一回の平均R"]), "ほかの日": r2(m.loc["ほかの日", "一回の平均R"]), "プラスの冬": int((W["合計パーセント"] > 0).sum()), "冬の数": len(W), "悪い冬": r2(W["合計パーセント"].min(), 1)})
    save(rows, "next_year", "dash_outyear.json")


def tried():
    """×だった手法の記録。数字は、それぞれの表から取る"""
    one = lambda d, i=0, k=0: rd(d, "lines.csv")["数字"][i].split("／")[k]                       # noqa: E731
    m = lambda x: str(x).replace("-", "−")                                                       # noqa: E731
    g, a, d = rd("gotobi", "gate.csv")["費用の前pips"][0], rd("after_fix", "all_gate.csv")["費用の前pips"][0], rd("day_night", "lines.csv")["二〇一九年から"]
    L = [(17, "株価指数の「日中の勢い」に乗り、引けまでに閉じる", f"安定度 {m(one('intraday_index'))}", "費用を引く前でも、利益はほとんどなかった。日経225も同じ"),
         (18, "株価指数の下へ、朝9時と夜9時に買い指値を置く", f"安定度 {m(one('index_limit'))}", "144通りの設定のうち、プラスは0個"),
         (19, "ドル円を、ゴトー日の朝9時に買って9時55分に閉じる", f"1回 {m(r2(g, 1))}pips", "費用を引く前からマイナス。上がるより、後に下がる方がはっきりしていた"),
         (20, "朝9時に買い、夜9時に閉じる", f"安定度 指数{d[0]:.2f}・金{d[1]:.2f}", "指数は下げた翌日が少し良い。ただ、費用を引くとほとんど消える"),
         (21, "オススメの形の決まりを、ドル円に当てる", f"安定度 {one('fx_breakout', 1)}", "勝ったのは、円安が大きく進んだ2022年と2024年だけ"),
         (22, "金の押し目買い", f"安定度 {one('gold_dip')}", "でたらめな日に買った時（0.20）と変わらない"),
         (23, "S&P500 が下げすぎた時に、BTC と ETH を買う", f"安定度 {one('cross_dip')}", "もうけの多くが2026年8月の1回に集まり、2015〜2018年は負け"),
         (26, "仲値の後の売りを、ゴトー日でない日にも広げる", f"1回 +{r2(a, 1)}pips", "費用を引く前でもほぼゼロ。下がるのはゴトー日だけ")]
    for d in ("intraday_index", "index_limit", "fx_breakout", "gold_dip", "cross_dip"):
        assert "×" in set(rd(d, "lines.csv")["判定"])
    rows = [{"key": str(n), "部": f"第{n}部", "手法": a, "成績": b, "分かったこと": c} for n, a, b, c in L]
    save(rows, "rank", "dash_tried.json")


if __name__ == "__main__":
    combo()
    forms()
    unseen()
    fixmore()
    stopline()
    keepway()
    fillgap()
    fallold()
    fixsell()
    outyear()
    tried()
    plan()
    picks()
    lines()
    scalping()
    reb()
    rebmix()
    gold()
    wild()
    fall()
    index()
