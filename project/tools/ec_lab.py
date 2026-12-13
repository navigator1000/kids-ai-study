#!/usr/bin/env python3
"""ETH の往復コストを6段階に変えて、10万円前後までで回せる手法を、毎年選び直す正直な形で計算し直す（2026-12-14）。

ねらい：値幅ブレイクの回し方の工夫（1日3回・決済の時刻・持ち続ける・BTC の合図）は、どれも少ない資金の★を超えなかった。
一番の壁は ETH の見た値のスプレッド（往復0.171%）で、前から使っている想定（0.05%）なら10万円以下でも★が4つある。
口座の種類（手数料が別の口座など）や時間帯で ETH のコストが下がった時に、どの手法がどこまで良くなるかの表を作る。

決まり（流す前に決めたもの）
  コスト：ETH の往復の合計（スプレッドと手数料、値段に対する%）を 0.05%・0.075%・0.10%・0.125%・0.15%・見た値（約0.171%）の6段階。
    0.05% は想定と同じ、いちばん上は本人の見た値。買いのスワップ（年30%を1晩分）は変えない。
  手法（ランキングと同じ形、上位1個）：
    2019年から確かめられるもの：値幅ブレイク・ETH（9時だけ約3.9万円・1日2回約7.8万円）と、S1の工夫つきの同じ2つ。
    2023年からしか確かめられないもの（ロング比率のデータが2021年12月から）：ロング比率の逆張り・持つ・ETH（約3.9万円）、
      9時だけの値幅ブレイクと1対1（約7.8万円）、1日2回の値幅ブレイクと2対1（約11.7万円）。比べるために1日2回の値幅ブレイクだけも出す。
  どの段階でも、設定はその段階のコストで毎年1月に選び直す（コストが変わると、選ばれる設定も変わる）。ニセ200回・コスト2倍（その段階の2倍）。
  ★：ランキングと同じ（2019年から1.0以上・ニセの95%点より上・2021〜23年と2024〜26年が0.5以上・コスト2倍で0.5以上）。
  ★相当（参考）：combo_lab.py と同じ（2023年1月から1.0以上・ニセの95%点より上・2023〜24年と2025〜26年が0.5以上・コスト2倍で0.5以上）。
  ほかに、値幅ブレイクで選ばれた設定の取引の1回あたりのもうけを、コストを引く前と後で出す（コストが1回あたり何 R にあたるか）。

使い方：python3 -I -W ignore project/tools/ec_lab.py <キャッシュ> run
"""
import os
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
import two_lab as TL  # noqa: E402  （読み込むと L.base を P._base にする）
import ls2_lab as L2  # noqa: E402
import combo_lab as CB  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "eth_cost")
OBS = RK.COST["見た値"]["ETH"]
LEVELS = (0.0005, 0.00075, 0.0010, 0.00125, 0.0015, OBS)
LABELS = ("0.05%", "0.075%", "0.10%", "0.125%", "0.15%", f"{100 * OBS:.3f}%（見た値）")
FORMS = {"1回": (0,), "2回": (0, 12)}
NAMES = {("RB", "1回"): "値幅ブレイク・9時", ("RB", "2回"): "値幅ブレイク・1日2回",
         ("S1W", "1回"): "S1の工夫・9時", ("S1W", "2回"): "S1の工夫・1日2回"}
IDS = {("RB", "1回"): "RB-ETH-1", ("RB", "2回"): "RB2-ETH-1", ("S1W", "1回"): "S1W-ETH-1", ("S1W", "2回"): "S1W2-ETH-1"}
COMBOS = {"1日2回の値幅ブレイクだけ": ({"RB2": 1.0}, 2), "ロング比率だけ": ({"LSH": 1.0}, 1),
          "9時の値幅ブレイク＋ロング比率（1対1）": ({"RB1": 0.5, "LSH": 0.5}, 2),
          "1日2回の値幅ブレイク＋ロング比率（2対1）": ({"RB2": 2 / 3, "LSH": 1 / 3}, 3)}
NYEAR = (pd.Timestamp("2026-11-17") - pd.Timestamp("2019-01-01")).days / 365.25


def costd(c):
    return dict(RK.COST["見た値"], ETH=c)


def part_a(cache):
    """2019年から確かめられる4つ。値幅ブレイクの月の並びとニセは、2023年からの組み合わせにも使う。"""
    rows, parts, months = [], {}, {}
    for li, c in enumerate(LEVELS):
        cost, c0 = costd(c), costd(0.0)
        for fam in ("RB", "S1W"):
            t0 = time.time()
            ST = P.family(fam, 1)
            S = {h: TL.Session(cache, ("ETH",), h, ST, cost, null=True) for h in (0, 12)}
            W = {h: S[h].walk(1) for h in S}
            yen = RK.yen_r(pd.Series(S[0].F["ETH"]["atr"]).dropna().iloc[-1], "ETH")
            for form, hs in FORMS.items():
                x = sum(W[h][0] for h in hs) / len(hs)
                x2 = sum(W[h][1] for h in hs) / len(hs)
                rng = np.random.default_rng(zlib.crc32(f"ec{form}{fam}{li}".encode()))
                NL = []
                for _ in range(L.NNULL):
                    xs = []
                    for h in hs:
                        zc = rng.integers(0, 4, len(ST))
                        xs.append(WL.walk(S[h].NZ[zc, np.arange(len(ST))], 1)[0])
                    NL.append(sum(xs) / len(hs))
                NL = np.array(NL)
                nl = np.array([WL._st(v) for v in NL])
                r = WL._row(x)
                tr = pd.concat(sum((S[h].trades(W[h][2], 1 / len(hs), cost) for h in hs), []), ignore_index=True)
                tg = pd.concat(sum((S[h].trades(W[h][2], 1 / len(hs), c0) for h in hs), []), ignore_index=True)
                assert len(tr) == len(tg) and (tr.d.values == tg.d.values).all()
                m19 = (tr.d >= pd.Timestamp("2019-01-01")).to_numpy()
                # 1回あたりのコスト前・コスト・コスト後（S1の工夫は「2連敗で2倍」がコストで変わるので出さない）
                pt = ((float(tg.R[m19].mean()), float((tg.R - tr.R)[m19].mean()), float(tr.R[m19].mean())) if fam == "RB"
                      else (np.nan, np.nan, np.nan))
                cap = len(hs) * yen / RK.RISK
                row = dict(コスト=LABELS[li], ETHの往復=100 * c, 手法=NAMES[(fam, form)], id=IDS[(fam, form)], 家族=fam, 形=form, **r,
                           安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2), ニセの平均=float(nl.mean()),
                           ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                           年の取引回数=float(m19.sum() / NYEAR), 一回あたり_コスト前=pt[0], 一回あたり_コスト=pt[1], 一回あたり_コスト後=pt[2],
                           **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                           始める資金=cap, 年の円=r["年"] / 100 * cap, 落ち込みの円=r["落ち込み"] / 100 * cap)
                row["判定"] = "★" if (r["安定度"] >= 1.0 and r["安定度"] > row["ニセの95点"] and r["2021-2023"] >= 0.5
                                     and r["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5) else "×"
                rows.append(row)
                months[(LABELS[li], IDS[(fam, form)])] = x
                if fam == "RB":
                    parts[(li, "RB1" if form == "1回" else "RB2")] = dict(x=x[CB.N0:], x2=x2[CB.N0:], nl=NL[:, CB.N0:])
            print(LABELS[li], fam, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    return rows, parts, months


def part_b(cache, parts):
    """2023年からしか確かめられないもの（ロング比率と、その組み合わせ）。"""
    L2.COSTS = {LABELS[i]: costd(c) for i, c in enumerate(LEVELS)}   # collect はこの6つのコストで回す
    F, G, ST, yen0, CS, top1, cheap = L2.prep(cache)
    D = L2.collect(F, G, ST)
    gi = np.array([i for i, st in enumerate(ST) if L2.GROUPS["全体＋続ける"](st)])
    yen = RK.yen_r(pd.Series(F["ETH"]["atr"]).dropna().iloc[-1], "ETH")
    VV = np.any([D["V"]["ETH"][gi]], axis=0)
    rows, months = [], {}
    for li, c in enumerate(LEVELS):
        cn = LABELS[li]
        R, R2, NZ = D["real"][cn]["ETH"][gi], D["dbl"][cn]["ETH"][gi], D["nul"][cn]["ETH"][:, gi]
        x, pk = L2.walk(R, VV, 1)
        x2 = np.full(len(x), np.nan)
        for b, top in pk.items():
            e = min(b + 12, L2.M1)
            x2[b - L2.T0:e - L2.T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
        rng = np.random.default_rng(zlib.crc32(f"ecls{li}".encode()))
        nl = []
        for _ in range(L2.NNULL):
            zc = rng.integers(0, 4, len(gi))
            nl.append(L2.walk(NZ[zc, np.arange(len(gi))], VV, 1)[0])
        part = {"RB1": parts[(li, "RB1")], "RB2": parts[(li, "RB2")], "LSH": dict(x=x, x2=x2, nl=np.array(nl))}
        assert all(len(v["x"]) == CB.NMO for v in part.values())
        for cb, (wts, ncap) in COMBOS.items():
            xx = sum(w * part[p]["x"] for p, w in wts.items())
            x2x = sum(w * part[p]["x2"] for p, w in wts.items())
            nlx = sum(w * part[p]["nl"] for p, w in wts.items())
            r = CB.stats(xx, x2x, nlx)
            cap = ncap * yen / RK.RISK
            rows.append(dict(コスト=cn, ETHの往復=100 * c, 形=cb, **r, 始める資金=cap, 年の円=r["年"] / 100 * cap, 落ち込みの円=r["落ち込み"] / 100 * cap))
            months[(cn, cb)] = xx
    return rows, months


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    A, parts, mA = part_a(cache)
    B, mB = part_b(cache, parts)
    DA, DB = pd.DataFrame(A), pd.DataFrame(B)
    DA.to_csv(os.path.join(OUT, "from2019.csv"), index=False)
    DB.to_csv(os.path.join(OUT, "from2023.csv"), index=False)
    pd.DataFrame({"|".join(k): v for k, v in mA.items()}, index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(
        os.path.join(OUT, "months_2019.csv"))
    pd.DataFrame({"|".join(k): v for k, v in mB.items()}, index=pd.period_range("2023-01", periods=CB.NMO, freq="M")).to_csv(
        os.path.join(OUT, "months_2023.csv"))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(DA[["コスト", "手法", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "年", "年の円", "落ち込みの円",
              "年の取引回数", "一回あたり_コスト前", "一回あたり_コスト", "一回あたり_コスト後", "判定"]].round(3).to_string(index=False))
    print(DB[["コスト", "形", "安定度_2023年から", "2023-2024", "2025-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "年", "年の円",
              "落ち込みの円", "判定"]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[2]](sys.argv[1])
