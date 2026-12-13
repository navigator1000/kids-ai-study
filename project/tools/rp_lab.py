#!/usr/bin/env python3
"""値段の小さな違いで変わりにくい選び方を確かめる（2026-12-14）。決まりは research/robust_pick.md に、流す前に書いた。

選び方（毎年1月に、2018年1月から前の月までの成績で選ぶ。選ぶ設定の条件（取引のある月が6割以上・平均がプラス）は今までと同じ）
  今の選び方：その設定の安定度
  ならし1：その設定と、k だけが1つ隣の設定の安定度の平均（3個、端は2個）
  ならし2：k の前後 × 平均の日数の前後（最大9個）の安定度の平均。ほかの決まりは同じもの。ない組み合わせは飛ばす
  2つの取引所の平均：Binance とコインベースの月の成績の平均で出した安定度（条件も平均の成績で判定）
  ならす時、条件はその設定自身で判定し、隣の設定は条件を満たさなくても平均に入れ、安定度が出ない設定は0として数える。
測り方：A＝Binance で選んで Binance で取引、B＝コインベースで選んでコインベースで取引（ニセ200回・コスト2倍・★の4つの確かめ）と、
  学ぶ値段を月ごとに半々のでたらめで入れ替えた200回（Binance で取引）。2つの取引所の平均は、選んだ設定を Binance と
  コインベースの両方の値段で取引した成績。ニセと入れ替えの種は cb_lab.py と同じなので、今の選び方の数字は
  research/coinbase_check の wf.csv・mix.csv と同じになる（check で確かめる）。

使い方：python3 -I -W ignore project/tools/rp_lab.py <キャッシュ> run | check
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb_lab as CB  # noqa: E402  （読み込むと two_lab の日足づくりがコインベースのキャッシュにも対応する）

VB, WL, RK, L, P, TL = CB.VB, CB.WL, CB.RK, CB.L, CB.P, CB.TL
OUT = os.path.join(HERE, "..", "research", "robust_pick")
CBOUT = CB.OUT
RULES = ("今の選び方", "ならし1", "ならし2")
AVG = "2つの取引所の平均"
FORMS = CB.FORMS
KS = (1, 3)
SN, COINS = "ETHだけ", ("ETH",)


def nbr(ST, mode):
    """ならす相手の行番号（設定×最大9、足りない所は len(ST)）と数。mode 1：k の前後、2：k の前後 × 平均の日数の前後。"""
    pos = {st: i for i, st in enumerate(ST)}
    m = 3 if mode == 1 else 9
    idx = np.full((len(ST), m), len(ST))
    cnt = np.zeros(len(ST))
    for i, st in enumerate(ST):
        ki, ni = VB.KS_.index(st[0]), VB.NS.index(st[1])
        kr = VB.KS_[max(0, ki - 1):ki + 2]
        nr = (st[1],) if mode == 1 else VB.NS[max(0, ni - 1):ni + 2]
        nb = [pos[t] for k in kr for n in nr if (t := (k, n) + tuple(st[2:])) in pos]
        idx[i, :len(nb)] = nb
        cnt[i] = len(nb)
    return idx, cnt


def score(tr, W):
    sc = WL.stab_rows(tr)
    if W is not None:
        idx, cnt = W
        s = np.append(np.where(np.isfinite(sc), sc, 0.0), 0.0)
        sc = s[idx].sum(axis=1) / cnt
    sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
    return sc


def picks(B, K, W=None, last=False):
    """WL.walk と同じ選び方（W があれば安定度をならしてから）。戻り値：年の始まりの月→選んだ行。last なら今のデータで選ぶ（2027年）。"""
    out = {}
    for b in ([WL.M1] if last else range(24, WL.M1, 12)):
        sc = score(B[:, WL.M0:b], W)
        top = np.argsort(-sc)[:K]
        out[b] = top[np.isfinite(sc[top])]
    return out


def ev(pk, Rs):
    """回ごとの選んだ行を、回ごとの（設定×月）の並びに当てはめて平均する（two_lab と同じ足し方）。"""
    return sum(CB.apply(pk[h], Rs[h]) for h in pk) / len(pk)


def star(r):
    return (r["安定度"] >= 1.0 and r["安定度"] > r["ニセの95点"] and r["2021-2023"] >= 0.5
            and r["2024-2026"] >= 0.5 and r["コスト2倍"] >= 0.5)


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    rows, mrows, now = [], [], []
    for cn, cost in TL.COSTS.items():
        for fam in ("RB", "S1W"):
            t0 = time.time()
            ST = P.family(fam, 1)
            n = len(ST)
            Wd = {"今の選び方": None, "ならし1": nbr(ST, 1), "ならし2": nbr(ST, 2)}
            S = {src: {h: TL.Session(c_, COINS, h, ST, cost, null=True) for h in (0, 12)}
                 for src, c_ in (("Binance", cache), ("コインベース", cb))}
            yen = RK.yen_r(pd.Series(S["Binance"][0].F["ETH"]["atr"]).dropna().iloc[-1], "ETH")
            R = {src: {h: S[src][h].R for h in (0, 12)} for src in S}
            R2 = {src: {h: S[src][h].R2 for h in (0, 12)} for src in S}
            RA = {h: (R["Binance"][h] + R["コインベース"][h]) / 2 for h in (0, 12)}
            print(cn, fam, "並びができた", f"{time.time() - t0:.0f}秒", flush=True)
            # 2027年に使う設定（今のデータで選ぶ）
            for h in (0, 12):
                for K in KS:
                    for rule, W in list(Wd.items()) + [(AVG, None)]:
                        pb = picks(RA[h] if rule == AVG else R["Binance"][h], K, W, last=True)[WL.M1]
                        pc = pb if rule == AVG else picks(R["コインベース"][h], K, W, last=True)[WL.M1]
                        now.append(dict(コスト=cn, 家族=fam, 回=TL.JST[h], 選ぶ数=K, 選び方=rule,
                                        Binanceで選んだ設定=" / ".join(L.key(ST[i]) for i in pb),
                                        コインベースで選んだ設定="（同じ）" if rule == AVG else " / ".join(L.key(ST[i]) for i in pc),
                                        同じ数=len(set(pb) & set(pc))))
            for form, hs in FORMS.items():
                for K in KS:
                    t1 = time.time()
                    # ニセ：cb_lab.run と同じ種・同じ順で、4本のずらしから1本ずつ選ぶ。どの選び方にも同じニセを使う
                    rng = np.random.default_rng(zlib.crc32(f"cb{form}{cn}{fam}{SN}{K}".encode()))
                    NL = {}
                    for _ in range(L.NNULL):
                        acc = {}
                        for h in hs:
                            zc = rng.integers(0, 4, n)
                            Z = {src: S[src][h].NZ[zc, np.arange(n)] for src in S}
                            for rule, W in Wd.items():
                                for src, g in (("Binance", "A"), ("コインベース", "B")):
                                    acc[(rule, g)] = acc.get((rule, g), 0) + CB.apply(picks(Z[src], K, W), Z[src])
                            pa = picks((Z["Binance"] + Z["コインベース"]) / 2, K)
                            for src, g in (("Binance", "Binanceで取引"), ("コインベース", "コインベースで取引")):
                                acc[(AVG, g)] = acc.get((AVG, g), 0) + CB.apply(pa, Z[src])
                        for k_, v in acc.items():
                            NL.setdefault(k_, []).append(WL._st(v / len(hs)))
                    # 本物
                    PK = {}
                    for rule, W in Wd.items():
                        for src, g in (("Binance", "A"), ("コインベース", "B")):
                            PK[(rule, g)] = ({h: picks(R[src][h], K, W) for h in hs}, src)
                    pa = {h: picks(RA[h], K) for h in hs}
                    PK[(AVG, "Binanceで取引")] = (pa, "Binance")
                    PK[(AVG, "コインベースで取引")] = (pa, "コインベース")
                    for (rule, g), (pk, src) in PK.items():
                        x, x2 = ev(pk, R[src]), ev(pk, R2[src])
                        nl = np.array(NL[(rule, g)])
                        r = WL._row(x)
                        row = dict(コスト=cn, 家族=fam, 形=form, 選ぶ数=K, 選び方=rule, 組=g, **r,
                                   安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2),
                                   ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                   ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                   **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                   始める資金=len(hs) * yen * K / RK.RISK)
                        row["判定"] = "★" if star(row) else "×"
                        if g == "B":
                            pA = PK[(rule, "A")][0]
                            row["Aと同じ設定を選んだ割合"] = 100 * float(np.mean([len(set(pA[h][b]) & set(pk[h][b])) / max(len(pA[h][b]), 1)
                                                                          for h in hs for b in pA[h]]))
                        rows.append(row)
                    # 学ぶ値段の入れ替え200回（cb_lab.mix と同じ種）。どの選び方にも同じ入れ替えを使う
                    rngm = np.random.default_rng(zlib.crc32(f"cbmix{form}{cn}{fam}{SN}{K}".encode()))
                    MR = {rule: [] for rule in Wd}
                    for _ in range(L.NNULL):
                        u = rngm.random(R["Binance"][0].shape[1]) < 0.5
                        M = {h: np.where(u[None, :], R["コインベース"][h], R["Binance"][h]) for h in hs}
                        for rule, W in Wd.items():
                            pk = {h: picks(M[h], K, W) for h in hs}
                            x, x2 = ev(pk, R["Binance"]), ev(pk, R2["Binance"])
                            r = WL._row(x)
                            MR[rule].append(dict(安定度=r["安定度"], 前=r["2021-2023"], 後=r["2024-2026"], 倍=WL._st(x2),
                                                 後半=VB.stab(x[VB.W0 - 24:])))
                    for rule in Wd:
                        D = pd.DataFrame(MR[rule])
                        ok = (D.安定度 >= 1.0) & (D.前 >= 0.5) & (D.後 >= 0.5) & (D.倍 >= 0.5)
                        mrows.append(dict(コスト=cn, 家族=fam, 形=form, 選ぶ数=K, 選び方=rule,
                                          安定度_10点=float(D.安定度.quantile(0.1)), 安定度_中央値=float(D.安定度.median()),
                                          安定度_90点=float(D.安定度.quantile(0.9)), 星の条件を満たす割合=100 * float(ok.mean()),
                                          安定度_2023年6月から_中央値=float(D.後半.median()), コスト2倍_中央値=float(D.倍.median())))
                    print(cn, fam, form, f"上位{K}", "おわり", f"{time.time() - t1:.0f}秒", flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, "res.csv"), index=False)   # 途中でも残す
            pd.DataFrame(mrows).to_csv(os.path.join(OUT, "mix.csv"), index=False)
            pd.DataFrame(now).to_csv(os.path.join(OUT, "picks2027.csv"), index=False)
    summary()


def summary():
    D = pd.read_csv(os.path.join(OUT, "res.csv"))
    M = pd.read_csv(os.path.join(OUT, "mix.csv"))
    idx = ["コスト", "家族", "形", "選ぶ数", "選び方"]
    out = []
    for key_, g in D.groupby(idx, sort=False):
        d = dict(zip(idx, key_))
        gg = g.set_index("組")
        if d["選び方"] == AVG:
            a, b = gg.loc["Binanceで取引"], gg.loc["コインベースで取引"]
            share, same = np.nan, np.nan
        else:
            a, b = gg.loc["A"], gg.loc["B"]
            m = M[(M[idx] == pd.Series(d)).all(axis=1)]
            share = float(m["星の条件を満たす割合"].iloc[0])
            same = float(b["Aと同じ設定を選んだ割合"])
        d.update(安定度_Binance=a["安定度"], 判定_Binance=a["判定"], 安定度_コインベース=b["安定度"], 判定_コインベース=b["判定"],
                 入れ替えで星の割合=share, 同じ設定を選んだ割合=same,
                 安定度_2023年6月から_Binance=a["安定度_2023年6月から"], 始める資金=a["始める資金"])
        d["取引所が変わっても★"] = "★" if (a["判定"] == "★" and b["判定"] == "★" and (d["選び方"] == AVG or share >= 50)) else ""
        out.append(d)
    S = pd.DataFrame(out)
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(S.round(2).to_string(index=False))


def check(cache):
    """今の選び方の数字が coinbase_check の wf.csv・mix.csv と同じか。"""
    D = pd.read_csv(os.path.join(OUT, "res.csv"))
    M = pd.read_csv(os.path.join(OUT, "mix.csv"))
    W = pd.read_csv(os.path.join(CBOUT, "wf.csv"))
    X = pd.read_csv(os.path.join(CBOUT, "mix.csv"))
    W = W[W.銘柄 == SN]
    X = X[X.銘柄 == SN]
    gmap = {"A": "A：Binance", "B": "B：コインベース"}
    d = D[D.選び方 == "今の選び方"].copy()
    d["組"] = d["組"].map(gmap)
    j = d.merge(W, on=["コスト", "家族", "形", "選ぶ数", "組"], suffixes=("", "_cb"))
    for c in ("安定度", "ニセの95点", "コスト2倍", "安定度_2023年6月から"):
        print(c, "行", len(j), "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_cb"]))))
    m = M[M.選び方 == "今の選び方"].merge(X, on=["コスト", "家族", "形", "選ぶ数"], suffixes=("", "_cb"))
    for c in ("星の条件を満たす割合", "安定度_中央値"):
        print("入れ替え", c, "行", len(m), "差の最大", float(np.nanmax(np.abs(m[c] - m[c + "_cb"]))))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"run": lambda: run(a[0]), "check": lambda: check(a[0]), "summary": summary}[a[1]]()
