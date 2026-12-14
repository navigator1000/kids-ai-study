#!/usr/bin/env python3
"""Vantage の仕様どおりの費用（買いのスワップ・逆指値のすべり）で、毎年選び直す値幅ブレイクの★を計算し直す（2026-12-14）。
決まりは research/vantage_cost.md に、流す前に書いた。

今の検証のスワップ：全銘柄の買いに年30%・365日割りを、入った日ごとに同じだけ引く（vb_lab.SWAP）。売りは0。
Vantage の仕様：買いは BTC 年25.0%・ETH 年35.0%・SOL 年11.67%（360日割り）、売りは0。足の日付の曜日で、月〜木は1晩分、
  金は3晩分、土日は0（challenge_notify.py・line_notify.py の SCHED と同じ）。日足では入った時刻がわからないので、
  買いは全部払うとみなす（少し厳しめ）。ニセ（始値で入る）も同じ決まりで払う。
すべり：入る時だけ、入った値の slip だけ不利になる（買いも売りも）。コストに足すので、コスト2倍の確かめでは2倍になる。
差し込み方：s1_lab.base（two_lab・cb_lab が使う「1つの設定・1銘柄の毎日の R」）を包み、取引のあった日の R から
  （新しいスワップ − 今のスワップ）÷ATR を引く。量の工夫（2連敗で2倍など）はこのあとに掛かるので、スワップも同じ倍率になる。
ニセと入れ替えの種は cb_lab.py と同じ。だから「今の費用」の数字は research/coinbase_check/wf.csv の A：Binance と同じになる（check）。

使い方：python3 -I -W ignore project/tools/vs_lab.py <キャッシュ> unit | run [組の名前…] | check | summary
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
OUT = os.path.join(HERE, "..", "research", "vantage_cost")
RATE = {"BTC": 25.0, "ETH": 35.0, "SOL": 11.67}   # 買いのスワップ（年率%・360日割り）
FRI3 = (1, 1, 1, 1, 3, 0, 0)                       # 足の日付の曜日（月〜日）ごとの晩の数
VARIANTS = {
    "今の費用": dict(rate=None, sched=(1,) * 7, slip=0.0),
    "仕様どおり": dict(rate=RATE, sched=FRI3, slip=0.0),
    "仕様どおり＋すべり0.02%": dict(rate=RATE, sched=FRI3, slip=0.0002),
    "仕様どおり＋すべり0.05%": dict(rate=RATE, sched=FRI3, slip=0.0005),
    "土日にもつく場合": dict(rate=RATE, sched=(1, 1, 1, 1, 3, 1, 1), slip=0.0),
}
MAIN = "仕様どおり"
CUR = dict(VARIANTS["今の費用"])
OLD = VB.SWAP / 36500   # 今の検証の1晩分（入った値に対する割合）
_prev = L.base          # prep_lab.base_wk（休む曜日がなければ s1_lab.base と同じ）


def base_vs(F, a, st, cost, DR, shift=0):
    """s1_lab.base の R の、買いのスワップだけを CUR の決まりに入れ替える（rate が None なら何もしない）。"""
    R, hit = _prev(F, a, st, cost, DR, shift)
    if st[2] > 0 and CUR["rate"] is not None:
        f = F[a]
        e = f["o"] if shift else f["o"] + st[0] * f["rng"]
        new = CUR["rate"][a] / 36000 * np.asarray(CUR["sched"], float)[f["dow"]]
        with np.errstate(invalid="ignore", divide="ignore"):
            adj = np.nan_to_num((new - OLD) * e / f["atr"])
        R = np.where(hit, R - adj, R)
    return R, hit


L.base = base_vs


def rid(fam, form, sn, K):
    """ランキングの id（RB-ETH-1・S1W2-BE-3 など）"""
    return f"{fam}{'2' if form == '2回' else ''}-{'ETH' if sn == 'ETHだけ' else 'BE'}-{K}"


def star(r):
    return (r["安定度"] >= 1.0 and r["安定度"] > r["ニセの95点"] and r["2021-2023"] >= 0.5
            and r["2024-2026"] >= 0.5 and r["コスト2倍"] >= 0.5)


def unit(cache):
    """スワップの差し込みを、毎日の R を式から直接計算したものと比べる。曜日の向きも見る。"""
    CUR.update(VARIANTS[MAIN])
    cost = TL.COSTS["見た値"]
    worst, n = 0.0, 0
    for h in (0, 12):
        F = TL.load(cache, ("BTC", "ETH"), h)
        DR = L.dirs(F)
        f = F["ETH"]
        print(TL.JST[h], "の足の日付と曜日（月＝0）", [(str(d.date()), int(w)) for d, w in zip(f["idx"][-3:], f["dow"][-3:])])
        sts = [P.family("RB", 1)[i] for i in (0, 37, 100, 143, 201, 287)] + [P.family("S1W", 2)[i] for i in (5, 999, 2000)]
        for a in ("BTC", "ETH"):
            f = F[a]
            for st in sts:
                for shift in (0, 123):
                    R, hit = L.base(F, a, st, cost, DR, shift)
                    _, hit0 = P._base(F, a, st[:6], cost, DR, shift)
                    assert (hit == hit0).all()
                    k, s = st[0], st[2]
                    e = f["o"] if shift else f["o"] + s * k * f["rng"]
                    sw = RATE[a] / 36000 * np.asarray(FRI3, float)[f["dow"]] * e if s > 0 else 0.0
                    with np.errstate(invalid="ignore", divide="ignore"):
                        Rd = np.nan_to_num(np.where(hit, (s * (f["c"] - e) - cost[a] * e - sw) / f["atr"], 0.0))
                    worst = max(worst, float(np.abs(R - Rd).max()))
                    n += int(hit.sum())
            # 金曜の買いは平日の3倍、土日は0になっているか（スワップの分だけを取り出して見る）
            st = P.family("RB", 1)[0]   # 買い・工夫なし
            R1, hit = L.base(F, a, st, cost, DR)
            CUR.update(rate=None)
            R0, _ = L.base(F, a, st, cost, DR)
            CUR.update(VARIANTS[MAIN])
            e = f["o"] + st[0] * f["rng"]
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(hit, (R0 - R1) * f["atr"] / e + OLD, np.nan)   # その日の新しいスワップ（入った値に対する割合）
            got = {w: float(np.nanmedian(per[f["dow"] == w]) * 100) for w in range(7)}
            print(TL.JST[h], a, "曜日ごとの1回のスワップ（%、月〜日）", {w: round(v, 4) for w, v in got.items()})
    print("式から直接計算した R との差の最大", worst, "取引の数", n)


def run(cache, names=None):
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    names = names or list(VARIANTS)
    wpath, mpath = os.path.join(OUT, "wf.csv"), os.path.join(OUT, "mix.csv")
    rows = [r for r in (pd.read_csv(wpath).to_dict("records") if os.path.exists(wpath) else []) if r["組"] not in names]
    mrows = pd.read_csv(mpath).to_dict("records") if os.path.exists(mpath) and MAIN not in names else []
    for name in names:
        CUR.update(VARIANTS[name])
        for cn, cost0 in TL.COSTS.items():
            cost = {a: v + CUR["slip"] for a, v in cost0.items()}
            for fam in ("RB", "S1W"):
                for sn, coins in TL.SETS.items():
                    t0 = time.time()
                    ST = P.family(fam, len(coins))
                    n = len(ST)
                    S = {h: TL.Session(cache, coins, h, ST, cost, null=True) for h in (0, 12)}
                    C = {h: TL.Session(cb, coins, h, ST, cost) for h in (0, 12)} if name == MAIN else None
                    yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in coins}
                    for form, hs in CB.FORMS.items():
                        for K in TL.KS4:
                            # ニセ：cb_lab.run と同じ種・同じ順で、4本のずらしから1本ずつ選ぶ
                            rng = np.random.default_rng(zlib.crc32(f"cb{form}{cn}{fam}{sn}{K}".encode()))
                            nl = []
                            for _ in range(L.NNULL):
                                xs = 0.0
                                for h in hs:
                                    zc = rng.integers(0, 4, n)
                                    Z = S[h].NZ[zc, np.arange(n)]
                                    xs = xs + CB.apply(WL.walk(Z, K)[1], Z)
                                nl.append(WL._st(xs / len(hs)))
                            nl = np.array(nl)
                            pk = {h: WL.walk(S[h].R, K)[1] for h in hs}
                            x = sum(CB.apply(pk[h], S[h].R) for h in hs) / len(hs)
                            x2 = sum(CB.apply(pk[h], S[h].R2) for h in hs) / len(hs)
                            r = WL._row(x)
                            row = dict(組=name, コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K, id=rid(fam, form, sn, K), **r,
                                       安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2),
                                       ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                       ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                       **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                       始める資金=len(hs) * max(yen[a] for a in coins) * K / RK.RISK)
                            row["判定"] = "★" if star(row) else "×"
                            rows.append(row)
                            if C is not None:
                                # 入れ替え200回：cb_lab.mix と同じ種。学ぶ値段を月ごとに半々で入れ替え、Binance の値段で取引
                                rngm = np.random.default_rng(zlib.crc32(f"cbmix{form}{cn}{fam}{sn}{K}".encode()))
                                res = []
                                for _ in range(L.NNULL):
                                    u = rngm.random(S[0].R.shape[1]) < 0.5
                                    pm = {h: WL.walk(np.where(u[None, :], C[h].R, S[h].R), K)[1] for h in hs}
                                    xm = sum(CB.apply(pm[h], S[h].R) for h in hs) / len(hs)
                                    xm2 = sum(CB.apply(pm[h], S[h].R2) for h in hs) / len(hs)
                                    rm = WL._row(xm)
                                    res.append(dict(安定度=rm["安定度"], 前=rm["2021-2023"], 後=rm["2024-2026"], 倍=WL._st(xm2)))
                                M = pd.DataFrame(res)
                                ok = (M.安定度 >= 1.0) & (M.前 >= 0.5) & (M.後 >= 0.5) & (M.倍 >= 0.5)
                                mrows.append(dict(コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K, id=row["id"],
                                                  安定度_10点=float(M.安定度.quantile(0.1)), 安定度_中央値=float(M.安定度.median()),
                                                  安定度_90点=float(M.安定度.quantile(0.9)), 星の条件を満たす割合=100 * float(ok.mean())))
                    print(name, cn, fam, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
                    pd.DataFrame(rows).to_csv(wpath, index=False)   # 途中でも残す
                    if mrows:
                        pd.DataFrame(mrows).to_csv(mpath, index=False)
    summary()


def check():
    """「今の費用」の64行が coinbase_check の wf.csv（A：Binance）と同じか。"""
    D = pd.read_csv(os.path.join(OUT, "wf.csv"))
    W = pd.read_csv(os.path.join(CB.OUT, "wf.csv"))
    W = W[W.組 == "A：Binance"]
    k = ["コスト", "家族", "銘柄", "形", "選ぶ数"]
    j = D[D.組 == "今の費用"].merge(W, on=k, suffixes=("", "_cb"))
    print("行", len(j), "／ coinbase_check の A", len(W))
    for c in ("安定度", "ニセの95点", "コスト2倍", "安定度_2023年6月から", "2021-2023", "2024-2026"):
        print(c, "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_cb"]))))
    print("判定が違う行", int((j["判定"] != j["判定_cb"]).sum()))


def summary():
    D = pd.read_csv(os.path.join(OUT, "wf.csv"))
    names = [v for v in VARIANTS if v in set(D.組)]
    k = ["コスト", "家族", "銘柄", "形", "選ぶ数", "id"]
    S = D[D.組 == names[0]][k].copy()
    for v in names:
        d = D[D.組 == v].set_index(k)
        S = S.join(d[["安定度", "コスト2倍", "安定度_2023年6月から", "判定"]].rename(columns=lambda c: f"{c}｜{v}"), on=k)
    mp = os.path.join(OUT, "mix.csv")
    if os.path.exists(mp):
        M = pd.read_csv(mp).set_index(["コスト", "id"])["星の条件を満たす割合"].rename("入れ替えで星の割合｜" + MAIN)
        S = S.join(M, on=["コスト", "id"])
        X = pd.read_csv(os.path.join(CB.OUT, "mix.csv"))
        X["id"] = [rid(f, fo, s, K_) for f, fo, s, K_ in zip(X.家族, X.形, X.銘柄, X.選ぶ数)]
        S = S.join(X.set_index(["コスト", "id"])["星の条件を満たす割合"].rename("入れ替えで星の割合｜前"), on=["コスト", "id"])
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 400)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 60)
    show = ["コスト", "id"] + [f"安定度｜{v}" for v in names] + [f"判定｜{v}" for v in names]
    print(S[show].round(3).to_string(index=False))
    print(D.groupby(["組", "コスト"], sort=False).判定.apply(lambda v: int((v == "★").sum())).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    {"unit": lambda: unit(a[0]), "run": lambda: run(a[0], a[2:] or None), "check": check, "summary": summary}[a[1]]()
