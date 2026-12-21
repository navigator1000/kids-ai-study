#!/usr/bin/env python3
"""資金が195万円より少ない時の回し方（2026-12-21、計画書 research/risk_size.md）。

1R（前の日までの ATR 1つ分）を資金の0.5%・1%・2%（参考に3%・4%）にした時の、要る資金・複利の成績・連敗・3年の見通し
（20日のかたまりのブートストラップ）・要るレバレッジ・最小ロットのずれを、RB2-BE-1・RB-BE-1・RB2-BE-1×P5 で数える。
1回の取引の量は今までと同じ割合（1日2回の形は1回あたり1R の半分）。Binance の値段、費用は Vantage の仕様どおり（vs_lab.py）。

使い方：python3 -I -W ignore project/tools/rs_lab.py <cache_bw> run
       python3 -I -W ignore project/tools/rs_lab.py <cache_bw> recent   後から足した確かめ（判定は変えない）：直近の比べる期間
         （2023年6月〜2026年11月）の取引だけで複利の成績とブートストラップを出す（recent.csv）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cs2v_lab as V  # noqa: E402  （読み込むと vs_lab も読み込まれ、Vantage の仕様どおりのスワップに替えられる）

VS, C2, TL, L, P, RK, VB = V.VS, V.C2, V.TL, V.L, V.P, V.RK, V.VB
OUT = os.path.join(HERE, "..", "research", "risk_size")
RISKS = (0.005, 0.01, 0.02, 0.03, 0.04)
VARS = ("仕様どおり", "仕様どおり＋すべり0.05%")
FORMS = {"RB2-BE-1": ((0, 12), False), "RB-BE-1": ((0,), False), "RB2-BE-1×P5": ((0, 12), True)}
NPATH, BLOCK, DAYS, CHUNK = 10000, 20, 3 * 365, 2000
D0, D1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-11-30")
YRS = ((D1 + pd.Timedelta(days=1)) - D0).days / 365.25
COINS = ("BTC", "ETH")


def trades(S, hs, cost):
    """選び直しは今までどおり（K=1）。1回の取引の重み w は 1/回の数。"""
    out = []
    for h in hs:
        out += C2.sess_trades(L, S[h], S[h].walk(1)[2], 1.0 / len(hs), cost, h)
    T = pd.concat(out, ignore_index=True)
    T = pd.DataFrame(dict(d=pd.to_datetime(T.d), coin=T.coin, s=T.s.astype(int), h=T.h.astype(int), w=T.w, R=T.R))
    T = T[(T.d >= D0) & (T.d <= D1)].sort_values(["d", "h", "coin"], kind="stable").reset_index(drop=True)
    atrp = {(h, a): pd.Series(S[h].F[a]["atr"] / S[h].F[a]["o"], S[h].F[a]["idx"]) for h in hs for a in COINS}
    T["atrp"] = np.nan
    for (h, a), s in atrp.items():
        i = ((T.h == h) & (T.coin == a)).to_numpy()
        T.loc[i, "atrp"] = s.reindex(T.d[i]).to_numpy()
    assert T.atrp.notna().all() and (T.atrp > 0).all()
    return T


def equity(T, u, r):
    """取引ごとに、入った時（注文を出す回の始まり）の資金で量を決め、閉じた順に足す。戻り値は閉じた時刻ごとの資金（始め＝1）。"""
    st = pd.DataFrame(dict(d=T.d, h=T.h, u=u)).groupby(["d", "h"], sort=True).u.sum().reset_index()
    ent = st.d + pd.to_timedelta(st.h, unit="h")
    cls = ent + pd.Timedelta(days=1)
    j = np.searchsorted(cls.to_numpy(), ent.to_numpy(), side="right") - 1     # 入る時までに閉じた最後の回
    E = np.empty(len(st) + 1)
    E[0] = 1.0
    uu = st.u.to_numpy()
    for k in range(len(st)):
        E[k + 1] = E[k] + E[j[k] + 1] * r * uu[k]
    return st, cls, E


def under_water(cls, E):
    t = np.concatenate([[(D0 - pd.Timestamp(0)).days], (cls - pd.Timestamp(0)).dt.days.to_numpy()]).astype(float)
    pk_t, pk, best, start = t[0], E[0], 0.0, None    # 落ち込みは、山の時刻から山を取り戻した時刻まで（山のまま動かない間は数えない）
    for k in range(1, len(E)):
        if E[k] >= pk:
            if start is not None:
                best, start = max(best, t[k] - start), None
            pk, pk_t = E[k], t[k]
        elif start is None:
            start = pk_t
    return max(best, t[-1] - start) if start is not None else best


def streaks(u, r):
    """負けた取引の最長の連続と、その間に減った割合、連敗の中でいちばん大きく減った割合（%）。"""
    lose = u < 0
    best_n, best_loss, worst = 0, 0.0, 0.0
    n, eq = 0, 1.0
    for x, lz in zip(u, lose):
        if lz:
            n += 1
            eq *= 1 + r * x
            if n > best_n:
                best_n, best_loss = n, eq - 1
            worst = min(worst, eq - 1)
        else:
            n, eq = 0, 1.0
    return best_n, 100 * best_loss, 100 * worst


def boot_index(n):
    rng = np.random.default_rng(20261221)
    nb = -(-DAYS // BLOCK)
    st = rng.integers(0, n - BLOCK + 1, size=(NPATH, nb))
    return (st[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NPATH, -1)[:, :DAYS]


def boot(x, idx, r):
    dd, fin = [], []
    for c in range(0, NPATH, CHUNK):
        E = np.cumprod(1 + r * x[idx[c:c + CHUNK]], axis=1)
        E = np.concatenate([np.ones((len(E), 1)), E], axis=1)
        dd.append((1 - E / np.maximum.accumulate(E, axis=1)).max(axis=1))
        fin.append(E[:, -1])
    dd, fin = np.concatenate(dd), np.concatenate(fin)
    return {**{f"3年で落ち込み{p}%超の割合": 100 * float((dd > p / 100).mean()) for p in (10, 20, 30, 50)},
            "3年後に減っている割合": 100 * float((fin < 1).mean()), "3年の増え方_中央値": 100 * float(np.median(fin) - 1),
            "3年の増え方_下から5%": 100 * float(np.quantile(fin, 0.05) - 1), "3年の増え方_上から5%": 100 * float(np.quantile(fin, 0.95) - 1),
            "3年の落ち込み_中央値": 100 * float(np.median(dd)), "3年の落ち込み_上から5%": 100 * float(np.quantile(dd, 0.95))}


def leverage(T, q, one):
    """同時に持つ取引の建玉の合計÷資金。9時の回（翌9時まで）と21時の回（翌21時まで）は12時間重なるとみなす（多めに数える）。"""
    Q = pd.DataFrame(dict(d=T.d, h=T.h, q=q)).groupby(["d", "h"]).q.sum().unstack(fill_value=0.0)
    days = pd.date_range(D0, D1, freq="D")
    q0 = Q.get(0, pd.Series(dtype=float)).reindex(days, fill_value=0.0).to_numpy()
    if one:
        lev = q0
    else:
        q12 = Q.get(12, pd.Series(dtype=float)).reindex(days, fill_value=0.0).to_numpy()
        lev = np.concatenate([q0 + np.concatenate([[0.0], q12[:-1]]), q0 + q12])
    lev = lev[lev > 0]
    return float(lev.max()), float(np.quantile(lev, 0.99))


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    n_bn = V.updays(cache)
    ST = P.family("RB", len(coins))
    ref = pd.read_csv(os.path.join(V.OUT, "months.csv"), index_col=0)
    rows, caps, lots = [], [], []
    idx = None
    for var in VARS:
        VS.CUR.update(VS.VARIANTS[var])
        cost = {a: v + VS.CUR["slip"] for a, v in V.COST.items()}
        S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
        yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in coins}
        if var == VARS[0]:
            atr = pd.Series(S[0].F["BTC"]["atr"], S[0].F["BTC"]["idx"])
            a1 = atr[(atr.index > D1 - pd.DateOffset(years=1)) & (atr.index <= D1)]
            lots.append(dict(期間=f"{a1.index[0].date()}〜{a1.index[-1].date()}", ATRの最小=float(a1.min()), ATRの中央値=float(a1.median()),
                             ATRの最大=float(a1.max()), ATRの最後=float(a1.iloc[-1]), 最後に対する最小=float(a1.min() / a1.iloc[-1]),
                             最後に対する最大=float(a1.max() / a1.iloc[-1]), 最後より高かった日の割合=100 * float((a1 > a1.iloc[-1]).mean()),
                             最後の1_5倍より高かった日の割合=100 * float((a1 > 1.5 * a1.iloc[-1]).mean()),
                             BTC0_01ロットの円_最後=yen["BTC"], ETH0_01ロットの円_最後=yen["ETH"]))
            print("BTC の ATR（直近1年）", {k: round(v, 3) if isinstance(v, float) else v for k, v in lots[-1].items()}, flush=True)
        for form, (hs, p5) in FORMS.items():
            T = trades(S, hs, cost)
            size = V.p5_size(T, n_bn)[0] if p5 else np.ones(len(T))
            u = (T.R * T.w).to_numpy() * size
            mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
            mon = np.bincount(mi, weights=u, minlength=C2.NM)[:C2.NM]
            if var == "仕様どおり" and form != "RB-BE-1":
                col = "RB2-BE-1×P5｜A｜仕様どおり" if p5 else "RB2-BE-1（もと）｜A｜仕様どおり"
                dm = float(np.abs(mon * 0.5 - ref[col].to_numpy()).max())
                print(form, "前の確かめの月の損益との差の最大", round(dm, 6), flush=True)
                assert dm < 1e-3, "前の確かめと月の損益が違う"
            if var == VARS[0]:
                smin = C2.SMALL if p5 else 1.0
                old = len(hs) * max(yen[a] for a in coins) * 1 / RK.RISK / smin
                for r in RISKS:
                    cap = len(hs) * yen["BTC"] / (r * smin)
                    assert r != RK.RISK or abs(cap - old) < 1e-6
                    caps.append(dict(形=form, 一R=f"{100 * r:g}%", 要る資金=round(cap), ETHのいちばん小さい1回の量_ロット=round(cap * r / len(hs) * smin / yen["ETH"] * 0.01, 3)))
                caps.append(dict(形=form, 一R=f"10万円で回すなら{100 * len(hs) * yen['BTC'] / (100000 * smin):.1f}%", 要る資金=100000, ETHのいちばん小さい1回の量_ロット=np.nan))
            daily = pd.Series(u).groupby(T.d.to_numpy()).sum().reindex(pd.date_range(D0, D1, freq="D"), fill_value=0.0).to_numpy()
            if idx is None:
                idx = boot_index(len(daily))
            mneg = mon < 0
            runs = np.diff(np.flatnonzero(np.diff(np.concatenate([[0], mneg.astype(int), [0]])) != 0))[::2] if mneg.any() else [0]
            q = (T.w.to_numpy() * size) / T.atrp.to_numpy()
            lmax, l99 = leverage(T, q, len(hs) == 1)
            for r in RISKS:
                st, cls, E = equity(T, u, r)
                dd = 1 - E / np.maximum.accumulate(E)
                mk = (st.d.dt.year * 12 + st.d.dt.month - 1).to_numpy()
                mon_e = pd.Series(E[1:]).groupby(mk).last()
                mon_r = mon_e / mon_e.shift(1).fillna(1.0) - 1
                yr_e = mon_e.groupby(mon_e.index // 12).last()
                yr_r = yr_e / yr_e.shift(1).fillna(1.0) - 1
                sn, sl, sw = streaks(u, r)
                row = dict(費用=var, 形=form, 一R=f"{100 * r:g}%", 一年の増え方_複利=100 * (E[-1] ** (1 / YRS) - 1), 終わりの資金_倍=float(E[-1]),
                           いちばん大きい落ち込み=100 * float(dd.max()), 山に戻るまでの最長日数=under_water(cls, E),
                           いちばん悪い取引=100 * r * float(u.min()), いちばん悪い回=100 * r * float(st.u.min()),
                           いちばん悪い月=100 * float(mon_r.min()), いちばん悪い年=100 * float(yr_r.min()), マイナスの年=int((yr_r < 0).sum()),
                           最長の連敗_回=sn, その連敗で減った割合=sl, 連敗でいちばん減った割合=sw, 負けた月の最長の連続=int(max(runs)),
                           **boot(daily, idx, r), 要るレバレッジ_最大=r * lmax, 要るレバレッジ_99点=r * l99, 取引の数=len(T))
                ok1 = row["いちばん大きい落ち込み"] <= 15 and row["3年で落ち込み30%超の割合"] < 1
                ok2 = row["いちばん大きい落ち込み"] <= 25 and row["3年で落ち込み30%超の割合"] < 5
                row["目安"] = "○" if ok1 else ("△" if ok2 else "×")
                rows.append(row)
                print(var, form, row["一R"], "年", round(row["一年の増え方_複利"], 2), "落ち込み", round(row["いちばん大きい落ち込み"], 2),
                      "3年で30%超", round(row["3年で落ち込み30%超の割合"], 2), "連敗", sn, round(sl, 2), "レバ", round(row["要るレバレッジ_最大"], 2),
                      row["目安"], f"{time.time() - t0:.0f}秒", flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "result.csv"), index=False)
    pd.DataFrame(caps).to_csv(os.path.join(OUT, "capital.csv"), index=False)
    pd.DataFrame(lots).round(4).to_csv(os.path.join(OUT, "lot.csv"), index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(pd.DataFrame(caps).to_string(index=False))
    print(R.round(2).to_string(index=False))


def recent(cache):
    """後から足した確かめ（判定は変えない）：直近の比べる期間（2023年6月〜2026年11月）の取引だけで、複利の成績と同じブートストラップを出す。
    2019〜2020年の大きく勝った年を入れない、厳しめの見通し。"""
    coins = TL.SETS["BTCとETH"]
    n_bn = V.updays(cache)
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    cost = dict(V.COST)
    S = {h: TL.Session(cache, coins, h, P.family("RB", len(coins)), cost) for h in (0, 12)}
    r0 = pd.Timestamp("2023-06-01")
    yrs = ((D1 + pd.Timedelta(days=1)) - r0).days / 365.25
    rows, idx = [], None
    for form, (hs, p5) in FORMS.items():
        T = trades(S, hs, cost)
        size = V.p5_size(T, n_bn)[0] if p5 else np.ones(len(T))
        u = (T.R * T.w).to_numpy() * size
        m = (T.d >= r0).to_numpy()
        Tm, um = T[m].reset_index(drop=True), u[m]
        daily = pd.Series(um).groupby(Tm.d.to_numpy()).sum().reindex(pd.date_range(r0, D1, freq="D"), fill_value=0.0).to_numpy()
        if idx is None:
            idx = boot_index(len(daily))
        for r in RISKS:
            _, _, E = equity(Tm, um, r)
            row = dict(期間="2023年6月〜2026年11月", 形=form, 一R=f"{100 * r:g}%", 一年の増え方_複利=100 * (E[-1] ** (1 / yrs) - 1),
                       いちばん大きい落ち込み=100 * float((1 - E / np.maximum.accumulate(E)).max()), **boot(daily, idx, r))
            rows.append(row)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(os.path.join(OUT, "recent.csv"), index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "recent": recent}[sys.argv[2]](sys.argv[1])
