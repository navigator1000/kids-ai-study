"""見つかった手法のランキング（正直な確かめの成績で並べる）

みんな同じ決まりで比べる：
  ・比べる期間：2023年6月〜2026年11月（42か月）。12個の作り方を正直に確かめられるのがこの期間からなので、全部そろえる。
  ・選ぶのは、その時点より前のデータだけ（後から良かったものを選ばない）。後から選んだものは「参考」で、順位はつけない。
  ・コスト（往復）：「見た値」＝Vantage のアプリで見た買値と売値の差の平均（research/spread_obs.csv、spread_obs.py）、
                    「想定」＝BTC・ETH 0.05%、SOL 0.10%。選ぶところから、そのコストで計算し直す。
  ・1R＝資金の0.5%（単利）。重み w の注文は 0.5%×w。
  ・順位は「比べる期間の安定度」（月ごとの損益の平均÷ばらつき×√12）の高い順。

判定：
  ★（優秀）前から決めている4つの確かめを全部通ったものだけ：2019〜2026年の安定度1.0以上／ニセ（でたらめな入り）の95%点より上／
           2021〜23年と2024〜26年がどちらも0.5以上／コスト2倍でも0.5以上。
  △（まずまず）比べる期間の安定度0.5以上で、コスト2倍でもマイナスにならない。
  ×（弱い）それ以外。

使い方（S＝スクラッチパッド）：
  python3 -I -W ignore project/tools/rank_lab.py $S/cache collect rb pf12 chart extra   # 成績を集める → research/rank/entries.csv, months.csv
  python3 -I -W ignore project/tools/rank_lab.py $S/cache build                         # 並べる → research/rank/ranking.csv, research/ranking.md, ページ

新しい手法を足すとき：取引の一覧（d＝決済日、R、w＝重み、coin）を作り、entry() で数字を出して add_entries() に渡す。
"""
import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "rank")
W0, W1 = pd.Period("2023-06", "M"), pd.Period("2026-11", "M")
MONTHS = pd.period_range(W0, W1, freq="M")
LONG = pd.period_range("2019-01", W1, freq="M")
YRS = len(MONTHS) / 12
HALF = 19                     # 前半 2023-06〜2024-12、後半 2025-01〜2026-11
import spread_obs as SO  # noqa: E402
COST = {"見た値": SO.observed(), "想定": dict(BTC=0.0005, ETH=0.0005, SOL=0.0010)}   # 見た値は research/spread_obs.csv の平均
COSTTXT = {"見た値": SO.describe(), "想定": "BTC・ETH 0.05%・SOL 0.10%（前から使っている想定、往復）"}
LOT = dict(BTC=1.0, ETH=1.0, SOL=10.0, BNB=1.0)   # 1ロットの枚数（0.01ロット＝BTC 0.01枚、ETH 0.01枚、SOL 0.1枚、BNB 0.01枚）
USDJPY = 161.4   # 2026-12-11 の終値（Yahoo の JPY=X）。前は154.1を使っていた
RISK = 0.005
TODAY = "2026-12-12"
COLS = ["id", "コスト", "名前", "なかま", "銘柄", "時間足", "選び方", "種類", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率",
        "最大の落ち込み", "年", "プラスの月", "コスト2倍", "2019年から", "★", "★の確かめ", "必要な資金", "追加日", "メモ"]


def tmp(cache):
    d = os.path.join(os.path.dirname(os.path.abspath(cache)), "rank")
    os.makedirs(d, exist_ok=True)
    return d


def stab(m):
    m = np.asarray(m, float)
    return float(m.mean() / m.std(ddof=1) * np.sqrt(12)) if len(m) > 2 and m.std(ddof=1) > 0 else np.nan


def monthly(tr):
    return (tr.R * tr.w * 0.5).groupby(pd.to_datetime(tr.d).dt.to_period("M")).sum()


def summarize(tr, tr2=None):
    """tr：取引の一覧（d＝決済日, R, w）。tr2：同じ取引をコスト2倍にしたもの。戻り値：数字と、比べる期間の月ごとの損益（%）。"""
    tr = tr.assign(d=pd.to_datetime(tr.d))
    mon = monthly(tr)
    m = mon.reindex(MONTHS, fill_value=0.0)
    w = tr[(tr.d >= W0.start_time) & (tr.d <= W1.end_time)]
    day = (w.R * w.w * 0.5).groupby(w.d.dt.normalize()).sum().sort_index()
    eq = np.r_[0.0, day.cumsum().values]
    pos, neg = float((w.R.clip(lower=0) * w.w).sum()), float((-w.R.clip(upper=0) * w.w).sum())
    out = dict(安定度=stab(m), 前半=stab(m[:HALF]), 後半=stab(m[HALF:]), PF=pos / neg if neg > 0 else np.nan,
               年の取引回数=len(w) / YRS, 勝率=100 * float((w.R > 0).mean()) if len(w) else np.nan,
               最大の落ち込み=float((np.maximum.accumulate(eq) - eq).max()), 年=float(m.sum() / YRS), プラスの月=100 * float((m > 0).mean()))
    if tr2 is not None:
        out["コスト2倍"] = stab(monthly(tr2).reindex(MONTHS, fill_value=0.0))
    if tr.d.min() < pd.Timestamp("2019-02-01"):
        out["2019年から"] = stab(mon.reindex(LONG, fill_value=0.0))
    return out, m


def star(c):
    """前から決めている4つの確かめ（c：2019年から, ニセ95, 前, 後, 倍）。足りない確かめがあれば★にしない。"""
    if c is None or any(pd.isna(c.get(k)) for k in ("2019年から", "ニセ95", "前", "後", "倍")):
        return False, ""
    ok = c["2019年から"] >= 1.0 and c["2019年から"] > c["ニセ95"] and c["前"] >= 0.5 and c["後"] >= 0.5 and c["倍"] >= 0.5
    txt = f"2019年から{c['2019年から']:.2f}（ニセの95%点{c['ニセ95']:.2f}）・2021〜23年{c['前']:.2f}・2024〜26年{c['後']:.2f}・コスト2倍{c['倍']:.2f}"
    return bool(ok), txt


def entry(meta, cn, tr, tr2=None, chk=None, capital=np.nan):
    s, m = summarize(tr, tr2)
    ok, txt = star(chk)
    row = dict(meta, コスト=cn, **s)
    row.update({"★": ok and meta.get("種類") == "正直", "★の確かめ": txt, "必要な資金": capital})
    row.setdefault("追加日", TODAY)
    return row, m


def add_entries(rows, months):
    """entries.csv と months.csv に足す（同じ id・コストは置き換える）。"""
    os.makedirs(OUT, exist_ok=True)
    fe, fm = os.path.join(OUT, "entries.csv"), os.path.join(OUT, "months.csv")
    E = pd.read_csv(fe) if os.path.exists(fe) else pd.DataFrame(columns=COLS)
    M = pd.read_csv(fm, index_col=0) if os.path.exists(fm) else pd.DataFrame(index=[str(p) for p in MONTHS])
    new = pd.DataFrame(rows).reindex(columns=COLS)
    if len(E):
        old = E.set_index(["id", "コスト"])
        for _, r in new.iterrows():   # 前からある手法は、最初に載った日を残す
            if (r["id"], r["コスト"]) in old.index:
                new.loc[_, "追加日"] = old.loc[(r["id"], r["コスト"]), "追加日"]
        keep = ~E.set_index(["id", "コスト"]).index.isin(new.set_index(["id", "コスト"]).index)
        E = pd.concat([E[keep], new], ignore_index=True)
    else:
        E = new
    for (i, cn), m in months.items():
        M[f"{i}|{cn}"] = np.round(m.values, 4)
    E.to_csv(fe, index=False)
    M.to_csv(fm)


def yen_r(atr, coin):
    """0.01ロットで 1R（ATR 1つ分）動いた時の円"""
    return float(atr) * 0.01 * LOT[coin] * USDJPY


# ---------------------------------------------------------------- 値幅ブレイク（毎年選び直す）
def part_rb(cache):
    import vb_lab as VB
    import wf_lab as WL
    F = {a: VB.feats(VB.load(cache, a)) for a in VB.COINS}
    ST = VB.settings()
    VW = pd.DataFrame(VB.wf_rows(F, ST, COST)[0])     # ★の確かめの数字も、いまのコストで計算し直す
    yen = {a: yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in VB.COINS}
    nm = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH"), "3銘柄": ("3C", "BTC・ETH・SOL")}
    rows, months, keep = [], {}, {}
    for cn in COST:
        cost = COST[cn]
        Rm = {a: np.array([VB.one(F[a], st, cost[a])[0] for st in ST]) for a in VB.COINS}
        memo = {}
        for sn, coins in VB.SETS.items():
            R = sum(Rm[a] for a in coins)
            for K in VB.KS:
                _, pk = WL.walk(R, K)
                parts = {1: [], 2: []}
                for b, top in pk.items():
                    y0 = pd.Timestamp(2017 + b // 12, 1, 1)
                    y1 = y0 + pd.DateOffset(years=1)
                    for t in top:
                        for a in coins:
                            idx = F[a]["idx"]
                            for mult in (1, 2):
                                if (t, a, mult) not in memo:
                                    memo[(t, a, mult)] = VB.rday(F[a], ST[t], mult * cost[a])
                                r, hit = memo[(t, a, mult)]
                                sel = np.asarray(hit & (idx >= y0) & (idx < y1))
                                parts[mult].append(pd.DataFrame(dict(d=idx[sel], R=r[sel], w=1.0 / len(top), coin=a)))
                tr, tr2 = (pd.concat(parts[k], ignore_index=True) for k in (1, 2))
                v = VW[(VW["コスト"] == cn) & (VW["銘柄"] == sn) & (VW["選ぶ数"] == K)].iloc[0]
                chk = {"2019年から": v["安定度"], "ニセ95": v["ニセの95点"], "前": v["2021-2023"], "後": v["2024-2026"], "倍": v["コスト2倍"]}
                meta = dict(id=f"RB-{nm[sn][0]}-{K}", 名前=f"値幅ブレイク（上位{K}個を毎年選び直す）", なかま="値幅ブレイク", 銘柄=nm[sn][1],
                            時間足="日足", 選び方="毎年1月に、前の月までの成績で選び直す", 種類="正直",
                            メモ="始値から前の日の値幅×k だけ動いたら入り、その日の終わりに決済")
                row, m = entry(meta, cn, tr, tr2, chk, max(yen[a] for a in coins) * K / RISK)
                rows.append(row)
                months[(meta["id"], cn)] = m
        # 参考：A01 そのまま（後から選んだ形）
        tr, tr2 = [], []
        for a in ("BTC", "ETH"):
            idx = F[a]["idx"]
            for st, wgt in (((0.8, 5, 1, "なし"), 1.0), ((0.8, 5, -1, "なし"), 0.5)):
                for mult, lst in ((1, tr), (2, tr2)):
                    r, hit = VB.rday(F[a], st, mult * cost[a])
                    sel = np.asarray(hit & (idx >= pd.Timestamp("2019-01-01")))
                    lst.append(pd.DataFrame(dict(d=idx[sel], R=r[sel], w=wgt, coin=a)))
        meta = dict(id="REF-A01", 名前="A01 値幅ブレイク（固定）", なかま="値幅ブレイク", 銘柄="BTC・ETH", 時間足="日足",
                    選び方="前の検証で、全部の期間を見てから選んだ形", 種類="参考", メモ="k0.8・5日平均の上なら買い、下なら売り（売りは半分）")
        row, m = entry(meta, cn, pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True), None, max(yen["BTC"], yen["ETH"]) / RISK)
        rows.append(row)
        months[(meta["id"], cn)] = m
        print("値幅ブレイク", cn, "おわり", flush=True)
    add_entries(rows, months)
    return rows


# ---------------------------------------------------------------- チャートの形（毎年選び直す）
def chart_trades(CL, libs, key, sym, cost):
    tf, fam, side, filt, stop, ex = key.split("|")
    side, filt = int(side), int(filt)
    if (sym, tf) not in libs:
        d = CL.prep(sym, tf)
        libs[(sym, tf)] = (d, CL.both_sides(d))
    d, lib = libs[(sym, tf)]
    f = lib[side][fam]
    sig = f["sig"] & d["ok"]
    if filt:
        sig = sig & (d["up"] if side > 0 else d["dn"])
    _, xt, xp = [e for e in CL.EXITS if e[0] == ex][0]
    X, RA, _ = CL.run(d, f, side, np.ascontiguousarray(sig), dict(CL.STOPS)[stop], xt, xp, cost)
    tt = (pd.to_datetime(d["t1"][X] * 86400, unit="s") - pd.Timedelta("1min")).normalize()
    return pd.DatetimeIndex(tt), np.asarray(RA, float)


def obs_grid(CL, WL):
    """見た値のコストでのチャートの形の総当たり（ずらしなし）。コストが変わると別の場所に作り直す（約20秒）。"""
    c = COST["見た値"]
    sub = os.path.join(WL.OUT, "spread_obs_" + "_".join(f"{c[a] * 1e6:.0f}" for a in ("BTC", "ETH", "SOL")))
    base, old = WL.OUT, dict(CL.COST)
    try:
        WL.OUT = sub
        CL.COST.update(c)
        WL.grid("1", "0")
    finally:
        WL.OUT = base
        CL.COST.update(old)
    return sub


def part_chart(cache):
    import chart_lab as CL
    import wf_lab as WL
    base, old = WL.OUT, dict(CL.COST)
    scen = {"想定": base, "見た値": obs_grid(CL, WL)}
    sets = {"3銘柄": ("3C", ("BTC", "ETH", "SOL"), "BTC・ETH・SOL"), "BTCとETH": ("BE", ("BTC", "ETH"), "BTC・ETH"),
            "ETHだけ": ("ETH", ("ETH",), "ETH"), "BTCだけ": ("BTC", ("BTC",), "BTC")}
    SM = pd.read_csv(os.path.join(base, "wf_summary.csv"))
    sm = SM[(SM["候補"] == "全部") & (SM["選ぶ数"] == 10)].iloc[0]
    libs, rows, months, keep = {}, [], {}, {}
    try:
        for cn, sub in scen.items():
            WL.OUT = sub
            CL.COST.update(old if cn == "想定" else COST[cn])
            G, M = WL.load("grid")
            memo = {}
            for sn, (sid, coins, label) in sets.items():
                k = G["sym"].isin(coins).to_numpy()
                g = WL.basket(G[k], M[k])
                z = g.index.get_level_values(1)
                R, keys = g.values[z == 0], g.index.get_level_values(0)[z == 0]
                x, pk = WL.walk(R, 10)
                parts, cap = {1: [], 2: []}, 0.0
                for b, top in pk.items():
                    y0 = pd.Timestamp(2017 + b // 12, 1 + b % 12, 1)
                    y1 = y0 + pd.DateOffset(years=1)
                    for t in top:
                        key = keys[t]
                        for sym in coins:
                            for mult in (1, 2):
                                if (key, sym, mult) not in memo:
                                    memo[(key, sym, mult)] = chart_trades(CL, libs, key, sym, mult * CL.COST[sym])
                                tt, ra = memo[(key, sym, mult)]
                                sel = np.asarray((tt >= y0) & (tt < y1))
                                parts[mult].append(pd.DataFrame(dict(d=tt[sel], R=ra[sel], w=1.0 / len(top), coin=sym)))
                            if b == max(pk):     # 2027年に近い、いちばん新しい年の設定で資金の目安を出す
                                d = libs[(sym, key.split("|")[0])][0]
                                cap = max(cap, yen_r(np.nanmedian(d["a"][-500:]), sym) * len(top) / RISK)
                tr, tr2 = (pd.concat(parts[q], ignore_index=True) for q in (1, 2))
                xw = pd.Series(x, LONG)[MONTHS]
                chk = None
                if cn == "想定" and sn == "3銘柄":
                    chk = {"2019年から": sm["安定度"], "ニセ95": sm["でたらめ95%"], "前": sm["2021-2023"], "後": sm["2024-2026"], "倍": sm["コスト2倍"]}
                meta = dict(id=f"CH-{sid}-10", 名前="チャートの形（上位10個を毎年選び直す）", なかま="チャートの形", 銘柄=label,
                            時間足="1時間足・4時間足など", 選び方="毎年1月に、前の月までの成績で約6万通りから選び直す", 種類="正直",
                            メモ="約60種の入り方×止め方×出方の総当たりから、成績の安定した10個")
                row, m = entry(meta, cn, tr, tr2, chk, cap)
                row["メモ"] += f"（月の表からの安定度 {stab(xw):.2f}）"
                rows.append(row)
                months[(meta["id"], cn)] = m
                if sn == "3銘柄":
                    keep[cn] = (tr, tr2, cap)
            print("チャートの形", cn, "おわり", flush=True)
    finally:
        WL.OUT = base
        CL.COST.update(old)
    add_entries(rows, months)
    with open(os.path.join(tmp(cache), "chart.pkl"), "wb") as f:
        pickle.dump(keep, f)
    return rows


# ---------------------------------------------------------------- 12個の作り方（約7か月ごとに選び直す）
def pf12_trades(cache, cost):
    import pf12_wf_lab as PW
    XL, P1 = PW.XL, PW.P1
    old = dict(XL.COST)
    XL.COST.update({a: cost[a] for a in XL.COINS})
    try:
        X, days, fx = XL.load(cache)
        VO = {a: P1.vol5(cache, a) for a in ("BTC",) + XL.COINS}
        B = P1.bases(cache, X, days, VO)
        keys = list(B)
        pos = {k: i for i, k in enumerate(keys)}
        other = np.array([pos.get(("SOL" if k[0] == "ETH" else "ETH", k[1]), -1) for k in keys])
        FT = {a: P1.feature_table(cache, X, a, VO, P1.event_cycles(cache, days)) for a in XL.COINS}
        _, BS = P1.run_stats(B, keys, FT, 0, blocks=True)
        parts = []
        for t in PW.TS:
            fr, bk, te = tuple(range(t // 2)), tuple(range(t // 2, t)), (t,)
            k = P1.fold_pick(BS, other, fr, bk)[PW.RULE]
            _, tt, _ = PW.shortlist_trades(B, keys, FT, k, fr, bk, te, 0)
            if tt is not None and len(tt):
                parts.append(pd.DataFrame(dict(d=pd.to_datetime(tt.tx.to_numpy()), R=P1.rr(tt), R2=(tt.w * (tt.gross - 2 * tt.costR)).to_numpy(),
                                               coin=tt.coin.to_numpy(), block=t)))
    finally:
        XL.COST.update(old)
    return pd.concat(parts, ignore_index=True).assign(w=1.0)


def fixed12_yen():
    """今の12個の 1R の円（0.01ロット、最近の ATR から）"""
    T = pd.read_csv(os.path.join(RES, "pf12_run_trades.csv"))
    return {a: yen_r(T[T["銘柄"] == a]["ATR"].tail(20).median(), a) for a in ("ETH", "SOL")}


def part_pf12(cache):
    yen = max(fixed12_yen().values())
    rows, months, keep = [], {}, {}
    for cn in COST:
        T = pf12_trades(cache, COST[cn])
        tr, tr2 = T[["d", "R", "w", "coin"]], T[["d", "R2", "w", "coin"]].rename(columns={"R2": "R"})
        meta = dict(id="PF12-WF", 名前="12個の作り方（約7か月ごとに12個を選び直す）", なかま="12個", 銘柄="ETH・SOL",
                    時間足="1日（翌朝に決済）", 選び方="約7か月ごとに、それまでの成績で12個を選び直す", 種類="正直",
                    メモ="今の12個を作ったのと同じ決まりを、その時点までのデータだけで使った形")
        row, m = entry(meta, cn, tr, tr2, None, yen / RISK)
        rows.append(row)
        months[(meta["id"], cn)] = m
        keep[cn] = (tr, tr2)
        print("12個の作り方", cn, f"取引{len(T)}回", flush=True)
    add_entries(rows, months)
    with open(os.path.join(tmp(cache), "pf12.pkl"), "wb") as f:
        pickle.dump(keep, f)
    return rows


# ---------------------------------------------------------------- 組み合わせ・今の12個（固定）
def part_extra(cache):
    with open(os.path.join(tmp(cache), "pf12.pkl"), "rb") as f:
        P = pickle.load(f)
    with open(os.path.join(tmp(cache), "chart.pkl"), "rb") as f:
        C = pickle.load(f)
    yen = fixed12_yen()
    T = pd.read_csv(os.path.join(RES, "pf12_run_trades.csv"))
    unit = (T["入った値段"] / T["ATR"]).to_numpy()
    base = T["R（コスト・スワップ込み）"].to_numpy()
    c0 = T["銘柄"].map(COST["想定"]).to_numpy()
    rows, months = [], {}
    for cn in COST:
        pt, pt2 = P[cn]
        ct, ct2, ccap = C[cn]
        # 前の比べ（pf12_wf_lab combo）と同じく、2つの月の揺れをそろえてから半々にする
        k = monthly(ct).reindex(MONTHS, fill_value=0.0).std(ddof=1) / monthly(pt).reindex(MONTHS, fill_value=0.0).std(ddof=1)
        tr = pd.concat([pt.assign(w=0.5 * k), ct.assign(w=ct.w * 0.5)], ignore_index=True)
        tr2 = pd.concat([pt2.assign(w=0.5 * k), ct2.assign(w=ct2.w * 0.5)], ignore_index=True)
        meta = dict(id="MIX-PF12-CH", 名前="12個の作り方＋チャートの形（半分ずつ）", なかま="組み合わせ", 銘柄="BTC・ETH・SOL",
                    時間足="いろいろ", 選び方="それぞれの決まりで選び直したものを、月の揺れをそろえて半分ずつ同時に使う", 種類="正直",
                    メモ=f"12個の作り方とチャートの形（3銘柄・上位10個）。揺れをそろえるため12個の側を{k:.1f}倍にした（倍率だけは同じ期間から出した）")
        row, m = entry(meta, cn, tr, tr2, None, max(max(yen.values()) / (0.5 * k * RISK), 2 * ccap))
        rows.append(row)
        months[(meta["id"], cn)] = m
        c = T["銘柄"].map(COST[cn]).to_numpy()
        r = base - (c - c0) * unit
        d = pd.to_datetime(T["決済の時刻（日本時間）"])
        tr = pd.DataFrame(dict(d=d, R=r, w=1.0, coin=T["銘柄"]))
        tr2 = pd.DataFrame(dict(d=d, R=r - c * unit, w=1.0, coin=T["銘柄"]))
        meta = dict(id="REF-PF12", 名前="今の12個（固定・記録は2026-12-12夜で停止）", なかま="12個", 銘柄="ETH・SOL",
                    時間足="1日（翌朝に決済）", 選び方="2021〜2026年の全部を見てから選んだ12個", 種類="参考",
                    メモ="全部の期間を見て選んだので、過去の成績は良く見えやすい。2026年12月10日から記録を取っている")
        row, m = entry(meta, cn, tr, tr2, None, max(yen.values()) / RISK)
        rows.append(row)
        months[(meta["id"], cn)] = m
    add_entries(rows, months)
    return rows


# ---------------------------------------------------------------- 並べる
def judge(r):
    if r["種類"] != "正直":
        return "参考"
    if bool(r["★"]):
        return "★"
    if r["安定度"] >= 0.5 and not (r["コスト2倍"] < 0):
        return "△"
    return "×"


def build(cache=None):
    E = pd.read_csv(os.path.join(OUT, "entries.csv"))
    M = pd.read_csv(os.path.join(OUT, "months.csv"), index_col=0)
    fv = os.path.join(RES, "vantage_cost", "summary.csv")   # vs_lab.py：費用を Vantage の仕様どおりにして計算し直した値幅ブレイクの★（第3部の S1F も）
    if os.path.exists(fv):
        # 決まり（vantage_cost.md、流す前に書いた）：★は「仕様どおり」の組で付け直す。数字は前のまま、メモに新しい数字を書く
        V = pd.read_csv(fv).set_index(["id", "コスト"])
        hard = {"すべり0.02%": "仕様どおり＋すべり0.02%", "すべり0.05%": "仕様どおり＋すべり0.05%", "土日にもスワップ": "土日にもつく場合"}
        three = "厳しめの3通り（逆指値のすべり片道0.02%・0.05%、土日にもスワップがつく場合）"

        def mk(v):
            keep = [k for k, g in hard.items() if v[f"判定｜{g}"] == "★"]
            if len(keep) == len(hard):
                return f"{three}でも★のまま"
            return f"{three}では、どれも★の条件に届かない" if not keep else f"{three}のうち、★が残るのは{'・'.join(keep)}だけ"

        def why(v):
            g = "仕様どおり"
            if f"2021-2023｜{g}" not in v.index:
                return ""
            out = [t for t, bad in ((f"2019年からが{v[f'安定度｜{g}']:.3f}で1.0に届かない", v[f"安定度｜{g}"] < 1.0),
                                    ("ニセの95点を超えない", v[f"安定度｜{g}"] <= v[f"ニセの95点｜{g}"]),
                                    (f"2021〜2023年が{v[f'2021-2023｜{g}']:.2f}で0.5に届かない", v[f"2021-2023｜{g}"] < 0.5),
                                    (f"2024〜2026年が{v[f'2024-2026｜{g}']:.2f}で0.5に届かない", v[f"2024-2026｜{g}"] < 0.5),
                                    ("コスト2倍が0.5に届かない", v[f"コスト2倍｜{g}"] < 0.5)) if bad]
            return "・".join(out)

        for n_, (i, c) in enumerate(zip(E["id"], E["コスト"])):
            if (i, c) not in V.index:
                continue
            v, old = V.loc[(i, c)], bool(E.at[n_, "★"])
            new = v["判定｜仕様どおり"] == "★"
            if not (new or old):
                continue
            head = "★のまま" if new and old else (f"★の条件に届かず{f'（{why(v)}）' if why(v) else ''}、★を外した" if old else "★になった")
            E.at[n_, "★"] = new
            mx = v["入れ替えで星の割合｜仕様どおり"]   # チャートの形（CH）は入れ替えを流していないので空
            part = " 第3部" if i.startswith("S1F") else " 第4部" if i.startswith(("EB-", "RB-3C", "CH-")) else ""
            E.at[n_, "メモ"] = (f"{E.at[n_, 'メモ']}。費用を Vantage の仕様どおり（買いのスワップ BTC 年25%・ETH 年35%"
                               f"{'・SOL 年11.67%' if '3C' in i else ''}、360日割り・金曜3日分・土日0）にすると、"
                               f"2019年から{v['安定度｜仕様どおり']:.2f}・コスト2倍{v['コスト2倍｜仕様どおり']:.2f}で{head}"
                               f"{f'（入れ替え{mx:.1f}%）' if pd.notna(mx) else ''}。{mk(v)}"
                               f"（vantage_cost.md{part}）")
    fl, fc = os.path.join(RES, "vantage_cost", "ls.csv"), os.path.join(RES, "vantage_cost", "combo.csv")
    if os.path.exists(fl) and os.path.exists(fc):
        # 第2部（vantage_cost.md）：ロング比率の逆張り（LS・LSH）と組み合わせ（MIX）は★がつかない形なので、順位も数字も前のまま、メモに書く
        Cv = pd.read_csv(fc)
        Cv = Cv[(Cv["ロング比率の選び方"] == "今の決まり") & Cv["id"].fillna("").str.startswith("MIX")]
        V2 = {k_: g.set_index("費用の組") for D_ in (pd.read_csv(fl), Cv) for k_, g in D_.groupby(["id", "コスト"])}
        names = {"すべり0.02%": "仕様どおり＋すべり0.02%", "すべり0.05%": "仕様どおり＋すべり0.05%", "土日にもスワップ": "土日にもつく場合"}
        for n_, (i, c) in enumerate(zip(E["id"], E["コスト"])):
            if (i, c) not in V2:
                continue
            g = V2[(i, c)]
            o, w = g.loc["今の費用"], g.loc["仕様どおり"]
            d = w["安定度_2023年6月から"] - o["安定度_2023年6月から"]
            src = "組み合わせ" if i.startswith("MIX") else "ロング比率"
            txt = (f"費用を Vantage の仕様どおり（銘柄別の買いのスワップ・金曜3日分・土日0）にすると、2023年6月からの安定度は{abs(d):.2f}"
                   f"{'下がる' if d < 0 else '上がる'}（{src}の検証の数字で{o['安定度_2023年6月から']:.2f}→{w['安定度_2023年6月から']:.2f}、"
                   f"コスト2倍{o['コスト2倍']:.2f}→{w['コスト2倍']:.2f}）")
            if i.startswith("MIX"):
                ok = str(w["判定"]).startswith("★")
                keep = [k_ for k_, v_ in names.items() if str(g.loc[v_, "判定"]).startswith("★")]
                txt += (f"。2023年から{w['安定度_2023年から']:.2f}で{'★相当（参考）のまま' if ok else '★相当の線に届かない'}。"
                        + ("厳しめの3通り（逆指値のすべり片道0.02%・0.05%、土日にもスワップがつく場合）でも★相当のまま" if len(keep) == 3 else
                           "厳しめの3通りでは、どれも★相当の線に届かない" if not keep else
                           f"厳しめの3通り（逆指値のすべり片道0.02%・0.05%、土日にもスワップがつく場合）のうち、★相当が残るのは{'・'.join(keep)}だけ"))
            else:
                txt += f"。土日にもスワップがつく場合は{g.loc['土日にもつく場合', '安定度_2023年6月から']:.2f}"
            E.at[n_, "メモ"] = f"{E.at[n_, 'メモ']}。{txt}（vantage_cost.md 第2部）"
    fg, fm = os.path.join(RES, "cb_combo", "groups.csv"), os.path.join(RES, "cb_combo", "mix.csv")
    if os.path.exists(fg) and os.path.exists(fm):
        # 組み合わせのコインベース確かめ（cb_combo.md、流す前に書いた決まり）：★がつかない形なので、順位と数字は前のまま、
        # メモに本番（仕様どおり）の3つの組の2023年からの安定度と、入れ替え200回で★相当の条件を満たした割合を書く
        Gc, Mc = pd.read_csv(fg), pd.read_csv(fm)
        Gc, Mc = Gc[Gc.費用の組 == "仕様どおり"], Mc[Mc.費用の組 == "仕様どおり"]
        fid = {"MIX-ETH-RB2LSH": "RB2＋LSH", "MIX-ETH-RB1LSH": "RB1＋LSH", "LSH-ETH-1": "LSHだけ"}

        def mark(r):
            if str(r["判定"]).startswith("★"):
                return "★相当"
            bad = [t for t, x in (("ニセの95点以下", r["安定度_2023年から"] <= r["ニセの95点"]),
                                  (f"2023〜24年が{r['2023-2024']:.2f}", r["2023-2024"] < 0.5),
                                  (f"2025〜26年が{r['2025-2026']:.2f}", r["2025-2026"] < 0.5),
                                  (f"コスト2倍が{r['コスト2倍']:.2f}", r["コスト2倍"] < 0.5)) if x]
            return f"×、{'・'.join(bad)}" if bad else "×"

        for n_, (i, c) in enumerate(zip(E["id"], E["コスト"])):
            if i not in fid:
                continue
            g = Gc[(Gc.コスト == c) & (Gc.形 == fid[i])].set_index("組")
            m = Mc[(Mc.コスト == c) & (Mc.形 == fid[i])].iloc[0]
            a, b, cc = (g.loc[k] for k in ("A：Binance", "B：コインベース", "C：Binanceで選びコインベースで取引"))
            txt = (f"コインベースの値段で確かめると（仕様どおりの費用、2023年1月から）、Binance で{a['安定度_2023年から']:.2f}（{mark(a)}）、"
                   f"コインベースで選び直すと{b['安定度_2023年から']:.2f}（{mark(b)}）、Binance で選んでコインベースの値段で取引すると"
                   f"{cc['安定度_2023年から']:.2f}（{mark(cc)}）。学ぶ値段を取引所で入れ替えた200回で★相当の条件を満たしたのは"
                   f"{m['入れ替えで星相当の割合']:.1f}%")
            E.at[n_, "メモ"] = f"{E.at[n_, 'メモ']}。{txt}（cb_combo.md）"
    fp, ft = os.path.join(RES, "ls_other", "pool.csv"), os.path.join(RES, "ls_other", "transfer.csv")
    if os.path.exists(fp) and os.path.exists(ft):
        # ロング比率の逆張り（LSH）を、見つける時に見ていない10銘柄で確かめた結果（ls_other.md、流す前に書いた決まり）：
        # 順位・数字・判定は変えず、LSH を使う3つの行のメモに1文で書く
        Po = pd.read_csv(fp)
        po = Po[(Po["コスト"] == "往復0.10%") & (Po["選ぶ数"] == 1)].iloc[0]
        To = pd.read_csv(ft)
        to = To[To["使い方"] == "確かめ"]["安定度_2023年から"]
        txt = (f"見つける時に見ていない{int(po['銘柄の数'])}銘柄（XRP・BNB・DOGE など）で同じ選び方を確かめると（往復0.10%・上位1個）、"
               f"2023年1月からの安定度の中央値は{po['中央値_2023年から']:.2f}でプラスは{int(po['プラスの銘柄'])}銘柄、"
               f"平均（{po['平均の安定度_2023年から']:.2f}）はニセの95%点（{po['平均のニセの95点']:.2f}）より上で、答えは「{po['答え']}」"
               f"（ETH で選ばれた設定をそのまま当てると中央値{to.median():.2f}・{int((to > 0).sum())}銘柄がプラス）")
        for n_, i in enumerate(E["id"]):
            if i in ("MIX-ETH-RB2LSH", "MIX-ETH-RB1LSH", "LSH-ETH-1"):
                E.at[n_, "メモ"] = f"{E.at[n_, 'メモ']}。{txt}（ls_other.md）"
    E["見込み"], E["見込み_年"], E["見込み_落ち込み"], E["注意"], E["良い印"] = np.nan, np.nan, np.nan, None, None
    fs = os.path.join(RES, "start_time_stars", "forms.csv")
    if os.path.exists(fs):
        # 始まりの時刻と選び直しの月を全部の組で変えた検証（start_time.md・start_time_stars.md、流す前に書いた決まり）：これからの見込みには全部の組の真ん中を使う。
        # ★になった組が50%以上の形（◎）には良い印、25%未満の形（時刻と月の運に頼っていた）と RB2-BE-1（オススメの形）には注意書き。順位・数字・判定は変えない
        Fs = pd.read_csv(fs)
        Fs = Fs[Fs.今の判定 == "★"].set_index("形")
        for n_, (i, c) in enumerate(zip(E["id"], E["コスト"])):
            if i not in Fs.index:
                continue
            a = Fs.loc[i]
            n, k, seen, kind = int(a["組の数"]), int(a["今の順位"]), c == "見た値", a["分け方"]
            if seen:
                E.at[n_, "見込み"], E.at[n_, "見込み_年"], E.at[n_, "見込み_落ち込み"] = a["真ん中"], a["真ん中_年"], a["真ん中_落ち込み"]
            if kind.startswith("◎"):
                E.at[n_, "良い印"] = "◎ 始まりの時刻を変えても★"
            elif kind.startswith("時刻と月の運"):
                E.at[n_, "注意"] = "注意：始まりの時刻の運に頼っていた形"
            elif i == "RB2-BE-1":
                E.at[n_, "注意"] = f"注意：2019年からの見込みは{a['真ん中']:.2f}{'' if seen else '（見た値の費用で数えた値）'}"
            E.at[n_, "メモ"] = (f"{E.at[n_, 'メモ']}。始まりの時刻と選び直しの月を変えた{n}通りで数え直すと（見た値の費用、2019年から）、安定度の真ん中は{a['真ん中']:.2f}・"
                               f"1年の増え方の真ん中は{a['真ん中_年']:+.1f}%で、★になった組は{a['星の割合']:.0f}%。今の組み合わせは{n}通りの{k}位{'で、運のよい側にいる' if k <= n // 10 else ''}。"
                               f"★は、時刻を変えると{int(a['時刻だけ_数'])}{'組' if a['一日の回'] == 2 else 'の時刻'}のうち{int(a['時刻だけ_星'])}、月を変えると12か月のうち{int(a['月だけ_星'])}。"
                               f"これからの見込みは真ん中の値で見る（{'start_time.md・' if i in ('RB2-BE-1', 'RB-BE-1') else ''}start_time_stars.md）")
    E["判定"] = E.apply(judge, axis=1)
    fr = os.path.join(OUT, "robust.csv")   # cb_lab.py rankmix：学ぶ値段を取引所で入れ替えた200回で★の条件を満たした割合
    if os.path.exists(fr):
        rb = pd.read_csv(fr).set_index(["id", "コスト"])["入れ替えで星の割合"].round(1)   # 0.565*100 などの端数をそろえ、表とページの四捨五入を同じにする
        E["入れ替え"] = [rb.get((i, c), np.nan) for i, c in zip(E["id"], E["コスト"])]
    else:
        E["入れ替え"] = np.nan
    out = []
    for cn in COST:
        e = E[E["コスト"] == cn].sort_values("安定度", ascending=False).copy()
        hon = e["種類"] == "正直"
        e["順位"] = ""
        e.loc[hon, "順位"] = [str(i + 1) for i in range(int(hon.sum()))]
        out.append(e)
    R = pd.concat(out, ignore_index=True)
    R.to_csv(os.path.join(OUT, "ranking.csv"), index=False)
    hist = pd.read_csv(os.path.join(OUT, "history.csv"))
    first = E["追加日"].min()
    data = dict(updated=str(hist["日付"].iloc[-1]), window=f"{W0.year}年{W0.month}月〜{W1.year}年{W1.month}月",
                costs=COSTTXT, history=hist.to_dict("records"))
    dash_files(R, M, E, hist)
    write_md(R, data)
    pd.set_option("display.width", 250)
    for cn in COST:
        x = R[R["コスト"] == cn]
        print(cn)
        print(x[["順位", "判定", "id", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率", "最大の落ち込み", "年", "コスト2倍", "2019年から", "必要な資金"]]
              .round(2).to_string(index=False))


def short(name, coins):
    """ページの表に出す短い名前と、2行目に出す中身（銘柄・選ぶ数など）。もとの名前は「名前」にそのまま残す"""
    coins = coins.replace("・", " と ") if coins.count("・") == 1 else coins
    if "を2対1で" in name or "を1対1で" in name:
        return ("値幅ブレイク・1日2回 ＋ ロング比率の逆張り" if "1日2回" in name else "値幅ブレイク・9時 ＋ ロング比率の逆張り",
                f"{coins}、{'2対1' if 'を2対1で' in name else '1対1'}で同時に回す")
    head, _, tail = name.partition("（")
    tail = tail.rstrip("）")
    head = head.replace("全体の口座のロング比率の逆張り", "ロング比率の逆張り").replace("・合図が続く間は持つ", "・持つ")
    m = re.search(r"上位\d+個(ずつ)?", tail)
    return head, f"{coins}、{m.group(0) if m else tail}"


def dash_files(R, M, E, hist):
    """ランキングのページ（Data 型）に添えるファイル：rank/dash_ranking.json・dash_months.json・dash_history.json"""
    r2 = lambda v, n=2: None if pd.isna(v) else round(float(v), n)
    first, last = E["追加日"].min(), E["追加日"].max()
    rows = []
    for _, r in R.iterrows():
        rows.append({"key": f"{r['id']}|{r['コスト']}", "id": r["id"], "コスト": r["コスト"], "順位": r["順位"] or "参考", "判定": r["判定"],
                     "名前": r["名前"], "短い名前": short(r["名前"], r["銘柄"])[0], "うちわけ": short(r["名前"], r["銘柄"])[1], "なかま": r["なかま"], "銘柄": r["銘柄"], "時間足": r["時間足"], "選び方": r["選び方"],
                     "安定度": r2(r["安定度"]), "前半": r2(r["前半"]), "後半": r2(r["後半"]), "PF": r2(r["PF"]),
                     "年の取引回数": r2(r["年の取引回数"], 0), "勝率": r2(r["勝率"], 0), "最大の落ち込み": r2(r["最大の落ち込み"], 1),
                     "年": r2(r["年"], 1), "プラスの月": r2(r["プラスの月"], 0), "コスト2倍": r2(r["コスト2倍"]), "2019年から": r2(r["2019年から"]),
                     "資金の目安": r2(r["必要な資金"] / 10000, 1 if r["必要な資金"] < 1e6 else 0), "★の確かめ": None if pd.isna(r["★の確かめ"]) else r["★の確かめ"],
                     "入れ替え": r2(r["入れ替え"], 1), "見込み": r2(r["見込み"]), "見込み_年": r2(r["見込み_年"], 1), "見込み_落ち込み": r2(r["見込み_落ち込み"], 1), "注意": r["注意"] if isinstance(r["注意"], str) else None,
                     "良い印": r["良い印"] if isinstance(r["良い印"], str) else None,
                     "メモ": r["メモ"], "追加日": r["追加日"], "新しい": bool(last > first and r["追加日"] == last),
                     "コストの中身": COSTTXT[r["コスト"]]})
    code = open(os.path.abspath(__file__), encoding="utf-8").read()
    meta = [{"label": "rank_lab.py", "value": code, "type": "code", "lang": "python"},
            {"label": "Input", "value": "値幅ブレイク：vb_lab.py（日足）、チャートの形：wf_lab.py・chart_lab.py（約6万通りの月の表）、"
                                        "12個：pf12_wf_lab.py・pf12_run_trades.csv"},
            {"label": "比べる期間", "value": f"{W0.year}年{W0.month}月〜{W1.year}年{W1.month}月（42か月）"}]
    mrows = []
    for c in M.columns:
        cum = 0.0
        for mo, v in M[c].items():
            cum += float(v)
            mrows.append({"key": c, "月": mo, "損益": round(float(v), 3), "累計": round(cum, 3)})
    for nm, obj in (("dash_ranking.json", {"rows": rows, "meta": meta}), ("dash_months.json", {"rows": mrows}),
                    ("dash_history.json", {"rows": hist.to_dict("records")})):
        with open(os.path.join(OUT, nm), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)


def man(v):
    return "—" if pd.isna(v) else f"{v / 10000:,.0f}万円" if v >= 10000 else f"{v:,.0f}円"


def write_md(R, data):
    L = [f"# 手法ランキング（{data['updated']} 更新）", "",
         f"みんな同じ決まりで比べています。比べる期間は {data['window']}（42か月）。どの手法も、その時点より前のデータだけで設定を選んでいます。",
         "後から全部の期間を見て選んだもの（今の12個など）は「参考」として並べ、順位はつけていません。", "",
         "順位は安定度（月ごとの損益の平均÷ばらつき×√12）の高い順です。損益は1R＝資金の0.5%（単利）で計算しています。", "",
         "- ★ 優秀：前から決めている4つの確かめ（2019〜2026年の安定度1.0以上、でたらめな入りより上、前後の期間どちらも0.5以上、コスト2倍でも0.5以上）を全部通った",
         "- △ まずまず：比べる期間の安定度0.5以上で、コスト2倍でもマイナスにならない",
         "- × 弱い：それ以外",
         "- ★のあとの「入れ替え○%」：学ぶ時の値段を取引所（Binance とコインベース）で月ごとにでたらめに入れ替えて200回選び直した時に、"
         "★の確かめ（でたらめな入りとの比べを除く3つ）を通った割合。低いほど、選ぶ時の運に助けられた★（`coinbase_check.md`）",
         "- 「見込み」：始まりの時刻と選び直しの月を全部の組で変えて数え直した、2019年からの安定度の真ん中（★の24個、見た値のコストの表）。これからはこちらで見る（`start_time_stars.md`）",
         "- 「◎ 始まりの時刻を変えても★」：全部の組の半分以上で★になった形。「注意：始まりの時刻の運に頼っていた形」：★になった組が4分の1に届かなかった形", ""]
    for cn in COST:
        L += [f"## コスト：{cn}（{data['costs'][cn]}）", "",
              "| 順位 | 判定 | 手法 | 銘柄 | 安定度 | PF | 年の取引回数 | 勝率 | 最大の落ち込み | 1年の増え方 | コスト2倍 | 2019年から | 始める資金の目安 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        x = R[R["コスト"] == cn]
        for _, r in x.iterrows():
            f2 = lambda v, s="": "—" if pd.isna(v) else f"{v:.2f}{s}"
            jd = r["判定"] + (f"（入れ替え{int(np.floor(r['入れ替え'] + 0.5))}%）" if r["判定"] == "★" and pd.notna(r["入れ替え"]) else "")
            nt = "".join(f"（{r[q]}）" for q in ("良い印", "注意") if isinstance(r[q], str))
            see = f"（見込み{r['見込み']:.2f}）" if pd.notna(r["見込み"]) else ""
            L.append(f"| {r['順位'] or '参考'} | {jd} | {r['名前']}{nt} | {r['銘柄']} | {f2(r['安定度'])} | {f2(r['PF'])} | {r['年の取引回数']:.0f}回 | "
                     f"{r['勝率']:.0f}% | {r['最大の落ち込み']:.1f}% | {r['年']:+.1f}% | {f2(r['コスト2倍'])} | {f2(r['2019年から'])}{see} | {man(r['必要な資金'])} |")
        L.append("")
    L += ["## 列の見方", "",
          "- 安定度：月ごとの成績のぶれの少なさ。1.0以上ならかなり良い。期間が3年半なので、0.2〜0.3くらいの差は入れ替わることがあります",
          "- PF：勝った分の合計÷負けた分の合計。1より大きければプラス",
          "- 年の取引回数：1年に出す注文の数（設定や銘柄ごとに数えた合計）",
          "- 最大の落ち込み：いちばん高い所から、どれだけ下がったか（資金に対する％）",
          "- 1年の増え方：1年あたりの損益（資金に対する％、単利）",
          "- 始める資金の目安：いちばん小さい注文（0.01ロット）で、1R＝資金の0.5%（設定が10個なら1個あたり0.05%）にするのに要る資金。最近の値動きの大きさとドル円" f"{USDJPY:.0f}円で計算",
          "", "## 更新の記録", ""]
    for h in data["history"]:
        L.append(f"- {h['日付']}：{h['できごと']}")
    L += ["", "## 作り直し方", "", "```", "S=（スクラッチパッド）",
          "python3 -I -W ignore project/tools/rank_lab.py $S/cache collect rb pf12 chart extra",
          "python3 -I -W ignore project/tools/rank_lab.py $S/cache build", "```", "",
          "新しい手法は、取引の一覧（決済日・R・重み）から rank_lab.entry() で数字を出し、rank_lab.add_entries() で足してから build します。"]
    with open(os.path.join(RES, "ranking.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cache, mode = sys.argv[1], sys.argv[2]
    if mode == "collect":
        for p in sys.argv[3:]:
            dict(rb=part_rb, chart=part_chart, pf12=part_pf12, extra=part_extra)[p](cache)
    elif mode == "build":
        build(cache)
