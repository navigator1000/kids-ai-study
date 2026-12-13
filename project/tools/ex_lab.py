#!/usr/bin/env python3
"""値幅ブレイクの決済を早める形（12時間後・朝5時）を、毎年選び直す正直な形で確かめる（2026-12-13）。

ねらい：持ち続ける決済（hb_lab.py）では悪くなり、値幅ブレイクのもうけはブレイクした日のうちに出るとわかった。その逆に、持つ時間を
短くすると、買いのスワップ（年30%の1晩分、1回あたり約0.08%）を払わずに済む。ETH の見た値のスプレッド（往復0.171%）の約半分にあたる。
取り逃がす値動きと、スワップの節約のどちらが大きいかを確かめる。

決まり（流す前に決めたもの）
  決済の時刻：そのまま（次の回の始まり＝24時間後、今まで）・12時間・朝5時 の3つ。
    9時の回：12時間＝21時に決済（スワップなし）、朝5時＝20時間（スワップなし）。
    21時の回：12時間＝翌朝9時に決済（スワップの時刻をまたぐので払う）、朝5時＝8時間（スワップなし）。
    スワップは日本時間の朝6〜7時ごろ（Vantage のサーバーの0時）につくとした。今までの計算は、買いはどの取引も1晩分払う形。
  決済の時刻より後に逆指値に届いた日は、注文を取り消した（入らない）とする。値段は15分足（決済の時刻に始まる15分足の始値）。
  15分足がそろわない日（90本未満）は、もとのまま（24時間）にする。
  組：前の形（そのまま）・12時間に決めた形・朝5時に決めた形・選べる形（3つのどれでも選べる）。
  形：9時の回だけ（1回）と、9時と21時の2回（半分ずつ、two_lab.py と同じ）。設定は値幅ブレイク288通り（RB）と S1の工夫（S1W）。
  銘柄：ETH だけ・BTC と ETH。上位 K 個（K＝1・3・5・10）を毎年1月に選び直す。ニセ200回（入る日をずらし、始値で入って同じ時刻に決済）。
  ★：ランキングと同じ（2019年から1.0以上・ニセの95%点より上・2021〜23年と2024〜26年が0.5以上・コスト2倍で0.5以上）。

使い方：python3 -I -W ignore project/tools/ex_lab.py <キャッシュ> check|run|rank_add [id,...]|record [形|組|家族|銘柄|K,...]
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
import two_lab as TL  # noqa: E402  （読み込むと L.base を P._base にするので、下で差し替える）

OUT = os.path.join(HERE, "..", "research", "early_exit")
EXITS = ("そのまま", "12時間", "5時")
TSLOT = {0: {"12時間": 48, "5時": 80, "確かめ": 96}, 12: {"12時間": 48, "5時": 32, "確かめ": 96}}   # 回の始まりから何本目（15分）の始値で決済
SWAPX = {0: {"12時間": False, "5時": False, "確かめ": True}, 12: {"12時間": True, "5時": False, "確かめ": True}}
GROUPS = {"前の形": ("そのまま",), "12時間に決めた形": ("12時間",), "5時に決めた形": ("5時",), "選べる形": EXITS}
FORMS = {"1回": (0,), "2回": (0, 12)}
SID = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}
TAG = {"12時間に決めた形": "D12", "5時に決めた形": "D5", "選べる形": "DX"}
_orig = P._base
_M15 = {}


def mats(cache, a, h):
    """15分足を、UTC の h 時に始まる1日ごとの 96本に並べる（日付は回の始まりの日）。"""
    if (a, h) not in _M15:
        d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        d = d[~d.index.duplicated()].sort_index()
        d.index = d.index - pd.Timedelta(hours=h)
        day = d.index.floor("D")
        _M15[(a, h)] = (day, np.asarray((d.index - day) / pd.Timedelta(minutes=15)).astype(int), d)
    return _M15[(a, h)]


def add_intra(cache, F, h):
    for a, f in F.items():
        day, slot, d = mats(cache, a, h)
        pos = pd.Index(f["idx"]).get_indexer(day)
        ok = pos >= 0
        n = len(f["idx"])
        M = {}
        for col in ("high", "low", "open", "close"):
            M[col] = np.full((n, 96), np.nan)
            M[col][pos[ok], slot[ok]] = d[col].to_numpy()[ok]
        f["full"] = np.isfinite(M["high"]).sum(axis=1) >= 90
        f["cH"], f["cL"] = np.fmax.accumulate(M["high"], axis=1), np.fmin.accumulate(M["low"], axis=1)
        f["xT"] = {ex: (np.where(np.isfinite(M["open"][:, T]), M["open"][:, T], M["close"][:, T - 1]) if T < 96 else M["close"][:, 95])
                   for ex, T in TSLOT[h].items()}
        f["h_"], f["slot"] = h, {}


def load_ex(cache, coins, h, _load=TL.load):
    F = _load(cache, coins, h)
    add_intra(cache, F, h)
    return F


TL.load = load_ex


def entry_slot(f, k, s):
    """逆指値（始値±k×前の日の値幅）に初めて届いた15分足の番号（届かなければ −1）。"""
    if (k, s) not in f["slot"]:
        trig = f["o"] + s * k * f["rng"]
        with np.errstate(invalid="ignore"):
            reach = (f["cH"] >= trig[:, None]) if s > 0 else (f["cL"] <= trig[:, None])
        f["slot"][(k, s)] = np.where(reach.any(axis=1), reach.argmax(axis=1), -1)
    return f["slot"][(k, s)]


def base_ex(F, a, st, cost, DR, shift=0):
    """s1_lab.base に、決済の時刻（st[6]）を足したもの。"""
    R, hit = _orig(F, a, st[:6], cost, DR, shift)
    if len(st) <= 6 or st[6] == "そのまま":
        return R, hit
    f, ex = F[a], st[6]
    T, sw = TSLOT[f["h_"]][ex], SWAPX[f["h_"]][ex]
    k, s = st[0], st[2]
    xT = f["xT"][ex]
    use = f["full"] & np.isfinite(xT)
    e = f["o"] if shift else f["o"] + s * k * f["rng"]
    with np.errstate(invalid="ignore", divide="ignore"):
        Rx = (s * (xT - e) - cost[a] * e - (VB.SWAP / 36500 * e if (s > 0 and sw) else 0.0)) / f["atr"]
    if shift:   # ニセ：ずらした日に始値で入り、同じ時刻に決済
        return np.where(hit & use, np.nan_to_num(Rx), R), hit
    sl = entry_slot(f, k, s)
    late = hit & use & ((sl < 0) | (sl >= T))
    take = hit & use & ~late
    return np.where(take, np.nan_to_num(Rx), np.where(late, 0.0, R)), hit & ~late


L.base = base_ex


def name(st):
    return L.key(st[:6]) + "|決済" + st[6]


def check(cache):
    """(1) 15分足の終わりで決済した形が今までの計算（日足の終値で決済）と一致するか。(2) 例の取引。(3) 決済の時刻ごとの1回あたりの成績。"""
    os.makedirs(OUT, exist_ok=True)
    ST = P.family("RB", 1)
    cost = RK.COST["見た値"]
    rows = []
    for h in (0, 12):
        F = TL.load(cache, ("BTC", "ETH"), h)
        DR = L.dirs(F)
        for a in ("BTC", "ETH"):
            f = F[a]
            y = f["idx"].year.to_numpy()
            sel = (y >= 2018) & (y <= 2026)
            rel = np.abs(f["xT"]["確かめ"] / f["c"] - 1)
            print(f"回{TL.JST[h]} {a}：2018年からの日{int(sel.sum())}・15分足がそろわない日{int((sel & ~f['full']).sum())}・"
                  f"15分足の最後の終値と日足の終値の差の最大{np.nanmax(rel[sel & f['full']]):.2e}", flush=True)
            dmax, nmis, nhit = 0.0, 0, 0
            for st in ST:
                R0, h0 = _orig(F, a, st, cost, DR)
                R1, h1 = base_ex(F, a, st + ("確かめ",), cost, DR)
                m = sel & f["full"]
                nhit += int((h0 & m).sum())
                nmis += int(((h0 != h1) & m).sum())
                dmax = max(dmax, float(np.abs(R0 - R1)[m & (h0 == h1)].max()))
                for z in (1, 2):
                    sh = L.shift_of(F, a, st, z)
                    Rz0, _ = _orig(F, a, st, cost, DR, sh)
                    Rz1, _ = base_ex(F, a, st + ("確かめ",), cost, DR, sh)
                    dmax = max(dmax, float(np.abs(Rz0 - Rz1)[m].max()))
                for ex in ("12時間", "5時"):
                    R2, h2 = base_ex(F, a, st + (ex,), cost, DR)
                    for per, ps in (("2019〜2022", (y >= 2019) & (y <= 2022)), ("2023〜2026", y >= 2023)):
                        mm = h0 & ps
                        rows.append(dict(回=TL.JST[h], 銘柄=a, 向き="買い" if st[2] > 0 else "売り", 決済=ex, 期間=per,
                                         今までの回数=int(mm.sum()), 今までのR=float(R0[mm].sum()), 早めの回数=int((h2 & ps).sum()),
                                         早めのR=float(R2[h2 & ps].sum()), 取り消した回数=int((mm & ~h2).sum()),
                                         取り消した分のR=float(R0[mm & ~h2].sum())))
            print(f"  288通りで、入った日{nhit}のうち日足と15分足で入る・入らないが違う日{nmis}、"
                  f"同じ日の R の差の最大{dmax:.2e}（ニセ2通りも含む）", flush=True)
            if a == "ETH" and h == 0:
                st = (0.5, 0, 1, "なし", "自分", "なし")
                R5, h5 = base_ex(F, a, st + ("5時",), cost, DR)
                i = int(np.where(h5 & (y == 2024))[0][0])
                sl = entry_slot(f, 0.5, 1)[i]
                e = f["o"][i] + 0.5 * f["rng"][i]
                print(f"  例：ETH・k0.5・買い {f['idx'][i].date()}：始値{f['o'][i]:.2f}・前の日の値幅{f['rng'][i]:.2f}・逆指値{e:.2f}・"
                      f"届いた本{sl}（日本時間{(9 + sl // 4) % 24}時{15 * (sl % 4):02d}分）・朝5時の値段{f['xT']['5時'][i]:.2f}・"
                      f"終値{f['c'][i]:.2f}・ATR{f['atr'][i]:.2f}・R（朝5時）{R5[i]:.4f}＝手計算"
                      f"{(f['xT']['5時'][i] - e - cost[a] * e) / f['atr'][i]:.4f}", flush=True)
    D = pd.DataFrame(rows).groupby(["回", "銘柄", "向き", "決済", "期間"], sort=False).sum()
    D["今までの1回あたり"] = D["今までのR"] / D["今までの回数"]
    D["早めの1回あたり"] = D["早めのR"] / D["早めの回数"]
    D.to_csv(os.path.join(OUT, "check.csv"))
    pd.set_option("display.width", 250)
    print(D.round(3).to_string())


def walk_g(S, gi, K):
    x, pk = WL.walk(S.R[gi], K)
    x2 = np.full(len(x), np.nan)
    for b, top in pk.items():
        e = min(b + 12, WL.M1)
        x2[b - 24:e - 24] = S.R2[gi[top], b:e].mean(axis=0) if len(top) else 0.0
    return x, x2, {b: gi[top] for b, top in pk.items()}


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    rows, picks, months, store, ref = [], [], {}, {}, []
    yen = None
    for cn, cost in TL.COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for fam in ("RB", "S1W"):
            for sn, coins in TL.SETS.items():
                t0 = time.time()
                ST = P.family(fam, len(coins))
                SA = [st + (ex,) for ex in EXITS for st in ST]
                n = len(ST)
                GI = {g: np.concatenate([np.arange(EXITS.index(ex) * n, (EXITS.index(ex) + 1) * n) for ex in exs]) for g, exs in GROUPS.items()}
                S = {h: TL.Session(cache, coins, h, SA, cost, null=True) for h in (0, 12)}
                if yen is None:
                    yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in S[0].F}
                if fam == "RB" and sn == "ETHだけ":
                    for h in S:
                        for i, st in enumerate(ST):
                            ref.append(dict(コスト=cn, 回=TL.JST[h], k=st[0], 平均=st[1], 向き="買い" if st[2] > 0 else "売り", 荒さ=st[3],
                                            **{f"{ex}_2019年から": WL._st(S[h].R[j * n + i][24:WL.M1]) for j, ex in enumerate(EXITS)},
                                            **{f"{ex}_2021-2023": WL._st(S[h].R[j * n + i][48:84]) for j, ex in enumerate(EXITS)}))
                for form, hs in FORMS.items():
                    for g, gi in GI.items():
                        rng = np.random.default_rng(zlib.crc32(f"ex{form}{g}{cn}{fam}{sn}".encode()))
                        for K in TL.KS4:
                            W = {h: walk_g(S[h], gi, K) for h in hs}
                            x = sum(W[h][0] for h in hs) / len(hs)
                            x2 = sum(W[h][1] for h in hs) / len(hs)
                            nl = []
                            for _ in range(L.NNULL):
                                xs = []
                                for h in hs:
                                    zc = rng.integers(0, 4, len(gi))
                                    xs.append(WL.walk(S[h].NZ[zc, gi], K)[0])
                                nl.append(WL._st(sum(xs) / len(hs)))
                            nl = np.array(nl)
                            r = WL._row(x)
                            allp = [SA[t][6] for h in hs for top in W[h][2].values() for t in top]
                            row = dict(形=form, 組=g, コスト=cn, 家族=fam, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]),
                                       コスト2倍=WL._st(x2), ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                       ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                       **{f"{ex}を選んだ割合": 100 * float(np.mean([p == ex for p in allp])) if allp else np.nan for ex in EXITS},
                                       **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                       始める資金=len(hs) * max(yen[a] for a in coins) * K / RK.RISK)
                            row["判定"] = "★" if (r["安定度"] >= 1.0 and r["安定度"] > row["ニセの95点"] and r["2021-2023"] >= 0.5
                                                 and r["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5) else "×"
                            rows.append(row)
                            kk = (form, g, cn, fam, sn, K)
                            months[kk] = x
                            if g != "前の形":
                                tr = sum((S[h].trades(W[h][2], 1 / len(hs), cost) for h in hs), [])
                                tr2 = sum((S[h].trades(W[h][2], 1 / len(hs), c2) for h in hs), [])
                                store[kk] = (pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True), row)
                            for h in hs:
                                for b, top in W[h][2].items():
                                    for j, t in enumerate(top):
                                        picks.append(dict(形=form, 組=g, コスト=cn, 家族=fam, 銘柄=sn, 選ぶ数=K, 回=TL.JST[h], 年=2017 + b // 12,
                                                          順位=j + 1, 設定=name(SA[t])))
                print(cn, fam, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.DataFrame({"|".join(map(str, k)): v for k, v in months.items()},
                 index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "ex_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 400)
    P2 = D.pivot_table(index=["形", "コスト", "家族", "銘柄", "選ぶ数"], columns="組", values="安定度", sort=False)[list(GROUPS)]
    P3 = D.pivot_table(index=["形", "コスト", "家族", "銘柄", "選ぶ数"], columns="組", values="安定度_2023年6月から", sort=False)[list(GROUPS)]
    print(P2.round(2).join(P3.round(2), rsuffix="（2023年6月から）").to_string())
    print(D[D.判定 == "★"].groupby(["形", "コスト", "組"]).size().to_string())


def meta(form, g, fam, sn, K):
    when = {"12時間に決めた形": "12時間後に決済（9時の回は21時、21時の回は翌朝9時）", "5時に決めた形": "朝5時に決済（スワップがつく前）",
            "選べる形": "決済の時刻（次の回・12時間後・朝5時）も選ぶ"}[g]
    sess = "1日2回（9時と21時）" if form == "2回" else "9時"
    return dict(id=f"{fam}{'2' if form == '2回' else ''}{TAG[g]}-{SID[sn][0]}-{K}",
                名前=f"{TL.NAMES[fam]}・{sess}・{when}（上位{K}個{'ずつ' if form == '2回' else ''}を毎年選び直す）",
                なかま="値幅ブレイク", 銘柄=SID[sn][1], 時間足=f"日足（{'9時と21時' if form == '2回' else '9時'}）",
                選び方="毎年1月に、前の月までの成績で選び直す" + ("（9時の回と21時の回それぞれ）" if form == "2回" else "")
                + ("。BTC の向き・連敗の翌日2倍も選べる" if fam == "S1W" else ""),
                種類="正直", メモ="15分足で決済の時刻の値段を出した。決済の時刻より後に逆指値に届いた日は入らない。買いのスワップは朝6〜7時ごろにつくとした",
                追加日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat())


def rank_rows(cache, ids=None):
    with open(os.path.join(RK.tmp(cache), "ex_run.pkl"), "rb") as f:
        d = pickle.load(f)
    rows, months = [], {}
    for (form, g, cn, fam, sn, K), (T1, T2, r) in d["store"].items():
        m = meta(form, g, fam, sn, K)
        if ids is not None and m["id"] not in ids:
            continue
        chk = {"2019年から": r["安定度"], "ニセ95": r["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": r["コスト2倍"]}
        er, em = RK.entry(m, cn, T1, T2, chk, r["始める資金"])
        rows.append(er)
        months[(m["id"], cn)] = em
    return rows, months


def rank_add(cache, ids=""):
    rows, months = rank_rows(cache, set(ids.split(",")) if ids else None)
    RK.add_entries(rows, months)
    print("ランキングに足した", len(rows), sorted({r["id"] for r in rows}))


def record(cache, which):
    """results.csv に書く（見た値）。which：形|組|家族|銘柄|K をカンマでつないだもの。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "ex_run.pkl"), "rb") as f:
        store = pickle.load(f)["store"]
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for item in which.split(","):
        form, g, fam, sn, K = item.split("|")
        K = int(K)
        T1, _, r = store[(form, g, "見た値", fam, sn, K)]
        T = T1[T1.d >= pd.Timestamp("2019-01-01")]
        dl = (T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum().reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0)
        tpy = len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25)
        m = meta(form, g, fam, sn, K)
        memo = (f"{m['名前']}。15分足で決済の時刻の値段を出し、決済の時刻より後に逆指値に届いた日は入らない。買いのスワップは朝6〜7時ごろにつくとした。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。判定：{r['判定']}。")
        rec(記録日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat(), グループ="値幅ブレイクの決済を早める形", 計画ID="EX",
            名前=f"{m['名前']}（{sn}・見た値のコスト）", 銘柄=sn.replace("だけ", ""), 時間足=m["時間足"],
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分。朝5時と9時の回の12時間後の決済は払わない）",
            **{"1回の量": f"上位{K}個{'ずつ（2回）' if form == '2回' else ''}、1個あたり1銘柄ごとにATR1本分＝資金の0.5%÷{K * len(FORMS[form])}"},
            メモ=memo, **metrics_row(dl, tpy))
        mm = metrics_row(dl, tpy)
        print(item, {k_: mm[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "rank_add": lambda c: rank_add(c, *sys.argv[3:]),
     "record": lambda c: record(c, *sys.argv[3:])}[sys.argv[2]](sys.argv[1])
