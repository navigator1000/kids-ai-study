#!/usr/bin/env python3
"""ETH の値幅ブレイクに「BTC も同じ回のうちに同じ向きにブレイクした時だけ入る」（BTC確認）を足して、毎年選び直す正直な形で確かめる（2026-12-13）。

ねらい：少ない資金の★（値幅ブレイク・1日2回・ETH・上位1個ずつ、約7.8万円）は、ETH の見た値のスプレッド（往復0.171%）が重い。
BTC は2019年からのデータがあり、0.01ロットの量が大きくて少ない資金では取引できないが、合図には使える。ETH だけのブレイクより、
BTC もそろってブレイクした「市場全体の動き」のほうが続きやすいなら、取引を減らして1回あたりのもうけを上げられる。
取引するのは ETH だけなので、始める資金は今までと同じ（9時だけ約3.9万円、1日2回約7.8万円）。

決まり（流す前に決めたもの）
  BTC確認：ETH の設定（k・平均の条件・向き・荒さ・量の決まり）はそのまま。同じ回の BTC の始値 ± k ×（BTC の前の日の値幅）を BTC の線とする（同じ k）。
    15分足ごとに確かめ、BTC が線に届いた15分足が終わった時点で、ETH の逆指値（今までと同じ線）を置く。
      ・その時点で ETH がすでに線の向こうにあれば、すぐ約定する（その15分足の終値で入る）。
      ・そうでなければ、そのあと ETH が線に届いた時に線の値段で入る（15分足の始値が線を越えていればその始値）。
    BTC が線に届いたのが回の最後の15分足なら入らない。決済は今までどおり次の回の始まり（日足の終値）。買いはスワップ1晩分。
    15分足がそろわない日（ETH か BTC が90本未満）は入らない。
  組：前の形（BTC確認なし）・BTC確認に決めた形・選べる形（設定ごとに BTC確認のあり・なしのどちらでも選べる）。
  形：9時の回だけ（1回）と、9時と21時の2回（半分ずつ、two_lab.py と同じ）。設定は値幅ブレイク288通り（RB）と S1の工夫（S1W）。
  銘柄：ETH だけ（BTC は合図にだけ使い、売買しない）。上位 K 個（K＝1・3・5・10）を毎年1月に選び直す。
  ニセ200回（BTC確認で入った日をでたらめな日にずらし、始値で入って同じ時刻に決済）・コスト2倍。
  ★：ランキングと同じ（2019年から1.0以上・ニセの95%点より上・2021〜23年と2024〜26年が0.5以上・コスト2倍で0.5以上）。

使い方：python3 -I -W ignore project/tools/bc_lab.py <キャッシュ> check|why|run|rank_add [id,...]|record [形|組|家族|K,...]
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

OUT = os.path.join(HERE, "..", "research", "btc_confirm")
OPTS = ("なし", "BTC確認")
GROUPS = {"前の形": ("なし",), "BTC確認に決めた形": ("BTC確認",), "選べる形": OPTS}
FORMS = {"1回": (0,), "2回": (0, 12)}
TAG = {"前の形": "", "BTC確認に決めた形": "BC", "選べる形": "BX"}
COINS = ("ETH",)
SWAPD = VB.SWAP / 36500
_orig = P._base
_M15 = {}


def mats(cache, a, h):
    """15分足を、UTC の h 時に始まる1日ごとの96本に並べる（日付は回の始まりの日）。"""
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
        f["M"] = M
        f["full"] = np.isfinite(M["high"]).sum(axis=1) >= 90
        f["cH"], f["cL"] = np.fmax.accumulate(M["high"], axis=1), np.fmin.accumulate(M["low"], axis=1)
        f["h_"], f["bc"] = h, {}


def load_bc(cache, coins, h, _load=TL.load):
    F = _load(cache, coins, h)
    add_intra(cache, F, h)
    return F


TL.load = load_bc


def first_slot(f, k, s):
    """自分の線（始値±k×前の日の値幅）に初めて届いた15分足の番号（届かなければ −1）。"""
    trig = f["o"] + s * k * f["rng"]
    with np.errstate(invalid="ignore"):
        reach = (f["cH"] >= trig[:, None]) if s > 0 else (f["cL"] <= trig[:, None])
    return np.where(reach.any(axis=1), reach.argmax(axis=1), -1)


def confirm(F, a, k, s):
    """BTC確認で入る日の印・入る値段・BTC が届いた15分足・あとで ETH が届いた15分足（a の日付で）。"""
    f = F[a]
    if (k, s) in f["bc"]:
        return f["bc"][(k, s)]
    b = F["BTC"]
    posB = pd.Index(b["idx"]).get_indexer(f["idx"])
    pb = np.maximum(posB, 0)
    jB = np.where(posB >= 0, first_slot(b, k, s)[pb], -1)
    fullB = np.where(posB >= 0, b["full"][pb], False)
    trig = f["o"] + s * k * f["rng"]
    M = f["M"]
    ar = np.arange(len(trig))
    cl = M["close"][ar, np.clip(jB, 0, 95)]
    with np.errstate(invalid="ignore"):
        already = (cl >= trig) if s > 0 else (cl <= trig)
        reach = (M["high"] >= trig[:, None]) if s > 0 else (M["low"] <= trig[:, None])
    later = reach & (np.arange(96)[None, :] > jB[:, None])
    jl = np.where(later.any(axis=1), later.argmax(axis=1), -1)
    op = M["open"][ar, np.clip(jl, 0, 95)]
    pl = np.fmax(trig, op) if s > 0 else np.fmin(trig, op)
    use = f["full"] & fullB & (jB >= 0) & (jB <= 94)
    now = use & already
    lat = use & ~already & (jl >= 0)
    e = np.where(now, cl, np.where(lat, pl, np.nan))
    f["bc"][(k, s)] = (now | lat, e, jB, jl, now)
    return f["bc"][(k, s)]


def base_bc(F, a, st, cost, DR, shift=0):
    """s1_lab.base に、BTC確認（st[6]）を足したもの。"""
    if len(st) <= 6 or st[6] == "なし":
        return _orig(F, a, st[:6], cost, DR, shift)
    f = F[a]
    k, s = st[0], st[2]
    _, hit0 = _orig(F, a, st[:6], cost, DR)
    hitc, e = confirm(F, a, k, s)[:2]
    hit = hit0 & hitc
    if shift:   # ニセ：BTC確認で入った日をずらし、始値で入って同じ時刻に決済
        hit = np.roll(hit, shift) & (f["atr"] > 0)
        e = f["o"]
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.where(hit, (s * (f["c"] - e) - cost[a] * e - (SWAPD * e if s > 0 else 0.0)) / f["atr"], 0.0)
    return np.nan_to_num(R), hit


L.base = base_bc


def name(st):
    return L.key(st[:6]) + "|" + st[6]


def jst(h, j):
    return f"{(9 + h + j // 4) % 24}時{15 * (j % 4):02d}分"


def check(cache):
    """(1) 15分足と日足で、線に届いたかが一致するか。(2) 前の形が今までの数字と一致するか。(3) 例の取引の手計算。(4) BTC も届いた日とそうでない日の1回あたりの成績。"""
    os.makedirs(OUT, exist_ok=True)
    ST = P.family("RB", 1)
    cost = RK.COST["見た値"]
    rows = []
    for h in (0, 12):
        F = TL.load(cache, ("BTC", "ETH"), h)
        DR = L.dirs(F)
        f, b = F["ETH"], F["BTC"]
        y = f["idx"].year.to_numpy()
        posB = pd.Index(b["idx"]).get_indexer(f["idx"])
        fullB = np.where(posB >= 0, b["full"][np.maximum(posB, 0)], False)
        s18 = y >= 2018
        print(f"回{TL.JST[h]}：ETH の日{len(y)}（{f['idx'][0].date()}〜{f['idx'][-1].date()}）。2018年から、15分足がそろわない日は"
              f" ETH {int((s18 & ~f['full']).sum())}・BTC {int((s18 & ~fullB).sum())}", flush=True)
        nmis = nhit = 0
        for a in ("ETH", "BTC"):
            g = F[a]
            m = g["full"] & (g["idx"].year.to_numpy() >= 2018)
            for k in VB.KS_:
                for s in (1, -1):
                    trig = g["o"] + s * k * g["rng"]
                    with np.errstate(invalid="ignore"):
                        d1 = (g["h"] >= trig) if s > 0 else (g["l"] <= trig)
                        d2 = first_slot(g, k, s) >= 0
                    nmis += int((d1 != d2)[m].sum())
                    nhit += int(d1[m].sum())
        print(f"  日足と15分足で、線に届いたかが違う日 {nmis}（届いた日 {nhit} のうち。k8通り×向き2×2銘柄）", flush=True)
        for st in ST:
            k, s = st[0], st[2]
            R0, h0 = _orig(F, "ETH", st, cost, DR)
            R1, h1 = base_bc(F, "ETH", st + ("BTC確認",), cost, DR)
            Rn, hn = base_bc(F, "ETH", st + ("なし",), cost, DR)
            assert np.array_equal(R0, Rn) and np.array_equal(h0, hn)
            jB = confirm(F, "ETH", k, s)[2]
            bB = jB >= 0
            for per, ps in (("2019〜2022", (y >= 2019) & (y <= 2022)), ("2023〜2026", y >= 2023)):
                mm = h0 & ps
                rows.append(dict(回=TL.JST[h], 向き="買い" if s > 0 else "売り", 期間=per,
                                 今までの回数=int(mm.sum()), 今までのR=float(R0[mm].sum()),
                                 BTCも届いた日の回数=int((mm & bB).sum()), BTCも届いた日の今までのR=float(R0[mm & bB].sum()),
                                 BTCが届かなかった日の回数=int((mm & ~bB).sum()), BTCが届かなかった日のR=float(R0[mm & ~bB].sum()),
                                 BTC確認で入った回数=int((h1 & ps).sum()), BTC確認で入ったR=float(R1[h1 & ps].sum())))
        if h == 0:
            st = (0.5, 0, 1, "なし", "自分", "なし")
            hitc, e, jB, jl, now = confirm(F, "ETH", 0.5, 1)
            R1, h1 = base_bc(F, "ETH", st + ("BTC確認",), cost, DR)
            jE = first_slot(f, 0.5, 1)
            pb = np.maximum(posB, 0)
            for lab, cond in (("ETH が先（BTC が届いた時に成行で入る）", h1 & now & (jE < jB)),
                              ("BTC が先（あとで ETH の逆指値で入る）", h1 & ~now & (jE > jB))):
                i = int(np.where(cond & (y == 2024))[0][0])
                lineE = f["o"][i] + 0.5 * f["rng"][i]
                lineB = b["o"][pb[i]] + 0.5 * b["rng"][pb[i]]
                hand = (f["c"][i] - e[i] - cost["ETH"] * e[i] - SWAPD * e[i]) / f["atr"][i]
                print(f"  例：{lab}　{f['idx'][i].date()}・ETH k0.5 買い：ETH 始値{f['o'][i]:.2f}＋0.5×前の日の値幅{f['rng'][i]:.2f}＝線{lineE:.2f}"
                      f"（届いた {jst(h, int(jE[i]))}）、BTC 始値{b['o'][pb[i]]:.1f}＋0.5×{b['rng'][pb[i]]:.1f}＝線{lineB:.1f}"
                      f"（届いた {jst(h, int(jB[i]))}）。入った値段{e[i]:.2f}"
                      + (f"（BTC が届いた15分足の終値）" if now[i] else f"（{jst(h, int(jl[i]))}に ETH が線に届いた）")
                      + f"・決済{f['c'][i]:.2f}・ATR{f['atr'][i]:.2f}・R{R1[i]:.4f}＝手計算{hand:.4f}", flush=True)
    D = pd.DataFrame(rows).groupby(["回", "向き", "期間"], sort=False).sum()
    D["今までの1回あたり"] = D["今までのR"] / D["今までの回数"]
    D["BTCも届いた日の1回あたり"] = D["BTCも届いた日の今までのR"] / D["BTCも届いた日の回数"]
    D["BTCが届かなかった日の1回あたり"] = D["BTCが届かなかった日のR"] / D["BTCが届かなかった日の回数"]
    D["BTC確認の1回あたり"] = D["BTC確認で入ったR"] / D["BTC確認で入った回数"]
    D.to_csv(os.path.join(OUT, "check.csv"))
    pd.set_option("display.width", 300)
    print(D[["今までの回数", "今までの1回あたり", "BTCも届いた日の回数", "BTCも届いた日の1回あたり", "BTCが届かなかった日の回数",
             "BTCが届かなかった日の1回あたり", "BTC確認で入った回数", "BTC確認の1回あたり"]].round(3).to_string())


def why(cache):
    """BTC確認で入った取引を「ETH が先（BTC を見て成行）」と「BTC が先（あとで逆指値）」に分け、追いかけた分と1回あたりの成績を出す。
    外れた取引（今までなら入ったが BTC確認では入らない）の成績も出す。値幅ブレイク288通り・ETH・見た値。"""
    ST = P.family("RB", 1)
    cost = RK.COST["見た値"]
    rows = []
    for h in (0, 12):
        F = TL.load(cache, ("BTC", "ETH"), h)
        DR = L.dirs(F)
        f = F["ETH"]
        y = f["idx"].year.to_numpy()
        for st in ST:
            k, s = st[0], st[2]
            R0, h0 = _orig(F, "ETH", st, cost, DR)
            R1, h1 = base_bc(F, "ETH", st + ("BTC確認",), cost, DR)
            e, now = confirm(F, "ETH", k, s)[1], confirm(F, "ETH", k, s)[4]
            with np.errstate(invalid="ignore", divide="ignore"):
                chase = np.nan_to_num(s * (e - (f["o"] + s * k * f["rng"])) / f["atr"])
            for per, ps in (("2019〜2022", (y >= 2019) & (y <= 2022)), ("2023〜2026", y >= 2023)):
                a, b_, out = h1 & now & ps, h1 & ~now & ps, h0 & ~h1 & ps
                rows.append(dict(回=TL.JST[h], 向き="買い" if s > 0 else "売り", 期間=per,
                                 ETHが先の回数=int(a.sum()), ETHが先のR=float(R1[a].sum()), ETHが先の今までのR=float(R0[a].sum()),
                                 追いかけた分=float(chase[a].sum()), BTCが先の回数=int(b_.sum()), BTCが先のR=float(R1[b_].sum()),
                                 外れたの回数=int(out.sum()), 外れたのR=float(R0[out].sum())))
    D = pd.DataFrame(rows).groupby(["回", "向き", "期間"], sort=False).sum()
    for c in ("ETHが先", "BTCが先", "外れた"):
        D[f"{c}の1回あたり"] = D[f"{c}のR"] / D[f"{c}の回数"]
    D["ETHが先の今までの1回あたり"] = D["ETHが先の今までのR"] / D["ETHが先の回数"]
    D["追いかけた分の1回あたり"] = D["追いかけた分"] / D["ETHが先の回数"]
    D.to_csv(os.path.join(OUT, "why.csv"))
    pd.set_option("display.width", 300)
    print(D[["ETHが先の回数", "ETHが先の今までの1回あたり", "ETHが先の1回あたり", "追いかけた分の1回あたり", "BTCが先の回数", "BTCが先の1回あたり",
             "外れたの回数", "外れたの1回あたり"]].round(3).to_string())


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
    nyear = (pd.Timestamp("2026-11-17") - pd.Timestamp("2019-01-01")).days / 365.25
    for cn, cost in TL.COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for fam in ("RB", "S1W"):
            t0 = time.time()
            ST = P.family(fam, 1)
            SA = [st + (op,) for op in OPTS for st in ST]
            n = len(ST)
            GI = {g: np.concatenate([np.arange(OPTS.index(op) * n, (OPTS.index(op) + 1) * n) for op in ops]) for g, ops in GROUPS.items()}
            S = {h: TL.Session(cache, COINS, h, SA, cost, null=True) for h in (0, 12)}
            if yen is None:
                yen = RK.yen_r(pd.Series(S[0].F["ETH"]["atr"]).dropna().iloc[-1], "ETH")
            if fam == "RB":
                for h in S:
                    for i, st in enumerate(ST):
                        ref.append(dict(コスト=cn, 回=TL.JST[h], k=st[0], 平均=st[1], 向き="買い" if st[2] > 0 else "売り", 荒さ=st[3],
                                        **{f"{op}_2019年から": WL._st(S[h].R[j * n + i][24:WL.M1]) for j, op in enumerate(OPTS)},
                                        **{f"{op}_2021-2023": WL._st(S[h].R[j * n + i][48:84]) for j, op in enumerate(OPTS)},
                                        **{f"{op}_2024-2026": WL._st(S[h].R[j * n + i][84:WL.M1]) for j, op in enumerate(OPTS)}))
            for form, hs in FORMS.items():
                for g, gi in GI.items():
                    rng = np.random.default_rng(zlib.crc32(f"bc{form}{g}{cn}{fam}".encode()))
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
                        tr = pd.concat(sum((S[h].trades(W[h][2], 1 / len(hs), cost) for h in hs), []), ignore_index=True)
                        row = dict(形=form, 組=g, コスト=cn, 家族=fam, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]),
                                   コスト2倍=WL._st(x2), ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                   ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                   BTC確認を選んだ割合=100 * float(np.mean([p == "BTC確認" for p in allp])) if allp else np.nan,
                                   年の取引回数=float((tr.d >= pd.Timestamp("2019-01-01")).sum() / nyear),
                                   **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                   始める資金=len(hs) * yen * K / RK.RISK)
                        row["判定"] = "★" if (r["安定度"] >= 1.0 and r["安定度"] > row["ニセの95点"] and r["2021-2023"] >= 0.5
                                             and r["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5) else "×"
                        rows.append(row)
                        kk = (form, g, cn, fam, K)
                        months[kk] = x
                        if g != "前の形":
                            tr2 = pd.concat(sum((S[h].trades(W[h][2], 1 / len(hs), c2) for h in hs), []), ignore_index=True)
                            store[kk] = (tr, tr2, row)
                        for h in hs:
                            for b, top in W[h][2].items():
                                for j, t in enumerate(top):
                                    picks.append(dict(形=form, 組=g, コスト=cn, 家族=fam, 選ぶ数=K, 回=TL.JST[h], 年=2017 + b // 12,
                                                      順位=j + 1, 設定=name(SA[t])))
            print(cn, fam, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.DataFrame({"|".join(map(str, k)): v for k, v in months.items()},
                 index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "bc_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 400)
    idx = ["形", "コスト", "家族", "選ぶ数"]
    P2 = D.pivot_table(index=idx, columns="組", values="安定度", sort=False)[list(GROUPS)]
    P3 = D.pivot_table(index=idx, columns="組", values="安定度_2023年6月から", sort=False)[list(GROUPS)]
    P4 = D.pivot_table(index=idx, columns="組", values="年の取引回数", sort=False)[list(GROUPS)]
    print(P2.round(2).join(P3.round(2), rsuffix="（2023年6月から）").join(P4.round(0), rsuffix="（年の取引）").to_string())
    print(D[D.判定 == "★"].groupby(["形", "コスト", "組"]).size().to_string())


def meta(form, g, fam, K):
    what = {"BTC確認に決めた形": "BTC も同じ回に同じ向きにブレイクした時だけ入る", "選べる形": "BTC の確認を使うかも選ぶ"}[g]
    sess = "1日2回（9時と21時）" if form == "2回" else "9時"
    return dict(id=f"{fam}{'2' if form == '2回' else ''}{TAG[g]}-ETH-{K}",
                名前=f"{TL.NAMES[fam]}・{sess}・{what}（上位{K}個{'ずつ' if form == '2回' else ''}を毎年選び直す）",
                なかま="値幅ブレイク", 銘柄="ETH", 時間足=f"日足（{'9時と21時' if form == '2回' else '9時'}）と15分足",
                選び方="毎年1月に、前の月までの成績で選び直す" + ("（9時の回と21時の回それぞれ）" if form == "2回" else "")
                + ("。BTC の向き・連敗の翌日2倍も選べる" if fam == "S1W" else ""),
                種類="正直", メモ="BTC は合図にだけ使う。BTC が同じ k の線に届いた15分足の終わりに ETH の逆指値を置き、すでに越えていればその終値で入る",
                追加日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat())


def rank_rows(cache, ids=None):
    with open(os.path.join(RK.tmp(cache), "bc_run.pkl"), "rb") as f:
        d = pickle.load(f)
    rows, months = [], {}
    for (form, g, cn, fam, K), (T1, T2, r) in d["store"].items():
        m = meta(form, g, fam, K)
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
    """results.csv に書く（見た値）。which：形|組|家族|K をカンマでつないだもの。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "bc_run.pkl"), "rb") as f:
        store = pickle.load(f)["store"]
    c = RK.COST["見た値"]
    ctxt = f"往復 ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for item in which.split(","):
        form, g, fam, K = item.split("|")
        K = int(K)
        T1, _, r = store[(form, g, "見た値", fam, K)]
        T = T1[T1.d >= pd.Timestamp("2019-01-01")]
        dl = (T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum().reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0)
        tpy = len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25)
        m = meta(form, g, fam, K)
        memo = (f"{m['名前']}。BTC は合図にだけ使い、BTC が同じ k の線に届いた15分足の終わりに ETH の逆指値を置く（すでに越えていればその終値で入る）。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。判定：{r['判定']}。")
        rec(記録日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat(), グループ="BTC を合図にする ETH の値幅ブレイク", 計画ID="BC",
            名前=f"{m['名前']}（ETH・見た値のコスト）", 銘柄="ETH", 時間足=m["時間足"],
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分）",
            **{"1回の量": f"上位{K}個{'ずつ（2回）' if form == '2回' else ''}、1個あたりATR1本分＝資金の0.5%÷{K * len(FORMS[form])}"},
            メモ=memo, **metrics_row(dl, tpy))
        mm = metrics_row(dl, tpy)
        print(item, {k_: mm[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "why": why, "run": run, "rank_add": lambda c: rank_add(c, *sys.argv[3:]),
     "record": lambda c: record(c, *sys.argv[3:])}[sys.argv[2]](sys.argv[1])
