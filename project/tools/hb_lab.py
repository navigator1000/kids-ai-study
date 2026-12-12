#!/usr/bin/env python3
"""値幅ブレイクに「逆向きのブレイクが起きるまで持ち続ける」決済を選べる設定として足し、毎年選び直す正直な形で確かめる（2026-12-13）。

ねらい：ロング比率の逆張り（ls2_lab.py）では、合図が続く間は持ち続ける形でスプレッドの払いが減り、はっきり良くなった。
値幅ブレイクは毎日入り直すので、ETH（見た値で往復0.171%）では払いが重い。持ち続ければ払う回数が減り、
少ない資金で回せる ETH だけの形が強くなるかもしれない。値動きのデータは2017年からあるので、ランキングの★（2019年から）をそのまま確かめられる。

決まり（流す前に決めたもの）
  元の設定：値幅ブレイク＋S1の工夫（s1_lab.py と同じ。k 8通り × 平均の日数6通り × 向きの元（自分・BTC）× 買い/売り
            × 値動きの条件5通り × 量の決まり）。
  入り：今までと同じ（9時の始値±k×前の日の値幅に逆指値。届いたら入る）。1R＝前の日までの ATR(14)。量は入った日の ATR で決めて変えない。
  決済（3通り）：
    翌朝：今までどおり翌朝9時に決済。
    逆側：翌朝以降も持ち続け、毎朝9時にその日の「逆向きのブレイクの値段」（始値∓k×前の日の値幅、入った時と同じ k）に損切りを置く。
          日足の安値（売りは高値）が届いたらその値段で決済し、その日は入り直さない。入った日は今までどおり損切りなし。
    条件：逆側に加えて、9時に入りの条件（平均の向き・値動きの条件）が外れていたら、その9時に決済。
    持ち続ける2つの形は、量の決まりは「なし」だけ（連敗で2倍は、取引が何日も続くと決め方が変わるため）。
  コスト：入る時に往復分を1回だけ（rank_lab と同じ見た値と想定）。買いはスワップ年30%を持った晩ごと（売りはなし）。
  選び直し：wf_lab.walk と同じ（毎年1月に、2018年1月〜前の年の12月の月ごとの成績で、6割以上の月で取引・平均プラスのものから
            安定度の高い順に K 個、K＝1・3・5・10）。確かめは2019年1月〜2026年11月。
  組：「RB（前の形）」値幅ブレイクの288通り・「RB＋続ける」その288通り×3つの決済・「S1W（前の形）」S1W の全部
      ・「S1W＋続ける」S1W の全部＋持ち続ける2つの形（880通りずつ）。銘柄は ETH だけ・BTC と ETH。
  ニセ：入る日をずらした4通り（始値で入り、同じ決済の決まり）から設定ごとにでたらめに1つ選び、同じ選び直しを200回。
  ★：ランキングと同じ（2019年から1.0以上・ニセの95%点より上・2021〜23年と2024〜26年が0.5以上・コスト2倍で0.5以上）。
  年をまたぐ取引：選び直しは月の損益で行うので、年の終わりに持っている取引は、次の年に選ばれなければ1月から数えない
                  （ls2_lab.py と同じ扱い。ランキングの取引の一覧も年で切る）。

使い方：python3 -I -W ignore project/tools/hb_lab.py <キャッシュ> check|run|rank|rank_add|record（rank 以下は run のあと）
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

OUT = os.path.join(HERE, "..", "research", "bo_hold")
COSTS, SETS, KS, NNULL, NM, W0 = L.COSTS, L.SETS, L.KS, L.NNULL, L.NM, L.W0
COINS = ("BTC", "ETH")
MODES = ("逆側", "条件")
EX_NAME = {"翌朝": "翌朝9時", "逆側": "続ける（逆向きのブレイクまで）", "条件": "続ける（条件が続く間・逆向きのブレイクまで）"}
SWAP = VB.SWAP
GROUPS = ("RB（前の形）", "RB＋続ける", "S1W（前の形）", "S1W＋続ける")
SID = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}


def base5():
    return [(k, n, s, v, dr) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in L.VOLS
            for dr in (("自分", "BTC") if n else ("自分",))]


def is_rb(st5):
    """vb_lab の値幅ブレイク288通り（値動きの条件は ATR だけ、向きは自分の平均）。"""
    return st5[3] in VB.VOLS and st5[4] == "自分"


def key5(st5):
    return L.key(st5 + ("なし",)).rsplit("|", 1)[0]


def allsets(sn):
    """組で使う設定の並び：S1W の全部（翌朝）、続いて持ち続ける2つの形 × 880通り。"""
    return [("翌朝", st) for st in L.settings(sn)] + [(m, st5) for m in MODES for st5 in base5()]


def name(kd, st):
    return f"{L.key(st) if kd == '翌朝' else key5(st)}|{EX_NAME[kd]}"


def group_idx(AS):
    g = {}
    g["RB（前の形）"] = [i for i, (kd, st) in enumerate(AS) if kd == "翌朝" and st[5] == "なし" and is_rb(st[:5])]
    g["RB＋続ける"] = g["RB（前の形）"] + [i for i, (kd, st) in enumerate(AS) if kd != "翌朝" and is_rb(st)]
    g["S1W（前の形）"] = [i for i, (kd, st) in enumerate(AS) if kd == "翌朝"]
    g["S1W＋続ける"] = list(range(len(AS)))
    return {k: np.array(v) for k, v in g.items()}


def sig(F, a, st5, DR):
    """入る日（hit）・入りの条件（ok）・入る値段（trig）。s1_lab.base と同じ決め方。"""
    k, n, s, v, dr = st5
    f = F[a]
    o, h, l, atr, rng = f["o"], f["h"], f["l"], f["atr"], f["rng"]
    with np.errstate(invalid="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(f["med"])
        if n:
            ok &= s * DR[1 if dr == "BTC" else 0][(a, n)] > 0
        if v == "静か":
            ok &= f["atrp"] <= f["med"]
        elif v == "荒い":
            ok &= f["atrp"] > f["med"]
        elif v == "静か10":
            ok &= f["rv"] < f["rvmed"]
        elif v == "荒い10":
            ok &= f["rv"] >= f["rvmed"]
        trig = o + s * k * rng
        hit = ok & ((h >= trig) if s > 0 else (l <= trig))
    return hit, ok, trig


def hold(f, hit, ok, e, s, k, mode):
    """持ち続ける決済。戻り値は日ごとの（値動きの R・入った日のコストの単位・買いのスワップの単位・取引の番号）。
    mode：逆側・条件、または確かめ用の翌朝（翌朝9時に必ず決済し、同じ日に入り直せる＝今までの形と同じになるはず）。"""
    O, H, Lo, C, A, RG = (f[x].tolist() for x in ("o", "h", "l", "c", "atr", "rng"))
    OK, E = ok.tolist(), np.asarray(e, float).tolist()
    T = len(O)
    gross, cu, su = np.zeros(T), np.zeros(T), np.zeros(T)
    run = np.full(T, -1)
    hits = np.flatnonzero(hit).tolist()
    nh, hi, t, pos, ae, rid = len(hits), 0, 0, 0, 0.0, -1
    while t < T:
        if pos == 0:
            while hi < nh and hits[hi] < t:
                hi += 1
            if hi == nh:
                break
            t = hits[hi]
            ae, rid, ep, pos = A[t], t, E[t], s
            gross[t] = s * (C[t] - ep) / ae
            cu[t] = ep / ae
            if s > 0:
                su[t] = ep / ae
            run[t] = rid
            t += 1
            continue
        if mode == "翌朝" or (mode == "条件" and not OK[t]):
            pos = 0                       # その日の9時に決済（入り直せるかは、上の入りの確かめで見る）
            continue
        run[t] = rid
        rg = RG[t]
        if rg > 0:
            P = O[t] - s * k * rg
            if (Lo[t] <= P) if s > 0 else (H[t] >= P):
                gross[t] = s * (P - O[t]) / ae
                pos = 0
                t += 1                    # 決済した日は入り直さない
                continue
        gross[t] = s * (C[t] - O[t]) / ae
        if s > 0:
            su[t] = O[t] / ae
        t += 1
    return gross, cu, su, run


def path(F, a, st5, DR, mode, z=0):
    f = F[a]
    hit, ok, trig = sig(F, a, st5, DR)
    if z:
        sh = L.shift_of(F, a, st5 + ("なし",), z)
        with np.errstate(invalid="ignore"):
            hit = np.roll(hit, sh) & (f["atr"] > 0)
        ok, trig = np.roll(ok, sh), f["o"]
    return hold(f, hit, ok, trig, st5[2], st5[0], mode)


def r_of(p, cost):
    g, cu, su, _ = p
    return g - cost * cu - SWAP / 36500 * su


def month(F, a, x):
    return np.bincount(F[a]["mi"], weights=x, minlength=NM)[:NM]


def prep(cache):
    F = L.load(cache)
    DR = L.dirs(F)
    cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in F}
    return F, DR, cal, yen


def check(cache):
    F, DR, cal, yen = prep(cache)
    B5 = base5()
    print("設定の数：元", len(B5), "RB", sum(is_rb(s) for s in B5), {sn: len(allsets(sn)) for sn in SETS},
          {sn: {g: len(v) for g, v in group_idx(allsets(sn)).items()} for sn in SETS})
    cost = COSTS["見た値"]
    dmax, nmax, nent = 0.0, 0.0, 0
    for a in COINS:
        for st5 in B5:
            Rb, hb = L.base(F, a, st5 + ("なし",), cost, DR)
            hit, ok, trig = sig(F, a, st5, DR)
            assert (hit == hb).all(), st5
            p = path(F, a, st5, DR, "翌朝")
            dmax = max(dmax, float(np.abs(r_of(p, cost[a]) - Rb).max()))
            nent += int((p[1] > 0).sum())
            sh = L.shift_of(F, a, st5 + ("なし",), 2)
            Rz, _ = L.base(F, a, st5 + ("なし",), cost, DR, sh)
            nmax = max(nmax, float(np.abs(r_of(path(F, a, st5, DR, "翌朝", 2), cost[a]) - Rz).max()))
    print(f"翌朝の形を持ち続ける計算で流すと今までと同じか：R の差の最大 {dmax:.2e}（入った回数 {nent}）・ニセ {nmax:.2e}")
    f = F["ETH"]
    st5 = (0.5, 0, 1, "なし", "自分")
    for mode in MODES:
        g, cu, su, run = path(F, "ETH", st5, DR, mode)
        ids = pd.Series(run[run >= 0])
        ln = ids.value_counts()
        rid = int(ln[ln >= 4].index.min())
        days = np.flatnonzero(run == rid)
        t0, t1 = days[0], days[-1]
        ae = f["atr"][t0]
        P = f["o"][t1] - 0.5 * f["rng"][t1]
        print(f"{mode}：1回あたり平均{ln.mean():.1f}日・一番長い{ln.max()}日。例：{str(f['idx'][t0])[:10]}に"
              f"{f['o'][t0] + 0.5 * f['rng'][t0]:.2f}で買い、{str(f['idx'][t1])[:10]}に決済（その日の損切り{P:.2f}・安値{f['l'][t1]:.2f}）。"
              f"R の合計 {g[days].sum():.3f}・決済の値段から計算 {((P if f['l'][t1] <= P else f['c'][t1]) - (f['o'][t0] + 0.5 * f['rng'][t0])) / ae:.3f}")


def collect(F, DR):
    """持ち続ける2つの形の、設定ごと・銘柄ごとの月の損益（見た値・想定、コスト2倍、ニセ4通り）と取引の回数。"""
    B5 = base5()
    t0 = time.time()
    H = {}
    for a in COINS:
        for mode in MODES:
            d = dict(real={cn: np.zeros((len(B5), NM)) for cn in COSTS}, dbl={cn: np.zeros((len(B5), NM)) for cn in COSTS},
                     nul={cn: np.zeros((4, len(B5), NM)) for cn in COSTS}, cnt=np.zeros((len(B5), NM)), days=np.zeros(len(B5)))
            for i, st5 in enumerate(B5):
                p = path(F, a, st5, DR, mode)
                d["cnt"][i] = month(F, a, (p[1] > 0).astype(float))
                d["days"][i] = (p[3] >= 0).sum() / max(1, (p[1] > 0).sum())
                for cn, cost in COSTS.items():
                    d["real"][cn][i] = month(F, a, r_of(p, cost[a]) * 0.5)
                    d["dbl"][cn][i] = month(F, a, r_of(p, 2 * cost[a]) * 0.5)
                for z in range(1, 5):
                    pz = path(F, a, st5, DR, mode, z)
                    for cn, cost in COSTS.items():
                        d["nul"][cn][z - 1, i] = month(F, a, r_of(pz, cost[a]) * 0.5)
            H[(mode, a)] = d
            print(a, mode, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    return H


def s1_mats(F, DR, cal, sn, cn):
    """S1W（翌朝）の月の損益・コスト2倍・ニセ4通り・取引の回数（s1_lab.run と同じ計算）。"""
    coins, cost = SETS[sn], COSTS[cn]
    c2 = {a: 2 * v for a, v in cost.items()}
    ST = L.settings(sn)
    R, R2, N = [], [], []
    for st in ST:
        parts = L.setting_parts(F, coins, st, cost, DR, cal)
        R.append(L.monthly(F, parts))
        N.append(sum(month(F, a, h.astype(float)) for a, lst in parts.items() for _, h, _ in lst))
        R2.append(L.monthly(F, L.setting_parts(F, coins, st, c2, DR, cal)))
    NZ = np.array([[L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal, {a: L.shift_of(F, a, st, z) for a in coins}))
                    for st in ST] for z in range(1, 5)])
    return np.array(R), np.array(R2), NZ, np.array(N)


def star_ok(r):
    return (r["安定度"] >= 1.0 and r["安定度"] > r["ニセの95点"] and r["2021-2023"] >= 0.5 and r["2024-2026"] >= 0.5
            and r["コスト2倍"] >= 0.5)


COLS = ["組", "コスト", "銘柄", "選ぶ数", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点",
        "ニセが本物以上", "年の取引回数", "続けるを選んだ割合", "年", "落ち込み", "始める資金", "判定"]


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal, yen = prep(cache)
    H = collect(F, DR)
    rows, picks, months, store, ref = [], [], {}, {}, []
    for cn in COSTS:
        for sn, coins in SETS.items():
            t0 = time.time()
            R1, R21, NZ1, N1 = s1_mats(F, DR, cal, sn, cn)
            Rh = np.vstack([sum(H[(m, a)]["real"][cn] for a in coins) for m in MODES])
            R = np.vstack([R1, Rh])
            R2 = np.vstack([R21, np.vstack([sum(H[(m, a)]["dbl"][cn] for a in coins) for m in MODES])])
            NZ = np.concatenate([NZ1, np.concatenate([sum(H[(m, a)]["nul"][cn] for a in coins) for m in MODES], axis=1)], axis=1)
            N = np.vstack([N1, np.vstack([sum(H[(m, a)]["cnt"] for a in coins) for m in MODES])])
            AS = allsets(sn)
            GI = group_idx(AS)
            for g in GROUPS:
                gi = GI[g]
                rng = np.random.default_rng(zlib.crc32((f"s1{cn}{sn}" if g == "S1W（前の形）" else f"hb{g}{cn}{sn}").encode()))
                for K in KS:
                    x, pk = WL.walk(R[gi], K)
                    x2 = np.full(len(x), np.nan)
                    for b, top in pk.items():
                        e = min(b + 12, WL.M1)
                        x2[b - 24:e - 24] = R2[gi][top, b:e].mean(axis=0) if len(top) else 0.0
                    nl = []
                    for _ in range(NNULL):
                        zc = rng.integers(0, 4, len(gi))
                        nl.append(WL._st(WL.walk(NZ[zc, gi], K)[0]))
                    nl = np.array(nl)
                    r = WL._row(x)
                    allp = [AS[gi[t]] for top in pk.values() for t in top]
                    row = dict(組=g, コスト=cn, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[W0 - 24:]), コスト2倍=WL._st(x2),
                               ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                               年の取引回数=VB.walk_cnt(pk, N[gi], K), 続けるを選んだ割合=100 * np.mean([kd != "翌朝" for kd, _ in allp]),
                               **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                               始める資金=max(yen[a] for a in coins) * K / RK.RISK)
                    row["判定"] = "★" if star_ok(row) else "×"
                    rows.append(row)
                    months[(g, cn, sn, K)] = x
                    store[(g, cn, sn, K)] = ({b: gi[top] for b, top in pk.items()}, row)
                    for b, top in pk.items():
                        for j, t in enumerate(top):
                            picks.append(dict(組=g, コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=j + 1, 設定=name(*AS[gi[t]])))
            if sn == "ETHだけ":
                B5 = base5()
                pos = {st[:5]: i for i, (kd, st) in enumerate(AS) if kd == "翌朝" and st[5] == "なし"}
                for j, st5 in enumerate(B5):
                    one = {"翌朝": R[pos[st5]]}
                    for mi_, m in enumerate(MODES):
                        one[m] = R[len(R1) + mi_ * len(B5) + j]
                    ref.append(dict(コスト=cn, 設定=key5(st5), RBの288通り=is_rb(st5),
                                    **{f"{m}_2019年から": WL._st(v[24:WL.M1]) for m, v in one.items()},
                                    **{f"{m}_2021-2023": WL._st(v[48:84]) for m, v in one.items()},
                                    **{f"{m}_年の取引回数": float(N[pos[st5]][24:WL.M1].sum() / ((WL.M1 - 24) / 12)) if m == "翌朝" else
                                       float(H[(m, "ETH")]["cnt"][j][24:WL.M1].sum() / ((WL.M1 - 24) / 12)) for m in one},
                                    **{f"{m}_平均の日数": float(H[(m, "ETH")]["days"][j]) for m in MODES}))
            print(cn, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.DataFrame({f"{g}|{c}|{s}|上位{k}": v for (g, c, s, k), v in months.items()},
                 index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "hb_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    pd.set_option("display.width", 320)
    print(D[COLS].round(2).to_string(index=False))


def trades(F, DR, cal, AS, pk, sn, cost, mult=1, daily=False, _pc={}):
    """選ばれた設定の取引の一覧（決済日・R・重み・銘柄）。持ち続ける形は、持った日をまとめて1回の取引にする（年をまたぐ分は年で切る）。"""
    coins = SETS[sn]
    c = {a: mult * v for a, v in cost.items()}
    out = []
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        y1 = y0 + pd.DateOffset(years=1)
        w0 = 1.0 / len(top)
        for t in top:
            kd, st = AS[t]
            if kd == "翌朝":
                parts = L.setting_parts(F, coins, st, c, DR, cal)
                if daily:
                    out += L.trades(F, parts, y0, y1, w0)
                else:
                    out += [d.assign(run=np.arange(len(d))) for d in L.trades(F, parts, y0, y1, w0)]
                continue
            for a in coins:
                if (a, kd, st) not in _pc:
                    _pc[(a, kd, st)] = path(F, a, st, DR, kd)
                p = _pc[(a, kd, st)]
                idx = F[a]["idx"]
                sel = np.asarray((p[3] >= 0) & (idx >= y0) & (idx < y1))
                d = pd.DataFrame(dict(d=idx[sel], R=r_of(p, c[a])[sel], run=p[3][sel], w=w0, coin=a))
                if not daily:
                    d = d.groupby("run").agg(d=("d", "max"), R=("R", "sum"), w=("w", "first"), coin=("coin", "first")).reset_index()
                out.append(d)
    return pd.concat(out, ignore_index=True)[["d", "R", "w", "coin"]]


NAMES = {"RB＋続ける": ("RBH", "値幅ブレイク・逆向きのブレイクまで持つも選ぶ（上位{K}個を毎年選び直す）"),
         "S1W＋続ける": ("S1H", "値幅ブレイク＋S1の工夫・逆向きのブレイクまで持つも選ぶ（上位{K}個を毎年選び直す）")}


def _txt(r):
    return (f"2019年から{r['安定度']:.2f}（ニセの95%点{r['ニセの95点']:.2f}）・2021〜23年{r['2021-2023']:.2f}・"
            f"2024〜26年{r['2024-2026']:.2f}・コスト2倍{r['コスト2倍']:.2f}")


def rank_rows(cache, add=False):
    """ランキングと同じ形の数字。RBH-*（値幅ブレイク＋持ち続ける）と S1H-*（S1W＋持ち続ける）。add なら entries.csv・months.csv に足す。"""
    F, DR, cal, yen = prep(cache)
    with open(os.path.join(RK.tmp(cache), "hb_run.pkl"), "rb") as f:
        d = pickle.load(f)
    rows, months = [], {}
    for (g, cn, sn, K), (pk, r) in d["store"].items():
        if g not in NAMES:
            continue
        AS = allsets(sn)
        tr = trades(F, DR, cal, AS, pk, sn, COSTS[cn])
        tr2 = trades(F, DR, cal, AS, pk, sn, COSTS[cn], 2)
        pre, nm = NAMES[g]
        chk = {"2019年から": r["安定度"], "ニセ95": r["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": r["コスト2倍"]}
        meta = dict(id=f"{pre}-{SID[sn][0]}-{K}", 名前=nm.format(K=K), なかま="値幅ブレイク", 銘柄=SID[sn][1], 時間足="日足",
                    選び方="毎年1月に、前の月までの成績で選び直す。翌朝9時の決済に加えて、逆向きのブレイクまで持ち続ける決済も選べる", 種類="正直",
                    メモ=("始値から前の日の値幅×k だけ動いたら入る。決済は翌朝9時か、翌朝以降も持ち続けて毎朝その日の逆向きのブレイクの値段"
                         "（始値∓k×前の日の値幅）に損切りを置く形（入りの条件が外れた9時にも決済する形を含む）から選ぶ。スプレッドは入る時だけ払う。"
                         f"続けるを選んだ割合{r['続けるを選んだ割合']:.0f}%。"), 追加日="2026-12-13")
        er, em = RK.entry(meta, cn, tr, tr2, chk, r["始める資金"])
        rows.append(er)
        months[(meta["id"], cn)] = em
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R_[["id", "コスト", "★", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率", "最大の落ち込み", "年", "コスト2倍", "必要な資金"]]
          .round(2).to_string(index=False))
    if add:
        RK.add_entries(rows, months)
        print("ランキングに足した", len(rows))


def record(cache, which="S1W＋続ける|ETHだけ|1,RB＋続ける|ETHだけ|1,S1W＋続ける|BTCとETH|3"):
    """results.csv に書く（見た値）。which：組|銘柄|選ぶ数 をカンマでつないだもの。"""
    from registry import metrics_row, record as rec
    F, DR, cal, yen = prep(cache)
    with open(os.path.join(RK.tmp(cache), "hb_run.pkl"), "rb") as f:
        d = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for item in which.split(","):
        g, sn, K = item.split("|")
        K = int(K)
        pk, r = d["store"][(g, "見た値", sn, K)]
        AS = allsets(sn)
        T = trades(F, DR, cal, AS, pk, sn, COSTS["見た値"], daily=True)
        n_tr = len(trades(F, DR, cal, AS, pk, sn, COSTS["見た値"]).query("d >= '2019-01-01'"))
        T = T[pd.to_datetime(T.d) >= pd.Timestamp("2019-01-01")]
        end = pd.to_datetime(T.d).max().normalize()
        dl = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.normalize()).sum()
              .reindex(pd.date_range("2019-01-01", end, freq="D"), fill_value=0.0))
        tpy = n_tr / ((end - pd.Timestamp("2019-01-01")).days / 365.25)
        memo = (f"{'値幅ブレイク＋S1の工夫' if g.startswith('S1W') else '値幅ブレイク'}の設定に、翌朝以降も持ち続けて毎朝その日の逆向きのブレイクの値段"
                "（始値∓k×前の日の値幅）に損切りを置く決済（入りの条件が外れた9時にも決済する形を含む）を選べる形で足し、"
                f"毎年1月に2018年1月からの成績で上位{K}個を選び直す。スプレッドは入る時だけ、買いはスワップ年30%を持った晩ごと。"
                f"月の安定度：2019年から {r['安定度']:.2f}・2021〜23年 {r['2021-2023']:.2f}・2024〜26年 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回の95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。"
                f"コスト2倍で{r['コスト2倍']:.2f}。続けるを選んだ割合{r['続けるを選んだ割合']:.0f}%。判定：{r['判定']}。")
        rec(グループ="値幅ブレイクの持ち続ける決済", 計画ID="HB", 名前=f"{NAMES[g][1].format(K=K)}（{sn}・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）",
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を持った晩ごと）",
            **{"1回の量": f"選んだ{K}個、1銘柄ごとに入った日の ATR1本分＝資金の0.5%÷{K}"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(g, sn, K, {k_: m[k_] for k_ in ("期間", "年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "rank": rank_rows, "rank_add": lambda c: rank_rows(c, True),
     "record": lambda c: record(c, *sys.argv[3:])}[sys.argv[2]](sys.argv[1])
