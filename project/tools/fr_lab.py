#!/usr/bin/env python3
"""資金調達率の順位で向きを決める形を、合図が続く間は持ち続ける形も含めて、正直な形で確かめる（2026-12-13）。

前の XL01（xs5_lab.py）では、資金調達率だけで向きを決めて毎日入り直す形（8時20分に入り翌朝決済）が年−2.8〜+0.3%で効かなかった。
ロング比率の逆張り（ls2_lab.py）では、合図が続く間は持ち続ける形でスプレッドの払いが減り、ETH だけ・2024年から1.59まで上がった。
資金調達率も「みんながどちらに偏っているか」の物差しで、データが2020年からあるので、ロング比率より長い期間で確かめられる。

決まり（流す前に決めたもの）
  値：Binance 無期限先物の資金調達率（data.binance.vision の monthly fundingRate。BTC・ETH は2020年1月から、SOL は2020年9月から）。
      UTC の1日に払われた分の合計（8時間ごとなら3回分）をその日の値とする。ならす日数は1日と7日（7日の平均）。
  遅れ：日本時間9時（UTC 0時）の注文には、前の日（UTC）の値を使う（最後の回は注文の8時間前に決まっている）。
  設定：ならす日数（1日・7日）× 値の銘柄（自分・BTC）× 上下の幅 q（1割・2割・3割）× 順位を見る日数（180日・365日、半分そろうまで使わない）
        × 向き（逆張り：上から q→売り・下から q→買い／順張り：その逆）
        × 決済（翌朝9時・損切り ATR×1 と利確 ATR×2・続ける（損切りなし・ATR×1・ATR×2））＝240通り。
        同じ値が並んだ日は順位の平均をとる（0.01%に張り付く日が多いので、q の割合より合図が少ない日がある）。
  決済とコスト：ls2_lab.py と同じ（続ける形はスプレッドを入る時だけ払い、買いは持った晩ごとにスワップ年30%。量は入った日の ATR で決める）。
  選び直し：毎年1月に、2020年1月〜前の年の12月の月ごとの成績で選ぶ。順位がそろっている月だけで数え、そろった月が6か月以上・
            その6割以上の月で取引・平均がプラスのものから、安定度の高い順に K 個（K＝1・3・5）。確かめは2021年1月〜2026年11月。
  組：「前の形」（翌朝・損切り利確だけ）96通り・「続けるも」240通り × 銘柄（ETH だけ・BTC と ETH・ETH と SOL）。
  ニセ：入る日をずらした4通り（同じ決済の決まり）から設定ごとにでたらめに1つ選び、同じ選び直しを200回。
  判定：ランキングの★は2019年からの確かめが要るので出せない。同じ線を2021年からに当てはめて「★相当（参考）」とする：
        2021年からの安定度1.0以上・ニセの95%点より上・2021〜23年と2024〜26年がどちらも0.5以上・コスト2倍で0.5以上。
  違う動きか：2023年6月〜2026年11月の月の損益で、ランキングの見た値の★との相関と、ロング比率の LSH-ETH-1 との相関を出す。

使い方：python3 -I -W ignore project/tools/fr_lab.py <キャッシュ> check|run|rank|rank_add|record（rank 以下は run のあと）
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
import rank_lab as RK  # noqa: E402
import ls_lab as LS  # noqa: E402
import ls2_lab as L2  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "funding")
COINS, SETS, SID, COSTS = LS.COINS, LS.SETS, LS.SID, LS.COSTS
KS, NNULL, NM = (1, 3, 5), 200, VB.NM
A0, T0, M1, W0 = 36, 48, LS.M1, LS.W0     # 2020-01・2021-01・2026-12（含まない）・2023-06
Y23 = 72                                 # 2023-01
SMS, CSS, QS, NS_, DIRS = (1, 7), ("自分", "BTC"), (0.1, 0.2, 0.3), (180, 365), (-1, 1)
EXITS, HOLD_K, EX_NAME = L2.EXITS, L2.HOLD_K, L2.EX_NAME
GROUPS = {"前の形": lambda st: st[5] in ("翌朝", "損切り利確"), "続けるも": lambda st: True}


def settings():
    return [(s, c, q, n, d, ex) for s in SMS for c in CSS for q in QS for n in NS_ for d in DIRS for ex in EXITS]


def key(st):
    s, c, q, n, d, ex = st
    return f"資金調達率（{'1日' if s == 1 else f'{s}日の平均'}）|{c}の値|上下{int(q * 100)}%|{n}日|{'逆張り' if d < 0 else '順張り'}|{EX_NAME[ex]}"


def fund_day(cache, a):
    f = pd.read_csv(os.path.join(cache, f"{a}_funding.csv"), parse_dates=["time"]).set_index("time")["rate"].astype(float)
    return f.groupby(f.index.normalize()).sum().asfreq("D")


def load(cache):
    F = {a: VB.feats(VB.load(cache, a)) for a in COINS}
    G = {}
    for a in COINS:
        F[a]["q"] = LS.q15(cache, a, F[a]["idx"])
        d = fund_day(cache, a)
        G[(1, a)] = d
        G[(7, a)] = d.rolling(7, min_periods=7).mean()
    return F, G


_rk = {}


def side_of(F, G, a, st, shift=0, lag=1):
    s, c, q, n, d, ex = st
    sc = a if c == "自分" else "BTC"
    k = (s, sc, a, n, lag)
    if k not in _rk:
        _rk[k] = LS.ranks(G[(s, sc)], F[a]["idx"], n, lag)
    r = _rk[k]
    with np.errstate(invalid="ignore"):
        raw = np.where(r >= 1 - q, 1, np.where(r <= q, -1, 0))
    side = (raw * d).astype(float)
    fin = np.isfinite(r)
    side[~fin] = 0
    if shift:
        live = np.flatnonzero(fin)
        seg = side[live]
        side = np.zeros_like(side)
        side[live] = np.roll(seg, shift)
    return side, fin


def path(F, G, a, st, shift=0, lag=1):
    f = F[a]
    side, fin = side_of(F, G, a, st, shift, lag)
    ex = st[5]
    if ex in HOLD_K:
        g, cu, su, ent, run = L2.hold(f, side, HOLD_K[ex])
        return g, cu, su, ent, run, fin
    ok = (side != 0) & (f["atr"] > 0)
    s = np.where(ok, side, 1.0)
    px = LS.exit_px(f, s, ex)
    e, atr = f["o"], f["atr"]
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(ok, s * (px - e) / atr, 0.0)
        cu = np.where(ok, e / atr, 0.0)
        su = np.where(ok & (s > 0), e / atr, 0.0)
    run = np.where(ok, np.arange(len(ok)), -1)
    return np.nan_to_num(g), np.nan_to_num(cu), np.nan_to_num(su), ok, run, fin


r_of, month, stab = L2.r_of, L2.month, LS.stab


def walk(B, V, K):
    """毎年1月に選び直す（2021年1月から）。順位がそろっている月だけで数え、6か月以上・6割以上の月で取引・平均プラスから安定度順に K 個。"""
    out, picks = np.full(NM, np.nan), {}
    for b in range(T0, M1, 12):
        tr, vm = B[:, A0:b], V[:, A0:b]
        nv = vm.sum(axis=1)
        with np.errstate(all="ignore"):
            act = ((tr != 0) & vm).sum(axis=1) / nv
            m = np.where(vm, tr, 0.0).sum(axis=1) / nv
            sd = np.sqrt(np.where(vm, (tr - m[:, None]) ** 2, 0.0).sum(axis=1) / nv)
            sc = np.where(sd > 0, m / sd * np.sqrt(12), -np.inf)
        sc[(nv < 6) | ~(act >= 0.6) | ~(m > 0)] = -np.inf
        top = np.argsort(-sc)[:K]
        top = top[np.isfinite(sc[top])]
        picks[b] = top
        e = min(b + 12, M1)
        out[b:e] = B[top, b:e].mean(axis=0) if len(top) else 0.0
    return out[T0:M1], picks


def seed_shift(a, st, z, n):
    return int(np.random.default_rng(zlib.crc32(f"fr{a}{key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))


def collect(F, G, ST, lag=1, nulls=True):
    nS = len(ST)
    t0 = time.time()
    D = dict(real={cn: {a: np.zeros((nS, NM)) for a in COINS} for cn in COSTS},
             dbl={cn: {a: np.zeros((nS, NM)) for a in COINS} for cn in COSTS},
             nul={cn: {a: np.zeros((4, nS, NM)) for a in COINS} for cn in COSTS},
             cnt={a: np.zeros((nS, NM)) for a in COINS}, V={a: np.zeros((nS, NM), bool) for a in COINS})
    for a in COINS:
        for i, st in enumerate(ST):
            p = path(F, G, a, st, 0, lag)
            D["V"][a][i] = month(F, a, p[5].astype(float)) > 0
            D["cnt"][a][i] = month(F, a, p[3].astype(float))
            for cn, cost in COSTS.items():
                D["real"][cn][a][i] = month(F, a, r_of(p, cost[a]) * 0.5)
                D["dbl"][cn][a][i] = month(F, a, r_of(p, 2 * cost[a]) * 0.5)
            if not nulls:
                continue
            n = int(p[5].sum())
            for z in range(1, 5):
                pz = path(F, G, a, st, seed_shift(a, st, z, n), lag)
                for cn, cost in COSTS.items():
                    D["nul"][cn][a][z - 1, i] = month(F, a, r_of(pz, cost[a]) * 0.5)
        print(a, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    return D


def ref_months():
    """比べる相手：ランキングの見た値の★（月の損益）・一位・ロング比率の LSH-ETH-1。"""
    CS, top1 = LS.star_months()
    M = pd.read_csv(os.path.join(RK.OUT, "months.csv"), index_col=0)
    return CS, top1, M["LSH-ETH-1|見た値"].to_numpy()


def evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap, lsh, nulls=True):
    coins = SETS[sn]
    R = sum(D["real"][cn][a][gi] for a in coins)
    N = sum(D["cnt"][a][gi] for a in coins)
    R2 = sum(D["dbl"][cn][a][gi] for a in coins)
    NZ = sum(D["nul"][cn][a][:, gi] for a in coins)
    VV = np.any([D["V"][a][gi] for a in coins], axis=0)
    rng = np.random.default_rng(zlib.crc32(f"fr{gname}{cn}{sn}{K}".encode()))
    x, pk = walk(R, VV, K)
    x2 = np.full(len(x), np.nan)
    for b, top in pk.items():
        e = min(b + 12, M1)
        x2[b - T0:e - T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
    nl = []
    for _ in range(NNULL if nulls else 0):
        zc = rng.integers(0, 4, len(gi))
        nl.append(stab(walk(NZ[zc, np.arange(len(gi))], VV, K)[0]))
    nl = np.array(nl) if nl else np.array([np.nan])
    w = x[W0 - T0:]
    cc = [float(np.corrcoef(w, CS[c].to_numpy())[0, 1]) for c in CS.columns]
    t1, t2 = CS[f"{top1}|見た値"].to_numpy(), CS[f"{cheap}|見た値"].to_numpy()
    tc = np.mean([N[top, b:min(b + 12, M1)].sum() / ((min(b + 12, M1) - b) / 12) for b, top in pk.items()])
    eq = np.cumsum(x)
    yr = {f"{2021 + i}年": float(np.sum(x[12 * i:12 * i + 12])) for i in range(6)}
    row = dict(組=gname, コスト=cn, 銘柄=sn, 選ぶ数=K, 安定度_2021年から=stab(x), **{"2021-2023": stab(x[:36]), "2024-2026": stab(x[36:])},
               安定度_2023年から=stab(x[Y23 - T0:]), 安定度_2023年6月から=stab(w), コスト2倍=stab(x2), コスト2倍_2023年6月から=stab(x2[W0 - T0:]),
               年=float(np.mean(x) * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()), **yr,
               ニセの平均=float(np.nanmean(nl)), ニセの95点=float(np.nanquantile(nl, 0.95)) if nulls else np.nan,
               ニセが本物以上=int((nl >= stab(x)).sum()), 年の取引回数=float(tc),
               星との相関_平均=float(np.mean(cc)), 星との相関_最小=float(np.min(cc)), 星との相関_最大=float(np.max(cc)),
               ロング比率との相関=float(np.corrcoef(w, lsh)[0, 1]),
               一位との相関=float(np.corrcoef(w, t1)[0, 1]), 一位だけ=stab(t1), 一位に25パーセント=stab(0.75 * t1 + 0.25 * w),
               一位と半分ずつ=stab(0.5 * (t1 + w)), 安い星との相関=float(np.corrcoef(w, t2)[0, 1]), 安い星だけ=stab(t2),
               安い星に25パーセント=stab(0.75 * t2 + 0.25 * w), 安い星と半分ずつ=stab(0.5 * (t2 + w)),
               始める資金=max(yen[a] for a in coins) * K / RK.RISK)
    ok = (row["安定度_2021年から"] >= 1.0 and row["安定度_2021年から"] > row["ニセの95点"] and row["2021-2023"] >= 0.5
          and row["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5)
    row["判定"] = "★相当（参考）" if ok else "×"
    picks = [dict(組=gname, コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=j + 1, 設定=key(ST[gi[t]]))
             for b, top in pk.items() for j, t in enumerate(top)]
    return row, x, picks, ({b: gi[top] for b, top in pk.items()}, row)


def prep(cache):
    F, G = load(cache)
    ST = settings()
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in COINS}
    CS, top1, lsh = ref_months()
    return F, G, ST, yen, CS, top1, "RB2-ETH-1", lsh


COLS = ["組", "コスト", "銘柄", "選ぶ数", "安定度_2021年から", "2021-2023", "2024-2026", "安定度_2023年から", "安定度_2023年6月から", "コスト2倍",
        "ニセの95点", "ニセが本物以上", "年の取引回数", "星との相関_平均", "ロング比率との相関", "安い星に25パーセント", "始める資金", "判定"]


def check(cache):
    F, G = load(cache)
    for a in COINS:
        x = G[(1, a)].dropna()
        print(a, "1日の値（%）：年ごとの平均", {y: round(float(v * 100), 3) for y, v in x.groupby(x.index.year).mean().items()},
              "0.03%ちょうどの日の割合", round(float((x.round(8) == 0.0003).mean()), 2))
        for n in NS_:
            r = LS.ranks(G[(1, a)], F[a]["idx"], n, 1)
            ok = np.isfinite(r)
            hi, lo = (r >= 0.8) & ok, (r <= 0.2) & ok
            print(f"  {n}日：順位が出始める日 {str(F[a]['idx'][ok].min())[:10]}・上から2割の日 {hi.sum() / ok.sum():.2f}・下から2割の日 {lo.sum() / ok.sum():.2f}")
    print("遅れの確かめ：2024年3月4日の注文に使う値＝3月3日（UTC）の3回分の合計か")
    f = pd.read_csv(os.path.join(cache, "ETH_funding.csv"), parse_dates=["time"]).set_index("time")["rate"]
    want = f["2024-03-03 00:00":"2024-03-03 23:59"].sum()
    i = int(np.flatnonzero(F["ETH"]["idx"] == pd.Timestamp("2024-03-04"))[0])
    r = G[(1, "ETH")].rolling(180, min_periods=90).rank(pct=True)
    print("  合計", round(float(want), 6), "G の値", round(float(G[(1, "ETH")].loc["2024-03-03"]), 6),
          "順位（直接）", round(float(r.loc["2024-03-03"]), 4), "順位（ranks）", round(float(LS.ranks(G[(1, "ETH")], F["ETH"]["idx"], 180, 1)[i]), 4))
    ST = settings()
    print("設定の数", len(ST), {g: sum(fn(st) for st in ST) for g, fn in GROUPS.items()})


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F, G, ST, yen, CS, top1, cheap, lsh = prep(cache)
    D = collect(F, G, ST)
    rows, picks, months, store = [], [], {}, {}
    for gname, fn in GROUPS.items():
        gi = np.array([i for i, st in enumerate(ST) if fn(st)])
        for cn in COSTS:
            for sn in SETS:
                for K in KS:
                    row, x, pk, sto = evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap, lsh)
                    rows.append(row)
                    months[(gname, cn, sn, K)] = x
                    picks += pk
                    store[(gname, cn, sn, K)] = sto
        print(gname, "おわり", flush=True)
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame({f"{g}|{c}|{s}|上位{k}": v for (g, c, s, k), v in months.items()},
                 index=pd.period_range("2021-01", periods=M1 - T0, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "fr_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store, yen=yen), f)
    # 設定ごとの成績（選び直しをしない、見た値・ETH だけ・2021年1月から）：どの形がそもそも効くかの目安
    ref = []
    for i, st in enumerate(ST):
        x = D["real"]["見た値"]["ETH"][i, T0:M1]
        ref.append(dict(設定=key(st), 安定度_2021年から=stab(x), **{"2021-2023": stab(x[:36]), "2024-2026": stab(x[36:])},
                        年=float(x.mean() * 12), 年の取引回数=float(D["cnt"]["ETH"][i, T0:M1].sum() / ((M1 - T0) / 12))))
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.set_option("display.width", 320)
    print(R_[COLS].round(2).to_string(index=False))


def trades(F, G, ST, pk, sn, cost, mult=1, daily=False, _pc={}):
    """選ばれた設定の取引の一覧（決済日・R・重み・銘柄）。続ける形は、持ち続けた日をまとめて1回の取引にする（年をまたぐ分は年で切る）。"""
    out = []
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        y1 = y0 + pd.DateOffset(years=1)
        for t in top:
            for a in SETS[sn]:
                if (a, t) not in _pc:
                    _pc[(a, t)] = path(F, G, a, ST[t])
                p = _pc[(a, t)]
                idx = F[a]["idx"]
                R = r_of(p, mult * cost[a])
                sel = np.asarray((p[4] >= 0) & (idx >= y0) & (idx < y1))
                d = pd.DataFrame(dict(d=idx[sel], R=R[sel], run=p[4][sel]))
                if not daily:
                    d = d.groupby("run").agg(d=("d", "max"), R=("R", "sum")).reset_index(drop=True)
                out.append(d.assign(w=1.0 / len(top), coin=a)[["d", "R", "w", "coin"]])
    return pd.concat(out, ignore_index=True)


def _txt(r):
    return (f"2021年1月から{r['安定度_2021年から']:.2f}（ニセの95%点{r['ニセの95点']:.2f}）・2021〜23年{r['2021-2023']:.2f}・"
            f"2024〜26年{r['2024-2026']:.2f}・コスト2倍{r['コスト2倍']:.2f}")


NAMES = {"前の形": ("FR", "資金調達率の順位で売り買い（上位{K}個を毎年選び直す）", "決済は翌朝9時か、損切り ATR×1・利確 ATR×2・翌朝9時から選ぶ。"),
         "続けるも": ("FRH", "資金調達率の順位で売り買い・合図が続く間は持つ（上位{K}個を毎年選び直す）",
                   "決済は翌朝9時・損切り ATR×1 と利確 ATR×2・合図が続く間は持ち続ける（損切りなし・ATR×1・ATR×2）から選ぶ。"
                   "持ち続ける形は、合図が消えるか逆になった日の9時に決済し、スプレッドは入る時だけ払う。")}


def rank_rows(cache, add=False):
    """ランキングと同じ形の数字。FR-*（前の形）と FRH-*（続けるも選べる形）。add なら entries.csv・months.csv に足す。"""
    F, G = load(cache)
    ST = settings()
    with open(os.path.join(RK.tmp(cache), "fr_run.pkl"), "rb") as f:
        d = pickle.load(f)
    rows, months = [], {}
    for (g, cn, sn, K), (pk, r) in d["store"].items():
        cost = COSTS[cn]
        tr, tr2 = trades(F, G, ST, pk, sn, cost), trades(F, G, ST, pk, sn, cost, 2)
        pre, nm, ex = NAMES[g]
        txt = _txt(r)
        meta = dict(id=f"{pre}-{SID[sn][0]}-{K}", 名前=nm.format(K=K), なかま="建玉の偏り", 銘柄=SID[sn][1], 時間足="日足",
                    選び方="毎年1月に、2020年1月からの成績で選び直す（資金調達率は前の日（UTC）の値。順位がそろった月だけで数える）", 種類="正直",
                    メモ=("Binance 先物の資金調達率（1日の合計か7日の平均）が、過去180・365日の上から q なら売り・下から q なら買い（順張りも選べる）。"
                         f"9時に成行。{ex}データが2020年からなので2019年からの★の確かめはできない。"
                         f"同じ線を2021年からに当てはめると{r['判定']}（{txt}）。"), 追加日="2026-12-13")
        er, em = RK.entry(meta, cn, tr, tr2, None, r["始める資金"])
        er["★の確かめ"] = "2019年からの確かめはできない（データが2020年から）。参考：" + txt
        rows.append(er)
        months[(meta["id"], cn)] = em
    R_ = pd.DataFrame(rows)
    R_.to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R_[["id", "コスト", "安定度", "前半", "後半", "PF", "年の取引回数", "勝率", "最大の落ち込み", "年", "コスト2倍", "必要な資金"]].round(2).to_string(index=False))
    if add:
        RK.add_entries(rows, months)
        print("ランキングに足した", len(rows))


def record(cache):
    """results.csv に3行（見た値・上位1個：続けるもの ETH だけ・BTCとETH・ETHとSOL）。"""
    from registry import metrics_row, record as rec
    F, G = load(cache)
    ST = settings()
    with open(os.path.join(RK.tmp(cache), "fr_run.pkl"), "rb") as f:
        d = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%・SOL {100 * c['SOL']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for sn in SETS:
        pk, r = d["store"][("続けるも", "見た値", sn, 1)]
        T = trades(F, G, ST, pk, sn, COSTS["見た値"], daily=True)
        n_tr = len(trades(F, G, ST, pk, sn, COSTS["見た値"]))
        end = pd.to_datetime(T.d).max().normalize()
        dl = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d).dt.normalize()).sum()
              .reindex(pd.date_range("2021-01-01", end, freq="D"), fill_value=0.0))
        tpy = n_tr / ((end - pd.Timestamp("2021-01-01")).days / 365.25)
        memo = ("Binance 先物の資金調達率（前の日の合計か7日の平均）が、過去180・365日の上から q なら売り・下から q なら買い（順張りも選べる）。"
                "9時に成行。決済は翌朝9時・損切り ATR×1 と利確 ATR×2・合図が続く間は持ち続ける（損切りなし・ATR×1・ATR×2）から、"
                "毎年1月に2020年1月からの成績で上位1個を選び直す（240通りから、順位がそろった月だけで数える）。"
                f"月の安定度：2021年から {r['安定度_2021年から']:.2f}・2021〜23年 {r['2021-2023']:.2f}・2024〜26年 {r['2024-2026']:.2f}・"
                f"2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回の95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。"
                f"コスト2倍で{r['コスト2倍']:.2f}。仮想通貨の★との月の相関は平均{r['星との相関_平均']:.2f}、ロング比率（LSH-ETH-1）とは{r['ロング比率との相関']:.2f}。"
                f"データが2020年からなので2019年からの★の確かめはできない（同じ線を2021年からに当てはめると{r['判定']}）。")
        rec(グループ="資金調達率", 計画ID="FR", 名前=f"資金調達率の順位で売り買い・合図が続く間は持つ・毎年選び直す（{sn}・上位1個・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）",
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を持った晩ごと）",
            **{"1回の量": "選んだ1個、1銘柄ごとに入った日の ATR1本分＝資金の0.5%"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(sn, {k_: m[k_] for k_ in ("期間", "年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "rank": rank_rows, "rank_add": lambda c: rank_rows(c, True),
     "record": record}[sys.argv[2]](sys.argv[1])
