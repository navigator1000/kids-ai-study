#!/usr/bin/env python3
"""値幅ブレイクを週の足で回す（2026-12-12）。

ねらい：仮想通貨の★は、ほとんどが日足の値幅ブレイクの回し方の違いで、月の損益の相関が平均0.83。
数日〜1週間の動きを取る形なら、毎日の形と違う動きをするかもしれない。注文も週1回で済む。

決まり（流す前に決めたもの）
  週：月曜の日本時間9時（UTC の0時）に始まり、翌週の月曜9時に終わる。Binance の日足（UTC の1日）を7日ずつまとめる。7日そろった週だけ使う。
  設定：vb_lab と同じ形の288通り。k 8通り（0.3〜1.2）× 向きの条件（なし・始値が n週平均の上（買い）/下（売り）、n=3・5・10・20・50）
        × 買い/売り × 値動きの条件（なし・静か・荒い。ATR÷始値が過去52週の中央値以下/より上）。
  入り：週の始値±k×前の週の値幅に逆指値（1週間有効）。届いたら入り、その週の終わり（翌週の月曜9時）で決済。損切りなし。
        どの日に届いたかは日足の高値・安値で決める（その日の中の順番はわからないので、届いた日に逆指値の値段で入る）。
  1R＝前の週までの ATR(14週)。量は1R＝資金の0.5%（選んだ数で割る）。
  コスト：rank_lab と同じ見た値（本人がアプリで見たスプレッドの平均）と想定。買いはスワップ年30%を、入った日から週の終わりまでの晩の数だけ。
  選び直し：wf_lab と同じ（毎年1月に、2018年1月〜前の年の12月の月ごとの成績で、6割以上の月で取引があり平均がプラスのものから、
            安定度の高い順に K 個。K＝1・3・5・10）。月は週の始まりの日で数える。
  銘柄の組：ETH だけ・BTC と ETH・3銘柄（BTC・ETH・SOL。週の足では SOL のコストが ATR に比べて小さくなるので入れる）。
  ニセ：入る週をずらした4通り（週の始値で入って週の終わりに出る。買いは7晩分のスワップ）から設定ごとにでたらめに1つ選び、同じ選び直しを200回。
  ★：今までと同じ（2019年からの安定度1.0以上・ニセの95%点より上・2021〜23年と2024〜26年がどちらも0.5以上・コスト2倍で0.5以上）。
  違う動きか：2023年6月〜2026年11月の月の損益で、ランキングの見た値の★との相関を出す。毎日の形（今の1位など）と半分ずつ足した時も見る。

使い方：python3 -I project/tools/wk_lab.py <キャッシュ> check|run|record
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

OUT = os.path.join(HERE, "..", "research", "weekly")
COINS = ("BTC", "ETH", "SOL")
SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH"), "3銘柄": COINS}
SID = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH"), "3銘柄": ("3C", "BTC・ETH・SOL")}
COSTS = {"見た値": RK.COST["見た値"], "想定": RK.COST["想定"]}
KS = (1, 3, 5, 10)
NNULL = 200
SWAP = 30.0
NM = VB.NM


def weekly(cache, a):
    """日足を月曜始まりの週にまとめる。戻り値：週の4本値（日付は週の始まりの月曜）と、週の中の日ごとの高値・安値（週×7）。"""
    df = VB.load(cache, a)
    wk = df.index.to_period("W-SUN")
    n = pd.Series(1, index=wk).groupby(level=0).size()
    full = n[n == 7].index
    d = df[wk.isin(full)]
    H = d["high"].to_numpy(float).reshape(-1, 7)
    L = d["low"].to_numpy(float).reshape(-1, 7)
    O = d["open"].to_numpy(float).reshape(-1, 7)
    C = d["close"].to_numpy(float).reshape(-1, 7)
    W = pd.DataFrame(dict(open=O[:, 0], high=H.max(axis=1), low=L.min(axis=1), close=C[:, 6]),
                     index=pd.DatetimeIndex(d.index[::7]))
    assert (W.index.dayofweek == 0).all()
    return W, H, L


def feats(W, H, L):
    o, h, l, c = (W[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    atrp = atr / o
    return dict(o=o, h=h, l=l, c=c, H=H, L=L, atr=atr, rng=np.r_[np.nan, (h - l)[:-1]], atrp=atrp,
                med=pd.Series(atrp).rolling(52, min_periods=17).median().to_numpy(),
                ma={n: pd.Series(c).rolling(n).mean().shift(1).to_numpy() for n in VB.NS if n},
                mi=((W.index.year - 2017) * 12 + W.index.month - 1).to_numpy(), idx=W.index)


def rweek(F, st, cost, shift=0):
    """1つの設定の週ごとの R（コスト込み）と、入った週の印。shift≠0 はニセ（入る週をずらし、週の始値で入って週の終わりに出る）。"""
    k, n, s, v = st
    o, c, atr, rng = F["o"], F["c"], F["atr"], F["rng"]
    with np.errstate(invalid="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(F["med"])
        if n:
            ok &= (o > F["ma"][n]) if s > 0 else (o < F["ma"][n])
        if v == "静か":
            ok &= F["atrp"] <= F["med"]
        elif v == "荒い":
            ok &= F["atrp"] > F["med"]
        trig = o + s * k * rng
        reach = (F["H"] >= trig[:, None]) if s > 0 else (F["L"] <= trig[:, None])
        got = reach.any(axis=1)
        j = np.where(got, reach.argmax(axis=1), 7)
        hit = ok & got
        e, nights = trig, 7 - j
        if shift:
            hit = np.roll(hit, shift) & (atr > 0)
            e, nights = o, np.full(len(o), 7)
        sw = SWAP / 36500 * nights * e if s > 0 else 0.0
        R = np.where(hit, (s * (c - e) - cost * e - sw) / atr, 0.0)
    return np.nan_to_num(R), hit, j


def one(F, st, cost, shift=0):
    R, hit, _ = rweek(F, st, cost, shift)
    return (np.bincount(F["mi"], weights=R * 0.5, minlength=NM)[:NM],
            np.bincount(F["mi"], weights=hit.astype(float), minlength=NM)[:NM])


def null_arr(F, a, ST, cost):
    n = len(F["o"])
    out = np.zeros((4, len(ST), NM))
    for z in range(1, 5):
        for i, st in enumerate(ST):
            sh = int(np.random.default_rng(zlib.crc32(f"wk{a}{VB.key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))
            out[z - 1, i] = one(F, st, cost, sh)[0]
    return out


def load_all(cache):
    F = {}
    for a in COINS:
        W, H, L = weekly(cache, a)
        F[a] = feats(W, H, L)
    return F


def check(cache):
    """週の足の作り方の確かめと、届いた曜日の割合（k0.5・なし・買い／売り）。"""
    for a in COINS:
        W, H, L = weekly(cache, a)
        d = VB.load(cache, a)
        x = W.index[len(W) // 2]
        dd = d.loc[x:x + pd.Timedelta(days=6)]
        print(a, "週", len(W), W.index[0].date(), "〜", W.index[-1].date(), "例", x.date(),
              "一致", bool(np.isclose(W.loc[x, "open"], dd["open"].iloc[0]) and np.isclose(W.loc[x, "high"], dd["high"].max())
                          and np.isclose(W.loc[x, "low"], dd["low"].min()) and np.isclose(W.loc[x, "close"], dd["close"].iloc[-1])), flush=True)
        F = feats(W, H, L)
        for s in (1, -1):
            _, hit, j = rweek(F, (0.5, 0, s, "なし"), 0.0)
            print("  ", "買い" if s > 0 else "売り", "入った週", int(hit.sum()), "曜日の割合（月〜日）",
                  np.round(np.bincount(j[hit], minlength=7) / max(hit.sum(), 1), 2).tolist())


def star_corr():
    M = pd.read_csv(os.path.join(RK.OUT, "months.csv"), index_col=0)
    E = pd.read_csv(os.path.join(RK.OUT, "entries.csv"))
    ids = E[(E["コスト"] == "見た値") & (E["★"].astype(str) == "True")]["id"].tolist()
    return M[[f"{i}|見た値" for i in ids]], E


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F = load_all(cache)
    ST = VB.settings()
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in COINS}
    CS, E = star_corr()
    top1 = E[(E["コスト"] == "見た値") & (E["★"].astype(str) == "True")].sort_values("安定度", ascending=False)["id"].iloc[0]
    rows, picks, months, rank_rows, rank_months, trades = [], [], {}, [], {}, {}
    for cn, cost in COSTS.items():
        t0 = time.time()
        real = {a: [one(F[a], st, cost[a]) for st in ST] for a in COINS}
        dbl = {a: np.array([one(F[a], st, 2 * cost[a])[0] for st in ST]) for a in COINS}
        nul = {a: null_arr(F[a], a, ST, cost[a]) for a in COINS}
        memo = {}
        for sn, coins in SETS.items():
            R = sum(np.array([m for m, _ in real[a]]) for a in coins)
            N = sum(np.array([n for _, n in real[a]]) for a in coins)
            R2 = sum(dbl[a] for a in coins)
            NZ = sum(nul[a] for a in coins)
            rng = np.random.default_rng(zlib.crc32(f"wk{cn}{sn}".encode()))
            for K in KS:
                x, pk = WL.walk(R, K)
                x2 = np.full(len(x), np.nan)
                for b, top in pk.items():
                    e = min(b + 12, WL.M1)
                    x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                nl = []
                for _ in range(NNULL):
                    zc = rng.integers(0, 4, len(ST))
                    nl.append(WL._st(WL.walk(NZ[zc, np.arange(len(ST))], K)[0]))
                nl = np.array(nl)
                r = WL._row(x)
                w = x[VB.W0 - 24:]
                cc = [float(np.corrcoef(w, CS[c].to_numpy())[0, 1]) for c in CS.columns]
                t1 = CS[f"{top1}|見た値"].to_numpy() if f"{top1}|見た値" in CS.columns else np.full(len(w), np.nan)
                mix = 0.5 * (w + t1)
                row = dict(コスト=cn, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(w), コスト2倍=WL._st(x2),
                           ニセの平均=float(np.nanmean(nl)), ニセの95点=float(np.nanquantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                           年の取引回数=VB.walk_cnt(pk, N, K), 星との相関_平均=float(np.mean(cc)), 星との相関_最小=float(np.min(cc)),
                           星との相関_最大=float(np.max(cc)), 一位との相関=float(np.corrcoef(w, t1)[0, 1]),
                           一位と半分ずつ_2023年6月から=VB.stab(mix), 一位だけ_2023年6月から=VB.stab(t1))
                rows.append(row)
                months[(cn, sn, K)] = x
                for b, top in pk.items():
                    for i, t in enumerate(top):
                        picks.append(dict(コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=i + 1, 設定=VB.key(ST[t])))
                # ランキング用の取引の一覧（d＝週の始まりの日）
                parts = {1: [], 2: []}
                for b, top in pk.items():
                    y0 = pd.Timestamp(2017 + b // 12, 1, 1)
                    y1 = y0 + pd.DateOffset(years=1)
                    for t in top:
                        for a in coins:
                            idx = F[a]["idx"]
                            for mult in (1, 2):
                                if (t, a, mult) not in memo:
                                    memo[(t, a, mult)] = rweek(F[a], ST[t], mult * cost[a])
                                rr, hit, _ = memo[(t, a, mult)]
                                sel = np.asarray(hit & (idx >= y0) & (idx < y1))
                                parts[mult].append(pd.DataFrame(dict(d=idx[sel], R=rr[sel], w=1.0 / len(top), coin=a)))
                tr, tr2 = (pd.concat(parts[k], ignore_index=True) for k in (1, 2))
                chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
                meta = dict(id=f"WK-{SID[sn][0]}-{K}", 名前=f"値幅ブレイク・週の足（上位{K}個を毎年選び直す）", なかま="値幅ブレイク",
                            銘柄=SID[sn][1], 時間足="週足（月曜9時）", 選び方="毎年1月に、前の月までの成績で選び直す", 種類="正直",
                            メモ="週の始値から前の週の値幅×k だけ動いたら入り、その週の終わり（翌週の月曜9時）に決済", 追加日="2026-12-12")
                er, em = RK.entry(meta, cn, tr, tr2, chk, max(yen[a] for a in coins) * K / RK.RISK)
                rank_rows.append(er)
                rank_months[(meta["id"], cn)] = em
                trades[(cn, sn, K)] = (tr, row)
        print(cn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame({f"{c}|{s}|上位{k}": v for (c, s, k), v in months.items()},
                 index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    pd.DataFrame(rank_rows).to_csv(os.path.join(OUT, "rank_rows.csv"), index=False)
    with open(os.path.join(RK.tmp(cache), "wk_run.pkl"), "wb") as f:
        pickle.dump(dict(rank_rows=rank_rows, rank_months=rank_months, trades=trades, yen=yen, top1=top1), f)
    pd.set_option("display.width", 300)
    cols = ["コスト", "銘柄", "選ぶ数", "安定度", "2021-2023", "2024-2026", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "ニセが本物以上",
            "年の取引回数", "星との相関_平均", "星との相関_最小", "星との相関_最大", "一位との相関", "一位と半分ずつ_2023年6月から", "一位だけ_2023年6月から"]
    print(D[cols].round(2).to_string(index=False))
    R_ = pd.DataFrame(rank_rows)
    print(R_[["id", "コスト", "安定度", "PF", "年の取引回数", "最大の落ち込み", "年", "★", "必要な資金"]].round(2).to_string(index=False))


def record(cache):
    """results.csv に4行（見た値：ETH だけの上位1・3個、BTCとETH の上位1個、3銘柄の上位5個）。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "wk_run.pkl"), "rb") as f:
        d = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%・SOL {100 * c['SOL']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for sn, K in (("ETHだけ", 1), ("ETHだけ", 3), ("BTCとETH", 1), ("3銘柄", 5)):
        tr, r = d["trades"][("見た値", sn, K)]
        T = tr[pd.to_datetime(tr.d) >= pd.Timestamp("2019-01-01")]
        dl = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum()
              .reindex(pd.date_range("2019-01-01", "2026-11-15", freq="D"), fill_value=0.0))
        tpy = len(T) / ((pd.Timestamp("2026-11-15") - pd.Timestamp("2019-01-01")).days / 365.25)
        memo = (f"値幅ブレイクを週の足（月曜の日本時間9時に始まる週）で回す。週の始値±k×前の週の値幅へ逆指値（1週間有効）、その週の終わり（翌週の月曜9時）で決済。"
                f"毎年1月に前の年までの成績で上位{K}個を選び直す。月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・"
                f"2024〜2026 {r['2024-2026']:.2f}・2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。仮想通貨の★との月の相関は平均{r['星との相関_平均']:.2f}"
                f"（{r['星との相関_最小']:.2f}〜{r['星との相関_最大']:.2f}）。★なし（2019年からが1.0に届かない）。")
        rec(グループ="週の足の値幅ブレイク", 計画ID="WK", 名前=f"値幅ブレイク・週の足を毎年選び直す（{sn}・上位{K}個・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="週足（月曜の日本時間9時の区切り）",
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を入った日から週の終わりまでの晩の数だけ）",
            **{"1回の量": f"上位{K}個、1個あたり1銘柄ごとに週の ATR1本分＝資金の0.5%÷{K}"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "run": run, "record": record}[sys.argv[2]](sys.argv[1])
