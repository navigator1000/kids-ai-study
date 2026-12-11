#!/usr/bin/env python3
"""値幅ブレイク（日足・日本時間9時区切り）を、毎年その時点までのデータだけで設定を選び直して確かめ、12個・チャートの手法と比べる。
結果は project/research/better12.md・better12/。

決まり（流す前に決めたもの）
  設定：k（前の日の値幅の何倍に逆指値）8通り × 向きの条件（なし・始値が n日平均の上（買い）/下（売り）、n=3・5・10・20・50）6通り
        × 買い/売り × 値動きの条件（なし・静かな日・荒い日。ATR÷始値が過去1年の中央値以下/より上）3通り＝288通り。
  入り：9時の始値±k×前の日の値幅に逆指値。届いたら入り、翌朝9時（日足の終値）で決済。損切りなし。
  1R＝前の日までのATR(14)。1回の量は1R＝資金の0.5%（選んだ数で割る）。
  コスト：往復コスト×入った値段÷ATR。買いはスワップ年30%を1晩分。3通り（想定・中間・見た値）。
  選び直し：wf_lab と同じ（毎年1月に、2018年1月〜前の年の12月の月ごとの成績で、6割以上の月で取引があり平均がプラスのものから、
            安定度の高い順に K 個。K＝1・3・5・10）。2019年1月〜2026年11月。
  銘柄の組：ETH だけ・BTC と ETH・3銘柄（同じ設定を銘柄の数だけ足す）。
  ニセ：入る日を時間方向にずらした4通りから設定ごとにでたらめに1つ選び（始値で入って終値で出る）、同じ選び直しを200回。
  ★：前回と同じ4つ（2019〜2026年の安定度1.0以上・ニセの95%点より上・2021〜23年と2024〜26年がどちらも0.5以上・コスト2倍で0.5以上）。
  12個より良いか：2023年6月〜2026年11月の、その時点までのデータで選んだ安定度を、同じコストで比べる。
使い方: python3 -I project/tools/vb_lab.py <キャッシュ> run      値幅ブレイクの選び直し（3通りのコスト・3つの銘柄の組・ニセ200回）
        python3 -I project/tools/vb_lab.py <キャッシュ> chart    チャートの手法の選び直しを、中間のコストでも流す（spread_lab の続き）
        python3 -I project/tools/vb_lab.py <キャッシュ> table    12個・チャートの手法・値幅ブレイクを同じ月・同じコストで並べる
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wf_lab as WL  # noqa: E402

RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "better12")
KS_ = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2)
NS = (0, 3, 5, 10, 20, 50)
VOLS = ("なし", "静か", "荒い")
COINS = ("BTC", "ETH", "SOL")
COSTS = {"想定": dict(BTC=0.0005, ETH=0.0005, SOL=0.0010),
         "中間": dict(BTC=0.0010, ETH=0.0010, SOL=0.0030),
         "見た値": dict(BTC=0.00169, ETH=0.00169, SOL=0.00929)}
SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH"), "3銘柄": COINS}
SWAP = 30.0
NM = 120
KS = (1, 3, 5, 10)
W0 = 77          # 2023-06（月の番号は2017-01が0）
NNULL = 200


def load(cache, a):
    df = pd.read_csv(os.path.join(cache, f"{a}.csv"), index_col=0, parse_dates=True)
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df[~df.index.duplicated()].sort_index()
    return df[(df.index >= "2017-01-01") & (df.index < "2026-12-01")]


def feats(df):
    o, h, l, c = (df[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - pc), np.abs(l - pc)]), axis=0)
    atr = pd.Series(tr).rolling(14).mean().shift(1).to_numpy()
    atrp = atr / o
    return dict(o=o, h=h, l=l, c=c, atr=atr, rng=np.r_[np.nan, (h - l)[:-1]], atrp=atrp,
                med=pd.Series(atrp).rolling(365, min_periods=120).median().to_numpy(),
                ma={n: pd.Series(c).rolling(n).mean().shift(1).to_numpy() for n in NS if n},
                mi=((df.index.year - 2017) * 12 + df.index.month - 1).to_numpy(), idx=df.index)


def settings():
    return [(k, n, s, v) for k in KS_ for n in NS for s in (1, -1) for v in VOLS]


def key(st):
    k, n, s, v = st
    return f"k{k}|{'なし' if n == 0 else f'{n}日平均'}|{'買い' if s > 0 else '売り'}|{v}"


def rday(F, st, cost, shift=0):
    """1つの設定の毎日の R（コスト込み）と、入った日の印。shift≠0 はニセ（入る日をずらし、始値で入って終値で出る）。"""
    k, n, s, v = st
    o, h, l, c, atr, rng = F["o"], F["h"], F["l"], F["c"], F["atr"], F["rng"]
    with np.errstate(invalid="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(F["med"])
        if n:
            ok &= (o > F["ma"][n]) if s > 0 else (o < F["ma"][n])
        if v == "静か":
            ok &= F["atrp"] <= F["med"]
        elif v == "荒い":
            ok &= F["atrp"] > F["med"]
        trig = o + s * k * rng
        hit = ok & ((h >= trig) if s > 0 else (l <= trig))
        e = trig
        if shift:
            hit = np.roll(hit, shift) & (atr > 0)
            e = o
        R = np.where(hit, (s * (c - e) - cost * e - (SWAP / 36500 * e if s > 0 else 0.0)) / atr, 0.0)
    return np.nan_to_num(R), hit


def one(F, st, cost, shift=0):
    """1つの設定の月ごとの損益（%）と月ごとの回数。"""
    R, hit = rday(F, st, cost, shift)
    return np.bincount(F["mi"], weights=R * 0.5, minlength=NM)[:NM], np.bincount(F["mi"], weights=hit.astype(float), minlength=NM)[:NM]


def null_arr(F, a, ST, cost):
    """ニセ：設定ごとに、入る日をずらした4通り（4×設定×月）。"""
    n = len(F["o"])
    out = np.zeros((4, len(ST), NM))
    for z in range(1, 5):
        for i, st in enumerate(ST):
            sh = int(np.random.default_rng(zlib.crc32(f"{a}{key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))
            out[z - 1, i] = one(F, st, cost, sh)[0]
    return out


def stab(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(12)) if len(x) > 2 and x.std(ddof=1) > 0 else np.nan


def walk_cnt(pk, N, K):
    """選んだ設定の年の取引回数（それぞれの銘柄の回数の合計）。"""
    tot = []
    for b, top in pk.items():
        e = min(b + 12, WL.M1)
        tot.append(N[top, b:e].sum() / ((e - b) / 12) if len(top) else 0.0)
    return float(np.mean(tot))


def wf_rows(F, ST, costs):
    """コストごとに、毎年選び直す形の成績と★の確かめの数字（ニセ200回・コスト2倍）を出す。rank_lab からも使う。"""
    rows, picks, months = [], [], {}
    for cn, cost in costs.items():
        real = {a: [one(F[a], st, cost[a]) for st in ST] for a in COINS}
        dbl = {a: np.array([one(F[a], st, 2 * cost[a])[0] for st in ST]) for a in COINS}
        nul = {a: null_arr(F[a], a, ST, cost[a]) for a in COINS}
        for sn, coins in SETS.items():
            R = sum(np.array([m for m, _ in real[a]]) for a in coins)
            N = sum(np.array([n for _, n in real[a]]) for a in coins)
            R2 = sum(dbl[a] for a in coins)
            rng = np.random.default_rng(zlib.crc32(f"vb{cn}{sn}".encode()))
            NZ = [sum(nul[a] for a in coins)]
            for K in KS:
                x, pk = WL.walk(R, K)
                x2 = np.full(len(x), np.nan)
                for b, top in pk.items():
                    e = min(b + 12, WL.M1)
                    x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                nl = []
                for _ in range(NNULL):
                    zc = rng.integers(0, 4, len(ST))
                    xn, _ = WL.walk(NZ[0][zc, np.arange(len(ST))], K)
                    nl.append(WL._st(xn))
                nl = np.array(nl)
                r = WL._row(x)
                w = x[W0 - 24:]
                rows.append(dict(コスト=cn, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=stab(w), コスト2倍=WL._st(x2),
                                 ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                 年の取引回数=walk_cnt(pk, N, K)))
                months[(cn, sn, K)] = x
                if K == 3:
                    for b, top in pk.items():
                        for i, t in enumerate(top):
                            picks.append(dict(コスト=cn, 銘柄=sn, 年=2017 + b // 12, 順位=i + 1, 設定=key(ST[t])))
            allm = R[:, 24:WL.M1].mean(axis=0)
            rows.append(dict(コスト=cn, 銘柄=sn, 選ぶ数=0, **WL._row(allm), 安定度_2023年6月から=stab(allm[W0 - 24:])))
            a01 = ST.index((0.8, 5, 1, "なし")), ST.index((0.8, 5, -1, "なし"))
            fx = (R[a01[0]] + 0.5 * R[a01[1]])[24:WL.M1] if "SOL" not in coins else None
            if fx is not None:
                rows.append(dict(コスト=cn, 銘柄=sn, 選ぶ数=-1, **WL._row(fx), 安定度_2023年6月から=stab(fx[W0 - 24:])))
        print(cn, "おわり", flush=True)
    return rows, picks, months


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    F = {a: feats(load(cache, a)) for a in COINS}
    ST = settings()
    rows, picks, months = wf_rows(F, ST, COSTS)
    D = pd.DataFrame(rows)
    D["形"] = D["選ぶ数"].map(lambda k: "設定を全部同じ重み（選ばない）" if k == 0 else "A01そのまま（k0.8・5日平均・買い＋売り×0.5）" if k == -1 else f"毎年選び直す・上位{k}個")
    D.to_csv(os.path.join(OUT, "vb_wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "vb_picks.csv"), index=False)
    M = pd.DataFrame({f"{c}|{s}|上位{k}": v for (c, s, k), v in months.items()}, index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M"))
    M.to_csv(os.path.join(OUT, "vb_months.csv"))
    pd.set_option("display.width", 250)
    cols = ["コスト", "銘柄", "形", "安定度", "2019-2020", "2021-2023", "2024-2026", "年", "落ち込み", "プラスの年", "安定度_2023年6月から", "コスト2倍",
            "ニセの平均", "ニセの95点", "ニセが本物以上", "年の取引回数"]
    print(D[cols].round(2).to_string())


def chart(cache):
    """チャートの手法の選び直し（上位10個）を、中間のコスト（BTC・ETH 0.10%、SOL 0.30%）でも流す。"""
    import chart_lab as CL
    base = WL.OUT
    WL.OUT = os.path.join(base, "spread_mid")
    CL.COST.update(COSTS["中間"])
    WL.grid("1", "0")
    G, M = WL.load("grid")
    rows = []
    for sn, coins in SETS.items():
        k = G["sym"].isin(coins).to_numpy()
        g = WL.basket(G[k], M[k])
        z = g.index.get_level_values(1)
        x, _ = WL.walk(g.values[z == 0], 10)
        rows.append(dict(コスト="中間", 銘柄=sn, **WL._row(x), 安定度_2023年6月から=stab(x[W0 - 24:])))
    WL.OUT = base
    CL.COST.update(dict(BTC=0.0005, ETH=0.0005, SOL=0.0010))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "chart_mid.csv"), index=False)
    print(D.round(2).to_string())

def cand(F, cn, sn):
    ST = settings()
    return ST, sum(np.array([one(F[a], st, COSTS[cn][a])[0] for st in ST]) for a in SETS[sn])


def pick_now(R, K):
    """2018年1月〜2026年11月で、walk と同じ決まりで選ぶ（2027年に使う設定）。"""
    tr = R[:, WL.M0:WL.M1]
    sc = WL.stab_rows(tr)
    sc[((tr != 0).mean(axis=1) < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
    top = np.argsort(-sc)[:K]
    return top[np.isfinite(sc[top])], sc


def wf_daily(F, cn, sn, K):
    """毎年選び直す形の毎日の損益（資金に対する％）と、年の注文の数。"""
    ST, R = cand(F, cn, sn)
    _, pk = WL.walk(R, K)
    days = pd.date_range("2019-01-01", "2026-11-30", freq="D")
    tot, ntr = pd.Series(0.0, index=days), 0
    for b, top in pk.items():
        y0 = pd.Timestamp(2017 + b // 12, 1, 1)
        y1 = min(y0 + pd.DateOffset(years=1), pd.Timestamp("2026-12-01"))
        for t in top:
            for a in SETS[sn]:
                r, hit = rday(F[a], ST[t], COSTS[cn][a])
                m = (F[a]["idx"] >= y0) & (F[a]["idx"] < y1)
                tot = tot.add(pd.Series(r[m] * 0.5 / len(top), index=F[a]["idx"][m]).reindex(days, fill_value=0.0), fill_value=0.0)
                ntr += int(hit[m].sum())
    return tot, ntr / (len(days) / 365.25)


def table(cache):
    """12個・チャートの手法・値幅ブレイクを、2023年6月〜2026年11月の安定度（その時点までのデータで選んだもの）で並べる。2027年に使う設定も出す。"""
    V = pd.read_csv(os.path.join(OUT, "vb_wf.csv"))
    P12 = pd.read_csv(os.path.join(RES, "spread_check", "pf12_spread.csv"))
    CW = pd.read_csv(os.path.join(RES, "spread_check", "wf_spread.csv"))
    CM = pd.read_csv(os.path.join(OUT, "chart_mid.csv"))
    def p12(e, s_):
        r = P12[(P12["ETHの往復%"].round(3) == e) & (P12["SOLの往復%"].round(3) == s_)]
        return float(r["選び直す12個の作り方の安定度"].iloc[0])
    def vb(cn, sn, K):
        r = V[(V["コスト"] == cn) & (V["銘柄"] == sn) & (V["選ぶ数"] == K)].iloc[0]
        return float(r["安定度_2023年6月から"])
    cw = {("想定", s_): float(CW[(CW["スプレッド"].str.startswith("想定")) & (CW["銘柄"] == s_)]["安定度_2023年6月から"].iloc[0]) for s_ in ("3銘柄", "BTCとETH", "ETHだけ")}
    cw.update({("見た値", s_): float(CW[(CW["スプレッド"].str.contains("BTC も|BTCもETHと|ETHと同じ割合")) & (CW["銘柄"] == s_)]["安定度_2023年6月から"].iloc[0]) for s_ in ("3銘柄", "BTCとETH", "ETHだけ")})
    cw.update({("中間", s_): float(CM[CM["銘柄"] == s_]["安定度_2023年6月から"].iloc[0]) for s_ in ("3銘柄", "BTCとETH", "ETHだけ")})
    rows = []
    for cn, (e, s_) in {"想定": (0.05, 0.1), "中間": (0.1, 0.3), "見た値": (0.169, 0.929)}.items():
        rows.append(dict(コスト=cn, **{"12個の作り方を選び直す（ETH・SOL）": p12(e, s_),
                                       "チャートの手法を毎年選び直す・上位10個（3銘柄）": cw[(cn, "3銘柄")],
                                       "チャートの手法を毎年選び直す・上位10個（ETHだけ）": cw[(cn, "ETHだけ")],
                                       "値幅ブレイクを毎年選び直す・上位3個（ETHだけ）": vb(cn, "ETHだけ", 3),
                                       "値幅ブレイクを毎年選び直す・上位10個（BTCとETH）": vb(cn, "BTCとETH", 10)}))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).T.to_string())
    F = {a: feats(load(cache, a)) for a in COINS}
    out = []
    for cn in COSTS:
        for sn, K in (("ETHだけ", 3), ("BTCとETH", 10)):
            ST, R = cand(F, cn, sn)
            top, sc = pick_now(R, K)
            for i, t in enumerate(top):
                out.append(dict(コスト=cn, 銘柄=sn, 順位=i + 1, 設定=key(ST[t]), 学びの安定度=round(float(sc[t]), 2)))
    N = pd.DataFrame(out)
    N.to_csv(os.path.join(OUT, "picks_2027.csv"), index=False)
    print(N[N["銘柄"] == "ETHだけ"].to_string())


def record_rows(cache):
    from registry import metrics_row, record
    F = {a: feats(load(cache, a)) for a in COINS}
    V = pd.read_csv(os.path.join(OUT, "vb_wf.csv"))
    grp, pid = "12個より良いものを探す", "BT"
    ctxt = {"想定": "往復 BTC・ETH 0.05%・SOL 0.10%", "中間": "往復 BTC・ETH 0.10%・SOL 0.30%", "見た値": "往復 BTC・ETH 0.169%・SOL 0.929%（ETH・SOL は本人がアプリで見た値、BTC は ETH と同じ割合と仮定）"}
    for cn, sn, K in (("想定", "ETHだけ", 3), ("見た値", "ETHだけ", 3), ("想定", "BTCとETH", 10), ("見た値", "BTCとETH", 10)):
        dl, tpy = wf_daily(F, cn, sn, K)
        r = V[(V["コスト"] == cn) & (V["銘柄"] == sn) & (V["選ぶ数"] == K)].iloc[0]
        memo = (f"毎日9時（日本時間）に、始値±k×前の日の値幅へ逆指値、翌朝9時に決済。288通り（k8・向きの条件6・買い売り・値動きの条件3）から、"
                f"毎年1月に前の年までの月ごとの成績で安定度の高い順に{K}個を選ぶ。月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・"
                f"2024〜2026 {r['2024-2026']:.2f}・2023年6月から {r['安定度_2023年6月から']:.2f}。入る日をずらしたニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。")
        record(グループ=grp, 計画ID=pid, 名前=f"値幅ブレイクを毎年選び直す（{sn}・上位{K}個・{cn}のコスト）", 銘柄=sn.replace("だけ", ""),
               時間足="日足（日本時間9時区切り）", コストの前提=f"Vantage CFD（{ctxt[cn]}、買いはスワップ年30%を1晩分）",
               **{"1回の量": f"選んだ{K}個を同じ重み（1個あたり、1銘柄ごとにATR1本分＝資金の0.5%÷{K}）"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(cn, sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"run": run, "chart": chart, "table": table, "record_rows": record_rows}[sys.argv[2]](sys.argv[1])
