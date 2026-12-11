#!/usr/bin/env python3
"""12個の作り方を、その時点までのデータだけで選び直して確かめ、毎年選び直す形（wf_lab）と同じ月で比べる。
結果は project/research/pf12_vs_wf.md・pf12_vs_wf/。

決まり（流す前に決めたもの）
  12個の作り方：pf_search の基準3（前半・後半ともPF1.5以上・回数の下限・倍のコストでPF1.3以上・もう一方の銘柄でもPF1.3以上）で
    通ったものを、選ぶ期間の落ち込みの小さい順に12個（賭けの半分より多くが重なるものは除く）。pf1_lab と同じ関数を使う。
  選び直し：期間を10個に分けたブロック（約7か月ごと、pf1_lab と同じ）で、ブロック t（4〜9）を見る。選ぶのはブロック 0〜t−1 だけ。
    前半は最初の t//2 個、後半は残り。見るのは2023年5月〜2026年11月25日。
  ニセ：条件の日付をずらした20回（pf1_lab と同じずらし方）で、同じことをする。
  比べ方：2023年6月〜2026年11月の月ごとの損益（決済の月。1R＝資金の0.5%）で、安定度（月の平均÷月の揺れ×√12）。
    ★の基準は前回と同じ：安定度1.0以上・ニセの95%点より上（20回のうち19回以上より上）・前後半とも0.5以上・倍のコストで0.5以上。
  相手：毎年選び直す形（walk_forward/wf_months.csv の上位10個・上位3個）と、固定した12個（pf12_run_trades.csv、後から選んだもの）。
使い方: python3 -I project/tools/pf12_wf_lab.py <キャッシュ> run       選び直しとニセ20回（<キャッシュ>/../pf12wf/ に保存）
        python3 -I project/tools/pf12_wf_lab.py <キャッシュ> compare   比べて pf12_vs_wf/ に書く
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf1_lab as P1  # noqa: E402

XL = P1.XL
RES = os.path.join(HERE, "..", "research")
OUT = os.path.join(RES, "pf12_vs_wf")
RULE = "基準3：基準1＋もう一方の銘柄でもPF1.3以上"
TS = range(4, 10)
M0, M1 = pd.Period("2023-06", "M"), pd.Period("2026-11", "M")
HALF = pd.Period("2024-12", "M")


def work(cache):
    d = os.path.join(os.path.dirname(os.path.abspath(cache)), "pf12wf")
    os.makedirs(d, exist_ok=True)
    return d


def shortlist_trades(B, keys, FT, k, fr, bk, te, shift=0, top=12):
    """pf1_lab.fold_shortlist と同じ選び方で、見る期間の取引をそのまま返す（ニセの時は条件もずらす）。"""
    s0, s1 = P1.span(fr + bk)
    t0, t1 = P1.span(te)
    Mc, items = {}, []
    for bi, ci in np.argwhere(k):
        T = B[keys[bi]]
        if bi not in Mc:
            Mc[bi] = P1.cond_matrix(T, FT, shift)
        sub = T[Mc[bi][P1.PI[ci]] & Mc[bi][P1.PJ[ci]]]
        a = sub[(sub.te >= s0) & (sub.te < s1)]
        items.append((P1.maxdd(a), P1.pf_of(a), a, (keys[bi], P1.cond_label(ci), sub[(sub.te >= t0) & (sub.te < t1)])))
    picked = P1.pick_low_dd(items, top)
    names = [dict(銘柄=it[3][0][0], 土台=it[3][0][1], 条件=it[3][1], 選ぶ期間の回数=len(it[2]), 選ぶ期間のPF=round(it[1], 2),
                  選ぶ期間の落ち込みR=round(it[0], 1), 見る期間の回数=len(it[3][2]), 見る期間のPF=round(P1.pf_of(it[3][2]), 2)) for it in picked]
    tt = P1.cat(*[it[3][2] for it in picked]) if picked else None
    return names, tt, len(items)


def run(cache, nnull=20):
    X, days, fx = XL.load(cache)
    VO = {a: P1.vol5(cache, a) for a in ("BTC",) + XL.COINS}
    B = P1.bases(cache, X, days, VO)
    keys = list(B)
    pos = {k: i for i, k in enumerate(keys)}
    other = np.array([pos.get(("SOL" if k[0] == "ETH" else "ETH", k[1]), -1) for k in keys])
    FT = {a: P1.feature_table(cache, X, a, VO, P1.event_cycles(cache, days)) for a in XL.COINS}
    rng = np.random.default_rng(20261209)   # pf1_lab と同じずらし方
    m = min(len(v) for a in XL.COINS for v in FT[a].values())
    shifts = [0] + [int(s) for s in rng.integers(200, m - 200, 20)[:nnull]]
    picks, trades, info = [], [], []
    for j, s_ in enumerate(shifts):
        _, BS = P1.run_stats(B, keys, FT, s_, blocks=True)
        for t in TS:
            fr, bk, te = tuple(range(t // 2)), tuple(range(t // 2, t)), (t,)
            k = P1.fold_pick(BS, other, fr, bk)[RULE]
            names, tt, n = shortlist_trades(B, keys, FT, k, fr, bk, te, s_)
            if tt is not None and len(tt):
                trades.append(pd.DataFrame(dict(run=j, block=t, coin=tt.coin.to_numpy(), te=tt.te.to_numpy(), tx=tt.tx.to_numpy(),
                                                R=P1.rr(tt), R2=(tt.w * (tt.gross - 2 * tt.costR)).to_numpy())))
            if j == 0:
                t0, t1 = P1.span(te)
                for i, nm in enumerate(names):
                    picks.append(dict(ブロック=t, 見る期間=f"{t0:%Y-%m-%d}〜{t1 - P1.DAY:%Y-%m-%d}", 順位=i + 1, **nm))
            info.append(dict(run=j, ずらし=s_, ブロック=t, 通った数=n, 選んだ数=len(names)))
        del BS
        P1.log(f"{'本物' if j == 0 else f'ニセ{j}'}：{[r['選んだ数'] for r in info[-len(TS):]]}")
    d = work(cache)
    with open(os.path.join(d, "trades.pkl"), "wb") as f:
        pickle.dump(dict(trades=pd.concat(trades, ignore_index=True), picks=pd.DataFrame(picks), info=pd.DataFrame(info)), f)


# ---------------------------------------------------------------- 比べる
def stab(m):
    m = np.asarray(m, float)
    return float(m.mean() / m.std(ddof=1) * np.sqrt(12)) if len(m) > 2 and m.std(ddof=1) > 0 else np.nan


def months():
    return pd.period_range(M0, M1, freq="M")


def monthly(T, col="R"):
    t = T[(T.tx >= M0.start_time) & (T.tx < (M1 + 1).start_time)]
    return (t.groupby(pd.to_datetime(t.tx).dt.to_period("M"))[col].sum() * 0.5).reindex(months(), fill_value=0.0)


def summ(m, T=None):
    m = pd.Series(m).reindex(months(), fill_value=0.0)
    c = m.cumsum()
    yrs = len(m) / 12
    out = dict(安定度=stab(m), 前半=stab(m[m.index <= HALF]), 後半=stab(m[m.index > HALF]), 年=m.sum() / yrs,
               落ち込み=float((c.cummax().clip(lower=0) - c).max()), プラスの月=float((m > 0).mean() * 100))
    if T is not None:
        t = T[(T.tx >= M0.start_time) & (T.tx < (M1 + 1).start_time)]
        R = t.R.to_numpy()
        out.update(PF=float(R[R > 0].sum() / -R[R < 0].sum()) if (R < 0).any() else np.nan, 回数=len(R), 年のR=R.sum() / yrs,
                   一日の回数=len(R) / ((M1 + 1).start_time - M0.start_time).days, コスト2倍=stab(monthly(T, "R2")))
    return out


def compare(cache):
    with open(os.path.join(work(cache), "trades.pkl"), "rb") as f:
        D = pickle.load(f)
    T, P, I = D["trades"], D["picks"], D["info"]
    os.makedirs(OUT, exist_ok=True)
    runs = sorted(I.run.unique())
    S = {j: summ(monthly(T[T.run == j]), T[T.run == j]) for j in runs}
    real, null = S[0], pd.DataFrame([S[j] for j in runs if j])
    rows = [dict(形="12個の作り方を選び直す（本物）", **real)]
    for q, nm in ((0.5, "中央値"), (0.95, "95%点")):
        rows.append(dict(形=f"12個の作り方を選び直す（ニセ20回の{nm}）", **null.quantile(q).to_dict()))
    rows.append(dict(形="（ニセが本物以上だった回数）", 安定度=int((null.安定度 >= real["安定度"]).sum()), PF=int((null.PF >= real["PF"]).sum())))
    W = pd.read_csv(os.path.join(RES, "walk_forward", "wf_months.csv"), index_col=0)
    W.index = pd.PeriodIndex(W.index, freq="M")
    wf10, wf3 = W["全部_上位10"], W["全部_上位3"]
    rows.append(dict(形="毎年選び直す形・上位10個（前回の★）", **summ(wf10)))
    rows.append(dict(形="毎年選び直す形・上位3個", **summ(wf3)))
    t12 = pd.read_csv(os.path.join(RES, "pf12_run_trades.csv"))
    t12["月"] = pd.to_datetime(t12["決済の時刻（日本時間）"]).dt.to_period("M")
    f12 = t12.groupby("月")["R（コスト・スワップ込み）"].sum() * 0.5
    rows.append(dict(形="固定した12個（参考：6年分を見てから選んだもの）", **summ(f12)))
    m12 = monthly(T[T.run == 0])
    a, b = m12 / m12.std(ddof=1), wf10.reindex(months()) / wf10.reindex(months()).std(ddof=1)
    rows.append(dict(形="選び直す12個の作り方＋毎年選び直す形（揺れをそろえて半々）", **summ((a + b) / 2 * wf10.reindex(months()).std(ddof=1))))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "compare.csv"), index=False)
    cor = pd.DataFrame(dict(選び直す12個=m12, 毎年選び直す上位10=wf10.reindex(months()), 固定した12個=f12.reindex(months(), fill_value=0.0))).corr()
    cor.to_csv(os.path.join(OUT, "corr.csv"))
    blk = []
    for t in TS:
        x = T[(T.run == 0) & (T.block == t)]
        R_ = x.R.to_numpy()
        nl = [T[(T.run == j) & (T.block == t)].R for j in runs if j]
        npf = [float(r[r > 0].sum() / -r[r < 0].sum()) if (r < 0).any() else np.nan for r in nl]
        blk.append(dict(ブロック=t, 見る期間=P.loc[P.ブロック == t, "見る期間"].iloc[0] if (P.ブロック == t).any() else "",
                        通った数=int(I[(I.run == 0) & (I.ブロック == t)].通った数.iloc[0]), 回数=len(R_), PF=float(R_[R_ > 0].sum() / -R_[R_ < 0].sum()) if (R_ < 0).any() else np.nan,
                        合計R=R_.sum(), ニセのPFの中央値=float(np.nanmedian(npf))))
    pd.DataFrame(blk).to_csv(os.path.join(OUT, "blocks.csv"), index=False)
    P.to_csv(os.path.join(OUT, "picks.csv"), index=False)
    pd.DataFrame(dict(選び直す12個=m12, 毎年選び直す上位10=wf10.reindex(months()))).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 250)
    print(R.round(2).to_string())
    print(cor.round(2).to_string())
    print(pd.DataFrame(blk).round(2).to_string())


def combo(cache):
    """選び直す12個の作り方と、毎年選び直す形（上位10個）を揺れをそろえて半々にした形を、コスト2倍とニセでも見る。
    重みはコスト1倍の月の揺れで決め、コスト2倍でも同じ重みを使う。ニセは、ニセの12個の作り方＋本物の毎年選び直す形。"""
    import wf_lab as WL
    with open(os.path.join(work(cache), "trades.pkl"), "rb") as f:
        T = pickle.load(f)["trades"]
    G, M = WL.load("grid")
    g = WL.basket(G, M)
    keys, z = g.index.get_level_values(0), g.index.get_level_values(1)
    real = pd.DataFrame(g.values[z == 0], index=keys[z == 0])
    G2, M2 = WL.load("grid_c2")
    r2 = WL.basket(G2, M2)
    R2 = pd.DataFrame(r2.values, index=r2.index.get_level_values(0)).reindex(real.index).values
    x, pk = WL.walk(real.values, 10)
    x2 = np.full(len(x), np.nan)
    for b, top in pk.items():
        e = min(b + 12, WL.M1)
        x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
    idx = pd.period_range("2019-01", periods=len(x), freq="M")
    w1, w2 = pd.Series(x, idx).reindex(months()), pd.Series(x2, idx).reindex(months())
    W = pd.read_csv(os.path.join(RES, "walk_forward", "wf_months.csv"), index_col=0)
    assert np.allclose(W["全部_上位10"].values[-len(months()):], w1.values, atol=1e-3), "wf_months と合わない"
    m1, m2 = monthly(T[T.run == 0]), monthly(T[T.run == 0], "R2")
    sa, sb = m1.std(ddof=1), w1.std(ddof=1)
    c1, c2 = (m1 / sa + w1 / sb) / 2 * sb, (m2 / sa + w2 / sb) / 2 * sb
    nl = []
    for j in sorted(T.run.unique()):
        if j:
            mj = monthly(T[T.run == j])
            nl.append(stab((mj / mj.std(ddof=1) + w1 / sb) / 2))
    nl = np.array(nl)
    rows = [dict(形="毎年選び直す形・上位10個（同じ月）", **summ(w1), コスト2倍=stab(w2)),
            dict(形="選び直す12個の作り方（同じ月）", **{k: v for k, v in summ(m1, T[T.run == 0]).items() if k in ("安定度", "前半", "後半", "年", "落ち込み", "プラスの月", "コスト2倍")}),
            dict(形="2つを揺れをそろえて半々", **summ(c1), コスト2倍=stab(c2)),
            dict(形="ニセの12個の作り方＋毎年選び直す形（20回の中央値）", 安定度=float(np.median(nl))),
            dict(形="ニセの12個の作り方＋毎年選び直す形（20回の95%点）", 安定度=float(np.quantile(nl, 0.95))),
            dict(形="（ニセが本物以上だった回数）", 安定度=int((nl >= stab(c1)).sum())),
            dict(形="（12個の作り方の部分の大きさ：1R＝資金の何%か）", 安定度=float(0.5 * sb / sa))]
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT, "combo.csv"), index=False)
    pd.set_option("display.width", 250)
    print(C.round(2).to_string())


def record_rows(cache):
    """results.csv に2行（選び直す12個の作り方・毎年選び直す形と半々）。毎日の損益は決済の日で数える。"""
    from registry import metrics_row, record
    import wf_lab as WL
    with open(os.path.join(work(cache), "trades.pkl"), "rb") as f:
        T = pickle.load(f)["trades"]
    t = T[T.run == 0]
    t0, t1 = P1.span((TS[0],))[0], P1.span((TS[-1],))[1]
    days = pd.date_range(t0.normalize(), (t1 - P1.DAY).normalize(), freq="D")
    d12 = (t.assign(d=pd.to_datetime(t.tx).dt.normalize()).groupby("d").R.sum() * 0.5).reindex(days, fill_value=0.0)
    tpy12 = len(t) / (len(days) / 365.25)
    C = pd.read_csv(os.path.join(OUT, "compare.csv")).set_index("形")
    X = pd.read_csv(os.path.join(OUT, "combo.csv")).set_index("形")
    r, n50, n95 = C.iloc[0], C.iloc[1], C.iloc[2]
    grp, pid = "12個の作り方の正直な確かめ", "PW"
    cost = "Vantage CFD（往復 ETH 0.05%・SOL 0.10%、買いはスワップも引く）"
    memo = (f"pf_search の基準3＋落ち込みの小さい12個を、期間を10に分けたブロックの t−1 番目までだけで選び、ブロック t（4〜9）で使う。"
            f"2023年6月〜2026年11月の月の安定度{r['安定度']:.2f}（前半{r['前半']:.2f}・後半{r['後半']:.2f}）、PF{r['PF']:.2f}、年{r['年のR']:.1f}R、1日{r['一日の回数']:.2f}回。"
            f"ニセの条件20回は中央値{n50['安定度']:.2f}・95%点{n95['安定度']:.2f}（本物以上は0回）。コスト2倍で{r['コスト2倍']:.2f}。"
            f"同じ月で、毎年選び直す形（上位10個）は{C.loc['毎年選び直す形・上位10個（前回の★）', '安定度']:.2f}、固定した12個（後から選んだもの）は{C.loc['固定した12個（参考：6年分を見てから選んだもの）', '安定度']:.2f}。")
    record(グループ=grp, 計画ID=pid, 名前="12個の作り方を、その時点までのデータで約7か月ごとに選び直す", 銘柄="ETH・SOL",
           時間足="5分足（決まった時刻の注文・1時間足の出来事）", コストの前提=cost, **{"1回の量": "選んだ12個それぞれ、1R＝資金の0.5%"}, メモ=memo, **metrics_row(d12, tpy12))
    dw, tpyw = WL.wf_daily(10, False)
    dw = dw.reindex(days, fill_value=0.0)
    k = float(X.loc["（12個の作り方の部分の大きさ：1R＝資金の何%か）", "安定度"]) / 0.5
    dc = 0.5 * d12 * k + 0.5 * dw
    c = X.loc["2つを揺れをそろえて半々"]
    memo2 = (f"上の形と、毎年選び直す形（上位10個）を、月の揺れをそろえて半々（12個の作り方の側は1R＝資金の{0.5 * k / 2:.2f}%）。"
             f"月の安定度{c['安定度']:.2f}（前半{c['前半']:.2f}・後半{c['後半']:.2f}）、コスト2倍で{c['コスト2倍']:.2f}（毎年選び直す形だけなら{X.iloc[0]['コスト2倍']:.2f}）。"
             f"2つの月の相関+0.04。ニセの12個の作り方と足した20回は中央値{X.iloc[3]['安定度']:.2f}・95%点{X.iloc[4]['安定度']:.2f}。")
    record(グループ=grp, 計画ID=pid, 名前="選び直す12個の作り方＋毎年選び直す形（揺れをそろえて半々）", 銘柄="BTC・ETH・SOL",
           時間足="5分足・1時間足・4時間足・日足", コストの前提=cost + "、BTC 0.05%", **{"1回の量": "半々（揺れをそろえる）"}, メモ=memo2,
           **metrics_row(dc, tpy12 + tpyw))
    for nm, d_ in (("選び直す12個", d12), ("半々", dc)):
        m = metrics_row(d_, 0)
        print(nm, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年")}, flush=True)


if __name__ == "__main__":
    {"run": run, "compare": compare, "combo": combo, "record_rows": record_rows}[sys.argv[2]](sys.argv[1])
