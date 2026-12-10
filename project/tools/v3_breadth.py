"""第3の網羅探し VD・VE：たくさんの銘柄の動きを「物差し」にして、BTC・ETH・SOL の売り買いの時を決める。

VD01 市場の広がり（ブレス）：上位40銘柄のうち何割が平均線の上か・上げた銘柄の割合・30日高値の割合・
     銘柄ごとの動きのばらつき・銘柄どうしの連動の強さ・アルトとBTCの差・全体の成行の買いの割合 など。
     前半（2021〜2023）の上位2割・下位2割の線で、順張り（広がりが強い時に買う）と逆張りを試す。
     持つ日数 1・3・7日（毎日の向きの平均を持つ形）。ニセ：物差しの並びを180日以上ずらしたもの20本。
VD03 3つの主要銘柄の乗り換え：BTC・ETH・SOL のうち28日の上げが一番強いものを1週間買う／一番弱いものを売る。
VE01 新しく上場した銘柄のその後：上場の1・7日後から 7〜90日、BTC と比べてどれだけ動いたか。
     同じ銘柄の上場120日より後のでたらめな日と比べる。

使い方：python3 -I project/tools/v3_breadth.py <cache> <out>
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_data import is_stock, load_daily, universe  # noqa: E402

FRONT = ("2021-01-01", "2023-12-31")
BACK = ("2024-01-01", "2026-11-30")
COST = {"BTC": 0.0005, "ETH": 0.0005, "SOL": 0.0010}   # 往復
SWAP = 0.30 / 365                                                  # 買いの1日のスワップ（売りは0）


def stab(pnl):
    m = pnl.resample("ME").sum()
    return float(m.mean() / m.std() * np.sqrt(12)) if m.std() > 0 else np.nan


def stats(pnl):
    out = {}
    for nm, (a, b) in (("前半", FRONT), ("後半", BACK)):
        x = pnl.loc[a:b]
        out[f"{nm}_年%"] = float(x.mean() * 365 * 100)
        out[f"{nm}_安定"] = stab(x)
    eq = pnl.loc[FRONT[0]:BACK[1]].cumsum()
    out["落ち込み%"] = float((eq.cummax() - eq).max() * 100)
    yr = pnl.loc[FRONT[0]:BACK[1]].groupby(pnl.loc[FRONT[0]:BACK[1]].index.year).sum()
    out["負け年"] = int((yr < 0).sum())
    out["年ごと%"] = " ".join(f"{v * 100:+.0f}" for v in yr.values)
    return out


def features(D, U):
    c, qv, tbq = D["c"], D["qv"], D["tbq"]
    lc = np.log(c)
    r1 = lc.diff()
    u = U.astype(bool)

    def frac(x):                      # 朝の時点（前の日の終値まで）で、選ばれた銘柄のうち条件に合う割合
        x = x.shift(1)
        return x.where(u).sum(axis=1) / u.sum(axis=1)

    def xs(fn, x):
        return fn(x.shift(1).where(u))

    F = {}
    F["ma20"] = frac((c > c.rolling(20, min_periods=15).mean()).astype(float).where(c.notna()))
    F["ma50"] = frac((c > c.rolling(50, min_periods=40).mean()).astype(float).where(c.notna()))
    F["ma200"] = frac((c > c.rolling(200, min_periods=150).mean()).astype(float).where(c.notna()))
    F["r7pos"] = frac((lc.diff(7) > 0).astype(float).where(lc.diff(7).notna()))
    adv = (r1 > 0).astype(float).where(r1.notna())
    F["ad1"] = frac(adv) * 2 - 1
    F["ad10"] = F["ad1"].rolling(10).mean()
    hi = (c >= c.rolling(30, min_periods=25).max()).astype(float).where(c.notna())
    lo = (c <= c.rolling(30, min_periods=25).min()).astype(float).where(c.notna())
    F["hl30"] = frac(hi) - frac(lo)
    F["disp1"] = xs(lambda x: x.std(axis=1), r1)
    F["disp7"] = xs(lambda x: x.std(axis=1), lc.diff(7))
    ew = r1.shift(1).where(u).mean(axis=1)                          # 朝の時点の、前の日の平均の上げ下げ
    rv = r1.shift(1).where(u)
    var_i = (rv ** 2).rolling(30, min_periods=20).mean().mean(axis=1)
    F["corr30"] = (ew ** 2).rolling(30, min_periods=20).mean() / var_i
    F["ew20"] = ew.rolling(20).sum()
    btc = r1["BTC"].shift(1)
    F["alt7"] = ew.rolling(7).sum() - btc.rolling(7).sum()
    F["alt28"] = ew.rolling(28).sum() - btc.rolling(28).sum()
    F["ma50_d10"] = F["ma50"].diff(10)
    F["corr_d5"] = F["corr30"].diff(5)
    F["vol30"] = xs(lambda x: x.median(axis=1), r1.rolling(30, min_periods=20).std())
    tq = tbq.shift(1).where(u).sum(axis=1) / qv.shift(1).where(u).sum(axis=1)
    F["tbr1"] = tq
    F["tbr7"] = tq.rolling(7).mean()
    share = qv["BTC"].shift(1) / qv.shift(1).where(u).sum(axis=1)
    F["btcshare_d7"] = share.rolling(7).mean() - share.rolling(28).mean()
    return pd.DataFrame(F), r1


def positions(f, lo, hi, kind, H):
    s = pd.Series(0.0, index=f.index)
    up, dn = f >= hi, f <= lo
    if kind == "順張り":
        s[up], s[dn] = 1.0, -1.0
    elif kind == "逆張り":
        s[up], s[dn] = -1.0, 1.0
    elif kind == "順張り買いだけ":
        s[up] = 1.0
    else:
        s[dn] = 1.0
    s[f.isna()] = 0.0
    return s.rolling(H, min_periods=1).mean()


def pnl_of(p, r, cost):
    ret = np.expm1(r.fillna(0))
    return p * ret - p.diff().abs().fillna(p.abs()) * cost / 2 - p.clip(lower=0) * SWAP


def vd01(F, r1, out, K=20, seed=7):
    rng = np.random.default_rng(seed)
    idx = F.loc[FRONT[0]:BACK[1]].index
    rows, null = [], []
    kinds = ("順張り", "逆張り", "順張り買いだけ", "逆張り買いだけ")
    for name in F.columns:
        f = F[name]
        fr = f.loc[FRONT[0]:FRONT[1]].dropna()
        lo, hi = fr.quantile(0.2), fr.quantile(0.8)
        shifts = rng.integers(180, len(idx) - 180, K)
        for kind in kinds:
            for H in (1, 3, 7):
                for a, cost in COST.items():
                    r = r1[a].reindex(idx)
                    p = positions(f.reindex(idx), lo, hi, kind, H)
                    st = stats(pnl_of(p, r, cost))
                    st.update(feature=name, kind=kind, H=H, coin=a, 日の割合=float((p != 0).mean()),
                              回数=float(p.diff().abs().sum() / 2 / (len(idx) / 365)))
                    rows.append(st)
                    for k, sh in enumerate(shifts):
                        fs = pd.Series(np.roll(f.reindex(idx).values, sh), index=idx)
                        pn = pnl_of(positions(fs, lo, hi, kind, H), r, cost)
                        null.append({"feature": name, "kind": kind, "H": H, "coin": a, "k": k,
                                     "前半_安定": stab(pn.loc[FRONT[0]:FRONT[1]]), "後半_安定": stab(pn.loc[BACK[0]:BACK[1]])})
    T, N = pd.DataFrame(rows), pd.DataFrame(null)
    T.to_csv(os.path.join(out, "vd01_breadth.csv"), index=False)
    N.to_csv(os.path.join(out, "vd01_null.csv"), index=False)
    return T, N


def vd03(D, out):
    c = D["c"][["BTC", "ETH", "SOL"]].loc["2020-09-01":]
    r = np.log(c).diff()
    rows = []
    for L in (7, 14, 28, 56):
        for side in ("強いのを買う", "弱いのを売る", "強い買い・弱い売り"):
            for off in range(7):
                mom = np.log(c).diff(L).shift(1)
                days = c.index[(c.index - c.index[0]).days % 7 == off]
                P = pd.DataFrame(0.0, index=c.index, columns=c.columns)
                for d in days:
                    m = mom.loc[d]
                    if m.isna().any():
                        continue
                    w = pd.Series(0.0, index=c.columns)
                    if side != "弱いのを売る":
                        w[m.idxmax()] += 1.0
                    if side != "強いのを買う":
                        w[m.idxmin()] -= 1.0
                    i = c.index.get_loc(d)
                    P.iloc[i:i + 7] = w.values
                pn = sum(pnl_of(P[a], r[a], COST[a]) for a in c.columns)
                st = stats(pn)
                st.update(L=L, side=side, off=off)
                rows.append(st)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "vd03_rotation.csv"), index=False)
    g = T.groupby(["L", "side"])[["前半_年%", "前半_安定", "後半_年%", "後半_安定", "落ち込み%", "負け年"]].mean()
    print("== VD03 3つの乗り換え（7つのずらしの平均）")
    print(g.round(2).to_string())


def ve01(D, out, seed=3):
    c, r = D["c"], np.log(D["c"]).diff()
    btc = r["BTC"]
    rng = np.random.default_rng(seed)
    rows, base = [], []
    for s in c.columns:
        x = c[s].dropna()
        if len(x) < 40 or s == "BTC" or is_stock(s, c[s]):
            continue
        d0 = x.index[0]
        if d0 < pd.Timestamp("2020-03-01") or d0 > pd.Timestamp("2026-08-01"):
            continue
        ex = (r[s] - btc)
        for k in (1, 7):
            for H in (7, 14, 30, 60, 90):
                a, b = d0 + pd.Timedelta(days=k + 1), d0 + pd.Timedelta(days=k + H)
                if b > x.index[-1]:
                    continue
                rows.append({"sym": s, "上場日": d0, "k": k, "H": H, "対BTC": float(ex.loc[a:b].sum()),
                             "そのもの": float(r[s].loc[a:b].sum()), "出来高": float(D["qv"][s].loc[d0:d0 + pd.Timedelta(days=k)].mean())})
        late = x.index[(x.index >= d0 + pd.Timedelta(days=120))]
        if len(late) > 100:
            for H in (7, 30, 90):
                for d in rng.choice(late[:-H], min(5, len(late) - H), replace=False) if len(late) > H + 5 else []:
                    d = pd.Timestamp(d)
                    base.append({"sym": s, "H": H, "対BTC": float(ex.loc[d + pd.Timedelta(days=1):d + pd.Timedelta(days=H)].sum())})
    T, B = pd.DataFrame(rows), pd.DataFrame(base)
    T.to_csv(os.path.join(out, "ve01_listing.csv"), index=False)
    print("== VE01 上場の後（対BTC の上げ下げ：対数。平均・中央・下げた割合・数）")
    T["年"] = T["上場日"].dt.year
    for (k, H), g in T.groupby(["k", "H"]):
        yrs = " ".join(f"{y}:{v.median() * 100:+.0f}%({len(v)})" for y, v in g.groupby("年")["対BTC"])
        print(f"  {k}日後から{H:2d}日：平均{g['対BTC'].mean() * 100:+.1f}% 中央{g['対BTC'].median() * 100:+.1f}% "
              f"下げ{(g['対BTC'] < 0).mean() * 100:.0f}% n={len(g)} ｜年ごとの中央 {yrs}")
    for H, g in B.groupby("H"):
        print(f"  比べる（上場120日より後のでたらめな日）{H:2d}日：平均{g['対BTC'].mean() * 100:+.1f}% "
              f"中央{g['対BTC'].median() * 100:+.1f}% 下げ{(g['対BTC'] < 0).mean() * 100:.0f}% n={len(g)}")


def report(T, N):
    pf = (T["前半_安定"] >= 0.8) & (T["後半_安定"] >= 0.5) & (T["前半_年%"] > 0) & (T["後半_年%"] > 0)
    nf = (N["前半_安定"] >= 0.8) & (N["後半_安定"] >= 0.5)
    print(f"== VD01 {len(T)}通り：前半の安定0.8以上・後半0.5以上 {int(pf.sum())}通り"
          f"（ニセで同じ選び方：平均 {nf.groupby(N.k).sum().mean():.1f}通り・最大 {nf.groupby(N.k).sum().max()}）")
    one = (T["前半_安定"] >= 0.8)
    print(f"   前半だけ0.8以上 {int(one.sum())}通り → そのうち後半0.5以上 {int(pf.sum())}"
          f"（ニセ：前半0.8以上 平均{(N['前半_安定'] >= 0.8).groupby(N.k).sum().mean():.1f}）")
    cols = ["feature", "kind", "H", "coin", "前半_年%", "前半_安定", "後半_年%", "後半_安定", "落ち込み%", "負け年", "年ごと%", "日の割合", "回数"]
    pd.set_option("display.width", 250)
    print(T[pf][cols].sort_values("後半_安定", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    # 3つの銘柄すべてで前半・後半ともプラスの安定のもの
    w = T.pivot_table(index=["feature", "kind", "H"], columns="coin", values=["前半_安定", "後半_安定"])
    allc = w[(w["前半_安定"] > 0.3).all(axis=1) & (w["後半_安定"] > 0.3).all(axis=1)]
    print("== 3銘柄すべてで前半・後半とも安定0.3より上")
    print(allc.round(2).to_string())


# ---------- VD01 で通ったものの掘り下げ ----------
def feat_one(D, U, kind, w):
    c = D["c"]
    lc = np.log(c)
    r1 = lc.diff()
    u = U.astype(bool)
    if kind == "disp":
        return lc.diff(w).shift(1).where(u).std(axis=1)
    if kind == "corr":
        ew = r1.shift(1).where(u).mean(axis=1)
        var_i = (r1.shift(1).where(u) ** 2).rolling(w, min_periods=int(w * 0.7)).mean().mean(axis=1)
        return (ew ** 2).rolling(w, min_periods=int(w * 0.7)).mean() / var_i
    hi = (c >= c.rolling(w, min_periods=int(w * 0.8)).max()).astype(float).where(c.notna()).shift(1)
    lo = (c <= c.rolling(w, min_periods=int(w * 0.8)).min()).astype(float).where(c.notna()).shift(1)
    n = u.sum(axis=1)
    return hi.where(u).sum(axis=1) / n - lo.where(u).sum(axis=1) / n


def atr_pct(D, coin):
    h, l, c = D["h"][coin], D["l"][coin], D["c"][coin]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return (tr.rolling(14).mean() / c).shift(1)


def pnl_pct(p, D, coin):
    """1ATR の動き＝資金の0.5%（単利）の大きさで持った時の、毎日の損益（資金に対する％）。"""
    r = np.expm1(np.log(D["c"][coin]).diff().reindex(p.index).fillna(0))
    a = atr_pct(D, coin).reindex(p.index)
    g = p * r - p.diff().abs().fillna(p.abs()) * COST[coin] / 2 - p.clip(lower=0) * SWAP
    return (g / a * 0.5).fillna(0)


def pf12_monthly():
    t = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "pf12_run_trades.csv"))
    t["月"] = pd.to_datetime(t["決済の時刻（日本時間）"]).dt.to_period("M")
    return t.groupby("月")["R（コスト・スワップ込み）"].sum() * 0.5        # 1R＝資金の0.5%


def deep(cache, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from registry import metrics_row, record
    D = load_daily(cache)
    U = universe(D, 40)
    idx = D["c"].loc[FRONT[0]:BACK[1]].index
    pd.set_option("display.width", 250)
    plans = {"disp": ("順張り買いだけ", (5, 7, 10, 14), 7), "corr": ("逆張り買いだけ", (20, 30, 45, 60), 30),
             "hl": ("順張り買いだけ", (20, 30, 50), 30)}
    rows = []
    feats = {}
    for kind, (rule, wins, _) in plans.items():
        for w in wins:
            f = feat_one(D, U, kind, w).reindex(idx)
            feats[(kind, w)] = f
            fr = f.loc[FRONT[0]:FRONT[1]].dropna()
            for q in (0.7, 0.75, 0.8, 0.85, 0.9):
                lo, hi = fr.quantile(1 - q), fr.quantile(q)
                for H in (1, 3, 7):
                    for coin in COST:
                        g = pnl_pct(positions(f, lo, hi, rule, H), D, coin)
                        rows.append({"kind": kind, "w": w, "q": q, "H": H, "coin": coin,
                                     "前半": stab(g.loc[FRONT[0]:FRONT[1]]), "後半": stab(g.loc[BACK[0]:BACK[1]])})
    G = pd.DataFrame(rows)
    G.to_csv(os.path.join(out, "vd01_grid.csv"), index=False)
    print("== 設定を前後にずらした時（窓・線の位置・持つ日数）：前半・後半とも安定がプラスの割合、後半の安定の中央")
    s = G.groupby(["kind", "coin"]).apply(lambda d: pd.Series({"通り": len(d), "両方プラス%": ((d["前半"] > 0) & (d["後半"] > 0)).mean() * 100,
                                                            "前半の中央": d["前半"].median(), "後半の中央": d["後半"].median()}), include_groups=False)
    print(s.round(2).to_string())
    print(G.groupby(["kind", "w"])[["前半", "後半"]].median().round(2).to_string())
    # 代表の形（前もって決めた形：窓は VD01 のまま・上位/下位2割・3日）
    pm = pf12_monthly()
    reps = {}
    for kind, (rule, _, w0) in plans.items():
        f = feats[(kind, w0)]
        fr = f.loc[FRONT[0]:FRONT[1]].dropna()
        lo, hi = fr.quantile(0.2), fr.quantile(0.8)
        # 線を前半で固定する形と、過去365日の位置で決める形
        roll_hi = f.rolling(365, min_periods=200).quantile(0.8)
        roll_lo = f.rolling(365, min_periods=200).quantile(0.2)
        for coin in COST:
            p = positions(f, lo, hi, rule, 3)
            g = pnl_pct(p, D, coin)
            reps[(kind, coin)] = g
            pr = positions(f, roll_lo, roll_hi, rule, 3)
            gr = pnl_pct(pr, D, coin)
            m = metrics_row(g, float(p.diff().abs().sum() / 2 / (len(p) / 365)))
            mr = metrics_row(gr)
            mo = g.resample("ME").sum()
            mo.index = mo.index.to_period("M")
            j = pd.concat([pm, mo], axis=1, keys=["pf12", "new"]).dropna()
            base = j["pf12"].mean() / j["pf12"].std() * np.sqrt(12)
            add = (j["pf12"] + j["new"])
            on_f, on_b = (p.loc[FRONT[0]:FRONT[1]] > 0).mean(), (p.loc[BACK[0]:BACK[1]] > 0).mean()
            print(f"{kind}{w0} {coin}：年{m['年平均%']:+.1f}% 落ち込み{m['最大の落ち込み%']:.1f}% 安定{m['安定度']:.2f} 負け年{m['マイナスの年']} "
                  f"持つ日 前半{on_f * 100:.0f}%・後半{on_b * 100:.0f}% "
                  f"前半{stab(g.loc[FRONT[0]:FRONT[1]]):.2f}/後半{stab(g.loc[BACK[0]:BACK[1]]):.2f} 年{m['年の取引回数']}回 ｜"
                  f"過去365日で線を決める形：安定{mr['安定度']:.2f}・後半{stab(gr.loc[BACK[0]:BACK[1]]):.2f} ｜"
                  f"12個との月の相関{j['pf12'].corr(j['new']):+.2f}・12個の安定{base:.2f}→足すと{add.mean() / add.std() * np.sqrt(12):.2f}")
            name = {"disp": "上位40銘柄の7日の上げ下げのばらつきが大きい時だけ買い（上位2割の線・3日持つ）",
                    "corr": "上位40銘柄の30日の連動が弱い時だけ買い（下位2割の線・3日持つ）",
                    "hl": "上位40銘柄の30日高値の割合−安値の割合が大きい時だけ買い（上位2割の線・3日持つ）"}[kind]
            record(グループ="第3の網羅探し", 計画ID={"disp": "VD01a", "corr": "VD01b", "hl": "VD01c"}[kind], 名前=f"{name}・{coin}",
                   銘柄=coin, 時間足="日足", 期間=m["期間"],
                   コストの前提=f"Vantage CFD（{coin}往復{COST[coin] * 100:.2f}%）・買いのスワップ年30%",
                   **{k: v for k, v in m.items() if k != "期間"},
                   メモ=(f"線は前半（2021〜2023）の上位/下位2割で固定。前半の安定{stab(g.loc[FRONT[0]:FRONT[1]]):.2f}・後半{stab(g.loc[BACK[0]:BACK[1]]):.2f}。"
                        f"12個との月の相関{j['pf12'].corr(j['new']):+.2f}"))
    # 3つの物差しを合わせた形（どれかが合図なら買い。量は合図の数の平均）
    for coin in COST:
        ps = []
        for kind, (rule, _, w0) in plans.items():
            f = feats[(kind, w0)]
            fr = f.loc[FRONT[0]:FRONT[1]].dropna()
            ps.append(positions(f, fr.quantile(0.2), fr.quantile(0.8), rule, 3))
        p = sum(ps) / 3
        g = pnl_pct(p, D, coin)
        m = metrics_row(g, float(p.diff().abs().sum() / 2 / (len(p) / 365)))
        print(f"3つを合わせた形 {coin}：年{m['年平均%']:+.1f}% 落ち込み{m['最大の落ち込み%']:.1f}% 安定{m['安定度']:.2f} 負け年{m['マイナスの年']} "
              f"前半{stab(g.loc[FRONT[0]:FRONT[1]]):.2f}/後半{stab(g.loc[BACK[0]:BACK[1]]):.2f}")
    return G


def vg01(D, out):
    """VG01 主要銘柄どうしの比率の平均回帰（SOL/ETH・SOL/BTC。ETH/BTC は D09 で済）：
    比率のzスコアが ±k を超えたら、割高な方を売り・割安な方を買い（同じ金額）。z が0に戻るか 2N日で手じまい。"""
    lc = np.log(D["c"][["BTC", "ETH", "SOL"]]).loc["2020-09-01":]
    r = np.expm1(lc.diff())
    rows = []
    for a, b in (("SOL", "ETH"), ("SOL", "BTC")):
        ratio = lc[a] - lc[b]
        for N in (10, 20, 40):
            z = ((ratio - ratio.rolling(N).mean()) / ratio.rolling(N).std()).shift(1)   # 朝の時点で分かる値
            for k in (1.5, 2.0, 2.5):
                pos = np.zeros(len(z))
                held = 0
                for i, v in enumerate(z.values):
                    prev = pos[i - 1] if i else 0.0
                    if prev == 0 and np.isfinite(v) and abs(v) > k:
                        pos[i], held = -np.sign(v), 0
                    elif prev != 0:
                        held += 1
                        pos[i] = 0.0 if (np.isfinite(v) and np.sign(v) != -prev) or held >= 2 * N else prev
                    # prev は「a を買い・b を売り」が +1
                P = pd.Series(pos, index=z.index)
                g = (P * r[a] - P * r[b] - P.diff().abs().fillna(P.abs()) * (COST[a] + COST[b]) / 2
                     - P.abs() * SWAP)                         # 買いの足には必ずスワップ
                st = stats(g.fillna(0))
                st.update(pair=f"{a}/{b}", N=N, k=k, 回数=float(P.diff().abs().gt(0).sum() / 2 / (len(P) / 365)))
                rows.append(st)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "vg01_pairs.csv"), index=False)
    print("== VG01 比率の平均回帰")
    print(T[["pair", "N", "k", "前半_年%", "前半_安定", "後半_年%", "後半_安定", "落ち込み%", "負け年", "回数"]].round(2).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "pairs":
        vg01(load_daily(sys.argv[2]), sys.argv[3])
        sys.exit()
    if sys.argv[1] == "deep":
        deep(sys.argv[2], sys.argv[3])
        sys.exit()
    cache, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    D = load_daily(cache)
    U = universe(D, 40)
    F, r1 = features(D, U)
    F.to_csv(os.path.join(out, "vd01_features.csv"))
    T, N = vd01(F, r1, out)
    report(T, N)
    vd03(D, out)
    ve01(D, out)
