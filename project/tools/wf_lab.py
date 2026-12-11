"""選び方のウォークフォワード（2026-12-11）

チャートの手法の総当たり（chart_lab.py の65種 × 売り買い × 200本平均 × 損切り2 × 決済6 × 足5）の中から、
毎年「その時点までのデータだけ」で上位を選び、翌年に使う。2019〜2026年11月で繰り返し、
入りをずらした候補（でたらめな入り）で同じことをした200回と比べる。

モード:
  grid [費用の倍率] [ずらしの数] : chart_lab と同じ総当たりを、月ごとの成績を2017年から保存してやり直す（$S/wf/）
  wf                              : 毎年選んで翌年に使う（本物と、でたらめな入りの候補200回）
  record                          : results.csv への記録
"""
import os, sys, time, zlib
import numpy as np, pandas as pd

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
import chart_lab as CL  # noqa: E402

OUT = os.path.join(CL.S, "wf")
RES = os.path.join(TOOLS, "..", "research")
KEY = ["tf", "fam", "side", "filt", "stop", "exit"]
ALWAYS = ["前の足の高値抜け（毎回）", "ドンチャン20", "ドンチャン55"]
YEARS = list(range(2019, 2027))
M0, M1 = 12, 119                      # 2018-01 〜 2026-11（月の番号は2017-01が0）
KS = (1, 3, 10, 30, 100)
KMAIN = 10


def grid(cost_mult="1", K="4", off="", tfs=""):
    cm, K = float(cost_mult), int(K)
    sub = "grid" if cm == 1 else f"grid_c{cm:g}"
    if off:
        sub += "_off" + off
    TL = tfs.split(",") if tfs else CL.TFS
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    for tf in TL:
        for sym in CL.SYMS:
            p = os.path.join(OUT, sub, f"{sym}_{tf.replace('$', 'D')}.csv")
            if os.path.exists(p):
                continue
            t0 = time.time()
            d = CL.prep(sym, tf, off or None)
            lib = CL.both_sides(d)
            n = len(d["o"])
            rng = np.random.default_rng(zlib.crc32(f"{sym}{tf}c3".encode()))        # chart_lab と同じずらし
            shifts = [0] + [int(rng.integers(int(0.1 * n), int(0.9 * n))) for _ in range(K)]
            rows, mons = [], []
            for side in (1, -1):
                for fam, f in lib[side].items():
                    for filt in (0, 1):
                        sig0 = f["sig"] & d["ok"]
                        if filt:
                            sig0 = sig0 & (d["up"] if side > 0 else d["dn"])
                        for z, s_ in enumerate(shifts):
                            if z and f["always"]:
                                continue
                            sig = np.ascontiguousarray(sig0 if z == 0 else np.roll(sig0, s_))
                            fz = f if z == 0 else CL.shifted(d, f, s_)
                            for sname, stype in CL.STOPS:
                                for xname, xt, xp in CL.EXITS:
                                    if xname == "nat" and f["xs"] is None:
                                        continue
                                    X, RA, HB = CL.run(d, fz, side, sig, stype, xt, xp, CL.COST[sym] * cm)
                                    s, mon = CL.summarize(d, X, RA, HB)
                                    rows.append(dict(sym=sym, tf=tf, fam=fam, side=side, filt=filt, stop=sname, exit=xname, null=z,
                                                     tpy=s["tpy"]))
                                    mons.append(mon.astype(np.float32))
            pd.DataFrame(rows).to_csv(p, index=False)
            np.save(p.replace(".csv", "_mon.npy"), np.array(mons))
            print(sym, tf, len(rows), "通り", round(time.time() - t0), "秒", flush=True)


def load(sub="grid", tfs=None):
    G, M = [], []
    for tf in (tfs or CL.TFS):
        for sym in CL.SYMS:
            p = os.path.join(OUT, sub, f"{sym}_{tf.replace('$', 'D')}.csv")
            G.append(pd.read_csv(p)); M.append(np.load(p.replace(".csv", "_mon.npy")))
    return pd.concat(G, ignore_index=True), np.concatenate(M).astype(np.float64)


def basket(G, M):
    """3銘柄を足した月ごとの成績。行＝(キー, ずらしの番号)"""
    k = G[KEY].astype(str).agg("|".join, axis=1)
    g = pd.DataFrame(M).groupby([k.values, G["null"].values]).sum()
    return g


def stab_rows(A):
    m, sd = A.mean(axis=1), A.std(axis=1)
    with np.errstate(all="ignore"):
        return np.where(sd > 0, m / sd * np.sqrt(12), -np.inf)


def walk(B, K, roll=0, step=12, score="stab"):
    """B: 候補×月。毎年（step か月ごと）、前の月の末までで選び、次の step か月に使う。
    roll>0 なら学びは直近 roll か月だけ。戻り値：月ごとの成績（2019-01〜2026-11）と、選んだ行"""
    out, picks = np.full(B.shape[1], np.nan), {}
    for b in range(24, M1, step):
        Y = b
        a = M0 if not roll else max(M0, b - roll)
        tr = B[:, a:b]
        act = (tr != 0).mean(axis=1)
        sc = stab_rows(tr) if score == "stab" else tr.mean(axis=1)
        sc[(act < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
        top = np.argsort(-sc)[:K]
        top = top[np.isfinite(sc[top])]
        picks[Y] = top
        e = min(b + step, M1)
        out[b:e] = B[top, b:e].mean(axis=0) if len(top) else 0.0
    return out[24:M1], picks


def _st(x):
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 3 and x.std() > 0 else np.nan


def _row(x):
    eq = np.cumsum(x)
    yrs = [x[i:i + 12].sum() for i in range(0, len(x), 12)]
    return dict(安定度=_st(x), **{"2019-2020": _st(x[0:24]), "2021-2023": _st(x[24:60]), "2024-2026": _st(x[60:])},
                年=float(x.mean() * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
                プラスの年=f"{sum(v > 0 for v in yrs)}/{len(yrs)}")


def wf(nnull="200"):
    nnull = int(nnull)
    G, M = load("grid")
    g = basket(G, M)
    keys = g.index.get_level_values(0); z = g.index.get_level_values(1)
    A = g.values
    real = pd.DataFrame(A[z == 0], index=keys[z == 0])
    G2, M2 = load("grid_c2")
    r2 = basket(G2, M2); r2 = pd.DataFrame(r2.values, index=r2.index.get_level_values(0)).reindex(real.index)
    fam = real.index.str.split("|").str[1]
    canz = ~fam.isin(ALWAYS)
    nz = {j: pd.DataFrame(A[z == j], index=keys[z == j]).reindex(real.index[canz]).values for j in range(1, 5)}
    R, R2 = real.values, r2.values
    rows, picks_out, months = [], [], {}
    for pool, msk in [("全部", np.ones(len(R), bool)), ("ずらせるものだけ", canz.values if hasattr(canz, "values") else canz)]:
        for K in KS:
            x, pk = walk(R[msk], K)
            idx = np.where(msk)[0]
            x2 = np.full(len(x), np.nan)
            for b, top in pk.items():
                e = min(b + 12, M1)
                x2[b - 24:e - 24] = R2[idx[top], b:e].mean(axis=0) if len(top) else 0.0
            r = dict(候補=pool, 選ぶ数=K, **_row(x), コスト2倍=_st(x2))
            rows.append(r); months[(pool, K)] = x
            if K == KMAIN:
                for b, top in pk.items():
                    for rk, t in enumerate(top):
                        e = min(b + 12, M1)
                        tr = R[idx[t], M0:b]
                        picks_out.append(dict(候補=pool, 年=2017 + b // 12, 順位=rk + 1, 設定=real.index[idx[t]], 学びの安定度=_st(tr),
                                              その年の成績=float(R[idx[t], b:e].sum())))
    # でたらめな入りの候補：設定ごとにずらしの番号を1〜4からでたらめに選んだ候補で、同じ選び方
    rng = np.random.default_rng(zlib.crc32(b"wf_lab"))
    NZ = np.stack([nz[j] for j in range(1, 5)])            # 4×候補×月
    ncan = NZ.shape[1]
    nul = {K: [] for K in KS}
    for r_ in range(nnull):
        pick = rng.integers(0, 4, ncan)
        B = NZ[pick, np.arange(ncan)]
        for K in KS:
            nul[K].append(_st(walk(B, K)[0]))
    for r in rows:
        v = np.array(nul[r["選ぶ数"]])
        r["でたらめ平均"] = float(np.nanmean(v)); r["でたらめ95%"] = float(np.nanpercentile(v, 95))
        r["本物の順位%"] = float((v < r["安定度"]).mean() * 100)
    d = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    d.to_csv(os.path.join(OUT, "wf_summary.csv"), index=False)
    pd.DataFrame(picks_out).to_csv(os.path.join(OUT, "wf_picks.csv"), index=False)
    pd.to_pickle(months, os.path.join(OUT, "wf_months.pkl"))
    np.save(os.path.join(OUT, "wf_null.npy"), np.array([nul[K] for K in KS]))
    pd.set_option("display.width", 250)
    print(d.round(2).to_string(index=False))


def _real(sub, tfs=None):
    G, M = load(sub, tfs)
    G, M = G[G["null"] == 0].reset_index(drop=True), M[(G["null"] == 0).values]
    g = basket(G, M)
    return pd.DataFrame(g.values, index=g.index.get_level_values(0))


def checks():
    """頑丈さ：MT5 の足だけ、Vantage の足の区切り（冬・夏）、学びの期間、選び直しの間隔、選ぶ物差し"""
    base = _real("grid")
    mt5 = base[~base.index.str.startswith("$")]
    one = base[base.index.str.startswith("1h|")]
    w4, w1 = _real("grid_off2h", ["4h"]), _real("grid_off-2h", ["1d"])
    s4, s1 = _real("grid_off1h", ["4h"]), _real("grid_off-3h", ["1d"])
    win, sm = pd.concat([one, w4, w1]), pd.concat([one, s4, s1])
    rows = []
    def add(name, B, **kw):
        for K in (3, 10, 30):
            x, _ = walk(B.values, K, **kw)
            rows.append(dict(形=name, 選ぶ数=K, **_row(x)))
    add("主（全部の足・毎年・学びは2018年から全部）", base)
    add("MT5で見られる足だけ（売買代金の足を外す）", mt5)
    add("Vantageの冬の区切り（4時間足+2時間・日足-2時間、売買代金の足なし）", win)
    add("Vantageの夏の区切り（4時間足+1時間・日足-3時間、売買代金の足なし）", sm)
    add("学びは直近2年だけ", base, roll=24)
    add("学びは直近3年だけ", base, roll=36)
    add("半年ごとに選び直す", base, step=6)
    add("3か月ごとに選び直す", base, step=3)
    add("選ぶ物差しを平均の損益に", base, score="mean")
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "wf_checks.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(d.round(2).to_string(index=False))


LOT = {"BTC": 1.0, "ETH": 1.0, "SOL": 10.0}        # Vantage の1ロット（ETH 1枚・SOL 10枚は pf12_lab と同じ。BTC 1枚は仮定）


def extra():
    """12個との関係、2027年に選ばれる設定、0.01ロットでの必要な資金の目安"""
    import mkt_lab as MLb
    real = _real("grid")
    R = real.values
    mi = pd.period_range("2019-01", periods=M1 - 24, freq="M")
    B, _ = MLb.bases()
    rows = []
    for K in (3, 10):
        x, _ = walk(R, K)
        xs = pd.Series(x, index=mi)
        a = MLb.addon(B["12個"], xs)
        w = xs[(xs.index >= pd.Period("2021-03")) & (xs.index <= pd.Period("2026-11"))]
        rows.append(dict(選ぶ数=K, 安定度_2021_03から=_st(w.values), **a))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "wf_pf12.csv"), index=False)
    print(d.round(2).to_string(index=False))
    # 2027年に選ばれる設定（2018-01〜2026-11で選ぶ）
    tr = R[:, M0:M1]
    act = (tr != 0).mean(axis=1); sc = stab_rows(tr)
    sc[(act < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
    top = np.argsort(-sc)[:10]
    pk = []
    for rk, t in enumerate(top):
        tf, fam, side, filt, stop, ex = real.index[t].split("|")
        x = R[t, M0:M1]
        pk.append(dict(順位=rk + 1, 足=tf, 手法=fam, 向き="買い" if side == "1" else "売り", 平均200本="上だけ" if filt == "1" else "なし",
                       損切り={"pat": "形の安値", "atr": "ATR1.5本"}[stop],
                       決済={"opp2": "陰線2本", "hold3": "3本後", "hold10": "10本後", "tgt2": "損切り幅の2倍", "chand3": "高値からATR3本の逆行", "nat": "手法の決済"}[ex],
                       学びの安定度=float(sc[t]), 年=float(x.mean() * 12), 落ち込み=float((np.maximum.accumulate(np.cumsum(x)) - np.cumsum(x)).max())))
    p = pd.DataFrame(pk); p.to_csv(os.path.join(OUT, "picks_2027.csv"), index=False)
    print(p.round(2).to_string(index=False))
    # 0.01ロットの1R（ATR1本分）の円（2024年以降の中央値）
    fx = pd.read_pickle(os.path.join(CL.S, "mk", "data.pkl"))["JPY=X"]
    fxm = float(fx[fx.index >= "2024-01-01"].median())
    yen = []
    for sym in CL.SYMS:
        for tf in ("1h", "4h"):
            d_ = CL.prep(sym, tf)
            t0 = pd.to_datetime(d_["t0"] * 86400, unit="s")
            a24 = float(np.median(d_["a"][t0 >= "2024-01-01"]))
            yen.append(dict(銘柄=sym, 足=tf, ATR中央値ドル=a24, 円_0_01ロットの1R=0.01 * LOT[sym] * a24 * fxm))
    y = pd.DataFrame(yen); y.to_csv(os.path.join(OUT, "lot_yen.csv"), index=False)
    print("ドル円の中央値", round(fxm, 1)); print(y.round(1).to_string(index=False))


def wf_daily(K, mt5_only=False):
    """毎年選んだ K 個の設定の取引から、毎日の損益（3銘柄の合計を K で割ったもの）を作る"""
    real = _real("grid")
    if mt5_only:
        real = real[~real.index.str.startswith("$")]
    _, pk = walk(real.values, K)
    libs, trades = {}, {}
    days = pd.date_range("2019-01-01", "2026-11-27", freq="D")
    tot = pd.Series(0.0, index=days); ntr = 0
    for b, top in pk.items():
        y0 = pd.Timestamp(year=2017 + b // 12, month=1 + b % 12, day=1)
        y1 = min(y0 + pd.DateOffset(months=12), pd.Timestamp("2026-11-28"))
        for t in top:
            key = real.index[t]
            tf, fam, side, filt, stop, ex = key.split("|")
            side, filt = int(side), int(filt)
            for sym in CL.SYMS:
                if (key, sym) not in trades:
                    if (sym, tf) not in libs:
                        d = CL.prep(sym, tf); libs[(sym, tf)] = (d, CL.both_sides(d))
                    d, lib = libs[(sym, tf)]
                    f = lib[side][fam]
                    sig = f["sig"] & d["ok"]
                    if filt:
                        sig = sig & (d["up"] if side > 0 else d["dn"])
                    _, xt, xp = [e for e in CL.EXITS if e[0] == ex][0]
                    X, RA, HB = CL.run(d, f, side, np.ascontiguousarray(sig), dict(CL.STOPS)[stop], xt, xp, CL.COST[sym])
                    tt = (pd.to_datetime(d["t1"][X] * 86400, unit="s") - pd.Timedelta("1min")).normalize()
                    trades[(key, sym)] = pd.Series(RA * 0.5, index=tt)
                x = trades[(key, sym)]
                x = x[(x.index >= y0) & (x.index < y1)]
                ntr += len(x)
                tot = tot.add(x.groupby(level=0).sum() / len(top), fill_value=0.0)
    tot = tot[(tot.index >= "2019-01-01") & (tot.index <= "2026-11-27")]
    return tot, ntr / ((days[-1] - days[0]).days / 365.25)


def record_rows():
    from registry import metrics_row, record
    S_ = pd.read_csv(os.path.join(OUT, "wf_summary.csv")); C = pd.read_csv(os.path.join(OUT, "wf_checks.csv"))
    P = pd.read_csv(os.path.join(OUT, "wf_pf12.csv"))
    grp, pid = "選び方のウォークフォワード", "WF"
    cost_txt = "Vantage CFD（往復 BTC・ETH 0.05%・SOL 0.10%、買いスワップ年30%を持った時間で日割り、売り0%）"
    for K, mt5 in [(10, False), (3, False), (10, True)]:
        dl, tpy = wf_daily(K, mt5)
        if not mt5:
            r = S_[(S_["候補"] == "全部") & (S_["選ぶ数"] == K)].iloc[0]
            rz = S_[(S_["候補"] == "ずらせるものだけ") & (S_["選ぶ数"] == K)].iloc[0]
            pr = P[P["選ぶ数"] == K].iloc[0]
            memo = (f"毎年1月に、2018年からその前の月までの月ごとの成績（3銘柄の合計）で、65種×売り買い×200本平均×損切り2×決済6×足5（約14,000通り）から"
                    f"安定度の高い順に{K}個を選び、その年に使う。月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}。"
                    f"入りをずらした候補で同じ選び方をした200回は平均{r['でたらめ平均']:.2f}・95%点{r['でたらめ95%']:.2f}（本物は{r['本物の順位%']:.0f}%の位置）。"
                    f"ずらせる手法だけの候補でも{rz['安定度']:.2f}。コスト2倍で{r['コスト2倍']:.2f}。12個との相関{pr['相関']:+.2f}（12個に足すと前半で選ぶ割合は0）。")
            name = f"毎年、前の年までの成績で上位{K}個を選び直す（全部の足）"
        else:
            r = C[(C["形"].str.startswith("MT5")) & (C["選ぶ数"] == K)].iloc[0]
            w = C[(C["形"].str.contains("冬")) & (C["選ぶ数"] == K)].iloc[0]; sm = C[(C["形"].str.contains("夏")) & (C["選ぶ数"] == K)].iloc[0]
            memo = (f"売買代金の足（MT5に無い）を外した候補から選ぶ。月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}。"
                    f"Vantage の足の区切りに合わせると、冬（4時間足+2時間・日足-2時間）{w['安定度']:.2f}、夏（+1時間・-3時間）{sm['安定度']:.2f}。")
            name = f"毎年、前の年までの成績で上位{K}個を選び直す（MT5で見られる足だけ）"
        record(グループ=grp, 計画ID=pid, 名前=name, 銘柄="BTC・ETH・SOL", 時間足="1時間足・4時間足・日足（＋売買代金の足）" if not mt5 else "1時間足・4時間足・日足",
               コストの前提=cost_txt, **{"1回の量": f"選んだ{K}個を同じ重み（1個あたり、1銘柄ごとにATR1本分＝資金の0.5%÷{K}）"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy); print(name, {k: m[k] for k in ("期間", "年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
