"""値幅ブレイクの約定の時刻と撤退の工夫を、正直な形（毎年1月に選び直す）で確かめる（2026-12-12）。

前の検証（全部の期間を見た形・想定のコスト）で良かった2つを、15分足で約定の時刻を出して足す。
- 締め切り：逆指値に届いた時刻が日本時間の21時・1時・5時より後なら見送る（A18：5〜8時の約定は1回あたりマイナス）。
  決済は翌朝9時なので、遅い約定は持つ時間が短いのに、スプレッドは同じだけかかる。
- 撤退：約定のあと始値に戻ったら、始値で決済する（A24）。約定した15分足の中で戻った分は数えない。
15分足がそろわない日（90本未満）は、締め切りも撤退も使わない（もとのまま）。
ニセ（入る日をずらす）では、ずらす前の日の約定が締め切りより後なら、その取引を見送る（撤退はニセに使わない）。

使い方：python3 -I -W ignore project/tools/fill_lab.py <cache> check|explore|explore2|run|record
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
import prep_lab as P  # noqa: E402  （読み込むと L.base を差し替えるので、下でもう一度差し替える）

OUT = os.path.join(HERE, "..", "research", "fill_time")
CUTS = {"なし": 96, "5時": 80, "1時": 64, "21時": 48}   # 朝9時から何本目（15分）より前の約定だけ取るか
EXITS = ("なし", "始値で撤退")
INTRA = {}   # (銘柄, k, 向き) → (約定した本の番号 0〜95、なければ −1, 約定の後に始値に戻ったか)
_orig = P._base


def base_fx(F, a, st, cost, DR, shift=0):
    """s1_lab.base に、締め切り（st[6]）と撤退（st[7]）を足したもの。"""
    R, hit = _orig(F, a, st[:6], cost, DR, shift)
    if len(st) <= 6 or (st[6] == "なし" and st[7] == "なし"):
        return R, hit
    k, s = st[0], st[2]
    slot, back = INTRA[(a, k, s)]
    f = F[a]
    if shift:
        # ニセ（入る日をずらす）も、もとの日の約定の時刻で同じように見送る。選べる形の数を本物とそろえるため。
        # 撤退はニセでは使わない（run では撤退を選べる形にしない）
        if st[6] != "なし":
            late = np.roll(slot, shift) >= CUTS[st[6]]
            hit = hit & ~late
            R = np.where(late, 0.0, R)
        return R, hit
    if st[7] == "始値で撤退":
        e = f["o"] + s * k * f["rng"]
        with np.errstate(invalid="ignore", divide="ignore"):
            Rx = (s * (f["o"] - e) - cost[a] * e - (VB.SWAP / 36500 * e if s > 0 else 0.0)) / f["atr"]
        R = np.where(hit & back, np.nan_to_num(Rx), R)
    if st[6] != "なし":
        late = slot >= CUTS[st[6]]
        hit = hit & ~late
        R = np.where(late, 0.0, R)
    return R, hit


L.base = base_fx


def intra(cache, F):
    """15分足から、k と向きごとに、逆指値に届いた本と、その後に始値に戻ったかを出す。"""
    chk = []
    for a, f in F.items():
        d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        d = d[~d.index.duplicated()].sort_index()
        day = d.index.floor("D")
        slot = np.asarray((d.index - day) / pd.Timedelta(minutes=15)).astype(int)
        pos = pd.Index(f["idx"]).get_indexer(day)
        ok = pos >= 0
        n = len(f["idx"])
        H = np.full((n, 96), np.nan)
        Lo = np.full((n, 96), np.nan)
        O1 = np.full(n, np.nan)
        H[pos[ok], slot[ok]] = d["high"].to_numpy()[ok]
        Lo[pos[ok], slot[ok]] = d["low"].to_numpy()[ok]
        first = ok & (slot == 0)
        O1[pos[first]] = d["open"].to_numpy()[first]
        full = np.isfinite(H).sum(axis=1) >= 90
        cH, cL = np.fmax.accumulate(H, axis=1), np.fmin.accumulate(Lo, axis=1)
        sH = np.fmax.accumulate(H[:, ::-1], axis=1)[:, ::-1]
        sL = np.fmin.accumulate(Lo[:, ::-1], axis=1)[:, ::-1]
        rows = np.arange(n)
        for k in VB.KS_:
            for s in (1, -1):
                trig = f["o"] + s * k * f["rng"]
                with np.errstate(invalid="ignore"):
                    reach = (cH >= trig[:, None]) if s > 0 else (cL <= trig[:, None])
                has = reach.any(axis=1) & full & np.isfinite(trig)
                sl = np.where(has, reach.argmax(axis=1), -1)
                nxt = np.clip(sl + 1, 0, 95)
                with np.errstate(invalid="ignore"):
                    back = has & (sl < 95) & ((sL[rows, nxt] <= f["o"]) if s > 0 else (sH[rows, nxt] >= f["o"]))
                INTRA[(a, k, s)] = (sl, back)
                with np.errstate(invalid="ignore"):
                    dh = ((f["h"] >= trig) if s > 0 else (f["l"] <= trig)) & full
                chk.append(dict(銘柄=a, k=k, 向き=s, 日足で届いた日=int(dh.sum()), 分足でも届いた日=int((dh & has).sum()),
                                分足だけ届いた日=int((has & ~dh).sum())))
        print(a, "15分足がそろった日", int(full.sum()), "/", n, " 始値の差（中央値）",
              float(np.nanmedian(np.abs(O1 - f["o"]) / f["o"])), flush=True)
    return pd.DataFrame(chk)


def setup(cache):
    F, DR, cal = P.setup(cache, ("BTC", "ETH"))
    C = intra(cache, F)
    return F, DR, cal, C


def check(cache):
    """届いた日の一致と、約定の時刻ごとの1回あたりの成績（工夫なしの値幅ブレイク288通りの平均、見た値）。"""
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal, C = setup(cache)
    print(C.groupby("銘柄")[["日足で届いた日", "分足でも届いた日", "分足だけ届いた日"]].sum().to_string())
    rows = []
    for a in ("BTC", "ETH"):
        f = F[a]
        yr = f["idx"].year.to_numpy()
        for st in P.family("RB", 1):
            R, hit = _orig(F, a, st, P.OBS, DR)
            sl, _ = INTRA[(a, st[0], st[2])]
            for h0 in range(0, 24, 4):
                m = hit & (sl >= h0 * 4) & (sl < (h0 + 4) * 4)
                for per, sel in (("2019〜2022", (yr >= 2019) & (yr <= 2022)), ("2023〜2026", yr >= 2023)):
                    mm = m & sel
                    rows.append(dict(銘柄=a, 時刻=f"{(9 + h0) % 24}〜{(13 + h0) % 24}時", 期間=per, 回数=int(mm.sum()), 損益R=float(R[mm].sum())))
    D = pd.DataFrame(rows).groupby(["銘柄", "時刻", "期間"], sort=False)[["回数", "損益R"]].sum()
    D["1回あたりR"] = D["損益R"] / D["回数"]
    D.to_csv(os.path.join(OUT, "by_hour.csv"))
    print(D.round(3).to_string())


def explore(cache):
    """締め切りと撤退を、(1) すべての設定に決まりとして当てはめた形、(2) 選べる設定として足した形で、毎年選び直す。"""
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal, _ = setup(cache)
    rows = []
    for fam in ("S1W", "RB"):
        for sn, coins in (("BTCとETH", ("BTC", "ETH")), ("ETHだけ", ("ETH",))):
            base = P.family(fam, len(coins))
            runs = [(f"決まり：締め切り{c}・撤退{x}", [st + (c, x) for st in base]) for c in CUTS for x in EXITS]
            runs.append(("選べる：締め切りと撤退", [st + (c, x) for st in base for c in CUTS for x in EXITS]))
            for nm, ST in runs:
                t = time.time()
                for r in P.walk(F, DR, cal, coins, ST, P.OBS):
                    rows.append(dict(形=fam, 銘柄=sn, 当てはめ方=nm, **r))
                print(fam, sn, nm, f"{time.time() - t:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "explore.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D[["形", "銘柄", "当てはめ方", "選ぶ数", "安定度_2023年6月から", "安定度", "2021-2023", "2024-2026", "コスト2倍", "年", "落ち込み"]]
          .round(2).to_string(index=False))


def explore2(cache):
    """撤退は外し、締め切りだけで確かめる。(1) 設定1つずつ：締め切りで前半・後半の安定度がどう変わるか。
    (2) 締め切りを選べる設定として足し、毎年選び直す（なし・5時の2つ／なし・5時・1時・21時の4つ）。"""
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal, _ = setup(cache)
    per = (("2019〜2022", 24, 72), ("2023〜2026", 72, WL.M1))
    one, rows = [], []
    for fam in ("S1W", "RB"):
        for sn, coins in (("BTCとETH", ("BTC", "ETH")), ("ETHだけ", ("ETH",))):
            base = P.family(fam, len(coins))
            M = {c: np.array([L.monthly(F, L.setting_parts(F, coins, st + (c, "なし"), P.OBS, DR, cal)) for st in base]) for c in CUTS}
            for c in ("5時", "1時", "21時"):
                for pn, b0, b1 in per:
                    s0 = np.array([VB.stab(m[b0:b1]) for m in M["なし"]])
                    s1 = np.array([VB.stab(m[b0:b1]) for m in M[c]])
                    ok = np.isfinite(s0) & np.isfinite(s1)
                    one.append(dict(形=fam, 銘柄=sn, 締め切り=c, 期間=pn, 設定の数=int(ok.sum()),
                                    良くなった割合=100 * float(np.mean(s1[ok] > s0[ok])), 安定度の変化の平均=float(np.mean(s1[ok] - s0[ok]))))
            for nm, cs in (("選べる：なし・5時", ("なし", "5時")), ("選べる：4つ", tuple(CUTS))):
                ST = [st + (c, "なし") for st in base for c in cs]
                for r in P.walk(F, DR, cal, coins, ST, P.OBS):
                    rows.append(dict(形=fam, 銘柄=sn, 当てはめ方=nm, **r))
                R = np.array([L.monthly(F, L.setting_parts(F, coins, st, P.OBS, DR, cal)) for st in ST])
                for K in P.KS:
                    _, pk = WL.walk(R, K)
                    sh = {2017 + b // 12: round(100 * float(np.mean([ST[t][6] != "なし" for t in top])), 0) if len(top) else np.nan
                          for b, top in pk.items()}
                    rows[-3 + P.KS.index(K)].update({f"締め切りを選んだ割合_{y}": v for y, v in sh.items()})
            print(fam, sn, "おわり", flush=True)
    A, B = pd.DataFrame(one), pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "one_by_one.csv"), index=False)
    B.to_csv(os.path.join(OUT, "explore2.csv"), index=False)
    pd.set_option("display.width", 250)
    print(A.round(2).to_string(index=False))
    print(B[["形", "銘柄", "当てはめ方", "選ぶ数", "安定度_2023年6月から", "安定度", "2021-2023", "2024-2026", "コスト2倍", "年"]].round(2).to_string(index=False))
    print(B[["形", "銘柄", "当てはめ方", "選ぶ数"] + [c for c in B.columns if c.startswith("締め切りを選んだ割合")]].to_string(index=False))


SETS = {"ETHだけ": ("ETH",), "BTCとETH": ("BTC", "ETH")}
KS4 = (1, 3, 5, 10)
COSTS = {"見た値": RK.COST["見た値"], "想定": RK.COST["想定"]}


def run(cache):
    """S1W の設定に「締め切り（なし・21時・1時・5時）」を選べる形で足し、毎年選び直す。ニセ200回つきで、ランキングに足す。"""
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal, _ = setup(cache)
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in F}
    rows, rank_rows, rank_months, daily, picks = [], [], {}, {}, []
    for cn, cost in COSTS.items():
        c2 = {a: 2 * v for a, v in cost.items()}
        for sn, coins in SETS.items():
            t0 = time.time()
            ST = [st + (c, "なし") for st in P.family("S1W", len(coins)) for c in ("なし", "21時", "1時", "5時")]
            R = np.array([L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal)) for st in ST])
            R2 = np.array([L.monthly(F, L.setting_parts(F, coins, st, c2, DR, cal)) for st in ST])
            NZ = np.array([[L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal, {a: L.shift_of(F, a, st, z) for a in coins}))
                            for st in ST] for z in range(1, 5)])
            rng = np.random.default_rng(zlib.crc32(f"fx{cn}{sn}".encode()))
            for K in KS4:
                x, pk = WL.walk(R, K)
                x2 = np.full(len(x), np.nan)
                for b, top in pk.items():
                    e = min(b + 12, WL.M1)
                    x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                nl = []
                for _ in range(L.NNULL):
                    zc = rng.integers(0, 4, len(ST))
                    xn, _ = WL.walk(NZ[zc, np.arange(len(ST))], K)
                    nl.append(WL._st(xn))
                nl = np.array(nl)
                r = WL._row(x)
                allp = [ST[t] for top in pk.values() for t in top]
                row = dict(コスト=cn, 銘柄=sn, 選ぶ数=K, **r, 安定度_2023年6月から=VB.stab(x[L.W0 - 24:]), コスト2倍=WL._st(x2),
                           ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                           **{f"締め切り{c}を選んだ割合": 100 * np.mean([p[6] == c for p in allp]) for c in ("21時", "1時", "5時")})
                rows.append(row)
                for b, top in pk.items():
                    for i, t in enumerate(top):
                        picks.append(dict(コスト=cn, 銘柄=sn, 選ぶ数=K, 年=2017 + b // 12, 順位=i + 1, 設定=L.key(ST[t][:6]), 締め切り=ST[t][6]))
                tr, tr2 = [], []
                for b, top in pk.items():
                    y0 = pd.Timestamp(2017 + b // 12, 1, 1)
                    y1 = y0 + pd.DateOffset(years=1)
                    for t in top:
                        tr += L.trades(F, L.setting_parts(F, coins, ST[t], cost, DR, cal), y0, y1, 1.0 / len(top))
                        tr2 += L.trades(F, L.setting_parts(F, coins, ST[t], c2, DR, cal), y0, y1, 1.0 / len(top))
                chk = {"2019年から": r["安定度"], "ニセ95": row["ニセの95点"], "前": r["2021-2023"], "後": r["2024-2026"], "倍": row["コスト2倍"]}
                sid = {"ETHだけ": ("ETH", "ETH"), "BTCとETH": ("BE", "BTC・ETH")}[sn]
                meta = dict(id=f"S1F-{sid[0]}-{K}", 名前=f"値幅ブレイク＋S1の工夫＋注文の有効期限（上位{K}個を毎年選び直す）", なかま="値幅ブレイク",
                            銘柄=sid[1], 時間足="日足", 選び方="毎年1月に、前の月までの成績で選び直す。BTC の向き・連敗の翌日2倍・注文の有効期限（21時・1時・5時）も選べる",
                            種類="正直", メモ="S1W の設定に、逆指値の有効期限（日本時間21時・1時・5時まで、またはなし）を選べる形で足した。約定の時刻は15分足で出した",
                            追加日="2026-12-12")
                T1, T2 = pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True)
                er, em = RK.entry(meta, cn, T1, T2, chk, max(yen[a] for a in coins) * K / RK.RISK)
                rank_rows.append(er)
                rank_months[(meta["id"], cn)] = em
                T = T1[T1.d >= pd.Timestamp("2019-01-01")]
                daily[(cn, sn, K)] = ((T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum()
                                      .reindex(pd.date_range("2019-01-01", "2026-11-30", freq="D"), fill_value=0.0),
                                      len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2019-01-01")).days / 365.25), row)
            print(cn, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    RK.add_entries(rank_rows, rank_months)
    with open(os.path.join(RK.tmp(cache), "fill_daily.pkl"), "wb") as f:
        pickle.dump(daily, f)
    pd.set_option("display.width", 250)
    print(D.drop(columns=[c for c in D.columns if c in ("年", "落ち込み", "プラスの年", "2019-2020")]).round(2).to_string(index=False))


def record(cache):
    """results.csv に4行（見た値：BTCとETH の上位1・3・10個と、ETH だけの上位10個）"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "fill_daily.pkl"), "rb") as f:
        daily = pickle.load(f)
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for sn, K in (("BTCとETH", 1), ("BTCとETH", 3), ("BTCとETH", 10), ("ETHだけ", 10)):
        dl, tpy, r = daily[("見た値", sn, K)]
        memo = (f"値幅ブレイク（毎日9時に始値±k×前の日の値幅へ逆指値、翌朝9時に決済）の設定に、S1 の工夫（BTC の向き・10日の実現ボラ・連敗の翌日2倍）と、"
                f"逆指値の有効期限（日本時間21時・1時・5時まで、またはなし）を選べる形で足し、毎年1月に前の年までの成績で上位{K}個を選ぶ。"
                f"約定の時刻は15分足で出した（日足と全部一致）。月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・"
                f"2024〜2026 {r['2024-2026']:.2f}・2023年6月から {r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}"
                f"（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。選ばれた設定の有効期限：5時{r['締め切り5時を選んだ割合']:.0f}%・"
                f"1時{r['締め切り1時を選んだ割合']:.0f}%・21時{r['締め切り21時を選んだ割合']:.0f}%。")
        rec(グループ="約定の時刻と撤退の確かめ", 計画ID="S1F", 名前=f"値幅ブレイク＋S1の工夫＋注文の有効期限を毎年選び直す（{sn}・上位{K}個・見た値のコスト）",
            銘柄=sn.replace("だけ", ""), 時間足="日足（日本時間9時区切り）", コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分）",
            **{"1回の量": f"選んだ{K}個を同じ重み（1個あたり、1銘柄ごとにATR1本分＝資金の0.5%÷{K}。連敗の翌日2倍を選んだ設定はその日だけ2倍）"},
            メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(sn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"check": check, "explore": explore, "explore2": explore2, "run": run, "record": record}[sys.argv[2]](sys.argv[1])
