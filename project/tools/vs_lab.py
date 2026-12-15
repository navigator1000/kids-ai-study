#!/usr/bin/env python3
"""Vantage の仕様どおりの費用（買いのスワップ・逆指値のすべり）で、毎年選び直す値幅ブレイクの★を計算し直す（2026-12-14）。
決まりは research/vantage_cost.md に、流す前に書いた。

今の検証のスワップ：全銘柄の買いに年30%・365日割りを、入った日ごとに同じだけ引く（vb_lab.SWAP）。売りは0。
Vantage の仕様：買いは BTC 年25.0%・ETH 年35.0%・SOL 年11.67%（360日割り）、売りは0。足の日付の曜日で、月〜木は1晩分、
  金は3晩分、土日は0（challenge_notify.py・line_notify.py の SCHED と同じ）。日足では入った時刻がわからないので、
  買いは全部払うとみなす（少し厳しめ）。ニセ（始値で入る）も同じ決まりで払う。
すべり：入る時だけ、入った値の slip だけ不利になる（買いも売りも）。コストに足すので、コスト2倍の確かめでは2倍になる。
差し込み方：s1_lab.base（two_lab・cb_lab が使う「1つの設定・1銘柄の毎日の R」）を包み、取引のあった日の R から
  （新しいスワップ − 今のスワップ）÷ATR を引く。量の工夫（2連敗で2倍など）はこのあとに掛かるので、スワップも同じ倍率になる。
ニセと入れ替えの種は cb_lab.py と同じ。だから「今の費用」の数字は research/coinbase_check/wf.csv の A：Binance と同じになる（check）。

第2部（combo）：ロング比率の逆張り（ls2_lab の今の決まり、LS・LSH）と、値幅ブレイクとの組み合わせ（combo_lab、MIX）も同じ費用の組で流す。
  ls2_lab.path を包み、買いを持った9時の足ごとのスワップの単位に（新しい1晩分×曜日の倍率）÷（今の1晩分）を掛ける。
  すべりは逆指値で入る値幅ブレイクの部分だけ（ロング比率は9時の成行で入る）。

第3部（s1f）：注文の有効期限の形（fill_lab.run と同じ計算、S1F）も同じ費用の組で流す。fill_lab の base_fx（有効期限より後の約定を
  見送る）が呼ぶ fill_lab._orig を base_vs にして、見送る処理の手前でスワップを入れ替える。すべりは第1部と同じくコストに足す。
  入れ替え200回は本番と今の費用で流す（cb_lab.rank_mix と同じ種、コインベースの約定の時刻は1時間足から）。

使い方：python3 -I -W ignore project/tools/vs_lab.py <キャッシュ> unit | run [組の名前…] | check | summary | combo [組の名前…] | combo_check
       | combo_summary | s1f [組の名前…] | s1f_unit | s1f_check | s1f_summary
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cb_lab as CB  # noqa: E402  （読み込むと two_lab の日足づくりがコインベースのキャッシュにも対応する）

VB, WL, RK, L, P, TL = CB.VB, CB.WL, CB.RK, CB.L, CB.P, CB.TL
OUT = os.path.join(HERE, "..", "research", "vantage_cost")
RATE = {"BTC": 25.0, "ETH": 35.0, "SOL": 11.67}   # 買いのスワップ（年率%・360日割り）
FRI3 = (1, 1, 1, 1, 3, 0, 0)                       # 足の日付の曜日（月〜日）ごとの晩の数
VARIANTS = {
    "今の費用": dict(rate=None, sched=(1,) * 7, slip=0.0),
    "仕様どおり": dict(rate=RATE, sched=FRI3, slip=0.0),
    "仕様どおり＋すべり0.02%": dict(rate=RATE, sched=FRI3, slip=0.0002),
    "仕様どおり＋すべり0.05%": dict(rate=RATE, sched=FRI3, slip=0.0005),
    "土日にもつく場合": dict(rate=RATE, sched=(1, 1, 1, 1, 3, 1, 1), slip=0.0),
}
MAIN = "仕様どおり"
CUR = dict(VARIANTS["今の費用"])
OLD = VB.SWAP / 36500   # 今の検証の1晩分（入った値に対する割合）
_prev = L.base          # two_lab が入れた s1_lab.base（P._base）


def base_vs(F, a, st, cost, DR, shift=0):
    """s1_lab.base の R の、買いのスワップだけを CUR の決まりに入れ替える（rate が None なら何もしない）。"""
    R, hit = _prev(F, a, st, cost, DR, shift)
    if st[2] > 0 and CUR["rate"] is not None:
        f = F[a]
        e = f["o"] if shift else f["o"] + st[0] * f["rng"]
        new = CUR["rate"][a] / 36000 * np.asarray(CUR["sched"], float)[f["dow"]]
        with np.errstate(invalid="ignore", divide="ignore"):
            adj = np.nan_to_num((new - OLD) * e / f["atr"])
        R = np.where(hit, R - adj, R)
    return R, hit


L.base = base_vs


def rid(fam, form, sn, K):
    """ランキングの id（RB-ETH-1・S1W2-BE-3 など）"""
    return f"{fam}{'2' if form == '2回' else ''}-{'ETH' if sn == 'ETHだけ' else 'BE'}-{K}"


def star(r):
    return (r["安定度"] >= 1.0 and r["安定度"] > r["ニセの95点"] and r["2021-2023"] >= 0.5
            and r["2024-2026"] >= 0.5 and r["コスト2倍"] >= 0.5)


def unit(cache):
    """スワップの差し込みを、毎日の R を式から直接計算したものと比べる。曜日の向きも見る。"""
    CUR.update(VARIANTS[MAIN])
    cost = TL.COSTS["見た値"]
    worst, n = 0.0, 0
    for h in (0, 12):
        F = TL.load(cache, ("BTC", "ETH"), h)
        DR = L.dirs(F)
        f = F["ETH"]
        print(TL.JST[h], "の足の日付と曜日（月＝0）", [(str(d.date()), int(w)) for d, w in zip(f["idx"][-3:], f["dow"][-3:])])
        sts = [P.family("RB", 1)[i] for i in (0, 37, 100, 143, 201, 287)] + [P.family("S1W", 2)[i] for i in (5, 999, 2000)]
        for a in ("BTC", "ETH"):
            f = F[a]
            for st in sts:
                for shift in (0, 123):
                    R, hit = L.base(F, a, st, cost, DR, shift)
                    _, hit0 = P._base(F, a, st[:6], cost, DR, shift)
                    assert (hit == hit0).all()
                    k, s = st[0], st[2]
                    e = f["o"] if shift else f["o"] + s * k * f["rng"]
                    sw = RATE[a] / 36000 * np.asarray(FRI3, float)[f["dow"]] * e if s > 0 else 0.0
                    with np.errstate(invalid="ignore", divide="ignore"):
                        Rd = np.nan_to_num(np.where(hit, (s * (f["c"] - e) - cost[a] * e - sw) / f["atr"], 0.0))
                    worst = max(worst, float(np.abs(R - Rd).max()))
                    n += int(hit.sum())
            # 金曜の買いは平日の3倍、土日は0になっているか（スワップの分だけを取り出して見る）
            st = P.family("RB", 1)[0]   # 買い・工夫なし
            R1, hit = L.base(F, a, st, cost, DR)
            CUR.update(rate=None)
            R0, _ = L.base(F, a, st, cost, DR)
            CUR.update(VARIANTS[MAIN])
            e = f["o"] + st[0] * f["rng"]
            with np.errstate(invalid="ignore", divide="ignore"):
                per = np.where(hit, (R0 - R1) * f["atr"] / e + OLD, np.nan)   # その日の新しいスワップ（入った値に対する割合）
            got = {w: float(np.nanmedian(per[f["dow"] == w]) * 100) for w in range(7)}
            print(TL.JST[h], a, "曜日ごとの1回のスワップ（%、月〜日）", {w: round(v, 4) for w, v in got.items()})
    print("式から直接計算した R との差の最大", worst, "取引の数", n)


def run(cache, names=None):
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    names = names or list(VARIANTS)
    wpath, mpath = os.path.join(OUT, "wf.csv"), os.path.join(OUT, "mix.csv")
    rows = [r for r in (pd.read_csv(wpath).to_dict("records") if os.path.exists(wpath) else []) if r["組"] not in names]
    mrows = pd.read_csv(mpath).to_dict("records") if os.path.exists(mpath) and MAIN not in names else []
    for name in names:
        CUR.update(VARIANTS[name])
        for cn, cost0 in TL.COSTS.items():
            cost = {a: v + CUR["slip"] for a, v in cost0.items()}
            for fam in ("RB", "S1W"):
                for sn, coins in TL.SETS.items():
                    t0 = time.time()
                    ST = P.family(fam, len(coins))
                    n = len(ST)
                    S = {h: TL.Session(cache, coins, h, ST, cost, null=True) for h in (0, 12)}
                    C = {h: TL.Session(cb, coins, h, ST, cost) for h in (0, 12)} if name == MAIN else None
                    yen = {a: RK.yen_r(pd.Series(S[0].F[a]["atr"]).dropna().iloc[-1], a) for a in coins}
                    for form, hs in CB.FORMS.items():
                        for K in TL.KS4:
                            # ニセ：cb_lab.run と同じ種・同じ順で、4本のずらしから1本ずつ選ぶ
                            rng = np.random.default_rng(zlib.crc32(f"cb{form}{cn}{fam}{sn}{K}".encode()))
                            nl = []
                            for _ in range(L.NNULL):
                                xs = 0.0
                                for h in hs:
                                    zc = rng.integers(0, 4, n)
                                    Z = S[h].NZ[zc, np.arange(n)]
                                    xs = xs + CB.apply(WL.walk(Z, K)[1], Z)
                                nl.append(WL._st(xs / len(hs)))
                            nl = np.array(nl)
                            pk = {h: WL.walk(S[h].R, K)[1] for h in hs}
                            x = sum(CB.apply(pk[h], S[h].R) for h in hs) / len(hs)
                            x2 = sum(CB.apply(pk[h], S[h].R2) for h in hs) / len(hs)
                            r = WL._row(x)
                            row = dict(組=name, コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K, id=rid(fam, form, sn, K), **r,
                                       安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), コスト2倍=WL._st(x2),
                                       ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                       ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                       **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                       始める資金=len(hs) * max(yen[a] for a in coins) * K / RK.RISK)
                            row["判定"] = "★" if star(row) else "×"
                            rows.append(row)
                            if C is not None:
                                # 入れ替え200回：cb_lab.mix と同じ種。学ぶ値段を月ごとに半々で入れ替え、Binance の値段で取引
                                rngm = np.random.default_rng(zlib.crc32(f"cbmix{form}{cn}{fam}{sn}{K}".encode()))
                                res = []
                                for _ in range(L.NNULL):
                                    u = rngm.random(S[0].R.shape[1]) < 0.5
                                    pm = {h: WL.walk(np.where(u[None, :], C[h].R, S[h].R), K)[1] for h in hs}
                                    xm = sum(CB.apply(pm[h], S[h].R) for h in hs) / len(hs)
                                    xm2 = sum(CB.apply(pm[h], S[h].R2) for h in hs) / len(hs)
                                    rm = WL._row(xm)
                                    res.append(dict(安定度=rm["安定度"], 前=rm["2021-2023"], 後=rm["2024-2026"], 倍=WL._st(xm2)))
                                M = pd.DataFrame(res)
                                ok = (M.安定度 >= 1.0) & (M.前 >= 0.5) & (M.後 >= 0.5) & (M.倍 >= 0.5)
                                mrows.append(dict(コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K, id=row["id"],
                                                  安定度_10点=float(M.安定度.quantile(0.1)), 安定度_中央値=float(M.安定度.median()),
                                                  安定度_90点=float(M.安定度.quantile(0.9)), 星の条件を満たす割合=100 * float(ok.mean())))
                    print(name, cn, fam, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
                    pd.DataFrame(rows).to_csv(wpath, index=False)   # 途中でも残す
                    if mrows:
                        pd.DataFrame(mrows).to_csv(mpath, index=False)
    summary()


def check():
    """「今の費用」の64行が coinbase_check の wf.csv（A：Binance）と同じか。"""
    D = pd.read_csv(os.path.join(OUT, "wf.csv"))
    W = pd.read_csv(os.path.join(CB.OUT, "wf.csv"))
    W = W[W.組 == "A：Binance"]
    k = ["コスト", "家族", "銘柄", "形", "選ぶ数"]
    j = D[D.組 == "今の費用"].merge(W, on=k, suffixes=("", "_cb"))
    print("行", len(j), "／ coinbase_check の A", len(W))
    for c in ("安定度", "ニセの95点", "コスト2倍", "安定度_2023年6月から", "2021-2023", "2024-2026"):
        print(c, "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_cb"]))))
    print("判定が違う行", int((j["判定"] != j["判定_cb"]).sum()))


WHY = ["ニセの95点", "2021-2023", "2024-2026"]   # summary.csv に本番の組だけ足す列


def summary():
    D = pd.read_csv(os.path.join(OUT, "wf.csv"))
    names = [v for v in VARIANTS if v in set(D.組)]
    k = ["コスト", "家族", "銘柄", "形", "選ぶ数", "id"]
    S = D[D.組 == names[0]][k].copy()
    for v in names:
        d = D[D.組 == v].set_index(k)
        S = S.join(d[["安定度", "コスト2倍", "安定度_2023年6月から", "判定"]].rename(columns=lambda c: f"{c}｜{v}"), on=k)
    S = S.join(D[D.組 == MAIN].set_index(k)[WHY].rename(columns=lambda c: f"{c}｜{MAIN}"), on=k)   # ★を外した理由をメモに書くため
    mp = os.path.join(OUT, "mix.csv")
    if os.path.exists(mp):
        M = pd.read_csv(mp).set_index(["コスト", "id"])["星の条件を満たす割合"].rename("入れ替えで星の割合｜" + MAIN)
        S = S.join(M, on=["コスト", "id"])
        X = pd.read_csv(os.path.join(CB.OUT, "mix.csv"))
        X["id"] = [rid(f, fo, s, K_) for f, fo, s, K_ in zip(X.家族, X.形, X.銘柄, X.選ぶ数)]
        S = S.join(X.set_index(["コスト", "id"])["星の条件を満たす割合"].rename("入れ替えで星の割合｜前"), on=["コスト", "id"])
    if os.path.exists(os.path.join(OUT, "s1f.csv")):
        S = pd.concat([S, s1f_wide()], ignore_index=True)   # 第3部の S1F も同じ形で足す（rank_lab.build が★の付け直しに読む）
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.set_option("display.width", 400)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 60)
    show = ["コスト", "id"] + [f"安定度｜{v}" for v in names] + [f"判定｜{v}" for v in names]
    print(S[show].round(3).to_string(index=False))
    print(D.groupby(["組", "コスト"], sort=False).判定.apply(lambda v: int((v == "★").sum())).to_string())


def ls_path(_path, swap):
    """ls2_lab.path を包む：買いを持った9時の足ごとのスワップの単位に（新しい1晩分×曜日の倍率）÷（今の1晩分）を掛ける。"""
    dows = {}

    def path_vs(F, G, a, st, shift=0):
        g, cu, su, ent, run_, fin = _path(F, G, a, st, shift)
        if CUR["rate"] is not None:
            if a not in dows:
                dows[a] = pd.DatetimeIndex(F[a]["idx"]).dayofweek.to_numpy()
            su = su * (CUR["rate"][a] / 36000 * np.asarray(CUR["sched"], float)[dows[a]]) / (swap / 36500)
        return g, cu, su, ent, run_, fin
    return path_vs


def combo_unit(cache):
    """ロング比率の逆張りのスワップの入れ替えを確かめる：持った足ごとのスワップを取り出し、曜日ごとに仕様どおりか見る。"""
    import combo_lab as CO
    L2 = CO.L2
    pv = ls_path(L2.path, L2.SWAP)
    F, G, ST, *_ = L2.prep(cache)
    CUR.update(VARIANTS[MAIN])
    for a in ("ETH", "SOL"):
        dow = pd.DatetimeIndex(F[a]["idx"]).dayofweek.to_numpy()
        got = {w: [] for w in range(7)}
        worst = 0.0
        for st in [t for t in ST if t[0] == "全体" and t[5] in L2.HOLD_K][:24]:
            p0, p1 = L2.path(F, G, a, st), pv(F, G, a, st)
            r0, r1 = L2.r_of(p0, 0.001), L2.r_of(p1, 0.001)
            su = p0[2]
            held = su > 0
            per = (r0 - r1)[held] / su[held] + L2.SWAP / 36500        # その足の新しい1晩分（入った値に対する割合）
            want = RATE[a] / 36000 * np.asarray(FRI3, float)[dow[held]]
            worst = max(worst, float(np.abs(per - want).max()) if held.any() else 0.0)
            for w in range(7):
                got[w] += list(per[dow[held] == w])
        print(a, "式との差の最大", worst, "曜日ごとの1晩分（%、月〜日）",
              {w: round(float(np.median(v)) * 100, 4) if v else None for w, v in got.items()}, "買いを持った足の数", sum(len(v) for v in got.values()))


def combo(cache, names=None):
    """第2部：ロング比率の逆張り（LS・LSH、ls2_lab.evaluate）と組み合わせ（MIX、combo_lab.run と同じ計算）。"""
    import combo_lab as CO   # two_lab は読み込み済みなので、L.base は base_vs のまま
    L2 = CO.L2
    assert L.base is base_vs
    _path = L2.path
    L2.path = ls_path(_path, L2.SWAP)
    os.makedirs(OUT, exist_ok=True)
    names = names or list(VARIANTS)
    lpath, cpath = os.path.join(OUT, "ls.csv"), os.path.join(OUT, "combo.csv")
    keep = lambda pth: [r for r in (pd.read_csv(pth).to_dict("records") if os.path.exists(pth) else []) if r["費用の組"] not in names]  # noqa: E731
    lrows, crows = keep(lpath), keep(cpath)
    base = {cn: dict(v) for cn, v in TL.COSTS.items()}
    F, G, ST, yen, CS, top1, cheap = L2.prep(cache)
    sid = {"全体（前の形）": "LS", "全体＋続ける": "LSH"}
    for name in names:
        t0 = time.time()
        CUR.update(VARIANTS[name])
        D = L2.collect(F, G, ST)   # ロング比率の逆張り。すべりは足さない（L2.COSTS はそのまま）
        for gname in sid:
            gi = np.array([i for i, st in enumerate(ST) if L2.GROUPS[gname](st)])
            for cn in L2.COSTS:
                for sn in L2.SETS:
                    for K in L2.KS:
                        row = L2.evaluate(D, ST, gname, gi, cn, sn, K, yen, CS, top1, cheap)[0]
                        lrows.append(dict(費用の組=name, id=f"{sid[gname]}-{L2.SID[sn][0]}-{K}", **row))
        # 組み合わせの LSH の部品（combo_lab.lsh_parts と同じ。上の D を使う）
        gi = np.array([i for i, st in enumerate(ST) if L2.GROUPS["全体＋続ける"](st)])
        LP = {}
        for cn in L2.COSTS:
            for rule, (walkfn, tag) in CO.RULES.items():
                R, R2 = D["real"][cn]["ETH"][gi], D["dbl"][cn]["ETH"][gi]
                NZ, VV = D["nul"][cn]["ETH"][:, gi], np.any([D["V"]["ETH"][gi]], axis=0)
                rng = np.random.default_rng(zlib.crc32(f"{tag}全体＋続ける{cn}ETHだけ1".encode()))
                x, pk = walkfn(R, VV, 1)
                x2 = np.full(len(x), np.nan)
                for b, top in pk.items():
                    e = min(b + 12, L2.M1)
                    x2[b - L2.T0:e - L2.T0] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                nl = []
                for _ in range(L2.NNULL):
                    zc = rng.integers(0, 4, len(gi))
                    nl.append(walkfn(NZ[zc, np.arange(len(gi))], VV, 1)[0])
                LP[(cn, rule)] = dict(x=x, x2=x2, nl=np.array(nl))
        for cn in base:
            TL.COSTS[cn] = {a: v + CUR["slip"] for a, v in base[cn].items()}   # すべりは値幅ブレイクの部分だけ
            try:
                RP, _ = CO.rb_parts(cache, cn)
            finally:
                TL.COSTS[cn] = base[cn]
            for rule in CO.RULES:
                lp = LP[(cn, rule)]
                part = {nm: dict(x=RP[nm]["x"][CO.N0:], x2=RP[nm]["x2"][CO.N0:], nl=RP[nm]["nl"][:, CO.N0:]) for nm in RP}
                part["LSH"] = lp
                for cb, (wts, capn) in CO.COMBOS.items():
                    if rule == "前の決まり" and "LSH" not in wts:
                        continue
                    x = sum(w * part[p_]["x"] for p_, w in wts.items())
                    x2 = sum(w * part[p_]["x2"] for p_, w in wts.items())
                    nl = sum(w * part[p_]["nl"] for p_, w in wts.items())
                    crows.append(dict(費用の組=name, コスト=cn, ロング比率の選び方=rule, 形=cb, id=CO.META.get(cb, {}).get("id", ""),
                                      **CO.stats(x, x2, nl)))
        pd.DataFrame(lrows).to_csv(lpath, index=False)
        pd.DataFrame(crows).to_csv(cpath, index=False)
        print(name, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    L2.path = _path
    combo_summary()


def combo_check():
    """「今の費用」が ls_ratio2/wf.csv・combo/summary.csv と同じか。"""
    res = os.path.join(HERE, "..", "research")
    Ls, W = pd.read_csv(os.path.join(OUT, "ls.csv")), pd.read_csv(os.path.join(res, "ls_ratio2", "wf.csv"))
    k = ["組", "コスト", "銘柄", "選ぶ数"]
    j = Ls[Ls.費用の組 == "今の費用"].merge(W, on=k, suffixes=("", "_前"))
    print("ロング比率：行", len(j))
    for c in ("安定度_2023年から", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "2023-2024", "2025-2026"):
        print(" ", c, "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_前"]))))
    print("  判定が違う行", int((j["判定"] != j["判定_前"]).sum()))
    C, S = pd.read_csv(os.path.join(OUT, "combo.csv")), pd.read_csv(os.path.join(res, "combo", "summary.csv"))
    k = ["コスト", "ロング比率の選び方", "形"]
    j = C[C.費用の組 == "今の費用"].merge(S, on=k, suffixes=("", "_前"))
    print("組み合わせ：行", len(j), "／前", len(S))
    for c in ("安定度_2023年から", "安定度_2023年6月から", "コスト2倍", "ニセの95点", "2023-2024", "2025-2026"):
        print(" ", c, "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_前"]))))
    print("  判定が違う行", int((j["判定"] != j["判定_前"]).sum()))


def combo_summary():
    pd.set_option("display.width", 400)
    pd.set_option("display.max_rows", 300)
    C = pd.read_csv(os.path.join(OUT, "combo.csv"))
    c = C[C.ロング比率の選び方 == "今の決まり"]
    for v in ("安定度_2023年6月から", "安定度_2023年から", "コスト2倍"):
        print(v)
        print(c.pivot_table(index=["コスト", "形"], columns="費用の組", values=v, sort=False)[[x for x in VARIANTS if x in set(c.費用の組)]]
              .round(3).to_string())
    print(c.pivot_table(index=["コスト", "形"], columns="費用の組", values="判定", aggfunc="first", sort=False).to_string())
    Ls = pd.read_csv(os.path.join(OUT, "ls.csv"))
    d = Ls[Ls.銘柄 == "ETHだけ"]
    for v in ("安定度_2023年6月から", "安定度_2023年から", "コスト2倍"):
        print("ロング比率（ETH だけ）", v)
        print(d.pivot_table(index=["コスト", "id"], columns="費用の組", values=v, sort=False)[[x for x in VARIANTS if x in set(d.費用の組)]]
              .round(3).to_string())


# ---- 第3部：注文の有効期限の形（S1F） ----
DEADS = ("なし", "21時", "1時", "5時")


def s1f_setup():
    """fill_lab を読み込み、有効期限で見送る処理（base_fx）の手前に base_vs を入れる。fill_lab は読み込むと
    s1_lab.base を base_fx にし、base_fx は fill_lab._orig（もとは prep_lab._base）を呼ぶ。終わったら L.base を base_vs に戻す。"""
    import fill_lab as FX
    assert _prev is P._base and FX.COSTS == TL.COSTS
    FX._orig = base_vs
    L.base = FX.base_fx
    return FX


def s1f_sets(coins):
    return [st + (c, "なし") for st in P.family("S1W", len(coins)) for c in DEADS]


def s1f_mats(F, DR, cal, coins, ST, cost, full=True):
    """fill_lab.run と同じ（設定×月）の並び：本物・コスト2倍・ニセ（4本のずらし）。full=False なら本物だけ。"""
    R = np.array([L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal)) for st in ST])
    if not full:
        return R
    c2 = {a: 2 * v for a, v in cost.items()}
    R2 = np.array([L.monthly(F, L.setting_parts(F, coins, st, c2, DR, cal)) for st in ST])
    NZ = np.array([[L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal, {a: L.shift_of(F, a, st, z) for a in coins}))
                    for st in ST] for z in range(1, 5)])
    return R, R2, NZ


def s1f(cache, names=None):
    """第3部：S1F を費用の組ごとに流す（ニセ200回・コスト2倍）。本番と今の費用では入れ替え200回も。"""
    FX = s1f_setup()
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    names = names or list(VARIANTS)
    path, mpath = os.path.join(OUT, "s1f.csv"), os.path.join(OUT, "s1f_mix.csv")
    rows = [r for r in (pd.read_csv(path).to_dict("records") if os.path.exists(path) else []) if r["組"] not in names]
    mrows = [r for r in (pd.read_csv(mpath).to_dict("records") if os.path.exists(mpath) else []) if r["組"] not in names]
    F, DR, cal, _ = FX.setup(cache)                     # Binance：約定の時刻は15分足から
    IB = dict(FX.INTRA)
    FC, DRC, calC = P.setup(cb, ("BTC", "ETH"))         # コインベース：約定の時刻は1時間足から（cb_lab.rank_mix と同じ）
    FX.INTRA.clear()
    CB.intra_1h(FC, CB.frames_1h(cb, ("BTC", "ETH")))
    IC = dict(FX.INTRA)
    yen = {a: RK.yen_r(pd.Series(F[a]["atr"]).dropna().iloc[-1], a) for a in F}
    for name in names:
        CUR.update(VARIANTS[name])
        for cn, cost0 in FX.COSTS.items():
            cost = {a: v + CUR["slip"] for a, v in cost0.items()}
            for sn, coins in FX.SETS.items():
                t0 = time.time()
                ST = s1f_sets(coins)
                FX.INTRA.clear()
                FX.INTRA.update(IB)
                R, R2, NZ = s1f_mats(F, DR, cal, coins, ST, cost)
                rng = np.random.default_rng(zlib.crc32(f"fx{cn}{sn}".encode()))   # fill_lab.run と同じ種・同じ順
                sid = "ETH" if sn == "ETHだけ" else "BE"
                for K in FX.KS4:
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
                    row = dict(組=name, コスト=cn, 家族="S1F", 銘柄=sn, 形="1回", 選ぶ数=K, id=f"S1F-{sid}-{K}", **r,
                               安定度_2023年6月から=VB.stab(x[L.W0 - 24:]), コスト2倍=WL._st(x2),
                               ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)), ニセが本物以上=int((nl >= r["安定度"]).sum()),
                               **{f"締め切り{c}を選んだ割合": 100 * np.mean([p[6] == c for p in allp]) for c in DEADS[1:]},
                               **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                               始める資金=max(yen[a] for a in coins) * K / RK.RISK)
                    row["判定"] = "★" if star(row) else "×"
                    rows.append(row)
                if name in (MAIN, "今の費用"):
                    FX.INTRA.clear()
                    FX.INTRA.update(IC)
                    RC = s1f_mats(FC, DRC, calC, coins, ST, cost, full=False)
                    for K in FX.KS4:
                        mrows.append(dict(組=name, コスト=cn, 銘柄=sn, 選ぶ数=K, id=f"S1F-{sid}-{K}",
                                          **CB._mix([R], [RC], [R2], K, f"cbrankS1F{cn}{sn}{K}")))
                print(name, cn, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
                pd.DataFrame(rows).to_csv(path, index=False)   # 途中でも残す
                if mrows:
                    pd.DataFrame(mrows).to_csv(mpath, index=False)
    FX.INTRA.clear()
    FX.INTRA.update(IB)
    L.base = base_vs
    s1f_summary()


def s1f_unit(cache):
    """S1F のスワップの差し込みを、毎日の R を式から直接計算したものと比べる。有効期限より後の約定の日は0か、曜日ごとの値も見る。"""
    FX = s1f_setup()
    CUR.update(VARIANTS[MAIN])
    cost = TL.COSTS["見た値"]
    F, DR, cal, _ = FX.setup(cache)
    sts = [P.family("S1W", 2)[i] + (c, "なし") for i in (5, 999, 2000) for c in DEADS] + \
          [P.family("RB", 1)[i] + (c, "なし") for i in (0, 143, 287) for c in DEADS]
    worst, n, nlate = 0.0, 0, 0
    for a in ("BTC", "ETH"):
        f = F[a]
        for st in sts:
            for shift in (0, 123):
                R, hit = L.base(F, a, st, cost, DR, shift)
                _, hit0 = P._base(F, a, st[:6], cost, DR, shift)
                k, s = st[0], st[2]
                slot = FX.INTRA[(a, k, s)][0]
                late = ((np.roll(slot, shift) if shift else slot) >= FX.CUTS[st[6]])
                assert (hit == (hit0 & ~late)).all()
                e = f["o"] if shift else f["o"] + s * k * f["rng"]
                sw = RATE[a] / 36000 * np.asarray(FRI3, float)[f["dow"]] * e if s > 0 else 0.0
                with np.errstate(invalid="ignore", divide="ignore"):
                    Rd = np.nan_to_num(np.where(hit, (s * (f["c"] - e) - cost[a] * e - sw) / f["atr"], 0.0))
                worst = max(worst, float(np.abs(R - Rd).max()))
                n += int(hit.sum())
                nlate += int((hit0 & late).sum())
                assert (R[hit0 & late] == 0).all()
        st = P.family("RB", 1)[0] + ("5時", "なし")   # 買い・工夫なし・5時まで
        R1, hit = L.base(F, a, st, cost, DR)
        CUR.update(rate=None)
        R0, _ = L.base(F, a, st, cost, DR)
        CUR.update(VARIANTS[MAIN])
        e = f["o"] + st[0] * f["rng"]
        with np.errstate(invalid="ignore", divide="ignore"):
            per = np.where(hit, (R0 - R1) * f["atr"] / e + OLD, np.nan)
        print(a, "5時までの形の曜日ごとの1回のスワップ（%、月〜日）",
              {w: round(float(np.nanmedian(per[f["dow"] == w]) * 100), 4) for w in range(7)})
    L.base = base_vs
    print("式から直接計算した R との差の最大", worst, "取引の数", n, "有効期限より後で見送った数", nlate)


def s1f_check():
    """「今の費用」が research/fill_time/wf.csv と、入れ替えが research/rank/robust.csv の S1F と同じか。"""
    res = os.path.join(HERE, "..", "research")
    D = pd.read_csv(os.path.join(OUT, "s1f.csv"))
    W = pd.read_csv(os.path.join(res, "fill_time", "wf.csv"))
    W["判定"] = ["★" if star(r) else "×" for r in W.to_dict("records")]
    j = D[D.組 == "今の費用"].merge(W, on=["コスト", "銘柄", "選ぶ数"], suffixes=("", "_前"))
    print("行", len(j), "／前", len(W))
    for c in ("安定度", "ニセの平均", "ニセの95点", "コスト2倍", "安定度_2023年6月から", "2021-2023", "2024-2026", "締め切り5時を選んだ割合"):
        print(" ", c, "差の最大", float(np.nanmax(np.abs(j[c] - j[c + "_前"]))))
    print("  判定が違う行", int((j["判定"] != j["判定_前"]).sum()))
    E = pd.read_csv(os.path.join(res, "rank", "ranking.csv"))
    E = E[E.id.str.startswith("S1F")].set_index(["id", "コスト"])["★"]
    print("  ランキングの★と違う行", int(sum((r["判定"] == "★") != bool(E.loc[(r["id"], r["コスト"])]) for r in j.to_dict("records"))))
    M = pd.read_csv(os.path.join(OUT, "s1f_mix.csv"))
    X = pd.read_csv(os.path.join(res, "rank", "robust.csv"))
    X = X[X.id.str.startswith("S1F")]
    jm = M[M.組 == "今の費用"].merge(X, on=["id", "コスト"], suffixes=("", "_前"))
    print("入れ替え：行", len(jm), "／前", len(X))
    for c in ("Binanceだけ", "安定度_10点", "安定度_中央値", "安定度_90点", "入れ替えで星の割合"):
        print(" ", c, "差の最大", float(np.nanmax(np.abs(jm[c] - jm[c + "_前"]))))


def s1f_wide():
    """s1f.csv を summary.csv と同じ横の形にする。入れ替えは本番を s1f_mix.csv から、前を research/rank/robust.csv から。"""
    D = pd.read_csv(os.path.join(OUT, "s1f.csv"))
    names = [v for v in VARIANTS if v in set(D.組)]
    k = ["コスト", "家族", "銘柄", "形", "選ぶ数", "id"]
    S = D[D.組 == names[0]][k].copy()
    for v in names:
        d = D[D.組 == v].set_index(k)
        S = S.join(d[["安定度", "コスト2倍", "安定度_2023年6月から", "判定"]].rename(columns=lambda c: f"{c}｜{v}"), on=k)
    S = S.join(D[D.組 == MAIN].set_index(k)[WHY].rename(columns=lambda c: f"{c}｜{MAIN}"), on=k)
    M = pd.read_csv(os.path.join(OUT, "s1f_mix.csv"))
    M = M[M.組 == MAIN].set_index(["コスト", "id"])["入れ替えで星の割合"].rename("入れ替えで星の割合｜" + MAIN)
    X = pd.read_csv(os.path.join(HERE, "..", "research", "rank", "robust.csv"))
    X = X[X.id.str.startswith("S1F")].set_index(["コスト", "id"])["入れ替えで星の割合"].rename("入れ替えで星の割合｜前")
    return S.join(M, on=["コスト", "id"]).join(X, on=["コスト", "id"])


def s1f_summary():
    pd.set_option("display.width", 400)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_columns", 60)
    S = s1f_wide()
    names = [v for v in VARIANTS if f"判定｜{v}" in S.columns]
    for c in ("安定度", "コスト2倍", "判定"):
        print(c)
        print(S[["コスト", "id"] + [f"{c}｜{v}" for v in names]].rename(columns=lambda x: x.split("｜")[-1])
              .round(3).to_string(index=False))
    print(S[["コスト", "id"] + [c for c in S.columns if c.startswith("入れ替え")]].round(1).to_string(index=False))
    D = pd.read_csv(os.path.join(OUT, "s1f.csv"))
    print(D.groupby(["組", "コスト"], sort=False).判定.apply(lambda v: int((v == "★").sum())).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    {"unit": lambda: unit(a[0]), "run": lambda: run(a[0], a[2:] or None), "check": check, "summary": summary,
     "combo": lambda: combo(a[0], a[2:] or None), "combo_unit": lambda: combo_unit(a[0]), "combo_check": combo_check, "combo_summary": combo_summary,
     "s1f": lambda: s1f(a[0], a[2:] or None), "s1f_unit": lambda: s1f_unit(a[0]), "s1f_check": s1f_check, "s1f_summary": s1f_summary}[a[1]]()
