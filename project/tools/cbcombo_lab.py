#!/usr/bin/env python3
"""ランキング1位・2位の組み合わせ（MIX-ETH-RB2LSH・MIX-ETH-RB1LSH）を、コインベースの値段と入れ替え200回で確かめる（2026-12-16）。

決まりは research/cb_combo.md（流す前に書いた）。
  部品：RB1（値幅ブレイク・9時だけ・ETH・上位1個）・RB2（1日2回・上位1個ずつ）・LSH（ロング比率の逆張り・合図が続く間は持つ・ETH・上位1個、
        今の決まり）。どれも毎年1月に選び直す。計算は combo_lab.py と同じ（vs_lab.py の第2部と同じく、費用の組で買いのスワップを入れ替える）。
  値段：値幅ブレイクは cb_lab.py のコインベースの9時・21時の日足。ロング比率の部分も同じ9時の日足で入りと決済の値段・ATR を出す
        （合図のロング比率は Binance の公開ファイルのまま）。
  3つの組：A＝Binance で選び Binance で数える、B＝コインベースで選びコインベースで数える、C＝Binance で選びコインベースで数える。
  ニセ200本：部品ごとに前と同じ種で、2つの値段に同じ乱数を使う（cb_lab.run と同じ当てはめ）。
  入れ替え200回：月ごとに学ぶ値段を半々のでたらめで決め（同じ月はどの部品も同じ取引所）、Binance の値段で数える（cb_lab._mix と同じ）。

使い方：python3 -I -W ignore project/tools/cbcombo_lab.py <キャッシュ> fetch15 | run [費用の組…] | check | summary
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vs_lab as V  # noqa: E402  （読み込むと s1_lab.base が vs_lab.base_vs になる）
import combo_lab as CO  # noqa: E402

CB, TL, WL, L, P, VB = V.CB, V.TL, V.WL, V.L, V.P, V.VB
L2 = CO.L2
OUT = os.path.join(HERE, "..", "research", "cb_combo")
NAMES = ("今の費用", "仕様どおり")
SRC = ("Binance", "コインベース")
GROUPS = {"A：Binance": ("Binance", "Binance"), "B：コインベース": ("コインベース", "コインベース"),
          "C：Binanceで選びコインベースで取引": ("Binance", "コインベース")}
FORMS = ("RB1だけ", "RB2だけ", "LSHだけ", "RB1＋LSH", "RB2＋LSH")
RBP = {"RB1": ((0,), "combo1{cn}RBETHだけ"), "RB2": ((0, 12), "two{cn}RBETHだけ")}
LTAG = "ls2全体＋続ける{cn}ETHだけ1"


def apply_ls(pk, R):
    """ロング比率の選んだ設定（年ごと）を、別の月の損益の並びに当てはめる（ls2_lab.walk と同じ足し方、2023-01 から）。"""
    out = np.full(L2.NM, np.nan)
    for b, top in pk.items():
        e = min(b + 12, L2.M1)
        out[b:e] = R[top, b:e].mean(axis=0) if len(top) else 0.0
    return out[L2.T0:L2.M1]


def fetch15(cache):
    """コインベースの ETH-USD の15分足（2021-12〜2026-11）を、新しいフォルダ <キャッシュ>_cb15 に ETH_15m.csv で保存する。"""
    dest = cache.rstrip("/") + "_cb15"
    os.makedirs(dest, exist_ok=True)
    t, t1, rows = pd.Timestamp("2021-12-01"), pd.Timestamp("2026-12-01"), []
    while t < t1:
        t2 = min(t + pd.Timedelta(minutes=15 * 300), t1)
        rows += CB._json(f"https://api.exchange.coinbase.com/products/ETH-USD/candles?granularity=900"
                         f"&start={t:%Y-%m-%dT%H:%M:%SZ}&end={t2:%Y-%m-%dT%H:%M:%SZ}")
        t = t2
        time.sleep(0.2)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
    df["t"] = pd.to_datetime(df["t"], unit="s")
    df = df.drop_duplicates("t").sort_values("t")
    df = df[(df.t >= "2021-12-01") & (df.t < "2026-12-01")]
    df[["t", "open", "high", "low", "close", "volume"]].to_csv(os.path.join(dest, "ETH_15m.csv"), index=False)
    print("15分足", len(df), df.t.iloc[0], df.t.iloc[-1], "（全部そろうと", int((t1 - pd.Timestamp("2021-12-01")) / pd.Timedelta(minutes=15)), "本）", flush=True)


def cb_feats(cache):
    """コインベースの9時の日足（ETH）と15分足。ロング比率の部品は日足の o・h・l・c・atr・idx・mi と、損切り利確の決済に15分足を使う。"""
    f = VB.feats(VB.load(cache.rstrip("/") + "_cb", "ETH"))
    f["q"] = L2.LS.q15(cache.rstrip("/") + "_cb15", "ETH", f["idx"])
    return {"ETH": f}


def lsh_mats(F, G, ST, gi):
    """ETH・全体＋続けるの設定ごとの月の損益（コストごと）・コスト2倍・ニセ4本・比率がそろった月。ls2_lab.collect と同じ計算。"""
    a = "ETH"
    n_ = len(gi)
    M = dict(real={cn: np.zeros((n_, L2.NM)) for cn in L2.COSTS}, dbl={cn: np.zeros((n_, L2.NM)) for cn in L2.COSTS},
             nul={cn: np.zeros((4, n_, L2.NM)) for cn in L2.COSTS}, V=np.zeros((n_, L2.NM), bool))
    for j, i in enumerate(gi):
        st = ST[i]
        p = L2.path(F, G, a, st)
        M["V"][j] = L2.month(F, a, p[5].astype(float)) > 0
        for cn, cost in L2.COSTS.items():
            M["real"][cn][j] = L2.month(F, a, L2.r_of(p, cost[a]) * 0.5)
            M["dbl"][cn][j] = L2.month(F, a, L2.r_of(p, 2 * cost[a]) * 0.5)
        n = int(p[5].sum())
        for z in range(1, 5):
            pz = L2.path(F, G, a, st, L2.seed_shift(a, st, z, n))
            for cn, cost in L2.COSTS.items():
                M["nul"][cn][z - 1, j] = L2.month(F, a, L2.r_of(pz, cost[a]) * 0.5)
    return M


def lsh_groups(LM, cn, gi):
    """ロング比率の部品を3つの組で（x・コスト2倍・ニセ200本・選んだ設定）。ニセは combo_lab.lsh_parts と同じ種と順。"""
    VV = LM["Binance"]["V"]
    R = {s: LM[s]["real"][cn] for s in SRC}
    R2 = {s: LM[s]["dbl"][cn] for s in SRC}
    pk = {s: L2.walk(R[s], VV, 1)[1] for s in SRC}
    rng = np.random.default_rng(zlib.crc32(LTAG.format(cn=cn).encode()))
    NL = {g: [] for g in GROUPS}
    for _ in range(L2.NNULL):
        zc = rng.integers(0, 4, len(gi))
        Z = {s: LM[s]["nul"][cn][zc, np.arange(len(gi))] for s in SRC}
        zp = {s: L2.walk(Z[s], VV, 1)[1] for s in SRC}
        for g, (ss, se) in GROUPS.items():
            NL[g].append(apply_ls(zp[ss], Z[se]))
    return {g: dict(x=apply_ls(pk[ss], R[se]), x2=apply_ls(pk[ss], R2[se]), nl=np.array(NL[g]), pk=pk[ss])
            for g, (ss, se) in GROUPS.items()}


def rb_groups(S, cn):
    """RB1・RB2 を3つの組で（2023-01 からの x・コスト2倍・ニセ200本・選んだ設定）。ニセは combo_lab.rb_parts と同じ種と順。"""
    n = len(S["Binance"][0].ST)
    pk = {s: {h: WL.walk(S[s][h].R, 1)[1] for h in (0, 12)} for s in SRC}
    out = {}
    for nm, (hs, tag) in RBP.items():
        rng = np.random.default_rng(zlib.crc32(tag.format(cn=cn).encode()))
        NL = {g: [] for g in GROUPS}
        for _ in range(L.NNULL):
            xs = {g: 0.0 for g in GROUPS}
            for h in hs:
                zc = rng.integers(0, 4, n)
                Z = {s: S[s][h].NZ[zc, np.arange(n)] for s in SRC}
                zp = {s: WL.walk(Z[s], 1)[1] for s in SRC}
                for g, (ss, se) in GROUPS.items():
                    xs[g] = xs[g] + CB.apply(zp[ss], Z[se])
            for g in GROUPS:
                NL[g].append(xs[g] / len(hs))
        for g, (ss, se) in GROUPS.items():
            x = sum(CB.apply(pk[ss][h], S[se][h].R) for h in hs) / len(hs)
            x2 = sum(CB.apply(pk[ss][h], S[se][h].R2) for h in hs) / len(hs)
            out[(nm, g)] = dict(x=x[CO.N0:], x2=x2[CO.N0:], nl=np.array(NL[g])[:, CO.N0:], pk={h: pk[ss][h] for h in hs})
    return out


def mix(S, LM, name, cn):
    """入れ替え200回：月ごとに学ぶ値段を半々で決め（どの部品も同じ）、選び直して Binance の値段で数える。★相当の条件はニセを除く4つ。"""
    nm = S["Binance"][0].R.shape[1]
    assert nm == L2.NM == LM["Binance"]["real"][cn].shape[1]
    VV = LM["Binance"]["V"]
    RL = {s: LM[s]["real"][cn] for s in SRC}
    rng = np.random.default_rng(zlib.crc32(f"cbcombo{name}{cn}".encode()))
    res = {f: [] for f in FORMS}
    for _ in range(L.NNULL):
        u = rng.random(nm) < 0.5
        pk = {h: WL.walk(np.where(u[None, :], S["コインベース"][h].R, S["Binance"][h].R), 1)[1] for h in (0, 12)}
        r = {h: CB.apply(pk[h], S["Binance"][h].R)[CO.N0:] for h in (0, 12)}
        r2 = {h: CB.apply(pk[h], S["Binance"][h].R2)[CO.N0:] for h in (0, 12)}
        pl = L2.walk(np.where(u[None, :], RL["コインベース"], RL["Binance"]), VV, 1)[1]
        part = {"RB1": (r[0], r2[0]), "RB2": ((r[0] + r[12]) / 2, (r2[0] + r2[12]) / 2),
                "LSH": (apply_ls(pl, RL["Binance"]), apply_ls(pl, LM["Binance"]["dbl"][cn]))}
        for f in FORMS:
            w = CO.COMBOS[f][0]
            x = sum(wt * part[p][0] for p, wt in w.items())
            x2 = sum(wt * part[p][1] for p, wt in w.items())
            res[f].append(dict(安定度=L2.stab(x), 前=L2.stab(x[:24]), 後=L2.stab(x[24:]), 倍=L2.stab(x2), 後半=L2.stab(x[5:])))
    rows = []
    for f in FORMS:
        R_ = pd.DataFrame(res[f])
        ok = (R_.安定度 >= 1.0) & (R_.前 >= 0.5) & (R_.後 >= 0.5) & (R_.倍 >= 0.5)
        rows.append(dict(費用の組=name, コスト=cn, 形=f, id=CO.META.get(f, {}).get("id", ""),
                         安定度_10点=float(R_.安定度.quantile(0.1)), 安定度_中央値=float(R_.安定度.median()),
                         安定度_90点=float(R_.安定度.quantile(0.9)), 安定度_2023年6月から_中央値=float(R_.後半.median()),
                         コスト2倍_中央値=float(R_.倍.median()), 入れ替えで星相当の割合=100 * float(ok.mean()),
                         安定度が1以上の割合=100 * float((R_.安定度 >= 1.0).mean()), 前が0点5以上の割合=100 * float((R_.前 >= 0.5).mean()),
                         後が0点5以上の割合=100 * float((R_.後 >= 0.5).mean()), コスト2倍が0点5以上の割合=100 * float((R_.倍 >= 0.5).mean())))
    return rows


def same_share(pa, pb):
    """2つの選び方で、同じ設定を選んだ割合（年ごとの上位1個、2023〜2026年の4回）。"""
    ks = [b for b in pa if b >= L2.T0]
    return 100 * float(np.mean([len(set(np.atleast_1d(pa[b])) & set(np.atleast_1d(pb[b]))) / max(len(np.atleast_1d(pa[b])), 1) for b in ks]))


def run(cache, names=None):
    os.makedirs(OUT, exist_ok=True)
    names = names or list(NAMES)
    cb = cache.rstrip("/") + "_cb"
    _path = L2.path
    L2.path = V.ls_path(_path, L2.SWAP)
    fpath, mpath = os.path.join(OUT, "groups.csv"), os.path.join(OUT, "mix.csv")
    keep = lambda pth: [r for r in (pd.read_csv(pth).to_dict("records") if os.path.exists(pth) else []) if r["費用の組"] not in names]  # noqa: E731
    rows, mrows = keep(fpath), keep(mpath)
    try:
        F, G, ST, yen, CS, top1, cheap = L2.prep(cache)
        Fc = cb_feats(cache)
        assert (Fc["ETH"]["idx"] == F["ETH"]["idx"]).all(), "コインベースの日足の日付が Binance と違う"
        FS = {"Binance": F, "コインベース": Fc}
        gi = np.array([i for i, st in enumerate(ST) if L2.GROUPS["全体＋続ける"](st)])
        STR = P.family("RB", 1)
        for name in names:
            t0 = time.time()
            V.CUR.update(V.VARIANTS[name])
            LM = {s: lsh_mats(FS[s], G, ST, gi) for s in SRC}
            assert (LM["Binance"]["V"] == LM["コインベース"]["V"]).all(), "比率がそろった月が2つの値段で違う"
            print(name, "ロング比率の部品", f"{time.time() - t0:.0f}秒", flush=True)
            for cn in TL.COSTS:
                S = {s: {h: TL.Session(c_, ("ETH",), h, STR, TL.COSTS[cn], null=True) for h in (0, 12)}
                     for s, c_ in zip(SRC, (cache, cb))}
                part = rb_groups(S, cn)
                lp = lsh_groups(LM, cn, gi)
                for g in GROUPS:
                    pg = {nm: part[(nm, g)] for nm in RBP}
                    pg["LSH"] = lp[g]
                    for f in FORMS:
                        w = CO.COMBOS[f][0]
                        x = sum(wt * pg[p]["x"] for p, wt in w.items())
                        x2 = sum(wt * pg[p]["x2"] for p, wt in w.items())
                        nl = sum(wt * pg[p]["nl"] for p, wt in w.items())
                        row = dict(費用の組=name, コスト=cn, 組=g, 形=f, id=CO.META.get(f, {}).get("id", ""), **CO.stats(x, x2, nl))
                        if g == "B：コインベース":
                            row["LSHでAと同じ設定を選んだ割合"] = same_share(lp["A：Binance"]["pk"], lp[g]["pk"]) if "LSH" in w else np.nan
                            row["RBでAと同じ設定を選んだ割合"] = (np.mean([same_share(part[(nm, "A：Binance")]["pk"][h], part[(nm, g)]["pk"][h])
                                                                  for nm in RBP if nm in w for h in RBP[nm][0]]) if any(nm in w for nm in RBP) else np.nan)
                        rows.append(row)
                mrows += mix(S, LM, name, cn)
                print(name, cn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
            pd.DataFrame(rows).to_csv(fpath, index=False)
            pd.DataFrame(mrows).to_csv(mpath, index=False)
    finally:
        L2.path = _path
    summary()


def check():
    """組 A が前の数字（今の費用は combo/summary.csv、両方の費用の組は vantage_cost/combo.csv の今の決まりの行）と同じか。"""
    res = os.path.join(HERE, "..", "research")
    D = pd.read_csv(os.path.join(OUT, "groups.csv"))
    A = D[D.組 == "A：Binance"]
    cols = ("安定度_2023年から", "2023-2024", "2025-2026", "安定度_2023年6月から", "コスト2倍", "ニセの平均", "ニセの95点", "年", "落ち込み")
    C = pd.read_csv(os.path.join(res, "vantage_cost", "combo.csv"))
    C = C[C.ロング比率の選び方 == "今の決まり"]
    j = A.merge(C, on=["費用の組", "コスト", "形"], suffixes=("", "_前"))
    print("vantage_cost/combo.csv：行", len(j), {c: float(np.abs(j[c] - j[c + "_前"]).max()) for c in cols}, "判定の違い", int((j.判定 != j.判定_前).sum()))
    S0 = pd.read_csv(os.path.join(res, "combo", "summary.csv"))
    S0 = S0[S0.ロング比率の選び方 == "今の決まり"]
    j = A[A.費用の組 == "今の費用"].merge(S0, on=["コスト", "形"], suffixes=("", "_前"))
    print("combo/summary.csv：行", len(j), {c: float(np.abs(j[c] - j[c + "_前"]).max()) for c in cols}, "判定の違い", int((j.判定 != j.判定_前).sum()))


def summary():
    pd.set_option("display.width", 400)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_columns", 40)
    D = pd.read_csv(os.path.join(OUT, "groups.csv"))
    for v in ("安定度_2023年から", "安定度_2023年6月から", "コスト2倍", "判定"):
        print(v)
        P_ = D.pivot_table(index=["費用の組", "コスト", "形"], columns="組", values=v, aggfunc="first", sort=False)[list(GROUPS)]
        print(P_.round(3).to_string() if v != "判定" else P_.to_string())
    b = D[D.組 == "B：コインベース"]
    print(b[["費用の組", "コスト", "形", "2023-2024", "2025-2026", "ニセの95点", "LSHでAと同じ設定を選んだ割合", "RBでAと同じ設定を選んだ割合"]].round(3).to_string(index=False))
    M = pd.read_csv(os.path.join(OUT, "mix.csv"))
    print(M.round(3).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    {"fetch15": lambda: fetch15(a[0]), "run": lambda: run(a[0], a[2:] or None), "check": check, "summary": summary}[a[1]]()
