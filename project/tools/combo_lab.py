#!/usr/bin/env python3
"""値幅ブレイクの★と、ロング比率の逆張り（合図が続く間は持つ形）を同時に回す形を、正直な形で確かめる（2026-12-13）。

ねらい：値幅ブレイクの回し方（回の数・持つ時間・決済の時刻）を変えても、今の少ない資金の★（RB2-ETH-1、約7.8万円）を超えなかった。
そこで、値幅ブレイクとほとんど同じ動きをしない「全体の口座のロング比率の逆張り」（LSH-ETH-1、約3.9万円）を同時に回す形を確かめる。
前の確かめ（ls2_lab.py）では、★に25%〜半分足すと良くなったが、足す割合は後から決めていた。この回は割合を資金の比で決める。

決まり（流す前に決めたもの）
  部品：どれも毎年1月に選び直す正直な形のまま（前の検証と同じ数字になることを確かめる）。
    RB1＝値幅ブレイク・9時だけ・ETH・上位1個（3.9万円）　RB2＝1日2回（9時と21時）・上位1個ずつ（7.8万円、今の少ない資金の★）
    RB3＝1日3回（9時・15時・21時）・上位1個ずつ（11.7万円）　LSH＝ロング比率の逆張り・合図が続く間は持つ・ETH・上位1個（3.9万円）
  組み合わせ：0.01ロットで回すと、どの部品も1回の取引の損失の目安（ATR1本分）は同じ約194円。資金をそのまま足すので、配分は資金の比で決まる。
    RB2＋LSH＝2対1（11.7万円）、RB1＋LSH＝1対1（7.8万円）。後から割合を選ばない。
  期間：ロング比率のデータが2021年12月からなので、2023年1月〜2026年11月（ls2_lab.py と同じ）。
  ニセ：部品ごとのニセ（入る日をずらした形の選び直し）200本を、同じ番号どうしで組み合わせる。RB2・RB3・LSH のニセは前の検証と同じ種で作る。
  判定：ls2_lab.py と同じ「★相当（参考）」の線（2023年1月から1.0以上・ニセの95%点より上・2023〜24年と2025〜26年が0.5以上・
        コスト2倍で0.5以上）。2019年からの★の確かめはできない。
  ロング比率の選び方：ランキングに載せている今の決まり（比率がそろった月だけで数える）を本筋にし、前の決まり（すべての月で数える）の数字も出す。

使い方：python3 -I -W ignore project/tools/combo_lab.py <キャッシュ> run|rank_add [id,...]|record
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
import wf_lab as WL  # noqa: E402
import rank_lab as RK  # noqa: E402
import s1_lab as L  # noqa: E402
import prep_lab as P  # noqa: E402
import two_lab as TL  # noqa: E402  （読み込むと L.base を P._base にする）
import ls2_lab as L2  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "combo")
N0 = 48                                   # 値幅ブレイクの月の並び（2019-01 が0）での 2023-01
NMO = L2.M1 - L2.T0                       # 2023-01〜2026-11 の47か月
RULES = {"今の決まり": (L2.walk, "ls2"), "前の決まり": (L2.walk_old, "ls2old")}
COMBOS = {   # 名前：（部品と重み、始める資金に使う部品）
    "RB1だけ": ({"RB1": 1.0}, ("RB1",)),
    "LSHだけ": ({"LSH": 1.0}, ("LSH",)),
    "RB2だけ": ({"RB2": 1.0}, ("RB2",)),
    "RB3だけ": ({"RB3": 1.0}, ("RB3",)),
    "RB1＋LSH": ({"RB1": 0.5, "LSH": 0.5}, ("RB1", "LSH")),
    "RB2＋LSH": ({"RB2": 2 / 3, "LSH": 1 / 3}, ("RB2", "LSH")),
}
CAP_N = {"RB1": 1, "RB2": 2, "RB3": 3, "LSH": 1}   # 0.01ロットの約194円が資金の0.5%になる資金の何倍か


def rb_parts(cache, cn):
    """RB1・RB2・RB3（ETH だけ・上位1個ずつ）の月の損益（2019-01〜）・コスト2倍・ニセ200本・選んだ設定。"""
    cost = TL.COSTS[cn]
    ST = P.family("RB", 1)
    S = {h: TL.Session(cache, ("ETH",), h, ST, cost, null=True) for h in (0, 6, 12)}
    W = {h: S[h].walk(1) for h in S}

    def nulls(tag, hs):
        rng = np.random.default_rng(zlib.crc32(tag.encode()))
        res = []
        for _ in range(L.NNULL):
            xs = []
            for h in hs:
                zc = rng.integers(0, 4, len(ST))
                xs.append(WL.walk(S[h].NZ[zc, np.arange(len(ST))], 1)[0])
            res.append(sum(xs) / len(hs))
        return np.array(res)

    out = {}
    for nm, hs, tag in (("RB1", (0,), f"combo1{cn}RBETHだけ"), ("RB2", (0, 12), f"two{cn}RBETHだけ"), ("RB3", (0, 6, 12), f"three{cn}RBETHだけ")):
        out[nm] = dict(x=sum(W[h][0] for h in hs) / len(hs), x2=sum(W[h][1] for h in hs) / len(hs), nl=nulls(tag, hs),
                       pk={h: W[h][2] for h in hs}, hs=hs)
    return out, S


def lsh_parts(cache):
    """LSH-ETH-1 の月の損益（2023-01〜）・コスト2倍・ニセ200本・選んだ設定。ls2_lab.evaluate と同じ順で同じ種を使う。"""
    F, G, ST, yen, CS, top1, cheap = L2.prep(cache)
    D = L2.collect(F, G, ST)
    gi = np.array([i for i, st in enumerate(ST) if L2.GROUPS["全体＋続ける"](st)])
    out = {}
    for cn in L2.COSTS:
        for rule, (walkfn, tag) in RULES.items():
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
            out[(cn, rule)] = dict(x=x, x2=x2, nl=np.array(nl), pk={b: gi[top] for b, top in pk.items()})
    return out, (F, G, ST)


def stats(x, x2, nl):
    st = L2.stab
    eq = np.cumsum(x)
    ns = np.array([st(v) for v in nl])
    r = dict(安定度_2023年から=st(x), **{"2023-2024": st(x[:24]), "2025-2026": st(x[24:])}, 安定度_2023年6月から=st(x[5:]),
             安定度_2024年から=st(x[12:]), コスト2倍=st(x2), 年=float(np.mean(x) * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
             マイナスの月=int((x < 0).sum()), 一番悪い月=float(x.min()), ニセの平均=float(ns.mean()), ニセの95点=float(np.quantile(ns, 0.95)),
             ニセが本物以上=int((ns >= st(x)).sum()), **{f"{2023 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(4)})
    ok = (r["安定度_2023年から"] >= 1.0 and r["安定度_2023年から"] > r["ニセの95点"] and r["2023-2024"] >= 0.5
          and r["2025-2026"] >= 0.5 and r["コスト2倍"] >= 0.5)
    r["判定"] = "★相当（参考）" if ok else "×"
    return r


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    LP, (F2, G2, ST2) = lsh_parts(cache)
    print("ロング比率の部品", f"{time.time() - t0:.0f}秒", flush=True)
    yen = RK.yen_r(pd.Series(F2["ETH"]["atr"]).dropna().iloc[-1], "ETH")
    rows, months, store = [], {}, {}
    for cn in TL.COSTS:
        c2 = {a: 2 * v for a, v in TL.COSTS[cn].items()}
        RP, S = rb_parts(cache, cn)
        for nm in ("RB1", "RB2", "RB3"):
            p = RP[nm]
            print(cn, nm, "2019年から", round(WL._st(p["x"]), 3), "ニセの95点（2019年から）",
                  round(float(np.quantile([WL._st(v) for v in p["nl"]], 0.95)), 3), flush=True)
        for rule in RULES:
            lp = LP[(cn, rule)]
            part = {nm: dict(x=RP[nm]["x"][N0:], x2=RP[nm]["x2"][N0:], nl=RP[nm]["nl"][:, N0:]) for nm in RP}
            part["LSH"] = dict(x=lp["x"], x2=lp["x2"], nl=lp["nl"])
            assert all(len(v["x"]) == NMO for v in part.values())
            for cb, (wts, capn) in COMBOS.items():
                if rule == "前の決まり" and "LSH" not in wts:
                    continue
                x = sum(w * part[p]["x"] for p, w in wts.items())
                x2 = sum(w * part[p]["x2"] for p, w in wts.items())
                nl = sum(w * part[p]["nl"] for p, w in wts.items())
                r = stats(x, x2, nl)
                cap = sum(CAP_N[p] for p in capn) * yen / RK.RISK
                cor = float(np.corrcoef(part["RB2"]["x"] if "RB2" in wts else part["RB1"]["x"], part["LSH"]["x"])[0, 1]) if len(wts) > 1 else np.nan
                rows.append(dict(コスト=cn, ロング比率の選び方=rule, 形=cb, **r, 部品の月の相関=cor, 始める資金=cap,
                                 年の円=r["年"] / 100 * cap, 落ち込みの円=r["落ち込み"] / 100 * cap))
                months[(cn, rule, cb)] = x
                if len(wts) > 1 or cb in ("RB2だけ", "RB3だけ"):
                    # ランキングと同じ計算の取引の一覧（重みは資金の比）
                    tr, tr2 = [], []
                    for p, w in wts.items():
                        if p == "LSH":
                            for mult, out in ((1, tr), (2, tr2)):
                                t = L2.trades(F2, G2, ST2, lp["pk"], "ETHだけ", TL.COSTS[cn], mult)
                                out.append(t.assign(w=t.w * w))
                        else:
                            hs = RP[p]["hs"]
                            for c_, out in ((TL.COSTS[cn], tr), (c2, tr2)):
                                out += sum((S[h].trades(RP[p]["pk"][h], w / len(hs), c_) for h in hs), [])
                    store[(cn, rule, cb)] = (pd.concat(tr, ignore_index=True), pd.concat(tr2, ignore_index=True), r, cap)
        print(cn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    pd.DataFrame({"|".join(k): v for k, v in months.items()}, index=pd.period_range("2023-01", periods=NMO, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    with open(os.path.join(RK.tmp(cache), "combo_run.pkl"), "wb") as f:
        pickle.dump(dict(store=store), f)
    pd.set_option("display.width", 320)
    print(D[["コスト", "ロング比率の選び方", "形", "安定度_2023年から", "2023-2024", "2025-2026", "安定度_2023年6月から", "安定度_2024年から", "コスト2倍",
             "ニセの95点", "ニセが本物以上", "年", "落ち込み", "マイナスの月", "部品の月の相関", "始める資金", "判定"]].round(2).to_string(index=False))
    print(D[["コスト", "ロング比率の選び方", "形", "2023年", "2024年", "2025年", "2026年", "一番悪い月", "年の円", "落ち込みの円"]].round(2).to_string(index=False))


META = {
    "RB2＋LSH": dict(id="MIX-ETH-RB2LSH", 名前="値幅ブレイク・1日2回（ETH・上位1個ずつ）とロング比率の逆張り・持つ（ETH・上位1個）を2対1で同時に回す",
                     時間足="日足（9時と21時）と日足（9時）"),
    "RB1＋LSH": dict(id="MIX-ETH-RB1LSH", 名前="値幅ブレイク・9時（ETH・上位1個）とロング比率の逆張り・持つ（ETH・上位1個）を1対1で同時に回す",
                     時間足="日足（9時）"),
}


def rank_rows(cache, ids=None):
    with open(os.path.join(RK.tmp(cache), "combo_run.pkl"), "rb") as f:
        store = pickle.load(f)["store"]
    rows, months = [], {}
    for (cn, rule, cb), (T1, T2, r, cap) in store.items():
        if cb not in META or rule != "今の決まり" or (ids and META[cb]["id"] not in ids):
            continue
        txt = (f"2023年1月から{r['安定度_2023年から']:.2f}（ニセの95%点{r['ニセの95点']:.2f}）・2023〜24年{r['2023-2024']:.2f}・"
               f"2025〜26年{r['2025-2026']:.2f}・コスト2倍{r['コスト2倍']:.2f}")
        meta = dict(id=META[cb]["id"], 名前=META[cb]["名前"], なかま="組み合わせ", 銘柄="ETH", 時間足=META[cb]["時間足"],
                    選び方="それぞれ毎年1月に選び直す（配分は0.01ロットの資金の比で決まり、後から選ばない）", 種類="正直",
                    メモ=("値幅ブレイクとロング比率の逆張りは月の損益の相関がほぼ0で、同時に回すと月ごとのぶれが小さくなる。"
                         "ロング比率のデータが2021年12月からなので2019年からの★の確かめはできない。"
                         f"同じ線を2023年からに当てはめると{r['判定']}（{txt}）。ロング比率の選び方はランキングと同じ今の決まり"),
                    追加日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat())
        er, em = RK.entry(meta, cn, T1, T2, None, cap)
        er["★の確かめ"] = "2019年からの確かめはできない（ロング比率のデータが2021年12月から）。参考：" + txt
        rows.append(er)
        months[(meta["id"], cn)] = em
    return rows, months


def rank_add(cache, ids=""):
    rows, months = rank_rows(cache, set(ids.split(",")) if ids else None)
    RK.add_entries(rows, months)
    print("ランキングに足した", len(rows), sorted({r["id"] for r in rows}))


def record(cache):
    """results.csv に書く（見た値・今の決まり）：RB2＋LSH と RB1＋LSH。"""
    from registry import metrics_row, record as rec
    with open(os.path.join(RK.tmp(cache), "combo_run.pkl"), "rb") as f:
        store = pickle.load(f)["store"]
    c = RK.COST["見た値"]
    ctxt = f"往復 BTC {100 * c['BTC']:.3f}%・ETH {100 * c['ETH']:.3f}%（本人がアプリで見た買値と売値の差の平均）"
    for cb in ("RB2＋LSH", "RB1＋LSH"):
        T1, _, r, cap = store[("見た値", "今の決まり", cb)]
        T = T1[T1.d >= pd.Timestamp("2023-01-01")]
        dl = (T.R * T.w * 0.5).groupby(pd.to_datetime(T.d)).sum().reindex(pd.date_range("2023-01-01", "2026-11-30", freq="D"), fill_value=0.0)
        tpy = len(T) / ((pd.Timestamp("2026-11-30") - pd.Timestamp("2023-01-01")).days / 365.25)
        memo = (f"{META[cb]['名前']}。どちらも毎年1月に選び直す正直な形で、配分は0.01ロットの資金の比（後から選ばない）。期間は2023年1月〜2026年11月"
                f"（ロング比率のデータが2021年12月から）。月の安定度：2023年から{r['安定度_2023年から']:.2f}・2023〜24年{r['2023-2024']:.2f}・"
                f"2025〜26年{r['2025-2026']:.2f}・2023年6月から{r['安定度_2023年6月から']:.2f}。ニセ200回は平均{r['ニセの平均']:.2f}・"
                f"95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。判定：{r['判定']}。始める資金{cap / 10000:.1f}万円。")
        rec(記録日=pd.Timestamp.now(tz="Asia/Tokyo").date().isoformat(), グループ="値幅ブレイクとロング比率の組み合わせ", 計画ID="MX",
            名前=f"{META[cb]['名前']}（見た値のコスト）", 銘柄="ETH", 時間足=META[cb]["時間足"],
            コストの前提=f"Vantage CFD（{ctxt}、買いはスワップ年30%を1晩分。持ち続ける形は持った日ごとに1晩分）",
            **{"1回の量": "どの部品も0.01ロット（1回の損失の目安は約194円）"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(cb, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    {"run": run, "rank_add": lambda c: rank_add(c, *sys.argv[3:]), "record": record}[sys.argv[2]](sys.argv[1])
