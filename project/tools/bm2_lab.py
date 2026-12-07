#!/usr/bin/env python3
"""BTCが大きく動く前触れ 第2回：第1回で当たりが多かった前触れ（DVOLの上げ・建玉の急な増え・ロング・ショート比率・資金調達率・DVOLが高い）の確かめ。

① 「もう動いている」の言い換えではないか：ランダムな時刻を、同じ月に加えて「24時間の値幅の過去1年の順位」が同じ1割の中から選んで比べる。
② まだ動いていない時（24時間の値幅が過去1年の下から7割）だけに絞った合図。
③ 組み合わせ（2つが同時・点数）。前半で選び、後半で確かめる。
④ 先を見る時間を8時間・72時間に変えた時。
⑤ 決まりの線（上から1割など）が年ごとにどのくらい動くか（通知で固定の線にできるか）。
結果は big_move_results.csv（グループ「大きな動きの前触れ第2回」）。
使い方: python3 -I project/tools/bm2_lab.py <キャッシュ>
"""
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bm1_lab as B1  # noqa: E402

GROUP = "大きな動きの前触れ第2回"
PER = {"前半": ("2021-01-01", "2024-01-01"), "後半": ("2024-01-01", "2026-11-25")}


def pools_by(keys, ok):
    pools = {}
    for k in np.unique(keys[ok]):
        pools[k] = np.flatnonzero((keys == k) & ok)
    return pools


def compare(al, y, keys, pools, rng, draws=1000):
    """合図 al の当たり（y が真の割合）と、同じ鍵（月・値幅の順位）のランダムな時刻との比べ。"""
    kk = keys[al]
    keep = np.array([k in pools for k in kk], dtype=bool)
    al, kk = al[keep], kk[keep]
    if len(al) < 5:
        return None
    sizes = np.array([len(pools[k]) for k in kk])
    r = rng.random((draws, len(al)))
    pick = np.empty((draws, len(al)), dtype=int)
    for j, k in enumerate(kk):
        pick[:, j] = pools[k][(r[:, j] * sizes[j]).astype(int)]
    hit = y[al].mean()
    rnd = y[pick].mean(axis=1)
    return len(al), hit, rnd.mean(), (rnd >= hit).mean()


def targets_h(h, hz):
    """先を見る時間 hz の答え（bm1_lab.targets と同じ作り方）。"""
    old = B1.HZ
    B1.HZ = hz
    T = B1.targets(h)
    B1.HZ = old
    return T


def main(cache):
    h = B1.hourly(cache)
    side = B1.side_data(cache, h.index)
    ev = B1.event_times()
    exp_m, exp_q = B1.expiries(h.index)
    T = B1.targets(h)
    F = B1.features(h, side, ev, exp_m, exp_q)
    ok = T["ok"].to_numpy()
    y2 = (T["rel"] >= 2).to_numpy()
    y3 = (T["rel"] >= 3).to_numpy()
    month = (h.index.year * 12 + h.index.month).to_numpy()
    dec = np.floor(F["rk_rng24"].to_numpy() * 10).clip(0, 9)
    key_m = month.astype(float)
    key_mv = np.where(np.isnan(dec), np.nan, month * 10 + dec)
    rng = np.random.default_rng(11)
    rows, today = [], date.today().isoformat()
    calm = F["rk_rng24"] <= 0.7

    base = {
        "V01": ("DVOLが高い", F.rk_dvol >= 0.9, ["rk_dvol"]),
        "V03": ("DVOLの上げ", F.rk_ddv24 >= 0.9, ["rk_ddv24"]),
        "O01": ("建玉の急な増え（24時間）", F.rk_doi24 >= 0.9, ["rk_doi24"]),
        "O02": ("建玉の急な増え（3日）", F.rk_doi72 >= 0.9, ["rk_doi72"]),
        "O03": ("資金調達率が極端", (F.rk_fund >= 0.95) | (F.rk_fund <= 0.05), ["rk_fund"]),
        "O04": ("ロング・ショート比率が極端", (F.rk_ls >= 0.95) | (F.rk_ls <= 0.05), ["rk_ls"]),
        "K01": ("もう動いている（くらべ用）", F.rk_rng24 >= 0.9, ["rk_rng24"]),
    }
    sig = dict(base)
    for k in ("V03", "O01", "O02", "O04"):
        n, s, need = base[k]
        sig[k + "q"] = (n + "・まだ動いていない時だけ", s & calm, need + ["rk_rng24"])
    v3 = F.rk_ddv24 >= 0.8
    o2 = F.rk_doi72 >= 0.8
    o1 = F.rk_doi24 >= 0.8
    ls = (F.rk_ls >= 0.9) | (F.rk_ls <= 0.1)
    fu = (F.rk_fund >= 0.9) | (F.rk_fund <= 0.1)
    sig["M01"] = ("DVOLの上げ＋建玉の増え（3日）", v3 & o2, ["rk_ddv24", "rk_doi72"])
    sig["M02"] = ("DVOLの上げ＋建玉の増え（24時間）", v3 & o1, ["rk_ddv24", "rk_doi24"])
    sig["M03"] = ("建玉の増え（3日）＋比率が極端", o2 & ls, ["rk_doi72", "rk_ls"])
    sig["M04"] = ("DVOLの上げ＋比率が極端", v3 & ls, ["rk_ddv24", "rk_ls"])
    score = v3.astype(int) + o2.astype(int) + ls.astype(int) + fu.astype(int)
    sig["M05"] = ("4つのうち2つ以上（DVOLの上げ・建玉の増え・比率・資金調達率）", score >= 2, ["rk_ddv24", "rk_doi72", "rk_ls", "rk_fund"])
    sig["M06"] = ("4つのうち3つ以上", score >= 3, ["rk_ddv24", "rk_doi72", "rk_ls", "rk_fund"])
    sig["M07"] = ("DVOLの上げ（上から5%）", F.rk_ddv24 >= 0.95, ["rk_ddv24"])
    sig["M08"] = ("建玉の急な増え（3日・上から5%）", F.rk_doi72 >= 0.95, ["rk_doi72"])

    print("①② 合図の当たり（24時間以内にふだんの2倍以上）。ふだん：同じ月のランダム／同じ月・同じ値幅の順位のランダム")
    print("  ID    名前                                        期間  回数  当たり  ふだん(月) 倍率 上位% ｜ ふだん(月・値幅) 倍率 上位% ｜ 特大の倍率(月・値幅)")
    for sid, (name, s, need) in sig.items():
        avail = np.ones(len(h), dtype=bool)
        for c in need:
            avail &= F[c].notna().to_numpy()
        for p, (a, b) in PER.items():
            w = ok & avail & np.asarray(h.index >= a) & np.asarray(h.index < b)
            al = B1.fire(s.fillna(False).to_numpy() & w, w)
            okm = ok & np.asarray(h.index >= "2020-01-01")
            r1 = compare(al, y2, key_m, pools_by(key_m, okm), rng)
            okv = okm & ~np.isnan(key_mv)
            r2 = compare(al[~np.isnan(key_mv[al])], y2, key_mv, pools_by(key_mv, okv), rng)
            r3 = compare(al[~np.isnan(key_mv[al])], y3, key_mv, pools_by(key_mv, okv), rng)
            if r1 is None or r2 is None:
                continue
            n, hit, rm, pm = r1
            _, _, rv, pv = r2
            print(f"  {sid:5s} {name:40s} {p} {n:5d}  {hit * 100:5.1f}%  {rm * 100:5.1f}%  {hit / rm:4.2f} {pm * 100:5.1f} ｜ {rv * 100:5.1f}%  {hit / rv:4.2f} {pv * 100:5.1f}"
                  f" ｜ {r3[1] / r3[2] if r3 and r3[2] else np.nan:4.2f}")
            months = w.sum() / (24 * 30.4)
            rows.append([today, GROUP, sid, name, p, n, round(n / months, 2), round(hit * 100, 1), round(rm * 100, 1), round(hit / rm, 2), round(pm * 100, 1),
                         round(rv * 100, 1), round(hit / rv, 2), round(pv * 100, 1), round(r3[1] / r3[2], 2) if r3 and r3[2] else ""])

    print("\n④ 先を見る時間を変えた時（同じ月・同じ値幅の順位のランダムとの倍率。かっこは当たり）")
    for hz in (8, 72):
        Th = targets_h(h, hz)
        okh = Th["ok"].to_numpy()
        yh = (Th["rel"] >= 2).to_numpy()
        line = []
        for sid in ("V03", "V03q", "O02", "O02q", "O04", "M01", "M05", "K01"):
            name, s, need = sig[sid]
            avail = np.ones(len(h), dtype=bool)
            for c in need:
                avail &= F[c].notna().to_numpy()
            parts = []
            for p, (a, b) in PER.items():
                w = okh & avail & np.asarray(h.index >= a) & np.asarray(h.index < b)
                old = B1.HZ
                B1.HZ = hz
                al = B1.fire(s.fillna(False).to_numpy() & w, w)
                B1.HZ = old
                okv = okh & ~np.isnan(key_mv) & np.asarray(h.index >= "2020-01-01")
                r = compare(al[~np.isnan(key_mv[al])], yh, key_mv, pools_by(key_mv, okv), rng)
                parts.append(f"{r[1] / r[2]:.2f}（{r[1] * 100:.0f}%）" if r and r[2] else "—")
            line.append(f"{sid} {'／'.join(parts)}")
        print(f"  {hz}時間：" + "  ".join(line))

    print("\n⑤ 決まりの線の年ごとの値（上から1割・下から1割の線）")
    yr = h.index.year
    for col, lab in (("ddv24", "DVOLの24時間の上げ（ポイント）"), ("doi72", "建玉の3日の増え（%）"), ("doi24", "建玉の24時間の増え（%）"), ("dvol", "DVOL")):
        s = F[col]
        q = s.groupby(yr).quantile(0.9)
        print(f"  {lab}・上から1割：" + " ".join(f"{y}年{v:.1f}" for y, v in q.dropna().items()))
    rel = F["ddv24"] / F["dvol"].shift(24) * 100
    q = rel.groupby(yr).quantile(0.9)
    print("  DVOLの24時間の上げ（%）・上から1割：" + " ".join(f"{y}年{v:.1f}" for y, v in q.dropna().items()))

    cols = ["記録日", "グループ", "ID", "名前", "期間", "合図の回数", "1か月の合図", "当たり（大）%", "ふだん（同じ月）%", "倍率（同じ月）", "上位%（同じ月）",
            "ふだん（同じ月・同じ値幅の順位）%", "倍率（同じ月・同じ値幅の順位）", "上位%（同じ月・同じ値幅の順位）", "特大の倍率（同じ月・同じ値幅の順位）"]
    out = os.path.join(HERE, "..", "research", "big_move_results.csv")
    new = pd.DataFrame(rows, columns=cols)
    old = pd.read_csv(out)
    old = old[old["グループ"] != GROUP]
    pd.concat([old, new], ignore_index=True).to_csv(out, index=False, encoding="utf-8")
    return h, T, F, sig


if __name__ == "__main__":
    main(sys.argv[1])
