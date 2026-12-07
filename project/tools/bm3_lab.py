#!/usr/bin/env python3
"""BTCが大きく動く前触れ 第3回：一番よかった「DVOLの急な上げ」の確かめ（通知に使う形を決める）。

① DVOL の足の時刻の確かめ：DVOL の1時間の変化の大きさと、BTC の1時間の動きの大きさの相関を、時刻を前後にずらして見る
   （DVOL が「先の BTC の動き」といちばん強く結びついていたら、時刻がずれていて先の値を使っていることになる）。
② 上げを見る時間（6・12・24・48時間）・上げの測り方（ポイント・%）・線（過去1年の上から2%・5%・10%）を変えた形。
   前半（2021年9月〜2023年）で選び、後半（2024年〜2026年11月）で確かめる。
③ 「もう動いている」をもっと細かくそろえる：ランダムな時刻を、同じ月・24時間の値幅の順位（5つ）・直近4時間の値幅の順位（5つ）が同じ所から選ぶ。
④ 合図のあとの向き：大きく動いた時に上と下のどちらが多いか、24時間後の値段の変化。
⑤ 2026年の合図の一覧と、そのあとの動き。
結果は big_move_results.csv（グループ「大きな動きの前触れ第3回」）。
使い方: python3 -I project/tools/bm3_lab.py <キャッシュ>
"""
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bm1_lab as B1  # noqa: E402
import bm2_lab as B2  # noqa: E402

GROUP = "大きな動きの前触れ第3回"
PER = {"前半": ("2021-01-01", "2024-01-01"), "後半": ("2024-01-01", "2026-11-25")}


def qbin(x, k):
    return np.floor(np.asarray(x) * k).clip(0, k - 1)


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
    rng = np.random.default_rng(23)
    rows, today = [], date.today().isoformat()

    # ① 時刻の確かめ
    dv = side["dvol"]
    a = (dv.diff()).abs()
    b = (np.log(h["close"]).diff()).abs()
    print("① DVOLの1時間の変化の大きさと、BTCの1時間の動きの大きさの相関（DVOLの足をBTCの足からk時間ずらす）")
    print("   " + "  ".join(f"k={k:+d}: {a.corr(b.shift(-k)):.3f}" for k in (-2, -1, 0, 1, 2)))
    print("   k=0 が一番強く、k=+1（先のBTC）が弱ければ、同じ時刻の足どうしで、先の値は使っていない")

    # 鍵：同じ月／同じ月・24時間の値幅の順位（10）／同じ月・24時間（5）×4時間（5）
    month = (h.index.year * 12 + h.index.month).to_numpy()
    rng4 = (h["high"].rolling(4).max() - h["low"].rolling(4).min()) / h["close"]
    rk4 = B1.rank1y(rng4)
    k_m = month.astype(float)
    k_v = np.where(F["rk_rng24"].isna(), np.nan, month * 10 + qbin(F["rk_rng24"].fillna(0), 10))
    k_vv = np.where(F["rk_rng24"].isna() | rk4.isna(), np.nan,
                    month * 100 + qbin(F["rk_rng24"].fillna(0), 5) * 10 + qbin(rk4.fillna(0), 5))
    base_ok = ok & np.asarray(h.index >= "2020-01-01")
    P = {"m": (k_m, B2.pools_by(k_m, base_ok)),
         "v": (k_v, B2.pools_by(k_v, base_ok & ~np.isnan(k_v))),
         "vv": (k_vv, B2.pools_by(k_vv, base_ok & ~np.isnan(k_vv)))}

    def run(s, need_ok):
        out = {}
        for p, (a_, b_) in PER.items():
            w = ok & need_ok & np.asarray(h.index >= a_) & np.asarray(h.index < b_)
            al = B1.fire(np.asarray(s) & w, w)
            res = {}
            for nm, (keys, pools) in P.items():
                al2 = al[~np.isnan(keys[al])]
                res[nm] = B2.compare(al2, y2, keys, pools, rng)
            res["vv3"] = B2.compare(al[~np.isnan(k_vv[al])], y3, k_vv, P["vv"][1], rng)
            res["n_month"] = len(al) / (w.sum() / (24 * 30.4)) if w.sum() else np.nan
            res["al"] = al
            out[p] = res
        return out

    # ② 形を変える
    print("\n② DVOLの上げの形（倍率は、同じ月・24時間と4時間の値幅の順位がそろったランダムとの比べ。かっこは上位%）")
    print("   見る時間 測り方 線        前半：回数 月 当たり 倍率(月) 倍率(月・値幅)     後半：回数 月 当たり 倍率(月) 倍率(月・値幅)")
    variants = {}
    for hz in (6, 12, 24, 48):
        pts = dv - dv.shift(hz)
        pct = (dv / dv.shift(hz) - 1) * 100
        for mname, x in (("ポイント", pts), ("%", pct)):
            rk = B1.rank1y(x)
            for top in (0.02, 0.05, 0.10):
                key = f"DVOLの{hz}時間の上げ（{mname}）・上から{int(top * 100)}%"
                s = (rk >= 1 - top).fillna(False).to_numpy()
                variants[key] = (s, rk.notna().to_numpy(), hz, mname, top)
    res_all = {}
    for key, (s, need, hz, mname, top) in variants.items():
        r = run(s, need)
        res_all[key] = r
        line = f"   {hz:2d}時間 {mname:4s} 上から{int(top * 100):2d}%"
        for p in PER:
            m_, vv = r[p]["m"], r[p]["vv"]
            if m_ is None or vv is None:
                line += "     —"
                continue
            line += (f"   {m_[0]:4d} {r[p]['n_month']:3.1f} {m_[1] * 100:4.1f}% {m_[1] / m_[2]:4.2f}（{m_[3] * 100:4.1f}） "
                     f"{vv[1] / vv[2]:4.2f}（{vv[3] * 100:4.1f}）")
        print(line)
        for p in PER:
            m_, v_, vv, v3 = r[p]["m"], r[p]["v"], r[p]["vv"], r[p]["vv3"]
            if m_ is None or vv is None:
                continue
            rows.append([today, GROUP, "D-" + f"{hz}h-{mname}-{int(top * 100)}", key, p, m_[0], round(r[p]["n_month"], 2), round(m_[1] * 100, 1),
                         round(m_[2] * 100, 1), round(m_[1] / m_[2], 2), round(m_[3] * 100, 1), round(v_[1] / v_[2], 2) if v_ else "",
                         round(vv[2] * 100, 1), round(vv[1] / vv[2], 2), round(vv[3] * 100, 1), round(v3[1] / v3[2], 2) if v3 and v3[2] else ""])

    # 前半で選ぶ：同じ月・値幅をそろえた倍率が一番高く、前半の合図が40回以上のもの
    cand = [(k, r["前半"]["vv"][1] / r["前半"]["vv"][2]) for k, r in res_all.items()
            if r["前半"]["vv"] is not None and r["前半"]["vv"][0] >= 40 and r["前半"]["vv"][3] <= 0.05]
    cand.sort(key=lambda t: -t[1])
    print("\n   前半で選んだ順（同じ月・値幅をそろえた倍率・上位5%以内・40回以上）：")
    for k, v in cand[:6]:
        r2 = res_all[k]["後半"]["vv"]
        print(f"     {k}：前半{v:.2f} → 後半{r2[1] / r2[2]:.2f}（上位{r2[3] * 100:.1f}%・当たり{r2[1] * 100:.1f}%・ふだん{r2[2] * 100:.1f}%）")
    best = cand[0][0] if cand else "DVOLの24時間の上げ（ポイント）・上から5%"

    # ④ 向き
    s, need, hz, mname, top = variants[best]
    C = h["close"].to_numpy()
    print(f"\n④ 選んだ形「{best}」の合図のあとの向き")
    for p in PER:
        al = res_all[best][p]["al"]
        al = al[al + 24 < len(C)]
        up = np.array([h["high"].iloc[i + 1:i + 25].max() / C[i] - 1 for i in al])
        dn = np.array([1 - h["low"].iloc[i + 1:i + 25].min() / C[i] for i in al])
        r24 = (C[al + 24] / C[al] - 1) * 100
        big = y2[al]
        upper = (up > dn)[big]
        prev = (C[al] / C[al - 24] - 1) * 100
        print(f"   {p}：大きく動いた{big.sum()}回のうち上が{upper.mean() * 100:.0f}%。24時間後の値段の変化の平均{r24.mean():+.2f}%（中央値{np.median(r24):+.2f}%）。"
              f"合図までの24時間の変化の平均{prev.mean():+.2f}%（下げていた時{(prev < 0).mean() * 100:.0f}%）")

    # ⑥ 合図の時の値動き：もう動いている時・まだ動いていない時
    print(f"\n⑥ 選んだ形「{best}」：合図の時に24時間の値幅が過去1年のどのあたりか")
    rk24 = F["rk_rng24"].to_numpy()
    for p in PER:
        al = res_all[best][p]["al"]
        for lab, cond in (("下から7割（まだ動いていない）", rk24[al] <= 0.7), ("7〜9割", (rk24[al] > 0.7) & (rk24[al] < 0.9)),
                          ("上から1割（もう動いている）", rk24[al] >= 0.9)):
            sub = al[cond]
            r = B2.compare(sub[~np.isnan(k_vv[sub])], y2, k_vv, P["vv"][1], rng) if len(sub) >= 5 else None
            txt = f"当たり{r[1] * 100:.0f}%・ふだん（そろえたランダム）{r[2] * 100:.0f}%・倍率{r[1] / r[2]:.2f}" if r else "少なすぎる"
            print(f"   {p}・{lab}：{len(sub)}回（{len(sub) / max(len(al), 1) * 100:.0f}%）・{txt}")

    # ⑤ 2026年の合図
    print(f"\n⑤ 2026年の合図（{best}）と、そのあと24時間の動き")
    al = res_all[best]["後半"]["al"]
    for i in al[h.index[al] >= "2026-01-01"]:
        t = h.index[i] + pd.Timedelta(hours=1)
        print(f"   {t + pd.Timedelta(hours=9):%m/%d %H:%M}（日本時間）値段{C[i]:,.0f} DVOL{dv.iloc[i]:.1f}（{hz}時間で{(dv.iloc[i] - dv.iloc[i - hz]):+.1f}）"
              f"→ 24時間以内の動き{T['exc'].iloc[i]:.1f}%（ふだんの{T['rel'].iloc[i]:.1f}倍）{'★' if y2[i] else ''}")

    cols = ["記録日", "グループ", "ID", "名前", "期間", "合図の回数", "1か月の合図", "当たり（大）%", "ふだん（同じ月）%", "倍率（同じ月）", "上位%（同じ月）",
            "倍率（同じ月・24時間の値幅の順位）", "ふだん（同じ月・24時間と4時間の値幅の順位）%", "倍率（同じ月・24時間と4時間の値幅の順位）",
            "上位%（同じ月・24時間と4時間の値幅の順位）", "特大の倍率（同じ月・24時間と4時間の値幅の順位）"]
    out = os.path.join(HERE, "..", "research", "big_move_results.csv")
    new = pd.DataFrame(rows, columns=cols)
    old = pd.read_csv(out)
    old = old[old["グループ"] != GROUP]
    pd.concat([old, new], ignore_index=True).to_csv(out, index=False, encoding="utf-8")
    return best, res_all


if __name__ == "__main__":
    main(sys.argv[1])
