#!/usr/bin/env python3
"""新しいロジックの候補 第4回：第1〜3回でよかった2つの確かめ。

  ① FOMC の日（声明がある8時20分区切りの日）に、候補（ETHの朝＋昼＋夜）を休む（YC02 の絞り込み）
     ・形ごと（朝・昼・夜）・前半と後半・日ごとの合計で見る
     ・FOMC ではない水曜日を同じ数だけ選んで休んだ時（1,000回）と比べ、たまたまでも同じくらい良くなるかを見る
     ・休むのを夜だけ・朝と昼だけにした形、R02（今のLINE通知）の FOMC の日
  ② YA02（米国株の時間のノイズの幅のブレイク）を足すのは、夜の形（TA03）を2倍にするのと何が違うか
  ③ ①と②を一緒にした形
結果は results.csv（グループ「新ロジック第4回」）。
使い方: python3 -I project/tools/y4_lab.py <キャッシュ>
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import y1_lab as Y1  # noqa: E402
import y3_lab as Y3  # noqa: E402
from y1_lab import XL, X2, X4, X5, cat, D0, DAY, judge  # noqa: E402

GROUP = "新ロジック第4回"


def stab(T):
    s = XL.strength(T)
    return s["s"], s["s1"], s["s2"], s["a"]


def main(cache):
    Y1.GROUP = GROUP
    X2.GROUP = GROUP
    print(f"（「{GROUP}」の古い行を {Y1.drop_ids(['YC02', 'YA02', 'YK'])} 行消して、計算し直す）")
    X, days, fx = XL.load(cache)
    X2.BAR = "5分足"
    am = X2.hl820("ETH", X, 1.0, 2.0, 288)
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC")
    ni = X5.night("ETH", X, days)
    CAND = cat(am, pm, ni)
    parts = {"朝": am, "昼": pm, "夜": ni}
    d, r, dd = Y3.event_bars(Y3.FOMC, 14, 0, days)
    ev = D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")
    fc = np.array(sorted(set(Y3.cycle_of(ev))))

    # ---------------- ① 形ごと・前半後半・日ごと
    print("\n==== ① FOMC の日（47回）の候補の取引")
    rows = []
    for f, T in parts.items():
        R = X4.rr(T)
        c = X4.cday(T)
        on = np.isin(c, fc)
        early = (T.te < XL.SPLIT).to_numpy()
        rows.append(dict(形=f, FOMCの日の回数=int(on.sum()), FOMCの日の平均R=R[on].mean(), FOMCの日の勝率=(R[on] > 0).mean() * 100,
                         前半の平均R=R[on & early].mean(), 後半の平均R=R[on & ~early].mean(), ふだんの平均R=R[~on].mean()))
    print("  " + pd.DataFrame(rows).round(3).to_string(index=False).replace("\n", "\n  "))
    R = pd.Series(X4.rr(CAND)).groupby(X4.cday(CAND)).sum()
    on = R[R.index.isin(fc)]
    off = R[~R.index.isin(fc)]
    t = (on.mean() - off.mean()) / np.sqrt(on.var() / len(on) + off.var() / len(off))
    print(f"  日ごとの合計R：FOMCの日{len(on)}日の平均{on.mean():+.3f}R（マイナスの日{(on < 0).mean() * 100:.0f}%）・ふだんの日の平均{off.mean():+.3f}R"
          f"（マイナスの日{(off < 0).mean() * 100:.0f}%）・差のt値{t:.2f}")
    yr = on.groupby(pd.DatetimeIndex(X4.C0 + pd.to_timedelta(on.index, unit="D")).year).sum()
    print("  年ごとのFOMCの日の合計R：" + " ".join(f"{y}年{v:+.1f}" for y, v in yr.items()))

    def skip(fs, cyc):
        return cat(*[T[~np.isin(X4.cday(T), cyc)] if f in fs else T for f, T in parts.items()])
    MAN = X5.MANUAL
    v = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "FOMCの日は朝・昼・夜とも休む": ((lambda: skip("朝昼夜", fc)), MAN),
         "FOMCの日は夜だけ休む": ((lambda: skip("夜", fc)), MAN),
         "FOMCの日は朝と昼だけ休む": ((lambda: skip("朝昼", fc)), MAN),
         "FOMCの日と次の日を休む": ((lambda: skip("朝昼夜", np.r_[fc, fc + 1])), MAN)}
    res, bk = X4.item("YC02", "FOMC の日に候補を休む形の確かめ", v, fx, (0.05,))
    j = judge(res["FOMCの日は朝・昼・夜とも休む"]["T"], fx, "「FOMCの日は朝・昼・夜とも休む」")

    # 偶然との比べ：FOMC ではない水曜日（米国の日付）を同じ数だけ選んで休む
    wed_days = pd.DatetimeIndex([x for x in days if x.dayofweek == 2 and XL.START <= x <= XL.END])
    wed = np.array(sorted(set(Y3.cycle_of(wed_days + pd.Timedelta(hours=18))) - set(fc)))
    rng = np.random.default_rng(5)
    base = stab(CAND)
    real = stab(skip("朝昼夜", fc))
    sims = []
    for _ in range(1000):
        pick = rng.choice(wed, len(fc), replace=False)
        sims.append(stab(skip("朝昼夜", pick))[0])
    sims = np.array(sims)
    print(f"  偶然との比べ：FOMCではない水曜日を{len(fc)}日選んで休んだ1,000回の安定度は {np.percentile(sims, 5):.2f}〜{np.percentile(sims, 95):.2f}"
          f"（中央値{np.median(sims):.2f}）。FOMCの日を休むと{real[0]:.2f}（そのままは{base[0]:.2f}）。同じか上になった割合{(sims >= real[0]).mean() * 100:.1f}%")
    rq = X4.r02("ETH", X)
    Rr = X4.rr(rq)
    onr = np.isin(X4.cday(rq), fc)
    print(f"  R02（今のLINE通知の決まり）のFOMCの日：{onr.sum()}回・平均{Rr[onr].mean():+.3f}R（ふだんは{Rr[~onr].mean():+.3f}R）")

    # ---------------- ② YA02 と夜の形
    print("\n==== ② YA02（米国株の時間・最初の合図で入り終わりまで持つ）と夜の形")
    V = Y1.vol5(cache, "ETH", len(X["ETH"]["F"]["O"]))
    ya = Y1.noise("ETH", X, days, V, anchor="us", exit_mode="hold")
    ya2 = Y1.noise("ETH", X, days, V, anchor="us", exit_mode="hold", last_j=1, xbar=280)
    ni2 = ni.copy()
    v = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "候補＋夜の形をもう1つ（夜を2倍）": ((lambda: cat(CAND, ni2)), MAN),
         "候補＋YA02": ((lambda: cat(CAND, ya)), "朝・昼・夜の注文＋自動売買（米国株の時間に30分ごと）"),
         "候補＋YA02（始まりから30分・60分の2回だけ見る・翌朝8時20分に決済）": ((lambda: cat(CAND, ya2)), "朝・昼・夜の注文＋LINEで2回")}
    res2, _ = X4.item("YA02", "YA02を足すのと、夜の形を2倍にするのとの比べ", v, fx, (0.05,))
    # 夜の取引がない日の YA02
    kn = set(((ni.te - D0) // DAY).to_numpy())
    dy = ((ya.te - D0) // DAY).to_numpy()
    Ry = X4.rr(ya)
    m_ = np.isin(dy, list(kn))
    print(f"  YA02の取引：夜の取引がある日{m_.sum()}回（平均{Ry[m_].mean():+.3f}R）・ない日{(~m_).sum()}回（平均{Ry[~m_].mean():+.3f}R）")
    Rn = X4.rr(ni)
    print(f"  夜の形の1回の平均{Rn.mean():+.3f}R・YA02の1回の平均{Ry.mean():+.3f}R")

    # ---------------- ③ 一緒に
    def skip_all(T, cyc=fc):
        return T[~np.isin(X4.cday(T), cyc)]
    v = {"候補（朝＋昼＋夜）そのまま": ((lambda: CAND), MAN),
         "候補・FOMCの日は休む": ((lambda: skip_all(CAND)), MAN),
         "候補＋YA02・FOMCの日は休む": ((lambda: skip_all(cat(CAND, ya))), "朝・昼・夜の注文＋自動売買"),
         "候補＋YA02（2回だけ見る）・FOMCの日は休む": ((lambda: skip_all(cat(CAND, ya2))), "朝・昼・夜の注文＋LINEで2回")}
    res3, _ = X4.item("YK", "よかった2つを一緒にした形", v, fx, (0.03, 0.05, 0.08))
    for k in ("候補・FOMCの日は休む", "候補＋YA02・FOMCの日は休む"):
        judge(res3[k]["T"], fx, f"「{k}」")
        R5 = XL.rolling(res3[k]["T"], 0.05, fx)
        yrs = []
        for y in range(2021, 2027):
            c = XL.compound(res3[k]["T"], 0.05, fx, pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y + 1}-01-01"), XL.END + DAY))
            yrs.append(f"{y}年{c['end']:,.0f}円{'（入れ直し' + str(c['resets']) + '回）' if c['resets'] else ''}")
        print(f"    量5%で毎年1月から1年：" + " ".join(yrs) + f" ｜1年のうちになくなった割合{R5.ruined.mean() * 100:.0f}%")
    return dict(res=res, res2=res2, res3=res3)


if __name__ == "__main__":
    main(sys.argv[1])
