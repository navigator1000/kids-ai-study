#!/usr/bin/env python3
"""オススメの形の決まり（値幅ブレイク・1日2回・288通りから毎年1月に選び直す）を、ドル円に当てる（第21部、2026-12-24）。計画書 research/fx_breakout.md。

使い方（<時間足> は gt_lab.py と同じ場所、<a144.npy> は ob_lab.py run が作る）
  python3 -I -W ignore project/tools/fx_lab.py <時間足> check [USDJPY]        道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/fx_lab.py <時間足> run <a144.npy>        本番
  python3 -I -W ignore project/tools/fx_lab.py <時間足> swap <a144.npy>       後から足した確かめ：スワップの置き方を変える
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import il_lab as IL  # noqa: E402  1日の足・平均・次の営業日の値段・選び直しは第18部と同じ部品

VB, IM = IL.VB, IL.IM
OUT = os.path.join(HERE, "..", "research", "fx_breakout")
ST = [(k, n, s, v) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in VB.VOLS]
PAIR, PIPS, SHORT = "USDJPY", 0.016, 0.05               # 往復1.6pips（円）、売りのスワップ 年5%（買いは0）
NIGHT = np.array([1, 1, 3, 1, 1, 0, 0])                # 入った日の曜日（月〜日）ごとの晩の数。為替は水曜に3日分
NM, W0 = IL.NM, IL.W0
r4, stab = IL.r4, IL.stab


def table(f, pips=PIPS, sh=0, short=SHORT, ks=None):
    """設定ごとの毎日の R [288 × 日]。sh≠0 は、入る日をずらして始値で入るでたらめ"""
    o, h, l, atr, rng, nx = (f[k] for k in ("o", "h", "l", "atr", "rng", "next"))
    nt, R = NIGHT[f["wd"]], np.zeros((len(ST), len(o)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, (k, n, s, v) in enumerate(ST):
            if ks is not None and i not in ks:
                continue
            ok = (atr > 0) & (rng > 0) & np.isfinite(nx) & f["can"]
            if n:
                ok &= s * (o - f["ma"][n]) > 0
            if v != "なし":
                ok &= (f["atrp"] <= f["med"]) if v == "静か" else (f["atrp"] > f["med"])
            e = o + s * k * rng
            hit = ok & ((h >= e) if s > 0 else (l <= e))
            if sh:
                hit, e = np.roll(hit, sh) & (atr > 0) & np.isfinite(nx) & f["can"], o
            R[i] = np.where(hit, (s * (nx - e) - pips - (short / 365 * nt * e if s < 0 else 0.0)) / atr, 0.0)
    return np.nan_to_num(R)


def slow(H, h, st):
    """部品を使わない数え直し。返すのは {日の番号: R}"""
    k, n, s, v = st
    D = {}
    for t, o, hi, lo, c in zip(H.t, H.o, H.h, H.l, H.c):
        D.setdefault((int(t) // 3600 - h) // 24, []).append((o, hi, lo, c))
    S = [(d, b[0][0], max(q[1] for q in b), min(q[2] for q in b), b[-1][3]) for d, b in sorted(D.items()) if len(b) >= 6]
    out, tr, pr = {}, [], []
    for i, (d, o, hi, lo, c) in enumerate(S):
        if i >= 14 and i + 1 < len(S):
            atr, rng = sum(tr[-14:]) / 14, S[i - 1][2] - S[i - 1][3]
            pr.append(atr / o)
            ok = rng > 0 and (d + 3) % 7 < 5 and (not n or (i >= n and s * (o - sum(q[4] for q in S[i - n:i]) / n) > 0))
            w = pr[-365:]
            med = float(np.median(w)) if len(w) >= 120 else None
            if v != "なし":
                ok = ok and med is not None and ((pr[-1] <= med) if v == "静か" else (pr[-1] > med))
            e = o + s * k * rng
            j = next((q for q in range(i + 1, len(S)) if (S[q][0] + 3) % 7 < 5), None)
            if ok and (hi >= e if s > 0 else lo <= e) and j is not None:
                nt = 3 if (d + 3) % 7 == 2 else 1                    # 1970-01-01 は木曜。水曜は3日分
                out[d] = (s * (S[j][1] - e) - PIPS - (SHORT / 365 * nt * e if s < 0 else 0)) / atr
        tr.append(hi - lo if i == 0 else max(hi - lo, abs(hi - S[i - 1][4]), abs(lo - S[i - 1][4])))
    return out


def load():
    H = IM.hours(PAIR)
    return H[H.t < int(np.datetime64("2026-12-01T00", "s").astype(np.int64))].reset_index(drop=True)


def check():
    H = load()
    g = np.diff(H.t.to_numpy()) // 3600
    j = H.c.pct_change().abs()
    print("ドル円の1時間足", len(H), "本", np.datetime64(int(H.t.iloc[0]), "s"), "〜", np.datetime64(int(H.t.iloc[-1]), "s"), "　4日以上の抜け", [(str(np.datetime64(int(H.t[i]), "s"))[:13], int(g[i])) for i in np.flatnonzero(g > 96)], "　1時間で2%を超えた所",
          [(str(np.datetime64(int(H.t[i]), "s"))[:13], r4(100 * j[i], 1)) for i in np.flatnonzero(j > 0.02)])
    for h in (0, 12):
        f = IL.feats(H, h)
        js, same, tot = (0, 40, 93, 160, 212, 287), 0, 0
        T = table(f, ks=js)
        for i in js:
            b, a = slow(H, h, ST[i]), {int(d.value // 86400 // 10**9): r for d, r in zip(f["idx"], T[i]) if r != 0}
            b = {d: r for d, r in b.items() if r != 0}
            tot += len(b)
            same += sum(d in a and abs(a[d] - r) < 1e-9 for d, r in b.items()) if len(a) == len(b) else -10**6
        w = slow(H, h, (0.55, 0, 1, "なし"))
        print(f"{(h + 9) % 24}時の足 {len(f['o'])}本、曜日ごと", {int(k): int(v) for k, v in zip(*np.unique(f["wd"], return_counts=True))}, f"　値幅の真ん中 {100 * np.nanmedian(f['rng'] / f['o']):.2f}%　6つの設定の取引 {tot}回、数え直しと同じ {same}回", "OK" if same == tot > 300 else "ちがう",
              "　わざと離し方を変えると違う回", abs(len(w) - int((T[0] != 0).sum())))
        assert same == tot > 300


def fake(s):
    return stab(sum(IL.walk(q, q, 1)[0] for q in (IL.monthly(FF[h], table(FF[h], sh=s)) for h in (0, 12))))


def run():
    global FF
    os.makedirs(OUT, exist_ok=True)
    A, H = np.load(sys.argv[3])[:, W0:], load()
    FF = {h: IL.feats(H, h) for h in range(24)}
    M, M2 = ({h: IL.monthly(f, table(f, c)) for h, f in FF.items()} for c in (PIPS, 2 * PIPS))
    X, X2 = {}, {}
    for h in range(12):
        for m in range(1, 13):
            X[h, m], X2[h, m] = (sum(IL.walk(M[g], Q[g], m)[0] for g in (h, h + 12)) for Q in (M, M2))
    x, x2 = X[0, 1], X2[0, 1]
    n = min(len(FF[h]["o"]) for h in (0, 12))
    with get_context("fork").Pool(4) as p:
        fk = np.array(p.map(fake, np.linspace(30, n - 30, 1000).astype(int).tolist(), chunksize=25))
    v, p95 = np.array([stab(q) for q in X.values()]), float(np.quantile(fk, .95))
    base, mix = np.array([stab(a) for a in A]), np.array([stab(a + q) for a, q in zip(A, X.values())])
    s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
    L1, L2 = s[0] >= 1 and min(s[1:]) >= .5 and s[0] > p95, np.median(v) >= .8
    L3, L4 = s[0] >= .5 and s[3] >= 0 and np.median(v) >= .5, np.median(mix) - np.median(base) >= .1
    rows = [dict(線=1, 内容="9時と21時・1月：2019年から／2021〜23年／2024〜26年／費用2倍／でたらめの95%点", 数字="／".join(f"{q:.2f}" for q in s + [p95]), 判定="○" if L1 else "×"),
            dict(線=2, 内容="144通りの真ん中（0.8以上）", 数字=f"{np.median(v):.2f}", 判定="○" if L2 else "×"),
            dict(線=3, 内容="△の線", 数字=f"{s[0]:.2f}・{s[3]:.2f}・{np.median(v):.2f}", 判定="○" if L3 else "×"),
            dict(線=4, 内容="オススメの形に足した時の見込み", 数字=f"{np.median(base):.3f} → {np.median(mix):.3f}（上がった通り {int((mix > base).sum())}/144）", 判定="○" if L4 else "×")]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False), "\n答え：", "★（仮）" if L1 and L2 else "△" if L3 else "×")
    print(f"でたらめの真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= s[0]).sum())}/1000　144通り：下から10% {np.quantile(v, .1):.2f}、上から10% {np.quantile(v, .9):.2f}、2021年から {np.median([stab(q[24:]) for q in X.values()]):.2f}"
          f"　1年 {12 * x.mean():+.2f}%（9時と21時）{np.median([12 * q.mean() for q in X.values()]):+.2f}%（144通り）　月の相関 {np.median([np.corrcoef(a, q)[0, 1] for a, q in zip(A, X.values())]):.2f}")
    name = lambda t: "休み" if t is None else "k={:g}・{}・{}{}".format(ST[t][0], "買い" if ST[t][2] > 0 else "売り", f"{ST[t][1]}日平均" if ST[t][1] else "平均なし", "" if ST[t][3] == "なし" else "・" + ST[t][3])      # noqa: E731
    P = [dict(始まり=f"{(h + 9) % 24}時", 年=2017 + b // 12, 設定=name(t), その年の損益=r4(M[h][t, b:b + 12].sum(), 2) if t is not None else 0, 回数=int((table(FF[h], ks=(t,))[t][np.asarray(FF[h]["idx"].year) == 2017 + b // 12] != 0).sum()) if t is not None else 0) for h in (0, 12) for b, t in IL.walk(M[h], M[h], 1)[1]]
    pd.DataFrame(P).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    print(pd.DataFrame(P).to_string(index=False))
    yr = [dict(年=2019 + i, 九時と21時=r4(x[12 * i:12 * i + 12].sum()), 真ん中144通り=r4(np.median([q[12 * i:12 * i + 12].sum() for q in X.values()]))) for i in range(8)]
    pd.DataFrame(yr).to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(pd.DataFrame(yr).to_string(index=False))
    Z, Z0 = M[0] + M[12], sum(IL.monthly(FF[h], table(FF[h], 0.0, short=0.0)) for h in (0, 12))
    sets = []
    for lab, ix in [("全部", list(range(288)))] + [(("買い" if s_ > 0 else "売り"), [i for i, q in enumerate(ST) if q[2] == s_]) for s_ in (1, -1)] + [(f"買い・k={k:g}", [i for i, q in enumerate(ST) if q[0] == k and q[2] > 0]) for k in VB.KS_] + [(f"売り・k={k:g}", [i for i, q in enumerate(ST) if q[0] == k and q[2] < 0]) for k in VB.KS_]:
        w, y, y0 = np.array([stab(z[W0:]) for z in Z[ix]]), Z[ix].mean(axis=0), Z0[ix].mean(axis=0)
        sets.append(dict(組=lab, 設定=len(ix), プラス=int((w > 0).sum()), 安定度の真ん中=r4(np.median(w)), 平均して回した安定度=r4(stab(y[W0:])), うち2021から23=r4(stab(y[48:84])), うち2024から26=r4(stab(y[84:])), 一年パーセント=r4(12 * y[W0:].mean()), 学びの2017から18=r4(stab(y[:W0])), 費用とスワップ0の安定度=r4(stab(y0[W0:]))))
    pd.DataFrame(sets).to_csv(os.path.join(OUT, "sets.csv"), index=False)
    print(pd.DataFrame(sets).to_string(index=False))


# 金利のおおよその月平均（%）。覚えている値から置いた目安で、公式の表とは照らしていない。日本は 2024年3月まで−0.05、7月まで0.08、2025年1月まで0.23、12月まで0.48、2026年は0.73
US = {2017: (.65, .66, .79, .90, .91, 1.04, 1.15, 1.16, 1.15, 1.15, 1.16, 1.30), 2018: (1.41, 1.42, 1.51, 1.69, 1.70, 1.82, 1.91, 1.91, 1.95, 2.19, 2.20, 2.27), 2019: (2.40, 2.40, 2.41, 2.42, 2.39, 2.38, 2.40, 2.13, 2.04, 1.83, 1.55, 1.55),
      2020: (1.55, 1.58, .65, .05, .05, .08, .09, .10, .09, .09, .09, .09), 2021: (.09, .08, .07, .07, .06, .08, .10, .09, .08, .08, .08, .08), 2022: (.08, .08, .20, .33, .77, 1.21, 1.68, 2.33, 2.56, 3.08, 3.78, 4.10),
      2023: (4.33, 4.57, 4.65, 4.83, 5.06, 5.08, 5.12) + (5.33,) * 5, 2024: (5.33,) * 8 + (5.13, 4.83, 4.64, 4.48), 2025: (4.33,) * 8 + (4.22, 4.09, 3.88, 3.72), 2026: (3.64,) * 12}


def swap():
    """後から足した確かめ（判定は変えない）：スワップを、当時の金利の差から作る。買いは差−取り分、売りは−（差＋取り分）"""
    jp = lambda y, m: -.05 if (y, m) < (2024, 4) else .08 if (y, m) < (2024, 8) else .23 if (y, m) < (2025, 2) else .48 if y < 2026 else .73      # noqa: E731
    A, H, rows = np.load(sys.argv[3])[:, W0:], load(), []
    F, buy = {h: IL.feats(H, h) for h in range(24)}, np.array([q[2] > 0 for q in ST])
    T = {(h, c): table(f, c, short=0.0) for h, f in F.items() for c in (PIPS, 2 * PIPS)}
    D = {h: np.array([US[max(t.year, 2017)][t.month - 1] - jp(t.year, t.month) for t in f["idx"]]) / 100 for h, f in F.items()}

    def one(h, c, lg, st):
        """lg・st＝日ごとの、買いの受け取りと売りの支払い（年率）"""
        f = F[h]
        e = np.nan_to_num(f["o"] / f["atr"]) * NIGHT[f["wd"]] / 365
        return IL.monthly(f, np.where(T[h, c] != 0, T[h, c] + np.where(buy[:, None], e * lg(h), -e * st(h)), 0.0))

    cases = [("計画どおり（買い0・売り−5%）", lambda h: 0.0, lambda h: 0.05), ("いつも買い+3%・売り−5%", lambda h: 0.03, lambda h: 0.05)]
    cases += [(f"当時の金利の差・業者の取り分 年{100 * k:g}%", lambda h, k=k: D[h] - k, lambda h, k=k: D[h] + k) for k in (.005, .01, .015, .02)]
    for nm, lg, st in cases:
        M, M2 = ({h: one(h, c, lg, st) for h in F} for c in (PIPS, 2 * PIPS))
        X, X2 = ({(h, m): sum(IL.walk(M[g], Q[g], m)[0] for g in (h, h + 12)) for h in range(12) for m in range(1, 13)} for Q in (M, M2))
        x = X[0, 1]
        rows.append(dict(スワップの置き方=nm, 九時と21時=r4(stab(x)), うち2021から23=r4(stab(x[24:60])), うち2024から26=r4(stab(x[60:])), 費用2倍=r4(stab(X2[0, 1])), 真ん中144通り=r4(np.median([stab(q) for q in X.values()])),
                         オススメの形に足した見込み=r4(np.median([stab(a + q) for a, q in zip(A, X.values())]), 3)))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "swap.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, swap=swap)[sys.argv[2]]()
