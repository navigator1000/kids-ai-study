#!/usr/bin/env python3
"""ドル円の仲値の後：ゴトー日の9時55分に売り、10時20分に買い戻す（第25部、2026-12-24）。計画書 research/after_fix.md。

値段は Dukascopy の売値の1分足（USDJPY_<年-月-日>.bi5）。日本時間の9時＝UTC の0時。
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> check <1分足の置き場>              道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> gate <1分足の置き場>               段階1（関門、2025年1月〜2026年3月25日）
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> run <1分足の置き場> [<a144.npy>]    段階2
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> more <1分足の置き場>              後から足した表：費用・遅れ・損切り・落ち込み・円
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> gate_all <1分足の置き場>          第26部（after_fix_all.md）の関門：ゴトー日でない営業日
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> spread <1分足の置き場> <買値の1分足の置き場>   後から足した確かめ：仲値の前後の値の開き
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> real <1分足の置き場>              後から足した表：実際の費用がいくつなら線を通るか
  python3 -I -W ignore project/tools/af_lab.py <1時間足の置き場> old|old_check <1分足の置き場> <2010〜2016年の1分足の置き場>   第32部（after_fix_old.md）
  python3 -I -W ignore project/tools/af_lab.py x dates x                                            2027年12月までのゴトー日の表
"""
import datetime as dt
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_lab as G  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "after_fix")
MD = sys.argv[3]
SEEN = dt.date(2026, 3, 30)                            # この日から後は、思いついた時に見た日
COST, NM, SELL, BUY = 1.6, 87, 55, 80                  # 月の番号は2019年1月が0、2026年3月が86
IN, EX = (53, 54, 55, 56, 57), (70, 75, 80, 90, 105)
r4 = lambda x, n=2: round(float(x), n)                 # noqa: E731
path = lambda d: os.path.join(MD, f"USDJPY_{d}.bi5")   # noqa: E731


def want(a, b):
    """ゴトー日のうち、a 以上 b 以下の日"""
    return [d for d in G.gotobi(G.bank()) if a <= d <= b]


def load(D):
    """P[日, 分]＝その分の始値（取引のない分は、直前の終値）。分は日本時間9時から数えて1日ぶん"""
    P, gap = np.full((len(D), 1440), np.nan), 0
    for i, d in enumerate(D):
        a = np.frombuffer(lzma.decompress(open(path(d), "rb").read()), G.DT)
        a = a[a["v"] > 0]
        k = a["t"].astype(int) // 60
        P[i, k] = a["o"] / 1000
        c = np.full(1440, np.nan)
        c[k] = a["c"] / 1000
        c = pd.Series(c).ffill().to_numpy()
        gap += int(np.isnan(P[i, SELL])) + int(np.isnan(P[i, BUY]))
        P[i] = np.where(np.isfinite(P[i]), P[i], np.r_[np.nan, c[:-1]])
    return P, gap


def short(P, a=SELL, b=BUY):
    """売って買い戻した pips（費用の前）"""
    return 100 * (P[:, a] - P[:, b])


def month(D, P, v):
    """月ごとの損益（%、入った値段に対して）。2019年1月〜2026年3月"""
    m = np.array([(d.year - 2019) * 12 + d.month - 1 for d in D])
    ok = (m >= 0) & (m < NM)
    return np.bincount(m[ok], weights=(v / P[:, SELL])[ok], minlength=NM)


def check():
    D = [d for d in want(G.D0, G.D1) if os.path.exists(path(d))]
    P, gap = load(D)
    tot, tot1, thin = 0.0, 0.0, []
    for d in D:                                        # 部品を使わない数え直し
        raw, B = lzma.decompress(open(path(d), "rb").read()), {}
        for i in range(0, len(raw), 24):
            if raw[i + 20:i + 24] != b"\0\0\0\0":
                B[int.from_bytes(raw[i:i + 4], "big")] = (int.from_bytes(raw[i + 4:i + 8], "big"), int.from_bytes(raw[i + 8:i + 12], "big"))
        at = lambda s: B[s][0] if s in B else B[max(t for t in B if t < s)][1]      # noqa: E731
        if 60 * 60 not in B:                           # 10時ちょうどの1分に取引がない日（1時間足の始値は、その後の最初の取引になる）
            thin.append(d)
        tot += (at(55 * 60) - at(80 * 60)) / 10
        tot1 += (at(56 * 60) - at(80 * 60)) / 10
    s = short(P).sum()
    H = G.hours()
    same = sum(abs(H[G.eh(d, 1)] - P[i, 60]) < 1e-9 for i, d in enumerate(D) if d not in thin)
    print("1分足のあるゴトー日", len(D), "日（", D[0], "〜", D[-1], "）、10時の値段が1時間足と同じ", same, "日、10時に取引がなかった日", [str(d) for d in thin], "、使う分に取引がなかった所", gap)
    print("数え直しとの差", f"{abs(s - tot):.1e}", "OK" if abs(s - tot) < 1e-6 and same == len(D) - len(thin) and len(thin) < 9 else "ちがう", "　わざと1分ずらすと変わる", abs(s - tot1) > 1e-3)
    assert abs(s - tot) < 1e-6 and same == len(D) - len(thin) and len(thin) < 9


def line(nm, v):
    n = v - COST
    return dict(組=nm, 回数=len(v), 費用の前pips=r4(v.mean()), 費用の前t値=r4(G.tval(v)), 費用の後pips=r4(n.mean()), 費用の後t値=r4(G.tval(n)), 勝率=r4(100 * (n > 0).mean(), 1), いちばん悪い回pips=r4(n.min(), 1))


def gate():
    os.makedirs(OUT, exist_ok=True)
    D = want(dt.date(2025, 1, 1), SEEN - dt.timedelta(days=1))
    miss = [d for d in D if not os.path.exists(path(d))]
    if miss:
        sys.exit(f"まだ {len(miss)} 日たりない：{miss[0]}〜{miss[-1]}")
    P, _ = load(D)
    v, y = short(P), np.array([d.year for d in D])
    R = pd.DataFrame([line("2025年1月〜2026年3月25日（見ていない日）", v), line("　2025年", v[y == 2025]), line("　2026年1〜3月", v[y == 2026])])
    R.to_csv(os.path.join(OUT, "gate.csv"), index=False)
    print(R.to_string(index=False), "\n関門：", "○ 段階2へ" if v.mean() > COST else "× ここで終わり")
    W = pd.DataFrame([dict(売る時刻=f"9時{a}分", **{f"{10 + (b - 60) // 60}時{(b - 60) % 60:02d}分": r4(short(P, a, b).mean() - COST) for b in EX}) for a in IN])
    W.to_csv(os.path.join(OUT, "gate_near.csv"), index=False)
    print("参考：時刻を変えた時の、費用の後の平均 pips\n", W.to_string(index=False))


def run():
    os.makedirs(OUT, exist_ok=True)
    D = want(G.D0, G.D1)
    assert all(os.path.exists(path(d)) for d in D if d < SEEN), "1分足がそろっていない"
    D = [d for d in D if os.path.exists(path(d))]
    P, _ = load(D)
    old, y = np.array([d < SEEN for d in D]), np.array([d.year for d in D])
    D0, P0, y0 = [d for d in D if d < SEEN], P[old], y[old]
    v = short(P0)
    x, x2 = month(D0, P0, v - COST), month(D0, P0, v - 2 * COST)
    st = [G.stab(x), G.stab(x[24:60]), G.stab(x[60:]), G.stab(x2)]
    near = pd.DataFrame([[G.stab(month(D0, P0, short(P0, a, b) - COST)) for b in EX] for a in IN], index=[f"9時{a}分" for a in IN], columns=[f"10時{b - 60:02d}分" for b in EX])
    rng, k, fk = np.random.default_rng(25), np.arange(len(D0)), []
    for _ in range(2000):
        a = rng.integers(90, 870, len(D0))
        fk.append(G.stab(month(D0, P0, 100 * (P0[k, a] - P0[k, a + BUY - SELL]) - COST)))
    fk, md = np.array(fk), float(np.median(near.to_numpy()))
    p95, e = float(np.quantile(fk, .95)), v[y0 <= 2018] - COST
    l1, l2, l3, l4 = st[0] >= 1 and min(st[1:]) >= .5, md >= .8, st[0] > p95, e.mean() > 0
    R = pd.DataFrame([dict(線=1, 内容="2019年から／2021〜23年／2024〜26年3月／費用2倍", 数字="／".join(f"{q:.2f}" for q in st), 判定="○" if l1 else "×"),
                      dict(線=2, 内容="25通りの真ん中（下〜上）", 数字=f"{md:.2f}（{near.to_numpy().min():.2f}〜{near.to_numpy().max():.2f}）", 判定="○" if l2 else "×"),
                      dict(線=3, 内容="でたらめな時刻の95%点", 数字=f"{p95:.2f}（真ん中 {np.median(fk):.2f}、本物以上 {int((fk >= st[0]).sum())}/2000）", 判定="○" if l3 else "×"),
                      dict(線=4, 内容="2017〜2018年の費用の後の平均", 数字=f"{e.mean():+.2f}pips（t {G.tval(e):.2f}、{len(e)}回）", 判定="○" if l4 else "×")])
    mid = st[0] >= .5 and st[3] >= 0 and md >= .5 and l3
    R.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    near.round(2).to_csv(os.path.join(OUT, "near.csv"))
    print(R.to_string(index=False), "\n答え：", "★（仮）" if l1 and l2 and l3 and l4 else "△" if mid else "×")
    print(near.round(2).to_string())
    Y = pd.DataFrame([line("見ていない日ぜんぶ", v)] + [line(f"{q}年" + ("（3月25日まで）" if q == 2026 else ""), v[y0 == q]) for q in sorted(set(y0))] + [line("思いついた時に見た日（2026年3月30日から）", short(P[~old]))])
    Y.to_csv(os.path.join(OUT, "years.csv"), index=False)
    print(Y.to_string(index=False))
    W = pd.DataFrame([dict(分=t, 時刻=f"{9 + t // 60}時{t % 60:02d}分", 九時55分からの平均pips=r4(np.mean(100 * (P0[:, t] - P0[:, SELL])))) for t in (0, 30, 45, 50, 53, 54, 55, 56, 57, 58, 60, 65, 70, 75, 80, 90, 105, 120, 180, 360)])
    W.to_csv(os.path.join(OUT, "path.csv"), index=False)
    print(W.T.to_string(header=False))
    if len(sys.argv) > 4:
        A = np.load(sys.argv[4])[:, 24:24 + NM]
        for lot in (0.1, 0.5):                         # 1ロット＝10万ドル。1pips＝1ロットで1,000円、資金97.5万円
            q = np.bincount([(d.year - 2019) * 12 + d.month - 1 for d in D0 if d.year >= 2019], weights=(v[y0 >= 2019] - COST) * 1000 * lot / 975000 * 100, minlength=NM)
            print(f"{lot}ロット：1年 {12 * q.mean() * 9750:+,.0f}円、オススメの形に足した見込み {np.median([G.stab(a) for a in A]):.3f} → {np.median([G.stab(a + q) for a in A]):.3f}（2026年3月まで）")


def real():
    """後から足した表（線は変えない）：実際の往復の費用がいくつなら、先に決めた4本の線を通るか"""
    D = [d for d in want(G.D0, SEEN - dt.timedelta(days=1)) if os.path.exists(path(d))]
    P, _ = load(D)
    v, y, M, W = short(P), np.array([d.year for d in D]), {}, {(a, b): short(P, a, b) for a in IN for b in EX}
    rng, k = np.random.default_rng(25), np.arange(len(D))
    F = [(a, 100 * (P[k, a] - P[k, a + BUY - SELL])) for a in (rng.integers(90, 870, len(D)) for _ in range(1000))]
    for c in (0.9, 1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0):
        x, x2 = month(D, P, v - c), month(D, P, v - 2 * c)
        st = [G.stab(x), G.stab(x[24:60]), G.stab(x[60:]), G.stab(x2)]
        md = np.median([G.stab(month(D, P, q - c)) for q in W.values()])
        p95 = np.quantile([G.stab(month(D, P, q - c)) for _, q in F], .95)
        e = v[y <= 2018] - c
        ok = (st[0] >= 1 and min(st[1:]) >= .5, md >= .8, st[0] > p95, e.mean() > 0)
        M[c] = dict(往復の費用pips=c, 安定度2019年から=r4(st[0]), うち2021から23=r4(st[1]), うち2024から26=r4(st[2]), 費用2倍=r4(st[3]), 真ん中25通り=r4(md), でたらめの95点=r4(p95), 古い年の平均pips=r4(e.mean()), 四本の線="".join("○" if q else "×" for q in ok), 一年の円_0_1ロット=r4(100 * (v[y >= 2019] - c).sum() / (NM / 12), 0))
    R = pd.DataFrame(M.values())
    R.to_csv(os.path.join(OUT, "real_cost.csv"), index=False)
    print(R.to_string(index=False))


def dates():
    """2026年12月25日〜2027年12月のゴトー日の表（銀行が休みの日は、前の営業日）"""
    import holidays
    jp, W, out = holidays.Japan(years=(2026, 2027, 2028)), "月火水木金土日", {}
    ok = lambda d: d.weekday() < 5 and d not in jp and (d.month, d.day) not in ((12, 31), (1, 1), (1, 2), (1, 3))      # noqa: E731
    for y, m in [(2026, 12)] + [(2027, k) for k in range(1, 13)]:
        for k in (5, 10, 15, 20, 25, 30):
            if (y, m) == (2026, 12) and k < 25 or (m == 2 and k == 30):
                continue
            d = dt.date(y, m, k)
            while not ok(d):
                d -= dt.timedelta(days=1)
            out[d] = out.get(d, True) and (d.day, d.month) != (k, m)      # 5月5日が4月30日にずれるように、同じ日になったら1回だけ書く
    M = sorted({(d.year, d.month) for d in out})
    R = pd.DataFrame([dict(月=f"{y}年{m}月", ゴトー日="、".join(f"{d.day}({W[d.weekday()]})" + "*" * out[d] for d in sorted(out) if (d.year, d.month) == (y, m))) for y, m in M])
    R.to_csv(os.path.join(OUT, "dates_2027.csv"), index=False)
    print(R.to_string(index=False), "\n* は、休みで前にずれた日")


def others(a, b):
    """銀行が開いていて、ゴトー日でない日（第26部）"""
    B = G.bank()
    g = set(G.gotobi(B))
    return [d for d in sorted(B) if a <= d <= b and d not in g]


def gate_all():
    """第26部の段階1：ゴトー日でない営業日の、2025年1月〜2026年3月25日"""
    D = others(dt.date(2025, 1, 1), SEEN - dt.timedelta(days=1))
    miss = [d for d in D if not os.path.exists(path(d))]
    if miss:
        sys.exit(f"まだ {len(miss)} 日たりない：{miss[0]}〜{miss[-1]}")
    Q = want(dt.date(2025, 1, 1), SEEN - dt.timedelta(days=1))
    (P, _), (Pg, _) = load(D), load(Q)
    v, w = short(P), short(Pg)
    y, wd = np.array([d.year for d in D]), np.array([d.weekday() for d in D])
    R = pd.DataFrame([line("ゴトー日でない営業日", v), line("　2025年", v[y == 2025]), line("　2026年1〜3月", v[y == 2026]), line("　金曜", v[wd == 4]), line("　月〜木曜", v[wd < 4]), line("（くらべ）ゴトー日", w)])
    R.to_csv(os.path.join(OUT, "all_gate.csv"), index=False)
    se = np.sqrt(v.var(ddof=1) / len(v) + w.var(ddof=1) / len(w))
    print(R.to_string(index=False), f"\nゴトー日との差 {w.mean() - v.mean():+.2f}pips（t {(w.mean() - v.mean()) / se:.2f}）", "\n関門：", "○ 段階2へ" if v.mean() > COST else "× ゴトー日だけにする")
    W = pd.DataFrame([dict(売る時刻=f"9時{a}分", **{f"{10 + (b - 60) // 60}時{(b - 60) % 60:02d}分": r4(short(P, a, b).mean() - COST) for b in EX}) for a in IN])
    W.to_csv(os.path.join(OUT, "all_near.csv"), index=False)
    print(W.to_string(index=False))


def spread():
    """後から足した確かめ（判定は変えない）：9時55分の前後で、売値と買値の差が広がっていないか。<買値の1分足> は同じ名前のファイルの置き場"""
    def op(f):
        q = np.frombuffer(lzma.decompress(open(f, "rb").read()), G.DT)
        q, x = q[q["v"] > 0], np.full(1440, np.nan)
        x[q["t"].astype(int) // 60] = q["o"] / 1000
        return x
    D = [d for d in want(G.D0, G.D1) if os.path.exists(path(d)) and os.path.exists(os.path.join(sys.argv[4], f"USDJPY_{d}.bi5"))]
    B, K = np.array([op(path(d)) for d in D]), np.array([op(os.path.join(sys.argv[4], f"USDJPY_{d}.bi5")) for d in D])
    w = 100 * (K - B)
    W = pd.DataFrame([dict(時刻=f"{9 + t // 60}時{t % 60:02d}分", 差の真ん中pips=r4(np.nanmedian(w[:, t])), 上から1割pips=r4(np.nanquantile(w[:, t], .9))) for t in (0, 30, 45, 50, 53, 54, 55, 56, 57, 60, 65, 75, 80, 90, 120, 180)])
    W.to_csv(os.path.join(OUT, "spread.csv"), index=False)
    print("日数", len(D), D[0], "〜", D[-1], "\n", W.to_string(index=False))


def highs(D, a, b):
    """a 分から b 分までの、1分ごとの高値（売っている間に、いちばん逆へ行った所を見る）"""
    X = np.full((len(D), b - a), np.nan)
    for i, d in enumerate(D):
        q = np.frombuffer(lzma.decompress(open(path(d), "rb").read()), G.DT)
        q = q[q["v"] > 0]
        k = q["t"].astype(int) // 60
        z = (k >= a) & (k < b)
        X[i, k[z] - a] = q["h"][z] / 1000
    return X


def more():
    """後から足した表（判定は変えない）：費用・時刻のずれ・損切り・日の種類・落ち込み・円"""
    D = [d for d in want(G.D0, SEEN - dt.timedelta(days=1)) if os.path.exists(path(d))]
    P, _ = load(D)
    y, L = np.array([d.year for d in D]), {}
    m = np.array([(d.year - 2019) * 12 + d.month - 1 for d in D])
    print("使った日", len(D), D[0], "〜", D[-1])
    R = []
    for nm, a, b in (("9時55分に売る", 55, 80), ("9時54分に売る", 54, 80), ("9時50分に売る", 50, 80), ("9時55分・1分遅れ（56分に売り21分に買い戻す）", 56, 81)):
        v = short(P, a, b)
        for c in (0.9, 1.6, 2.0, 2.5, 3.2, 4.0):
            R.append(dict(形=nm, 往復の費用pips=c, 一回の平均pips=r4((v - c).mean()), t値=r4(G.tval(v - c)), 安定度2019年から=r4(G.stab(month(D, P, v - c))), プラスの年=f"{sum((v[y == q] - c).mean() > 0 for q in set(y))}/{len(set(y))}"))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "cost.csv"), index=False)
    print(R.to_string(index=False))
    v, up = short(P, 54, 80), 100 * (P[:, 54] - P[:, 0])
    Q = [line("9時→9時54分に上がっていた日", v[up > 0]), line("9時→9時54分に下がっていた日", v[up <= 0])]
    big = np.abs(up) - np.nanmedian(np.abs(up))         # 9時ちょうどに取引がなかった日（12月25日など）は NaN で、どちらにも入らない
    Q += [line("朝の動きが大きかった日", v[big > 0]), line("朝の動きが小さかった日", v[big <= 0])]
    Q += [line(f"{nm}", v[z]) for nm, z in (("5日・15日・25日", np.array([d.day % 10 == 5 for d in D])), ("10日・20日・30日", np.array([d.day % 10 == 0 for d in D])), ("前にずれた日（銀行が休み）", np.array([d.day % 5 != 0 for d in D])),
                                            ("金曜", np.array([d.weekday() == 4 for d in D])), ("月〜木曜", np.array([d.weekday() < 4 for d in D])))]
    pd.DataFrame(Q).to_csv(os.path.join(OUT, "kinds.csv"), index=False)
    print("9時54分に売った時\n", pd.DataFrame(Q).to_string(index=False))
    X = 100 * (highs(D, 54, 80) - P[:, [54]])                # 売った値段から、どれだけ逆へ行ったか
    S = []
    for st in (10, 15, 20, 30, 50, 999):
        hit = np.nanmax(X, 1) >= st
        w = np.where(hit, -st, v) - COST
        S.append(dict(損切りpips="なし" if st == 999 else st, 損切りの回数=int(hit.sum()), 一回の平均pips=r4(w.mean()), t値=r4(G.tval(w)), 安定度2019年から=r4(G.stab(month(D, P, w))), いちばん悪い回pips=r4(w.min(), 1)))
    pd.DataFrame(S).to_csv(os.path.join(OUT, "stop.csv"), index=False)
    print(pd.DataFrame(S).to_string(index=False), "\n売った後、逆へ行ったいちばん深い所の真ん中", r4(np.median(np.nanmax(X, 1)), 1), "pips、上から5%", r4(np.quantile(np.nanmax(X, 1), .95), 1), "pips")
    for nm, z in (("2019年から", y >= 2019), ("2017年から", y >= 2017)):
        n = v[z] - COST
        c = np.r_[0, np.cumsum(n)]
        dd, lose, cur = (np.maximum.accumulate(c) - c).max(), 0, 0
        for q in n:
            cur = cur + 1 if q <= 0 else 0
            lose = max(lose, cur)
        t = np.bincount(m[z] - m[z].min(), weights=n)
        L[nm] = dict(期間=nm, 回数=len(n), 一年の回数=r4(len(n) / (len(t) / 12), 1), 一年のpips=r4(n.sum() / (len(t) / 12), 0), 点一ロットの一年の円=r4(100 * n.sum() / (len(t) / 12), 0), いちばん深い落ち込みpips=r4(dd, 0), 続けて負けた最大=lose, マイナスの月の割合=r4(100 * (t < 0).mean(), 0), いちばん悪い月pips=r4(t.min(), 0))
    pd.DataFrame(L.values()).to_csv(os.path.join(OUT, "yen.csv"), index=False)
    print(pd.DataFrame(L.values()).to_string(index=False))


# ---------------------------------------------------------------- 第32部（計画書 research/after_fix_old.md）
LOOK = 60


def big(P):
    """朝9時→9時54分の動きが、それまで60回のゴトー日の真ん中より大きいか（はじめの60回は使わない）"""
    m = pd.Series(np.abs(P[:, 54] - P[:, 0]))
    q = m.rolling(LOOK).median().shift(1)
    return np.where(q.isna(), np.nan, (m > q).astype(float)), m.to_numpy()


def old(go=True):
    """引数の <1分足の置き場> は2017年からの日、4つ目の引数が2010〜2016年の日"""
    global MD
    new, MD = MD, sys.argv[4]
    D = sorted(dt.date.fromisoformat(f[7:17]) for f in os.listdir(MD) if f.endswith(".bi5"))
    none = [f for f in os.listdir(MD) if f.endswith(".none")]
    P, gap = load(D)
    b, m = big(P)
    y = np.array([d.year for d in D])
    print("2010〜2016年の1分足", len(D), "日（", D[0], "〜", D[-1], "）、取引のなかった日", len(none), "、使う時刻の空き", gap, "、大きい日", int(np.nansum(b)), "・小さい日", int((b == 0).sum()))
    # 数え直し：部品を使わずに、元の数字から
    t0 = 0.0
    for d in D[::9]:
        raw, B = lzma.decompress(open(path(d), "rb").read()), {}
        for i in range(0, len(raw), 24):
            if raw[i + 20:i + 24] != b"\0\0\0\0":
                B[int.from_bytes(raw[i:i + 4], "big")] = (int.from_bytes(raw[i + 4:i + 8], "big"), int.from_bytes(raw[i + 8:i + 12], "big"))
        at = lambda s: B[s][0] if s in B else B[max(t for t in B if t < s)][1]      # noqa: E731
        t0 += (at(55 * 60) - at(80 * 60)) / 10
    e = abs(short(P)[::9].sum() - t0)
    print("数え直しとの差", f"{e:.1e}")
    assert e < 1e-6
    if not go:
        return
    v = short(P)
    pct = 100 * (P[:, SELL] - P[:, BUY]) / P[:, SELL]
    R = [line("2010〜2016年の全部", v)] + [line(f"{q}年", v[y == q]) for q in sorted(set(y))] + [line("大きい日", v[b == 1]), line("小さい日", v[b == 0])]
    for r, w in zip(R, [np.ones(len(y), bool)] + [y == q for q in sorted(set(y))] + [b == 1, b == 0]):
        r["費用の前_今の値段なら何pips"] = r4(pct[w].mean() * 161.53)
    x, z = v[b == 1], v[b == 0]
    d = x.mean() - z.mean()
    t = d / np.sqrt(x.var(ddof=1) / len(x) + z.var(ddof=1) / len(z))
    l1, l2, l3 = v.mean() > 0 and G.tval(v) >= 2, d > 0 and t >= 1.5, x.mean() > COST
    # 線4：見たことのある2019年1月〜2026年3月で、絞った形
    MD = new
    E = [q for q in want(G.D0, G.D1) if os.path.exists(path(q))]
    Q, _ = load(E)
    k = np.array([q < SEEN for q in E])
    bb, _ = big(Q)
    w = short(Q)
    st = lambda keep, c: G.stab(month([q for q, a in zip(E, keep) if a], Q[keep], w[keep] - c))     # noqa: E731
    use = k & (bb == 1)
    mo = lambda keep, c: month([q for q, a in zip(E, keep) if a], Q[keep], w[keep] - c)             # noqa: E731
    a = mo(use, COST)
    S4 = [G.stab(a), G.stab(a[24:60]), G.stab(a[60:]), st(use, 2 * COST)]
    rng, pool, F = np.random.default_rng(32), np.flatnonzero(k & np.isfinite(bb)), []
    for _ in range(2000):
        q = np.zeros(len(E), bool)
        q[rng.choice(pool, int(use.sum()), replace=False)] = True
        F.append(st(q, COST))
    p95 = float(np.quantile(F, .95))
    l4 = S4[0] >= 1 and min(S4[1:]) >= .5 and S4[0] > p95
    ln = [dict(線=1, 内容="2010〜2016年の費用の前", 数字=f"{v.mean():+.2f}pips（t {G.tval(v):.2f}、{len(v)}回）", 判定="○" if l1 else "×"),
          dict(線=2, 内容="大きい日と小さい日の差", 数字=f"{d:+.2f}pips（t {t:.2f}、{len(x)}回と{len(z)}回）", 判定="○" if l2 else "×"),
          dict(線=3, 内容="大きい日だけの費用の後", 数字=f"{x.mean() - COST:+.2f}pips（t {G.tval(x - COST):.2f}）", 判定="○" if l3 else "×"),
          dict(線=4, 内容="絞った形の2019年から／2021〜23年／2024〜26年3月／費用2倍（でたらめの95%点）", 数字="／".join(f"{q:.2f}" for q in S4) + f"（{p95:.2f}）", 判定="○" if l4 else "×")]
    pd.DataFrame(ln).to_csv(os.path.join(OUT, "old_lines.csv"), index=False)
    pd.DataFrame(R).to_csv(os.path.join(OUT, "old_years.csv"), index=False)
    print(pd.DataFrame(R).to_string(index=False), "\n", pd.DataFrame(ln).to_string(index=False), "\n答え：", "★（仮）" if l1 and l2 and l3 and l4 else "昔からある動き。形は△のまま" if l1 else "×")
    N = pd.DataFrame([dict(売る時刻=f"9時{a}分", **{f"{10 + (c - 60) // 60}時{(c - 60) % 60:02d}分": r4(short(P, a, c).mean()) for c in EX}) for a in IN])
    N.to_csv(os.path.join(OUT, "old_near.csv"), index=False)
    print("参考：2010〜2016年の、時刻を変えた時の費用の前の平均 pips\n", N.to_string(index=False))
    print("参考：絞らない形の線4", [r4(q) for q in (G.stab(mo(k, COST)), G.stab(mo(k, COST)[24:60]), G.stab(mo(k, COST)[60:]), st(k, 2 * COST))], "　絞った回数", int(use.sum()), "/", int(k.sum()))


if __name__ == "__main__":
    dict(check=check, gate=gate, run=run, more=more, gate_all=gate_all, spread=spread, real=real, dates=dates, old=old, old_check=lambda: old(False))[sys.argv[2]]()
