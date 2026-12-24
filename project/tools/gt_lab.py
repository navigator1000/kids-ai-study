#!/usr/bin/env python3
"""ドル円の仲値：ゴトー日の朝9時に買い、9時55分に閉じる（第19部、2026-12-24）。計画書 research/gotobi.md。

値段は Dukascopy の売値（USDJPY_<年-月>.bi5＝1時間足、USDJPY_<年-月-日>.bi5＝1分足）。日本時間の9時＝UTC の0時。
  python3 -I -W ignore project/tools/gt_lab.py <1時間足の置き場> check [<yahoo.json>]   道具の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/gt_lab.py <1時間足の置き場> gate                    段階1（関門）
  python3 -I -W ignore project/tools/gt_lab.py <1時間足の置き場> check2 <1分足の置き場>      段階2の確かめ（成績は出さない）
  python3 -I -W ignore project/tools/gt_lab.py <1時間足の置き場> late <1分足の置き場>        後から足した確かめ：9時55分と10時の差
  python3 -I -W ignore project/tools/gt_lab.py <1時間足の置き場> run <1分足の置き場> <a144.npy>   段階2
"""
import datetime as dt
import glob
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "research", "gotobi")
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
D0, D1 = dt.date(2017, 1, 1), dt.date(2026, 11, 30)
COST, NM = 1.6, 95                                     # 往復の pips。月の番号は2019年1月が0、2026年11月が94
r4 = lambda x, n=2: round(float(x), n)                 # noqa: E731


def bank():
    """銀行の営業日（土日・祝日・12月31日〜1月3日を除く）"""
    import holidays
    jp = holidays.Japan(years=range(2016, 2028))
    d, out = dt.date(2016, 12, 1), []
    while d <= dt.date(2026, 12, 31):
        if d.weekday() < 5 and d not in jp and (d.month, d.day) not in ((12, 31), (1, 1), (1, 2), (1, 3)):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def gotobi(B):
    """5・10・15・20・25・30日。休みなら前の営業日"""
    S, out = set(B), set()
    for y in range(2017, 2027):
        for m in range(1, 13):
            for k in (5, 10, 15, 20, 25, 30):
                try:
                    d = dt.date(y, m, k)
                except ValueError:
                    continue
                while d not in S:
                    d -= dt.timedelta(days=1)
                out.add(d)
    return sorted(d for d in out if D0 <= d <= D1)


def hours():
    """UTC の1時間足。{時刻（epoch 時間）: 始値}"""
    H = {}
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "USDJPY_*.bi5"))):
        a, t0 = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT), int(np.datetime64(f[-11:-4] + "-01", "h").astype(np.int64))
        for r in a[a["v"] > 0]:
            assert r["t"] % 3600 == 0
            H[t0 + int(r["t"]) // 3600] = int(r["o"]) / 1000
    return H


eh = lambda d, h=0: (d - dt.date(1970, 1, 1)).days * 24 + h      # noqa: E731  その日（UTC）の h 時


def table(H, a=0, b=1):
    """営業日ごとの、UTC a 時から b 時までの値動き（pips と %）"""
    B = [d for d in bank() if D0 <= d <= D1]
    G = set(gotobi(bank()))
    R = [(d, H[eh(d, a)], H[eh(d, b)], d in G) for d in B if eh(d, a) in H and eh(d, b) in H]
    T = pd.DataFrame(R, columns=["d", "p", "q", "g"])
    T["pip"], T["pct"] = 100 * (T.q - T.p), 100 * (T.q / T.p - 1)
    T["y"], T["m"] = [d.year for d in T.d], [(d.year - 2019) * 12 + d.month - 1 for d in T.d]
    return T


def tval(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(len(x))


def stab(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(12) if x.std() > 0 else 0.0


def month(T, cost=COST):
    """2019年1月からの月ごとの成績（%、費用の後）"""
    t = T[T.m >= 0]
    return np.bincount(t.m, t.pct - cost / t.p, NM)


def row(nm, t, cost=COST):
    n = t.pip - cost
    return dict(組=nm, 回数=len(t), 費用の前pips=r4(t.pip.mean()), t値=r4(tval(t.pip)), 上がった割合=r4(100 * (t.pip > 0).mean(), 1), 費用の後pips=r4(n.mean()), 費用の後t値=r4(tval(n)), いちばん悪い回pips=r4(t.pip.min(), 1))


def check():
    B = bank()
    G = gotobi(B)
    print("営業日", sum(D0 <= d <= D1 for d in B), "日、ゴトー日", len(G), "日、1年ごと", dict(pd.Series([d.year for d in G]).value_counts().sort_index()))
    known = {dt.date(2024, 5, 2), dt.date(2025, 1, 10), dt.date(2023, 12, 29), dt.date(2026, 9, 18), dt.date(2024, 8, 9), dt.date(2025, 2, 25)}      # 手で数えた日：2024-05-05 は祝日の前の5月2日、2023-12-30 は土曜なので29日
    assert known <= set(G) and dt.date(2024, 5, 3) not in B and dt.date(2025, 12, 31) not in B and dt.date(2017, 5, 5) not in B
    H = hours()
    miss = [d for d in B if D0 <= d <= D1 and not (eh(d) in H and eh(d, 1) in H)]
    print("1時間足", len(H), "本。9時か10時の値段がない営業日", miss)
    T = table(H)
    tot, n = 0.0, 0                                    # 部品を使わない数え直し：ファイルを1つずつ読み、その月のゴトー日だけ拾う
    for f in sorted(glob.glob(os.path.join(sys.argv[1], "USDJPY_*.bi5"))):
        raw, y, m = lzma.decompress(open(f, "rb").read()), int(f[-11:-7]), int(f[-6:-4])
        o = {int.from_bytes(raw[i:i + 4], "big"): int.from_bytes(raw[i + 4:i + 8], "big") for i in range(0, len(raw), 24) if raw[i + 20:i + 24] != b"\0\0\0\0"}
        for d in G:
            if (d.year, d.month) == (y, m) and (d.day - 1) * 86400 in o and (d.day - 1) * 86400 + 3600 in o:
                tot, n = tot + (o[(d.day - 1) * 86400 + 3600] - o[(d.day - 1) * 86400]) / 10, n + 1
    a = T[T.g].pip
    print("数え直し：ゴトー日", n, "回、合計の差", f"{abs(a.sum() - tot):.1e}", "OK" if n == len(a) and abs(a.sum() - tot) < 1e-6 and n > 500 else "ちがう")
    assert n == len(a) and abs(a.sum() - tot) < 1e-6 and n > 500
    w = table(H, 1, 2)[lambda t: t.g].pip              # わざと1時間ずらす
    print("わざと1時間ずらすと合計は変わる", abs(w.sum() - tot) > 1)
    if len(sys.argv) > 3:                              # 時刻の合わせ：ヤフーの1時間足と、1時間ごとの動きの相関
        q = json.load(open(sys.argv[3]))["chart"]["result"][0]
        Y = {int(t) // 3600: o for t, o in zip(q["timestamp"], q["indicators"]["quote"][0]["open"]) if o and t % 3600 == 0}
        for s in (-1, 0, 1):
            k = [t for t in Y if t + 1 in Y and t + s in H and t + s + 1 in H]
            print(f"   ヤフーと{s:+d}時間：{len(k)}本、相関 {np.corrcoef([Y[t + 1] / Y[t] for t in k], [H[t + s + 1] / H[t + s] for t in k])[0, 1]:.3f}、値段の差の真ん中 {np.median([abs(Y[t] - H[t + s]) for t in k]):.3f}円")


def gate():
    os.makedirs(OUT, exist_ok=True)
    H = hours()
    T = table(H)
    g, o = T[T.g], T[~T.g]
    ok = g.pip.mean() > 0 and tval(g.pip) >= 2 and g.pip.mean() > o.pip.mean()
    print(f"段階1（9時→10時、費用の前）：ゴトー日 {len(g)}回 {g.pip.mean():+.2f}pips（t {tval(g.pip):.2f}）、ほかの営業日 {len(o)}回 {o.pip.mean():+.2f}pips（t {tval(o.pip):.2f}）→ 関門は", "○" if ok else "×")
    rng = np.random.default_rng(19)
    t = T[T.m >= 0].reset_index(drop=True)
    net = (t.pct - COST / t.p).to_numpy()
    real, fk = stab(month(g)), []
    grp = [(q.index.to_numpy(), int(q.g.sum())) for _, q in t.groupby("m")]
    for _ in range(2000):
        x = np.zeros(NM)
        for i, (ix, k) in enumerate(grp):
            x[i] = net[rng.choice(ix, k, replace=False)].sum()
        fk.append(stab(x))
    fk = np.array(fk)
    print(f"9時→10時の安定度（2019年から、費用の後）{real:.2f}、費用2倍 {stab(month(g, 2 * COST)):.2f}、費用0 {stab(month(g, 0)):.2f}　でたらめ2,000組の真ん中 {np.median(fk):.2f}・95%点 {np.quantile(fk, .95):.2f}・本物以上 {int((fk >= real).sum())}")
    pd.DataFrame([dict(項目="本物", 数字=real), dict(項目="真ん中", 数字=np.median(fk)), dict(項目="95%点", 数字=np.quantile(fk, .95)), dict(項目="本物以上の数", 数字=int((fk >= real).sum()))]).to_csv(os.path.join(OUT, "fake.csv"), index=False)
    R = [row("ゴトー日", g), row("ほかの営業日", o)]
    R += [row(f"ゴトー日・{a}〜{b}年", g[(g.y >= a) & (g.y <= b)]) for a, b in ((2017, 2020), (2021, 2023), (2024, 2026), (2023, 2026))]
    R += [row(f"ほかの営業日・{a}〜{b}年", o[(o.y >= a) & (o.y <= b)]) for a, b in ((2017, 2020), (2021, 2023), (2024, 2026), (2023, 2026))]
    R += [row(f"ゴトー日・{y}年", g[g.y == y]) for y in range(2017, 2027)]
    wd = np.array([d.weekday() for d in T.d])
    R += [row(f"全部の営業日・{'月火水木金'[k]}曜", T[wd == k]) for k in range(5)]
    B = [d for d in bank() if D0 <= d <= D1]
    last = {d for d, e in zip(B, B[1:] + [None]) if e is None or e.month != d.month}
    R += [row("月の最後の営業日", T[T.d.isin(last)]), row("ゴトー日でない金曜", T[(wd == 4) & ~T.g]), row("ゴトー日の金曜", T[(wd == 4) & T.g])]
    for lab, a in (("前の晩21時", -12), ("0時", -9), ("3時", -6), ("6時", -3), ("7時", -2), ("8時", -1)):      # 入る時刻を早くした時。月曜は、前の晩が日曜なので値段がない時刻は数えない
        q = table(H, a, 1)
        R += [row(f"ゴトー日・{lab}→10時", q[q.g]), row(f"ほかの営業日・{lab}→10時", q[~q.g])]
    for lab, a, b in (("10時→11時", 1, 2), ("10時→12時", 1, 3), ("10時→15時", 1, 6)):
        q = table(H, a, b)
        R += [row(f"ゴトー日・{lab}", q[q.g]), row(f"ほかの営業日・{lab}", q[~q.g])]
    pd.DataFrame(R).to_csv(os.path.join(OUT, "gate.csv"), index=False)
    print(pd.DataFrame(R).to_string(index=False))


def minutes(G):
    """ゴトー日の1分足。P[日の番号, 分]＝その分の始値（取引のない分は前の終値）。分は UTC 0時（日本時間9時）から数える"""
    P = np.full((len(G), 181), np.nan)
    for i, d in enumerate(G):
        a = np.frombuffer(lzma.decompress(open(os.path.join(sys.argv[3], f"USDJPY_{d}.bi5"), "rb").read()), DT)
        a = a[(a["v"] > 0) & (a["t"] <= 180 * 60)]
        k = a["t"].astype(int) // 60
        P[i, k] = a["o"] / 1000
        c = np.full(181, np.nan)
        c[k] = a["c"] / 1000
        c = pd.Series(c).ffill(limit=5).to_numpy()
        P[i] = np.where(np.isfinite(P[i]), P[i], np.r_[np.nan, c[:-1]])
    return P


IN, EX = (-60, 0, 10, 20, 30), (45, 50, 55, 60, 65)    # 8時・9時・9時10分・20分・30分 × 9時45分〜10時5分


def two():
    """段階2の材料：ゴトー日の表と、分ごとの値段"""
    H = hours()
    G = [d for d in gotobi(bank()) if eh(d) in H and os.path.exists(os.path.join(sys.argv[3], f"USDJPY_{d}.bi5"))]
    P = minutes(G)
    p8 = np.array([H.get(eh(d, -1), np.nan) for d in G])
    T = pd.DataFrame(dict(d=G, y=[d.year for d in G], m=[(d.year - 2019) * 12 + d.month - 1 for d in G]))
    return H, T, P, p8


def leg(T, P, p8, a, b, side=1):
    p, q = (p8 if a == -60 else P[:, a]), P[:, b]
    t = T.assign(p=p, q=q, pip=side * 100 * (q - p), pct=side * 100 * (q / p - 1))
    return t[t.pip.notna()]


def check2():
    H, T, P, p8 = two()
    n = sum(D0 <= d <= D1 and eh(d) in H for d in gotobi(bank()))
    same = [abs(H[eh(d)] - P[i, 0]) < 1e-9 for i, d in enumerate(T.d)]
    sm1 = [abs(H[eh(d, 1)] - P[i, 60]) < 1e-9 for i, d in enumerate(T.d)]
    print("ゴトー日", n, "日のうち1分足のある日", len(T), "日。9時の値段が1時間足と同じ", sum(same), "日、10時も同じ", sum(sm1), "日。値段が抜けた所", int(np.isnan(P).sum()))
    tot = 0.0                                          # 部品を使わない数え直し
    for d in T.d:
        raw = lzma.decompress(open(os.path.join(sys.argv[3], f"USDJPY_{d}.bi5"), "rb").read())
        B = [(int.from_bytes(raw[i:i + 4], "big"), int.from_bytes(raw[i + 4:i + 8], "big"), int.from_bytes(raw[i + 8:i + 12], "big")) for i in range(0, 24 * 200, 24) if raw[i + 20:i + 24] != b"\0\0\0\0"]
        at = lambda s: next((o for t, o, c in B if t == s), None) or [c for t, o, c in B if t < s][-1]      # noqa: E731
        tot += (at(3300) - at(0)) / 10
    a = leg(T, P, p8, 0, 55).pip
    print("数え直し：合計の差", f"{abs(a.sum() - tot):.1e}", "OK" if abs(a.sum() - tot) < 1e-6 and len(a) > 500 else "ちがう", "　わざと1分ずらすと合計は変わる", abs(leg(T, P, p8, 0, 56).pip.sum() - tot) > 1)
    assert abs(a.sum() - tot) < 1e-6 and len(a) > 500 and len(T) == n and np.mean(same) > .99


def run():
    H, T, P, p8 = two()
    t = leg(T, P, p8, 0, 55)
    x, x2 = month(t), month(t, 2 * COST)
    s = [stab(x), stab(x[24:60]), stab(x[60:]), stab(x2)]
    grid = np.array([[stab(month(leg(T, P, p8, a, b))) for b in EX] for a in IN])
    new = t[t.y >= 2023]
    nn = (new.pip - COST)
    G = pd.read_csv(os.path.join(OUT, "fake.csv")).set_index("項目").数字
    l1, l2 = s[0] >= 1 and min(s[1:]) >= .5, np.median(grid) >= .8
    l3, l4 = G["本物"] > G["95%点"], nn.mean() > 0 and tval(nn) >= 1.5
    mid = s[0] >= .5 and s[3] >= 0 and np.median(grid) >= .5 and l3
    R = [dict(線=1, 内容="2019年から／2021〜23年／2024〜26年／費用2倍", 数字="／".join(f"{v:.2f}" for v in s), 判定="○" if l1 else "×"),
         dict(線=2, 内容="25通りの真ん中（下〜上）", 数字=f"{np.median(grid):.2f}（{grid.min():.2f}〜{grid.max():.2f}）", 判定="○" if l2 else "×"),
         dict(線=3, 内容="でたらめ2,000組の95%点（9時→10時）", 数字=f"{G['本物']:.2f} と {G['95%点']:.2f}", 判定="○" if l3 else "×"),
         dict(線=4, 内容="2023年からの1回の平均（費用の後）と t 値", 数字=f"{nn.mean():+.2f}pips・{tval(nn):.2f}（{len(nn)}回）", 判定="○" if l4 else "×")]
    pd.DataFrame(R).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(pd.DataFrame(R).to_string(index=False), "\n答え：", "★（仮）" if l1 and l2 and l3 and l4 else "△" if mid else "×")
    pd.DataFrame(grid.round(2), index=["8時", "9時", "9時10分", "9時20分", "9時半"], columns=["9時45分", "9時50分", "9時55分", "10時", "10時5分"]).to_csv(os.path.join(OUT, "grid.csv"))
    print(pd.read_csv(os.path.join(OUT, "grid.csv"), index_col=0).to_string())
    Q = [row("9時→9時55分・全部", t)] + [row(f"{a}〜{b}年", t[(t.y >= a) & (t.y <= b)]) for a, b in ((2017, 2020), (2021, 2023), (2024, 2026), (2023, 2026))] + [row(f"{y}年", t[t.y == y]) for y in range(2017, 2027)]
    wd = np.array([d.weekday() for d in t.d])
    Q += [row(f"{'月火水木金'[k]}曜", t[wd == k]) for k in range(5)] + [row("金曜でないゴトー日", t[wd != 4])]
    for lab, a, b in (("9時55分に売り→10時20分", 55, 80), ("9時55分に売り→10時55分", 55, 115), ("9時55分に売り→12時", 55, 180)):
        u = leg(T, P, p8, a, b, -1)
        Q += [row(lab, u), row(lab + "・2023年から", u[u.y >= 2023])]
        print(lab, "の安定度", r4(stab(month(u))), r4(stab(month(u)[24:60])), r4(stab(month(u)[60:])))
    for k in range(0, 60, 10):
        Q.append(row(f"9時{k:02d}分→{'9時%02d分' % (k + 10) if k < 50 else '10時'}", leg(T, P, p8, k, k + 10)))
    pd.DataFrame(Q).to_csv(os.path.join(OUT, "main.csv"), index=False)
    print(pd.DataFrame(Q).to_string(index=False))
    u = t[t.m >= 0]
    yen = 100 * (u.pip - COST)                          # 0.1ロット（1万ドル）は1pips＝100円
    c = np.r_[0, yen.cumsum()]
    print(f"0.1ロット：1年 {yen.sum() / 95 * 12:+.0f}円、いちばん悪い1回 {yen.min():.0f}円、落ち込み {(c - np.maximum.accumulate(c)).min():.0f}円、2023年から1年 {yen[u.y >= 2023].sum() / 47 * 12:+.0f}円")
    t.assign(日付=t.d, 九時=t.p, 九時55分=t.q, pips=t.pip.round(1))[["日付", "九時", "九時55分", "pips"]].to_csv(os.path.join(OUT, "trades.csv"), index=False)
    if len(sys.argv) > 4:
        A = np.load(sys.argv[4])[:, 24:]
        sd = lambda a, b: a.mean() / a.std(ddof=1) * np.sqrt(12)      # noqa: E731
        base = np.median([sd(a, 0) for a in A])
        for k in (1, 2, 3):                             # ドル円の量を資金の k 倍（97.5万円なら k×約0.06ロット）
            print(f"オススメの形（1R＝1%）に、ドル円を資金の{k}倍の量で足すと：{base:.3f} → {np.median([sd(a + k * x, 0) for a in A]):.3f}、月の相関 {np.median([np.corrcoef(a, x)[0, 1] for a in A]):.2f}、1年 {12 * k * x.mean():+.2f}%")


def late():
    """後から足した確かめ（判定は変えない）：関門を10時で見たせいで、9時55分の山を見落としていないか。1分足のある日だけで、9時からの平均の道と、9時55分と10時の差を出す"""
    H, T, P, p8 = two()
    pip = 100 * (P - P[:, [0]])
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))      # noqa: E731
    print("1分足のあるゴトー日", len(T), "日（", T.d.min(), "〜", T.d.max(), "）　10時の値段が1時間足と同じ日", sum(abs(H[eh(d, 1)] - P[i, 60]) < 1e-9 for i, d in enumerate(T.d)))
    W = [dict(時刻=f"{9 + k // 60}時{k % 60:02d}分", 九時からの平均pips=r4(np.nanmean(pip[:, k])), 誤差=r4(se(pip[np.isfinite(pip[:, k]), k]))) for k in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 53, 54, 55, 56, 57, 58, 59, 60, 65, 75, 90, 120, 180)]
    pd.DataFrame(W).to_csv(os.path.join(OUT, "late.csv"), index=False)
    print(pd.DataFrame(W).T.to_string(header=False))
    d = pip[:, 55] - pip[:, 60]
    A = table(H)[lambda t: t.g].pip
    print(f"9時55分は10時より {d.mean():+.2f}pips 高い（誤差 {se(d):.2f}）。2017年からの9時→10時の平均 {A.mean():+.2f}pips に足すと、9時→9時55分の見込みは {A.mean() + d.mean():+.2f}pips（費用は{COST}pips）")
    G = [dict(見たもの=nm, 日数=int(np.isfinite(v).sum()), 平均pips=r4(np.nanmean(v)), 誤差=r4(se(v[np.isfinite(v)]))) for nm, v in
         (("9時→9時55分", pip[:, 55]), ("9時→10時", pip[:, 60]), ("9時55分と10時の差", d), ("9時55分→10時15分", pip[:, 75] - pip[:, 55]), ("9時55分→11時", pip[:, 120] - pip[:, 55]))]
    pd.DataFrame(G).to_csv(os.path.join(OUT, "late_gap.csv"), index=False)
    print(pd.DataFrame(G).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, gate=gate, check2=check2, run=run, late=late)[sys.argv[2]]()
