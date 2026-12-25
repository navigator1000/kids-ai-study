#!/usr/bin/env python3
"""為替の決まった時刻の癖を、28の通貨の組へ広げる（第146部、2026-12-25）。計画書 research/pair_hours.md。

使い方
  python3 -I -W ignore project/tools/oe_lab.py find <時間足の置き場をコンマで> [選んだ形を書く json]
    2014年12月までの値段だけを読む（探す段階）
  python3 -I -W ignore project/tools/oe_lab.py run <時間足の置き場をコンマで> <12月の1分足の置き場> <kn の npz> <sv の npz> <kw の npz>
    2015年からの確かめ
"""
import glob
import json
import lzma
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
OUT = os.path.join(HERE, "..", "research", "pair_hours")
DT = np.dtype([("t", ">u4"), ("o", ">u4"), ("c", ">u4"), ("l", ">u4"), ("h", ">u4"), ("v", ">f4")])
USD = {"EURUSD": 1e5, "GBPUSD": 1e5, "AUDUSD": 1e5, "NZDUSD": 1e5, "USDJPY": 1e3, "USDCHF": 1e5, "USDCAD": 1e5}
JA = dict(EUR="ユーロ", GBP="ポンド", AUD="豪ドル", NZD="NZドル", USD="ドル", CAD="カナダ", CHF="スイス", JPY="円")
FEE = dict(EURUSD=.7, GBPUSD=1.4, AUDUSD=.8, NZDUSD=2.0, USDCHF=2.0, USDCAD=2.4, USDJPY=.6, EURJPY=.9, GBPJPY=1.4, AUDJPY=1.0, NZDJPY=1.4, CADJPY=2.1, CHFJPY=2.2, EURGBP=1.4, EURAUD=1.9, GBPAUD=2.4, EURCHF=2.2, EURCAD=3.0, GBPCHF=3.2, GBPCAD=3.5, AUDNZD=3.0, AUDCAD=2.5, AUDCHF=2.5, NZDCAD=3.0,
           NZDCHF=3.0, EURNZD=4.0, GBPNZD=5.0, CADCHF=2.5)
CLOCK = {"ロンドン": ("Europe/London", 1, 17, 18), "東京": ("Asia/Tokyo", 9, 26, 27)}          # 入る時刻の最初と最後、出る時刻の最後
LONG, SAME, TOP, SETS = 6, .3, 5, 200
YEN = 1_850_000                                                           # 新しい形ぜんぶで使う大きさ（ユーロドル1万通貨と同じ）


def stab(v, axis=0):
    v = np.asarray(v, float)
    s = v.std(axis=axis, ddof=1)
    return np.where(s > 0, v.mean(axis=axis) / np.where(s > 0, s, 1), 0) * 12 ** .5


def tval(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * len(x) ** .5)


r4 = lambda x, n=2: f"{float(x):.{n}f}"                                   # noqa: E731


def raw(nm, a, b):
    """a 月から b 月まで（"2003-05" の形）の、1時間足の始値"""
    T, O, miss = [], [], []
    for m in pd.period_range(a, b, freq="M").astype(str):
        f = next((q for d in ARG[0].split(",") for q in [os.path.join(d, f"{nm}_{m}.bi5")] if os.path.exists(q)), None)
        if f is None or not os.path.getsize(f):
            miss.append(m)
            continue
        q = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT)
        q = q[q["v"] > 0]
        T.append(int(np.datetime64(m + "-01", "s").astype(np.int64)) + q["t"].astype(np.int64))
        O.append(q["o"] / USD[nm])
    return pd.Series(np.concatenate(O), np.concatenate(T)), miss


def grid(days, clock, P):
    """その町の平日ごとの、0〜29時の値段（組ごとに 日×30）"""
    tz = CLOCK[clock][0]
    out = {k: np.full((len(days), 30), np.nan, np.float32) for k in P}
    for h in range(CLOCK[clock][1], CLOCK[clock][3] + 1):
        q = (days + pd.Timedelta(hours=h)).tz_localize(tz, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
        s = np.where(q.isna(), -1, q.as_unit("s").asi8)
        for k, v in P.items():
            out[k][:, h] = v.reindex(s).to_numpy()
    return out


def price(G, pair):
    """2つの通貨の値段を、ドルとの組から作る"""
    a, b = pair[:3], pair[3:]
    v = lambda c: 1.0 if c == "USD" else G[c + "USD"] if c + "USD" in G else 1 / G["USD" + c]      # noqa: E731
    return v(a) / v(b)


def build(a, b):
    """days, 形の一覧, 買いの時の値動き（日×形）, 費用（日×形）"""
    P, miss = {}, {}
    for k in USD:
        P[k], miss[k] = raw(k, a, b)
    days = pd.bdate_range(a + "-01", (pd.Period(b, "M") + 1).start_time - pd.Timedelta(days=1))
    form, R, C = [], [], []
    for ck, (_, h0, h1, h2) in CLOCK.items():
        G = grid(days, ck, P)
        for pair in FEE:
            p = price(G, pair)
            c = FEE[pair] * (1e-2 if pair.endswith("JPY") else 1e-4) / p
            for h in range(h0, h1 + 1):
                for n in range(1, min(LONG, h2 - h) + 1):
                    form.append((pair, ck, h, n))
                    R.append((p[:, h + n] / p[:, h] - 1).astype(np.float32))
                    C.append(c[:, h].astype(np.float32))
    return days, form, np.array(R).T, np.array(C).T, miss


def name(f):
    pair, ck, h, n, s = f
    return f"{JA[pair[:3]]}{JA[pair[3:]]}を{ck}{h}時に{'買い' if s > 0 else '売り'}、{h + n}時に閉じる"


def monthly(days, X):
    """日×形 → 月×形（値のない日は0）"""
    m = np.asarray((days.year - days.year[0]) * 12 + days.month - days.month[0])
    st = np.flatnonzero(np.r_[True, m[1:] != m[:-1]])
    return np.add.reduceat(np.nan_to_num(X), st, axis=0)


def find():
    os.makedirs(OUT, exist_ok=True)
    days, form, R, C, miss = build("2003-05", "2014-12")
    print("値段のない月", {k: (len(v), v[:3], v[-1:]) for k, v in miss.items() if v})
    ok = np.isfinite(R) & np.isfinite(C)
    enough = ok.mean(0) >= .8
    R, C = np.where(ok, R, 0), np.where(ok, C, 0)
    print("日", len(days), "　形", len(form), "　値段が8割以上そろう形", int(enough.sum()))
    mc, cut = monthly(days, C), (2009 - 2003) * 12 - 4                       # 2003年5月から数えて、2009年1月の列

    def judge(m):
        """買い・売りの2列。3つの線を通ったか、全体の安定度"""
        A = []
        for s in (1, -1):
            v = s * m - mc
            a, b1, b2 = stab(v), stab(v[:cut]), stab(v[cut:])
            A.append((np.where(enough & (a >= 1) & (b1 >= .5) & (b2 >= .5), a, -9), a, b1, b2))
        return A
    A = judge(monthly(days, R))
    rows = []
    for s, (g, a, b1, b2) in zip((1, -1), A):
        for j in np.flatnonzero(g > 0):
            x = (s * R[:, j] - C[:, j])[ok[:, j]]
            rows.append(dict(j=int(j), 向き=s, 安定度=a[j], 前半=b1[j], 後半=b2[j], 一回の平均_費用の前=100 * (s * R[:, j])[ok[:, j]].mean(), 費用=100 * C[:, j][ok[:, j]].mean(), t=tval(x)))
    rng, N, best = np.random.default_rng(146), [], []
    for _ in range(SETS):
        B = judge(monthly(days, R * rng.choice([-1, 1], len(days)).astype(np.float32)[:, None]))
        N.append(sum(int((q[0] > 0).sum()) for q in B))
        best.append(max(float(np.where(enough, q[1], -9).max()) for q in B))
    print("残った形", len(rows), "　でたらめ200組：真ん中", np.median(N), "　95%点", np.quantile(N, .95), "　でたらめのいちばん良い安定度の95%点", r4(np.quantile(best, .95)))
    T = pd.DataFrame(rows).sort_values("安定度", ascending=False).reset_index(drop=True)
    now = form.index(("EURUSD", "ロンドン", 11, 2))
    base = -R[:, now]
    pick, same, used = [], [], [("いま", base)]
    for q in T.itertuples():
        x = q.向き * R[:, q.j]
        c = [np.corrcoef(x, v)[0, 1] for _, v in used]
        f = (*form[q.j], q.向き)
        if c[0] >= SAME:
            same.append(dict(形=name(f), 相関=c[0], **{k: getattr(q, k) for k in ("安定度", "前半", "後半")}))
        elif max(c) < SAME and len(pick) < TOP:
            pick.append(dict(形=name(f), 組=f[0], 時計=f[1], 入る=f[2], 長さ=f[3], 向き=int(f[4]), 安定度=q.安定度, 前半=q.前半, 後半=q.後半, 一回の平均_費用の前=q.一回の平均_費用の前, 費用=q.費用, t=q.t, いまの形との相関=c[0]))
            used.append((name(f), x))
    P, Z = pd.DataFrame(pick), pd.DataFrame(same)
    T["形"] = [name((*form[j], s)) for j, s in zip(T.j, T.向き)]
    T.drop(columns="j").round(4).to_csv(os.path.join(OUT, "found_2003_2014.csv"), index=False)
    Z.round(3).to_csv(os.path.join(OUT, "same_as_now.csv"), index=False)
    P.round(4).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    json.dump(dict(picks=[[p["組"], p["時計"], p["入る"], p["長さ"], p["向き"]] for p in pick], left=len(rows), other=len(rows) - len(same), fake95=float(np.quantile(N, .95))), open(os.path.join(OUT, "picks.json"), "w"), ensure_ascii=False)
    print("いまのユーロドルの2時間の売り（2003〜2014年）", r4(stab(monthly(days, -R[:, [now]] - C[:, [now]]))[0]))
    print("いまの形と似ているもの", len(Z), "\n", Z.head(6).round(2).to_string(index=False) if len(Z) else "")
    print("選んだ形\n", P.round(3).to_string(index=False) if len(P) else "なし")


def minute(nm, folder):
    """12月の1分足（日ごとのファイル）の始値"""
    T, O = [], []
    for f in sorted(glob.glob(os.path.join(folder, nm + "_2026-12-*.bi5"))):
        if not os.path.getsize(f):
            continue
        q = np.frombuffer(lzma.decompress(open(f, "rb").read()), DT)
        q = q[q["v"] > 0]
        T.append(int(np.datetime64(f[-14:-4], "s").astype(np.int64)) + q["t"].astype(np.int64))
        O.append(q["o"] / USD[nm])
    return pd.Series(np.concatenate(O), np.concatenate(T))


def need(pair):
    return [k for c in (pair[:3], pair[3:]) if c != "USD" for k in USD if c in k]


def follow(picks, days, P):
    """選んだ形の、日ごとの値動き（向きつき）と費用（日×形）"""
    R, C = [], []
    for pair, ck, h, n, s in picks:
        p = price(grid(days, ck, {k: P[k] for k in need(pair)}), pair)
        R.append(s * (p[:, h + n] / p[:, h] - 1))
        C.append(FEE[pair] * (1e-2 if pair.endswith("JPY") else 1e-4) / p[:, h])
    return np.array(R, float).T, np.array(C, float).T


def run():
    folder, rest = ARG[1], ARG[2:]
    sys.argv = ["x", "run", *rest]
    import ns_lab as Q
    R9, F, W, HOLD = Q.F.R, Q.F, Q.W, Q.HOLD
    J = json.load(open(os.path.join(OUT, "picks.json")))
    picks = [tuple(q) for q in J["picks"]]
    ks = sorted({k for q in picks for k in need(q[0])})
    P = {}
    for k in ks:
        P[k], miss = raw(k, "2015-01", "2026-11")
        if miss:
            print("値段のない月", k, miss)
    days = pd.bdate_range("2015-01-01", "2026-11-30")
    R, C = follow(picks, days, P)
    dday = pd.bdate_range("2026-12-01", "2026-12-23")
    Rd, Cd = follow(picks, dday, {k: minute(k, folder) for k in ks})
    print("値段のそろった日の割合", [r4(100 * v, 1) for v in np.isfinite(R).mean(0)], "　12月の日数", [int(v) for v in np.isfinite(Rd).sum(0)])
    m = np.asarray((days.year - 2015) * 12 + days.month - 1)
    mon = lambda x: np.bincount(m, np.nan_to_num(x), 143)                 # noqa: E731
    seg = {"2015〜18年": (0, 48), "2019年から": (48, 143), "2021〜23年": (72, 108), "2024〜26年": (108, 143), "1位と同じ窓": (101, 143)}
    rows = []

    def line(nm, r, c):
        ok = np.isfinite(r)
        x = r - c
        o = {k: float(stab(mon(x)[a:b])) for k, (a, b) in seg.items()}
        rows.append(dict(形=nm, 費用の前の平均=100 * r[ok].mean(), 費用=100 * c[ok].mean(), 費用の後のt=tval(x[ok]), **o, 費用2倍_一九年から=float(stab(mon(r - 2 * c)[48:143]))))
        return o
    for i, q in enumerate(picks):
        line(name(q), R[:, i], C[:, i])
    n = len(picks)
    r, c = np.nansum(R, 1) / n, np.nansum(np.where(np.isfinite(R), C, 0), 1) / n
    o = line("4つを同じ重みで（本命）" if n == 4 else f"{n}つを同じ重みで（本命）", r, c)
    T = pd.DataFrame(rows).set_index("形")
    T.round(4).to_csv(os.path.join(OUT, "from_2015.csv"))
    print(T.round(3).to_string())
    yr = pd.Series(100 * (r - c)).groupby(np.asarray(days.year)).sum()
    yr.round(3).to_csv(os.path.join(OUT, "years.csv"), header=["費用の後（%）"], index_label="年")
    print("年ごと（費用の後、%）", yr.round(2).to_dict())
    H, dr = np.load(rest[1]), F.draws()
    R9.load()
    Z = [R9.series(o_, lots=R9.TOTAL if hasattr(R9, "TOTAL") else R9.PUT) for o_ in range(HOLD)]
    night = np.array([Q.month(z[0]) for z in Z])

    def yen(f):
        v = np.zeros(216)
        v[72:215] = mon(r - f * c) * YEN
        v[215] = np.nansum(np.nansum(Rd, 1) / n - f * np.nansum(np.where(np.isfinite(Rd), Cd, 0), 1) / n) * YEN
        cut = float(np.clip(v[72:120].mean() / v[120:215].mean(), 0, 1)) if v[120:215].mean() > 0 else 0.0
        return np.tile(v, (HOLD, 1)), cut
    one, three = dict(s=1, g=1, t=1), dict(s=.75, g=.75, t=.75)
    O, res = [], {}
    for nm, q, parts in (("いまの1位（国内だけの形）", one, []), ("いまの1位＋新しい形", one, [yen(1)]), ("いまの1位＋新しい形（費用2倍）", one, [yen(2)]),
                         ("第118部の候補", three, [(night, .748)]), ("第118部の候補＋新しい形", three, [(night, .748), yen(1)]), ("第118部の候補＋新しい形（費用2倍）", three, [(night, .748), yen(2)])):
        res[nm] = Q.total(H, q, parts, dr) if parts else F.home(H, dr=dr)
        O.append(dict(形=nm, 新しい形の割り引き=parts[-1][1] if "新しい" in nm else np.nan, **res[nm]))
    O = pd.DataFrame(O).set_index("形")
    O.round(3).to_csv(os.path.join(OUT, "with_home.csv"))
    print(O.round(2).T.to_string())
    x, y, z = res["いまの1位＋新しい形"], res["いまの1位＋新しい形（費用2倍）"], res["第118部の候補＋新しい形"]
    t, two = T["費用の後のt"].iloc[-1], T["費用2倍_一九年から"].iloc[-1]
    G = [("1. 残った数がでたらめの95%点より多く、いまの形と違うものが1つ以上", J["left"] > J["fake95"] and n >= 1, f"{J['left']}個（でたらめの95%点 {J['fake95']:.0f}個）、選んだ形 {n}つ"),
         ("2. 合わせた形の、2015年からの t が2以上", t >= 2, r4(t)),
         ("3. 2019年から0.7以上、21〜23年・24〜26年が0以上、費用2倍で0以上", o["2019年から"] >= .7 and min(o["2021〜23年"], o["2024〜26年"], two) >= 0, "・".join(r4(v) for v in (o["2019年から"], o["2021〜23年"], o["2024〜26年"], two))),
         ("4. いまの1位に足して、1.887以上・窓2.88以上・2019年から3.02以上", x["割り引き十二月"] >= 1.887 and x["一位の窓"] >= 2.88 and x["二〇一九年から"] >= 3.02, "・".join(r4(x[k]) for k in ("割り引き十二月", "一位の窓", "二〇一九年から"))),
         ("5. 第118部の候補に足して、2.32以上・窓3.38以上", z["割り引き十二月"] >= 2.32 and round(z["一位の窓"], 2) >= 3.38, "・".join(r4(z[k]) for k in ("割り引き十二月", "一位の窓"))),
         ("6. 費用が2倍でも、4の形が1.787以上", y["割り引き十二月"] >= 1.787, r4(y["割り引き十二月"]))]
    pd.DataFrame(G, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for g in G:
        print("○" if g[1] else "×", g[0], "：", g[2])


if __name__ == "__main__":
    dict(find=find, run=run)[CMD]()
