#!/usr/bin/env python3
"""荒れた時の逆張り（REB）を、BTC・ETH・金の3つで一緒に回す（2026-12-23、計画書 research/reb_three.md）。

使い方（<暗号>・<金>・<時間足>・<1分足> は sc6_lab.py と同じ場所。<暗号> には rc_lab.py の prep が作った rc_*.npz が要る）
  python3 -I -W ignore project/tools/sc7_lab.py <暗号> <金> <時間足> <1分足> check   道具の確かめ（金は見終わっている2025〜26年だけを読む）
  python3 -I -W ignore project/tools/sc7_lab.py <暗号> <金> <時間足> <1分足> run     本番と参考の表（research/reb_three/*.csv）

BTC・ETH は第4部（rc_lab）の REB-BE-1、金は第6部（sc6_lab）の決まり。月の損益は、1回の取引を1R とした時の R。
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sc6_lab as G  # noqa: E402
import rc_lab as R  # noqa: E402

S, L, DAY = R.S, G.L, G.DAY
OUT = os.path.join(HERE, "..", "research", "reb_three")
CAP, FX = 975_000, 161.53                          # 資金と1ドルの円（第2部と同じ）
LOT = dict(BTC=(0.01, 46_963.0), ETH=(0.01, 1_450.0))      # 最小の量（枚・オンス）と今の値段。金は XAUUSDT の最後の値段を使う
r4 = S.r4


def hand(t):
    """日本時間0〜7時の合図は見送る"""
    return ((t % DAY) // 60 + 9) % 24 >= 7


def seen(delay=0, awake=False):
    """見終わっている2025〜26年の金の取引（sc6_lab.seen に、遅れと夜の見送りを足したもの）"""
    rows = []
    for a in L.SEGS:
        x = L.gbase(L.axis(a))
        k, d = next((k, q) for n, k, q, _ in L.gsignals("RSI", 5, x) if n == "14本20/80")
        free = 0
        for q, s in zip(k.tolist(), (-d).tolist()):
            i = q + 1 + delay
            if awake and not hand(int(x["real"][q])):
                continue
            if i < free or i + 61 >= len(x["can"]) or not x["can"][q + 1] or x["u"][q] < G.U0 or x["mon"][q] not in L.TM or x["real"][i + G.HOLD] - x["real"][q] != 1 + delay + G.HOLD:
                continue
            free = i + G.HOLD
            rows.append((x["real"][i], int(s), s * (x["o"][i + G.HOLD] / x["o"][i] - 1), x["w"][i], x["u"][q]))
    return pd.DataFrame(rows, columns=["t", "side", "g", "w", "u"])


def past(X, delay=0, awake=False):
    """2019〜2024年の金の取引"""
    if awake:
        X = [dict(x, k=x["k"][hand(x["t"][x["k"]])], d=x["d"][hand(x["t"][x["k"]])]) for x in X]
    T = G.trades(X, delay=delay)
    return T[T.t >= int(np.datetime64("2019-01-01", "m").astype(np.int64))][["t", "side", "g", "w", "u"]]


def pools(X):
    """荒れた時に入れる分の [月, 60分の値動き, 量]。2019〜2024年と、見終わった2つの年に分けて"""
    out = []
    if X is not None:
        P = [np.c_[x["t"][i], x["o"][i + G.HOLD] / x["o"][i] - 1, x["w"][i]] for x in X for i in (np.flatnonzero(x["can"] & (np.r_[0, x["u"][:-1]] >= G.U0)),) if len(i)]
        P = np.concatenate(P)
        out.append(P[P[:, 0] >= int(np.datetime64("2019-01-01", "m").astype(np.int64))])
    for a in L.SEGS:
        x = L.gbase(L.axis(a))
        i = np.flatnonzero(x["can"] & (np.r_[0, x["u"][:-1]] >= G.U0) & np.isin(x["mon"], L.TM))
        i = i[i + 61 < len(x["can"])]
        out.append(np.c_[x["real"][i], x["o"][i + G.HOLD] / x["o"][i] - 1, x["w"][i]])
    return out


def mon(t):
    return np.asarray(t).astype(np.int64).astype("datetime64[m]").astype("datetime64[M]").astype(int) - (2019 - 1970) * 12


def gfakes(P, parts, n=200, seed=20261224):
    """荒れた時のでたらめな分に、本物と同じ回数・同じ向きの数だけ入った月の損益（n 組）"""
    rng, F = np.random.default_rng(seed), np.zeros((n, 95))
    for p, T in zip(P, parts):
        m = mon(p[:, 0])
        for j in range(n):
            i = rng.integers(0, len(p), len(T))
            F[j] += np.bincount(m[i], (T.side.to_numpy() * p[i, 1] - G.COST) * p[i, 2], 95)[:95]
    return F


def line(x):
    a = R.three(x)
    return [r4(v, 2) for v in a]


def row(name, x, **k):
    a = line(x)
    return dict(名前=name, 安定度_2019年から=a[0], 二〇二一から二三年=a[1], 二〇二四から二六年=a[2], 一年パーセント=r4(12 * 0.5 * x.mean(), 2), 二〇二三から二六年の一年=r4(12 * 0.5 * x[48:].mean(), 2),
                落ち込みパーセント=r4(0.5 * R.maxdd(x), 2), プラスの年=int(sum(x[i:i + 12].sum() > 0 for i in range(0, 95, 12))), **k)


def coin_trades(D):
    """REB-BE-1 の取引を1回ずつ：銘柄・時刻（1970年からの分）・向き・スワップを引いた値動き・量"""
    b = D.btr[1]
    t0 = int(S.START.astype("datetime64[m]").astype(np.int64))
    a = np.array(R.COINS)[b[:, 0].astype(int)]
    return pd.DataFrame(dict(a=a, t=t0 + b[:, 1].astype(np.int64), H=b[:, 2].astype(int), side=b[:, 3], g=b[:, 4], w=b[:, 5], c=np.array([S.COST[q] for q in a])))


def gold_price():
    X, ok, _ = L.source("XAU26")
    return float(np.asarray(X)[np.asarray(ok), 3][-1])


def yen(E, lots):
    """1回ずつの円（今の値段で数える）。lots：銘柄→1回の量を決める関数（量 w から枚数）"""
    px = dict(BTC=LOT["BTC"][1], ETH=LOT["ETH"][1], 金=gold_price())
    q = np.array([lots(a, w, px[a]) for a, w in zip(E.a, E.w)])
    return q * np.array([px[a] for a in E.a]) * FX * (E.g - E.c).to_numpy(), q


def fit_lots(a, w, p):
    """1R＝資金の0.5%に合わせた量。0.01きざみで切り捨て、0.01に届かない時は0.01（金は1オンス＝0.01ロット）"""
    unit = 1.0 if a == "金" else 0.01
    return max(np.floor(CAP * 0.005 * w / (p * FX) / unit), 1) * unit


def money(E, v, i0=0):
    """月 i0 からの、1年の円・いちばん大きい落ち込み・いちばん悪い1回と1日"""
    m = mon(E.t)
    g = m >= i0
    o = np.argsort((E.t + E.H).to_numpy()[g], kind="stable")
    u, d = v[g][o], (E.t.to_numpy()[g][o] + 540) // DAY
    c = np.cumsum(u)
    day = np.bincount(np.unique(d, return_inverse=True)[1], u)
    return dict(年の回数=r4(g.sum() / ((95 - i0) / 12), 1), 一年の円=int(round(12 * u.sum() / (95 - i0), -2)), いちばん大きい落ち込みの円=int(round((np.maximum.accumulate(np.r_[0.0, c])[1:] - c).max(), -2)),
                いちばん悪い一回の円=int(round(u.min(), -2)), いちばん悪い一日の円=int(round(day.min(), -2)), 勝率=r4(100 * (u > 0).mean(), 1))


def check():
    bad = lambda q: "OK" if q else "★合わない"          # noqa: E731
    D = R.Data()
    w = pd.read_csv(os.path.join(HERE, "..", "research", "scalping2", "wf.csv")).set_index("形").loc["REB-BE-1"]
    j = R.FORMS.index(R.MAIN)
    c = D.b()
    v = [R.stab(c), R.stab(c[24:60]), R.stab(c[60:]), R.stab(D.b(mult=2.0)), R.stab(D.b(mult=3.0)), R.stab(D.b(nm="d5")), float(np.quantile([R.stab(q) for q in D.BF[:, j]], 0.95))]
    o = [w[k] for k in ("安定度_2019年から", "前半_2021から23", "後半_2024から26", "費用2倍", "費用3倍", "五分遅れ", "ニセの95点")]
    print(bad(np.abs(np.array(v) - o).max() < 6e-5), "REB-BE-1 の数字が第3部と同じ", [round(q, 4) for q in v])
    E = coin_trades(D)
    e = np.bincount(mon(E.t), (E.g - E.c) * E.w, 95)
    print(bad(np.abs(e - c).max() < 1e-9), "1回ずつの取引を月にまとめると、月の損益と同じ", f"{np.abs(e - c).max():.0e}", len(E), "回")
    A, B = G.seen(), seen()
    print(bad(len(A) == len(B) and (A.t.to_numpy() == B.t.to_numpy()).all() and np.abs(A.g - B.g).max() < 1e-15 and np.abs(A.w - B.w).max() < 1e-12), "金の取引が第6部の道具と同じ", len(B), "回")
    m = G.monthly(B)
    k = np.setdiff1d(np.arange(72, 95), (72, 84))
    q = pd.read_csv(os.path.join(HERE, "..", "research", "scalping3", "reb_gold.csv"))
    q = q[(q["足"] == "5分") & (q["値幅の下限パーセント"] == 0.12) & (q["期間"] == "2年まとめて")].iloc[0]
    print(bad(abs(R.stab(m[k]) - q["安定度"]) < 0.006 and len(B) == q["回数"]), "金の21か月の安定度が第5部の表と同じ", round(R.stab(m[k]), 3), q["安定度"])
    for dl in (1, 5, 15):
        n = pd.read_csv(os.path.join(HERE, "..", "research", "scalping3", "reb_near.csv"))
        n = n[(n["変えた所"] == "入る遅れ") & (n["中身"] == f"{dl}分")].iloc[0]
        b = seen(dl)
        print(bad(len(b) == n["回数"] and abs(100 * b.g.mean() - n["一回の動き_費用の前パーセント"]) < 6e-5), f"{dl}分遅れの1回の動きが第5部の表と同じ", round(100 * b.g.mean(), 4))
    H = seen(5, True)
    h = ((H.t - 6) % DAY // 60 + 9) % 24
    print(bad(h.min() >= 7 and len(H) < len(B)), "夜の見送り：合図の時刻は7〜23時だけ", int(h.min()), int(h.max()), len(H), "回")
    P = pools(None)
    parts = [B[B.t < int(np.datetime64("2026-01-01", "m").astype(np.int64))], B[B.t >= int(np.datetime64("2026-01-01", "m").astype(np.int64))]]
    F = gfakes(P, parts)
    f = np.array([R.stab(q[k]) for q in F])
    print(bad(np.isfinite(F).all() and np.abs(F[:, [72, 84]]).max() == 0 and (F[:, :72] == 0).all()), "金のでたらめ：数えない月は0。21か月の安定度の真ん中と95%点", round(float(np.median(f)), 2), round(float(np.quantile(f, 0.95)), 2), "荒れた分", [len(p) for p in P])
    # 円の計算を、1回ずつの素朴な書き方で
    E = pd.concat([E, B.assign(a="金", H=60, c=G.COST)], ignore_index=True)
    v, lot = yen(E, fit_lots)
    s, worst, cum, top = 0.0, 0.0, 0.0, 0.0
    for r, x in sorted(zip(E.itertuples(), v), key=lambda z: (z[0].t + z[0].H, z[0].Index)):
        p = {"BTC": 46_963.0, "ETH": 1_450.0, "金": gold_price()}[r.a]
        n = int(CAP * 0.005 * r.w / (p * FX) / (1.0 if r.a == "金" else 0.01) + 1e-12)
        y = max(n, 1) * (1.0 if r.a == "金" else 0.01) * p * FX * (r.g - r.c)
        assert abs(y - x) < 1e-6, (r, x, y)
        cum += y
        top = max(top, cum)
        worst = max(worst, top - cum)
    M = money(E, v)
    print(bad(abs(M["いちばん大きい落ち込みの円"] - worst) <= 50 and abs(M["一年の円"] - 12 * cum / 95) <= 50), "円の計算が素朴な計算と同じ", M, "金の今の値段", gold_price())
    print("   0.01に届かず最小で入る割合", {a: r4(100 * float(np.mean([CAP * 0.005 * w / (px * FX) < (1.0 if a == "金" else 0.01) for w in E.w[E.a == a]])), 0) for a, px in (("BTC", 46_963.0), ("ETH", 1_450.0), ("金", gold_price()))})


def run():
    S.OUT = OUT
    D = R.Data()
    _, _, X = G.load()
    j = R.FORMS.index(R.MAIN)
    P25 = int(np.datetime64("2025-01-01", "m").astype(np.int64))
    P26 = int(np.datetime64("2026-01-01", "m").astype(np.int64))
    T, B = past(X), seen()
    AU = pd.concat([T, B], ignore_index=True)
    assert T.t.max() < P25 <= B.t.min()
    c, g = D.b(), G.monthly(AU)
    y = c + g
    y2 = D.b(mult=2.0) + G.monthly(AU, 2 * G.COST)
    F = gfakes(pools(X), [T, B[B.t < P26], B[B.t >= P26]])
    f = np.array([R.stab(D.BF[i, j] + F[i]) for i in range(200)])
    q95 = float(np.quantile(f, 0.95))
    s, s0 = R.three(y), R.stab(c)
    ln = [("1. 2019年からの安定度1.0以上", f"{s[0]:.3f}", s[0] >= 1), ("2. 2021〜23年と2024〜26年がどちらも0.5以上", f"{s[1]:.2f}・{s[2]:.2f}", s[1] >= 0.5 and s[2] >= 0.5), ("3. 費用2倍で0.5以上", f"{R.stab(y2):.2f}", R.stab(y2) >= 0.5),
          ("4. でたらめな入り200組の95%点より上", f"95%点 {q95:.2f}、本物以上は{int((f >= s[0]).sum())}組", s[0] > q95), ("5. BTC・ETH だけより0.10以上高い", f"{s0:.3f} → {s[0]:.3f}（{s[0] - s0:+.3f}）", s[0] - s0 >= 0.10)]
    S.writer("lines.csv", [dict(合格の線=a, 結果=b, 判定="○" if q else "×") for a, b, q in ln])
    for q in ln:
        print(q)
    print("全部で", "★（仮）" if all(q[2] for q in ln) else "不合格")
    T5, B5, TH, BH = past(X, 5), seen(5), past(X, 5, True), seen(5, True)
    A5, AH = pd.concat([T5, B5]), pd.concat([TH, BH])
    rows = [row("BTC・ETH だけ", c, 年の回数=r4(len(D.btr[1]) / (95 / 12), 1)), row("金だけ", g, 年の回数=r4(len(AU) / (93 / 12), 1)), row("3つ一緒（本番）", y, 年の回数=r4(len(D.btr[1]) / (95 / 12) + len(AU) / (93 / 12), 1))]
    for k in (2, 3, 5):
        rows.append(row(f"3つ一緒・費用{k}倍", D.b(mult=float(k)) + G.monthly(AU, k * G.COST)))
    rows += [row("3つ一緒・5分遅れ", D.b(nm="d5") + G.monthly(A5)), row("3つ一緒・手で回す（0〜7時は見送り、5分遅れ）", D.b(nm="hand") + G.monthly(AH)), row("金だけ・費用2倍", G.monthly(AU, 2 * G.COST)), row("金だけ・5分遅れ", G.monthly(A5)), row("金だけ・手で回す", G.monthly(AH))]
    for n, z in (("BTC・ETH が上位3個", D.b(("BTC・ETH", 3))), ("BTC・ETH が上位10個", D.b(("BTC・ETH", 10))), ("BTC・ETH が固定した決まり", D.bfix())):
        rows.append(row(f"3つ一緒・{n}", z + g))
    S.writer("table.csv", rows)
    print(pd.DataFrame(rows).to_string())
    E = pd.concat([coin_trades(D), AU.assign(a="金", H=60, c=G.COST)], ignore_index=True)
    ye = mon(E.t) // 12 + 2019
    rr = ((E.g - E.c) * E.w).to_numpy()
    rows = []
    for q in range(2019, 2027):
        z = dict(年=q)
        for n, h in (("BTC・ETH", (E.a != "金").to_numpy()), ("金", (E.a == "金").to_numpy()), ("3つ", np.ones(len(E), bool))):
            k = h & (ye == q)
            z[n + "の回数"], z[n + "の損益パーセント"] = int(k.sum()), r4(0.5 * rr[k].sum(), 2)
        rows.append(z)
    S.writer("years.csv", rows)
    print(pd.DataFrame(rows).to_string())
    print("月ごとの相関（BTC・ETH と金）", round(float(np.corrcoef(c, g)[0, 1]), 3), "2025年から", round(float(np.corrcoef(c[72:], g[72:])[0, 1]), 3))
    # 97.5万円の円
    v, lot = yen(E, fit_lots)
    rows = []
    for n, h in (("BTC", E.a == "BTC"), ("ETH", E.a == "ETH"), ("金", E.a == "金"), ("3つ", E.a != "")):
        k = h.to_numpy()
        for t, i0 in (("2019年から", 0), ("2023年から", 48)):
            rows.append(dict(銘柄=n, 期間=t, 量の真ん中=r4(float(np.median(lot[k])), 2) if n != "3つ" else "", **money(E[k], v[k], i0)))
    S.writer("yen.csv", rows)
    print("金の今の値段", gold_price())
    print(pd.DataFrame(rows).to_string())
    # オススメの形と一緒に（第4部と同じ144通り。1R＝1%、1回は0.5R）
    z0 = {m: np.zeros(95) for m in range(1, 13)}
    fb = {m: R.LAM * D.b(R.MAIN, m) for m in range(1, 13)}
    fg = {m: R.LAM * g for m in range(1, 13)}
    f3 = {m: fb[m] + fg[m] for m in range(1, 13)}
    rows = []
    for n, z in (("オススメの形だけ", z0), ("＋BTC・ETH の逆張り", fb), ("＋金の逆張り", fg), ("＋3つの逆張り", f3)):
        o = R.outlook(D, z)
        a = R.three(D.A[0, 1] + z[1])
        rows.append(dict(回し方=n, 見込みの安定度=r4(o[0], 3), 二〇二一から二三年=r4(o[1], 2), 二〇二四から二六年=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 落ち込みパーセント=r4(o[4], 1), 二〇二三から二六年の一年=r4(o[5], 1), 九時と21時の安定度=r4(a[0], 2)))
    S.writer("with_rb2.csv", rows)
    print(pd.DataFrame(rows).to_string())
    # 重なり
    o = E.sort_values("t").reset_index(drop=True)
    st, en = o.t.to_numpy(), (o.t + o.H).to_numpy()
    n = np.array([((st < en[i]) & (en > st[i])).sum() - 1 for i in range(len(o))])
    d = (o.t.to_numpy() + 540) // DAY
    rv = ((o.g - o.c) * o.w).to_numpy() * 0.5
    u, k = np.unique(d, return_inverse=True)
    day = np.bincount(k, rv)
    w = np.argsort(day)[:3]
    print("ほかと重なっていた取引", int((n > 0).sum()), "/", len(o), "　金と BTC・ETH が重なった回", int(sum(((st < en[i]) & (en > st[i]) & (o.a.to_numpy() != "金")).any() for i in np.flatnonzero(o.a == "金"))),
          "　いちばん悪かった日", [(str(np.datetime64(int(u[i]), "D")), round(day[i], 2)) for i in w])
    np.savetxt(os.path.join(OUT, "months.csv"), np.c_[np.arange(95), c, g, y], fmt=("%d", "%.5f", "%.5f", "%.5f"), delimiter=",", header="2019年1月からの月,BTC・ETH,金,3つ", comments="", encoding="utf-8")


if __name__ == "__main__":
    {"check": check, "run": run}[sys.argv[5]]()
