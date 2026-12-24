#!/usr/bin/env python3
"""オススメの形（RB2-BE-1）に S&P500 の押し目買いを足す値打ちがあるか（第14部、2026-12-24。計画書 research/dip_combo.md）。

使い方（<日足>・<指数> は ix_lab.py、<暗号>・<金>・<時間足>・<1分足> は rc_lab.py と同じ場所）
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> check <暗号> <金> <時間足> <1分足>   道具の確かめ（新しい線の数字は出さない）
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> run   <暗号> <金> <時間足> <1分足>   合格の線と、参考の表
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> old   <暗号> <金> <時間足> <1分足>   後から足した確かめ：1990年からの下げ相場（引けで売買）、1日で20%落ちた時
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> fake  <暗号> <金> <時間足> <1分足>   後から足した確かめ：でたらめを144通りの真ん中で比べる、落ち込みをそろえた時の利益
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> ten   <暗号> <金> <時間足> <1分足> <a144.npy>   後から足した確かめ：2017年からの119か月で一緒に回した時（a144.npy は ob_lab.py run が作る）
  python3 -I -W ignore project/tools/dc_lab.py <日足> <指数> swap  <暗号> <金> <時間足> <1分足> <a144.npy>   後から足した確かめ：スワップの安い商品（先物の CFD）を使えた時
"""
import os
import sys
from multiprocessing import get_context

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, REST, A144 = sys.argv[3], sys.argv[4:8], sys.argv[8] if len(sys.argv) > 8 else None
sys.argv[3] = "x+v"                                   # スワップは Vantage の年7.9%
import ix_lab as I  # noqa: E402
sys.argv = [sys.argv[0]] + REST
import rc_lab as R  # noqa: E402

S, C, L = R.S, R.C, R.LAM
OUT = os.path.join(HERE, "..", "research", "dip_combo")
SP = ("GSPC",)
r4 = R.r4
assert I.SWAP == 0.079 and L == 0.5


def writer(name, rows):
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, name), index=False)
    print("書いた", name, len(rows), "行", flush=True)


def dip(k="B", **kw):
    """S&P500 だけの押し目買い：2019年からの月ごとの R と、取引の表（2019年からに入ったもの）"""
    v, q = I.practical(k, coins=SP, **kw)
    return v[120:], q[q.t0 >= "2019-01-01"].reset_index(drop=True)


def same(x):
    return {m: x for m in range(1, 13)}               # 選び直しがないので、どの月でも同じ


class Fake:
    """同じ回数・同じ長さで、日だけでたらめに買う（重なってもよい）"""
    def __init__(self, q, a="2019-01-01", b="2026-12-01"):
        self.t, self.px = I.morning("GSPC")
        d = I.load("GSPC")
        self.w = (d.close / I.atr(d)).reindex(self.t.normalize() - pd.Timedelta(days=1), method="ffill").to_numpy()
        self.h = (q.b - q.a).to_numpy()
        self.i0 = int(np.searchsorted(self.t.to_numpy(), np.datetime64(a)))
        self.i1 = min(int(np.searchsorted(self.t.to_numpy(), np.datetime64(b))), len(self.t) - self.h.max() - 1)
        self.dt = self.t.to_numpy().astype("datetime64[h]").astype(np.int64)
        self.m = (self.t.year.to_numpy() - 2019) * 12 + self.t.month.to_numpy() - 1
        g = np.diff(self.px)                           # 毎日の値動きを月に足すための、日ごとの表
        self.g = g

    def draw(self, rng):
        return rng.integers(self.i0, self.i1, len(self.h))

    def months(self, i):
        """月ごとの R（ix_lab.monthly と同じ数え方）"""
        v = np.zeros(95)
        for a, h in zip(i, self.h):
            j = np.arange(a, a + h)
            x = self.g[j] / self.px[a] - I.SWAP * (self.dt[j + 1] - self.dt[j]) / 24 / 365
            x[0] -= I.COST
            m = self.m[j + 1]
            z = (m >= 0) & (m < 95)
            np.add.at(v, m[z], self.w[a] * x[z])
        return v

    def one(self, i):
        """1回ずつの R"""
        e = i + self.h
        return self.w[i] * (self.px[e] / self.px[i] - 1 - I.COST - I.SWAP * (self.dt[e] - self.dt[i]) / 24 / 365)


def index_path(q, n):
    """S&P500 の押し目買いの、1分ごとの資金（1R＝1%、1回0.5%の時の%）。指数は1時間ごとの終値"""
    full = I.practical("B")[1]
    Z = pd.concat(I.paths(full)[0], axis=1).sort_index().ffill().fillna(0)["GSPC"]
    h0 = np.datetime64(C.T0, "m").astype("datetime64[h]")
    return np.repeat(Z.reindex(pd.DatetimeIndex(h0 + np.arange(n // 60 + 1))).ffill().fillna(0).to_numpy(), 60)[:n]


def fake_task(job):
    kind, seed, n = job
    rng, D, out = np.random.default_rng(seed), G["D"], []
    F, x = G["F"], D.A[0, 1]
    for _ in range(n):
        v = L * F.months(F.draw(rng))
        out.append(S.stab(x + v) if kind == "B" else S.stab(D.AF[rng.integers(0, len(D.AF))] + v))
    return kind, out


G = {}


def check():
    D = R.Data()
    A = R.outlook(D, same(np.zeros(95)))
    v, q = dip()
    B = R.outlook(D, same(L * v))
    old = pd.read_csv(os.path.join(HERE, "..", "research", "index_dip", "vantage", "mix.csv")).set_index(["足すもの", "量"])
    ok = lambda b: "OK" if b else "★合わない"         # noqa: E731
    print("1. もとの形だけ：9時と21時", round(S.stab(D.A[0, 1]), 4), "見込み", round(A[0], 3), ok(abs(S.stab(D.A[0, 1]) - 1.4747) < 5e-4 and round(A[0], 2) == old.loc[("なし", 0), "見込みの安定度"]))
    z = old.loc[("B：S&P500だけ", 1)]
    print("2. S&P500 を足した見込み", [round(k, 3) for k in B[:3]], ok(all(round(a, 2) == b for a, b in zip(B[:3], z[["見込みの安定度", "二〇二一から二三年", "二〇二四から二六年"]]))))
    m = pd.read_csv(os.path.join(HERE, "..", "research", "index_dip", "vantage", "monthly.csv"))["B：S&P500だけ"].to_numpy()
    print("3. S&P500 の月ごとの R が前の表と同じ", ok(np.abs(v - m).max() < 1e-6), " 取引", len(q))
    F = Fake(q)
    i = q.a.to_numpy()
    print("4. でたらめの部品に本物の日を入れると、月ごとの R が本物と同じ", ok(np.abs(F.months(i) - v).max() < 1e-9), " 1回ずつの R も同じ", ok(np.abs(F.one(i) - (q.g * q.w).to_numpy()).max() < 1e-9), " 1日ずらすと違う", ok(np.abs(F.months(i + 1) - v).max() > 0.1))
    X = {a: C.load(a) for a in R.COINS}
    op, re, _ = R.a_path(D, X, 0)
    E = R.curve(op, re)
    P = index_path(q, len(E))
    last = np.cumsum(v)[-1] * L
    print("5. 9時と21時の落ち込み", [round(k, 2) for k in R.dd24(E)[:2]], ok(abs(R.dd24(E)[0] - 8.8) < 0.06), " S&P500 の資金の終わりが月ごとの合計と同じ", round(P[-1], 2), round(last, 2), ok(abs(P[-1] - last) < 0.02))


def risk_task(h):
    """1R の目安（risk_size.md と同じ決まり。3年の道10,000本）"""
    import rs_lab as RS
    D, q, n, d0, K = G["D"], G["q"], 3392, C.I19 // S.DAY, []
    ua = sum(np.bincount(((D.atr[g][:, 1] - 60 * g - C.T0) // S.DAY).astype(int), weights=0.5 * D.atr[g][:, 5], minlength=n)[:n] for g in (h, h + 12))
    t0, t1 = (q[c].to_numpy().astype("datetime64[m]").astype(np.int64) - C.T0 for c in ("t0", "t1"))
    w = L * (q.g * q.w).to_numpy()
    ub = np.bincount((t0 // S.DAY).astype(int), weights=w, minlength=n)[:n]
    idx = RS.boot_index(n - d0)
    for lam in (0, 1, 2):
        ev = R.events(D, h, 0)
        ev = np.concatenate([ev, np.c_[t0, t1, lam * w]]) if lam else ev
        ev = ev[np.lexsort((ev[:, 0], ev[:, 1]))]
        for u in (0.005, 0.01, 0.02):
            g, d = R.compound(ev, u)
            z = RS.boot((ua + lam * ub)[d0:], idx, u)["3年で落ち込み30%超の割合"]
            K.append({"時刻": f"{R.T1.jst(h)}時と{R.T1.jst(h + 12)}時", "足す量": f"1回{50 * u * lam:g}%" if lam else "なし", "量": lam, "一R": f"{100 * u:g}%", "一年の増え方_複利": r4(g, 2), "いちばん大きい落ち込み": r4(d, 2), "三年で30パーセント超": r4(z, 2),
                      "目安": "○" if d <= 15 and z < 1 else ("△" if d <= 25 and z < 5 else "×")})
    return K


def run():
    pd.set_option("display.width", 330, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    D = R.Data()
    v, q = dip()
    x, zero = D.A[0, 1], np.zeros(95)
    OA, OB = R.outlook(D, same(zero)), R.outlook(D, same(L * v))
    y = x + L * v
    now = R.three(y)
    c2 = S.stab(D.A2[0, 1] + L * dip(cost=2 * I.COST)[0])
    G.update(D=D, F=Fake(q), q=q)
    with get_context("fork").Pool(4) as p:
        T = p.map(fake_task, [(k, 20261224 + 10 * i + (k == "B"), 250) for i in range(8) for k in ("B", "AB")], chunksize=1)
    fb, fab = (np.array([z for k, o in T if k == n for z in o]) for n in ("B", "AB"))
    q95 = lambda z: float(np.quantile(z, 0.95))       # noqa: E731
    O5 = R.outlook(D, same(L * dip(cost=3 * I.COST, swap=0.09)[0]))
    O6 = R.outlook(D, same(L * dip(late=1)[0]))
    va, qa = dip("A")
    O8 = R.outlook(D, same(L * va))
    # 2023年からの取引だけを、同じ期間のでたらめと比べる
    z = q[q.t0 >= "2023-01-01"]
    F9, rng = Fake(z, "2023-01-01"), np.random.default_rng(20261225)
    r9, f9 = float((z.g * z.w).mean()), np.array([F9.one(F9.draw(rng)).mean() for _ in range(4000)])
    X = {a: C.load(a) for a in R.COINS}
    W, P = [], None
    for h in range(12):
        E = R.curve(*R.a_path(D, X, h)[:2])
        P = index_path(q, len(E)) if P is None else P
        W.append((*R.dd24(E)[:2], *R.dd24(E + P)[:2]))
        if h == 0:
            EA, EC = E, E + P
    W = np.array(W)
    w = np.median(W, axis=0)
    Q = []
    add = lambda n, t, s, line, good, seen="": Q.append(dict(番号=n, 線=t, 数字=s, 合格の線=line, 判定="○" if good else "×", 計画の時に見ていたか=seen))      # noqa: E731
    add(1, "★の線（9時と21時）", f"2019年から{now[0]:.3f}・2021〜23年{now[1]:.3f}・2024〜26年{now[2]:.3f}・費用2倍{c2:.3f}・でたらめの95%点{q95(fab):.3f}", "1.0・0.5・0.5・0.5・95%点より上", now[0] >= 1 and min(now[1], now[2], c2) >= 0.5 and now[0] > q95(fab))
    add(2, "見込みの上乗せ", f"{OA[0]:.3f} → {OB[0]:.3f}（{OB[0] - OA[0]:+.3f}）", "+0.10以上", OB[0] - OA[0] >= 0.10, "見ていた")
    add(3, "買う日が本物か", f"{now[0]:.3f}、でたらめの真ん中{np.median(fb):.3f}・95%点{q95(fb):.3f}、本物以上は2,000組のうち{int((fb >= now[0]).sum())}組", "95%点より上", now[0] > q95(fb))
    add(4, "どちらの期間でも（見込み）", f"2021〜23年 {OA[1]:.3f} → {OB[1]:.3f}、2024〜26年 {OA[2]:.3f} → {OB[2]:.3f}", "どちらももとの形だけ以上", OB[1] >= OA[1] and OB[2] >= OA[2], "見ていた")
    add(5, "費用3倍とスワップ年9%（見込み）", f"{OA[0]:.3f} → {O5[0]:.3f}", "もとの形だけ以上", O5[0] >= OA[0])
    add(6, "1日ずつ遅れる（見込み）", f"{OA[0]:.3f} → {O6[0]:.3f}", "もとの形だけ以上", O6[0] >= OA[0])
    add(7, "落ち込み（含み損も入れる、時刻12組の真ん中）", f"いちばん大きい落ち込み {w[0]:.2f}% → {w[2]:.2f}%（{w[2] / w[0]:.2f}倍）、いちばん悪い24時間 {w[1]:.2f}% → {w[3]:.2f}%（{w[3] / w[1]:.2f}倍）", "どちらも1.25倍以内", w[2] <= 1.25 * w[0] and w[3] >= 1.25 * w[1], "見ていた")
    add(8, "先に決めた本筋（200日平均の上だけ）に替えた時の上乗せ", f"{OA[0]:.3f} → {O8[0]:.3f}（{O8[0] - OA[0]:+.3f}）、{len(qa)}回", "+0.10以上", O8[0] - OA[0] >= 0.10)
    add(9, "2023年からの取引だけ、同じ期間のでたらめと比べる", f"{len(z)}回・1回{r9:+.4f}R、でたらめの平均{f9.mean():+.4f}R・95%点{q95(f9):+.4f}R、本物以上は4,000組のうち{int((f9 >= r9).sum())}組", "95%点より上", r9 > q95(f9))
    writer("lines.csv", Q)
    for k in Q:
        print(k["番号"], k["判定"], k["線"], "｜", k["数字"], "｜線：", k["合格の線"], k["計画の時に見ていたか"])
    print("全部で", "合格（仮）" if all(k["判定"] == "○" for k in Q) else "不合格", flush=True)

    # 参考：量・時刻・費用・丸め
    base = np.array([S.stab(a) for a in D.A.values()])
    rows = []

    def row(nm, b, n=None):
        o = R.outlook(D, same(b))
        rows.append(dict(足すもの=nm, 回数=n, 見込み=r4(o[0], 2), 見込み_2021から23=r4(o[1], 2), 見込み_2024から26=r4(o[2], 2), 一年パーセント=r4(o[3], 1), 月ごとの落ち込みパーセント=r4(o[4], 1), 一年_2023から26=r4(o[5], 1), 上がった通り=int((np.array([S.stab(a + b) for a in D.A.values()]) > base).sum())))
    row("なし", zero)
    for u in (0.25, 0.5, 1.0):
        row(f"S&P500（1回{u:g}%）", u * v, len(q))
    for h in (1, 2, 3, 6, 9, 12):
        a, b = dip(hr=h)
        row(f"売買が{h + 9}時", L * a, len(b))
    a, b = dip(chart=True)
    row("合図をチャートの日足で見る", L * a, len(b))
    for nm, kw in (("費用3倍", dict(cost=3 * I.COST)), ("費用5倍（往復0.1%）", dict(cost=5 * I.COST)), ("費用10倍（往復0.2%）", dict(cost=10 * I.COST)), ("スワップなし", dict(swap=0.0)), ("1日おくれ", dict(late=1)), ("2日おくれ", dict(late=2))):
        a, b = dip(**kw)
        row(nm, L * a, len(b))
    row("本筋（200日平均の上だけ）", L * va, len(qa))
    # 97.5万円、0.1ロットきざみ（今の値段に直して、その時の荒れ具合で量を決める）
    px = float(I.full_hourly("GSPC").c.iloc[-1])
    lot = 975_000 * 0.005 * q.w.to_numpy() / (px * I.YEN)
    F, i = G["F"], q.a.to_numpy()

    def sized(k):
        keep, h = k > 0, F.h
        out = np.zeros(95)
        for a, hh, c in zip(i[keep], h[keep], k[keep]):
            F.h = np.array([hh])
            out += c * F.months(np.array([a]))
        F.h = h
        return out
    down = np.floor(lot * 10 + 1e-9) / 10
    row("97.5万円：0.1ロットきざみに切り捨て（届かない時は見送る）", L * sized(down / lot), int((down > 0).sum()))
    row("97.5万円：切り捨て（届かない時は0.1ロットで買う）", L * sized(np.maximum(down, 0.1) / lot), len(q))
    row("97.5万円：いつも0.2ロット", L * sized(0.2 / lot), len(q))
    row("97.5万円：いつも0.1ロット", L * sized(0.1 / lot), len(q))
    writer("more.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    print("ロット（97.5万円・1回0.5%・今の値段）：真ん中", round(float(np.median(lot)), 2), "　0.1に届かない回", int((lot < 0.1).sum()), "　いちばん小さい", round(float(lot.min()), 3), "　2023年からの真ん中", round(float(np.median(lot[(q.t0 >= "2023-01-01").to_numpy()])), 2))
    f = OB[3] / OA[3]
    print(f"もとの形の量を{f:.3f}倍にすると1年の見込みは同じ{OB[3]:.2f}%。含み損も入れた落ち込みは、量を増やすと{w[0] * f:.1f}%（24時間{w[1] * f:.1f}%）、S&P500 を足すと{w[2]:.1f}%（24時間{w[3]:.1f}%）")

    # 参考：年ごと、1R の目安、悪い24時間
    yr = lambda z: [r4(z[12 * i:12 * i + 12].sum(), 2) for i in range(8)]      # noqa: E731
    med = [float(np.median([a[12 * i:12 * i + 12].sum() for a in D.A.values()])) for i in range(8)]
    Y = [{"年": 2019 + i, "もとの形_9時と21時": a, "もとの形_144通りの真ん中": r4(m, 2), "S&P500": b, "一緒_9時と21時": c} for i, (a, b, c, m) in enumerate(zip(yr(x), yr(L * v), yr(y), med))]
    writer("years.csv", Y)
    print(pd.DataFrame(Y).to_string(index=False))
    with get_context("fork").Pool(4) as p:
        K = [a for b in p.map(risk_task, range(12), chunksize=1) for a in b]
    writer("risk.csv", K)
    g = pd.DataFrame(K).groupby(["一R", "量"])
    print(g[["一年の増え方_複利", "いちばん大きい落ち込み", "三年で30パーセント超"]].median().round(2).join(g.目安.value_counts().unstack(fill_value=0)).to_string())
    d = (EC[S.DAY:] - EC[:-S.DAY])[C.I19:]
    U = []
    for _ in range(8):
        t = int(d.argmin())
        i0 = t + C.I19
        U.append(dict(始まり_日本時間=str((S.START + i0 + 540).astype("datetime64[h]")), 一緒に回した時=r4(d[t], 2), うちもとの形=r4(EA[i0 + S.DAY] - EA[i0], 2), うちSP500=r4(d[t] - (EA[i0 + S.DAY] - EA[i0]), 2)))
        d[max(0, t - 2 * S.DAY):t + 2 * S.DAY] = 0
    writer("worst.csv", U)
    print(pd.DataFrame(U).to_string(index=False))
    writer("months.csv", [{"月": f"{2019 + i // 12}-{i % 12 + 1:02d}", "もとの形": r4(x[i]), "S&P500": r4(L * v[i]), "一緒": r4(y[i])} for i in range(95)])
    writer("trades.csv", [{"買い": str(k.t0)[:10], "売り": str(k.t1)[:10], "値動きパーセント_費用とスワップの後": r4(100 * k.g, 3), "R": r4(k.g * k.w, 4), "日数": int(k.days)} for k in q.itertuples()])


# ---------------------------------------------------------------- 後から足した確かめ（判定は変えない）
def old():
    """S&P500 だけ、1990年から引けで売買（朝9時の値段は2017年からしかない）。費用0.02%。値は、97.5万円の資金に対する%
    量は3通り：荒れ具合で決める（1回0.5%）、いつも同じ（今の値段の0.25ロット＝資金の約3割）、荒れ具合で決めて上限0.3ロット"""
    d = I.load("GSPC")
    t, c = d.index, d.close.to_numpy()
    y0, n = 1990, (2026 - 1990) * 12 + 11
    one = float(I.full_hourly("GSPC").c.iloc[-1]) * I.YEN / 975_000              # 1ロットの大きさ（資金の何倍か、今の値段）
    a = (d.close / I.atr(d)).to_numpy()
    size = {"荒れ具合で決める（1回0.5%）": 0.005 * a, "いつも0.25ロット": np.where(np.isfinite(a), 0.25 * one, np.nan), "荒れ具合で決めて、上限0.3ロット": np.minimum(0.005 * a, 0.3 * one)}
    rows, V = [], {}
    for k in "BA":
        tr = I.trades(d, k)
        tr = tr[t[tr[:, 0]].year >= y0]
        g = c[tr[:, 1]] / c[tr[:, 0]] - 1
        for nm, w in size.items():
            if k == "A" and "0.5%" not in nm:
                continue
            for sw in (0.079, 0.032):
                v = V[k, nm, sw] = 100 * I.monthly(c, t.to_numpy(), tr, w[tr[:, 0]], swap=sw, y0=y0, nm=n)
                yr = np.array([v[12 * q:12 * q + 12].sum() for q in range(37)])
                for lb, y1, y2 in (("1990〜99年", 1990, 1999), ("2000〜08年", 2000, 2008), ("2009〜18年", 2009, 2018), ("2019〜26年", 2019, 2026), ("全部", 1990, 2026)):
                    z = (t[tr[:, 0]].year >= y1) & (t[tr[:, 0]].year <= y2)
                    x = v[12 * (y1 - y0):min(12 * (y2 + 1 - y0), n)]
                    b = yr[y1 - y0:y2 + 1 - y0]
                    rows.append(dict(決まり=k, 量=nm, スワップ=f"年{100 * sw:g}%", 期間=lb, 回数=int(z.sum()), 一回パーセント_費用の前=r4(100 * g[z].mean(), 3), 勝率=r4(100 * (g[z] > 0).mean(), 1), 安定度=r4(S.stab(x), 2), 一年パーセント=r4(12 * x.mean(), 2), 落ち込みパーセント=r4(I.maxdd(x), 2),
                                     いちばん悪い年=int(y1 + b.argmin()), その年のパーセント=r4(b.min(), 2), マイナスの年=int((b < 0).sum()), 一番の負けパーセント=r4(100 * g[z].min(), 1)))
    writer("old.csv", rows)
    T = pd.DataFrame(rows)
    print(T[(T.スワップ == "年7.9%") | (T.期間 == "2009〜18年")].drop(columns=["スワップ"]).assign(スワップ=T.スワップ).to_string(index=False))
    writer("old_years.csv", [{"年": y0 + i, **{f"{k}・{nm}": r4(v[12 * i:12 * i + 12].sum(), 2) for (k, nm, sw), v in V.items() if sw == 0.079}} for i in range(37)])
    # 2019年からの95か月を、過去の別の95か月に替えて、もとの形に足す（相関はほぼ0なので、月をそのまま並べる）
    G["A"] = list(R.Data().A.values())
    base, rows = med144(np.zeros(95)), []
    more = {("B", "いつも0.1ロット", 0.079): 0.4 * V["B", "いつも0.25ロット", 0.079], ("B", "いつも0.2ロット", 0.079): 0.8 * V["B", "いつも0.25ロット", 0.079]}
    for (k, nm, sw), v in {**V, **more}.items():
        if sw == 0.079 and k == "B":
            z = np.array([med144(v[q:q + 95]) for q in range(0, n - 95 + 1, 3)])
            y = np.array([v[q:q + 95].mean() * 12 for q in range(0, n - 95 + 1, 3)])
            rows.append(dict(量=nm, もとの形だけ=r4(base, 2), 二〇一九年からの95か月_引け=r4(z[-1], 2), 真ん中=r4(np.median(z), 2), 下から10パーセント=r4(np.quantile(z, 0.1), 2), いちばん低い=r4(z.min(), 2), いちばん低い始まり=f"{y0 + int(z.argmin()) * 3 // 12}年{int(z.argmin()) * 3 % 12 + 1}月", もとの形より上がった割合=r4(100 * (z > base).mean(), 0), 一年パーセントの真ん中=r4(np.median(y), 2), いちばん悪い年のパーセント=r4(min(v[12 * q:12 * q + 12].sum() for q in range(37)), 2)))
    writer("old_mix.csv", rows)
    print(pd.DataFrame(rows).to_string(index=False))
    h, px = I.morning("GSPC")                          # 朝9時の値段で数えた2018年（今までの表に入っていない年）
    tr = I.trades(d, "B")
    m = I.shift(d, tr, h)
    z = (m[:, 0] > 0) & (m[:, 1] < len(h)) & (d.index[tr[:, 0]] >= h[0])
    m, u = m[z], a[tr[z][:, 0]]
    g = px[m[:, 1]] / px[m[:, 0]] - 1 - I.COST - I.SWAP * (h[m[:, 1]] - h[m[:, 0]]).days.to_numpy() / 365
    e = h[m[:, 0]].year == 2018
    print(f"朝9時の値段で数えた2018年（値段がある{str(h[0])[:10]}から）：{int(e.sum())}回　{100 * 0.005 * (g * u)[e].sum():+.2f}%")
    lot = 975_000 * 0.005 / (float(I.atr(d).iloc[-1]) * I.YEN)
    print(f"1日で20%落ちた時：今の荒れ具合の{lot:.2f}ロットなら約{lot * one * 0.2 * 975_000:,.0f}円（97.5万円の{100 * lot * one * 0.2:.1f}%）。0.1ロットなら約{0.1 * one * 0.2 * 975_000:,.0f}円（{100 * 0.1 * one * 0.2:.1f}%）")


def ten():
    """2017年1月〜2026年11月（119か月）で、オススメの形の144通り（第15部の ob_lab.py run が作る a144.npy）に S&P500 を足す。S&P500 は引けで売買、スワップ年7.9%"""
    A = np.load(A144)
    assert A.shape == (144, 119)
    d = I.load("GSPC")
    one = float(I.full_hourly("GSPC").c.iloc[-1]) * I.YEN / 975_000
    a, tr = (d.close / I.atr(d)).to_numpy(), I.trades(d, "B")
    tr = tr[d.index[tr[:, 0]].year >= 2017]
    f = lambda w: 100 * I.monthly(d.close.to_numpy(), d.index.to_numpy(), tr, np.broadcast_to(w, a.shape)[tr[:, 0]], swap=0.079, y0=2017, nm=119)      # noqa: E731
    W = {"なし": np.zeros(119), "いつも0.1ロット": f(0.1 * one), "いつも0.2ロット": f(0.2 * one), "荒れ具合で決めて、上限0.3ロット": f(np.minimum(0.005 * a, 0.3 * one)), "荒れ具合で決める（1回0.5%）": f(0.005 * a)}
    o = pd.read_csv(os.path.join(OUT, "old_years.csv")).set_index("年")
    assert abs(W["荒れ具合で決める（1回0.5%）"][12:24].sum() - o.loc[2018, "B・荒れ具合で決める（1回0.5%）"]) < 0.01
    med, dd = (lambda v: float(np.median(v))), (lambda x: float((np.maximum.accumulate(np.r_[0, np.cumsum(x)]) - np.r_[0, np.cumsum(x)]).max()))      # noqa: E731
    rows, ys = [], []
    for nm, v in W.items():
        X = A + v
        rows.append(dict(足す量=nm, 二〇一七年から=r4(med([S.stab(x) for x in X]), 2), 二〇一九年から=r4(med([S.stab(x[24:]) for x in X]), 2), 二〇二一年から=r4(med([S.stab(x[48:]) for x in X]), 2), 九時と21時_二〇一七年から=r4(S.stab(X[0]), 2), 上がった通り=int(sum(S.stab(x) > S.stab(y) for x, y in zip(X, A))),
                         一年パーセント=r4(med(X.mean(1) * 12), 1), 二〇二一年からの一年パーセント=r4(med(X[:, 48:].mean(1) * 12), 1), 月で見た落ち込み=r4(med([dd(x) for x in X]), 1), 二〇一八年=r4(med(X[:, 12:24].sum(1)), 1), 二〇一八年の下から10パーセント=r4(np.quantile(X[:, 12:24].sum(1), 0.1), 1), 月の損益の相関=r4(np.corrcoef(np.median(A, axis=0), v)[0, 1], 2) if v.any() else ""))
    for i in range(10):
        q = slice(12 * i, 12 * i + 12)
        ys.append({"年": 2017 + i, "オススメの形": r4(med(A[:, q].sum(1)), 1), **{f"S&P500・{k}": r4(v[q].sum(), 1) for k, v in W.items() if v.any()}, "一緒（1回0.5%）": r4(med((A + W["荒れ具合で決める（1回0.5%）"])[:, q].sum(1)), 1), "一緒（0.1ロット）": r4(med((A + W["いつも0.1ロット"])[:, q].sum(1)), 1)})
    writer("ten.csv", rows)
    writer("ten_years.csv", ys)
    print(pd.DataFrame(rows).T.to_string())
    print(pd.DataFrame(ys).to_string(index=False))


def med144(b):
    return float(np.median([S.stab(a + b) for a in G["A"]]))


def ftask(seed):
    rng, F = np.random.default_rng(seed), G["F"]
    return [med144(L * F.months(F.draw(rng))) for _ in range(125)]


def fake():
    D = R.Data()
    v, q = dip()
    G.update(A=list(D.A.values()), F=Fake(q))
    with get_context("fork").Pool(4) as p:
        z = np.array([a for b in p.map(ftask, range(500, 508), chunksize=1) for a in b])
    me = med144(L * v)
    print(f"見込み（144通りの真ん中）で比べる：本物{me:.3f}、でたらめ1,000組の真ん中{np.median(z):.3f}・95%点{np.quantile(z, 0.95):.3f}・いちばん上{z.max():.3f}、本物以上は{int((z >= me).sum())}組")
    writer("fake144.csv", [dict(本物=r4(me, 3), でたらめの真ん中=r4(np.median(z), 3), 九五点=r4(np.quantile(z, 0.95), 3), いちばん上=r4(z.max(), 3), 本物以上の組=int((z >= me).sum()), 組=len(z))])


def swap():
    """後から足した確かめ：スワップがもっと安い商品（先物の CFD、SP500ft など）を使えた時の、S&P500 の押し目買い"""
    A, W = np.load(A144)[:, 24:], []
    st = lambda x: R.stab(np.asarray(x))              # noqa: E731
    for sw, lab in ((0.079, "今の SP500（年7.9%）"), (0.04, "先物の CFD・金利の差が年4%"), (0.025, "先物の CFD・金利の差が年2.5%"), (0.0, "差がゼロなら")):
        for co in (0.0002, 0.0004, 0.0008):
            x, q = dip(cost=co, swap=sw)
            W.append(dict(スワップ=lab, 往復の費用=f"{100 * co:.2f}%", 回数=len(q), 安定度=r4(st(x)), 二〇二一から二三年=r4(st(x[24:60])), 二〇二四から二六年=r4(st(x[60:])), 一年のR=r4(12 * x.mean(), 1), オススメの形に足した見込み=r4(np.median([st(a + L * x) for a in A]))))
    writer("swap.csv", W)
    print(pd.DataFrame(W).to_string(index=False))


if __name__ == "__main__":
    dict(check=check, run=run, old=old, fake=fake, ten=ten, swap=swap)[CMD]()
