#!/usr/bin/env python3
"""売り忘れ・押し忘れをしたら、いくら損をするか（第262部、2026-12-27）。計画書 research/mistakes.md。

使い方：python3 -I -W ignore project/tools/to_lab.py <rn_lab.py と同じ最初の7個> <ユーロドルの1時間足>
"""
import contextlib
import datetime as dt
import glob
import io
import lzma
import os
import struct
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
*ARG, HOUR = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "mistakes")
sys.argv = ["x", "none", *ARG]
import rn_lab as B                                                       # noqa: E402
V, M, W, L, LN, D, R = B.V, B.M, B.W, B.L, B.LN, B.D, B.R
NIGHT, NOON, USD = 253_125, 210_938, 161.53
LDN, UTC = ZoneInfo("Europe/London"), ZoneInfo("UTC")


def t_(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return v.mean() / v.std(ddof=1) * len(v) ** .5


def night_score():
    """点数 L。2014〜17年は、その年より前だけで学んだ式（rn_lab.series と同じ）"""
    score, z = L.ranks("main"), np.load(os.path.join(ARG[3], "tab_main.npz"))
    for Y in range(2014, 2018):
        q = np.load(os.path.join(ARG[3], f"early_{Y}.npz"))
        i, j = z["i"][q["e"]], z["j"][q["e"]]
        st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
        for a, b in zip(st[:-1], st[1:]):
            score[i[a], j[a:b]] = (L.P.pos(q["lin"][a:b]) + L.P.pos(q["tree"][a:b])) / 2
    return score


def stocks():
    M.ready()
    A = np.load(ARG[0])
    O, C = A["O"], A["C"]
    ok = np.isfinite(O) & np.isfinite(C) & (O > 0) & (C > 0)
    OC = np.where(ok, C / np.where(ok, O, 1) - 1, np.nan)                 # 寄り → 引け
    X = V.lists(LN, night_score(), 5, first="2014-02-01")[1]              # （買う日 i、売る日 e、銘柄 p）
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2014, 2027))
    book = D.play(0, 5, 1.25 * R.PUT)[4]
    day = {int(s): g[:, 2].astype(int) for s, g in ((s, book[book[:, 0] == s]) for s in np.unique(book[:, 0]))}
    ret = {int(s): float(np.nanmean(g[:, 5])) for s, g in ((s, book[book[:, 0] == s]) for s in np.unique(book[:, 0]))}
    code, num = [str(c)[:4] for c in M.K.CODE], M.DAY.astype("datetime64[D]").astype(int)
    memo = {}

    def noon(j, i):
        """12時30分の値段 ÷ その日の寄り − 1（1時間足）"""
        if j not in memo:
            f, memo[j] = os.path.join(ARG[4], f"{code[j]}.npz"), {}
            if os.path.exists(f):
                h = np.load(f)
                k = (h["t"] % 86400 // 3600 == 12) & np.isfinite(h["o"]) & (h["o"] > 0)
                memo[j] = dict(zip((h["t"][k] // 86400).tolist(), h["o"][k].tolist()))
        p = memo[j].get(int(num[i]))
        return p / O[i, j] - 1 if p and ok[i, j] else np.nan
    m = lambda v: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan          # noqa: E731
    nxt, rows = {i: (e, p) for i, e, p in X}, []
    for i, e, p in X:
        if e not in nxt or not len(p):
            continue
        f, q = nxt[e]                                                     # 今夜（e の引け → f の寄り）の新しい5銘柄
        oc, n2 = OC[e, p], W.N[f, p]
        new = m(W.N[f, q])
        rows.append(dict(日=str(M.DAY[e])[:10], 夜の株のもうけ=m(W.N[e, p]), 今夜の新しい5銘柄=new, 昼の動き=m(oc), 古い5銘柄の今夜=m(n2), 昼までの動き=m(np.array([noon(int(j), e) for j in p])),
                         あ_引けで売る=-m(oc) + new, い_もう1晩持つ=-m((1 + oc) * (1 + np.nan_to_num(n2)) - 1) + new))
    N = pd.DataFrame(rows)
    N["十二時半で売る"] = -N.昼までの動き
    rows = []
    for s, p in day.items():
        e = int(M.NEXT[s])
        if e >= len(M.DAY):
            continue
        n1, oc = W.N[e, p], OC[e, p]
        rows.append(dict(日=str(M.DAY[s])[:10], 昼の株のもうけ=ret[s], その夜の動き=m(n1), う_翌朝の寄りで売る=-m(n1), え_翌日の引けで売る=-m((1 + np.nan_to_num(n1)) * (1 + oc) - 1) + ret.get(e, np.nan)))
    return N, pd.DataFrame(rows)


def euro():
    """公式の売買日ごとの、買い戻しが遅れた時の余分な損（pips）"""
    px = {}
    for f in sorted(glob.glob(os.path.join(HOUR, "EURUSD_*.bi5"))):
        t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=UTC).timestamp())
        raw = open(f, "rb").read()
        raw = lzma.decompress(raw) if raw[:1] == b"\x5d" else raw
        for t, a, c, lo, hi, v in struct.iter_unpack(">IIIIIf", raw):
            if v > 0:
                px[t0 + t] = a / 10.
    T = pd.concat([pd.read_csv(os.path.join(HERE, "..", "research", "audit_n5", f"trades_{y}.csv")) for y in range(2019, 2027)])
    at = lambda d, h: px.get(int(dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).timestamp()), np.nan)       # noqa: E731
    E = pd.DataFrame([dict(日=str(d), **{f"{n}時間あと": at(d, 13 + n) - at(d, 13) for n in (1, 2, 4)}, 翌朝7時=at(d, 22) - at(d, 13)) for d in map(dt.date.fromisoformat, T[T.種類 == "ユーロドル"].買った日)])
    return E, T


def main():
    os.makedirs(OUT, exist_ok=True)
    N, H = stocks()
    E, T = euro()
    for nm, x in (("night", N), ("noon", H), ("euro", E)):
        x.round(6).to_csv(os.path.join(OUT, nm + ".csv"), index=False)
    old, new = (lambda x: x[x.日 < "2019-01-01"]), (lambda x: x[(x.日 >= "2019-01-01") & (x.日 < "2026-12-01")])       # noqa: E731
    rows = []

    def add(what, how, x, unit):
        """x：損（プラスが損）。unit：円にする掛け算"""
        x = x.dropna()
        rows.append(dict(手違い=what, 直し方=how, 件=len(x), 平均の損の円=x.mean() * unit, t=t_(x), 悪い5パーセントの日=np.percentile(x * unit, 95), いちばん悪い日=(x * unit).max()))
    for nm, x in (("2014〜18年", old(N)), ("2019〜26年", new(N))):
        a, b = x["あ_引けで売る"], x["い_もう1晩持つ"]
        print(f"{nm}　夜の株の1晩 {100*x.夜の株のもうけ.mean():+.3f}%　昼の動き {100*x.昼の動き.mean():+.3f}%（t {t_(x.昼の動き):.1f}）　古い5銘柄の今夜 {100*x.古い5銘柄の今夜.mean():+.3f}%"
              f"　損：あ {100*a.mean():.3f}%　い {100*b.mean():.3f}%　差 {100*(a-b).mean():+.3f}%（t {t_(a-b):.1f}）")
    for nm, x in (("2014〜18年", old(H)), ("2019〜26年", new(H))):
        a, b = x["う_翌朝の寄りで売る"], x["え_翌日の引けで売る"]
        print(f"{nm}　昼の株の1日 {100*x.昼の株のもうけ.mean():+.3f}%　その夜 {100*x.その夜の動き.mean():+.3f}%　損：う {100*a.mean():.3f}%　え {100*b.mean():.3f}%　差（う−え） {100*(a-b).mean():+.3f}%（t {t_(a-b):.1f}）")
    pick = "い_もう1晩持つ" if old(N)["い_もう1晩持つ"].mean() < old(N)["あ_引けで売る"].mean() else "あ_引けで売る"
    other = {"い_もう1晩持つ": "あ_引けで売る", "あ_引けで売る": "い_もう1晩持つ"}[pick]
    back = "う_翌朝の寄りで売る" if old(H)["う_翌朝の寄りで売る"].mean() < old(H)["え_翌日の引けで売る"].mean() else "え_翌日の引けで売る"
    n, h = new(N), new(H)
    add("夜の株の朝の売りを忘れた", pick[2:] + "（選んだ直し方）", n[pick], NIGHT)
    add("夜の株の朝の売りを忘れた", other[2:], n[other], NIGHT)
    k = n[n.日 >= "2024-01-01"]
    add("夜の株の朝の売りを忘れた", "12時30分で売る（2024年から、参考）", k["十二時半で売る"], NIGHT)
    add("夜の株の朝の売りを忘れた", pick[2:] + "（同じ2024年から、参考）", k[pick], NIGHT)
    add("夜の株の買いを忘れた", "何もしない", n["夜の株のもうけ"], NIGHT)
    add("昼の株の引けの売りを忘れた", back[2:] + "（選んだ直し方）", h[back], NOON)
    add("昼の株の引けの売りを忘れた", ({"う_翌朝の寄りで売る", "え_翌日の引けで売る"} - {back}).pop()[2:], h[({"う_翌朝の寄りで売る", "え_翌日の引けで売る"} - {back}).pop()], NOON)
    add("昼の株の買いを忘れた", "何もしない", h["昼の株のもうけ"], NOON)
    pip = USD                                                             # ユーロドル1万通貨の1pips の円
    e = T[T.種類 == "ユーロドル"].円
    add("ユーロドルの売りを忘れた", "何もしない", e, 1.)
    for c in ("1時間あと", "2時間あと", "4時間あと", "翌朝7時"):
        add("ユーロドルの買い戻しを忘れた", c + "に買い戻す", E[c], pip)
    add("ドル円の売りを忘れた", "何もしない", T[T.種類 == "ドル円"].円, 1.)
    S = pd.DataFrame(rows)
    main_ = S[S.直し方.str.contains("選んだ|何もしない|1時間あと")].copy()
    main_["1年の回数"] = [245 / 20 if "株" in w else (len(e) / (95 / 12) / 20 if "ユーロ" in w else 72 / 20) for w in main_.手違い]
    main_["1年の損"] = main_["1年の回数"] * main_.平均の損の円
    S.round(1).to_csv(os.path.join(OUT, "cost.csv"), index=False)
    main_.round(1).to_csv(os.path.join(OUT, "year.csv"), index=False)
    print(S.round(1).to_string(index=False))
    print(main_[["手違い", "直し方", "1年の回数", "平均の損の円", "1年の損"]].round(1).to_string(index=False))
    total, gap = main_["1年の損"].sum(), n[other] - n[pick]
    worst = pd.concat([main_, S[S.直し方.str.contains("翌朝7時")]])
    U = [("1. 2014〜18年で選んだ朝の売り忘れの直し方が、2019〜26年でも損が小さい（差の t 2以上）", bool(gap.mean() > 0 and t_(gap) >= 2), f"{pick[2:]}：もう片方より {100*gap.mean():.3f}% 浅い（t {t_(gap):.1f}）"),
         ("2. 月に1回ずつの手違いで、1年の減りが2.5万円以内", bool(total <= 25_000), f"{total:,.0f}円"),
         ("3. どの手違いも、1回の平均の損が2,000円以内", bool((main_.平均の損の円 <= 2000).all()), f"いちばん高い {main_.loc[main_.平均の損の円.idxmax(), '手違い']} {main_.平均の損の円.max():,.0f}円"),
         ("4. どの手違いも、悪い5%の日の損が1万円以内（ユーロドルの翌朝までを入れる）", bool((worst.悪い5パーセントの日 <= 10_000).all()), "、".join(f"{r.手違い}（{r.直し方}）{r.悪い5パーセントの日:,.0f}円" for r in worst.sort_values("悪い5パーセントの日", ascending=False).head(3).itertuples()))]
    pd.DataFrame(U, columns=["線", "通ったか", "数字"]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for u in U:
        print("○" if u[1] else "×", u[0], "：", u[2])


main()
