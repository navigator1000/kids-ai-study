#!/usr/bin/env python3
"""形 N5 夕方版を、まるごと2003〜2008年に当てる（第248部、2026-12-27）。計画書 research/whole_2008.md。

使い方（どれも「ふつうの値段」と「昔の値段」を同じ部品で数える）
  python3 -I -W ignore project/tools/sz_lab.py check <今の日足の置き場> <ドル円の1分足 2010〜2016年> <ユーロドルの1時間足 2003〜2006年> <Yahoo の日足の場所>       道具の確かめ（見たことのある期間だけ）
  python3 -I -W ignore project/tools/sz_lab.py run <直した昔の日足> <ドル円の1分足 2003〜2009年> <ユーロドルの1時間足 2003〜2006年> <同 2007〜2016年> <Yahoo の日足の場所>
"""
import datetime as dt
import glob
import json
import lzma
import os
import struct
import sys
import time
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "whole_2008")
OLD = os.path.join(HERE, "..", "research", "two_crashes")
LDN, UTC = ZoneInfo("Europe/London"), ZoneInfo("UTC")
N5 = dict(nights=253_125, days=210_938, div=70_312, gold=70_312)
stab = lambda v: float(np.mean(v) / np.std(v, ddof=1) * 12 ** .5)        # noqa: E731
tv = lambda v: float(np.mean(v) / np.std(v, ddof=1) * len(v) ** .5)      # noqa: E731


# ------------------------------------------------------------------ 高配当株
def tables(src):
    """数え直しの道具 recount_before.py の、値段の表を作る所までを、1字も変えずに動かす"""
    s = open(os.path.join(HERE, "recount_before.py")).read()
    G = {"__file__": os.path.join(HERE, "recount_before.py"), "__name__": "part"}
    keep, sys.argv = sys.argv, ["x", src, "none"]
    exec(compile(s[:s.index("ym = date.year * 12 + date.month - 1")], "recount_before.py", "exec"), G)
    sys.argv = keep
    return G


def mend(G):
    """昔の値段の「目盛りの飛び」を直す。となりの営業日で2倍超・半分未満、2〜10営業日あいた時は5倍超・5分の1未満を、値段の間違いとみなす（2013〜26年の本物の動きは最大4.6倍）。その日の上がりを0にし、印を付ける"""
    c = G["close"]
    G["scale_jump"] = np.zeros(c.shape, bool)
    for j in range(c.shape[1]):
        i = np.flatnonzero(np.nan_to_num(c[:, j]) > 0)
        q = c[i[1:], j] / c[i[:-1], j]
        w = np.where(np.diff(i) == 1, 2., 5.)
        G["scale_jump"][i[1:][((q > w) | (q < 1 / w)) & (np.diff(i) <= 10)], j] = True
    G["daily"] = np.where(G["scale_jump"], 0., G["daily"])
    return G


def old_tick(y):
    """2008年7月より前の東証の呼び値を、値段に対する割合で"""
    w = np.array([1, 5, 10, 50, 100, 1000, 10000.])[np.searchsorted([2000, 3000, 30000, 50000, 100000, 1000000], y, side="left")]
    return w / y


def payers(G, box, first, last, late=0, top=2000, pick=3, ahead=3):
    """権利日が first〜last の月に来る組。(1日ごとの円, 1日ごとの「割合」と「範囲の平均」, 銘柄の記録)。月は 年×12＋月−1"""
    date, day_n = G["date"], G["n"]
    ym = np.asarray(date.year * 12 + date.month - 1)
    close, yen, tick, full, paid, daily = (G[k] for k in ("close", "yen", "tick", "full", "paid", "daily"))
    JUMP, cum = G.get("scale_jump"), {}                                        # 目盛りの飛びがある銘柄は、その前後の組では選ばない
    for m in range(int(ym[0]), int(ym[-1]) + 1):
        i = np.flatnonzero(ym == m)
        if len(i) < 6:
            continue
        tail = i[-6:]
        c = (paid[tail] > 0).sum(1)
        end = date[i[-1]]
        back = 3 if end < pd.Timestamp("2009-11-16") else 2 if end < pd.Timestamp("2019-07-16") else 1      # 2009年11月より前は、配当落ちが月末の3営業日前
        cum[m] = (int(tail[np.argmax(c)]) if c.sum() >= 10 else int(i[-1]) - back) - 1
    mean60 = pd.DataFrame(G["value"]).rolling(60, min_periods=50).mean().shift(1).to_numpy()
    money, rate, pool, book = np.zeros(day_n), np.zeros(day_n), np.zeros(day_n), {}
    for m in range(first, last + 1):
        b, old = cum.get(m - ahead), cum.get(m - 12)
        if b is None or old is None:
            continue
        order = np.argsort(-np.nan_to_num(mean60[b]), kind="stable")[:top]
        order = order[mean60[b, order] > 0]
        till = min(cum.get(m, day_n - 1), day_n - 1) + 1
        c = [j for j in order if not (JUMP is not None and JUMP[max(old - 20, 0):till, j].any()) and paid[old + 1, j] > 0 and np.isfinite(close[b, j]) and not full[b, j] and yen[b, j] <= box and np.isfinite(close[max(old - 20, 0):old + 1, j]).sum() >= 10]
        c = sorted(c, key=lambda j: -paid[old + 1, j] / close[b, j])[:pick]
        if len(c) < pick:
            continue
        a, e = b + late, min(cum.get(m, day_n - 1), day_n - 1)           # late：買いを何営業日おくらせるか（第245部の決まりは1）
        if e <= a:
            continue
        book[m] = [(G["code"][j], G["name"][j][:20], round(float(yen[b, j]), 1), round(float(100 * paid[old + 1, j] / close[b, j]), 2), str(date[a])[:10], str(date[e])[:10],
                    round(float(100 * (np.prod(1 + daily[a + 1:e + 1, j]) - 1)), 1)) for j in c]
        for j in c:
            p = yen[a, j] if np.isfinite(yen[a, j]) else yen[b, j]
            tk = tick[b, j] if date[b] >= pd.Timestamp("2008-07-22") else old_tick(yen[b, j])
            have = np.clip(box // yen[b, j], 1, 99) * p
            gain = np.diff(np.r_[have, have * np.cumprod(1 + daily[a + 1:e + 1, j])])
            gain[0] -= 2 * tk * have
            money[a + 1:e + 1] += gain
            r = daily[a + 1:e + 1, j].copy()
            r[0] -= 2 * tk
            rate[a + 1:e + 1] += r / (pick * ahead)
        pool[a + 1:e + 1] += daily[a + 1:e + 1][:, order].mean(1) / ahead
    mon = lambda v: pd.Series(v).groupby(ym).sum()                       # noqa: E731
    return mon(money), mon(rate), mon(pool), book


# ------------------------------------------------------------------ 為替
def candles(path):
    raw = lzma.decompress(open(path, "rb").read())
    return [(t, o, h, lo, c) for t, o, c, lo, h, v in struct.iter_unpack(">IIIIIf", raw) if v > 0]


def fix_days(y0, y1):
    jp, days = holidays.Japan(years=range(y0 - 1, y1 + 2)), set()
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            for k in (5, 10, 15, 20, 25, 30):
                if (m, k) == (2, 30):
                    continue
                d = dt.date(y, m, k)
                while d.weekday() > 4 or d in jp or (d.month, d.day) in ((12, 31), (1, 1), (1, 2), (1, 3)):
                    d -= dt.timedelta(days=1)
                days.add(d)
    return sorted(days)


def after_fix(folder, y0, y1):
    """(日, 費用の前の pips（損切りなし）, 損切りと費用0.6を入れた pips, 9時54分の値段)"""
    out, none = [], []
    for d in fix_days(y0, y1):
        f = os.path.join(folder, f"USDJPY_{d}.bi5")
        if not os.path.exists(f) or not os.path.getsize(f):
            none.append(d)
            continue
        c = candles(f)
        px = {t: o for t, o, *_ in c}
        early = [t for t, *_ in c if t <= 3240]
        if not early or 3240 - max(early) > 1800:                        # 9時24分から後に1本も足が無い日は、数えない
            none.append(d)
            continue
        at = lambda s: px[s] if s in px else [q for t, o, h, lo, q in c if t < s][-1]                       # noqa: E731, B023
        a, b = at(3240) / 1000, at(4800) / 1000
        top = max((h for t, o, h, lo, q in c if 3240 <= t < 4800), default=0) / 1000
        hit = 100 * (top - a) >= 30 - 1e-9
        out.append((d, 100 * (a - b), (-32.0 if hit else 100 * (a - b)) - .6, a))
    return pd.DataFrame(out, columns=["日", "前", "後", "値"]), none


def euro(folders, d0, d1):
    px = {}
    for g in folders:
        for f in sorted(glob.glob(os.path.join(g, "EURUSD_*.bi5"))):
            t0 = int(dt.datetime.strptime(f[-11:-4], "%Y-%m").replace(tzinfo=UTC).timestamp())
            for t, o, *_ in candles(f):
                px[t0 + t] = o / 1e5
    out, d = [], d0
    while d <= d1:
        a, b = (px.get(int(dt.datetime(d.year, d.month, d.day, h, tzinfo=LDN).timestamp())) for h in (11, 13))
        if d.weekday() < 5 and a and b:
            out.append((d, 1e4 * (a - b), a))
        d += dt.timedelta(days=1)
    return pd.DataFrame(out, columns=["日", "前", "値"])


# ------------------------------------------------------------------ 金
def yahoo(folder, name, field="close"):
    j = json.load(open(os.path.join(folder, name + ".json")))["chart"]["result"][0]
    q = j["indicators"]["adjclose"][0]["adjclose"] if field == "adj" else j["indicators"]["quote"][0]["close"]
    z = ZoneInfo(j["meta"].get("exchangeTimezoneName", "UTC"))
    return pd.Series({pd.Timestamp(dt.datetime.fromtimestamp(t, z).date()): v for t, v in zip(j["timestamp"], q) if v}).sort_index()


def gold(folder, name="GCF", field="close"):
    """月ごとの、円で見た金の上がり"""
    g, y = yahoo(folder, name, field), yahoo(folder, "USDJPYX")
    k = y.pct_change().abs()
    y = y[~((k > .03) & (y.pct_change(-1).abs() > .03))]                 # 1日だけ飛んだ値は落とす
    p = pd.DataFrame(dict(g=g.groupby(g.index.year * 12 + g.index.month - 1).last(), y=y.groupby(y.index.year * 12 + y.index.month - 1).last())).dropna()
    return (p.g * p.y).pct_change().dropna()


ymd = lambda s: s.map(lambda d: d.year * 12 + d.month - 1)               # noqa: E731
lab = lambda m: f"{m // 12}-{m % 12 + 1:02d}"                            # noqa: E731


def check():
    now, mo, h03, yd = ARG
    # 高配当株：いままでの数え直しの道具と、1字も変えない形（買いは同じ日の引け、18,750円ずつ）で比べる
    s = open(os.path.join(HERE, "recount_before.py")).read()
    B = tables(now)
    G = dict(B)
    keep, sys.argv = sys.argv, ["x", now, "none"]
    exec(compile(s[s.index("ym = date.year * 12 + date.month - 1"):s.index("z = np.load(OTHER)")], "recount_before.py", "exec"), G)
    sys.argv = keep
    mine, _, _, book = payers(B, 18_750, 2013 * 12, 2026 * 12 + 13)       # 2027年2月の組まで（元の道具と同じ）
    theirs = pd.Series(G["money"], index=range(2009 * 12, 2009 * 12 + 216))
    k = [m for m in range(2013 * 12, 2026 * 12 + 11) if m in mine.index]
    same = [[q[0] for q in book[m]] == G["book"][m] for m in book if m in G["book"]]
    print("高配当株：同じ3銘柄だった組", sum(same), "／", len(same), "　月の円のいちばん大きい違い", round(float((mine[k] - theirs[k]).abs().max()), 4), f"　{time.time() - T0:.0f}秒", flush=True)
    fixed, _, _, b2 = payers(mend(dict(B)), 18_750, 2013 * 12, 2026 * 12 + 13)
    print("目盛りの直しを入れても同じ組", sum(b2.get(m) == v for m, v in book.items()), "／", len(book), "　月の円のいちばん大きい違い", round(float((fixed[k] - mine[k]).abs().max()), 1), flush=True)
    if mo == "none":
        return
    # ドル円：recount_home.py の after_fix と比べる
    s = open(os.path.join(HERE, "recount_home.py")).read()
    H = {"__file__": os.path.join(HERE, "recount_home.py"), "__name__": "part"}
    keep, sys.argv = sys.argv, ["x", mo, "none", "none", "none", yd, "none", "none", "none", "none", "none"]
    exec(compile(s[:s.index("# ------------------------------------------------------------------ ユーロドル")], "recount_home.py", "exec"), H)
    sys.argv = keep
    H["MONTHS"] = [(y, m) for y in range(2010, 2017) for m in range(1, 13)]
    t = {r[0]: r[4] for r in H["after_fix"]() if r[0].year < 2017}
    m, none = after_fix(mo, 2010, 2016)
    e = [abs(t[d] - v) for d, v in zip(m.日, m.後) if d in t]
    print("ドル円：同じ日", len(e), "／", len(t), "　値段の無い日", len(none), "　pips のいちばん大きい違い", round(max(e), 4), f"　費用の前の平均 {m.前.mean():+.2f}pips（t {tv(m.前):.1f}）")
    u = euro([h03], dt.date(2003, 5, 1), dt.date(2006, 12, 31))
    r = 100 * u.前 / 1e4 / u.値
    print("ユーロドル 2003〜2006年：", len(u), f"回　平均 {r.mean():.4f}%（t {tv(r):.2f}）　第98部は955回・0.0228%・t 4.86")
    a, b = gold(yd), gold(yd, "GLD", "adj")
    k = a.index.intersection(b.index)
    print("金：先物と投信の月の上がりの相関", round(float(np.corrcoef(a[k], b[k])[0, 1]), 4), "　1年あたりの差（%）", round(float(1200 * (a[k] - b[k]).mean()), 2), f"　{time.time() - T0:.0f}秒")


def run():
    old, m03, h03, ho, yd = ARG
    os.makedirs(OUT, exist_ok=True)
    G = mend(tables(old))
    print("目盛りの飛び", int(G["scale_jump"].sum()), "か所、", int(G["scale_jump"].any(0).sum()), "銘柄")
    a0, a1 = 2002 * 12 + 2, 2009 * 12 + 11
    yen, rate, pool, book = payers(G, N5["div"] / 9, a0, a1, late=1)
    yenD = payers(G, 126_562 / 9, a0, a1, late=1)[0]
    pd.DataFrame([(lab(m), *r) for m, v in book.items() for r in v], columns=["権利の月", "銘柄", "名前", "買う日の前の値段", "去年の配当の割合", "買う日", "売る日", "上がり"]).to_csv(os.path.join(OUT, "payers.csv"), index=False)
    k = range(2002 * 12 + 2, a1 + 1)
    ex = 100 * (rate - pool)[k]
    fix, none = after_fix(m03, 2003, 2009)
    fix.round(4).to_csv(os.path.join(OUT, "after_fix.csv"), index=False)
    eur = euro([h03, ho], dt.date(2003, 5, 1), dt.date(2009, 12, 31))
    g = gold(yd)
    # 月ごとの表（円）
    A = pd.concat([pd.read_csv(os.path.join(OLD, f"months_{q}.csv")) for q in ("main", "crash")]).drop_duplicates("日").set_index("日")
    A.index = [int(s[:4]) * 12 + int(s[5:7]) - 1 for s in A.index]
    M = pd.DataFrame(index=range(2003 * 12 + 4, 2009 * 12))
    M["夜の株"], M["昼の株"] = A["N5 夜の株"], A["N5 昼の株"]
    M["1ティック"] = A["N5 2本の合計"] - A["N5 2本の合計・1ティック不利"]
    M["高配当株"] = yen
    M["金"] = N5["gold"] * (g - .004 / 12)
    M["ドル円"] = (300 * fix.後).groupby(ymd(fix.日)).sum()
    M["ユーロドル"] = (161.53 * (eur.前 - .7)).groupby(ymd(eur.日)).sum()
    assert M.drop(columns="1ティック").notna().all().all(), M[M.isna().any(axis=1)]
    LEG = ["夜の株", "昼の株", "高配当株", "金", "ドル円", "ユーロドル"]
    M["形 N5"] = M[LEG].sum(axis=1)
    M["形 N5・1ティック不利"] = M["形 N5"] - M["1ティック"]
    s = dict(div=51_875 / 70_312, gold=51_875 / 70_312)
    M["形 N"] = A["N 2本の合計"] + s["div"] * M.高配当株 + s["gold"] * M.金 + M.ドル円 + M.ユーロドル
    M["形 N30"] = A["N 夜の株"] + A["N5 昼の株"] + 49_375 / 70_312 * (M.高配当株 + M.金) + M.ドル円 + M.ユーロドル
    M["形 D"] = A["D 夜の株"] + yenD + 126_562 / 70_312 * M.金 + M.ドル円 + M.ユーロドル
    W = M.copy()
    W.index = [lab(m) for m in M.index]
    W.round(0).to_csv(os.path.join(OUT, "months.csv"))
    drop = lambda v: float((np.maximum.accumulate(np.r_[0, np.cumsum(v)]) - np.r_[0, np.cumsum(v)]).max())     # noqa: E731
    P1, P2 = range(2003 * 12 + 4, 2007 * 12 + 9), range(2007 * 12 + 9, 2009 * 12)
    rows = []
    for c in [*LEG, "形 N5", "形 N5・1ティック不利", "形 N", "形 N30", "形 D"]:
        for nm, p in (("2003年5月〜2007年9月", P1), ("2007年10月〜2008年12月", P2), ("通し", M.index)):
            v = M.loc[list(p), c]
            y = v.groupby([m // 12 for m in v.index]).sum() / 1e4
            rows.append(dict(柱=c, 期間=nm, 安定度=stab(v), 一年=12 * v.mean() / 1e4, 合計=v.sum() / 1e4, 悪い月=v.min() / 1e4, 月末の落ち込み=drop(v) / 1e4, マイナスの月=int((v < 0).sum()), 月の数=len(v), **{str(q): z for q, z in y.items()}))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "whole.csv"), index=False)
    print(R.round(2).to_string(index=False))
    # 線
    y = M["形 N5"].groupby([m // 12 for m in M.index]).sum() / 1e4
    q = lambda c, p: M.loc[list(p), c]                                   # noqa: E731
    d2 = drop(q("形 N5", P2))
    L = [("1. ドル円、費用の前の平均がプラスで t 1.5以上", f"{fix.前.mean():+.2f}pips（t {tv(fix.前):.2f}、{len(fix)}回、値段の無い日 {len(none)}）", fix.前.mean() > 0 and tv(fix.前) >= 1.5),
         ("2. 高配当株、範囲の平均との差がプラスで t 1.5以上", f"1か月 {ex.mean():+.2f}%（t {tv(ex):.2f}、{len(ex)}か月）", ex.mean() > 0 and tv(ex) >= 1.5),
         ("3. まるごと2003年5月〜2007年9月、2.43以上・不利でも1.887以上", f"{stab(q('形 N5', P1)):.2f}・{stab(q('形 N5・1ティック不利', P1)):.2f}", stab(q("形 N5", P1)) >= 2.43 and stab(q("形 N5・1ティック不利", P1)) >= 1.887),
         ("4. 暴落の15か月、合計がプラスで落ち込み6.0万円以内", f"合計 {q('形 N5', P2).sum() / 1e4:+.1f}万円、落ち込み {d2 / 1e4:.1f}万円", q("形 N5", P2).sum() > 0 and d2 <= 60_000),
         ("5. どの年もプラス", "・".join(f"{k} {v:+.1f}" for k, v in y.items()), bool((y > 0).all()))]
    L = pd.DataFrame(L, columns=["線", "数字", "○か"])
    L["○か"] = L["○か"].map({True: "○", False: "×"})
    L.to_csv(os.path.join(OUT, "lines.csv"), index=False)
    print(L.to_string(index=False))
    # 参考
    F = fix.assign(年=[d.year for d in fix.日], 割合=100 * fix.前 / 100 / fix.値)
    F = F.groupby("年").agg(回数=("前", "size"), 費用の前=("前", "mean"), 費用の後=("後", "mean"), いまの値段なら=("割合", lambda v: v.mean() * 161.53), 勝った割合=("後", lambda v: 100 * (v > 0).mean()))
    E = pd.DataFrame(dict(差=ex, 高配当株=100 * rate[k], 範囲=100 * pool[k])).groupby([m // 12 for m in k]).sum()
    u = eur.assign(年=[d.year for d in eur.日], 割合=100 * eur.前 / 1e4 / eur.値).groupby("年").割合.agg(["size", "mean", tv])
    F.round(2).to_csv(os.path.join(OUT, "after_fix_years.csv")), E.round(2).to_csv(os.path.join(OUT, "payers_years.csv")), u.round(4).to_csv(os.path.join(OUT, "euro_years.csv"))
    print("ドル円", F.round(2).to_string(), "\n高配当株（1年の%）\n", E.round(1).to_string(), "\nユーロドル\n", u.round(4).to_string())
    bad = 3 * N5["div"] / 9 / 1e4
    print(f"つぶれた会社を3つ足すと、2008年は {y[2008] - bad:+.1f}万円、暴落の15か月は {q('形 N5', P2).sum() / 1e4 - bad:+.1f}万円　{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
