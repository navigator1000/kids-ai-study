#!/usr/bin/env python3
"""注文表の道具（form_sheet.py）で2019〜2026年の8年をまるごとやり直し、紙のとおりに注文した時の円を、生の値段から数える（第251部、2026-12-27）。計画書 research/eight_years.md。

使い方
  1. 年ごとの一覧     python3 -I -W ignore project/tools/form_sheet.py daily|year <値段の置き場> <夜の式 その年> <昼の式 その年> <年> N5 <一覧の置き場>/daily|year_N5_<年>.csv     （年ごとに1回ずつ）
  2. 高配当株         python3 -I -W ignore project/tools/tc_lab.py pay   <値段の置き場> <夜の式> <昼の式> <一覧の置き場>/pay.csv     夕方版：権利付き最終日の引けの値段で3銘柄を選び、次の営業日の引けで買う
  3. 本体の一覧       python3 -I -W ignore project/tools/tc_lab.py names <sj_lab.py と同じ11個> <一覧の置き場>/main.csv              比べる相手（本体の道具が選んだ銘柄）
  4. 円を数える       python3 -I -W ignore project/tools/tc_lab.py run   <値段の置き場> <一覧の置き場> <株の時間足> <ドル円の1分足> <ユーロドルの1時間足> <Yahoo の日足> <ドル円の1時間足 古い> <同 新しい> <柱の npz>
"""
import datetime as dt
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "eight_years")
LIM_T = np.array([100, 200, 500, 700, 1e3, 1500, 2e3, 3e3, 5e3, 7e3, 1e4, 15e3, 2e4, 3e4, 5e4, 7e4, 1e5, 1e15])      # 値幅制限：前の終値がこの値段より下なら LIM_W 円まで動く
LIM_W = np.array([30, 50, 80, 100, 150, 300, 400, 500, 700, 1e3, 1500, 3e3, 4e3, 5e3, 7e3, 1e4, 15e3, 3e4])
TICK_T, TICK_W = np.array([3e3, 5e3, 3e4, 5e4, 1e15]), np.array([1, 5, 10, 50, 100])                                 # 1ティック：この値段以下なら TICK_W 円
NOON = dt.date(2025, 1, 1)                                               # この日から、昼の株は12時30分の値段で買う（それより前は値段がなく、寄りで買ったものとして数える）
YM = pd.period_range("2019-01", "2026-11", freq="M")
BOX = 168_750.
STOP = {"夕方版": 6.0, "週末版": 7.5}
os.makedirs(OUT, exist_ok=True)
D = lambda s: dt.date.fromisoformat(s)                                   # noqa: E731
NUM = lambda d: (d - dt.date(1970, 1, 1)).days                           # noqa: E731


def sheet():
    sys.argv = ["x", "none", *ARG]
    import form_sheet as F                                               # noqa: E402
    return F


# ---------------------------------------------------------------- 一覧を作る
def pay():
    """夕方版の高配当株：毎月の権利付き最終日 r の引けまでの値段で選ぶ（買うのは次の営業日の引け）"""
    F = sheet()
    F.load()
    at, rows = {F.C.date[int(b)].astype(object): int(b) for b in F.C.business}, []
    for y in range(2018, 2027):
        for m in range(1, 13):
            r = F.record(y, m)
            if dt.date(2018, 9, 1) <= r <= dt.date(2026, 11, 30):
                rows += [(str(r), *q) for q in F.payers(at[r], r, F.FORM["N5"][2])]
    T = pd.DataFrame(rows, columns=["権利付き最終日", "種類", "銘柄", "量", "目安の値段"])
    T.to_csv(ARG[3], index=False)
    print(len(T), "行", T.groupby("権利付き最終日").size().value_counts().to_dict())


def names():
    """本体の道具が選んだ銘柄（形 N5 の夕方版と週末版）。夜の株は、朝に寄らなかった銘柄を除いた後の一覧"""
    sys.argv = ["x", "none", *ARG[:11]]
    import su_lab as U                                                   # noqa: E402
    J, rows = U.tools(), []
    H1, r0 = J.E.G.bars(ARG[4])[0], J.J.lastrow(0)
    LN, score, X0, T = next(iter(J.L.KEY)), J.L.ranks("main"), J.C.daytable(), J.D.T
    day, code = [str(d) for d in J.M.DAY.astype("datetime64[D]")], np.array(J.D.K.CODE if hasattr(J.D, "K") else J.R.K.CODE)
    for ed, r in (("夕方版", None), ("週末版", r0)):
        if r is not None:
            J.C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
            T = J.D.T
        for d, e, p in J.K.lists(LN, score, 5, r):
            rows += [(ed, "夜の株", day[d], code[j]) for j in p]
        for x, y in zip(T["st"], T["en"]):
            k = x + np.flatnonzero(T["g"][x:y] == 0)
            if len(k) >= 25:
                v = J.L.P.pos(T["lin"][k]) + J.L.P.pos(T["tree"][k])
                rows += [(ed, "昼の株", day[T["s"][x]], code[j]) for j in T["j"][k[np.argsort(-v, kind="stable")[:5]]]]
    pd.DataFrame(rows, columns=["版", "種類", "日", "銘柄"]).to_csv(ARG[11], index=False)
    print(len(rows), "行")


# ---------------------------------------------------------------- 生の値段から円を数える
BOOK = {}


def book(code):
    """1銘柄の、日・調整した始値と終値・当時の円に戻す倍率・配当・売買があったか・制限の外の寄りか"""
    if code not in BOOK:
        z = np.load(os.path.join(ARG[0], f"{code}.npz"))
        t, (o, _, _, c, v), f, div = z["t"], z["v"], np.ones(len(z["t"])), np.zeros(len(z["t"]))
        for d, r in z["p"]:
            f[t < d] *= r
        for d, a in z["d"]:
            i = np.searchsorted(t, d)
            if i < len(t) and i > 0 and a <= .1 * np.nan_to_num(c[i - 1], nan=0):
                div[i] += a
        on = (v > 0) & (c > 0)
        y = np.round(c * f, 2)
        pc = np.r_[np.nan, y[:-1]]
        pc[np.r_[True, f[1:] != f[:-1]]] = np.nan
        w = LIM_W[np.searchsorted(LIM_T, np.nan_to_num(pc, nan=1), side="right")]
        tk = TICK_W[np.searchsorted(TICK_T, np.nan_to_num(y, nan=1), side="left")].astype(float)
        up, dn, oy = y >= pc + w - .6, y <= pc - w + .6, np.round(o * f, 2)
        lock = np.r_[False, (up | dn)[:-1]]
        bad = ~lock & ((oy > pc + w + 1.5 * tk) | (oy < pc - w - 1.5 * tk))
        bad |= np.isnan(pc) & (np.abs(o / np.r_[np.nan, c[:-1]] - 1) > .3)
        BOOK[code] = dict(t=t, o=np.where((o > 0) & (v > 0) & ~bad, o, np.nan), c=np.where(on, c, np.nan), f=f, d=div, up=up & on, dn=dn & on, y=y, tk=tk, at={int(x): i for i, x in enumerate(t)})
    return BOOK[code]


def later(B, i):
    """i の引けから、次に寄った朝までの上がり下がり（配当こみ）と、売れた行"""
    for k in range(i + 1, min(i + 11, len(B["t"]))):
        if np.isfinite(B["o"][k]):
            r = (B["o"][k] + B["d"][i + 1:k + 1].sum()) / B["c"][i] - 1
            return (0., k) if r > .5 or (k > i + 1 and r > .3) else (r, k)
    return 0., None


def night(rows):
    """(買う日, 銘柄, 株数) → 1件ずつの結果"""
    out = []
    for b, code, q in rows:
        B = book(code)
        i = B["at"].get(NUM(D(b)))
        if i is None or not np.isfinite(B["o"][i]) or not np.isfinite(B["c"][i]):
            out.append((b, b, code, q, 0., 0., "朝に寄らず"))
        elif B["up"][i]:
            out.append((b, b, code, q, 0., 0., "ストップ高で買えず"))
        else:
            r, k = later(B, i)
            e = str(np.datetime64(int(B["t"][k]), "D")) if k is not None else b
            out.append((b, e, code, q, q * B["y"][i] * r, q * B["tk"][i], "" if k == i + 1 else "次の朝に寄らず"))
    return pd.DataFrame(out, columns=["買う日", "日", "銘柄", "量", "円", "1ティック", "わけ"])


def noon(rows):
    out, H = [], {}
    for b, code, q in rows:
        B, d = book(code), D(b)
        i = B["at"].get(NUM(d))
        if i is None or not np.isfinite(B["o"][i]) or not np.isfinite(B["c"][i]):
            out.append((b, b, code, q, 0., 0., "売買なし"))
            continue
        px = B["o"][i]
        if d >= NOON:
            if code not in H:
                p = os.path.join(ARG[2], f"{code}.npz")
                H[code] = {}
                if os.path.exists(p):
                    h = np.load(p)
                    k = (h["o"] > 0) & (h["t"] % 86400 >= 43200) & (h["t"] % 86400 < 46800)
                    H[code] = dict(zip((h["t"][k] // 86400).tolist(), h["o"][k].tolist()))
            px = H[code].get(NUM(d), np.nan)
            if not abs(px / B["o"][i] - 1) <= .3:
                out.append((b, b, code, q, 0., 0., "12時30分の値段なし"))
                continue
        r = B["c"][i] / px - 1
        if B["dn"][i]:                                                   # ストップ安で引けたら売れない。次の朝の寄りで売る
            r = (1 + r) * (1 + later(B, i)[0]) - 1
        out.append((b, b, code, q, q * px * B["f"][i] * r, q * B["tk"][i], "ストップ安で次の朝に売る" if B["dn"][i] else ""))
    return pd.DataFrame(out, columns=["買う日", "日", "銘柄", "量", "円", "1ティック", "わけ"])


def holds(rows, F):
    """高配当株：(買う日, 銘柄, 株数, 売る日) → 日ごとの円。約定の値段のずれを、往復2ティック見込む（本体と同じ）"""
    out = []
    for b, code, q, e in rows:
        B = book(code)
        i, k = (int(np.searchsorted(B["t"], NUM(x))) for x in (b, e))
        k = min(k, len(B["t"]) - 1)
        c = pd.Series(B["c"]).ffill().to_numpy()
        for x in range(i + 1, k + 1):
            out.append((str(np.datetime64(int(B["t"][x]), "D")), code, q * B["f"][i] * (c[x] - c[x - 1] + B["d"][x]), 0.))
        out += [(str(np.datetime64(int(B["t"][x]), "D")), code, -q * B["tk"][x], q * B["tk"][x]) for x in (i, k)]
    return pd.DataFrame(out, columns=["日", "銘柄", "円", "1ティック"])


def month(T, col="円"):
    if not len(T):
        return np.zeros(len(YM))
    g = T.groupby(pd.PeriodIndex(T["日"], freq="M"))[col].sum()
    return g.reindex(YM).fillna(0).to_numpy(float)


def stab(v):
    return v.mean() / v.std(ddof=1) * 12 ** .5


def drop(v):
    c = np.r_[0, np.cumsum(v)]
    return (np.maximum.accumulate(c) - c).max()


def run():
    F = sheet()
    IN, L, MAIN = ARG[1], np.load(ARG[8]), pd.read_csv(os.path.join(ARG[1], "main.csv"), dtype=str)
    rd = lambda k: pd.concat([pd.read_csv(f, dtype=dict(銘柄=str)) for f in sorted(glob.glob(os.path.join(IN, f"{k}_N5_*.csv")))], ignore_index=True)      # noqa: E731
    A, W = rd("daily"), rd("year").drop_duplicates()
    biz = sorted(A["日"].unique())                                      # 株の取引があった日（道具の暦）
    # 週末版：週のはじめの日の一覧を、その週の営業日の全部で使う
    wk = lambda s: D(s).isocalendar()[:2]                                # noqa: E731
    by = {}
    for b in biz:
        by.setdefault(wk(b), []).append(b)
    first = {k: g for k, g in W[W.種類.isin(["夜の株", "昼の株"])].groupby(W["日"].map(wk))}
    O = {("夕方版", k): A[A.種類 == k][["日", "銘柄", "量"]].values.tolist() for k in ("夜の株", "昼の株")}
    for k in ("夜の株", "昼の株"):
        O["週末版", k] = [(b, c, q) for w, days in by.items() for b in days for c, q in first[w][first[w].種類 == k][["銘柄", "量"]].values.tolist()]
    # 高配当株：買う日と売る日（3か月先の権利付き最終日）
    P = pd.read_csv(os.path.join(IN, "pay.csv"), dtype=dict(銘柄=str))
    nx = lambda d: F.before(d + F.DAY1 * next(n for n in range(1, 15) if F.opened(d + F.DAY1 * n)))      # noqa: E731
    PA = [(nx(D(r)), c, q, F.record(D(r).year, D(r).month + 3)) for r, c, q in P[["権利付き最終日", "銘柄", "量"]].values.tolist()]
    PW = []
    for d, c, q in W[W.種類 == "高配当株"][["日", "銘柄", "量"]].drop_duplicates().values.tolist():
        r = F.before(D(d) - F.DAY1)
        PW.append((D(d), c, q, F.record(r.year, r.month + 3)))
    X, T, why = {}, {}, []
    for ed in ("夕方版", "週末版"):
        n, m, h = night(O[ed, "夜の株"]), noon(O[ed, "昼の株"]), holds(PA if ed == "夕方版" else PW, F)
        for k, t in (("夜の株", n), ("昼の株", m), ("高配当株", h)):
            X[ed, k], T[ed, k] = month(t), month(t, "1ティック")
        why += [dict(版=ed, 種類=k, 注文=len(t), **t[t.わけ != ""].わけ.value_counts().to_dict()) for k, t in (("夜の株", n), ("昼の株", m))]
        n.assign(種類="夜の株").round(2).to_csv(os.path.join(IN, f"trades_{ed}_night.csv"), index=False)
        m.assign(種類="昼の株").round(2).to_csv(os.path.join(IN, f"trades_{ed}_noon.csv"), index=False)
    # 為替と金：生の値段から数える道具（recount_home.py、第114部）で、紙に載った日だけを数える
    sys.argv = ["x", ARG[3], ARG[3], ARG[4], ARG[4], ARG[5], ARG[6], ARG[7], "none", "none", "none"]
    import recount_home as R                                             # noqa: E402
    R.MONTHS = [(y, m) for y, m in R.MONTHS if y >= 2019]
    R.MI = {k: i for i, k in enumerate(R.MONTHS)}
    fx = {k: {str(r[0]): r[5] for r in v if str(r[0]) >= "2019-01-01"} for k, v in (("ドル円", R.after_fix()), ("ユーロドル", R.euro()))}
    day = {k: set(W[W.種類 == k]["日"]) for k in fx}
    for k in fx:
        d0 = {d for d in day[k] if "2019-01-01" <= d <= "2026-11-30"}
        print(k, "紙の日", len(d0), "　値段の道具の日", len(fx[k]), "　紙だけ", sorted(d0 - set(fx[k]))[:6], "　値段の道具だけ", sorted(set(fx[k]) - d0)[:6])
        v = month(pd.DataFrame([(d, y) for d, y in fx[k].items() if d in d0], columns=["日", "円"]))
        for ed in ("夕方版", "週末版"):
            X[ed, k], T[ed, k] = v, np.zeros(len(YM))
    g = R.hold("GLD", R.month_fx())
    for ed in ("夕方版", "週末版"):
        X[ed, "金"], T[ed, "金"] = np.array([g[p.year, p.month] for p in YM]) * F.FORM["N5"][3], np.zeros(len(YM))
    PART = ("夜の株", "昼の株", "ドル円", "ユーロドル", "高配当株", "金")
    # 本体の数字
    md = lambda k: np.median(L["y_" + k], 0)                             # noqa: E731
    s = F.FORM["N5"][2] / BOX
    B = {("夕方版", "夜の株"): 1.5 * md("v"), ("夕方版", "昼の株"): md("d"), ("週末版", "夜の株"): 1.5 * md("w"), ("週末版", "昼の株"): md("h")}
    for ed in ("夕方版", "週末版"):
        B.update({(ed, "ドル円"): md("b"), (ed, "ユーロドル"): md("e"), (ed, "高配当株"): s * md("y"), (ed, "金"): s * md("g")})
    rows, yr, mm = [], [], []
    for ed in ("夕方版", "週末版"):
        for k in PART:
            a, b = X[ed, k], B[ed, k]
            rows.append(dict(版=ed, 柱=k, 紙のとおり=a.sum() / 1e4, 本体=b.sum() / 1e4, 比=a.sum() / b.sum(), 月の相関=np.corrcoef(a, b)[0, 1], いつも1ティック不利=(a - T[ed, k]).sum() / 1e4))
        a, b, c = (sum(Z[ed, k] for k in PART) for Z in (X, B, T))
        rows.append(dict(版=ed, 柱="まるごと", 紙のとおり=a.sum() / 1e4, 本体=b.sum() / 1e4, 比=a.sum() / b.sum(), 月の相関=np.corrcoef(a, b)[0, 1], いつも1ティック不利=(a - c).sum() / 1e4,
                         安定度=stab(a), 本体の安定度=stab(b), 不利の安定度=stab(a - c), いちばん悪い月=a.min() / 1e4, 月末の落ち込み=drop(a) / 1e4, 不利の落ち込み=drop(a - c) / 1e4, 負けた月=int((a < 0).sum())))
        for y in range(2019, 2027):
            q = YM.year == y
            yr.append(dict(版=ed, 年=y, **{k: X[ed, k][q].sum() / 1e4 for k in PART}, まるごと=a[q].sum() / 1e4, いつも1ティック不利=(a - c)[q].sum() / 1e4, 本体=b[q].sum() / 1e4, いちばん悪い月=a[q].min() / 1e4, 負けた月=int((a[q] < 0).sum())))
        mm += [dict(版=ed, 月=str(p), **{k: round(X[ed, k][i]) for k in PART}, まるごと=round(a[i]), いつも1ティック不利=round((a - c)[i])) for i, p in enumerate(YM)]
    R_, Y_, W_ = pd.DataFrame(rows), pd.DataFrame(yr), pd.DataFrame(why).fillna(0)
    # 銘柄が本体と同じか
    same = []
    for ed in ("夕方版", "週末版"):
        for k in ("夜の株", "昼の株"):
            m_ = {d: set(g.銘柄) for d, g in MAIN[(MAIN.版 == ed) & (MAIN.種類 == k)].groupby("日")}
            t_ = {}
            for b, c, _ in O[ed, k]:
                bk = book(c)
                i = bk["at"].get(NUM(D(b)))
                if k == "昼の株" or (i is not None and np.isfinite(bk["o"][i])):
                    t_.setdefault(b, set()).add(c)
            u = [d for d in m_ if d in t_ and "2019-01-01" <= d <= "2026-11-30"]
            ok = [m_[d] == t_[d] for d in u]
            same.append(dict(版=ed, 種類=k, 日=len(u), 同じ=100 * np.mean(ok), 銘柄のずれ=sum(len(m_[d] ^ t_[d]) for d in u) / 2, 片方だけの日=len(set(m_) ^ set(t_))))
            print(ed, k, "違う日", [d for d, x in zip(u, ok) if not x][:12])
    S_ = pd.DataFrame(same)
    for nm, t in (("legs", R_), ("years", Y_), ("months", pd.DataFrame(mm)), ("why", W_), ("names", S_)):
        t.round(3).to_csv(os.path.join(OUT, nm + ".csv"), index=False)
    for t in (S_, W_, R_.round(2), Y_.round(1)):
        print(t.to_string(index=False), "\n")
    tot = {ed: R_[(R_.版 == ed) & (R_.柱 == "まるごと")].iloc[0] for ed in STOP}
    leg = R_[R_.柱.isin(["夜の株", "昼の株"])]
    line = [("一覧：4組とも、98%以上の日で本体と同じ", (S_.同じ >= 98).all(), S_.同じ.round(2).tolist()),
            ("円：夜と昼の4つとも、95か月の合計が本体の±3%以内", (leg.比.sub(1).abs() <= .03).all(), leg.比.round(3).tolist()),
            ("年：両方の版で、8年ともプラス。いつも1ティック不利でも同じ", (Y_[["まるごと", "いつも1ティック不利"]] > 0).all().all(), Y_[["まるごと", "いつも1ティック不利"]].min().round(1).tolist()),
            ("やめる線：月末の落ち込みが、6.0万円（夕方版）・7.5万円（週末版）に一度も届かない", all(tot[e].月末の落ち込み < STOP[e] for e in STOP), [round(float(tot[e].月末の落ち込み), 2) for e in STOP]),
            ("安定度：本体から0.15より下がらない", all(tot[e].安定度 >= tot[e].本体の安定度 - .15 for e in STOP), [(round(float(tot[e].安定度), 2), round(float(tot[e].本体の安定度), 2)) for e in STOP])]
    pd.DataFrame([dict(線=a, 判定="○" if b else "×", 数字=str(c)) for a, b, c in line]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for a, b, c in line:
        print("○" if b else "×", a, c)


if __name__ == "__main__":
    dict(pay=pay, names=names, run=run)[CMD]()
