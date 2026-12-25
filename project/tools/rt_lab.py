#!/usr/bin/env python3
"""週に1枚の注文表（form_sheet.py）を確かめる（第234部、2026-12-26）。計画書 research/week_sheet.md。

使い方
  python3 -I -W ignore project/tools/rt_lab.py coin  <バイナンスの1時間足の置き場> <コインベースの1時間足の置き場> <home7.npz> <書き出す npz>
  python3 -I -W ignore project/tools/rt_lab.py line1 <sj_lab.py と同じ11個> <coin の npz> <見る曜日。毎日土 など> <形。N5,N,D など>     （1つの形に約1分）
  python3 -I -W ignore project/tools/rt_lab.py check <sj_lab.py と同じ11個> <coin の npz> <form_sheet.py year の csv> <h1first.npz>
  python3 -I -W ignore project/tools/rt_lab.py why   <check と同じ>     後から足した確かめ：夜の株の円がどこでちがうか
"""
import contextlib
import datetime as dt
import io
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "week_sheet")
BOX, FEE, FROM = 225_000, .00075, 96                                     # home7.npz の1箱、片道の費用、2018年1月の番号（2010年1月＝0）
DAYS = ["毎日", *"月火水木金土日"]
J = None


# ---------------------------------------------------------------- 線1の前半：週に1回だけ売買するトレンド
def closes(folder, c, hour):
    v = np.load(os.path.join(folder, c + ".npy"))
    t, p = v[:, 0].astype(np.int64) + 3600, v[:, 4]
    w = np.arange(t.min(), t.max() + 1, 3600)
    x = pd.Series(p, index=t).reindex(w).ffill().to_numpy()
    k = w // 3600 % 24 == hour
    return w[k], x[k]


def ride(t, x, want, when):
    """want の量へ、when の曜日（None は毎日）だけ直す。日ごとの、箱に対する割合の損益"""
    have, out, n = 0., np.zeros(len(x)), 0
    day = ((t + 9 * 3600) // 86400 + 3) % 7                              # 日本時間の曜日（月曜＝0）
    for i in range(len(x)):
        g = have * (x[i] / x[i - 1] - 1) if i else 0.
        have += g
        if (when is None or day[i] == when) and (abs(want[i] - have) > .10 or (want[i] == 0 and have > 0)):
            g, have, n = g - abs(want[i] - have) * FEE, want[i], n + (t[i] >= 1546300800)
        out[i] = g
    return out, n


def monthly(t, g):
    m = (t - 1).astype("datetime64[s]").astype("datetime64[M]").astype(int) - 480
    return np.bincount(m[m >= 0], g[m >= 0], 204)                        # 2010年1月〜2026年12月


def coin():
    sys.argv = ["x", "none"]
    import form_sheet as F
    Z, T, dec, count = np.load(ARG[2]), np.zeros((8, 24, 203)), np.zeros(8), np.zeros((8, 24))
    T[:, :, :FROM] = Z["t"][None, :, :FROM]                              # 2018年より前は、元の数字のまま
    for h in range(24):
        for c in ("BTC", "ETH"):
            t, x = closes(ARG[0], c, h)
            w = F.want(x)
            for d in range(8):
                g, n = ride(t, x, w, None if d == 0 else d - 1)
                T[d, h, FROM:] += BOX / 2 * monthly(t, g)[FROM:203]
                count[d, h] += n / (95 / 12)
    for c in ("BTC", "ETH"):
        t, x = closes(ARG[1], c, 0)
        w = F.want(x)
        for d in range(8):
            dec[d] += BOX / 2 * monthly(t, ride(t, x, w, None if d == 0 else d - 1)[0])[203]
    print("毎日の形は、元の数字と同じか：いちばん大きい違い", f"{np.abs(T[0] - Z['t']).max():.6f}円、12月 {dec[0]:.0f}円（元は{Z['dec'][4]:.0f}円）")
    sd = lambda v: v.mean(-1) / v.std(-1, ddof=1) * 12 ** .5             # noqa: E731
    print(pd.DataFrame(dict(売買する日=DAYS, 一箱の1年の円=T[:, :, 108:].mean((1, 2)) * 12, 安定度=np.median(sd(T[:, :, 108:]), 1), 年の売買の回数=count.mean(1), 十二月の円=dec)).round(2).to_string(index=False))
    np.savez_compressed(ARG[3], T=T, dec=dec)


# ---------------------------------------------------------------- 線1の後半・線2・線3
def ready():
    """本体の道具で、週末版の夜の一覧 X と昼の株の点数を用意する"""
    global J, V, T4, Z, M, W, R, E, S, C, L, D
    sys.argv = ["x", "none", *ARG[:11]]
    import sj_lab as J
    os.makedirs(OUT, exist_ok=True)
    V, T4, Z, M, W, R, E, S, C, L, D = J.V, J.T4, J.Z, J.M, J.W, J.R, J.E, J.S, J.C, J.L, J.D
    M.ready()
    with contextlib.redirect_stdout(io.StringIO()):
        D.load(range(2019, 2027))
    H, H1, dr, LN = dict(np.load(ARG[1])), E.G.bars(ARG[4])[0], Z.F.draws(), next(iter(L.KEY))
    score, r0, X0, K_ = L.ranks("main"), J.lastrow(0), C.daytable(), J.X_.resting()
    X = {n: J.lists(LN, score, n, r0) for n in (5, 10)}
    X[10] = [(d, e, p[~K_[e, p]]) for d, e, p in X[10]]                  # 10銘柄の形は、権利落ちの晩に配当の出る銘柄を休む
    C.older(X0, lambda e: e - r0[min(e + 1, len(r0) - 1)])
    return H, H1, dr, X


def line1():
    H, H1, dr, X = ready()
    q, f = np.load(ARG[11]), os.path.join(OUT, "coin.csv")
    for nm in ("形 " + s for s in ARG[13].split(",")):
        for d, lab in enumerate(DAYS):
            if lab not in ARG[12]:
                continue
            G = dict(H, t=q["T"][d], dec=np.r_[H["dec"][:4], q["dec"][d]])
            r = pd.DataFrame([dict(暗号資産を見る日=lab, **C.form(nm, X[V.FORM[nm][0]], G, H1, dr))])
            r["形"] = nm + " 週末版"
            r = pd.concat([pd.read_csv(f), r]) if os.path.exists(f) else r
            r.drop_duplicates(["暗号資産を見る日", "形"], keep="last").to_csv(f, index=False)
    print(pd.read_csv(f).round(3).to_string(index=False))


def check():
    H, H1, dr, X = ready()
    q, F = np.load(ARG[11]), pd.read_csv(os.path.join(OUT, "coin.csv"))

    # 線2：為替の日付
    P = pd.read_csv(ARG[12], dtype={"銘柄": str})
    fx = pd.read_csv(os.path.join(HERE, "..", "research", "recount_home", "fx_trades.csv"))
    fx["日付"] = pd.to_datetime(fx.日付).dt.date
    b, e = fx[fx.手法 == "仲値の後の売り"], fx[fx.手法 != "仲値の後の売り"]
    sys.argv = ["x", "none"]
    import form_sheet as Y
    mine = {d for y in range(2010, 2027) for m in range(1, 13) for d in Y.gotobi(y, m) if dt.date(2010, 1, 1) <= d <= dt.date(2026, 11, 30)}
    lost = sorted(d for d in set(e.日付) if d.weekday() > 4 or (d.month, d.day) in ((12, 25), (1, 1)))
    late = [d for d, t in zip(e.日付, e["入る時刻（日本時間）"]) if Y.euro(d)[0] != t]
    print("\nゴトー日：紙", len(mine), "日、本体", len(b), "日、違う日", sorted(mine ^ set(b.日付))[:5], "／ ユーロドル：紙に書かない取引日", [str(d) for d in lost], "、時刻の違う日", len(late))

    # 線3：2026年の通し稽古（1月〜11月）
    lo, hi, n = dt.date(2026, 1, 1), dt.date(2026, 11, 30), 5
    P["日"] = pd.to_datetime(P.日).dt.date
    a, noon = np.load(ARG[0]), np.load(ARG[13])["n"]
    with np.load(ARG[2]) as z:
        lim = {k: z[k] for k in ("yen", "up", "tick")}
    day, code = a["days"], {str(c): i for i, c in enumerate(a["code"])}
    row = {int(d): i for i, d in enumerate(day)}
    at = lambda d: row.get((d - dt.date(1970, 1, 1)).days)               # noqa: E731
    O, Cl, Dv, vol = a["O"], a["C"], np.nan_to_num(a["D"]), a["V"] > 0
    week = lambda d: [i for i in (at(d + dt.timedelta(k)) for k in range(7 - d.weekday())) if i is not None]      # noqa: E731
    book, note = [], []

    def put(leg, i, yen):
        t = np.datetime64(int(day[i]), "D").astype(object)
        if lo <= t <= hi:
            book.append((leg, t.month, yen))
    for z in P.itertuples():
        if z.種類 in ("夜の株", "昼の株"):
            j = code[z.銘柄]
            for i in week(z.日):
                if not (vol[i, j] and Cl[i, j] > 0):
                    continue
                yen = float(lim["yen"][i, j])
                if z.種類 == "昼の株":
                    h = noon[i, j]
                    if np.isfinite(h) and h > 0:
                        put("昼の株", i, z.量 * yen * (1 - h / Cl[i, j]))
                    else:
                        note.append(z.銘柄)
                    continue
                if lim["up"][i, j]:
                    continue                                             # ストップ高で引けた日は買えない
                s = next((k for k in range(i + 1, min(i + 11, len(day))) if vol[k, j] and O[k, j] > 0), None)
                if s is not None:
                    put("夜の株", s, z.量 * yen * ((O[s, j] + Dv[i + 1:s + 1, j].sum()) / Cl[i, j] - 1))
    for r in b.itertuples():
        if lo <= r.日付 <= hi and ((P.種類 == "ドル円") & (P.日 == r.日付)).any():
            book.append(("ドル円", r.日付.month, r.損益の円))
    for r in e.itertuples():
        if lo <= r.日付 <= hi and ((P.種類 == "ユーロドル") & (P.日 == r.日付)).any():
            book.append(("ユーロドル", r.日付.month, r.損益の円))
    last = pd.DataFrame(np.where(Cl > 0, Cl, np.nan)).ffill(limit=10).to_numpy()
    for z in P[P.種類 == "高配当株"].itertuples():
        i, j = at(z.日), code[z.銘柄]
        out = Y.record(z.日.year, z.日.month + 3)
        s = min(at(out) if at(out) is not None else len(day) - 1, len(day) - 1)
        have, v = z.量 * float(lim["yen"][i, j]), np.nan_to_num(last[i:s + 1, j])
        worth = have * np.r_[1, np.cumprod(1 + np.nan_to_num((v[1:] + Dv[i + 1:s + 1, j]) / v[:-1] - 1))]
        g = np.diff(worth)
        g[0] -= 2 * float(lim["tick"][i, j]) * have
        for k, y in zip(range(i + 1, s + 1), g):
            put("高配当株", k, y)
    k, u = (4 - V.WIDE[n] - J.DAY) / 3, slice(192, 203)                  # 2026年1月〜11月（2010年1月＝0）
    box = .75 * k
    A = pd.DataFrame(book, columns=["柱", "月", "円"]).pivot_table(index="月", columns="柱", values="円", aggfunc="sum").reindex(range(1, 12)).fillna(0)
    A["暗号資産"], A["金"] = box * q["T"][6, 0, u], box * H["g"][0, u]
    B = pd.DataFrame({"夜の株": L.yen(X[n], n, V.WIDE[n] * R.PUT)[0][204:215], "昼の株": T4.legs(n, V.WIDE[n], H1)["d"][0][204:215], "ドル円": H["b"][0, u], "ユーロドル": H["e"][0, u],
                      "高配当株": np.ravel(S.yields(k, 2.))[204:215], "暗号資産": box * q["T"][0, 0, u], "金": box * H["g"][0, u]}, index=range(1, 12))
    A = A[B.columns]
    A["合計"], B["合計"] = A.sum(1), B.sum(1)
    Q = pd.DataFrame({"紙だけで回した円": A.sum(), "本体の道具の円": B.sum()})
    Q["違い"] = Q.iloc[:, 0] - Q.iloc[:, 1]
    Q["月ごとの連れ動き"] = [np.corrcoef(A[c], B[c])[0, 1] for c in A]
    print("\n2026年1月〜11月の通し稽古（円）\n" + Q.round(2).to_string(), "\n12時30分の値段がなくて買えなかった昼の株", len(note), "件")
    pd.concat({"紙": A, "本体": B}, axis=1).round(0).to_csv(os.path.join(OUT, "rehearsal.csv"))
    f = F[F.形 == "形 N5 週末版"].set_index("暗号資産を見る日")
    x, y = f.loc["毎日"], f.loc["土"]
    drop = [x[c] - y[c] for c in ("厳しい", "窓", "二〇一九年から")]
    legs = Q.違い.drop("合計").abs()
    for no, ok, s in ((1, max(drop) <= .05 and x.一年 - y.一年 <= 3000, "下がり " + "・".join(f"{v:.3f}" for v in drop) + f"、1年 {(x.一年 - y.一年) / 1e4:.2f}万円"),
                      (2, mine == set(b.日付) and not late and all((d.month, d.day) in ((12, 25), (1, 1)) for d in lost), f"ゴトー日の違い{len(mine ^ set(b.日付))}日、時刻の違い{len(late)}日、書かない日{len(lost)}日"),
                      (3, legs.max() <= 10_000 and abs(Q.違い["合計"]) <= 15_000, f"柱のいちばん大きい違い {legs.idxmax()} {legs.max():,.0f}円、合計の違い {Q.違い['合計']:,.0f}円")):
        print("○" if ok else "×", f"線{no}", s)


def why():
    """夜の株の円のちがいを「同じ日に同じ銘柄を買った分」と「どちらかだけが買った分」に分ける"""
    H, H1, dr, X = ready()
    P = pd.read_csv(ARG[12], dtype={"銘柄": str})
    P, day, code = P[P.種類 == "夜の株"], M.DAY.astype("datetime64[D]"), {str(c): i for i, c in enumerate(J.K.CODE if hasattr(J, "K") else np.load(ARG[0])["code"])}
    mine, first = {}, {}
    for z in P.itertuples():
        d = np.datetime64(z.日)
        w = (d.astype(int) + 3) // 7
        for i in np.flatnonzero(((day.astype(int) + 3) // 7 == w) & (day >= d)):
            mine[int(i), code[z.銘柄]] = z.量
    main_ = {}
    for i, e, p in X[5]:
        for j in p:
            main_[int(i), int(j)] = min(np.floor(V.WIDE[5] * R.PUT / 5 / W.YEN[i - 1, j]), 99)
    lo, hi, rows = np.datetime64("2026-01-01"), np.datetime64("2026-12-01"), []
    for (i, j) in sorted(set(mine) | {k for k in main_ if day[k[0]] >= np.datetime64("2026-01-05")}):
        e = int(M.NEXT[i])
        if e >= len(day) or not lo <= day[e] < hi:
            continue
        g = np.nan_to_num(W.N[e, j]) * R.LAST[i, j]
        rows.append((str(day[i]), j, mine.get((i, j), 0) * g, main_.get((i, j), 0) * g, (i, j) in mine, (i, j) in main_))
    T = pd.DataFrame(rows, columns=["買う日", "j", "紙の円", "本体の円", "紙", "本体"])
    T["分け方"] = np.where(T.紙 & T.本体, "同じ銘柄", np.where(T.紙, "紙だけ", "本体だけ"))
    print(T.groupby("分け方").agg(件=("j", "size"), 紙の円=("紙の円", "sum"), 本体の円=("本体の円", "sum")).round(0).to_string())
    T.groupby("分け方").agg(件=("j", "size"), 紙の円=("紙の円", "sum"), 本体の円=("本体の円", "sum")).round(0).to_csv(os.path.join(OUT, "why.csv"))
    a, b = T[T.分け方 == "紙だけ"].紙の円, T[T.分け方 == "本体だけ"].本体の円
    name = np.load(ARG[0])["code"]
    T["銘柄"], T["割合"] = [str(name[j]) for j in T.j], [100 * float(np.nan_to_num(W.N[M.NEXT[int(np.searchsorted(day, np.datetime64(d)))], j])) for d, j in zip(T.買う日, T.j)]
    print(T[T.分け方 != "同じ銘柄"][["買う日", "銘柄", "分け方", "割合", "紙の円", "本体の円"]].round(2).to_string(index=False))
    print("合計", round(T.紙の円.sum()), round(T.本体の円.sum()), "　1件の平均とばらつき：紙だけ", a.mean().round(1), a.std().round(1), "　本体だけ", b.mean().round(1), b.std().round(1), "　差の目安（1標準偏差）", round(float((len(a) * a.var() + len(b) * b.var()) ** .5)), "円")


if __name__ == "__main__":
    dict(coin=coin, line1=line1, check=check, why=why)[CMD]()
