#!/usr/bin/env python3
"""形 N5 夕方版の全取引を1行ずつ書き出し（監査用）、一覧だけで足し直す（第256部、2026-12-27）。計画書 research/audit_n5.md。

使い方
  python3 -I -W ignore project/tools/ti_lab.py make  <値段の置き場> <第251部の一覧の置き場> <株の時間足> <ドル円の1分足> <ユーロドルの1時間足> <Yahoo の日足> <ドル円の1時間足 古い> <同 新しい>
  python3 -I -W ignore project/tools/ti_lab.py check                     一覧（research/audit_n5/）と、比べる相手の表だけを読む。値段のデータは要らない
"""
import csv
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "audit_n5")
# 会社の分割や、株主への新しい株の割り当てで、Yahoo が半端な倍率で割り直している銘柄と、その最後の日。値段どうしの比は正しいが、その日の画面の値段とは倍率がちがう（わけは audit_n5.md）
HIDDEN = {"6676": "2024-09-26", "3409": "2020-09-28", "7172": "2024-01-12"}
COL = ["種類", "銘柄", "買った日", "買った時", "買値", "売った日", "売った時", "売値", "量", "分割", "配当", "費用", "円", "わけ"]


def make():
    import numpy as np
    import pandas as pd
    sys.argv = ["x", "run", *ARG, "none"]
    import tc_lab as T
    F = T.sheet()
    os.makedirs(OUT, exist_ok=True)
    iso = lambda x: str(np.datetime64(int(x), "D"))                      # noqa: E731
    A = pd.concat([pd.read_csv(f, dtype=dict(銘柄=str)) for f in sorted(glob.glob(os.path.join(ARG[1], "daily_N5_*.csv")))], ignore_index=True)
    rows, H, grid, RAW = [], {}, [], {}

    def note(kind, code, B, k, px, raw):
        if code not in RAW:
            RAW[code] = np.load(os.path.join(ARG[0], f"{code}.npz"))["v"]
        grid.append((kind, iso(B["t"][k]), code, raw, RAW[code][2, k] * B["f"][k], RAW[code][1, k] * B["f"][k]))

    for b, code, q in A[A.種類 == "夜の株"][["日", "銘柄", "量"]].values.tolist():
        B = T.book(code)
        i = B["at"].get(T.NUM(T.D(b)))
        if i is None or not np.isfinite(B["o"][i]) or not np.isfinite(B["c"][i]):
            rows.append(["夜の株", code, b, "引け", "", b, "", "", q, 1, 0, 0, 0, "朝に寄らず"])
        elif B["up"][i]:
            rows.append(["夜の株", code, b, "引け", "", b, "", "", q, 1, 0, 0, 0, "ストップ高で買えず"])
        else:
            r, k = T.later(B, i)
            if k is None:                                                # 値段の記録がまだない（いちばん新しい晩）
                rows.append(["夜の株", code, b, "引け", "", b, "", "", q, 1, 0, 0, 0, "まだ売れていない"])
                continue
            f = B["f"][i]
            sell, sp, dv = round(B["o"][k] * B["f"][k], 2), f / B["f"][k], B["d"][i + 1:k + 1].sum() * f
            why = "" if k == i + 1 else "次の朝に寄らず"
            if r == 0 and abs(sell * sp + dv - B["y"][i]) > .005:
                why = "値段の記録がおかしいので0円"
            rows.append(["夜の株", code, b, "引け", B["y"][i], iso(B["t"][k]), "寄り", sell, q, round(sp, 6), round(dv, 4), 0, q * B["y"][i] * r, why])
            note("買い（終値）", code, B, i, None, B["y"][i])
            note("売り（始値）", code, B, k, None, sell)
    for b, code, q in A[A.種類 == "昼の株"][["日", "銘柄", "量"]].values.tolist():
        B, d = T.book(code), T.D(b)
        i = B["at"].get(T.NUM(d))
        late = d >= T.NOON
        if i is None or not np.isfinite(B["o"][i]) or not np.isfinite(B["c"][i]):
            rows.append(["昼の株", code, b, "12時30分" if late else "寄り", "", b, "", "", q, 1, 0, 0, 0, "売買なし"])
            continue
        px = B["o"][i]
        if late:
            if code not in H:
                p, H[code] = os.path.join(ARG[2], f"{code}.npz"), {}
                if os.path.exists(p):
                    h = np.load(p)
                    k = (h["o"] > 0) & (h["t"] % 86400 >= 43200) & (h["t"] % 86400 < 46800)
                    H[code] = dict(zip((h["t"][k] // 86400).tolist(), h["o"][k].tolist()))
            px = H[code].get(T.NUM(d), np.nan)
            if not abs(px / B["o"][i] - 1) <= .3:
                rows.append(["昼の株", code, b, "12時30分", "", b, "", "", q, 1, 0, 0, 0, "12時30分の値段なし"])
                continue
        f, r, s, when, sell, sp, dv, why = B["f"][i], B["c"][i] / px - 1, b, "引け", B["y"][i], 1., 0., ""
        if B["dn"][i]:
            r2, k = T.later(B, i)
            r, s, when, why = (1 + r) * (1 + r2) - 1, iso(B["t"][k]), "寄り", "ストップ安で次の朝に売る"
            sell, sp, dv = round(B["o"][k] * B["f"][k], 2), f / B["f"][k], B["d"][i + 1:k + 1].sum() * f
        rows.append(["昼の株", code, b, "12時30分" if late else "寄り", round(px * f, 2), s, when, sell, q, round(sp, 6), round(dv, 4), 0, q * px * f * r, why])
        note("昼の買い（12時30分）" if late else "昼の買い（始値）", code, B, i, None, round(px * f, 2))
    # 高配当株：権利付き最終日の次の営業日の引けで買い、3か月後の権利付き最終日の引けで売る（往復2ティックの費用を見込む）
    P = pd.read_csv(os.path.join(ARG[1], "pay.csv"), dtype=dict(銘柄=str))
    nx = lambda d: F.before(d + F.DAY1 * next(n for n in range(1, 15) if F.opened(d + F.DAY1 * n)))      # noqa: E731
    for r0, code, q in P[["権利付き最終日", "銘柄", "量"]].values.tolist():
        B, b, e = T.book(code), nx(T.D(r0)), F.record(T.D(r0).year, T.D(r0).month + 3)
        i, k = (int(np.searchsorted(B["t"], T.NUM(x))) for x in (b, e))
        k = min(k, len(B["t"]) - 1)
        c = pd.Series(B["c"]).ffill().to_numpy()
        # 年をまたぐ分は、年の最後の営業日の終値で区切る（記録のほうが、毎日の値段で年ごとに分けてあるため）
        end = [int(np.searchsorted(B["t"], T.NUM(T.D(x)), side="right")) - 1 for x in [f"{y}-12-31" for y in range(2018, 2026)] + ["2026-11-30"]]
        cut = [i, *[x for x in end if i < x < k], k]
        for x, y in zip(cut, cut[1:]):
            n, dv, fee = q * B["f"][i] / B["f"][x], B["d"][x + 1:y + 1].sum() * B["f"][x], (B["tk"][i] if x == i else 0) + (B["tk"][k] if y == k else 0)
            why = "・".join([w for w, on in (("前の区切りからの続き", x != i), ("年末などの区切り（売っていない）", y != k), ("まだ持っている", y == k and iso(B["t"][k]) != str(e))) if on])
            rows.append(["高配当株", code, iso(B["t"][x]), "引け", round(c[x] * B["f"][x], 2), iso(B["t"][y]), "引け", round(c[y] * B["f"][y], 2), round(n, 4), round(B["f"][x] / B["f"][y], 6), round(dv, 4), q * fee, n * (B["f"][x] * (c[y] - c[x]) + dv) - q * fee, why])
    # 為替（売りから入るので、「売った日」の値段が先、「買った日」の値段が後）
    sys.argv = ["x", ARG[3], ARG[3], ARG[4], ARG[4], ARG[5], ARG[6], ARG[7], "none", "none", "none"]
    import recount_home as R
    R.MONTHS = [(y, m) for y, m in R.MONTHS if y >= 2019]
    R.MI = {k: i for i, k in enumerate(R.MONTHS)}
    for name, unit, pip, U in (("ドル円", 30_000, 1., R.after_fix()), ("ユーロドル", 10_000, 161.53, R.euro())):
        for d, t, a, b, p, yen, why in U:
            if str(d) >= "2019-01-01":
                back = "10:20" if name == "ドル円" else f"{int(t[:2]) + 2}:00"
                rows.append([name, "", str(d), back, round(b, 5), str(d), t, round(a, 5), unit, 1, 0, round((a - b) * unit * pip - yen, 1), yen, why])
    g = R.hold("GLD", R.month_fx())
    with open(os.path.join(OUT, "gold.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["月", "上がり下がり", "持っているお金", "円"])
        w.writerows([f"{y}-{m:02d}", round(g[y, m], 6), F.FORM["N5"][3], round(g[y, m] * F.FORM["N5"][3], 1)] for y, m in R.MONTHS)
    X = pd.DataFrame(rows, columns=COL)
    X["円"] = X["円"].astype(float).round(1)
    X["費用"] = X["費用"].astype(float).round(2)
    odd = [str(b) <= HIDDEN.get(c, "") for c, b in zip(X.銘柄, X.買った日)]
    X.loc[odd, "わけ"] = [("・" + w if w else "").join(["値段は割り直した後のもの（画面の値段とは倍率がちがう）", ""]) for w in X.loc[odd, "わけ"]]
    X = X.sort_values(["買った日", "種類", "銘柄"], kind="stable")
    for y, u in X.groupby(X["買った日"].str[:4]):
        u.to_csv(os.path.join(OUT, f"trades_{y}.csv"), index=False)
    ok = X[X.種類.isin(["夜の株", "昼の株"]) & (X.買値 != "") & ~X.わけ.str.startswith("値段は")]
    ok.iloc[np.sort(np.random.default_rng(256).permutation(len(ok))[:30])].to_csv(os.path.join(OUT, "sample.csv"), index=False)
    print(X.groupby("種類").size().to_dict(), "　書き出した行", len(X))
    # 値段の質：刻み・その日の値動きの中・穴埋め
    G = pd.DataFrame(grid, columns=["種類", "日", "銘柄", "値段", "安値", "高値"])
    G["年"] = G.日.str[:4]
    p = G.値段.to_numpy(float)
    on = lambda st: np.abs(p / st - np.round(p / st)) * st < .011        # noqa: E731
    old = np.select([p <= 3000, p <= 5000, p <= 30000, p <= 50000, p <= 300000], [1, 5, 10, 50, 100], 1000)
    fine = np.select([p <= 1000, p <= 3000, p <= 10000, p <= 30000], [.1, .5, 1, 5], 10)
    G["刻み"] = on(old) | ((G.日 >= "2023-06-05").to_numpy() & on(fine))
    G["ふつうの刻み"] = on(old)
    G["中"] = (p >= G.安値 - .011) & (p <= G.高値 + .011)
    G["端"] = (np.abs(p - G.安値) < .011) | (np.abs(p - G.高値) < .011)  # 後から足した確かめ：本当の始値なら、その日の高値か安値と同じになることが多い
    Q = G.groupby(["種類", "年"]).agg(件=("値段", "size"), 刻み=("刻み", "mean"), ふつうの刻み=("ふつうの刻み", "mean"), 中=("中", "mean"), 高値か安値と同じ=("端", "mean")).reset_index()
    N = X[(X.種類 == "夜の株") & (X.買値 != "")]
    same = (N.売値.astype(float) == N.買値.astype(float)).groupby(N["買った日"].str[:4]).mean()
    Q = Q.merge(same.rename("始値が前日終値と同じ").reset_index().rename(columns={"買った日": "年"}), on="年")
    Q.round(5).to_csv(os.path.join(OUT, "quality.csv"), index=False)
    print(Q.round(4).to_string(index=False))
    G[~G.刻み | ~G.中].round(3).to_csv(os.path.join(OUT, "odd.csv"), index=False)
    print("刻みに乗らない・値動きの外の行：", (~G.刻み).sum(), (~G.中).sum())


def check():
    """一覧だけを読んで足し直す。ここでは numpy も値段のデータも使わない"""
    got, bad = {}, 0
    for f in sorted(glob.glob(os.path.join(OUT, "trades_*.csv"))):
        for r in csv.DictReader(open(f)):
            if not r["買値"]:
                continue
            a, s, q, sp, dv, fee = (float(r[k]) for k in ("買値", "売値", "量", "分割", "配当", "費用"))
            unit = 161.53 if r["種類"] == "ユーロドル" else 1.
            yen = (s * sp + dv - a) * q * unit - fee
            if r["わけ"].startswith("値段の記録"):
                yen = 0.
            bad += abs(yen - float(r["円"])) > 1 + .01 * q
            if "2019-01-01" <= r["売った日"] <= "2026-11-30":             # 記録は2026年11月まで
                got[r["種類"], r["売った日"][:4]] = got.get((r["種類"], r["売った日"][:4]), 0) + yen
    for r in csv.DictReader(open(os.path.join(OUT, "gold.csv"))):
        got["金", r["月"][:4]] = got.get(("金", r["月"][:4]), 0) + float(r["上がり下がり"]) * float(r["持っているお金"])
    print("1行ごとの円が、書いてある円と違う行：", bad)
    worst = 0
    for r in csv.DictReader(open(os.path.join(HERE, "..", "research", "eight_years", "years.csv"))):
        if r["版"] != "夕方版":
            continue
        out = []
        for k in ("夜の株", "昼の株", "ドル円", "ユーロドル", "高配当株", "金"):
            v = got.get((k, r["年"]), 0)
            gap = v - float(r[k]) * 1e4
            worst = max(worst, abs(gap))
            out.append(f"{k} {v:,.0f}（差{gap:+,.0f}）")
        print(r["年"], "　".join(out))
    print("48マスのいちばん大きい差（円）：", round(worst, 1))


if __name__ == "__main__":
    dict(make=make, check=check)[CMD]()
