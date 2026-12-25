#!/usr/bin/env python3
"""夕方版（形 N・N5・D・D5）の「次の営業日に買う銘柄」を、前の日の夕方に1回で作る（第219・220部、2026-12-25）。夜の株も昼の株も、この1回で足りる。

必要なもの：research/form_d_start/model_<年>.npz（夜の式）、research/form_j_start/model_day_<年>.npz（昼の式）。どちらも2026年のまま使い続けてよい（第197部）。
使い方（引けの後、15時50分ごろより後から翌朝7時までに）
  python3 -I -W ignore project/tools/form_d_list.py get <新しい値段の置き場>                                    （約1分）
  python3 -I -W ignore project/tools/form_e_list.py <値段の置き場> <夜の式> <昼の式> <次の営業日 2026-12-28> [<何日前から>] [<書き出す csv>]
決まり（research/evening_list.md）
  夜の株：点数 L の直前2営業日の平均（5銘柄の形）・3営業日の平均（10銘柄の形）が高い順。引けで買い、翌朝の寄りで売る。朝に寄らなかった銘柄は買わない
  昼の株：点数 H が高い順。12時30分（後場の始値）で買い、その日の引けで売る。形 N・N5 だけ
週末版（research/weekly_calc.md、第226部）：週の最後の営業日の引けの後に1回だけ動かし、次の週のあいだ同じ銘柄・同じ株数で使う
  「配当の月」は、直前の1年に配当の権利が落ちた月。週末版の10銘柄の形は、その月の権利付き最終日だけ、その銘柄を休む
  「控え」は、朝に売った銘柄を同じ日に買い直せない会社の時に、きのう買った銘柄の代わりに上から使う
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1:]
sys.path.insert(0, HERE)
sys.argv = ["x", "list"]
from form_d_list import fresh, trees                                            # noqa: E402
sys.argv = ["x", "table", ARG[0], "none", "none"]
import recount_learn as L                                                # noqa: E402
C = L.C
DAYS = {5: 2, 10: 3}                                                     # 点数を平均する営業日
NIGHT = {10: ("N・D", 295_312), 5: ("N5・D5", 253_125)}                  # 夜の株の形と、使うお金（円）
NOON = {10: ("N", 210_938), 5: ("N5", 210_938)}                          # 昼の株の形と、使うお金（円）


def pos(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable") / len(v)


def circle(e):
    """e−1 行目の引けまでで決める、e の日の夜の株の範囲（recount_mix.group から「けさ寄った」の条件だけを外したもの）"""
    enough = (np.isfinite(C.night[e - 240:e]).sum(0) >= 200) & (np.isfinite(C.noon[e - 240:e]).sum(0) >= 200)
    v = C.turn[e - 60:e]
    k = np.isfinite(v).sum(0)
    size = np.where(enough & (k >= 50), np.nansum(v, 0) / np.maximum(k, 1), -1)
    line = np.argsort(-size, kind="stable")[:4500]
    t = np.nan_to_num(C.tick[e - 1])
    line = np.array([j for j in line if size[j] > 0 and 0 < t[j] <= .01][500:2000])
    return line[(t[line] <= .001 * (1 + 1e-6)) & (np.nan_to_num(C.yen[e - 1, line], nan=1e9) <= 16_875)]


def scores(days, model):
    s = np.full((len(days), len(C.code)), np.nan)
    for r, i in enumerate(days):
        j = C.group(i)
        X = L.numbers(i, j)[0].astype(np.float32)
        s[r, j] = (pos(X @ model["w"]) + pos(trees(model, X))) / 2
    return s


def months(code, day):
    """直前の1年（370日）に、配当の権利が落ちた月"""
    d, n = np.load(os.path.join(ARG[0], code + ".npz"))["d"], int(np.datetime64(str(day)).astype("datetime64[D]").astype(int))
    return "・".join(f"{np.datetime64(v, 'D').astype(object).month}月" for v in sorted(int(v) for v, y in d if n - 370 < v <= n and y > 0)) if len(d) else ""


def row(kind, form, day, r, c, last, put, n, g, pay):
    q = int(min(put / n // C.yen[last, c], 99))
    made = float(g) * float(pay) * q                                     # 値段の行が欠けた日は欠けのままにする
    return dict(種類=kind, 形=form, 買う日=day, 順位=r + 1, 銘柄=C.code[c], 会社=C.stock[C.code[c]][0][:30], 株数=q, 前の日の終値=round(float(C.yen[last, c]), 1), 成績=round(100 * float(g), 3) if np.isfinite(g) else np.nan, 円=round(made) if np.isfinite(made) else np.nan)


def main():
    z, zd = np.load(ARG[1]), np.load(ARG[2])
    back, out = int(ARG[4]) if len(ARG) > 4 else 0, []
    day = [int(b) for b in C.business]
    fresh(C, ARG[3])
    use = day[-(back + max(DAYS.values())):]
    s, at = scores(use, z), {i: k for k, i in enumerate(use)}
    for last in day[-1 - back:]:
        k, new = at[last], C.later.get(last)                             # new：買う日の行（まだ来ていなければ None）
        name = str(C.date[new]) if new is not None else ARG[3]
        P = circle(last + 1)
        for n, (form, put) in NIGHT.items():
            v = s[max(0, k + 1 - DAYS[n]):k + 1][:, P]
            c = np.isfinite(v).sum(0)
            v = np.where(c > 0, np.nansum(v, 0) / np.maximum(c, 1), np.nan)
            for r, j in enumerate(P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")[:2 * n if new is None else n]]):
                sell = C.later.get(new) if new is not None else None
                g = C.night[sell, j] if sell is not None and np.isfinite(C.night[new, j]) else np.nan
                out.append(row("夜の株" if r < n else "控え", form, name, r, j, last, put, n, g, C.held[new, j] if new is not None else np.nan))
    sys.argv = ["x", ARG[0], ARG[2], ARG[3]]
    import form_j_list as J                                              # 昼の株（36の数字と範囲は recount_day.py）
    D = J.L
    J.last_same(day[-1], ARG[3])
    for last in day[-1 - back:]:
        j, kind = D.circle(last)
        X, k, new = D.numbers(last, j)[0].astype(np.float32), np.flatnonzero(kind == 0), C.later.get(last)
        o = k[np.argsort(-(pos((X @ zd["w"])[k]) + pos(trees(zd, X)[k])), kind="stable")[:10]]
        for n, (form, put) in NOON.items():
            for r, c in enumerate(j[o[:n]]):
                g = J.C.noon[new, c] if new is not None else np.nan
                out.append(row("昼の株", form, str(C.date[new]) if new is not None else ARG[3], r, c, last, put, n, g, C.yen[last, c] * D.OP[new, c] / D.CL[last, c] if new is not None else np.nan))
    T = pd.DataFrame(out)
    for (kind, form), g in T[T.買う日 == ARG[3]].groupby(["種類", "形"], sort=False):
        how = {"夜の株": "引けで買い、翌朝の寄りで売る", "控え": "夜の株のうち、買えない銘柄がある時だけ上から使う", "昼の株": "12時30分に買い、その日の引けで売る"}[kind]
        g = g.assign(配当の月=[months(c, C.date[day[-1]]) for c in g.銘柄]) if kind != "昼の株" else g
        print(f"\n{ARG[3]} の{kind}（形 {form} 夕方版、{how}）　使うお金 約{(g.株数 * g.前の日の終値).sum():,.0f}円\n" + g[["順位", "銘柄", "会社", "株数", "前の日の終値"] + ["配当の月"] * (kind != "昼の株")].to_string(index=False))
    if back:
        print("\n前の日まで（円。夜の株は買った日ごと。昼の株は寄りで買った時の数字で、12時30分とは少しちがう）\n" + T[T.円.notna()].groupby(["買う日", "種類", "形"]).円.sum().unstack([1, 2]).to_string())
    if len(ARG) > 5:
        T.to_csv(ARG[5], index=False)
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    main()
