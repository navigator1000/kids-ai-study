#!/usr/bin/env python3
"""第264部：Yahoo の値段にまちがいが混ざった日、注文表はどうなるか。計画書 research/price_error.md

使い方（project から）
  python3 -I -W ignore tools/tr_lab.py run  <値段の置き場（2年）> <夜の式> <昼の式> <書き出す置き場>
  python3 -I -W ignore tools/tr_lab.py real <値段の置き場（長い年）>                                    全取引の一覧（research/audit_n5）と照らす
"""
import glob
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
OUT = os.path.join(HERE, "..", "research", "price_error")
BIG = ["半値", "5倍", "終値0.1倍", "終値10倍", "前の日のまま", "行なし"]
SMALL = ["終値−10%", "終値＋10%", "出来高100倍"]
LISTS = [("夜", "N5"), ("夜", "N"), ("昼", "N5"), ("昼", "N")]
RAW, BAD = {}, {}


def spoil(z, cut, kind):
    """最後の日 cut までに切り詰め（後の分割は無かったことにする）、最後の行を kind のとおりにこわす"""
    t, v, d, p = z["t"], z["v"], z["d"], z["p"]
    fac = np.prod(p[p[:, 0] > cut, 1]) if len(p) else 1.
    k = t <= cut
    t, v = t[k], v[:, k].copy()
    v[:4] *= fac
    v[4] /= fac
    d, p = d[d[:, 0] <= cut].copy(), p[p[:, 0] <= cut]
    d[:, 1] *= fac
    if kind and len(t) > 1 and t[-1] == cut:
        x = v[:, -1]
        if kind == "半値":
            x[:4] *= .5
            x[4] *= 2
        elif kind == "5倍":
            x[:4] *= 5
            x[4] /= 5
        elif kind == "終値0.1倍":
            x[3] *= .1
        elif kind == "終値10倍":
            x[3] *= 10
        elif kind == "前の日のまま":
            v[:, -1] = v[:, -2]
        elif kind == "行なし":
            v[:, -1] = np.nan
        elif kind == "終値−10%":
            x[3] *= .9
        elif kind == "終値＋10%":
            x[3] *= 1.1
        elif kind == "出来高100倍":
            x[4] *= 100
    return dict(t=t, v=v, d=d, p=p, kind=z["kind"], name=z["name"])


def sheet(cut, new, kind):
    """こわした値段で道具を読み込み、見張りなし・ありの一覧を返す。1つのプロセスで1回だけ呼ぶ"""
    real, box = np.load, os.path.abspath(ARG[0])
    bad = set(BAD.get(cut, [])) if kind != "なし" else set()

    def load(p, *a, **k):
        c = os.path.basename(str(p))[:4]
        return spoil(RAW[c], cut, kind if c in bad else None) if os.path.dirname(os.path.abspath(str(p))) == box else real(p, *a, **k)
    np.load = load
    sys.argv = ["x", "day", ARG[0], ARG[1], ARG[2], "none", new, "N5", "none"]
    import form_sheet as F
    F.load()
    F.ZN, F.ZD = real(ARG[1]), real(ARG[2])
    last = int(F.C.business[-1])
    assert F.C.day[last] == cut, (cut, F.C.date[last])
    F.J.last_same(last, new)
    rows = []
    for g in (False, True):
        F.GUARD = g
        for w, f in LISTS:
            for r, (t, c, q, y) in enumerate(F.nights(last, f) if w == "夜" else F.noons(last, f)):
                if t != "控え":
                    rows.append(dict(日=str(F.C.date[last]), 次の日=new, こわし方=kind, 見張り=g, 一覧=w + f, 順位=r + 1, 銘柄=c, 株数=q, 目安=y, こわした=c in bad))
    j, k = F.D.circle(last)
    pool = sorted({F.C.code[x] for x in F.E.circle(last + 1)} | {F.C.code[x] for x in j[k == 0]})
    return pd.DataFrame(rows), pool


def one(a):
    return a, *sheet(*a)


def truth(_):
    """全部の値段で読み込んだ時の、本当の値段と成績"""
    sys.argv = ["x", "day", ARG[0], ARG[1], ARG[2], "none", "2026-12-28", "N5", "none"]
    import form_sheet as F
    F.load()
    C = F.C
    return dict(date=C.date.astype(str), code=C.code, night=C.night, noon=C.noon, yen=C.yen, later=C.later, business=C.business)


def run():
    for f in glob.glob(os.path.join(ARG[0], "*.npz")):
        RAW[os.path.basename(f)[:4]] = dict(np.load(f))
    many = pd.Series(np.concatenate([z["t"][z["v"][4] > 0] for z in RAW.values()])).value_counts()
    day = np.sort(many.index[many > 1500].to_numpy())
    rng, cuts = np.random.default_rng(264), []
    for m in range(1, 13):
        u = [i for i, d in enumerate(day[:-3]) if str(np.datetime64(int(d), "D"))[:7] == f"2026-{m:02d}"]
        cuts.append(int(rng.choice(u)))
    cuts = [(int(day[i]), str(np.datetime64(int(day[i + 1]), "D"))) for i in cuts]
    print("最後の日", [str(np.datetime64(c, "D")) for c, _ in cuts], f"{time.time() - T0:.0f}秒", flush=True)
    os.makedirs(ARG[3], exist_ok=True)
    fork = mp.get_context("fork")
    with fork.Pool(1, maxtasksperchild=1) as p:
        W = p.map(truth, [0])[0]
    out = []
    with fork.Pool(3, maxtasksperchild=1) as p:
        for (c, _, _), T, pool in p.imap_unordered(one, [(c, n, "なし") for c, n in cuts], 1):
            BAD[c] = sorted(np.random.default_rng(c).choice(pool, len(pool) // 10, replace=False))
            out.append(T)
    print("こわさない12日", f"{time.time() - T0:.0f}秒　1日にこわす銘柄", [len(BAD[c]) for c, _ in cuts], flush=True)
    with fork.Pool(3, maxtasksperchild=1) as p:                          # BAD が決まってから分かれるので、子にも同じ表が渡る
        out += [T for _, T, _ in p.imap_unordered(one, [(c, n, k) for k in BIG + SMALL for c, n in cuts], 1)]
    T = pd.concat(out, ignore_index=True)
    at, col = {d: i for i, d in enumerate(W["date"])}, {c: j for j, c in enumerate(W["code"])}
    T["本当の値段"] = [W["yen"][at[d], col[c]] for d, c in zip(T.日, T.銘柄)]
    g = [(W["night"][W["later"][at[d]], col[c]] if w[0] == "夜" else W["noon"][at[d], col[c]]) if at[d] in W["later"] else np.nan for d, c, w in zip(T.次の日, T.銘柄, T.一覧)]
    T["成績"] = np.nan_to_num(g)
    T["円"] = T.株数 * T.本当の値段 * T.成績
    T.to_csv(os.path.join(ARG[3], "lists.csv"), index=False)
    n = sum(len(b) for b in BAD.values())
    os.makedirs(OUT, exist_ok=True)
    R = T.groupby(["こわし方", "見張り", "一覧"], sort=False).agg(こわした銘柄=("こわした", "sum"), 使ったお金の比=("目安", "size"), 円=("円", "sum")).reset_index()
    base = T[(T.こわし方 == "なし") & ~T.見張り].groupby("一覧").円.sum()
    R["使ったお金の比"] = [(q.株数 * q.本当の値段).sum() / (q.株数 * q.目安).sum() for _, q in T.groupby(["こわし方", "見張り", "一覧"], sort=False)]
    R["1件あたりの損"] = [(base[w] - y) / n for w, y in zip(R.一覧, R.円)]
    R["入る割合%"] = 100 * R.こわした銘柄 / n
    R.round(3).to_csv(os.path.join(OUT, "inject.csv"), index=False)
    print("こわした銘柄の延べ数", n)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    b = R[R.見張り & R.こわし方.isin(BIG)].こわした銘柄.sum()
    s = R[R.見張り & R.こわし方.isin(SMALL) & R.一覧.isin(["夜N5", "昼N5"])]
    print("線1", "○" if b == 0 else "×", "大きなまちがいで一覧に入った件数", b)
    w = s.groupby("こわし方")["1件あたりの損"].sum()
    print("線3", "○" if w.max() <= 500 else "×", "小さなまちがい1件の平均の損（夜5＋昼5）", w.round(1).to_dict())
    a = T[(T.こわし方 == "なし")]
    print("こわさない日の一覧は、見張りの有る無しで同じか", all((a[~a.見張り & (a.一覧 == w)].銘柄.to_numpy() == a[a.見張り & (a.一覧 == w)].銘柄.to_numpy()).all() for w in a.一覧.unique()))
    print(f"{time.time() - T0:.0f}秒")


def real():
    """形 N5 夕方版の全取引に、見張りと「1割以上ちがったら買わない」を当てる"""
    from form_d_list import strange
    sys.argv = ["x", "table", "none", "none", "none"]
    T = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(HERE, "..", "research", "audit_n5", "trades_20*.csv")))])
    T = T[T.種類.isin(["夜の株", "昼の株"]) & (T.買った日 >= "2019")].copy()
    T["銘柄"] = T.銘柄.astype(str).str[:4]
    Z = {c: dict(np.load(os.path.join(ARG[0], c + ".npz"))) for c in T.銘柄.unique()}
    many = pd.Series(np.concatenate([z["t"] for z in Z.values()])).value_counts()
    day = np.sort(many.index[many > .5 * many.max()].to_numpy())
    S = {c: strange(z["t"], z["v"], z["p"]) for c, z in Z.items()}
    num = lambda s: int(np.datetime64(s).astype("datetime64[D]").astype(int))      # noqa: E731
    why, gap = [], []
    for c, b in zip(T.銘柄, T.買った日):
        z, d = Z[c], num(b)
        u = day[max(0, np.searchsorted(day, d) - 3):np.searchsorted(day, d)]     # 注文表の最後の日と、その前の2日
        k = np.isin(z["t"], u)
        why.append(int(S[c][k].max()) if k.any() else 0)
        i, r = np.searchsorted(z["t"], d), z["p"][z["p"][:, 0] == d, 1]
        gap.append((z["v"][:, i], z["v"][3, i - 1] * (r[0] if len(r) else 1.)) if i < len(z["t"]) and z["t"][i] == d and i else (np.full(5, np.nan), np.nan))
    T["見張り"] = why
    x, y = np.array([g[0] for g in gap]), np.array([g[1] for g in gap])  # y：紙に書いた目安（買う日に分割があれば、分割の前の値段）
    T["寄りのずれ"], T["引けのずれ"] = x[:, 0] / y - 1, x[:, 3] / y - 1
    all_ = T.円.sum()
    a = T[T.見張り > 0]
    print("全取引", len(T), "円", round(all_), "　見張りが外す取引", len(a), f"{100 * len(a) / len(T):.2f}%", "わけ", a.見張り.value_counts().to_dict(), "その円", round(a.円.sum()), f"{100 * a.円.sum() / all_:.2f}%")
    print(a[["種類", "銘柄", "買った日", "買値", "売値", "円", "見張り"]].head(30).to_string(index=False))
    ok2 = len(a) <= .005 * len(T) and abs(a.円.sum()) <= .01 * all_
    print("線2", "○" if ok2 else "×")
    rows = []
    for lim in (.05, .07, .10, .15, .20):
        for name, m in (("夜の株：引けで1割（いちばん厳しく見た時）", (T.種類 == "夜の株") & (T.引けのずれ.abs() >= lim)), ("夜の株：朝の寄りで1割", (T.種類 == "夜の株") & (T.寄りのずれ.abs() >= lim)),
                        ("昼の株：朝の寄りで1割", (T.種類 == "昼の株") & (T.寄りのずれ.abs() >= lim))):
            q = T[m]
            rows.append(dict(ずれ=lim, 見る値段=name.replace("1割", ""), 件数=len(q), 割合=100 * len(q) / (T.種類 == name[:3]).sum(), 円=q.円.sum(), もうけの割合=100 * q.円.sum() / all_))
    R = pd.DataFrame(rows)
    R.round(3).to_csv(os.path.join(OUT, "screen.csv"), index=False)
    T.assign(寄りのずれ=T.寄りのずれ.round(4), 引けのずれ=T.引けのずれ.round(4))[T.見張り > 0].to_csv(os.path.join(OUT, "guard_real.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    q = R[(R.ずれ == .10)]
    n, y4 = q.件数.iloc[[0, 2]].sum(), q.円.iloc[[0, 2]].sum()
    print("線4", "○" if n <= .01 * len(T) and y4 <= .01 * all_ else "×", "1割の決まりで外れる取引", n, f"{100 * n / len(T):.2f}%", "その円", round(y4), f"{100 * y4 / all_:.2f}%", f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(run=run, real=real)[CMD]()
