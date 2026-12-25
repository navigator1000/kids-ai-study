#!/usr/bin/env python3
"""形 R・R1・D5R の「きょう引けで買う不動産投信」を、何もない所から作る（第210部、2026-12-25）。計画書 research/form_r_start.md。

使い方
  python3 -I -W ignore project/tools/form_r_list.py get  <値段の置き場>                      朝9時20分より後（始値が要る）。60銘柄で数秒
  python3 -I -W ignore project/tools/form_r_list.py list <値段の置き場> [<何日前から>] [<書き出す csv>]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, ARG = sys.argv[1], sys.argv[2:]
DATA = os.path.join(HERE, "..", "research", "form_r_start")
BUDGET, FLOOR = 168_750, 50_000_000                                      # 1銘柄の予算、60日の売買代金の下限


def get():
    from concurrent.futures import ThreadPoolExecutor
    sys.argv = ["x", "get"]
    import form_d_list as D
    os.makedirs(ARG[0], exist_ok=True)
    u = open(os.path.join(DATA, "codes.txt")).read().split()
    with ThreadPoolExecutor(6) as p:
        print("取れた銘柄", sum(p.map(D.one, [(c, ARG[0], "2") for c in u])), "／", len(u))


def mean(a, k, n):
    """k 行目までの n 行の平均（7割より欠けていたら無し）"""
    b = a[max(k - n + 1, 0):k + 1]
    m = np.isfinite(b).sum(0)
    return np.where(m >= int(n * .7), np.nansum(b, 0) / np.maximum(m, 1), np.nan)


def spread(a, k, n):
    b = a[max(k - n + 1, 0):k + 1]
    m = np.isfinite(b).sum(0)
    return np.where(m >= int(n * .7), np.sqrt(np.nansum((b - np.nansum(b, 0) / np.maximum(m, 1)) ** 2, 0) / np.maximum(m - 1, 1)), np.nan)


def rank(v):
    ok, out = np.isfinite(v), np.zeros(len(v))
    if ok.sum() > 8:
        x = v[ok]
        r = np.array([(x < a).sum() + ((x == a).sum() + 1) / 2 for a in x])
        out[ok] = (r - r.mean()) / max(r.std(ddof=1), 1e-9)
    return out


def table(d):
    codes = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz"))
    B = [{k: z[k] for k in ("t", "v", "d", "p", "name")} for z in (np.load(os.path.join(d, c + ".npz")) for c in codes)]
    n = {}
    for b in B:
        for t in b["t"][b["v"][4] > 0]:
            n[int(t)] = n.get(int(t), 0) + 1
    days = sorted(t for t, q in n.items() if q >= len(codes) / 3)
    at = {t: k for k, t in enumerate(days)}
    N, X, M, P, O = (np.full((len(days), len(codes)), np.nan) for _ in range(5))
    for c, b in enumerate(B):
        last, pay = None, {}
        for t, y in b["d"]:
            pay[int(t)] = pay.get(int(t), 0.) + float(y)
        for t, o, _, _, e, q in zip(b["t"], *b["v"]):
            t = int(t)
            if t not in at or not (o > 0 and e > 0 and q > 0):
                continue
            k, f = at[t], np.prod([r for a, r in b["p"] if t < a])
            if last and k - last[0] <= 10:
                g = (o + (pay.get(t, 0.) if pay.get(t, 0.) <= .1 * last[1] else 0.)) / last[1] - 1
                N[k, c] = g if -.4 <= g <= .2 else np.nan
            X[k, c], M[k, c], P[k, c], O[k, c] = e / o - 1, e * q, e * f, o * f
            last = (k, e)
    return codes, [str(b["name"]) for b in B], np.array(days, "datetime64[D]"), N, X, M, P, O


def order(k, N, X, M, P):
    """k 行目の日（始値が付いた後）の、点数の高い順。前の日までの数字と今朝の窓だけを使う"""
    w, y, F, C = json.load(open(os.path.join(HERE, "..", "research", "night_mix", "weights.json")))["w"], k - 1, np.nan_to_num(M), (1 + N) * (1 + X) - 1
    m60 = mean(F, y, 60)
    c = np.flatnonzero((np.nan_to_num(m60) >= 1e7) & np.isfinite(N[k]) & (np.nan_to_num(P[y]) > 0))
    sn = spread(N, y, 240)
    look = [N[k], mean(N, y, 5), mean(N, y, 20), mean(N, y, 60), mean(N, y, 240), mean(N, y, 240) / sn, mean(X, y, 5), mean(X, y, 20), mean(X, y, 240), X[y], mean(C, y, 20), mean(C, y, 240), np.log(mean(F, y, 5) / m60), np.log(np.maximum(m60, 1)), sn, spread(X, y, 60), np.log(P[y])]
    s = sum(a * rank(v[c]) for a, v in zip(w, look))
    o = np.argsort(-s, kind="stable")
    return [(int(c[a]), float(s[a])) for a in o if m60[c[a]] >= FLOOR and P[y, c[a]] <= BUDGET]


def listing():
    codes, names, days, N, X, M, P, O = table(ARG[0])
    back, out = int(ARG[1]) if len(ARG) > 1 else 0, []
    for k in range(len(days) - 1 - back, len(days)):
        L = order(k, N, X, M, P)
        print(f"\n■ {days[k]} の引けで買い、次の営業日の寄りで売る（候補 {len(L)} 銘柄）")
        for r, (c, s) in enumerate(L[:5], 1):
            u = int(BUDGET // P[k - 1, c])
            g = N[k + 1, c] if k + 1 < len(days) else np.nan
            print(f"  {r}位{'（形 R1・D5R はここまで）' if r == 1 else '（形 R はここまで）' if r == 2 else '（控え）'} {codes[c]} {names[c][:34]}　{u}口（前の日の引け {P[k - 1, c]:,.0f}円、約{u * P[k - 1, c]:,.0f}円）　今朝の窓 {100 * N[k, c]:+.2f}%" + (f"　→ 成績 {100 * g:+.2f}%（{u * P[k, c] * g:+,.0f}円）" if np.isfinite(g) else ""))
            out.append((days[k], r, codes[c], u, round(float(P[k - 1, c])), round(float(N[k, c]), 6), round(s, 4), "" if not np.isfinite(g) else round(float(g), 6)))
    if len(ARG) > 2:
        with open(ARG[2], "w") as f:
            f.write("買う日,順位,銘柄,口数,前の日の引け,今朝の窓,点数,成績\n" + "\n".join(",".join(map(str, r)) for r in out) + "\n")


if __name__ == "__main__":
    {"get": get, "list": listing}[CMD]()
