#!/usr/bin/env python3
"""形 T の「学ぶ株」（点数 S）の、次の営業日の引けで買う銘柄を、何もない所から作る（第185部、2026-12-25）。

必要なもの：research/form_t_start/model_hold_<年>.npz（式）。値段は form_d_list.py get <置き場> 5 で5年ぶん取る（引けの後、15時50分ごろより後）。
使い方
  python3 -I -W ignore project/tools/form_t_list.py list <値段の置き場> <式の npz> [<何日前から>] [<いま持っている銘柄 1234,5678>] [<書き出す csv>]
  python3 -I -W ignore project/tools/form_t_list.py export <pz_lab が書いた model_<年>.joblib> <書き出す npz>   （年に1回だけ）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, CMD, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1], sys.argv[2:]
sys.path.insert(0, HERE)
ONE, PICK = 337_500 / 16, 2                                              # 1銘柄のお金（円）、1日の銘柄数


def export():
    import joblib
    sys.argv = ["x", "none"]
    from form_d_list import trees
    m, T = joblib.load(ARG[0]), []
    for g in m._predictors:
        a, k = g[0].nodes, len(T)
        T += [(int(r["feature_idx"]), float(r["num_threshold"]), k + int(r["left"]), k + int(r["right"]), float(r["value"]), bool(r["is_leaf"])) for r in a]
    f, thr, lt, rt, val, leaf = map(np.array, zip(*T))
    root = np.cumsum([0] + [len(g[0].nodes) for g in m._predictors])[:-1]
    np.savez_compressed(ARG[1], base=float(np.ravel(m._baseline_prediction)[0]), root=root, feature=f, threshold=thr, left=lt, right=rt, value=val, leaf=leaf)
    X = np.random.default_rng(0).normal(size=(2000, 48)).astype(np.float32)
    print("木", len(root), "　書き出した式と元の式の、いちばん大きい違い", float(np.abs(trees(np.load(ARG[1]), X) - m.predict(X)).max()))


def rows(back):
    """日ごとの、範囲の銘柄を点数の高い順に並べたもの"""
    sys.argv = ["x", "list"]
    from form_d_list import trees
    sys.argv = ["x", "table", ARG[0], "none", "none"]
    import recount_day as L
    sys.argv = ["x", "match", ARG[0], "none"]
    import recount_hold as H
    C, z = L.C, np.load(ARG[1])
    pos = {int(b): r for r, b in enumerate(C.business)}
    for i in [int(b) for b in C.business[-1 - back:]]:
        j, kind = L.circle(i)
        v = trees(z, np.concatenate([L.numbers(i, j)[0].astype(np.float32), H.twelve(pos[i], j)], 1))
        k = np.flatnonzero(kind == 0)                                    # 選ぶのは501〜2000位・1ティック0.1%以下・16,875円以下
        yield C, i, j[k[np.argsort(-v[k], kind="stable")]], len(k)


def main():
    back, held = int(ARG[2]) if len(ARG) > 2 else 0, set(ARG[3].split(",")) if len(ARG) > 3 else set()
    out = []
    for C, i, j, n in rows(back):
        for r, c in enumerate(j[:12]):
            out.append(dict(選んだ日=str(C.date[i]), 順位=r + 1, 銘柄=C.code[c], 会社=C.stock[C.code[c]][0][:30], 終値=round(float(C.yen[i, c]), 1), 株数=int(ONE // C.yen[i, c]), 範囲の銘柄=n))
    T = pd.DataFrame(out)
    last = T[T.選んだ日 == T.選んだ日.max()]
    print(f"\n形 T の学ぶ株　{last.選んだ日.iloc[0]} の引けまでで選んだ、次の営業日の引けで買う候補（範囲{last.範囲の銘柄.iloc[0]}銘柄。上から{PICK}つ。持っている銘柄・その朝に売った銘柄・その日に寄り付かない銘柄は飛ばす）\n" + last[~last.銘柄.isin(held)][["順位", "銘柄", "会社", "株数", "終値"]].head(6).to_string(index=False))
    if len(ARG) > 4:
        T.to_csv(ARG[4], index=False)
    print(f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(list=main, export=export)[CMD]()
