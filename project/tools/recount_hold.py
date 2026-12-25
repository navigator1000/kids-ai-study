#!/usr/bin/env python3
"""形 T の「学ぶ株」（点数 S：毎日2銘柄を引けで買い、8営業日後の寄りで売る）を、銘柄ごとの生の値段から数え直す（第185部、2026-12-25）。

土台は第161・178部の数え直しの道具（recount_mix.py の値段の読み込みと、recount_day.py が書いた36の数字の表）。元の道具（kn・kw・oy・pq・pz）は読み込まない。足した12の数字・答え・学び・選び方・持ち方・円の計算は、ここで書き直した。
使い方（<表の置き場> は recount_day.py の表がある場所、<置き場> は新しい途中のファイルを書く場所）
  python3 -I -W ignore project/tools/recount_hold.py table <銘柄ごとの npz の置き場> <weights.json> <表の置き場> <置き場>
  python3 -I -W ignore project/tools/recount_hold.py learn <表の置き場> <置き場> <年,年,…>
  python3 -I -W ignore project/tools/recount_hold.py match <銘柄ごとの npz の置き場> <weights.json> <表の置き場> <置き場> <qc_lab が書いた trades_T.csv> <month_T.npz>
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

T0, HERE, CMD, ARG = time.time(), os.path.dirname(os.path.abspath(__file__)), sys.argv[1], sys.argv[2:]
sys.path.insert(0, HERE)
SETTING = dict(early_stopping=False, random_state=0, max_depth=5, max_iter=200, learning_rate=.05, min_samples_leaf=2000, l2_regularization=50.)
SEASON, STAY, PICK, MONEY = (1, 2, 3, 4), 8, 2, 337_500                  # 何年前まで見るか、持つ営業日、1日の銘柄数、学ぶ株のお金


def prepare():
    """営業日だけを並べた表（C.business の順）と、その合計"""
    global BD, DATE, NIGHT, NOON, MOVE, SY, SE, SN, SX, AGO, N
    BD = np.asarray(C.business)
    N, DATE = len(BD), C.date[BD]
    NIGHT, NOON = C.night[BD], C.noon[BD]
    lm = np.log(1 + np.clip(NIGHT, -.9, 5)) + np.log(1 + np.clip(NOON, -.9, 5))
    MOVE = lm
    busy = np.where(C.money[BD] > 2e7, lm, np.nan)                       # その日2千万円より多く売買された銘柄の平均が「市場」
    rest = np.nan_to_num(lm - np.nanmean(busy, 1)[:, None])
    paid = np.zeros(C.shape)
    for j, c in enumerate(C.code):
        _, t, v, div, _ = C.stock[c]
        k = np.isin(t, C.day) & (v[3] > 0)
        cl = pd.Series(v[3][k], index=C.where[t[k]].to_numpy()).reindex(np.arange(len(C.day))).to_numpy()
        for d, a in div:
            if int(d) in C.where.index:
                r = C.where[int(d)]
                if r > 0 and cl[r - 1] > 0 and a <= .1 * cl[r - 1]:      # 前の終値の10%を超える配当は誤り
                    paid[r, j] += a / cl[r - 1]
    top = lambda v: np.vstack([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])      # noqa: E731
    SY, SE, SN, SX = top(paid[BD]), top(rest), top(np.nan_to_num(np.log(1 + np.clip(NIGHT, -.9, 5)))), top(np.nan_to_num(np.log(1 + np.clip(NOON, -.9, 5))))
    AGO = {y: np.searchsorted(DATE, DATE - np.timedelta64(364 * y, "D")) for y in SEASON}


def part(S, a, b, j):
    """行 a〜b−1 の合計（表の外は切る）"""
    return S[min(max(b, 0), N), j] - S[min(max(a, 0), N), j]


def twelve(r, j):
    """配当と季節と数か月の勢いの、12の数字（r の引けまで）"""
    o = AGO[1][r]
    L = [part(SY, o + a, o + b, j) for a, b in ((1, 6), (6, 21), (21, 46), (46, 81))] + [part(SY, r - 239, r + 1, j), part(SY, r - 9, r + 1, j)]
    for h in (5, 20):
        w = [part(SE, AGO[y][r] + 1, AGO[y][r] + 1 + h, j) for y in SEASON if DATE[r] - np.timedelta64(364 * y, "D") >= DATE[0]]
        L.append(np.mean(w, 0) if w else np.zeros(len(j)))
    L += [part(SE, r - 59, r - 4, j), part(SE, r - 239, r - 19, j)]
    x = MOVE[max(r - 239, 0):r + 1][:, j]
    k = np.isfinite(x)
    n = k.sum(0).astype(float)
    d = np.where(k, x - np.where(k, x, 0).sum(0) / np.maximum(n, 1), 0)
    m2, m3 = (d ** 2).sum(0) / np.maximum(n, 1), (d ** 3).sum(0) / np.maximum(n, 1)
    L.append(np.where((n >= 160) & (m2 > 0), m3 / np.maximum(m2, 1e-18) ** 1.5 * np.sqrt(n * (n - 1)) / np.maximum(n - 2, 1), np.nan))
    x = MOVE[max(r - 19, 0):r + 1][:, j]
    k = np.isfinite(x)
    L.append(np.where(k.sum(0) >= 14, np.where(k, x, -9).max(0), np.nan))
    return np.column_stack([C.order(np.where(np.isfinite(v), v, np.nan)) for v in L]).astype(np.float32)


def answer(r, j):
    """次の営業日の寄り → その5営業日後の寄り。荒さで割り、同じ日の中の平均を引く"""
    y, s, e = np.full(len(j), np.nan, np.float32), r + 1, r + 6
    if e >= N:
        return y
    g = np.exp(part(SX, s, e, j) + part(SN, s + 1, e + 1, j)) - 1
    ok = np.isfinite(C.opened_at[BD[s], j])
    x = MOVE[max(r - 59, 0):r + 1][:, j]
    k = np.isfinite(x)
    c = k.sum(0)
    m = np.where(k, x, 0).sum(0) / np.maximum(c, 1)
    q = np.where(c >= 40, np.sqrt((np.where(k, x - m, 0) ** 2).sum(0) / np.maximum(c - 1, 1)), np.nan)
    q = np.where(q > 0, q, np.nan)
    mid = np.nanmedian(q)
    q = np.where(np.isfinite(q), np.maximum(q, .7 * mid), mid)
    if ok.sum() < 100:
        return y
    a, b = g[ok], q[ok]
    v = (a - (a / b).sum() / (1 / b).sum()) / b
    v = np.clip(v / v.std(), -4, 4)
    y[ok] = v - v.mean()
    return y


def one_day(z):
    r, j = z
    return twelve(r, j), answer(r, j)


def table():
    z = np.load(os.path.join(ARG[2], "rd_tab.npz"))
    assert [str(c) for c in z["code"]] == [str(c) for c in C.code]
    i, j, pos = z["i"], z["j"], pd.Series(np.arange(N), index=BD)
    st = np.r_[0, np.flatnonzero(np.diff(i)) + 1, len(i)]
    job = [(int(pos[i[a]]), j[a:b]) for a, b in zip(st[:-1], st[1:])]
    with mp.get_context("fork").Pool(4) as p:
        R = p.map(one_day, job, chunksize=40)
    X, y = np.concatenate([v[0] for v in R]), np.concatenate([v[1] for v in R])
    os.makedirs(ARG[3], exist_ok=True)
    np.save(os.path.join(ARG[3], "rh_X.npy"), X)
    r = pos.reindex(i).to_numpy().astype(int)
    yr = DATE.astype("datetime64[Y]").astype(int) + 1970
    np.savez(os.path.join(ARG[3], "rh_tab.npz"), y=y, buy=yr[np.minimum(r + 1, N - 1)], end=np.where(r + 6 < N, yr[np.minimum(r + 6, N - 1)], 9999))
    print("行", len(y), "　答えのある行", int(np.isfinite(y).sum()), f"　{time.time() - T0:.0f}秒")


def learn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    A, B, z = np.load(os.path.join(ARG[0], "rd_X.npy"), mmap_mode="r"), np.load(os.path.join(ARG[1], "rh_X.npy"), mmap_mode="r"), np.load(os.path.join(ARG[1], "rh_tab.npz"))
    y, buy, end = z["y"], z["buy"], z["end"]
    for Y in map(int, ARG[2].split(",")):
        f = os.path.join(ARG[1], f"rh_{Y}.npz")
        if os.path.exists(f):
            continue
        k, e = np.flatnonzero((end < Y) & np.isfinite(y)), np.flatnonzero(buy == Y)
        X = np.empty((len(k), 48), np.float32)
        X[:, :36], X[:, 36:] = A[k], B[k]
        m = HistGradientBoostingRegressor(**SETTING).fit(X, y[k])
        del X
        np.savez(f, e=e, tree=m.predict(np.concatenate([np.asarray(A[e]), np.asarray(B[e])], 1)))
        print(Y, "学んだ行", len(k), f"　{time.time() - T0:.0f}秒", flush=True)


def play(score):
    """点数の表 {買う営業日: 銘柄（点数の高い順）} から、取引の一覧と、日ごとの円（1日の終わりの値段で測る）を作る"""
    one, yen, tick, own, out = MONEY / STAY / PICK, C.held[BD], C.tick[BD], [], []
    pay, fee = np.zeros(N), np.zeros(N)
    CL, OP, DV = C.close_at[BD], C.opened_at[BD], C.paid_at[BD]
    days = sorted(score)
    for q, d in enumerate(days):
        own = [h for h in own if h[0] >= d]                              # けさ売った銘柄も、その日は買い直さない
        have, got = {h[1] for h in own}, []
        for j in score[d]:
            if len(got) == PICK:
                break
            if j not in have and yen[d - 1, j] <= one:
                got.append(int(j))
        for j in got:
            if C.limit_up[BD[d], j] or not CL[d, j] > 0:                 # ストップ高で引けたら買えない
                continue
            n, e = np.floor(one / yen[d - 1, j]), days[q + STAY] if q + STAY < len(days) else N - 1
            while e < N - 1 and not OP[e, j] > 0:                        # 売る朝に寄らなければ、次に寄る朝まで持つ
                e += 1
            cost, last, inc = n * C.yen[BD[d], j], CL[d, j], 0.0
            for u in range(d + 1, e + 1):
                inc += DV[u, j]
                p = OP[u, j] if u == e else CL[u, j]
                if p > 0:
                    pay[u] += cost * (p + inc - last) / CL[d, j]
                    last = p + inc
            fee[d] += cost * tick[d - 1, j]
            fee[e] += cost * last / CL[d, j] * tick[d - 1, j]
            own.append((e, j))
            out.append((DATE[d], DATE[e], C.code[j], cost, last / CL[d, j]))
    return pd.DataFrame(out, columns=["買う日", "売る日", "銘柄", "円", "成績"]), pay, fee


def match():
    z, i = np.load(os.path.join(ARG[2], "rd_tab.npz")), None
    i, s, j, kind, yen, score = z["i"], z["s"], z["j"], z["kind"], z["yen"], {}
    pos = pd.Series(np.arange(N), index=BD)
    for Y in range(2019, 2027):
        q = np.load(os.path.join(ARG[3], f"rh_{Y}.npz"))
        e, t = q["e"], q["tree"]
        cut = np.r_[0, np.flatnonzero(np.diff(i[e])) + 1, len(e)]
        for a, b in zip(cut[:-1], cut[1:]):
            r = e[a:b]
            k = (kind[r] == 0) & (yen[r] <= 16_875) & np.isfinite(C.opened_at[s[r[0]], j[r]])
            if k.sum() >= 50:
                score[int(pos[s[r[0]]])] = j[r[k]][np.argsort(-t[a:b][k], kind="stable")]
    A, pay, fee = play(score)
    B = pd.read_csv(ARG[4], dtype={"銘柄": str})
    B = B[B.買う日 >= "2019-01-01"]
    a, b = (T.groupby(T.買う日.astype(str).str[:10]).銘柄.apply(set) for T in (A, B))
    k = a.index.intersection(b.index)
    same = 100 * sum(len(a[d] & b[d]) for d in k) / sum(len(b[d]) for d in b.index)
    m = DATE.astype("datetime64[M]").astype(int) - (2009 - 1970) * 12
    yen_, tick_ = (np.bincount(m[m >= 0], v[m >= 0], 216)[:216] for v in (pay, fee))
    os.makedirs(ARG[3], exist_ok=True)
    np.savez(os.path.join(ARG[3], "month.npz"), yen=yen_, tick=tick_)
    w, on = np.load(ARG[5]), slice(120, 215)
    o, p = (w["yen"] - w["tick"])[on], (yen_ - tick_)[on]
    sd = lambda v: v.mean() / v.std(ddof=1) * 12 ** .5                   # noqa: E731
    j2 = A.assign(買う日=A.買う日.astype(str).str[:10]).merge(B.assign(買う日=B.買う日.str[:10]), on=["買う日", "銘柄"], suffixes=("", "_元"))
    print("取引", len(A), "元", len(B), "　両方にある取引", len(j2), "　成績の差の大きさの真ん中と上位1%", (100 * (j2.成績 - j2.成績_元).abs()).quantile([.5, .99]).round(4).tolist(), "　円の差の真ん中", round(float((j2.円 - j2.円_元).abs().median()), 2))
    R = pd.DataFrame([dict(同じ銘柄の割合=same, 月の円の相関=np.corrcoef(o, p)[0, 1], この計算の安定度=sd(p), 元の安定度=sd(o), この計算の1年の円=12 * p.mean(), 元の1年の円=12 * o.mean(), 一回の平均=100 * (A.成績 - 1).mean(), 元の一回の平均=100 * (B.成績 - 1).mean())])
    R.round(4).to_csv(os.path.join(HERE, "..", "research", "form_t_start", "recount.csv"), index=False)
    print(R.round(3).to_string(index=False))
    far = j2[(j2.成績 - j2.成績_元).abs() > .005]
    print("成績が0.5%より大きく違う取引", len(far), "\n" + far.head(12).to_string(index=False) if len(far) else "")


if CMD in ("table", "match"):
    sys.argv = ["x", ARG[0], ARG[1], "none"]
    import recount_mix as C                                              # noqa: E402
    C.night[np.abs(C.night) < 1e-9] = 0.0
    C.opened_at, C.close_at, C.paid_at, C.limit_up = np.full(C.shape, np.nan), np.full(C.shape, np.nan), np.zeros(C.shape), np.zeros(C.shape, bool)
    for j_, c_ in enumerate(C.code):                                     # 生の値段（分割を直したもの）、配当、ストップ高で引けたか
        _, t_, v_, d_, sp_ = C.stock[c_]
        k_ = np.isin(t_, C.day)
        i_ = C.where[t_[k_]].to_numpy()
        f_ = np.ones(len(t_))
        for x_, y_ in sp_:
            f_[t_ < x_] *= y_
        rc_ = np.round(v_[3] * f_, 2)
        pv_ = np.r_[np.nan, rc_[:-1]]
        pv_[1:][f_[1:] != f_[:-1]] = np.nan
        up_ = rc_ >= pv_ + C.step(np.where(np.isnan(pv_), 1.0, pv_), C.LIMIT, False) - .6
        on_ = v_[4] > 0
        C.opened_at[i_, j_] = np.where(on_ & (v_[0] > 0), v_[0], np.nan)[k_]
        C.close_at[i_, j_] = np.where(on_ & (v_[3] > 0), v_[3], np.nan)[k_]
        C.limit_up[i_, j_] = (up_ & on_)[k_]
        for x_, y_ in d_:
            if int(x_) in C.where.index:
                C.paid_at[C.where[int(x_)], j_] += y_
    prepare()
    print(f"下ごしらえ {time.time() - T0:.0f}秒", flush=True)
if __name__ == "__main__":
    dict(table=table, learn=learn, match=match)[CMD]()
