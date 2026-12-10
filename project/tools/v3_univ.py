#!/usr/bin/env python3
"""第3の網羅探し・多くの銘柄で通じる決まり（VB）。explore3.md の「VB」。

使い方: python3 -I project/tools/v3_univ.py <キャッシュ（v3）> <出力のフォルダ> [上位N=40] [ニセの数=8]

やり方:
  ・日ごとの出来高の上位N銘柄（前の日までの30日の中央値）の1時間足を、銘柄×時刻の1行ずつに並べる（2021年〜2026年11月）。
  ・合図は1時間足が閉じた時点までの値だけで作り、次の1時間の始値で入る。H時間後（1・4・12・24・48）の始値で決済。
  ・損益は「その日のATR（日足14日・前の日まで）」で割ったR。コストは往復 BTC・ETH 0.05%、ほか0.10%（Rに直して引く）。
  ・決まりごとに、前半（2021〜2023年）と後半（2024〜2026年11月）で、1回の平均R・日でまとめたt値・プラスの銘柄の割合を出す。
  ・ニセ：銘柄ごとに、値動き（H時間の損益）を30日〜（長さ−30日）ずらし（1時間単位でもずらす）、同じ選び方で何個通るかを見る。
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_data as V  # noqa: E402

HS = (1, 4, 12, 24, 48)
FRONT = ("2021-01-01", "2024-01-01")
BACK = ("2024-01-01", "2026-12-01")
RT_COST = {"BTC": 0.0005, "ETH": 0.0005}
RT_OTHER = 0.0010


def nanroll(x, w, fn, minp=None):
    return getattr(pd.DataFrame(x).rolling(w, min_periods=minp or max(2, w // 2)), fn)().to_numpy(np.float32)


def build(cache, N=40, K=8, seed=11):
    t0 = time.time()
    D = V.load_daily(cache)
    U = V.universe(D, N)
    Ud = U.loc["2020-12-31":"2026-11-30"]
    names = [s for s in Ud.columns if Ud[s].any()]
    if "BTC" not in names:
        names = ["BTC"] + names
    idx, M = V.load_hourly(cache, names, "2020-10-01", "2026-12-03")
    T, C = len(idx), len(names)
    o, h, l, c, qv, tbq = (M[k] for k in ("o", "h", "l", "c", "qv", "tbq"))
    print(f"{C}銘柄 × {T:,}時間 を読んだ（{time.time() - t0:.0f}秒）", flush=True)

    # 日ごとの銘柄選びを時間に広げる
    dayidx = (idx.normalize() - pd.Timestamp("2020-01-01")).days.to_numpy()
    Uarr = U.reindex(columns=names).fillna(False).to_numpy()
    Udays = (U.index - pd.Timestamp("2020-01-01")).days.to_numpy()
    pos = np.full(Udays.max() + 2, -1)
    pos[Udays] = np.arange(len(Udays))
    inU = Uarr[pos[dayidx]] & (pos[dayidx] >= 0)[:, None]

    # 日足のATR%（前の日まで）
    dc, dh, dl = D["c"].reindex(columns=names), D["h"].reindex(columns=names), D["l"].reindex(columns=names)
    pc = dc.shift(1)
    tr = np.maximum(dh - dl, np.maximum((dh - pc).abs(), (dl - pc).abs()))
    atrp = (tr.rolling(14, min_periods=10).mean() / dc).shift(1)
    apos = np.full(len(D["c"].index) + 2, -1)
    apos[(atrp.index - pd.Timestamp("2020-01-01")).days.to_numpy()] = np.arange(len(atrp))
    ATRP = atrp.to_numpy(np.float32)[apos[dayidx]]

    # 次の足の始値で入り、H時間後の始値で出る
    fwd = {}
    for H in HS:
        e = np.roll(o, -1, axis=0)
        x = np.roll(o, -(1 + H), axis=0)
        r = x / e - 1
        r[-(1 + H):] = np.nan
        fwd[H] = r.astype(np.float32)
    valid = inU & np.isfinite(c) & np.isfinite(ATRP) & (ATRP > 0) & np.isfinite(fwd[48])
    ti, ci = np.nonzero(valid)
    print(f"行の数 {len(ti):,}（{time.time() - t0:.0f}秒）", flush=True)

    F = {"t": ti.astype(np.int32), "coin": ci.astype(np.int16), "day": dayidx[ti].astype(np.int32)}
    F["atrp"] = ATRP[ti, ci]
    when = idx[ti + 1] if ti.max() + 1 < T else idx[np.minimum(ti + 1, T - 1)]
    F["hod"] = when.hour.to_numpy().astype(np.int8)
    F["dow"] = when.dayofweek.to_numpy().astype(np.int8)
    F["cost"] = np.array([RT_COST.get(names[k], RT_OTHER) for k in ci], dtype=np.float32) / F["atrp"]
    for H in HS:
        F[f"f{H}"] = fwd[H][ti, ci]

    # 値の特徴（その時刻の足まで）
    lr = np.vstack([np.full((1, C), np.nan, np.float32), np.diff(np.log(c), axis=0)]).astype(np.float32)
    sig = nanroll(lr, 720, "std", 360)
    sig_prev = np.vstack([np.full((1, C), np.nan, np.float32), sig[:-1]])
    F["s1"] = (lr / sig_prev)[ti, ci]
    lc = np.log(c)
    for L in (4, 24):
        rL = lc - np.roll(lc, L, axis=0)
        rL[:L] = np.nan
        F[f"s{L}"] = (rL / (sig_prev * np.sqrt(L)))[ti, ci]
    for L in (24, 72, 168):
        hi = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(h, L, "max", L)[:-1]])
        lo = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(l, L, "min", L)[:-1]])
        F[f"brk{L}"] = np.where(c > hi, 1, np.where(c < lo, -1, 0)).astype(np.int8)[ti, ci]
        if L == 24:
            rng24 = (np.vstack([hi[1:], hi[-1:]]) - np.vstack([lo[1:], lo[-1:]]))  # 直近24時間の幅（その足を含む）
            F["comp"] = (rng24 / (ATRP * c))[ti, ci]
    medv = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(qv, 168, "median", 84)[:-1]])
    F["vs"] = (qv / medv)[ti, ci]
    tbr = tbq / np.where(qv > 0, qv, np.nan)
    mu = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(tbr, 168, "mean", 84)[:-1]])
    sd = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(tbr, 168, "std", 84)[:-1]])
    F["tbz"] = ((tbr - mu) / sd)[ti, ci]
    b = names.index("BTC")
    rb = lr[:, b:b + 1]
    cov = nanroll(lr * rb, 720, "mean", 360) - nanroll(lr, 720, "mean", 360) * nanroll(rb, 720, "mean", 360)
    var = nanroll(rb, 720, "var", 360)
    beta = np.vstack([np.full((1, C), np.nan, np.float32), (cov / var)[:-1]])
    idio = lr - beta * rb
    sdi = np.vstack([np.full((1, C), np.nan, np.float32), nanroll(idio, 720, "std", 360)[:-1]])
    F["iz"] = (idio / sdi)[ti, ci]
    F["bs1"] = np.broadcast_to((lr / sig_prev)[:, b:b + 1], lr.shape)[ti, ci]
    F["bsign"] = np.sign(np.broadcast_to(rb, lr.shape))[ti, ci].astype(np.int8)
    for L in (24, 168):
        ma = nanroll(c, L, "mean", L)
        F[f"z{L}"] = (np.log(c / ma) / (sig_prev * np.sqrt(L)))[ti, ci]
    sg = np.sign(np.nan_to_num(lr))
    st = np.zeros_like(sg)
    for t in range(1, T):
        st[t] = np.where(sg[t] == 0, 0, np.where(sg[t] == np.sign(st[t - 1]), st[t - 1] + sg[t], sg[t]))
    F["streak"] = st[ti, ci].astype(np.int16)
    for L in (1, 24):
        rL = lc - np.roll(lc, L, axis=0)
        rL[:L] = np.nan
        rm = np.where(valid, rL, np.nan)
        F[f"xs{L}"] = pd.DataFrame(rm).rank(axis=1, pct=True).to_numpy(np.float32)[ti, ci]
    print(f"特徴を作った（{time.time() - t0:.0f}秒）", flush=True)

    # ニセ：銘柄ごとに、H時間の損益を時間方向にずらす（足がある区間の中でまわす）
    rng = np.random.default_rng(seed)
    NULL = {H: [] for H in HS}
    for k in range(K):
        sh = {H: np.full_like(fwd[H], np.nan) for H in HS}
        for j in range(C):
            ok = np.where(np.isfinite(o[:, j]))[0]
            if len(ok) < 24 * 120:
                continue
            a0, a1 = ok[0], ok[-1] + 1
            n = a1 - a0
            d = int(rng.integers(24 * 30, n - 24 * 30))
            if d % 24 == 0:
                d += int(rng.integers(1, 24))
            for H in HS:
                sh[H][a0:a1, j] = np.roll(fwd[H][a0:a1, j], -d)
        for H in HS:
            NULL[H].append(sh[H][ti, ci])
    print(f"ニセを作った（{time.time() - t0:.0f}秒）", flush=True)
    return F, NULL, names


def rules():
    """決まりの一覧：(名前, 家族, 条件の関数, 向きの関数)。向きは +1 買い／−1 売り。"""
    R = []
    for hh in range(24):
        for d in (1, -1):
            R.append((f"時刻{hh:02d}時に{'買い' if d > 0 else '売り'}", "F1 時間帯", lambda F, hh=hh: F["hod"] == hh, lambda F, d=d: d))
    for dw in range(7):
        for d in (1, -1):
            R.append((f"曜日{'月火水木金土日'[dw]}の0時に{'買い' if d > 0 else '売り'}", "F2 曜日", lambda F, dw=dw: (F["dow"] == dw) & (F["hod"] == 0),
                      lambda F, d=d: d))
    for key, ks in (("s1", (2, 3, 4)), ("s4", (2, 3)), ("s24", (2, 3))):
        for k in ks:
            for d in (1, -1):
                R.append((f"{key[1:]}時間で{k}σ動いた→{'続く' if d > 0 else '戻る'}向き", "F3 大きな動きのあと",
                          lambda F, key=key, k=k: np.abs(F[key]) > k, lambda F, key=key, d=d: d * np.sign(F[key])))
    for L in (24, 72, 168):
        for d in (1, -1):
            R.append((f"{L}時間の高値・安値を抜けた→{'続く' if d > 0 else '戻る'}向き", "F4 ブレイク", lambda F, L=L: F[f"brk{L}"] != 0,
                      lambda F, L=L, d=d: d * F[f"brk{L}"]))
    for m in (3, 6):
        for d in (1, -1):
            R.append((f"出来高がふだんの{m}倍→その足の{'向き' if d > 0 else '逆'}", "F5 出来高の急増", lambda F, m=m: F["vs"] > m,
                      lambda F, d=d: d * np.sign(F["s1"])))
    for k in (2, 3):
        for d in (1, -1):
            R.append((f"成行の買いの割合が{k}σずれた→{'同じ' if d > 0 else '逆の'}向き", "F6 成行の偏り", lambda F, k=k: np.abs(F["tbz"]) > k,
                      lambda F, d=d: d * np.sign(F["tbz"])))
    for k in (2, 3):
        for d in (1, -1):
            R.append((f"BTCと関係ない動きが{k}σ→{'続く' if d > 0 else '戻る'}向き", "F7 その銘柄だけの動き", lambda F, k=k: np.abs(F["iz"]) > k,
                      lambda F, d=d: d * np.sign(F["iz"])))
    for k in (2, 3):
        for d in (1, -1):
            R.append((f"BTCが{k}σ動いて銘柄が動かない→BTCの{'向き' if d > 0 else '逆'}", "F7 BTCへの追いつき",
                      lambda F, k=k: (np.abs(F["bs1"]) > k) & (np.abs(F["s1"]) < 0.5), lambda F, d=d: d * F["bsign"]))
    for L in (24, 168):
        for k in (2, 3):
            for d in (1, -1):
                R.append((f"{L}時間の平均から{k}σ離れた→{'離れる' if d > 0 else '戻る'}向き", "F8 平均からの離れ", lambda F, L=L, k=k: np.abs(F[f"z{L}"]) > k,
                          lambda F, L=L, d=d: d * np.sign(F[f"z{L}"])))
    for n in (4, 6, 8):
        for d in (1, -1):
            R.append((f"{n}本続けて同じ向き→{'続く' if d > 0 else '戻る'}向き", "F9 続いた足", lambda F, n=n: np.abs(F["streak"]) >= n,
                      lambda F, d=d: d * np.sign(F["streak"])))
    for d in (1, -1):
        R.append((f"24時間の幅が小さい（ATRの半分未満）時のブレイク→{'続く' if d > 0 else '戻る'}向き", "F10 縮んだあとのブレイク",
                  lambda F: (F["comp"] < 0.5) & (F["brk24"] != 0), lambda F, d=d: d * F["brk24"]))
    for L in (1, 24):
        for q in (0.1, 0.05):
            for d in (1, -1):
                R.append((f"{L}時間の上げの順位が上下{int(q * 100)}%→{'続く' if d > 0 else '戻る'}向き", "F11 銘柄の中の順位",
                          lambda F, L=L, q=q: (F[f"xs{L}"] >= 1 - q) | (F[f"xs{L}"] <= q),
                          lambda F, L=L, d=d: d * np.where(F[f"xs{L}"] >= 0.5, 1, -1)))
    return R


def evaluate(F, NULL, names, out):
    t0 = time.time()
    day = F["day"]
    days0 = (pd.Timestamp(FRONT[0]) - pd.Timestamp("2020-01-01")).days
    days1 = (pd.Timestamp(BACK[0]) - pd.Timestamp("2020-01-01")).days
    days2 = (pd.Timestamp(BACK[1]) - pd.Timestamp("2020-01-01")).days
    per = {"前半": (day >= days0) & (day < days1), "後半": (day >= days1) & (day < days2)}
    coin = F["coin"].astype(np.int64)
    C = len(names)
    eth, sol, btc = names.index("ETH"), names.index("SOL") if "SOL" in names else -1, names.index("BTC")
    rows, nrows = [], []
    RL = rules()
    for name, fam, cond, dirf in RL:
        m0 = cond(F)
        dv = dirf(F)
        dv = np.broadcast_to(np.asarray(dv, dtype=np.float32), m0.shape) if np.ndim(dv) == 0 else dv.astype(np.float32)
        m0 = m0 & (dv != 0)
        for H in HS:
            base = dict(rule=name, family=fam, H=H)
            fin = np.isfinite(F[f"f{H}"])
            for pname, pm in per.items():
                m = m0 & pm & fin
                rr = (dv[m] * F[f"f{H}"][m]) / F["atrp"][m]
                net = rr - F["cost"][m]
                dd = day[m]
                cc = coin[m]
                n = len(net)
                if n < 200:
                    base.update({f"{pname}_n": n})
                    continue
                dsum = np.bincount(dd - dd.min(), weights=net)
                dcnt = np.bincount(dd - dd.min())
                dm = dsum[dcnt > 0] / dcnt[dcnt > 0]
                tday = dm.mean() / (dm.std(ddof=1) / np.sqrt(len(dm))) if len(dm) > 2 and dm.std() > 0 else np.nan
                csum = np.bincount(cc, weights=net, minlength=C)
                ccnt = np.bincount(cc, minlength=C)
                ok = ccnt >= 30
                base.update({f"{pname}_n": n, f"{pname}_R": float(net.mean()), f"{pname}_gross": float(rr.mean()), f"{pname}_t": float(tday),
                             f"{pname}_coins": int(ok.sum()), f"{pname}_pos": float((csum[ok] > 0).mean()) if ok.any() else np.nan,
                             f"{pname}_ETH": float(csum[eth] / ccnt[eth]) if ccnt[eth] >= 30 else np.nan,
                             f"{pname}_SOL": float(csum[sol] / ccnt[sol]) if sol >= 0 and ccnt[sol] >= 30 else np.nan,
                             f"{pname}_BTC": float(csum[btc] / ccnt[btc]) if ccnt[btc] >= 30 else np.nan})
                # ニセ（同じ条件で、ずらした損益）
                for k, fn in enumerate(NULL[H]):
                    rn = (dv[m] * fn[m]) / F["atrp"][m]
                    okn = np.isfinite(rn)
                    netn = rn[okn] - F["cost"][m][okn]
                    if len(netn) < 200:
                        continue
                    dsn = np.bincount(dd[okn] - dd.min(), weights=netn)
                    dcn = np.bincount(dd[okn] - dd.min())
                    dmn = dsn[dcn > 0] / dcn[dcn > 0]
                    tn = dmn.mean() / (dmn.std(ddof=1) / np.sqrt(len(dmn))) if len(dmn) > 2 and dmn.std() > 0 else np.nan
                    csn = np.bincount(cc[okn], weights=netn, minlength=C)
                    ccn = np.bincount(cc[okn], minlength=C)
                    okc = ccn >= 30
                    nrows.append(dict(rule=name, family=fam, H=H, period=pname, k=k, R=float(netn.mean()), t=float(tn),
                                      pos=float((csn[okc] > 0).mean()) if okc.any() else np.nan))
            rows.append(base)
    T = pd.DataFrame(rows)
    NT = pd.DataFrame(nrows)
    T.to_csv(os.path.join(out, "univ_rules.csv"), index=False)
    NT.to_csv(os.path.join(out, "univ_null.csv"), index=False)
    print(f"決まり {len(RL)}×{len(HS)} を調べた（{time.time() - t0:.0f}秒）", flush=True)
    return T, NT




def report(out):
    """先に決めた選び方：前半で 平均>0.02R・t>3・プラスの銘柄6割以上・1000回以上。後半で 平均>0・プラスの銘柄55%以上。
    ニセ（ずらした損益）で同じ選び方をした時に何個通るかと比べる。"""
    T = pd.read_csv(os.path.join(out, "univ_rules.csv"))
    NT = pd.read_csv(os.path.join(out, "univ_null.csv"))
    fpass = (T["前半_R"] > 0.02) & (T["前半_t"] > 3) & (T["前半_pos"] >= 0.6) & (T["前半_n"] >= 1000)
    both = fpass & (T["後半_R"] > 0) & (T["後半_pos"] >= 0.55)
    print(f"決まり×持つ時間 {len(T)}通り：前半で通った {int(fpass.sum())}・後半でも通った {int(both.sum())}")
    nf = NT[NT.period == "前半"].set_index(["rule", "H", "k"])
    nb = NT[NT.period == "後半"].set_index(["rule", "H", "k"])
    j = nf.join(nb, lsuffix="_f", rsuffix="_b", how="left")
    nn = T.set_index(["rule", "H"])["前半_n"]
    j["n"] = [nn.get((r, h), 0) for r, h, _ in j.index]
    j["fp"] = (j.R_f > 0.02) & (j.t_f > 3) & (j.pos_f >= 0.6) & (j.n >= 1000)
    j["bp"] = j.fp & (j.R_b > 0) & (j.pos_b >= 0.55)
    g = j.groupby(level="k")[["fp", "bp"]].sum()
    print("ニセで通った数（ずらし方ごと）：前半 " + " ".join(str(int(v)) for v in g.fp) + "｜後半でも " + " ".join(str(int(v)) for v in g.bp))
    cols = ["rule", "family", "H", "前半_n", "前半_R", "前半_t", "前半_pos", "後半_R", "後半_t", "後半_pos", "前半_ETH", "後半_ETH", "前半_SOL", "後半_SOL"]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    print("== 前半・後半とも通ったもの")
    print(T[both][cols].sort_values("後半_R", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("== 家族ごとの、前半で一番良かったもの（参考）")
    best = T[T["前半_n"] >= 1000].sort_values("前半_t", ascending=False).groupby("family").head(1)
    print(best[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return T, both


def deep_f8(cache, out, N=40, K=8):
    """F8（24時間の平均から大きく離れた→戻る）の掘り下げ：年・上げ下げ・同時に何銘柄か・銘柄の大きさ・持つ時間。
    1件を「ATR1本分＝資金の0.5%」の大きさで持った時の年の損益（％）と安定度も出す。同じ時刻は |z| の大きい順に最大3件。"""
    F, NULL, names = build(cache, N, K)
    z, day, coin, t = F["z24"], F["day"], F["coin"].astype(np.int64), F["t"]
    base = pd.Timestamp("2020-01-01")
    yr = (base + pd.to_timedelta(day, unit="D")).year
    big = np.isin(coin, [names.index(x) for x in ("BTC", "ETH", "SOL") if x in names])
    rows = []
    for k in (2.5, 3.0, 4.0):
        ev = np.abs(z) > k
        cnt = pd.Series(ev).groupby(t).transform("sum").values          # 同じ時刻に条件を満たした銘柄の数
        for H in (1, 4, 12, 24):
            fin = np.isfinite(F[f"f{H}"])
            m = ev & fin
            dv = -np.sign(z[m])
            net = dv * F[f"f{H}"][m] / F["atrp"][m] - F["cost"][m]
            nulls = []
            for fn in NULL[H]:
                rn = -np.sign(z[m]) * fn[m] / F["atrp"][m] - F["cost"][m]
                nulls.append(np.nanmean(rn))
            d = pd.DataFrame({"net": net, "yr": yr[m], "side": np.where(z[m] < 0, "下に離れた→買い", "上に離れた→売り"),
                              "cnt": cnt[m], "big": big[m], "t": t[m], "absz": np.abs(z[m]), "day": day[m]})
            r = {"k": k, "H": H, "n": len(d), "平均R": d.net.mean(), "ニセ平均R": float(np.mean(nulls)), "ニセ最大R": float(np.max(nulls))}
            for y, g in d.groupby("yr"):
                r[f"{y}"] = g.net.mean()
            for sd, g in d.groupby("side"):
                r[sd] = g.net.mean()
            r["1〜2銘柄だけ"] = d.net[d.cnt <= 2].mean()
            r["3銘柄以上同時"] = d.net[d.cnt >= 3].mean()
            r["同時の割合"] = (d.cnt >= 3).mean()
            r["BTC/ETH/SOL"] = d.net[d.big].mean()
            r["BTC/ETH/SOL_n"] = int(d.big.sum())
            # 資金の動き：同じ時刻は |z| の大きい順に3件まで
            dd = d.sort_values(["t", "absz"], ascending=[True, False]).groupby("t").head(3)
            daily = dd.groupby("day").net.sum() * 0.5
            daily.index = base + pd.to_timedelta(daily.index, unit="D")
            daily = daily.reindex(pd.date_range("2021-01-01", "2026-11-30"), fill_value=0.0)
            mo = daily.resample("ME").sum()
            r["年%"] = daily.sum() / ((daily.index[-1] - daily.index[0]).days / 365.25)
            r["安定度"] = mo.mean() / mo.std() * np.sqrt(12)
            fr, bk = mo.loc[:"2023-12"], mo.loc["2024-01":]
            r["前半安定"], r["後半安定"] = fr.mean() / fr.std() * np.sqrt(12), bk.mean() / bk.std() * np.sqrt(12)
            eq = daily.cumsum()
            r["落ち込み%"] = (eq.cummax() - eq).max()
            r["年の回数"] = len(dd) / ((daily.index[-1] - daily.index[0]).days / 365.25)
            rows.append(r)
            if (k, H) in ((3.0, 4), (4.0, 4), (4.0, 24)):
                from registry import metrics_row, record
                mm = metrics_row(daily, r["年の回数"])
                record(グループ="第3の網羅探し", 計画ID="VB-F8",
                       名前=f"上位40銘柄で24時間の平均から日々の値動きの{k:g}倍以上離れたら戻る向きに{H}時間（同じ時刻は3件まで）",
                       銘柄="上位40銘柄（上場廃止を含む）", 時間足="1時間足", 期間=mm["期間"],
                       コストの前提="片道 BTC・ETH 0.025%・SOL 0.05%・ほか0.10%・買いのスワップ年30%",
                       **{kk: v for kk, v in mm.items() if kk != "期間"},
                       メモ=(f"610通りの決まり探しで前半・後半とも通った系統（ニセ8本では0）。資金の動きにすると安定度 前半{r['前半安定']:.2f}・後半{r['後半安定']:.2f}。"
                            f"3銘柄以上が同時に離れた時 {r['3銘柄以上同時']:+.2f}R・1〜2銘柄だけ {r['1〜2銘柄だけ']:+.2f}R"))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "f8_deep.csv"), index=False)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "f8":
        deep_f8(sys.argv[2], sys.argv[3])
        sys.exit()
    if sys.argv[1] == "report":
        report(sys.argv[2])
        sys.exit()
    cache, out = sys.argv[1], sys.argv[2]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    K = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    os.makedirs(out, exist_ok=True)
    F, NULL, names = build(cache, N, K)
    evaluate(F, NULL, names, out)
    report(out)
