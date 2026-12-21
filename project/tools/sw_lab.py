#!/usr/bin/env python3
"""スワップを約定の時刻から数え直す（2026-12-21、計画書 research/swap_time.md）。

15分足で買いの逆指値に届いた時刻を出し、Vantage のサーバーの0時（ニューヨークの17時。日本時間の朝7時、米国の夏時間は朝6時）
より前に入った買いだけにスワップを払わせる。今までの「仕様どおり」（vs_lab.py）は、買いを全部払うとみなしていた。
15分足が90本そろわない日と、15分足では線に届かない日は、今までどおり払うとみなす。ニセ（始値で入る）は今までどおり払う。

使い方：python3 -I -W ignore project/tools/sw_lab.py <cache_bw> run
       python3 -I -W ignore project/tools/sw_lab.py <cache_bw> precise   後から足した確かめ（判定は変えない）：P5 の2つで
         量を入れ替えたニセを2,000本に増やす（precise.csv）
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cs2v_lab as V  # noqa: E402  （読み込むと vs_lab も読み込まれ、Vantage の仕様どおりのスワップに替えられる）

VS, C2, TL, L, P, RK, VB = V.VS, V.C2, V.TL, V.L, V.P, V.RK, V.VB
CB, WL = VS.CB, VS.WL
OUT = os.path.join(HERE, "..", "research", "swap_time")
KI = {k: i for i, k in enumerate(VB.KS_)}
COINS = ("BTC", "ETH")
FORMS = {"1回": (0,), "2回": (0, 12)}
KS = (1, 3, 5, 10)
CANDS = {"RB": "RB2-BE-1", "S1W": "S1W2-BE-1"}
VARS = {"仕様どおり": False, "仕様どおり・時刻で数えたスワップ": True}
PRECISE = {"on": False}
_PRE, CHECK = {}, []
_load = TL.load


def pre_roll(cache, a, h, f):
    """日ごと・k ごとに、買いの逆指値に届いたのがサーバーの0時より前か（True＝払う）。"""
    key = (cache, a, h)
    if key in _PRE:
        return _PRE[key]
    d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].sort_index()
    t = d.index - pd.Timedelta(hours=h)
    day = t.floor("D")
    pos = ((t - day) // pd.Timedelta(minutes=15)).to_numpy().astype(int)
    idx = pd.DatetimeIndex(f["idx"])
    row = idx.get_indexer(day)
    ok = row >= 0
    H = np.full((len(idx), 96), -np.inf)
    H[row[ok], pos[ok]] = d["high"].to_numpy()[ok]
    O = np.full((len(idx), 96), np.nan)
    O[row[ok], pos[ok]] = d["open"].to_numpy()[ok]
    cnt = np.bincount(row[ok], minlength=len(idx))
    full = cnt >= 90
    cm = np.maximum.accumulate(H, axis=1)
    roll = (idx + pd.Timedelta(hours=17)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
    rpos = ((roll - (idx + pd.Timedelta(hours=h))) // pd.Timedelta(minutes=15)).to_numpy().astype(int)
    assert ((rpos > 0) & (rpos < 96)).all()
    out = np.ones((len(idx), len(VB.KS_)), bool)
    with np.errstate(invalid="ignore"):
        for k, i in KI.items():
            hitm = cm >= (f["o"] + k * f["rng"])[:, None]
            reach = hitm.any(axis=1) & full
            first = np.where(reach, hitm.argmax(axis=1), -1)
            out[:, i] = ~reach | (first < rpos)
        do = np.abs(O[:, 0] / f["o"] - 1)
        dh = np.abs(cm[:, -1] / f["h"] - 1)
    m = full & np.isfinite(do)
    CHECK.append(dict(回=TL.JST[h], 銘柄=a, 日=len(idx), 十五分足が90本以上の日=int(full.sum()),
                      始値が0_05パーセント超ずれる日=int((do[m] > 0.0005).sum()), 高値が0_05パーセント超ずれる日=int((dh[m] > 0.0005).sum()),
                      夏時間の日=int((rpos == rpos.min()).sum())))
    _PRE[key] = out
    return out


def load_sw(cache, coins, h):
    F = _load(cache, coins, h)
    for a, f in F.items():
        f["pre"] = pre_roll(cache, a, h, f)
    return F


TL.load = load_sw


def base_sw(F, a, st, cost, DR, shift=0):
    """vs_lab.base_vs と同じ。PRECISE が入っていて、ずらしていない買いは、サーバーの0時より前に入った日だけスワップを払う。"""
    R, hit = VS._prev(F, a, st, cost, DR, shift)
    if st[2] > 0 and VS.CUR["rate"] is not None:
        f = F[a]
        e = f["o"] if shift else f["o"] + st[0] * f["rng"]
        new = VS.CUR["rate"][a] / 36000 * np.asarray(VS.CUR["sched"], float)[f["dow"]]
        if PRECISE["on"] and not shift:
            new = new * f["pre"][:, KI[st[0]]]
        with np.errstate(invalid="ignore", divide="ignore"):
            adj = np.nan_to_num((new - VS.OLD) * e / f["atr"])
        R = np.where(hit, R - adj, R)
    return R, hit


L.base = base_sw


def trades_k(S, hs, cost):
    """選び直しは K=1。取引に k（線の高さ）と、買いがスワップを払わずに済んだか、済んだスワップ（R）をつける。"""
    out = []
    for h in hs:
        for y0, y1, top in C2.years(S[h].walk(1)[2]):
            for t in top:
                st = S[h].ST[t]
                parts = L.setting_parts(S[h].F, S[h].coins, st, cost, S[h].DR, S[h].cal)
                out += [x.assign(s=st[2], h=h, k=st[0]) for x in L.trades(S[h].F, parts, y0, y1, 1.0 / len(hs) / len(top))]
    T = pd.concat(out, ignore_index=True)
    T["d"] = pd.to_datetime(T.d)
    T = T[(T.d >= "2019-01-01") & (T.d < "2026-12-01")].reset_index(drop=True)
    T["払わずに済んだ"], T["済んだR"] = False, 0.0
    for h in hs:
        for a in COINS:
            f = S[h].F[a]
            i = ((T.h == h) & (T.coin == a) & (T.s > 0)).to_numpy()
            r = pd.DatetimeIndex(f["idx"]).get_indexer(T.d[i])
            kk = T.k[i].map(KI).to_numpy()
            saved = ~f["pre"][r, kk]
            e = f["o"][r] + T.k[i].to_numpy() * f["rng"][r]
            new = VS.RATE[a] / 36000 * np.asarray(VS.FRI3, float)[f["dow"][r]]
            T.loc[i, "払わずに済んだ"] = saved
            T.loc[i, "済んだR"] = np.where(saved, new * e / f["atr"][r], 0.0)
    return T


def fam_stats(x, x2):
    s = RK.stab
    return {"安定度_2019年から": s(x), "2021-2023": s(x[24:60]), "2024-2026": s(x[60:]), "安定度_2023年6月から": s(x[C2.I0:]),
            "年": float(x.mean() * 12), "コスト2倍": s(x2)}


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    n_bn = V.updays(cache)
    ref = pd.read_csv(os.path.join(V.OUT, "result.csv"))
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    cost = dict(V.COST)
    fam_rows, p5_rows, ent_rows, mons, picks = [], [], [], {}, {}
    for var, on in VARS.items():
        PRECISE["on"] = on
        for fam in ("RB", "S1W"):
            ST = P.family(fam, len(coins))
            S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
            for form, hs in FORMS.items():
                for K in KS:
                    pk = {h: WL.walk(S[h].R, K)[1] for h in hs}
                    rid = VS.rid(fam, form, "BTCとETH", K)
                    x = sum(CB.apply(pk[h], S[h].R) for h in hs) / len(hs)
                    x2 = sum(CB.apply(pk[h], S[h].R2) for h in hs) / len(hs)
                    row = dict(スワップ=var, id=rid, 家族=fam, 形=form, 選ぶ数=K, **fam_stats(x, x2))
                    row["判定"] = "★" if (row["安定度_2019年から"] >= 1.0 and row["2021-2023"] >= 0.5 and row["2024-2026"] >= 0.5
                                         and row["コスト2倍"] >= 0.5) else "×"
                    picks[(var, rid)] = pk
                    if on:
                        p0 = picks[("仕様どおり", rid)]
                        row["選んだ設定が変わった年"] = int(sum(list(p0[h][b]) != list(pk[h][b]) for h in hs for b in pk[h]))
                        row["年の数"] = int(sum(len(pk[h]) for h in hs))
                    fam_rows.append(row)
                    mons[f"{rid}｜{var}"] = x
            cand = CANDS[fam]
            T = V.trades(fam, S, S, cost)
            row, mon0, mon1 = V.evaluate(T, n_bn, f"sw{cand}{var}")
            row = dict(候補=f"{cand}×P5", スワップ=var, **row)
            if not on:
                r0 = ref[(ref.候補 == f"{cand}×P5") & (ref.値段 == "A：Binance") & (ref.費用 == "仕様どおり")].iloc[0]
                row["前の確かめとの差"] = max(abs(r0["安定度_2019年から"] - row["安定度_2019年から"]), abs(r0["もとの2019年から"] - row["もとの2019年から"]))
            p5_rows.append(row)
            mons[f"{cand}×P5｜{var}"] = mon1
            if on:
                for form, hs in FORMS.items():
                    rid = VS.rid(fam, form, "BTCとETH", 1)
                    Tk = trades_k(S, hs, cost)
                    lg = Tk[Tk.s > 0]
                    for h in hs:
                        for a in COINS:
                            g = lg[(lg.h == h) & (lg.coin == a)]
                            ent_rows.append(dict(id=rid, 回=TL.JST[h], 銘柄=a, 買いの取引=len(g), 払わずに済んだ取引=int(g.払わずに済んだ.sum()),
                                                 払わずに済んだ割合=100 * float(g.払わずに済んだ.mean()) if len(g) else np.nan,
                                                 済んだスワップ_1年あたり資金のパーセント=float((g.済んだR * g.w * 0.5).sum() / (95 / 12)),
                                                 済んだスワップ_1取引あたりR=float(g.済んだR[g.払わずに済んだ].mean()) if g.払わずに済んだ.any() else np.nan))
            print(var, fam, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    F_, Q, E_ = pd.DataFrame(fam_rows), pd.DataFrame(p5_rows), pd.DataFrame(ent_rows)
    assert (Q.前の確かめとの差.dropna() < 1e-3).all(), "切った時の結果が前の確かめと違う"
    F_.round(4).to_csv(os.path.join(OUT, "family.csv"), index=False)
    Q.round(4).to_csv(os.path.join(OUT, "p5.csv"), index=False)
    E_.round(4).to_csv(os.path.join(OUT, "entry.csv"), index=False)
    pd.DataFrame(CHECK).drop_duplicates().to_csv(os.path.join(OUT, "check.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(pd.DataFrame(CHECK).drop_duplicates().to_string(index=False))
    print(E_.round(3).to_string(index=False))
    W = F_.pivot_table(index="id", columns="スワップ", values=["安定度_2019年から", "2021-2023", "2024-2026", "コスト2倍", "年"], sort=False)
    W.columns = [f"{v}｜{g}" for v, g in W.columns]
    J = F_.pivot_table(index="id", columns="スワップ", values="判定", aggfunc="first", sort=False)
    print(W.round(3).join(J).to_string())
    print(F_[F_.スワップ != "仕様どおり"][["id", "選んだ設定が変わった年", "年の数"]].to_string(index=False))
    print(Q[["候補", "スワップ", "安定度_2019年から", "もとの2019年から", "上乗せ_2019年から", "2021-2023", "2024-2026", "コスト2倍_2019年から",
             "入れ替えたニセの95点", "判定"]].round(3).to_string(index=False))


def precise(cache, nnull=2000):
    """後から足した確かめ（判定は変えない）：P5 の2つで、量を入れ替えたニセを2,000本に増やし、本物以上になった割合を数える（cs2v_lab.precise と同じ）。"""
    import zlib
    coins = TL.SETS["BTCとETH"]
    n_bn = V.updays(cache)
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    cost = dict(V.COST)
    rows = []
    for var, on in VARS.items():
        PRECISE["on"] = on
        for fam, cand in CANDS.items():
            ST = P.family(fam, len(coins))
            S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
            T = V.trades(fam, S, S, cost)
            sz, _ = V.p5_size(T, n_bn)
            mi = ((T.d.dt.year - 2019) * 12 + T.d.dt.month - 1).to_numpy()
            rw = (T.R * T.w * 0.5).to_numpy()
            bc = lambda x: np.bincount(mi, weights=x, minlength=C2.NM)[:C2.NM]  # noqa: E731
            real, base = RK.stab(bc(rw * sz)), RK.stab(bc(rw))
            g = T.groupby(["d", "coin", "s", "h"], sort=False).ngroup().to_numpy()
            gs = pd.Series(sz).groupby(g).first().to_numpy()
            gcoin = pd.Series(T.coin.to_numpy()).groupby(g).first().to_numpy()
            gyr = pd.Series(T.d.dt.year.to_numpy()).groupby(g).first().to_numpy()
            blocks = [np.flatnonzero((gcoin == a) & (gyr == Y)) for a in COINS for Y in range(2019, 2027)]
            rng = np.random.default_rng(zlib.crc32(f"swprecise{cand}{var}".encode()))
            ns = []
            for _ in range(nnull):
                q = gs.copy()
                for bl in blocks:
                    q[bl] = gs[rng.permutation(bl)]
                ns.append(RK.stab(bc(rw * q[g])))
            ns = np.array(ns)
            rows.append(dict(候補=f"{cand}×P5", スワップ=var, 本物=real, もとの手法=base, ニセの本数=nnull, ニセの平均=float(ns.mean()),
                             ニセの95点=float(np.quantile(ns, 0.95)), ニセが本物以上の割合=100 * float((ns >= real).mean())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "precise.csv"), index=False)


if __name__ == "__main__":
    {"run": run, "precise": precise}[sys.argv[2]](sys.argv[1])
