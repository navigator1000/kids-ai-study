#!/usr/bin/env python3
"""注文・決済が遅れた時の崩れ方（2026-12-21、計画書 research/order_delay.md）。

RB2-BE-1（9時と21時の回）・RB-BE-1（9時の回だけ）で、選ぶ設定は遅れなしのまま、回の始まりから X 分遅れて逆指値を置き、
24時間後から X 分遅れて決済した時の損益を Binance の15分足で数え直す。置く時に値段がもう線を越えていたら、
A：見送る／B：成行で入る／C：線の値段に指値を置いて戻るのを待つ。費用は Vantage の仕様どおり、スワップは入った時刻で数える。
遅れなしの損益は今までの日足の損益。遅れの分の差は15分足どうしで出して足し、15分足が欠ける日は差を0にする。

使い方：python3 -I -W ignore project/tools/od_lab.py <cache_bw> run
       python3 -I -W ignore project/tools/od_lab.py <cache_bw> noise   後から足した確かめ（判定は変えない）：遅れなしとの月の差の t値（noise.csv）
       python3 -I -W ignore project/tools/od_lab.py <cache_bw> by_session   後から足した確かめ（判定は変えない）：9時の回と21時の回に分ける（by_session.csv）
"""
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sw_lab as SW  # noqa: E402  （読み込むと、L.base が時刻で数えたスワップに、TL.load が15分足の pre つきに替わる）

V, VS, C2, TL, L, P, RK, CB, WL = SW.V, SW.VS, SW.C2, SW.TL, SW.L, SW.P, SW.RK, SW.CB, SW.WL
OUT = os.path.join(HERE, "..", "research", "order_delay")
COINS = SW.COINS
FORMS = {"RB2-BE-1": (0, 12), "RB-BE-1": (0,)}
REF = {"RB2-BE-1": 1.475, "RB-BE-1": 1.323}   # swap_time の「時刻で数えたスワップ」
EXT = 8                                        # 次の日の15分足を何本まで見るか（120分）
RULES = {"A": "見送る", "B": "成行で入る", "C": "線の値段で指値"}
D0, D1 = pd.Timestamp("2019-01-01"), pd.Timestamp("2026-12-01")
NM = 95
SKIPS, NDRAW = (0.1, 0.3), 200


def scenarios():
    """(名前, 入りの遅れ, 出の遅れ, 決まり)。遅れは15分足の本数。"""
    out = [("遅れなし", 0, 0, "-")]
    out += [(f"両方{m}分・{RULES[r]}", m // 15, m // 15, r) for m in (15, 30, 60, 120) for r in RULES]
    out += [(f"入りだけ{m}分・{RULES[r]}", m // 15, 0, r) for m in (30, 60) for r in RULES]
    out += [(f"出だけ{m}分", 0, m // 15, "-") for m in (30, 60)]
    return out


_PATH = {}


def paths(cache, a, h, f):
    """日ごとの15分足（その回の96本＋次の日の EXT 本）、全部そろう日の印、サーバーの0時の位置（回の始まりから何本目か）。"""
    key = (cache, a, h)
    if key not in _PATH:
        d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
        d = d[~d.index.duplicated()].sort_index()
        t = d.index - pd.Timedelta(hours=h)
        day = t.floor("D")
        pos = ((t - day) // pd.Timedelta(minutes=15)).to_numpy().astype(int)
        idx = pd.DatetimeIndex(f["idx"])
        row = idx.get_indexer(day)
        ok = row >= 0
        nxt = idx.get_indexer(idx + pd.Timedelta(days=1))
        M = {}
        for col in ("open", "high", "low", "close"):
            A = np.full((len(idx), 96), np.nan)
            A[row[ok], pos[ok]] = d[col].to_numpy()[ok]
            X = np.full((len(idx), 96 + EXT), np.nan)
            X[:, :96] = A
            X[nxt >= 0, 96:] = A[nxt[nxt >= 0], :EXT]
            M[col] = X
        full = np.logical_and.reduce([np.isfinite(M[c]).all(axis=1) for c in M])
        roll = (idx + pd.Timedelta(hours=17)).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)
        rpos = ((roll - (idx + pd.Timedelta(hours=h))) // pd.Timedelta(minutes=15)).to_numpy().astype(int)
        assert ((rpos > EXT) & (rpos < 96)).all()
        _PATH[key] = (M, full, rpos)
    return _PATH[key]


def sim(f, M, rpos, st, xin, xout, rule, cost, new):
    """15分足で数えた毎日の R と、入った印・置く時に線を越えていた印・入り値。"""
    k, s = st[0], st[2]
    T = f["o"] + s * k * f["rng"]
    W = 96 + min(xin, xout)   # 注文が有効な終わり（両方遅れる時は決済する時まで、片方だけの時は回の終わり）
    ext, opp = (M["high"], M["low"]) if s > 0 else (M["low"], M["high"])
    with np.errstate(invalid="ignore"):
        beyond = (s * (M["open"][:, xin] - T) >= 0) if xin else np.zeros(len(T), bool)
        hm = s * (ext[:, xin:W] - T[:, None]) >= 0
        reach, first = hm.any(axis=1), xin + hm.argmax(axis=1)
        e, ep = T.copy(), first
        if rule == "B":
            e, ep = np.where(beyond, M["open"][:, xin], T), np.where(beyond, xin, first)
            trade = beyond | reach
        elif rule == "C":
            bm = s * (opp[:, xin:W] - T[:, None]) <= 0
            trade = np.where(beyond, bm.any(axis=1), reach)
            ep = np.where(beyond, xin + bm.argmax(axis=1), first)
        else:
            trade = ~beyond & reach
        xp = M["close"][:, 96 + xout - 1]
        pays = (s > 0) & (ep < rpos)
        R = (s * (xp - e) - cost * e - pays * new * e) / f["atr"]
    return np.where(trade, np.nan_to_num(R), 0.0), trade, beyond, e, T


def ok_mask(F, a, st, cost, DR):
    """線の高さ以外の条件を満たす日（注文を置く日）。s1_lab.base に、高値＝∞・安値＝−∞ の日足を渡して出す。"""
    f = dict(F[a])
    f["h"], f["l"] = np.full(len(f["o"]), np.inf), np.full(len(f["o"]), -np.inf)
    return VS._prev({a: f}, a, st, cost, DR)[1]


_DAY = {}


def day_rows(S, cache, h, t, a, cost, scen):
    """1つの回・設定・銘柄の毎日の、遅れなしと遅れた時の R（コスト2倍も）。"""
    key = (h, t, a)
    Sh = S[h]
    st, f = Sh.ST[t], Sh.F[a]
    if key not in _DAY:
        c2 = {c: 2 * v for c, v in cost.items()}
        ok = ok_mask(Sh.F, a, st, cost, Sh.DR)
        R1, hit1 = L.base(Sh.F, a, st, cost, Sh.DR)
        R2, _ = L.base(Sh.F, a, st, c2, Sh.DR)
        M, full, rpos = paths(cache, a, h, f)
        new = VS.CUR["rate"][a] / 36000 * np.asarray(VS.CUR["sched"], float)[f["dow"]]
        b1 = sim(f, M, rpos, st, 0, 0, "-", cost[a], new)
        b2 = sim(f, M, rpos, st, 0, 0, "-", c2[a], new)
        assert not (hit1 & ~ok).any()
        _DAY[key] = dict(ok=ok, R1=R1, R2=R2, hit1=hit1, full=full, rpos=rpos, new=new, M=M, b1=b1, b2=b2, c2=c2)
    z = _DAY[key]
    name, xin, xout, rule = scen
    s1 = sim(f, z["M"], z["rpos"], st, xin, xout, rule, cost[a], z["new"])
    s2 = sim(f, z["M"], z["rpos"], st, xin, xout, rule, z["c2"][a], z["new"])
    use = z["full"] & z["ok"]
    Rd = z["R1"] + np.where(use, s1[0] - z["b1"][0], 0.0)
    Rd2 = z["R2"] + np.where(use, s2[0] - z["b2"][0], 0.0)
    trade = np.where(z["full"], s1[1] & z["ok"], z["hit1"])
    beyond = use & s1[2]
    with np.errstate(invalid="ignore", divide="ignore"):
        adv = np.where(beyond & trade, st[2] * (s1[3] - s1[4]) / f["atr"], np.nan)
    return pd.DataFrame(dict(d=pd.DatetimeIndex(f["idx"]), R=Rd, R2=Rd2, trade=trade, beyond=beyond, adv=adv, R1=z["R1"], hit1=z["hit1"],
                             ok=z["ok"], full=z["full"], tr0=z["b1"][1] & z["ok"], R0=np.where(z["ok"], z["b1"][0], 0.0)))


def form_rows(S, cache, hs, cost, scen):
    out = []
    for h in hs:
        pk = WL.walk(S[h].R, 1)[1]
        for y0, y1, top in C2.years(pk):
            for t in top:
                for a in COINS:
                    D = day_rows(S, cache, h, t, a, cost, scen)
                    D = D[(D.d >= max(y0, D0)) & (D.d < min(y1, D1)) & D.ok]
                    out.append(D.assign(h=h, t=t, coin=a, w=1.0 / len(hs) / len(top)))
    T = pd.concat(out, ignore_index=True)
    T["m"] = (T.d.dt.year - 2019) * 12 + T.d.dt.month - 1
    return T


def months(T, col, keep=None):
    wt = T[col].to_numpy() * T.w.to_numpy() * 0.5
    if keep is not None:
        wt = wt * keep
    return np.bincount(T.m.to_numpy(), weights=wt, minlength=NM)[:NM]


def star(r):
    return "★" if (r["安定度_2019年から"] >= 1.0 and r["2021-2023"] >= 0.5 and r["2024-2026"] >= 0.5 and r["コスト2倍"] >= 0.5) else "×"


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    coins = TL.SETS["BTCとETH"]
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    SW.PRECISE["on"] = True
    assert VS._prev.__module__ == "s1_lab" and VS._prev.__name__ == "base"
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
    print("回の準備", f"{time.time() - t0:.0f}秒", flush=True)
    rows, mons, miss, chk = [], {}, [], []
    for form, hs in FORMS.items():
        ref = sum(CB.apply(WL.walk(S[h].R, 1)[1], S[h].R) for h in hs) / len(hs)
        ref2 = sum(CB.apply(WL.walk(S[h].R, 1)[1], S[h].R2) for h in hs) / len(hs)
        base = None
        for scen in scenarios():
            T = form_rows(S, cache, hs, cost, scen)
            x, x2 = months(T, "R"), months(T, "R2")
            r = dict(形=form, 遅れ=scen[0], 入りの遅れ_分=scen[1] * 15, 出の遅れ_分=scen[2] * 15, 決まり=scen[3], **SW.fam_stats(x, x2))
            r["判定"] = star(r)
            tr = T[T.trade]
            r["取引の数"] = int(len(tr))
            r["1取引あたりの平均R"] = float(tr.R.mean())
            r["線を越えていた日"] = int(T.beyond.sum())
            r["越えていた日の遅れなしの平均R"] = float(T.R1[T.beyond & T.hit1].mean()) if T.beyond.any() else np.nan
            r["成行の入り値の不利_平均R"] = float(np.nanmean(T.adv)) if scen[3] == "B" and T.beyond.any() else np.nan
            if base is None:
                base = r
                assert np.abs(x - ref).max() < 1e-9 and np.abs(x2 - ref2).max() < 1e-9, "遅れなしが今までの計算と違う"
                assert abs(r["安定度_2019年から"] - REF[form]) < 1e-3, (form, r["安定度_2019年から"])
                for h in hs:
                    for a in COINS:
                        g = T[(T.h == h) & (T.coin == a)]
                        gf = g[g.full]
                        both = gf[gf.hit1 & gf.tr0]
                        chk.append(dict(形=form, 回=TL.JST[h], 銘柄=a, 注文を置いた日=len(g), 十五分足が欠けて差を0にした日=int((~g.full).sum()),
                                        線に届いたかが食い違う日=int((gf.hit1 != gf.tr0).sum()),
                                        両方で入った日の損益の差の最大_R=float((both.R1 - both.R0).abs().max()) if len(both) else np.nan))
                # 休んだ回（遅れなしの損益から、回ごとにくじで休む）
                sid = T.groupby(["h", "d"]).ngroup().to_numpy()
                for p in SKIPS:
                    rng = np.random.default_rng(zlib.crc32(f"od{form}{p}".encode()))
                    st_, y_, ok_ = [], [], []
                    for _ in range(NDRAW):
                        keep = (rng.random(sid.max() + 1) >= p)[sid].astype(float)
                        q = SW.fam_stats(months(T, "R", keep), months(T, "R2", keep))
                        st_.append(q["安定度_2019年から"])
                        y_.append(q["年"])
                        ok_.append(star(q) == "★")
                    miss.append(dict(形=form, 休む割合=f"{int(p * 100)}%", くじの数=NDRAW, 安定度の真ん中=float(np.median(st_)),
                                     安定度の下から5パーセントの点=float(np.quantile(st_, 0.05)), 一年の増え方の真ん中=float(np.median(y_)),
                                     星のままだった割合=100 * float(np.mean(ok_))))
            r["遅れなしとの差"] = r["安定度_2019年から"] - base["安定度_2019年から"]
            r["一年の増え方の差"] = r["年"] - base["年"]
            rows.append(r)
            mons[f"{form}｜{scen[0]}"] = x
        print(form, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    Rz, Mz, Cz = pd.DataFrame(rows), pd.DataFrame(miss), pd.DataFrame(chk)
    Rz.round(4).to_csv(os.path.join(OUT, "result.csv"), index=False)
    Mz.round(4).to_csv(os.path.join(OUT, "missed.csv"), index=False)
    Cz.round(6).to_csv(os.path.join(OUT, "check.csv"), index=False)
    pd.DataFrame(mons, index=RK.LONG.astype(str)).rename_axis("月").round(4).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(Cz.to_string(index=False))
    print(Rz[["形", "遅れ", "安定度_2019年から", "遅れなしとの差", "2021-2023", "2024-2026", "コスト2倍", "年", "判定", "取引の数",
              "線を越えていた日", "越えていた日の遅れなしの平均R", "成行の入り値の不利_平均R"]].round(3).to_string(index=False))
    print(Mz.round(3).to_string(index=False))


def noise(cache):
    """後から足した確かめ（判定は変えない）：遅れなしとの月の損益の差（95か月）の平均・ばらつき・t値。
    t値の大きさが2に届かなければ、遅れの差はゆらぎの範囲と見る（同じ月の BTC・ETH・2つの回のつながりは月にまとめて吸収する）。"""
    coins = TL.SETS["BTCとETH"]
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    SW.PRECISE["on"] = True
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
    rows = []
    for form, hs in FORMS.items():
        x0 = None
        for scen in scenarios():
            x = months(form_rows(S, cache, hs, cost, scen), "R")
            if x0 is None:
                x0 = x
                continue
            dx = x - x0
            sd = float(dx.std(ddof=1))
            rows.append(dict(形=form, 遅れ=scen[0], 月の差の平均_資金のパーセント=float(dx.mean()), 月の差のばらつき=sd,
                             t値=float(dx.mean() / (sd / np.sqrt(NM))) if sd > 0 else np.nan, 差が出た月=int((np.abs(dx) > 1e-12).sum())))
    Q = pd.DataFrame(rows)
    Q.round(5).to_csv(os.path.join(OUT, "noise.csv"), index=False)
    pd.set_option("display.width", 320)
    print(Q.round(4).to_string(index=False))


def by_session(cache):
    """後から足した確かめ（判定は変えない）：両方遅れた時を、9時の回だけ・21時の回だけに分けて数える。
    2026-12-12 の確かめ（two_sessions.md、ETH だけの形）で「21時の回は遅れに弱い」と出ていたため。"""
    coins = TL.SETS["BTCとETH"]
    VS.CUR.update(VS.VARIANTS["仕様どおり"])
    SW.PRECISE["on"] = True
    cost = dict(V.COST)
    ST = P.family("RB", len(coins))
    S = {h: TL.Session(cache, coins, h, ST, cost) for h in (0, 12)}
    rows = []
    for h in (0, 12):
        x0 = None
        for scen in scenarios():
            if scen[1] != scen[2]:
                continue
            T = form_rows(S, cache, (h,), cost, scen)
            x, x2 = months(T, "R"), months(T, "R2")
            q = SW.fam_stats(x, x2)
            x0 = x if x0 is None else x0
            dx = x - x0
            sd = float(dx.std(ddof=1))
            rows.append(dict(回=TL.JST[h], 遅れ=scen[0], **q, 線を越えていた日=int(T.beyond.sum()),
                             月の差のt値=float(dx.mean() / (sd / np.sqrt(NM))) if sd > 0 else np.nan))
    Q = pd.DataFrame(rows)
    Q.round(4).to_csv(os.path.join(OUT, "by_session.csv"), index=False)
    pd.set_option("display.width", 320)
    print(Q.round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "noise": noise, "by_session": by_session}[sys.argv[2]](sys.argv[1])
