"""スプレッドのスクリーンショットが届く前の下準備（2026-12-11）。

1. weekend：土日のスプレッドが平日の m 倍だった時、土日を休む形が良くなるか。
   - 日足の足は朝9時（日本時間）に始まり、翌朝9時に終わる。足の日付の曜日が、日本時間で入る日の曜日。
   - コストは入りと決済で半分ずつ。金曜の足は決済が土曜9時（土日の値）、土曜の足は入りも決済も土日、
     日曜の足は入りが日曜（土日の値）で決済が月曜9時（平日の値）とみなす。
   - 休む形：土日の足に入らない（土日を休む）／金土日の足に入らない（土日のスプレッドに一度も触れない）。
   - 休む決まりはすべての設定に当てはめてから、毎年1月にその時点までの成績で選び直す（ランキングと同じ）。
2. bnb：BNB の往復コストがいくつまでなら、BNB だけ・ETH と BNB・BTC と ETH と BNB の形が使えるか。
   BTC と ETH は見た値（spread_obs.csv の平均）。

どちらもニセ（入る日をずらした比べ）は省き、コスト2倍は入れる。スプレッドがわかったら、その値で
ニセつきの正直な計算をしてランキングに足す。

使い方：python3 -I -W ignore project/tools/prep_lab.py <cache> weekend|dow|bnb
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import wf_lab as WL  # noqa: E402
import rank_lab as RK  # noqa: E402
import s1_lab as L  # noqa: E402
import spread_obs as SO  # noqa: E402

OUT = os.path.join(HERE, "..", "research", "weekend_bnb")
OBS = RK.COST["見た値"]
KS = (1, 3, 10)
MODE = dict(skip=(), m=1.0)
_base = L.base


def base_wk(F, a, st, cost, DR, shift=0):
    """s1_lab.base に、休む曜日と土日のコストの倍率（MODE）を足したもの。"""
    skip = st[6] if len(st) > 6 else MODE["skip"]   # 7つ目があれば、その設定の休む曜日
    R, hit = _base(F, a, st[:6], cost, DR, shift)
    f = F[a]
    dow = f["dow"]
    if skip:
        keep = ~np.isin(dow, skip)
        hit = hit & keep
        R = np.where(keep, R, 0.0)
    m = MODE["m"]
    if m != 1.0:
        k, s = st[0], st[2]
        e = f["o"] if shift else f["o"] + s * k * f["rng"]
        w = np.where(dow == 5, 1.0, np.where((dow == 4) | (dow == 6), 0.5, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            extra = np.nan_to_num((m - 1) * w * cost[a] * e / f["atr"])
        R = np.where(hit, R - extra, R)
    return R, hit


L.base = base_wk


def load(cache, coins):
    """s1_lab.load と同じ特徴を、好きな銘柄で。曜日（日本時間で入る日）も足す。"""
    F = {a: VB.feats(VB.load(cache, a)) for a in coins}
    for f in F.values():
        rv = np.log(pd.Series(f["c"])).diff().rolling(10).std().shift(1)
        f["rv"], f["rvmed"] = rv.to_numpy(), rv.rolling(365, min_periods=200).median().to_numpy()
        f["dow"] = f["idx"].dayofweek.to_numpy()
    b = {x: pd.Series(F["BTC"][x], F["BTC"]["idx"]) for x in ("rv", "rvmed")}
    for f in F.values():
        f["brv"], f["brvmed"] = (b[x].reindex(f["idx"]).to_numpy() for x in ("rv", "rvmed"))
    return F


def family(name, ncoin):
    """RB：値幅ブレイク（工夫なし）。S1W：値幅ブレイク＋S1の工夫（s1_lab と同じ選択肢）。"""
    if name == "RB":
        return [(k, n, s, v, "自分", "なし") for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in VB.VOLS]
    sizes = ("なし", "2連敗で2倍") + (("2連敗で2倍・合わせて",) if ncoin > 1 else ())
    return [(k, n, s, v, dr, z) for k in VB.KS_ for n in VB.NS for s in (1, -1) for v in L.VOLS
            for dr in (("自分", "BTC") if n else ("自分",)) for z in sizes]


def walk(F, DR, cal, coins, ST, cost):
    c2 = {a: 2 * v for a, v in cost.items()}
    R = np.array([L.monthly(F, L.setting_parts(F, coins, st, cost, DR, cal)) for st in ST])
    R2 = np.array([L.monthly(F, L.setting_parts(F, coins, st, c2, DR, cal)) for st in ST])
    out = []
    for K in KS:
        x, pk = WL.walk(R, K)
        x2 = np.full(len(x), np.nan)
        for b, top in pk.items():
            e = min(b + 12, WL.M1)
            x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
        r = WL._row(x)
        out.append(dict(選ぶ数=K, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), **r, コスト2倍=WL._st(x2),
                        年_2023年6月から=float(np.nanmean(x[VB.W0 - 24:]) * 12)))
    return out


def setup(cache, coins):
    F = load(cache, coins)
    DR = L.dirs(F)
    cal = pd.date_range(min(F[a]["idx"][0] for a in F), max(F[a]["idx"][-1] for a in F), freq="D")
    return F, DR, cal


def weekend(cache):
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal = setup(cache, ("BTC", "ETH"))
    # 土日の足の割合と、取引のうち土日に入るものの割合（見た値、工夫なしの値幅ブレイクの例：k0.8・5日平均・買い）
    rows = []
    runs = [("そのまま", (), m) for m in (1.0, 1.5, 2.0, 3.0, 5.0)] + [("土日を休む", (5, 6), m) for m in (1.0, 1.5, 2.0, 3.0)] + \
           [("金土日を休む", (4, 5, 6), 1.0)]
    for fam in ("S1W", "RB"):
        for sn, coins in (("BTCとETH", ("BTC", "ETH")), ("ETHだけ", ("ETH",))):
            ST = family(fam, len(coins))
            for nm, skip, m in runs:
                t = time.time()
                MODE.update(skip=skip, m=m)
                for r in walk(F, DR, cal, coins, ST, OBS):
                    rows.append(dict(形=fam, 銘柄=sn, 休み方=nm, 土日の倍率=m, **r))
                print(fam, sn, nm, m, f"{time.time() - t:.0f}秒", flush=True)
    MODE.update(skip=(), m=1.0)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "weekend.csv"), index=False)
    pd.set_option("display.width", 250)
    print(D[["形", "銘柄", "休み方", "土日の倍率", "選ぶ数", "安定度_2023年6月から", "安定度", "2021-2023", "2024-2026", "コスト2倍"]]
          .round(2).to_string(index=False))


def dow(cache):
    """曜日ごとの取引の成績が年でどう変わったか（工夫なしの値幅ブレイク288通りの平均）と、
    「土日を休む」を選べる設定として足し、毎年選び直す形（正直な確かめ）。"""
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal = setup(cache, ("BTC", "ETH"))
    ST = family("RB", 1)
    rows = []
    for a in ("BTC", "ETH"):
        f = F[a]
        yr = f["idx"].year.to_numpy()
        tot = {}
        for st in ST:
            R, hit = _base(F, a, st, OBS, DR)
            for g, sel in (("平日", f["dow"] < 5), ("土日", f["dow"] >= 5), ("金曜", f["dow"] == 4)):
                for y in range(2019, 2027):
                    m = sel & (yr == y)
                    tot.setdefault((g, y), []).append((R[m].sum() * 0.5, hit[m].sum()))
        for (g, y), v in tot.items():
            v = np.array(v)
            rows.append(dict(銘柄=a, 曜日=g, 年=y, 損益の平均=float(v[:, 0].mean()), 回数の平均=float(v[:, 1].mean())))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "dow_years.csv"), index=False)
    print(D.pivot_table(index=["銘柄", "曜日"], columns="年", values="損益の平均").round(2).to_string())
    out = []
    for fam in ("S1W", "RB"):
        for sn, coins in (("BTCとETH", ("BTC", "ETH")), ("ETHだけ", ("ETH",))):
            ST = [st + (sk,) for st in family(fam, len(coins)) for sk in ((), (5, 6))]
            for m in (1.0, 2.0):
                MODE.update(skip=(), m=m)
                c2 = {a: 2 * v for a, v in OBS.items()}
                R = np.array([L.monthly(F, L.setting_parts(F, coins, st, OBS, DR, cal)) for st in ST])
                R2 = np.array([L.monthly(F, L.setting_parts(F, coins, st, c2, DR, cal)) for st in ST])
                for K in KS:
                    x, pk = WL.walk(R, K)
                    x2 = np.full(len(x), np.nan)
                    for b, top in pk.items():
                        e = min(b + 12, WL.M1)
                        x2[b - 24:e - 24] = R2[top, b:e].mean(axis=0) if len(top) else 0.0
                    share = {2017 + b // 12: float(np.mean([ST[i][6] != () for i in top])) if len(top) else np.nan for b, top in pk.items()}
                    out.append(dict(形=fam, 銘柄=sn, 土日の倍率=m, 選ぶ数=K, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]), **WL._row(x),
                                    コスト2倍=WL._st(x2), **{f"休む_{y}": v for y, v in share.items()}))
    MODE.update(skip=(), m=1.0)
    E = pd.DataFrame(out)
    E.to_csv(os.path.join(OUT, "dow_choice.csv"), index=False)
    pd.set_option("display.width", 250)
    print(E.round(2).to_string(index=False))


def bnb(cache):
    os.makedirs(OUT, exist_ok=True)
    F, DR, cal = setup(cache, ("BTC", "ETH", "BNB"))
    rows = []
    sets = (("BNBだけ", ("BNB",)), ("ETHとBNB", ("ETH", "BNB")), ("BTCとETHとBNB", ("BTC", "ETH", "BNB")))
    for fam in ("RB", "S1W"):
        for sn, coins in sets:
            ST = family(fam, len(coins))
            for cb in (0.0005, 0.0010, 0.0015, 0.0020, 0.0030, round(SO.observed(("BNB",))["BNB"], 6)):   # 最後は見た値
                t = time.time()
                cost = dict(OBS, BNB=cb)
                for r in walk(F, DR, cal, coins, ST, cost):
                    rows.append(dict(形=fam, 銘柄=sn, BNBの往復コスト=100 * cb, **r))
                print(fam, sn, cb, f"{time.time() - t:.0f}秒", flush=True)
    # BNB の1R（ATR）の大きさ：始める資金の目安に使う（ロットの中身は業者で確かめる）
    atr = pd.Series(F["BNB"]["atr"]).dropna().iloc[-1]
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "bnb.csv"), index=False)
    pd.set_option("display.width", 250)
    print("BNB の最近の ATR（ドル）", round(float(atr), 2), "終値", round(float(F["BNB"]["c"][-1]), 2), "0.01ロットの1R（円）", round(RK.yen_r(atr, "BNB")))
    print(D[["形", "銘柄", "BNBの往復コスト", "選ぶ数", "安定度_2023年6月から", "安定度", "2021-2023", "2024-2026", "コスト2倍"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    {"weekend": weekend, "bnb": bnb, "dow": dow}[sys.argv[2]](sys.argv[1])
