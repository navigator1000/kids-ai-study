"""12個の注文のページ（pf12_orders_page.html）に使う数字を計算して JSON に書く。
使い方: python3 -I project/tools/pf12_page_data.py <研究のキャッシュ> <出力.json> [1日遅れの取引.csv]
1日遅れの取引は、pf12_notify.replay(<キャッシュ>, stale=True) の取引の表（番号・入った時刻・R など）。"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import binance_futures_data as BF  # noqa: E402
import pf12_notify as N  # noqa: E402

cache, out = sys.argv[1], sys.argv[2]
RES = os.path.join(HERE, "..", "research")
START, SPLIT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2026-11-25")
YEARS = (END + pd.Timedelta(days=1) - START).days / 365.25
MONTHS = YEARS * 12

K = {a: pd.read_csv(os.path.join(cache, f"{a}_5m.csv"), index_col=0, parse_dates=True) for a in ("ETH", "SOL", "BTC")}
MET = {a: BF.metrics(cache, a) for a in ("ETH", "SOL", "BTC")}
DV = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
mk = N.Mkt(K, MET, DV, "2020-09-01", END + pd.Timedelta(days=2))
c0, c1 = mk.cycle_of(START - N.DAY), mk.cycle_of(END + N.DAY)


def run_all(ex):
    N.EXIT = ex
    rows, odays = [], {}
    for c in range(c0, c1 + 1):
        for slot in ("morning", "noon", "night"):
            os_, _ = mk.orders(c, slot)
            for o in os_:
                odays.setdefault(o["no"], set()).add(c)
                r = mk.simulate(o)
                if r["state"] != "決済" or not (START <= r["te"] < END + N.DAY):
                    continue
                a = o["coin"]
                Af = mk.U[a]["atr"][r["j"] // 288]          # 検証の表と同じく、入った日の ATR で R を数える
                rows.append(dict(no=o["no"], coin=a, side=o["side"], kind=o["kind"], c=c, b=o["b"], level=o["level"], A=o["A"],
                                 j=r["j"], te=r["te"], tx=r["tx"], e=r["e"], xp=r["xp"], sl=r["sl"], tp=r["tp"], why=r["why"],
                                 R=r["R"] * o["A"] / Af))
    N.EXIT = 279
    return pd.DataFrame(rows), odays


def pf(R):
    R = np.asarray(R, float)
    return float(R[R > 0].sum() / -R[R < 0].sum()) if (R < 0).any() else float("inf")


def dd(y):
    c = np.cumsum(np.asarray(y, float))
    return float(np.max(np.maximum.accumulate(np.r_[0.0, c])[1:] - c)) if len(c) else 0.0


T815, odays = run_all(279)
T500, _ = run_all(240)
T700, _ = run_all(264)
ref = pd.read_csv(os.path.join(RES, "pf12_run_trades.csv"))
ref["te"] = pd.to_datetime(ref["入った時刻（日本時間）"]) - N.JST
ref["tx"] = pd.to_datetime(ref["決済の時刻（日本時間）"]) - N.JST
ref = ref.rename(columns={"R（コスト・スワップ込み）": "R", "円（0.01ロット）": "yen", "番号": "no"})
chk = T815.merge(ref[["no", "te", "R", "yen"]], on=["no", "te"], suffixes=("", "_ref"))
assert len(chk) == len(ref) == len(T815), (len(chk), len(ref), len(T815))
print("R の差（検証の表）最大:", float((chk.R - chk.R_ref).abs().max()))
T815 = chk
rep = pd.read_csv(os.path.join(RES, "pf_search_short_rep.csv"))
stale = pd.read_csv(sys.argv[3]) if len(sys.argv) > 3 else None
orders_csv = pd.read_csv(os.path.join(RES, "pf12_run_orders.csv")).set_index("番号")

picks = []
for p in N.PICKS:
    k = p["no"]
    g = T815[T815.no == k].sort_values("tx")
    a, b = g[g.te < SPLIT], g[g.te >= SPLIT]
    yrs = g.groupby(g.te.dt.year)["yen"].sum()
    why = g.why.value_counts()
    d = dict(no=k, coin=p["coin"], slot=p["slot"], kind=p["kind"], sl=p["sl"], tp=p["tp"],
             n=len(g), per_month=len(g) / MONTHS, order_days=len(odays.get(k, ())) / MONTHS,
             pf=pf(g.R), pf_a=pf(a.R), pf_b=pf(b.R), win=float((g.R > 0).mean() * 100), avgR=float(g.R.mean()),
             yen_yr=float(g.yen.sum() / YEARS), dd=dd(g.yen), worst=float(g.yen.min()), best=float(g.yen.max()),
             years={int(y): float(v) for y, v in yrs.items()},
             why={w: int(why.get(w, 0)) for w in ("損切り", "利確", "8:15に決済")},
             pf500=pf(T500[T500.no == k].R), pf700=pf(T700[T700.no == k].R), pf815=pf(g.R),
             other=float(rep.iloc[k - 1]["もう一方の銘柄のPF"]), base=float(rep.iloc[k - 1]["土台のPF"]),
             orders_csv=float(orders_csv.loc[k, "月あたりの注文の日"]))
    if stale is not None and k in (1, 4, 7, 8):
        s = stale[stale["番号"] == k]
        d["stale_pf"], d["stale_n"] = pf(s.R), len(s)
    # 最近の例：最後に取引があった日の、その番号の取引
    last_c = int(g.c.max())
    ex = []
    for _, r in g[g.c == last_c].sort_values("te").iterrows():
        F = mk.F[r.coin]
        o = dict(side=int(r.side), kind=int(r.kind), level=float(r.level) if r.kind == 1 else None,
                 te=f"{r.te + N.JST:%Y-%m-%d %H:%M}", tx=f"{r.tx + N.JST:%Y-%m-%d %H:%M}", e=float(r.e), xp=float(r.xp),
                 sl=float(r.sl), tp=float(r.tp) if np.isfinite(r.tp) else None, why=r.why, R=float(r.R), yen=float(r.yen), A=float(r.A))
        if r.kind == 1:
            lb = next(q["lb"] for q in N.PICKS if q["no"] == k)
            o["hi"], o["lo"] = float(np.max(F["H"][r.b - lb:r.b])), float(np.min(F["L"][r.b - lb:r.b]))
            o["until"] = f"{mk.bar_time(r.b + min(48, (((r.c + 1) * 288 + 240) - r.b) // 2)) + N.JST:%H:%M}"
        else:
            o["px_before"] = float(F["C"][r.b - 1])
            if p.get("dirn") == "ma20":
                o["ref"] = float(np.mean(F["C"][r.b - 5760:r.b]))
            elif p.get("dirn") == "mom24":
                o["ref"] = float(F["C"][r.b - 289])
            elif p.get("dirn") == "crowd":
                o["ref"] = float(mk.crowd_h[r.coin].reindex([mk.bar_time(r.b - 1)], method="ffill").iloc[0])
        o["day"] = f"{mk.d0 + N.SH * N.B5 + last_c * N.DAY + N.JST:%Y-%m-%d}"
        ex.append(o)
    d["example"] = ex
    picks.append(d)

# 12個まとめて（日ごとの円の積み上げ）
allr = T815.sort_values("tx")
day = (allr.tx + N.JST).dt.normalize()
cum = allr.groupby(day)["yen"].sum().cumsum()
cum = cum.reindex(pd.date_range(cum.index[0], cum.index[-1], freq="D")).ffill()
peak = cum.cummax()
ddv = peak - cum
i1 = ddv.idxmax()
i0 = cum[:i1].idxmax()
total = dict(n=len(allr), pf=pf(allr.R), pf_a=pf(allr[allr.te < SPLIT].R), pf_b=pf(allr[allr.te >= SPLIT].R),
             yen_yr=float(allr.yen.sum() / YEARS), dd=float(ddv.max()), dd_from=f"{i0:%Y-%m-%d}", dd_to=f"{i1:%Y-%m-%d}",
             years={int(y): float(v) for y, v in allr.groupby(allr.te.dt.year)["yen"].sum().items()},
             win=float((allr.R > 0).mean() * 100),
             series=[[f"{t:%Y-%m-%d}", round(float(v))] for t, v in cum.items()])
tr = allr.sort_values("tx")
cy = tr.yen.cumsum().to_numpy()
pk = np.maximum.accumulate(np.r_[0.0, cy])[1:]
it = int(np.argmax(pk - cy))
ip = int(np.argmax(cy[:it + 1])) if it > 0 else 0
t_lo, t_hi = tr.tx.iloc[it] + N.JST, tr.tx.iloc[ip] + N.JST
total.update(dd_trade=float((pk - cy).max()), dd_from=f"{t_hi:%Y-%m-%d}", dd_to=f"{t_lo:%Y-%m-%d}",
             dd_label=f"{t_hi:%Y}年{t_hi.month}月〜{t_lo.month}月" if t_hi.year == t_lo.year else f"{t_hi:%Y}年{t_hi.month}月〜{t_lo:%Y}年{t_lo.month}月")
if stale is not None:
    total["stale_pf"] = pf(stale.R)
    total["stale_n"] = len(stale)
json.dump(dict(picks=picks, total=total, years=YEARS), open(out, "w"), ensure_ascii=False, indent=1)
for d in picks:
    print(d["no"], d["coin"], d["n"], round(d["pf"], 2), round(d["pf_a"], 2), round(d["pf_b"], 2), round(d["yen_yr"]), round(d["dd"]),
          "exit", round(d["pf500"], 2), round(d["pf700"], 2), "why", d["why"], "days/m", round(d["order_days"], 1), d["orders_csv"])
print("total", total["n"], round(total["pf"], 2), round(total["yen_yr"]), round(total["dd"]), round(total["dd_trade"]), total["dd_from"], total["dd_to"], total["dd_label"], total["years"])
