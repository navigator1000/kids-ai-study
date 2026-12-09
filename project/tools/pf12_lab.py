"""PF1.5探しの「落ち込みの小さい12個（基準3）」を、人が回せる形にした時の確かめ。

- 決済を日本時間5時（元の形）から、朝7時・朝8時15分にずらした時
- A（直前の高値・安値への逆指値）で、取引の向きに条件があるもの（2番・12番）を、
  条件に合う側だけの逆指値にした時（元の形は上下両方に置き、先に届いた方の向きで条件を見る）
- 同時に持つ数・同時の損切りの合計（R と、0.01ロット固定の円）
- 0.01ロット固定で回した時の、年ごとの円と、円での最大の落ち込み

- 上下に置く逆指値を別々の注文（OCOなし）にした時・同じ注文を1つにまとめた時・ETHの4つ・22時半なしの9個（extra）
- 前向きの記録（3か月・半年・1年）で、PF・落ち込みがどこまでぶれるか（日ごとのくじ引き。extra）

python3 -I project/tools/pf12_lab.py <キャッシュ>          # 決済時刻・片側の逆指値・注文の日
python3 -I project/tools/pf12_lab.py <キャッシュ> extra    # 手で回す形と、記録の止め方の目安
python3 -I project/tools/pf12_lab.py <キャッシュ> trades   # 手で回す形の取引の一覧（pf12_run_trades.csv）
"""
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pf1_lab as P  # noqa: E402
import z1_lab as Z1  # noqa: E402
import z2_lab as Z2  # noqa: E402
from pf1_lab import XL, cat  # noqa: E402

RES = os.path.join(HERE, "..", "research")
RE_A = re.compile(r"A (\d+:\d+)に直前(\d+)時間の高値・安値へ逆指値・損切りATR×([\d.]+)・(?:利確ATR×([\d.]+)|利確なし)")
RE_B = re.compile(r"B (\d+:\d+)に成行：(.+)・損切りATR×1・(?:利確ATR×([\d.]+)|利確なし)")
LOT = {"ETH": 1.0, "SOL": 10.0}          # Vantage の1ロット（ETH 1枚・SOL 10枚）
EXITS = {"日本時間5時（元の形）": 240, "朝7時": 264, "朝8時15分": 279}   # UTCの日の中の5分足の番号
SIDE_COND = {"BTCの前の日の向きと逆": ("btc1", -1), "5日の値動きと同じ向き": ("mom5", 1)}


def last_at(X, a, bod, ex):
    d = np.arange(X[a]["nd"])
    b = d * 288 + bod
    return b, np.where(bod >= ex, (d + 1) * 288 + ex, d * 288 + ex)


def b_side(ctx, a, b, rn):
    """pf1_lab.fam_b と同じ向きの決め方。"""
    X, DI = ctx["X"], ctx["DI"]
    C = X[a]["F"]["C"]
    N = len(C)
    bi = np.clip(b, 290 * 20, N - 1)
    valid = (b >= 5760 + 1) & (b < N)
    with np.errstate(invalid="ignore"):
        if rn.startswith("全体の口座のロング比率の逆張り"):
            cr = DI[f"crowd_{a}"][bi - 1]
            sd = np.where(cr >= 0.7, -1, np.where(cr <= 0.3, 1, 0))
        elif rn.startswith("20日平均の側"):
            cs = np.cumsum(np.nan_to_num(C))
            sd = np.where(valid, np.sign(C[bi - 1] - (cs[bi - 1] - cs[bi - 1 - 5760]) / 5760), 0)
        elif rn in ("直前24時間の向き", "直前24時間の逆"):
            sd = np.where(valid, np.sign(C[bi - 1] - C[bi - 1 - 288]), 0) * (1 if rn.endswith("向き") else -1)
        else:
            raise ValueError(rn)
    return np.nan_to_num(sd).astype(np.int64)


def make_base(ctx, a, name, ex, one_side=None):
    """土台の取引を、決済の時刻 ex（UTCの日の中の足の番号）で計算し直す。one_side は A の片側だけの逆指値（日ごとの向き）。"""
    X = ctx["X"]
    F = X[a]["F"]
    N = len(F["O"])
    m = RE_A.match(name)
    if m:
        bod, lb, slk, tpk = P.TIMES[m[1]], int(m[2]) * 12, float(m[3]), float(m[4] or 0)
        b, last0 = last_at(X, a, bod, P.EXIT_BOD)
        _, last = last_at(X, a, bod, ex)
        bi = np.minimum(b, N - 1)
        hi = pd.Series(F["H"]).rolling(lb).max().shift(1).to_numpy()[bi]
        lo = pd.Series(F["L"]).rolling(lb).min().shift(1).to_numpy()[bi]
        if one_side is not None:
            cd = np.clip((b - P.SH) // 288, 0, len(one_side) - 1)
            s = np.nan_to_num(one_side[cd])
            hi, lo = np.where(s > 0, hi, np.nan), np.where(s < 0, lo, np.nan)
        watch = np.minimum(48, (last0 - b) // 2)          # 逆指値を置いておく時間は元の形と同じ
        return P.sim(X, a, b, 1, up=hi, dn=lo, slk=slk, tpk=tpk, watch=watch, last=last)
    m = RE_B.match(name)
    if m:
        bod, tpk = P.TIMES[m[1]], float(m[3] or 0)
        b, last = last_at(X, a, bod, ex)
        return P.sim(X, a, b, 0, sd=b_side(ctx, a, b, m[2]), slk=1.0, tpk=tpk, last=last)
    if name.startswith("D WC03b"):
        sm = X[a]["sm"]
        t = XL.D0 + pd.Timedelta(minutes=5 * P.SH) + pd.to_timedelta(np.arange(sm), unit="D") - pd.Timedelta(minutes=5)
        r = Z2.rank_now(ctx["Gb"].reindex(t, method="ffill").to_numpy())
        side = -np.where(r >= 0.8, 1, np.where(r <= 0.2, -1, 0))
        d = np.arange(len(side))
        k = side != 0
        T = Z1.oco(X, a, P.SH + d[k] * 288, 0, 1.0, 2.0, XL.XS + (ex - P.EXIT_BOD), watch=1, sides=side[k])
        return T[(T.te >= XL.START) & (T.te < XL.END + pd.Timedelta(days=1))].reset_index(drop=True)
    raise ValueError(name)


def slk_of(name):
    m = re.search(r"損切りATR×([\d.]+)", name)
    return float(m[1]) if m else 1.0


def picks(ctx, ex, one_side):
    S = pd.read_csv(os.path.join(RES, "pf_search_short_rep.csv"))
    out = []
    for i, r in S.iterrows():
        a, base, cond = r["銘柄"], r["土台"], r["条件"]
        os_ = None
        if one_side and base.startswith("A "):
            for lab, (f, sg) in SIDE_COND.items():
                if lab in cond:
                    os_ = sg * ctx["FT"][a][f]
        T = P.subset({(a, base): make_base(ctx, a, base, ex, os_)}, ctx["FT"], a, base, cond).copy()
        T["no"], T["slk"] = i + 1, slk_of(base)
        out.append(T)
    return S, out


def yen(T, fx):
    """0.01ロット固定の円（その日のドル円）。"""
    f = fx.reindex(T.te.dt.normalize(), method="ffill").to_numpy() if isinstance(fx, pd.Series) else np.full(len(T), 150.0)
    unit = 0.01 * T.coin.map(LOT).to_numpy() * T.A.to_numpy() * f          # 1R あたりの円
    return P.rr(T) * unit, unit


def together_stats(Ts, fx):
    T = cat(*Ts).sort_values("te", kind="stable").reset_index(drop=True)
    d = P.describe(T)
    y, unit = yen(T, fx)
    o = np.argsort(T.tx.to_numpy(), kind="stable")
    cy = np.cumsum(y[o])
    dd_yen = float(np.max(np.maximum.accumulate(np.r_[0.0, cy])[1:] - cy))
    ev = sorted([(t, 1, i) for i, t in enumerate(T.te)] + [(t, -1, i) for i, t in enumerate(T.tx)], key=lambda z: (z[0], z[1]))
    op, mx, mr, my, risk_y = set(), 0, 0.0, 0.0, T.slk.to_numpy() * unit
    for t, k, i in ev:
        if k > 0:
            op.add(i)
            mx = max(mx, len(op))
            mr = max(mr, float(T.slk.to_numpy()[list(op)].sum()))
            my = max(my, float(risk_y[list(op)].sum()))
        else:
            op.discard(i)
    dup = int(T.duplicated(["coin", "te", "side", "e"]).sum())
    by_y = pd.Series(y).groupby(T.te.dt.year.to_numpy()).sum()
    jst = (T.te + pd.Timedelta(hours=9)).dt.strftime("%H:%M")
    return dict(d, 同時に持つ数の最大=mx, 同時の損切りの合計R最大=round(mr, 1), 同時の損切りの合計円最大=round(my),
                同じ注文の重なり=dup, 円の年平均=round(float(y.sum() / XL.YRS)), 円の最大の落ち込み=round(dd_yen),
                円の年ごと="・".join(f"{k}:{v:+,.0f}" for k, v in by_y.items()),
                入る時刻=" ".join(f"{k}:{v}" for k, v in jst.value_counts().sort_index().items() if v >= 20)), T


def main(cache):
    X, days, fx = XL.load(cache)
    VO = {a: Z2.vol5(cache, a) for a in ("BTC",) + XL.COINS}
    ctx = dict(X=X, DI=P.dir_inputs(cache, X, VO), Gb=Z2.log_ratio(cache, "BTC", "count_long_short_ratio"),
               FT={a: P.feature_table(cache, X, a, VO, P.event_cycles(cache, days)) for a in XL.COINS})
    # 元の形がそのまま出るか（回数・PF が pf_search_short_rep.csv と同じか）
    S, Ts = picks(ctx, P.EXIT_BOD, False)
    for (i, r), T in zip(S.iterrows(), Ts):
        pf = P.pf_of(T)
        assert len(T) == r["回数"] and abs(pf - r["PF"]) < 0.006, (i + 1, len(T), r["回数"], pf, r["PF"])
    print("元の形：12個とも回数・PFが pf_search_short_rep.csv と同じ")
    rows, per = [], []
    for one in (False, True):
        for en, ex in EXITS.items():
            S, Ts = picks(ctx, ex, one)
            st, T = together_stats(Ts, fx)
            nm = f"決済{en}・" + ("2番・12番は片側だけの逆指値" if one else "逆指値は上下（元の形）")
            rows.append(dict(形=nm, **st))
            per.append(dict(形=nm, **{f"{i + 1}": round(P.pf_of(t), 2) for i, t in enumerate(Ts)}))
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    cols = ["形", "回数", "一日の回数", "PF", "前半PF", "後半PF", "年のR", "最大の落ち込みR", "マイナスの年", "同時に持つ数の最大",
            "同時の損切りの合計R最大", "同時の損切りの合計円最大", "同じ注文の重なり", "円の年平均", "円の最大の落ち込み"]
    print(R[cols].to_string())
    print(pd.DataFrame(per).to_string())
    for _, r in R.iterrows():
        print(r["形"], "｜", r["円の年ごと"], "｜", r["入る時刻"])
    R.to_csv(os.path.join(RES, "pf12_run.csv"), index=False)
    pd.DataFrame(per).to_csv(os.path.join(RES, "pf12_run_each.csv"), index=False)
    # 1Rあたりの円（0.01ロット、2024年以降の中央値）
    print("ドル円の型：", type(fx).__name__)
    for a in XL.COINS:
        A = np.asarray(X[a]["atr"], float)
        dts = XL.D0 + pd.Timedelta(minutes=5 * P.SH) + pd.to_timedelta(np.arange(len(A)), unit="D")
        a24 = float(np.nanmedian(A[np.asarray(dts >= pd.Timestamp("2024-01-01"))]))
        fxm = float(fx[fx.index >= "2024-01-01"].median()) if isinstance(fx, pd.Series) else 150.0
        print(f"{a}：ATRの中央値（2024年〜）{a24:,.2f}ドル・ドル円{fxm:.1f} → 0.01ロットで1R（ATR1本分）は約{0.01 * LOT[a] * a24 * fxm:,.0f}円")
    # 片側だけの逆指値が効いているか（2番・12番の土台の取引の数）
    S = pd.read_csv(os.path.join(RES, "pf_search_short_rep.csv"))
    for i in (1, 11):
        r = S.iloc[i]
        a, base, cond = r["銘柄"], r["土台"], r["条件"]
        f, sg = next(v for k, v in SIDE_COND.items() if k in cond)
        T0, T1 = make_base(ctx, a, base, P.EXIT_BOD), make_base(ctx, a, base, P.EXIT_BOD, sg * ctx["FT"][a][f])
        print(f"{i + 1}番の土台：上下に置いた時 {len(T0)}回 → 片側だけ {len(T1)}回（条件を当てる前）")
    # 注文を出す日（条件に合う日）の数：時刻ごと
    orders(ctx, S)


LAB = {lab: (f, kind, i) for f, kind, labs in P.FEATS for i, lab in enumerate(labs)}
OFFSET = {"8:20": 0, "12:30": 50, "22:30": 170}   # 8時20分からの5分足の本数


def orders(ctx, S):
    """日ごと（8時20分区切り）に、その形の注文を出すか。A は条件に合えば逆指値を置く日（届かない日もある）、B・WC03b は成行で入る日。"""
    X, FT = ctx["X"], ctx["FT"]
    rows, ons = [], {}
    for i, r in S.iterrows():
        a, base, cond = r["銘柄"], r["土台"], r["条件"]
        ft = FT[a]
        n = len(ft["atr"])
        cd = np.arange(n)
        mA, mB = RE_A.match(base), RE_B.match(base)
        tn = mA[1] if mA else (mB[1] if mB else "8:20")
        b = P.SH + cd * 288 + OFFSET[tn]
        if mB:
            side = b_side(ctx, a, np.minimum(b, len(X[a]["F"]["C"]) - 1), mB[2]).astype(float)
        elif mA:
            side = None
        else:
            sm = X[a]["sm"]
            t = XL.D0 + pd.Timedelta(minutes=5 * P.SH) + pd.to_timedelta(np.arange(sm), unit="D") - pd.Timedelta(minutes=5)
            rk = Z2.rank_now(ctx["Gb"].reindex(t, method="ffill").to_numpy())
            side = -np.where(rk >= 0.8, 1, np.where(rk <= 0.2, -1, 0)).astype(float)[:n]
        on = np.ones(n, bool) if side is None else (np.nan_to_num(side) != 0)
        for part in cond.split("＋"):
            f, kind, k = LAB[part]
            v = np.asarray(ft[f], float)[:n]
            if kind in ("tri", "bin"):
                on &= v == k
            elif side is None:                      # A：向きは届いた側で決まる → 条件に合う側だけ置く
                on &= (v == 0) if k == 2 else (np.nan_to_num(v) != 0)
            else:
                rel = v * side
                on &= (rel > 0) if k == 0 else ((rel < 0) if k == 1 else (rel == 0))
        day = XL.D0 + pd.Timedelta(minutes=5 * P.SH) + pd.to_timedelta(cd, unit="D") + pd.Timedelta(hours=9)
        inp = np.asarray((day >= XL.START) & (day < XL.END))
        on &= inp
        ons[i + 1] = (tn, on)
        rows.append(dict(番号=i + 1, 銘柄=a, 時刻=tn, 注文を出す日=int(on.sum()), 取引=int(r["回数"]),
                         月あたりの注文の日=round(on.sum() / inp.sum() * 30.4, 1), 届いた割合=round(r["回数"] / max(on.sum(), 1) * 100)))
    O = pd.DataFrame(rows)
    print(O.to_string())
    g = O.groupby("時刻")[["注文を出す日", "取引", "月あたりの注文の日"]].sum()
    print(g.to_string())
    O.to_csv(os.path.join(RES, "pf12_run_orders.csv"), index=False)
    # 時刻ごとに、1つでも注文を出す日（月あたり）と、同じ時刻に出す注文の数の最大
    n_in = int(inp.sum())
    for tn in ("8:20", "12:30", "22:30"):
        M = np.array([on for t, on in ons.values() if t == tn])
        k = M.sum(0)
        print(f"{tn}：1つでも注文を出す日 月{(k > 0).sum() / n_in * 30.4:.1f}日（{(k > 0).mean() * 100 * len(k) / n_in:.0f}%）・"
              f"同じ時刻の注文の数の最大{k.max()}・2つ以上の日 月{(k >= 2).sum() / n_in * 30.4:.1f}日")
    K = np.array([on for _, on in ons.values()]).sum(0)
    print(f"どれか1つでも注文を出す日：月{(K > 0).sum() / n_in * 30.4:.1f}日・1日の注文の数の最大{K.max()}")


ETH4 = (1, 7, 8, 12)
NIGHT = (1, 3, 11)        # 22時半に入るもの


def picks2(ctx, ex, sep):
    """実際に回す形。2番・12番は、条件に合う側だけの逆指値。
    sep なら、上下に置く A（3・5・6・8番）を別々の注文にする（片方が約定しても、もう片方を取り消さない。両方約定しうる）。"""
    S = pd.read_csv(os.path.join(RES, "pf_search_short_rep.csv"))
    FT = ctx["FT"]
    out = []
    for i, r in S.iterrows():
        a, base, cond = r["銘柄"], r["土台"], r["条件"]
        n = len(FT[a]["atr"])
        lab = next((k for k in SIDE_COND if k in cond), None)
        if base.startswith("A ") and lab:
            f, sg = SIDE_COND[lab]
            B = make_base(ctx, a, base, ex, sg * FT[a][f])
        elif base.startswith("A ") and sep:
            B = cat(make_base(ctx, a, base, ex, np.ones(n)), make_base(ctx, a, base, ex, -np.ones(n)))
        else:
            B = make_base(ctx, a, base, ex)
        T = P.subset({(a, base): B}, FT, a, base, cond).copy()
        T["no"], T["slk"] = i + 1, slk_of(base)
        out.append(T)
    return out


def unit_now(X, fx):
    """0.01ロットの1R（ATR1本分）の円。2024年以降のATRとドル円の中央値。"""
    u = {}
    for a in XL.COINS:
        A = np.asarray(X[a]["atr"], float)
        dts = XL.D0 + pd.Timedelta(minutes=5 * P.SH) + pd.to_timedelta(np.arange(len(A)), unit="D")
        u[a] = 0.01 * LOT[a] * float(np.nanmedian(A[np.asarray(dts >= pd.Timestamp("2024-01-01"))])) * float(fx[fx.index >= "2024-01-01"].median())
    return u


def boot(T, u, days, reps=20000, seed=7):
    """日ごとのくじ引き（同じ日の取引はまとめて引く）で、days 日分の記録がどこまでぶれるか。
    「効かない時」は、勝ちの大きさを 1/PF 倍にして、全体のPFを1.0にした形（負け方・回数はそのまま）。円は今の大きさの0.01ロット。"""
    R = P.rr(T)
    y = R * T.coin.map(u).to_numpy()
    d0 = XL.D0 + pd.Timedelta(minutes=5 * P.SH)
    k0 = int((XL.START - d0) // pd.Timedelta(days=1))
    nd = int((XL.END - d0) // pd.Timedelta(days=1)) - k0 + 1
    k = ((T.te - d0) // pd.Timedelta(days=1)).to_numpy().astype(int) - k0
    W, L = np.bincount(k, np.clip(R, 0, None), nd), np.bincount(k, np.clip(-R, 0, None), nd)
    Wy, Ly = np.bincount(k, np.clip(y, 0, None), nd), np.bincount(k, np.clip(-y, 0, None), nd)
    N = np.bincount(k, None, nd)
    idx = np.random.default_rng(seed).integers(0, nd, (reps, days))
    rows = []
    for name, sc in (("効いている時（過去と同じ）", 1.0), ("効かない時（PF1.0）", L.sum() / W.sum())):
        pfs = (W[idx] * sc).sum(1) / L[idx].sum(1)
        def dd(w, l):
            c = np.cumsum(w - l, 1)
            return (np.maximum.accumulate(np.maximum(c, 0), 1) - c).max(1)
        ddr, ddy = dd(W[idx] * sc, L[idx]), dd(Wy[idx] * sc, Ly[idx])
        net = (Wy[idx] * sc - Ly[idx]).sum(1)
        q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
        rows.append(dict(日数=days, 場合=name, 回数の中央値=int(np.median(N[idx].sum(1))),
                         PFの下から5パーセント=round(q(pfs, 5), 2), PFの中央値=round(q(pfs, 50), 2), PFの上から5パーセント=round(q(pfs, 95), 2),
                         PF1未満の割合=round(float((pfs < 1).mean() * 100), 1), PF1_3未満の割合=round(float((pfs < 1.3).mean() * 100), 1),
                         PF1_3以上の割合=round(float((pfs >= 1.3).mean() * 100), 1), PF1_5以上の割合=round(float((pfs >= 1.5).mean() * 100), 1),
                         落ち込みRの中央値=round(q(ddr, 50), 1), 落ち込みRの95パーセント=round(q(ddr, 95), 1), 落ち込みRの99パーセント=round(q(ddr, 99), 1),
                         落ち込み円の中央値=round(q(ddy, 50)), 落ち込み円の95パーセント=round(q(ddy, 95)), 落ち込み円の99パーセント=round(q(ddy, 99)),
                         円の中央値=round(q(net, 50)), 円の下から5パーセント=round(q(net, 5)), マイナスで終わる割合=round(float((net < 0).mean() * 100), 1)))
    return rows


def extra(cache):
    """手で回す形・まとめ方の違いと、前向きの記録の止め方の目安。"""
    X, days, fx = XL.load(cache)
    VO = {a: Z2.vol5(cache, a) for a in ("BTC",) + XL.COINS}
    ctx = dict(X=X, DI=P.dir_inputs(cache, X, VO), Gb=Z2.log_ratio(cache, "BTC", "count_long_short_ratio"),
               FT={a: P.feature_table(cache, X, a, VO, P.event_cycles(cache, days)) for a in XL.COINS})
    u = unit_now(X, fx)
    print("0.01ロットの1R：", {a: round(v) for a, v in u.items()})
    rows, keep = [], {}
    for en, ex in (("日本時間5時（自動売買）", P.EXIT_BOD), ("朝8時15分（手で）", 279)):
        for sep in (False, True):
            Ts = picks2(ctx, ex, sep)
            on = "上下を別々の注文（OCOなし）" if sep else "上下はOCO（元の形）"
            if sep:   # 上下とも約定した日（3・5・6・8番）
                both = {t.no.iloc[0]: int(X4c(t).duplicated().sum()) for t in Ts if len(t) and t.no.iloc[0] in (3, 5, 6, 8)}
                print(en, "上下とも約定した日：", both, "取引：", {t.no.iloc[0]: len(t) for t in Ts if t.no.iloc[0] in (3, 5, 6, 8)})
            for sn, nos in (("12個", range(1, 13)), ("ETHの4つ（1・7・8・12）", ETH4), ("22時半なしの9個", [i for i in range(1, 13) if i not in NIGHT])):
                sub = [t for t in Ts if t.no.iloc[0] in nos]
                for dn, dd in ((("重なりはそのまま", False), ("同じ注文は1つ（0.01ロット）に", True)) if sn == "12個" else (("重なりはそのまま", False),)):
                    use = [cat(*sub).drop_duplicates(["coin", "te", "side", "e"])] if dd else sub
                    st, T = together_stats(use, fx)
                    nm = f"{sn}・決済{en}・{on}・{dn}"
                    rows.append(dict(形=nm, **st))
                    keep[nm] = T
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    cols = ["形", "回数", "一日の回数", "PF", "前半PF", "後半PF", "年のR", "最大の落ち込みR", "マイナスの年", "同時に持つ数の最大",
            "同時の損切りの合計R最大", "同時の損切りの合計円最大", "同じ注文の重なり", "円の年平均", "円の最大の落ち込み"]
    print(R[cols].to_string())
    R.to_csv(os.path.join(RES, "pf12_run_variants.csv"), index=False)
    B = []
    for nm in ("12個・決済日本時間5時（自動売買）・上下はOCO（元の形）・重なりはそのまま", "12個・決済朝8時15分（手で）・上下を別々の注文（OCOなし）・重なりはそのまま",
               "ETHの4つ（1・7・8・12）・決済朝8時15分（手で）・上下を別々の注文（OCOなし）・重なりはそのまま"):
        for dy in (91, 182, 365):
            B += [dict(形=nm, **r) for r in boot(keep[nm], u, dy)]
    B = pd.DataFrame(B)
    print(B.to_string())
    B.to_csv(os.path.join(RES, "pf12_run_boot.csv"), index=False)


def trades(cache):
    """手で回す形（決済は朝8時15分・上下は別々の注文・2番と12番は片側だけ）の取引の一覧。前向きの記録と1回ずつ比べる時に使う。"""
    X, days, fx = XL.load(cache)
    VO = {a: Z2.vol5(cache, a) for a in ("BTC",) + XL.COINS}
    ctx = dict(X=X, DI=P.dir_inputs(cache, X, VO), Gb=Z2.log_ratio(cache, "BTC", "count_long_short_ratio"),
               FT={a: P.feature_table(cache, X, a, VO, P.event_cycles(cache, days)) for a in XL.COINS})
    T = cat(*picks2(ctx, 279, True)).sort_values(["te", "no"], kind="stable").reset_index(drop=True)
    y, unit = yen(T, fx)
    J = lambda t: (t + pd.Timedelta(hours=9)).dt.strftime("%Y-%m-%d %H:%M")  # noqa: E731
    O = pd.DataFrame({"番号": T.no, "銘柄": T.coin, "向き": np.where(T.side > 0, "買い", "売り"), "入った時刻（日本時間）": J(T.te),
                      "決済の時刻（日本時間）": J(T.tx), "入った値段": T.e.round(3), "決済の値段": T.xp.round(3), "ATR": T.A.round(3),
                      "R（コスト・スワップ込み）": P.rr(T).round(3), "円（0.01ロット）": np.round(y).astype(int)})
    O.to_csv(os.path.join(RES, "pf12_run_trades.csv"), index=False)
    print(len(O), "回を pf12_run_trades.csv に書いた")
    last = O[O["入った時刻（日本時間）"] >= "2026-11-01"]
    print(last.to_string())


def X4c(T):
    """同じ日（8時20分区切り）の印。"""
    return pd.Series(list(zip(P.X4.cday(T))))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "extra":
        extra(sys.argv[1])
    elif len(sys.argv) > 2 and sys.argv[2] == "trades":
        trades(sys.argv[1])
    else:
        main(sys.argv[1])
