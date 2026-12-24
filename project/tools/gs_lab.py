#!/usr/bin/env python3
"""仲値の後の売りで、銀行の休みで前にずれたゴトー日は休む（第84部、2026-12-24）。計画書 research/after_fix_shift.md。

使い方：python3 -I -W ignore project/tools/gs_lab.py <bf_lab.py の9つの場所> check|run
"""
import datetime as dt
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD = sys.argv[10]
sys.argv = [*sys.argv[:10], "x"]
import bf_lab as BF                                                      # noqa: E402
MX, stab, r4 = BF.MX, BF.stab, BF.r4
AF = MX.AF
OUT = os.path.join(BF.RES, "after_fix_shift")
FEE, IN, EX = 1.6, (53, 54, 55, 56, 57), (70, 75, 80, 90, 105)
J19, NM = 108, 203                                                       # 月は2010年1月から。2019年1月が108番目、2026年11月までで203か月


def data():
    """1回ずつの表（raw：昔の値段のままの pips、rs：30pips の損切りつき、g・s：今の値段に直したもの）と、1分ごとの始値"""
    *_, T, k, _, _ = BF.leg_b()
    T = T.copy()
    T["k"], T["same"] = k, T.d.dt.day % 5 == 0                           # same：支払日がそのまま銀行の営業日だった日
    P = []
    for md, old in ((MX.OLD, True), (BF._A[5], False)):
        AF.MD = md
        P.append(AF.load([d.date() for d in T.d[(T.d < "2017") == old]])[0])
    return T, np.concatenate(P)


def months(k, v, w=None):
    return np.bincount(k, v if w is None else v * w, 204)[:NM]


def st5(x, x2):
    """2019年から・2021〜23年・2024〜26年・1位と同じ窓・費用2倍"""
    return [stab(x[J19:]), stab(x[J19 + 24:J19 + 60]), stab(x[J19 + 60:]), stab(x[J19 + 53:]), stab(x2[J19:])]


def welch(a, b):
    return (a.mean() - b.mean()) / (a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)) ** .5


def check():
    T, P = data()
    y = T.d.dt.year
    assert np.abs(100 * (P[:, 54] - P[:, 80]) - T.raw).max() < 1e-9
    print("回数", len(T), "　そのままの日", int(T.same.sum()), "　ずれた日", int((~T.same).sum()))
    print(pd.crosstab(y, T.same).T.to_string())
    # ずれた日の数え直し：本当の支払日（5で割り切れる日）が、土日・祝日・年末年始で、その前の営業日がこの日になっているか
    bank, bad = set(AF.G.bank()), 0
    for d in T.d[~T.same & (T.d >= "2017")]:
        q, near = d.date(), []
        for i in range(1, 9):
            e = q + dt.timedelta(days=i)
            if e in bank:
                break
            near.append(e.day % 5 == 0 and e.day != 31)
        bad += not any(near)
    print("ずれた日のうち、すぐ後の休みの中に支払日がない日", bad)
    z = T[(T.d >= "2017") & (T.d < "2026-03-26") & np.isfinite(T.raw)]
    print("第25部の表との照らし合わせ：ずれた日", int((~z.same).sum()), "回", r4(z.raw[~z.same].mean()), "pips（表は202回・2.3）　そのままの日", int(z.same.sum()), "回", r4(z.raw[z.same].mean()), "pips")
    assert bad == 0 and abs(z.raw[~z.same].mean() - 2.3) < .06
    x = months(T.k, T.rs - FEE)
    b1 = BF.leg_b()[0] / 100
    assert np.abs(x - b1).max() < 1e-9
    print("絞らない形の2019年からの安定度", r4(stab(x[J19:]), 3), "（第82部は1.45）")


def run():
    os.makedirs(OUT, exist_ok=True)
    T, P = data()
    y, S = T.d.dt.year.to_numpy(), T.same.to_numpy()
    R = []
    for nm, w in (("2010〜2016年（見ていない）", y <= 2016), ("2017〜2026年11月", y >= 2017), ("全部", y > 0), ("2010〜2013年", y <= 2013), ("2014〜2016年", (y >= 2014) & (y <= 2016)), ("2017〜2021年", (y >= 2017) & (y <= 2021)), ("2022〜2026年11月", y >= 2022)):
        a, b = T[w & S], T[w & ~S]
        R.append(dict(期間=nm, そのままの日の回数=len(a), そのままの日pips=r4(a.rs.mean()), ずれた日の回数=len(b), ずれた日pips=r4(b.rs.mean()), 差pips=r4(a.rs.mean() - b.rs.mean()), t値=r4(welch(a.rs, b.rs)),
                      今の値段でそのままの日=r4(a.s.mean()), 今の値段でずれた日=r4(b.s.mean()), 今の値段での差=r4(a.s.mean() - b.s.mean()), 今の値段でのt値=r4(welch(a.s, b.s))))
    R = pd.DataFrame(R)
    R.to_csv(os.path.join(OUT, "split.csv"), index=False)
    print("費用の前、30pips の損切りつき\n", R.T.to_string(header=False))
    f = lambda w, fee, c="rs": months(T.k, T[c].to_numpy() - fee, w.astype(float))      # noqa: E731
    al = np.ones(len(T), bool)
    W = pd.DataFrame([[*st5(f(w, FEE), f(w, 2 * FEE)), r4((T.rs[w & (y >= 2019)] - FEE).mean()), int((w & (y >= 2019)).sum())] for w in (al, S, ~S)],
                     columns=["二〇一九年から", "二一から二三年", "二四から二六年", "一位の窓", "費用2倍", "一回pips", "回数"], index=["全部のゴトー日", "そのままの日だけ", "ずれた日だけ"]).round(3)
    W.to_csv(os.path.join(OUT, "forms.csv"), index_label="形")
    print(W.to_string())
    G = np.array([[stab(months(T.k, 100 * (P[:, a] - P[:, b]) - FEE, S.astype(float))[J19:]) for b in EX] for a in IN])
    pd.DataFrame(G, index=[f"9時{a}分に売る" for a in IN], columns=[f"10時{b - 60}分に買い戻す" for b in EX]).round(2).to_csv(os.path.join(OUT, "near.csv"))
    rng = np.random.default_rng(84)
    z = np.flatnonzero(S & (y >= 2019))
    F = []
    for _ in range(2000):                                                # 同じ日の、10時半〜23時半のでたらめな時刻に25分だけ売る
        a = rng.integers(90, 870, len(z))
        v = 100 * (P[z, a] - P[z, a + 25])
        F.append(stab(months(T.k.to_numpy()[z], np.nan_to_num(v) - FEE)[J19:]))
    H, yy = [], np.arange(2019, 2027)
    for _ in range(2000):                                                # 年ごとに同じ数の日を、でたらめに休む
        w = np.zeros(len(T), bool)
        for q in yy:
            j = np.flatnonzero(y == q)
            w[rng.choice(j, int((S & (y == q)).sum()), replace=False)] = True
        H.append(stab(f(w, 2 * FEE)[J19:]))
    m, a, b = W.loc["そのままの日だけ"], R.iloc[0], R.iloc[2]
    f95, h95 = np.quantile(F, .95), np.quantile(H, .95)
    ln = [("1. 見ていない2010〜2016年で、そのままの日の方が大きい", f"{a.そのままの日pips:+} 対 {a.ずれた日pips:+}pips（差{a.差pips:+}、t {a.t値}）", a.差pips > 0),
          ("2. 全部の年で差の t 値が2以上", b.今の値段でのt値, b.今の値段でのt値 >= 2),
          ("3. ★の決まり", f"2019年から{m.二〇一九年から:.2f}・2021〜23年{m.二一から二三年:.2f}・2024〜26年{m.二四から二六年:.2f}・費用2倍{m.費用2倍:.2f}", m.二〇一九年から >= 1 and min(m.二一から二三年, m.二四から二六年, m.費用2倍) >= .5),
          ("4. 時刻の運に頼らない", f"25通りの真ん中{np.median(G):.2f}（{G.min():.2f}〜{G.max():.2f}）・でたらめな時刻の95%点{f95:.2f}", np.median(G) >= .8 and stab(f(S, FEE)[J19:]) > f95),
          ("5. でたらめに休むより良い（費用2倍）", f"{stab(f(S, 2 * FEE)[J19:]):.3f} 対 95%点{h95:.3f}（上から{100 * (np.array(H) >= stab(f(S, 2 * FEE)[J19:])).mean():.1f}%）", stab(f(S, 2 * FEE)[J19:]) > h95)]
    pd.DataFrame([dict(線=p, 数字=q, 判定="○" if c else "×") for p, q, c in ln]).to_csv(os.path.join(OUT, "lines.csv"), index=False)
    for q in ln:
        print("○" if q[2] else "×", q[0], "：", q[1])
    o = [q[2] for q in ln]
    print("答え：", "★（仮）" if all(o) else "△のまま、絞らない" if not o[0] else "△のまま（向きは合っている）")


if __name__ == "__main__":
    dict(check=check, run=run)[CMD]()
