"""第272部：注文表のとおりに売り買いした全部の取引（research/audit_n5/trades_*.csv、形 N5 夕方版、2019〜2026年）から、使う人がまちがえやすい2つを数える。
  1. 同じ銘柄を、高配当株としても持っている日が、1年に何日あるか（「持っている数を全部売る」と、高配当株まで売ってしまう日）
  2. 証券会社の画面の「実現損益」と、本当のもうけの差（同じ日に売って買うと、買いが先にあったとみなして平均の値段で計算される）
  python3 -I -W ignore project/tools/tx_lab.py
結果：research/read_through.md"""
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
T = pd.concat([pd.read_csv(f, dtype={"銘柄": str}) for f in sorted(glob.glob(os.path.join(HERE, "../research/audit_n5/trades_*.csv")))])
T = T[T["種類"].isin(["夜の株", "昼の株", "高配当株"])].copy()
T["銘柄"] = T["銘柄"].str.replace(".0", "", regex=False)


def both():
    H = T[T["種類"] == "高配当株"]
    for kind in ("昼の株", "夜の株"):
        R = T[T["種類"] == kind][["銘柄", "買った日", "売った日"]].rename(columns={"買った日": "b", "売った日": "s"})
        M = R.merge(H[["銘柄", "買った日", "売った日"]], on="銘柄")
        X = M[(M["買った日"] < M.s) & (M["売った日"] > M.s)]
        print(f"{kind}を売る日に、同じ銘柄を高配当株としても持っている：{X.s.nunique()}日（1年に{X.s.nunique() / (R.s.nunique() / 245):.1f}日）、"
              f"同じ引けで高配当株も売る {(M['売った日'] == M.s).sum()}件、同じ引けで高配当株も買う {(M['買った日'] == M.b).sum()}件")


def screen():
    U = T[T["分割"] == 1].copy()
    U["b"], U["s"] = U["量"] * U["買値"], U["量"] * U["売値"]
    N = U[U["種類"] == "夜の株"]
    a = N.merge(N[["銘柄", "買った日"]].rename(columns={"買った日": "x"}), left_on=["銘柄", "売った日"], right_on=["銘柄", "x"], how="left").x.notna().mean()
    print(f"朝に売った夜の株を、その日の引けでまた買う割合 {100 * a:.1f}%")
    buy, sell, hold, out = ({k: g for k, g in U.groupby([d, "銘柄"])[["量", y]].sum().groupby(level=0)} for d, y in (("買った日", "b"), ("売った日", "s"))), None, {}, {}
    buy, sell = buy
    for d in sorted(set(buy) | set(sell)):
        for (_, c), (q, y) in zip(buy[d].index, buy[d].to_numpy()) if d in buy else ():
            hold[c] = np.add(hold.get(c, (0., 0.)), (q, y))
        for (_, c), (q, y) in zip(sell[d].index, sell[d].to_numpy()) if d in sell else ():
            n, cost = hold[c]
            out[d] = out.get(d, 0.) + y - q * cost / n
            hold[c] = (n - q, cost - q * cost / n)
            if hold[c][0] < 1e-6:
                hold.pop(c)
    X = pd.DataFrame({"画面": pd.Series(out), "本当": (U["s"] - U["b"]).groupby(U["売った日"]).sum()}).fillna(0.)
    X = X[X.index >= "2019-01-01"]
    for nm, Y in (("1日", X), ("1か月", X.groupby(X.index.str[:7]).sum())):
        e = (Y["画面"] - Y["本当"]).abs()
        print(f"{nm}：本当のもうけの平均 {Y['本当'].mean():,.0f}円、差の大きさの真ん中 {e.median():,.0f}円、いちばん大きい差 {e.max():,.0f}円、"
              f"勝ち負けが逆に見える割合 {100 * (np.sign(Y['画面']) != np.sign(Y['本当'])).mean():.1f}%、合計 {Y['画面'].sum():,.0f}円と{Y['本当'].sum():,.0f}円")


both()
screen()
