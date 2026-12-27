#!/usr/bin/env python3
"""約定の答え合わせ（第261部、2026-12-27）。自分が買えた値段・売れた値段を、公式の始値・終値・後場の始値と比べ、始め方の紙の線に当てはめる。計画書 research/fill_check.md。

使い方
  python3 -I -W ignore project/tools/fill_check.py get <約定の csv> <値段の置き場>              出てくる銘柄の値段だけを取る（数十秒）
  python3 -I -W ignore project/tools/fill_check.py run <約定の csv> <値段の置き場> [<書き出す md>]   数秒

約定の csv（1行目は見出し）：日付,種類,銘柄,売買,値段,量
  日付は約定した日（2027-01-05）。種類は 夜の株・昼の株・昼の株（朝）・高配当株・金・ドル円・ユーロドル。売買は 買い・売り。為替の銘柄は空でよい
何と比べるか
  夜の株の買い＝その日の終値、売り＝その日の始値。昼の株の買い＝12時30分の後場の始値、売り＝その日の終値。昼の株（朝）は1日2回版（第266部）で、買い＝その日の始値。高配当株・金＝その日の終値
  ドル円＝9時54分と10時20分、ユーロドル＝ロンドンの11時と13時（冬は20時と22時、夏は19時と21時）の値段。為替の1分足は直近7日ぶんしか取れない
不利な差をプラスで出す（買いなら高く買った分、売りなら安く売った分）
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

LINE = {"夜の株": (.05, .10), "昼の株": (.03, .03), "昼の株（朝）": (.03, .03)}                       # 往復の平均（%）：ここまで合格、ここを超えたら止める
FX = {"ドル円": ("usdjpy", "JPY=X", 100., "銭"), "ユーロドル": ("eurusd", "EURUSD=X", 10_000., "pips")}


def fetch(job):
    name, sym, q, folder = job
    for w in (0, 2, 6, 15):
        time.sleep(w)
        r = subprocess.run(["curl", "-s", "--compressed", "-m", "30", "-A", "Mozilla/5.0", f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?{q}"], capture_output=True).stdout
        try:
            x = json.loads(r)["chart"]["result"][0]
            x["timestamp"]
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        with open(os.path.join(folder, name + ".json"), "w") as f:
            json.dump(x, f)
        return 1
    print("取れなかった", sym)
    return 0


def read(folder, name):
    p = os.path.join(folder, name + ".json")
    if not os.path.exists(p):
        return None, {}
    x = json.load(open(p))
    q = x["indicators"]["quote"][0]
    t = pd.to_datetime(np.array(x["timestamp"]) + 32400, unit="s")       # 日本時間
    v = pd.DataFrame({k: np.array([np.nan if z is None else z for z in q[k]], float) for k in ("open", "close", "volume")}, index=t)
    return v, {str(pd.to_datetime(int(s["date"]) + 32400, unit="s"))[:10]: s["numerator"] / s["denominator"] for s in x.get("events", {}).get("splits", {}).values()}


def official(folder, F):
    """1行ごとの公式の値段"""
    memo, out = {}, []
    for r in F.itertuples():
        if r.種類 in FX:
            out.append(np.nan)
            continue
        if r.銘柄 not in memo:
            memo[r.銘柄] = read(folder, "d_" + r.銘柄), read(folder, "h_" + r.銘柄)
        (d, cut), (h, _) = memo[r.銘柄]
        noon = r.種類 == "昼の株" and r.売買 == "買い"
        v, p = (h, "open") if noon else (d, "open" if (r.種類, r.売買) in (("夜の株", "売り"), ("昼の株（朝）", "買い")) else "close")
        if v is None:
            out.append(np.nan)
            continue
        k = v[v.index.strftime("%Y-%m-%d") == r.日付]
        k = k[(k.index.hour == 12) if noon else (k.volume > 0)][p].dropna()
        back = np.prod([x for e, x in cut.items() if e > r.日付] or [1.])  # 約定の後に分割があれば、その日の値段に戻す
        out.append(k.iloc[0] * back if len(k) else np.nan)
    return np.array(out, float)


def fx_cost(folder, F):
    """為替：1日の売りと買い戻しを組にして、往復の費用（銭・pips）を出す"""
    rows = []
    for nm, (name, _, unit, word) in FX.items():
        v, _ = read(folder, name)
        for day, G in F[F.種類 == nm].groupby("日付"):
            s, b = (np.average(g.値段, weights=g.量) if len(g) else np.nan for g in (G[G.売買 == "売り"], G[G.売買 == "買い"]))
            if nm == "ドル円":
                t = [pd.Timestamp(f"{day} {x}") for x in ("09:54", "10:20")]
            else:
                t = [pd.Timestamp(f"{day} {x}", tz=ZoneInfo("Europe/London")).tz_convert("Asia/Tokyo").tz_localize(None) for x in ("11:00", "13:00")]
            a, c = (v.open.get(x, np.nan) if v is not None else np.nan for x in t)
            rows.append(dict(日付=day, 種類=nm, 売れた値段=s, 買い戻した値段=b, 公式の売り=a, 公式の買い戻し=c, 往復の費用=unit * ((a - c) - (s - b)), 単位=word))
    return pd.DataFrame(rows)


def judge(kind, x):
    if not np.isfinite(x):
        return "値段が取れない"
    if kind in FX:
        return "○ 合格（1.0まで）" if x <= 1 + 1e-9 else "× 会社を替える（1.0を超えた）"
    ok, stop = LINE[kind]
    return f"○ 合格（{ok:.2f}%まで）" if x <= ok + 1e-9 else (f"× この柱を止める（{stop:.2f}%を超えた）" if x > stop + 1e-9 else "△ 量を増やさずにもう1か月")


def table(folder, F):
    F = F.copy()
    F["公式"] = official(folder, F)
    side = np.where(F.売買 == "買い", 1, -1)
    F["不利な差の円"] = side * (F.値段 - F.公式) * F.量
    F["不利な差"] = 100 * side * (F.値段 / F.公式 - 1)
    S = []
    for kind, G in F[~F.種類.isin(list(FX))].groupby("種類", sort=False):
        b, s = G[G.売買 == "買い"], G[G.売買 == "売り"]
        m = [g.不利な差.mean() if len(g) else 0. for g in (b, s)]
        x = np.nan if G.公式.isna().all() else np.nansum(m)
        same = 100 * (G.値段.sub(G.公式).abs() < .05).sum() / max(G.公式.notna().sum(), 1)
        S.append(dict(種類=kind, 件=len(G), 値段がある=int(G.公式.notna().sum()), 公式と同じ=f"{same:.0f}%", 買い=f"{m[0]:+.3f}%" if len(b) else "—", 売り=f"{m[1]:+.3f}%" if len(s) else "—",
                      往復=f"{x:+.3f}%", 円=round(G.不利な差の円.sum()), 判定=judge(kind, x) if kind in LINE else ("○ 公式と同じ" if abs(x) < .01 else "終値で約定していない日がないかを見る")))
    X = fx_cost(folder, F)
    for kind, G in X.groupby("種類", sort=False) if len(X) else []:
        x = G.往復の費用.mean()
        S.append(dict(種類=kind, 件=len(G), 値段がある=int(G.往復の費用.notna().sum()), 公式と同じ="—", 買い="—", 売り="—", 往復=f"{x:+.2f}{G.単位.iloc[0]}", 円="—", 判定=judge(kind, x) + (f"（まだ{len(G)}回。10回たまるまでは参考）" if len(G) < 10 else "")))
    return F, X, pd.DataFrame(S)


def md(T):
    return "| " + " | ".join(T.columns) + " |\n|" + "---|" * T.shape[1] + "\n" + "\n".join("| " + " | ".join("—" if isinstance(v, float) and not np.isfinite(v) else (f"{v:g}" if isinstance(v, float) else str(v)) for v in r) + " |" for r in T.itertuples(index=False))


def load(path):
    F = pd.read_csv(path, dtype={"日付": str, "銘柄": str}).fillna({"銘柄": ""})
    F["銘柄"] = F.銘柄.str.replace(r"\.0$", "", regex=True)
    bad = F[~F.種類.isin([*LINE, *FX, "高配当株", "金"]) | ~F.売買.isin(["買い", "売り"]) | ~(F.値段 > 0) | ~(F.量 > 0)]
    if len(bad):
        sys.exit("×× 読めない行がある\n" + bad.to_string())
    return F


def main():
    cmd, path, folder, *rest = sys.argv[1:]
    F = load(path)
    if cmd == "get":
        os.makedirs(folder, exist_ok=True)
        code = sorted(set(F[~F.種類.isin(list(FX))].銘柄))
        noon = sorted(set(F[F.種類 == "昼の株"].銘柄))
        job = [(f"d_{c}", c + ".T", "range=6mo&interval=1d&events=div%2Csplit", folder) for c in code] + [(f"h_{c}", c + ".T", "range=6mo&interval=60m", folder) for c in noon]
        job += [(FX[k][0], FX[k][1], "range=7d&interval=1m", folder) for k in FX if (F.種類 == k).any()]
        with ThreadPoolExecutor(6) as p:
            print(f"取れた {sum(p.map(fetch, job))}／{len(job)}")
        return
    F, X, S = table(folder, F)
    far = F[(F.不利な差.abs() >= .005) | F.公式.isna()] if len(F) else F
    far = far[~far.種類.isin(list(FX))][["日付", "種類", "銘柄", "売買", "値段", "公式", "量", "不利な差", "不利な差の円"]].round(3)
    text = f"# 約定の答え合わせ（{F.日付.min()}〜{F.日付.max()}）\n\n" + md(S) + "\n\n不利な差はプラス、有利な差はマイナス。\n"
    text += "\n## 公式の値段と違った約定\n\n" + (md(far) if len(far) else "1件もなかった。") + "\n"
    if len(X):
        text += "\n## 為替（1日ごと）\n\n" + md(X.round(5)) + "\n"
    print(text)
    if rest:
        open(rest[0], "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
