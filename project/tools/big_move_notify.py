#!/usr/bin/env python3
"""BTCが大きく動きそうな時（DVOLの急な上げ）を LINE で知らせる（検証は bm1〜bm3_lab.py、まとめは project/research/big_move.md）。

決まり：DVOL（Deribit が出す、オプションの値段から見たBTCの予想の値動き。1時間足）の12時間の上げ（ポイント）が、
  過去1年（8,760時間）の中で上から2%に入ったら送る。1回送ったら24時間は送らない。毎時、終わった足だけで確かめる。
  検証（2021年9月〜2026年11月）では134回出て、24時間以内にふだんの2倍以上動いたのは59回（44%）。同じ時期のふだんは18%。
  合図の半分ほどは、もう大きく動いている最中に出る。文面では「前触れ」（まだ動いていない）と「続きそう」（もう動いている）を書き分ける。
ふだんの動き：過去30日の「24時間以内に今の値段から上下どちらかに動いた大きさ」の中央値（判定の時刻までに終わった分だけ）。
値段は Binance の BTCUSDT（現物）の1時間足、DVOL は www.deribit.com。今のLINE通知（R02）・練習の通知とは別。
記録：合図を送ったら --log の CSV に1行足す。24時間たったら、そのあとの動きと当たりかを書き足す。

使い方:
  python3 project/tools/big_move_notify.py                          今の状態を表示するだけ（送らない・記録しない）
  python3 project/tools/big_move_notify.py --send --log <csv>       合図が出ていれば LINE に送って記録する（出ていなければ記録の当たりだけ書き足す）
  python3 project/tools/big_move_notify.py --now "2026-11-21 11:05"  その時刻（UTC）に動かしたことにする（試し）
  python3 project/tools/big_move_notify.py replay <キャッシュ>       過去のデータで1時間ずつ流し、検証（bm3_lab）の合図と同じか確かめる
"""
import argparse
import csv
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import line_notify as LN  # noqa: E402
import marketdata as MD  # noqa: E402

RULE_H, TOP = 12, 0.02                 # DVOLの12時間の上げが、過去1年の上から2%
YEAR, COOL, HZ = 24 * 365, 24, 24      # 1年（時間）・送らない間（時間）・先を見る時間
PAST = dict(n=134, hit=59, base=18)    # replay（2021年9月〜2026年11月を続けて流した合図）の数。base は bm3_lab の同じ月のふだんの当たり（%）
H1, JST = pd.Timedelta(hours=1), pd.Timedelta(hours=9)
WD = "月火水木金土日"
FIELDS = ["合図（日本時間）", "足（UTC）", "状態", "DVOL", "12時間の上げ", "上げの順位（上から%）", "値段", "24時間の変化%", "24時間の値幅の順位",
          "ふだんの動き%", "送信", "その後24時間の動き%", "ふだんの何倍", "当たり"]


# ---------------------------------------------------------------- データ
def full_hours(btc):
    """抜けた時間は前の終値で埋める（検証の bm1_lab.hourly と同じ）。"""
    btc = btc.reindex(pd.date_range(btc.index[0], btc.index[-1], freq="1h"))
    btc["close"] = btc["close"].ffill()
    for c in ("open", "high", "low"):
        btc[c] = btc[c].fillna(btc["close"])
    return btc


def fetch_btc(t_dec, days=372):
    df = MD.binance_klines("BTCUSDT", "1h", (t_dec - pd.Timedelta(days=days)).strftime("%Y-%m-%d"))
    idx = pd.DatetimeIndex(df.index)
    df.index = idx.tz_localize(None) if idx.tz is not None else idx
    return full_hours(df[df.index < t_dec])


def fetch_dvol(t_dec, days=372):
    """DVOL の1時間足の終値（足の始まりの時刻・UTC）。t_dec より前に終わった足だけ。"""
    st = int((t_dec - pd.Timedelta(days=days)).timestamp() * 1000)
    end = int(t_dec.timestamp() * 1000)
    rows = []
    for _ in range(40):
        d = MD._get(f"https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC"
                    f"&start_timestamp={st}&end_timestamp={end}&resolution=3600")["result"]
        data = d.get("data") or []
        if not data:
            break
        rows += data
        first = min(v[0] for v in data)
        if first <= st or first >= end:
            break
        end = first - 1
    s = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"]).drop_duplicates("t")
    s["t"] = pd.to_datetime(s["t"], unit="ms")
    s = s.set_index("t").sort_index()["close"].astype(float)
    return s[s.index + H1 <= t_dec]


# ---------------------------------------------------------------- 判定
def frame(btc, dv):
    """btc：抜けのない1時間足（足の始まりの時刻）、dv：DVOL の1時間足の終値。合図と文面に使う列。"""
    C, H, L = btc["close"], btc["high"], btc["low"]
    f = pd.DataFrame(index=btc.index)
    f["close"] = C
    f["dvol"] = dv.reindex(btc.index)
    f["up"] = f["dvol"] - f["dvol"].shift(RULE_H)
    f["rank"] = f["up"].rolling(YEAR, min_periods=YEAR // 2).rank(pct=True)
    f["sig"] = f["rank"] >= 1 - TOP
    f["rng24"] = (H.rolling(24).max() - L.rolling(24).min()) / C * 100
    f["rk24"] = f["rng24"].rolling(YEAR, min_periods=YEAR // 2).rank(pct=True)
    f["ret24"] = (C / C.shift(24) - 1) * 100
    f["hi24"], f["lo24"] = H.rolling(24).max(), L.rolling(24).min()
    n = len(btc)
    mh, ml = np.full(n, np.nan), np.full(n, np.nan)
    if n > HZ:
        from numpy.lib.stride_tricks import sliding_window_view as sw
        mh[:n - HZ] = sw(H.to_numpy()[1:], HZ).max(axis=1)[:n - HZ]
        ml[:n - HZ] = sw(L.to_numpy()[1:], HZ).min(axis=1)[:n - HZ]
    f["exc"] = np.maximum(mh / C - 1, 1 - ml / C) * 100            # その足のあと24時間の動き（先の値。ふだんの動きと答え合わせだけに使う）
    f["usual"] = f["exc"].shift(HZ).rolling(24 * 30, min_periods=24 * 20).median()
    return f


def pick(f, last, labels):
    """labels（足の時刻）のうち合図が出ていて、前の合図 last から24時間たっている最初の足。"""
    for t in labels:
        if t in f.index and bool(f.at[t, "sig"]) and (last is None or t - last >= pd.Timedelta(hours=COOL)):
            return t
    return None


# ---------------------------------------------------------------- 文面・記録
def jtxt(t):
    j = t + JST
    return f"{j.month}/{j.day}({WD[j.dayofweek]}) {j:%H:%M}"


def state(rk24):
    if rk24 >= 0.9:
        return "続きそう", "もう大きく動いている最中に出た合図（続けて大きく動きやすい）"
    if rk24 <= 0.7:
        return "前触れ", "値段はまだ大きく動いていない時の合図（前触れ）"
    return "動き始め", "少し動き始めた所で出た合図"


def message(f, t):
    r = f.loc[t]
    dec = t + H1
    st, st_txt = state(r["rk24"])
    u = r["usual"]
    px = r["close"]
    lines = [f"【BTC 大きく動きそう {jtxt(dec)}】",
             f"DVOL（オプションから見た予想の値動き）が12時間で{r['up']:+.1f}（{r['dvol'] - r['up']:.1f}→{r['dvol']:.1f}）。過去1年で上から{(1 - r['rank']) * 100:.1f}%の上げ。",
             f"いまの値段 {px:,.0f}ドル（24時間で{r['ret24']:+.1f}%・高値{r['hi24']:,.0f}・安値{r['lo24']:,.0f}）。{st_txt}。",
             f"ふだんの24時間の動きは{u:.1f}%（約{round(u / 100 * px, -1):,.0f}ドル）。この合図が出たあと、24時間以内にその2倍（{2 * u:.1f}%・約{round(2 * u / 100 * px, -1):,.0f}ドル）"
             f"以上動いたのは、過去{PAST['n']}回のうち{PAST['hit'] / PAST['n'] * 100:.0f}%（同じ時期のふだんは{PAST['base']}%）。上か下かは決まっていない。",
             f"次の合図は {jtxt(dec + pd.Timedelta(hours=COOL))} まで送らない。"]
    return "\n".join(lines), st


def load_log(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_log(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def fill_results(rows, f):
    """24時間たった合図に、そのあとの動き・ふだんの何倍・当たりを書き足す。"""
    n = 0
    for r in rows:
        if r.get("当たり"):
            continue
        t = pd.Timestamp(r["足（UTC）"])
        if t in f.index and np.isfinite(f.at[t, "exc"]):
            e, u = f.at[t, "exc"], float(r["ふだんの動き%"])
            r["その後24時間の動き%"], r["ふだんの何倍"], r["当たり"] = f"{e:.2f}", f"{e / u:.2f}", "当たり" if e / u >= 2 else "外れ"
            n += 1
    return n


# ---------------------------------------------------------------- 本体
def replay(cache, d_from="2021-09-01", d_to="2026-11-24"):
    """過去のデータで1時間ずつ動かしたことにして、検証（bm3_lab の「DVOLの12時間の上げ（ポイント）・上から2%」）の合図と比べる。"""
    import bm1_lab as B1
    btc = B1.hourly(cache)
    dv = pd.read_csv(os.path.join(cache, "BTC_dvol_1h.csv"), parse_dates=["t"], index_col="t")["close"]
    f = frame(btc, dv)
    t0, t1 = pd.Timestamp(d_from), pd.Timestamp(d_to)
    got, last = [], None
    for t in f.index[(f.index >= t0) & (f.index < t1)]:
        a = pick(f, last, [t])
        if a is not None:
            got.append(a)
            last = a
    # 検証の側：bm1_lab の作り方で同じ線を引き、同じ期間を続けて流す
    side = B1.side_data(cache, btc.index)
    up = side["dvol"] - side["dvol"].shift(RULE_H)
    s = (B1.rank1y(up) >= 1 - TOP).fillna(False).to_numpy()
    w = np.asarray(btc.index >= t0) & np.asarray(btc.index < t1)
    old = B1.HZ
    B1.HZ = COOL
    lab = btc.index[B1.fire(s & w, w)]
    B1.HZ = old
    G, L = set(got), set(lab)
    print(f"{d_from}〜{d_to}：通知の仕組み{len(G)}回・検証{len(L)}回・両方{len(G & L)}回（仕組みだけ{len(G - L)}・検証だけ{len(L - G)}）")
    T = B1.targets(btc)
    hit = [(T["rel"].at[t] >= 2) for t in got if t in T.index and np.isfinite(T["rel"].at[t])]
    print(f"  当たり（24時間以内にふだんの2倍以上）：{sum(hit)}／{len(hit)}回（{np.mean(hit) * 100:.1f}%）")
    for t in sorted(G ^ L)[:10]:
        print("  ずれ：", t)
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", nargs="?", default="check", choices=["check", "replay"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--now")
    a = ap.parse_args()
    if a.kind == "replay":
        replay(*a.args)
        return
    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC").tz_localize(None)
    t_dec = now.floor("h")                       # 判定の時刻（この時刻に終わった足まで使う）
    btc = fetch_btc(t_dec)
    dv = fetch_dvol(t_dec)
    f = frame(btc, dv)
    rows = load_log(a.log)
    last = max((pd.Timestamp(r["足（UTC）"]) for r in rows), default=None)
    t_last = f.index[-1]
    r = f.loc[t_last]
    print(f"判定 {jtxt(t_dec)}（日本時間）：DVOL {r['dvol']:.1f}・12時間で{r['up']:+.1f}（過去1年で上から{(1 - r['rank']) * 100:.1f}%）"
          f"・値段{r['close']:,.0f}（24時間で{r['ret24']:+.1f}%）・合図{'あり' if r['sig'] else 'なし'}"
          f"（線：上から{TOP * 100:.0f}%）・前の合図{jtxt(last + H1) if last is not None else 'なし'}")
    if f["dvol"].iloc[-3:].isna().any():
        print("注意：DVOLの直近の足が抜けています（Deribitの返事を確かめる）")
    looks = list(f.index[-3:])                    # 予定が遅れた時のために、直近3本を見る
    t = pick(f, last, looks)
    n = fill_results(rows, f)
    if n:
        print(f"記録：24時間たった合図{n}回の結果を書き足した")
    if t is None:
        if a.log and n:
            save_log(a.log, rows)
        print("送るものはない")
        return
    text, st = message(f, t)
    print(text)
    sent = ""
    if a.send:
        res = LN.send_line(text)
        print("LINE:", res)
        sent = "送った" if res[0] == 200 else f"失敗 {res[0]}"
    if a.log:
        rr = f.loc[t]
        rows.append({"合図（日本時間）": f"{t + H1 + JST:%Y-%m-%d %H:%M}", "足（UTC）": f"{t:%Y-%m-%d %H:%M}", "状態": st, "DVOL": f"{rr['dvol']:.2f}",
                     "12時間の上げ": f"{rr['up']:.2f}", "上げの順位（上から%）": f"{(1 - rr['rank']) * 100:.2f}", "値段": f"{rr['close']:.2f}",
                     "24時間の変化%": f"{rr['ret24']:.2f}", "24時間の値幅の順位": f"{rr['rk24']:.3f}", "ふだんの動き%": f"{rr['usual']:.3f}",
                     "送信": sent or "送らない（試し）"})
        save_log(a.log, rows)
        print("記録:", a.log)


if __name__ == "__main__":
    main()
