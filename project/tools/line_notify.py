#!/usr/bin/env python3
"""毎朝8時20分の ETH の判定（R02・向きはBTCの5日平均）を計算して、LINE に送る。

決まり（project/research/manual_top3.md の「ETHだけで回す場合」と同じ。検証は vantage_eth_lots.py）:
  ・日足は日本時間8時20分で区切る（Binance の5分足から作る。BTCUSDT・ETHUSDT）。
  ・向き：BTC の8時20分の値段が、BTC の5日平均（前日までの5日の終値）より上なら買い、下なら売り。
  ・静かな日：ETH の10日のばらつき（前日までの10日の騰落率の標準偏差）が、その過去1年の中央値より小さい日だけ注文する。
  ・注文：買いは「8時20分の値段＋前日の値幅×0.8」に買いの逆指値、売りは「−前日の値幅×0.8」に売りの逆指値。
    翌朝8時20分に成行で決済し、約定しなかった注文は取り消す。
  ・量：1倍のロット＝入金額×1回の量÷（ETHのATR×ドル円）。買いは1倍、売りは0.5倍。
    直近2日の取引が全部負けなら2倍、前日の取引が全部勝ちなら0.5倍（R02）。0.01ロットに丸める（最小0.01）。
  ・勝ち負け：Binance の値動きで、約定（入るのは区切りから23時間まで）・決済・往復0.05%・買いのスワップ
    （年35%・360日、日本時間7時（夏は6時）、金曜に入った取引は3日分・土日に入った取引はなし）を入れた損益がプラスなら勝ち。
  ・8時20分より前に動かすと、その時点の値段で見込みを出す（文面に「見込み」と書く）。

使い方:
  python3 project/tools/line_notify.py --deposit 100000 --risk 0.01              文面を表示するだけ
  python3 project/tools/line_notify.py --deposit 100000 --risk 0.01 --send       LINE に送る
  python3 project/tools/line_notify.py --test-send                                LINE にテストの文面を送る
  --log <csv>   判定を1日1行で追記する（前向きテストの記録。同じ日は上書きしない）
LINE への送信は Messaging API の broadcast（友だち全員に送る。友だちは自分だけの想定）。トークンは、この作業環境の
ネットワークの設定（api.line.me への認証）で付くので、スクリプトにもリポジトリにも書かない。
"""
import argparse
import csv
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import marketdata as MD  # noqa: E402

K = 0.8                      # 前日の値幅にかける倍率
COST = 0.0005                # 往復0.05%
SWAP_ETH = 0.35 / 360        # ETH の買いのスワップ（1日あたり、値段に対する割合）
SCHED = [1, 1, 1, 1, 3, 0, 0]  # 日本時間でその曜日に入った買いが払うスワップの日数（月〜日）
LAST_ENTRY = 276             # 5分足で区切りから23時間まで入る（検証と同じ）
WD = "月火水木金土日"
LINE_URL = "https://api.line.me/v2/bot/message/broadcast"


def us_summer(ts):
    """米国の夏時間（3月の第2日曜〜11月の第1日曜）。この間は Vantage の0時（スワップの時刻）が UTC 21時。"""
    y = ts.year
    mar, nov = pd.Timestamp(y, 3, 1), pd.Timestamp(y, 11, 1)
    start = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    end = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    return start <= ts.normalize() < end


def fetch(days):
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    return {a: MD.binance_klines_fast(s, "5m", start, workers=8) for a, s in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT"))}


def usdjpy():
    try:
        d = MD._get("https://query1.finance.yahoo.com/v8/finance/chart/USDJPY=X?range=5d&interval=1d")
        return float(d["chart"]["result"][0]["meta"]["regularMarketPrice"]), "Yahoo"
    except Exception:  # noqa: BLE001
        return 155.0, "取れなかったので仮に155円"


def cycles(df, cut):
    """cut（UTCの時刻）で区切った24時間の足。index は区切りの始まり（UTC）。"""
    s = (df.index - cut).floor("D") + cut
    g = df.groupby(s)
    return pd.DataFrame({"O": g["open"].first(), "H": g["high"].max(), "L": g["low"].min(), "C": g["close"].last(), "n": g.size()})


def indicators(c):
    """その日の朝にわかる値（前日までの足から）。検証（round1_lab・round4_lab・dt1_lab）と同じ計算。"""
    out = pd.DataFrame(index=c.index)
    pc = c["C"].shift(1)
    tr = pd.concat([c["H"] - c["L"], (c["H"] - pc).abs(), (c["L"] - pc).abs()], axis=1).max(axis=1, skipna=True)
    out["atr"] = tr.rolling(14).mean().shift(1)
    out["rng"] = (c["H"] - c["L"]).shift(1)
    out["ma5"] = c["C"].rolling(5).mean().shift(1)
    lr = np.log(c["C"]).diff()
    out["rv"] = lr.rolling(10).std().shift(1)
    out["med"] = out["rv"].rolling(365, min_periods=200).median()
    out["quiet"] = np.where(out["med"].isna(), True, out["rv"] < out["med"])
    return out


def compute(data, now, cut_jst="08:20", lookahead_min=15):
    hh, mm = map(int, cut_jst.split(":"))
    cut = pd.Timedelta(hours=(hh - 9) % 24, minutes=mm)          # 日本時間 → UTC
    S = (now + pd.Timedelta(minutes=lookahead_min) - cut).floor("D") + cut   # 今日の区切り（UTC）
    provisional = now < S
    bars, cyc = {}, {}
    for a in ("BTC", "ETH"):
        df = data[a][data[a].index < min(S, now + pd.Timedelta(minutes=5))]
        bars[a] = df
        c = cycles(df, cut)
        c = c[c.index < S]
        last_price = float(df["close"].iloc[-1])
        # 今日の行（始値＝8時20分の値段。8時20分より前なら今の値段）
        today = pd.DataFrame({"O": [last_price], "H": [np.nan], "L": [np.nan], "C": [np.nan], "n": [0]}, index=[S])
        cyc[a] = pd.concat([c, today])
    idx = cyc["BTC"].index.intersection(cyc["ETH"].index)
    for a in cyc:
        cyc[a] = cyc[a].loc[idx]
    ind = {a: indicators(cyc[a]) for a in cyc}
    c, x, b = cyc["ETH"], ind["ETH"], ind["BTC"]
    bdir = np.sign(cyc["BTC"]["O"] - b["ma5"])
    # これまでの取引（勝ち負けと、R02 の倍率のため）
    eth = bars["ETH"]
    rows = []
    for i, s0 in enumerate(idx[:-1]):
        d, q, A, rg = bdir.iloc[i], bool(x["quiet"].iloc[i]), x["atr"].iloc[i], x["rng"].iloc[i]
        rec = dict(start=s0, dir=d, quiet=q, filled=False, R=np.nan, win=None, e=np.nan, xp=np.nan, level=np.nan)
        if d != 0 and np.isfinite(A) and A > 0 and np.isfinite(rg):
            lv = c["O"].iloc[i] + d * K * rg
            rec["level"] = lv
            if q:
                bb = eth[(eth.index >= s0) & (eth.index < s0 + pd.Timedelta(days=1))]
                ent = bb.iloc[:LAST_ENTRY]
                hit = (ent["high"] >= lv) if d > 0 else (ent["low"] <= lv)
                if hit.any():
                    j = int(np.argmax(hit.to_numpy()))
                    o = float(ent["open"].iloc[j])
                    e = max(o, lv) if d > 0 else min(o, lv)
                    xp = float(bb["close"].iloc[-1])
                    te = ent.index[j]
                    roll = (s0 + pd.Timedelta(days=1)).normalize() + pd.Timedelta(hours=21 if us_summer(s0 + pd.Timedelta(days=1)) else 22)
                    if roll < s0:
                        roll += pd.Timedelta(days=1)
                    wd = (s0 + pd.Timedelta(hours=9)).dayofweek          # 日本時間で入った日の曜日
                    held = d > 0 and te < roll and s0 + pd.Timedelta(days=1) > roll
                    sw = SCHED[wd] * SWAP_ETH * e / A if held else 0.0
                    R = d * (xp - e) / A - COST * e / A - sw
                    rec.update(filled=True, e=e, xp=xp, R=R, win=bool(R > 0), te=te, partial=(i == len(idx) - 2 and provisional))
        rows.append(rec)
    hist = pd.DataFrame(rows)
    t1 = hist.iloc[-1:]
    t2 = hist.iloc[-2:]
    n1, w1 = int(t1.filled.sum()), int((t1.filled & (t1.win == True)).sum())  # noqa: E712
    n2, w2 = int(t2.filled.sum()), int((t2.filled & (t2.win == True)).sum())  # noqa: E712
    mult = 2.0 if (n2 >= 1 and w2 == 0) else (0.5 if (n1 >= 1 and w1 == n1) else 1.0)
    i = len(idx) - 1
    d = int(bdir.iloc[i]) if np.isfinite(bdir.iloc[i]) else 0
    sig = dict(start=S, provisional=provisional, now=now, dir=d, quiet=bool(x["quiet"].iloc[i]), rv=float(x["rv"].iloc[i]),
               med=float(x["med"].iloc[i]), atr=float(x["atr"].iloc[i]), rng=float(x["rng"].iloc[i]), open=float(c["O"].iloc[i]),
               btc=float(cyc["BTC"]["O"].iloc[i]), btc_ma5=float(b["ma5"].iloc[i]), mult=mult, hist=hist)
    sig["level"] = sig["open"] + d * K * sig["rng"] if d else np.nan
    return sig


def lots(sig, deposit, risk, fx):
    w = 1.0 if sig["dir"] > 0 else 0.5
    tgt = sig["mult"] * w * deposit * risk / (sig["atr"] * fx)
    return max(round(tgt / 0.01) * 0.01, 0.01), tgt, w


def yesterday_text(h):
    if h is None or not len(h):
        return "きのう：記録なし"
    r = h.iloc[-1]
    side = "買い" if r["dir"] > 0 else "売り"
    if not r["quiet"]:
        return "きのう：見送り（静かでない日）"
    if not r["filled"]:
        return f"きのう：{side}の注文は約定せず"
    pct = r["dir"] * (r["xp"] - r["e"]) / r["e"] * 100
    tail = "（決済前の見込み）" if r.get("partial") else ""
    return f"きのう：{side} {r['e']:,.1f}→{r['xp']:,.1f}ドル（{pct:+.1f}%、{'勝ち' if r['win'] else '負け'}）{tail}"


def message(sig, deposit, risk, fx, fx_src):
    jst = sig["start"] + pd.Timedelta(hours=9)
    head = f"【ETH {jst.month}/{jst.day}({WD[jst.dayofweek]}) {jst:%H:%M}】"
    lines = []
    if sig["provisional"]:
        now_j = sig["now"] + pd.Timedelta(hours=9)
        lines.append(f"※{now_j:%H:%M}の値段で出した見込み。8:20に少し変わることがあります")
    if sig["dir"] == 0 or not np.isfinite(sig["atr"]):
        lines.insert(0, head + "見送り（データ不足）")
    elif not sig["quiet"]:
        lines.insert(0, head + "見送り（静かでない日）")
        lines.append("前日の建玉があれば、8:20に成行で決済してください。")
    else:
        side = "買い" if sig["dir"] > 0 else "売り"
        lot, tgt, w = lots(sig, deposit, risk, fx)
        off = sig["dir"] * K * sig["rng"]
        lines.insert(0, head + side)
        lines.append(f"注文：{side}の逆指値 {sig['level']:,.1f}ドル")
        lines.append(f"　（8:20の値段 {'+' if off > 0 else '−'}{abs(off):,.1f}ドル）")
        mtxt = {2.0: "直近2日が全敗で2倍", 0.5: "前日が全勝で0.5倍", 1.0: "ふだんどおり"}[sig["mult"]]
        lines.append(f"ロット：{lot:.2f}（{side}{w:g}倍・{mtxt}）")
        if lot >= 1.5 * tgt:
            lines.append(f"　計算では{tgt:.3f}ロット。最小の0.01にしています（ほしい量の{lot / tgt:.1f}倍）")
        lines.append("決済：あすの8:20に成行（約定しなければ取り消し）")
        lines.append("前日の建玉は、8:20に成行で決済してください。")
    lines.append("")
    lines.append(yesterday_text(sig["hist"]))
    rel = "＞" if sig["btc"] > sig["btc_ma5"] else "＜"
    lines.append(f"向き：BTC {sig['btc']:,.0f}{rel}5日平均 {sig['btc_ma5']:,.0f}")
    if sig["provisional"] and abs(sig["btc"] / sig["btc_ma5"] - 1) < 0.003:
        lines.append(f"　境目に近い：8:20のBTCが{sig['btc_ma5']:,.0f}ドルより上なら買い、下なら売り")
    lines.append(f"静かな日：{'はい' if sig['quiet'] else 'いいえ'}（10日のばらつき{sig['rv'] * 100:.2f}%・1年の中央値{sig['med'] * 100:.2f}%）")
    dep = f"{deposit / 10000:g}万円" if deposit >= 10000 else f"{deposit:,.0f}円"
    lines.append(f"ATR {sig['atr']:,.1f}ドル・前日の値幅{sig['rng']:,.1f}ドル・ドル円{fx:.1f}円（{fx_src}）・入金{dep}・1回{risk * 100:g}%")
    lines.append("値段はBinance。Vantageとは少しずれます。")
    return "\n".join(lines)


def send_line(text):
    body = json.dumps({"messages": [{"type": "text", "text": text[:4900]}]}).encode("utf-8")
    # 認証はこの作業環境のネットワークの設定が付け替える（ここの値はダミー）
    req = urllib.request.Request(LINE_URL, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer dummy-replaced-by-proxy"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, r.read().decode("utf-8", "replace")


def append_log(path, sig, deposit, risk, fx, text):
    jst = sig["start"] + pd.Timedelta(hours=9)
    key = f"{jst:%Y-%m-%d %H:%M}"
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if any(r["区切り（日本時間）"] == key and r["見込み"] == "いいえ" for r in rows):
            return False
        rows = [r for r in rows if r["区切り（日本時間）"] != key]
    lot = lots(sig, deposit, risk, fx)[0] if sig["quiet"] and sig["dir"] else 0.0
    h = sig["hist"].iloc[-1] if len(sig["hist"]) else None
    rows.append({"区切り（日本時間）": key, "計算した時刻（日本時間）": f"{sig['now'] + pd.Timedelta(hours=9):%Y-%m-%d %H:%M}",
                 "見込み": "はい" if sig["provisional"] else "いいえ",
                 "判定": ("買い" if sig["dir"] > 0 else "売り") if sig["quiet"] and sig["dir"] else "見送り",
                 "向き": "買い" if sig["dir"] > 0 else "売り", "静かな日": "はい" if sig["quiet"] else "いいえ",
                 "ETH8時20分": f"{sig['open']:.2f}", "逆指値": f"{sig['level']:.2f}" if sig["quiet"] and sig["dir"] else "",
                 "前日の値幅": f"{sig['rng']:.2f}", "ATR": f"{sig['atr']:.2f}", "倍率": f"{sig['mult']:g}", "ロット": f"{lot:.2f}",
                 "ドル円": f"{fx:.2f}", "入金額": f"{deposit:.0f}", "1回の量": f"{risk:g}",
                 "BTC8時20分": f"{sig['btc']:.2f}", "BTC5日平均": f"{sig['btc_ma5']:.2f}",
                 "10日のばらつき": f"{sig['rv']:.5f}", "1年の中央値": f"{sig['med']:.5f}",
                 "きのうの約定": ("" if h is None or not h["filled"] else f"{h['e']:.2f}"),
                 "きのうの決済": ("" if h is None or not h["filled"] else f"{h['xp']:.2f}"),
                 "きのうのR": ("" if h is None or not h["filled"] else f"{h['R']:.3f}"),
                 "文面": text.replace("\n", " / ")})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[-1].keys()))
        w.writeheader()
        w.writerows(rows)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deposit", type=float, default=100_000)
    ap.add_argument("--risk", type=float, default=0.01)
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--test-send", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--days", type=int, default=420)
    a = ap.parse_args()
    if a.test_send:
        print(send_line("LINE通知のテストです。毎朝8時20分ごろに、ETHの判定（買い・売り・見送り）がここに届きます。"))
        return
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    data = fetch(a.days)
    sig = compute(data, now)
    fx, src = usdjpy()
    text = message(sig, a.deposit, a.risk, fx, src)
    print(text)
    if a.log:
        print("記録:", "追記" if append_log(a.log, sig, a.deposit, a.risk, fx, text) else "同じ日の確定した行があるので追記しない")
    if a.send:
        print("LINE:", send_line(text))


if __name__ == "__main__":
    main()
