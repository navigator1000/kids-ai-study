#!/usr/bin/env python3
"""ETH・SOL 5,000円からの複利チャレンジの候補を LINE に送り、練習の記録をとる（計画書 project/research/ethsol_plan.md の XK05）。
今の LINE 通知（line_notify.py・R02）とは別の通知・別の記録。実際の注文は出さない。

候補（ETHだけ。検証は xs4_lab.py・xs5_lab.py）。値段は Binance の5分足（ETHUSDT・BTCUSDT）:
  朝（日本時間8時20分）：直近24時間の高値に買い、安値に売りの逆指値（別々の注文）。損切りATR×1・利確ATR×2。
       ATR は8時20分区切りの日足の14日平均（前日まで）。
  昼（12時30分）：BTCの9時の値段が5日平均（9時区切りの日足の、前日までの5日の終値）より上なら、9時〜12時30分の高値に買いの逆指値。
       下なら安値に売りの逆指値。損切りはレンジの反対側、利確ATR×2（ATR は9時区切りの日足の14日平均）。
  夜（米国株の始まりから30分後。日本時間0時、米国の夏時間は23時。平日だけ）：その30分の高値に買い、安値に売りの逆指値（別々の注文）。
       損切りはレンジの反対側、利確なし。
  どれも翌朝8時20分に成行で決済し、約定しなかった注文は取り消す。
  FOMCの日は休む（YC02。2026-12-07に採用）：声明の日（米国の日付）の日本時間8時20分から翌朝8時20分までは、朝・昼・夜とも注文を出さない。
       日付は fomc_dates.py。休む区切りは「休み」とだけ送り、前の区切りの朝と夜の通知に前もって書く。
  通知の時にすでに逆指値の先まで動いていたら、成行で入る（損切り・利確の値段は同じ。第5回で、夜は見送るより成行の方が良かった）。
  量：ATR1本分の値動きで練習の資金の5%が動くロット（0.01単位・最小0.01。1ロット＝1ETH）。
練習の資金：5,000円から。Binance の5分足で約定・決済を確かめ（決まりは dt2_lab.brk_p と同じ。約定した足で損切りにも届いたら損切りが先、
利確は次の足から）、往復0.05%と買いのスワップ（年35%・日本時間7時、米国の夏時間は6時。金曜は3日分）を引いて、日本円で増減させる。
500円以下になったら5,000円に戻す（入れ直しとして数える）。通知の時刻から先の値動きで記録するので、通知が遅れた分も記録に入る。

使い方:
  python3 project/tools/challenge_notify.py morning|noon|night                         文面を表示するだけ（記録しない）
  python3 project/tools/challenge_notify.py morning|noon|night --send --log <csv>        LINE に送り、記録に足す
  python3 project/tools/challenge_notify.py status --log <csv>                           記録を今の値動きで確かめ直して表示
  python3 project/tools/challenge_notify.py replay <キャッシュ> 2026-01-01 2026-11-25     過去の値動きで流し、検証（xs4・xs5）と同じ取引か確かめる
  --now "2026-12-06 23:22"（UTC）で、その時刻に動かしたことにできる（試し用）
LINE への送信は line_notify.py と同じ（Messaging API の broadcast。トークンはこの作業環境のネットワークの設定で付く）。
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fomc_dates as FD  # noqa: E402
import line_notify as LN  # noqa: E402
import marketdata as MD  # noqa: E402

RISK, JPY0, RESET = 0.05, 5000.0, 500.0
COST, SWAP, SCHED = 0.0005, 0.35 / 360, [1, 1, 1, 1, 3, 0, 0]
B5, DAY, JST = pd.Timedelta(minutes=5), pd.Timedelta(days=1), pd.Timedelta(hours=9)
CUT = pd.Timedelta(hours=23, minutes=20)          # 日本時間8時20分＝UTC23時20分
WD = "月火水木金土日"
FORMS = {"morning": "朝", "noon": "昼", "night": "夜"}
FIELDS = ["注文ID", "形", "向き", "通知（日本時間）", "注文", "逆指値", "損切り", "利確", "ATR", "ドル円", "注文時の練習資金", "ロット",
          "受付の始まり（UTC）", "受付の終わり（UTC）", "決済の時刻（UTC）", "状態", "約定（日本時間）", "約定の値段",
          "決済（日本時間）", "決済の値段", "決済の理由", "スワップ（ドル）", "R", "損益（円）", "決済後の練習資金", "入れ直し"]


# ---------------------------------------------------------------- 足
def summer(day):
    """米国の夏時間（3月の第2日曜〜11月の第1日曜）の日か（vantage_exit_time.summer と同じ。重い検証の部品を読み込まないよう、ここに置く）。"""
    mar, nov = pd.Timestamp(day.year, 3, 1), pd.Timestamp(day.year, 11, 1)
    start = mar + pd.Timedelta(days=(6 - mar.dayofweek) % 7 + 7)
    end = nov + pd.Timedelta(days=(6 - nov.dayofweek) % 7)
    return start <= day.normalize() < end


def prep(df, t_end):
    """5分足を t_end の前まで隙間なく並べ、抜けた足は前の足の値で埋める（検証と同じ）。"""
    df = df[df.index < t_end]
    f = df.reindex(pd.date_range(df.index[0], t_end, freq="5min", inclusive="left"))
    for c in ("open", "high", "low", "close"):
        f[c] = f[c].ffill()
    return f[["open", "high", "low", "close"]]


def daily(f, cut):
    """cut（UTCの時刻）から24時間ずつの日足と、その日の朝にわかる ATR（前日までの14日）・5日平均（前日までの5日の終値）。"""
    s = (f.index - cut).floor("D") + cut
    g = f.groupby(s)
    d = pd.DataFrame({"O": g["open"].first(), "H": g["high"].max(), "L": g["low"].min(), "C": g["close"].last()})
    pc = d["C"].shift(1)
    tr = pd.concat([d["H"] - d["L"], (d["H"] - pc).abs(), (d["L"] - pc).abs()], axis=1).max(axis=1, skipna=True)
    d["atr"] = tr.rolling(14).mean().shift(1)
    d["ma5"] = d["C"].rolling(5).mean().shift(1)
    return d


def fetch(now, days=45):
    start = (now - pd.Timedelta(days=days)).floor("D")
    end = now.floor("5min") + B5
    out = {}
    for a, s in (("ETH", "ETHUSDT"), ("BTC", "BTCUSDT")):
        df = MD.binance_klines_fast(s, "5m", start.strftime("%Y-%m-%d"), workers=8)
        idx = pd.DatetimeIndex(df.index)
        df.index = idx.tz_localize(None) if idx.tz is not None else idx
        if df.index[-1] < now.floor("5min") - 2 * B5:
            print(f"注意：{s} の5分足が {df.index[-1]}（UTC）で止まっています。足りない足は前の値で埋めます。")
        out[a] = prep(df, end)
    return out


# ---------------------------------------------------------------- 注文
def order(form, side, level, sl, tp, A, start, entry_end, exit_):
    return dict(form=form, side=side, level=float(level), sl=float(sl), tp=float(tp), A=float(A), start=start, entry_end=entry_end,
                exit=exit_, market=False)


def frames(eth, btc):
    """注文に使う日足：ETHの8時20分区切り、ETH・BTCの9時（UTC0時）区切り。ATR・5日平均は前日までの足だけで出す。"""
    return dict(c820=daily(eth, CUT), dE=daily(eth, pd.Timedelta(0)), dB=daily(btc, pd.Timedelta(0)))


def win(f, a, b):
    """始まりの時刻が a 以上・b 未満の5分足。"""
    return f.loc[a:b - B5] if b > a else f.iloc[:0]


def morning_orders(eth, S, fr):
    """S：8時20分の区切り（UTC23時20分）。直近24時間の高値・安値に、上下それぞれの逆指値。FOMCの日は出さない。"""
    c = fr["c820"]
    if FD.rest(S) is not None or S not in c.index or (S - DAY) not in c.index:
        return []
    ph, pl, A = c.at[S - DAY, "H"], c.at[S - DAY, "L"], c.at[S, "atr"]
    if not (np.isfinite(ph) and np.isfinite(pl) and np.isfinite(A) and A > 0):
        return []
    e_end, x = S + 287 * B5, S + 288 * B5
    return [order("朝", 1, ph, ph - A, ph + 2 * A, A, S, e_end, x), order("朝", -1, pl, pl + A, pl - 2 * A, A, S, e_end, x)]


def noon_orders(eth, D, fr):
    """D：UTCの日（日本時間9時）。9時〜12時30分のレンジの、BTCの向きの側だけ。FOMCの日は出さない。"""
    t = D + 42 * B5
    de, db = fr["dE"], fr["dB"]
    if FD.rest(t) is not None or D not in de.index or D not in db.index:
        return [], np.nan, np.nan, np.nan
    rng = win(eth, D, t)
    hi, lo, A = rng["high"].max(), rng["low"].min(), de.at[D, "atr"]
    bo, bm = db.at[D, "O"], db.at[D, "ma5"]
    d = np.sign(bo - bm) if np.isfinite(bm) else 0.0
    if not (np.isfinite(A) and A > 0 and len(rng) == 42) or d == 0:
        return [], d, bo, bm
    e_end, x = D + 279 * B5, D + 280 * B5
    if d > 0:
        return [order("昼", 1, hi, lo, hi + 2 * A, A, t, e_end, x)], d, bo, bm
    return [order("昼", -1, lo, hi, lo - 2 * A, A, t, e_end, x)], d, bo, bm


def night_start(D):
    """夜のレンジ（米国株の始まりから30分）の始まりの足の番号（UTCの日の中で）。"""
    return 162 if summer(D) else 174


def night_orders(eth, D, fr):
    """D：UTCの日。米国株の始まりから30分（UTC13時30分、冬は14時30分から）の高値・安値に、上下それぞれの逆指値。平日だけ。FOMCの日は出さない。"""
    if D.dayofweek >= 5:
        return [], np.nan, np.nan
    s0 = night_start(D)
    t = D + (s0 + 6) * B5
    if FD.rest(t) is not None:
        return [], np.nan, np.nan
    de = fr["dE"]
    rng = win(eth, D + s0 * B5, t)
    if D not in de.index or len(rng) < 6:
        return [], np.nan, np.nan
    hi, lo, A = rng["high"].max(), rng["low"].min(), de.at[D, "atr"]
    if not (np.isfinite(A) and A > 0):
        return [], hi, lo
    e_end, x = D + 279 * B5, D + 280 * B5
    return [order("夜", 1, hi, lo, np.nan, A, t, e_end, x), order("夜", -1, lo, hi, np.nan, A, t, e_end, x)], hi, lo


# ---------------------------------------------------------------- 約定・決済（dt2_lab.brk_p と同じ決まり）
def swap_of(side, e, te, tx):
    """買いが UTC21時（米国の冬は22時）をまたいだら、スワップ（その曜日の日数分）を払う（xs2_lab.add_swap と同じ）。"""
    if side < 0:
        return 0.0
    day = te.normalize()
    roll = day + pd.Timedelta(hours=21 if summer(day) else 22)
    if roll <= te:
        roll += DAY
    return SCHED[roll.dayofweek] * SWAP * e if roll < tx else 0.0


def simulate(o, f, now):
    """注文 o を、5分足 f の now までに終わった足で確かめる。"""
    w = win(f, o["start"], min(o["exit"], (now - B5).floor("5min") + B5))
    O, H, L, C = (w[c].to_numpy() for c in ("open", "high", "low", "close"))
    side, lv, sl, tp = o["side"], o["level"], o["sl"], o["tp"]
    k, e = None, np.nan
    if o["market"]:
        if len(w):
            k, e = 0, O[0]
    else:
        for j in range(int((w.index < o["entry_end"]).sum())):
            if side > 0 and H[j] >= lv:
                k, e = j, max(O[j], lv)
                break
            if side < 0 and L[j] <= lv:
                k, e = j, min(O[j], lv)
                break
    if k is None:
        return dict(status="約定せず" if now >= o["entry_end"] + B5 else "待ち")
    te = w.index[k]
    x, xb, why = np.nan, None, ""
    for j in range(k, len(w)):
        if side > 0:
            if np.isfinite(sl) and L[j] <= sl:
                x, xb, why = (sl if j == k else min(O[j], sl)), j, "損切り"
                break
            if j > k and np.isfinite(tp) and H[j] >= tp:
                x, xb, why = max(O[j], tp), j, "利確"
                break
        else:
            if np.isfinite(sl) and H[j] >= sl:
                x, xb, why = (sl if j == k else max(O[j], sl)), j, "損切り"
                break
            if j > k and np.isfinite(tp) and L[j] <= tp:
                x, xb, why = min(O[j], tp), j, "利確"
                break
    if xb is None:
        if now < o["exit"]:
            return dict(status="持っている", te=te, e=e, last=C[-1] if len(C) else e)
        x, xb, why = C[-1], len(w) - 1, "8:20に決済"
    tx = w.index[xb] + B5
    sw = swap_of(side, e, te, tx)
    usd = side * (x - e) - sw - COST * e
    return dict(status="決済", te=te, e=e, tx=tx, x=x, why=why, swap=sw, usd=usd, R=usd / o["A"])


# ---------------------------------------------------------------- 記録
def ts(s):
    return pd.Timestamp(s) if s else None


def jst(t, fmt="%Y-%m-%d %H:%M"):
    return (t + JST).strftime(fmt) if t is not None and not pd.isna(t) else ""


def load_log(path):
    if not path or not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def row_order(r):
    return dict(form=r["形"], side=1 if r["向き"] == "買い" else -1, level=float(r["逆指値"]), sl=float(r["損切り"]),
                tp=float(r["利確"]) if r["利確"] else np.nan, A=float(r["ATR"]), start=ts(r["受付の始まり（UTC）"]),
                entry_end=ts(r["受付の終わり（UTC）"]), exit=ts(r["決済の時刻（UTC）"]), market=r["注文"].startswith("成行"))


def refresh(rows, eth, now):
    """待ち・持っている注文を今の値動きで確かめ直し、決済した取引を決済の順に並べて練習の資金を計算し直す。"""
    for r in rows:
        if r["状態"] in ("決済", "約定せず", "見送り"):
            continue
        s = simulate(row_order(r), eth, now)
        r["状態"] = s["status"]
        if "te" in s:
            r["約定（日本時間）"], r["約定の値段"] = jst(s["te"]), f"{s['e']:.2f}"
        if s["status"] == "決済":
            fx, lot = float(r["ドル円"]), float(r["ロット"])
            r.update({"決済（日本時間）": jst(s["tx"]), "決済の値段": f"{s['x']:.2f}", "決済の理由": s["why"], "スワップ（ドル）": f"{s['swap']:.3f}",
                      "R": f"{s['R']:.3f}", "損益（円）": f"{lot * s['usd'] * fx:.0f}"})
    return equity(rows)


def equity(rows):
    """決済した取引を決済の時刻の順に足して、練習の資金を出す。500円以下で5,000円に戻す。"""
    eq, resets = JPY0, 0
    done = [r for r in rows if r["状態"] == "決済"]
    done.sort(key=lambda r: (r["決済（日本時間）"], r["約定（日本時間）"], r["注文ID"]))
    for r in done:
        eq += float(r["損益（円）"])
        r["決済後の練習資金"], r["入れ直し"] = f"{eq:.0f}", ""
        if eq <= RESET:
            resets += 1
            r["入れ直し"] = "あり"
            eq = JPY0
    return eq, resets, done


def save_log(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def lots(eq, A, fx):
    return max(round(RISK * eq / (A * fx) / 0.01) * 0.01, 0.01)


# ---------------------------------------------------------------- 文面
def price(v):
    return f"{v:,.1f}"


def side_jp(s):
    return "買い" if s > 0 else "売り"


def result_lines(rows, t_from, t_to):
    out = []
    for r in rows:
        x = ts(r.get("決済（日本時間）")) if r["状態"] == "決済" else None
        x_utc = x - JST if x is not None else None
        end_utc = ts(r.get("受付の終わり（UTC）"))         # 見送り・休みの行にはない
        if r["状態"] == "決済" and t_from < x_utc <= t_to:
            out.append(f"{r['形']}の{r['向き']}：{r['決済の理由']} {float(r['R']):+.2f}R・{int(float(r['損益（円）'])):+,}円")
        elif r["状態"] == "約定せず" and t_from < end_utc + B5 <= t_to:
            out.append(f"{r['形']}の{r['向き']}：約定せず")
    return out


def summary_line(rows, eq, resets, start_txt):
    done = [r for r in rows if r["状態"] == "決済"]
    win = sum(float(r["R"]) > 0 for r in done)
    rs = f"・入れ直し{resets}回" if resets else ""
    return f"練習の資金：{eq:,.0f}円（{start_txt}から・決済{len(done)}回・勝ち{win}回{rs}）"


def hm(t):
    """日本時間の時:分。0時は前の日の24時と書く（夜の区切り）。"""
    j = t + JST
    return "24:00" if (j.hour, j.minute) == (0, 0) else f"{j:%H:%M}"


def head(form, t):
    j = t + JST - pd.Timedelta(minutes=1) if hm(t) == "24:00" else t + JST
    return f"【練習 ETH {j.month}/{j.day}({WD[j.dayofweek]}) {form}{hm(t)}】"


def order_lines(os_, now_price):
    lines = []
    for i, o in enumerate(os_):
        mark = "①②③"[i] if len(os_) > 1 else ""
        tp = f"・利確 {price(o['tp'])}" if np.isfinite(o["tp"]) else "・利確なし"
        if o["market"]:
            lines.append(f"{mark}{side_jp(o['side'])}：すでに{price(now_price)}まで動いたので成行（逆指値だった値段 {price(o['level'])}。"
                         f"損切り {price(o['sl'])}{tp}）{o['lot']:.2f}ロット")
        else:
            lines.append(f"{mark}{side_jp(o['side'])}の逆指値 {price(o['level'])}（損切り {price(o['sl'])}{tp}）{o['lot']:.2f}ロット")
    return lines


# ---------------------------------------------------------------- 本体
def run(kind, now, data, rows, fx, fx_src):
    eth, btc = data["ETH"], data["BTC"]
    fr = frames(eth, btc)
    eq, resets, _ = refresh(rows, eth, now)
    first = min((ts(r["通知（日本時間）"]) for r in rows), default=now + JST)
    start_txt = f"{first.month}/{first.day}"
    last = float(eth["close"].iloc[-1])                 # 今の値段（まだ終わっていない足の終値）
    place = now.ceil("5min")                            # 注文を置いたあとの最初の足
    extra, info = [], []
    if kind == "morning":
        S = (now - CUT).floor("D") + CUT
        os_ = morning_orders(eth, S, fr)
        info.append("前の日の建玉は8:20に成行で決済し、残った注文は取り消してから置く。")
        info.append("あすの8:20に成行で決済。約定しなかった注文は取り消し。")
        res = result_lines(rows, S - DAY, S)
        prev = "、".join(res) if res else ("FOMCの日で休み" if FD.rest(S - DAY) is not None else "取引なし")
        extra = ["", "前の日の結果：" + prev]
        if S > FD.LAST - pd.Timedelta(days=60):
            extra.append(f"※FOMCの日の一覧（fomc_dates.py）は{FD.LAST:%Y/%m/%d}まで。次の予定を足す。")
        t_head, x_cycle = S, S + 288 * B5
    elif kind == "noon":
        D = now.floor("D")
        os_, d, bo, bm = noon_orders(eth, D, fr)
        rel = "上" if d > 0 else ("下" if d < 0 else "どちらでもない")
        info.append(f"BTCの向き：{rel}（9時 {bo:,.0f}{'＞' if d > 0 else '＜'}5日平均 {bm:,.0f}）" if np.isfinite(bm) else "BTCの向き：データ不足")
        if os_:
            hi_lo = "高値" if os_[0]["side"] > 0 else "安値"
            info.append(f"9時〜12時30分の{hi_lo} {price(os_[0]['level'])}・損切りはレンジの反対側。")
        info.append("あすの8:20に成行で決済。約定しなかった注文は取り消し。")
        t_head, x_cycle = D + 42 * B5, D + 280 * B5
    else:
        D = now.floor("D")
        os_, hi, lo = night_orders(eth, D, fr)
        if D.dayofweek >= 5:
            return None, rows
        s0 = night_start(D)
        r0 = D + s0 * B5
        if np.isfinite(hi):
            info.append(f"{hm(r0)}〜{hm(r0 + 6 * B5)}の高値 {price(hi)}・安値 {price(lo)}")
        info.append("利確なし。あすの8:20に成行で決済し、約定しなかった注文も8:20に取り消し。")
        t_head, x_cycle = D + (s0 + 6) * B5, D + 280 * B5
    fomc = FD.rest(t_head)                               # FOMCの日は朝・昼・夜とも休む（注文は上で空になっている）
    if fomc is not None:
        info = [f"FOMCの日なので、朝・昼・夜とも注文を出さない（米国の金利の発表は日本時間{FD.jst_text(fomc)}）。"
                f"次は{FD.jst_text(FD.cycle_start(t_head) + DAY)}の朝の注文から。"]
        if kind == "morning":
            info.append("前の日の建玉はいつもどおり8:20に成行で決済し、残った注文は取り消す。")
    elif kind in ("morning", "night") and FD.rest(t_head + DAY) is not None:
        ahead = FD.rest(t_head + DAY)
        info.append(f"お知らせ：{FD.jst_text(FD.cycle_start(ahead))}からの1日はFOMCの日なので、朝・昼・夜とも休み"
                    f"（米国の金利の発表は日本時間{FD.jst_text(ahead)}）。")
    key = f"{x_cycle:%Y-%m-%d %H:%M}"
    idd = f"{t_head + JST - pd.Timedelta(minutes=1):%Y-%m-%d}"      # 見出しの日付（夜の24時は前の日）"
    if any(r["形"] == FORMS[kind] and r["決済の時刻（UTC）"] == key for r in rows):
        return "dup", rows                               # この回はもう記録してある（2回目は送らない）
    keep = []
    for o in os_:
        o["notified"] = now
        beyond = (last >= o["level"]) if o["side"] > 0 else (last <= o["level"])
        past_tp = np.isfinite(o["tp"]) and ((last >= o["tp"]) if o["side"] > 0 else (last <= o["tp"]))
        if past_tp:
            info.insert(0, f"{side_jp(o['side'])}：すでに利確の値段 {price(o['tp'])} の先まで動いたので見送り")
            continue
        o["start"] = max(o["start"], place)
        o["market"] = bool(beyond)
        o["lot"] = lots(eq, o["A"], fx)
        keep.append(o)
    os_ = keep
    lines = [head(FORMS[kind], t_head)]
    lines += order_lines(os_, last) if os_ else ["休み（FOMCの日・注文なし）" if fomc is not None else "見送り（注文なし）"]
    lines += info
    lines += extra
    lines.append(summary_line(rows, eq, resets, start_txt) if rows else f"練習の資金：{eq:,.0f}円（きょうから）")
    A_txt = f"ATR {os_[0]['A']:,.1f}ドル・" if os_ else ""
    lines.append(f"{A_txt}ドル円{fx:.1f}円（{fx_src}）・1回の量5%・値段はBinance（Vantageとは少しずれます）")
    if not os_:
        rows.append({"注文ID": f"{idd} {FORMS[kind]} 見送り", "形": FORMS[kind], "向き": "", "通知（日本時間）": jst(now),
                     "注文": "休み（FOMCの日）" if fomc is not None else "見送り", "ドル円": f"{fx:.2f}", "注文時の練習資金": f"{eq:.0f}", "決済の時刻（UTC）": key, "状態": "見送り"})
    for o in os_:
        rows.append({"注文ID": f"{idd} {o['form']} {side_jp(o['side'])}", "形": o["form"], "向き": side_jp(o["side"]),
                     "通知（日本時間）": jst(now), "注文": "成行（通知の時にすでに抜けていた）" if o["market"] else "逆指値",
                     "逆指値": f"{o['level']:.2f}", "損切り": f"{o['sl']:.2f}", "利確": f"{o['tp']:.2f}" if np.isfinite(o["tp"]) else "",
                     "ATR": f"{o['A']:.2f}", "ドル円": f"{fx:.2f}", "注文時の練習資金": f"{eq:.0f}", "ロット": f"{o['lot']:.2f}",
                     "受付の始まり（UTC）": f"{o['start']:%Y-%m-%d %H:%M}", "受付の終わり（UTC）": f"{o['entry_end']:%Y-%m-%d %H:%M}",
                     "決済の時刻（UTC）": f"{o['exit']:%Y-%m-%d %H:%M}", "状態": "待ち"})
    return "\n".join(lines), rows


def replay(cache, d_from, d_to):
    """過去の値動きで、通知が遅れない時の注文を作って確かめ、検証（xs4_lab・xs5_lab）の取引と比べる。
    FOMCの日は、検証の側も y4_lab と同じ作り方（y3_lab の日付・声明の時刻を含む8時20分の区切り）で除いて比べる。"""
    import xs1_lab as XL
    import xs2_lab as X2
    import xs4_lab as X4
    import y3_lab as Y3
    t0, t1 = pd.Timestamp(d_from), pd.Timestamp(d_to)
    raw = {a: XL.read(cache, XL.F5[a]) for a in ("ETH", "BTC")}
    data = {a: prep(raw[a][raw[a].index >= XL.D0], t1 + 2 * DAY) for a in raw}
    eth, btc = data["ETH"], data["BTC"]
    fr = frames(eth, btc)
    end = eth.index[-1] + B5
    os_ = []
    for S in pd.date_range(t0 - DAY + CUT, t1, freq="D"):
        os_ += morning_orders(eth, S, fr)
    for D in pd.date_range(t0, t1 - DAY, freq="D"):
        os_ += noon_orders(eth, D, fr)[0] + night_orders(eth, D, fr)[0]
    got = []
    for o in os_:
        s = simulate(o, eth, end)
        if s["status"] == "決済":
            got.append(dict(form=o["form"], side=o["side"], te=s["te"], e=s["e"], xp=s["x"], R=s["R"]))
    G = pd.DataFrame(got)
    G = G[(G.te >= t0) & (G.te < t1)]
    X, days, fx = XL.load(cache)
    am = X2.hl820("ETH", X, 1.0, 2.0, 288).assign(form="朝")
    pm = X2.range_brk("ETH", X, 0, 41, "dir", "range", 2.0, 280, dirmode="BTC").assign(form="昼")
    ni = X4.ta03_820("ETH", X, days, indep=True).assign(form="夜")
    T = pd.concat([am, pm, ni], ignore_index=True)
    T = T[(T.te >= t0) & (T.te < t1)].assign(R=lambda t: t.gross - t.costR)
    d, r, _ = Y3.event_bars(Y3.FOMC, 14, 0, days)
    ev = XL.D0 + pd.to_timedelta(d, unit="D") + pd.to_timedelta(r * 5, unit="m")
    off = np.isin(X4.cday(T), Y3.cycle_of(ev))
    print(f"検証の取引から、FOMCの日の{off.sum()}回（朝{(T.form[off] == '朝').sum()}・昼{(T.form[off] == '昼').sum()}・夜{(T.form[off] == '夜').sum()}）を除いて比べる")
    T = T[~off]
    m = G.merge(T[["form", "side", "te", "e", "xp", "R"]], on=["form", "side", "te"], how="outer", suffixes=("", "_検証"), indicator=True)
    both = m[m["_merge"] == "both"]
    print(f"期間 {d_from}〜{d_to}：通知の仕組み {len(G)}回・検証 {len(T)}回・両方にある {len(both)}回"
          f"（仕組みだけ {(m['_merge'] == 'left_only').sum()}回・検証だけ {(m['_merge'] == 'right_only').sum()}回）")
    for c in ("e", "xp", "R"):
        d = (both[c] - both[c + "_検証"]).abs()
        print(f"  {c} のずれ：最大{d.max():.6f}・ずれが0.001より大きい回{(d > 1e-3).sum()}")
    print("  形ごとの回数（仕組み／検証）：" + "・".join(f"{f}{(G.form == f).sum()}／{(T.form == f).sum()}" for f in ("朝", "昼", "夜")))
    print(f"  Rの合計：仕組み{G.R.sum():+.2f}・検証{T.R.sum():+.2f}")
    odd = m[m["_merge"] != "both"]
    if len(odd):
        print(odd.head(12).to_string())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["morning", "noon", "night", "status", "replay"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--send", action="store_true")
    ap.add_argument("--log")
    ap.add_argument("--now")
    a = ap.parse_args()
    if a.kind == "replay":
        replay(*a.args)
        return
    now = pd.Timestamp(a.now) if a.now else pd.Timestamp.now(tz="UTC").tz_localize(None)
    if a.kind != "status":
        D = now.floor("D")
        near = pd.Timedelta(minutes=10)                  # 区切りの少し前に動いた時は、その区切りを待つ
        sched = {"morning": (now - CUT + near).floor("D") + CUT, "noon": D + 42 * B5, "night": D + (night_start(D) + 6) * B5}[a.kind]
        if a.kind == "night" and now < sched - pd.Timedelta(minutes=10):
            sched = None                                 # 夜の区切りよりずっと前に動かした時は待たない（試し）
        if sched is not None and not a.now:
            while pd.Timestamp.now(tz="UTC").tz_localize(None) < sched + pd.Timedelta(seconds=20):   # 区切りの直後まで待つ
                time.sleep(5)
            now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    rows = load_log(a.log)
    pend = [ts(r["受付の始まり（UTC）"]) for r in rows if r["状態"] in ("待ち", "持っている")]
    days = max(45, (now - min(pend)).days + 20) if pend else 45
    data = fetch(now, days)
    if a.kind == "status":
        eq, resets, done = refresh(rows, data["ETH"], now)
        print(f"練習の資金 {eq:,.0f}円・決済{len(done)}回・入れ直し{resets}回")
        for r in rows[-12:]:
            print("  " + " | ".join(r.get(k, "") for k in ("注文ID", "注文", "逆指値", "状態", "約定の値段", "決済の値段", "決済の理由", "R", "損益（円）")))
        if a.log:
            save_log(a.log, rows)
        return
    fx, src = LN.usdjpy()
    text, rows = run(a.kind, now, data, rows, fx, src)
    if text is None:
        print("土日なので夜の注文はなし")
        return
    if text == "dup":
        print("この回の注文はもう記録してあるので、送らずに終わります（記録も変えません）。")
        return
    print(text)
    if a.log:
        save_log(a.log, rows)
        print("記録:", a.log)
    if a.send:
        print("LINE:", LN.send_line(text))


if __name__ == "__main__":
    main()
