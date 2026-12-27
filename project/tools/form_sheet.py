#!/usr/bin/env python3
"""注文表を1枚の紙にする（第234・237部、2026-12-26。第245部で SBI 証券の S株の決まりに合わせた）。計画書 research/week_sheet.md、research/day_sheet.md、research/s_kabu_rules.md。
週末版：週の最後の営業日の引けの後〜月曜の朝7時に1回だけ動かすと、次の週の注文が全部のった紙ができる（week）
夕方版：営業日の引けの後（15時50分ごろ）〜翌朝7時に1回動かすと、次の営業日の注文が全部のった紙ができる（day）

使い方
  1. 株の値段     python3 -I -W ignore project/tools/form_d_list.py  get  <値段の置き場>
  2. 暗号資産     python3 -I -W ignore project/tools/form_sheet.py   coin <coin.npz>
  3. 紙を作る     python3 -I -W ignore project/tools/form_sheet.py   week|day <値段の置き場> <夜の式> <昼の式> <coin.npz> <次の営業日 2026-12-28> <N5・N・N30・D・V6> <書き出す md> [<倍率。4分の1なら 0.25> [25]]
                 いちばん後ろに 25 を付けると、国内FX の口座を30万円ではなく25万円にして、5万円を株に回す割り方（第274部。全量にしてから使う）
                 形の名前に -2 を付けると「1日2回版」（N5-2 など。昼の株を朝の寄りで買い、注文を夕方と昼休みにまとめる。第266部）
                 （week は N5・N・D・V6 だけ。N30 の週末版は、やめる線を数えていない）
  確かめ用        python3 -I -W ignore project/tools/form_sheet.py   year|daily <値段の置き場> <夜の式> <昼の式> <年> <N5・N・D・V6> <書き出す csv>      （年の全部の週／全部の営業日）
"""
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd

T0, HERE = time.time(), os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CMD, *ARG = sys.argv[1:]
FORM = {"N5": ((5, 253_125), (5, 210_938), 70_312, 70_312, 0, 70_312), "N": ((10, 295_312), (10, 210_938), 51_875, 51_875, 0, 65_000),    # 夜の株、昼の株、高配当株、金、暗号資産、余力（第245部の割り方）
        "N30": ((10, 295_312), (5, 210_938), 49_375, 49_375, 0, 70_000), "D": ((10, 295_312), None, 126_562, 126_562, 126_562, 0),     # 形 D の余力7万円は、元手の外から足す
        "V6": ((5, 253_125), (5, 210_938), 0, 0, 0, 73_437)}             # 形 V6 は、ほかに Vantage を半分の大きさで回す（第235部）
STOP = {"N5": (9.0, 11.25), "N": (8.25, 12.0), "N30": (9.75, None), "D": (9.0, 7.0), "V6": (10.5, 12.0)}      # 月末の落ち込みで、全体をやめる線（万円）。夕方版、週末版（第253部）
START = {"N5": (6.0, 7.5), "N": (5.5, 8.0), "N30": (6.5, None), "D": (6.0, 7.0), "V6": (6.0, 7.5)}         # 4分の1の量で始めている間の線（全量に直した額、第239・253部）。形 V6 は Vantage を除いた分
LIM_T = np.array([100, 200, 500, 700, 1e3, 1500, 2e3, 3e3, 5e3, 7e3, 1e4, 15e3, 2e4, 1e15])      # 東証の値幅：前の日の終値がこの値段より下なら、上下 LIM_W 円まで動く
LIM_W = np.array([30, 50, 80, 100, 150, 300, 400, 500, 700, 1e3, 1500, 3e3, 4e3, 5e3])
RISK, USD = 2_437.5, 161.53                                              # 形 V6 のオススメの形：1回・1銘柄の、ATR 1つぶんの円。ドル円（coin.npz に無い時に使う）
DAYS, FX = {5: 2, 10: 3}, (30_000, 10_000)                               # 点数を平均する営業日、ドル円とユーロドルの通貨の数
LINES = (5, 10, 20, 30, 60, 90, 150, 250, 360)
JP, DAY1 = holidays.Japan(years=range(2009, 2031)), dt.timedelta(days=1)
WHEN = "\n為替を押す時刻の幅（第257部）：ドル円の売りは9:53〜9:54（9:56を過ぎたら休む）、買い戻しは10:20〜10:24。ユーロドルはどちらも前後5分までで、買い戻しは2分より遅らせない。"
BUY_GOLD = "まだ買っていなければ、東証の 314A（iシェアーズ ゴールド、10口単位）を、この金額に近い数だけふつうの注文で1回買う。1540 は割高な時期があるので避ける（第271部）。"
WEEK, SCORE, NAME = "月火水木金土日", {}, {}                             # SCORE：日ごとの点数 L（同じ日を2度計算しない）、NAME：日本語の会社名
SELL = "売る数は、いつも**買った数だけ**。同じ銘柄を高配当株としても持っている日が1年に10日ほどあるので、持っている数の全部は売らない。"
TWO = False                                                              # 1日2回版（第266部）：昼の株を、前の晩の注文で朝の寄りに買う
SLIM, GROW = [], 72.5 / 67.5                                             # 国内FX 25万円の割り方か、その時に株の柱を何倍にするか（第274部）
GUARD, ODD, SKIPPED = True, {}, {}                                       # 値段があやしい銘柄を外すか（第264部）、銘柄ごとのあやしい日、外した銘柄とわけ
WHY = {1: "1日で値幅制限を超えて動いている", 2: "高値・安値と終値が合わない", 3: "前の日の行と同じ"}


# ---------------------------------------------------------------- 暦
def opened(d):
    return d.weekday() < 5 and d not in JP and (d.month, d.day) not in ((12, 31), (1, 1), (1, 2), (1, 3))


def before(d, n=0):
    """d か、その前のいちばん近い営業日から、さらに n 営業日前"""
    while not opened(d):
        d -= DAY1
    for _ in range(n):
        d -= DAY1
        while not opened(d):
            d -= DAY1
    return d


def gotobi(y, m):
    return sorted({before(dt.date(y, m, k)) for k in (5, 10, 15, 20, 25, 30) if (m, k) != (2, 30)})


def record(y, m):
    """月末が権利確定日の会社の、権利付き最終日（引けまでに買えば配当がもらえる日）"""
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    e = dt.date(y + m // 12, m % 12 + 1, 1) - DAY1
    return before(e, 2 if e >= dt.date(2019, 7, 16) else 3)              # 2019年7月16日より前は、株の受け渡しが1日おそく、3営業日前だった（昔の年をやり直す時だけ使う。第251部）


def euro(d):
    """ユーロドルを売る時刻と買い戻す時刻（日本時間）。ロンドンの11時と13時"""
    return tuple(dt.datetime(d.year, d.month, d.day, h, tzinfo=ZoneInfo("Europe/London")).astimezone(ZoneInfo("Asia/Tokyo")).strftime("%H:%M") for h in (11, 13))


# ---------------------------------------------------------------- 暗号資産
def coin():
    out = {}
    for c in ("BTC", "ETH"):
        r = subprocess.run(["curl", "-s", "-m", "30", "-A", "Mozilla/5.0", f"https://data-api.binance.vision/api/v3/klines?symbol={c}USDT&interval=1d&limit=1000"], capture_output=True).stdout
        k = [q for q in json.loads(r) if q[6] < time.time() * 1000]      # 終わった日だけ。日本時間の朝9時に区切られる
        out[c], out[c + "_t"] = np.array([float(q[4]) for q in k]), np.array([q[6] // 1000 + 1 for q in k])
        h, low, pc = np.array([float(q[2]) for q in k]), np.array([float(q[3]) for q in k]), np.r_[np.nan, out[c][:-1]]
        out[c + "_atr"] = (np.fmax(h, pc) - np.fmin(low, pc))[-14:].mean()      # 朝9時区切りの14日の ATR（bo_lab.Day と同じ決まり）
    r = subprocess.run(["curl", "-s", "-m", "30", "-A", "Mozilla/5.0", "https://query1.finance.yahoo.com/v8/finance/chart/JPY=X?interval=1d&range=5d"], capture_output=True).stdout
    try:
        out["usd"] = float(json.loads(r)["chart"]["result"][0]["meta"]["regularMarketPrice"])
    except (ValueError, KeyError, TypeError, IndexError):
        pass
    np.savez(ARG[0], **out)
    print({c: (len(out[c]), out[c][-1]) for c in ("BTC", "ETH")}, "最後の値段の時刻", dt.datetime.fromtimestamp(int(out["BTC_t"][-1]), ZoneInfo("Asia/Tokyo")))


def want(x):
    """日ごとの、枠の何割を持つか（9本の線の平均 × 値動きの大きさでそろえた量）。第110部の決まり"""
    line, out = {n: None for n in LINES}, np.zeros(len(x))
    logs = np.r_[np.nan, np.diff(np.log(x))]
    for i, c in enumerate(x):
        for n in LINES:
            if i + 1 < n:
                continue
            w = x[i + 1 - n:i + 1]
            top, mid = w.max(), (w.max() + w.min()) / 2
            if line[n] is not None:
                line[n] = max(line[n], mid)
                if c < line[n]:
                    line[n] = None
            if line[n] is None and c >= top and c > mid:
                line[n] = mid
        if i >= 90:
            out[i] = sum(v is not None for v in line.values()) / 9 * min(1., .25 / (logs[i - 89:i + 1].std(ddof=1) * math.sqrt(365)))
    return out


# ---------------------------------------------------------------- 株
def load():
    global E, J, C, D, strange
    a = list(ARG)
    sys.argv = ["x", a[0], a[1], a[2], "none"]
    import form_e_list as E                                              # noqa: E402
    from form_d_list import strange                                      # noqa: E402
    sys.argv = ["x", a[0], a[2], "none"]
    import form_j_list as J                                              # noqa: E402
    C, D = E.C, J.L


def shares(put, price):
    return int(min(put // price, 99)) if price > 0 else 0


def fill(put, y):
    """何銘柄かの株数をまとめて決める：1銘柄ずつ切り捨てた後、余ったお金の範囲で、端数の大きい銘柄から1株ずつ足す（第275部、research/odd_money.md）"""
    n, q = len(y), [shares(put / len(y), p) for p in y]
    left = put - sum(a * p for a, p in zip(q, y))
    for j in np.argsort([-(put / n / p % 1) if p > 0 else 0 for p in y], kind="stable"):
        if 0 < y[j] <= left and q[j] < 99:
            q[j] += 1
            left -= y[j]
    return q


def safe(o, last, n):
    """順位の上から n 銘柄の列。直前3営業日の値段があやしい銘柄は外して、下を繰り上げる（第264部、research/price_error.md）"""
    out, near = [], {int(C.day[b]) for b in [b for b in C.business if b <= last][-3:]}
    for j in o:
        c = C.code[j]
        if GUARD and c not in ODD:
            _, t, v, _, p = C.stock[c]
            ODD[c] = {int(t[i]): int(w) for i, w in enumerate(strange(t, v, p)) if w}
        why = [ODD[c][d] for d in near if d in ODD[c]] if GUARD else []
        if why:
            SKIPPED[c] = max(why)
            continue
        out.append(int(j))
        if len(out) == n:
            break
    return np.array(out, int)


def warn(add):
    if SKIPPED:
        add("\n**値段があやしいので、一覧から外した銘柄**：" + "、".join(f"{c}（{WHY[w]}）" for c, w in SKIPPED.items()) + "。株の分割か、値段の取りまちがい。画面で確かめるまで買わない。")


def nights(last, form, k=1.):
    n, put = FORM[form][0]
    use = [int(b) for b in C.business if b <= last][-DAYS[n]:]
    P = E.circle(last + 1)
    for i in use:
        if i not in SCORE:
            SCORE[i] = E.scores([i], ZN)[0]
    v = np.array([SCORE[i] for i in use])[:, P]
    c = np.isfinite(v).sum(0)
    v = np.where(c > 0, np.nansum(v, 0) / np.maximum(c, 1), np.nan)
    o = safe(P[np.argsort(-np.nan_to_num(v, nan=-9), kind="stable")], last, 2 * n)
    q = fill(k * put, C.yen[last, o[:n]]) + [shares(k * put / n, C.yen[last, j]) for j in o[n:]]      # 控えは、1銘柄ぶんのお金で切り捨て
    return [("夜の株" if r < n else "控え", C.code[j], q[r], C.yen[last, j]) for r, j in enumerate(o)]


def noons(last, form, k=1.):
    if not FORM[form][1]:
        return []
    n, put = FORM[form][1]
    j, kind = D.circle(last)
    X, q = D.numbers(last, j)[0].astype(np.float32), np.flatnonzero(kind == 0)
    o = safe(j[q[np.argsort(-(E.pos((X @ ZD["w"])[q]) + E.pos(E.trees(ZD, X)[q])), kind="stable")]], last, n)
    return [("昼の株", C.code[c], q, C.yen[last, c]) for c, q in zip(o, fill(k * put, C.yen[last, o]))]


def payers(last, day, box):
    """権利付き最終日 day に買う高配当株3つ（権利の月は3か月先）。last の引けまでの値段で選ぶ"""
    old = C.where.get(int(np.datetime64(record(day.year - 1, day.month + 3)).astype(int)))
    if old is None:
        return []
    size = np.where(np.isfinite(C.turn[last - 59:last + 1]).sum(0) >= 50, C.money[last - 59:last + 1].sum(0), 0)
    top, out, ex = np.argsort(-size, kind="stable")[:2000], [], int(C.day[old + 1])
    for j in top:
        d = C.stock[C.code[j]][3]
        pay = d[d[:, 0].astype(int) == ex, 1].sum() if len(d) else 0.
        if size[j] > 0 and 0 < pay <= .1 * np.nan_to_num(D.CL[old, j]) and np.isfinite(D.CL[last, j]) and C.yen[last, j] <= box / 9 and np.isfinite(D.CL[old - 20:old + 1, j]).sum() >= 10:
            out.append((pay / D.CL[last, j], C.code[j], shares(box / 9, C.yen[last, j]), C.yen[last, j], j))
    out = {r[4]: r for r in sorted(out, key=lambda r: -r[0])}
    o = safe(list(out), last, 3)
    return [("高配当株", out[j][1], q, out[j][3]) for j, q in zip(o, fill(box / 9 * len(o), [out[j][3] for j in o]))]


def name(c):
    return NAME.get(c) or C.stock[c][0][:26]


def japanese(codes):
    """会社の名前を日本語にする（Yahoo の検索）。つながらない時は、英語の名前のまま"""
    from concurrent.futures import ThreadPoolExecutor

    def ask(c):
        u = f"https://query1.finance.yahoo.com/v1/finance/search?q={c}.T&lang=ja-JP&region=JP&quotesCount=4&newsCount=0"
        try:
            q = json.loads(subprocess.run(["curl", "-s", "-m", "8", "-A", "Mozilla/5.0", u], capture_output=True).stdout)["quotes"]
            return next((r.get("longname") for r in q if r.get("symbol") == f"{c}.T"), None)
        except (ValueError, KeyError, TypeError):
            return None
    todo = [c for c in dict.fromkeys(codes) if c not in NAME]
    with ThreadPoolExecutor(8) as p:
        NAME.update({c: n.replace("|", " ") for c, n in zip(todo, p.map(ask, todo)) if n})


def days(first):
    """first から、その週の最後の営業日まで（株を売り買いする日）"""
    return [d for d in (first + i * DAY1 for i in range(7 - first.weekday())) if opened(d)]


def money_days(last, first):
    """為替を売り買いする日（日、ドル円、ユーロドル）：値段の最後の日の次の日から、first の週の金曜日まで。株の休みの日も平日なら入れる。
    ユーロドルは12月25日と1月1日だけ休む。ドル円はゴトー日だけで、12月25日も売り買いする"""
    out = [(d, d in gotobi(d.year, d.month), (d.month, d.day) not in ((12, 25), (1, 1))) for d in (last + i * DAY1 for i in range(1, (first - last).days + 5 - first.weekday())) if d.weekday() < 5]
    return [r for r in out if r[1] or r[2]]


def locked(R):
    """買い注文で押さえられるお金（株数 × ストップ高の値段）"""
    return sum(int(q * (y + LIM_W[np.searchsorted(LIM_T, y, side="right")])) for *_, q, y in R)


def slim(k):
    return f"（国内FX の口座は{25 * k:g}万円。ドル円は、残高が{20.4 * k:.1f}万円より少なければ{int(20 * k) * 1000:,}通貨、{13.6 * k:.1f}万円より少なければ{int(10 * k) * 1000:,}通貨に落とす）" if SLIM else ""


def noon():
    """昼の注文を出す時刻。12時30分の約定を待たなくてよい1日2回版は、10時30分から"""
    return "10:30〜14:00" if TWO else "13:00〜14:00"


def once(add, last, d, box, A, B):
    """月に1回の高配当株。権利付き最終日の引けで売り、次の営業日の引けで買う（S株では、売ったお金がその引けの買いに間に合わない。第245部）"""
    if d == record(d.year, d.month):
        add(f"\n## 月に1回の株：売り（{d.month}/{d.day} の引け）\n\n3か月前に買った3銘柄を、{noon()} の注文で売る（はじめの3か月は、売るものがない）。昼の株に同じ銘柄がある時は、数を足して1つの注文で売る。買いは次の営業日。")
    r = before(d - DAY1)
    if r != record(r.year, r.month):
        return
    add(f"\n## 月に1回の株：買い（{d.month}/{d.day} の引け）\n\n| 買う（{(r.month + 2) % 12 + 1}月の配当） | 会社 | 株数 | 目安の値段 |\n|---|---|---|---|")
    G = payers(last, r, box)
    japanese([g[1] for g in G])
    for _, c, q, y in G:
        add(f"| {c} | {name(c)} | {q} | {y:,.0f}円 |")
    add(f"\n{noon()} の注文で買う。" + "".join(f"{c} は昼の株にもあるので、この日は引けで{b - q}株だけ売り、{q}株を残せば同じこと。" for _, c, q, _ in G for _, c2, b, _ in B if c == c2 and b > q)
        + "".join(f"{c} は夜の株にもあるので、数を足して1つの注文で{b + q}株を買い、翌朝は{b}株だけ売る。" for _, c, q, _ in G for t, c2, b, _ in A if t == "夜の株" and c == c2 and b))


def rest_of(add, form, z, gold, box, k):
    """金と暗号資産。形 V6 は Vantage の枚数"""
    if form == "V6":
        usd = float(z["usd"]) if "usd" in z else USD
        lot = {c: max(.01, round(k * RISK / (float(z[c + "_atr"]) * usd), 2)) for c in ("BTC", "ETH")}
        add("\n## Vantage（朝9時と夜9時）\n\n- オススメの形を、いつものやり方のまま**半分の大きさ**で。1回の枚数は " + "、".join(f"**{c} {q:.2f}枚**" for c, q in lot.items()) + "（最小は0.01枚）。")
        add("- S&P500 の押し目買いは、やらなくてよい（外した方が少し手堅い）。")
        return
    if not box:
        add(f"\n## 金\n\n{gold:,.0f}円ぶんを持ったまま。することはない。{BUY_GOLD}")
        return
    add(f"\n## 金と暗号資産（週末に1回だけ）\n\n- 金：{gold:,.0f}円ぶんを持ったまま。{BUY_GOLD}")
    for c in ("BTC", "ETH"):
        w = want(z[c])[-1]
        add(f"- {c}：**{w * box / 2:,.0f}円ぶん**にする（枠{box / 2:,.0f}円の{100 * w:.0f}%）。いま持っている額との差が{box / 20:,.0f}円より小さければ、そのまま。" + ("0円なら全部売る。" if w == 0 else ""))


def start():
    """day と week の共通のはじめ"""
    global ZN, ZD, TWO
    load()
    ZN, ZD = np.load(ARG[1]), np.load(ARG[2])
    first, form, k = dt.date.fromisoformat(ARG[4]), ARG[5].removesuffix("-2"), float(ARG[7]) if len(ARG) > 7 else 1.
    if len(ARG) > 8 and ARG[8] == "25":                                  # 国内FX の口座を25万円にして、5万円を株に回す割り方（第274部）
        SLIM.append(1)
        FORM[form] = tuple((v[0], v[1] * GROW) if isinstance(v, tuple) else v and v * GROW for v in FORM[form])
    TWO = ARG[5].endswith("-2") and FORM[form][1] is not None
    last = int(C.business[-1])
    E.fresh(C, first)
    J.last_same(last, ARG[4])
    return first, form, k, last, np.load(ARG[3]), nights(last, form, k), noons(last, form, k), [k * v for v in FORM[form][2:]], [int(k * v // 1000 * 1000) for v in FX]


def room(form, A, B, x, k):
    """余力の1行：夜の株の注文で押さえられるお金と、その時の現金"""
    return (f"夜の株の注文を出す時、ストップ高の値段で約**{locked([r for r in A if r[0] == '夜の株']) / 1e4:.1f}万円**が押さえられる（引けで約定すると、多すぎた分は戻る）。"
            + (f"余力として置いた{x / 1e4:.1f}万円を使う。" if x else f"元手とは別に、証券口座に{7 * k:.1f}万円ほどの余力が要る。") + "足りないと出たら、いちばん下の銘柄から株数を減らす。")


def finish(L):
    open(ARG[6], "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), f"\n\n（{len(''.join(L)):,}字、{sum(x.count(chr(10)) + 1 for x in L)}行、{time.time() - T0:.0f}秒）")


def stop(form, ed, k):
    """やめる線の1行。ed は 0 が夕方版、1 が週末版"""
    a = "月末の合計が、いちばん良かった月末より"
    if k <= .25:
        return f"{a}{START[form][ed] * k:.1f}万円下がったら、全部止める{'（Vantage の分は入れずに数える）' if form == 'V6' else ''}。4分の1で始めている間の線で、全量にしたら{STOP[form][ed]:g}万円に替わる。"
    return f"{a}{round(STOP[form][ed] * k, 2):g}万円下がったら、全部止めて、始め直さない。"


def week():
    if STOP.get(ARG[5].removesuffix("-2"), (0, 0))[1] is None:
        sys.exit(f"×× 形 {ARG[5]} の週末版は、やめる線をまだ数えていないので作らない。day（夕方版）を使う。")
    first, form, k, last, z, A, B, (pay, gold, box, spare), (usd, eur) = start()
    u, L = days(first), []
    japanese([r[1] for r in A + B])
    rest = [d for d in u if d == record(d.year, d.month)]
    add = L.append
    add(f"# 今週の注文表　{u[0]}（{WEEK[u[0].weekday()]}）〜{u[-1]}（{WEEK[u[-1].weekday()]}）")
    add(f"形 {form} 週末版{'（1日2回版）' if TWO else ''}、元手{97.5 * k:.1f}万円{slim(k)}。株の値段は{C.date[last]}の終値まで。")
    add("**注文の画面の値段が、目安と2割以上ちがう銘柄は買わない**（株の分割か、値段のまちがい。第264部）。")
    add("\n## 夜の株（毎日：引けの値段で買い、翌朝の寄りの値段で売る）\n\n| 番号 | 会社 | 株数 | 目安の値段 | 配当の月 |\n|---|---|---|---|---|")
    for t, c, q, y in A:
        if t == "夜の株":
            add(f"| {c} | {name(c)} | {q or '休み'} | {y:,.0f}円 | {E.months(c, C.date[last]) or 'なし'} |")
    add("\n控え（買えない銘柄が出た時だけ、上から）：" + "、".join(f"{c}×{q}" for t, c, q, y in A if t == "控え"))
    warn(add)
    if FORM[form][0][0] == 10 and rest:
        add(f"\n{rest[0]} の引けだけは、「配当の月」に{rest[0].month}月がある銘柄を買わない。")
    if B:
        add(f"\n## 昼の株（毎日：{'朝の寄り' if TWO else '12時30分'}の値段で買い、その日の引けの値段で売る）\n\n| 番号 | 会社 | 株数 | 目安の値段 |\n|---|---|---|---|")
        for _, c, q, y in B:
            add(f"| {c} | {name(c)} | {q or '休み'} | {y:,.0f}円 |")
    add(f"\n## 為替\n\n| 日 | ドル円 {usd:,}通貨 | ユーロドル {eur:,}通貨 |\n|---|---|---|")
    for d, g, e in money_days(C.date[last].astype(object), first):
        a, b = euro(d)
        add(f"| {d.month}/{d.day}（{WEEK[d.weekday()]}） | {'**9:54 売り → 10:20 買い戻し**' if g else '—'} | {f'{a} 売り → {b} 買い戻し' if e else '—'} |")
    add("\nドル円は、売ったらすぐ30銭上に損切りの注文を置く。" + WHEN)
    if pay:
        for d in u:
            once(add, last, d, pay, A, B)
    rest_of(add, form, z, gold, box, k)
    add("\n## 注文を出す時刻（SBI 証券の S株）\n\n- " + SELL + "\n- 夜の株の売り：引けの後〜翌朝7:00（金曜に買った分は、土日に出してよい）\n" + ("- 昼の株の買い：引けの後〜翌朝7:00（夜の株の売りと一緒に出す）\n- 昼の株の売りと夜の株の買い：10:30〜14:00（昼休みでよい）\n- 夕方に出し忘れたら：7:00〜10:30 に同じ注文を出す（12時30分の値段になる）\n" if TWO else "- 昼の株の買い：7:00〜10:30\n- 昼の株の売りと夜の株の買い：13:00〜14:00\n" if B else "- 夜の株の買い：10:30〜14:00\n") + "\n" + room(form, A, B, spare, k))
    add("\n## やめる目印\n\n" + stop(form, 1, k))
    finish(L)


def day():
    """次の営業日1日ぶん（夕方版）。することを時刻の順に並べる"""
    d, form, k, last, z, A, B, (pay, gold, box, spare), (usd, eur) = start()
    L, one = [], lambda R: "、".join(f"{c}×{q}" for _, c, q, _ in R if q)
    japanese([r[1] for r in A + B])
    add, buy, day0 = L.append, [r for r in A if r[0] == "夜の株"], C.date[last].astype(object)
    add(f"# {d.month}月{d.day}日（{WEEK[d.weekday()]}）の注文表")
    add(f"形 {form} 夕方版{'（1日2回版）' if TWO else ''}、元手{97.5 * k:.1f}万円{slim(k)}。株の値段は{C.date[last]}の終値まで。\n\n| いつ | どこ | すること |\n|---|---|---|")
    fx = [r for r in money_days(day0, d) if r[0] <= d]
    for q, _, _ in fx[:-1] if fx and fx[-1][0] == d else fx:             # 株の休みの日（ゴトー日は株の営業日にしかないので、ユーロドルだけ）
        add("| {}/{}（{}）{} → {} | 国内FX | ユーロドル{:,}通貨を売り → 買い戻し |".format(q.month, q.day, WEEK[q.weekday()], *euro(q), eur))
    add(f"| {'引けの後〜' if TWO else ''}朝7時まで | 証券 | **売り**：前の営業日の引けで買った夜の株を、買った数だけ（寄りの値段。はじめの日は、売るものがない） |")
    if B:
        add(f"| {'引けの後〜朝7時まで' if TWO else '7:00〜10:30'} | 証券 | **買い**：昼の株（{'朝の寄り' if TWO else '12時30分'}の値段）　{one(B)} |")
    if any(q == d and g for q, g, _ in fx):
        add(f"| **9:54 → 10:20** | 国内FX | **ドル円{usd:,}通貨を売り → 買い戻し**。売ったらすぐ30銭上に損切りを置く（売りは9:53〜9:54、9:56を過ぎたら休む。買い戻しは10:20〜10:24） |")
    if B:
        add(f"| {noon()} | 証券 | **売り**：昼の株を、買った数だけ（引けの値段） |")
    add(f"| {noon() if B else '10:30〜14:00'} | 証券 | **買い**：夜の株（引けの値段）　{one(buy)} |")
    if any(q == d and e for q, _, e in fx):
        add("| {} → {} | 国内FX | ユーロドル{:,}通貨を売り → 買い戻し（どちらも前後5分まで。買い戻しは2分より遅らせない） |".format(*euro(d), eur))
    add("\n" + SELL)
    if TWO:
        add("\n昼の注文は、12時〜13時の昼休みでよい。夕方の注文を出し忘れたら、7:00〜10:30 に同じ注文（売りも買いも）を出す。12時30分の値段になる。")
    add("\n夜の株の控え（けさ寄らなかった銘柄や、買えない銘柄がある時だけ、上から）：" + one([r for r in A if r[0] == "控え"]))
    warn(add)
    add("\n" + room(form, A, B, spare, k))
    if pay:
        once(add, last, d, pay, A, B)
    if form == "V6" or box and d == days(d)[-1]:
        rest_of(add, form, z, gold, box, k)
    add("\n## 銘柄の名前と目安の値段\n\n**注文の画面の値段が、下の目安と1割以上ちがう銘柄は買わない**（株の分割か、値段のまちがい。第264部）。\n\n| 番号 | 会社 | 目安の値段 | どの株 |\n|---|---|---|---|")
    for t, c, q, y in buy + B + [r for r in A if r[0] == "控え"]:
        add(f"| {c} | {name(c)} | {y:,.0f}円 | {t} |")
    add("\n" + stop(form, 0, k))
    finish(L)


def year():
    """その年の、どの週も「前の週の最後の営業日の引け」までの値段だけで紙を作り、1つの表に書く"""
    global ZN, ZD
    load()
    ZN, ZD = np.load(ARG[1]), np.load(ARG[2])
    Y, form, rows, box = int(ARG[3]), ARG[4], [], FORM[ARG[4]][2]        # 高配当株の1つぶん
    bz = [int(b) for b in C.business]
    at = {b: C.date[b].astype(object) for b in bz}
    for a, b in zip(bz[:-1], bz[1:]):
        if not dt.date(Y - 1, 9, 20) < at[b] <= dt.date(Y, 12, 31) or at[a].isocalendar()[:2] == at[b].isocalendar()[:2]:
            continue                                                     # b＝週のはじめの営業日、a＝その前の営業日。前の年の秋は、高配当株の表だけを作る
        u = days(at[b])
        for d, g, e in money_days(at[a], at[b]) if at[b].year == Y else []:
            rows += [(a, d, "ドル円", "", FX[0], 0.)] * g + [(a, d, "ユーロドル", "", FX[1], 0.)] * e
        for d in u if box else []:
            r = before(d - DAY1)
            rows += [(a, d, *q) for q in payers(a, r, box)] if r == record(r.year, r.month) else []
        rows += [(a, u[0], *r) for r in nights(a, form) + noons(a, form)] if at[b].year == Y else []
    T = pd.DataFrame(rows, columns=["値段の最後の日", "日", "種類", "銘柄", "量", "目安の値段"])
    T["値段の最後の日"] = [str(C.date[i]) for i in T.値段の最後の日]
    T.to_csv(ARG[5], index=False)
    print(len(T), "行", T[T.種類 == "夜の株"].日.nunique(), "週", f"{time.time() - T0:.0f}秒")


def daily():
    """その年の、どの営業日も「前の営業日の引け」までの値段だけで一覧を作り、1つの表に書く（夕方版の確かめ用）"""
    global ZN, ZD
    load()
    ZN, ZD = np.load(ARG[1]), np.load(ARG[2])
    Y, form, rows = int(ARG[3]), ARG[4], []
    bz = [int(b) for b in C.business]
    for a, b in zip(bz[:-1], bz[1:]):
        if C.date[b].astype(object).year == Y:
            rows += [(str(C.date[a]), str(C.date[b]), *r) for r in nights(a, form) + noons(a, form)]
    pd.DataFrame(rows, columns=["値段の最後の日", "日", "種類", "銘柄", "量", "目安の値段"]).to_csv(ARG[5], index=False)
    print(len(rows), "行", f"{time.time() - T0:.0f}秒")


if __name__ == "__main__":
    dict(coin=coin, week=week, day=day, year=year, daily=daily)[CMD]()
