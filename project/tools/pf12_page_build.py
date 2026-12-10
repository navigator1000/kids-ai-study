"""12個の注文のページ（project/research/pf12_orders_page.html）を作る。
使い方: python3 -I project/tools/pf12_page_build.py <pf12_page_data.py が書いた JSON> project/research/pf12_orders_page_msg.txt project/research/pf12_orders_page.html"""
import html
import json
import os
import sys

import pandas as pd

D = json.load(open(sys.argv[1], encoding="utf-8"))
MSG = open(sys.argv[2], encoding="utf-8").read().strip()
OUT = sys.argv[3]
P = {p["no"]: p for p in D["picks"]}
T = D["total"]
_v = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "pf12_run_variants.csv")).set_index("形")
T["dd_trade"] = float(_v.loc["12個・決済朝8時15分（手で）・上下を別々の注文（OCOなし）・重なりはそのまま", "円の最大の落ち込み"])   # 円を丸める前の値（検証の表）
WD = "月火水木金土日"
NOW = dict(atr={"ETH": 114.5, "SOL": 5.07}, fx=161.09, date="12/10朝")
R1 = {a: NOW["atr"][a] * 0.01 * {"ETH": 1, "SOL": 10}[a] * NOW["fx"] for a in ("ETH", "SOL")}
SLOT = {"morning": ("朝8:20", "m"), "noon": ("昼12:30", "n"), "night": ("夜22:30", "x")}
ORDER = [7, 8, 9, 10, 2, 4, 5, 6, 12, 1, 3, 11]
e = html.escape

TEXT = {
    1: dict(kind="成行", lead="静かな夜に、ETHの口座の偏りと逆に入る。",
            how="ETHの全体の口座のロング比率（ロングの口座の数÷ショートの口座の数）の、直前に確定した1時間の値が、1年の中で上から3割なら売り・下から3割なら買い。真ん中なら注文しない。",
            cond="ATRが1年の中で下3分の1（値動きが小さい）＋DVOLの24時間の変化が下3分の1（下げた）。",
            data="ETHの5分足・ETHのロング比率（Binance先物の公開データ）・DVOL（Deribit）"),
    2: dict(kind="逆指値（片側）", lead="BTCの前の日と逆の向きに、SOLが24時間の端を抜けたら入る。",
            how="BTCの前の日（8:20〜8:15）が上げなら、SOLの直前24時間の安値に売りの逆指値。下げなら高値に買いの逆指値。片側だけ置く。",
            cond="前の日のSOLのスキュー（値動きの偏り）が真ん中（1年の上下2割に入らない）。",
            data="SOLとBTCの5分足"),
    3: dict(kind="逆指値（上下）", lead="値動きが大きい時期なのに前の日が狭かった夜、SOLが8時間の端を抜けた方に入る。",
            how="SOLの直前8時間の高値に買い・安値に売りの逆指値。上下を別々に置き、両方約定することもある。",
            cond="ATRが1年の中で上3分の1＋前の日の値幅（ATRで割った値）が下3分の1。",
            data="SOLの5分足"),
    4: dict(kind="成行", lead="出来高が多かった翌日の昼、DVOLが下げていたら、SOLの口座の偏りと逆に入る。",
            how="SOLの全体の口座のロング比率の、直前に確定した1時間の値が、1年の中で上から3割なら売り・下から3割なら買い。真ん中なら注文しない。",
            cond="DVOLの24時間の変化が下3分の1（下げた）＋前の日のSOLの出来高が上3分の1。",
            data="SOLの5分足と出来高・SOLのロング比率・DVOL"),
    5: dict(kind="逆指値（上下）", lead="出来高が少なかった翌日の昼、SOLが24時間の端を抜けた方に入る。",
            how="SOLの直前24時間の高値に買い・安値に売りの逆指値。上下を別々に置く。",
            cond="前の日のSOLの出来高が下3分の1＋スキューが真ん中。",
            data="SOLの5分足と出来高"),
    6: dict(kind="逆指値（上下）", lead="5番と同じ注文を、平日だけ出す。",
            how="SOLの直前24時間の高値に買い・安値に売りの逆指値（5番と同じ値段）。上下を別々に置く。",
            cond="前の日のSOLの出来高が下3分の1＋平日（月〜金の8:20から始まる日）。",
            data="SOLの5分足と出来高"),
    7: dict(kind="成行", lead="BTCの口座が大きく偏った朝、ETHでその逆に入る。",
            how="BTCの全体の口座のロング比率の8:15の値が、1年の中で上から2割なら売り・下から2割なら買い（WC03b）。間なら注文しない。",
            cond="DVOLの24時間の変化が下3分の1（下げた）＋その向きが20日平均の側（前の日の終値が20日平均より上なら買いだけ、下なら売りだけ）。",
            data="ETHの5分足・BTCのロング比率・DVOL"),
    8: dict(kind="逆指値（上下）", lead="朝8:20、ETHが直前4時間の端を抜けた方に入る。",
            how="ETHの直前4時間の高値に買い・安値に売りの逆指値。上下を別々に置き、両方約定することもある。",
            cond="DVOLの24時間の変化が真ん中の3分の1＋ETHのロング比率（8:15の値）が真ん中（1年の順位0.3〜0.7）。",
            data="ETHの5分足・ETHのロング比率・DVOL"),
    9: dict(kind="成行", lead="朝8:20、SOLを20日平均の側に入る。",
            how="8:20の直前の値段が、5分足の終値5,760本（20日分）の平均より上なら買い・下なら売り。",
            cond="DVOLの24時間の変化が下3分の1（下げた）＋前の日のSOLの出来高が上3分の1。",
            data="SOLの5分足と出来高・DVOL"),
    10: dict(kind="成行", lead="土日の朝8:20、SOLを20日平均の側に入る。",
             how="9番と同じ向き（8:20の直前の値段と、20日分の5分足の平均を比べる）。",
             cond="土日（土曜・日曜の8:20から始まる日）＋その向きが前の日のスキューの向き（1年の上から2割なら買いだけ、下から2割なら売りだけ）。",
             data="SOLの5分足"),
    11: dict(kind="成行", lead="建玉が大きく増えた日の夜、SOLの24時間の向きに乗る。",
             how="直前24時間でSOLが上げていれば買い・下げていれば売り。",
             cond="建玉の24時間の増え方が1年の中で上3分の1＋その向きが前の日の値動き（8:20〜8:15）と逆。",
             data="SOLの5分足・SOLの建玉（Binance先物の公開データ）"),
    12: dict(kind="逆指値（片側）", lead="出来高が少なかった翌日の昼、ETHの5日の向きの側だけ逆指値を置く。",
             how="5日の値動き（前の日の終値−5日前の始値）が上げなら、直前24時間の高値に買いの逆指値。下げなら安値に売りの逆指値。",
             cond="前の日のETHの出来高が下3分の1。",
             data="ETHの5分足と出来高"),
}
EXPIRY = {"morning": "12:20", "noon": "16:30", "night": "翌1:45"}
SERVER = {"morning": ("5:20", "6:20"), "noon": ("9:30", "10:30"), "night": ("18:45", "19:45")}
LB = {2: 24, 3: 8, 5: 24, 6: 24, 8: 4, 12: 24}


def yen(v, sign=True):
    s = f"{abs(v):,.0f}円"
    return (("+" if v > 0 else "−" if v < 0 else "±") + s) if sign else s


def px(v):
    return f"{v:,.2f}"


def sjp(s):
    return "買い" if s > 0 else "売り"


def pfs(v):
    return "—" if v != v else f"{v:.2f}"


def dlabel(day):
    t = pd.Timestamp(day)
    return f"{t.year}年{t.month}月{t.day}日（{WD[t.dayofweek]}）"


def hm(s):
    t = pd.Timestamp(s)
    return f"{t.hour}:{t.minute:02d}"


def example_text(p):
    out = []
    for o in p["example"]:
        sl = f"損切り {px(o['sl'])}" + (f"・利確 {px(o['tp'])}" if o["tp"] else "・利確なし")
        if o["why"] == "8:15に決済":
            end = f"翌朝8:15に {px(o['xp'])} で決済"
        else:
            end = f"{'翌' if o['tx'][:10] != o['day'] and int(o['tx'][11:13]) < 9 else ''}{hm(o['tx'])}に{o['why']}（{px(o['xp'])}）"
        res = f"<b>{o['R']:+.2f}R・{yen(o['yen'])}</b>"
        k = p["no"]
        if o["kind"] == 0:
            if k in (1, 4):
                why = f"ロング比率の1年の順位が{o['ref']:.2f}（{'上から3割' if o['side'] < 0 else '下から3割'}）"
            elif k == 7:
                why = f"BTCのロング比率が1年の{'上から2割' if o['side'] < 0 else '下から2割'}"
            elif k in (9, 10):
                why = f"直前の値段 {px(o['px_before'])} が20日平均 {px(o['ref'])} より{'下' if o['side'] < 0 else '上'}"
            else:
                why = f"直前の値段 {px(o['px_before'])} が24時間前の {px(o['ref'])} より{'下' if o['side'] < 0 else '上'}"
            out.append(f"{why}なので、{p['coin']}を成行で{sjp(o['side'])}（{px(o['e'])}）。{sl}。→ {end}。{res}")
        else:
            lb = LB[k]
            if k in (2, 12):
                pre = ("BTCの前の日が" + ("上げ" if o["side"] < 0 else "下げ")) if k == 2 else ("5日の値動きが" + ("下げ" if o["side"] < 0 else "上げ"))
                put = f"{pre}なので、直前{lb}時間の{'安値' if o['side'] < 0 else '高値'} {px(o['level'])} に{sjp(o['side'])}の逆指値だけを置く（{o['until']}まで）"
            else:
                put = f"直前{lb}時間の高値 {px(o['hi'])} に買い・安値 {px(o['lo'])} に売りの逆指値（{o['until']}まで）"
            out.append(f"{put}。→ {hm(o['te'])}に{'安値を割って売り' if o['side'] < 0 else '高値を抜けて買い'}（{px(o['e'])}）。{sl}。→ {end}。{res}")
    return out


def card(k):
    p, t = P[k], TEXT[k]
    sj, sc = SLOT[p["slot"]]
    sl = f"ATR×{p['sl']:g}"
    tp = f"利確 ATR×{p['tp']:g}" if p["tp"] else "利確なし"
    r1 = R1[p["coin"]]
    exp = "—（成行）" if p["kind"] in ("B", "W") else f"{EXPIRY[p['slot']]}（MT5のサーバー時刻で冬{SERVER[p['slot']][0]}・夏{SERVER[p['slot']][1]}）"
    yrs = "・".join(f"{y} {yen(v)}" for y, v in sorted(p["years"].items(), key=lambda x: int(x[0])))
    w = p["why"]
    stale = ""
    if "stale_pf" in p:
        stale = (f"<dt>通知での判定</dt><dd>ロング比率を1日遅れの値で判定すると、PF {p['stale_pf']:.2f}"
                 f"（{p['stale_n']}回）。<a href=\"#line\">LINEの通知</a>を参照。</dd>")
    ex = "".join(f"<p>{x}</p>" for x in example_text(p))
    best = max(("5時", p["pf500"]), ("7時", p["pf700"]), ("8:15", p["pf815"]), key=lambda x: x[1])[0]
    return f"""
<article class="pick s-{sc}" id="p{k}">
  <header class="ph">
    <div class="pid"><span class="pno">{k}<small>番</small></span><span class="pcoin">{p['coin']}</span><span class="chip"><i class="sw dot c-{sc}"></i>{sj}</span><span class="chip plain">{t['kind']}</span></div>
    <div class="ppf"><b>{p['pf']:.2f}</b><span>PF（{p['n']}回）</span></div>
  </header>
  <p class="lead">{t['lead']}</p>
  <div class="pcols">
    <dl class="kv">
      <dt>向き・値段</dt><dd>{t['how']}</dd>
      <dt>損切り・利確</dt><dd>損切り {sl}・{tp}。入った値段から測る。残りは翌朝8:15に決済。</dd>
      <dt>逆指値の期限</dt><dd>{exp}</dd>
      <dt>条件</dt><dd>{t['cond']}</dd>
      <dt>使うデータ</dt><dd>{t['data']}</dd>
      <dt>今の大きさ</dt><dd>損切りまで約{r1 * p['sl']:,.0f}円{f'・利確まで約{r1 * p["tp"]:,.0f}円' if p['tp'] else ''}（0.01ロット、{NOW['date']}のATRで）</dd>
    </dl>
    <dl class="kv nums">
      <dt>注文が出る日</dt><dd>月{p['order_days']:.1f}日 → 取引は月{p['per_month']:.1f}回</dd>
      <dt>前半→後半のPF</dt><dd>{pfs(p['pf_a'])} → {pfs(p['pf_b'])}<small>2021〜2023年 → 2024〜2026年</small></dd>
      <dt>勝率・1回の平均</dt><dd>{p['win']:.0f}%・{p['avgR']:+.2f}R</dd>
      <dt>1年の円・落ち込み</dt><dd>{yen(p['yen_yr'])}・{yen(p['dd'], False)}<small>一番大きい負けは{yen(p['worst'])}</small></dd>
      <dt>決済の内わけ</dt><dd>8:15 {w['8:15に決済']}回・損切り {w['損切り']}回・利確 {w['利確']}回</dd>
      <dt>決済の時刻別のPF</dt><dd>5時 {pfs(p['pf500'])}・7時 {pfs(p['pf700'])}・8:15 {pfs(p['pf815'])}<small>{'8:15が一番よい' if best == '8:15' else f'{best}に閉じる方がよかった'}</small></dd>
      <dt>条件なし・別の銘柄</dt><dd>条件なしの土台 {pfs(p['base'])}・{'SOL' if p['coin'] == 'ETH' else 'ETH'}で同じ形 {pfs(p['other'])}<small>どちらも元の形（5時に決済）</small></dd>
      {stale}
      <dt>年ごと</dt><dd class="yrs">{yrs}</dd>
    </dl>
  </div>
  <div class="ex"><h4>最近の例 <span>{dlabel(p['example'][0]['day'])} {sj[1:]}</span></h4>{ex}</div>
</article>"""


def table_rows():
    out = []
    for k in ORDER:
        p, t = P[k], TEXT[k]
        sj, sc = SLOT[p["slot"]]
        tp = f"×{p['tp']:g}" if p["tp"] else "なし"
        out.append(f"""<tr><td data-label="番号"><a href="#p{k}"><b>{k}番</b></a></td>
<td data-label="時刻・銘柄"><span class="tdot"><i class="sw dot c-{sc}"></i>{sj}</span> {p['coin']}</td>
<td data-label="注文">{t['kind']}<small>{t['lead']}</small></td>
<td data-label="損切り・利確" class="num">×{p['sl']:g} ・ {tp}</td>
<td data-label="月の注文日・取引" class="num">{p['order_days']:.1f}日・{p['per_month']:.1f}回</td>
<td data-label="PF（前半→後半）" class="num"><b>{p['pf']:.2f}</b><small>{pfs(p['pf_a'])}→{pfs(p['pf_b'])}</small></td>
<td data-label="1年の円" class="num">{yen(p['yen_yr'])}</td>
<td data-label="落ち込み" class="num">{yen(p['dd'], False)}</td></tr>""")
    out.append(f"""<tr class="sum"><td data-label="番号"><b>12個</b></td><td data-label="時刻・銘柄">3つの時刻</td><td data-label="注文">重なった注文はロットを足す</td>
<td data-label="損切り・利確" class="num">—</td><td data-label="月の注文日・取引" class="num">26.3日・{T['n'] / (D['years'] * 12):.1f}回</td>
<td data-label="PF（前半→後半）" class="num"><b>{T['pf']:.2f}</b><small>{T['pf_a']:.2f}→{T['pf_b']:.2f}</small></td>
<td data-label="1年の円" class="num">{yen(T['yen_yr'])}</td><td data-label="落ち込み" class="num">{yen(T['dd_trade'], False)}</td></tr>""")
    return "\n".join(out)


def _series():
    s = pd.Series({pd.Timestamp(d): v for d, v in T["series"]})
    s = s.reindex(pd.date_range("2021-01-01", s.index[-1], freq="D")).ffill().fillna(0)
    return [[f"{t:%Y-%m-%d}", int(v)] for t, v in s.items()]


T["series"] = _series()


def chart_data():
    s = T["series"]
    return json.dumps(dict(d=[x[0] for x in s], v=[x[1] for x in s]), separators=(",", ":"))


cards = {sl: "".join(card(k) for k in ORDER if P[k]["slot"] == sl) for sl in ("morning", "noon", "night")}
years_tbl = "".join(f"<tr><td>{y}年</td><td class=\"num\">{yen(v)}</td></tr>" for y, v in sorted(T["years"].items(), key=lambda x: int(x[0])))
msg = e(MSG)

CSS = """
/* VOICE: 運用の手引き。決まりを先に、数字はあと。短い文で言い切る
   IDEA: 1日を8:20・12:30・22:30・翌8:15の4つの時刻で区切り、12個をその時刻に並べる
   PICTURE: 8:20〜翌8:15の時間の帯に、注文を出す時刻・逆指値の期限・決済を置いた図
   COLOUR: 深い緑の帯と白い紙面。時刻の印だけ色を持つ（朝＝青・昼＝橙・夜＝緑）
   TYPE: 見出しと大きい数字はInter Tight、本文はInter＋Noto Sans JP、数字は等幅
   LAYOUT: 1段組み66rem。流れ→一覧表→時刻ごとのカード→量・やめる線・通知・データ */
:root{
  color-scheme:light dark;
  --bg:light-dark(#ffffff,#0f1513);
  --bg-2:light-dark(#f3f7f5,#151d1a);
  --hover:light-dark(#f1f6f3,#17201d);
  --ink:light-dark(#0f1f1b,#e6eeeb);
  --ink-2:light-dark(#55635f,#9fb1ab);
  --rule:light-dark(#dfe6e3,#26312e);
  --ref:light-dark(#9eaca7,#5a6b65);
  --band:light-dark(#00463c,#0a3d35);
  --lime:#e6f5c8;
  --acc:light-dark(#1f7a66,#5cc2a5);
  --acc-ink:light-dark(#00463c,#c9ecd9);
  --acc-bg:light-dark(#e6f5c8,#1c2b26);
  --s-m:light-dark(#1d6fc9,#4a9ff0);
  --s-n:light-dark(#f47230,#e76624);
  --s-x:light-dark(#00b894,#00a888);
  --line:light-dark(#1d6fc9,#4a9ff0);
  --warn:light-dark(#c2410c,#ee6a55);
  --tip-bg:light-dark(#0f1f1b,#e6eeeb);
  --tip-ink:light-dark(#ffffff,#0f1513);
  --focus:light-dark(#1d6fc9,#4a9ff0);
  --link:light-dark(#0b6b57,#7fd6bb);
}
:root[data-theme="light"]{color-scheme:light}
:root[data-theme="dark"]{color-scheme:dark}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:400 16px/1.8 "Inter","Noto Sans JP",system-ui,sans-serif;overflow-x:hidden}
a{color:var(--link);text-underline-offset:.18em}
.gut{padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.wrap{max-width:66rem;margin:0 auto}
.num{font-variant-numeric:tabular-nums}

.mast{background:var(--band);color:#fff;padding-top:clamp(2.5rem,6vw,4.25rem);padding-bottom:clamp(2rem,4.5vw,3rem)}
.kicker{margin:0 0 1rem;font:600 .8rem/1.5 "Inter","Noto Sans JP",sans-serif;letter-spacing:.06em;color:var(--lime)}
h1{margin:0;max-width:21em;font:700 clamp(1.65rem,4.1vw,2.8rem)/1.32 "Inter Tight","Noto Sans JP",sans-serif;font-feature-settings:"palt" 1;letter-spacing:.01em;word-break:auto-phrase;text-wrap:balance}
.dek{margin:1.1rem 0 0;max-width:44rem;color:rgb(255 255 255 / .88);font-size:1rem;line-height:1.85}
.figrow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin-top:2.25rem;border-top:1px solid rgb(255 255 255 / .24)}
.fig{padding:1.1rem 1.2rem 0 0;min-width:0}
.fig + .fig{padding-left:1.2rem;border-left:1px solid rgb(255 255 255 / .24)}
.fig b{display:block;font:700 clamp(1.9rem,4vw,2.55rem)/1.1 "Inter Tight",sans-serif;font-variant-numeric:tabular-nums}
.fig b small{margin-left:.12em;font:700 .5em/1 "Noto Sans JP",sans-serif}
.fig span{display:block;margin-top:.5rem;font-size:.86rem;line-height:1.55}
.fig em{display:block;margin-top:.3rem;font-style:normal;font-size:.8rem;line-height:1.55;color:var(--lime)}
@media (max-width:780px){
  .figrow{grid-template-columns:repeat(2,minmax(0,1fr))}
  .fig:nth-child(3){padding-left:0;border-left:0}
  .fig:nth-child(n+3){margin-top:1.1rem;border-top:1px solid rgb(255 255 255 / .24)}
}

.toc{border-bottom:1px solid var(--rule)}
.toc ol{list-style:none;margin:0 auto;padding:1rem 0 .9rem;display:flex;flex-wrap:wrap;gap:.45rem .5rem;max-width:66rem}
.toc a{display:inline-flex;align-items:center;gap:.4rem;min-height:32px;padding:.15rem .75rem;border:1px solid var(--rule);border-radius:999px;color:var(--ink);text-decoration:none;font-size:.82rem;line-height:1.4}
.toc a:hover{border-color:var(--ink-2)}
.toc a b{font:700 .78rem/1 "Inter Tight",sans-serif;color:var(--acc-ink)}

main{padding-bottom:1rem}
section{padding-top:clamp(2.75rem,6vw,4rem);scroll-margin-top:.5rem}
h2{display:flex;align-items:baseline;gap:.7rem;margin:0 0 .9rem;font:700 clamp(1.25rem,2.5vw,1.6rem)/1.45 "Inter Tight","Noto Sans JP",sans-serif;font-feature-settings:"palt" 1;word-break:auto-phrase}
h2 .no{flex:none;display:inline-grid;place-items:center;width:1.85rem;height:1.85rem;border-radius:7px;background:var(--acc-bg);color:var(--acc-ink);font:700 .95rem/1 "Inter Tight",sans-serif;transform:translateY(-.12rem)}
h3{display:flex;align-items:center;gap:.55rem;margin:2.4rem 0 .5rem;font:700 1.1rem/1.5 "Inter Tight","Noto Sans JP",sans-serif;font-feature-settings:"palt" 1}
h3 small{font:400 .85rem/1.5 "Inter","Noto Sans JP",sans-serif;color:var(--ink-2)}
section > p,section > ul,.prose{max-width:44rem;text-wrap:pretty}
section ul{padding-left:1.2rem}
section li{margin:.3rem 0}
.note{margin:.5rem 0 0;max-width:44rem;font-size:.84rem;line-height:1.7;color:var(--ink-2)}
.callout{max-width:44rem;margin:1rem 0 1.25rem;padding:.95rem 1.15rem;border-left:4px solid var(--acc);border-radius:0 8px 8px 0;background:var(--bg-2)}
.callout p{margin:0}
.callout p + p{margin-top:.4rem}
.callout.warn{border-left-color:var(--warn)}

.sw{flex:none;display:inline-block;background:var(--c)}
.sw.dot{width:10px;height:10px;border-radius:50%}
.c-m{--c:var(--s-m)} .c-n{--c:var(--s-n)} .c-x{--c:var(--s-x)}

/* 1日の時間の帯 */
.day{margin:1.4rem 0 .4rem}
.drow{display:grid;grid-template-columns:15rem minmax(0,1fr);column-gap:1rem;align-items:center;padding:.45rem 0}
.drow + .drow{border-top:1px solid var(--rule)}
.dl{font-size:.9rem;line-height:1.45}
.dl b{display:flex;align-items:center;gap:.45rem;font-weight:600}
.dl small{display:block;margin-top:.15rem;font-size:.78rem;line-height:1.55;color:var(--ink-2);word-break:auto-phrase}
.dt{position:relative;height:2.6rem;margin:0 7px}
.dt .hold{position:absolute;top:50%;right:0;border-top:2px dashed var(--ref)}
.dt .band{position:absolute;top:50%;height:10px;margin-top:-5px;border-radius:5px;background:var(--c)}
.dt .dot{position:absolute;top:50%;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;background:var(--c);box-shadow:0 0 0 2px var(--bg)}
.dt .end{position:absolute;top:18%;bottom:18%;right:0;border-left:2px solid var(--ink)}
.dax{position:relative;height:1.6rem;margin:0 7px 0 calc(16rem + 7px)}
.dax span{position:absolute;top:.2rem;transform:translateX(-50%);font-size:.76rem;line-height:1;color:var(--ink-2);font-variant-numeric:tabular-nums;white-space:nowrap}
.dax span.first{transform:none}
.dax span.last{transform:translateX(-100%)}
.dax span b{color:var(--ink);font-weight:600}
@media (max-width:640px){
  .drow{grid-template-columns:minmax(0,1fr)}
  .dt{height:2.1rem}
  .dax{margin-left:7px}
}

/* 表 */
.tbl{overflow-x:auto;margin:1rem 0 .5rem}
table{width:100%;border-collapse:collapse;font-size:.87rem;line-height:1.5;font-variant-numeric:tabular-nums}
th,td{padding:.55rem .6rem;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
th{font-size:.78rem;font-weight:600;color:var(--ink-2);line-height:1.4;vertical-align:bottom}
td.num,th.num{text-align:right;white-space:nowrap}
td small{display:block;font-size:.77rem;color:var(--ink-2);white-space:normal}
td b{font-weight:600}
td a{text-decoration:none}
tr.sum td{background:var(--bg-2)}
.tdot{display:inline-flex;align-items:center;gap:.35rem;white-space:nowrap}
.tbl th:first-child{white-space:nowrap}
@media (min-width:641px){table.stack td:first-child,table.stack td:nth-child(2){white-space:nowrap}}
@media (max-width:640px){
  table.stack thead{display:none}
  table.stack,table.stack tbody,table.stack tr{display:block;width:100%}
  table.stack tr{padding:.7rem 0;border-bottom:1px solid var(--rule)}
  table.stack td{display:grid;grid-template-columns:7.6rem minmax(0,1fr);gap:.7rem;padding:.18rem 0;border:0;text-align:left;white-space:normal}
  table.stack td::before{content:attr(data-label);font-size:.76rem;line-height:1.6;color:var(--ink-2)}
  table.stack td small{display:inline;margin-left:.4rem}
}

/* 線の図 */
.lc{margin-top:1.4rem}
.lc h4{margin:0;font-size:.95rem;line-height:1.5}
.lc .sub{margin:.1rem 0 .4rem;font-size:.82rem;color:var(--ink-2)}
.lcsvg{display:block;width:100%;overflow:visible;touch-action:pan-y}
.lcsvg:focus{outline:none}
.lcsvg:focus-visible{outline:2px solid var(--focus);outline-offset:4px;border-radius:4px}
.lcsvg .gr{stroke:var(--rule);stroke-width:1}
.lcsvg .zero{stroke:var(--ref);stroke-width:1}
.lcsvg .axt{fill:var(--ink-2);font:400 12px Inter,"Noto Sans JP",sans-serif}
.lcsvg .ln{fill:none;stroke:var(--line);stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.lcsvg .ddb{fill:var(--warn);opacity:.12}
.lcsvg .ddt{fill:var(--ink-2);font:400 11px Inter,"Noto Sans JP",sans-serif}
.lcsvg .endl{fill:var(--ink);font:600 12px Inter,"Noto Sans JP",sans-serif}
.lcsvg .cx{stroke:var(--ink-2);stroke-width:1}
.lcsvg .pt{fill:var(--line);stroke:var(--bg);stroke-width:2}
details.tview{margin:.6rem 0 0}
details.tview summary{display:inline-flex;align-items:center;min-height:28px;cursor:pointer;font-size:.84rem;color:var(--ink-2)}
details.tview summary:hover{color:var(--ink)}
details.tview table{max-width:22rem}
.tip{position:fixed;z-index:20;display:none;max-width:min(20rem,calc(100vw - 16px));padding:.55rem .75rem;border-radius:8px;background:var(--tip-bg);color:var(--tip-ink);font-size:.8rem;line-height:1.6;pointer-events:none;box-shadow:0 6px 20px rgb(0 0 0 / .2)}
.tip strong{display:block;font-weight:600}

/* カード */
.pick{margin:1rem 0 0;padding:1.1rem 1.2rem 1.15rem;border:1px solid var(--rule);border-radius:12px;scroll-margin-top:.5rem}
.pick + .pick{margin-top:1.1rem}
.ph{display:flex;align-items:flex-start;justify-content:space-between;gap:1rem}
.pid{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem .6rem}
.pno{font:700 1.7rem/1 "Inter Tight",sans-serif}
.pno small{margin-left:.1em;font:700 .9rem/1 "Noto Sans JP",sans-serif}
.pcoin{font:700 1.05rem/1 "Inter Tight",sans-serif}
.chip{display:inline-flex;align-items:center;gap:.35rem;min-height:26px;padding:.05rem .6rem;border:1px solid var(--rule);border-radius:999px;font-size:.8rem;line-height:1.4;white-space:nowrap}
.chip.plain{color:var(--ink-2)}
.ppf{flex:none;text-align:right}
.ppf b{display:block;font:700 1.7rem/1 "Inter Tight",sans-serif;font-variant-numeric:tabular-nums}
.ppf span{display:block;margin-top:.25rem;font-size:.76rem;color:var(--ink-2);white-space:nowrap}
.lead{margin:.7rem 0 .2rem;font-weight:600;line-height:1.7}
.pcols{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:0 1.8rem}
.kv{display:grid;grid-template-columns:7.4rem minmax(0,1fr);gap:0 .9rem;margin:.5rem 0 0;font-size:.87rem;line-height:1.65}
.kv dt{padding:.38rem 0;color:var(--ink-2);font-size:.8rem;line-height:1.6;border-top:1px solid var(--rule)}
.kv dd{margin:0;padding:.35rem 0;border-top:1px solid var(--rule);font-variant-numeric:tabular-nums;min-width:0}
.kv dd small{display:block;font-size:.76rem;color:var(--ink-2)}
.kv dd.yrs{font-size:.8rem;line-height:1.7}
.ex{margin:.9rem 0 0;padding:.75rem .95rem;border-radius:8px;background:var(--bg-2)}
.ex h4{margin:0 0 .25rem;font-size:.84rem;line-height:1.5}
.ex h4 span{margin-left:.35rem;font-weight:400;color:var(--ink-2)}
.ex p{margin:0;font-size:.86rem;line-height:1.75}
.ex p + p{margin-top:.35rem}
.ex b{font-weight:600;font-variant-numeric:tabular-nums}
@media (max-width:820px){.pcols{grid-template-columns:minmax(0,1fr)}}
@media (max-width:480px){
  .pick{padding:.95rem .9rem 1rem}
  .kv{grid-template-columns:6.2rem minmax(0,1fr);gap:0 .7rem}
  .pno{font-size:1.45rem}
  .ppf b{font-size:1.45rem}
}

/* タイル・手順 */
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin:1.4rem 0 1rem}
.tile{border:1px solid var(--rule);border-radius:10px;padding:1rem 1.1rem;min-width:0}
.tile h4{margin:0;font-size:.88rem;line-height:1.5;color:var(--ink-2);font-weight:600}
.tile .big{margin:.3rem 0 0;font:700 1.9rem/1.15 "Inter Tight","Noto Sans JP",sans-serif;font-variant-numeric:tabular-nums}
.tile .big small{font-size:.5em;color:var(--ink-2);margin-left:.2em}
.tile p{margin:.5rem 0 0;font-size:.84rem;line-height:1.65}
@media (max-width:780px){.tiles{grid-template-columns:1fr}}
ol.steps{counter-reset:s;list-style:none;margin:1.2rem 0;padding:0;max-width:46rem}
ol.steps li{counter-increment:s;position:relative;margin:0;padding:0 0 1rem 2.7rem}
ol.steps li::before{content:counter(s);position:absolute;left:0;top:.15rem;display:grid;place-items:center;width:1.8rem;height:1.8rem;border-radius:50%;background:var(--acc-bg);color:var(--acc-ink);font:700 .85rem/1 "Inter Tight",sans-serif}
ol.steps b{display:block;font-weight:700}
ol.steps span{display:block;font-size:.88rem;line-height:1.7;color:var(--ink-2)}

/* LINE の文面 */
.msg{max-width:30rem;margin:1rem 0;padding:.9rem 1rem;border-radius:14px 14px 14px 4px;background:var(--bg-2);border:1px solid var(--rule);font-size:.84rem;line-height:1.7;white-space:pre-wrap;word-break:break-word}
footer{margin-top:3.5rem;padding-top:1.4rem;padding-bottom:3rem;border-top:1px solid var(--rule);font-size:.82rem;line-height:1.75;color:var(--ink-2)}
footer code,section code{font-size:.92em;word-break:break-all}
"""

JS = r"""
(() => {
  const D = __DATA__;
  const svg = document.getElementById('cum');
  const tip = document.getElementById('tip');
  if (!svg) return;
  const NS = 'http://www.w3.org/2000/svg';
  const n = D.v.length;
  const vmax = Math.max(...D.v), vmin = Math.min(0, ...D.v);
  const top = Math.ceil(vmax / 5000) * 5000;
  let W = 0, H = 260, pad = {l: 52, r: 76, t: 14, b: 26}, xs, ys, cx, pt, idx = n - 1;
  const el = (t, a, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); (p || svg).appendChild(e); return e; };
  const fmt = v => (v >= 0 ? '+' : '−') + Math.abs(v).toLocaleString('ja-JP') + '円';
  function draw() {
    W = svg.clientWidth || svg.parentNode.clientWidth;
    if (W < 300) { pad.r = 12; }
    else { pad.r = 76; }
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.setAttribute('height', H);
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    xs = i => pad.l + (i / (n - 1)) * iw;
    ys = v => pad.t + (1 - (v - vmin) / (top - vmin)) * ih;
    for (let v = 0; v <= top; v += 5000) {
      el('line', {x1: pad.l, x2: W - pad.r, y1: ys(v), y2: ys(v), class: v === 0 ? 'zero' : 'gr'});
      const t = el('text', {x: pad.l - 8, y: ys(v) + 4, 'text-anchor': 'end', class: 'axt'}); t.textContent = v === 0 ? '0' : (v / 1000) + '千';
    }
    const i0 = D.d.indexOf(D.dd[0]), i1 = D.d.indexOf(D.dd[1]);
    if (i0 >= 0 && i1 > i0) {
      el('rect', {x: xs(i0), y: pad.t, width: Math.max(2, xs(i1) - xs(i0)), height: ih, class: 'ddb'});
      const t = el('text', {x: xs(i0) - 6, y: pad.t + 12, 'text-anchor': 'end', class: 'ddt'}); t.textContent = '一番大きい落ち込み';
    }
    let yr = null;
    D.d.forEach((d, i) => {
      const y = d.slice(0, 4);
      if (y !== yr && d.slice(5, 7) === '01') { yr = y; const t = el('text', {x: xs(i), y: H - 6, 'text-anchor': 'middle', class: 'axt'}); t.textContent = y; }
    });
    let path = '';
    const step = Math.max(1, Math.floor(n / (iw * 1.5)));
    for (let i = 0; i < n; i += step) path += (i ? 'L' : 'M') + xs(i).toFixed(1) + ',' + ys(D.v[i]).toFixed(1);
    path += 'L' + xs(n - 1).toFixed(1) + ',' + ys(D.v[n - 1]).toFixed(1);
    el('path', {d: path, class: 'ln'});
    if (pad.r > 20) { const t = el('text', {x: xs(n - 1) + 8, y: ys(D.v[n - 1]) + 4, class: 'endl'}); t.textContent = fmt(D.v[n - 1]); }
    cx = el('line', {y1: pad.t, y2: pad.t + ih, class: 'cx', visibility: 'hidden'});
    pt = el('circle', {r: 4.5, class: 'pt', visibility: 'hidden'});
  }
  function show(i, ev) {
    idx = Math.max(0, Math.min(n - 1, i));
    const x = xs(idx), y = ys(D.v[idx]);
    cx.setAttribute('x1', x); cx.setAttribute('x2', x); cx.setAttribute('visibility', 'visible');
    pt.setAttribute('cx', x); pt.setAttribute('cy', y); pt.setAttribute('visibility', 'visible');
    const d = D.d[idx];
    tip.innerHTML = `<strong>${d.slice(0, 4)}年${+d.slice(5, 7)}月${+d.slice(8, 10)}日まで</strong>積み上げ ${fmt(D.v[idx])}`;
    tip.style.display = 'block';
    const r = svg.getBoundingClientRect();
    const px = ev && ev.clientX != null ? ev.clientX : r.left + x;
    const py = r.top + y;
    const tw = tip.offsetWidth, th = tip.offsetHeight;
    let L = px + 14; if (L + tw > window.innerWidth - 8) L = px - tw - 14;
    tip.style.left = Math.max(8, L) + 'px';
    tip.style.top = Math.max(8, Math.min(window.innerHeight - th - 8, py - th - 10)) + 'px';
  }
  function hide() { tip.style.display = 'none'; if (cx) { cx.setAttribute('visibility', 'hidden'); pt.setAttribute('visibility', 'hidden'); } }
  svg.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect();
    const iw = W - pad.l - pad.r;
    show(Math.round(((ev.clientX - r.left - pad.l) / iw) * (n - 1)), ev);
  });
  svg.addEventListener('pointerleave', hide);
  svg.addEventListener('blur', hide);
  svg.addEventListener('keydown', ev => {
    const s = ev.shiftKey ? 30 : 7;
    if (ev.key === 'ArrowRight') { show(idx + s); ev.preventDefault(); }
    else if (ev.key === 'ArrowLeft') { show(idx - s); ev.preventDefault(); }
    else if (ev.key === 'Escape') hide();
  });
  svg.addEventListener('focus', () => show(idx));
  draw();
  let rt; window.addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(draw, 120); });
})();
"""

stale_rows = "".join(
    f"<tr><td><a href=\"#p{k}\">{k}番</a> {P[k]['coin']}・{SLOT[P[k]['slot']][0]}<small>{u}</small></td>"
    f"<td class=\"num\">{P[k]['pf']:.2f}<small>{P[k]['n']}回</small></td><td class=\"num\"><b>{P[k]['stale_pf']:.2f}</b><small>{P[k]['stale_n']}回</small></td></tr>"
    for k, u in ((7, "向き（BTCの8:15の値）"), (8, "条件（ETHの8:15の値）"), (4, "向き（SOLの1時間の値）"), (1, "向き（ETHの1時間の値）")))

data_js = json.dumps(dict(d=[x[0] for x in T["series"]], v=[x[1] for x in T["series"]], dd=[T["dd_from"], T["dd_to"]]), separators=(",", ":"))
yrs_total = "・".join(f"{y}年 {yen(v)}" for y, v in sorted(T["years"].items(), key=lambda x: int(x[0])))

PAGE = f"""<title>12個の注文</title>
<meta name="claude:search" content="ETH・SOLの12個の注文（朝8:20・昼12:30・夜22:30）の決まり。向き・逆指値の値段・損切り・利確・期限（MT5のサーバー時刻）・条件、月の注文の日数、PF（前半・後半・決済の時刻別）、円と落ち込み、最近の取引の例、量、やめる線、LINE通知の中身と1日遅れのロング比率の影響">
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600;700&family=Inter:wght@400;600&family=Noto+Sans+JP:wght@400;500;700&display=swap">
<style>{CSS}</style>

<header class="mast gut"><div class="wrap">
  <p class="kicker">ETH・SOL｜朝8:20・昼12:30・夜22:30｜1つ0.01ロット</p>
  <h1>12個の注文の決まりと、6年の成績</h1>
  <p class="dek">PF1.5探しで残った12個を、手で回す形（翌朝8:15に決済、上下の逆指値は別々に置く）にまとめたページです。毎日LINEに届く注文も、同じ決まりで計算しています。期間は2021年1月〜2026年11月25日、値段はBinanceの5分足。</p>
  <div class="figrow">
    <div class="fig"><b>{T['pf']:.2f}</b><span>PF（{T['n']:,}回・月{T['n'] / (D['years'] * 12):.0f}回）</span><em>前半{T['pf_a']:.2f} → 後半{T['pf_b']:.2f}</em></div>
    <div class="fig"><b>{T['yen_yr']:,.0f}<small>円</small></b><span>1年あたり（0.01ロットずつ）</span><em>2025年は{yen(T['years']['2025'])}</em></div>
    <div class="fig"><b>{T['dd_trade']:,.0f}<small>円</small></b><span>一番大きい落ち込み</span><em>{T['dd_label']}</em></div>
    <div class="fig"><b>26<small>日</small></b><span>注文を出す日（1か月あたり）</span><em>1日の注文は多くて7つ</em></div>
  </div>
</div></header>

<nav class="toc gut" aria-label="目次"><ol>
  <li><a href="#flow"><b>1</b>1日の流れ</a></li>
  <li><a href="#list"><b>2</b>12個の一覧</a></li>
  <li><a href="#each"><b>3</b>1つずつの中身</a></li>
  <li><a href="#size"><b>4</b>量とお金</a></li>
  <li><a href="#stop"><b>5</b>やめる線</a></li>
  <li><a href="#line"><b>6</b>LINEの通知</a></li>
  <li><a href="#data"><b>7</b>データと注意</a></li>
</ol></nav>

<main class="gut"><div class="wrap">

<section id="flow">
  <h2><span class="no">1</span>1日の流れ</h2>
  <p>1日は朝8:20に始まり、翌朝8:15に全部を閉じて終わる。注文を出す時刻は3つしかない。成行はその時刻に入り、逆指値は期限まで置いておく。約定した注文は、損切り・利確に届かなければ翌朝8:15まで持つ。</p>
  <div class="day" role="img" aria-label="8時20分から翌朝8時15分までの時間の帯。朝8時20分に7・9・10番の成行と8番の逆指値（12時20分まで）、昼12時30分に4番の成行と2・5・6・12番の逆指値（16時30分まで）、夜22時30分に1・11番の成行と3番の逆指値（翌1時45分まで）。全部を翌朝8時15分に決済する。">
    <div class="drow"><div class="dl"><b><i class="sw dot c-m"></i>朝8:20　7・8・9・10番</b><small>成行 7・9・10番／逆指値 8番（12:20まで）</small></div>
      <div class="dt c-m"><span class="hold" style="left:0"></span><span class="band" style="left:0;width:16.72%"></span><span class="dot" style="left:0"></span><span class="end"></span></div></div>
    <div class="drow"><div class="dl"><b><i class="sw dot c-n"></i>昼12:30　2・4・5・6・12番</b><small>成行 4番／逆指値 2・5・6・12番（16:30まで）</small></div>
      <div class="dt c-n"><span class="hold" style="left:17.42%"></span><span class="band" style="left:17.42%;width:16.72%"></span><span class="dot" style="left:17.42%"></span><span class="end"></span></div></div>
    <div class="drow"><div class="dl"><b><i class="sw dot c-x"></i>夜22:30　1・3・11番</b><small>成行 1・11番／逆指値 3番（翌1:45まで）</small></div>
      <div class="dt c-x"><span class="hold" style="left:59.23%"></span><span class="band" style="left:59.23%;width:13.59%"></span><span class="dot" style="left:59.23%"></span><span class="end"></span></div></div>
    <div class="dax" aria-hidden="true"><span class="first" style="left:0"><b>8:20</b></span><span style="left:17.42%">12:30</span><span style="left:34.15%">16:30</span><span style="left:59.23%">22:30</span><span style="left:72.82%">1:45</span><span class="last" style="left:100%"><b>翌8:15 決済</b></span></div>
  </div>
  <p class="note">丸＝成行で入る時刻、太い帯＝逆指値を置いておく時間、点線＝約定したあと持つ時間。</p>
  <div class="tbl"><table class="stack">
    <thead><tr><th>日本時間</th><th>すること</th><th class="num">MT5のサーバー時刻<br>冬・夏</th></tr></thead>
    <tbody>
      <tr><td data-label="日本時間"><b>8:15</b></td><td data-label="すること">前の日の建玉を全部決済し、残っている逆指値を取り消す。</td><td data-label="サーバー時刻" class="num">1:15・2:15</td></tr>
      <tr><td data-label="日本時間"><b>8:20</b></td><td data-label="すること">7〜10番。成行は7・9・10番。8番は上下の逆指値を<b>12:20</b>まで。<small>月に8.5日ほど、この時刻の注文がある。</small></td><td data-label="サーバー時刻" class="num">1:20・2:20<small>期限 5:20・6:20</small></td></tr>
      <tr><td data-label="日本時間"><b>12:30</b></td><td data-label="すること">2・4・5・6・12番。成行は4番。2・5・6・12番は逆指値を<b>16:30</b>まで。2・5・6番は同じ値段になることがあり、その時はロットを足して1つにする。<small>月に24日ほど、この時刻の注文がある（2番と12番が多い）。</small></td><td data-label="サーバー時刻" class="num">5:30・6:30<small>期限 9:30・10:30</small></td></tr>
      <tr><td data-label="日本時間"><b>22:30</b></td><td data-label="すること">1・3・11番。成行は1・11番。3番は上下の逆指値を<b>翌1:45</b>まで。<small>月に7.5日ほど、この時刻の注文がある。</small></td><td data-label="サーバー時刻" class="num">15:30・16:30<small>期限 18:45・19:45</small></td></tr>
    </tbody>
  </table></div>
  <p class="note">MT5（Vantage）のサーバー時刻は、冬は日本時間の7時間前、米国の夏時間（3月第2日曜〜11月第1日曜）は6時間前。逆指値の期限は「指定日時」でサーバー時刻を入れる。</p>
</section>

<section id="list">
  <h2><span class="no">2</span>12個の一覧</h2>
  <p>時刻の順に並べた。PFは手数料（往復でETH 0.05%・SOL 0.10%）と買いのスワップを引いたあと、円は0.01ロットでその日のドル円を使った。番号を押すと、下の詳しい説明へ飛ぶ。</p>
  <div class="tbl"><table class="stack">
    <thead><tr><th>番号</th><th>時刻・銘柄</th><th>注文</th><th class="num">損切り・利確<br>（ATR）</th><th class="num">月の注文日・<br>取引</th><th class="num">PF<br>前半→後半</th><th class="num">1年の円</th><th class="num">落ち込み</th></tr></thead>
    <tbody>
{table_rows()}
    </tbody>
  </table></div>
  <p class="note">落ち込みは、それぞれを1つだけ回した時の一番大きい下げ。12個を合わせると、別々の落ち込みの合計（約6,000円）よりずっと小さい{T['dd_trade']:,.0f}円になる。</p>
  <div class="lc">
    <h4>12個を合わせた円の積み上げ（0.01ロットずつ）</h4>
    <p class="sub">決済した日ごとに足した。{yrs_total}</p>
    <svg id="cum" class="lcsvg" tabindex="0" role="img" aria-label="12個を合わせた円の積み上げ。2021年1月から2026年11月まで、{yen(T['series'][-1][1])}まで増えた。一番大きい落ち込みは{T['dd_label']}の{T['dd_trade']:,.0f}円。"></svg>
    <details class="tview"><summary>年ごとの円を表で見る</summary>
      <div class="tbl"><table><thead><tr><th>年</th><th class="num">円（0.01ロットずつ）</th></tr></thead><tbody>{years_tbl}</tbody></table></div>
    </details>
  </div>
</section>

<section id="each">
  <h2><span class="no">3</span>1つずつの中身</h2>
  <p>「条件」は、その日の朝8:15までにわかる値で決まる。値の「1年の順位」は、直前365日の中で下から何割にいるか。下3分の1は0.33未満、上3分の1は0.67以上を指す。「前の日」は前の日の8:20〜その日の8:15。</p>
  <h3><i class="sw dot c-m"></i>朝8:20 <small>7・8・9・10番</small></h3>
  {cards['morning']}
  <h3><i class="sw dot c-n"></i>昼12:30 <small>2・4・5・6・12番</small></h3>
  {cards['noon']}
  <h3><i class="sw dot c-x"></i>夜22:30 <small>1・3・11番</small></h3>
  {cards['night']}
  <p class="note">「最近の例」は、検証の期間（〜2026年11月25日）の中で、その番号が最後に取引した日。値段はBinance、円は0.01ロット。</p>
</section>

<section id="size">
  <h2><span class="no">4</span>量とお金</h2>
  <div class="tiles">
    <div class="tile"><h4>1つの量</h4><p class="big">0.01<small>ロット</small></p><p>ETHは0.01枚、SOLは0.1枚（Vantageの1ロットはETH 1枚・SOL 10枚）。全部の注文で同じ量にする。</p></div>
    <div class="tile"><h4>1R（ATR×1の値動き）</h4><p class="big">{R1['ETH']:,.0f}<small>円 ETH</small> {R1['SOL']:,.0f}<small>円 SOL</small></p><p>{NOW['date']}のATR（ETH {NOW['atr']['ETH']}ドル・SOL {NOW['atr']['SOL']}ドル）と1ドル{NOW['fx']:.0f}円で計算。ATRは毎日変わり、LINEの通知に毎回出る。</p></div>
    <div class="tile"><h4>同時に持つ数</h4><p class="big">5<small>つまで</small></p><p>6年で一番多かった日でも5つ。全部が損切りになっても、合わせて5R（検証の終わりの大きさで約1,540円）。</p></div>
  </div>
  <ul>
    <li><b>同じ注文は足す。</b>2・5・6番はどれもSOLの直前24時間の高値・安値に置くので、同じ値段になる日がある。その時は1つの注文にしてロットを足す（2番と5番と6番が同じ買いなら0.03ロット）。検証もこの足した形で数えている。足さずに1つ（0.01ロット）にするとPFは1.65、1年の円は3,155円に下がる。</li>
    <li><b>上下の逆指値は別々に置く（OCOにしない）。</b>3番と8番は両方とも約定する日がある（6年で3番13日・8番25日）。片方が約定しても、もう片方は期限まで残す。</li>
    <li><b>値段が逆指値をもう越えていたら、成行で入る。</b>損切り・利確の値段は、逆指値の値段から測った値のまま。</li>
    <li><b>証拠金は別に要る。</b>必要な額はVantageの口座の条件（レバレッジ）で確かめる。</li>
  </ul>
</section>

<section id="stop">
  <h2><span class="no">5</span>やめる線</h2>
  <p>始める前に、どうなったらやめるかを決めておく。6年の取引を日ごとのくじ引きで2万回並べ直し、記録の長さごとにPFと落ち込みがどこまでぶれるかを見て決めた。</p>
  <ol class="steps">
    <li><b>3か月では決めない。</b><span>効かない形でも、4〜5回に1回（22.6%）はPF1.3以上に見える。効いていても7.8%はPF1.0未満に見える。</span></li>
    <li><b>半年（約160回）でPF1.0未満ならやめる。</b><span>効いているなら、こうなるのは2.1%。効かない形なら、半分はここでやめられる。</span></li>
    <li><b>半年でPF1.0以上なら、0.01ロットのまま1年まで続ける。</b></li>
    <li><b>1年（約330回）でPF1.3以上なら、量を上げるかを考える。1.3未満ならやめる。</b><span>効かない形が1年でPF1.3以上に見えるのは7.5%。</span></li>
    <li><b>どの時点でも、落ち込みが1,800円を超えたらやめる。</b><span>効いているなら、半年でここを超えるのは約1%（半年の落ち込みの99%点は1,769円）。</span></li>
  </ol>
  <div class="tbl"><table>
    <thead><tr><th>記録の長さ</th><th class="num">回数の目安</th><th class="num">効いている時のPF<br>（9割が入る範囲）</th><th class="num">効いている時に<br>PF1.0未満</th><th class="num">効かない時に<br>PF1.3以上</th><th class="num">効いている時の落ち込み<br>（95%・99%）</th></tr></thead>
    <tbody>
      <tr><td>3か月</td><td class="num">約80回</td><td class="num">0.91〜3.15</td><td class="num">7.8%</td><td class="num">22.6%</td><td class="num">1,062円・1,420円</td></tr>
      <tr><td>半年</td><td class="num">約160回</td><td class="num">1.11〜2.65</td><td class="num">2.1%</td><td class="num">15.1%</td><td class="num">1,337円・1,769円</td></tr>
      <tr><td>1年</td><td class="num">約330回</td><td class="num">1.27〜2.35</td><td class="num">0.2%</td><td class="num">7.5%</td><td class="num">1,580円・2,033円</td></tr>
    </tbody>
  </table></div>
  <p class="note">「効いている時」は過去の成績そのまま、「効かない時」は勝ちの大きさを縮めて全体のPFを1.0にした形。12個は約59万通りから選んだので、過去の成績は甘めに出ている。円は検証の終わりの大きさ（ETH 1R≒205円・SOL≒136円）で数えた。</p>
</section>

<section id="line">
  <h2><span class="no">6</span>LINEの通知</h2>
  <p>毎日3回、その時刻の5分足が閉じて20秒ほどしてから計算して送る。朝の通知には、昼と夜に注文が出そうな番号と、前の日の結果も載る。</p>
  <ul>
    <li><b>朝8:20すぎ</b>：7〜10番の注文、昼・夜の見込み、前の日の結果、ここまでの記録。</li>
    <li><b>昼12:30すぎ</b>：2・4・5・6・12番の注文（同じ値段はロットを足して1行に）。</li>
    <li><b>夜22:30すぎ</b>：1・3・11番の注文と、翌朝8:15の決済の念押し。</li>
  </ul>
  <p>通知が時刻より15分以上遅れた時（作業環境の使用量の上限などで）は、2行目に遅れた分数が出る。成行と、通知までに値段が抜けた逆指値・期限の過ぎた逆指値は「見送り」として載せ、記録にも見送りと残る。まだ値段が届いていない逆指値は、今から置いても検証と同じなので、ふつうに並ぶ。12月10日の昼が初めての例で、50分遅れた（この回は注文なし）。</p>
  <p>12月10日の朝の分は、作り終えた時に8:20を過ぎていたので送っていない。記録には入れたので、9番（SOLの売り）の結果は翌朝の通知に出る。この朝の文面は次のとおり。</p>
  <div class="msg">{msg}</div>
  <h3>ロング比率は1日遅れの値で判定する</h3>
  <p>全体の口座のロング比率と建玉は、Binanceの先物のAPIから取る決まりだった。ところが、この作業環境からはBinanceが地域の制限で使えない。代わりに、1日分ずつ公開されるファイル（日本時間16時ごろに前の日の分が出る）を使っている。朝と昼は前の日の8:55まで、夜はその日の8:55までの値になる。</p>
  <p>この遅れを入れて6年を計算し直した。1番と7番は弱くなり、4番と8番は強くなった。12個まとめるとPFは{T['pf']:.2f}から{T['stale_pf']:.2f}で、ほとんど変わらない。11番の建玉は、夜の時点でその日の8:15の値がそろうので、検証と同じになる。</p>
  <div class="tbl"><table>
    <thead><tr><th>番号（ロング比率を使うところ）</th><th class="num">検証<br>（その時の値）</th><th class="num">通知<br>（1日遅れ）</th></tr></thead>
    <tbody>{stale_rows}
      <tr class="sum"><td>12個</td><td class="num">{T['pf']:.2f}<small>{T['n']:,}回</small></td><td class="num"><b>{T['stale_pf']:.2f}</b><small>{T['stale_n']:,}回</small></td></tr>
    </tbody>
  </table></div>
  <p class="note">通知に出る値段はBinanceのもので、Vantageの画面とは少しずれる。逆指値の値段は、ずれの分だけ置き直してもよい。通知した注文は <code>project/research/forward/pf12_orders.csv</code> に1行ずつ残り、翌日以降の値動きで結果を書き足す。上の「やめる線」は、この記録で見る。</p>
</section>

<section id="data">
  <h2><span class="no">7</span>データと注意</h2>
  <div class="tbl"><table>
    <thead><tr><th>データ</th><th>どこから</th><th>使う番号</th></tr></thead>
    <tbody>
      <tr><td>5分足の値段・出来高</td><td>Binanceの現物（ETHUSDT・SOLUSDT・BTCUSDT）</td><td>全部</td></tr>
      <tr><td>DVOL（BTCの予想変動率）</td><td>Deribit、1時間ごと。朝8時に確定した値を使う</td><td>1・4・7・8・9番</td></tr>
      <tr><td>全体の口座のロング比率</td><td>Binance先物の公開データ（5分ごと、1日遅れで出る）</td><td>1・4・7・8番</td></tr>
      <tr><td>建玉</td><td>同じ（8:15の値と、前の日の8:15の値を比べる）</td><td>11番</td></tr>
    </tbody>
  </table></div>
  <ul>
    <li><b>ATR</b>：損切り・利確の幅に使うATRは、UTCの日足（日本時間9時区切り）の14日平均で、その時刻までに終わった日まで。条件に使う「ATRの1年の順位」だけは、8:20区切りの日足で数える。</li>
    <li><b>手数料</b>：往復でETH 0.05%・SOL 0.10%を引いた。注文と決済の時刻（8:15・8:20・12:30・22:30）は、スプレッドが広がりやすい日付の変わり目（日本時間7時前後）から外れている。Vantageでの実際のスプレッドはまだ確かめていない。</li>
    <li><b>スワップ</b>：買いだけ。スワップの時刻（日本時間7時、米国の夏時間は6時）をまたいだら、ETHは年35%・SOLは年11.67%の日割りを引いた。週末の分は、土曜の朝7時をまたいだ時に3日分まとめて引く。</li>
    <li><b>R</b>：1Rはその注文のATR×1の値動き。8番の表の値は、検証の表に合わせて約定した日のATRで割っている（通知の記録は注文の時のATRで割るので、8番だけPFが0.01ほど違う。値段と円は同じ）。</li>
    <li><b>確かめ</b>：通知の計算を過去のデータで流すと、検証の1,936回と、入った時刻・向き・決済の時刻がすべて一致した。</li>
  </ul>
</section>

<footer><div class="wrap">
  <p>ファイル：<code>project/research/pf12_run.md</code>（運用の手順書）・<code>pf12_run_trades.csv</code>（6年の1,936回）・<code>project/tools/pf12_notify.py</code>（LINEの通知）・<code>project/research/forward/pf12_orders.csv</code>（通知した注文の記録）。2026年12月10日に作成。</p>
</div></footer>
</div></main>
<div class="tip" id="tip" role="status"></div>
<script>{JS.replace('__DATA__', data_js)}</script>
"""
import re


def _wrap_stack(m):
    return re.sub(r'(<td data-label="[^"]*"(?: class="num")?>)(.*?)(</td>)', lambda x: x[1] + "<div>" + x[2] + "</div>" + x[3], m[0], flags=re.S)


PAGE = re.sub(r'<table class="stack">.*?</table>', _wrap_stack, PAGE, flags=re.S)
open(OUT, "w", encoding="utf-8").write(PAGE)
print("書いた:", OUT, len(PAGE.encode("utf-8")), "バイト")
