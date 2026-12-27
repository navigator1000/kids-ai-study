#!/usr/bin/env python3
"""月末の判定（第273部）：口座の合計を入れると、その月のもうけ、やめる線までの距離、次にすることを出す。決まりは research/start_plan.md と research/after_line.md

  python3 -I -W ignore project/tools/month_end.py <月末の csv> <N5・N・N30・D・V6> [週末版]

csv の見出し：月,量,証券,国内FX,入金,診断（形 V6 は、うしろに Vantage,V入金 も）
  月       2027-01 のように書く
  量       その月に回していた大きさ。1株・4分の1・全量
  証券     月末の証券口座の資産の合計（円）
  国内FX   月末の有効証拠金（円）。形 D の暗号資産は、ここに足す
  入金     その月に入れた額から、出した額を引いた数（円）。始めた月は、はじめに入れた額
  診断     健康診断の答え（○・△・×）。空なら○とみなす
  Vantage  形 V6 だけ。月末の口座の額を円に直した数。V入金は、その月に Vantage へ入れた額から出した額を引いた数

口座の数字は、リポジトリに置かない。csv は作業用の場所に作り、終わったら残さない。"""
import csv
import sys

FULL = {"N5": (9.0, 11.25), "N": (8.25, 12.0), "N30": (9.75, None), "D": (9.0, 7.0), "V6": (10.5, 12.0)}      # 全量のやめる線（万円）。夕方版、週末版（第253部）
QUARTER = {"N5": (1.5, 1.875), "N": (1.375, 2.0), "N30": (1.625, None), "D": (1.5, 1.75), "V6": (1.5, 1.875)}      # 4分の1の間のやめる線（万円）。形 V6 は Vantage を入れない


def judge(rows, form, week=False):
    """月の行の列から、月ごとの（もうけ、同じ量になってからの合計、いちばん良かった所からの下がり、することの番号、ことば）を返す
    番号：0 続ける、1 来月から4分の1、2 来月から全量、3 4分の1のまま、もう3か月、9 全部やめる"""
    full, quarter = FULL[form][week] * 1e4, QUARTER[form][week] * 1e4
    last, last_v, size, out = 0., 0., None, []
    for r in rows:
        home, v = float(r["証券"] or 0) + float(r["国内FX"] or 0), float(r.get("Vantage") or 0)
        gain, gain_v = home - last - float(r["入金"] or 0), v - last_v - float(r.get("V入金") or 0)
        last, last_v = home, v
        if r["量"] != size:                                              # 量が変わった月から、数え直す
            size, book = r["量"], []
        book.append(gain if size == "4分の1" else gain + gain_v)
        total, top, s = 0., 0., 0.
        for x in book:
            total += x
            top = max(top, total)
        fall, n = top - total, len(book)
        if (r.get("診断") or "") == "×":
            do = 9, "健康診断が×。全部やめる"
        elif size == "1株":
            do = 1, "約定した値段が合格の線の中なら、来月から4分の1にする。だめなら1株のまま（start_plan.md の表）"
        elif size == "4分の1":
            s = sum(book[-3:])
            if fall >= quarter:
                do = 9, f"4分の1の間のやめる線（{quarter / 1e4:g}万円）に当たった。全部やめる"
            elif n % 3:
                do = 0, f"4分の1のまま続ける。次に決めるのは{3 - n % 3}か月後の月末。やめる線まであと{(quarter - fall) / 1e4:.2f}万円"
            elif n >= 6 and sum(book[-6:]) < 0:
                do = 9, "6か月の合計がマイナス。全部やめる"
            elif s > 0:
                do = 2, "3か月の合計がプラス。来月から全量にする（2027年3月1日より前には上げない）"
            else:
                do = 3, "3か月の合計がプラスにならなかった。4分の1のまま、もう3か月"
        elif size == "全量":
            if fall >= full:
                do = 9, f"やめる線（{full / 1e4:g}万円）に当たった。全部やめて、始め直さない"
            else:
                do = 0, f"続ける。やめる線まであと{(full - fall) / 1e4:.2f}万円"
        else:
            raise SystemExit(f"×× 量は「1株」「4分の1」「全量」のどれか：{r['量']}")
        out.append((gain + gain_v, total, fall, *do))
    return out


if __name__ == "__main__":
    R = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig")))
    week = len(sys.argv) > 3 and "週末" in sys.argv[3]
    A = judge(R, sys.argv[2], week)
    print("| 月 | 量 | その月のもうけ | この量にしてからの合計 | いちばん良かった月末からの下がり |\n|---|---|---|---|---|")
    for r, a in zip(R, A):
        print(f"| {r['月']} | {r['量']} | {a[0]:+,.0f}円 | {a[1]:+,.0f}円 | {a[2]:,.0f}円 |")
    print(f"\n**{R[-1]['月']}の月末：{A[-1][4]}**")
