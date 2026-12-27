# 注文表の出し方（新しいチャットで頼む時のための手順書、2026-12-26）

このチャットが使えなくなっても、リポジトリだけで注文表を出せる。2026-12-26に、まっさらな複製と部品3つだけの環境で試し、同じ紙が出ることを確かめた（株の値段を取り直して55秒、紙は4秒）。

## 頼む言葉（そのまま貼る）

> kids-ai-study の枝 `claude/bitcoin-gold-technical-analysis-k0eyta` にある `project/research/how_to_sheet.md` を読んで、あすの注文表（形 N5、元手97.5万円の4分の1）を出してください。

- 昼休みと夕方にしか画面を開けないなら「1日2回版で」と足す。
- 週に1回だけの形なら「今週の注文表（形 N5 週末版）」、Vantage を続ける形なら「形 V6」と書き換える。
- 月に1回は「健康診断もしてください」と足す。
- 頼む時間は、引けの後（15時50分ごろ）から翌朝7時まで。週末版は、週の最後の営業日の引けの後から月曜の朝7時まで。

## 手順（作業する人へ。リポジトリのいちばん上のフォルダで動かす）

```
git fetch origin claude/bitcoin-gold-technical-analysis-k0eyta && git checkout claude/bitcoin-gold-technical-analysis-k0eyta
pip install numpy pandas holidays
mkdir -p /tmp/px
python3 -I -W ignore project/tools/form_d_list.py get /tmp/px
python3 -I -W ignore project/tools/form_sheet.py coin /tmp/coin.npz
python3 -I -W ignore project/tools/form_sheet.py day /tmp/px project/research/form_d_start/model_2026.npz project/research/form_j_start/model_day_2026.npz /tmp/coin.npz <次の営業日 2026-12-29> <N5・N・N30・D・V6> /tmp/sheet.md <大きさ。4分の1なら 0.25、全量なら 1>
```

- **1日2回版**（昼の株を朝の寄りで買い、注文を夕方と昼休みにまとめる、第266部）は、形の名前に `-2` を付ける（`N5-2`・`N-2`・`V6-2`。`week` でも同じ）。銘柄と株数は、いつもの形と同じものが出る。
- **国内FX 25万円の割り方**（全量にしてから、第274部、[fx_cash.md](fx_cash.md)）を頼まれたら、大きさの `1` のうしろに `25` を付ける。
- 週末版は、最後の行の `day` を `week` に替える。日付は次の週の最初の営業日。
- 健康診断は `python3 -I -W ignore project/tools/form_check.py /tmp/px project/research/form_d_start/model_2026.npz project/research/form_j_start/model_day_2026.npz`。最後に出る8行の○△×をそのまま伝える。`project/research/shelf_life/daily.csv` に新しい日が足されるので、保存する。
- 月末の判定を頼まれたら、送られた数字を作業用の場所の csv に写し、`python3 -I -W ignore project/tools/month_end.py <csv> <N5・N・N30・D・V6> [週末版]` を動かして、最後の1行をそのまま伝える（列の書き方は道具の先頭にある。第273部、[first_year.md](first_year.md)）。口座の数字はリポジトリに置かず、答えたら csv を残さない。
- 約定の答え合わせを頼まれたら、画面の数字を csv に写して `project/tools/fill_check.py` の `get` と `run` を順に回す（書き方は [fill_check.md](fill_check.md)）。
- つなぐ先は `query1.finance.yahoo.com`（株の値段とドル円、日本語の会社名）と `data-api.binance.vision`（BTC と ETH）の2つだけ。
- 「×× 値段がそろっていないので止めた」と出たら、少し待ってから1行目の `get` をやり直す。引けの直後は、その日の終値がまだ届いていないことがある。
- 夜になっても止まる時は、いちばん新しい注文表をそのまま使う（1週間まで）。3営業日つづいたら [price_backup.md](price_backup.md)（第269部）のとおりに、公式の値段へ切りかえる用意を始める。
- 会社名が英語で出ることがある。名前だけ取れなかった時で、番号・株数・値段は正しい。
- できた紙は、中身を変えずにそのまま渡す。
- **2027年3月1日に東証の株価の刻みが変わっても、道具の中の刻みの表（3,000円まで1円、5,000円まで5円）は直さない。** 銘柄を選ぶ式は古い刻みで学んでいて、この表は「どの値段の帯を見るか」を決めるだけに使っている。新しい刻みに書き換えると、選べる銘柄がほとんど無くなる（第259部、[tick_2027.md](tick_2027.md)）。

## 出てきた紙で確かめる3つ

1. 題名の日付が、次の営業日になっているか。
2. 「株の値段は◯◯の終値まで」が、いちばん新しい営業日になっているか。
3. 夜の株が5銘柄（形 N・N30・D は10銘柄）、昼の株が5銘柄（形 N は10銘柄、形 D はなし）あるか。

注文を出す時刻（SBI 証券の S株）：引けの注文は13時〜14時、昼の株の買いは7時〜10時30分、夜の株の売りは引けの後〜翌朝7時（[s_kabu_rules.md](s_kabu_rules.md)）。1日2回版は、昼の株の買いも引けの後〜翌朝7時、引けの注文は10時30分〜14時（12時〜13時の昼休みでよい）。

## 選ぶ紙・やめる線

形の選び方は [which_form.md](which_form.md)、はじめの4か月の進め方は [start_plan.md](start_plan.md)、やめる線は [after_line.md](after_line.md) にある。
