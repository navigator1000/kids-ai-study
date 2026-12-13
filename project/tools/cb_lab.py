#!/usr/bin/env python3
"""値幅ブレイクの★を、Binance ではなくコインベースの値段で流し直して確かめる（2026-12-14）。

ねらい：今の★は、どれも Binance の値段（ETH/USDT・BTC/USDT）で見つけて確かめた。Vantage の値段は Binance と同じではない。
別の取引所（コインベース、ETH/USD・BTC/USD）の値段でも、同じ手順で★が残るかを確かめる。残れば、Binance の値段の細かいくせに
合わせた結果ではないと言える理由が1つ増える。

決まり（流す前に決めたもの）
  データ：コインベースの6時間足（api.exchange.coinbase.com）から、日本時間9時と21時に始まる日足を作る。期間は Binance と同じ
    （2017年8月17日〜2026年11月16日）。コストは Vantage の見た値と想定のまま（値段に対する%）。
  形：two_lab.py と同じ。値幅ブレイク288通り（RB）と S1の工夫（S1W）、ETH だけ・BTC と ETH、9時の回だけ（1回）と1日2回、
    上位1・3・5・10個を毎年1月に選び直す。ニセ200回・コスト2倍・★の決まりもランキングと同じ。ニセの種は3つの組で同じ。
  組：A＝Binance で選んで Binance で取引（今まで）、B＝コインベースで選んでコインベースで取引、
      C＝Binance で選んでコインベースで取引（Binance の値段で設定を選び、違う値段の口座で取引する時に近い）。
  ほかに、値幅ブレイク288通りそれぞれの安定度を、2つの値段で比べる（後から見た比べ）。

使い方：python3 -I -W ignore project/tools/cb_lab.py <キャッシュ> fetch <保存先> | build <保存先> | check | run | detail | mix | why
  fetch はコインベースの6時間足を <保存先>（新しいフォルダ）に取る。build は「<キャッシュ>_cb」にコインベースの日足と6時間足を作る。
  detail は年ごとに選んだ設定、mix は月ごとに学ぶ値段をでたらめに入れ替えて200回選び直した広がり、why はその原因の年とコストの段階。
  fetch1h <保存先> はコインベースの1時間足を取る（build1h で「<キャッシュ>_cb」に入れる）。rankmix はランキングの値幅ブレイクに添える
  「入れ替え200回で★の条件を満たした割合」を research/rank/robust.csv に書く。
"""
import json
import os
import sys
import time
import urllib.request
import zlib

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vb_lab as VB  # noqa: E402
import wf_lab as WL  # noqa: E402
import rank_lab as RK  # noqa: E402
import s1_lab as L  # noqa: E402
import prep_lab as P  # noqa: E402
import two_lab as TL  # noqa: E402  （読み込むと L.base を P._base にする）

OUT = os.path.join(HERE, "..", "research", "coinbase_check")
UA = {"User-Agent": "Mozilla/5.0 (research script)"}
T0, T1 = pd.Timestamp("2017-08-01"), pd.Timestamp("2026-11-30")
D0, D1 = pd.Timestamp("2017-08-17"), pd.Timestamp("2026-11-16")   # Binance の日足と同じ期間
FORMS = {"1回": (0,), "2回": (0, 12)}
GROUPS = {"A：Binance": ("Binance", "Binance"), "B：コインベース": ("コインベース", "コインベース"),
          "C：Binanceで選びコインベースで取引": ("Binance", "コインベース")}
_bars = TL.bars


def _json(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read())
            if not isinstance(d, list):
                raise RuntimeError(str(d)[:200])
            return d
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def fetch(cache, dest, hours=6):
    """コインベースの hours 時間足（6 か 1）を、dest（新しいフォルダ）に {銘柄}_{hours}h.csv で保存する。"""
    os.makedirs(dest, exist_ok=True)
    for coin in ("BTC", "ETH"):
        rows, t = [], T0
        while t < T1:
            t2 = min(t + pd.Timedelta(hours=hours * 300), T1)
            rows += _json(f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity={3600 * hours}"
                          f"&start={t:%Y-%m-%dT%H:%M:%SZ}&end={t2:%Y-%m-%dT%H:%M:%SZ}")
            t = t2
            time.sleep(0.25)
        df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"], unit="s")
        df = df.drop_duplicates("t").sort_values("t")
        df[["t", "open", "high", "low", "close", "volume"]].to_csv(os.path.join(dest, f"{coin}_{hours}h.csv"), index=False)
        print(coin, len(df), df.t.iloc[0], df.t.iloc[-1], flush=True)


def build(cache, src):
    out = cache.rstrip("/") + "_cb"
    os.makedirs(out, exist_ok=True)
    for coin in ("BTC", "ETH"):
        d = pd.read_csv(os.path.join(src, f"{coin}_6h.csv"), index_col=0, parse_dates=True)
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        d = d[(d.index >= D0) & (d.index < D1 + pd.Timedelta(hours=36))]   # 21時の回の最後の日（11月16日21時〜17日21時）まで
        d.to_csv(os.path.join(out, f"{coin}_6h.csv"))
        g = d.resample("1D")
        day = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last(),
                                n=g["close"].count())).dropna()
        day = day[(day.index >= D0) & (day.index <= D1)]
        day[["open", "high", "low", "close"]].to_csv(os.path.join(out, f"{coin}.csv"), index_label="t")
        print(coin, "日足", len(day), "6時間足が4本そろわない日", int((day.n < 4).sum()), flush=True)


def build1h(cache, src):
    """コインベースの1時間足を「<キャッシュ>_cb」に入れる（9時の回の日足と同じ期間）。注文の有効期限の約定の時刻に使う。"""
    out = cache.rstrip("/") + "_cb"
    for coin in ("BTC", "ETH"):
        d = pd.read_csv(os.path.join(src, f"{coin}_1h.csv"), index_col=0, parse_dates=True)
        d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]
        d = d[(d.index >= D0) & (d.index < D1 + pd.Timedelta(days=1))]
        d.to_csv(os.path.join(out, f"{coin}_1h.csv"))
        n = d.groupby(d.index.floor("D")).size().reindex(pd.date_range(D0, D1, freq="D"), fill_value=0)
        print(coin, "1時間足", len(d), "日数", len(n), "24本そろわない日", int((n < 24).sum()), "23本未満の日", int((n < 23).sum()), flush=True)


def bars_cb(cache, a, h, last):
    """コインベースのキャッシュ（名前が _cb で終わる）なら6時間足から、そうでなければ今までどおり15分足から日足を作る。"""
    if not cache.rstrip("/").endswith("_cb"):
        return _bars(cache, a, h, last)
    d = pd.read_csv(os.path.join(cache, f"{a}_6h.csv"), index_col=0, parse_dates=True)
    d = d[~d.index.duplicated()].sort_index()
    d.index = d.index - pd.Timedelta(hours=h)
    g = d.resample("1D")
    df = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last())).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    return df[(df.index >= "2017-01-01") & (df.index <= last)]


TL.bars = bars_cb


def apply(pk, Rev):
    """選んだ設定（年ごと）を、別の月の損益の並びに当てはめる（WL.walk と同じ足し方）。"""
    x = np.zeros(WL.M1 - 24)
    for b, top in pk.items():
        e = min(b + 12, WL.M1)
        x[b - 24:e - 24] = Rev[top, b:e].mean(axis=0) if len(top) else 0.0
    return x


def check(cache):
    """2つの値段の違い（日足の終値の差・値動きの相関・線に届いたかの違い）と、選び方の計算の確かめ。"""
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    rows = []
    for h in (0, 12):
        FB, FC = TL.load(cache, ("BTC", "ETH"), h), TL.load(cb, ("BTC", "ETH"), h)
        for a in ("BTC", "ETH"):
            b, c = FB[a], FC[a]
            j = pd.Index(b["idx"]).intersection(pd.Index(c["idx"]))
            ib, ic = pd.Index(b["idx"]).get_indexer(j), pd.Index(c["idx"]).get_indexer(j)
            dc = c["c"][ic] / b["c"][ib] - 1
            rb, rc = np.diff(np.log(b["c"][ib])), np.diff(np.log(c["c"][ic]))
            row = dict(回=TL.JST[h], 銘柄=a, Binanceの日=len(b["idx"]), コインベースの日=len(c["idx"]), 両方ある日=len(j),
                       日付が全部同じ=bool(pd.Index(b["idx"]).equals(pd.Index(c["idx"]))),   # 同じならニセのずらしも同じ日数になる
                       終値の差_中央値=100 * float(np.median(np.abs(dc))), 終値の差_99点=100 * float(np.quantile(np.abs(dc), 0.99)),
                       終値の差_最大=100 * float(np.max(np.abs(dc))), 終値の差が1パーセント超の日=int((np.abs(dc) > 0.01).sum()),
                       日々の動きの相関=float(np.corrcoef(rb, rc)[0, 1]))
            for k in (0.5, 1.0):
                for s in (1, -1):
                    with np.errstate(invalid="ignore"):
                        hb = (b["h"][ib] >= b["o"][ib] + k * b["rng"][ib]) if s > 0 else (b["l"][ib] <= b["o"][ib] - k * b["rng"][ib])
                        hc = (c["h"][ic] >= c["o"][ic] + k * c["rng"][ic]) if s > 0 else (c["l"][ic] <= c["o"][ic] - k * c["rng"][ic])
                    ok = np.isfinite(b["rng"][ib]) & np.isfinite(c["rng"][ic])
                    row[f"k{k}{'買い' if s > 0 else '売り'}_届いた日_B"] = int((hb & ok).sum())
                    row[f"k{k}{'買い' if s > 0 else '売り'}_違う日"] = int(((hb != hc) & ok).sum())
            rows.append(row)
            big = np.argsort(-np.abs(dc))[:3]
            print(f"回{TL.JST[h]} {a}：終値の差が大きい日 " + "・".join(f"{j[i].date()} {100 * dc[i]:+.2f}%" for i in big), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "check.csv"), index=False)
    pd.set_option("display.width", 320)
    print(D.round(3).to_string(index=False))
    ST = P.family("RB", 1)
    S = TL.Session(cache, ("ETH",), 0, ST, TL.COSTS["見た値"])
    for K in (1, 3):
        x, pk = WL.walk(S.R, K)
        assert np.allclose(apply(pk, S.R), x), "選び方の当てはめが WL.walk と違う"
    print("選び方の当てはめは WL.walk と一致", flush=True)


def run(cache):
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    rows, ref, months = [], [], {}
    for cn, cost in TL.COSTS.items():
        for fam in ("RB", "S1W"):
            for sn, coins in TL.SETS.items():
                t0 = time.time()
                ST = P.family(fam, len(coins))
                n = len(ST)
                S = {src: {h: TL.Session(c_, coins, h, ST, cost, null=True) for h in (0, 12)}
                     for src, c_ in (("Binance", cache), ("コインベース", cb))}
                yen = {a: RK.yen_r(pd.Series(S["Binance"][0].F[a]["atr"]).dropna().iloc[-1], a) for a in coins}
                if fam == "RB" and sn == "ETHだけ":
                    for h in (0, 12):
                        for i, st in enumerate(ST):
                            ref.append(dict(コスト=cn, 回=TL.JST[h], k=st[0], 平均=st[1], 向き="買い" if st[2] > 0 else "売り", 荒さ=st[3],
                                            **{f"{src}_{nm}": WL._st(S[src][h].R[i][a_:b_]) for src in S
                                               for nm, a_, b_ in (("2019年から", 24, WL.M1), ("2021-2023", 48, 84), ("2024-2026", 84, WL.M1))}))
                for form, hs in FORMS.items():
                    for K in TL.KS4:
                        # ニセ：同じ乱数で4本のずらしから1本ずつ選び、Binance とコインベースでそれぞれ選んで、3つの組に当てはめる
                        rng = np.random.default_rng(zlib.crc32(f"cb{form}{cn}{fam}{sn}{K}".encode()))
                        NL = {g: [] for g in GROUPS}
                        for _ in range(L.NNULL):
                            xs = {g: 0.0 for g in GROUPS}
                            for h in hs:
                                zc = rng.integers(0, 4, n)
                                Z = {src: S[src][h].NZ[zc, np.arange(n)] for src in S}
                                zp = {src: WL.walk(Z[src], K)[1] for src in S}
                                for g, (ssel, sev) in GROUPS.items():
                                    xs[g] = xs[g] + apply(zp[ssel], Z[sev])
                            for g in GROUPS:
                                NL[g].append(WL._st(xs[g] / len(hs)))
                        pks = {}
                        for g, (ssel, sev) in GROUPS.items():
                            pk = {h: WL.walk(S[ssel][h].R, K)[1] for h in hs}
                            pks[g] = pk
                            x = sum(apply(pk[h], S[sev][h].R) for h in hs) / len(hs)
                            x2 = sum(apply(pk[h], S[sev][h].R2) for h in hs) / len(hs)
                            nl = np.array(NL[g])
                            r = WL._row(x)
                            row = dict(コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K, 組=g, **r, 安定度_2023年6月から=VB.stab(x[VB.W0 - 24:]),
                                       コスト2倍=WL._st(x2), ニセの平均=float(nl.mean()), ニセの95点=float(np.quantile(nl, 0.95)),
                                       ニセが本物以上=int((nl >= r["安定度"]).sum()),
                                       **{f"{2019 + i}年": float(x[12 * i:12 * i + 12].sum()) for i in range(8)},
                                       始める資金=len(hs) * max(yen[a] for a in coins) * K / RK.RISK)
                            row["判定"] = "★" if (r["安定度"] >= 1.0 and r["安定度"] > row["ニセの95点"] and r["2021-2023"] >= 0.5
                                                 and r["2024-2026"] >= 0.5 and row["コスト2倍"] >= 0.5) else "×"
                            if g != "A：Binance":
                                xa = months[(cn, fam, sn, form, K, "A：Binance")]
                                row["Aとの月の相関"] = float(np.corrcoef(xa, x)[0, 1])
                                pa = pks["A：Binance"]
                                row["Aと同じ設定を選んだ割合"] = 100 * float(np.mean([len(set(pa[h][b]) & set(pk[h][b])) / max(len(pa[h][b]), 1)
                                                                              for h in hs for b in pa[h]]))
                            rows.append(row)
                            months[(cn, fam, sn, form, K, g)] = x
                print(cn, fam, sn, "おわり", f"{time.time() - t0:.0f}秒", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(ref).to_csv(os.path.join(OUT, "ref.csv"), index=False)
    pd.DataFrame({"|".join(map(str, k)): v for k, v in months.items()},
                 index=pd.period_range("2019-01", periods=WL.M1 - 24, freq="M")).to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 400)
    idx = ["コスト", "家族", "銘柄", "形", "選ぶ数"]
    P2 = D.pivot_table(index=idx, columns="組", values="安定度", sort=False)[list(GROUPS)]
    P3 = D.pivot_table(index=idx, columns="組", values="安定度_2023年6月から", sort=False)[list(GROUPS)]
    J = D.pivot_table(index=idx, columns="組", values="判定", aggfunc="first", sort=False)[list(GROUPS)]
    print(P2.round(2).join(P3.round(2), rsuffix="（2023年6月から）").join(J, rsuffix="（判定）").to_string())
    print(D.groupby(["コスト", "組"]).判定.apply(lambda v: int((v == "★").sum())).to_string())


def pick_now(B, K):
    """今のデータ（2018年1月〜2026年11月）で選んだら、どの設定になるか（WL.walk の選び方と同じ）。"""
    tr = B[:, WL.M0:WL.M1]
    act = (tr != 0).mean(axis=1)
    sc = WL.stab_rows(tr)
    sc[(act < 0.6) | (tr.mean(axis=1) <= 0)] = -np.inf
    top = np.argsort(-sc)[:K]
    return top[np.isfinite(sc[top])]


def detail(cache):
    """値幅ブレイク・ETH だけ・上位1個（見た値）で、年ごとに選んだ設定を A と B で並べる。次の年（今のデータで選ぶ）も。"""
    cb = cache.rstrip("/") + "_cb"
    ST = P.family("RB", 1)
    rows = []
    for h in (0, 12):
        S = {src: TL.Session(c_, ("ETH",), h, ST, TL.COSTS["見た値"]) for src, c_ in (("Binance", cache), ("コインベース", cb))}
        pk = {src: WL.walk(S[src].R, 1)[1] for src in S}
        for b in sorted(pk["Binance"]):
            e = min(b + 12, WL.M1)
            r = dict(回=TL.JST[h], 年=2017 + b // 12)
            for src in S:
                t = pk[src][b]
                r[f"{src}で選んだ設定"] = L.key(ST[t[0]]) if len(t) else "なし"
                r[f"{src}の設定の成績%"] = float(S["Binance"].R[t[0], b:e].sum()) if len(t) else 0.0   # 成績は Binance の値段で
            rows.append(r)
        r = dict(回=TL.JST[h], 年=2027)
        for src in S:
            t = pick_now(S[src].R, 1)
            r[f"{src}で選んだ設定"] = L.key(ST[t[0]]) if len(t) else "なし"
        rows.append(r)
        for K in (3, 5, 10):
            a_, b_ = (set(pick_now(S[src].R, K)) for src in S)
            print(TL.JST[h], f"今のデータで選ぶ上位{K}個のうち、2つの値段で同じもの", len(a_ & b_), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "picks_rb_eth1.csv"), index=False)
    pd.set_option("display.width", 320)
    print(D.round(2).to_string(index=False))


def mix(cache):
    """月ごとに、どちらの取引所の値段を学びに使うかをでたらめに決めて（半々）選び直し、Binance の値段で成績を出す（200回）。
    2つの値段はどちらも本物なので、この広がりは「選び方が、値段の小さな違いでどれだけ変わるか」を表す。"""
    os.makedirs(OUT, exist_ok=True)
    cb = cache.rstrip("/") + "_cb"
    rows = []
    for cn, cost in TL.COSTS.items():
        for fam in ("RB", "S1W"):
            for sn, coins in TL.SETS.items():
                ST = P.family(fam, len(coins))
                S = {src: {h: TL.Session(c_, coins, h, ST, cost) for h in (0, 12)} for src, c_ in (("Binance", cache), ("コインベース", cb))}
                for form, hs in FORMS.items():
                    for K in TL.KS4:
                        rng = np.random.default_rng(zlib.crc32(f"cbmix{form}{cn}{fam}{sn}{K}".encode()))
                        res = []
                        for d in range(L.NNULL):
                            u = rng.random(S["Binance"][0].R.shape[1]) < 0.5   # True の月はコインベースの値段で学ぶ
                            pk = {h: WL.walk(np.where(u[None, :], S["コインベース"][h].R, S["Binance"][h].R), K)[1] for h in hs}
                            x = sum(apply(pk[h], S["Binance"][h].R) for h in hs) / len(hs)
                            x2 = sum(apply(pk[h], S["Binance"][h].R2) for h in hs) / len(hs)
                            r = WL._row(x)
                            res.append(dict(安定度=r["安定度"], 前=r["2021-2023"], 後=r["2024-2026"], 倍=WL._st(x2), 後半=VB.stab(x[VB.W0 - 24:])))
                        R_ = pd.DataFrame(res)
                        star = (R_.安定度 >= 1.0) & (R_.前 >= 0.5) & (R_.後 >= 0.5) & (R_.倍 >= 0.5)
                        rows.append(dict(コスト=cn, 家族=fam, 銘柄=sn, 形=form, 選ぶ数=K,
                                         安定度_10点=float(R_.安定度.quantile(0.1)), 安定度_中央値=float(R_.安定度.median()),
                                         安定度_90点=float(R_.安定度.quantile(0.9)), 安定度が1以上の割合=100 * float((R_.安定度 >= 1.0).mean()),
                                         星の条件を満たす割合=100 * float(star.mean()),
                                         安定度_2023年6月から_中央値=float(R_.後半.median()), コスト2倍_中央値=float(R_.倍.median())))
                print(cn, fam, sn, "おわり", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "mix.csv"), index=False)
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(D.round(2).to_string(index=False))


def _mixrun(S, hs, K, seed, months=None):
    """S：取引所→回→Session。months（月の番号の集まり）だけを入れ替える。成績は Binance の値段で。"""
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    nm = S["Binance"][hs[0]].R.shape[1]
    ok = np.zeros(nm, bool)
    ok[list(range(nm)) if months is None else list(months)] = True
    res = []
    for _ in range(L.NNULL):
        u = (rng.random(nm) < 0.5) & ok
        pk = {h: WL.walk(np.where(u[None, :], S["コインベース"][h].R, S["Binance"][h].R), K)[1] for h in hs}
        x = sum(apply(pk[h], S["Binance"][h].R) for h in hs) / len(hs)
        x2 = sum(apply(pk[h], S["Binance"][h].R2) for h in hs) / len(hs)
        r = WL._row(x)
        res.append(dict(安定度=r["安定度"], 前=r["2021-2023"], 後=r["2024-2026"], 倍=WL._st(x2)))
    R_ = pd.DataFrame(res)
    star = (R_.安定度 >= 1.0) & (R_.前 >= 0.5) & (R_.後 >= 0.5) & (R_.倍 >= 0.5)
    return dict(安定度_10点=float(R_.安定度.quantile(0.1)), 安定度_中央値=float(R_.安定度.median()),
                安定度_90点=float(R_.安定度.quantile(0.9)), 星の条件を満たす割合=100 * float(star.mean()))


def why(cache):
    """(1) どの年の値段の違いが選び方を変えるか（入れ替える月を分ける）。(2) ETH のコストを6段階に変えた時の入れ替えの広がり。値幅ブレイク・ETH だけ。"""
    OBS = RK.COST["見た値"]["ETH"]   # ec_lab.py と同じ6段階（ec_lab は読み込むと別の差し替えをするので写す）
    EC = type("EC", (), dict(LEVELS=(0.0005, 0.00075, 0.0010, 0.00125, 0.0015, OBS),
                             LABELS=("0.05%", "0.075%", "0.10%", "0.125%", "0.15%", f"{100 * OBS:.3f}%（見た値）"),
                             costd=staticmethod(lambda c: dict(RK.COST["見た値"], ETH=c))))
    cb = cache.rstrip("/") + "_cb"
    ST = P.family("RB", 1)
    rows = []
    for ci, c in enumerate(EC.LEVELS):
        cost = EC.costd(c)
        S = {src: {h: TL.Session(c_, ("ETH",), h, ST, cost) for h in (0, 12)} for src, c_ in (("Binance", cache), ("コインベース", cb))}
        parts = {"全部の月": None}
        if ci == len(EC.LEVELS) - 1:   # 見た値の時だけ、入れ替える月を分ける
            parts.update({"2018年の月だけ": range(12, 24), "2019年の月だけ": range(24, 36), "2020年からの月だけ": range(36, WL.M1)})
        for form, hs in FORMS.items():
            for K in (1, 3):
                base = WL._row(sum(apply(WL.walk(S["Binance"][h].R, K)[1], S["Binance"][h].R) for h in hs) / len(hs))["安定度"]
                for pn, ms in parts.items():
                    rows.append(dict(ETHのコスト=EC.LABELS[ci], 形=form, 選ぶ数=K, 入れ替える月=pn, Binanceだけ=base,
                                     **_mixrun(S, hs, K, f"cbwhy{ci}{form}{K}{pn}", ms)))
        print(EC.LABELS[ci], "おわり", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "why.csv"), index=False)
    pd.set_option("display.width", 320)
    print(D.round(2).to_string(index=False))


def _mix(RB, RC, RB2, K, seed):
    """RB・RC・RB2：回ごとの（設定×月）の並び（Binance・コインベース・Binance のコスト2倍）。学ぶ月の値段を半々のでたらめで
    入れ替えて200回選び直し、Binance の値段で成績を出す。★の条件はニセを除く4つ。"""
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    nm = RB[0].shape[1]
    res = []
    for _ in range(L.NNULL):
        u = rng.random(nm) < 0.5
        xs = xs2 = 0
        for b_, c_, b2 in zip(RB, RC, RB2):
            pk = WL.walk(np.where(u[None, :], c_, b_), K)[1]
            xs = xs + apply(pk, b_)
            xs2 = xs2 + apply(pk, b2)
        x, x2 = xs / len(RB), xs2 / len(RB)
        r = WL._row(x)
        res.append(dict(安定度=r["安定度"], 前=r["2021-2023"], 後=r["2024-2026"], 倍=WL._st(x2)))
    R_ = pd.DataFrame(res)
    star = (R_.安定度 >= 1.0) & (R_.前 >= 0.5) & (R_.後 >= 0.5) & (R_.倍 >= 0.5)
    base = WL._row(sum(apply(WL.walk(b_, K)[1], b_) for b_ in RB) / len(RB))["安定度"]
    return dict(Binanceだけ=base, 安定度_10点=float(R_.安定度.quantile(0.1)), 安定度_中央値=float(R_.安定度.median()),
                安定度_90点=float(R_.安定度.quantile(0.9)), 入れ替えで星の割合=100 * float(star.mean()))


def frames_1h(cache, coins, binance=False):
    """1時間足。コインベースは取った1時間足、Binance（確かめ用）は15分足を1時間ごとにまとめたもの。"""
    out = {}
    for a in coins:
        if binance:
            d = pd.read_csv(os.path.join(cache, f"{a}_15m.csv"), index_col=0, parse_dates=True)
            d = d[~d.index.duplicated()].sort_index()
            g = d.resample("1h")
            d = pd.DataFrame(dict(open=g["open"].first(), high=g["high"].max(), low=g["low"].min(), close=g["close"].last())).dropna()
        else:
            d = pd.read_csv(os.path.join(cache, f"{a}_1h.csv"), index_col=0, parse_dates=True)
            d = d[~d.index.duplicated()].sort_index()
        out[a] = d
    return out


def intra_1h(F, frames):
    """1時間足から、k と向きごとに逆指値に届いた時刻を出して fill_lab.INTRA に入れる（15分の番号にそろえる：時×4）。
    締め切り（21時・1時・5時＝0時から12・16・20時間）は1時間の区切りにそろうので、15分足と同じ判定になる。1日に23本以上ある日だけ使う。"""
    import fill_lab as FX
    for a, f in F.items():
        d = frames[a]
        day = d.index.floor("D")
        hr = np.asarray((d.index - day) / pd.Timedelta(hours=1)).astype(int)
        pos = pd.Index(f["idx"]).get_indexer(day)
        ok = pos >= 0
        n = len(f["idx"])
        H, Lo = np.full((n, 24), np.nan), np.full((n, 24), np.nan)
        H[pos[ok], hr[ok]] = d["high"].to_numpy()[ok]
        Lo[pos[ok], hr[ok]] = d["low"].to_numpy()[ok]
        full = np.isfinite(H).sum(axis=1) >= 23
        cH, cL = np.fmax.accumulate(H, axis=1), np.fmin.accumulate(Lo, axis=1)
        for k in VB.KS_:
            for s in (1, -1):
                trig = f["o"] + s * k * f["rng"]
                with np.errstate(invalid="ignore"):
                    reach = (cH >= trig[:, None]) if s > 0 else (cL <= trig[:, None])
                has = reach.any(axis=1) & full & np.isfinite(trig)
                FX.INTRA[(a, k, s)] = (np.where(has, 4 * reach.argmax(axis=1), -1), np.zeros(n, bool))
        print(a, "1時間足がそろった日", int(full.sum()), "/", n, flush=True)


def rank_mix(cache):
    """ランキングの値幅ブレイクに添える「学ぶ値段を入れ替えた200回で★の条件を満たした割合」を research/rank/robust.csv に書く。
    9時だけ・1日2回の値幅ブレイクと S1の工夫は mix の結果をそのまま使い、3銘柄・量の工夫・注文の有効期限はここで計算する。"""
    cb = cache.rstrip("/") + "_cb"
    rows = []
    M = pd.read_csv(os.path.join(OUT, "mix.csv"))
    for _, m in M.iterrows():
        sid = {"ETHだけ": "ETH", "BTCとETH": "BE"}[m["銘柄"]]
        rows.append(dict(id=f"{m['家族']}{'2' if m['形'] == '2回' else ''}-{sid}-{m['選ぶ数']}", コスト=m["コスト"],
                         安定度_10点=m["安定度_10点"], 安定度_中央値=m["安定度_中央値"], 安定度_90点=m["安定度_90点"],
                         入れ替えで星の割合=m["星の条件を満たす割合"], メモ=""))
    # 3銘柄（RB-3C）：BTC と ETH を入れ替える。SOL はコインベースの値段が2021年6月からしかないので、どちらも Binance の値段
    ST = VB.settings()
    FB = {a: VB.feats(VB.load(cache, a)) for a in VB.COINS}
    FC = dict(FB, **{a: VB.feats(VB.load(cb, a)) for a in ("BTC", "ETH")})
    for cn, cost in TL.COSTS.items():
        R = {src: sum(np.array([VB.one(F_[a], st, cost[a])[0] for st in ST]) for a in VB.COINS) for src, F_ in (("B", FB), ("C", FC))}
        R2 = sum(np.array([VB.one(FB[a], st, 2 * cost[a])[0] for st in ST]) for a in VB.COINS)
        for K in VB.KS:
            rows.append(dict(id=f"RB-3C-{K}", コスト=cn, **_mix([R["B"]], [R["C"]], [R2], K, f"cbrankRB3C{cn}{K}"),
                             メモ="SOL はどちらも Binance の値段"))
        print(cn, "3銘柄おわり", flush=True)
    # 量の工夫（EB-ETH）
    import eth_lab as EL
    L.base = P._base
    ST = EL.settings()
    F_ = {src: L.load(c_) for src, c_ in (("B", cache), ("C", cb))}
    for cn, cost in TL.COSTS.items():
        bk = {src: EL.Book(F_[src], L.dirs(F_[src]), cost) for src in F_}
        R = {src: np.array([bk[src].monthly(st) for st in ST]) for src in bk}
        R2 = np.array([bk["B"].monthly(st, 2.0) for st in ST])
        for K in EL.KS:
            rows.append(dict(id=f"EB-ETH-{K}", コスト=cn, **_mix([R["B"]], [R["C"]], [R2], K, f"cbrankEB{cn}{K}"), メモ=""))
        print(cn, "量の工夫おわり", flush=True)
    # 注文の有効期限（S1F）：約定の時刻を、Binance は15分足、コインベースは1時間足で出す
    import fill_lab as FX
    out = {}
    for src, c_ in (("B", cache), ("C", cb), ("B1h", cache)):
        F, DR, cal = P.setup(c_, ("BTC", "ETH"))
        FX.INTRA.clear()
        if src == "B":
            FX.intra(c_, F)
        else:
            intra_1h(F, frames_1h(c_, ("BTC", "ETH"), binance=(src == "B1h")))
        L.base = FX.base_fx
        for cn, cost in TL.COSTS.items():
            for sn, coins in FX.SETS.items():
                ST = [st + (c, "なし") for st in P.family("S1W", len(coins)) for c in ("なし", "21時", "1時", "5時")]
                out[(src, cn, sn)] = [np.array([L.monthly(F, L.setting_parts(F, coins, st, {a: m_ * v for a, v in cost.items()}, DR, cal))
                                                for st in ST]) for m_ in ((1, 2) if src == "B" else (1,))]
        print(src, "注文の有効期限おわり", flush=True)
    L.base = P._base
    for cn in TL.COSTS:
        for sn, sid in (("ETHだけ", "ETH"), ("BTCとETH", "BE")):
            RB_, RB2_ = out[("B", cn, sn)]
            for K in FX.KS4:
                b1h = WL._row(apply(WL.walk(out[("B1h", cn, sn)][0], K)[1], out[("B1h", cn, sn)][0]))["安定度"]
                rows.append(dict(id=f"S1F-{sid}-{K}", コスト=cn, **_mix([RB_], [out[("C", cn, sn)][0]], [RB2_], K, f"cbrankS1F{cn}{sn}{K}"),
                                 メモ=f"コインベースの約定の時刻は1時間足から（Binance を1時間足にした確かめ：{b1h:.3f}）"))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(HERE, "..", "research", "rank", "robust.csv"), index=False)
    E = pd.read_csv(os.path.join(HERE, "..", "research", "rank", "ranking.csv"))
    J = D.merge(E[["id", "コスト", "判定", "2019年から"]], on=["id", "コスト"], how="left")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 300)
    print(J.round(3).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv
    {"fetch": lambda: fetch(a[1], a[3]), "fetch1h": lambda: fetch(a[1], a[3], 1), "build": lambda: build(a[1], a[3]), "build1h": lambda: build1h(a[1], a[3]), "check": lambda: check(a[1]),
     "run": lambda: run(a[1]), "detail": lambda: detail(a[1]), "mix": lambda: mix(a[1]), "why": lambda: why(a[1]),
     "rankmix": lambda: rank_mix(a[1])}[a[2]]()
