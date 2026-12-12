#!/usr/bin/env python3
"""ほかの市場の値幅ブレイク（2026-12-12）

仮想通貨の★は、ほとんどが同じ値幅ブレイクの回し方の違いで、月の損益の相関は平均0.83。
違う動きをする手法を探すため、同じ値幅ブレイクを株価指数・為替・金属とエネルギーで確かめる。

決まり（流す前に決めたもの）
  市場：Yahoo の日足。
        株価指数は先物（ES 米国株500・NQ ナスダック100・YM ダウ30・RTY 米国小型株2000・NKD 日経平均）。
          日足は米国東部18時（日本時間8時・夏は7時）に始まる（1時間足で確かめた）。現物の指数は寄り付きの値が古い日が多いので使わない。
        為替12（ロンドンの0時＝日本時間9時・夏は8時に始まる）。
        金属とエネルギーの先物（GC 金・SI 銀・HG 銅・PL プラチナ・CL 原油・NG 天然ガス）。日足は株価指数の先物と同じ時刻。
  設定：vb_lab と同じ288通り（k 8通り × 向きの条件6通り × 買い/売り × 値動きの条件3通り）。
  入り：日足の始値±k×前の日の値幅に逆指値。届いたら入り、その日足の終値で決済。損切りなし。
        1R＝前の日までのATR(14)。1回の量は1R＝資金の0.5%（選んだ数で割る）。
  コスト（想定）：往復 株価指数0.03%（RTY・NKD 0.05%）、為替0.02〜0.03%、金0.03%・銀0.06%・銅とプラチナ0.10%・
        原油0.08%・天然ガス0.20%（mkt_lab と同じ）。スワップは売り買いとも年4%（為替は年1.5%）を1晩分。
  選び直し：毎年1月に、それまでの月ごとの成績（学びは2008年1月から）で、6割以上の月で取引があり平均がプラスのものから、
        安定度の高い順に K 個（K＝1・3・5・10）。候補は（市場×設定）。データが2年分そろうまでの市場は選ばない。
  組：株価指数・為替・金属とエネルギー・全部（流す前に決めた4つだけ）。
  ニセ：vb_lab と同じ（入る日をずらした4通りから候補ごとにでたらめに1つ選び、始値で入って終値で出る）。同じ選び直しを200回。
  ★：仮想通貨と同じ（2019年からの安定度1.0以上・ニセの95%点より上・2021〜23年と2024〜26年がどちらも0.5以上・コスト2倍で0.5以上）。
  長い確かめ：同じ選び直しを2010年1月〜2018年12月にも流す（仮想通貨にはない期間）。
  違う動きか：2023年6月〜2026年11月の月の損益で、仮想通貨の★（ランキングの見た値）との相関を出す。

モード:
  fetch  : 先物の日足を $S/dl_fut/ に JSON のまま保存する（取るだけ）
  check  : データの確かめ（期間・日足の区切り・1日だけ飛ぶ値）と、市場ごとの288通りの平均
  run    : 組ごとの選び直し（ニセ200回・コスト2倍・長い確かめ・仮想通貨の★との相関）。research/other_breakout/
  record : results.csv への記録
取ってきたファイルを読むので、python -I で動かす。
"""
import os, sys, json, time, zlib, urllib.request, urllib.parse
import numpy as np, pandas as pd

S = os.environ.get("S", "/tmp/claude-0/-home-user-kids-ai-study/344031ad-106c-5063-88fb-eef4b42f3afa/scratchpad")
TOOLS = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(TOOLS, "..", "research")
OUT = os.path.join(RES, "other_breakout")
DLF, DLM = f"{S}/dl_fut", f"{S}/dl_mkt"
sys.path.insert(0, TOOLS)
import vb_lab as VB  # noqa: E402

G_IX, G_FX, G_ME = "株価指数", "為替", "金属・エネルギー"
# (Yahoo の記号, 名前, 種類, 往復コスト, スワップ/年, ファイルの場所)
MK = [("ES=F", "米国株500", G_IX, .0003, .04, DLF), ("NQ=F", "ナスダック100", G_IX, .0003, .04, DLF),
      ("YM=F", "ダウ30", G_IX, .0003, .04, DLF), ("RTY=F", "米国小型株2000", G_IX, .0005, .04, DLF),
      ("NKD=F", "日経平均", G_IX, .0005, .04, DLF),
      ("EURUSD=X", "ユーロドル", G_FX, .0002, .015, DLM), ("GBPUSD=X", "ポンドドル", G_FX, .0002, .015, DLM),
      ("AUDUSD=X", "豪ドル米ドル", G_FX, .0002, .015, DLM), ("NZDUSD=X", "NZドル米ドル", G_FX, .0003, .015, DLM),
      ("CAD=X", "米ドルカナダドル", G_FX, .0002, .015, DLM), ("CHF=X", "米ドルスイスフラン", G_FX, .0002, .015, DLM),
      ("JPY=X", "ドル円", G_FX, .0002, .015, DLM), ("EURJPY=X", "ユーロ円", G_FX, .0003, .015, DLM),
      ("GBPJPY=X", "ポンド円", G_FX, .0003, .015, DLM), ("AUDJPY=X", "豪ドル円", G_FX, .0003, .015, DLM),
      ("EURGBP=X", "ユーロポンド", G_FX, .0003, .015, DLM), ("EURCHF=X", "ユーロフラン", G_FX, .0003, .015, DLM),
      ("GC=F", "金", G_ME, .0003, .04, DLF), ("SI=F", "銀", G_ME, .0006, .04, DLF), ("HG=F", "銅", G_ME, .0010, .04, DLF),
      ("PL=F", "プラチナ", G_ME, .0010, .04, DLF), ("CL=F", "原油", G_ME, .0008, .04, DLF), ("NG=F", "天然ガス", G_ME, .0020, .04, DLF)]
META = {m[0]: m for m in MK}
POOLS = {"株価指数": [m[0] for m in MK if m[2] == G_IX], "為替": [m[0] for m in MK if m[2] == G_FX],
         "金属・エネルギー": [m[0] for m in MK if m[2] == G_ME], "全部": [m[0] for m in MK]}
Y0 = 2000                      # 月の番号は2000-01が0
A0 = (2008 - Y0) * 12          # 学びの始まり
T_LONG = (2010 - Y0) * 12      # 長い確かめの始まり
T0 = (2019 - Y0) * 12          # ランキングと同じ確かめの始まり
M1 = (2026 - Y0) * 12 + 11     # 2026-11 の次（2026-12 は使わない）
W0 = (2023 - Y0) * 12 + 5      # 2023-06
NMM = M1
KS = (1, 3, 5, 10)
NNULL = 200


def fname(sym):
    return "".join(ch if ch.isalnum() else "_" for ch in sym)


def fetch():
    os.makedirs(DLF, exist_ok=True)
    p2 = int(time.time())
    for sym, _, _, _, _, d in MK:
        if d != DLF:
            continue
        path = f"{DLF}/{fname(sym)}.json"
        if os.path.exists(path):
            continue
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}"
               f"?period1=946684800&period2={p2}&interval=1d")
        raw = None
        for k in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = r.read()
                break
            except Exception as e:  # noqa: BLE001
                if k == 2:
                    print("失敗", sym, e)
                time.sleep(3)
        if raw:
            open(path, "wb").write(raw)
            print("取得", sym, len(raw))
        time.sleep(1)


def load(sym):
    """Yahoo の JSON から日足（始値・高値・安値・終値）。日付は取引所の時刻での日。"""
    d = META[sym][5]
    r = json.load(open(f"{d}/{fname(sym)}.json"))["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    # 夏時間のある取引所は、決まった時差を足すと夏の日付が1日前にずれるので、取引所の時刻に直してから日付にする
    idx = (pd.to_datetime(np.array(r["timestamp"], dtype="int64"), unit="s", utc=True)
           .tz_convert(r["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
    df = pd.DataFrame({k: np.array(q[k], dtype=float) for k in ("open", "high", "low", "close")}, index=idx)
    df = df.dropna()
    df = df[(df > 0).all(axis=1) & (df.high >= df[["open", "close", "low"]].max(axis=1)) & (df.low <= df[["open", "close"]].min(axis=1))]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[df.index < "2026-12-01"]
    # 1日だけ飛んで翌日に戻る値（取り込みの誤り）を除く（mkt_lab と同じ考え方）
    lr = np.log(df.close).diff()
    th = 0.08 if META[sym][2] == G_FX else 0.25
    bad = (lr.abs() > th) & (lr.shift(-1) * lr < 0) & (lr.shift(-1).abs() > 0.8 * lr.abs())
    # 値幅が前後の20日の中央値の15倍を超える日（高値・安値の誤り）も除く
    rg = (df.high - df.low) / df.close
    bad |= rg > 15 * rg.rolling(41, center=True, min_periods=10).median()
    return df[~bad], int(bad.sum())


def feats(df):
    F = VB.feats(df)
    F["mi"] = ((df.index.year - Y0) * 12 + df.index.month - 1).to_numpy()
    F["dow"] = df.index.dayofweek.to_numpy()
    return F


def rday(F, st, cost, swap, shift=0):
    """vb_lab.rday と同じ。スワップは売り買いとも年 swap を1晩分。"""
    k, n, s, v = st
    o, h, l, c, atr, rng = F["o"], F["h"], F["l"], F["c"], F["atr"], F["rng"]
    with np.errstate(invalid="ignore"):
        ok = (atr > 0) & (rng > 0) & np.isfinite(F["med"])
        if n:
            ok &= (o > F["ma"][n]) if s > 0 else (o < F["ma"][n])
        if v == "静か":
            ok &= F["atrp"] <= F["med"]
        elif v == "荒い":
            ok &= F["atrp"] > F["med"]
        trig = o + s * k * rng
        hit = ok & ((h >= trig) if s > 0 else (l <= trig))
        e = trig
        if shift:
            hit = np.roll(hit, shift) & (atr > 0)
            e = o
        R = np.where(hit, (s * (c - e) - cost * e - swap / 365 * e) / atr, 0.0)
    return np.nan_to_num(R), hit


def mon(F, R):
    return np.bincount(F["mi"], weights=R * 0.5, minlength=NMM)[:NMM]


def cands(F, sym, ST, cm=1.0, null=False):
    """1つの市場の、設定ごとの月の損益（%）。null なら入る日をずらした4通り（4×設定×月）。"""
    _, _, _, cost, swap, _ = META[sym]
    if not null:
        out = np.zeros((len(ST), NMM)); cnt = np.zeros((len(ST), NMM))
        for i, st in enumerate(ST):
            R, hit = rday(F, st, cm * cost, swap)
            out[i] = mon(F, R)
            cnt[i] = np.bincount(F["mi"], weights=hit.astype(float), minlength=NMM)[:NMM]
        return out, cnt
    n = len(F["o"])
    out = np.zeros((4, len(ST), NMM))
    for z in range(1, 5):
        for i, st in enumerate(ST):
            sh = int(np.random.default_rng(zlib.crc32(f"{sym}{VB.key(st)}{z}".encode())).integers(int(0.1 * n), int(0.9 * n)))
            out[z - 1, i] = mon(F, rday(F, st, cost, swap, sh)[0])
    return out


def stab(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 3 and x.std() > 0 else np.nan


def select(B, ok_from, t0):
    """毎年1月に、それまでの成績で候補の点数を出す（wf_lab.walk と同じ決まり）。戻り値：{年の初めの月: 点数の順の候補}"""
    order = {}
    for b in range(t0, M1, 12):
        a = A0
        tr = B[:, a:b]
        act = (tr != 0).mean(axis=1)
        m, sd = tr.mean(axis=1), tr.std(axis=1)
        with np.errstate(all="ignore"):
            sc = np.where(sd > 0, m / sd * np.sqrt(12), -np.inf)
        sc[(act < 0.6) | (m <= 0) | (ok_from > b - 24)] = -np.inf
        idx = np.argsort(-sc)
        order[b] = idx[np.isfinite(sc[idx])][:max(KS)]
    return order


def apply(B, order, K):
    x = np.full(M1, np.nan)
    for b, idx in order.items():
        e = min(b + 12, M1)
        top = idx[:K]
        x[b:e] = B[top, b:e].mean(axis=0) if len(top) else 0.0
    return x


def row(x, t0):
    x = x[t0:M1]
    eq = np.cumsum(x)
    yrs = [x[i:i + 12].sum() for i in range(0, len(x), 12)]
    return dict(安定度=stab(x), 年=float(np.mean(x) * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()),
                プラスの年=f"{sum(v > 0 for v in yrs)}/{len(yrs)}")


def build_all():
    ST = VB.settings()
    F, rep = {}, []
    for sym, name, grp, *_ in MK:
        df, nb = load(sym)
        F[sym] = feats(df)
        F[sym]["first"] = int(F[sym]["mi"][0])
        rep.append(dict(記号=sym, 名前=name, 種類=grp, 始め=str(df.index[0].date()), 終わり=str(df.index[-1].date()), 日数=len(df), 除いた日=nb,
                        値幅の中央値=round(float(((df.high - df.low) / df.open).median() * 100), 2)))
    return F, ST, pd.DataFrame(rep)


def check():
    F, ST, rep = build_all()
    pd.set_option("display.width", 250)
    print(rep.to_string(index=False))
    rows = []
    for sym, name, grp, *_ in MK:
        B, N = cands(F[sym], sym, ST)
        a, b = max(A0, F[sym]["first"] + 1), M1
        allm = B[:, a:b]
        st = np.array([stab(r) for r in allm])
        buy = np.array([s[2] > 0 for s in ST])
        rows.append(dict(記号=sym, 名前=name, 種類=grp, 設定の平均の安定度=stab(allm.mean(axis=0)),
                         買いの平均=stab(allm[buy].mean(axis=0)), 売りの平均=stab(allm[~buy].mean(axis=0)),
                         プラスの設定の割合=float((allm.mean(axis=1) > 0).mean()), 安定度の90点=float(np.nanquantile(st, 0.9)),
                         年の取引回数=float(N[:, a:b].sum(axis=1).mean() / ((b - a) / 12))))
    D = pd.DataFrame(rows)
    print(D.round(2).to_string(index=False))
    os.makedirs(OUT, exist_ok=True)
    rep.to_csv(os.path.join(OUT, "data.csv"), index=False)
    D.to_csv(os.path.join(OUT, "by_market.csv"), index=False)


# check で、日足の4本値が使えない市場が見つかった（結果を見る前に決めた組から外す。理由は other_breakout.md）
EXCL = {"為替": "始値と前の日の終値の差の中央値がATRの0.42〜0.48倍（24時間の市場ではほぼ0のはず）。4本値の時刻がそろっていない",
        "GC=F": "始値が高値か安値と同じ日が18%・高値＝安値の日が3%（取引の少ない限月の値が混ざる）",
        "SI=F": "始値が高値か安値と同じ日が73%・高値＝安値の日が17%",
        "HG=F": "始値が高値か安値と同じ日が46%",
        "PL=F": "高値＝安値の日が92%"}
VALID = ["ES=F", "NQ=F", "YM=F", "RTY=F", "NKD=F", "CL=F", "NG=F"]
POOLS2 = {"株価指数": VALID[:5], "エネルギー": VALID[5:], "株価指数とエネルギー": VALID}


def crypto_star():
    """ランキングの見た値の★（2023年6月〜2026年11月の月の損益）。"""
    M = pd.read_csv(os.path.join(RES, "rank", "months.csv"), index_col=0)
    E = pd.read_csv(os.path.join(RES, "rank", "entries.csv"))
    ids = E[(E["コスト"] == "見た値") & (E["★"].astype(str) == "True")]["id"].tolist()
    return M[[f"{i}|見た値" for i in ids]]


def run():
    ST = VB.settings()
    F = {}
    for s in VALID:
        df, _ = load(s)
        F[s] = feats(df)
        F[s]["first"] = int(F[s]["mi"][0])
    real, cnt, dbl, nul = {}, {}, {}, {}
    for s in VALID:
        real[s], cnt[s] = cands(F[s], s, ST)
        dbl[s] = cands(F[s], s, ST, cm=2.0)[0]
        nul[s] = cands(F[s], s, ST, null=True)
        print(s, "おわり", flush=True)
    CS = crypto_star()
    cs_mean = CS.mean(axis=1).to_numpy()
    rows, picks, months = [], [], {}
    for pn, syms in POOLS2.items():
        B = np.vstack([real[s] for s in syms]); B2 = np.vstack([dbl[s] for s in syms])
        N = np.vstack([cnt[s] for s in syms]); NZ = np.concatenate([nul[s] for s in syms], axis=1)
        okf = np.concatenate([np.full(len(ST), F[s]["first"] + 1) for s in syms])
        names = [(s, st) for s in syms for st in ST]
        order = select(B, okf, T_LONG)
        rng = np.random.default_rng(zlib.crc32(f"xb{pn}".encode()))
        nl = {K: [] for K in KS}; nl_long = {K: [] for K in KS}
        for _ in range(NNULL):
            zc = rng.integers(0, 4, len(names))
            Bn = NZ[zc, np.arange(len(names))]
            on = select(Bn, okf, T_LONG)
            for K in KS:
                xn = apply(Bn, on, K)
                nl[K].append(stab(xn[T0:M1])); nl_long[K].append(stab(xn[T_LONG:T0]))
        for K in KS:
            x, x2 = apply(B, order, K), apply(B2, order, K)
            tc = []
            for b, idx in order.items():
                e = min(b + 12, M1)
                tc.append(N[idx[:K], b:e].sum() / ((e - b) / 12) if len(idx) else 0.0)
            w = x[W0:M1]
            cc = [float(np.corrcoef(w, CS[c].to_numpy())[0, 1]) for c in CS.columns]
            r = row(x, T0)
            na, nb_ = np.array(nl[K]), np.array(nl_long[K])
            rows.append(dict(組=pn, 選ぶ数=K, **r, **{"2019-2020": stab(x[T0:T0 + 24]), "2021-2023": stab(x[T0 + 24:T0 + 60]),
                                                   "2024-2026": stab(x[T0 + 60:M1])},
                             安定度_2023年6月から=stab(w), コスト2倍=stab(x2[T0:M1]), ニセの平均=float(np.nanmean(na)),
                             ニセの95点=float(np.nanquantile(na, 0.95)), ニセが本物以上=int((na >= r["安定度"]).sum()),
                             長い確かめ_2010から2018=stab(x[T_LONG:T0]), 長い確かめのニセの95点=float(np.nanquantile(nb_, 0.95)),
                             長い確かめのプラスの年=row(x[:T0], T_LONG)["プラスの年"], 年の取引回数=float(np.mean(tc)),
                             仮想通貨の星との相関_平均=float(np.mean(cc)), 仮想通貨の星との相関_最小=float(np.min(cc)),
                             仮想通貨の星との相関_最大=float(np.max(cc)), 仮想通貨の星の平均との相関=float(np.corrcoef(w, cs_mean)[0, 1])))
            months[f"{pn}|上位{K}"] = x
        for b, idx in order.items():
            for i, t in enumerate(idx[:3]):
                s, st = names[t]
                picks.append(dict(組=pn, 年=Y0 + b // 12, 順位=i + 1, 市場=META[s][1], 設定=VB.key(st)))
        allm = B[:, T_LONG:M1]
        live = (okf <= T_LONG)
        months[f"{pn}|全部同じ重み"] = np.r_[np.full(T_LONG, np.nan), allm[live].mean(axis=0)]
        print(pn, "おわり", flush=True)
    os.makedirs(OUT, exist_ok=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(OUT, "wf.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(OUT, "picks.csv"), index=False)
    idx = pd.period_range(f"{Y0}-01", periods=M1, freq="M")
    pd.DataFrame(months, index=idx).iloc[T_LONG:].to_csv(os.path.join(OUT, "months.csv"))
    pd.set_option("display.width", 300)
    print(D.round(2).to_string(index=False))


def record():
    """results.csv に3行（株価指数の上位1・3個、エネルギーの上位1個）。毎日の損益は選び直しをもう一度流して作る（ニセなし）。"""
    from registry import metrics_row, record as rec
    D = pd.read_csv(os.path.join(OUT, "wf.csv"))
    ST = VB.settings()
    F, real, daily = {}, {}, {}
    for s in VALID:
        df, _ = load(s)
        F[s] = feats(df); F[s]["first"] = int(F[s]["mi"][0]); F[s]["idx"] = df.index
        real[s] = cands(F[s], s, ST)[0]
    for pn, K in (("株価指数", 1), ("株価指数", 3), ("エネルギー", 1)):
        syms = POOLS2[pn]
        B = np.vstack([real[s] for s in syms])
        okf = np.concatenate([np.full(len(ST), F[s]["first"] + 1) for s in syms])
        names = [(s, st) for s in syms for st in ST]
        order = select(B, okf, T_LONG)
        parts, ntr = [], []
        for b, idx in order.items():
            if b < T0:
                continue
            e = min(b + 12, M1)
            for t in idx[:K]:
                s, st = names[t]
                R, hit = rday(F[s], st, META[s][3], META[s][4])
                m = (F[s]["mi"] >= b) & (F[s]["mi"] < e)
                parts.append(pd.Series(R[m] * 0.5 / K, index=F[s]["idx"][m]))
                ntr.append(hit[m].sum() / ((e - b) / 12))
        dl = pd.concat(parts).groupby(level=0).sum().sort_index()
        r = D[(D["組"] == pn) & (D["選ぶ数"] == K)].iloc[0]
        tpy = float(np.sum(ntr) / len([b for b in order if b >= T0]))
        memo = (f"値幅ブレイク（日足の始値±k×前の日の値幅へ逆指値、その日足の終値で決済）を、{'米国株500・ナスダック100・ダウ30・米国小型株2000・日経平均の先物' if pn == '株価指数' else '原油・天然ガスの先物'}"
                f"（Yahoo の日足、米国東部18時＝日本時間8時（夏は7時）に始まる）で、毎年1月にそれまで（2008年から）の成績で（市場×設定）の上位{K}個を選び直す。"
                f"月の安定度：2019〜2020 {r['2019-2020']:.2f}・2021〜2023 {r['2021-2023']:.2f}・2024〜2026 {r['2024-2026']:.2f}・2023年6月から {r['安定度_2023年6月から']:.2f}。"
                f"ニセ200回は平均{r['ニセの平均']:.2f}・95%点{r['ニセの95点']:.2f}（本物以上は{int(r['ニセが本物以上'])}回）。コスト2倍で{r['コスト2倍']:.2f}。"
                f"2010〜2018年の長い確かめは{r['長い確かめ_2010から2018']:.2f}。仮想通貨の★との月の相関は平均{r['仮想通貨の星との相関_平均']:.2f}"
                f"（{r['仮想通貨の星との相関_最小']:.2f}〜{r['仮想通貨の星との相関_最大']:.2f}）。×（ニセと区別できない・後半がマイナス）。")
        rec(グループ="ほかの市場の値幅ブレイク", 計画ID="XB", 名前=f"値幅ブレイクを{pn}の先物で毎年選び直す（上位{K}個・想定のコスト）",
            銘柄=pn, 時間足="日足（米国東部18時の区切り）",
            コストの前提="Vantage CFD を想定（往復 株価指数0.03%・米国小型株2000と日経平均0.05%・原油0.08%・天然ガス0.20%、スワップは売り買いとも年4%を1晩分）",
            **{"1回の量": f"上位{K}個、1個あたりATR1本分＝資金の0.5%÷{K}"}, メモ=memo, **metrics_row(dl, tpy))
        m = metrics_row(dl, tpy)
        print(pn, K, {k_: m[k_] for k_ in ("年平均%", "最大の落ち込み%", "安定度", "マイナスの年", "年の取引回数")}, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    {"fetch": fetch, "check": check, "run": run, "record": record}[cmd]()
