"""ほかの市場でトレンドに乗る（2026-12-11）

Vantage で取引できる市場（金・銀・プラチナ・銅・原油・天然ガス、株価指数11、為替12）と、
仮想通貨（BTC・ETH・SOL）の日足で、トレンドに乗る決まりを調べる。

モード:
  fetch  : Yahoo の日足（2000年〜）を $S/dl_mkt/ に JSON のまま保存する（取るだけ）
  build  : JSON と仮想通貨の日足をまとめて $S/mk/data.pkl にする
  run    : 決まり × 市場 × 時期の成績と、入りをずらした形との比較（$S/mk/）
  combo  : まとめた形と、12個・4時間足のブレイク系に足した時
  record : results.csv への記録
取ってきたファイルを読むので、python -I で動かす。
"""
import os, sys, json, time, zlib, urllib.request, urllib.parse
import numpy as np, pandas as pd

S = os.environ.get("S", "/tmp/claude-0/-home-user-kids-ai-study/344031ad-106c-5063-88fb-eef4b42f3afa/scratchpad")
DL, OUT = f"{S}/dl_mkt", f"{S}/mk"
TOOLS = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(TOOLS, "..", "research")

G_ME, G_IX, G_FX, G_CR = "金属・エネルギー", "株価指数", "為替", "仮想通貨"
# (記号, 名前, 種類, 往復コスト, 買いのスワップ/年, 売りのスワップ/年)
MK = [
    ("GLD", "金", G_ME, .0003, .04, .04), ("SLV", "銀", G_ME, .0006, .04, .04),
    ("PPLT", "プラチナ", G_ME, .0010, .04, .04), ("CPER", "銅", G_ME, .0010, .04, .04),
    ("USO", "原油", G_ME, .0008, .04, .04), ("UNG", "天然ガス", G_ME, .0020, .04, .04),
    ("^GSPC", "米国株500", G_IX, .0003, .04, .04), ("^NDX", "ナスダック100", G_IX, .0003, .04, .04),
    ("^DJI", "ダウ30", G_IX, .0003, .04, .04), ("^RUT", "米国小型株2000", G_IX, .0005, .04, .04),
    ("^N225", "日経平均", G_IX, .0003, .04, .04), ("^GDAXI", "ドイツ40", G_IX, .0003, .04, .04),
    ("^FTSE", "英国100", G_IX, .0003, .04, .04), ("^FCHI", "フランス40", G_IX, .0003, .04, .04),
    ("^STOXX50E", "欧州50", G_IX, .0003, .04, .04), ("^HSI", "香港50", G_IX, .0005, .04, .04),
    ("^AXJO", "豪州200", G_IX, .0005, .04, .04),
    ("EURUSD=X", "ユーロドル", G_FX, .0002, .015, .015), ("GBPUSD=X", "ポンドドル", G_FX, .0002, .015, .015),
    ("AUDUSD=X", "豪ドル米ドル", G_FX, .0002, .015, .015), ("NZDUSD=X", "NZドル米ドル", G_FX, .0003, .015, .015),
    ("CAD=X", "米ドルカナダドル", G_FX, .0002, .015, .015), ("CHF=X", "米ドルスイスフラン", G_FX, .0002, .015, .015),
    ("JPY=X", "ドル円", G_FX, .0002, .015, .015), ("EURJPY=X", "ユーロ円", G_FX, .0003, .015, .015),
    ("GBPJPY=X", "ポンド円", G_FX, .0003, .015, .015), ("AUDJPY=X", "豪ドル円", G_FX, .0003, .015, .015),
    ("EURGBP=X", "ユーロポンド", G_FX, .0003, .015, .015), ("EURCHF=X", "ユーロフラン", G_FX, .0003, .015, .015),
    ("BTC", "BTC", G_CR, .0005, .30, 0.0), ("ETH", "ETH", G_CR, .0005, .30, 0.0), ("SOL", "SOL", G_CR, .0010, .30, 0.0),
]
META = {m[0]: m for m in MK}


def fname(sym):
    return "".join(ch if ch.isalnum() else "_" for ch in sym)


def fetch():
    os.makedirs(DL, exist_ok=True)
    p2 = int(time.time())
    for sym, *_ in MK:
        if META[sym][2] == G_CR:
            continue
        path = f"{DL}/{fname(sym)}.json"
        if os.path.exists(path):
            continue
        url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}"
               f"?period1=946684800&period2={p2}&interval=1d&includeAdjustedClose=true")
        for k in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    raw = r.read()
                break
            except Exception as e:
                if k == 2:
                    print("失敗", sym, e)
                    raw = None
                time.sleep(3)
        if raw:
            open(path, "wb").write(raw)
            print("取得", sym, len(raw))
        time.sleep(1)


def build():
    os.makedirs(OUT, exist_ok=True)
    data, rep = {}, []
    for sym, name, grp, *_ in MK:
        if grp == G_CR:
            d = pd.read_pickle(f"{S}/c2out/bars/{sym}_1d_0.pkl")
            c = d["close"].astype(float)
            c.index = pd.to_datetime(c.index).normalize()
        else:
            j = json.load(open(f"{DL}/{fname(sym)}.json"))
            r = j["chart"]["result"][0]
            off = int(r["meta"].get("gmtoffset", 0))
            idx = pd.to_datetime(np.array(r["timestamp"], dtype="int64") + off, unit="s").normalize()
            c = pd.Series(np.array(r["indicators"]["quote"][0]["close"], dtype=float), index=idx)
        c = c[np.isfinite(c) & (c > 0)]
        c = c[~c.index.duplicated(keep="last")].sort_index()
        c = c[c.index <= "2026-11-27"]
        lr = np.log(c).diff()
        # 1日だけ飛んで翌日に戻る値（取り込みの誤り）を除く
        th = 0.08 if grp == G_FX else 0.25
        bad = (lr.abs() > th) & (lr.shift(-1) * lr < 0) & (lr.shift(-1).abs() > 0.8 * lr.abs())
        nb = 0
        if grp != G_CR:
            nb = int(bad.sum())
            c = c[~bad]
        lr = np.log(c).diff()
        data[sym] = c
        rep.append((sym, name, grp, str(c.index[0].date()), str(c.index[-1].date()), len(c), nb,
                    round(float(lr.abs().max()), 3), round(float(lr.std() * np.sqrt(252)), 3)))
    pd.to_pickle(data, f"{OUT}/data.pkl")
    r = pd.DataFrame(rep, columns=["記号", "名前", "種類", "始め", "終わり", "日数", "除いた日", "最大の1日", "年の値動き"])
    r.to_csv(f"{OUT}/data_report.csv", index=False)
    print(r.to_string(index=False))


# ---------------------------------------------------------------- 決まり
RULES = [("mix", "勢い1・3・12か月の平均"), ("ts21", "勢い1か月"), ("ts63", "勢い3か月"), ("ts126", "勢い6か月"),
         ("ts252", "勢い12か月"), ("ma10_50", "平均の交差10/50"), ("ma20_100", "平均の交差20/100"),
         ("ma50_200", "平均の交差50/200"), ("ma1_200", "200日平均の上下"), ("dc20", "ドンチャン20/10"),
         ("dc55", "ドンチャン55/20"), ("dc100", "ドンチャン100/50")]
RNAME = dict(RULES)
PERIODS = [("2005-01", "2010-12"), ("2011-01", "2016-12"), ("2017-01", "2020-12"), ("2021-01", "2023-12"), ("2024-01", "2026-11")]
LONG = ("2005-01", "2026-11")
FRONT, BACK = ("2021-03", "2023-12"), ("2024-01", "2026-11")


def _sma(c, n):
    out = np.full(len(c), np.nan)
    if len(c) >= n:
        cs = np.cumsum(np.insert(c, 0, 0.0))
        out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out


def _ts(c, L):
    s = np.full(len(c), np.nan)
    s[L:] = np.sign(c[L:] - c[:-L])
    return s


def _dc(c, N, M):
    n = len(c); s = np.full(n, np.nan); st = 0
    hi = pd.Series(c).rolling(N).max().shift(1).values; lo = pd.Series(c).rolling(N).min().shift(1).values
    xh = pd.Series(c).rolling(M).max().shift(1).values; xl = pd.Series(c).rolling(M).min().shift(1).values
    for t in range(N, n):
        x = c[t]
        if st == 1 and x < xl[t]:
            st = 0
        elif st == -1 and x > xh[t]:
            st = 0
        if st == 0:
            st = 1 if x > hi[t] else (-1 if x < lo[t] else 0)
        s[t] = st
    return s


def signal(c, rule):
    if rule == "mix":
        return (_ts(c, 21) + _ts(c, 63) + _ts(c, 252)) / 3
    if rule.startswith("ts"):
        return _ts(c, int(rule[2:]))
    if rule.startswith("ma"):
        f, sl = map(int, rule[2:].split("_"))
        s = np.sign((c if f == 1 else _sma(c, f)) - _sma(c, sl))
        s[np.isnan(_sma(c, sl))] = np.nan
        return s
    N, M = {"dc20": (20, 10), "dc55": (55, 20), "dc100": (100, 50)}[rule]
    return _dc(c, N, M)


class Mkt:
    def __init__(self, sym, c):
        self.sym, self.grp = sym, META[sym][2]
        self.cost, self.sl, self.ss = META[sym][3:6]
        self.idx = c.index; self.c = c.values.astype(float)
        self.r = np.r_[np.nan, self.c[1:] / self.c[:-1] - 1]
        lr = pd.Series(np.log(self.c)).diff()
        self.vol = lr.ewm(span=60, min_periods=60).std().values
        self.days = np.r_[np.nan, np.diff(self.idx.values).astype("timedelta64[D]").astype(float)]
        wk = (self.idx - pd.to_timedelta(self.idx.weekday, unit="D")).values
        self.last = np.r_[wk[1:] != wk[:-1], True]
        self.sig = {}

    def s(self, rule):
        if rule not in self.sig:
            self.sig[rule] = signal(self.c, rule)
        return self.sig[rule]

    def pnl(self, s, lo=False, weekly=True, cm=1.0, swm=1.0, tgt=0.01, cap=5.0):
        if lo:
            s = np.where(np.isnan(s), np.nan, np.maximum(s, 0))
        q = np.clip(s * tgt / self.vol, -cap, cap)
        if weekly:
            h = pd.Series(np.where(self.last, q, np.nan)).ffill().to_numpy(copy=True)
            h[np.isnan(q)] = np.nan
        else:
            h = q
        e = np.r_[np.nan, np.nan, h[:-2]]
        de = np.abs(np.diff(np.nan_to_num(e), prepend=0.0))
        sw = np.abs(e) * np.where(e > 0, self.sl, self.ss) * swm * self.days / 365.0
        out = e * self.r - de * self.cost / 2 * cm - sw
        return pd.Series(out, index=self.idx)


def load_mkts(syms=None):
    data = pd.read_pickle(f"{OUT}/data.pkl")
    return [Mkt(k, v) for k, v in data.items() if syms is None or k in syms]


def portfolio(mk, pn, groups=None, daily=False):
    """種類ごとに同じ重み、種類の中は同じ重みで足し、月ごとの合計を返す"""
    use = [i for i, m in enumerate(mk) if groups is None or m.grp in groups]
    cols = {}
    for i in use:
        x = pn[i]
        first = x.first_valid_index()
        if first is None:
            continue
        cols[i] = x
    df = pd.DataFrame({i: v for i, v in cols.items()})
    act = df.notna().cummax()
    act = act & df.ffill().notna()
    df = df.fillna(0.0)
    gr = pd.Series({i: mk[i].grp for i in df.columns})
    w = pd.DataFrame(0.0, index=df.index, columns=df.columns)
    ng = sum(act[gr.index[gr == g]].any(axis=1).astype(float) for g in gr.unique())
    for g in gr.unique():
        cg = gr.index[gr == g]
        n = act[cg].sum(axis=1)
        w[cg] = act[cg].astype(float).div(n.replace(0, np.nan), axis=0).div(ng.replace(0, np.nan), axis=0).fillna(0.0)
    d = (df * w).sum(axis=1)
    return d if daily else d.groupby(d.index.to_period("M")).sum()


def stab(m, a=None, b=None):
    x = m[(m.index >= pd.Period(a)) & (m.index <= pd.Period(b))] if a else m
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 3 and x.std() > 0 else np.nan


def dd(m):
    eq = m.cumsum(); return float((eq.cummax() - eq).max())


def run(nnull="200"):
    nnull = int(nnull)
    mk = load_mkts()
    rng = np.random.default_rng(zlib.crc32(b"mkt_lab"))
    rows, months = [], {}
    sets = [("全部", None), ("仮想通貨なし", [G_ME, G_IX, G_FX])]
    for rule, rname in RULES:
        for lo in (False, True):
            pn = [m.pnl(m.s(rule), lo=lo) for m in mk]
            for sname, gs in sets:
                pm = portfolio(mk, pn, gs)
                months[(rule, lo, sname)] = pm
                r = dict(決まり=rname, rule=rule, 向き="買いだけ" if lo else "売り買い", 市場=sname,
                         安定度_長い=stab(pm, *LONG), 前半=stab(pm, *FRONT), 後半=stab(pm, *BACK))
                for a, b in PERIODS:
                    r[f"{a[:4]}-{b[:4]}"] = stab(pm, a, b)
                rows.append(r)
            # ずらした入り（仮想通貨なしと全部）
            k = nnull if (rule == "mix") else max(20, nnull // 4)
            nl = {s_: [] for s_, _ in sets}
            for z in range(k):
                pz = []
                for m in mk:
                    sg = m.s(rule); n = len(sg)
                    u = int(rng.integers(252, max(253, n - 252)))
                    pz.append(m.pnl(np.roll(sg, u), lo=lo))
                for sname, gs in sets:
                    nl[sname].append(stab(portfolio(mk, pz, gs), *LONG))
            for r in rows[-2:]:
                v = np.array(nl[r["市場"]])
                r["ずらし平均"] = float(np.nanmean(v)); r["ずらし95%"] = float(np.nanpercentile(v, 95))
                r["本物の順位%"] = float((v < r["安定度_長い"]).mean() * 100); r["ずらし数"] = len(v)
            print(rname, "買いだけ" if lo else "売り買い", [round(x["安定度_長い"], 2) for x in rows[-2:]],
                  "ずらし95%", [round(x["ずらし95%"], 2) for x in rows[-2:]], flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/rules.csv", index=False)
    pd.to_pickle(months, f"{OUT}/months.pkl")


def markets():
    """市場ごとのトレンドの成績（費用込み・費用なし）"""
    mk = load_mkts(); rows = []
    for rule in ["mix", "ts252", "ma50_200", "dc100"]:
        for lo in (False, True):
            for m in mk:
                r = dict(決まり=RNAME[rule], 向き="買いだけ" if lo else "売り買い", 記号=m.sym, 名前=META[m.sym][1], 種類=m.grp)
                for lab, kw in [("費用込み", {}), ("費用なし", dict(cm=0, swm=0))]:
                    x = m.pnl(m.s(rule), lo=lo, **kw)
                    mm = x.groupby(x.index.to_period("M")).sum()
                    mm = mm[mm.index >= mm[mm != 0].index.min()] if (mm != 0).any() else mm
                    r[lab] = stab(mm); r[lab + "_2021-2026"] = stab(mm, "2021-01", "2026-11")
                rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/markets.csv", index=False)
    v = d[d["向き"] == "売り買い"].pivot_table(index="名前", columns="決まり", values="費用込み", sort=False).round(2)
    print(v.to_string())
    print("プラスの市場の数（費用込み・売り買い）:", (d[d["向き"] == "売り買い"].groupby("決まり")["費用込み"].apply(lambda x: f"{(x > 0).sum()}/{len(x)}")).to_dict())
    print("プラスの市場の数（費用なし・売り買い）:", (d[d["向き"] == "売り買い"].groupby("決まり")["費用なし"].apply(lambda x: f"{(x > 0).sum()}/{len(x)}")).to_dict())


# ---------------------------------------------------------------- 月末・月初（株価指数）
def tom_inc(m, a, b, shift=0):
    mo = m.idx.to_period("M")
    ps = pd.Series(1, index=m.idx).groupby(mo).cumsum().values
    n = pd.Series(1, index=m.idx).groupby(mo).transform("sum").values
    pe = n - ps + 1
    inc = (pe <= a) | (ps <= b)
    inc[:1] = False
    if shift:
        inc = np.roll(inc, shift)
    return inc


def tom_pnl(m, inc, cm=1.0, swm=1.0, tgt=0.01):
    start = inc & ~np.r_[False, inc[:-1]]
    blk = np.cumsum(start)
    q = tgt / np.r_[np.nan, m.vol[:-1]]                   # 前の日の引けで決める
    qn = pd.Series(np.where(start, q, np.nan)).groupby(blk).transform("first").values
    e = np.where(inc, qn, 0.0)
    e[np.isnan(e)] = 0.0
    end = inc & ~np.r_[inc[1:], False]
    cost = (np.where(start, e, 0) + np.where(end, e, 0)) * m.cost / 2 * cm
    sw = e * m.sl * swm * np.nan_to_num(m.days) / 365.0
    out = e * np.nan_to_num(m.r) - cost - sw
    out[np.isnan(m.vol)] = np.nan
    return pd.Series(out, index=m.idx)


def tom(nnull="200"):
    nnull = int(nnull)
    mk = [m for m in load_mkts() if m.grp == G_IX]
    rng = np.random.default_rng(zlib.crc32(b"mkt_tom"))
    rows, months = [], {}
    for a in range(4):
        for b in range(1, 6):
            for lab, kw in [("費用込み", {}), ("費用なし", dict(cm=0, swm=0))]:
                pn = [tom_pnl(m, tom_inc(m, a, b), **kw) for m in mk]
                pm = portfolio(mk, pn)
                months[(a, b, lab)] = pm
                r = dict(月末の日数=a, 月初の日数=b, 費用=lab, 安定度_長い=stab(pm, *LONG), 年の平均=float(pm[pm.index >= pd.Period(LONG[0])].mean() * 12),
                         前半=stab(pm, *FRONT), 後半=stab(pm, *BACK), **{f"{x[:4]}-{y[:4]}": stab(pm, x, y) for x, y in PERIODS},
                         **{"2000-2004": stab(pm, "2000-01", "2004-12")})
                rows.append(r)
    # ずらし：月の中ほどへ動かす（主の形 1・3 と、全部の形の平均で比べる）
    nl = []
    for z in range(nnull):
        k = int(rng.integers(5, 16))
        pn = [tom_pnl(m, tom_inc(m, 1, 3, shift=k)) for m in mk]
        nl.append(stab(portfolio(mk, pn), *LONG))
    nl = np.array(nl)
    d = pd.DataFrame(rows)
    main = d[(d.月末の日数 == 1) & (d.月初の日数 == 3) & (d.費用 == "費用込み")].iloc[0]
    print("主の形（月末1日＋月初3日）", round(main.安定度_長い, 2), "ずらし平均", round(nl.mean(), 2), "95%", round(np.percentile(nl, 95), 2),
          "順位", round((nl < main.安定度_長い).mean() * 100, 1))
    d.to_csv(f"{OUT}/tom.csv", index=False); np.save(f"{OUT}/tom_null.npy", nl); pd.to_pickle(months, f"{OUT}/tom_months.pkl")
    print(d[d.費用 == "費用込み"].drop(columns=["費用"]).round(2).to_string(index=False))
    # 毎日持つ形（買い持ち）との比べ
    pn = [tom_pnl(m, np.r_[False, np.ones(len(m.idx) - 1, bool)]) for m in mk]
    pm = portfolio(mk, pn); print("毎日持つ（スワップ込み）", round(stab(pm, *LONG), 2), "前半", round(stab(pm, *FRONT), 2), "後半", round(stab(pm, *BACK), 2))


# ---------------------------------------------------------------- 12個・4時間足のブレイク系に足した時
WS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def bases():
    sys.path.insert(0, TOOLS)
    import v3_breadth
    p12 = v3_breadth.pf12_monthly()
    dm = pd.read_csv(os.path.join(RES, "chart_methods", "deep_months.csv"), index_col=0)
    dm.index = pd.PeriodIndex(dm.index, freq="M")
    return {"12個": p12, "4時間足のブレイク系（5つのまとめ）": dm.iloc[:, -1]}, dm.columns[-1]


def addon(base, x):
    idx = base.index[(base.index >= pd.Period(FRONT[0])) & (base.index <= pd.Period(BACK[1]))]
    b, x = base.reindex(idx).fillna(0.0), x.reindex(idx).fillna(0.0)
    x = x / x.std() * b.std()                                  # 同じ大きさ（月ごとの振れ幅をそろえる）
    f, k = idx <= pd.Period(FRONT[1]), idx >= pd.Period(BACK[0])
    s0f, s0b = stab(b[f]), stab(b[k])
    bw, bs = 0.0, s0f
    for w in WS:
        v = stab((b + w * x)[f])
        if v > bs:
            bw, bs = w, v
    return dict(相関=float(np.corrcoef(b, x)[0, 1]), 同じ大きさで足す=stab(b + x), 足す前=stab(b), 前半で選んだ割合=bw,
                後半の変化=(stab((b + bw * x)[k]) - s0b) if bw else 0.0)


def combo():
    B, last = bases()
    print("4時間足のまとめの列:", last)
    mo = pd.read_pickle(f"{OUT}/months.pkl"); tm = pd.read_pickle(f"{OUT}/tom_months.pkl")
    cands = {"トレンド：勢い1・3・12か月（全部）": mo[("mix", False, "全部")],
             "トレンド：勢い1・3・12か月（仮想通貨なし）": mo[("mix", False, "仮想通貨なし")],
             "トレンド：勢い12か月（仮想通貨なし）": mo[("ts252", False, "仮想通貨なし")],
             "トレンド：平均の交差50/200（仮想通貨なし）": mo[("ma50_200", False, "仮想通貨なし")],
             "月末・月初：月末1日＋月初3日": tm[(1, 3, "費用込み")], "月末・月初：月初1日だけ": tm[(0, 1, "費用込み")]}
    rows = []
    for bn, b in B.items():
        for cn, x in cands.items():
            rows.append(dict(足す先=bn, 足すもの=cn, **addon(b, x)))
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/combo.csv", index=False)
    print(d.round(2).to_string(index=False))


# ---------------------------------------------------------------- 4時間足のブレイク系を多くの銘柄へ
VANTAGE = ("BTC ETH SOL ALGO XRP LTC DOGE LINK BNB NEAR HYPE CRV FIL ONDO ZEC WLD SUI UNI XLM WLFI ASTER ATOM TRX BCH ADA ETC "
           "SHIB SAND NEO SUSHI SKY LRC DOT BERA NXPC BAT AVAX 1INCH IOTA WIF MMT XTZ HBAR TRUMP GRT").split()
STABLE = set("USDC FDUSD TUSD USDP DAI BUSD EUR EURI AEUR USD1 PAXG XUSD USDE BFUSD RLUSD USDS SUSD UST USTC".split())
ALT_COST = 0.002          # Vantage のアルトの往復コスト（仮定。BTC・ETH・SOL は今までどおり）


def _cl():
    sys.path.insert(0, TOOLS)
    import chart_lab as CL
    return CL


def prep_h1(CL, sym):
    z = np.load(f"{S}/cache/v3/h1/{sym}.npz")
    df = pd.DataFrame({k: z[f].astype(float) for k, f in [("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("quote_volume", "qv")]},
                      index=pd.to_datetime(z["t"], unit="ms"))
    df = df[~df.index.duplicated()].sort_index()
    df = df[df.index < pd.Timestamp(CL.END)]
    g = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "quote_volume": "sum"}).dropna()
    if len(g) < 700:
        return None
    o, h, l, c, qv = (np.ascontiguousarray(g[k].values) for k in ("open", "high", "low", "close", "quote_volume"))
    a = CL.atr(h, l, c)
    ema = pd.Series(c).ewm(span=200, adjust=False).mean().values
    t0 = g.index; t1 = t0 + pd.Timedelta("4h"); te = t1 - pd.Timedelta("1min")
    mid = ((te.year - 2017) * 12 + te.month - 1).values.astype(np.int64)
    i0 = max(int(np.searchsorted(t0.values, np.datetime64(CL.START))), 300)
    ok = a > 1e-5 * c
    return dict(o=o, h=h, l=l, c=c, qv=qv, a=a, t0=CL._days(t0), t1=CL._days(pd.DatetimeIndex(t1)), mid=mid, i0=i0,
                up=(c > ema) & ok, dn=(c < ema) & ok, ok=ok, has_pre=False, t0i=t0)


def acfg(CL, d, lib, fam, filt, stop, ex, cost, shift_by=0):
    f = lib[fam]
    sig = f["sig"] & d["ok"]
    if filt:
        sig = sig & d["up"]
    if shift_by:
        sig = np.roll(sig, shift_by); f = CL.shifted(d, f, shift_by)
    _, xt, xp = [e for e in CL.EXITS if e[0] == ex][0]
    X, RA, HB = CL.run(d, f, 1, np.ascontiguousarray(sig), dict(CL.STOPS)[stop], xt, xp, cost)
    st, mon = CL.summarize(d, X, RA, HB)
    have = np.zeros(CL.NM, bool)
    mm = np.unique(d["mid"][d["i0"]:]); have[mm[(mm >= 0) & (mm < CL.NM)]] = True
    return st, np.where(have, mon, np.nan)


def alts(nnull="30", only=""):
    nnull = int(nnull)
    CL = _cl()
    cfg = {k: v for k, v in CL.CANDS.items() if v[0] == "4h" and "前回のB" not in k}
    names = sorted(f[:-4] for f in os.listdir(f"{S}/cache/v3/h1") if f.endswith(".npz"))
    if only:
        names = [n for n in names if n in only.split(",")]
    rng = np.random.default_rng(zlib.crc32(b"mkt_alts"))
    MON, NUL, rows = {}, {}, []
    t = time.time()
    for k, sym in enumerate(names):
        if sym in STABLE:
            continue
        d = prep_h1(CL, sym)
        if d is None or (sym.endswith("B") and d["t0i"][0] >= pd.Timestamp("2026-06-01")):
            continue
        lib = CL.library(d["o"], d["h"], d["l"], d["c"], d["qv"], d["a"])
        cost = CL.COST.get(sym, ALT_COST)
        n = len(d["o"])
        for name, (tf, fam, side, filt, stop, ex) in cfg.items():
            st, mon = acfg(CL, d, lib, fam, filt, stop, ex, cost)
            _, mon2 = acfg(CL, d, lib, fam, filt, stop, ex, cost * 2)
            MON[(sym, name)], MON[(sym, name, "c2")] = mon, mon2
            rows.append(dict(sym=sym, cfg=name, vantage=sym in VANTAGE, start=str(d["t0i"][0].date()), end=str(d["t0i"][-1].date()),
                             tpy=st["tpy"], avgR=st["avgR"], PF=st["PF"], s_all=st["s_all"], s_f=st["s_f"], s_b=st["s_b"]))
            if not lib[fam]["always"] and nnull:
                NUL[(sym, name)] = np.array([acfg(CL, d, lib, fam, filt, stop, ex, cost,
                                                  shift_by=int(rng.integers(int(0.1 * n), int(0.9 * n))))[1] for _ in range(nnull)])
        if k % 20 == 0:
            print(k, sym, round(time.time() - t), "秒", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/alts_coins.csv", index=False)
    pd.to_pickle((MON, NUL, list(cfg)), f"{OUT}/alts_mon.pkl")
    print("銘柄数", len({r["sym"] for r in rows}), "Vantage", len({r["sym"] for r in rows if r["vantage"]}))


def _pm(MON, syms, name, key=None):
    A = np.array([MON[(s_, name) if key is None else (s_, name, key)] for s_ in syms if (s_, name) in MON])
    with np.errstate(all="ignore"):
        return np.nanmean(A, axis=0) * 3, A                # 3銘柄の合計と同じ大きさにそろえる


def _st(v, w):
    x = v[w[0]:w[1]]; x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * np.sqrt(12)) if len(x) > 3 and x.std() > 0 else np.nan


def alts_report():
    CL = _cl()
    MON, NUL, cfgs = pd.read_pickle(f"{OUT}/alts_mon.pkl")
    coins = pd.read_csv(f"{OUT}/alts_coins.csv")
    allc = sorted(coins.sym.unique())
    sets = {"3銘柄": ["BTC", "ETH", "SOL"], "Vantageの39銘柄": [x for x in allc if x in VANTAGE],
            "Vantage以外（上場廃止を含む）": [x for x in allc if x not in VANTAGE], "全部": allc}
    rows, series = [], {}
    for sn, syms in sets.items():
        avg = []
        for name in cfgs + ["4つの平均"]:
            if name == "4つの平均":
                pm = np.nanmean(np.array(avg), axis=0); pm2 = np.nanmean(np.array(avg2), axis=0); A = None
            else:
                pm, A = _pm(MON, syms, name); pm2, _ = _pm(MON, syms, name, "c2")
                avg.append(pm) if name == cfgs[0] else avg.append(pm)
                avg2 = (avg2 if name != cfgs[0] else []) + [pm2]
            x = pm[CL.W_ALL[0]:CL.W_ALL[1]]; eq = np.nancumsum(x)
            r = dict(銘柄=sn, 数=len(syms), 決まり=name, 安定度=_st(pm, CL.W_ALL), 前半=_st(pm, CL.W_F), 後半=_st(pm, CL.W_B),
                     年=float(np.nanmean(x) * 12), 落ち込み=float((np.maximum.accumulate(eq) - eq).max()), コスト2倍=_st(pm2, CL.W_ALL))
            if A is not None:
                sa = coins[(coins.cfg == name) & coins.sym.isin(syms)].s_all
                r["プラスの銘柄"] = f"{(sa > 0).sum()}/{sa.notna().sum()}"
                ks = [s_ for s_ in syms if (s_, name) in NUL]
                if ks:
                    Z = np.array([NUL[(s_, name)] for s_ in ks])              # 銘柄×回×月
                    with np.errstate(all="ignore"):
                        nz = [_st(np.nanmean(Z[:, z, :], axis=0) * 3, CL.W_ALL) for z in range(Z.shape[1])]
                    r["ずらし平均"] = float(np.nanmean(nz)); r["ずらし最大"] = float(np.nanmax(nz))
            rows.append(r); series[(sn, name)] = pm
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/alts_sets.csv", index=False)
    pd.to_pickle(series, f"{OUT}/alts_series.pkl")
    pd.set_option("display.width", 250)
    print(d.round(2).to_string(index=False))
    # 12個・3銘柄のまとめに足した時
    B, _ = bases()
    mi = pd.period_range("2017-01", periods=CL.NM, freq="M")
    out = []
    for sn in ["3銘柄", "Vantageの39銘柄", "Vantage以外（上場廃止を含む）"]:
        x = pd.Series(series[(sn, "4つの平均")], index=mi)
        out.append(dict(足す先="12個", 足すもの=sn + "の4つの平均", **addon(B["12個"], x)))
    b3 = pd.Series(series[("3銘柄", "4つの平均")], index=mi)
    for sn in ["Vantageの39銘柄", "Vantage以外（上場廃止を含む）"]:
        x = pd.Series(series[(sn, "4つの平均")], index=mi)
        out.append(dict(足す先="3銘柄の4つの平均", 足すもの=sn + "の4つの平均", **addon(b3, x)))
    o = pd.DataFrame(out); o.to_csv(f"{OUT}/alts_addon.csv", index=False); print(o.round(2).to_string(index=False))


def alts_top():
    """前半（2021〜2023）の売買代金だけで上位を選び、広げると良くなるか（成績は見ずに選ぶ）"""
    CL = _cl()
    MON, NUL, cfgs = pd.read_pickle(f"{OUT}/alts_mon.pkl")
    qv = {}
    for sym in VANTAGE:
        pth = f"{S}/cache/v3/h1/{sym}.npz"
        if os.path.exists(pth) and (sym, cfgs[0]) in MON:
            z = np.load(pth); t = pd.to_datetime(z["t"], unit="ms")
            m = (t >= "2021-01-01") & (t < "2024-01-01")
            qv[sym] = float(np.nansum(z["qv"][m])) / 3
    rank = sorted(qv, key=lambda k: -qv[k])
    print("前半の売買代金の順:", rank[:20])
    B, _ = bases(); mi = pd.period_range("2017-01", periods=CL.NM, freq="M")
    b3 = None; rows = []
    for N in (3, 5, 10, 20, len(rank)):
        syms = rank[:N]
        avg = [np.nanmean(np.array([MON[(x, c)] for x in syms]), axis=0) * 3 for c in cfgs]
        pm = np.nanmean(np.array(avg), axis=0)
        x = pd.Series(pm, index=mi)
        if N == 3:
            b3 = x
        r = dict(上位=N, 銘柄=" ".join(syms[:10]) + (" …" if N > 10 else ""), 安定度=_st(pm, CL.W_ALL), 前半=_st(pm, CL.W_F), 後半=_st(pm, CL.W_B))
        a12 = addon(B["12個"], x); r.update({"12個と相関": a12["相関"], "12個に足す後半の変化": a12["後半の変化"]})
        rows.append(r)
    d = pd.DataFrame(rows); d.to_csv(f"{OUT}/alts_top.csv", index=False)
    print(d.round(2).to_string(index=False))


def alts_daily(CL, syms, cfgs):
    """4つのブレイクの平均を、銘柄を同じ重みで（3銘柄の合計と同じ大きさ）毎日の損益にする"""
    per = {c: {} for c in cfgs}; span = {}; ntr = 0
    for sym in syms:
        d = prep_h1(CL, sym)
        lib = CL.library(d["o"], d["h"], d["l"], d["c"], d["qv"], d["a"])
        cost = CL.COST.get(sym, ALT_COST)
        t0 = pd.to_datetime(d["t0"][d["i0"]] * 86400, unit="s").normalize()
        span[sym] = (t0, pd.to_datetime(d["t1"][-1] * 86400, unit="s").normalize())
        for name in cfgs:
            tf, fam, side, filt, stop, ex = CL.CANDS[name]
            f = lib[fam]; sig = f["sig"] & d["ok"]
            if filt:
                sig = sig & d["up"]
            _, xt, xp = [e for e in CL.EXITS if e[0] == ex][0]
            X, RA, HB = CL.run(d, f, 1, np.ascontiguousarray(sig), dict(CL.STOPS)[stop], xt, xp, cost)
            t = (pd.to_datetime(d["t1"][X] * 86400, unit="s") - pd.Timedelta("1min")).normalize()
            per[name][sym] = pd.Series(RA * 0.5, index=t).groupby(level=0).sum()
            ntr += int(((t >= "2021-01-01") & (t < "2026-11-28")).sum())
    days = pd.date_range("2021-01-01", "2026-11-27", freq="D")
    act = pd.DataFrame({k: (days >= a) & (days <= b) for k, (a, b) in span.items()}, index=days)
    out = []
    for name in cfgs:
        df = pd.DataFrame({k: v.reindex(days, fill_value=0.0) for k, v in per[name].items()})
        out.append(df.sum(axis=1) / act.sum(axis=1).replace(0, np.nan) * 3)
    return (sum(out) / len(out)).fillna(0.0), ntr / ((days[-1] - days[0]).days / 365.25) / len(cfgs)


def record_rows():
    sys.path.insert(0, TOOLS)
    from registry import metrics_row, record
    grp, pid = "ほかの市場と銘柄の広げ方", "OM"
    R = pd.read_csv(f"{OUT}/rules.csv"); T = pd.read_csv(f"{OUT}/tom.csv"); C = pd.read_csv(f"{OUT}/combo.csv")
    A = pd.read_csv(f"{OUT}/alts_sets.csv"); AT = pd.read_csv(f"{OUT}/alts_top.csv"); AA = pd.read_csv(f"{OUT}/alts_addon.csv")
    mk = load_mkts()
    cost_o = "Vantage CFD を想定（往復：為替0.02〜0.03%・株価指数0.03〜0.05%・金0.03%・ほかの商品0.06〜0.2%。スワップは売り買いとも年4%、為替は年1.5%。仮想通貨は今までどおり）"
    def scale10(dl):
        m = dl.groupby(dl.index.to_period("M")).sum()
        m = m[(m.index >= pd.Period(LONG[0])) & (m.index <= pd.Period(LONG[1]))]
        return 0.10 / (m.std() * np.sqrt(12)) * 100
    for rule, sname, label in [("mix", "仮想通貨なし", "金・株価指数・為替の29市場"), ("ma50_200", "仮想通貨なし", "金・株価指数・為替の29市場"),
                               ("mix", "全部", "仮想通貨を含む32市場")]:
        pn = [m.pnl(m.s(rule)) for m in mk]
        gs = None if sname == "全部" else [G_ME, G_IX, G_FX]
        dl = portfolio(mk, pn, gs, daily=True)
        dl = dl[(dl.index >= "2005-01-01") & (dl.index <= "2026-11-27")]
        dl = dl * scale10(dl)
        r = R[(R.rule == rule) & (R["向き"] == "売り買い") & (R["市場"] == sname)].iloc[0]
        gross = stab(portfolio(mk, [m.pnl(m.s(rule), cm=0, swm=0) for m in mk], gs), *LONG)
        cm = C[C["足すもの"].str.contains(RNAME[rule]) & C["足すもの"].str.contains("全部" if sname == "全部" else "仮想通貨なし") & (C["足す先"] == "12個")]
        memo = (f"週1回、市場ごとに値動きで量を決めて見直す（1日遅れで約定）。費用を引く前の安定度{gross:.2f}。入りをずらした形の平均{r['ずらし平均']:.2f}・95%点{r['ずらし95%']:.2f}"
                f"（本物は{r['本物の順位%']:.0f}%の位置）。時期ごと：" + "・".join(f"{c} {r[c]:.2f}" for c in ["2005-2010", "2011-2016", "2017-2020", "2021-2023", "2024-2026"]) + "。"
                + (f"12個との相関{cm.iloc[0]['相関']:+.2f}、前半で選ぶと足さない（割合0）。" if len(cm) else ""))
        record(グループ=grp, 計画ID=pid, 名前=f"トレンド：{RNAME[rule]}（{label}・売り買い）", 銘柄=label, 時間足="日足",
               コストの前提=cost_o, **{"1回の量": "市場ごとに値動きで量を決め、種類ごとに同じ重み。全体の値動きが年10%になる大きさ"}, メモ=memo, **metrics_row(dl))
    tm = [m for m in mk if m.grp == G_IX]
    dl = portfolio(tm, [tom_pnl(m, tom_inc(m, 1, 3)) for m in tm], daily=True)
    dl = dl[(dl.index >= "2005-01-01") & (dl.index <= "2026-11-27")]; dl = dl * scale10(dl)
    t = T[(T["月末の日数"] == 1) & (T["月初の日数"] == 3) & (T["費用"] == "費用込み")].iloc[0]
    nl = np.load(f"{OUT}/tom_null.npy")
    tb = T[T["費用"] == "費用込み"]
    record(グループ=grp, 計画ID=pid, 名前="月末・月初：月末1日＋月初3日だけ買う（株価指数11）", 銘柄="米国4・日経平均・欧州5・香港・豪州", 時間足="日足",
           コストの前提=cost_o, **{"1回の量": "指数ごとに値動きで量を決め、同じ重み。全体の値動きが年10%になる大きさ"},
           メモ=f"月の中ほどへずらした200通りの平均{nl.mean():.2f}・95%点{np.percentile(nl, 95):.2f}（本物は{(nl < t['安定度_長い']).mean() * 100:.0f}%の位置）。"
                f"2000〜2004は{t['2000-2004']:.2f}・2005〜2010は{t['2005-2010']:.2f}で効いていたが、後半（2024〜2026）は{t['後半']:.2f}。"
                f"月末0〜3日×月初1〜5日の20通りのうち、後半がプラスは{(tb['後半'] > 0).sum()}通り。", **metrics_row(dl, 12 * len(tm)))
    CL = _cl()
    cfgs = [k for k, v in CL.CANDS.items() if v[0] == "4h" and "前回のB" not in k]
    coins = pd.read_csv(f"{OUT}/alts_coins.csv"); allc = sorted(coins.sym.unique())
    vant = [x for x in allc if x in VANTAGE]; other = [x for x in allc if x not in VANTAGE]
    top = AT[AT["上位"] == 10].iloc[0]["銘柄"].split()
    cost_a = "Vantage CFD を想定（往復 BTC・ETH 0.05%・SOL 0.10%・ほかのアルト0.20%、買いスワップ年30%を持った時間で日割り、売り0%）"
    for label, syms, sn in [("Vantageの39銘柄", vant, "Vantageの39銘柄"), ("Vantage以外の180銘柄（上場廃止を含む）", other, "Vantage以外（上場廃止を含む）"),
                            ("前半の売買代金の上位10銘柄（Vantage）", top, None)]:
        dl, tpy = alts_daily(CL, syms, cfgs)
        if sn:
            a = A[(A["銘柄"] == sn)]; av = a[a["決まり"] == "4つの平均"].iloc[0]
            nk = a[a["ずらし平均"].notna()]
            memo = (f"4つ（ドンチャン55・ドンチャン20・ケルトナー・一目）を1/4ずつ。プラスの銘柄は{'・'.join(a['プラスの銘柄'].dropna())}。"
                    f"ケルトナーと一目は、入りをずらした30通りの平均{nk['ずらし平均'].min():.2f}〜{nk['ずらし平均'].max():.2f}・最大{nk['ずらし最大'].max():.2f}に対し本物{nk['安定度'].min():.2f}〜{nk['安定度'].max():.2f}。"
                    f"コスト2倍で{av['コスト2倍']:.2f}。")
            ad = AA[AA["足すもの"].str.startswith(sn)]
            memo += "".join(f"{x['足す先']}に足すと：相関{x['相関']:+.2f}・同じ大きさで{x['足す前']:.2f}→{x['同じ大きさで足す']:.2f}。" for _, x in ad.iterrows())
        else:
            tr = AT[AT["上位"] == 10].iloc[0]
            memo = (f"前半（2021〜2023）の売買代金だけで選んだ（成績は見ていない）。上位3・5・10・20・39の安定度は"
                    + "・".join(f"{v:.2f}" for v in AT["安定度"]) + f"。BTC・ETH・SOL の3銘柄（1.34）を超えない。12個に足すと後半は{tr['12個に足す後半の変化']:+.2f}。")
        record(グループ=grp, 計画ID=pid, 名前=f"4時間足のブレイク系4つの平均（{label}）", 銘柄=label, 時間足="4時間足", コストの前提=cost_a,
               **{"1回の量": "銘柄を同じ重みで、3銘柄の合計（1銘柄ごとにATR1本分＝資金の0.5%）と同じ大きさ"}, メモ=memo, **metrics_row(dl, tpy))
        print(label, metrics_row(dl, tpy)["安定度"], flush=True)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
