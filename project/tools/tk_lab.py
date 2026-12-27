"""第258部。立会外分売（朝の取引の前の、割引の売り出し）を、手元の株価で1件ずつ数え直す。
使い方: python3 -I -W ignore project/tools/tk_lab.py <銘柄ごとの値段の置き場（code.npz）>
読むもの: research/off_hours_sale/raw_<年>.txt（検索で読んだ一覧）
書くもの: research/off_hours_sale/ の list.csv（照らし終えた一覧）・lost.csv（手元に株価がない行）・years.csv・ways.csv・groups.csv・lines.csv・
        with_gone.csv（後から足した確かめ：上場をやめた会社も、一覧に載っている始値で入れた数）・chance.csv（当たる割合ごとの1年の円）"""
import csv, datetime as dt, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "research", "off_hours_sale")
E0 = dt.date(1970, 1, 1)
TICK_T = [3000, 5000, 30000, 50000, 300000]
TICK_W = [1, 5, 10, 50, 100, 500]


def tick(p):
    return TICK_W[int(np.searchsorted(TICK_T, p, side="left"))]


BOOK = {}


def book(folder, code):
    """当時の円に戻した始値・高値・安値・終値・出来高"""
    if code not in BOOK:
        p = os.path.join(folder, f"{code}.npz")
        if not os.path.exists(p):
            BOOK[code] = None
        else:
            z = np.load(p)
            t, v, f = z["t"], z["v"], np.ones(len(z["t"]))
            for d, r in z["p"]:
                f[t < d] *= r
            BOOK[code] = dict(t=t, o=np.round(v[0] * f, 1), h=np.round(v[1] * f, 1), l=np.round(v[2] * f, 1),
                              c=np.round(v[3] * f, 1), v=v[4] / f, at={int(x): i for i, x in enumerate(t)})
    return BOOK[code]


def raw():
    for p in sorted(glob.glob(os.path.join(OUT, "raw_*.txt"))):
        for s in open(p, encoding="utf-8"):
            if s.startswith("#") or not s.strip():
                continue
            y, md, code, pc, price, o = s.split()
            m, d = map(int, md.split("/"))
            yield int(y), m, d, code, float(pc), float(price), (float(o) if o != "-" else np.nan)


def prev(B, i):
    k = i - 1
    while k >= 0 and not (B["v"][k] > 0 and B["c"][k] > 0):
        k -= 1
    return k


def place(B, y, m, d, pc, o):
    """書いてある日に前の日の終値が合えばそれ、合わなければ前後5営業日と前後2年の同じころから探す"""
    try:
        day = (dt.date(y, m, d) - E0).days
    except ValueError:
        return None, "日付がない"
    i = B["at"].get(day)
    if i is not None and i > 0 and abs(B["c"][prev(B, i)] - pc) <= .6:
        return i, "そのまま"
    best = None
    for yy in (y, y - 1, y + 1, y - 2, y + 2):
        try:
            c0 = (dt.date(yy, m, d) - E0).days
        except ValueError:
            continue
        j = int(np.searchsorted(B["t"], c0))
        for k in sorted(range(max(1, j - 5), min(len(B["t"]), j + 6)), key=lambda k: abs(int(B["t"][k]) - c0)):
            q = prev(B, k)
            if q >= 0 and abs(B["c"][q] - pc) <= .6 and (np.isnan(o) or abs(B["o"][k] - o) <= .6):
                best = (k, "日を直した" if yy == y else "年を直した")
                break
        if best:
            return best
    return (i, "終値が合わない") if i is not None and i > 0 else (None, "その日の値段がない")


def table(path, head, rows):
    with open(os.path.join(OUT, path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)


def stat(x):
    x = np.asarray(x, float)
    return x.mean(), x.mean() / (x.std(ddof=1) / len(x) ** .5) if len(x) > 1 else np.nan


def with_gone(use, lost):
    """後から足した確かめ（判定は変えない）：手元に株価がない会社も、一覧の始値のまま入れる"""
    a = [(r["day"].year, r["o"] / r["price"] - 1, 100 * (r["o"] - r["price"]), 100 * r["price"]) for r in use]
    b = [(y, o / p - 1, 100 * (o - p), 100 * p) for y, _, _, _, p, o, _ in lost if np.isfinite(o)]
    out = []
    for name, x in [("手元の株価で数えた", a), ("手元に株価がない会社（一覧の始値）", b), ("両方", a + b), ("両方・28万円以内だけ", [r for r in a + b if r[3] <= 280000])] + [(str(y), [r for r in a + b if r[0] == y]) for y in range(2019, 2027)]:
        v = np.array([r[1] for r in x])
        m, t = stat(v)
        out.append([name, len(x), f"{100*m:.2f}", f"{t:.1f}", f"{100*np.mean(v < -1e-9):.1f}", f"{100*v.min():.1f}", int(round(np.mean([r[2] for r in x])))])
        print(out[-1])
    table("with_gone.csv", ["範囲", "件", "寄りで売る%", "t", "負け%", "いちばん悪い%", "100株の円"], out)
    year = np.mean([sum(r[2] for r in a + b if r[0] == y and r[3] <= 280000) for y in (2024, 2025, 2026)])
    ch = [(who, p, int(round(year * p / 100))) for who, p in (("全部当たったら", 100), ("SBI 証券（126回で1回）", .8), ("楽天証券（137回で8回）", 5.8), ("マネックス証券（145回で16回）", 11.0), ("松井証券（152回で24回）", 15.8))]
    table("chance.csv", ["証券会社（2022年の1家族の記録）", "当たる割合%", "1年の円（2024〜26年の平均、28万円以内の件だけ、100株ずつ）"], ch)
    for c in ch:
        print(c)


def main(folder):
    seen, rows, lost = set(), [], []
    for y, m, d, code, pc, price, o in raw():
        B = book(folder, code)
        if B is None:
            lost.append((y, f"{m}/{d}", code, pc, price, o, "手元に株価がない（上場をやめた会社など）"))
            continue
        i, how = place(B, y, m, d, pc, o)
        if i is None:
            lost.append((y, f"{m}/{d}", code, pc, price, o, how))
            continue
        day = E0 + dt.timedelta(int(B["t"][i]))
        if (code, day) in seen:
            continue
        seen.add((code, day))
        q = prev(B, i)
        off = 1 - price / pc
        ok = how != "終値が合わない" and .005 <= off <= .11
        v20 = np.mean(B["v"][max(0, i - 20):i]) if i > 0 else np.nan
        rows.append(dict(day=day, code=code, pc=pc, own_pc=B["c"][q], price=price, off=off, o=B["o"][i], h=B["h"][i], l=B["l"][i],
                         c=B["c"][i], listed=o, vol=B["v"][i], v20=v20, how=how, ok=ok, i=i))
    rows.sort(key=lambda r: (r["day"], r["code"]))
    head = ["実施日", "銘柄", "前の日の終値（一覧）", "前の日の終値（手元）", "売り出しの値段", "割引%", "始値", "高値", "安値", "引け", "始値（一覧）", "その日の出来高÷前20日", "寄りで売る%", "引けで売る%", "照らし方", "数えたか"]
    table("list.csv", head, [[r["day"], r["code"], f"{r['pc']:g}", f"{r['own_pc']:g}", f"{r['price']:g}", f"{100*r['off']:.2f}", f"{r['o']:g}", f"{r['h']:g}", f"{r['l']:g}", f"{r['c']:g}",
                             "" if np.isnan(r["listed"]) else f"{r['listed']:g}", f"{r['vol']/r['v20']:.1f}" if r["v20"] > 0 else "", f"{100*(r['o']/r['price']-1):.2f}", f"{100*(r['c']/r['price']-1):.2f}", r["how"], "○" if r["ok"] else "×"] for r in rows])
    table("lost.csv", ["年", "月日", "銘柄", "前の日の終値", "売り出しの値段", "始値（一覧）", "わけ"], [[*r[:3], f"{r[3]:g}", f"{r[4]:g}", "" if np.isnan(r[5]) else f"{r[5]:g}", r[6]] for r in lost])
    n = len(rows)
    same = sum(r["how"] == "そのまま" for r in rows)
    print(f"読んだ行 {n + len(lost)}（手元に株価なし {len(lost)}）、照らせた {n}、そのまま合った {same}（{100*same/n:.1f}%）")
    for w in ("日を直した", "年を直した", "終値が合わない"):
        k = [r for r in rows if r["how"] == w]
        print(" ", w, len(k), [(str(r["day"]), r["code"], r["pc"], r["own_pc"]) for r in k][:12])
    li = [r for r in rows if r["ok"] and np.isfinite(r["listed"])]
    print("  一覧の始値と手元の始値：1円も違わず", sum(abs(r["o"] - r["listed"]) <= .6 for r in li), "/", len(li), [(str(r["day"]), r["code"], r["listed"], r["o"]) for r in li if abs(r["o"] - r["listed"]) > .6][:12])
    use = [r for r in rows if r["ok"] and r["o"] > 0]
    ways = {"寄りで売る": lambda r: r["o"] / r["price"] - 1, "寄りで売る（1ティック不利）": lambda r: (r["o"] - tick(r["o"])) / r["price"] - 1,
            "引けで売る": lambda r: r["c"] / r["price"] - 1, "寄りと前の日の終値": lambda r: r["o"] / r["own_pc"] - 1}
    wr = []
    for k, f in ways.items():
        x = np.array([f(r) for r in use])
        a, t = stat(x)
        wr.append([k, len(x), f"{100*a:.3f}", f"{t:.1f}", f"{100*np.median(x):.2f}", f"{100*np.mean(x > 1e-9):.1f}", f"{100*np.mean(x < -1e-9):.1f}", f"{100*x.min():.2f}", f"{100*np.percentile(x, 5):.2f}", f"{100*x.max():.2f}"])
        print(wr[-1])
    table("ways.csv", ["売り方", "件", "1件の平均%", "t", "真ん中%", "勝ち%", "負け%", "いちばん悪い%", "悪い5%", "いちばん良い%"], wr)
    yr, bad = [], 0
    for y in range(2019, 2027):
        u = [r for r in use if r["day"].year == y]
        x, z = np.array([ways["寄りで売る"](r) for r in u]), np.array([ways["寄りで売る（1ティック不利）"](r) for r in u])
        yen = np.array([100 * (r["o"] - r["price"]) for r in u])
        cl = np.array([ways["引けで売る"](r) for r in u])
        yr.append([y, len(u), int((yen > .5).sum()), int((yen < -.5).sum()), int((abs(yen) <= .5).sum()), f"{100*x.mean():.2f}", f"{100*z.mean():.2f}", f"{100*cl.mean():.2f}", f"{100*x.min():.2f}", int(round(yen.sum())), f"{100*np.mean([r['off'] for r in u]):.2f}", f"{100*np.mean([r['o']/r['own_pc']-1 for r in u]):.2f}"])
        print(yr[-1])
    table("years.csv", ["年", "件", "勝ち", "負け", "分け", "寄りで売る%", "1ティック不利%", "引けで売る%", "いちばん悪い%", "全部100株の円", "割引の平均%", "寄りは前の日の終値から%"], yr)
    gr = []
    X = np.array([ways["寄りで売る"](r) for r in use])
    def cut(name, key, edges, fmt):
        v = np.array([key(r) for r in use])
        for a, b in zip(edges[:-1], edges[1:]):
            m = (v >= a) & (v < b)
            if m.sum() > 1:
                p, t = stat(X[m])
                gr.append([name, fmt(a, b), int(m.sum()), f"{100*p:.2f}", f"{t:.1f}", f"{100*np.mean(X[m] < -1e-9):.0f}", f"{100*X[m].min():.1f}", int(round(np.mean([100 * (r['o'] - r['price']) for r, k in zip(use, m) if k])))])
    cut("割引", lambda r: 100 * r["off"], [0, 2.3, 2.8, 3.2, 3.8, 20], lambda a, b: f"{a}〜{b}%")
    cut("100株の代金", lambda r: r["price"] / 100, [0, 5, 10, 20, 28, 1e9], lambda a, b: f"{a}〜{b}万円" if b < 1e8 else f"{a}万円〜")
    cut("その日の出来高÷前20日", lambda r: r["vol"] / r["v20"] if r["v20"] > 0 else 0, [0, 3, 10, 30, 100, 1e9], lambda a, b: f"{a}〜{b}倍" if b < 1e8 else f"{a}倍〜")
    cut("曜日", lambda r: r["day"].weekday(), [0, 1, 2, 3, 4, 5], lambda a, b: "月火水木金"[a])
    table("groups.csv", ["分け方", "範囲", "件", "寄りで売る%", "t", "負け%", "いちばん悪い%", "100株の円"], gr)
    for g in gr:
        print(g)
    with_gone(use, lost)
    a, t = stat(X)
    z = np.array([ways["寄りで売る（1ティック不利）"](r) for r in use])
    cheap = np.mean([r["price"] * 100 <= 280000 for r in use])
    lines = [("一覧の正しさ（そのまま合う・95%以上）", 100 * same / n, same / n >= .95),
             ("寄りで売る（平均+1.0%以上・t5以上・どの年もプラス）", 100 * a, a >= .01 and t >= 5 and all(float(r[5]) > 0 for r in yr)),
             ("1ティック不利（平均+0.5%以上・どの年もプラス）", 100 * z.mean(), z.mean() >= .005 and all(float(r[6]) > 0 for r in yr)),
             ("負け方（負け20%以下・最悪が-10%より浅い）", 100 * np.mean(X < -1e-9), np.mean(X < -1e-9) <= .2 and X.min() > -.1),
             ("お金（28万円以内が90%以上）", 100 * cheap, cheap >= .9)]
    table("lines.csv", ["線", "数字", "○×"], [[k, f"{v:.2f}", "○" if ok else "×"] for k, v, ok in lines])
    for k, v, ok in lines:
        print("○" if ok else "×", k, f"{v:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
