"""
일목 후행스팬 종목 선별기 (국내 KR / 해외 US 겸용)

필수 조건 (일봉, 일목 9·26·52)
  1. 종가 > 현재 구름대 상단
  2. 종가 > 16~41봉 전의 모든 고가 및 구름대 상단
  3. 종가 > VWMA100, VWMA100 > 10봉 전 VWMA100
  4. SMA50 > SMA200  또는  SMA50 이 5거래일 연속 상승
  5. 종가와 SMA50 의 이격도 15% 이내
보조 필터 (앱 화면에서 켜고 끔)
  6. 26봉 앞 구름이 양운이거나, 음운이면서 두께가 줄어드는 중

환경변수 MARKET=KR 또는 US 로 시장을 고른다.
결과: screener_result/web/index.html
"""

import html
import json
import os
import re
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# ───────── 설정 (여기만 바꾸면 됨) ─────────
MARKET = os.environ.get("MARKET", "KR").upper()
SHIFT = 25             # 선행/후행 이동 봉 수 (차트와 1봉 어긋나면 26)
FREE_NEAR = 16         # 후행스팬 자유공간: 가까운 쪽 (n봉 전)
FREE_FAR = 41          # 후행스팬 자유공간: 먼 쪽 (n봉 전)
VWMA_N = 100
VWMA_LOOKBACK = 10     # VWMA 상승 비교 기준 (n봉 전)
SMA50_RISE_DAYS = 5
MAX_GAP = 0.15         # 50일선 이격도 한도
THIN_LOOKBACK = 5      # 음운 수축 판정: n봉 전 두께와 비교
US_MIN_MARCAP = 2_000_000_000   # 해외: 시가총액 하한 (달러)
US_WATCHLIST = (       # 해외: 시총과 무관하게 항상 검사
    "NVDA AMD MU INTC QCOM TSM EL GOOGL AAPL AVGO MSFT AMZN META LRCX SNDK SOXL "
    "DELL APLD ADBE PLTR U IBM CSCO XOM NEE CEG ALB SPCX PL RKLB ASTS GE CAT DE "
    "BOTZ ROBO MSTR TSLA IONQ ANT NKE DPZ MCD MNST DIS CPNG MRNA PFE JNJ NTRA "
    "ABBV ISRG LLY GS BX WMT TMUS T"
).split()
INCLUDE_PREFERRED = False   # 국내: 우선주 포함 여부
CHART_DAYS = 120
WORKERS = 6
# ─────────────────────────────────────────

if MARKET not in ("KR", "US"):
    sys.exit("MARKET 은 KR 또는 US 여야 합니다.")

KR = MARKET == "KR"
TZ = timezone(timedelta(hours=9)) if KR else ZoneInfo("America/New_York")
CLOSE_TIME = (15, 40) if KR else (16, 15)   # 이 시각 전의 당일 봉은 미완성
TITLE = "국내 종목선별" if KR else "해외 종목선별"
OUT = Path("screener_result")
MIN_BARS = FREE_FAR + SHIFT + 52            # 조건 2 판정에 필요한 최소 봉 수

KR_LISTING = ("https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/"
              "master/data/listing/krx/{}.csv")
US_LISTING = ("https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/"
              "main/{0}/{0}_full_tickers.json")
LAST_ERROR = []


def number(df, col):
    if col not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    return pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="coerce")


# ───────── 종목 목록 ─────────
def load_kr_universe():
    listing, fallback, error = None, None, None
    for back in range(30):
        day = (datetime.now(TZ) - timedelta(days=back)).strftime("%Y-%m-%d")
        try:
            df = pd.read_csv(KR_LISTING.format(day), dtype={"Code": str})
        except Exception as e:
            error = e
            continue
        if number(df, "Marcap").notna().mean() > 0.5:
            listing = (df, day)
            break
        if fallback is None and number(df, "Stocks").notna().any():
            fallback = (df, day)
    if not (listing or fallback):
        sys.exit(f"종목 목록을 받지 못했습니다: {error}")
    df, day = listing or fallback
    df["Code"] = df["Code"].astype(str).str.zfill(6)
    df["Marcap"] = number(df, "Marcap")
    df["Stocks"] = number(df, "Stocks")
    df = df[~df["Market"].astype(str).str.upper().str.contains("KONEX")]
    if not INCLUDE_PREFERRED:
        df = df[df["Code"].str.endswith("0")]
    df = df[["Code", "Name", "Market", "Marcap", "Stocks"]].reset_index(drop=True)
    return df, f"종목 목록 기준: {day} · 코스피+코스닥 전체"


def us_rows(records, market):
    """보통주(ADR 포함)만 남기고 시총 하한 적용."""
    skip = re.compile(r"Preferred|Notes\b|Debentures|Warrants?\b|\bRights?\b|Equity Unit", re.I)
    rows = []
    for r in records:
        symbol = r["symbol"].strip().replace("/", "-").replace(".", "-")
        cap = float(r.get("marketCap") or 0)
        watched = symbol in US_WATCHLIST
        if "^" in symbol or (not watched and (cap < US_MIN_MARCAP or skip.search(r["name"]))):
            continue
        name = re.split(r" (?:Common|Class [A-Z]|Ordinary|American Depositary|Capital Stock)", r["name"])[0]
        rows.append({"Code": symbol, "Name": name.strip(), "Market": market, "Marcap": cap or np.nan})
    return rows


def load_us_universe():
    rows = []
    for ex in ("nasdaq", "nyse", "amex"):
        try:
            records = pd.read_json(US_LISTING.format(ex)).fillna("").to_dict("records")
        except Exception as e:
            sys.exit(f"{ex} 종목 목록을 받지 못했습니다: {e}")
        rows += us_rows(records, ex.upper())
    have = {r["Code"] for r in rows}
    rows += [{"Code": s, "Name": s, "Market": "ETF", "Marcap": np.nan}
             for s in US_WATCHLIST if s not in have]   # ETF 등 목록에 없는 관심종목
    note = f"시총 {US_MIN_MARCAP / 1e9:,.0f}B$ 이상 보통주·ADR + 관심종목"
    return pd.DataFrame(rows).drop_duplicates("Code").reset_index(drop=True), note


# ───────── 시세 ─────────
def drop_unfinished_bar(df):
    now = datetime.now(TZ)
    if len(df) and df.index[-1].date() == now.date() and (now.hour, now.minute) < CLOSE_TIME:
        return df.iloc[:-1]
    return df


def fetch_kr(code, start):
    import FinanceDataReader as fdr
    for attempt in range(3):
        try:
            df = fdr.DataReader(f"NAVER:{code}", start)
            if df is not None and len(df):
                return df
        except Exception as e:
            LAST_ERROR[:] = [repr(e)[:300]]
        time.sleep(1 + attempt)
    return None


def download_kr(codes, start):
    prices = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        jobs = {pool.submit(fetch_kr, c, start): c for c in codes}
        for i, job in enumerate(as_completed(jobs), 1):
            df = job.result()
            if df is not None:
                prices[jobs[job]] = df
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    return prices


def download_us(codes, start):
    import yfinance as yf
    prices, todo = {}, list(codes)
    for attempt in range(3):            # 실패분은 쉬었다가 다시 받음
        for i in range(0, len(todo), 80):
            batch = todo[i:i + 80]
            try:
                data = yf.download(batch, start=start, auto_adjust=False, actions=False,
                                   group_by="ticker", progress=False, threads=WORKERS)
                for code in batch:
                    if code in data.columns.get_level_values(0):
                        d = data[code].dropna(subset=["Open", "High", "Low", "Close"])
                        if len(d):
                            prices[code] = d
            except Exception as e:
                LAST_ERROR[:] = [repr(e)[:300]]
            print(f"  {min(i + 80, len(todo))}/{len(todo)}", flush=True)
            time.sleep(1)
        todo = [c for c in todo if c not in prices]
        if not todo:
            break
        time.sleep(30 * (attempt + 1))
    return prices


def align_dates(prices):
    """대다수 종목이 가진 마지막 거래일을 기준일로 삼는다.
    일부 종목에만 새 날짜가 붙어도 나머지가 통째로 제외되지 않게 함."""
    if not KR:      # 해외: 거래량이 비어 있는 끝부분 봉은 미완성 자료로 보고 제거
        cleaned = {}
        for c, d in prices.items():
            valid = np.flatnonzero((d["Volume"] > 0).to_numpy())
            if len(valid):
                cleaned[c] = d.iloc[:valid[-1] + 1]
        prices = cleaned
    counts = pd.Series([d.index[-1] for d in prices.values()]).value_counts()
    base = counts.index[0]
    spread = " / ".join(f"{day:%m-%d} {n}종목" for day, n in counts.head(3).items())
    print(f"마지막 시세 날짜 분포: {spread}")
    prices = {c: d[d.index <= base] for c, d in prices.items()}
    return {c: d for c, d in prices.items() if len(d)}, base, spread


# ───────── 지표와 조건 ─────────
def mid(df, n):
    return (df["High"].rolling(n).max() + df["Low"].rolling(n).min()) / 2


def evaluate(df):
    """지표 계산 + 날짜별 조건 충족 여부. 미래 데이터는 쓰지 않는다."""
    df = df[(df["Close"] > 0) & (df["High"] > 0) & (df["Low"] > 0)].copy()
    raw_a = (mid(df, 9) + mid(df, 26)) / 2
    raw_b = mid(df, 52)
    df["SpanA"] = raw_a.shift(SHIFT)
    df["SpanB"] = raw_b.shift(SHIFT)
    df["CloudTop"] = np.maximum(df["SpanA"], df["SpanB"])
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    vol_sum = df["Volume"].rolling(VWMA_N).sum()
    df["VWMA"] = (df["Close"] * df["Volume"]).rolling(VWMA_N).sum() / vol_sum.where(vol_sum > 0)

    width = FREE_FAR - FREE_NEAR + 1
    free_high = df["High"].shift(FREE_NEAR).rolling(width).max()
    free_cloud = df["CloudTop"].shift(FREE_NEAR).rolling(width).max()
    df["Resist"] = np.maximum(free_high, free_cloud)
    df["Gap"] = df["Close"] / df["SMA50"] - 1

    c1 = df["Close"] > df["CloudTop"]
    c2 = (df["Close"] > free_high) & (df["Close"] > free_cloud)
    c3 = (df["Close"] > df["VWMA"]) & (df["VWMA"] > df["VWMA"].shift(VWMA_LOOKBACK))
    rising = (df["SMA50"].diff() > 0).astype(int).rolling(SMA50_RISE_DAYS).sum() == SMA50_RISE_DAYS
    c4 = (df["SMA50"] > df["SMA200"]) | rising
    c5 = df["Gap"].abs() <= MAX_GAP
    df["OK"] = c1 & c2 & c3 & c4 & c5

    # 보조 필터: 오늘 계산한 선행스팬(= 앞쪽에 그려질 구름)
    thick = (raw_a - raw_b).abs()
    bull = raw_a > raw_b
    shrinking = (~bull) & (raw_a.shift(THIN_LOOKBACK) <= raw_b.shift(THIN_LOOKBACK)) \
        & (thick < thick.shift(THIN_LOOKBACK))
    df["Future"] = np.select([bull, shrinking], ["양운", "음운 수축"], "음운 확대·전환")
    df["GoldenCross"] = df["SMA50"] > df["SMA200"]
    return df


def streak(flags):
    count = 0
    for v in reversed(flags.tolist()):
        if not v:
            break
        count += 1
    return count


# ───────── 화면 ─────────
def chart(df, w=320, h=130):
    d = df.tail(CHART_DAYS)
    values = d[["Close", "SMA50", "SMA200", "VWMA", "SpanA", "SpanB"]]
    lo, hi = np.nanmin(values.values), np.nanmax(values.values)
    span = (hi - lo) or 1
    step = w / max(len(d) - 1, 1)
    x = lambda i: i * step
    y = lambda v: h - 4 - (v - lo) / span * (h - 8)
    parts = []
    last = len(d) - 1
    if last >= FREE_FAR:          # 후행스팬 검사 구간과 현재 종가선
        left, right = x(last - FREE_FAR), x(last - FREE_NEAR)
        parts.append(f'<rect class="zone" x="{left:.1f}" y="0" width="{right - left:.1f}" height="{h}"/>')
        level = y(d["Close"].iloc[-1])
        parts.append(f'<line class="lv" x1="{left:.1f}" x2="{w}" y1="{level:.1f}" y2="{level:.1f}"/>')
    top, bottom = [], []
    for i, (a, b) in enumerate(zip(d["SpanA"], d["SpanB"])):
        if pd.notna(a) and pd.notna(b):
            top.append(f"{x(i):.1f},{y(a):.1f}")
            bottom.append(f"{x(i):.1f},{y(b):.1f}")
    parts.append(f'<polygon class="cloud" points="{" ".join(top + bottom[::-1])}"/>')
    for col, cls in (("Close", "c"), ("SMA50", "s50"), ("VWMA", "vw"), ("SMA200", "s200")):
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(d[col]) if pd.notna(v))
        parts.append(f'<polyline class="{cls}" points="{pts}"/>')
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none">{"".join(parts)}</svg>'


def card(r):
    cls = "up" if r["change"] > 0 else "down" if r["change"] < 0 else ""
    badge = '<span class="new">신규</span>' if r["days"] == 1 else ""
    name = html.escape(str(r["name"]))
    code = html.escape(r["code"])
    cap = r["marcap"]
    if KR:
        url = f"https://finance.naver.com/item/main.naver?code={code}"
        price = f"{r['close']:,.0f}원"
        cap_text = f"{cap / 1e12:,.1f}조" if cap > 0 else "시총 -"
    else:
        url = f"https://www.tradingview.com/chart/?symbol={code}"
        price = f"${r['close']:,.2f}"
        cap_text = f"{cap / 1e9:,.1f}B$" if cap > 0 else "시총 -"
    return (
        f'<a class="card" href="{url}" target="_blank" data-name="{name} {code}" data-days="{r["days"]}" '
        f'data-marcap="{cap if cap > 0 else 0}" data-gap="{r["gap"]}" data-change="{r["change"]}" '
        f'data-future="{0 if r["future"] == "음운 확대·전환" else 1}">'
        f'<div class="row"><span class="name">{name}{badge}</span>'
        f'<span class="{cls}">{price} {r["change"]:+.2f}%</span></div>'
        f'<div class="row sub"><span>{code} · {r["market"]} · {cap_text}</span><span>{r["days"]}일째</span></div>'
        f'<div class="row sub"><span>이격 {r["gap"]:+.1f}% · 저항 대비 +{r["room"]:.1f}%</span>'
        f'<span>미래 {r["future"]} · {"50>200" if r["golden"] else "50↑"}</span></div>'
        f'{r["chart"]}</a>'
    )


PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__ __DATE__</title>
<meta name="theme-color" content="#0f1115">
<link rel="manifest" href="manifest.webmanifest">
<link rel="icon" href="icon-192.png">
<style>
:root{--bg:#f5f6f8;--card:#fff;--fg:#16181d;--sub:#6b7280;--line:#e5e7eb}
@media(prefers-color-scheme:dark){:root{--bg:#0f1115;--card:#181b21;--fg:#e8eaed;--sub:#9aa0aa;--line:#2a2e37}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font-family:system-ui,"Malgun Gothic",sans-serif}
h1{font-size:20px;margin:0 0 4px}.sub{color:var(--sub);font-size:12px;margin:2px 0}
.bar{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0;align-items:center}
input,select{padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);font-size:14px}
#grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(280px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;text-decoration:none;color:inherit}
.row{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.name{font-weight:700}.up{color:#e5383b}.down{color:#2f6fed}
.new{background:#e5383b;color:#fff;border-radius:4px;font-size:11px;padding:1px 5px;margin-left:4px}
svg{width:100%;height:130px;margin-top:8px}
polyline{fill:none;stroke-width:1.2;vector-effect:non-scaling-stroke}
.c{stroke:var(--fg)}.s50{stroke:#10b981}.vw{stroke:#f59e0b}.s200{stroke:#8b5cf6;stroke-width:2}
.cloud{fill:#60a5fa;opacity:.22}.zone{fill:#f59e0b;opacity:.1}
.lv{stroke:#e5383b;stroke-width:1;stroke-dasharray:4 3;vector-effect:non-scaling-stroke}
.key b{margin-right:8px;font-weight:600}
</style></head><body>
<h1>__TITLE__ <span id="count">__COUNT__</span>개</h1>
<p class="sub">기준일 __DATE__ · 검사 __CHECKED__종목 · 신규 __NEW__개</p>
<p class="sub">제외: 수신 실패 __FAILED__ · 거래정지/오래된 시세 __HALTED__ · 상장기간 부족 __SHORT__</p>
<p class="sub">__NOTE__</p>
<p class="sub key"><b>━ 종가</b><b style="color:#10b981">━ 50일</b><b style="color:#f59e0b">━ 거가중100</b><b style="color:#8b5cf6">━ 200일</b><b style="color:#60a5fa">■ 구름</b><b>음영=후행 검사구간</b></p>
<div class="bar">
<input id="q" placeholder="종목명·코드 검색">
<select id="sort">
<option value="days">최근 진입순</option>
<option value="marcap">시가총액순</option>
<option value="gap">이격도 작은순</option>
<option value="change">등락률순</option>
</select>
<select id="cap">__CAPS__</select>
<label class="sub"><input type="checkbox" id="only"> 신규만</label>
<label class="sub"><input type="checkbox" id="future"> 미래구름 필터</label>
</div>
<div id="grid">__CARDS__</div>
<script>
const $=id=>document.getElementById(id),grid=$('grid'),q=$('q'),sort=$('sort'),cap=$('cap'),only=$('only'),future=$('future');
function render(){
  const k=sort.value,desc=(k==='marcap'||k==='change'),cards=[...grid.children];
  cards.sort((a,b)=>desc?b.dataset[k]-a.dataset[k]:a.dataset[k]-b.dataset[k]);
  let n=0;
  cards.forEach(c=>{
    const show=c.dataset.name.toLowerCase().includes(q.value.toLowerCase())
      &&(!only.checked||c.dataset.days==='1')
      &&(!future.checked||c.dataset.future==='1')
      &&Number(c.dataset.marcap)>=Number(cap.value);
    c.style.display=show?'':'none'; if(show)n++;
    grid.appendChild(c);
  });
  $('count').textContent=n;
}
[q,sort,cap,only,future].forEach(e=>e.addEventListener('input',render));
render();
const loaded=Date.now();
document.addEventListener('visibilitychange',()=>{
  if(!document.hidden&&Date.now()-loaded>600000) location.reload();
});
</script></body></html>"""


def make_icon(size):
    """앱 아이콘(PNG). 국내=빨강, 해외=파랑 선."""
    def height(points, x):
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if x0 <= x <= x1:
                return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
        return None

    main = (229, 56, 59) if KR else (47, 111, 237)
    lines = [([(.20, .60), (.38, .46), (.52, .54), (.80, .26)], main, .045),
             ([(.20, .74), (.50, .66), (.80, .50)], (139, 92, 246), .032)]
    raw = bytearray()
    for j in range(size):
        raw.append(0)
        for i in range(size):
            x, y, color = i / size, j / size, (15, 17, 21)
            for points, rgb, thick in lines:
                h = height(points, x)
                if h is not None and abs(y - h) < thick:
                    color = rgb
            raw.extend(color)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def save(rows, stats):
    if KR:
        caps = [(0, "시총 전체"), (3e11, "3천억 이상"), (1e12, "1조 이상")]
    else:
        caps = [(0, "시총 전체"), (1e10, "10B$ 이상"), (1e11, "100B$ 이상")]
    values = {
        "TITLE": TITLE, "COUNT": len(rows), "NEW": sum(r["days"] == 1 for r in rows),
        "CAPS": "".join(f'<option value="{v:.0f}">{t}</option>' for v, t in caps),
        **{k.upper(): v for k, v in stats.items()},
    }
    page = PAGE
    for k, v in values.items():
        page = page.replace(f"__{k}__", str(v))
    page = page.replace("__CARDS__", "".join(card(r) for r in rows))

    web = OUT / "web"
    web.mkdir(parents=True, exist_ok=True)
    (web / "index.html").write_text(page, encoding="utf-8")
    icons = []
    for size in (192, 512):
        (web / f"icon-{size}.png").write_bytes(make_icon(size))
        icons.append({"src": f"icon-{size}.png", "sizes": f"{size}x{size}",
                      "type": "image/png", "purpose": "any"})
    manifest = {"name": TITLE, "short_name": TITLE, "id": "./", "start_url": "./", "scope": "./",
                "display": "standalone", "background_color": "#0f1115",
                "theme_color": "#0f1115", "icons": icons}
    (web / "manifest.webmanifest").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def screen():
    universe, note = load_kr_universe() if KR else load_us_universe()
    start = (datetime.now(TZ) - timedelta(days=600)).strftime("%Y-%m-%d")
    download = download_kr if KR else download_us
    probe = "005930" if KR else "AAPL"
    if not download([probe], start):
        sys.exit(f"시세 서버 접속 실패: {LAST_ERROR}")
    print(f"{MARKET} {len(universe)}종목 일봉 수집 중...")
    prices = download(universe["Code"].tolist(), start)
    prices = {c: drop_unfinished_bar(d) for c, d in prices.items()}
    prices = {c: d for c, d in prices.items() if len(d)}
    failed = len(universe) - len(prices)
    # 절반 가까이 못 받았으면 잘못된 결과를 올리지 않고 중단
    if failed > len(universe) * 0.3:
        sys.exit(f"수신 실패가 너무 많습니다 ({failed}/{len(universe)}): {LAST_ERROR}")
    prices, base_date, spread = align_dates(prices)
    note += f" · 수신 날짜 분포: {spread}"

    rows, halted, short, checked = [], 0, 0, 0
    for u in universe.itertuples():
        if u.Code not in prices:
            continue
        raw = prices[u.Code]
        if raw.index[-1] < base_date or raw["Volume"].iloc[-1] == 0:
            halted += 1
            continue
        df = evaluate(raw)
        if len(df) < MIN_BARS:
            short += 1
            continue
        checked += 1
        if not df["OK"].iloc[-1]:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]
        cap = u.Marcap
        if KR and not cap > 0:
            cap = last["Close"] * u.Stocks
        rows.append({
            "code": u.Code, "name": u.Name, "market": u.Market, "marcap": cap,
            "close": last["Close"], "change": (last["Close"] / prev["Close"] - 1) * 100,
            "gap": last["Gap"] * 100, "room": (last["Close"] / last["Resist"] - 1) * 100,
            "future": last["Future"], "golden": bool(last["GoldenCross"]),
            "days": streak(df["OK"]), "chart": chart(df),
        })
    rows.sort(key=lambda r: (r["days"], -np.nan_to_num(r["marcap"])))
    stats = {"date": base_date.strftime("%Y-%m-%d"), "checked": checked, "failed": failed,
             "halted": halted, "short": short, "note": note}
    return rows, stats


if __name__ == "__main__":
    rows, stats = screen()
    save(rows, stats)
    table = pd.DataFrame(rows).drop(columns="chart", errors="ignore")
    table.to_csv(OUT / f"{stats['date']}.csv", index=False, encoding="utf-8-sig")
    print(f"기준일 {stats['date']}: {len(rows)}종목 선별")
