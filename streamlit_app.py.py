# streamlit_stock_dashboard_rev13.py
# -------------------------------------------------------------
# ✅ Streamlit Stock Dashboard — Rev.13 (Full Dark fix applied)
# - Rev11 기반, 개별 차트 다크톤 완전 적용 (paper_bgcolor/plot_bgcolor/font/grid)
# - Webull 봉/거래량 색상, 휴장일 숨김, 시그널, 스크리너 등 기존 기능 유지
# -------------------------------------------------------------

import os
import io
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import time as tm
import datetime as dt
from datetime import time as dtime
import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
from plotly.subplots import make_subplots
import plotly.graph_objects as go

# ---------------------- 페이지/스타일 ----------------------
st.set_page_config(page_title="주식 대시보드 Rev13", layout="wide", page_icon="📈")

# 완전 다크톤 CSS 적용
st.markdown(
    """
    <style>
    .stApp { background-color: #000000; color: #FFFFFF; }
    section[data-testid="stSidebar"] { background-color: #0b0b0b !important; color: #FFFFFF; }
    div[data-testid="stMetric"] { background: #111111; border-radius: 12px; padding: 8px; color: #FFFFFF; }
    div.block-container { padding-top: 1rem; background-color: #000000; color: #FFFFFF; }
    .stMarkdown, .stText, .stSelectbox, .stSlider, .stTextInput { color: #FFFFFF !important; }
    button[kind="primary"], .stButton>button { background-color:#26A69A !important; color:#000 !important; border-radius:10px; }
    .stDataFrame, .stTable { background-color: #111111 !important; color: #FFFFFF !important; }
    .stDownloadButton button { background-color:#26A69A !important; color:#000 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------- 상수/팔레트 ----------------------
COLOR_UP = "#26A69A"
COLOR_DN = "#EF5350"
PLOTLY_TEMPLATE = "plotly_dark"

# ---------------------- 상태 기본값 ----------------------
st.session_state.setdefault("watchlist", ["AAPL","MSFT","TSLA"])
st.session_state.setdefault("selected_ticker", st.session_state.watchlist[0])
st.session_state.setdefault("tf", "1D")

# 지표/차트 옵션
st.session_state.setdefault("cci_limit", -100)
st.session_state.setdefault("stoch_oversold", 20)
st.session_state.setdefault("obv_signal_len", 10)
st.session_state.setdefault("hide_premarket", True)
st.session_state.setdefault("ma_list", [20, 60, 120])
st.session_state.setdefault("ema_list", [20])
st.session_state.setdefault("marker_size", 9)
st.session_state.setdefault("marker_colors", {
    "macd": "#FFD54F",
    "stoch": "#90CAF9",
    "cci": "#CE93D8",
    "obv": "#A5D6A7",
    "div_bear": "#EF5350",
    "div_bull": "#26A69A"
})

# ---------------------- 유틸 ----------------------
@st.cache_data(show_spinner=False)
def yf_download_smart(ticker: str, *, tf: str, start: dt.date | None = None, end: dt.date | None = None) -> pd.DataFrame:
    tf = tf.upper()
    try:
        if tf == "1MIN":
            df = yf.download(ticker, period="5d", interval="1m", progress=False, group_by="column", auto_adjust=True)
            return _standardize_columns(df, ticker)
        s = start or (dt.date.today() - dt.timedelta(days=365 * 15))
        e = end or dt.date.today()
        df = yf.download(ticker, start=s, end=e, progress=False, group_by="column", auto_adjust=True)
        return _standardize_columns(df, ticker)
    except Exception as e:
        st.warning(f"데이터 로드 오류: {e}")
        return pd.DataFrame()


def _standardize_columns(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        try:
            if ticker in df.columns.get_level_values(-1):
                df = df.xs(ticker, axis=1, level=-1)
            else:
                df.columns = ["_".join([str(x) for x in col if x is not None]) for col in df.columns]
        except Exception:
            df.columns = ["_".join([str(x) for x in col if x is not None]) for col in df.columns]
    mapping = {}
    for c in df.columns:
        key = str(c).lower()
        if "open" in key: mapping[c] = "Open"
        elif "high" in key: mapping[c] = "High"
        elif "low" in key: mapping[c] = "Low"
        elif "close" in key and "adj" not in key: mapping[c] = "Close"
        elif "adj close" in key: mapping[c] = "Adj Close"
        elif "volume" in key: mapping[c] = "Volume"
    df = df.rename(columns=mapping)
    df.index = pd.to_datetime(df.index)
    if "Volume" in df.columns:
        df = df[df["Volume"].notna() & (df["Volume"] > 0)]
    return df.sort_index()

@st.cache_data(show_spinner=False)
def add_indicators(df: pd.DataFrame, ema_list=None, ma_list=None) -> pd.DataFrame:
    if df.empty or "Close" not in df:
        return df
    out = df.copy()
    price = out["Close"]

    def sma(s, n): return s.rolling(n).mean()
    def ema(s, n): return s.ewm(span=n, adjust=False).mean()
    def rsi(s, n=14):
        d = s.diff(); up = d.clip(lower=0); dn = -d.clip(upper=0)
        ru = up.ewm(alpha=1 / n, adjust=False).mean(); rd = dn.ewm(alpha=1 / n, adjust=False).mean()
        rs = ru / rd
        return 100 - (100 / (1 + rs))

    out["RSI14"] = rsi(price, 14)
    macd_line = ema(price, 12) - ema(price, 26)
    out["MACD"], out["MACD_SIGNAL"] = macd_line, ema(macd_line, 9)
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]

    mid = sma(price, 20); std = price.rolling(20).std()
    out["BB_UP"], out["BB_DN"] = mid + 2 * std, mid - 2 * std

    tp = (out["High"] + out["Low"] + out["Close"]) / 3
    cci_ma = tp.rolling(20).mean()
    cci_md = (tp - cci_ma).abs().rolling(20).mean()
    out["CCI20"] = (tp - cci_ma) / (0.015 * cci_md)

    low14 = out["Low"].rolling(14).min(); high14 = out["High"].rolling(14).max()
    out["%K"] = (100 * (out["Close"] - low14) / (high14 - low14)).clip(lower=0, upper=100)
    out["%D"] = out["%K"].rolling(3).mean()

    obv = (np.sign(out["Close"].diff().fillna(0)) * out["Volume"]).fillna(0)
    out["OBV"] = obv.cumsum()

    ema_list = (ema_list or [])
    ma_list = (ma_list or [])
    for n in sorted(set(ema_list)):
        out[f"EMA{n}"] = ema(price, n)
    for n in sorted(set(ma_list)):
        out[f"SMA{n}"] = sma(price, n)

    out["VOL20"] = out["Volume"].rolling(20).mean()
    return out

@st.cache_data(show_spinner=False)
def load_index_snapshot(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            df = yf.download(t, period="5d", interval="1d", progress=False, auto_adjust=True)
            df = _standardize_columns(df, t)
            if len(df) >= 2:
                last = df.iloc[-1]; prev = df.iloc[-2]
                close = float(last["Close"]); pct = (close / float(prev["Close"]) - 1) * 100
                rows.append({"Ticker": t, "Close": close, "Pct": pct})
        except Exception:
            rows.append({"Ticker": t, "Close": np.nan, "Pct": np.nan})
    return pd.DataFrame(rows)

@st.cache_data(show_spinner=False)
def fetch_fundamentals(ticker: str, bucket: int) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.get_info() if hasattr(t, "get_info") else getattr(t, "info", {})
        return {
            "industry": info.get("industry"),
            "sector": info.get("sector"),
            "P/E": info.get("trailingPE") or info.get("regularMarketPE"),
            "P/B": info.get("priceToBook"),
            "PEG": info.get("pegRatio"),
            "EV/EBITDA": info.get("enterpriseToEbitda") or info.get("evToEbitda"),
            "ROE": info.get("returnOnEquity"),
            "D/E": info.get("debtToEquity"),
            "FCF": info.get("freeCashflow") or info.get("freeCashFlow"),
            "매출 성장률": info.get("revenueGrowth"),
            "이익 성장률": info.get("earningsGrowth"),
            "_bucket": bucket,
        }
    except Exception:
        return {"_bucket": bucket}

@st.cache_data(show_spinner=False)
def fetch_short_insider(ticker: str, bucket: int) -> dict:
    try:
        t = yf.Ticker(ticker)
        info = t.get_info() if hasattr(t, "get_info") else getattr(t, "info", {})
        avg10 = info.get("averageDailyVolume10Day") or info.get("averageDailyVolume3Month")
        shares_short = info.get("sharesShort")
        short_ratio = info.get("shortRatio")
        short_pct_float = info.get("shortPercentOfFloat")
        shares_out = info.get("sharesOutstanding")
        held_insiders = info.get("heldPercentInsiders")
        days_to_cover = short_ratio
        if days_to_cover is None and shares_short and avg10:
            try: days_to_cover = shares_short / avg10
            except Exception: days_to_cover = None
        return {
            "Short Ratio(DTC)": days_to_cover,
            "% of Float": short_pct_float,
            "Shares Short": shares_short,
            "Shares Out": shares_out,
            "Insider %": held_insiders,
            "_bucket": bucket,
        }
    except Exception:
        return {"_bucket": bucket}

@st.cache_data(show_spinner=False)
def get_index_constituents(index_name: str) -> list[str]:
    try:
        if index_name == "SP500":
            url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
            tables = pd.read_html(url)
            df = tables[0]
            tickers = df['Symbol'].astype(str).str.replace('.', '-', regex=False).tolist()
        elif index_name == "DOW30":
            url = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
            tables = pd.read_html(url)
            df = None
            for t in tables:
                if 'Symbol' in t.columns or 'Ticker symbol' in t.columns:
                    df = t; break
            if df is None: df = tables[1]
            col = 'Symbol' if 'Symbol' in df.columns else 'Ticker symbol'
            tickers = df[col].astype(str).str.replace('.', '-', regex=False).tolist()
        elif index_name == "NASDAQ100":
            url = "https://en.wikipedia.org/wiki/Nasdaq-100"
            tables = pd.read_html(url)
            df = None
            for t in tables:
                if 'Ticker' in t.columns: df = t; break
            if df is None: df = tables[1]
            tickers = df['Ticker'].astype(str).str.replace('.', '-', regex=False).tolist()
        elif index_name == "RUSSELL2000":
            url = "https://en.wikipedia.org/wiki/Russell_2000_Index"
            tables = pd.read_html(url)
            tickers = []
            for t in tables:
                for c in t.columns:
                    if 'Ticker' in str(c) or 'Symbol' in str(c):
                        tickers += t[c].astype(str).str.replace('.', '-', regex=False).tolist()
            tickers = [x for x in tickers if x and x != 'nan']
            tickers = list(dict.fromkeys(tickers))
        else:
            tickers = []
        return tickers
    except Exception:
        return []

# UI 도우미

def flag_row(passed: bool, text: str, detail: str = ""):
    color = "#12B886" if passed else "#FA5252"
    status = "✔ PASS" if passed else "✘ FAIL"
    st.markdown(
        f"<div style='border:1px solid #333;border-radius:10px;padding:6px;margin-bottom:6px;background:#111'>"
        f"<b>{text}</b> <span style='float:right;background:{color};color:white;padding:2px 8px;border-radius:8px;font-size:12px'>{status}</span>"
        + (f"<br><span style='font-size:12px;color:#AAA'>{detail}</span>" if detail else "") + "</div>",
        unsafe_allow_html=True,
    )

# ---------------------- 메인 레이아웃 ----------------------
left, right = st.columns([3, 1], gap="large")

with left:
    # 상단 KPI
    st.markdown("### 🧭 미국 주요지수 스냅샷")
    idx_map = {"다우": "^DJI", "S&P 500": "^GSPC", "나스닥": "^IXIC", "러셀2000": "^RUT"}
    idx_df = load_index_snapshot(list(idx_map.values()))
    kpi_cols = st.columns(4)
    for i, (name, tic) in enumerate(idx_map.items()):
        sub = idx_df[idx_df["Ticker"] == tic]
        if not sub.empty:
            close = sub["Close"].values[0]; pct = sub["Pct"].values[0]
            kpi_cols[i].metric(label=name, value=f"{close:,.2f}", delta=f"{pct:+.2f}%")
        else:
            kpi_cols[i].metric(label=name, value="-", delta="-")

    st.markdown("---")

    # 차트 헤더
    st.markdown("#### 📈 차트")
    top_controls1, top_controls2 = st.columns([1,1])
    with top_controls1:
        tf = st.segmented_control("기간", ["1min", "1D", "1W", "1M", "1Y", "All"], default=st.session_state.tf)
        st.session_state.tf = tf
    with top_controls2:
        with st.expander("차트 옵션", expanded=False):
            st.session_state.hide_premarket = st.checkbox("1분봉: 프리/애프터마켓 감추기 (09:30-16:00만)", value=st.session_state.hide_premarket)
            st.session_state.ma_list = st.multiselect("SMA 표시 주기", [5,10,20,50,60,100,120,200], default=st.session_state.ma_list)
            st.session_state.ema_list = st.multiselect("EMA 표시 주기", [5,10,12,20,26,50,100,200], default=st.session_state.ema_list)
            st.session_state.marker_size = st.slider("시그널 마커 크기", 6, 16, st.session_state.marker_size)
            mc = st.session_state.marker_colors
            st.write("마커 색상")
            mc["macd"] = st.color_picker("MACD GC", mc["macd"])
            mc["stoch"] = st.color_picker("Stoch GC(oversold)", mc["stoch"])
            mc["cci"] = st.color_picker("CCI 회복", mc["cci"])
            mc["obv"] = st.color_picker("OBV 매수", mc["obv"])
            mc["div_bear"] = st.color_picker("OBV Bear Div", mc["div_bear"])
            mc["div_bull"] = st.color_picker("OBV Bull Div", mc["div_bull"])
            st.session_state.marker_colors = mc

    # 데이터 로드
    raw = yf_download_smart(st.session_state.selected_ticker, tf=tf)
    if raw.empty:
        st.error("데이터가 비어 있습니다. 티커/기간을 변경해 보세요.")
        st.stop()

    # 1분봉 프리/애프터 감추기
    if tf == "1min" and st.session_state.hide_premarket and not raw.empty:
        try:
            idx = raw.index
            if getattr(idx, "tz", None) is None:
                idx_e = idx.tz_localize("America/New_York")
            else:
                idx_e = idx.tz_convert("America/New_York")
            mask = (idx_e.time >= dtime(9,30)) & (idx_e.time <= dtime(16,0))
            raw = raw.loc[mask]
        except Exception:
            mask = (raw.index.time >= dtime(9,30)) & (raw.index.time <= dtime(16,0))
            raw = raw.loc[mask]

    df = add_indicators(raw.copy(), ema_list=st.session_state.ema_list, ma_list=st.session_state.ma_list)

    # 표출 구간 슬라이싱(분봉 제외)
    if tf != "1min" and not df.empty:
        endd = df.index.max().date()
        if tf == "1D": startd = endd - dt.timedelta(days=14)
        elif tf == "1W": startd = endd - dt.timedelta(days=90)
        elif tf == "1M": startd = endd - dt.timedelta(days=180)
        elif tf == "1Y": startd = endd - dt.timedelta(days=365)
        elif tf == "All": startd = df.index.min().date()
        df = df.loc[str(startd):]

    # 주말/휴장일 rangebreaks 계산 (일봉용)
    missing_bdays = []
    if tf != "1min" and len(df) > 2:
        try:
            bdays = pd.date_range(df.index.min().normalize(), df.index.max().normalize(), freq="B")
            missing_bdays = bdays.difference(df.index.normalize())
        except Exception:
            missing_bdays = []

    # 시그널 마커 로직
    cci_limit = st.session_state.cci_limit
    stoch_oversold = st.session_state.stoch_oversold
    obv_signal_len = st.session_state.obv_signal_len

    macd_cross_pos = (df["MACD"].shift(1) <= df["MACD_SIGNAL"].shift(1)) & (df["MACD"] > df["MACD_SIGNAL"])  # MACD GC
    stoch_cross_pos = (df["%K"].shift(1) <= df["%D"].shift(1)) & (df["%K"] > df["%D"]) & (df["%K"].shift(1) < stoch_oversold) & (df["%D"].shift(1) < stoch_oversold)
    cci_recover_pos = (df["CCI20"].shift(1) < cci_limit) & (df["CCI20"] >= cci_limit)
    obv_sig = df["OBV"].rolling(obv_signal_len).mean()
    obv_buy_pos = (df["OBV"] > obv_sig) & (df["OBV"].diff(3) > 0)

    # 간단 다이버전스(최근 30봉, 2분할 비교)
    N = min(30, len(df))
    bear_div_idx, bull_div_idx = [], []
    if N >= 10:
        seg = df.tail(N)
        price_h1, price_h2 = seg["Close"].iloc[: N // 2].max(), seg["Close"].iloc[N // 2 :].max()
        obv_h1, obv_h2 = seg["OBV"].iloc[: N // 2].max(), seg["OBV"].iloc[N // 2 :].max()
        price_l1, price_l2 = seg["Close"].iloc[: N // 2].min(), seg["Close"].iloc[N // 2 :].min()
        obv_l1, obv_l2 = seg["OBV"].iloc[: N // 2].min(), seg["OBV"].iloc[N // 2 :].min()
        if (price_h2 > price_h1) and (obv_h2 <= obv_h1): bear_div_idx.append(seg.index[-1])
        if (price_l2 < price_l1) and (obv_l2 >= obv_l1): bull_div_idx.append(seg.index[-1])

    # Plotly Figure
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=[0.72, 0.28])

    # Candlestick — Webull colors
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="OHLC",
            increasing_line_color=COLOR_UP, increasing_fillcolor=COLOR_UP,
            decreasing_line_color=COLOR_DN, decreasing_fillcolor=COLOR_DN,
        ),
        row=1, col=1,
    )

    # MAs/EMAs
    for n in sorted(set(st.session_state.ma_list)):
        col = f"SMA{n}"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col, mode="lines"), row=1, col=1)
    for n in sorted(set(st.session_state.ema_list)):
        col = f"EMA{n}"
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=col, mode="lines", line=dict(dash="dot")), row=1, col=1)

    # Signal markers
    ms = st.session_state.marker_size
    mc = st.session_state.marker_colors

    def add_marker(mask, y, name, symbol, color, size):
        idxp = df.index[mask]
        if len(idxp):
            fig.add_trace(go.Scatter(x=idxp, y=y.loc[idxp], mode="markers", name=name,
                                     marker=dict(size=size, symbol=symbol, color=color)), row=1, col=1)

    add_marker(macd_cross_pos, df["Close"], "MACD GC", "triangle-up", mc["macd"], ms)
    add_marker(stoch_cross_pos, df["Close"], "Stoch GC(oversold)", "star", mc["stoch"], ms)
    add_marker(cci_recover_pos, df["Close"], f"CCI≥{st.session_state.cci_limit}", "diamond", mc["cci"], ms-1)
    add_marker(obv_buy_pos, df["Close"], f"OBV>{st.session_state.obv_signal_len}MA", "circle", mc["obv"], ms-1)
    if len(bear_div_idx):
        fig.add_trace(go.Scatter(x=bear_div_idx, y=df.loc[bear_div_idx, "Close"], mode="markers", name="OBV Bear Div",
                                 marker=dict(size=ms+1, symbol="x", color=mc["div_bear"])), row=1, col=1)
    if len(bull_div_idx):
        fig.add_trace(go.Scatter(x=bull_div_idx, y=df.loc[bull_div_idx, "Close"], mode="markers", name="OBV Bull Div",
                                 marker=dict(size=ms+1, symbol="triangle-up-dot", color=mc["div_bull"])), row=1, col=1)

    # Volume — Webull colors per bar
    vol_colors = np.where(df["Close"] >= df["Open"], COLOR_UP, COLOR_DN).tolist()
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors), row=2, col=1)

    # X axis gaps
    if tf != "1min":
        if len(missing_bdays) > 0:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(values=list(missing_bdays))])
        else:
            fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])

    # Tooltip/Crosshair (유지)
    fig.update_layout(hovermode='x unified', hoverlabel=dict(bgcolor='rgba(255,255,255,0.9)'))

    # ✅ 개별 차트 다크톤 완전 적용
    fig.update_layout(
        height=640,
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=10, b=10),
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(color="#FFFFFF"),
        xaxis=dict(showgrid=False, zeroline=False),
        yaxis=dict(showgrid=False, zeroline=False),
    )

    st.plotly_chart(fig, use_container_width=True)

    # 워치리스트
    st.markdown("#### 📚 워치리스트")
    c_add, c_input = st.columns([1, 3])
    with c_input:
        new_ticker = st.text_input("티커 추가 (예: AAPL / 005930.KS)", value="")
    with c_add:
        if st.button("추가", use_container_width=True):
            t = new_ticker.strip().upper()
            if t and t not in st.session_state.watchlist:
                st.session_state.watchlist.append(t)
                st.session_state.selected_ticker = t

    if len(st.session_state.watchlist) == 0:
        st.info("워치리스트가 비어 있습니다. 티커를 추가하세요.")
    else:
        per_row = 6
        for i in range(0, len(st.session_state.watchlist), per_row):
            row = st.columns(per_row)
            for j, t in enumerate(st.session_state.watchlist[i : i + per_row]):
                if row[j].button(t, use_container_width=True):
                    st.session_state.selected_ticker = t

    # ---------------------- 하단: 인덱스 스크리너 ----------------------
    st.markdown("---")
    st.markdown("### 🔎 인덱스 종목 스크리닝")
    idx_choice = st.selectbox("인덱스 선택", ["NASDAQ100", "DOW30", "SP500", "RUSSELL2000"], index=0)
    max_symbols = st.slider("최대 종목 수(러셀2000 등 대규모 인덱스 제약)", 50, 500, 200, step=50)
    ttl_choice = st.selectbox("펀더멘털 캐시 만료 주기", ["1시간", "6시간", "24시간", "72시간"], index=2)
    ttl_map = {"1시간": 3600, "6시간": 21600, "24시간": 86400, "72시간": 259200}
    ttl_sec = ttl_map[ttl_choice]
    bucket = int(tm.time() // ttl_sec)

    colf = st.columns([1, 1, 2])
    with colf[0]: pe_disc = st.slider("P/E 디스카운트(업계 평균 대비)", 0.5, 0.95, 0.8, 0.01)
    with colf[1]: pb_disc = st.slider("P/B 디스카운트(업계 평균 대비)", 0.5, 0.95, 0.8, 0.01)
    with colf[2]:
        roe_min = st.slider("ROE 최소(%)", 0.0, 30.0, 15.0, 0.5)
        de_max = st.slider("부채비율(D/E) 최대(%)", 0.0, 200.0, 50.0, 1.0)

    basis_col, fallback_col = st.columns([2,1])
    with basis_col:
        avg_basis = st.selectbox("평균 기준", ["Industry", "Sector"], index=0)
    with fallback_col:
        use_sector_fallback = st.checkbox("업계 평균 없음 → 섹터 평균으로 대체", value=True)

    run = st.button("스크리닝 실행", type="primary")
    if run:
        tickers = get_index_constituents(idx_choice)
        if not tickers:
            st.warning("인덱스 구성 종목을 불러오지 못했습니다. 네트워크 또는 위키 페이지 구조 변경 가능.")
        else:
            tickers = tickers[:max_symbols]
            rows = []
            prog = st.progress(0)
            for i, tic in enumerate(tickers, start=1):
                fin = fetch_fundamentals(tic, bucket)
                rows.append({
                    "Ticker": tic,
                    "Industry": fin.get("industry"),
                    "Sector": fin.get("sector"),
                    "PE": fin.get("P/E"),
                    "PB": fin.get("P/B"),
                    "ROE": fin.get("ROE"),
                    "DE": fin.get("D/E"),
                })
                if i % 5 == 0:
                    prog.progress(min(i / len(tickers), 1.0))
            prog.progress(1.0)
            data = pd.DataFrame(rows)

            def norm_de(x):
                if pd.isna(x): return np.nan
                try: return x / 100 if x > 1 else x
                except Exception: return np.nan
            data["DE_norm"] = data["DE"].apply(norm_de)

            key_primary = avg_basis
            key_fallback = "Sector" if avg_basis == "Industry" else "Industry"

            avg_primary = data.groupby(key_primary)[["PE","PB"]].mean().rename(columns={"PE":"PE_ind","PB":"PB_ind"})
            merged = data.join(avg_primary, on=key_primary)

            if use_sector_fallback:
                mask_na = merged["PE_ind"].isna() | merged["PB_ind"].isna()
                if mask_na.any():
                    avg_fb = data.groupby(key_fallback)[["PE","PB"]].mean().rename(columns={"PE":"PE_fb","PB":"PB_fb"})
                    merged = merged.join(avg_fb, on=key_fallback)
                    merged["PE_ind"] = merged["PE_ind"].fillna(merged["PE_fb"]) 
                    merged["PB_ind"] = merged["PB_ind"].fillna(merged["PB_fb"]) 
                    merged = merged.drop(columns=[c for c in ["PE_fb","PB_fb"] if c in merged.columns])

            cond = (
                (merged["PE"] <= pe_disc * merged["PE_ind"]) &
                (merged["PB"] <= pb_disc * merged["PB_ind"]) &
                (merged["ROE"] >= roe_min / 100) &
                (merged["DE_norm"] <= de_max / 100)
            )
            show_cols = ["Ticker", key_primary, key_fallback, "PE", "PE_ind", "PB", "PB_ind", "ROE", "DE_norm"]
            show_cols = [c for c in show_cols if c in merged.columns]
            result = merged.loc[cond, show_cols].sort_values([key_primary, "PE"])\
                             .rename(columns={"DE_norm": "D/E (norm)", key_primary: avg_basis, key_fallback: ("Sector" if key_fallback=="Sector" else "Industry")})

            if result.empty:
                st.info("조건에 해당하는 종목이 없습니다. (최대 종목 수/조건을 조정해 보세요)")
            else:
                st.dataframe(result, use_container_width=True)
                csv = result.to_csv(index=False).encode("utf-8-sig")
                st.download_button("CSV 다운로드", data=csv, file_name=f"screener_{idx_choice}.csv", mime="text/csv")

with right:
    st.subheader("✅ 기술적 지표 체크")

    st.session_state.cci_limit = st.slider("CCI 과매도 기준", min_value=-250, max_value=-50, value=st.session_state.cci_limit, step=5)
    st.session_state.stoch_oversold = st.slider("스토캐 과매도 기준(%K)", min_value=5, max_value=40, value=st.session_state.stoch_oversold, step=1)
    st.session_state.obv_signal_len = st.slider("OBV 신호선 기간", min_value=3, max_value=30, value=st.session_state.obv_signal_len)

    df_chk = add_indicators(yf_download_smart(st.session_state.selected_ticker, tf=st.session_state.tf), ema_list=st.session_state.ema_list, ma_list=st.session_state.ma_list)
    if df_chk.empty or len(df_chk.dropna(subset=["Close"])) < 2:
        st.info("지표 계산을 위한 데이터가 부족합니다.")
    else:
        dv = df_chk.dropna(subset=["Close"]).copy()
        latest, prev = dv.iloc[-1], dv.iloc[-2]
        flag_row(latest.RSI14 > 30, "RSI 과매도 회복", f"RSI={latest.RSI14:.1f}")
        flag_row(latest.Close >= latest.BB_DN * 1.02, "볼린저 하단 2% 이내", f"Close={latest.Close:.2f}, BB_DN={latest.BB_DN:.2f}")
        flag_row(latest.MACD > latest.MACD_SIGNAL, "MACD > Signal", f"MACD={latest.MACD:.2f}, Signal={latest.MACD_SIGNAL:.2f}")
        cci_recover = (prev.CCI20 < st.session_state.cci_limit) and (latest.CCI20 >= st.session_state.cci_limit)
        flag_row(cci_recover, f"CCI(20) 과매도({st.session_state.cci_limit})→회복", f"CCI={latest.CCI20:.1f}")
        stoch_cross = (prev["%K"] <= prev["%D"]) and (latest["%K"] > latest["%D"]) and (prev["%K"] < st.session_state.stoch_oversold and prev["%D"] < st.session_state.stoch_oversold)
        flag_row(stoch_cross, "스토캐 과매도 구간 골든크로스", f"K={latest['%K']:.1f}, D={latest['%D']:.1f}")
        stoch_exit = (prev["%K"] < st.session_state.stoch_oversold) and (latest["%K"] >= st.session_state.stoch_oversold)
        stoch_reentry = (prev["%K"] >= st.session_state.stoch_oversold) and (latest["%K"] < st.session_state.stoch_oversold)
        flag_row(stoch_exit, "스토캐 과매도 구간 이탈(회복)")
        flag_row(stoch_reentry, "스토캐 과매도 구간 재진입")
        obv_sig2 = dv["OBV"].rolling(st.session_state.obv_signal_len).mean()
        obv_buy = (latest.OBV > obv_sig2.iloc[-1]) if not np.isnan(obv_sig2.iloc[-1]) else False
        obv_buy = obv_buy and (dv.OBV.iloc[-1] > dv.OBV.iloc[-3]) if len(dv) >= 3 else obv_buy
        flag_row(obv_buy, "OBV 매수세 유입", f"OBV_SMA({st.session_state.obv_signal_len}) 기준")
        N = min(30, len(dv))
        if N >= 10:
            seg = dv.tail(N)
            price_h1, price_h2 = seg["Close"].iloc[: N // 2].max(), seg["Close"].iloc[N // 2 :].max()
            obv_h1, obv_h2 = seg["OBV"].iloc[: N // 2].max(), seg["OBV"].iloc[N // 2 :].max()
            price_l1, price_l2 = seg["Close"].iloc[: N // 2].min(), seg["Close"].iloc[N // 2 :].min()
            obv_l1, obv_l2 = seg["OBV"].iloc[: N // 2].min(), seg["OBV"].iloc[N // 2 :].min()
            flag_row((price_h2 > price_h1) and (obv_h2 <= obv_h1), "OBV 베어리시 다이버전스(가격 HH↑ vs OBV HH↓)")
            flag_row((price_l2 < price_l1) and (obv_l2 >= obv_l1), "OBV 불리시 다이버전스(가격 LL↓ vs OBV LL↑)")

    # 재무지표
    st.subheader("📊 재무지표")
    ttl_choice = st.selectbox("재무지표 캐시 만료 주기", ["1시간", "6시간", "24시간", "72시간"], index=2)
    ttl_map = {"1시간": 3600, "6시간": 21600, "24시간": 86400, "72시간": 259200}
    ttl_sec = ttl_map[ttl_choice]
    bucket = int(tm.time() // ttl_sec)

    fin = fetch_fundamentals(st.session_state.selected_ticker, bucket)
    if fin and len(fin) > 1:
        def fmt_pct(x): return f"{x*100:.1f}%" if isinstance(x, (int, float)) and not np.isnan(x) else "N/A"
        def fmt_num(x): return f"{x:,.2f}" if isinstance(x, (int, float)) and not np.isnan(x) else "N/A"
        g = st.columns(2)
        with g[0]:
            st.write("**P/E**:", fmt_num(fin.get("P/E")))
            st.write("**P/B**:", fmt_num(fin.get("P/B")))
            st.write("**PEG**:", fmt_num(fin.get("PEG")))
            st.write("**EV/EBITDA**:", fmt_num(fin.get("EV/EBITDA")))
        with g[1]:
            st.write("**ROE**:", fmt_pct(fin.get("ROE")))
            st.write("**D/E**:", fmt_num(fin.get("D/E")))
            st.write("**매출 성장률**:", fmt_pct(fin.get("매출 성장률")))
            st.write("**이익 성장률**:", fmt_pct(fin.get("이익 성장률")))
    else:
        st.info("재무지표를 불러올 수 없습니다.")

    # 공매도 & 인사이더
    st.subheader("📉 공매도 & 인사이더")
    si = fetch_short_insider(st.session_state.selected_ticker, bucket)
    def fmt_pct2(x): return f"{x*100:.2f}%" if isinstance(x, (int, float)) and not np.isnan(x) else "N/A"
    def fmt_num2(x): return f"{int(x):,}" if isinstance(x, (int, float)) and not np.isnan(x) else "N/A"
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Days to Cover(Short Ratio)**:", f"{si.get('Short Ratio(DTC)'):.2f}" if isinstance(si.get('Short Ratio(DTC)'), (int, float)) else "N/A")
        st.write("**% of Float Short**:", fmt_pct2(si.get("% of Float")))
    with c2:
        st.write("**Shares Short**:", fmt_num2(si.get("Shares Short")))
        st.write("**Insider %**:", fmt_pct2(si.get("Insider %")))
    st.caption("*데이터 가용성은 심볼/거래소에 따라 다를 수 있습니다. (Yahoo Finance & Wikipedia)")

# ---------------------- 도움말 ----------------------
st.markdown(
    """
    <details>
    <summary><b>🛠 사용 팁</b></summary>
    <ul>
      <li>봉/거래량 색상: 상승은 초록(#26A69A), 하락은 빨강(#EF5350) — Webull 스타일</li>
      <li>주말/휴장일은 축에서 숨겨 공백 없이 표시됩니다.</li>
      <li>1분봉에서 '프리/애프터 감추기'를 켜면 09:30–16:00 (미동부 기준)만 표시합니다.</li>
      <li>EMA/SMA 주기를 멀티선택으로 바꾸고, EMA는 점선으로 표시합니다.</li>
      <li>마커 색/크기를 원하는 대로 커스터마이즈하세요.</li>
      <li>스크리너: 기본 평균 기준을 Industry/ Sector 중 선택, 필요 시 섹터 평균으로 폴백합니다.</li>
    </ul>
    </details>
    """,
    unsafe_allow_html=True,
)
