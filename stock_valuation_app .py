import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PE Ratio Valuation Tool",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

.main { background-color: #0d1117; }
.stApp { background-color: #0d1117; }

.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 20px;
    text-align: center;
    margin-bottom: 12px;
}
.metric-card .label {
    color: #8b949e;
    font-size: 12px;
    letter-spacing: 1px;
    text-transform: uppercase;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-card .value {
    color: #e6edf3;
    font-size: 28px;
    font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
    margin: 6px 0;
}
.verdict-overvalued {
    background: linear-gradient(135deg, #2d1b1b, #1a0e0e);
    border: 1px solid #f85149;
    border-radius: 10px;
    padding: 20px 28px;
    color: #f85149;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 18px;
    font-weight: 600;
}
.verdict-undervalued {
    background: linear-gradient(135deg, #0d2a1a, #071a10);
    border: 1px solid #3fb950;
    border-radius: 10px;
    padding: 20px 28px;
    color: #3fb950;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 18px;
    font-weight: 600;
}
.verdict-fair {
    background: linear-gradient(135deg, #1a1a0d, #121208);
    border: 1px solid #d29922;
    border-radius: 10px;
    padding: 20px 28px;
    color: #d29922;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 18px;
    font-weight: 600;
}
.section-header {
    color: #58a6ff;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid #21262d;
    padding-bottom: 8px;
    margin-bottom: 16px;
    margin-top: 24px;
}
</style>
""", unsafe_allow_html=True)


# ── Helper functions ──────────────────────────────────────────────────────────

@st.cache_data(ttl=3600)
def load_stock_data(ticker: str):
    """Fetch stock info and historical data from Yahoo Finance with retry."""
    max_retries = 3
    for attempt in range(max_retries):
        try:
            stock = yf.Ticker(ticker)
            time.sleep(1)
            hist = stock.history(period="10y")
            time.sleep(0.5)
            info = stock.info
            financials = stock.financials
            if hist.empty:
                raise ValueError(f"No price data found for ticker '{ticker}'. Please check the symbol.")
            return info, hist, financials
        except Exception as e:
            if "Too Many Requests" in str(e) or "rate limit" in str(e).lower():
                if attempt < max_retries - 1:
                    time.sleep(5 * (attempt + 1))
                    continue
            raise e
    raise RuntimeError("Yahoo Finance rate limit reached. Please wait 1-2 minutes and try again.")


def compute_historical_pe(hist: pd.DataFrame, info: dict) -> pd.Series:
    """Estimate historical PE by dividing price by trailing EPS."""
    eps = info.get("trailingEps", None)
    if eps and eps > 0:
        # Use actual price history and assume EPS changed proportionally
        # (simplified model; in production you'd pull quarterly EPS history)
        pe_series = hist["Close"] / eps
        return pe_series
    return None


def percentile_rank(series: pd.Series, current_value: float) -> float:
    """Return what % of historical values are below current_value."""
    return (series < current_value).sum() / len(series) * 100


def dcf_valuation(eps: float, growth_rate: float, discount_rate: float, terminal_pe: float, years: int = 5) -> float:
    """Simple DDM/DCF-style intrinsic value estimate."""
    projected_eps = eps * (1 + growth_rate) ** years
    terminal_value = projected_eps * terminal_pe
    pv = terminal_value / (1 + discount_rate) ** years
    return pv


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 PE Valuation Tool")
    st.markdown("---")

    ticker_input = st.text_input("Stock Ticker", value="AAPL", max_chars=10).upper().strip()

    st.markdown("### DCF Assumptions")
    growth_rate = st.slider("EPS Growth Rate (annual)", 0.01, 0.40, 0.10, 0.01, format="%.0f%%",
                             help="Expected annual EPS growth for next 5 years")
    discount_rate = st.slider("Discount Rate (WACC)", 0.05, 0.20, 0.10, 0.01, format="%.0f%%")
    terminal_pe = st.slider("Terminal PE Multiple", 10, 40, 20, 1)

    analyze_btn = st.button("🔍 Analyze", use_container_width=True, type="primary")

    st.markdown("---")
    st.markdown("""
    <div style='color:#8b949e; font-size:12px; font-family: IBM Plex Mono, monospace;'>
    Data: Yahoo Finance<br>
    PE percentile vs own history<br>
    DCF: 5-year forward model
    </div>
    """, unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown("# PE RATIO VALUATION")
st.markdown("<div style='color:#8b949e; margin-bottom:24px;'>Quantitative stock valuation using historical PE analysis and discounted cash flow modeling</div>", unsafe_allow_html=True)

if not analyze_btn:
    st.info("👈 Enter a stock ticker in the sidebar and click **Analyze** to begin.")
    st.stop()

if analyze_btn:
    with st.spinner(f"Fetching data for **{ticker_input}**... (this may take 5-10 seconds)"):
        try:
            info, hist, financials = load_stock_data(ticker_input)
        except Exception as e:
            st.error(f"Could not load data for **{ticker_input}**: {e}")
            st.stop()

    if not info or "regularMarketPrice" not in info and "currentPrice" not in info and len(hist) == 0:
        st.error("No data found. Please check the ticker symbol.")
        st.stop()

    # ── Key metrics ──────────────────────────────────────────────────────
    current_price = info.get("currentPrice") or info.get("regularMarketPrice") or hist["Close"].iloc[-1]
    trailing_pe   = info.get("trailingPE", None)
    forward_pe    = info.get("forwardPE", None)
    trailing_eps  = info.get("trailingEps", None)
    forward_eps   = info.get("forwardEps", None)
    sector        = info.get("sector", "N/A")
    industry      = info.get("industry", "N/A")
    company_name  = info.get("longName", ticker_input)
    market_cap    = info.get("marketCap", None)
    pb_ratio      = info.get("priceToBook", None)
    ps_ratio      = info.get("priceToSalesTrailing12Months", None)

    # Historical PE series (approx)
    pe_series = compute_historical_pe(hist, info)
    pe_series_clean = pe_series.dropna().replace([np.inf, -np.inf], np.nan).dropna() if pe_series is not None else None
    pe_series_clean = pe_series_clean[pe_series_clean > 0] if pe_series_clean is not None else None

    # Percentile rank
    pct_rank = None
    if pe_series_clean is not None and trailing_pe and trailing_pe > 0:
        pct_rank = percentile_rank(pe_series_clean, trailing_pe)

    # DCF intrinsic value
    intrinsic_value = None
    if trailing_eps and trailing_eps > 0:
        intrinsic_value = dcf_valuation(trailing_eps, growth_rate, discount_rate, terminal_pe)

    # ── Company header ───────────────────────────────────────────────────
    col_h1, col_h2 = st.columns([3, 1])
    with col_h1:
        st.markdown(f"### {company_name} ({ticker_input})")
        st.markdown(f"<span style='color:#8b949e; font-size:13px;'>{sector} · {industry}</span>", unsafe_allow_html=True)
    with col_h2:
        if market_cap:
            mc_str = f"${market_cap/1e9:.1f}B" if market_cap >= 1e9 else f"${market_cap/1e6:.0f}M"
            st.markdown(f"<div class='metric-card'><div class='label'>Market Cap</div><div class='value'>{mc_str}</div></div>", unsafe_allow_html=True)

    st.markdown("---")

    # ── Key metric cards ─────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Key Valuation Metrics</div>", unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)

    def metric_card(label, value, note=""):
        val_str = f"{value:.2f}" if isinstance(value, float) else (str(value) if value else "N/A")
        return f"<div class='metric-card'><div class='label'>{label}</div><div class='value'>{val_str}</div><div style='color:#8b949e;font-size:11px;'>{note}</div></div>"

    with c1:
        st.markdown(metric_card("Current Price", f"${current_price:.2f}"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Trailing PE", trailing_pe, "ttm"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Forward PE", forward_pe, "next 12m"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Trailing EPS", f"${trailing_eps:.2f}" if trailing_eps else "N/A"), unsafe_allow_html=True)
    with c5:
        pct_str = f"{pct_rank:.0f}th pctile" if pct_rank is not None else ""
        st.markdown(metric_card("PE Percentile", f"{pct_rank:.0f}%" if pct_rank else "N/A", "vs own history"), unsafe_allow_html=True)

    # ── Valuation Verdict ─────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Valuation Verdict</div>", unsafe_allow_html=True)

    v_col1, v_col2 = st.columns(2)

    with v_col1:
        # Percentile-based verdict
        if pct_rank is not None:
            if pct_rank >= 80:
                verdict_html = f"<div class='verdict-overvalued'>⚠️ PE HISTORICALLY HIGH<br><span style='font-size:13px;font-weight:400;'>Current PE is higher than {pct_rank:.0f}% of its own history — suggests OVERVALUATION relative to norm.</span></div>"
            elif pct_rank <= 30:
                verdict_html = f"<div class='verdict-undervalued'>✅ PE HISTORICALLY LOW<br><span style='font-size:13px;font-weight:400;'>Current PE is higher than only {pct_rank:.0f}% of its own history — suggests relative UNDERVALUATION.</span></div>"
            else:
                verdict_html = f"<div class='verdict-fair'>⚖️ PE NEAR HISTORICAL NORM<br><span style='font-size:13px;font-weight:400;'>Current PE is at the {pct_rank:.0f}th percentile of its own history — appears FAIRLY VALUED.</span></div>"
            st.markdown(verdict_html, unsafe_allow_html=True)
        else:
            st.info("Not enough historical PE data to compute percentile rank.")

    with v_col2:
        # DCF verdict
        if intrinsic_value and current_price:
            upside = (intrinsic_value - current_price) / current_price * 100
            if upside < -20:
                dcf_html = f"<div class='verdict-overvalued'>📉 DCF: OVERVALUED<br><span style='font-size:13px;font-weight:400;'>Intrinsic value ~${intrinsic_value:.2f} vs price ${current_price:.2f} ({upside:.1f}% downside)</span></div>"
            elif upside > 20:
                dcf_html = f"<div class='verdict-undervalued'>📈 DCF: UNDERVALUED<br><span style='font-size:13px;font-weight:400;'>Intrinsic value ~${intrinsic_value:.2f} vs price ${current_price:.2f} (+{upside:.1f}% upside)</span></div>"
            else:
                dcf_html = f"<div class='verdict-fair'>📊 DCF: FAIRLY VALUED<br><span style='font-size:13px;font-weight:400;'>Intrinsic value ~${intrinsic_value:.2f} vs price ${current_price:.2f} ({upside:+.1f}%)</span></div>"
            st.markdown(dcf_html, unsafe_allow_html=True)
        else:
            st.info("EPS data unavailable for DCF estimate.")

    st.markdown("---")

    # ── Charts ────────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Historical PE Analysis</div>", unsafe_allow_html=True)

    chart_col1, chart_col2 = st.columns([3, 2])

    with chart_col1:
        if pe_series_clean is not None and len(pe_series_clean) > 30:
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=pe_series_clean.index,
                y=pe_series_clean.values,
                mode="lines",
                name="PE Ratio",
                line=dict(color="#58a6ff", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(88,166,255,0.08)"
            ))

            # Percentile bands
            p25 = pe_series_clean.quantile(0.25)
            p50 = pe_series_clean.quantile(0.50)
            p75 = pe_series_clean.quantile(0.75)

            for pval, label, color in [(p25, "25th pctile", "#3fb950"), (p50, "Median", "#d29922"), (p75, "75th pctile", "#f85149")]:
                fig.add_hline(y=pval, line_dash="dash", line_color=color, opacity=0.7,
                              annotation_text=f"{label}: {pval:.1f}", annotation_position="left",
                              annotation_font_color=color)

            if trailing_pe:
                fig.add_hline(y=trailing_pe, line_color="#e3b341", line_width=2,
                              annotation_text=f"Current: {trailing_pe:.1f}", annotation_position="right",
                              annotation_font_color="#e3b341")

            fig.update_layout(
                title="Historical PE Ratio (10 Years)",
                paper_bgcolor="#161b22",
                plot_bgcolor="#0d1117",
                font=dict(family="IBM Plex Mono", color="#8b949e"),
                xaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e")),
                yaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e"), title="PE Ratio"),
                legend=dict(bgcolor="#161b22", bordercolor="#30363d"),
                margin=dict(l=40, r=40, t=50, b=40),
                height=350,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Not enough data to plot historical PE.")

    with chart_col2:
        if pe_series_clean is not None and len(pe_series_clean) > 30:
            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=pe_series_clean.values,
                nbinsx=40,
                marker_color="#58a6ff",
                opacity=0.75,
                name="PE Distribution"
            ))

            if trailing_pe:
                fig2.add_vline(x=trailing_pe, line_color="#e3b341", line_width=2,
                               annotation_text=f"Now: {trailing_pe:.1f}",
                               annotation_font_color="#e3b341")

            fig2.update_layout(
                title="PE Distribution",
                paper_bgcolor="#161b22",
                plot_bgcolor="#0d1117",
                font=dict(family="IBM Plex Mono", color="#8b949e"),
                xaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e"), title="PE Ratio"),
                yaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e"), title="Frequency"),
                margin=dict(l=40, r=40, t=50, b=40),
                height=350,
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── Price chart ───────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Price History</div>", unsafe_allow_html=True)
    if len(hist) > 0:
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=hist.index, y=hist["Close"],
            mode="lines", name="Close Price",
            line=dict(color="#3fb950", width=1.5),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.07)"
        ))
        fig3.update_layout(
            title=f"{ticker_input} — 10-Year Price History",
            paper_bgcolor="#161b22",
            plot_bgcolor="#0d1117",
            font=dict(family="IBM Plex Mono", color="#8b949e"),
            xaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e")),
            yaxis=dict(gridcolor="#21262d", tickfont=dict(color="#8b949e"), title="Price (USD)"),
            margin=dict(l=40, r=40, t=50, b=40),
            height=300,
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ── DCF Sensitivity table ─────────────────────────────────────────────
    if trailing_eps and trailing_eps > 0:
        st.markdown("<div class='section-header'>DCF Sensitivity Analysis</div>", unsafe_allow_html=True)
        st.markdown("<div style='color:#8b949e;font-size:13px;margin-bottom:12px;'>Intrinsic value estimates across growth rates and discount rates (terminal PE = {}).</div>".format(terminal_pe), unsafe_allow_html=True)

        growth_rates = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20]
        disc_rates   = [0.08, 0.10, 0.12, 0.15]

        rows = []
        for g in growth_rates:
            row = {"Growth Rate": f"{g:.0%}"}
            for d in disc_rates:
                iv = dcf_valuation(trailing_eps, g, d, terminal_pe)
                upside_pct = (iv - current_price) / current_price * 100
                row[f"WACC={d:.0%}"] = f"${iv:.0f} ({upside_pct:+.0f}%)"
            rows.append(row)

        df_sensitivity = pd.DataFrame(rows).set_index("Growth Rate")
        st.dataframe(df_sensitivity, use_container_width=True)

    # ── Additional valuation multiples ────────────────────────────────────
    st.markdown("<div class='section-header'>Other Valuation Multiples</div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(metric_card("P/B Ratio", pb_ratio, "price-to-book"), unsafe_allow_html=True)
    with m2:
        st.markdown(metric_card("P/S Ratio", ps_ratio, "price-to-sales"), unsafe_allow_html=True)
    with m3:
        peg = info.get("pegRatio", None)
        st.markdown(metric_card("PEG Ratio", peg, "PE / growth"), unsafe_allow_html=True)
    with m4:
        ev_ebitda = info.get("enterpriseToEbitda", None)
        st.markdown(metric_card("EV/EBITDA", ev_ebitda, "enterprise value"), unsafe_allow_html=True)

    # ── Disclaimer ────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style='color:#484f58; font-size:11px; font-family: IBM Plex Mono, monospace; text-align:center; padding:12px;'>
    ⚠️ For educational purposes only. Not financial advice. Historical PE is approximated using trailing EPS.
    DCF assumes constant growth and is highly sensitive to input assumptions. Always conduct your own due diligence.
    </div>
    """, unsafe_allow_html=True)
